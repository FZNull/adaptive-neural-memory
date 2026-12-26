"""Lightweight HippoRAG-inspired Associative Graph Memory over SQLite (0 MB GPU VRAM, <2 ms lookup).

Stores entities, skills, errors, and verified fixes as a sparse graph in SQLite and runs
2-hop spreading activation (approximated Personalized PageRank) in pure Python so multi-hop
context queries connect related skills/failures that plain keyword FTS5 misses.
"""

from __future__ import annotations

import re
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "what",
    "how", "when", "where", "which", "into", "over", "only", "exact", "compute", "find",
    "para", "con", "que", "los", "las", "del", "una", "como", "por", "sin", "sobre",
}


def extract_entities(text: str) -> list[str]:
    """Extract normalized technical tokens / bi-grams relevant for associative graph links."""
    raw = re.findall(r"[a-zA-Z0-9_./+-]{2,}", text.lower())
    toks = [t.strip(".,:;()[]{}") for t in raw]
    seen: list[str] = []
    for t in toks:
        if len(t) < 2 or t in STOPWORDS or t.isdigit():
            continue
        if t not in seen:
            seen.append(t)
    return seen[:24]


class GraphMemory:
    """SQLite associative graph memory supporting multi-hop spreading activation retrieval."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS gm_nodes (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                summary TEXT NOT NULL,
                payload TEXT NOT NULL DEFAULT '',
                created_ts REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS gm_edges (
                src TEXT NOT NULL,
                rel TEXT NOT NULL,
                dst TEXT NOT NULL,
                weight REAL NOT NULL DEFAULT 1.0,
                PRIMARY KEY (src, rel, dst)
            );
            CREATE INDEX IF NOT EXISTS idx_gm_edges_src ON gm_edges(src);
            CREATE INDEX IF NOT EXISTS idx_gm_edges_dst ON gm_edges(dst);
            """
        )
        self.conn.commit()

    def upsert_node(self, node_id: str, kind: str, summary: str, payload: str = "") -> None:
        self.conn.execute(
            """
            INSERT INTO gm_nodes(id, kind, summary, payload, created_ts)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET summary=excluded.summary, payload=excluded.payload
            """,
            (node_id, kind, summary, payload, time.time()),
        )

    def add_edge(self, src: str, rel: str, dst: str, weight: float = 1.0) -> None:
        self.conn.execute(
            """
            INSERT INTO gm_edges(src, rel, dst, weight)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(src, rel, dst) DO UPDATE SET weight=gm_edges.weight + excluded.weight
            """,
            (src, rel, dst, weight),
        )

    def record_experience(
        self,
        exp_id: str,
        domain: str,
        prompt: str,
        verified_code: str,
        answer: str,
        adapter_used: str = "base",
        note: str = "",
    ) -> None:
        """Index a verified solution and link it to domain, adapter, and extracted concepts."""
        node_id = f"exp:{exp_id}"
        self.upsert_node(node_id, "experience", f"[{domain}] ans={answer} | {note or prompt[:100]}", verified_code)
        dom_id = f"domain:{domain}"
        self.upsert_node(dom_id, "domain", f"Domain {domain}")
        ad_id = f"adapter:{adapter_used}"
        self.upsert_node(ad_id, "adapter", f"LoRA adapter {adapter_used}")

        self.add_edge(node_id, "in_domain", dom_id, 1.0)
        self.add_edge(node_id, "solved_by", ad_id, 1.0)
        self.add_edge(ad_id, "specializes_in", dom_id, 1.0)

        for ent in extract_entities(prompt + " " + note):
            cid = f"concept:{ent}"
            self.upsert_node(cid, "concept", ent)
            self.add_edge(cid, "appears_in", node_id, 1.0)
            self.add_edge(node_id, "mentions", cid, 0.8)
        self.conn.commit()

    def _fetch_neighbors(self, frontier: set[str]) -> dict[str, list[tuple[str, float]]]:
        """Indexed SQL neighborhood lookup — avoids full-table scans as the graph scales."""
        adj: dict[str, list[tuple[str, float]]] = defaultdict(list)
        if not frontier:
            return adj
        flist = list(frontier)
        ph = ",".join("?" for _ in flist)
        for row in self.conn.execute(f"SELECT src, dst, weight FROM gm_edges WHERE src IN ({ph})", flist):
            adj[row["src"]].append((row["dst"], float(row["weight"])))
        for row in self.conn.execute(f"SELECT src, dst, weight FROM gm_edges WHERE dst IN ({ph})", flist):
            adj[row["dst"]].append((row["src"], float(row["weight"]) * 0.6))
        return adj

    def multi_hop_retrieve(self, query: str, top_k: int = 3, damping: float = 0.75) -> list[dict]:
        """2-hop spreading activation (Personalized PageRank approximation) over indexed SQLite neighborhoods."""
        seeds = {f"concept:{e}" for e in extract_entities(query)}
        if not seeds:
            return []

        hop1_adj = self._fetch_neighbors(seeds)
        scores: dict[str, float] = defaultdict(float)
        for s in seeds:
            if s in hop1_adj:
                scores[s] += 1.0
        if not scores:
            return []

        # Hop 1 propagation
        nxt1: dict[str, float] = defaultdict(float)
        for node, sc in scores.items():
            nxt1[node] += sc * (1.0 - damping)
            nbrs = hop1_adj.get(node, [])
            tot_w = sum(w for _, w in nbrs) or 1.0
            for dst, w in nbrs:
                nxt1[dst] += sc * damping * (w / tot_w)

        # Hop 2 indexed lookup only over active frontier nodes
        hop2_adj = self._fetch_neighbors(set(nxt1.keys()) - set(hop1_adj.keys()))
        hop2_adj.update(hop1_adj)
        scores = defaultdict(float)
        for node, sc in nxt1.items():
            scores[node] += sc * (1.0 - damping)
            nbrs = hop2_adj.get(node, [])
            tot_w = sum(w for _, w in nbrs) or 1.0
            for dst, w in nbrs:
                scores[dst] += sc * damping * (w / tot_w)

        # Rank experience & adapter nodes
        ranked = sorted(
            ((nid, sc) for nid, sc in scores.items() if nid.startswith(("exp:", "adapter:"))),
            key=lambda kv: kv[1],
            reverse=True,
        )[:top_k]

        out: list[dict] = []
        for nid, sc in ranked:
            row = self.conn.execute("SELECT id, kind, summary, payload FROM gm_nodes WHERE id = ?", (nid,)).fetchone()
            if row:
                out.append(
                    {
                        "id": row["id"],
                        "kind": row["kind"],
                        "score": round(sc, 4),
                        "summary": row["summary"],
                        "payload": row["payload"],
                    }
                )
        return out

    def format_1shot_hint(self, query: str, domain: str | None = None, min_score: float = 0.25) -> str:
        """Return a concise verified code hint from the highest-scoring same-domain experience node."""
        hits = [
            h
            for h in self.multi_hop_retrieve(query, top_k=5)
            if h["kind"] == "experience"
            and h["score"] >= min_score
            and h["payload"]
            and (domain is None or h["summary"].startswith(f"[{domain}]"))
        ]
        if not hits:
            return ""
        top = hits[0]
        return (
            f"Verified similar past experience ({top['summary']}):\n"
            f"```python\n{top['payload'][:600]}\n```"
        )

    def stats(self) -> dict[str, int]:
        n = self.conn.execute("SELECT COUNT(*) FROM gm_nodes").fetchone()[0]
        e = self.conn.execute("SELECT COUNT(*) FROM gm_edges").fetchone()[0]
        return {"nodes": int(n), "edges": int(e)}

    def close(self) -> None:
        self.conn.close()
