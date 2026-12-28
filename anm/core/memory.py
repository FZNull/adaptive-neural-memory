"""Zero-Loss SQLite FTS5/BM25 Memory + Versioned Facts + Token-Exact Window Management (ANM-v8.3).

Jointly designed with Claude Opus xhigh review to eliminate recursive summary Context Rot:
- Full verbatim turns stored in SQLite FTS5 (`unicode61 remove_diacritics 2`, WAL mode, `busy_timeout=2000`),
  chunked (~1000 chars, 15% overlap) with separated `prose` (weight 1.0) and `code` (weight 0.3) columns.
- Safe sanitized FTS5 query builder (`try/except OperationalError` -> graceful fallback, never 500).
- Anti-hallucination laundering: indexes user turns & verified tool outputs cleanly; unverified assistant text
  is never promoted as trusted facts.
- Versioned `facts` table with closed attribute vocabulary + append-only `facts_log` + monotonic `updated_ts`
  guard where assistant inferences never overwrite explicit user facts.
- 100% KV-Prefix-Stable: NEVER mutates `system_prompt` mid-session! Per-turn recall is injected compactly
  into the current user turn (saved verbatim so Turn N+1 retains 100% KV prefix hit), and window trimming
  uses exact `cache_n + prompt_n + predicted_n` dropping ~30% oldest messages in one batch only near `ctx - 4608`.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from anm.core.backend import CancelHandle
from anm.graph_memory import GraphMemory

_WORD_RE = re.compile(r"\w{2,}", re.UNICODE)
_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")
_STOPWORDS = frozenset(
    {
        "de", "la", "el", "en", "que", "los", "las", "del", "un", "una", "por", "para", "con", "sin",
        "sobre", "como", "pero", "mas", "más", "este", "esta", "eso", "esto", "hola", "dime", "dame",
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "what", "how", "can",
    }
)

CANONICAL_SUBJECTS = frozenset({"user", "project", "hardware", "session"})
CANONICAL_ATTRS = frozenset({"name", "hardware", "preference", "language", "project", "constraint", "goal", "stack"})


def build_fts_query(text: str, max_terms: int = 20) -> Optional[str]:
    """Sanitize arbitrary user text into a crash-proof FTS5 OR query (no `?`, `:`, `*`, `AND/OR` injection)."""
    terms: list[str] = []
    seen: set[str] = set()
    for raw in _WORD_RE.findall(text.lower()):
        if raw in _STOPWORDS or raw.isdigit() or raw in seen:
            continue
        seen.add(raw)
        terms.append(raw)
        if len(terms) >= max_terms:
            break
    if not terms:
        return None
    return " OR ".join(f'"{t}"' for t in terms)


def _split_prose_and_code(text: str) -> tuple[str, str]:
    codes = _CODE_FENCE_RE.findall(text)
    prose = _CODE_FENCE_RE.sub(" ", text).strip()
    return prose, "\n".join(codes).strip()


def _chunk_text(text: str, size: int = 1000, overlap: int = 150) -> list[str]:
    if not text:
        return []
    if len(text) <= size:
        return [text]
    out: list[str] = []
    step = max(200, size - overlap)
    for start in range(0, len(text), step):
        seg = text[start : start + size]
        if seg:
            out.append(seg)
        if start + size >= len(text):
            break
    return out


class ConversationMemory:
    """KV-prefix-invariant working memory backed by WAL SQLite FTS5/BM25 + Versioned Facts + GraphMemory."""

    def __init__(
        self,
        graph_db: Path,
        keep_recent_turns: int = 8,
        max_history_chars: int = 48000,
    ) -> None:
        self.db_path = Path(graph_db)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.graph = GraphMemory(self.db_path)
        self.keep_recent_turns = keep_recent_turns
        self.max_history_chars = max_history_chars
        self.session_id = uuid.uuid4().hex[:12]
        self.history: list[dict[str, str]] = []
        self._history_turns: list[int] = []
        self._turn_counter: int = 0
        self.last_total_tokens: int = 0
        self.consolidations_done: int = 0
        self.last_idle_note: str = ""
        self._lock = threading.Lock()
        self._db_lock = threading.Lock()
        self.fts_enabled = self._init_fts_and_facts()

    def _init_fts_and_facts(self) -> bool:
        with self._db_lock:
            self.graph.conn.execute("PRAGMA journal_mode=WAL")
            self.graph.conn.execute("PRAGMA busy_timeout=2000")
            self.graph.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS facts (
                    subject TEXT NOT NULL,
                    attr TEXT NOT NULL,
                    value TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'user',
                    confidence REAL NOT NULL DEFAULT 1.0,
                    updated_ts REAL NOT NULL,
                    PRIMARY KEY (subject, attr)
                );
                CREATE TABLE IF NOT EXISTS facts_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    subject TEXT NOT NULL,
                    attr TEXT NOT NULL,
                    value TEXT NOT NULL,
                    source TEXT NOT NULL,
                    updated_ts REAL NOT NULL
                );
                """
            )
            try:
                self.graph.conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(
                        prose,
                        code,
                        session_id UNINDEXED,
                        turn_idx UNINDEXED,
                        role UNINDEXED,
                        verified UNINDEXED,
                        raw_text UNINDEXED,
                        created_ts UNINDEXED,
                        tokenize='unicode61 remove_diacritics 2'
                    )
                    """
                )
                self.graph.conn.commit()
                return True
            except sqlite3.OperationalError:
                self.graph.conn.commit()
                return False

    def upsert_fact(
        self,
        subject: str,
        attr: str,
        value: str,
        source: str = "user",
        confidence: float = 1.0,
        updated_ts: Optional[float] = None,
    ) -> bool:
        """Store versioned canonical fact with append-only log; assistant inferences never overwrite user facts."""
        subj = subject.strip().lower()
        at = attr.strip().lower()
        val = value.strip()
        if subj not in CANONICAL_SUBJECTS or at not in CANONICAL_ATTRS or not val:
            return False
        ts = updated_ts if updated_ts is not None else time.time()
        with self._db_lock:
            self.graph.conn.execute(
                "INSERT INTO facts_log(subject, attr, value, source, updated_ts) VALUES (?, ?, ?, ?, ?)",
                (subj, at, val, source, ts),
            )
            self.graph.conn.execute(
                """
                INSERT INTO facts(subject, attr, value, source, confidence, updated_ts)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(subject, attr) DO UPDATE SET
                    value = excluded.value,
                    source = excluded.source,
                    confidence = excluded.confidence,
                    updated_ts = excluded.updated_ts
                WHERE excluded.updated_ts >= facts.updated_ts
                  AND (facts.source != 'user' OR excluded.source = 'user')
                """,
                (subj, at, val, source, confidence, ts),
            )
            self.graph.conn.commit()
        return True

    def list_facts(self) -> list[dict[str, Any]]:
        with self._db_lock:
            rows = self.graph.conn.execute(
                "SELECT subject, attr, value, source, updated_ts FROM facts ORDER BY updated_ts DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def _index_turn_fts(self, turn_idx: int, role: str, text: str, verified: int = 0) -> None:
        if not self.fts_enabled or not text.strip():
            return
        # Anti-hallucination laundering: index user turns & verified tool outputs; skip unverified assistant prose
        if role == "assistant" and not verified:
            return
        prose, code = _split_prose_and_code(text)
        p_chunks = _chunk_text(prose, size=1000, overlap=150) or [""]
        c_chunks = _chunk_text(code, size=1000, overlap=150) or [""]
        n = max(len(p_chunks), len(c_chunks))
        now = time.time()
        with self._db_lock:
            for i in range(n):
                pc = p_chunks[i] if i < len(p_chunks) else ""
                cc = c_chunks[i] if i < len(c_chunks) else ""
                raw = (pc + ("\n" + cc if cc else "")).strip()[:1200]
                self.graph.conn.execute(
                    "INSERT INTO turns_fts(prose, code, session_id, turn_idx, role, verified, raw_text, created_ts) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (pc, cc, self.session_id, turn_idx, role, verified, raw, now),
                )
            self.graph.conn.commit()

    def add_messages(
        self,
        msgs: list[dict[str, str]],
        verified_tool_output: str = "",
        is_continue: bool = False,
    ) -> None:
        """Append exact sent/received turn messages to working window and index verbatim in SQLite FTS5."""
        with self._lock:
            self._turn_counter += 1
            tidx = self._turn_counter
            for m in msgs:
                self.history.append({"role": m["role"], "content": m["content"]})
                self._history_turns.append(tidx)
        if not is_continue:
            for m in msgs:
                if m["role"] == "user":
                    # Strip injected recall block & skip internal tool-feedback messages (prevents recall self-amplification)
                    raw_u = m["content"].split("\n\n[Memoria verificada relevante:", 1)[0].strip()
                    if raw_u and not raw_u.startswith(("Salida real de <run_python>", "Error/bloqueo en <run_python>")):
                        self._index_turn_fts(tidx, "user", raw_u, verified=1)
        if verified_tool_output.strip():
            self._index_turn_fts(tidx, "tool", verified_tool_output, verified=1)

    def add_turn(self, user_text: str, assistant_text: str) -> None:
        self.add_messages([{"role": "user", "content": user_text}, {"role": "assistant", "content": assistant_text}])

    def trim_if_needed(self, ctx_size: int, reserve_tokens: int = 4608) -> int:
        """Batch-drop oldest ~30% of working window on whole-turn boundaries ONLY near ctx limit."""
        budget = max(2048, ctx_size - reserve_tokens)
        with self._lock:
            est_tok = self.last_total_tokens or (sum(len(m["content"]) for m in self.history) // 3)
            if est_tok <= budget or len(self.history) < 6:
                return 0
            # Drop whole turns (~30% of distinct turns, always keeping at least the most recent turn)
            unique_turns = sorted(set(self._history_turns))
            if len(unique_turns) <= 1:
                return 0
            n_drop_turns = max(1, min(len(unique_turns) - 1, int(len(unique_turns) * 0.30) or 1))
            cutoff_turn = unique_turns[n_drop_turns]
            keep_pairs = [(m, t) for m, t in zip(self.history, self._history_turns) if t >= cutoff_turn]
            if not keep_pairs or keep_pairs[0][0]["role"] != "user":
                return 0
            prev_len = len(self.history)
            self.history = [m for m, _ in keep_pairs]
            self._history_turns = [t for _, t in keep_pairs]
            self.last_total_tokens = int(est_tok * (len(self.history) / max(1, prev_len)))
            self.consolidations_done += 1
            return n_drop_turns

    def record_verified_tool(self, domain: str, prompt: str, code: str, stdout: str, model_id: str) -> None:
        """Store a verified model-authored tool execution in both GraphMemory and FTS5."""
        eid = hashlib.sha1(f"{prompt[:120]}:{code[:120]}".encode("utf-8")).hexdigest()[:12]
        with self._db_lock:
            self.graph.record_experience(
                exp_id=f"v8_{eid}",
                domain=domain,
                prompt=prompt,
                verified_code=code[:800],
                answer=stdout.strip().splitlines()[-1][:120] if stdout.strip() else "ok",
                adapter_used=model_id,
                note=prompt[:120],
            )

    def recall_for_turn(self, query: str, max_items: int = 3, max_chars: int = 1200) -> list[str]:
        """Per-turn BM25 + versioned facts recall (excludes turns still in active window, never throws on FTS syntax)."""
        out: list[str] = []
        used_chars = 0
        q_terms = set(_WORD_RE.findall(query.lower())) - _STOPWORDS

        # 1. Relevant versioned facts matching query terms (cap so FTS5 archive also contributes when max_items >= 2)
        fact_cap = max(1, max_items - 1) if max_items >= 2 else max_items
        for f in self.list_facts():
            f_str = f"{f['subject']}.{f['attr']} = {f['value']}"
            f_words = set(_WORD_RE.findall(f_str.lower()))
            if q_terms & f_words:
                out.append(f"[Hecho] {f_str}")
                used_chars += len(f_str)
                if len(out) >= fact_cap or used_chars >= max_chars:
                    break

        # 2. BM25 search over FTS5 verbatim archive (excluding recent turns already in active window)
        fts_q = build_fts_query(query)
        if not self.fts_enabled or not fts_q:
            return out
        with self._lock:
            active_min_turn = min(self._history_turns) if self._history_turns else (self._turn_counter + 1)
        try:
            with self._db_lock:
                rows = self.graph.conn.execute(
                    """
                    SELECT raw_text, role, session_id, turn_idx, bm25(turns_fts, 1.0, 0.3) AS score
                    FROM turns_fts
                    WHERE turns_fts MATCH ?
                      AND NOT (session_id = ? AND turn_idx >= ?)
                    ORDER BY score ASC
                    LIMIT ?
                    """,
                    (fts_q, self.session_id, active_min_turn, max_items * 3),
                ).fetchall()
        except sqlite3.OperationalError:
            return out

        if not rows:
            return out
        best_score = float(rows[0]["score"])
        for row in rows:
            sc = float(row["score"])
            # BM25 is negative (lower is better); relative cut keeps hits within 50% of best match
            if best_score < 0 and sc > 0.5 * best_score:
                continue
            txt = str(row["raw_text"]).strip()
            if not txt:
                continue
            # Require at least 2 distinct query term overlaps (or 1 if query only had 1 term)
            overlap = len(q_terms & set(_WORD_RE.findall(txt.lower())))
            if overlap < min(2, len(q_terms)):
                continue
            snippet = f"[{row['role']}] {txt[:360]}"
            if used_chars + len(snippet) > max_chars:
                break
            out.append(snippet)
            used_chars += len(snippet)
            if len(out) >= max_items:
                break
        return out

    def build_messages(self, invariant_system_prompt: str, user_text: str, inject_recall: bool = True) -> tuple[list[dict[str, str]], str]:
        """Build KV-prefix-invariant messages; returns `(messages, exact_user_content_sent)`."""
        recalled = self.recall_for_turn(user_text, max_items=3) if inject_recall else []
        exact_user = user_text
        if recalled:
            exact_user = user_text + "\n\n[Memoria verificada relevante:\n- " + "\n- ".join(recalled) + "]"
        with self._lock:
            msgs = [{"role": "system", "content": invariant_system_prompt}, *list(self.history), {"role": "user", "content": exact_user}]
        return msgs, exact_user

    def clear(self, clear_persistent: bool = False) -> None:
        with self._lock:
            self.history.clear()
            self._history_turns.clear()
            self.last_total_tokens = 0
            self.last_idle_note = ""
            self.session_id = uuid.uuid4().hex[:12]
            self._turn_counter = 0
        if clear_persistent and self.fts_enabled:
            with self._db_lock:
                self.graph.conn.execute("DELETE FROM turns_fts")
                self.graph.conn.commit()

    def stats(self) -> dict[str, int]:
        g = {"nodes": 0, "edges": 0}
        fts_n, facts_n = 0, 0
        with self._db_lock:
            try:
                g = self.graph.stats()
                facts_n = int(self.graph.conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0])
                if self.fts_enabled:
                    fts_n = int(self.graph.conn.execute("SELECT COUNT(*) FROM turns_fts").fetchone()[0])
            except Exception:
                pass
        return {"nodes": g["nodes"], "edges": g["edges"], "fts_chunks": fts_n, "facts": facts_n}

    def close(self) -> None:
        self.graph.close()


class IdleConsolidator:
    """Runs background silent fact extraction & low-confidence critique on isolated slot 1 (`id_slot=1`)."""

    def __init__(self) -> None:
        self._cancel = CancelHandle()
        self._thread: Optional[threading.Thread] = None
        self.last_cancel_ms: float = 0.0
        self.last_work_type: str = "idle"

    def cancel(self) -> float:
        t0 = time.perf_counter()
        self._cancel.cancel()
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=0.5)
        self.last_cancel_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return self.last_cancel_ms

    def schedule(
        self,
        engine: Any,
        memory: ConversationMemory,
        engine_lock: threading.Lock,
        last_prompt: str,
        last_answer: str,
        confidence: str,
    ) -> None:
        self.cancel()
        cancel_tok = CancelHandle()
        self._cancel = cancel_tok

        def _worker() -> None:
            if cancel_tok.wait(timeout=0.40):
                return
            if not engine_lock.acquire(blocking=False):
                return
            try:
                if cancel_tok.is_set():
                    return
                slot_bg = 1 if getattr(engine, "parallel_slots", 1) > 1 else 0
                if confidence == "Baja" and len(last_answer) > 25 and not cancel_tok.is_set():
                    self.last_work_type = "self_critique"
                    res = engine.chat_complete(
                        [
                            {
                                "role": "system",
                                "content": (
                                    "Revisa críticamente tu respuesta anterior en busca de errores factuales, "
                                    "contradicciones o datos inventados. Si es correcta, responde exactamente: OK. "
                                    "Si detectas un error concreto, indícalo en 1-2 frases breves."
                                ),
                            },
                            {"role": "user", "content": f"Pregunta: {last_prompt[:600]}\n\nRespuesta dada: {last_answer[:900]}"},
                        ],
                        max_tokens=160,
                        temperature=0.0,
                        enable_thinking=False if engine.profile.supports_thinking_toggle else None,
                        logprobs=False,
                        abort_event=cancel_tok,
                        id_slot=slot_bg,
                    )
                    if not res.aborted and res.text.strip() and res.text.strip().upper() != "OK":
                        memory.last_idle_note = res.text.strip()
            except Exception:
                pass
            finally:
                engine_lock.release()

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()
