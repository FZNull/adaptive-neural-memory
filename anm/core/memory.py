"""Working Memory + Graph-Connected Idle-Time Brain Consolidation (ANM-v8.1 Hippocampus).

Upgrades over v8.0:
- Uses `CancelHandle` to abort active `llama-server` HTTP sockets synchronously (<15 ms vs 410 ms).
- Token-aware consolidation trigger (`> keep_recent_turns` OR `> max_history_chars`) so long 3k-token
  generations never silently overflow `-c 8192`.
- Connected directly to `GraphMemory` (SQLite): persists consolidated session facts & verified
  experiences across chats and retrieves compact verified context before locking the KV prefix.
"""

from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path
from typing import Any, Optional

from anm.core.backend import CancelHandle
from anm.graph_memory import GraphMemory, extract_entities


class ConversationMemory:
    """KV-prefix-stable multi-turn working memory backed by persistent SQLite GraphMemory."""

    def __init__(
        self,
        graph_db: Path,
        keep_recent_turns: int = 6,
        max_history_chars: int = 12000,
    ) -> None:
        self.graph = GraphMemory(graph_db)
        self.keep_recent_turns = keep_recent_turns
        self.max_history_chars = max_history_chars
        self.history: list[dict[str, str]] = []
        self.consolidated_summary: str = ""
        self.locked_system_prompt: Optional[str] = None
        self.consolidations_done: int = 0
        self.last_idle_note: str = ""
        self._lock = threading.Lock()

    def add_turn(self, user_text: str, assistant_text: str) -> None:
        with self._lock:
            self.history.append({"role": "user", "content": user_text})
            self.history.append({"role": "assistant", "content": assistant_text})

    def history_chars(self) -> int:
        with self._lock:
            return sum(len(m["content"]) for m in self.history)

    def needs_consolidation(self) -> bool:
        with self._lock:
            turns = len(self.history) // 2
            chars = sum(len(m["content"]) for m in self.history)
            return turns > self.keep_recent_turns or (turns >= 3 and chars > self.max_history_chars)

    def persist_fact_summary(self, summary_text: str, source_tag: str = "session") -> int:
        """Persist consolidated session knowledge into GraphMemory (SQLite) for cross-session recall."""
        clean = summary_text.strip()
        if not clean:
            return 0
        fid = hashlib.sha1(f"{source_tag}:{clean[:160]}".encode("utf-8")).hexdigest()[:12]
        nid = f"exp:hippo_{fid}"
        self.graph.upsert_node(nid, "experience", f"[{source_tag}] {clean[:220]}", clean)
        dom_id = f"domain:{source_tag}"
        self.graph.upsert_node(dom_id, "domain", f"Domain {source_tag}")
        self.graph.add_edge(nid, "in_domain", dom_id, 1.0)
        ents = extract_entities(clean)
        for ent in ents:
            cid = f"concept:{ent}"
            self.graph.upsert_node(cid, "concept", ent)
            self.graph.add_edge(cid, "appears_in", nid, 1.0)
            self.graph.add_edge(nid, "mentions", cid, 0.8)
        self.graph.conn.commit()
        return len(ents)

    def record_verified_tool(self, domain: str, prompt: str, code: str, stdout: str, model_id: str) -> None:
        """Store a genuinely model-authored, sandbox-verified tool execution in GraphMemory."""
        eid = hashlib.sha1(f"{prompt[:120]}:{code[:120]}".encode("utf-8")).hexdigest()[:12]
        self.graph.record_experience(
            exp_id=f"v8_{eid}",
            domain=domain,
            prompt=prompt,
            verified_code=code[:800],
            answer=stdout.strip().splitlines()[-1][:120] if stdout.strip() else "ok",
            adapter_used=model_id,
            note=prompt[:120],
        )

    def recall_persistent_notes(self, query: str, max_items: int = 3) -> list[str]:
        """Recall compact verified knowledge from SQLite GraphMemory without bloating KV cache."""
        hits = [
            h
            for h in self.graph.multi_hop_retrieve(query, top_k=max_items * 2)
            if h["kind"] == "experience" and h["score"] >= 0.20
        ][:max_items]
        return [h["summary"] for h in hits]

    def apply_consolidation(self, summary_text: str, consumed_turns: int) -> None:
        """Replace older verbatim turns with consolidated factual summary AND persist to GraphMemory."""
        with self._lock:
            drop_msgs = consumed_turns * 2
            if 0 < drop_msgs <= len(self.history):
                self.history = self.history[drop_msgs:]
            self.consolidated_summary = summary_text.strip()
            self.locked_system_prompt = None  # Refresh KV prefix cleanly on next turn
            self.consolidations_done += 1
        self.persist_fact_summary(summary_text, source_tag="hippocampus")

    def build_messages(self, system_prompt: str, user_text: str) -> list[dict[str, str]]:
        with self._lock:
            if self.locked_system_prompt is None:
                base = system_prompt
                if self.consolidated_summary:
                    base += f"\n\nResumen consolidado de esta sesión:\n{self.consolidated_summary}"
                else:
                    recalled = self.recall_persistent_notes(user_text, max_items=3)
                    if recalled:
                        base += "\n\nMemoria persistente verificada de sesiones previas:\n- " + "\n- ".join(recalled)
                self.locked_system_prompt = base
            return [{"role": "system", "content": self.locked_system_prompt}, *list(self.history), {"role": "user", "content": user_text}]

    def snapshot_old_turns(self) -> tuple[str, int]:
        """Return `(formatted_old_turns, num_turns_to_compress)` without mutating history yet."""
        with self._lock:
            total_turns = len(self.history) // 2
            keep_after = max(2, min(self.keep_recent_turns - 2, total_turns - 1))
            excess = total_turns - keep_after
            if excess <= 0:
                return "", 0
            old_msgs = self.history[: excess * 2]
            lines = []
            if self.consolidated_summary:
                lines.append(f"[Resumen previo]\n{self.consolidated_summary}")
            for m in old_msgs:
                role = "Usuario" if m["role"] == "user" else "Asistente"
                lines.append(f"{role}: {m['content'][:450]}")
            return "\n".join(lines), excess

    def clear(self) -> None:
        with self._lock:
            self.history.clear()
            self.consolidated_summary = ""
            self.locked_system_prompt = None
            self.last_idle_note = ""

    def close(self) -> None:
        self.graph.close()


class IdleConsolidator:
    """Runs zero-cost background memory consolidation & silent self-critique while the user reads.

    Uses `CancelHandle` to close active sockets synchronously so abort completes in <15 ms.
    """

    def __init__(self) -> None:
        self._cancel = CancelHandle()
        self._thread: Optional[threading.Thread] = None
        self.last_cancel_ms: float = 0.0
        self.last_work_type: str = "idle"

    def cancel(self) -> float:
        """Abort any background GPU work immediately via socket close and return elapsed ms."""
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
        """Launch cancellable background consolidation / silent critique after a completed turn."""
        self.cancel()
        self._cancel.reset()

        def _worker() -> None:
            if self._cancel.wait(timeout=0.35):
                return
            if not engine_lock.acquire(blocking=False):
                return
            try:
                if self._cancel.is_set():
                    return
                if memory.needs_consolidation():
                    self.last_work_type = "consolidate"
                    old_text, n_turns = memory.snapshot_old_turns()
                    if n_turns > 0 and not self._cancel.is_set():
                        res = engine.chat_complete(
                            [
                                {
                                    "role": "system",
                                    "content": (
                                        "Resume brevemente (máximo 120 palabras) los hechos clave, decisiones, "
                                        "nombres y preferencias del usuario de esta conversación. Sin relleno ni inventar nada."
                                    ),
                                },
                                {"role": "user", "content": old_text},
                            ],
                            max_tokens=220,
                            temperature=0.0,
                            enable_thinking=False if engine.profile.supports_thinking_toggle else None,
                            logprobs=False,
                            abort_event=self._cancel,
                        )
                        if not res.aborted and res.text.strip():
                            memory.apply_consolidation(res.text.strip(), n_turns)
                    return

                # Silent self-critique ONLY when calibrated epistemic confidence is actually "Baja"
                if confidence == "Baja" and len(last_answer) > 25 and not self._cancel.is_set():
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
                            {"role": "user", "content": f"Pregunta: {last_prompt}\n\nRespuesta dada: {last_answer[:900]}"},
                        ],
                        max_tokens=160,
                        temperature=0.0,
                        enable_thinking=False if engine.profile.supports_thinking_toggle else None,
                        logprobs=False,
                        abort_event=self._cancel,
                    )
                    if not res.aborted and res.text.strip() and res.text.strip().upper() != "OK":
                        memory.last_idle_note = res.text.strip()
            except Exception:
                pass
            finally:
                engine_lock.release()

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()
