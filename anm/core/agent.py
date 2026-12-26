"""Pure Universal ANM-v8.1 Agent — ZERO Answer Shortcuts, Neutral KV-Stable System Prompt,
Pure Reflexive `<run_python>` Tool Execution, Domain-Calibrated Epistemic Confidence,
True <15 ms Abort, and Graph-Connected Idle Hippocampus.
"""

from __future__ import annotations

import ast
import datetime
import json
import threading
import time
from pathlib import Path
from typing import Any, Generator, Optional

from anm.core.backend import CancelHandle, StreamResult, UniversalEngine, query_vram_mib
from anm.core.memory import ConversationMemory, IdleConsolidator
from anm.core.registry import ModelProfile, apply_ctx_mode, discover_models
from anm.core.router import RouteDecision, route_prompt
from anm.core.sandbox import PersistentSandbox, extract_python_block, extract_reflexive_python, has_interactive_io


def confidence_label(
    mean_lp: Optional[float],
    min_lp: Optional[float],
    domain: str = "general",
    digit_min_lp: Optional[float] = None,
    has_markup_code: bool = False,
    predicted_tokens: Optional[int] = None,
) -> str:
    """Domain-calibrated epistemic confidence; avoids false alarms on URLs/SVG or short casual/random replies."""
    if mean_lp is None:
        return "N/A"
    # Tiny casual responses (e.g. greetings or requested random numbers like "5421") naturally have high choice entropy
    if domain == "general" and predicted_tokens is not None and predicted_tokens <= 12:
        return "Alta" if mean_lp >= -0.35 else "Media"
    # Strict local digit uncertainty gate for math/facts (ignored when markup/URLs contain random IDs)
    if not has_markup_code and digit_min_lp is not None and digit_min_lp < -2.2:
        return "Baja"
    if domain in ("code", "math", "systems", "data"):
        dig_ok = has_markup_code or digit_min_lp is None or digit_min_lp >= -1.35
        if mean_lp >= -0.12 and dig_ok and (min_lp is None or min_lp >= -2.5):
            return "Alta"
        if mean_lp >= -0.26:
            return "Media"
        return "Baja"
    if mean_lp >= -0.26 and (has_markup_code or digit_min_lp is None or digit_min_lp >= -1.35):
        return "Alta"
    if mean_lp >= -0.60:
        return "Media"
    return "Baja"


def _neutral_system_prompt(thinking_active: bool) -> str:
    """Single neutral, KV-prefix-stable system prompt that never forces Python on non-Python turns."""
    today = datetime.date.today().isoformat()
    base = (
        f"Eres ANM, un asistente técnico de inteligencia artificial local. Fecha actual del sistema: {today}. "
        "Responde en el idioma del usuario con precisión, claridad y rigor. "
        "No inventes datos, fechas ni salidas de ejecución a mano; si no tienes certeza real, dilo explícitamente. "
        "Para solicitudes de diseño web o mockups UI inspirados en marcas conocidas, entrega directamente el código "
        "solicitado usando placeholders SVG/CSS limpios sin sermones ni avisos innecesarios. "
        "Si necesitas realizar un cálculo numérico exacto o verificar lógica en Python antes de dar tu respuesta final, "
        "puedes escribir únicamente un bloque <run_python>código_sin_input</run_python> y detenerte: "
        "recibirás la salida real de Python para redactar una única respuesta final coherente y verificada."
    )
    if thinking_active:
        base += " Mantén tu razonamiento interno conciso (<200 palabras) y entrega una respuesta final clara."
    return base


class UniversalAgent:
    """Thread-safe pure universal agent with Session Priming, Reflexive Python Tool, & Graph Hippocampus."""

    def __init__(
        self,
        root: Path,
        initial_model: Optional[str] = None,
        enable_idle_worker: bool = True,
        ctx_mode: str = "32k",
    ) -> None:
        self.root = root
        self.server_bin = root / "bin" / "llama-cpp" / "llama-server.exe"
        self.kv_disk_dir = root / "results" / "anm_v8_kv_disk"
        self.telemetry_path = root / "results" / "live_v8_telemetry.jsonl"
        self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
        self.memory = ConversationMemory(root / "results" / "anm_v8_graph.sqlite", keep_recent_turns=8, max_history_chars=48000)
        self.sandbox = PersistentSandbox(timeout_s=5.0)
        self.idle = IdleConsolidator()
        self.active_cancel = CancelHandle()
        self.enable_idle_worker = enable_idle_worker
        self.engine_lock = threading.Lock()
        self.profiles = discover_models(root)
        self.ctx_mode: str = ctx_mode
        self.engine: Optional[UniversalEngine] = None

        if not self.profiles:
            raise RuntimeError(f"No GGUF models found under {root / 'models'}")
        pick = initial_model if (initial_model and initial_model in self.profiles) else next(iter(self.profiles))
        self.load_model(pick, ctx_mode=self.ctx_mode)

    def refresh_profiles(self) -> dict[str, ModelProfile]:
        self.profiles = discover_models(self.root)
        return self.profiles

    def cancel_idle(self) -> float:
        return self.idle.cancel()

    def abort_active(self) -> None:
        """Immediately abort any active user generation stream (<15 ms)."""
        self.active_cancel.cancel()

    def load_model(self, model_id: str, ctx_mode: Optional[str] = None) -> dict[str, Any]:
        self.idle.cancel()
        self.active_cancel.cancel()
        with self.engine_lock:
            self.refresh_profiles()
            if model_id not in self.profiles:
                raise ValueError(f"Model '{model_id}' not found. Available: {list(self.profiles)}")
            if ctx_mode:
                self.ctx_mode = ctx_mode.lower().strip()
            if self.engine is not None:
                self.engine.stop()
                self.engine = None
            prof = apply_ctx_mode(self.profiles[model_id], self.ctx_mode)
            eng = UniversalEngine(self.server_bin, prof, kv_disk_dir=self.kv_disk_dir)
            eng.start()
            self.engine = eng
            # Adapt consolidation char budget cleanly to active context window (~55% of ctx)
            self.memory.max_history_chars = max(12000, int(prof.ctx_size * 1.8))
        return self.status()

    def status(self) -> dict[str, Any]:
        vram = query_vram_mib() or (self.engine.vram_used_mib if self.engine else 0)
        prof = self.engine.profile if self.engine else None
        return {
            "model_id": prof.model_id if prof else "",
            "display_name": prof.display_name if prof else "",
            "family": prof.family if prof else "",
            "arch_kind": prof.arch_kind if prof else "",
            "ctx_size": prof.ctx_size if prof else 0,
            "ctx_mode": self.ctx_mode,
            "effective_moe_cache_mib": self.engine.effective_moe_cache_mib if self.engine else None,
            "vram_mib": vram,
            "free_vram_mib": max(0, 8188 - vram),
            "startup_ms": self.engine.startup_ms if self.engine else 0.0,
            "warmup_ms": self.engine.warmup_ms if self.engine else 0.0,
            "history_turns": len(self.memory.history) // 2,
            "consolidations_done": self.memory.consolidations_done,
            "idle_note": self.memory.last_idle_note,
            "graph": self.memory.graph.stats(),
            "available_models": [
                {"id": p.model_id, "name": p.display_name, "family": p.family, "arch": p.arch_kind}
                for p in self.profiles.values()
            ],
        }

    def _log_telemetry(self, rec: dict[str, Any]) -> None:
        with open(self.telemetry_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def stream_turn(
        self,
        prompt: str,
        force_thinking: Optional[bool] = None,
        use_history: bool = True,
        is_continue: bool = False,
    ) -> Generator[dict[str, Any], None, dict[str, Any]]:
        """Stream a 100% pure neural turn with reflexive `<run_python>` tool loop & seamless continuation."""
        self.idle.cancel()
        self.active_cancel.reset()
        with self.engine_lock:
            assert self.engine is not None
            self.memory.last_idle_note = ""
            t0 = time.perf_counter()
            dec: RouteDecision = route_prompt(prompt)
            prof = self.engine.profile
            use_think = False if is_continue else (dec.enable_thinking if force_thinking is None else force_thinking)
            think_active = bool(use_think or prof.always_thinks)

            yield {
                "type": "meta",
                "intent": dec.intent,
                "domain": dec.domain,
                "route_ms": dec.route_ms,
                "thinking_enabled": think_active,
                "model_id": prof.model_id,
            }

            sys_p = _neutral_system_prompt(think_active)
            eff_prompt = (
                "Continúa exactamente desde el último carácter donde te cortaste, sin repetir nada anterior "
                "y sin volver a abrir ```html ni encabezados duplicados. Cierra el bloque correctamente al terminar."
                if is_continue
                else prompt
            )
            msgs = (
                self.memory.build_messages(sys_p, eff_prompt)
                if use_history
                else [{"role": "system", "content": sys_p}, {"role": "user", "content": eff_prompt}]
            )
            max_tok = 4096 if (is_continue or dec.intent == "code") else (3584 if think_active else 2048)
            temp = 0.15 if (is_continue or dec.intent == "code") else (0.2 if think_active else 0.3)

            gen = self.engine.chat_stream(
                msgs,
                max_tokens=max_tok,
                temperature=temp,
                enable_thinking=use_think,
                lora_domain=None,
                logprobs=True,
                abort_event=self.active_cancel,
            )
            try:
                while True:
                    yield next(gen)
            except StopIteration as stop_ev:
                res: StreamResult = stop_ev.value

            final_text = res.text
            final_res = res
            code = ""
            sb_ok: Optional[bool] = None
            sb_out, sb_ms = "", 0.0
            used_reflexive_tool = False

            # 1. Pure Model-Initiated Reflexive Tool Execution (`<run_python>...</run_python>`)
            tool_code = extract_reflexive_python(res.text)
            if tool_code and not has_interactive_io(tool_code) and not res.aborted:
                used_reflexive_tool = True
                code = tool_code
                sb = self.sandbox.run(tool_code)
                sb_ok, sb_out, sb_ms = sb.ok, sb.stdout, round(sb.elapsed_ms, 2)
                yield {
                    "type": "tool",
                    "code": tool_code,
                    "stdout": sb_out[:600] if sb.ok else sb.stderr[:400],
                    "ok": sb.ok,
                    "ms": sb_ms,
                }
                tool_feedback = (
                    f"Salida real de tu bloque <run_python> ({sb_ms:.2f} ms):\n{sb_out[:1200]}"
                    if sb.ok
                    else f"Error al ejecutar tu bloque <run_python>:\n{sb.stderr[:500]}"
                )
                followup_msgs = msgs + [
                    {"role": "assistant", "content": res.text},
                    {
                        "role": "user",
                        "content": (
                            f"{tool_feedback}\n\n"
                            "Ahora entrega tu respuesta final clara y directa al usuario usando exactamente esta salida real "
                            "(sin repetir <run_python>)."
                        ),
                    },
                ]
                yield {"type": "replace_start"}
                gen2 = self.engine.chat_stream(
                    followup_msgs,
                    max_tokens=1536,
                    temperature=0.15,
                    enable_thinking=False if prof.supports_thinking_toggle else use_think,
                    lora_domain=None,
                    logprobs=True,
                    abort_event=self.active_cancel,
                )
                try:
                    while True:
                        yield next(gen2)
                except StopIteration as stop2:
                    res2: StreamResult = stop2.value
                final_text = res2.text
                final_res = res2
                if sb_ok and sb_out:
                    self.memory.record_verified_tool(dec.domain, prompt, tool_code, sb_out, prof.model_id)

            # 2. Voluntary Python code check ONLY when user explicitly requested code AND output was NOT truncated!
            elif (
                dec.intent == "code"
                and res.finish_reason != "length"
                and not res.aborted
                and "```python" in res.text.lower()
            ):
                py_code = extract_python_block(res.text)
                if py_code and not has_interactive_io(py_code):
                    code = py_code
                    sb = self.sandbox.run(py_code)
                    sb_ok, sb_out, sb_ms = sb.ok, sb.stdout, round(sb.elapsed_ms, 2)
                    if not sb.ok:
                        repair_msgs = msgs + [
                            {"role": "assistant", "content": res.text},
                            {
                                "role": "user",
                                "content": (
                                    f"Tu script Python falló al probarlo en el sandbox:\n{sb.stderr[:400]}\n"
                                    "Devuelve el bloque ```python``` corregido."
                                ),
                            },
                        ]
                        rep = self.engine.chat_complete(
                            repair_msgs,
                            max_tokens=2048,
                            temperature=0.1,
                            enable_thinking=False if prof.supports_thinking_toggle else None,
                            logprobs=False,
                            abort_event=self.active_cancel,
                        )
                        rep_code = extract_python_block(rep.text)
                        if rep_code and not has_interactive_io(rep_code):
                            sb2 = self.sandbox.run(rep_code)
                            if sb2.ok:
                                code, sb_ok, sb_out, sb_ms = rep_code, True, sb2.stdout, round(sb2.elapsed_ms, 2)
                                fix_note = f"\n\n---\n**Corrección verificada:**\n```python\n{code}\n```"
                                yield {"type": "token", "text": fix_note}
                                final_text += fix_note

                    if sb_ok and sb_out:
                        ver_note = f"\n\n**Salida verificada (sandbox {sb_ms:.2f} ms):**\n```\n{sb_out[:600]}\n```"
                        yield {"type": "token", "text": ver_note}
                        final_text += ver_note
                        self.memory.record_verified_tool("code", prompt, code, sb_out, prof.model_id)

            # 3. Fast (<0.5 ms) AST syntax guard for Python blocks inside chat/explanations (catches typos like M[row][col]])
            elif (
                res.finish_reason != "length"
                and not res.aborted
                and "```python" in res.text.lower()
            ):
                py_code = extract_python_block(res.text)
                if py_code:
                    try:
                        ast.parse(py_code)
                    except SyntaxError as syn_err:
                        rep = self.engine.chat_complete(
                            msgs
                            + [
                                {"role": "assistant", "content": res.text},
                                {
                                    "role": "user",
                                    "content": (
                                        f"Tu bloque ```python``` tiene un error de sintaxis ({syn_err.msg} en línea {syn_err.lineno}). "
                                        "Devuelve únicamente el bloque ```python``` corregido y válido."
                                    ),
                                },
                            ],
                            max_tokens=1536,
                            temperature=0.1,
                            enable_thinking=False if prof.supports_thinking_toggle else None,
                            logprobs=False,
                            abort_event=self.active_cancel,
                        )
                        fixed_py = extract_python_block(rep.text)
                        if fixed_py:
                            try:
                                ast.parse(fixed_py)
                                fix_note = f"\n\n---\n**Sintaxis Python corregida automáticamente:**\n```python\n{fixed_py}\n```"
                                yield {"type": "token", "text": fix_note}
                                final_text += fix_note
                            except SyntaxError:
                                pass

            if use_history and final_text.strip():
                self.memory.add_turn(prompt, final_text)

            has_markup = any(tag in final_text.lower() for tag in ("```html", "```css", "```js", "<!doctype", "<svg", "http://", "https://"))
            conf = confidence_label(
                final_res.mean_logprob,
                final_res.min_logprob,
                domain=dec.domain,
                digit_min_lp=final_res.digit_min_logprob,
                has_markup_code=has_markup,
                predicted_tokens=final_res.predicted_tokens,
            )
            truncated = final_res.finish_reason == "length"
            rec = {
                "ts": round(time.time(), 2),
                "model_id": prof.model_id,
                "family": prof.family,
                "intent": dec.intent,
                "domain": dec.domain,
                "route_ms": dec.route_ms,
                "prompt": prompt,
                "answer": final_text,
                "thinking": res.thinking,
                "code": code,
                "used_reflexive_tool": used_reflexive_tool,
                "sandbox_stdout": sb_out,
                "sandbox_ok": sb_ok,
                "sandbox_ms": sb_ms,
                "tokens": final_res.predicted_tokens,
                "prompt_tokens": res.prompt_tokens,
                "cached_tokens": res.cached_tokens,
                "ttft_ms": res.ttft_ms,
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "decode_tps": final_res.decode_tps,
                "mean_logprob": final_res.mean_logprob,
                "min_logprob": final_res.min_logprob,
                "digit_min_logprob": final_res.digit_min_logprob,
                "confidence": conf,
                "finish_reason": final_res.finish_reason,
                "truncated": truncated,
                "aborted": final_res.aborted,
                "draft_n": final_res.draft_n,
                "draft_acc": final_res.draft_accepted,
                "vram_mib": query_vram_mib(),
            }
            self._log_telemetry(rec)
            yield {"type": "done", "record": rec}

        if self.enable_idle_worker and use_history and self.engine is not None and not final_res.aborted:
            self.idle.schedule(
                engine=self.engine,
                memory=self.memory,
                engine_lock=self.engine_lock,
                last_prompt=prompt,
                last_answer=final_text,
                confidence=conf,
            )
        return rec

    def close(self) -> None:
        self.idle.cancel()
        self.active_cancel.cancel()
        with self.engine_lock:
            if self.engine is not None:
                self.engine.stop()
                self.engine = None
        self.sandbox.close()
        self.memory.close()
