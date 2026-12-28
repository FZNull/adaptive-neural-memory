"""Pure Hardened ANM-v8.3 Agent (Joint Antigravity + Claude Opus xhigh Architecture).

Key invariants:
1. ZERO automatic execution of user-requested code (`intent == "code"` never silently runs scripts!).
   Only AST syntax validation (`<0.5 ms`, no exec), explicit UI Run button, and pure model-initiated
   `<run_python>...</run_python>` computation inside OS Job-Object sandbox.
2. 100% KV-Prefix-Invariant system prompt (no daily date rotation, no conditional thinking sentence,
   no Turn-1 baked memory), plus exact transcript recording across tool rounds & continuations.
3. Client-side stop on `"</run_python>"` evaluated ONLY on `delta.content` (never aborts inside `<think>`!),
   supporting up to 2 tool rounds + clean final synthesis.
4. Per-request `CancelHandle` (zero cross-request cancel race) + tools disabled by default on `/v1/*`.
"""

from __future__ import annotations

import ast
import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Generator, Optional

from anm.core.backend import CancelHandle, StreamResult, UniversalEngine, resolve_llama_server_bin, query_vram_mib
from anm.core.memory import ConversationMemory, IdleConsolidator
from anm.core.registry import ModelProfile, apply_ctx_mode, discover_models
from anm.core.router import RouteDecision, route_prompt
from anm.core.sandbox import (
    PersistentSandbox,
    SandboxResult,
    extract_python_block,
    extract_reflexive_python,
    has_interactive_io,
    validate_sandbox_ast,
)

# 100% byte-invariant system prompt across all turns, thinking toggles, and sessions (maximizes KV cache hits)
INVARIANT_SYSTEM_PROMPT = (
    "Eres ANM, un asistente técnico de inteligencia artificial local. "
    "Responde en el idioma del usuario con precisión, claridad y rigor. "
    "No inventes datos, fechas ni salidas de ejecución a mano; si no tienes certeza real, dilo explícitamente. "
    "Para solicitudes de diseño web o mockups UI inspirados en marcas conocidas, entrega directamente el código "
    "solicitado usando placeholders SVG/CSS limpios sin sermones ni avisos innecesarios. "
    "Si necesitas realizar un cálculo numérico exacto o verificar un algoritmo puro en Python antes de dar tu respuesta final, "
    "emite únicamente un bloque <run_python>código_puro</run_python> y detente: recibirás la salida real de Python "
    "para redactar una única respuesta final coherente y verificada."
)

INVARIANT_SYSTEM_PROMPT_NO_TOOLS = (
    "Eres ANM, un asistente técnico de inteligencia artificial local. "
    "Responde en el idioma del usuario con precisión, claridad y rigor. "
    "No inventes datos, fechas ni salidas de ejecución a mano; si no tienes certeza real, dilo explícitamente. "
    "Para solicitudes de diseño web o mockups UI inspirados en marcas conocidas, entrega directamente el código "
    "solicitado usando placeholders SVG/CSS limpios sin sermones ni avisos innecesarios."
)

_RESIDUAL_TOOL_RE = re.compile(r"<run_python>[\s\S]*?(?:</run_python>|$)", re.I)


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
    if domain == "general" and predicted_tokens is not None and predicted_tokens <= 12:
        return "Alta" if mean_lp >= -0.35 else "Media"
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


class UniversalAgent:
    """Thread-safe hardened pure universal agent with isolated slots, Job-Object sandbox, & FTS5 memory."""

    def __init__(
        self,
        root: Path,
        initial_model: Optional[str] = None,
        enable_idle_worker: bool = True,
        ctx_mode: str = "32k",
    ) -> None:
        self.root = root
        self.server_bin = resolve_llama_server_bin(root)
        self.kv_disk_dir = root / "results" / "anm_v8_kv_disk"
        self.telemetry_path = root / "results" / "live_v8_telemetry.jsonl"
        self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
        self.memory = ConversationMemory(root / "results" / "anm_v8_graph.sqlite")
        self.sandbox = PersistentSandbox(timeout_s=5.0, mem_limit_mb=512)
        self.idle = IdleConsolidator()
        self._cancel_lock = threading.Lock()
        self._active_cancels: set[CancelHandle] = set()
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
        """Abort all currently active user streams safely without resetting handles."""
        with self._cancel_lock:
            handles = list(self._active_cancels)
        for h in handles:
            h.cancel()

    def run_code_in_sandbox(self, code: str) -> SandboxResult:
        """Explicit user-initiated execution inside the Job-Object + AST-hardened sandbox."""
        return self.sandbox.run(code)

    def load_model(self, model_id: str, ctx_mode: Optional[str] = None) -> dict[str, Any]:
        self.idle.cancel()
        self.abort_active()
        with self.engine_lock:
            self.refresh_profiles()
            if model_id not in self.profiles:
                raise ValueError(f"Model '{model_id}' not found. Available: {list(self.profiles)}")
            new_mode = self.ctx_mode
            if ctx_mode is not None:
                cand = str(ctx_mode).lower().strip()
                if cand not in ("8k", "16k", "32k"):
                    raise ValueError(f"Invalid ctx_mode '{ctx_mode}'")
                new_mode = cand
            prev_prof = self.engine.profile if self.engine is not None else None
            prev_mode = self.ctx_mode
            if self.engine is not None:
                self.engine.stop()
                self.engine = None
            prof = apply_ctx_mode(self.profiles[model_id], new_mode, explicit=(ctx_mode is not None))
            eng = UniversalEngine(self.server_bin, prof, kv_disk_dir=self.kv_disk_dir, parallel_slots=2)
            try:
                eng.start()
            except Exception:
                eng.stop()
                if prev_prof is not None:
                    try:
                        rb = UniversalEngine(self.server_bin, prev_prof, kv_disk_dir=self.kv_disk_dir, parallel_slots=2)
                        rb.start()
                        self.engine = rb
                        self.ctx_mode = prev_mode
                    except Exception:
                        self.engine = None
                raise
            self.ctx_mode = new_mode
            self.engine = eng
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
            "graph": self.memory.stats(),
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
        enable_tools: bool = True,
        messages_override: Optional[list[dict[str, str]]] = None,
        max_tokens_override: Optional[int] = None,
        temperature_override: Optional[float] = None,
        stop_override: Optional[list[str]] = None,
    ) -> Generator[dict[str, Any], None, dict[str, Any]]:
        """Stream a 100% pure turn with per-request CancelHandle, client-side tool stops, & zero auto-code exec."""
        self.idle.cancel()
        req_cancel = CancelHandle()
        with self._cancel_lock:
            self._active_cancels.add(req_cancel)

        try:
            with self.engine_lock:
                assert self.engine is not None
                prof = self.engine.profile
                if use_history:
                    self.memory.trim_if_needed(prof.ctx_size, reserve_tokens=4608 + len(prompt) // 3)
                self.memory.last_idle_note = ""
                t0 = time.perf_counter()
                dec: RouteDecision = route_prompt(prompt)
                ft_bool = force_thinking if isinstance(force_thinking, bool) else None
                use_think = False if is_continue else (dec.enable_thinking if ft_bool is None else ft_bool)
                think_active = bool(use_think or prof.always_thinks)
                slot_id = 0 if use_history else (1 if self.engine.parallel_slots > 1 else 0)

                yield {
                    "type": "meta",
                    "intent": dec.intent,
                    "domain": dec.domain,
                    "route_ms": dec.route_ms,
                    "thinking_enabled": think_active,
                    "model_id": prof.model_id,
                }

                sys_prompt = INVARIANT_SYSTEM_PROMPT if enable_tools else INVARIANT_SYSTEM_PROMPT_NO_TOOLS
                eff_prompt = (
                    "Continúa exactamente desde el último carácter donde te cortaste, sin repetir nada anterior "
                    "y sin volver a abrir ```html ni encabezados duplicados. Cierra el bloque correctamente al terminar."
                    if is_continue
                    else prompt
                )
                if messages_override is not None:
                    exact_user_sent = eff_prompt
                    round_init_msgs = list(messages_override)
                    if not any(m.get("role") == "system" for m in round_init_msgs):
                        round_init_msgs.insert(0, {"role": "system", "content": sys_prompt})
                    msgs = round_init_msgs
                elif use_history:
                    msgs, exact_user_sent = self.memory.build_messages(
                        sys_prompt,
                        eff_prompt,
                        inject_recall=not is_continue,
                    )
                else:
                    exact_user_sent = eff_prompt
                    msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": exact_user_sent}]

                max_tok = (
                    int(max_tokens_override)
                    if max_tokens_override is not None
                    else (4096 if (is_continue or dec.intent == "code") else (3584 if think_active else 2048))
                )
                temp = (
                    float(temperature_override)
                    if temperature_override is not None
                    else (0.15 if (is_continue or dec.intent == "code") else (0.2 if think_active else 0.3))
                )

                # Multi-round client-side `<run_python>` tool loop (up to 2 tool rounds, strictly opt-in)
                round_msgs = list(msgs)
                appended_history: list[dict[str, str]] = [{"role": "user", "content": exact_user_sent}]
                kv_ratios: list[float] = []
                used_reflexive_tool = False
                last_code = ""
                sb_ok: Optional[bool] = None
                sb_out, sb_ms = "", 0.0
                final_res: Optional[StreamResult] = None
                first_res: Optional[StreamResult] = None

                max_tool_rounds = 2 if (enable_tools and not is_continue) else 0
                max_cached_tokens = 0
                total_pred_tokens = 0
                total_draft_n = 0
                total_draft_acc = 0
                for rnd in range(max_tool_rounds + 1):
                    can_stop_tool = enable_tools and (rnd < max_tool_rounds)
                    stop_sub = "</run_python>" if can_stop_tool else ("<run_python>" if used_reflexive_tool else None)
                    gen = self.engine.chat_stream(
                        round_msgs,
                        max_tokens=max_tok if rnd == 0 else 1536,
                        temperature=temp if rnd == 0 else 0.15,
                        enable_thinking=use_think,
                        lora_domain=None,
                        logprobs=True,
                        abort_event=req_cancel,
                        stop=stop_override if rnd == 0 else None,
                        client_stop_substr=stop_sub,
                        id_slot=slot_id,
                    )
                    try:
                        while True:
                            yield next(gen)
                    except StopIteration as stop_ev:
                        cur_res: StreamResult = stop_ev.value

                    if first_res is None:
                        first_res = cur_res
                    final_res = cur_res
                    max_cached_tokens = max(max_cached_tokens, cur_res.cached_tokens)
                    total_pred_tokens += cur_res.predicted_tokens
                    total_draft_n += cur_res.draft_n
                    total_draft_acc += cur_res.draft_accepted
                    denom = cur_res.cached_tokens + cur_res.prompt_tokens
                    if denom > 0:
                        kv_ratios.append(round(cur_res.cached_tokens / denom, 4))

                    if cur_res.aborted or not can_stop_tool:
                        break

                    tool_code = extract_reflexive_python(cur_res.text)
                    if not tool_code:
                        break

                    used_reflexive_tool = True
                    last_code = tool_code
                    if has_interactive_io(tool_code):
                        sb = SandboxResult(False, "", "Código interactivo bloqueado en sandbox.", 0.0)
                    else:
                        ast_err = validate_sandbox_ast(tool_code)
                        sb = SandboxResult(False, "", ast_err, 0.0) if ast_err else self.sandbox.run(tool_code)

                    sb_ok, sb_out, sb_ms = sb.ok, sb.stdout, round(sb.elapsed_ms, 2)
                    yield {
                        "type": "tool",
                        "code": tool_code,
                        "stdout": sb_out[:600] if sb.ok else sb.stderr[:400],
                        "ok": sb.ok,
                        "ms": sb_ms,
                    }
                    tool_feedback = (
                        f"Salida real de <run_python> ({sb_ms:.2f} ms):\n{sb_out[:1200]}"
                        if sb.ok
                        else f"Error/bloqueo en <run_python>:\n{sb.stderr[:500]}"
                    )
                    asst_msg = {"role": "assistant", "content": cur_res.text}
                    fb_msg = {
                        "role": "user",
                        "content": (
                            f"{tool_feedback}\n\n"
                            + (
                                "Usa exactamente esta salida real para redactar tu respuesta final clara y directa "
                                "(sin repetir <run_python>)."
                                if rnd + 1 >= max_tool_rounds
                                else "Usa exactamente esta salida real para responder al usuario (o emite otro <run_python> solo si falta un cálculo)."
                            )
                        ),
                    }
                    round_msgs.extend([asst_msg, fb_msg])
                    appended_history.extend([asst_msg, fb_msg])
                    if sb_ok and sb_out:
                        self.memory.record_verified_tool(dec.domain, prompt, tool_code, sb_out, prof.model_id)
                    yield {"type": "replace_start"}

                assert first_res is not None and final_res is not None
                final_text = _RESIDUAL_TOOL_RE.sub("", final_res.text).strip() if used_reflexive_tool else final_res.text

                # Fast (<0.5 ms) AST syntax-ONLY guard on Python code blocks (NEVER executes code; skipped when tools disabled)
                if (
                    enable_tools
                    and final_res.finish_reason != "length"
                    and not final_res.aborted
                    and "```python" in final_text.lower()
                ):
                    py_code = extract_python_block(final_text)
                    if py_code:
                        try:
                            ast.parse(py_code)
                        except SyntaxError as syn_err:
                            rep = self.engine.chat_complete(
                                round_msgs
                                + [
                                    {"role": "assistant", "content": final_text},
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
                                abort_event=req_cancel,
                                id_slot=slot_id,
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

                # Record EXACT transcript sent to KV cache so Turn N+1 retains maximum cache hits
                if use_history and final_text.strip() and not final_res.aborted:
                    appended_history.append({"role": "assistant", "content": final_text})
                    self.memory.add_messages(
                        appended_history,
                        verified_tool_output=sb_out if sb_ok else "",
                        is_continue=is_continue,
                    )
                    seen_prompt_total = final_res.cached_tokens + final_res.prompt_tokens
                    if seen_prompt_total > 0:
                        self.memory.last_total_tokens = seen_prompt_total + final_res.predicted_tokens

                has_markup = any(
                    tag in final_text.lower()
                    for tag in ("```html", "```css", "```js", "<!doctype", "<svg", "http://", "https://")
                )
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
                    "thinking": first_res.thinking,
                    "code": last_code,
                    "used_reflexive_tool": used_reflexive_tool,
                    "sandbox_stdout": sb_out,
                    "sandbox_ok": sb_ok,
                    "sandbox_ms": sb_ms,
                    "tokens": total_pred_tokens,
                    "prompt_tokens": first_res.prompt_tokens or final_res.prompt_tokens,
                    "cached_tokens": max_cached_tokens,
                    "kv_hit_ratios": kv_ratios,
                    "ttft_ms": first_res.ttft_ms,
                    "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "decode_tps": final_res.decode_tps,
                    "mean_logprob": final_res.mean_logprob,
                    "min_logprob": final_res.min_logprob,
                    "digit_min_logprob": final_res.digit_min_logprob,
                    "confidence": conf,
                    "finish_reason": final_res.finish_reason,
                    "truncated": truncated,
                    "aborted": final_res.aborted,
                    "draft_n": total_draft_n,
                    "draft_acc": total_draft_acc,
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
        finally:
            with self._cancel_lock:
                self._active_cancels.discard(req_cancel)

    def close(self) -> None:
        self.idle.cancel()
        self.abort_active()
        with self.engine_lock:
            if self.engine is not None:
                self.engine.stop()
                self.engine = None
        self.sandbox.close()
        self.memory.close()
