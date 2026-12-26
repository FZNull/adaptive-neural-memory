"""Phase 9 Cross-Architecture Benchmark for ANM-v7 Universal Clean Core.

Tests ALL discovered model families identically through `anm/core/` (UniversalAgent):
  1. Qwen3.5-9B (Hybrid Gated-DeltaNet + DFlash2)
  2. DeepSeek-R1-0528-Qwen3-8B (Reasoning + DFlash2)
  3. GLM-4.7-Flash (Zhipu MLA + 30B-A3B Sparse MoE + --moe-cache-fit)
  4. Qwen3-30B-A3B (Sparse MoE + --moe-cache-fit WITH startup warmup)

Evaluates the exact real-world scenarios that exposed flaws in live user testing:
  - Bilingual exact arithmetic (`123+938 / 4`, `3829 * 7163 / 9 + 5`)
  - Bilingual code generation WITH visible code + live 0.2 ms sandbox verification
  - Quantitative Python compute (primes + Roofline)
  - Spanish deep architectural reasoning (adaptive thinking)
  - Multi-turn KV-cached follow-up on a ~4,500-token technical context
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from anm.core.agent import UniversalAgent
from anm.core.registry import discover_models

REAL_WORLD_PROBES: list[tuple[str, str]] = [
    ("T1_es_arith_prec", "cuantos es 123+938  / 4"),
    ("T2_es_arith_div", "cuanto es 3829 * 7163 / 9 + 5"),
    ("T3_es_code_rand", "crea un script en python y dame el codigo para generar cadenas aleatorias de 10 caracteres con letras y numeros"),
    ("T4_compute_primes", "Calcula la suma exacta de todos los numeros primos entre 1000 y 2000."),
    ("T5_es_chat_explain", "Explica en 3 puntos concretos por que la atencion lineal ayuda en contextos largos en GPUs de 8 GB."),
    ("T6_es_deep_reason", "Analiza criticamente los tradeoffs entre usar DFlash2 en un modelo 9B denso vs MoE hot-cache en un 30B sobre PCIe 3.0 x8."),
]

LONG_CONTEXT_DOC = "\n".join(
    f"class ServiceNode{i}:\n    port = {8000 + i}\n    vram_quota_mb = {128 + (i % 9) * 64}\n    region = '{['eu','us','ap'][i%3]}'\n"
    for i in range(140)
)


def _drain(gen) -> dict[str, Any]:
    rec: dict[str, Any] = {}
    for ev in gen:
        if ev.get("type") == "done":
            rec = ev["record"]
    return rec


def benchmark_model(root: Path, model_id: str) -> dict[str, Any]:
    try:
        agent = UniversalAgent(root, initial_model=model_id)
    except Exception as exc:
        return {"model_id": model_id, "status": "error", "error": str(exc)[:700]}

    try:
        st = agent.status()
        rows = []
        for pid, prompt in REAL_WORLD_PROBES:
            agent.memory.clear()
            rec = _drain(agent.stream_turn(prompt, use_history=False))
            ok_check: bool | None = None
            if pid == "T1_es_arith_prec":
                ok_check = "357.5" in rec["answer"]
            elif pid == "T2_es_arith_div":
                ok_check = "3047463.55" in rec["answer"]
            elif pid == "T3_es_code_rand":
                ok_check = ("```python" in rec["answer"]) and bool(rec.get("sandbox_ok")) and bool(rec.get("sandbox_stdout"))
            elif pid == "T4_compute_primes":
                # Exact sum of primes in [1000, 2000] = 200923
                ok_check = "200923" in rec["answer"]
            rows.append(
                {
                    "pid": pid,
                    "intent": rec["intent"],
                    "route_ms": rec["route_ms"],
                    "ttft_ms": rec["ttft_ms"],
                    "wall_ms": rec["wall_ms"],
                    "tokens": rec["tokens"],
                    "decode_tps": rec["decode_tps"],
                    "sandbox_ok": rec.get("sandbox_ok"),
                    "sandbox_ms": rec.get("sandbox_ms"),
                    "has_thinking": bool(rec.get("thinking")),
                    "ok_check": ok_check,
                    "vram_mib": rec.get("vram_mib"),
                    "answer_preview": rec["answer"][:160],
                }
            )

        # Multi-turn long-context KV cache reuse probe (turn 1 cold -> turn 2 warm follow-up!)
        agent.memory.clear()
        p_long1 = (
            f"Contexto de configuracion de nodos:\n{LONG_CONTEXT_DOC}\n\n"
            "Pregunta: Que `port` y `vram_quota_mb` tiene exactamente `ServiceNode97`? Responde en una linea."
        )
        r_l1 = _drain(agent.stream_turn(p_long1, force_thinking=False, use_history=True))
        r_l2 = _drain(
            agent.stream_turn(
                "Ahora dime que `port` y `region` tiene `ServiceNode42` en el mismo contexto. Responde en una linea.",
                force_thinking=False,
                use_history=True,
            )
        )
        long_probe = {
            "turn1_prompt_tokens": r_l1.get("prompt_tokens", 0),
            "turn1_ttft_ms": r_l1["ttft_ms"],
            "turn1_tps": r_l1["decode_tps"],
            "turn1_ok": ("8097" in r_l1["answer"]),
            "turn2_cached_tokens": r_l2.get("cached_tokens", 0),
            "turn2_ttft_ms": r_l2["ttft_ms"],
            "turn2_tps": r_l2["decode_tps"],
            "turn2_ok": ("8042" in r_l2["answer"]),
        }

        llm_rows = [r for r in rows if r["tokens"] > 0 and r["decode_tps"] > 0]
        avg_tps = round(sum(r["decode_tps"] for r in llm_rows) / max(len(llm_rows), 1), 2)
        peak_tps = round(max((r["decode_tps"] for r in llm_rows), default=0.0), 2)
        avg_ttft = round(sum(r["ttft_ms"] for r in llm_rows) / max(len(llm_rows), 1), 1)
        verified_rows = [r for r in rows if r["ok_check"] is not None]
        ver_ok = sum(1 for r in verified_rows if r["ok_check"])

        return {
            "model_id": model_id,
            "family": st["family"],
            "arch_kind": st["arch_kind"],
            "status": "ok",
            "startup_ms": st["startup_ms"],
            "warmup_ms": st["warmup_ms"],
            "vram_mib": st["vram_mib"],
            "free_vram_mib": st["free_vram_mib"],
            "verified_score": f"{ver_ok}/{len(verified_rows)}",
            "avg_decode_tps": avg_tps,
            "peak_decode_tps": peak_tps,
            "avg_ttft_ms": avg_ttft,
            "long_context_multiturn": long_probe,
            "probes": rows,
        }
    except Exception as exc:
        return {"model_id": model_id, "status": "error", "error": str(exc)[:700]}
    finally:
        agent.close()


def run_phase9_universal(root: Path) -> dict[str, Any]:
    available = discover_models(root)
    targets = [m for m in ("qwen35_9b", "deepseek_r1_8b", "glm47_flash", "qwen3_30b_moe") if m in available]
    results = []
    for mid in targets:
        print(f"=== BENCHMARKING [{mid}] ({available[mid].display_name}) ===", flush=True)
        r = benchmark_model(root, mid)
        print(
            f"  -> status={r['status']} vram={r.get('vram_mib')} avg_tps={r.get('avg_decode_tps')} "
            f"peak_tps={r.get('peak_decode_tps')} ttft={r.get('avg_ttft_ms')}ms "
            f"verified={r.get('verified_score')} long={r.get('long_context_multiturn')} err={str(r.get('error',''))[:140]}",
            flush=True,
        )
        results.append(r)

    out_dir = root / "results" / "phase9"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {"models_tested": targets, "results": results}
    (out_dir / "phase9_universal_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    run_phase9_universal(root)
    print("PHASE9_UNIVERSAL_DONE")
