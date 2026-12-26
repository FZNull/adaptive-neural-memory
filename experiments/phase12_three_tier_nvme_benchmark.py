"""Phase 12 — Quality Scaling (`IQ2_M` vs `IQ3_XXS`) & True 3-Tier `NVMe → RAM → VRAM` Proof (`Q4_K_M` 18.56 GB).

Answers the original Phase 1 research question on RTX 4060 8 GB + 16 GB DDR4 + NVMe:
  Can a 18.56 GB Q4_K_M 30B model — larger than BOTH 8 GB VRAM (2.3x) AND 16 GB system RAM (1.17x) —
  run at practical interactive speed via NVMe mmap + VRAM Hot-Expert Cache + Session Priming + Top-6,
  and how much real factual/reasoning quality is gained from 2.7 bpw (IQ2_M) -> 3.3 bpw (IQ3_XXS) -> 4.85 bpw (Q4_K_M)?
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from anm.core.backend import UniversalEngine, query_vram_status
from anm.core.registry import ModelProfile, discover_models
from anm.core.sandbox import PersistentSandbox
from experiments.phase10_extreme_moe import SPEED_PROBES_30B, _check_pure_answer

# Hard Spanish factual + multi-step reasoning probes to differentiate quantization intelligence cleanly (0 shortcuts!)
HARD_QUALITY_PROBES: list[tuple[str, str]] = [
    (
        "H1_ecuador_2000",
        "Responde en español en máximo 3 líneas: ¿qué moneda reemplazó al sucre en Ecuador en enero del año 2000 "
        "y quién era el presidente que anunció esa medida tras el feriado bancario de 1999?",
    ),
    (
        "H2_logic_knights",
        "En una isla, los caballeros siempre dicen la verdad y los bribones siempre mienten. "
        "A dice: 'Al menos uno de nosotros dos es bribón'. ¿Qué es A y qué es B? Razona en 3 líneas y concluye claramente.",
    ),
    (
        "H3_roofline_physics",
        "Una GPU tiene 272 GB/s de ancho de banda VRAM y ejecuta un modelo denso de 8B en Q4 (4.5 GB de pesos). "
        "Calcula el techo teórico de tokens/s en decode (batch=1) con 1 decimal.",
    ),
    (
        "H4_py_topo_sort",
        "Write a clean Python 3 script implementing Kahn's topological sort for DAG "
        "0->1, 0->2, 1->3, 2->3, 3->4, 2->4 with nodes 0..4, choosing the smallest available node first (heapq), "
        "and print ONLY the comma-separated order (e.g. 0,1,2,3,4) on the last line.",
    ),
]


def _check_hard_probe(pid: str, text: str, sb: PersistentSandbox) -> bool:
    tl = text.lower()
    if pid == "H1_ecuador_2000":
        return ("dólar" in tl or "dolar" in tl) and ("mahuad" in tl)
    if pid == "H2_logic_knights":
        return ("a es caballero" in tl or "a: caballero" in tl or "a es un caballero" in tl) and (
            "b es brib" in tl or "b: brib" in tl or "b es un brib" in tl
        )
    if pid == "H3_roofline_physics":
        return any(tok in tl for tok in ("60.4", "60,4", "60.44", "60,44"))
    if pid == "H4_py_topo_sort":
        from anm.core.sandbox import extract_python_block

        code = extract_python_block(text)
        if not code:
            return False
        r = sb.run(code)
        if not (r.ok and r.stdout):
            return False
        last = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()][-1].replace(" ", "")
        return last == "0,1,2,3,4"
    return False


def _eval_tier(label: str, tier_desc: str, server_bin: Path, prof: ModelProfile, sb: PersistentSandbox) -> dict[str, Any]:
    sz_gb = round(prof.model_path.stat().st_size / 1e9, 2)
    try:
        t_boot = time.perf_counter()
        with UniversalEngine(server_bin, prof) as eng:
            boot_total_s = round(time.perf_counter() - t_boot, 2)
            # 1. Core 6 pure probes
            p_rows = []
            p_ok = 0
            tot_wall = 0.0
            for pid, prompt in SPEED_PROBES_30B:
                res = eng.chat_complete(
                    [
                        {"role": "system", "content": "You are an exact, concise senior engineer. Follow instructions strictly."},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=512,
                    temperature=0.0,
                    logprobs=False,
                )
                ok = _check_pure_answer(pid, res.text, sb)
                if ok:
                    p_ok += 1
                tot_wall += res.wall_ms
                p_rows.append({"pid": pid, "ok": ok, "tokens": res.predicted_tokens, "tps": res.decode_tps, "ttft_ms": res.ttft_ms})

            # 2. Hard quality probes (H1-H4)
            h_rows = []
            h_ok = 0
            for pid, prompt in HARD_QUALITY_PROBES:
                res = eng.chat_complete(
                    [
                        {"role": "system", "content": "Eres un investigador riguroso y conciso. Responde con exactitud."},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=512,
                    temperature=0.0,
                    logprobs=False,
                )
                ok = _check_hard_probe(pid, res.text, sb)
                if ok:
                    h_ok += 1
                h_rows.append({"pid": pid, "ok": ok, "tokens": res.predicted_tokens, "tps": res.decode_tps, "ttft_ms": res.ttft_ms, "preview": res.text[:140]})

            v_used, v_free = query_vram_status()
            all_tps = [r["tps"] for r in p_rows if r["tps"] > 0]
            code_tps = [r["tps"] for r in p_rows[:3] if r["tps"] > 0]
            prose_tps = [r["tps"] for r in p_rows[3:] if r["tps"] > 0]
            warm_tps = [r["tps"] for r in p_rows[1:] + h_rows if r["tps"] > 0]
            tot_pass = p_ok + h_ok
            tot_n = len(SPEED_PROBES_30B) + len(HARD_QUALITY_PROBES)
            return {
                "label": label,
                "tier_desc": tier_desc,
                "size_gb": sz_gb,
                "status": "ok",
                "startup_ms": eng.startup_ms,
                "warmup_ms": eng.warmup_ms,
                "boot_plus_priming_s": boot_total_s,
                "effective_moe_cache_mib": eng.effective_moe_cache_mib,
                "vram_mib": max(eng.vram_used_mib, v_used),
                "free_vram_mib": v_free,
                "core6_score": f"{p_ok}/6",
                "hard4_score": f"{h_ok}/4",
                "total10_score": f"{tot_pass}/{tot_n}",
                "total10_pct": round(100.0 * tot_pass / tot_n, 1),
                "avg_tps": round(sum(all_tps) / max(len(all_tps), 1), 2),
                "code_avg_tps": round(sum(code_tps) / max(len(code_tps), 1), 2),
                "prose_avg_tps": round(sum(prose_tps) / max(len(prose_tps), 1), 2),
                "warm_avg_tps": round(sum(warm_tps) / max(len(warm_tps), 1), 2),
                "peak_tps": round(max([r["tps"] for r in p_rows + h_rows], default=0.0), 2),
                "turn1_tps": p_rows[0]["tps"],
                "total_wall_s": round(tot_wall / 1000.0, 2),
                "core_probes": p_rows,
                "hard_probes": h_rows,
            }
    except Exception as exc:
        return {"label": label, "tier_desc": tier_desc, "size_gb": sz_gb, "status": "error", "error": str(exc)[:600]}


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    server_bin = root / "bin" / "llama-cpp" / "llama-server.exe"
    out_path = root / "results" / "phase12" / "phase12_three_tier_nvme.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    profs = discover_models(root)
    sb = PersistentSandbox(timeout_s=5.0)
    runs: list[tuple[str, str, ModelProfile]] = []

    if "qwen3_30b_moe" in profs:
        runs.append(
            (
                "Qwen3_30B_IQ2_M_10.8GB",
                "2-Tier (RAM→VRAM)",
                replace(profs["qwen3_30b_moe"], ctx_size=16384, moe_cache_mib=4600, load_mode="mmap"),
            )
        )
    if "qwen3_30b_iq3" in profs:
        runs.append(
            (
                "Qwen3_30B_IQ3_XXS_12.9GB",
                "2.5-Tier (RAM Ceiling→VRAM)",
                replace(profs["qwen3_30b_iq3"], ctx_size=16384, moe_cache_mib=4600, load_mode="mmap"),
            )
        )
    if "qwen3_30b_q4_nvme" in profs:
        runs.append(
            (
                "Qwen3_30B_Q4_K_M_18.6GB",
                "3-Tier (NVMe→RAM→VRAM)",
                replace(profs["qwen3_30b_q4_nvme"], ctx_size=16384, moe_cache_mib=4600, load_mode="mmap"),
            )
        )

    out_rows = []
    try:
        print("=== PHASE 12: QUANTIZATION SCALING & TRUE 3-TIER NVMe→RAM→VRAM PROOF (10.8 → 18.6 GB) ===", flush=True)
        for lbl, tdesc, prof in runs:
            r = _eval_tier(lbl, tdesc, server_bin, prof, sb)
            out_rows.append(r)
            print(
                f"  [{lbl}] ({r.get('size_gb')}GB, {tdesc}) status={r.get('status')} "
                f"avg={r.get('avg_tps')} warm={r.get('warm_avg_tps')} peak={r.get('peak_tps')} "
                f"vram={r.get('vram_mib')}MiB score10={r.get('total10_score')} (core={r.get('core6_score')}, hard={r.get('hard4_score')})",
                flush=True,
            )
            if r.get("status") != "ok":
                print(f"    ERR: {r.get('error', '')[:300]}", flush=True)

        out_path.write_text(json.dumps({"phase12_three_tier_nvme": out_rows}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved -> {out_path}", flush=True)
    finally:
        sb.close()


if __name__ == "__main__":
    main()
