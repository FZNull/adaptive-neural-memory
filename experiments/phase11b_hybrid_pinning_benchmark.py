"""Phase 11B — Hybrid Layer-Pinning (`-ncmoe` / Bookend `-ot`) + Firefox-Safe Live-VRAM Auto-Sizing Benchmark.

Tests on RTX 4060 8 GB (even while Firefox/video is open via `UniversalEngine._compute_safe_moe_cache_mib()`):
1. All-Dynamic Hot-Cache (`--cpu-moe` + auto-sized `moe_cache_mib`) at 32K ctx (`Top-6`)
2. Tail-Layer Hybrid Pinning (`-ncmoe 42`, pinning last 6 MoE layers in VRAM + dynamic hot-cache on 0..41)
3. Tail-Layer Hybrid Pinning (`-ncmoe 38`, pinning last 10 MoE layers in VRAM + dynamic hot-cache on 0..37)
4. Bookend Entropy Pinning (`-ot blk.(0|1|2|45|46|47).ffn_.*_exps.weight=CUDA0` + `--cpu-moe` + hot-cache)
5. Qwen3-Coder-30B 32K (`Top-6` + Gated `DFlash p=0.55`, `ub=64`) with Live-VRAM Auto-Sizing verification.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from anm.core.backend import UniversalEngine, query_vram_status
from anm.core.registry import ModelProfile, discover_models
from anm.core.sandbox import PersistentSandbox
from experiments.phase10_extreme_moe import SPEED_PROBES_30B, _check_pure_answer


def _run_cfg(label: str, server_bin: Path, prof: ModelProfile, sb: PersistentSandbox) -> dict[str, Any]:
    pre_used, pre_free = query_vram_status()
    try:
        with UniversalEngine(server_bin, prof) as eng:
            rows = []
            passed = 0
            tot_wall = 0.0
            tot_dn, tot_da = 0, 0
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
                    passed += 1
                tot_wall += res.wall_ms
                tot_dn += res.draft_n
                tot_da += res.draft_accepted
                rows.append({"pid": pid, "ok": ok, "tokens": res.predicted_tokens, "tps": res.decode_tps, "ttft_ms": res.ttft_ms})
            v_used, v_free = query_vram_status()
            code_tps = [r["tps"] for r in rows[:3] if r["tps"] > 0]
            prose_tps = [r["tps"] for r in rows[3:] if r["tps"] > 0]
            all_tps = [r["tps"] for r in rows if r["tps"] > 0]
            return {
                "label": label,
                "status": "ok",
                "pre_free_vram_mib": pre_free,
                "pre_used_vram_mib": pre_used,
                "effective_moe_cache_mib": eng.effective_moe_cache_mib,
                "vram_mib": max(eng.vram_used_mib, v_used),
                "free_vram_mib": v_free,
                "pure_score": f"{passed}/{len(SPEED_PROBES_30B)}",
                "pure_pct": round(100.0 * passed / len(SPEED_PROBES_30B), 1),
                "avg_tps": round(sum(all_tps) / max(len(all_tps), 1), 2),
                "code_avg_tps": round(sum(code_tps) / max(len(code_tps), 1), 2),
                "prose_avg_tps": round(sum(prose_tps) / max(len(prose_tps), 1), 2),
                "peak_tps": round(max(all_tps, default=0.0), 2),
                "total_wall_s": round(tot_wall / 1000.0, 2),
                "draft_acc_pct": round(100.0 * tot_da / tot_dn, 1) if tot_dn > 0 else None,
                "probes": rows,
            }
    except Exception as exc:
        return {"label": label, "status": "error", "error": str(exc)[:600]}


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    server_bin = root / "bin" / "llama-cpp" / "llama-server.exe"
    out_path = root / "results" / "phase11" / "phase11b_hybrid_pinning.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    profs = discover_models(root)
    q30 = profs["qwen3_30b_moe"]
    coder = profs["qwen3_coder_30b"]
    sb = PersistentSandbox(timeout_s=5.0)
    results: list[dict[str, Any]] = []

    configs = [
        ("30B_32K_all_dynamic_autosize", replace(q30, ctx_size=32768, cpu_moe=True, n_cpu_moe=None, moe_cache_mib=4600)),
        ("30B_32K_hybrid_ncmoe42_pin6", replace(q30, ctx_size=32768, cpu_moe=False, n_cpu_moe=42, moe_cache_mib=3300)),
        ("30B_32K_hybrid_ncmoe38_pin10", replace(q30, ctx_size=32768, cpu_moe=False, n_cpu_moe=38, moe_cache_mib=2500)),
        (
            "30B_32K_bookend_ot_pin6",
            replace(
                q30,
                ctx_size=32768,
                cpu_moe=True,
                n_cpu_moe=None,
                override_tensors=(r"blk\.(0|1|2|45|46|47)\.ffn_.*_exps\.weight=CUDA0",),
                moe_cache_mib=3100,
            ),
        ),
        ("Coder30B_32K_autosize_DFlash_p055", replace(coder, ctx_size=32768, moe_cache_mib=4400)),
    ]

    try:
        print("=== PHASE 11B: HYBRID LAYER PINNING (`-ncmoe` / `-ot`) + LIVE-VRAM AUTO-SIZING ===", flush=True)
        for lbl, prof in configs:
            r = _run_cfg(lbl, server_bin, prof, sb)
            results.append(r)
            print(
                f"  [{lbl}] status={r.get('status')} eff_cache={r.get('effective_moe_cache_mib')}MiB "
                f"avg={r.get('avg_tps')} code={r.get('code_avg_tps')} prose={r.get('prose_avg_tps')} "
                f"peak={r.get('peak_tps')} vram={r.get('vram_mib')}MiB (free={r.get('free_vram_mib')}) "
                f"score={r.get('pure_score')}",
                flush=True,
            )
            if r.get("status") != "ok":
                print(f"    ERR: {r.get('error', '')[:260]}", flush=True)

        out_path.write_text(json.dumps({"phase11b_hybrid_pinning": results}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved -> {out_path}", flush=True)
    finally:
        sb.close()


if __name__ == "__main__":
    main()
