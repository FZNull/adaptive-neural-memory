"""Phase 7 Brutal Speed Benchmark: Speculative Decoding (N-gram, Draft 0.5B/0.6B, DFlash)
+ Dynamic GPU Hot-Expert Cache (`--moe-cache-mib` / `--moe-cache-fit`) on RTX 4060 8 GB.

Measures empirically on real hardware:
- Exp 7.1: Breaking the 52 tok/s physical bandwidth wall on Qwen2.5-7B-Q4_K_M + 3 concurrent GGUF LoRAs:
    A) Baseline Light (Q8_0 KV, 4t, no speculation)
    B) Zero-VRAM Speculative (`ngram-cache` + dynamic lookup cache)
    C) Neural Speculative (`draft-simple` with Qwen2.5-Coder-0.5B-Q4_K_M, ~491 MB)
    D) Chained Hybrid (`ngram-cache,draft-simple` with Qwen2.5-Coder-0.5B-Q4_K_M)
    + Verifies exact `suite_12` accuracy & wall-clock time on the winning speculative mode!
- Exp 7.2: Turbocharging Qwen3-30B-A3B-Instruct-2507 (10.85 GB MoE) on 8 GB VRAM:
    A) Phase 3 Static Offload Baseline (`-ncmoe 32`, ~5.0 GB VRAM)
    B) Dynamic Hot-Expert VRAM Cache (`--moe-cache-fit` and `--cpu-moe --moe-cache-mib 3200 --moe-cache-cpu-share 0.4`)
    C) Static `-ncmoe 32` + `Qwen3-0.6B` Speculative (`draft-simple`)
    D) Static `-ncmoe 32` + `DFlash` Block-Diffusion Speculative (`draft-dflash`)
    E) Combined Best MoE Cache + Best Speculative
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from anm.cema_runtime import CemaOrchestrator, LORA_TRAINED_SYS_PROMPTS
from anm.engine import Domain, ExecutionEngine, PersistentMemory
from anm.llm_backend import LlamaServerBackend
from experiments.phase2_benchmark import PHASE2_PROBLEMS, answer_matches

# 6 representative problems from suite_12 (code, data, systems) for apples-to-apples speed comparison
SPEED_PROBES_7B = [p for p in PHASE2_PROBLEMS if p.pid in {
    "C1_balanced_parity",
    "C2_coin_change_dp",
    "C3_merge_intervals",
    "D1_csv_latency",
    "D2_json_revenue",
    "S2_lru_misses",
}]

# 3 realistic coding/systems prompts for 30B-A3B MoE throughput & acceptance testing
SPEED_PROBES_30B = [
    (
        "M_code_lru",
        "Write a complete, clean Python 3 implementation of an O(1) thread-safe LRU cache with TTL expiration "
        "using collections.OrderedDict and threading.Lock, including docstrings and a short self-test.",
    ),
    (
        "M_code_dijkstra",
        "Write a clean Python 3 Dijkstra shortest-path solver using heapq that reconstructs the full path, "
        "handles unreachable nodes gracefully, and runs a quick assertion test on a 7-node directed graph.",
    ),
    (
        "M_sys_roofline",
        "Write a Python 3 Roofline throughput calculator script for hybrid VRAM/RAM/SSD MoE inference that "
        "accepts active parameters, bits per weight, KV cache GB, and tier bandwidths, and prints a formatted table.",
    ),
]


def _run_7b_probe_config(
    name: str,
    server_bin: Path,
    model_7b: Path,
    lora_files: list[Path],
    domain_to_id: dict[Domain, int],
    spec_kwargs: dict[str, Any],
) -> dict[str, Any]:
    ex = ExecutionEngine(timeout_s=6.0)
    try:
        with LlamaServerBackend(
            server_bin,
            model_7b,
            n_gpu_layers=99,
            ctx_size=4096,
            threads=4,
            cache_type_k="q8_0",
            cache_type_v="q8_0",
            ubatch_size=256,
            lora_paths=lora_files,
            lora_init_without_apply=True,
            **spec_kwargs,
        ) as llm:
            vram_mib = llm.vram_used_mib
            startup_ms = round(llm.startup_ms, 1)

            # Warmup 1 short call to populate CUDA graphs / lookup tables
            llm.raw_complete("def add(a, b):\n    return ", max_tokens=24, temperature=0.0)

            rows = []
            tot_tok = 0
            tot_pred_ms = 0.0
            tot_wall_ms = 0.0
            tot_draft_n = 0
            tot_draft_acc = 0
            correct = 0

            for prob in SPEED_PROBES_7B:
                dom: Domain = prob.category  # type: ignore[assignment]
                aid = domain_to_id[dom]
                lora_spec = [{"id": i, "scale": 1.0 if i == aid else 0.0} for i in (0, 1, 2)]
                sys_p = LORA_TRAINED_SYS_PROMPTS[dom]
                res = llm.chat_complete(
                    messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": prob.prompt}],
                    max_tokens=512,
                    temperature=0.0,
                    cache_prompt=True,
                    lora=lora_spec,
                )
                from anm.cema_runtime import parse_structured_code

                _, code = parse_structured_code(res.text)
                pred = ""
                if code:
                    run = ex.run_python(code)
                    if run.ok and run.stdout:
                        lines = [ln.strip() for ln in run.stdout.splitlines() if ln.strip()]
                        pred = lines[-1] if lines else ""
                ok = answer_matches(pred, prob.expected, prob.tol)
                if ok:
                    correct += 1
                tot_tok += res.predicted_tokens
                tot_pred_ms += res.predicted_ms
                tot_wall_ms += res.wall_ms
                tot_draft_n += res.draft_n
                tot_draft_acc += res.draft_n_accepted
                rows.append(
                    {
                        "pid": prob.pid,
                        "ok": ok,
                        "tokens": res.predicted_tokens,
                        "decode_tps": round(res.decode_tps, 2),
                        "wall_ms": round(res.wall_ms, 1),
                        "draft_n": res.draft_n,
                        "draft_acc": res.draft_n_accepted,
                    }
                )

            agg_tps = round(tot_tok / (tot_pred_ms / 1000.0), 2) if tot_pred_ms > 0 else 0.0
            e2e_tps = round(tot_tok / (tot_wall_ms / 1000.0), 2) if tot_wall_ms > 0 else 0.0
            acc_pct = round(100.0 * tot_draft_acc / tot_draft_n, 1) if tot_draft_n > 0 else None
            return {
                "config": name,
                "status": "ok",
                "startup_ms": startup_ms,
                "vram_used_mib": vram_mib,
                "free_vram_mib": (8188 - vram_mib) if vram_mib else None,
                "correct": f"{correct}/{len(SPEED_PROBES_7B)}",
                "total_tokens": tot_tok,
                "total_wall_s": round(tot_wall_ms / 1000.0, 2),
                "agg_decode_tps": agg_tps,
                "e2e_tps": e2e_tps,
                "draft_n": tot_draft_n,
                "draft_accepted": tot_draft_acc,
                "draft_acceptance_pct": acc_pct,
                "per_probe": rows,
            }
    except Exception as exc:
        return {"config": name, "status": "error", "error": str(exc)[:600]}


def _run_30b_probe_config(
    name: str,
    server_bin: Path,
    model_30b: Path,
    extra_kwargs: dict[str, Any],
) -> dict[str, Any]:
    try:
        with LlamaServerBackend(
            server_bin,
            model_30b,
            n_gpu_layers=99,
            ctx_size=3072,
            threads=4,
            cache_type_k="q8_0",
            cache_type_v="q8_0",
            ubatch_size=256,
            **extra_kwargs,
        ) as llm:
            vram_mib = llm.vram_used_mib
            startup_ms = round(llm.startup_ms, 1)

            # Warmup to populate dynamic MoE hot-expert cache before timing!
            llm.chat_complete(
                messages=[{"role": "user", "content": "Write a 5-line Python function implementing binary search."}],
                max_tokens=96,
                temperature=0.0,
            )

            rows = []
            tot_tok = 0
            tot_pred_ms = 0.0
            tot_wall_ms = 0.0
            tot_draft_n = 0
            tot_draft_acc = 0

            for pid, prompt in SPEED_PROBES_30B:
                res = llm.chat_complete(
                    messages=[
                        {"role": "system", "content": "You are a concise, expert Python systems engineer. Output clean code."},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=256,
                    temperature=0.0,
                    cache_prompt=True,
                )
                tot_tok += res.predicted_tokens
                tot_pred_ms += res.predicted_ms
                tot_wall_ms += res.wall_ms
                tot_draft_n += res.draft_n
                tot_draft_acc += res.draft_n_accepted
                rows.append(
                    {
                        "pid": pid,
                        "tokens": res.predicted_tokens,
                        "decode_tps": round(res.decode_tps, 2),
                        "wall_ms": round(res.wall_ms, 1),
                        "draft_n": res.draft_n,
                        "draft_acc": res.draft_n_accepted,
                    }
                )

            agg_tps = round(tot_tok / (tot_pred_ms / 1000.0), 2) if tot_pred_ms > 0 else 0.0
            e2e_tps = round(tot_tok / (tot_wall_ms / 1000.0), 2) if tot_wall_ms > 0 else 0.0
            acc_pct = round(100.0 * tot_draft_acc / tot_draft_n, 1) if tot_draft_n > 0 else None
            return {
                "config": name,
                "status": "ok",
                "startup_ms": startup_ms,
                "vram_used_mib": vram_mib,
                "free_vram_mib": (8188 - vram_mib) if vram_mib else None,
                "total_tokens": tot_tok,
                "total_wall_s": round(tot_wall_ms / 1000.0, 2),
                "agg_decode_tps": agg_tps,
                "e2e_tps": e2e_tps,
                "draft_n": tot_draft_n,
                "draft_accepted": tot_draft_acc,
                "draft_acceptance_pct": acc_pct,
                "per_probe": rows,
            }
    except Exception as exc:
        return {"config": name, "status": "error", "error": str(exc)[:600]}


def run_phase7_speed_suite(root: Path) -> dict[str, Any]:
    server_bin = root / "bin" / "llama-cpp" / "llama-server.exe"
    model_7b = root / "models" / "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    model_30b = root / "models" / "Qwen3-30B-A3B-Instruct-2507-UD-IQ2_M.gguf"
    draft_7b = root / "models" / "drafts" / "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf"
    draft_30b_q06 = root / "models" / "drafts" / "Qwen3-0.6B-Q4_K_M.gguf"
    draft_30b_dflash = root / "models" / "drafts" / "Qwen3-Coder-30B-A3B-DFlash-Q4_K_M.gguf"

    lora_dir = root / "models" / "loras"
    lora_files = [
        lora_dir / "anm_roofline_star_r16.gguf",
        lora_dir / "anm_code_star_r8.gguf",
        lora_dir / "anm_data_star_r8.gguf",
    ]
    domain_to_id: dict[Domain, int] = {"systems": 0, "code": 1, "data": 2}
    res_dir = root / "results" / "phase7"
    res_dir.mkdir(parents=True, exist_ok=True)
    lcd_path = res_dir / "ngram_lookup.bin"
    if lcd_path.exists():
        lcd_path.unlink()

    print("=== EXP 7.1: Qwen2.5-7B + 3 LoRAs Speculative Decoding Sweep ===", flush=True)
    configs_7b: list[tuple[str, dict[str, Any]]] = [
        ("7B_baseline_no_spec", {}),
        ("7B_ngram_cache_0MB", {"spec_type": "ngram-cache", "lookup_cache_dynamic": lcd_path}),
        (
            "7B_draft_coder05b_n8",
            {
                "spec_type": "draft-simple",
                "draft_model_path": draft_7b,
                "draft_n_max": 8,
                "draft_ngl": 99,
                "draft_p_min": 0.4,
            },
        ),
        (
            "7B_hybrid_ngram_plus_coder05b_n10",
            {
                "spec_type": "ngram-cache,draft-simple",
                "draft_model_path": draft_7b,
                "draft_n_max": 10,
                "draft_ngl": 99,
                "draft_p_min": 0.4,
                "lookup_cache_dynamic": lcd_path,
            },
        ),
    ]
    exp71_rows = []
    for cname, skw in configs_7b:
        r = _run_7b_probe_config(cname, server_bin, model_7b, lora_files, domain_to_id, skw)
        print(
            f"  [{cname}] status={r['status']} tps={r.get('agg_decode_tps')} vram={r.get('vram_used_mib')} "
            f"acc={r.get('draft_acceptance_pct')} ok={r.get('correct')}",
            flush=True,
        )
        exp71_rows.append(r)

    # Run full suite_12 on the fastest working 7B speculative config to prove lossless 12/12 + wall speedup!
    ok_7b = [r for r in exp71_rows if r["status"] == "ok"]
    best_7b_cfg = max(ok_7b, key=lambda r: r["agg_decode_tps"])
    best_7b_kw = dict(configs_7b)[best_7b_cfg["config"]]

    print(f"=== EXP 7.1b: Full suite_12 Lossless Check on Winner ({best_7b_cfg['config']}) ===", flush=True)
    db_path = res_dir / "phase7_suite12_mem.sqlite"
    if db_path.exists():
        db_path.unlink()
    mem = PersistentMemory(db_path)
    s12_rows = []
    try:
        with LlamaServerBackend(
            server_bin,
            model_7b,
            n_gpu_layers=99,
            ctx_size=4096,
            threads=4,
            cache_type_k="q8_0",
            cache_type_v="q8_0",
            ubatch_size=256,
            lora_paths=lora_files,
            lora_init_without_apply=True,
            **best_7b_kw,
        ) as llm_win:
            win_vram = llm_win.vram_used_mib
            orch = CemaOrchestrator(llm_win, mem, deep_llm=None, max_repairs=2, lora_domain_ids=domain_to_id)
            t0 = time.perf_counter()
            for prob in PHASE2_PROBLEMS:
                tr = orch.solve(prob.pid, prob.prompt, force_audit=False, allow_deep_escalation=False)
                ok = answer_matches(tr.final_answer, prob.expected, prob.tol)
                s12_rows.append(
                    {
                        "pid": prob.pid,
                        "expected": prob.expected,
                        "final_answer": tr.final_answer,
                        "correct": ok,
                        "wall_ms": tr.total_wall_ms,
                        "tokens": tr.total_predicted_tokens,
                        "decode_tps": tr.avg_decode_tps,
                    }
                )
            s12_wall_s = round(time.perf_counter() - t0, 2)
    finally:
        mem.close()

    exp71_suite12 = {
        "winner_config": best_7b_cfg["config"],
        "vram_used_mib": win_vram,
        "free_vram_mib": (8188 - win_vram) if win_vram else None,
        "correct": sum(r["correct"] for r in s12_rows),
        "total": len(s12_rows),
        "accuracy_pct": round(100.0 * sum(r["correct"] for r in s12_rows) / len(s12_rows), 1),
        "wall_s": s12_wall_s,
        "avg_decode_tps": round(sum(r["decode_tps"] for r in s12_rows) / len(s12_rows), 2),
        "per_problem": s12_rows,
    }
    print(
        f"  [suite_12 winner] {exp71_suite12['correct']}/12 in {s12_wall_s}s @ {exp71_suite12['avg_decode_tps']} tok/s "
        f"(VRAM={win_vram} MiB)",
        flush=True,
    )

    print("=== EXP 7.2: Qwen3-30B-A3B MoE Dynamic Hot-Cache + Speculative (0.6B & DFlash) ===", flush=True)
    configs_30b: list[tuple[str, dict[str, Any]]] = [
        ("30B_static_ncmoe32_baseline", {"n_cpu_moe": 32}),
        ("30B_moe_cache_3200MiB_share04", {"cpu_moe": True, "moe_cache_mib": 3200, "moe_cache_cpu_share": 0.4}),
        ("30B_moe_cache_fit_auto", {"moe_cache_fit": True}),
        (
            "30B_ncmoe32_plus_qwen3_06b_draft",
            {
                "n_cpu_moe": 32,
                "spec_type": "draft-simple",
                "draft_model_path": draft_30b_q06,
                "draft_n_max": 6,
                "draft_ngl": 99,
                "draft_p_min": 0.4,
            },
        ),
        (
            "30B_ncmoe32_plus_dflash",
            {
                "n_cpu_moe": 32,
                "spec_type": "draft-dflash",
                "draft_model_path": draft_30b_dflash,
                "draft_n_max": 8,
                "draft_ngl": 99,
            },
        ),
        (
            "30B_moe_cache_3000MiB_plus_qwen3_06b",
            {
                "cpu_moe": True,
                "moe_cache_mib": 3000,
                "moe_cache_cpu_share": 0.4,
                "spec_type": "draft-simple",
                "draft_model_path": draft_30b_q06,
                "draft_n_max": 6,
                "draft_ngl": 99,
                "draft_p_min": 0.4,
            },
        ),
    ]
    exp72_rows = []
    for cname, kw in configs_30b:
        r = _run_30b_probe_config(cname, server_bin, model_30b, kw)
        print(
            f"  [{cname}] status={r['status']} tps={r.get('agg_decode_tps')} vram={r.get('vram_used_mib')} "
            f"acc={r.get('draft_acceptance_pct')} err={str(r.get('error',''))[:120]}",
            flush=True,
        )
        exp72_rows.append(r)

    report = {
        "exp_7_1_7b_speculative_sweep": exp71_rows,
        "exp_7_1b_suite12_lossless_turbo": exp71_suite12,
        "exp_7_2_30b_moe_cache_and_speculative": exp72_rows,
    }
    (res_dir / "phase7_speed_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out = run_phase7_speed_suite(root)
    print(json.dumps(out, indent=2))
