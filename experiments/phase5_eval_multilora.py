"""Phase 5 Multi-LoRA Live Evaluation & Regression Gate.

Loads ALL 3 trained GGUF LoRA specialists simultaneously into a single llama-server.exe
instance on the RTX 4060:
  - id=0: anm_roofline_star_r16.gguf (`systems`, 19.26 MiB)
  - id=1: anm_code_star_r8.gguf (`code`, ~9.6 MiB)
  - id=2: anm_data_star_r8.gguf (`data`, ~9.6 MiB)

Evaluates:
1. Total VRAM overhead & sub-millisecond isolated hot-swap latency across all 3 specialists.
2. Strict 1-shot `pass@1` across ALL 28 unseen holdout problems (`12 systems` + `8 code` + `8 data`)
   comparing Frozen Base (`scale=0`) vs Isolated Multi-LoRA (`Core1TokenRouter` -> domain LoRA).
3. Full 12-problem Phase 2 benchmark suite with ANM-v3 Multi-LoRA + Physical Invariants + Selective Audit
   (checking if we now reach 12/12 = 100% with 0% STaR poison!).
4. Multi-LoRA Composition (`LoRA-Flow` 0.5 + 0.5 blend) on 2 cross-domain composite tasks.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from anm.cema_runtime import CemaOrchestrator, parse_structured_code
from anm.engine import Domain, ExecutionEngine, PersistentMemory
from anm.llm_backend import LlamaServerBackend
from experiments.phase2_benchmark import PHASE2_PROBLEMS, answer_matches
from experiments.phase3_benchmark import Core1TokenRouter
from experiments.phase4_star_dataset import build_phase4_splits
from experiments.phase5_multilora import build_phase5_datasets

DOMAIN_SYS_PROMPTS: dict[str, str] = {
    "systems": (
        "You are ANM-v2, a precise local technical intelligence engine. "
        "Active Specialist: SYSTEMS & ROOFLINE ENGINEERING. "
        "Write concise, exact Python 3 stdlib code verifying all units (bits/8->bytes, GB, 1/s, KV cache in VRAM) "
        "inside a single ```python``` block printing ONLY the final answer on the last line."
    ),
    "code": (
        "You are ANM-v2, a precise local technical intelligence engine. "
        "Active Specialist: CODING & ALGORITHMS. Write clean, exact Python 3 stdlib code "
        "inside a single ```python``` block printing ONLY the final answer on the last line."
    ),
    "data": (
        "You are ANM-v2, a precise local technical intelligence engine. "
        "Active Specialist: DATA & STATISTICS. Parse CSV/JSON or compute exact statistics with Python 3 stdlib "
        "inside a single ```python``` block printing ONLY the final answer on the last line."
    ),
    "math": (
        "You are ANM-v2, a precise local technical intelligence engine. "
        "Write a single concise ```python``` script using only Python 3 stdlib that prints ONLY the final answer."
    ),
    "general": (
        "You are ANM-v2, a precise local technical intelligence engine. "
        "Write a single concise ```python``` script using only Python 3 stdlib that prints ONLY the final answer."
    ),
}

# 2 Cross-domain composite tasks combining Data/CSV parsing + Systems Roofline/LRU logic
COMPOSITE_TASKS = [
    (
        "COMP_1_csv_roofline",
        (
            "Parse this CSV of 3 quantized MoE candidates and compute the exact decode tok/s of the FASTEST candidate "
            "(rounded to 2 decimals) assuming 30% of active weights + kv_gb reside in VRAM (212 GB/s) and 70% in CPU RAM "
            "(37 GB/s, dequant eff 0.82):\n"
            "model,active_b,bpw,kv_gb\n"
            "mA,6.0,4.85,1.07\n"
            "mB,3.3,3.45,0.40\n"
            "mC,4.5,4.50,0.65"
        ),
        "27.22",
        0.05,
    ),
    (
        "COMP_2_json_lru_cost",
        (
            "Given this JSON workload of shard accesses and slot capacity, simulate an initially empty LRU cache and "
            "compute the total SSD read cost in MB (integer) assuming every cache miss reads shard_mb from NVMe:\n"
            '{"capacity": 3, "shard_mb": 64, "accesses": ["A","B","C","A","D","B","E","A","C","D"]}'
        ),
        "576",
        1e-2,
    ),
]


def _iso_lora(active_id: int | None) -> list[dict]:
    return [{"id": i, "scale": 1.0 if i == active_id else 0.0} for i in (0, 1, 2)]


def _eval_holdout_item(
    llm: LlamaServerBackend,
    ex: ExecutionEngine,
    prompt: str,
    sys_prompt: str,
    lora_spec: list[dict],
    expected: str,
    tol: float,
) -> dict:
    res = llm.chat_complete(
        messages=[{"role": "system", "content": sys_prompt}, {"role": "user", "content": prompt}],
        max_tokens=640,
        temperature=0.0,
        cache_prompt=True,
        lora=lora_spec,
    )
    _, code = parse_structured_code(res.text)
    pred, exec_ok = "", False
    if code:
        run = ex.run_python(code)
        if run.ok and run.stdout:
            lines = [ln.strip() for ln in run.stdout.splitlines() if ln.strip()]
            pred = lines[-1] if lines else ""
            exec_ok = bool(pred)
    ok = exec_ok and answer_matches(pred, expected, tol)
    return {
        "expected": expected,
        "predicted": pred,
        "correct": ok,
        "tokens": res.predicted_tokens,
        "decode_tps": round(res.decode_tps, 2),
    }


def run_phase5_evaluation(root: Path) -> dict:
    server_bin = root / "bin" / "llama-cpp" / "llama-server.exe"
    model_7b = root / "models" / "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    lora_dir = root / "models" / "loras"
    lora_files = [
        lora_dir / "anm_roofline_star_r16.gguf",  # id=0 -> systems
        lora_dir / "anm_code_star_r8.gguf",       # id=1 -> code
        lora_dir / "anm_data_star_r8.gguf",       # id=2 -> data
    ]
    domain_to_id: dict[Domain, int] = {"systems": 0, "code": 1, "data": 2}
    ex = ExecutionEngine(timeout_s=6.0)

    # Measure baseline VRAM without LoRAs vs with ALL 3 trained LoRAs concurrently loaded!
    with LlamaServerBackend(server_bin, model_7b, n_gpu_layers=99, ctx_size=4096, threads=6) as llm_base:
        vram_no_loras = llm_base.vram_used_mib

    p4_splits = build_phase4_splits()
    p5_splits = build_phase5_datasets()
    holdouts: list[tuple[str, str, str, str, float]] = []
    for it in p4_splits["holdout_domain"]:
        holdouts.append((it.eid, "systems", it.prompt, it.expected, it.tol))
    for it in p5_splits["code"]["holdout"]:
        holdouts.append((it.eid, "code", it.prompt, it.expected, it.tol))
    for it in p5_splits["data"]["holdout"]:
        holdouts.append((it.eid, "data", it.prompt, it.expected, it.tol))

    results_dir = root / "results" / "phase5"
    results_dir.mkdir(parents=True, exist_ok=True)
    db_path = results_dir / "phase5_memory.sqlite"
    if db_path.exists():
        db_path.unlink()
    mem = PersistentMemory(db_path)

    try:
        with LlamaServerBackend(
            server_bin,
            model_7b,
            n_gpu_layers=99,
            ctx_size=4096,
            threads=6,
            lora_paths=lora_files,
            lora_init_without_apply=True,
        ) as llm:
            vram_3_loras = llm.vram_used_mib
            adapters_info = llm.list_lora_adapters()

            # Measure real hot-swap latency across all 3 specialists + base
            swap_ms = {}
            for name, aid in [("systems", 0), ("code", 1), ("data", 2), ("base", None)]:
                _, ms = llm.set_lora_adapters(_iso_lora(aid), force=True)
                swap_ms[name] = round(ms, 2)

            # 1) 28 Unseen Holdout Problems: Frozen Base (`scale=0`) vs Auto-Routed Isolated Multi-LoRA (`pass@1`)
            router = Core1TokenRouter(llm)
            base_rows, multi_rows = [], []
            t_base0 = time.perf_counter()
            llm.set_lora_adapters(_iso_lora(None))
            for eid, dom, prompt, exp, tol in holdouts:
                r_b = _eval_holdout_item(llm, ex, prompt, DOMAIN_SYS_PROMPTS[dom], _iso_lora(None), exp, tol)
                r_b.update({"eid": eid, "true_domain": dom})
                base_rows.append(r_b)
            base_wall_s = round(time.perf_counter() - t_base0, 2)

            t_multi0 = time.perf_counter()
            route_ok = 0
            for eid, dom, prompt, exp, tol in holdouts:
                llm.set_lora_adapters(_iso_lora(None))
                pred_dom, r_ms = router.route(prompt)
                if pred_dom == dom:
                    route_ok += 1
                aid = domain_to_id.get(pred_dom)
                r_m = _eval_holdout_item(llm, ex, prompt, DOMAIN_SYS_PROMPTS[pred_dom], _iso_lora(aid), exp, tol)
                r_m.update({"eid": eid, "true_domain": dom, "routed_domain": pred_dom, "route_ms": round(r_ms, 1)})
                multi_rows.append(r_m)
            multi_wall_s = round(time.perf_counter() - t_multi0, 2)

            # 2) Full 12-Problem Phase 2 Suite through ANM-v3 Multi-LoRA + Physical Invariants + Selective Audit!
            orch = CemaOrchestrator(
                fast_llm=llm,
                memory=mem,
                deep_llm=None,
                max_repairs=2,
                lora_domain_ids=domain_to_id,
            )
            suite12_rows = []
            t_s12 = time.perf_counter()
            for prob in PHASE2_PROBLEMS:
                tr = orch.solve(prob.pid, prob.prompt, force_audit=False, allow_deep_escalation=False)
                ok = answer_matches(tr.final_answer, prob.expected, prob.tol)
                suite12_rows.append(
                    {
                        "pid": prob.pid,
                        "expected_domain": prob.category,
                        "routed_domain": tr.routed_domain,
                        "active_lora": domain_to_id.get(tr.routed_domain),  # type: ignore[arg-type]
                        "audited": tr.audited,
                        "dual_agreed": tr.dual_agreed,
                        "reconciled": tr.reconciled,
                        "admitted_to_star": tr.admitted_to_star,
                        "expected": prob.expected,
                        "final_answer": tr.final_answer,
                        "correct": ok,
                        "wall_ms": tr.total_wall_ms,
                        "tokens": tr.total_predicted_tokens,
                        "decode_tps": tr.avg_decode_tps,
                    }
                )
            suite12_wall_s = round(time.perf_counter() - t_s12, 2)

            # 3) Multi-LoRA Composition (LoRA-Flow 0.5 systems + 0.5 data blend) vs Base on 2 composite tasks
            comp_rows = []
            blend_spec = [{"id": 0, "scale": 0.5}, {"id": 1, "scale": 0.0}, {"id": 2, "scale": 0.5}]
            for cid, cprompt, cexp, ctol in COMPOSITE_TASKS:
                rb = _eval_holdout_item(llm, ex, cprompt, DOMAIN_SYS_PROMPTS["systems"], _iso_lora(None), cexp, ctol)
                rm = _eval_holdout_item(llm, ex, cprompt, DOMAIN_SYS_PROMPTS["systems"], blend_spec, cexp, ctol)
                comp_rows.append({"cid": cid, "base": rb, "lora_blend_05_05": rm})

        # Compute per-domain breakdown on the 28 unseen holdouts
        per_domain = {}
        for d in ("systems", "code", "data"):
            b_d = [r for r in base_rows if r["true_domain"] == d]
            m_d = [r for r in multi_rows if r["true_domain"] == d]
            per_domain[d] = {
                "base_correct": f"{sum(r['correct'] for r in b_d)}/{len(b_d)}",
                "base_pct": round(100.0 * sum(r["correct"] for r in b_d) / len(b_d), 1),
                "multi_lora_correct": f"{sum(r['correct'] for r in m_d)}/{len(m_d)}",
                "multi_lora_pct": round(100.0 * sum(r["correct"] for r in m_d) / len(m_d), 1),
                "avg_tokens_base": round(sum(r["tokens"] for r in b_d) / len(b_d), 1),
                "avg_tokens_multi": round(sum(r["tokens"] for r in m_d) / len(m_d), 1),
            }

        s12_star = [r for r in suite12_rows if r["admitted_to_star"]]
        s12_poison = sum(1 for r in s12_star if not r["correct"])
        s12_route_ok = sum(1 for r in suite12_rows if r["routed_domain"] == r["expected_domain"])

        report = {
            "vram_and_hotswap": {
                "adapters_loaded": len(adapters_info),
                "total_lora_disk_mib": round(sum(p.stat().st_size for p in lora_files) / (1024 * 1024), 2),
                "vram_no_loras_mib": vram_no_loras,
                "vram_3_loras_mib": vram_3_loras,
                "vram_delta_3_loras_mib": (vram_3_loras - vram_no_loras) if (vram_3_loras and vram_no_loras) else None,
                "swap_ms": swap_ms,
            },
            "unseen_holdout_28": {
                "total": len(holdouts),
                "base_correct": sum(r["correct"] for r in base_rows),
                "base_pass1_pct": round(100.0 * sum(r["correct"] for r in base_rows) / len(holdouts), 1),
                "base_wall_s": base_wall_s,
                "multi_lora_correct": sum(r["correct"] for r in multi_rows),
                "multi_lora_pass1_pct": round(100.0 * sum(r["correct"] for r in multi_rows) / len(holdouts), 1),
                "multi_lora_wall_s": multi_wall_s,
                "router_accuracy_28_pct": round(100.0 * route_ok / len(holdouts), 1),
                "per_domain": per_domain,
            },
            "suite_12_anm_v3_multilora": {
                "correct": sum(r["correct"] for r in suite12_rows),
                "total": len(suite12_rows),
                "accuracy_pct": round(100.0 * sum(r["correct"] for r in suite12_rows) / len(suite12_rows), 1),
                "router_accuracy_pct": round(100.0 * s12_route_ok / len(suite12_rows), 1),
                "wall_s": suite12_wall_s,
                "star_admitted": len(s12_star),
                "star_poison_errors": s12_poison,
                "avg_decode_tps": round(sum(r["decode_tps"] for r in suite12_rows) / len(suite12_rows), 2),
            },
            "composite_lora_blend": comp_rows,
            "suite_12_per_problem": suite12_rows,
            "holdout_28_multi_per_item": multi_rows,
        }
        (results_dir / "phase5_eval_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        mem.close()


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out = run_phase5_evaluation(root)
    print(
        json.dumps(
            {
                "vram_and_hotswap": out["vram_and_hotswap"],
                "unseen_holdout_28": out["unseen_holdout_28"],
                "suite_12_anm_v3_multilora": out["suite_12_anm_v3_multilora"],
                "composite_lora_blend": out["composite_lora_blend"],
            },
            indent=2,
        )
    )
