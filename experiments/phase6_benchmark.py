"""Phase 6 Benchmark Suite — Low-VRAM Optimization + All 4 Patches + Sequential DAG + Graph Memory.

Empirically verifies every single Phase 6 fix on real hardware:
- Exp 6.1: Low-VRAM Inference Profile (FP16 KV / 6t vs Q8_0 KV / 4t / ubatch=256 on 3 concurrent LoRAs).
- Exp 6.2: Patched 28-Problem Unseen Holdout (HybridFastSemanticRouter + 3 isolated LoRAs) vs Phase 5.
- Exp 6.3: Patched 12-Problem Suite (with Conservative Audit + Physical Invariants) vs Phase 5.
- Exp 6.4: Sequential Multi-LoRA DAG (`data -> systems`) on COMP_1 & COMP_2 vs Phase 5 static 0.5+0.5 blend (0/2).
- Exp 6.5: SQLite GraphMemory 2-hop multi-hop recall latency & accuracy (0 MB VRAM).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from anm.cema_runtime import CemaOrchestrator, HybridFastSemanticRouter
from anm.engine import Domain, ExecutionEngine, PersistentMemory
from anm.graph_memory import GraphMemory
from anm.llm_backend import LlamaServerBackend
from experiments.phase2_benchmark import PHASE2_PROBLEMS, answer_matches
from experiments.phase4_star_dataset import build_phase4_splits
from experiments.phase5_eval_multilora import (
    COMPOSITE_TASKS,
    DOMAIN_SYS_PROMPTS,
    _eval_holdout_item,
    _iso_lora,
)
from experiments.phase5_multilora import build_phase5_datasets


def run_phase6_suite(root: Path) -> dict:
    server_bin = root / "bin" / "llama-cpp" / "llama-server.exe"
    model_7b = root / "models" / "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    lora_dir = root / "models" / "loras"
    lora_files = [
        lora_dir / "anm_roofline_star_r16.gguf",  # 0: systems
        lora_dir / "anm_code_star_r8.gguf",       # 1: code
        lora_dir / "anm_data_star_r8.gguf",       # 2: data
    ]
    domain_to_id: dict[Domain, int] = {"systems": 0, "code": 1, "data": 2}
    ex = ExecutionEngine(timeout_s=6.0)
    results_dir = root / "results" / "phase6"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Exp 6.1: Compare standard FP16 KV / 6t vs optimized Q8_0 KV / 4t / ubatch=256 (3 LoRAs loaded!)
    with LlamaServerBackend(
        server_bin,
        model_7b,
        n_gpu_layers=99,
        ctx_size=4096,
        threads=6,
        cache_type_k="f16",
        cache_type_v="f16",
        ubatch_size=512,
        lora_paths=lora_files,
        lora_init_without_apply=True,
    ) as llm_f16:
        vram_f16 = llm_f16.vram_used_mib
        g_f16 = llm_f16.raw_complete("Summarize KV cache quantization in two sentences:", max_tokens=48, temperature=0.0)

    db_path = results_dir / "phase6_memory.sqlite"
    g_path = results_dir / "phase6_graph.sqlite"
    for p in (db_path, g_path):
        if p.exists():
            p.unlink()
    mem = PersistentMemory(db_path)
    gmem = GraphMemory(g_path)

    p4_splits = build_phase4_splits()
    p5_splits = build_phase5_datasets()
    holdouts: list[tuple[str, str, str, str, float]] = []
    for it in p4_splits["holdout_domain"]:
        holdouts.append((it.eid, "systems", it.prompt, it.expected, it.tol))
    for it in p5_splits["code"]["holdout"]:
        holdouts.append((it.eid, "code", it.prompt, it.expected, it.tol))
    for it in p5_splits["data"]["holdout"]:
        holdouts.append((it.eid, "data", it.prompt, it.expected, it.tol))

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
        ) as llm:
            vram_q8 = llm.vram_used_mib
            g_q8 = llm.raw_complete("Summarize KV cache quantization in two sentences:", max_tokens=48, temperature=0.0)

            exp61 = {
                "fp16_kv_6threads_vram_mib": vram_f16,
                "fp16_kv_6threads_tps": round(g_f16.decode_tps, 2),
                "q8_kv_4threads_vram_mib": vram_q8,
                "q8_kv_4threads_tps": round(g_q8.decode_tps, 2),
                "vram_saved_mib": (vram_f16 - vram_q8) if (vram_f16 and vram_q8) else None,
                "free_vram_headroom_mib": (8188 - vram_q8) if vram_q8 else None,
            }

            # Exp 6.2: Patched 28-Problem Unseen Holdout with HybridFastSemanticRouter (<0.1 ms deterministic!)
            router = HybridFastSemanticRouter(llm)
            multi_rows = []
            route_ok = 0
            route_ms_list = []
            t_h0 = time.perf_counter()
            for eid, dom, prompt, exp, tol in holdouts:
                pred_dom, r_ms = router.route(prompt)
                route_ms_list.append(r_ms)
                if pred_dom == dom:
                    route_ok += 1
                aid = domain_to_id.get(pred_dom)
                r_m = _eval_holdout_item(llm, ex, prompt, DOMAIN_SYS_PROMPTS[pred_dom], _iso_lora(aid), exp, tol)
                r_m.update({"eid": eid, "true_domain": dom, "routed_domain": pred_dom, "route_ms": r_ms})
                multi_rows.append(r_m)
            h28_wall_s = round(time.perf_counter() - t_h0, 2)

            # Exp 6.3: Patched 12-Problem Suite (Conservative Audit + Hybrid Router + Physical Invariants)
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
                if ok and tr.winning_code:
                    gmem.record_experience(
                        prob.pid,
                        tr.routed_domain,
                        prob.prompt,
                        tr.winning_code,
                        tr.final_answer,
                        adapter_used=tr.routed_domain if tr.routed_domain in domain_to_id else "base",
                    )
                suite12_rows.append(
                    {
                        "pid": prob.pid,
                        "expected_domain": prob.category,
                        "routed_domain": tr.routed_domain,
                        "route_ms": tr.route_ms,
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
            s12_wall_s = round(time.perf_counter() - t_s12, 2)

            # Exp 6.4: Sequential Multi-LoRA DAG (`data -> systems`) on COMP_1 & COMP_2!
            dag_rows = []
            for cid, cprompt, cexp, ctol in COMPOSITE_TASKS:
                tr = orch.solve(cid, cprompt, force_audit=False, allow_deep_escalation=False)
                ok = answer_matches(tr.final_answer, cexp, ctol)
                dag_rows.append(
                    {
                        "cid": cid,
                        "lane_used": tr.lane_used,
                        "expected": cexp,
                        "final_answer": tr.final_answer,
                        "correct": ok,
                        "wall_ms": tr.total_wall_ms,
                        "tokens": tr.total_predicted_tokens,
                        "decode_tps": tr.avg_decode_tps,
                    }
                )

        # Exp 6.5: GraphMemory multi-hop associative recall benchmark (0 MB VRAM!)
        t_gm0 = time.perf_counter()
        q1_hits = gmem.multi_hop_retrieve("which specialist adapter handles VRAM KV cache roofline throughput?", top_k=3)
        q2_hits = gmem.multi_hop_retrieve("shortest path dijkstra weighted graph algorithm", top_k=3)
        gm_ms = round((time.perf_counter() - t_gm0) * 1000.0, 2)

        per_domain = {}
        for d in ("systems", "code", "data"):
            m_d = [r for r in multi_rows if r["true_domain"] == d]
            per_domain[d] = {
                "correct": f"{sum(r['correct'] for r in m_d)}/{len(m_d)}",
                "pct": round(100.0 * sum(r["correct"] for r in m_d) / len(m_d), 1),
                "avg_tokens": round(sum(r["tokens"] for r in m_d) / len(m_d), 1),
            }

        s12_star = [r for r in suite12_rows if r["admitted_to_star"]]
        s12_poison = sum(1 for r in s12_star if not r["correct"])
        s12_route_ok = sum(1 for r in suite12_rows if r["routed_domain"] == r["expected_domain"])

        report = {
            "exp_6_1_low_vram_profile": exp61,
            "exp_6_2_holdout_28_patched": {
                "correct": sum(r["correct"] for r in multi_rows),
                "total": len(multi_rows),
                "pass1_pct": round(100.0 * sum(r["correct"] for r in multi_rows) / len(multi_rows), 1),
                "router_accuracy_pct": round(100.0 * route_ok / len(multi_rows), 1),
                "avg_route_ms": round(sum(route_ms_list) / len(route_ms_list), 2),
                "wall_s": h28_wall_s,
                "per_domain": per_domain,
            },
            "exp_6_3_suite_12_patched": {
                "correct": sum(r["correct"] for r in suite12_rows),
                "total": len(suite12_rows),
                "accuracy_pct": round(100.0 * sum(r["correct"] for r in suite12_rows) / len(suite12_rows), 1),
                "router_accuracy_pct": round(100.0 * s12_route_ok / len(suite12_rows), 1),
                "wall_s": s12_wall_s,
                "star_admitted": len(s12_star),
                "star_poison_errors": s12_poison,
                "avg_decode_tps": round(sum(r["decode_tps"] for r in suite12_rows) / len(suite12_rows), 2),
            },
            "exp_6_4_sequential_dag_composite": {
                "correct": sum(r["correct"] for r in dag_rows),
                "total": len(dag_rows),
                "tasks": dag_rows,
            },
            "exp_6_5_graph_memory": {
                "stats": gmem.stats(),
                "two_queries_latency_ms": gm_ms,
                "roofline_recall": [{"id": x["id"], "score": x["score"], "summary": x["summary"]} for x in q1_hits],
                "graph_recall": [{"id": x["id"], "score": x["score"], "summary": x["summary"]} for x in q2_hits],
            },
            "suite_12_per_problem": suite12_rows,
            "holdout_28_per_item": multi_rows,
        }
        (results_dir / "phase6_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        gmem.close()
        mem.close()


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out = run_phase6_suite(root)
    print(
        json.dumps(
            {
                "exp_6_1_low_vram": out["exp_6_1_low_vram_profile"],
                "exp_6_2_holdout_28": out["exp_6_2_holdout_28_patched"],
                "exp_6_3_suite_12": out["exp_6_3_suite_12_patched"],
                "exp_6_4_composite_dag": out["exp_6_4_sequential_dag_composite"],
                "exp_6_5_graph_memory": out["exp_6_5_graph_memory"],
            },
            indent=2,
        )
    )
