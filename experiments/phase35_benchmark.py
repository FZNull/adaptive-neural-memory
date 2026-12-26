"""Phase 3.5 Comparative Benchmark: validates ANM-v3 (GBNF JSON Schema + 1-Token Router
+ Selective Audit + Optional 30B-A3B Deep Lane Escalation) directly against Phase 2 & Phase 3.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from anm.cema_runtime import CemaOrchestrator
from anm.engine import PersistentMemory
from anm.llm_backend import LlamaServerBackend
from experiments.phase2_benchmark import PHASE2_PROBLEMS, answer_matches


def run_phase35_benchmark(root: Path) -> dict:
    server_bin = root / "bin" / "llama-cpp" / "llama-server.exe"
    model_7b = root / "models" / "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    moe_model = root / "models" / "Qwen3-30B-A3B-Instruct-2507-UD-IQ2_M.gguf"
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    db_path = results_dir / "phase35_memory.sqlite"
    if db_path.exists():
        db_path.unlink()

    mem = PersistentMemory(db_path)
    rows: list[dict] = []
    escalated_pids: list[tuple[int, str, str]] = []

    try:
        # 1) Fast Lane run (Qwen2.5-7B-Instruct-Q4_K_M, 100% VRAM)
        with LlamaServerBackend(server_bin, model_7b, n_gpu_layers=99, ctx_size=4096, threads=6) as fast_llm:
            orch = CemaOrchestrator(fast_llm=fast_llm, memory=mem, deep_llm=None, max_repairs=2)
            for idx, prob in enumerate(PHASE2_PROBLEMS):
                res = orch.solve(prob.pid, prob.prompt, force_audit=False, allow_deep_escalation=False)
                ok = answer_matches(res.final_answer, prob.expected, prob.tol)
                rows.append(
                    {
                        "pid": prob.pid,
                        "expected_domain": prob.category,
                        "routed_domain": res.routed_domain,
                        "route_ms": res.route_ms,
                        "lane_used": res.lane_used,
                        "audited": res.audited,
                        "dual_agreed": res.dual_agreed,
                        "reconciled": res.reconciled,
                        "admitted_to_star": res.admitted_to_star,
                        "expected": prob.expected,
                        "ans_primary": res.ans_primary,
                        "ans_audit": res.ans_audit,
                        "final_answer": res.final_answer,
                        "correct": ok,
                        "attempts_primary": res.attempts_primary,
                        "wall_ms": res.total_wall_ms,
                        "predicted_tokens": res.total_predicted_tokens,
                        "decode_tps": res.avg_decode_tps,
                    }
                )
                # Track tasks where Fast Lane failed execution OR failed selective audit agreement
                if not res.final_answer or (res.audited and not res.dual_agreed):
                    escalated_pids.append((idx, prob.pid, prob.prompt))

        fast_only_correct = sum(r["correct"] for r in rows)
        fast_only_time_s = round(sum(r["wall_ms"] for r in rows) / 1000.0, 2)

        # 2) On-Demand Deep Lane Escalation (load 30B-A3B ONLY if Fast Lane flagged unresolved disagreement!)
        deep_escalations = 0
        if escalated_pids and moe_model.exists():
            with LlamaServerBackend(
                server_bin, moe_model, n_gpu_layers=99, n_cpu_moe=26, ctx_size=4096, threads=6
            ) as deep_llm:
                orch_deep = CemaOrchestrator(fast_llm=deep_llm, memory=mem, deep_llm=None, max_repairs=2)
                for idx, pid, prompt in escalated_pids:
                    prob = PHASE2_PROBLEMS[idx]
                    dres = orch_deep.solve(pid, prompt, force_audit=True, allow_deep_escalation=False)
                    deep_escalations += 1
                    ok = answer_matches(dres.final_answer, prob.expected, prob.tol)
                    rows[idx].update(
                        {
                            "lane_used": "escalated_30b_moe",
                            "dual_agreed": dres.dual_agreed,
                            "reconciled": dres.reconciled,
                            "admitted_to_star": dres.admitted_to_star,
                            "ans_audit": dres.ans_audit,
                            "final_answer": dres.final_answer,
                            "correct": ok,
                            "wall_ms": round(rows[idx]["wall_ms"] + dres.total_wall_ms, 1),
                            "predicted_tokens": rows[idx]["predicted_tokens"] + dres.total_predicted_tokens,
                        }
                    )

        n = len(rows)
        route_hits = sum(1 for r in rows if r["routed_domain"] == r["expected_domain"])
        star_rows = [r for r in rows if r["admitted_to_star"]]
        star_poison = sum(1 for r in star_rows if not r["correct"])
        audited_cnt = sum(1 for r in rows if r["audited"])

        summary = {
            "total_problems": n,
            "fast_lane_only_correct": fast_only_correct,
            "fast_lane_only_accuracy_pct": round(100.0 * fast_only_correct / n, 1),
            "fast_lane_only_time_s": fast_only_time_s,
            "two_lane_final_correct": sum(r["correct"] for r in rows),
            "two_lane_final_accuracy_pct": round(100.0 * sum(r["correct"] for r in rows) / n, 1),
            "two_lane_total_time_s": round(sum(r["wall_ms"] for r in rows) / 1000.0, 2),
            "router_accuracy_pct": round(100.0 * route_hits / n, 1),
            "selective_audit_triggered": audited_cnt,
            "deep_lane_escalations": deep_escalations,
            "star_admitted_count": len(star_rows),
            "star_poison_errors": star_poison,
            "avg_decode_tps": round(sum(r["decode_tps"] for r in rows) / n, 2),
        }
        payload = {"summary": summary, "per_problem": rows}
        (results_dir / "phase35_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload
    finally:
        mem.close()


if __name__ == "__main__":
    out = run_phase35_benchmark(Path(__file__).resolve().parent.parent)
    print(json.dumps(out["summary"], indent=2))
