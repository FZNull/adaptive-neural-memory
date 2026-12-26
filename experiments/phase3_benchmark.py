"""ANM-v2 Phase 3: Core 1-Token Semantic Router, Dual-Verification Anti-Poison Oracle,
and Head-to-Head Benchmark vs Real 30B-A3B Sparse MoE Hybrid on 8GB VRAM + 16GB RAM.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from anm.engine import Domain, ExecutionEngine, PersistentMemory
from anm.llm_backend import LlamaServerBackend
from experiments.phase2_agent import (
    SHARED_CORE_PREFIX,
    SPECIALIST_DIRECTIVES,
    extract_final_answer,
    extract_python_code,
)
from experiments.phase2_benchmark import PHASE2_PROBLEMS, answer_matches

VALID_DOMAINS: tuple[Domain, ...] = ("code", "math", "data", "systems", "general")


class Core1TokenRouter:
    """Zero-extra-model semantic router using 1-token classification on the resident VRAM core."""

    ROUTER_SYSTEM = (
        "Classify the user task into EXACTLY ONE category label from: code, math, data, systems, general.\n"
        "- code: writing algorithms, subarrays, dynamic programming, coin change, intervals, graphs, Dijkstra, shortest path, strings.\n"
        "- math: prime numbers, modular arithmetic, exponents, combinatorics, divisibility, digit sums, equations.\n"
        "- data: CSV/JSON parsing, tables, mean/median/variance, Pearson correlation, revenue, tax, discount, aggregation.\n"
        "- systems: hardware roofline, VRAM/RAM/SSD/PCIe bandwidth, KV cache size, decode tok/s, LRU/LFU cache misses.\n"
        "- general: open-ended conceptual explanation or prose with no numerical/programmatic answer.\n"
        "Output ONLY the single lowercase label word."
    )

    def __init__(self, llm: LlamaServerBackend) -> None:
        self.llm = llm

    def route(self, query: str) -> tuple[Domain, float]:
        t0 = time.perf_counter()
        res = self.llm.chat_complete(
            messages=[
                {"role": "system", "content": self.ROUTER_SYSTEM},
                {"role": "user", "content": query[:600]},
            ],
            max_tokens=4,
            temperature=0.0,
            cache_prompt=True,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        raw = res.text.strip().lower().split()[0].strip(".,:;\"'`") if res.text.strip() else "general"
        dom: Domain = raw if raw in VALID_DOMAINS else "general"  # type: ignore[assignment]
        return dom, dt_ms


@dataclass
class DualCheckTrace:
    pid: str
    routed_domain: str
    route_ms: float
    ans_primary: str
    ans_audit: str
    final_answer: str
    dual_agreed: bool
    reconciled: bool
    admitted_to_star: bool
    total_wall_ms: float
    total_predicted_tokens: int
    avg_decode_tps: float


class DualVerificationAgent:
    """Phase 3 ANM-v2 Agent with 1-Token Semantic Router + Independent Audit Cross-Check Oracle.

    Fixes the Phase 2 silent-unit-error flaw (`S1_roofline_math`):
    1. Generates primary executable solution `code_1` -> `ans_1`.
    2. Independently audits units/formulas/edge-cases with a second verification script `code_2` -> `ans_2`.
    3. If `ans_1` and `ans_2` disagree, escalates to DEEP reconciliation before committing.
    4. Only dual-agreed results are admitted into `star_candidates` (anti-poisoning STaR gate).
    """

    def __init__(self, llm: LlamaServerBackend, memory: PersistentMemory) -> None:
        self.llm = llm
        self.memory = memory
        self.router = Core1TokenRouter(llm)
        self.executor = ExecutionEngine(timeout_s=6.0)

    def _run_code_with_retry(self, messages: list[dict[str, str]], max_retries: int = 1) -> tuple[str, str, int, list[float]]:
        pred_tokens = 0
        tps_list: list[float] = []
        last_code = ""
        for attempt in range(max_retries + 1):
            res = self.llm.chat_complete(
                messages,
                max_tokens=512 if attempt == 0 else 700,
                temperature=0.0 if attempt == 0 else 0.2,
                cache_prompt=True,
            )
            pred_tokens += res.predicted_tokens
            if res.decode_tps > 0:
                tps_list.append(res.decode_tps)
            code = extract_python_code(res.text)
            if code:
                last_code = code
                ex = self.executor.run_python(code)
                if ex.ok and ex.stdout:
                    lines = [ln.strip() for ln in ex.stdout.splitlines() if ln.strip()]
                    if lines:
                        return lines[-1], code, pred_tokens, tps_list
                err = ex.stderr or "Empty stdout."
            else:
                err = "Missing ```python``` block."
            messages.append({"role": "assistant", "content": res.text})
            messages.append(
                {
                    "role": "user",
                    "content": f"Execution error: {err[:450]}\nFix the code and output a corrected ```python``` block printing ONLY the final answer on the last line.",
                }
            )
        return "", last_code, pred_tokens, tps_list

    @staticmethod
    def _values_agree(a: str, b: str) -> bool:
        if not a or not b:
            return False
        sa, sb = a.strip().replace(",", ""), b.strip().replace(",", "")
        if sa == sb:
            return True
        try:
            fa, fb = float(sa), float(sb)
            return math.isclose(fa, fb, rel_tol=1e-3, abs_tol=0.05)
        except ValueError:
            return False

    def solve(self, pid: str, problem: str) -> DualCheckTrace:
        t0 = time.perf_counter()
        domain, route_ms = self.router.route(problem)

        # Pass 1: Primary specialist script
        sys_p1 = (
            f"{SHARED_CORE_PREFIX}\n{SPECIALIST_DIRECTIVES[domain]}\n"
            "Pay strict attention to physical units (bits vs bytes, GB vs bytes, seconds vs 1/seconds). "
            "Emit a single self-contained ```python``` script printing ONLY the final answer on the last line."
        )
        m1 = [
            {"role": "system", "content": sys_p1},
            {"role": "user", "content": problem},
        ]
        ans1, code1, tok1, tps1 = self._run_code_with_retry(m1, max_retries=1)

        # Pass 2: Independent audit & dimensional/logic cross-check
        sys_audit = (
            f"{SHARED_CORE_PREFIX}\n"
            "Active Specialist: INDEPENDENT AUDITOR. Your job is to catch silent logic bugs, unit errors "
            "(e.g., forgetting bits/8 -> bytes, mixing GB with bytes, inverting time vs throughput), "
            "or off-by-one mistakes in a prior script. Write an INDEPENDENT Python 3 verification script "
            "from scratch with explicit unit comments/assertions and print ONLY the verified final answer on the last line."
        )
        m2 = [
            {"role": "system", "content": sys_audit},
            {
                "role": "user",
                "content": (
                    f"Problem:\n{problem}\n\n"
                    f"Prior script produced: {ans1}\n"
                    f"Prior code:\n```python\n{code1}\n```\n"
                    "Audit every formula, unit conversion, and boundary condition carefully. "
                    "Write an independent ```python``` verification script that prints ONLY the correct final answer."
                ),
            },
        ]
        ans2, code2, tok2, tps2 = self._run_code_with_retry(m2, max_retries=1)

        total_tok = tok1 + tok2
        all_tps = tps1 + tps2
        agreed = self._values_agree(ans1, ans2)
        reconciled = False
        final_ans = ans1 if agreed else (ans2 or ans1)

        # Pass 3 (DEEP reconciliation) ONLY when Pass 1 and Audit Pass 2 disagree!
        if not agreed and ans1 and ans2:
            m3 = [
                {"role": "system", "content": sys_audit},
                {
                    "role": "user",
                    "content": (
                        f"DISCREPANCY ALERT on problem:\n{problem}\n\n"
                        f"- Attempt 1 output: {ans1}\n```python\n{code1}\n```\n"
                        f"- Audit Attempt 2 output: {ans2}\n```python\n{code2}\n```\n"
                        "Check physical units and order of magnitude explicitly (for example, local LLM decode speed is ~0.1 to 100 tok/s, NEVER millions of tok/s). "
                        "Identify which calculation has the bug and write the definitive ```python``` script printing ONLY the final answer."
                    ),
                },
            ]
            ans3, code3, tok3, tps3 = self._run_code_with_retry(m3, max_retries=1)
            total_tok += tok3
            all_tps += tps3
            if ans3:
                reconciled = True
                final_ans = ans3
                # Admitted to STaR ONLY if reconciliation explicitly aligns with either independent audit or passes check
                agreed = self._values_agree(ans3, ans2) or self._values_agree(ans3, ans1)
                if agreed:
                    code1 = code3

        admitted = bool(agreed and final_ans)
        if admitted:
            self.memory.save_skill(domain, problem[:80], code1, verified=True)
            self.memory.record_star_candidate(domain, problem, code1, oracle_passed=True)
            if reconciled:
                self.memory.record_reflection(domain, problem[:80], f"Discrepancy {ans1} vs {ans2}", final_ans)

        return DualCheckTrace(
            pid=pid,
            routed_domain=domain,
            route_ms=round(route_ms, 1),
            ans_primary=ans1,
            ans_audit=ans2,
            final_answer=final_ans,
            dual_agreed=agreed,
            reconciled=reconciled,
            admitted_to_star=admitted,
            total_wall_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            total_predicted_tokens=total_tok,
            avg_decode_tps=round(sum(all_tps) / max(len(all_tps), 1), 2),
        )


def run_exp_3_1_moe_hardware_profile(server_bin: Path, moe_model: Path) -> list[dict]:
    """Profile real Qwen3-30B-A3B MoE hybrid execution on RTX 4060 8GB + 1x16GB RAM."""
    prompt_512 = (
        "Explain why sparse Mixture-of-Experts models decouple total parameter capacity from active decode "
        "bandwidth when executing experts in-place on host DDR4 RAM while keeping attention in GPU VRAM. " * 14
        + "\nSummarize in 3 concise bullet points:\n"
    )
    # 48 MoE layers total in Qwen3-30B-A3B; test all-CPU experts (48), 32 CPU / 16 GPU, and 26 CPU / 22 GPU
    configs = [
        ("MoE_AllExpertsCPU_ncmoe48", 48),
        ("MoE_Hybrid_32CPU_16GPU", 32),
        ("MoE_Hybrid_26CPU_22GPU", 26),
    ]
    rows: list[dict] = []
    for label, ncmoe in configs:
        with LlamaServerBackend(
            server_bin,
            moe_model,
            n_gpu_layers=99,
            n_cpu_moe=ncmoe,
            ctx_size=2048,
            threads=6,
        ) as llm:
            _ = llm.raw_complete("Hello", max_tokens=8, temperature=0.0, cache_prompt=False)
            res = llm.raw_complete(prompt_512, max_tokens=64, temperature=0.0, cache_prompt=False)
            rows.append(
                {
                    "config": label,
                    "n_cpu_moe": ncmoe,
                    "startup_ms": round(llm.startup_ms, 1),
                    "vram_used_mib": llm.vram_used_mib,
                    "prompt_tokens": res.prompt_tokens,
                    "prompt_ms": round(res.prompt_ms, 1),
                    "prefill_tps": round(res.prompt_tps, 2),
                    "decode_tokens": res.predicted_tokens,
                    "decode_tps": round(res.decode_tps, 2),
                }
            )
    return rows


def run_exp_3_2_anm_phase3_on_7b(server_bin: Path, model_7b: Path, db_path: Path) -> dict:
    """Evaluate upgraded ANM-v2 (1-Token Router + Dual-Verification Oracle) across all 12 Phase 2 problems."""
    if db_path.exists():
        db_path.unlink()
    mem = PersistentMemory(db_path)
    try:
        with LlamaServerBackend(server_bin, model_7b, n_gpu_layers=99, ctx_size=4096, threads=6) as llm:
            agent = DualVerificationAgent(llm=llm, memory=mem)
            rows = []
            route_hits = 0
            for prob in PHASE2_PROBLEMS:
                tr = agent.solve(prob.pid, prob.prompt)
                ok = answer_matches(tr.final_answer, prob.expected, prob.tol)
                if tr.routed_domain == prob.category:
                    route_hits += 1
                rows.append(
                    {
                        "pid": prob.pid,
                        "expected_domain": prob.category,
                        "routed_domain": tr.routed_domain,
                        "route_ms": tr.route_ms,
                        "expected": prob.expected,
                        "ans_primary": tr.ans_primary,
                        "ans_audit": tr.ans_audit,
                        "final_answer": tr.final_answer,
                        "correct": ok,
                        "dual_agreed": tr.dual_agreed,
                        "reconciled": tr.reconciled,
                        "admitted_to_star": tr.admitted_to_star,
                        "wall_ms": tr.total_wall_ms,
                        "predicted_tokens": tr.total_predicted_tokens,
                        "decode_tps": tr.avg_decode_tps,
                    }
                )
        n = len(rows)
        star_admitted = [r for r in rows if r["admitted_to_star"]]
        star_poison = sum(1 for r in star_admitted if not r["correct"])
        return {
            "summary": {
                "total_problems": n,
                "correct": sum(r["correct"] for r in rows),
                "accuracy_pct": round(100.0 * sum(r["correct"] for r in rows) / n, 1),
                "router_accuracy_pct": round(100.0 * route_hits / n, 1),
                "avg_route_ms": round(sum(r["route_ms"] for r in rows) / n, 1),
                "reconciliations_triggered": sum(r["reconciled"] for r in rows),
                "star_admitted_count": len(star_admitted),
                "star_poison_errors": star_poison,
                "total_time_s": round(sum(r["wall_ms"] for r in rows) / 1000.0, 2),
                "avg_decode_tps": round(sum(r["decode_tps"] for r in rows) / n, 2),
            },
            "per_problem": rows,
        }
    finally:
        mem.close()


def run_exp_3_3_moe_vs_7b_head_to_head(
    server_bin: Path,
    moe_model: Path,
    best_ncmoe: int,
    db_path: Path,
) -> dict:
    """Test real Qwen3-30B-A3B MoE (1-shot direct vs ANM-v2 dual-check) on 6 hard verifiable problems
    plus 3 open non-verifiable conceptual systems questions."""
    hard_ids = {"M1_prime_mod4", "C1_balanced_parity", "C2_coin_change_dp", "D2_json_revenue", "S1_roofline_math", "S2_lru_misses"}
    subset = [p for p in PHASE2_PROBLEMS if p.pid in hard_ids]

    conceptual_prompts = [
        (
            "Q1_pcie_vs_ram",
            "Explain precisely why, on an RTX 4060 connected via PCIe 3.0 x8 (6 GB/s) and DDR4 RAM (20-38 GB/s), "
            "computing offloaded MoE experts in-place on the CPU beats streaming expert weights to the GPU for batch=1 decode. "
            "Give the exact condition under which streaming weights to GPU would instead win (hint: batch size / arithmetic intensity)."
        ),
        (
            "Q2_lora_limits",
            "What are the two fundamental technical limitations of relying exclusively on LoRA adapters atop a frozen 7B base model "
            "instead of a larger 70B/MoE model, and in which workloads do LoRAs match full fine-tuning?"
        ),
        (
            "Q3_star_collapse",
            "Why does naive self-training on a model's own generated solutions cause Model Collapse, and what concrete verification "
            "gates prevent silent logical errors from poisoning an offline STaR/QLoRA loop?"
        ),
    ]

    if db_path.exists():
        db_path.unlink()
    mem = PersistentMemory(db_path)
    try:
        with LlamaServerBackend(
            server_bin,
            moe_model,
            n_gpu_layers=99,
            n_cpu_moe=best_ncmoe,
            ctx_size=4096,
            threads=6,
        ) as llm:
            # 1) 30B-A3B 1-Shot Direct (no tools)
            direct_rows = []
            for prob in subset:
                t0 = time.perf_counter()
                res = llm.chat_complete(
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                f"{SHARED_CORE_PREFIX}\nSolve directly without external tools. "
                                "End with a single line formatted exactly as: FINAL_ANSWER: <value>"
                            ),
                        },
                        {"role": "user", "content": prob.prompt},
                    ],
                    max_tokens=512,
                    temperature=0.0,
                    cache_prompt=True,
                )
                ans = extract_final_answer(res.text)
                direct_rows.append(
                    {
                        "pid": prob.pid,
                        "expected": prob.expected,
                        "predicted": ans,
                        "correct": answer_matches(ans, prob.expected, prob.tol),
                        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        "decode_tps": round(res.decode_tps, 2),
                    }
                )

            # 2) 30B-A3B + ANM-v2 Dual-Verification Agent
            agent = DualVerificationAgent(llm=llm, memory=mem)
            anm_moe_rows = []
            for prob in subset:
                tr = agent.solve(prob.pid, prob.prompt)
                anm_moe_rows.append(
                    {
                        "pid": prob.pid,
                        "expected": prob.expected,
                        "final_answer": tr.final_answer,
                        "correct": answer_matches(tr.final_answer, prob.expected, prob.tol),
                        "dual_agreed": tr.dual_agreed,
                        "reconciled": tr.reconciled,
                        "wall_ms": tr.total_wall_ms,
                        "decode_tps": tr.avg_decode_tps,
                    }
                )

            # 3) Non-verifiable conceptual sample timing & output lengths (30B-A3B)
            conceptual_moe = []
            for qid, qtxt in conceptual_prompts:
                res = llm.chat_complete(
                    messages=[{"role": "system", "content": SHARED_CORE_PREFIX}, {"role": "user", "content": qtxt}],
                    max_tokens=256,
                    temperature=0.0,
                    cache_prompt=True,
                )
                conceptual_moe.append(
                    {
                        "qid": qid,
                        "decode_tps": round(res.decode_tps, 2),
                        "tokens": res.predicted_tokens,
                        "wall_ms": round(res.wall_ms, 1),
                        "excerpt": res.text[:500],
                    }
                )

        return {
            "moe_1shot_summary": {
                "correct": sum(r["correct"] for r in direct_rows),
                "total": len(direct_rows),
                "accuracy_pct": round(100.0 * sum(r["correct"] for r in direct_rows) / len(direct_rows), 1),
                "total_time_s": round(sum(r["wall_ms"] for r in direct_rows) / 1000.0, 2),
                "avg_decode_tps": round(sum(r["decode_tps"] for r in direct_rows) / len(direct_rows), 2),
            },
            "moe_plus_anm_summary": {
                "correct": sum(r["correct"] for r in anm_moe_rows),
                "total": len(anm_moe_rows),
                "accuracy_pct": round(100.0 * sum(r["correct"] for r in anm_moe_rows) / len(anm_moe_rows), 1),
                "total_time_s": round(sum(r["wall_ms"] for r in anm_moe_rows) / 1000.0, 2),
                "avg_decode_tps": round(sum(r["decode_tps"] for r in anm_moe_rows) / len(anm_moe_rows), 2),
            },
            "moe_1shot_per_problem": direct_rows,
            "moe_plus_anm_per_problem": anm_moe_rows,
            "conceptual_moe_samples": conceptual_moe,
        }
    finally:
        mem.close()


def run_phase3_suite(root: Path) -> dict:
    server_bin = root / "bin" / "llama-cpp" / "llama-server.exe"
    model_7b = root / "models" / "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    moe_model = root / "models" / "Qwen3-30B-A3B-Instruct-2507-UD-IQ2_M.gguf"
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    exp31 = run_exp_3_1_moe_hardware_profile(server_bin, moe_model)
    best_cfg = max(exp31, key=lambda r: r["decode_tps"])
    best_ncmoe = int(best_cfg["n_cpu_moe"])

    exp32 = run_exp_3_2_anm_phase3_on_7b(server_bin, model_7b, db_path=results_dir / "phase3_7b_memory.sqlite")
    exp33 = run_exp_3_3_moe_vs_7b_head_to_head(
        server_bin, moe_model, best_ncmoe=best_ncmoe, db_path=results_dir / "phase3_moe_memory.sqlite"
    )

    payload = {
        "models": {"dense_7b": model_7b.name, "sparse_moe_30b": moe_model.name},
        "exp_3_1_moe_hardware_profile": exp31,
        "best_ncmoe_selected": best_ncmoe,
        "exp_3_2_anm_phase3_7b": exp32,
        "exp_3_3_moe_head_to_head": exp33,
    }
    (results_dir / "phase3_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    out = run_phase3_suite(Path(__file__).resolve().parent.parent)
    print(
        json.dumps(
            {
                "exp_3_1_moe_hw": out["exp_3_1_moe_hardware_profile"],
                "best_ncmoe": out["best_ncmoe_selected"],
                "exp_3_2_7b_v3_summary": out["exp_3_2_anm_phase3_7b"]["summary"],
                "exp_3_3_moe_1shot": out["exp_3_3_moe_head_to_head"]["moe_1shot_summary"],
                "exp_3_3_moe_anm": out["exp_3_3_moe_head_to_head"]["moe_plus_anm_summary"],
            },
            indent=2,
        )
    )
