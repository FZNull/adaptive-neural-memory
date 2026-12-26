"""Phase 2 Real-LLM Benchmark Suite on RTX 4060 CUDA (llama.cpp + Qwen2.5-7B-Instruct-Q4_K_M).

Runs three empirical experiments on real model weights:
- Exp 2.1: Roofline validation sweeping `-ngl` (99 full GPU, 20 split, 14 split, 0 CPU-only).
- Exp 2.2: KV-cache prefix reuse across multi-turn specialist transitions (`cache_n / prompt_n`).
- Exp 2.3: 12-problem verifiable intelligence benchmark comparing Baseline 1-Shot 7B vs ANM-v2 (CEMA).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from anm.engine import PersistentMemory
from anm.llm_backend import LlamaServerBackend, write_gguf_lora_adapter
from experiments.phase2_agent import ANMPhase2Agent


@dataclass(frozen=True)
class BenchmarkProblem:
    pid: str
    category: str
    prompt: str
    expected: str
    tol: float = 1e-4


# 12 mathematically indisputable problems (every expected value verified programmatically via Python).
PHASE2_PROBLEMS: list[BenchmarkProblem] = [
    BenchmarkProblem(
        pid="M1_prime_mod4",
        category="math",
        prompt=(
            "Compute the exact sum of all prime numbers p strictly between 1000 and 5000 "
            "(1000 < p < 5000) such that p mod 4 == 3."
        ),
        expected="741788",
    ),
    BenchmarkProblem(
        pid="M2_modexp",
        category="math",
        prompt="Compute the exact integer value of (7^2026) mod 10007.",
        expected="9420",
    ),
    BenchmarkProblem(
        pid="M3_div_digitsum",
        category="math",
        prompt=(
            "How many integers n in the inclusive range [1, 10000] are divisible by 7 or 11, "
            "NOT divisible by 13, and have a base-10 digit sum that is a prime number?"
        ),
        expected="524",
    ),
    BenchmarkProblem(
        pid="C1_balanced_parity",
        category="code",
        prompt=(
            "Write a Python algorithm to find the length of the longest contiguous subarray with an "
            "equal number of even and odd integers, and compute its exact output on:\n"
            "nums = [2, 4, -3, 0, 7, 9, 8, 2, -1, 5, 6, 4, 1, 3, 8, 10, 12, 11, 13, 14]\n"
            "Return only the integer length."
        ),
        expected="18",
    ),
    BenchmarkProblem(
        pid="C2_coin_change_dp",
        category="code",
        prompt=(
            "Using dynamic programming, find the minimum number of coins from [1, 5, 6, 9] needed to "
            "make sum 11, PLUS the minimum number of coins from [1, 3, 4, 7] needed to make sum 19, "
            "PLUS the minimum number of coins from [2, 5, 10] needed to make sum 27. "
            "Return only the integer sum of those three minimum coin counts."
        ),
        expected="10",
    ),
    BenchmarkProblem(
        pid="C3_merge_intervals",
        category="code",
        prompt=(
            "Given half-open intervals [[10, 15], [1, 4], [3, 8], [20, 25], [14, 21], [30, 35], [2, 3], [25, 28]], "
            "merge all overlapping or touching intervals and compute the exact total integer length covered."
        ),
        expected="30",
    ),
    BenchmarkProblem(
        pid="D1_csv_latency",
        category="data",
        prompt=(
            "Analyze this CSV dataset and compute the exact arithmetic mean of latency_ms (rounded to 2 decimal places) "
            "for rows where region == 'eu' AND status == 200 AND latency_ms <= 500:\n"
            "service,region,latency_ms,status\n"
            "auth,eu,120,200\n"
            "api,us,95,200\n"
            "search,eu,640,200\n"
            "api,eu,215,200\n"
            "auth,eu,180,500\n"
            "billing,eu,310,200\n"
            "search,eu,495,200\n"
            "api,eu,145,200\n"
            "billing,us,220,200\n"
            "auth,eu,500,200\n"
            "search,eu,280,503\n"
            "api,eu,175,200"
        ),
        expected="280.0",
        tol=1e-2,
    ),
    BenchmarkProblem(
        pid="D2_json_revenue",
        category="data",
        prompt=(
            "Given this JSON list of orders, compute the exact total net revenue rounded to 2 decimal places "
            "for orders with category=='hardware' and refunded==false, where net = qty * price * (1 - discount) * (1 + tax):\n"
            '[{"id":1,"category":"hardware","qty":3,"price":120.0,"discount":0.10,"tax":0.16,"refunded":false},'
            '{"id":2,"category":"software","qty":5,"price":50.0,"discount":0.0,"tax":0.16,"refunded":false},'
            '{"id":3,"category":"hardware","qty":2,"price":450.0,"discount":0.15,"tax":0.16,"refunded":true},'
            '{"id":4,"category":"hardware","qty":4,"price":85.5,"discount":0.05,"tax":0.16,"refunded":false},'
            '{"id":5,"category":"hardware","qty":1,"price":999.0,"discount":0.20,"tax":0.16,"refunded":false}]'
        ),
        expected="1679.80",
        tol=1e-2,
    ),
    BenchmarkProblem(
        pid="D3_pearson_corr",
        category="data",
        prompt=(
            "Compute the exact Pearson correlation coefficient r (rounded to 4 decimal places) between:\n"
            "x = [10, 14, 18, 22, 27, 31, 35, 40, 44, 50]\n"
            "y = [15, 21, 19, 29, 34, 33, 42, 49, 48, 61]"
        ),
        expected="0.9825",
        tol=1e-3,
    ),
    BenchmarkProblem(
        pid="S1_roofline_math",
        category="systems",
        prompt=(
            "A 32B MoE model has 3.5B active parameters quantized at 4.5 bits per weight, plus a 0.45 GB KV cache in VRAM. "
            "Exactly 30% of active weights reside in VRAM (effective bandwidth 210 GB/s) and 70% reside in CPU RAM "
            "(effective bandwidth 36 GB/s with dequantization efficiency 0.80). Ignore PCIe activation latency. "
            "Compute the exact theoretical decode throughput in tokens/sec rounded to 2 decimal places."
        ),
        expected="18.94",
        tol=0.05,
    ),
    BenchmarkProblem(
        pid="S2_lru_misses",
        category="systems",
        prompt=(
            "Simulate an initially empty 3-slot LRU cache on the exact access sequence:\n"
            "['A','B','C','A','D','B','E','C','A','D','B','F','A','C']\n"
            "Compute the exact total number of cache misses (integer)."
        ),
        expected="13",
    ),
    BenchmarkProblem(
        pid="S3_dijkstra_graph",
        category="systems",
        prompt=(
            "Find the exact shortest path distance from node A to node G in this directed weighted graph:\n"
            "A->B:4, A->C:2, B->C:5, B->D:10, C->E:3, E->D:4, D->F:11, E->F:8, F->G:2, D->G:9, C->B:1, B->E:6, E->G:15.\n"
            "Return only the integer shortest distance."
        ),
        expected="15",
    ),
]


def answer_matches(pred: str, expected: str, tol: float = 1e-4) -> bool:
    p = pred.strip().replace(",", "")
    e = expected.strip().replace(",", "")
    if p == e:
        return True
    try:
        return math.isclose(float(p), float(e), rel_tol=0.0, abs_tol=tol)
    except ValueError:
        return False


def run_exp_2_1_roofline_validation(server_bin: Path, model_path: Path) -> list[dict]:
    """Empirically sweep -ngl across 100% VRAM, partial splits, and CPU-only on real Qwen2.5-7B-Q4_K_M."""
    # ~512-token deterministic prompt
    prompt_512 = (
        "Analyze the memory hierarchy of local LLM inference across GDDR6 VRAM, PCIe 3.0 x8, "
        "single-channel DDR4-3200 RAM, and NVMe PCIe Gen3 storage. " * 18
        + "\nSummarize the dominant bottleneck in 3 concise bullet points:\n"
    )
    configs = [
        ("GPU_100pct_ngl99", 99),
        ("Split_71pct_GPU_ngl20", 20),
        ("Split_50pct_GPU_ngl14", 14),
        ("CPU_Only_ngl0", 0),
    ]
    rows: list[dict] = []
    for label, ngl in configs:
        with LlamaServerBackend(server_bin, model_path, n_gpu_layers=ngl, ctx_size=2048, threads=6) as llm:
            # Warmup 8 tokens
            _ = llm.raw_complete("Hello", max_tokens=8, temperature=0.0, cache_prompt=False)
            # Measured run: ~512 tok prefill + 64 tok decode (or 24 tok on slow CPU-only to stay brisk)
            n_pred = 64 if ngl >= 20 else 24
            res = llm.raw_complete(prompt_512, max_tokens=n_pred, temperature=0.0, cache_prompt=False)
            rows.append(
                {
                    "config": label,
                    "n_gpu_layers": ngl,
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


def run_exp_2_2_kv_prefix_reuse(llm: LlamaServerBackend) -> dict:
    """Measure real KV-cache prefix reuse across consecutive specialist turns with shared prefix."""
    shared_ctx = (
        "System architecture context: RTX 4060 8GB GDDR6 (272 GB/s), AMD Ryzen 5 5500 (6C/12T AVX2, PCIe 3.0), "
        "PCIe 3.0 x8 pinned H2D 6.06 GB/s, 1x16GB DDR4-3200 single-channel RAM, GIGABYTE G325E1TB NVMe 1.88 GB/s. "
        * 12
    )
    p1 = shared_ctx + "\nSpecialist[CODE]: Write one line computing 2**10."
    p2 = shared_ctx + "\nSpecialist[MATH]: Write one line stating the prime factors of 84."
    p3 = shared_ctx + "\nSpecialist[DATA]: Write one line defining median."

    r1 = llm.raw_complete(p1, max_tokens=24, temperature=0.0, cache_prompt=True)
    r2 = llm.raw_complete(p2, max_tokens=24, temperature=0.0, cache_prompt=True)
    r3 = llm.raw_complete(p3, max_tokens=24, temperature=0.0, cache_prompt=True)

    return {
        "turn1_cold": {
            "prompt_tokens": r1.prompt_tokens,
            "cached_tokens": r1.cached_tokens,
            "prompt_ms": round(r1.prompt_ms, 2),
            "decode_tps": round(r1.decode_tps, 2),
        },
        "turn2_specialist_switch_warm": {
            "prompt_tokens": r2.prompt_tokens,
            "cached_tokens": r2.cached_tokens,
            "cache_hit_pct": round(100.0 * r2.cached_tokens / max(r2.prompt_tokens + r2.cached_tokens, 1), 1),
            "prompt_ms": round(r2.prompt_ms, 2),
            "decode_tps": round(r2.decode_tps, 2),
        },
        "turn3_specialist_switch_warm": {
            "prompt_tokens": r3.prompt_tokens,
            "cached_tokens": r3.cached_tokens,
            "cache_hit_pct": round(100.0 * r3.cached_tokens / max(r3.prompt_tokens + r3.cached_tokens, 1), 1),
            "prompt_ms": round(r3.prompt_ms, 2),
            "decode_tps": round(r3.decode_tps, 2),
        },
        "prefill_latency_reduction_x": round(r1.prompt_ms / max(r2.prompt_ms, 0.1), 2),
    }


def run_exp_2_3_intelligence_benchmark(llm: LlamaServerBackend, db_path: Path) -> dict:
    """Compare Baseline 1-Shot 7B vs ANM-v2 (CEMA) across all 12 verifiable problems."""
    if db_path.exists():
        db_path.unlink()
    mem = PersistentMemory(db_path)
    agent = ANMPhase2Agent(llm=llm, memory=mem, max_repairs=2)
    try:
        baseline_rows = []
        anm_rows = []

        for prob in PHASE2_PROBLEMS:
            b = agent.solve_baseline_1shot(prob.prompt)
            b_ok = answer_matches(b.answer, prob.expected, prob.tol)
            baseline_rows.append(
                {
                    "pid": prob.pid,
                    "category": prob.category,
                    "expected": prob.expected,
                    "predicted": b.answer,
                    "correct": b_ok,
                    "wall_ms": round(b.total_wall_ms, 1),
                    "predicted_tokens": b.total_predicted_tokens,
                    "decode_tps": b.avg_decode_tps,
                }
            )

            a = agent.solve_anm_v2(prob.prompt)
            a_ok = answer_matches(a.answer, prob.expected, prob.tol)
            anm_rows.append(
                {
                    "pid": prob.pid,
                    "category": prob.category,
                    "routed_domain": a.domain,
                    "expected": prob.expected,
                    "predicted": a.answer,
                    "correct": a_ok,
                    "attempts": a.attempts,
                    "escalated": a.escalated,
                    "oracle_ok": a.oracle_ok,
                    "wall_ms": round(a.total_wall_ms, 1),
                    "cached_tokens": a.total_cached_tokens,
                    "predicted_tokens": a.total_predicted_tokens,
                    "decode_tps": a.avg_decode_tps,
                }
            )

        b_acc = round(100.0 * sum(r["correct"] for r in baseline_rows) / len(baseline_rows), 1)
        a_acc = round(100.0 * sum(r["correct"] for r in anm_rows) / len(anm_rows), 1)
        b_time_s = round(sum(r["wall_ms"] for r in baseline_rows) / 1000.0, 2)
        a_time_s = round(sum(r["wall_ms"] for r in anm_rows) / 1000.0, 2)
        escalations = sum(1 for r in anm_rows if r["escalated"])
        repaired_ok = sum(1 for r in anm_rows if r["escalated"] and r["correct"])

        return {
            "summary": {
                "total_problems": len(PHASE2_PROBLEMS),
                "baseline_correct": sum(r["correct"] for r in baseline_rows),
                "baseline_accuracy_pct": b_acc,
                "baseline_total_time_s": b_time_s,
                "baseline_avg_tps": round(
                    sum(r["decode_tps"] for r in baseline_rows) / len(baseline_rows), 2
                ),
                "anm_v2_correct": sum(r["correct"] for r in anm_rows),
                "anm_v2_accuracy_pct": a_acc,
                "anm_v2_total_time_s": a_time_s,
                "anm_v2_avg_tps": round(
                    sum(r["decode_tps"] for r in anm_rows) / len(anm_rows), 2
                ),
                "anm_v2_escalations": escalations,
                "anm_v2_repaired_success": repaired_ok,
                "star_candidates_collected": mem.star_ready_counts(),
            },
            "baseline_per_problem": baseline_rows,
            "anm_v2_per_problem": anm_rows,
        }
    finally:
        mem.close()


def run_exp_2_2b_real_lora_hotswap(server_bin: Path, model_path: Path, lora_dir: Path) -> dict:
    """Load 2 real rank-16 GGUF LoRA adapters into llama-server and measure real VRAM + hot-swap latency."""
    lora_code = write_gguf_lora_adapter(lora_dir / "qwen2_code_r16.gguf", rank=16, seed=101)
    lora_math = write_gguf_lora_adapter(lora_dir / "qwen2_math_r16.gguf", rank=16, seed=202)
    adapter_mb = round(lora_code.stat().st_size / (1024 * 1024), 2)

    # Measure baseline VRAM without LoRA vs with 2 LoRAs loaded
    with LlamaServerBackend(server_bin, model_path, n_gpu_layers=99, ctx_size=2048, threads=6) as llm_base:
        vram_no_lora = llm_base.vram_used_mib

    with LlamaServerBackend(
        server_bin,
        model_path,
        n_gpu_layers=99,
        ctx_size=2048,
        threads=6,
        lora_paths=[lora_code, lora_math],
        lora_init_without_apply=True,
    ) as llm_lora:
        vram_with_loras = llm_lora.vram_used_mib
        adapters = llm_lora.list_lora_adapters()

        # Warmup base
        base_gen = llm_lora.raw_complete("Explain PCIe 3.0 x8 in one sentence:", max_tokens=32, temperature=0.0)

        # Hot-swap to adapter 0 (CODE) and measure API switch latency + active generation TPS
        _, swap_to_0_ms = llm_lora.set_lora_adapters([{"id": 0, "scale": 1.0}, {"id": 1, "scale": 0.0}])
        gen_0 = llm_lora.raw_complete("Explain PCIe 3.0 x8 in one sentence:", max_tokens=32, temperature=0.0)

        # Hot-swap to adapter 1 (MATH)
        _, swap_to_1_ms = llm_lora.set_lora_adapters([{"id": 0, "scale": 0.0}, {"id": 1, "scale": 1.0}])
        gen_1 = llm_lora.raw_complete("Explain PCIe 3.0 x8 in one sentence:", max_tokens=32, temperature=0.0)

        # Hot-swap back to base (both scale=0)
        _, swap_to_base_ms = llm_lora.set_lora_adapters([{"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.0}])

    return {
        "adapters_loaded": len(adapters),
        "single_lora_file_mib": adapter_mb,
        "vram_no_lora_mib": vram_no_lora,
        "vram_with_2_loras_mib": vram_with_loras,
        "vram_delta_2_loras_mib": (
            (vram_with_loras - vram_no_lora)
            if (vram_with_loras is not None and vram_no_lora is not None)
            else None
        ),
        "swap_to_code_ms": round(swap_to_0_ms, 2),
        "swap_to_math_ms": round(swap_to_1_ms, 2),
        "swap_to_base_ms": round(swap_to_base_ms, 2),
        "base_decode_tps": round(base_gen.decode_tps, 2),
        "lora0_active_decode_tps": round(gen_0.decode_tps, 2),
        "lora1_active_decode_tps": round(gen_1.decode_tps, 2),
    }


def run_phase2_suite(root: Path) -> dict:
    server_bin = root / "bin" / "llama-cpp" / "llama-server.exe"
    model_path = root / "models" / "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    exp21 = run_exp_2_1_roofline_validation(server_bin, model_path)
    exp22b = run_exp_2_2b_real_lora_hotswap(server_bin, model_path, lora_dir=results_dir / "loras")

    with LlamaServerBackend(server_bin, model_path, n_gpu_layers=99, ctx_size=4096, threads=6) as llm:
        exp22 = run_exp_2_2_kv_prefix_reuse(llm)
        exp23 = run_exp_2_3_intelligence_benchmark(llm, db_path=results_dir / "phase2_memory.sqlite")

    payload = {
        "model": model_path.name,
        "exp_2_1_roofline_validation": exp21,
        "exp_2_2_kv_prefix_reuse": exp22,
        "exp_2_2b_real_lora_hotswap": exp22b,
        "exp_2_3_intelligence_benchmark": exp23,
    }
    (results_dir / "phase2_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    out = run_phase2_suite(Path(__file__).resolve().parent.parent)
    print(json.dumps(
        {
            "exp_2_1": out["exp_2_1_roofline_validation"],
            "exp_2_2": out["exp_2_2_kv_prefix_reuse"],
            "exp_2_2b_lora": out["exp_2_2b_real_lora_hotswap"],
            "exp_2_3_summary": out["exp_2_3_intelligence_benchmark"]["summary"],
        },
        indent=2,
    ))
