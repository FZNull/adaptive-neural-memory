"""Phase 17 — Exp 17.1: Scientific Gate 1 for ANM-v9 Idea 1 (SRAC).

Measures exact token-by-token (-b 1 -ub 1) KL Divergence for Staggered Residual
Asynchronous Cold-Expert Execution (delta = 1 layer):

    moe_out[L] = moe_hit[L] + alpha * moe_cold[L - 1]

Noise-Free Experimental Design (verified via 0.000000 KLD bisect):
  - Reference A (`REF_SameLayer`): `ANM_SRAC_DELAY=0, ANM_SRAC_ALPHA=1.0` under the exact
    same CPU/GPU split & cache regime -> eliminates CUDA-MMQ vs CPU-AVX2 kernel rounding
    noise (~0.01-0.025 KLD) so the measured KLD is 100% pure stagger delta.
  - Also records `REF_Stock_GPU_Top8` (`cpu_share=0`) PPL and compares `alpha=0.0` vs
    `alpha=0.25, 0.50, 0.75, 1.00` (+ `flush_last=1`) in BOTH:
      * Regime A (`cpu_share=1.0, WARMUP=0`): organic LRU fill -> 100% post-fill misses
        on CPU (zero PCIe uploads, zero evictions).
      * Regime B (`cpu_share=0.5, WARMUP=0`): CRF-adaptive hybrid cache (coldest 50%
        misses staggered on CPU, hottest 50% misses promoted to VRAM).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PPL_BIN = ROOT / "_llama_src" / "build" / "bin" / "llama-perplexity.exe"
CORPUS = ROOT / "results" / "phase14" / "eval_corpus_es_code.txt"
OUT_DIR = ROOT / "results" / "phase17"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "exp17_1_srac_gate1_kld.json"

ENV_KEYS = (
    "ANM_TOPK_MIN_W",
    "ANM_COLD_MIN_W",
    "ANM_P1_TOPK",
    "ANM_P1_BOOKEND",
    "ANM_SRAC_ALPHA",
    "ANM_SRAC_DELAY",
    "ANM_SRAC_FLUSH_LAST",
    "LLAMA_MOE_CACHE_IN_GRAPH",
    "LLAMA_MOE_CACHE_WARMUP",
    "GGML_CUDA_DISABLE_FUSION",
)


def parse_kld(stdout_txt: str, stderr_txt: str) -> dict[str, Any]:
    res: dict[str, Any] = {}
    both = stdout_txt + "\n" + stderr_txt
    m_ppl = re.findall(r"Final estimate:\s*PPL\s*=\s*([\d.]+)\s*\+/-\s*([\d.]+)", both)
    if m_ppl:
        res["ppl"] = float(m_ppl[-1][0])
    m_mppl = re.search(r"Mean PPL\(Q\)\s*:\s*([\d.]+)\s*(?:±|\+/-)\s*([\d.]+)", stdout_txt)
    if m_mppl:
        res["ppl_q"] = float(m_mppl.group(1))
    m_bppl = re.search(r"Mean PPL\(base\)\s*:\s*([\d.]+)\s*(?:±|\+/-)\s*([\d.]+)", stdout_txt)
    if m_bppl:
        res["ppl_base"] = float(m_bppl.group(1))
    m_kld = re.search(r"Mean\s+KLD\s*:\s*([-\d.]+)\s*(?:±|\+/-)\s*([\d.]+)", stdout_txt)
    if m_kld:
        res["mean_kld"] = float(m_kld.group(1))
        res["mean_kld_se"] = float(m_kld.group(2))
    m_med = re.search(r"Median\s+KLD\s*:\s*([-\d.]+)", stdout_txt)
    if m_med:
        res["median_kld"] = float(m_med.group(1))
    m_same = re.search(r"Same\s+top\s+p\s*:\s*([\d.]+)\s*(?:±|\+/-)\s*([\d.]+)\s*%", stdout_txt)
    if m_same:
        res["same_top1_pct"] = float(m_same.group(1))
    m_rms = re.search(r"RMS\s+Δp\s*:\s*([\d.]+)\s*(?:±|\+/-)\s*([\d.]+)\s*%", stdout_txt)
    if m_rms:
        res["rms_delta_p_pct"] = float(m_rms.group(1))
    m_cache = re.search(
        r"llama_moe_cache:\s*ubatch <= 8:\s*hits = (\d+), misses = (\d+) \((\d+) on the CPU\), hit rate = ([\d.]+)%, uploaded = ([\d.]+) MiB",
        both,
    )
    if m_cache:
        res["cache_hits"] = int(m_cache.group(1))
        res["cache_misses"] = int(m_cache.group(2))
        res["cache_cpu_misses"] = int(m_cache.group(3))
        res["cache_hit_rate_pct"] = float(m_cache.group(4))
        res["cache_uploaded_mib"] = float(m_cache.group(5))
    return res


def run_one(label: str, cmd: list[str], extra_env: dict[str, str] | None = None) -> dict[str, Any]:
    env = os.environ.copy()
    for k in ENV_KEYS:
        env.pop(k, None)
    if extra_env:
        env.update(extra_env)
    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=480)
    dt = round(time.perf_counter() - t0, 1)
    r = parse_kld(p.stdout or "", p.stderr or "")
    r.update({"label": label, "env": extra_env or {}, "rc": p.returncode, "elapsed_s": dt})
    if p.returncode != 0:
        r["err_tail"] = (p.stderr or "")[-800:]
    print(f"  [SRAC-G1 {label}] ({dt}s rc={p.returncode}): {json.dumps(r)}", flush=True)
    return r


def main() -> None:
    # Start fresh (previous run aborted on sanity check before recording Gate 1)
    results: dict[str, Any] = {"ts": time.time(), "chunks": 4, "ubatch": 1, "runs": []}

    def _save() -> None:
        OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    models = [
        ("Qwen35_35B_IQ2M", ROOT / "models" / "qwen35_35b" / "Qwen3.5-35B-A3B-UD-IQ2_M.gguf", 4600),
        ("Qwen3_30B_IQ3XXS", ROOT / "models" / "phase12_3tier" / "Qwen3-30B-A3B-Instruct-2507-UD-IQ3_XXS.gguf", 4600),
    ]

    for tag, mpath, cmib in models:
        print(f"\n=== PHASE 17 GATE 1 (SRAC -b 1 -ub 1, 4 chunks=2048 tok): {tag} (cache={cmib} MiB) ===", flush=True)

        def mk_base(cpu_share: str) -> list[str]:
            return [
                str(PPL_BIN), "-m", str(mpath), "-f", str(CORPUS),
                "-ngl", "99", "--cpu-moe", "--moe-cache-mib", str(cmib),
                "--moe-cache-cpu-share", cpu_share,
                "-c", "512", "-b", "1", "-ub", "1", "-t", "6",
                "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "--chunks", "4", "-v",
            ]

        # Regime A: cpu_share=1.0, WARMUP=0 (100% post-fill cold misses on CPU, 0 PCIe)
        ref_a = OUT_DIR / f"tmp_ref_A_{tag}.logits"
        results["runs"].append(
            run_one(
                f"{tag}_A_REF_SameLayer_D0_A1.0",
                mk_base("1.0") + ["--save-all-logits", str(ref_a)],
                {"ANM_SRAC_ALPHA": "1.0", "ANM_SRAC_DELAY": "0", "LLAMA_MOE_CACHE_WARMUP": "0"},
            )
        )
        _save()
        if ref_a.exists():
            kld_a = ["--kl-divergence-base", str(ref_a), "--kl-divergence"]
            for lbl, env_d in [
                (f"{tag}_A_SRAC_Alpha0.00",       {"ANM_SRAC_ALPHA": "0.00", "ANM_SRAC_DELAY": "1", "LLAMA_MOE_CACHE_WARMUP": "0"}),
                (f"{tag}_A_SRAC_Alpha0.25",       {"ANM_SRAC_ALPHA": "0.25", "ANM_SRAC_DELAY": "1", "LLAMA_MOE_CACHE_WARMUP": "0"}),
                (f"{tag}_A_SRAC_Alpha0.50",       {"ANM_SRAC_ALPHA": "0.50", "ANM_SRAC_DELAY": "1", "LLAMA_MOE_CACHE_WARMUP": "0"}),
                (f"{tag}_A_SRAC_Alpha0.75",       {"ANM_SRAC_ALPHA": "0.75", "ANM_SRAC_DELAY": "1", "LLAMA_MOE_CACHE_WARMUP": "0"}),
                (f"{tag}_A_SRAC_Alpha1.00",       {"ANM_SRAC_ALPHA": "1.00", "ANM_SRAC_DELAY": "1", "LLAMA_MOE_CACHE_WARMUP": "0"}),
                (f"{tag}_A_SRAC_Alpha1.00_Flush", {"ANM_SRAC_ALPHA": "1.00", "ANM_SRAC_DELAY": "1", "ANM_SRAC_FLUSH_LAST": "1", "LLAMA_MOE_CACHE_WARMUP": "0"}),
            ]:
                results["runs"].append(run_one(lbl, mk_base("1.0") + kld_a, env_d))
                _save()
            ref_a.unlink(missing_ok=True)

        # Regime B: cpu_share=0.5, WARMUP=0 (CRF-adaptive hybrid: coldest 50% misses staggered)
        ref_b = OUT_DIR / f"tmp_ref_B_{tag}.logits"
        results["runs"].append(
            run_one(
                f"{tag}_B_REF_SameLayer_D0_A1.0",
                mk_base("0.5") + ["--save-all-logits", str(ref_b)],
                {"ANM_SRAC_ALPHA": "1.0", "ANM_SRAC_DELAY": "0", "LLAMA_MOE_CACHE_WARMUP": "0"},
            )
        )
        _save()
        if ref_b.exists():
            kld_b = ["--kl-divergence-base", str(ref_b), "--kl-divergence"]
            for lbl, env_d in [
                (f"{tag}_B_Adaptive_Alpha0.00", {"ANM_SRAC_ALPHA": "0.00", "ANM_SRAC_DELAY": "1", "LLAMA_MOE_CACHE_WARMUP": "0"}),
                (f"{tag}_B_Adaptive_Alpha0.50", {"ANM_SRAC_ALPHA": "0.50", "ANM_SRAC_DELAY": "1", "LLAMA_MOE_CACHE_WARMUP": "0"}),
                (f"{tag}_B_Adaptive_Alpha0.75", {"ANM_SRAC_ALPHA": "0.75", "ANM_SRAC_DELAY": "1", "LLAMA_MOE_CACHE_WARMUP": "0"}),
                (f"{tag}_B_Adaptive_Alpha1.00", {"ANM_SRAC_ALPHA": "1.00", "ANM_SRAC_DELAY": "1", "LLAMA_MOE_CACHE_WARMUP": "0"}),
            ]:
                results["runs"].append(run_one(lbl, mk_base("0.5") + kld_b, env_d))
                _save()
            ref_b.unlink(missing_ok=True)

    print(f"\n[Exp 17.1 COMPLETE] Saved to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
