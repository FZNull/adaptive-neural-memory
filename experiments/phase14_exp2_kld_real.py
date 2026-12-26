"""Phase 14 — Exp 14.2: Exact Real KL-Divergence (KLD) & Perplexity via llama-perplexity.exe
on a SHA256-hashed Spanish + Python/Systems Evaluation Corpus.

Tests against Gold Reference (`Qwen3-30B-A3B Q4_K_M Top-8`, f16 KV):
1. `Qwen3-30B-A3B IQ3_XXS Top-8` (q4_0 KV)
2. `Qwen3-30B-A3B IQ2_M Top-8` (q4_0 KV)
3. `Qwen3-30B-A3B IQ2_M Top-7` (q4_0 KV)
4. `Qwen3-30B-A3B IQ2_M Top-6` (q4_0 KV)
5. `Qwen3-30B-A3B IQ2_M Top-5` (q4_0 KV)
6. `Qwen3-30B-A3B IQ2_M Top-6` (`-ctk q8_0 -ctv q4_0` asymmetric KV!)
Plus live decode speed check comparing `-ctk q8_0 -ctv q4_0` vs `-ctk q4_0 -ctv q4_0` (CUDA FA check).
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anm.core.backend import UniversalEngine
from anm.core.registry import discover_models

OUT_DIR = ROOT / "results" / "phase14"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CORPUS_PATH = OUT_DIR / "eval_corpus_es_code.txt"
LOGITS_PATH = OUT_DIR / "ref_qwen3_30b_q4km_top8.logits"
OUT_JSON = OUT_DIR / "exp2_kld_real.json"
PPL_BIN = ROOT / "bin" / "llama-cpp" / "llama-perplexity.exe"

# 8 chunks × 512 ctx = 4,096 tokens (~2.4 GB logits file, fast ~2 min full sweep, auto-deleted after KLD)
CHUNKS = 8
CTX_PPL = 512


def build_eval_corpus() -> tuple[Path, str]:
    """Assemble a clean, non-repeating Spanish technical prose + Python code corpus."""
    parts: list[str] = []
    sources = [
        ROOT / "docs" / "INFORME_INVESTIGACION_ANM.md",
        ROOT / "docs" / "FASE10_MOE_EXTREMO_TOPK_DFLASH_Y_HIPOCAMPO.md",
        ROOT / "anm" / "core" / "backend.py",
        ROOT / "anm" / "core" / "memory.py",
        ROOT / "anm" / "roofline.py",
        ROOT / "anm" / "quant.py",
    ]
    for p in sources:
        if p.exists():
            parts.append(p.read_text(encoding="utf-8", errors="replace")[:9500])
    text = "\n\n".join(parts)
    CORPUS_PATH.write_text(text, encoding="utf-8")
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return CORPUS_PATH, sha


def parse_ppl_and_kld(stdout_txt: str, stderr_txt: str) -> dict[str, Any]:
    res: dict[str, Any] = {}
    both = stdout_txt + "\n" + stderr_txt
    m_ppl = re.findall(r"Final estimate:\s*PPL\s*=\s*([\d.]+)\s*\+/-\s*([\d.]+)", both)
    if m_ppl:
        res["ppl"] = float(m_ppl[-1][0])
        res["ppl_se"] = float(m_ppl[-1][1])
    m_ppl_base = re.search(r"Final\s+PPL\s*\(base\)\s*:\s*([\d.]+)\s*[±+-]+\s*([\d.]+)", stdout_txt)
    if m_ppl_base:
        res["ppl_base"] = float(m_ppl_base.group(1))
    m_ppl_cur = re.search(r"Final\s+PPL\s*\(quant\)\s*:\s*([\d.]+)\s*[±+-]+\s*([\d.]+)", stdout_txt)
    if m_ppl_cur:
        res["ppl_quant"] = float(m_ppl_cur.group(1))
    m_kld = re.search(r"Mean\s+KLD\s*:\s*([-\d.]+)\s*(?:±|\+/-)\s*([\d.]+)", stdout_txt)
    if m_kld:
        res["mean_kld"] = float(m_kld.group(1))
        res["mean_kld_se"] = float(m_kld.group(2))
    m_max = re.search(r"Maximum\s+KLD\s*:\s*([-\d.]+)", stdout_txt)
    if m_max:
        res["max_kld"] = float(m_max.group(1))
    m_p99 = re.search(r"99\.0%\s+quantile\s*:\s*([-\d.]+)", stdout_txt)
    if m_p99:
        res["kld_p99"] = float(m_p99.group(1))
    m_med = re.search(r"Median\s+KLD\s*:\s*([-\d.]+)", stdout_txt)
    if m_med:
        res["median_kld"] = float(m_med.group(1))
    m_same = re.search(r"Same\s+top\s+p\s*:\s*([\d.]+)\s*(?:±|\+/-)\s*([\d.]+)\s*%", stdout_txt)
    if m_same:
        res["same_top1_pct"] = float(m_same.group(1))
        res["same_top1_se"] = float(m_same.group(2))
    m_rms = re.search(r"RMS\s+Δp\s*:\s*([\d.]+)\s*(?:±|\+/-)\s*([\d.]+)\s*%", stdout_txt)
    if m_rms:
        res["rms_delta_p_pct"] = float(m_rms.group(1))
    res["kld_stdout"] = stdout_txt.strip()[-1800:]
    return res


def run_perplexity_cmd(label: str, cmd: list[str]) -> dict[str, Any]:
    print(f"\n--- [KLD] {label} ---", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
    elapsed_s = round(time.perf_counter() - t0, 1)
    parsed = parse_ppl_and_kld(proc.stdout or "", proc.stderr or "")
    parsed["label"] = label
    parsed["rc"] = proc.returncode
    parsed["elapsed_s"] = elapsed_s
    print(f"  result ({elapsed_s}s, rc={proc.returncode}): {json.dumps({k: v for k, v in parsed.items() if k != 'kld_stdout'})}", flush=True)
    return parsed


def main() -> None:
    corpus_path, sha = build_eval_corpus()
    print(f"[Exp 14.2] Corpus: {corpus_path.name} ({corpus_path.stat().st_size} bytes, sha256={sha[:16]})", flush=True)

    m_q4 = ROOT / "models" / "phase12_3tier" / "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
    m_iq3 = ROOT / "models" / "phase12_3tier" / "Qwen3-30B-A3B-Instruct-2507-UD-IQ3_XXS.gguf"
    m_iq2 = ROOT / "models" / "Qwen3-30B-A3B-Instruct-2507-UD-IQ2_M.gguf"

    runs: list[dict[str, Any]] = []

    def _save(asym_speed: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {
            "ts": time.time(),
            "corpus_sha256": sha,
            "chunks": CHUNKS,
            "ctx_ppl": CTX_PPL,
            "runs": runs,
        }
        if asym_speed is not None:
            payload["asymmetric_kv_speed_check"] = asym_speed
        OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # 1. Gold Reference: Q4_K_M Top-8 (f16 KV) -> saves logits for exact KLD
    ref_cmd = [
        str(PPL_BIN),
        "-m", str(m_q4),
        "-f", str(corpus_path),
        "-ngl", "99",
        "--cpu-moe",
        "--moe-cache-mib", "4200",
        "--moe-cache-cpu-share", "0",
        "-c", str(CTX_PPL),
        "-ub", "512",
        "-t", "6",
        "-fa", "on",
        "--chunks", str(CHUNKS),
        "--save-all-logits", str(LOGITS_PATH),
    ]
    runs.append(run_perplexity_cmd("REF_Q4_K_M_Top8_f16KV", ref_cmd))
    _save()

    if not LOGITS_PATH.exists():
        print("FATAL: reference logits file was not created!", flush=True)
        return

    # 2. Evaluate quantizations, Top-K levels, and asymmetric KV (-ctk q8_0 -ctv q4_0) against Q4_K_M reference
    candidates = [
        ("IQ3_XXS_Top8_q4KV", m_iq3, 8, "q4_0", "q4_0"),
        ("IQ2_M_Top8_q4KV", m_iq2, 8, "q4_0", "q4_0"),
        ("IQ2_M_Top7_q4KV", m_iq2, 7, "q4_0", "q4_0"),
        ("IQ2_M_Top6_q4KV", m_iq2, 6, "q4_0", "q4_0"),
        ("IQ2_M_Top5_q4KV", m_iq2, 5, "q4_0", "q4_0"),
        ("IQ2_M_Top6_q8K_q4V", m_iq2, 6, "q8_0", "q4_0"),
    ]
    for label, mp, topk, ctk, ctv in candidates:
        cmd = [
            str(PPL_BIN),
            "-m", str(mp),
            "-f", str(corpus_path),
            "-ngl", "99",
            "--cpu-moe",
            "--moe-cache-mib", "4400",
            "--moe-cache-cpu-share", "0",
            "-c", str(CTX_PPL),
            "-ub", "512",
            "-t", "6",
            "-fa", "on",
            "-ctk", ctk,
            "-ctv", ctv,
            "--chunks", str(CHUNKS),
            "--kl-divergence-base", str(LOGITS_PATH),
            "--kl-divergence",
        ]
        if topk != 8:
            cmd.extend(["--override-kv", f"qwen3moe.expert_used_count=int:{topk}"])
        runs.append(run_perplexity_cmd(label, cmd))
        _save()

    # Clean up Qwen3-30B multi-GB temporary logits file once KLD evaluations finish
    try:
        LOGITS_PATH.unlink(missing_ok=True)
    except Exception:
        pass

    # 2b. Qwen3.5-35B-A3B Hybrid DeltaNet+MoE: KLD of Top-6 & Top-4 vs Top-8 (dense shared expert safety net!)
    m_35b = ROOT / "models" / "qwen35_35b" / "Qwen3.5-35B-A3B-UD-IQ2_M.gguf"
    logits_35b = OUT_DIR / "ref_qwen35_35b_top8.logits"
    if m_35b.exists():
        ref35_cmd = [
            str(PPL_BIN),
            "-m", str(m_35b),
            "-f", str(corpus_path),
            "-ngl", "99",
            "--cpu-moe",
            "--moe-cache-mib", "4400",
            "--moe-cache-cpu-share", "0",
            "-c", str(CTX_PPL),
            "-ub", "512",
            "-t", "6",
            "-fa", "on",
            "-ctk", "q4_0",
            "-ctv", "q4_0",
            "--chunks", "8",
            "--save-all-logits", str(logits_35b),
        ]
        runs.append(run_perplexity_cmd("REF_Qwen35_35B_IQ2M_Top8", ref35_cmd))
        _save()
        if logits_35b.exists():
            for topk in (6, 4):
                cmd35 = [
                    str(PPL_BIN),
                    "-m", str(m_35b),
                    "-f", str(corpus_path),
                    "-ngl", "99",
                    "--cpu-moe",
                    "--moe-cache-mib", "4400",
                    "--moe-cache-cpu-share", "0",
                    "-c", str(CTX_PPL),
                    "-ub", "512",
                    "-t", "6",
                    "-fa", "on",
                    "-ctk", "q4_0",
                    "-ctv", "q4_0",
                    "--override-kv", f"qwen35moe.expert_used_count=int:{topk}",
                    "--chunks", "8",
                    "--kl-divergence-base", str(logits_35b),
                    "--kl-divergence",
                ]
                runs.append(run_perplexity_cmd(f"Qwen35_35B_IQ2M_Top{topk}_vs_Top8", cmd35))
                _save()
            try:
                logits_35b.unlink(missing_ok=True)
            except Exception:
                pass

    print(f"\n[Exp 14.2 COMPLETE] Saved to {OUT_JSON}", flush=True)
    return

    # 3. Quick CUDA Flash-Attention speed check: -ctk q8_0 -ctv q4_0 vs -ctk q4_0 -ctv q4_0 on Qwen3-30B @ 32K
    profs = discover_models(ROOT)
    base = profs["qwen3_30b_moe"]
    asym_speed: dict[str, Any] = {}
    for tag, ctk, ctv in [("q4_0_q4_0", "q4_0", "q4_0"), ("q8_0_q4_0", "q8_0", "q4_0")]:
        p = replace(base, cache_type_k=ctk, cache_type_v=ctv, ubatch_size=1024, moe_cache_mib=4200)
        eng = UniversalEngine(ROOT / "bin" / "llama-cpp" / "llama-server.exe", p, parallel_slots=1, cache_ram_mib=0, auto_size_vram=False)
        try:
            eng.start(timeout_s=120.0)
            r = eng.chat_complete(
                [{"role": "user", "content": "Explica en 5 viñetas técnicas cómo funciona FlashAttention-2 y por qué reduce lecturas HBM."}],
                max_tokens=160,
                temperature=0.0,
                logprobs=False,
                cache_prompt=False,
            )
            asym_speed[tag] = {"decode_tps": r.decode_tps, "ttft_ms": r.ttft_ms, "vram_mib": eng.vram_used_mib}
            print(f"[KV Speed Check] {tag}: {r.decode_tps} tok/s | vram={eng.vram_used_mib}MiB", flush=True)
        finally:
            eng.stop()
            time.sleep(1.0)
    _save(asym_speed=asym_speed)
    print(f"\n[Exp 14.2 COMPLETE] Saved to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
