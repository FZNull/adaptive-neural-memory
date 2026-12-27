"""Phase 16 — Exp 16.2: True Cache-Conditional KLD of ANM ColdSkip (`llama-perplexity -ub 1`).

Directly addresses Claude Opus xhigh's #1 methodological critique:
Previously, `llama-perplexity` ran at `-ub 512 > max_batch=32`, so `llama-moe-cache::copy()`
never executed and ColdSkip KLD was approximated by unconditional `ANM_TOPK_MIN_W`.

Running `llama-perplexity` at **`-ub 1`** forces EVERY token through `llama-moe-cache::copy()`,
measuring the **exact true cache-conditional KLD** of `ANM_COLD_MIN_W = 0.06, 0.08, 0.10`
versus `Static Top-6` and `LLAMA_MOE_CACHE_IN_GRAPH=0` (`0%` loss verification!) under the
exact same live RTX 4060 VRAM cache budget (`4400 / 4600 MiB`).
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
OUT_DIR = ROOT / "results" / "phase16"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "exp16_2_true_coldskip_kld_ub1.json"

ENV_KEYS = ("ANM_TOPK_MIN_W", "ANM_COLD_MIN_W", "ANM_P1_TOPK", "ANM_P1_BOOKEND", "LLAMA_MOE_CACHE_IN_GRAPH")


def parse_kld(stdout_txt: str, stderr_txt: str) -> dict[str, Any]:
    res: dict[str, Any] = {}
    both = stdout_txt + "\n" + stderr_txt
    m_ppl = re.findall(r"Final estimate:\s*PPL\s*=\s*([\d.]+)\s*\+/-\s*([\d.]+)", both)
    if m_ppl:
        res["ppl"] = float(m_ppl[-1][0])
    m_mppl = re.search(r"Mean PPL\(Q\)\s*:\s*([\d.]+)\s*(?:±|\+/-)\s*([\d.]+)", stdout_txt)
    if m_mppl:
        res["ppl_q"] = float(m_mppl.group(1))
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
    m_cs = re.findall(r"\[ANM-v9 Cold-Skip\].*", both)
    if m_cs:
        res["cold_skip_stats"] = m_cs[-1].strip()
    return res


def run_one(label: str, cmd: list[str], extra_env: dict[str, str] | None = None) -> dict[str, Any]:
    env = os.environ.copy()
    for k in ENV_KEYS:
        env.pop(k, None)
    if extra_env:
        env.update(extra_env)
    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=420)
    dt = round(time.perf_counter() - t0, 1)
    r = parse_kld(p.stdout or "", p.stderr or "")
    r.update({"label": label, "env": extra_env or {}, "rc": p.returncode, "elapsed_s": dt})
    if p.returncode != 0:
        r["err_tail"] = (p.stderr or "")[-600:]
    print(f"  [UB1-KLD {label}] ({dt}s rc={p.returncode}): {json.dumps(r)}", flush=True)
    return r


def main() -> None:
    if OUT_JSON.exists():
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        results.setdefault("runs", [])
    else:
        results = {"ts": time.time(), "chunks": 4, "ubatch": 1, "runs": []}

    done_labels = {r["label"] for r in results["runs"] if r.get("rc") == 0}

    def _save() -> None:
        OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Measure on BOTH Qwen3.5-35B-A3B (IQ2_M, 4600 MiB) AND Qwen3-30B-A3B (IQ3_XXS 12.9 GB, 4600 MiB tight cache!)
    models = [
        ("Qwen35_35B_IQ2M", ROOT / "models" / "qwen35_35b" / "Qwen3.5-35B-A3B-UD-IQ2_M.gguf", "qwen35moe", 4600),
        ("Qwen3_30B_IQ3XXS", ROOT / "models" / "phase12_3tier" / "Qwen3-30B-A3B-Instruct-2507-UD-IQ3_XXS.gguf", "qwen3moe", 4600),
    ]
    for tag, mpath, arch, cmib in models:
        needed = [
            f"{tag}_Top8_HostPath_ub1",
            f"{tag}_Static_Top6_ub1",
            f"{tag}_TRUE_ColdSkip_0.06_ub1",
            f"{tag}_TRUE_ColdSkip_0.08_ub1",
            f"{tag}_TRUE_ColdSkip_0.10_ub1",
        ]
        if all(lbl in done_labels for lbl in needed):
            print(f"[SKIP] {tag} already complete in {OUT_JSON}", flush=True)
            continue
        print(f"\n=== TRUE CACHE-CONDITIONAL KLD (-ub 1, 4 chunks=2048 tok): {tag} (cache={cmib} MiB) ===", flush=True)
        logits_f = OUT_DIR / f"tmp_ub1_ref_{tag}.logits"
        base = [
            str(PPL_BIN), "-m", str(mpath), "-f", str(CORPUS),
            "-ngl", "99", "--cpu-moe", "--moe-cache-mib", str(cmib), "--moe-cache-cpu-share", "0",
            "-c", "512", "-b", "1", "-ub", "1", "-t", "6", "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "--chunks", "4",
        ]
        # Ref: Stock Top-8 (in_graph=1) at -ub 1
        ref_lbl = f"{tag}_REF_Top8_InGraph1_ub1"
        results["runs"] = [r for r in results["runs"] if r.get("label") != ref_lbl]
        results["runs"].append(run_one(ref_lbl, base + ["--save-all-logits", str(logits_f)]))
        _save()
        if logits_f.exists():
            kld_tail = ["--kl-divergence-base", str(logits_f), "--kl-divergence"]
            if f"{tag}_Top8_HostPath_ub1" not in done_labels:
                results["runs"].append(run_one(f"{tag}_Top8_HostPath_ub1", base + kld_tail, {"LLAMA_MOE_CACHE_IN_GRAPH": "0"}))
                _save()
            if f"{tag}_Static_Top6_ub1" not in done_labels:
                results["runs"].append(
                    run_one(
                        f"{tag}_Static_Top6_ub1",
                        base + ["--override-kv", f"{arch}.expert_used_count=int:6"] + kld_tail,
                        {"LLAMA_MOE_CACHE_IN_GRAPH": "0"},
                    )
                )
                _save()
            for cmw in ("0.06", "0.08", "0.10"):
                lbl = f"{tag}_TRUE_ColdSkip_{cmw}_ub1"
                if lbl not in done_labels:
                    results["runs"].append(run_one(lbl, base + kld_tail, {"ANM_COLD_MIN_W": cmw}))
                    _save()
            logits_f.unlink(missing_ok=True)

    print(f"\n[Exp 16.2 COMPLETE] Saved to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
