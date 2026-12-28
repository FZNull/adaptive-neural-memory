"""Phase 17 — Exp 17.2: Live RTX 4060 Benchmark & Exact KLD of Hardware-Async SRAC + ColdSkip.

Tests the unified ANM-v9 C++ engine (`ANM_SRAC_ASYNC=1` with CUDA side-stream `host_call`/`host_add`,
Final-Layer Flush Law, and unified ColdSkip pre-filtering) across ALL THREE RTX 4060 memory tiers:
  1. Tier 1 (RAM-resident): Qwen3.5-35B-A3B IQ2_M (10.6 GB, cache=4600 MiB)
  2. Tier 2 (Tight RAM):    Qwen3-30B-A3B IQ3_XXS (12.9 GB, cache=4600 MiB)
  3. Tier 3 (3-Tier NVMe):  Qwen3-30B-A3B Q4_K_M  (18.6 GB, cache=4400 MiB — exceeds 8 GB VRAM & 16 GB RAM!)

Also runs exact `-b 1 -ub 1` (4 chunks = 2,048 tokens) KLD verification of:
  - Hardware-Async SRAC (`ANM_SRAC_ASYNC=1, DELAY=0` vs `DELAY=1`)
  - Unified `SRAC + ColdSkip 0.08` (`ANM_SRAC_ASYNC=1, DELAY=1, ANM_COLD_MIN_W=0.08`)
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BIN_DIR = ROOT / "_llama_src" / "build" / "bin"
SRV_BIN = BIN_DIR / "llama-server.exe"
PPL_BIN = BIN_DIR / "llama-perplexity.exe"
CORPUS = ROOT / "results" / "phase14" / "eval_corpus_es_code.txt"
OUT_DIR = ROOT / "results" / "phase17"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "exp17_2_async_srac_bench.json"

ENV_KEYS = (
    "ANM_TOPK_MIN_W",
    "ANM_COLD_MIN_W",
    "ANM_P1_TOPK",
    "ANM_P1_BOOKEND",
    "ANM_SRAC_ASYNC",
    "ANM_SRAC_ALPHA",
    "ANM_SRAC_DELAY",
    "ANM_SRAC_FLUSH_LAST",
    "LLAMA_MOE_CACHE_IN_GRAPH",
    "LLAMA_MOE_CACHE_WARMUP",
)

PROMPTS = [
    "Escribe una implementación limpia en Python de un árbol AVL con inserción y rotaciones, explicando cada paso en español.",
    "Explica en detalle cómo funciona la arquitectura de memoria virtual con tablas de páginas multinivel, TLB y page faults en Linux.",
    "Resuelve paso a paso: un sistema MoE tiene 48 capas, 128 expertos y caché VRAM de 4.4 GiB con 25% de misses; calcula la latencia en PCIe 3.0 x8.",
    "Diseña un planificador lock-free tipo ring buffer SPSC en C++17 con memory_order_acquire y memory_order_release, explicando por qué evita data races.",
]


def query_vram_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def wait_health(port: int, proc: subprocess.Popen[str], timeout_s: float = 150.0) -> bool:
    t0 = time.perf_counter()
    url = f"http://127.0.0.1:{port}/health"
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.4)
    return False


def chat_req(port: int, prompt: str, max_tokens: int = 200, no_think: bool = False) -> dict[str, Any]:
    body: dict[str, Any] = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "cache_prompt": False,
    }
    if no_think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=240.0) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    wall = time.perf_counter() - t0
    tim = res.get("timings") or {}
    return {
        "tps": round(float(tim.get("predicted_per_second") or 0.0), 2),
        "ptps": round(float(tim.get("prompt_per_second") or 0.0), 2),
        "n_pred": int(tim.get("predicted_n") or 0),
        "wall_s": round(wall, 2),
    }


def run_server_case(
    label: str,
    model_path: Path,
    cache_mib: int,
    cpu_share: str,
    no_think: bool,
    extra_env: dict[str, str] | None = None,
    port: int = 8097,
) -> dict[str, Any]:
    env = os.environ.copy()
    for k in ENV_KEYS:
        env.pop(k, None)
    if extra_env:
        env.update(extra_env)

    cmd = [
        str(SRV_BIN),
        "-m", str(model_path),
        "-ngl", "99",
        "--cpu-moe",
        "--moe-cache-mib", str(cache_mib),
        "--moe-cache-cpu-share", cpu_share,
        "-c", "4096",
        "-b", "512",
        "-ub", "256",
        "-t", "6",
        "-fa", "on",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "-np", "1",
        "-cram", "0",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    log_path = OUT_DIR / f"tmp_srv_{label}.log"
    out: dict[str, Any] = {"label": label, "cpu_share": cpu_share, "env": extra_env or {}}
    t_boot = time.perf_counter()
    with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, text=True)
        try:
            if not wait_health(port, proc, timeout_s=180.0):
                out["error"] = "health_timeout_or_exit"
                return out
            out["boot_s"] = round(time.perf_counter() - t_boot, 2)
            per_prompt = []
            for pr in PROMPTS:
                per_prompt.append(chat_req(port, pr, max_tokens=200, no_think=no_think))
            tps_all = [x["tps"] for x in per_prompt if x["tps"] > 0]
            out["per_prompt"] = per_prompt
            out["avg_tps"] = round(sum(tps_all) / len(tps_all), 2) if tps_all else 0.0
            out["warm_tps"] = round(sum(tps_all[1:]) / len(tps_all[1:]), 2) if len(tps_all) > 1 else out["avg_tps"]
            out["peak_tps"] = max(tps_all) if tps_all else 0.0
            out["vram_mib"] = query_vram_mib()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

    txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    m_cache = re.findall(r"llama_moe_cache:\s*ubatch <= 8:.*", txt)
    if m_cache:
        out["cache_log"] = m_cache[-1].strip()
    m_srac = re.findall(r"llama_moe_cache:\s*\[ANM-v9 Async SRAC\].*", txt)
    if m_srac:
        out["srac_log"] = m_srac[-1].strip()
    m_cs = re.findall(r"\[ANM-v9 Cold-Skip\].*", txt)
    if m_cs:
        out["cold_skip_log"] = m_cs[-1].strip()
    log_path.unlink(missing_ok=True)
    print(
        f"  [LIVE {label:38s}] avg={out.get('avg_tps', 0):6.2f} warm={out.get('warm_tps', 0):6.2f} "
        f"peak={out.get('peak_tps', 0):6.2f} tok/s | vram={out.get('vram_mib')} MiB | "
        f"{out.get('srac_log') or out.get('cold_skip_log') or out.get('cache_log', '')}",
        flush=True,
    )
    return out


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
    m_same = re.search(r"Same\s+top\s+p\s*:\s*([\d.]+)\s*(?:±|\+/-)\s*([\d.]+)\s*%", stdout_txt)
    if m_same:
        res["same_top1_pct"] = float(m_same.group(1))
    m_srac = re.findall(r"llama_moe_cache:\s*\[ANM-v9 Async SRAC\].*", both)
    if m_srac:
        res["srac_log"] = m_srac[-1].strip()
    m_cache = re.findall(r"llama_moe_cache:\s*ubatch <= 8:.*", both)
    if m_cache:
        res["cache_log"] = m_cache[-1].strip()
    return res


def run_kld(label: str, cmd: list[str], extra_env: dict[str, str] | None = None) -> dict[str, Any]:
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
    print(f"  [KLD-UB1 {label:35s}] ({dt:5.1f}s rc={p.returncode}): {json.dumps(r)}", flush=True)
    return r


def main() -> None:
    if OUT_JSON.exists():
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        results.setdefault("live", [])
        results.setdefault("kld", [])
    else:
        results = {"ts": time.time(), "live": [], "kld": []}

    done_live = {r["label"] for r in results["live"] if not r.get("error")}
    done_kld = {r["label"] for r in results["kld"] if r.get("rc") == 0}

    def _save() -> None:
        OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # PART 1: Live RTX 4060 Decode Across ALL 3 Memory Tiers
    tiers = [
        ("T1_Qwen35_35B_IQ2M_10.6GB", ROOT / "models" / "qwen35_35b" / "Qwen3.5-35B-A3B-UD-IQ2_M.gguf", 4600, True),
        ("T2_Qwen3_30B_IQ3XXS_12.9GB", ROOT / "models" / "phase12_3tier" / "Qwen3-30B-A3B-Instruct-2507-UD-IQ3_XXS.gguf", 4600, False),
        ("T3_Qwen3_30B_Q4KM_18.6GB", ROOT / "models" / "phase12_3tier" / "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf", 4400, False),
    ]

    for tname, mpath, cmib, no_think in tiers:
        if not mpath.exists():
            print(f"[SKIP] Missing {mpath}", flush=True)
            continue
        print(f"\n=== LIVE RTX 4060 BENCHMARK: {tname} (cache={cmib} MiB) ===", flush=True)
        cases = [
            (f"{tname}_Stock_CS0",                    "0",   {}),
            (f"{tname}_Stock_CS0.5",                  "0.5", {}),
            (f"{tname}_Stock_CS1.0_W0",               "1.0", {"LLAMA_MOE_CACHE_WARMUP": "0"}),
            (f"{tname}_P15_ColdSkip0.10_CS0",         "0",   {"ANM_COLD_MIN_W": "0.10"}),
            (f"{tname}_SRAC_D0_CS0.5_Pure",           "0.5", {"ANM_SRAC_ASYNC": "1", "ANM_SRAC_DELAY": "0", "ANM_SRAC_FLUSH_LAST": "1"}),
            (f"{tname}_SRAC_D1_CS0.5_Pure",           "0.5", {"ANM_SRAC_ASYNC": "1", "ANM_SRAC_DELAY": "1", "ANM_SRAC_FLUSH_LAST": "1"}),
            (f"{tname}_SRAC_D1_CS0.5_ColdSkip0.08",   "0.5", {"ANM_SRAC_ASYNC": "1", "ANM_SRAC_DELAY": "1", "ANM_SRAC_FLUSH_LAST": "1", "ANM_COLD_MIN_W": "0.08"}),
            (f"{tname}_SRAC_D1_CS0.5_ColdSkip0.10",   "0.5", {"ANM_SRAC_ASYNC": "1", "ANM_SRAC_DELAY": "1", "ANM_SRAC_FLUSH_LAST": "1", "ANM_COLD_MIN_W": "0.10"}),
            (f"{tname}_SRAC_D1_CS1.0_W0_ColdSkip0.10","1.0", {"ANM_SRAC_ASYNC": "1", "ANM_SRAC_DELAY": "1", "ANM_SRAC_FLUSH_LAST": "1", "ANM_COLD_MIN_W": "0.10", "LLAMA_MOE_CACHE_WARMUP": "0"}),
        ]
        for lbl, cshare, env_d in cases:
            if lbl in done_live:
                continue
            r = run_server_case(lbl, mpath, cmib, cshare, no_think, env_d)
            results["live"].append(r)
            _save()

    # PART 2: Exact -b 1 -ub 1 KLD Verification of Unified Hardware-Async SRAC + ColdSkip
    kld_models = [
        ("Qwen35_35B_IQ2M", ROOT / "models" / "qwen35_35b" / "Qwen3.5-35B-A3B-UD-IQ2_M.gguf", 4600),
        ("Qwen3_30B_IQ3XXS", ROOT / "models" / "phase12_3tier" / "Qwen3-30B-A3B-Instruct-2507-UD-IQ3_XXS.gguf", 4600),
    ]
    for tag, mpath, cmib in kld_models:
        needed = [
            f"{tag}_AsyncSRAC_D1_CS0.5_Pure",
            f"{tag}_AsyncSRAC_D1_CS0.5_ColdSkip0.08",
            f"{tag}_AsyncSRAC_D1_CS0.5_ColdSkip0.10",
            f"{tag}_AsyncSRAC_D1_CS1.0_W0_ColdSkip0.10",
        ]
        if all(lbl in done_kld for lbl in needed):
            continue
        print(f"\n=== EXACT -ub 1 KLD VERIFICATION (4 chunks=2048 tok): {tag} ===", flush=True)
        logits_f = OUT_DIR / f"tmp_exp17_2_ref_{tag}.logits"

        def mk_ppl(cshare: str) -> list[str]:
            return [
                str(PPL_BIN), "-m", str(mpath), "-f", str(CORPUS),
                "-ngl", "99", "--cpu-moe", "--moe-cache-mib", str(cmib),
                "--moe-cache-cpu-share", cshare,
                "-c", "512", "-b", "1", "-ub", "1", "-t", "6",
                "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "--chunks", "4", "-v",
            ]

        # Reference: Exact Stock Top-8 GPU (cpu_share=0, IN_GRAPH=0) — apples-to-apples with Exp 16.2!
        ref_lbl = f"{tag}_REF_Stock_Top8_GPU"
        results["kld"] = [r for r in results["kld"] if r.get("label") != ref_lbl]
        results["kld"].append(run_kld(ref_lbl, mk_ppl("0") + ["--save-all-logits", str(logits_f)], {"LLAMA_MOE_CACHE_IN_GRAPH": "0"}))
        _save()
        if logits_f.exists():
            tail = ["--kl-divergence-base", str(logits_f), "--kl-divergence"]
            for lbl, cshare, env_d in [
                (f"{tag}_AsyncSRAC_D0_CS0.5_Sanity",        "0.5", {"ANM_SRAC_ASYNC": "1", "ANM_SRAC_DELAY": "0", "ANM_SRAC_FLUSH_LAST": "1"}),
                (f"{tag}_AsyncSRAC_D1_CS0.5_Pure",          "0.5", {"ANM_SRAC_ASYNC": "1", "ANM_SRAC_DELAY": "1", "ANM_SRAC_FLUSH_LAST": "1"}),
                (f"{tag}_AsyncSRAC_D1_CS0.5_ColdSkip0.08",  "0.5", {"ANM_SRAC_ASYNC": "1", "ANM_SRAC_DELAY": "1", "ANM_SRAC_FLUSH_LAST": "1", "ANM_COLD_MIN_W": "0.08"}),
                (f"{tag}_AsyncSRAC_D1_CS0.5_ColdSkip0.10",  "0.5", {"ANM_SRAC_ASYNC": "1", "ANM_SRAC_DELAY": "1", "ANM_SRAC_FLUSH_LAST": "1", "ANM_COLD_MIN_W": "0.10"}),
                (f"{tag}_AsyncSRAC_D1_CS1.0_W0_ColdSkip0.10","1.0", {"ANM_SRAC_ASYNC": "1", "ANM_SRAC_DELAY": "1", "ANM_SRAC_FLUSH_LAST": "1", "ANM_COLD_MIN_W": "0.10", "LLAMA_MOE_CACHE_WARMUP": "0"}),
            ]:
                if lbl in done_kld:
                    continue
                results["kld"].append(run_kld(lbl, mk_ppl(cshare) + tail, env_d))
                _save()
            logits_f.unlink(missing_ok=True)

    print(f"\n[Exp 17.2 COMPLETE] Saved to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
