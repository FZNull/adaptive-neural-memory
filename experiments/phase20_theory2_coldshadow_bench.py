"""Phase 20 — Theory 2 (ANM-ColdShadow) & Combined Theory 1 + Theory 2 Benchmark.

Evaluates Universal Dual-Precision MoE Inference (Hot Q4_K_M in VRAM + Cold Shadow in RAM/VRAM,
0 NVMe decode reads) alone and combined with Theory 1 (Dual-Graph Persistence + SurgicalGate)
on Qwen3-30B-A3B Q4_K_M (17.28 GB NVMe overflow on 8 GB RTX 4060 / 16 GB DDR4):
  1. Stock_Q4KM_NVMe                (unmodified Top-8, 4400 MiB Q4_K_M cache)
  2. T2_ColdShadow_IQ2M_P0          (Hot Q4_K_M VRAM + Cold IQ2_M RAM/VRAM, 100% exact routing, 0 NVMe)
  3. T2_ColdShadow_IQ2M_P6          (+ Adaptive Zipfian Hot Promotion after 6 hits)
  4. T1_T2_ColdShadow_DualSurgical  (Full ANM-v12: Dual-Graph + SurgicalGate + ColdShadow!)
  5. T2_AutoQ2K_1File_DualSurgical  (100% Universal 1-File Auto Q2_K Shadow — no second GGUF needed!)
  6. Exact -b 1 KLD vs Q4_K_M Ref: Pure IQ2_M vs T2_ColdShadow vs T1+T2!

Saves atomically to `results/phase20/exp20_3_theory2_coldshadow_bench.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BIN_DIR = ROOT / "_llama_src" / "build" / "bin"
SRV_BIN = BIN_DIR / "llama-server.exe"
PPL_BIN = BIN_DIR / "llama-perplexity.exe"
CORPUS = ROOT / "results" / "phase14" / "eval_corpus_es_code.txt"
OUT_DIR = ROOT / "results" / "phase20"
OUT_JSON = OUT_DIR / "exp20_3_theory2_coldshadow_bench.json"

Q4_MODEL = ROOT / "models" / "phase12_3tier" / "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
IQ2_MODEL = ROOT / "models" / "Qwen3-30B-A3B-Instruct-2507-UD-IQ2_M.gguf"

ALL_ANM_ENV_KEYS = (
    "ANM_TOPK_MIN_W",
    "ANM_COLD_MIN_W",
    "ANM_COLD_MASS_KEEP",
    "ANM_P1_TOPK",
    "ANM_P1_BOOKEND",
    "ANM_SRAC_ASYNC",
    "ANM_SRAC_ALPHA",
    "ANM_SRAC_DELAY",
    "ANM_SRAC_FLUSH_LAST",
    "ANM_CACHE_BOOKEND_PROTECT",
    "ANM_CACHE_NO_EVICT_BATCH_GT",
    "ANM_SPECCACHE_MIN_LAYER_SLOTS",
    "ANM_SPECCACHE_PROFILE",
    "ANM_SPECGATE_CONF",
    "ANM_SPECGATE_MIN_MARGIN",
    "ANM_SPECGATE_MIN_AVG_MASS",
    "ANM_SPECGATE_MIN_LAYER_MASS",
    "ANM_SPECGATE_MAX_TOP1_MISS",
    "ANM_SPECGATE_MAX_STREAK",
    "ANM_DUAL_GRAPH",
    "ANM_SURGICAL_TAU",
    "ANM_SURGICAL_TOP1",
    "ANM_SURGICAL_ON_CONF",
    "ANM_SHADOW_GGUF",
    "ANM_SHADOW_AUTO",
    "ANM_SHADOW_VRAM_MIB",
    "ANM_SHADOW_PROMOTE",
    "ANM_DUMP_MOE_ACTS",
    "LLAMA_MOE_CACHE_IN_GRAPH",
    "LLAMA_MOE_CACHE_WARMUP",
)

PROMPTS = [
    "Escribe una implementación limpia en Python de un árbol AVL con inserción y rotaciones, explicando cada paso en español.",
    "Explica en detalle cómo funciona la arquitectura de memoria virtual con tablas de páginas multinivel, TLB y page faults en Linux.",
    "Resuelve paso a paso: un sistema MoE tiene 48 capas, 128 expertos y caché VRAM de 4.4 GiB con 25% de misses; calcula la latencia en PCIe 3.0 x8.",
    "Diseña un planificador lock-free tipo ring buffer SPSC en C++17 con memory_order_acquire y memory_order_release, explicando por qué evita data races.",
]

CONFIGS: list[tuple[str, Path, dict[str, str]]] = [
    (
        "Stock_Q4KM_NVMe",
        Q4_MODEL,
        {},
    ),
    (
        "T2_ColdShadow_IQ2M_Exact_P0",
        Q4_MODEL,
        {
            "ANM_SHADOW_GGUF": str(IQ2_MODEL),
            "ANM_SHADOW_VRAM_MIB": "600",
            "ANM_SHADOW_PROMOTE": "0",
        },
    ),
    (
        "T2_ColdShadow_IQ2M_Exact_P6",
        Q4_MODEL,
        {
            "ANM_SHADOW_GGUF": str(IQ2_MODEL),
            "ANM_SHADOW_VRAM_MIB": "600",
            "ANM_SHADOW_PROMOTE": "6",
        },
    ),
    (
        "T1_T2_ColdShadow_IQ2M_DualSurgical",
        Q4_MODEL,
        {
            "ANM_SHADOW_GGUF": str(IQ2_MODEL),
            "ANM_SHADOW_VRAM_MIB": "600",
            "ANM_SHADOW_PROMOTE": "0",
            "ANM_SPECGATE_CONF": "0.80",
            "ANM_SPECGATE_MIN_AVG_MASS": "0.85",
            "ANM_SPECGATE_MIN_LAYER_MASS": "0.35",
            "ANM_SPECGATE_MAX_STREAK": "16",
            "ANM_DUAL_GRAPH": "1",
            "ANM_SURGICAL_TAU": "0.80",
            "ANM_SURGICAL_TOP1": "1",
            "ANM_SURGICAL_ON_CONF": "0",
        },
    ),
    (
        "T1_T2_ColdShadow_IQ2M_DualSurg_Conf",
        Q4_MODEL,
        {
            "ANM_SHADOW_GGUF": str(IQ2_MODEL),
            "ANM_SHADOW_VRAM_MIB": "600",
            "ANM_SHADOW_PROMOTE": "0",
            "ANM_SPECGATE_CONF": "0.80",
            "ANM_SPECGATE_MIN_AVG_MASS": "0.85",
            "ANM_SPECGATE_MIN_LAYER_MASS": "0.35",
            "ANM_SPECGATE_MAX_STREAK": "16",
            "ANM_DUAL_GRAPH": "1",
            "ANM_SURGICAL_TAU": "0.75",
            "ANM_SURGICAL_TOP1": "1",
            "ANM_SURGICAL_ON_CONF": "1",
        },
    ),
    (
        "T1_T2_AutoQ2K_1File_Universal",
        Q4_MODEL,
        {
            "ANM_SHADOW_AUTO": "q2_k",
            "ANM_SHADOW_VRAM_MIB": "600",
            "ANM_SHADOW_PROMOTE": "0",
            "ANM_SPECGATE_CONF": "0.80",
            "ANM_SPECGATE_MIN_AVG_MASS": "0.85",
            "ANM_SPECGATE_MIN_LAYER_MASS": "0.35",
            "ANM_SPECGATE_MAX_STREAK": "16",
            "ANM_DUAL_GRAPH": "1",
            "ANM_SURGICAL_TAU": "0.80",
            "ANM_SURGICAL_TOP1": "1",
            "ANM_SURGICAL_ON_CONF": "0",
        },
    ),
]

_SG_RE = re.compile(
    r"\[ANM-SpecGate\].*?fast=(\d+)\s+\(([0-9.]+)%\).*?exact_fallback=(\d+)\s+\(([0-9.]+)%(?::\s*conf=(\d+)\s+mass=(\d+))?\).*?dual_reuse=(\d+)/(\d+)\s+\|\s+surg=(\d+)/(\d+)"
)
_SH_RE = re.compile(
    r"\[ANM-ColdShadow\]\s+vram_hits=(\d+)\s+\|\s+ram_uploads=(\d+)\s+\(([0-9.]+)\s+MiB PCIe, 0 NVMe\)\s+\|\s+hot_promotions=(\d+)"
)
_PPL_RE = re.compile(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)")
_MPPL_RE = re.compile(r"Mean PPL\(Q\)\s*:\s*([0-9.]+)")
_KLD_RE = re.compile(r"Mean\s+KLD\s*:\s*([+-]?[0-9.]+)\s*(?:±|\+/-)\s*([0-9.]+)")
_TOP1_RE = re.compile(r"Same\s+top\s+p\s*:\s*([0-9.]+)\s*(?:±|\+/-)\s*([0-9.]+)\s*%")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    for k in ALL_ANM_ENV_KEYS:
        env.pop(k, None)
    env["PATH"] = str(BIN_DIR) + os.pathsep + env.get("PATH", "")
    if extra:
        for k, v in extra.items():
            env[k] = str(v)
    return env


def _vram_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return -1


def _wait_health(port: int, api_key: str, timeout_s: float = 360.0) -> bool:
    deadline = time.time() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        try:
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
            with urllib.request.urlopen(req, timeout=2.0) as r:
                if r.status == 200 and json.loads(r.read().decode("utf-8", errors="replace")).get("status") == "ok":
                    return True
        except Exception:
            pass
        time.sleep(0.4)
    return False


def _save_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def run_server_bench(cfg_name: str, model_path: Path, extra_env: dict[str, str], max_tokens: int = 160) -> dict[str, Any]:
    port = _free_port()
    api_key = secrets.token_hex(12)
    env = _clean_env(extra_env)
    cmd = [
        str(SRV_BIN),
        "-m", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--api-key", api_key,
        "-c", "4096",
        "-b", "512",
        "-ub", "256",
        "-t", "6",
        "-ngl", "99",
        "--cpu-moe",
        "--moe-cache-mib", "4400",
        "-fa", "on",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "--no-slots",
    ]
    log_fd, log_path = tempfile.mkstemp(prefix=f"anm_t2_{cfg_name}_", suffix=".log")
    os.close(log_fd)
    t_boot = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=open(log_path, "wb"),
        stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        if not _wait_health(port, api_key, timeout_s=360.0):
            return {"ok": False, "error": "health timeout", "config": cfg_name}
        boot_s = round(time.perf_counter() - t_boot, 2)
        vram_peak = _vram_mib()
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        per_prompt: list[dict[str, Any]] = []
        for idx, prompt in enumerate(PROMPTS):
            body = json.dumps({
                "model": "anm",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "seed": 42,
                "max_tokens": max_tokens,
                "cache_prompt": False,
            }).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                method="POST",
            )
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=300.0) as r:
                resp = json.loads(r.read().decode("utf-8", errors="replace"))
            wall_s = round(time.perf_counter() - t0, 3)
            timings = resp.get("timings", {})
            tps = float(timings.get("predicted_per_second") or 0.0)
            ptps = float(timings.get("prompt_per_second") or 0.0)
            ntok = int(timings.get("predicted_n") or 0)
            vram_peak = max(vram_peak, _vram_mib())
            per_prompt.append({"idx": idx, "tps": round(tps, 2), "ptps": round(ptps, 2), "ntok": ntok, "wall_s": wall_s})
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()
            proc.wait(timeout=5)

    log_txt = Path(log_path).read_text(encoding="utf-8", errors="replace")
    try:
        os.unlink(log_path)
    except OSError:
        pass

    tel: dict[str, Any] = {}
    sg_m = list(_SG_RE.finditer(log_txt))
    if sg_m:
        m = sg_m[-1]
        sr, stot = int(m.group(9)), int(m.group(10))
        tel.update({
            "fast_pct": float(m.group(2)),
            "fb_pct": float(m.group(4)),
            "dual_reuses": int(m.group(7)),
            "dual_total": int(m.group(8)),
            "surg_skipped_pct": round(100.0 * (stot - sr) / stot, 1) if stot > 0 else 0.0,
        })
    sh_m = _SH_RE.search(log_txt)
    if sh_m:
        tel.update({
            "shadow_vram_hits": int(sh_m.group(1)),
            "shadow_ram_uploads": int(sh_m.group(2)),
            "shadow_pcie_mib": float(sh_m.group(3)),
            "hot_promotions": int(sh_m.group(4)),
        })

    tps_vals = [p["tps"] for p in per_prompt if p["tps"] > 0]
    return {
        "ok": True,
        "config": cfg_name,
        "boot_s": boot_s,
        "vram_peak_mib": vram_peak,
        "avg_tps": round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else 0.0,
        "warm_tps": round(sum(tps_vals[1:]) / len(tps_vals[1:]), 2) if len(tps_vals) > 1 else 0.0,
        "peak_tps": round(max(tps_vals), 2) if tps_vals else 0.0,
        "per_prompt": per_prompt,
        "telemetry": tel,
    }


def run_kld_vs_q4(chunks: int = 2) -> dict[str, Any]:
    """Exact -b 1 -ub 1 KLD against Q4_K_M Stock Top-8 reference!"""
    base_logits = OUT_DIR / "kld_base_Qwen3_30B_Q4KM.bin"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    common_args = [
        str(PPL_BIN),
        "-f", str(CORPUS),
        "-c", "512",
        "-b", "1",
        "-ub", "1",
        "--chunks", str(chunks),
        "-t", "6",
        "-ngl", "99",
        "--cpu-moe",
        "--moe-cache-mib", "4400",
        "-fa", "on",
    ]
    out: dict[str, Any] = {}
    if not base_logits.exists():
        print("  [KLD] Generating Q4_K_M Stock Top-8 reference logits...", flush=True)
        r = subprocess.run(
            common_args + ["-m", str(Q4_MODEL), "--kl-divergence-base", str(base_logits)],
            env=_clean_env({"LLAMA_MOE_CACHE_WARMUP": "1"}),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=1200,
        )
        m = _PPL_RE.search(r.stdout + "\n" + r.stderr)
        out["Ref_Q4KM_PPL"] = float(m.group(1)) if m else None

    evals: list[tuple[str, Path, dict[str, str]]] = [
        ("Pure_IQ2M_Stock", IQ2_MODEL, {}),
        (
            "T2_ColdShadow_IQ2M_Exact_P0",
            Q4_MODEL,
            {"ANM_SHADOW_GGUF": str(IQ2_MODEL), "ANM_SHADOW_VRAM_MIB": "600", "ANM_SHADOW_PROMOTE": "0"},
        ),
        (
            "T2_ColdShadow_IQ2M_Exact_P6",
            Q4_MODEL,
            {"ANM_SHADOW_GGUF": str(IQ2_MODEL), "ANM_SHADOW_VRAM_MIB": "600", "ANM_SHADOW_PROMOTE": "6"},
        ),
        (
            "T1_T2_ColdShadow_DualSurgical",
            Q4_MODEL,
            {
                "ANM_SHADOW_GGUF": str(IQ2_MODEL),
                "ANM_SHADOW_VRAM_MIB": "600",
                "ANM_SHADOW_PROMOTE": "0",
                "ANM_SPECGATE_CONF": "0.80",
                "ANM_SPECGATE_MIN_AVG_MASS": "0.85",
                "ANM_SPECGATE_MIN_LAYER_MASS": "0.35",
                "ANM_SPECGATE_MAX_STREAK": "16",
                "ANM_DUAL_GRAPH": "1",
                "ANM_SURGICAL_TAU": "0.80",
                "ANM_SURGICAL_TOP1": "1",
                "ANM_SURGICAL_ON_CONF": "0",
            },
        ),
    ]
    for name, mpath, extra in evals:
        print(f"  [KLD vs Q4_K_M] {name}...", flush=True)
        t0 = time.perf_counter()
        r = subprocess.run(
            common_args + ["-m", str(mpath), "--kl-divergence", "--kl-divergence-base", str(base_logits)],
            env=_clean_env({**extra, "LLAMA_MOE_CACHE_WARMUP": "1"}),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=1200,
        )
        txt = r.stdout + "\n" + r.stderr
        kld_m = _KLD_RE.search(txt)
        t1_m = _TOP1_RE.search(txt)
        ppl_m = _MPPL_RE.search(txt)
        out[name] = {
            "mean_kld": float(kld_m.group(1)) if kld_m else None,
            "kld_se": float(kld_m.group(2)) if kld_m else None,
            "same_top1_pct": float(t1_m.group(1)) if t1_m else None,
            "mean_ppl": float(ppl_m.group(1)) if ppl_m else None,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        print(f"    -> KLD={out[name]['mean_kld']} | Top1={out[name]['same_top1_pct']}% | PPL={out[name]['mean_ppl']} ({out[name]['elapsed_s']}s)", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-auto", action="store_true")
    ap.add_argument("--skip-kld", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=160)
    args = ap.parse_args()

    results: dict[str, Any] = {"speed": {}, "kld_vs_q4km": {}}
    print("\n=== THEORY 2 (ANM-ColdShadow) & COMBINED T1+T2 BENCH :: Qwen3-30B Q4_K_M (17.3 GB NVMe) ===", flush=True)
    for cfg_name, mpath, extra in CONFIGS:
        if args.skip_auto and "AutoQ2K" in cfg_name:
            continue
        print(f"  -> {cfg_name} ...", flush=True)
        res = run_server_bench(cfg_name, mpath, extra, max_tokens=args.max_tokens)
        results["speed"][cfg_name] = res
        _save_atomic(OUT_JSON, results)
        tel = res.get("telemetry", {})
        print(
            f"     avg={res.get('avg_tps')} warm={res.get('warm_tps')} peak={res.get('peak_tps')} tok/s | "
            f"boot={res.get('boot_s')}s | vram={res.get('vram_peak_mib')} MiB | "
            f"sh_hits={tel.get('shadow_vram_hits')} sh_ram={tel.get('shadow_ram_uploads')} ({tel.get('shadow_pcie_mib')} MiB) "
            f"promo={tel.get('hot_promotions')} | fast={tel.get('fast_pct')}% surg_skip={tel.get('surg_skipped_pct')}%",
            flush=True,
        )

    if not args.skip_kld:
        results["kld_vs_q4km"] = run_kld_vs_q4(chunks=2)
        _save_atomic(OUT_JSON, results)

    print(f"\n[DONE] Saved Theory 2 ColdShadow results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
