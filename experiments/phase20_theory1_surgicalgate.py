"""Phase 20 — Theory 1: ANM-SurgicalGate + Dual-Graph Persistence (Universal MoE Benchmark).

Ablates Theory 1 across 4 distinct MoE architectures/tiers on RTX 4060 8 GB:
  1. Qwen3-Coder-30B-A3B IQ2_M  (qwen3moe, tight RAM)
  2. Qwen3-30B-A3B Q4_K_M       (qwen3moe, 17.3 GB 3-tier NVMe overflow)
  3. GLM-4.7-Flash IQ2_M        (deepseek2 MLA MoE + shared expert)
  4. Qwen3.5-35B-A3B IQ2_M      (qwen35moe Hybrid Gated DeltaNet)

Measures:
  - Controlled ablation: SpecGate v2 (Dual=0) -> Dual-Graph Only -> Dual + SurgicalGate (0.80 / 0.75+Conf)
  - Real decode tok/s (avg, warm, peak), VRAM MiB, persistent dual-graph reuse rate, surgical skipped-layer %
  - Exact `-b 1 -ub 1` KL-Divergence (KLD) & Top-1 agreement vs Stock Top-8.

Saves atomically to `results/phase20/exp20_1_theory1_surgicalgate.json`.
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
OUT_JSON = OUT_DIR / "exp20_1_theory1_surgicalgate.json"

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
    "LLAMA_MOE_CACHE_IN_GRAPH",
    "LLAMA_MOE_CACHE_WARMUP",
    "GGML_CUDA_DISABLE_FUSION",
)

PROMPTS = [
    "Escribe una implementación limpia en Python de un árbol AVL con inserción y rotaciones, explicando cada paso en español.",
    "Explica en detalle cómo funciona la arquitectura de memoria virtual con tablas de páginas multinivel, TLB y page faults en Linux.",
    "Resuelve paso a paso: un sistema MoE tiene 48 capas, 128 expertos y caché VRAM de 4.4 GiB con 25% de misses; calcula la latencia en PCIe 3.0 x8.",
    "Diseña un planificador lock-free tipo ring buffer SPSC en C++17 con memory_order_acquire y memory_order_release, explicando por qué evita data races.",
]

MODELS: list[dict[str, Any]] = [
    {
        "tier": "Qwen3_Coder_30B_IQ2M",
        "arch": "qwen3moe",
        "model": ROOT / "models" / "qwen3_coder" / "Qwen3-Coder-30B-A3B-Instruct-UD-IQ2_M.gguf",
        "cache_mib": 4400,
        "no_think": False,
    },
    {
        "tier": "Qwen3_30B_Q4KM",
        "arch": "qwen3moe_nvme",
        "model": ROOT / "models" / "phase12_3tier" / "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf",
        "cache_mib": 4400,
        "no_think": False,
    },
    {
        "tier": "GLM47_Flash_IQ2M",
        "arch": "glm4moe_mla",
        "model": ROOT / "models" / "glm" / "GLM-4.7-Flash-UD-IQ2_M.gguf",
        "cache_mib": 4400,
        "no_think": True,
    },
    {
        "tier": "Qwen35_35B_IQ2M",
        "arch": "qwen35moe_hybrid",
        "model": ROOT / "models" / "qwen35_35b" / "Qwen3.5-35B-A3B-UD-IQ2_M.gguf",
        "cache_mib": 4600,
        "no_think": True,
    },
]

CONFIGS: list[tuple[str, dict[str, str]]] = [
    (
        "SpecGate_v2_Base",
        {
            "ANM_SPECGATE_CONF": "0.80",
            "ANM_SPECGATE_MIN_AVG_MASS": "0.85",
            "ANM_SPECGATE_MIN_LAYER_MASS": "0.35",
            "ANM_SPECGATE_MAX_STREAK": "16",
            "ANM_DUAL_GRAPH": "0",
            "ANM_SURGICAL_TAU": "0",
        },
    ),
    (
        "T1A_DualGraph_Only",
        {
            "ANM_SPECGATE_CONF": "0.80",
            "ANM_SPECGATE_MIN_AVG_MASS": "0.85",
            "ANM_SPECGATE_MIN_LAYER_MASS": "0.35",
            "ANM_SPECGATE_MAX_STREAK": "16",
            "ANM_DUAL_GRAPH": "1",
            "ANM_SURGICAL_TAU": "0",
        },
    ),
    (
        "T1B_Dual_Surgical_0.80",
        {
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
        "T1C_Dual_Surgical_0.75_Conf",
        {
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
]

_SG_RE = re.compile(
    r"\[ANM-SpecGate\].*?fast=(\d+)\s+\(([0-9.]+)%\).*?exact_fallback=(\d+)\s+\(([0-9.]+)%(?::\s*conf=(\d+)\s+mass=(\d+))?\).*?dual_reuse=(\d+)/(\d+)\s+\|\s+surg=(\d+)/(\d+)"
)
_DUAL_RES_RE = re.compile(r"\[ANM-DualGraph\]\s+persistent 1-token draft graph reserved \(compute=([0-9.]+) MiB")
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


def _wait_health(port: int, api_key: str, timeout_s: float = 240.0) -> bool:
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
        time.sleep(0.35)
    return False


def _save_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def run_server_bench(spec: dict[str, Any], cfg_name: str, extra_env: dict[str, str], max_tokens: int = 180) -> dict[str, Any]:
    port = _free_port()
    api_key = secrets.token_hex(12)
    env = _clean_env(extra_env)
    cmd = [
        str(SRV_BIN),
        "-m", str(spec["model"]),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--api-key", api_key,
        "-c", "4096",
        "-b", "512",
        "-ub", "256",
        "-t", "6",
        "-ngl", "99",
        "--cpu-moe",
        "--moe-cache-mib", str(spec["cache_mib"]),
        "-fa", "on",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "--no-slots",
    ]
    if spec.get("no_think"):
        cmd += ["--reasoning-budget", "0"]

    log_fd, log_path = tempfile.mkstemp(prefix=f"anm_t1_{spec['tier']}_{cfg_name}_", suffix=".log")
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
        if not _wait_health(port, api_key, timeout_s=240.0):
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
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
            proc.wait(timeout=5)

    log_txt = Path(log_path).read_text(encoding="utf-8", errors="replace")
    try:
        os.unlink(log_path)
    except OSError:
        pass

    sg_matches = list(_SG_RE.finditer(log_txt))
    sg_info: dict[str, Any] = {}
    if sg_matches:
        m = sg_matches[-1]
        sr, stot = int(m.group(9)), int(m.group(10))
        sg_info = {
            "fast_toks": int(m.group(1)),
            "fast_pct": float(m.group(2)),
            "fb_toks": int(m.group(3)),
            "fb_pct": float(m.group(4)),
            "fb_conf": int(m.group(5)) if m.group(5) else 0,
            "fb_mass": int(m.group(6)) if m.group(6) else 0,
            "dual_reuses": int(m.group(7)),
            "dual_total": int(m.group(8)),
            "surg_repaired": sr,
            "surg_total_layers": stot,
            "surg_skipped_pct": round(100.0 * (stot - sr) / stot, 1) if stot > 0 else 0.0,
        }
    dual_m = _DUAL_RES_RE.search(log_txt)
    if dual_m:
        sg_info["dual_buf_mib"] = float(dual_m.group(1))

    tps_vals = [p["tps"] for p in per_prompt if p["tps"] > 0]
    avg_tps = round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else 0.0
    warm_tps = round(sum(tps_vals[1:]) / len(tps_vals[1:]), 2) if len(tps_vals) > 1 else avg_tps
    peak_tps = round(max(tps_vals), 2) if tps_vals else 0.0
    return {
        "ok": True,
        "config": cfg_name,
        "env": extra_env,
        "boot_s": boot_s,
        "vram_peak_mib": vram_peak,
        "avg_tps": avg_tps,
        "warm_tps": warm_tps,
        "peak_tps": peak_tps,
        "per_prompt": per_prompt,
        "telemetry": sg_info,
    }


def run_kld(spec: dict[str, Any], chunks: int = 2) -> dict[str, Any]:
    """Exact -b 1 -ub 1 KLD vs Stock Top-8 on eval_corpus_es_code.txt."""
    base_logits = OUT_DIR / f"kld_base_{spec['tier']}.bin"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    common = [
        str(PPL_BIN),
        "-m", str(spec["model"]),
        "-f", str(CORPUS),
        "-c", "512",
        "-b", "1",
        "-ub", "1",
        "--chunks", str(chunks),
        "-t", "6",
        "-ngl", "99",
        "--cpu-moe",
        "--moe-cache-mib", str(spec["cache_mib"]),
        "-fa", "on",
    ]
    out: dict[str, Any] = {}
    if not base_logits.exists():
        print(f"  [KLD] Generating Stock Top-8 reference logits for {spec['tier']}...", flush=True)
        r = subprocess.run(
            common + ["--kl-divergence-base", str(base_logits)],
            env=_clean_env({"LLAMA_MOE_CACHE_WARMUP": "1"}),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=900,
        )
        m = _PPL_RE.search(r.stdout + "\n" + r.stderr)
        out["Stock_Ref_PPL"] = float(m.group(1)) if m else None
    for cfg_name, extra_env in CONFIGS:
        if cfg_name == "T1A_DualGraph_Only":
            # Dual-Graph only eliminates rebuild overhead (mathematically identical logits to SpecGate_v2_Base); still verify!
            pass
        print(f"  [KLD] Measuring {spec['tier']} :: {cfg_name}...", flush=True)
        t0 = time.perf_counter()
        r = subprocess.run(
            common + ["--kl-divergence", "--kl-divergence-base", str(base_logits)],
            env=_clean_env({**extra_env, "LLAMA_MOE_CACHE_WARMUP": "1"}),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=900,
        )
        txt = r.stdout + "\n" + r.stderr
        kld_m = _KLD_RE.search(txt)
        t1_m = _TOP1_RE.search(txt)
        ppl_m = _MPPL_RE.search(txt)
        out[cfg_name] = {
            "mean_kld": float(kld_m.group(1)) if kld_m else None,
            "kld_se": float(kld_m.group(2)) if kld_m else None,
            "same_top1_pct": float(t1_m.group(1)) if t1_m else None,
            "mean_ppl": float(ppl_m.group(1)) if ppl_m else None,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        print(f"    -> KLD={out[cfg_name]['mean_kld']} | Top1={out[cfg_name]['same_top1_pct']}% | PPL={out[cfg_name]['mean_ppl']} ({out[cfg_name]['elapsed_s']}s)", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", nargs="*", default=None)
    ap.add_argument("--skip-kld", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=180)
    args = ap.parse_args()

    results: dict[str, Any] = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {"speed": {}, "kld": {}}
    selected = [m for m in MODELS if not args.tiers or m["tier"] in args.tiers]

    for spec in selected:
        tier = spec["tier"]
        if not spec["model"].exists():
            print(f"[SKIP] Missing model {spec['model']}")
            continue
        results.setdefault("speed", {}).setdefault(tier, {})
        print(f"\n=== THEORY 1 UNIVERSAL BENCH :: {tier} ({spec['arch']}) ===", flush=True)
        for cfg_name, extra_env in CONFIGS:
            print(f"  -> {cfg_name} ...", flush=True)
            res = run_server_bench(spec, cfg_name, extra_env, max_tokens=args.max_tokens)
            results["speed"][tier][cfg_name] = res
            _save_atomic(OUT_JSON, results)
            tel = res.get("telemetry", {})
            print(
                f"     avg={res.get('avg_tps')} warm={res.get('warm_tps')} peak={res.get('peak_tps')} tok/s | "
                f"vram={res.get('vram_peak_mib')} MiB | fast={tel.get('fast_pct')}% | "
                f"dual_reuse={tel.get('dual_reuses')}/{tel.get('dual_total')} (buf={tel.get('dual_buf_mib')} MiB) | "
                f"surg_skip={tel.get('surg_skipped_pct')}%",
                flush=True,
            )

    if not args.skip_kld:
        for spec in selected:
            if spec["tier"] in ("Qwen3_Coder_30B_IQ2M", "GLM47_Flash_IQ2M"):
                results.setdefault("kld", {})[spec["tier"]] = run_kld(spec, chunks=2)
                _save_atomic(OUT_JSON, results)

    print(f"\n[DONE] Saved Theory 1 universal results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
