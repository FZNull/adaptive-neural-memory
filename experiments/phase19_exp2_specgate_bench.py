"""Phase 19 — ANM-SpecGate (Confidence-Gated Pure-VRAM Fast Path + Exact Top-K Rollback).

Evaluates ANM-SpecGate (`ANM_SPECGATE_CONF`, `ANM_SPECGATE_MAX_STREAK`) across:
  - 5 real MoE GGUF models spanning 3 distinct architectures:
      1. Qwen3-Coder-30B-A3B IQ2_M   (10.09 GB, Qwen3 MoE, pure attention)
      2. Qwen3.5-35B-A3B IQ2_M       (10.61 GB, Qwen3.5 Hybrid Gated DeltaNet + Attention)
      3. Qwen3-30B-A3B IQ3_XXS       (12.02 GB, Qwen3 MoE, tight RAM)
      4. Qwen3-30B-A3B Q4_K_M        (17.28 GB, Qwen3 MoE, 3-tier NVMe overflow!)
      5. GLM-4.7-Flash IQ2_M         (10.24 GB, GLM4 MoE + MLA + shared expert!)
  - Live decode tok/s (avg, warm, peak), TTFT, VRAM MiB, fast-path %, exact-fallback %.
  - Exact real `-b 1 -ub 1` KL-Divergence (KLD), Top-1 agreement %, and PPL vs Stock Top-8.

Saves atomically after every run to `results/phase19/exp19_2_specgate_bench.json`.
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
OUT_DIR = ROOT / "results" / "phase19"
OUT_JSON = OUT_DIR / "exp19_2_specgate_bench.json"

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
    "ANM_SPECGATE_MAX_STREAK",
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
        "tier": "Qwen35_35B_IQ2M",
        "arch": "qwen35moe_hybrid",
        "model": ROOT / "models" / "qwen35_35b" / "Qwen3.5-35B-A3B-UD-IQ2_M.gguf",
        "cache_mib": 4600,
        "no_think": True,
    },
    {
        "tier": "Qwen3_30B_IQ3XXS",
        "arch": "qwen3moe",
        "model": ROOT / "models" / "phase12_3tier" / "Qwen3-30B-A3B-Instruct-2507-UD-IQ3_XXS.gguf",
        "cache_mib": 4600,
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
]

_SG_RE = re.compile(
    r"\[ANM-SpecGate\]\s+conf=([0-9.]+)\s+\|\s+fast=(\d+)\s+\(([0-9.]+)%\)\s+\|\s+exact_fallback=(\d+)\s+\(([0-9.]+)%\)\s+\|\s+heartbeat=(\d+)\s+\(([0-9.]+)%\)\s+\|\s+total=(\d+)"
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
        time.sleep(0.4)
    return False


def _save_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _kill_proc(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def _chat(port: int, api_key: str, prompt: str, max_tokens: int, no_think: bool) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "anm",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "stream": False,
        "cache_prompt": False,
    }
    if no_think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=360.0) as r:
        resp = json.loads(r.read().decode("utf-8"))
    wall_s = time.perf_counter() - t0
    msg = resp["choices"][0]["message"]
    return {
        "text": (msg.get("reasoning_content") or "") + (msg.get("content") or ""),
        "timings": resp.get("timings") or {},
        "wall_s": round(wall_s, 3),
    }


def run_live(
    mcfg: dict[str, Any],
    cfg_name: str,
    env_extra: dict[str, str],
    max_tokens: int = 200,
) -> dict[str, Any]:
    port = _free_port()
    api_key = secrets.token_hex(12)
    fd, lp = tempfile.mkstemp(prefix=f"sg_{cfg_name}_", suffix=".log")
    os.close(fd)
    log_path = Path(lp)

    cmd = [
        str(SRV_BIN),
        "-m", str(mcfg["model"]),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--api-key", api_key,
        "-c", "4096",
        "-b", "512",
        "-ub", "256",
        "-t", "6",
        "-tb", "6",
        "-ngl", "99",
        "--cpu-moe",
        "--moe-cache-mib", str(mcfg["cache_mib"]),
        "--moe-cache-cpu-share", "0",
        "-fa", "on",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "-np", "1",
    ]
    env = _clean_env(env_extra)
    t0 = time.perf_counter()
    with log_path.open("wb") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        try:
            if not _wait_health(port, api_key, timeout_s=240.0):
                _kill_proc(proc)
                return {"config": cfg_name, "error": "health_timeout", "log_tail": log_path.read_text(errors="replace")[-1500:]}
            boot_s = round(time.perf_counter() - t0, 2)
            vram_peak = _vram_mib()
            per_prompt: list[dict[str, Any]] = []
            for idx, pr in enumerate(PROMPTS):
                r = _chat(port, api_key, pr, max_tokens=max_tokens, no_think=bool(mcfg["no_think"]))
                vram_peak = max(vram_peak, _vram_mib())
                tm = r["timings"]
                per_prompt.append(
                    {
                        "idx": idx,
                        "pred_n": int(tm.get("predicted_n", 0)),
                        "pred_ms": round(float(tm.get("predicted_ms", 0.0)), 2),
                        "pred_tok_s": round(float(tm.get("predicted_per_second", 0.0)), 2),
                        "prompt_ms": round(float(tm.get("prompt_ms", 0.0)), 2),
                        "wall_s": r["wall_s"],
                        "text_len": len(r["text"]),
                        "text_head": r["text"][:180],
                    }
                )
        except Exception as exc:
            _kill_proc(proc)
            return {"config": cfg_name, "error": f"{type(exc).__name__}: {exc}", "log_tail": log_path.read_text(errors="replace")[-1500:]}
        finally:
            _kill_proc(proc)

    log_txt = log_path.read_text(encoding="utf-8", errors="replace")
    log_path.unlink(missing_ok=True)

    tot_n = sum(x["pred_n"] for x in per_prompt)
    tot_ms = sum(x["pred_ms"] for x in per_prompt)
    warm_n = sum(x["pred_n"] for x in per_prompt[1:])
    warm_ms = sum(x["pred_ms"] for x in per_prompt[1:])
    sg_matches = _SG_RE.findall(log_txt)
    sg_stats = None
    if sg_matches:
        m = sg_matches[-1]
        sg_stats = {
            "conf": float(m[0]),
            "fast_toks": int(m[1]),
            "fast_pct": float(m[2]),
            "exact_fallback_toks": int(m[3]),
            "exact_fallback_pct": float(m[4]),
            "heartbeat_toks": int(m[5]),
            "heartbeat_pct": float(m[6]),
            "total": int(m[7]),
        }

    return {
        "config": cfg_name,
        "env": env_extra,
        "boot_s": boot_s,
        "vram_peak_mib": vram_peak,
        "total_tokens": tot_n,
        "avg_tok_s": round(tot_n * 1000.0 / tot_ms, 2) if tot_ms > 0 else 0.0,
        "warm_tok_s": round(warm_n * 1000.0 / warm_ms, 2) if warm_ms > 0 else 0.0,
        "peak_tok_s": round(max((x["pred_tok_s"] for x in per_prompt), default=0.0), 2),
        "avg_ttft_ms": round(sum(x["prompt_ms"] for x in per_prompt) / max(1, len(per_prompt)), 1),
        "specgate": sg_stats,
        "per_prompt": per_prompt,
    }


def run_kld(
    mcfg: dict[str, Any],
    cfg_name: str,
    env_extra: dict[str, str],
    base_logits: Path,
    make_base: bool = False,
    chunks: int = 4,
    timeout_s: int = 900,
) -> dict[str, Any]:
    cmd = [
        str(PPL_BIN),
        "-m", str(mcfg["model"]),
        "-f", str(CORPUS),
        "-c", "512",
        "-b", "1",
        "-ub", "2",
        "--chunks", str(chunks),
        "-t", "6",
        "-tb", "6",
        "-ngl", "99",
        "--cpu-moe",
        "--moe-cache-mib", str(mcfg["cache_mib"]),
        "--moe-cache-cpu-share", "0",
        "-fa", "on",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "-v",
    ]
    if make_base:
        cmd += ["--save-all-logits", str(base_logits)]
    else:
        cmd += ["--kl-divergence-base", str(base_logits), "--kl-divergence"]

    env = _clean_env(env_extra)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s)
    elapsed_s = round(time.perf_counter() - t0, 2)
    out = proc.stdout + "\n" + proc.stderr
    if proc.returncode != 0:
        return {"config": cfg_name, "rc": proc.returncode, "elapsed_s": elapsed_s, "tail": out[-1200:]}

    ppl_m = _PPL_RE.findall(out)
    mppl_m = _MPPL_RE.findall(out)
    kld_m = _KLD_RE.findall(out)
    top1_m = _TOP1_RE.findall(out)
    sg_m = _SG_RE.findall(out)
    sg_stats = None
    if sg_m:
        m = sg_m[-1]
        sg_stats = {
            "conf": float(m[0]),
            "fast_pct": float(m[2]),
            "exact_fallback_pct": float(m[4]),
            "heartbeat_pct": float(m[6]),
            "total": int(m[7]),
        }
    return {
        "config": cfg_name,
        "rc": 0,
        "elapsed_s": elapsed_s,
        "ppl": float(mppl_m[-1]) if mppl_m else (float(ppl_m[-1]) if ppl_m else None),
        "mean_kld": float(kld_m[-1][0]) if kld_m else (0.0 if make_base else None),
        "mean_kld_se": float(kld_m[-1][1]) if kld_m else None,
        "same_top1_pct": float(top1_m[-1][0]) if top1_m else (100.0 if make_base else None),
        "specgate": sg_stats,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sweep", "multi", "kld", "all"], default="all")
    ap.add_argument("--tiers", nargs="*", default=None)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--chunks", type=int, default=4)
    args = ap.parse_args()

    results: dict[str, Any] = {}
    if OUT_JSON.exists():
        try:
            results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        except Exception:
            results = {}
    results.setdefault("meta", {})
    results["meta"].update({"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "max_tokens": args.max_tokens})
    results.setdefault("live", {})
    results.setdefault("kld", {})

    sweep_cfgs: list[tuple[str, dict[str, str]]] = [
        ("Stock_Top8", {}),
        ("ANM_v9_ColdSkip0.10", {"ANM_COLD_MIN_W": "0.10"}),
        ("SpecGate_0.90_S16", {"ANM_SPECGATE_CONF": "0.90", "ANM_SPECGATE_MAX_STREAK": "16"}),
        ("SpecGate_0.80_S16", {"ANM_SPECGATE_CONF": "0.80", "ANM_SPECGATE_MAX_STREAK": "16"}),
        ("SpecGate_0.65_S24", {"ANM_SPECGATE_CONF": "0.65", "ANM_SPECGATE_MAX_STREAK": "24"}),
        ("SpecGate_0.80_ColdSkip0.10", {"ANM_SPECGATE_CONF": "0.80", "ANM_SPECGATE_MAX_STREAK": "16", "ANM_COLD_MIN_W": "0.10"}),
    ]

    if args.mode in ("sweep", "multi", "all"):
        for mcfg in MODELS:
            tier = mcfg["tier"]
            if args.tiers and tier not in args.tiers:
                continue
            if not mcfg["model"].exists():
                print(f"[SKIP] {tier}: missing {mcfg['model']}", flush=True)
                continue
            print(f"\n=== LIVE BENCH: {tier} ({mcfg['arch']}, cache={mcfg['cache_mib']} MiB) ===", flush=True)
            t_out = results["live"].setdefault(tier, {})
            stock_tps = None
            for cname, cenv in sweep_cfgs:
                print(f"  [RUN] {cname} ...", flush=True)
                res = run_live(mcfg, cname, cenv, max_tokens=args.max_tokens)
                if cname == "Stock_Top8" and "error" not in res:
                    stock_tps = res["avg_tok_s"]
                elif stock_tps and stock_tps > 0 and "error" not in res:
                    res["speedup_vs_stock"] = round(res["avg_tok_s"] / stock_tps, 3)
                t_out[cname] = res
                _save_atomic(OUT_JSON, results)
                if "error" in res:
                    print(f"    [ERR] {res['error']}", flush=True)
                else:
                    sg = res.get("specgate") or {}
                    sg_s = f"fast={sg.get('fast_pct')}% fb={sg.get('exact_fallback_pct')}% hb={sg.get('heartbeat_pct')}%" if sg else "-"
                    sp = f"{res.get('speedup_vs_stock', 1.0):.2f}x"
                    print(
                        f"    avg={res['avg_tok_s']:.2f} warm={res['warm_tok_s']:.2f} peak={res['peak_tok_s']:.2f} tok/s "
                        f"({sp}) | ttft={res['avg_ttft_ms']}ms | vram={res['vram_peak_mib']} MiB | {sg_s}",
                        flush=True,
                    )

    if args.mode in ("kld", "all"):
        kld_cfgs: list[tuple[str, dict[str, str]]] = [
            ("ANM_v9_ColdSkip0.10", {"ANM_COLD_MIN_W": "0.10"}),
            ("SpecGate_0.90_S16", {"ANM_SPECGATE_CONF": "0.90", "ANM_SPECGATE_MAX_STREAK": "16"}),
            ("SpecGate_0.80_S16", {"ANM_SPECGATE_CONF": "0.80", "ANM_SPECGATE_MAX_STREAK": "16"}),
            ("SpecGate_0.65_S24", {"ANM_SPECGATE_CONF": "0.65", "ANM_SPECGATE_MAX_STREAK": "24"}),
            ("SpecGate_0.80_ColdSkip0.10", {"ANM_SPECGATE_CONF": "0.80", "ANM_SPECGATE_MAX_STREAK": "16", "ANM_COLD_MIN_W": "0.10"}),
        ]
        for mcfg in MODELS:
            tier = mcfg["tier"]
            if args.tiers and tier not in args.tiers:
                continue
            if not mcfg["model"].exists():
                continue
            print(f"\n=== EXACT -ub 1 KLD: {tier} (chunks={args.chunks}) ===", flush=True)
            k_out = results["kld"].setdefault(tier, {})
            base_path = OUT_DIR / f"kld_base_{tier}.bin"
            if not base_path.exists() or "Stock_Top8_Ref" not in k_out or k_out["Stock_Top8_Ref"].get("rc") != 0:
                print("  [KLD BASE] Stock_Top8 ...", flush=True)
                ref = run_kld(mcfg, "Stock_Top8_Ref", {}, base_path, make_base=True, chunks=args.chunks)
                k_out["Stock_Top8_Ref"] = ref
                _save_atomic(OUT_JSON, results)
                print(f"    PPL={ref.get('ppl')} ({ref.get('elapsed_s')}s rc={ref.get('rc')})", flush=True)
                if ref.get("rc") != 0:
                    continue
            for cname, cenv in kld_cfgs:
                print(f"  [KLD] {cname} ...", flush=True)
                kr = run_kld(mcfg, cname, cenv, base_path, make_base=False, chunks=args.chunks)
                k_out[cname] = kr
                _save_atomic(OUT_JSON, results)
                sg = kr.get("specgate") or {}
                sg_s = f"fast={sg.get('fast_pct')}% fb={sg.get('exact_fallback_pct')}%" if sg else "-"
                print(
                    f"    PPL={kr.get('ppl')} | KLD={kr.get('mean_kld')} | Top1={kr.get('same_top1_pct')}% "
                    f"| ({kr.get('elapsed_s')}s rc={kr.get('rc')}) | {sg_s}",
                    flush=True,
                )
            base_path.unlink(missing_ok=True)

    print(f"\n[DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
