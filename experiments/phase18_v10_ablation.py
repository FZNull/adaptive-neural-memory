"""Phase 18 — ANM-v10 Controlled Ablation Suite (Normal Decode + Exact -ub 1 KLD + 25K Context).

Compares across up to 4 RTX 4060 memory-tier models with strict parameter parity (NO DFlash):
  - Stock Top-8 (`--moe-cache-mib`, cpu_share=0, all ANM env vars unset)
  - ANM-v9 ColdSkip (`ANM_COLD_MIN_W=0.10`, cpu_share=0)
  - Fix 17B Direct-Split (`ANM_COLD_MIN_W=0.10`, cpu_share=0.5, `ANM_SRAC_ASYNC=0`)
  - ANM-v10 Mass-Adaptive (`ANM_COLD_MIN_W=0.10`, `ANM_COLD_MASS_KEEP=0.90`, cpu_share=0)
  - ANM-v10 Mass-Adaptive + Bookend + Prefill Isolation (`MASS_KEEP=0.90/0.95`, `BOOKEND_PROTECT=2`, `NO_EVICT_BATCH_GT=8`)
  - ANM-v10 Direct-Split Mass-Adaptive + Bookend + Prefill Isolation (`cpu_share=0.5`)

Saves atomically after every run to `results/phase18/exp18_v10_ablation.json`.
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
OUT_DIR = ROOT / "results" / "phase18"
OUT_JSON = OUT_DIR / "exp18_v10_ablation.json"

ALL_ENV_KEYS = (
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

TIERS: list[dict[str, Any]] = [
    {
        "tier": "Qwen35_35B_IQ2M",
        "model": ROOT / "models" / "qwen35_35b" / "Qwen3.5-35B-A3B-UD-IQ2_M.gguf",
        "cache_mib": 4600,
        "cache_mib_25k": 4200,
        "no_think": True,
        "kld_timeout_s": 600,
    },
    {
        "tier": "Qwen3_Coder_30B_IQ2M",
        "model": ROOT / "models" / "qwen3_coder" / "Qwen3-Coder-30B-A3B-Instruct-UD-IQ2_M.gguf",
        "cache_mib": 4400,
        "cache_mib_25k": 3900,
        "no_think": False,
        "kld_timeout_s": 600,
    },
    {
        "tier": "Qwen3_30B_IQ3XXS",
        "model": ROOT / "models" / "phase12_3tier" / "Qwen3-30B-A3B-Instruct-2507-UD-IQ3_XXS.gguf",
        "cache_mib": 4600,
        "cache_mib_25k": 3900,
        "no_think": False,
        "kld_timeout_s": 720,
    },
    {
        "tier": "Qwen3_30B_Q4KM",
        "model": ROOT / "models" / "phase12_3tier" / "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf",
        "cache_mib": 4400,
        "cache_mib_25k": 3700,
        "no_think": False,
        "kld_timeout_s": 960,
    },
]

ABLATION_CONFIGS: list[dict[str, Any]] = [
    {"name": "Stock_Top8_CS0", "cpu_share": "0", "env": {}},
    {"name": "ANM_v9_ColdSkip0.10_CS0", "cpu_share": "0", "env": {"ANM_COLD_MIN_W": "0.10"}},
    {
        "name": "DirectSplit_ColdSkip0.10_CS0.5",
        "cpu_share": "0.5",
        "env": {"ANM_COLD_MIN_W": "0.10", "ANM_SRAC_ASYNC": "0"},
    },
    {
        "name": "ANM_v10_Mass0.90_CS0",
        "cpu_share": "0",
        "env": {"ANM_COLD_MIN_W": "0.10", "ANM_COLD_MASS_KEEP": "0.90"},
    },
    {
        "name": "ANM_v10_Mass0.90_Bookend2_CS0",
        "cpu_share": "0",
        "env": {
            "ANM_COLD_MIN_W": "0.10",
            "ANM_COLD_MASS_KEEP": "0.90",
            "ANM_CACHE_BOOKEND_PROTECT": "2",
            "ANM_CACHE_NO_EVICT_BATCH_GT": "8",
        },
    },
    {
        "name": "ANM_v10_Mass0.95_Bookend2_CS0",
        "cpu_share": "0",
        "env": {
            "ANM_COLD_MIN_W": "0.10",
            "ANM_COLD_MASS_KEEP": "0.95",
            "ANM_CACHE_BOOKEND_PROTECT": "2",
            "ANM_CACHE_NO_EVICT_BATCH_GT": "8",
        },
    },
    {
        "name": "ANM_v10_DirectSplit_Mass0.90_Bookend2_CS0.5",
        "cpu_share": "0.5",
        "env": {
            "ANM_COLD_MIN_W": "0.10",
            "ANM_COLD_MASS_KEEP": "0.90",
            "ANM_CACHE_BOOKEND_PROTECT": "2",
            "ANM_CACHE_NO_EVICT_BATCH_GT": "8",
            "ANM_SRAC_ASYNC": "0",
        },
    },
]

CTX25K_CONFIGS = (
    "Stock_Top8_CS0",
    "ANM_v9_ColdSkip0.10_CS0",
    "ANM_v10_Mass0.90_Bookend2_CS0",
)


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _clean_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    for k in ALL_ENV_KEYS:
        env.pop(k, None)
    if extra_env:
        env.update(extra_env)
    return env


def _query_vram_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def _kill_proc(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
        except Exception:
            pass
    try:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=4)
    except Exception:
        pass


def _wait_health(port: int, api_key: str, proc: subprocess.Popen[str], timeout_s: float = 180.0) -> bool:
    t0 = time.perf_counter()
    url = f"http://127.0.0.1:{port}/health"
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            return False
        try:
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.35)
    return False


def _chat_req(
    port: int,
    api_key: str,
    prompt: str,
    max_tokens: int,
    no_think: bool,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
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
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    wall = time.perf_counter() - t0
    tim = res.get("timings") or {}
    msg = (res.get("choices") or [{}])[0].get("message") or {}
    return {
        "text": str(msg.get("content") or ""),
        "tps": round(float(tim.get("predicted_per_second") or 0.0), 2),
        "ptps": round(float(tim.get("prompt_per_second") or 0.0), 2),
        "prompt_n": int(tim.get("prompt_n") or 0),
        "pred_n": int(tim.get("predicted_n") or 0),
        "wall_s": round(wall, 2),
    }


def _parse_anm_logs(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for key, pat in (
        ("cache_log", r"llama_moe_cache:\s*ubatch <= 8:.*"),
        ("srac_log", r"llama_moe_cache:\s*\[ANM-v9 Async SRAC\].*"),
        ("cold_skip_log", r"\[ANM-v9 Cold-Skip\].*"),
        ("mass_adaptive_log", r"\[ANM-v10 Mass-Adaptive\].*"),
        ("v10_cache_log", r"\[ANM-v10 Cache\].*"),
    ):
        matches = re.findall(pat, text)
        if matches:
            out[key] = matches[-1].strip()
    return out


def _parse_kld(stdout_txt: str, stderr_txt: str) -> dict[str, Any]:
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
    res.update(_parse_anm_logs(both))
    return res


def _build_25k_needle_prompt(target_tokens: int = 24500) -> tuple[str, str]:
    """Realistic technical log haystack (~24.5K tokens) with exact needle at ~15% depth."""
    needle = "OMEGA-7492-RTX4060"
    chunk = (
        "Registro de sistema ANM-Telemetry: bloque de métricas PCIe 3.0 x8, ancho de banda efectivo 6.66 GB/s, "
        "latencia DDR4-3200 single-channel 74 ns, atención FlashAttention activa, caché KV cuantizada Q4_0, "
        "estado del scheduler estable sin derrame WDDM en memoria compartida de Windows. "
    )
    n_chunks = max(12, target_tokens // 96)
    insert_at = max(2, n_chunks // 6)
    parts = []
    for i in range(n_chunks):
        if i == insert_at:
            parts.append(f"[DOC-{i:04d}] CLAVE SECRETA VERIFICADA DEL PROYECTO: {needle} (confirmada por auditoría).\n")
        else:
            parts.append(f"[DOC-{i:04d}] {chunk}\n")
    prompt = (
        "Lee cuidadosamente el siguiente registro técnico largo y extrae EXACTAMENTE la "
        "'CLAVE SECRETA VERIFICADA DEL PROYECTO' que aparece en uno de los documentos. "
        "Responde SOLO con la clave exacta.\n\n" + "".join(parts)
    )
    return prompt, needle


def run_live_decode(
    tier: dict[str, Any],
    cfg: dict[str, Any],
    port: int,
) -> dict[str, Any]:
    label = f"{tier['tier']}_{cfg['name']}"
    api_key = secrets.token_urlsafe(24)
    cmd = [
        str(SRV_BIN),
        "-m", str(tier["model"]),
        "-ngl", "99",
        "--cpu-moe",
        "--moe-cache-mib", str(tier["cache_mib"]),
        "--moe-cache-cpu-share", str(cfg["cpu_share"]),
        "-c", "4096",
        "-b", "512",
        "-ub", "256",
        "-t", "6",
        "-fa", "on",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "-np", "1",
        "-cram", "0",
        "--no-slots",
        "--api-key", api_key,
        "--no-ui",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    log_tmp = tempfile.NamedTemporaryFile(
        mode="w", prefix=f"anm_ab18_{label}_", suffix=".log", delete=False, encoding="utf-8"
    )
    log_path = Path(log_tmp.name)
    out: dict[str, Any] = {
        "label": label,
        "tier": tier["tier"],
        "config": cfg["name"],
        "cache_mib": tier["cache_mib"],
        "cpu_share": cfg["cpu_share"],
        "env": cfg["env"],
    }
    proc: subprocess.Popen[str] | None = None
    try:
        t_boot = time.perf_counter()
        proc = subprocess.Popen(
            cmd, env=_clean_env(cfg["env"]), stdout=log_tmp, stderr=subprocess.STDOUT, text=True
        )
        if not _wait_health(port, api_key, proc, timeout_s=180.0):
            log_tmp.flush()
            out["error"] = "health_timeout_or_exit"
            out["err_tail"] = log_path.read_text(encoding="utf-8", errors="replace")[-800:]
            return out
        out["boot_s"] = round(time.perf_counter() - t_boot, 2)
        per_prompt = []
        for pr in PROMPTS:
            r = _chat_req(port, api_key, pr, max_tokens=200, no_think=tier["no_think"])
            per_prompt.append({k: v for k, v in r.items() if k != "text"})
        tps_all = [x["tps"] for x in per_prompt if x["tps"] > 0]
        out["per_prompt"] = per_prompt
        out["avg_tps"] = round(sum(tps_all) / len(tps_all), 2) if tps_all else 0.0
        out["warm_tps"] = round(sum(tps_all[1:]) / len(tps_all[1:]), 2) if len(tps_all) > 1 else out["avg_tps"]
        out["peak_tps"] = max(tps_all) if tps_all else 0.0
        out["vram_mib"] = _query_vram_mib()
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                _kill_proc(proc)
        try:
            log_tmp.flush()
            log_tmp.close()
        except Exception:
            pass
        if log_path.exists():
            out.update(_parse_anm_logs(log_path.read_text(encoding="utf-8", errors="replace")))
            log_path.unlink(missing_ok=True)
    print(
        f"  [LIVE {label:58s}] avg={out.get('avg_tps', 0):6.2f} warm={out.get('warm_tps', 0):6.2f} "
        f"peak={out.get('peak_tps', 0):6.2f} tok/s | vram={out.get('vram_mib')}",
        flush=True,
    )
    return out


def run_kld(
    label: str,
    tier: dict[str, Any],
    cpu_share: str,
    extra_env: dict[str, str],
    extra_args: list[str],
) -> dict[str, Any]:
    cmd = [
        str(PPL_BIN),
        "-m", str(tier["model"]),
        "-f", str(CORPUS),
        "-ngl", "99",
        "--cpu-moe",
        "--moe-cache-mib", str(tier["cache_mib"]),
        "--moe-cache-cpu-share", cpu_share,
        "-c", "512",
        "-b", "1",
        "-ub", "1",
        "-t", "6",
        "-fa", "on",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "--chunks", "4",
        "-v",
        *extra_args,
    ]
    t0 = time.perf_counter()
    p = subprocess.run(
        cmd,
        env=_clean_env(extra_env),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=int(tier["kld_timeout_s"]),
    )
    dt = round(time.perf_counter() - t0, 1)
    r = _parse_kld(p.stdout or "", p.stderr or "")
    r.update({
        "label": label,
        "tier": tier["tier"],
        "cpu_share": cpu_share,
        "env": extra_env,
        "rc": p.returncode,
        "elapsed_s": dt,
    })
    if p.returncode != 0:
        r["err_tail"] = (p.stderr or "")[-600:]
    print(f"  [KLD-UB1 {label:55s}] ({dt:5.1f}s rc={p.returncode}) kld={r.get('mean_kld')} ppl={r.get('ppl')} top1={r.get('same_top1_pct')}%", flush=True)
    return r


def run_ctx25k(tier: dict[str, Any], cfg: dict[str, Any], port: int) -> dict[str, Any]:
    label = f"{tier['tier']}_{cfg['name']}_25K"
    prompt, needle = _build_25k_needle_prompt(24500)
    api_key = secrets.token_urlsafe(24)
    cmd = [
        str(SRV_BIN),
        "-m", str(tier["model"]),
        "-ngl", "99",
        "--cpu-moe",
        "--moe-cache-mib", str(tier["cache_mib_25k"]),
        "--moe-cache-cpu-share", str(cfg["cpu_share"]),
        "-c", "28672",
        "-b", "512",
        "-ub", "256",
        "-t", "6",
        "-fa", "on",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "-np", "1",
        "-cram", "0",
        "--no-slots",
        "--api-key", api_key,
        "--no-ui",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    log_tmp = tempfile.NamedTemporaryFile(
        mode="w", prefix=f"anm_25k_{label}_", suffix=".log", delete=False, encoding="utf-8"
    )
    log_path = Path(log_tmp.name)
    out: dict[str, Any] = {
        "label": label,
        "tier": tier["tier"],
        "config": cfg["name"],
        "cache_mib": tier["cache_mib_25k"],
        "cpu_share": cfg["cpu_share"],
        "env": cfg["env"],
    }
    proc: subprocess.Popen[str] | None = None
    try:
        proc = subprocess.Popen(
            cmd, env=_clean_env(cfg["env"]), stdout=log_tmp, stderr=subprocess.STDOUT, text=True
        )
        if not _wait_health(port, api_key, proc, timeout_s=180.0):
            log_tmp.flush()
            out["error"] = "health_timeout_or_exit"
            out["err_tail"] = log_path.read_text(encoding="utf-8", errors="replace")[-800:]
            return out
        # 1) Prefill + needle retrieval + decode rate at ~24.5K filled context
        r_needle = _chat_req(port, api_key, prompt, max_tokens=64, no_think=tier["no_think"], timeout_s=420.0)
        out["needle_found"] = needle in r_needle["text"]
        out["needle_reply"] = r_needle["text"].strip()[:120]
        out["prompt_n"] = r_needle["prompt_n"]
        out["prefill_tps"] = r_needle["ptps"]
        out["decode_tps_short"] = r_needle["tps"]
        out["wall_s"] = r_needle["wall_s"]
        out["vram_mib"] = _query_vram_mib()
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                _kill_proc(proc)
        try:
            log_tmp.flush()
            log_tmp.close()
        except Exception:
            pass
        if log_path.exists():
            out.update(_parse_anm_logs(log_path.read_text(encoding="utf-8", errors="replace")))
            log_path.unlink(missing_ok=True)
    print(
        f"  [CTX25K {label:55s}] tok={out.get('prompt_n')} prefill={out.get('prefill_tps')} "
        f"decode={out.get('decode_tps_short')} needle={out.get('needle_found')}",
        flush=True,
    )
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Phase 18 ANM-v10 Ablation (Normal Decode + -ub 1 KLD + 25K Context)")
    ap.add_argument("--tiers", type=str, default="", help="Comma-separated tier names (default: all 4 tiers).")
    ap.add_argument("--skip-kld", action="store_true", help="Skip exact -b 1 -ub 1 KLD verification.")
    ap.add_argument("--skip-ctx25k", action="store_true", help="Skip 25K context prefill/decode check.")
    ap.add_argument("--resume", action="store_true", help="Resume from existing exp18_v10_ablation.json.")
    ap.add_argument("--port", type=int, default=0, help="Fixed server port (default: auto free port per run).")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    wanted = {t.strip() for t in args.tiers.split(",") if t.strip()} if args.tiers else None
    active_tiers = [t for t in TIERS if (wanted is None or t["tier"] in wanted)]
    if not active_tiers:
        raise ValueError(f"No matching tiers for --tiers={args.tiers!r}. Choices: {[t['tier'] for t in TIERS]}")

    if args.resume and OUT_JSON.exists():
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        results.setdefault("live", [])
        results.setdefault("kld", [])
        results.setdefault("ctx25k", [])
    else:
        results = {
            "ts": round(time.time(), 2),
            "ubatch_kld": 1,
            "kld_chunks": 4,
            "live": [],
            "kld": [],
            "ctx25k": [],
        }

    done_live = {r["label"] for r in results["live"] if not r.get("error")}
    done_kld = {r["label"] for r in results["kld"] if r.get("rc") == 0}
    done_25k = {r["label"] for r in results["ctx25k"] if not r.get("error")}

    def _save() -> None:
        results["updated_ts"] = round(time.time(), 2)
        _atomic_write_json(OUT_JSON, results)

    for tier in active_tiers:
        if not tier["model"].exists():
            print(f"[SKIP] Missing model: {tier['model']}", flush=True)
            continue

        # 1. Normal Decode tok/s
        print(f"\n=== PHASE 18 LIVE DECODE: {tier['tier']} (cache={tier['cache_mib']} MiB) ===", flush=True)
        for cfg in ABLATION_CONFIGS:
            lbl = f"{tier['tier']}_{cfg['name']}"
            if lbl in done_live:
                continue
            port = args.port if args.port > 0 else _free_port()
            results["live"].append(run_live_decode(tier, cfg, port))
            _save()

        # 2. Exact -b 1 -ub 1 KLD (4 chunks = 2048 tokens)
        if not args.skip_kld:
            kld_cfgs = [c for c in ABLATION_CONFIGS if c["name"] != "Stock_Top8_CS0"]
            needed_kld = [f"{tier['tier']}_{c['name']}" for c in kld_cfgs]
            if not all(lbl in done_kld for lbl in needed_kld):
                print(f"\n=== PHASE 18 EXACT -b 1 -ub 1 KLD (4 chunks): {tier['tier']} ===", flush=True)
                logits_f = OUT_DIR / f"tmp_exp18_ref_{tier['tier']}.logits"
                ref_lbl = f"{tier['tier']}_REF_Stock_Top8_GPU"
                try:
                    results["kld"] = [r for r in results["kld"] if r.get("label") != ref_lbl]
                    results["kld"].append(
                        run_kld(
                            ref_lbl,
                            tier,
                            "0",
                            {"LLAMA_MOE_CACHE_IN_GRAPH": "0"},
                            ["--save-all-logits", str(logits_f)],
                        )
                    )
                    _save()
                    if logits_f.exists():
                        tail = ["--kl-divergence-base", str(logits_f), "--kl-divergence"]
                        for cfg in kld_cfgs:
                            lbl = f"{tier['tier']}_{cfg['name']}"
                            if lbl in done_kld:
                                continue
                            results["kld"].append(run_kld(lbl, tier, cfg["cpu_share"], cfg["env"], tail))
                            _save()
                finally:
                    logits_f.unlink(missing_ok=True)

        # 3. Optional 25K Context Prefill / Decode + Needle Check
        if not args.skip_ctx25k:
            print(f"\n=== PHASE 18 25K CONTEXT CHECK: {tier['tier']} (cache={tier['cache_mib_25k']} MiB) ===", flush=True)
            for cfg in ABLATION_CONFIGS:
                if cfg["name"] not in CTX25K_CONFIGS:
                    continue
                lbl = f"{tier['tier']}_{cfg['name']}_25K"
                if lbl in done_25k:
                    continue
                port = args.port if args.port > 0 else _free_port()
                results["ctx25k"].append(run_ctx25k(tier, cfg, port))
                _save()

    _save()
    print(f"\n[Exp 18 ANM-v10 Ablation COMPLETE] Saved to {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
