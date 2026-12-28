"""Phase 21 Exp 1 — ANM-v13 Exact AutoQ2K KLD, Shadow-VRAM / N3 Sweep, N1 HotSet & Fast AutoQ2K Build.

Measures on Qwen3-30B-A3B Q4_K_M (17.28 GB NVMe overflow on RTX 4060 8 GB / 16 GB DDR4):
  1. Exact -b 1 -ub 1 KLD vs Stock Q4_K_M reference (reusing phase20 kld_base_Qwen3_30B_Q4KM.bin):
     - AutoQ2K_Exact_P0 (1-file Q2_K shadow, exact Top-8)
     - AutoQ2K_Exact_P6 (+ Zipfian hot promotion P=6)
     - AutoQ2K_N3_WProm030 (+ N3 Router-Weighted Precision Promotion w >= 0.30)
     - AutoQ2K_N3_VRAM1200 (1200 MiB compact Q2_K shadow bank + N3)
     - AutoQ2K_N3_VRAM1800 (1800 MiB compact Q2_K shadow bank + N3)
     - ANM_v13_Full_T1_T2_N3_VRAM1200 (DualGraph + Surgical 0.75 + BookendBoost + AutoQ2K N3)
  2. Live throughput & Prompt-0 HotSet N1 proof across Shadow VRAM sizes & reclaimed 4800 MiB cache.
  3. Fast AutoQ2K 12-thread double-buffered async builder wall-time vs Phase 20's 250.9 s.

Saves atomically to `results/phase21/exp21_1_autoq2k_kld_and_v13_sweep.json`.
"""

from __future__ import annotations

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
KLD_BASE = ROOT / "results" / "phase20" / "kld_base_Qwen3_30B_Q4KM.bin"
OUT_DIR = ROOT / "results" / "phase21"
OUT_JSON = OUT_DIR / "exp21_1_autoq2k_kld_and_v13_sweep.json"

Q4_MODEL = ROOT / "models" / "phase12_3tier" / "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
SHADOW_BIN = Path(str(Q4_MODEL) + ".anm_shadow_q2k.bin")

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
    "ANM_SURGICAL_BOOKEND_BOOST",
    "ANM_SHADOW_GGUF",
    "ANM_SHADOW_AUTO",
    "ANM_SHADOW_VRAM_MIB",
    "ANM_SHADOW_PROMOTE",
    "ANM_SHADOW_PROMOTE_W",
    "ANM_HOTSET",
    "ANM_HOTSET_FRAC",
    "ANM_HOTSET_PATH",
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

_SG_RE = re.compile(
    r"\[ANM-SpecGate\].*?fast=(\d+)\s+\(([0-9.]+)%\).*?exact_fallback=(\d+)\s+\(([0-9.]+)%(?::\s*conf=(\d+)\s+mass=(\d+))?\).*?dual_reuse=(\d+)/(\d+)\s+\|\s+surg=(\d+)/(\d+)"
)
_SH_RE = re.compile(
    r"\[ANM-ColdShadow\]\s+vram_hits=(\d+)\s+\|\s+ram_uploads=(\d+)\s+\(([0-9.]+)\s+MiB PCIe, 0 NVMe\)\s+\|\s+freq_prom=(\d+)\s+\|\s+weight_prom=(\d+)"
)
_HS_RE = re.compile(r"\[ANM-v13 HotSet\]\s+preloaded\s+(\d+)\s+hot\s+\+\s+(\d+)\s+shadow.*?in\s+([0-9.]+)\s+s")
_SYNC_RE = re.compile(r"map_sync_skip=(\d+)/(\d+)")
_BUILD_RE = re.compile(r"built Q2_K shadow cache \(([0-9.]+) GiB, (\d+) threads async\) in ([0-9.]+) s")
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
        time.sleep(0.35)
    return False


def _save_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def run_kld_case(name: str, extra_env: dict[str, str], cache_mib: int = 4400, chunks: int = 2) -> dict[str, Any]:
    cmd = [
        str(PPL_BIN),
        "-m", str(Q4_MODEL),
        "-f", str(CORPUS),
        "-c", "512",
        "-b", "1",
        "-ub", "1",
        "--chunks", str(chunks),
        "-t", "6",
        "-ngl", "99",
        "--cpu-moe",
        "--moe-cache-mib", str(cache_mib),
        "-fa", "on",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "--kl-divergence",
        "--kl-divergence-base", str(KLD_BASE),
    ]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, env=_clean_env(extra_env), capture_output=True, text=True, encoding="utf-8", errors="replace")
    elapsed = round(time.perf_counter() - t0, 1)
    txt = res.stdout + "\n" + res.stderr
    km = _KLD_RE.search(txt)
    tm = _TOP1_RE.search(txt)
    pm = _MPPL_RE.search(txt)
    sh = _SH_RE.search(txt)
    out: dict[str, Any] = {
        "ok": res.returncode == 0 and km is not None,
        "rc": res.returncode,
        "cache_mib": cache_mib,
        "elapsed_s": elapsed,
        "mean_kld": float(km.group(1)) if km else None,
        "kld_se": float(km.group(2)) if km else None,
        "same_top1_pct": float(tm.group(1)) if tm else None,
        "mean_ppl": float(pm.group(1)) if pm else None,
    }
    if sh:
        out["shadow_vram_hits"] = int(sh.group(1))
        out["shadow_ram_uploads"] = int(sh.group(2))
        out["shadow_pcie_mib"] = float(sh.group(3))
        out["freq_prom"] = int(sh.group(4))
        out["weight_prom"] = int(sh.group(5))
    return out


def run_server_bench(
    cfg_name: str,
    extra_env: dict[str, str],
    cache_mib: int = 4400,
    max_tokens: int = 160,
    ubatch: int = 256,
) -> dict[str, Any]:
    port = _free_port()
    api_key = secrets.token_hex(12)
    env = _clean_env(extra_env)
    cmd = [
        str(SRV_BIN),
        "-m", str(Q4_MODEL),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--api-key", api_key,
        "-c", "4096",
        "-b", str(max(512, ubatch)),
        "-ub", str(ubatch),
        "-t", "6",
        "-ngl", "99",
        "--cpu-moe",
        "--moe-cache-mib", str(cache_mib),
        "-fa", "on",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "--no-slots",
    ]
    log_fd, log_path = tempfile.mkstemp(prefix=f"anm_p21_{cfg_name}_", suffix=".log")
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
            "freq_prom": int(sh_m.group(4)),
            "weight_prom": int(sh_m.group(5)),
        })
    hs_m = _HS_RE.search(log_txt)
    if hs_m:
        tel.update({
            "hotset_preloaded_hot": int(hs_m.group(1)),
            "hotset_preloaded_sh": int(hs_m.group(2)),
            "hotset_preload_s": float(hs_m.group(3)),
        })
    sy_m = _SYNC_RE.search(log_txt)
    if sy_m:
        tel["map_sync_skip"] = f"{sy_m.group(1)}/{sy_m.group(2)}"

    tps_vals = [p["tps"] for p in per_prompt if p["tps"] > 0]
    return {
        "ok": True,
        "config": cfg_name,
        "cache_mib": cache_mib,
        "boot_s": boot_s,
        "vram_peak_mib": vram_peak,
        "p0_tps": per_prompt[0]["tps"] if per_prompt else 0.0,
        "avg_tps": round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else 0.0,
        "warm_tps": round(sum(tps_vals[1:]) / len(tps_vals[1:]), 2) if len(tps_vals) > 1 else 0.0,
        "peak_tps": round(max(tps_vals), 2) if tps_vals else 0.0,
        "per_prompt": per_prompt,
        "telemetry": tel,
    }


def benchmark_fast_autoq2k_build() -> dict[str, Any]:
    """Benchmarks Opt B (12-thread persistent pool + double-buffered async NVMe writer) vs Phase 20's 250.9 s."""
    bak = SHADOW_BIN.with_suffix(".bin.p20bak")
    had_existing = SHADOW_BIN.exists()
    if had_existing:
        if bak.exists():
            bak.unlink()
        SHADOW_BIN.rename(bak)
    port = _free_port()
    api_key = secrets.token_hex(12)
    log_fd, log_path = tempfile.mkstemp(prefix="anm_p21_fastbuild_", suffix=".log")
    os.close(log_fd)
    env = _clean_env({"ANM_SHADOW_AUTO": "q2_k", "ANM_SHADOW_VRAM_MIB": "600"})
    cmd = [
        str(SRV_BIN), "-m", str(Q4_MODEL), "--host", "127.0.0.1", "--port", str(port),
        "--api-key", api_key, "-c", "2048", "-b", "512", "-ub", "256", "-t", "6",
        "-ngl", "99", "--cpu-moe", "--moe-cache-mib", "4400", "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "--no-slots",
    ]
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, env=env, stdout=open(log_path, "wb"), stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    ok = False
    try:
        ok = _wait_health(port, api_key, timeout_s=360.0)
        wall_s = round(time.perf_counter() - t0, 2)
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
    bm = _BUILD_RE.search(log_txt)
    if ok and SHADOW_BIN.exists() and SHADOW_BIN.stat().st_size > 1_000_000_000:
        if bak.exists():
            bak.unlink()
    elif bak.exists() and not SHADOW_BIN.exists():
        bak.rename(SHADOW_BIN)
    return {
        "ok": ok,
        "total_boot_s": wall_s,
        "phase20_prev_boot_s": 250.9,
        "speedup_vs_p20": round(250.9 / wall_s, 2) if wall_s > 0 else 0.0,
        "build_s_logged": float(bm.group(3)) if bm else None,
        "threads_logged": int(bm.group(2)) if bm else None,
        "size_gib": float(bm.group(1)) if bm else None,
    }


def main() -> None:
    assert KLD_BASE.exists(), f"Missing KLD base: {KLD_BASE}"
    state: dict[str, Any] = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    state.setdefault("kld_autoq2k_vs_q4km", {})
    state.setdefault("speed_v13", {})

    # ── Part 1: Exact -b 1 KLD of AutoQ2K & N3 Router-Weighted Precision ──
    kld_cases: list[tuple[str, int, dict[str, str]]] = [
        ("AutoQ2K_Exact_P0", 4400, {"ANM_SHADOW_AUTO": "q2_k", "ANM_SHADOW_VRAM_MIB": "600", "ANM_SHADOW_PROMOTE": "0"}),
        ("AutoQ2K_Exact_P6", 4400, {"ANM_SHADOW_AUTO": "q2_k", "ANM_SHADOW_VRAM_MIB": "600", "ANM_SHADOW_PROMOTE": "6"}),
        ("AutoQ2K_N3_WProm030", 4400, {"ANM_SHADOW_AUTO": "q2_k", "ANM_SHADOW_VRAM_MIB": "600", "ANM_SHADOW_PROMOTE": "6", "ANM_SHADOW_PROMOTE_W": "0.30"}),
        ("AutoQ2K_N3_VRAM1200", 4400, {"ANM_SHADOW_AUTO": "q2_k", "ANM_SHADOW_VRAM_MIB": "1200", "ANM_SHADOW_PROMOTE": "6", "ANM_SHADOW_PROMOTE_W": "0.30"}),
        ("AutoQ2K_N3_VRAM1800", 4800, {"ANM_SHADOW_AUTO": "q2_k", "ANM_SHADOW_VRAM_MIB": "1800", "ANM_SHADOW_PROMOTE": "6", "ANM_SHADOW_PROMOTE_W": "0.30"}),
        ("ANM_v13_Full_DualSurg_AutoQ2K_N3", 4800, {
            "ANM_SHADOW_AUTO": "q2_k", "ANM_SHADOW_VRAM_MIB": "1600", "ANM_SHADOW_PROMOTE": "6", "ANM_SHADOW_PROMOTE_W": "0.30",
            "ANM_SPECGATE_CONF": "0.80", "ANM_SPECGATE_MIN_AVG_MASS": "0.85", "ANM_SPECGATE_MIN_LAYER_MASS": "0.35",
            "ANM_SPECGATE_MAX_STREAK": "16", "ANM_DUAL_GRAPH": "1",
            "ANM_SURGICAL_TAU": "0.75", "ANM_SURGICAL_TOP1": "1", "ANM_SURGICAL_ON_CONF": "1", "ANM_SURGICAL_BOOKEND_BOOST": "0.10",
        }),
    ]
    print("=== PART 1: EXACT -b 1 KLD OF AUTOQ2K & ANM-v13 N3 vs STOCK Q4_K_M ===", flush=True)
    for name, cmib, env in kld_cases:
        if state["kld_autoq2k_vs_q4km"].get(name, {}).get("ok"):
            print(f"  [SKIP] {name}", flush=True)
            continue
        r = run_kld_case(name, env, cache_mib=cmib)
        state["kld_autoq2k_vs_q4km"][name] = r
        _save_atomic(OUT_JSON, state)
        print(f"  [{name}] kld={r['mean_kld']} top1={r['same_top1_pct']}% ppl={r['mean_ppl']} ({r['elapsed_s']}s)", flush=True)

    # ── Part 2: Live Throughput Sweep + N1 HotSet Prompt-0 Proof ──
    hs_file = OUT_DIR / "qwen3_30b_q4km_test.anm_hotset.bin"
    if hs_file.exists():
        hs_file.unlink()
    base_sg = {
        "ANM_SHADOW_AUTO": "q2_k",
        "ANM_SHADOW_PROMOTE": "6",
        "ANM_SPECGATE_CONF": "0.80",
        "ANM_SPECGATE_MIN_AVG_MASS": "0.85",
        "ANM_SPECGATE_MIN_LAYER_MASS": "0.35",
        "ANM_SPECGATE_MAX_STREAK": "16",
        "ANM_DUAL_GRAPH": "1",
        "ANM_SURGICAL_TAU": "0.75",
        "ANM_SURGICAL_TOP1": "1",
        "ANM_SURGICAL_ON_CONF": "1",
        "ANM_SURGICAL_BOOKEND_BOOST": "0.10",
    }
    speed_cases: list[tuple[str, int, dict[str, str]]] = [
        ("V13_AutoQ2K_VRAM1200_4400", 4400, {**base_sg, "ANM_SHADOW_VRAM_MIB": "1200", "ANM_SHADOW_PROMOTE_W": "0.30"}),
        ("V13_AutoQ2K_VRAM1600_4800_ColdSaveHS", 4800, {**base_sg, "ANM_SHADOW_VRAM_MIB": "1600", "ANM_SHADOW_PROMOTE_W": "0.30", "ANM_HOTSET": "1", "ANM_HOTSET_PATH": str(hs_file)}),
        ("V13_AutoQ2K_VRAM1600_4800_WarmHotSet_N1", 4800, {**base_sg, "ANM_SHADOW_VRAM_MIB": "1600", "ANM_SHADOW_PROMOTE_W": "0.30", "ANM_HOTSET": "1", "ANM_HOTSET_PATH": str(hs_file)}),
        ("V13_AutoQ2K_VRAM2200_4800_WarmHotSet_N1", 4800, {**base_sg, "ANM_SHADOW_VRAM_MIB": "2200", "ANM_SHADOW_PROMOTE_W": "0.35", "ANM_HOTSET": "1", "ANM_HOTSET_PATH": str(hs_file)}),
        ("V13_AutoQ2K_Exact_N3_4800_WarmHotSet", 4800, {
            "ANM_SHADOW_AUTO": "q2_k", "ANM_SHADOW_VRAM_MIB": "1400", "ANM_SHADOW_PROMOTE": "6", "ANM_SHADOW_PROMOTE_W": "0.30",
            "ANM_HOTSET": "1", "ANM_HOTSET_PATH": str(hs_file),
        }),
    ]
    print("\n=== PART 2: LIVE SPEED SWEEP & N1 HOTSET PROMPT-0 PROOF (Q4_K_M 17.3 GB) ===", flush=True)
    for name, cmib, env in speed_cases:
        if state["speed_v13"].get(name, {}).get("ok"):
            print(f"  [SKIP] {name}", flush=True)
            continue
        r = run_server_bench(name, env, cache_mib=cmib)
        state["speed_v13"][name] = r
        _save_atomic(OUT_JSON, state)
        print(
            f"  [{name}] p0={r.get('p0_tps')} avg={r.get('avg_tps')} warm={r.get('warm_tps')} pk={r.get('peak_tps')} tok/s | "
            f"vram={r.get('vram_peak_mib')} boot={r.get('boot_s')}s | tel={r.get('telemetry')}",
            flush=True,
        )

    # ── Part 3: Fast AutoQ2K Parallel Builder Benchmark (Opt B) ──
    if not state.get("fast_autoq2k_build", {}).get("ok"):
        print("\n=== PART 3: OPT B FAST AUTOQ2K BUILDER BENCHMARK (vs 250.9 s) ===", flush=True)
        fb = benchmark_fast_autoq2k_build()
        state["fast_autoq2k_build"] = fb
        _save_atomic(OUT_JSON, state)
        print(f"  [FastBuild] {fb}", flush=True)

    print(f"\n[DONE] Saved to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
