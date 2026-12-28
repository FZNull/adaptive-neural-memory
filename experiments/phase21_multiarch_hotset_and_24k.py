"""Phase 21 Exp 2 — Multi-Architecture ANM-v13 Benchmark (N1 HotSet + Epoch Opt + H6 Bookend + 24K Context).

Tests ANM-v13 optimizations across 3 additional MoE architectures + 24K filled context on RTX 4060 8 GB:
  1. Qwen3.5-35B-A3B IQ2_M   (qwen35moe Hybrid Gated DeltaNet)
  2. Qwen3-Coder-30B-A3B IQ2_M (qwen3moe)
  3. GLM-4.7-Flash IQ2_M     (deepseek2 MLA MoE + shared expert)
For each architecture:
  - Cold start (saves 12 KB .anm_hotset.bin) vs Fresh Cold Restart with N1 HotSet preloaded (Prompt-0 jump!)
  - Exact -b 1 KLD check of H6 BookendBoost (0.10) vs Phase 20 SurgicalGate
  - 24K filled-context Needle-in-a-Haystack with -ub 1024/2048 + ANM_CACHE_NO_EVICT_BATCH_GT=8 vs Stock -ub 256!

Saves atomically to `results/phase21/exp21_2_multiarch_hotset_and_24k.json`.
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
OUT_DIR = ROOT / "results" / "phase21"
OUT_JSON = OUT_DIR / "exp21_2_multiarch_hotset_and_24k.json"

ALL_ANM_ENV_KEYS = (
    "ANM_TOPK_MIN_W", "ANM_COLD_MIN_W", "ANM_COLD_MASS_KEEP",
    "ANM_P1_TOPK", "ANM_P1_BOOKEND", "ANM_SRAC_ASYNC", "ANM_SRAC_ALPHA",
    "ANM_SRAC_DELAY", "ANM_SRAC_FLUSH_LAST", "ANM_CACHE_BOOKEND_PROTECT",
    "ANM_CACHE_NO_EVICT_BATCH_GT", "ANM_SPECCACHE_MIN_LAYER_SLOTS", "ANM_SPECCACHE_PROFILE",
    "ANM_SPECGATE_CONF", "ANM_SPECGATE_MIN_MARGIN", "ANM_SPECGATE_MIN_AVG_MASS",
    "ANM_SPECGATE_MIN_LAYER_MASS", "ANM_SPECGATE_MAX_TOP1_MISS", "ANM_SPECGATE_MAX_STREAK",
    "ANM_DUAL_GRAPH", "ANM_SURGICAL_TAU", "ANM_SURGICAL_TOP1", "ANM_SURGICAL_ON_CONF",
    "ANM_SURGICAL_BOOKEND_BOOST", "ANM_SHADOW_GGUF", "ANM_SHADOW_AUTO",
    "ANM_SHADOW_VRAM_MIB", "ANM_SHADOW_PROMOTE", "ANM_SHADOW_PROMOTE_W",
    "ANM_HOTSET", "ANM_HOTSET_FRAC", "ANM_HOTSET_PATH", "ANM_DUMP_MOE_ACTS",
    "LLAMA_MOE_CACHE_IN_GRAPH", "LLAMA_MOE_CACHE_WARMUP",
)

PROMPTS = [
    "Escribe una implementación limpia en Python de un árbol AVL con inserción y rotaciones, explicando cada paso en español.",
    "Explica en detalle cómo funciona la arquitectura de memoria virtual con tablas de páginas multinivel, TLB y page faults en Linux.",
    "Resuelve paso a paso: un sistema MoE tiene 48 capas, 128 expertos y caché VRAM de 4.4 GiB con 25% de misses; calcula la latencia en PCIe 3.0 x8.",
    "Diseña un planificador lock-free tipo ring buffer SPSC en C++17 con memory_order_acquire y memory_order_release, explicando por qué evita data races.",
]

MODELS = [
    {
        "tier": "Qwen35_35B_IQ2M",
        "model": ROOT / "models" / "qwen35_35b" / "Qwen3.5-35B-A3B-UD-IQ2_M.gguf",
        "cache_mib": 4800,
        "ctx_24k_cache": 4500,
        "kld_base": None,
        "no_think": True,
    },
    {
        "tier": "Qwen3_Coder_30B_IQ2M",
        "model": ROOT / "models" / "qwen3_coder" / "Qwen3-Coder-30B-A3B-Instruct-UD-IQ2_M.gguf",
        "cache_mib": 4800,
        "ctx_24k_cache": 3900,
        "kld_base": ROOT / "results" / "phase20" / "kld_base_Qwen3_Coder_30B_IQ2M.bin",
        "no_think": False,
    },
    {
        "tier": "GLM47_Flash_IQ2M",
        "model": ROOT / "models" / "glm" / "GLM-4.7-Flash-UD-IQ2_M.gguf",
        "cache_mib": 4600,
        "ctx_24k_cache": None,
        "kld_base": ROOT / "results" / "phase20" / "kld_base_GLM47_Flash_IQ2M.bin",
        "no_think": True,
    },
]

_SG_RE = re.compile(
    r"\[ANM-SpecGate\].*?fast=(\d+)\s+\(([0-9.]+)%\).*?exact_fallback=(\d+)\s+\(([0-9.]+)%(?::\s*conf=(\d+)\s+mass=(\d+))?\).*?dual_reuse=(\d+)/(\d+)\s+\|\s+surg=(\d+)/(\d+)"
)
_HS_RE = re.compile(r"\[ANM-v13 HotSet\]\s+preloaded\s+(\d+)\s+hot\s+\+\s+(\d+)\s+shadow.*?in\s+([0-9.]+)\s+s")
_SYNC_RE = re.compile(r"map_sync_skip=(\d+)/(\d+)")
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
            text=True, timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return -1


def _wait_health(port: int, api_key: str, timeout_s: float = 180.0) -> bool:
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
        time.sleep(0.3)
    return False


def _save_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def run_live(
    model_path: Path,
    cfg_name: str,
    extra_env: dict[str, str],
    cache_mib: int,
    no_think: bool = False,
    ctx_size: int = 4096,
    ubatch: int = 256,
    prompts: list[str] | None = None,
    max_tokens: int = 160,
) -> dict[str, Any]:
    port = _free_port()
    api_key = secrets.token_hex(12)
    cmd = [
        str(SRV_BIN), "-m", str(model_path), "--host", "127.0.0.1", "--port", str(port),
        "--api-key", api_key, "-c", str(ctx_size), "-b", str(max(512, ubatch)), "-ub", str(ubatch),
        "-t", "6", "-ngl", "99", "--cpu-moe", "--moe-cache-mib", str(cache_mib),
        "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-cram", "0", "--no-slots",
    ]
    if no_think:
        cmd += ["--reasoning-budget", "0"]
    log_fd, log_path = tempfile.mkstemp(prefix=f"anm_p21m_{cfg_name}_", suffix=".log")
    os.close(log_fd)
    t_boot = time.perf_counter()
    proc = subprocess.Popen(
        cmd, env=_clean_env(extra_env), stdout=open(log_path, "wb"), stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    use_prompts = prompts if prompts is not None else PROMPTS
    per_prompt: list[dict[str, Any]] = []
    try:
        if not _wait_health(port, api_key, timeout_s=180.0):
            return {"ok": False, "error": "health timeout", "config": cfg_name}
        boot_s = round(time.perf_counter() - t_boot, 2)
        vram_peak = _vram_mib()
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        for idx, ptxt in enumerate(use_prompts):
            body = json.dumps({
                "model": "anm",
                "messages": [{"role": "user", "content": ptxt}],
                "temperature": 0.0,
                "seed": 42,
                "max_tokens": max_tokens,
                "cache_prompt": False,
            }).encode("utf-8")
            req = urllib.request.Request(
                url, data=body,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                method="POST",
            )
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=360.0) as r:
                resp = json.loads(r.read().decode("utf-8", errors="replace"))
            wall_s = round(time.perf_counter() - t0, 3)
            tim = resp.get("timings", {})
            ans = resp.get("choices", [{}])[0].get("message", {}).get("content", "")
            vram_peak = max(vram_peak, _vram_mib())
            per_prompt.append({
                "idx": idx,
                "tps": round(float(tim.get("predicted_per_second") or 0.0), 2),
                "ptps": round(float(tim.get("prompt_per_second") or 0.0), 2),
                "ptok": int(tim.get("prompt_n") or 0),
                "pms": round(float(tim.get("prompt_ms") or 0.0), 1),
                "ntok": int(tim.get("predicted_n") or 0),
                "wall_s": wall_s,
                "answer_head": ans[:140],
            })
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
    hs_m = _HS_RE.search(log_txt)
    if hs_m:
        tel.update({
            "hotset_preloaded_hot": int(hs_m.group(1)),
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
        "ubatch": ubatch,
        "boot_s": boot_s,
        "vram_peak_mib": vram_peak,
        "p0_tps": per_prompt[0]["tps"] if per_prompt else 0.0,
        "avg_tps": round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else 0.0,
        "warm_tps": round(sum(tps_vals[1:]) / len(tps_vals[1:]), 2) if len(tps_vals) > 1 else 0.0,
        "peak_tps": round(max(tps_vals), 2) if tps_vals else 0.0,
        "per_prompt": per_prompt,
        "telemetry": tel,
    }


def run_kld(model_path: Path, base_path: Path, cache_mib: int, extra_env: dict[str, str]) -> dict[str, Any]:
    cmd = [
        str(PPL_BIN), "-m", str(model_path), "-f", str(CORPUS), "-c", "512", "-b", "1", "-ub", "1",
        "--chunks", "2", "-t", "6", "-ngl", "99", "--cpu-moe", "--moe-cache-mib", str(cache_mib),
        "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "--kl-divergence", "--kl-divergence-base", str(base_path),
    ]
    kld_env = {"LLAMA_MOE_CACHE_WARMUP": "1", **extra_env}
    t0 = time.perf_counter()
    res = subprocess.run(cmd, env=_clean_env(kld_env), capture_output=True, text=True, encoding="utf-8", errors="replace")
    txt = res.stdout + "\n" + res.stderr
    km = _KLD_RE.search(txt)
    tm = _TOP1_RE.search(txt)
    pm = _MPPL_RE.search(txt)
    return {
        "ok": res.returncode == 0 and km is not None,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "mean_kld": float(km.group(1)) if km else None,
        "kld_se": float(km.group(2)) if km else None,
        "same_top1_pct": float(tm.group(1)) if tm else None,
        "mean_ppl": float(pm.group(1)) if pm else None,
    }


def build_24k_needle_prompt() -> tuple[str, str]:
    needle = "ANM-OMEGA-9482-DELTA"
    para = (
        "Registro técnico de sistema distribuido: el protocolo de coherencia de caché mantiene "
        "invariantes de consistencia secuencial entre núcleos, colas lock-free y memoria paginada "
        "mediante barreras de adquisición y liberación en arquitecturas NUMA modernas. "
    )
    chunks = [f"[Sección {i:04d}] {para}" for i in range(420)]
    chunks[210] += f" CLAVE_CRITICA_SISTEMA: {needle}. "
    body = "\n".join(chunks)
    prompt = (
        body
        + "\n\nPregunta exacta: ¿Cuál es el código exacto de CLAVE_CRITICA_SISTEMA mencionado en el documento? "
          "Responde solo con el código exacto y una frase breve confirmando la sección."
    )
    return prompt, needle


def main() -> None:
    state: dict[str, Any] = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    state.setdefault("multi_arch", {})
    state.setdefault("kld_h6_bookend", {})
    state.setdefault("ctx_24k", {})

    v13_env = {
        "ANM_SPECGATE_CONF": "0.80",
        "ANM_SPECGATE_MIN_AVG_MASS": "0.85",
        "ANM_SPECGATE_MIN_LAYER_MASS": "0.35",
        "ANM_SPECGATE_MAX_STREAK": "16",
        "ANM_DUAL_GRAPH": "1",
        "ANM_SURGICAL_TAU": "0.75",
        "ANM_SURGICAL_TOP1": "1",
        "ANM_SURGICAL_ON_CONF": "1",
        "ANM_SURGICAL_BOOKEND_BOOST": "0.10",
        "ANM_CACHE_NO_EVICT_BATCH_GT": "8",
    }

    for m in MODELS:
        tier = m["tier"]
        mp = m["model"]
        if not mp.exists():
            continue
        state["multi_arch"].setdefault(tier, {})
        hs_file = OUT_DIR / f"{tier}.anm_hotset.bin"
        if not state["multi_arch"][tier].get("V13_Cold_SaveHS", {}).get("ok"):
            if hs_file.exists():
                hs_file.unlink()
            r = run_live(mp, f"{tier}_cold", {**v13_env, "ANM_HOTSET": "1", "ANM_HOTSET_PATH": str(hs_file)}, m["cache_mib"], m["no_think"])
            state["multi_arch"][tier]["V13_Cold_SaveHS"] = r
            _save_atomic(OUT_JSON, state)
            print(f"[{tier} Cold] p0={r.get('p0_tps')} avg={r.get('avg_tps')} warm={r.get('warm_tps')} pk={r.get('peak_tps')} vram={r.get('vram_peak_mib')} tel={r.get('telemetry')}", flush=True)

        if not state["multi_arch"][tier].get("V13_Warm_HotSet_N1", {}).get("ok"):
            r = run_live(mp, f"{tier}_hotset", {**v13_env, "ANM_HOTSET": "1", "ANM_HOTSET_PATH": str(hs_file)}, m["cache_mib"], m["no_think"])
            state["multi_arch"][tier]["V13_Warm_HotSet_N1"] = r
            _save_atomic(OUT_JSON, state)
            print(f"[{tier} HotSet N1] p0={r.get('p0_tps')} avg={r.get('avg_tps')} warm={r.get('warm_tps')} pk={r.get('peak_tps')} boot={r.get('boot_s')}s tel={r.get('telemetry')}", flush=True)

        # KLD check of H6 BookendBoost on Coder & GLM-4.7 (both surg_on_conf=1 turbo & surg_on_conf=0 strict)
        if m["kld_base"] is not None and m["kld_base"].exists():
            if not state["kld_h6_bookend"].get(tier, {}).get("ok"):
                rk = run_kld(mp, m["kld_base"], 4400, v13_env)
                state["kld_h6_bookend"][tier] = rk
                _save_atomic(OUT_JSON, state)
                print(f"[{tier} KLD H6] kld={rk['mean_kld']} top1={rk['same_top1_pct']}% ppl={rk['mean_ppl']}", flush=True)
            strict_key = f"{tier}_strict_onconf0"
            if not state["kld_h6_bookend"].get(strict_key, {}).get("ok"):
                rk_s = run_kld(mp, m["kld_base"], 4400, {**v13_env, "ANM_SURGICAL_ON_CONF": "0"})
                state["kld_h6_bookend"][strict_key] = rk_s
                _save_atomic(OUT_JSON, state)
                print(f"[{tier} KLD H6 strict] kld={rk_s['mean_kld']} top1={rk_s['same_top1_pct']}% ppl={rk_s['mean_ppl']}", flush=True)

    # ── 24K Filled Context Prefill + Post-24K Decode (ub=256 vs ub=1024/2048 + NoEvict>8 + HotSet) ──
    p24k, needle = build_24k_needle_prompt()
    q35 = MODELS[0]
    if q35["model"].exists():
        hs35 = OUT_DIR / "Qwen35_35B_IQ2M.anm_hotset.bin"
        cases_24k = [
            ("Qwen35_24K_Stock_ub256", 256, q35["ctx_24k_cache"], {}),
            ("Qwen35_24K_V13_ub1024_NoEvict_HotSet", 1024, 4100, {**v13_env, "ANM_HOTSET": "1", "ANM_HOTSET_PATH": str(hs35)}),
            ("Qwen35_24K_V13_ub2048_NoEvict_HotSet", 2048, 3600, {**v13_env, "ANM_HOTSET": "1", "ANM_HOTSET_PATH": str(hs35)}),
        ]
        for cname, ub, cmib, env in cases_24k:
            if state["ctx_24k"].get(cname, {}).get("ok"):
                continue
            r = run_live(
                q35["model"], cname, env, cache_mib=cmib, no_think=True,
                ctx_size=28672, ubatch=ub, prompts=[p24k, PROMPTS[0]], max_tokens=120,
            )
            if r.get("ok") and r.get("per_prompt"):
                r["needle_found"] = needle in r["per_prompt"][0].get("answer_head", "")
            state["ctx_24k"][cname] = r
            _save_atomic(OUT_JSON, state)
            print(f"[{cname}] p0={r.get('per_prompt', [{}])[0]} | post24k_p1_tps={r.get('per_prompt', [{}, {}])[1].get('tps') if len(r.get('per_prompt', [])) > 1 else None} | needle={r.get('needle_found')}", flush=True)

    print(f"\n[DONE] Saved to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
