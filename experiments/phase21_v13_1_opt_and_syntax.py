"""Phase 21B — ANM-v13.1 Deep-Audit Optimization Bench (#1 Pinned Shadow + #3 Zero-Sync2 + #4) & Syntax-Fix Sweep (#5).

Measures:
  1. Pure zero-loss speed delta vs ANM-v13.0 on Qwen3-30B Q4_K_M (17.3 GB AutoQ2K+N3),
     Qwen3-Coder-30B IQ2_M, and GLM-4.7-Flash IQ2_M using identical 4-prompt suite & caches.
  2. Targeted HumanEval syntax-closing sweep (all 9 failing Coder problems + 6 control passes)
     testing ANM_SPECGATE_MAX_TOP1_MISS in {4, 2, 0} + ANM_SPECGATE_MIN_MARGIN=0.65.

Saves to `results/phase21/exp21_4_v13_1_opt_and_syntax_sweep.json`.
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

from experiments.phase18_mbpp_humaneval_100 import (
    ALL_ANM_ENV_KEYS,
    DEFAULT_DATASET,
    ensure_canonical_dataset,
    evaluate_solution,
    extract_solution_code,
    format_problem_prompt,
    _stream_completion,
    _wait_health,
)

ROOT = Path(__file__).resolve().parent.parent
BIN_DIR = ROOT / "_llama_src" / "build" / "bin"
SRV_BIN = BIN_DIR / "llama-server.exe"
OUT_JSON = ROOT / "results" / "phase21" / "exp21_4_v13_1_opt_and_syntax_sweep.json"

PROMPTS = [
    "Escribe una implementación limpia en Python de un árbol AVL con inserción y rotaciones, explicando cada paso en español.",
    "Explica en detalle cómo funciona la arquitectura de memoria virtual con tablas de páginas multinivel, TLB y page faults en Linux.",
    "Resuelve paso a paso: un sistema MoE tiene 48 capas, 128 expertos y caché VRAM de 4.4 GiB con 25% de misses; calcula la latencia en PCIe 3.0 x8.",
    "Diseña un planificador lock-free tipo ring buffer SPSC en C++17 con memory_order_acquire y memory_order_release, explicando por qué evita data races.",
]

_STAGE_RE = re.compile(r"\[ANM-v13\.1\].*pinned CUDA_Host shadow staging:\s*([0-9.]+)\s*MiB")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _clean_env(extra: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    for k in ALL_ANM_ENV_KEYS:
        env.pop(k, None)
    env["PATH"] = str(BIN_DIR) + os.pathsep + env.get("PATH", "")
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


def run_4prompt(model_path: Path, name: str, cache_mib: int, extra_env: dict[str, str], no_think: bool = False) -> dict[str, Any]:
    port = _free_port()
    api_key = secrets.token_hex(12)
    cmd = [
        str(SRV_BIN), "-m", str(model_path), "--host", "127.0.0.1", "--port", str(port),
        "--api-key", api_key, "-c", "4096", "-b", "512", "-ub", "256",
        "-t", "6", "-ngl", "99", "--cpu-moe", "--moe-cache-mib", str(cache_mib),
        "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-cram", "0", "--no-slots", "--no-ui",
    ]
    if no_think:
        cmd += ["--reasoning-budget", "0"]
    fd, lp = tempfile.mkstemp(prefix=f"anm_v131_{name}_", suffix=".log")
    os.close(fd)
    t_boot = time.perf_counter()
    proc = subprocess.Popen(cmd, env=_clean_env(extra_env), stdout=open(lp, "wb"), stderr=subprocess.STDOUT)
    per: list[dict[str, Any]] = []
    vram_pk = 0
    try:
        if not _wait_health(port, api_key, proc, timeout_s=180.0):
            return {"ok": False, "error": "health timeout"}
        boot_s = round(time.perf_counter() - t_boot, 2)
        vram_pk = _vram_mib()
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        for i, ptxt in enumerate(PROMPTS):
            body = json.dumps({
                "model": "anm", "messages": [{"role": "user", "content": ptxt}],
                "temperature": 0.0, "seed": 42, "max_tokens": 160, "cache_prompt": False,
            }).encode("utf-8")
            req = urllib.request.Request(
                url, data=body, headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            )
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=240.0) as r:
                resp = json.loads(r.read().decode("utf-8", errors="replace"))
            tim = resp.get("timings", {})
            vram_pk = max(vram_pk, _vram_mib())
            per.append({
                "idx": i,
                "tps": round(float(tim.get("predicted_per_second") or 0.0), 2),
                "ntok": int(tim.get("predicted_n") or 0),
                "wall_s": round(time.perf_counter() - t0, 3),
            })
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=12)
        except Exception:
            proc.kill()
            proc.wait(timeout=5)
    txt = Path(lp).read_text(encoding="utf-8", errors="replace")
    try:
        os.unlink(lp)
    except OSError:
        pass
    sm = _STAGE_RE.search(txt)
    tps = [p["tps"] for p in per if p["tps"] > 0]
    return {
        "ok": True,
        "boot_s": boot_s,
        "vram_peak_mib": vram_pk,
        "pinned_stage_mib": float(sm.group(1)) if sm else None,
        "p0_tps": per[0]["tps"] if per else 0.0,
        "avg_tps": round(sum(tps) / len(tps), 2) if tps else 0.0,
        "warm_tps": round(sum(tps[1:]) / len(tps[1:]), 2) if len(tps) > 1 else 0.0,
        "peak_tps": round(max(tps), 2) if tps else 0.0,
        "per_prompt": per,
    }


def run_targeted_he(model_path: Path, cache_mib: int, extra_env: dict[str, str], task_ids: list[str]) -> dict[str, Any]:
    problems, _ = ensure_canonical_dataset(DEFAULT_DATASET)
    sel = [p for p in problems if p["task_id"] in task_ids]
    port = _free_port()
    api_key = secrets.token_hex(12)
    cmd = [
        str(SRV_BIN), "-m", str(model_path), "--host", "127.0.0.1", "--port", str(port),
        "--api-key", api_key, "-c", "4096", "-b", "512", "-ub", "256",
        "-t", "6", "-ngl", "99", "--cpu-moe", "--moe-cache-mib", str(cache_mib),
        "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-np", "1", "-cram", "0", "--no-slots", "--no-ui",
    ]
    fd, lp = tempfile.mkstemp(prefix="anm_he_tune_", suffix=".log")
    os.close(fd)
    proc = subprocess.Popen(cmd, env=_clean_env(extra_env), stdout=open(lp, "wb"), stderr=subprocess.STDOUT)
    rows: list[dict[str, Any]] = []
    try:
        if not _wait_health(port, api_key, proc, timeout_s=180.0):
            return {"ok": False, "error": "health timeout"}
        for prob in sel:
            prompt = format_problem_prompt(prob, dataset_kind="humaneval")
            gen = _stream_completion(port, api_key, prompt, max_tokens=512, no_think=False)
            code = extract_solution_code(gen["raw_text"], prob, dataset_kind="humaneval")
            ok, et, det = evaluate_solution(code, prob, dataset_kind="humaneval", timeout_s=5.0)
            rows.append({
                "task_id": prob["task_id"],
                "passed": bool(ok),
                "error_type": et,
                "decode_tps": gen["decode_tps"],
                "pred": gen["predicted_tokens"],
                "detail": det[:100],
            })
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=12)
        except Exception:
            proc.kill()
            proc.wait(timeout=5)
    txt = Path(lp).read_text(encoding="utf-8", errors="replace")
    try:
        os.unlink(lp)
    except OSError:
        pass
    sg_lines = re.findall(r"\[ANM-SpecGate\].*", txt)
    passed = sum(1 for r in rows if r["passed"])
    tps = [r["decode_tps"] for r in rows if r["decode_tps"] > 0]
    return {
        "ok": True,
        "passed": passed,
        "total": len(rows),
        "avg_tps": round(sum(tps) / len(tps), 2) if tps else 0.0,
        "specgate_log": sg_lines[-1].strip() if sg_lines else "",
        "rows": rows,
    }


def main() -> None:
    out: dict[str, Any] = {"speed_v13_1": {}, "syntax_sweep_coder": {}}

    v13_base = {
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

    # 1. Pure zero-loss speed delta (#1 pinned shadow + #3 zero-sync2 + early-exit softmax + #4)
    q4_mp = ROOT / "models" / "phase12_3tier" / "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
    coder_mp = ROOT / "models" / "qwen3_coder" / "Qwen3-Coder-30B-A3B-Instruct-UD-IQ2_M.gguf"
    glm_mp = ROOT / "models" / "glm" / "GLM-4.7-Flash-UD-IQ2_M.gguf"

    hs_q4 = ROOT / "results" / "phase21" / "_tmp_v131_q4.anm_hotset.bin"
    hs_coder = ROOT / "results" / "phase21" / "_tmp_v131_coder.anm_hotset.bin"
    hs_glm = ROOT / "results" / "phase21" / "_tmp_v131_glm.anm_hotset.bin"
    for p in (hs_q4, hs_coder, hs_glm):
        p.unlink(missing_ok=True)

    # Q4_K_M AutoQ2K+N3 VRAM2200 (Exact parity with exp21_1: 19.68 avg / 23.51 warm / 29.87 pk)
    q4_env = {
        **v13_base,
        "ANM_SHADOW_AUTO": "1",
        "ANM_SHADOW_VRAM_MIB": "2200",
        "ANM_SHADOW_PROMOTE": "6",
        "ANM_SHADOW_PROMOTE_W": "0.30",
        "ANM_HOTSET": "1",
        "ANM_HOTSET_PATH": str(hs_q4),
    }
    r_q4_c = run_4prompt(q4_mp, "q4_cold", 4800, q4_env)
    r_q4_h = run_4prompt(q4_mp, "q4_hotset", 4800, q4_env)
    out["speed_v13_1"]["Q4KM_AutoQ2K_VRAM2200_Cold"] = r_q4_c
    out["speed_v13_1"]["Q4KM_AutoQ2K_VRAM2200_HotSet"] = r_q4_h
    print(f"[v13.1 Q4KM Cold] avg={r_q4_c['avg_tps']} warm={r_q4_c['warm_tps']} pk={r_q4_c['peak_tps']} stage={r_q4_c['pinned_stage_mib']} MiB", flush=True)
    print(f"[v13.1 Q4KM HotSet] p0={r_q4_h['p0_tps']} avg={r_q4_h['avg_tps']} warm={r_q4_h['warm_tps']} pk={r_q4_h['peak_tps']} (v13.0 was 19.68/23.51/29.87)", flush=True)

    # Coder IQ2_M (Exact parity with exp21_2: 56.02 avg / 56.01 warm / 58.50 pk)
    c_env = {**v13_base, "ANM_HOTSET": "1", "ANM_HOTSET_PATH": str(hs_coder)}
    _ = run_4prompt(coder_mp, "coder_cold", 4800, c_env)
    r_c_h = run_4prompt(coder_mp, "coder_hotset", 4800, c_env)
    out["speed_v13_1"]["Coder_IQ2M_HotSet"] = r_c_h
    print(f"[v13.1 Coder HotSet] p0={r_c_h['p0_tps']} avg={r_c_h['avg_tps']} warm={r_c_h['warm_tps']} pk={r_c_h['peak_tps']} (v13.0 was 56.02/56.01/58.50)", flush=True)

    # GLM-4.7-Flash IQ2_M (Exact parity with exp21_2: 33.84 avg / 34.25 warm / 36.10 pk)
    g_env = {**v13_base, "ANM_HOTSET": "1", "ANM_HOTSET_PATH": str(hs_glm)}
    _ = run_4prompt(glm_mp, "glm_cold", 4600, g_env, no_think=True)
    r_g_h = run_4prompt(glm_mp, "glm_hotset", 4600, g_env, no_think=True)
    out["speed_v13_1"]["GLM47_IQ2M_HotSet"] = r_g_h
    print(f"[v13.1 GLM47 HotSet] p0={r_g_h['p0_tps']} avg={r_g_h['avg_tps']} warm={r_g_h['warm_tps']} pk={r_g_h['peak_tps']} (v13.0 was 33.84/34.25/36.10)", flush=True)

    # 2. Targeted syntax-closing sweep on all 9 failing Coder HumanEval problems + 6 passing controls
    target_ids = [
        "HumanEval/0", "HumanEval/1", "HumanEval/10", "HumanEval/15", "HumanEval/20",
        "HumanEval/30", "HumanEval/32", "HumanEval/36", "HumanEval/44", "HumanEval/60",
        "HumanEval/67", "HumanEval/76", "HumanEval/81", "HumanEval/83", "HumanEval/91",
    ]
    he_base = {
        "ANM_SPECGATE_CONF": "0.80",
        "ANM_SPECGATE_MIN_AVG_MASS": "0.85",
        "ANM_SPECGATE_MIN_LAYER_MASS": "0.35",
        "ANM_SPECGATE_MAX_STREAK": "16",
        "ANM_DUAL_GRAPH": "1",
        "ANM_SURGICAL_TAU": "0.80",
        "ANM_SURGICAL_TOP1": "1",
        "ANM_SURGICAL_ON_CONF": "0",
        "ANM_SURGICAL_BOOKEND_BOOST": "0.10",
        "ANM_CACHE_NO_EVICT_BATCH_GT": "8",
        "ANM_HOTSET": "1",
        "ANM_HOTSET_PATH": str(hs_coder),
    }
    sweeps = [
        ("Top1Miss_4", {**he_base, "ANM_SPECGATE_MAX_TOP1_MISS": "4"}),
        ("Top1Miss_2", {**he_base, "ANM_SPECGATE_MAX_TOP1_MISS": "2"}),
        ("Top1Miss_0_Conf85", {**he_base, "ANM_SPECGATE_MAX_TOP1_MISS": "0", "ANM_SPECGATE_CONF": "0.85"}),
        ("Top1Miss_2_MinLayer50", {**he_base, "ANM_SPECGATE_MAX_TOP1_MISS": "2", "ANM_SPECGATE_MIN_LAYER_MASS": "0.50", "ANM_SPECGATE_CONF": "0.85"}),
    ]
    for sname, senv in sweeps:
        rs = run_targeted_he(coder_mp, 4400, senv, target_ids)
        out["syntax_sweep_coder"][sname] = rs
        fixed = [r["task_id"] for r in rs.get("rows", []) if r["passed"] and r["task_id"] in ("HumanEval/15", "HumanEval/32", "HumanEval/36", "HumanEval/44", "HumanEval/60", "HumanEval/67", "HumanEval/76", "HumanEval/81", "HumanEval/83")]
        print(f"[HE Sweep {sname:22s}] passed={rs['passed']}/{rs['total']} | avg_tps={rs['avg_tps']} | fixed_prev_fails={fixed}", flush=True)

    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
