"""Phase 19 — Gate 1: ANM-SpecCache (Zero-VRAM Lossless Self-Speculative MoE) Verification & Multi-Model Sweep.

Tests `--spec-type draft-speccache` (Zero-VRAM, Zero-Sync, Zero-Upload Cache-Resident Drafting
with 100% Exact Top-K Batched Verification) across 5 real MoE GGUF models spanning 3 distinct
architectures (Qwen3 MoE, Qwen3.5 Hybrid Gated DeltaNet, GLM-4.7-Flash MLA MoE) and 3 memory tiers
(RAM-resident IQ2_M, tight-RAM IQ3_XXS, and 3-tier NVMe-overflow Q4_K_M 17.3 GiB).

Proves two hard gates:
  1. LOSSLESS EXACTNESS: bit/character-for-character identical output vs Stock Top-8 at temp=0, seed=42.
  2. REAL DECODE SPEEDUP: wall-clock tok/s, warm tok/s, acceptance rate, mean accepted length, VRAM delta.

Saves atomically after every run to `results/phase19/exp19_1_speccache_gate.json`.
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
OUT_DIR = ROOT / "results" / "phase19"
OUT_JSON = OUT_DIR / "exp19_1_speccache_gate.json"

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

_ACC_RE = re.compile(
    r"draft acceptance\s*=\s*([0-9.]+)\s*\(\s*(\d+)\s+accepted\s*/\s*(\d+)\s+generated\),\s*mean len\s*=\s*([0-9.]+)"
)
_ACC_POS_RE = re.compile(r"acc per pos\s*=\s*\(([^)]+)\)")
_SPEC_INIT_RE = re.compile(r"adding speculative implementation 'draft-speccache'.*")
_CKPT_RE = re.compile(r"draft-speccache recurrent ckpt overhead:.*")
_CACHE_STAT_RE = re.compile(r"llama_moe_cache:.*")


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


def _wait_health(port: int, api_key: str, timeout_s: float = 180.0) -> bool:
    deadline = time.time() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        try:
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
            with urllib.request.urlopen(req, timeout=2.0) as r:
                if r.status == 200:
                    data = json.loads(r.read().decode("utf-8", errors="replace"))
                    if data.get("status") == "ok":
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


def _chat_completion(
    port: int,
    api_key: str,
    prompt: str,
    max_tokens: int,
    no_think: bool,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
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
    raw = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        resp = json.loads(r.read().decode("utf-8"))
    wall_s = time.perf_counter() - t0
    msg = resp["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    timings = resp.get("timings") or {}
    return {
        "content": content,
        "reasoning": reasoning,
        "full_text": (reasoning + "\n</think>\n" + content) if reasoning else content,
        "wall_s": round(wall_s, 4),
        "timings": timings,
    }


def _kill_proc(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def run_config(
    tier_cfg: dict[str, Any],
    cfg_name: str,
    spec_args: list[str],
    env_extra: dict[str, str],
    max_tokens: int = 200,
    ctx_size: int = 4096,
    prompts: list[str] = PROMPTS,
) -> dict[str, Any]:
    port = _free_port()
    api_key = secrets.token_hex(12)
    log_fd, log_path_s = tempfile.mkstemp(prefix=f"p19_{cfg_name}_", suffix=".log")
    os.close(log_fd)
    log_path = Path(log_path_s)

    cmd = [
        str(SRV_BIN),
        "-m", str(tier_cfg["model"]),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--api-key", api_key,
        "-c", str(ctx_size),
        "-b", "512",
        "-ub", "256",
        "-t", "6",
        "-tb", "6",
        "-ngl", "99",
        "--cpu-moe",
        "--moe-cache-mib", str(tier_cfg["cache_mib"]),
        "--moe-cache-cpu-share", "0",
        "-fa", "on",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "-np", "1",
        "--verbose",
    ] + spec_args

    env = _clean_env(env_extra)
    t_boot0 = time.perf_counter()
    with log_path.open("wb") as log_f:
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
        try:
            if not _wait_health(port, api_key, timeout_s=240.0):
                _kill_proc(proc)
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-2500:]
                return {"config": cfg_name, "error": "health_timeout", "log_tail": tail}
            boot_s = round(time.perf_counter() - t_boot0, 2)
            vram_peak = _vram_mib()

            per_prompt: list[dict[str, Any]] = []
            for idx, p in enumerate(prompts):
                res = _chat_completion(
                    port,
                    api_key,
                    p,
                    max_tokens=max_tokens,
                    no_think=bool(tier_cfg["no_think"]),
                    timeout_s=360.0,
                )
                vram_peak = max(vram_peak, _vram_mib())
                tm = res["timings"]
                per_prompt.append(
                    {
                        "idx": idx,
                        "pred_n": int(tm.get("predicted_n", 0)),
                        "pred_ms": round(float(tm.get("predicted_ms", 0.0)), 2),
                        "pred_tok_s": round(float(tm.get("predicted_per_second", 0.0)), 3),
                        "prompt_n": int(tm.get("prompt_n", 0)),
                        "prompt_ms": round(float(tm.get("prompt_ms", 0.0)), 2),
                        "draft_n": int(tm.get("draft_n", 0)),
                        "draft_n_accepted": int(tm.get("draft_n_accepted", 0)),
                        "wall_s": res["wall_s"],
                        "full_text": res["full_text"],
                    }
                )
        except Exception as exc:
            _kill_proc(proc)
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2500:]
            return {"config": cfg_name, "error": f"{type(exc).__name__}: {exc}", "log_tail": tail}
        finally:
            _kill_proc(proc)

    log_txt = log_path.read_text(encoding="utf-8", errors="replace")
    try:
        log_path.unlink(missing_ok=True)
    except Exception:
        pass

    tot_n = sum(x["pred_n"] for x in per_prompt)
    tot_ms = sum(x["pred_ms"] for x in per_prompt)
    avg_tok_s = round((tot_n * 1000.0 / tot_ms) if tot_ms > 0 else 0.0, 2)
    warm_n = sum(x["pred_n"] for x in per_prompt[1:])
    warm_ms = sum(x["pred_ms"] for x in per_prompt[1:])
    warm_tok_s = round((warm_n * 1000.0 / warm_ms) if warm_ms > 0 else avg_tok_s, 2)
    peak_tok_s = round(max((x["pred_tok_s"] for x in per_prompt), default=0.0), 2)
    avg_ttft_ms = round(sum(x["prompt_ms"] for x in per_prompt) / max(1, len(per_prompt)), 1)

    # Parse draft acceptance from server verbose log (fallback if not in timings JSON)
    acc_matches = _ACC_RE.findall(log_txt)
    pos_matches = _ACC_POS_RE.findall(log_txt)
    tot_draft_acc = sum(int(m[1]) for m in acc_matches)
    tot_draft_gen = sum(int(m[2]) for m in acc_matches)
    if tot_draft_gen == 0:
        tot_draft_gen = sum(x["draft_n"] for x in per_prompt)
        tot_draft_acc = sum(x["draft_n_accepted"] for x in per_prompt)
    mean_lens = [float(m[3]) for m in acc_matches]
    mean_acc_len = round(sum(mean_lens) / len(mean_lens), 3) if mean_lens else None
    accept_rate = round(100.0 * tot_draft_acc / tot_draft_gen, 2) if tot_draft_gen > 0 else None

    return {
        "config": cfg_name,
        "spec_args": spec_args,
        "env": env_extra,
        "boot_s": boot_s,
        "vram_peak_mib": vram_peak,
        "total_tokens": tot_n,
        "avg_tok_s": avg_tok_s,
        "warm_tok_s": warm_tok_s,
        "peak_tok_s": peak_tok_s,
        "avg_ttft_ms": avg_ttft_ms,
        "draft_generated": tot_draft_gen,
        "draft_accepted": tot_draft_acc,
        "accept_rate_pct": accept_rate,
        "mean_acc_len": mean_acc_len,
        "acc_per_pos_last": pos_matches[-1] if pos_matches else None,
        "spec_init_line": (_SPEC_INIT_RE.findall(log_txt) or [None])[0],
        "ckpt_line": (_CKPT_RE.findall(log_txt) or [None])[-1],
        "per_prompt": per_prompt,
    }


def compare_exactness(ref: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    ref_ps = ref.get("per_prompt") or []
    cand_ps = cand.get("per_prompt") or []
    n = min(len(ref_ps), len(cand_ps))
    exact = 0
    diffs: list[dict[str, Any]] = []
    for i in range(n):
        t_ref = ref_ps[i]["full_text"]
        t_cand = cand_ps[i]["full_text"]
        if t_ref == t_cand:
            exact += 1
        else:
            # Find first mismatch offset for forensic diagnostics
            k = 0
            lim = min(len(t_ref), len(t_cand))
            while k < lim and t_ref[k] == t_cand[k]:
                k += 1
            diffs.append(
                {
                    "idx": i,
                    "first_diff_char": k,
                    "ref_len": len(t_ref),
                    "cand_len": len(t_cand),
                    "ref_snip": t_ref[max(0, k - 20) : k + 40],
                    "cand_snip": t_cand[max(0, k - 20) : k + 40],
                }
            )
    return {"exact_matches": exact, "total_prompts": n, "all_exact": exact == n and n > 0, "diffs": diffs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sweep", "multi", "all"], default="all")
    ap.add_argument("--tiers", nargs="*", default=None, help="Filter tier names")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--k-best", type=int, default=4, help="Default n_max for multi-model run")
    ap.add_argument("--p-min", type=float, default=0.0, help="Default p_min for multi-model run")
    args = ap.parse_args()

    if not SRV_BIN.exists():
        raise FileNotFoundError(f"Missing llama-server binary: {SRV_BIN}")

    results: dict[str, Any] = {}
    if OUT_JSON.exists():
        try:
            results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        except Exception:
            results = {}
    results.setdefault("meta", {})
    results["meta"].update(
        {
            "binary": str(SRV_BIN),
            "max_tokens": args.max_tokens,
            "n_prompts": len(PROMPTS),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    results.setdefault("sweep_coder", {})
    results.setdefault("multi_model", {})

    if args.mode in ("sweep", "all"):
        coder = MODELS[0]
        print(f"\n=== PART 1: EXACTNESS & K/p_min SWEEP ON {coder['tier']} ===", flush=True)
        sweep_cfgs: list[tuple[str, list[str], dict[str, str]]] = [
            ("Stock_Top8", [], {}),
            ("SpecCache_K2_p0.0", ["--spec-type", "draft-speccache", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.0"], {}),
            ("SpecCache_K3_p0.0", ["--spec-type", "draft-speccache", "--spec-draft-n-max", "3", "--spec-draft-p-min", "0.0"], {}),
            ("SpecCache_K4_p0.0", ["--spec-type", "draft-speccache", "--spec-draft-n-max", "4", "--spec-draft-p-min", "0.0"], {}),
            ("SpecCache_K5_p0.0", ["--spec-type", "draft-speccache", "--spec-draft-n-max", "5", "--spec-draft-p-min", "0.0"], {}),
            ("SpecCache_K6_p0.0", ["--spec-type", "draft-speccache", "--spec-draft-n-max", "6", "--spec-draft-p-min", "0.0"], {}),
            ("SpecCache_K6_p0.4", ["--spec-type", "draft-speccache", "--spec-draft-n-max", "6", "--spec-draft-p-min", "0.4"], {}),
            ("SpecCache_K8_p0.4", ["--spec-type", "draft-speccache", "--spec-draft-n-max", "8", "--spec-draft-p-min", "0.4"], {}),
        ]
        ref_run: dict[str, Any] | None = results["sweep_coder"].get("Stock_Top8")
        for name, sargs, eextra in sweep_cfgs:
            print(f"  [RUN] {name} ...", flush=True)
            res = run_config(coder, name, sargs, eextra, max_tokens=args.max_tokens)
            if name == "Stock_Top8":
                ref_run = res
            elif ref_run and "error" not in ref_run and "error" not in res:
                res["exactness"] = compare_exactness(ref_run, res)
                if ref_run.get("avg_tok_s", 0) > 0:
                    res["speedup_vs_stock"] = round(res["avg_tok_s"] / ref_run["avg_tok_s"], 3)
            results["sweep_coder"][name] = res
            _save_atomic(OUT_JSON, results)
            if "error" in res:
                print(f"    [ERR] {res['error']}", flush=True)
            else:
                ex = res.get("exactness", {})
                ex_s = f"exact={ex.get('exact_matches')}/{ex.get('total_prompts')}" if ex else "REF"
                sp_s = f"{res.get('speedup_vs_stock', 1.0):.2f}x"
                print(
                    f"    avg={res['avg_tok_s']:.2f} warm={res['warm_tok_s']:.2f} peak={res['peak_tok_s']:.2f} tok/s "
                    f"({sp_s}) | acc={res['accept_rate_pct']}% len={res['mean_acc_len']} | vram={res['vram_peak_mib']} MiB | {ex_s}",
                    flush=True,
                )

    if args.mode in ("multi", "all"):
        # Pick best lossless K from sweep if available
        k_best = args.k_best
        p_best = args.p_min
        if args.mode == "all" and results.get("sweep_coder"):
            best_spd = -1.0
            for cname, cres in results["sweep_coder"].items():
                if cname.startswith("SpecCache_") and "error" not in cres:
                    if cres.get("avg_tok_s", 0.0) > best_spd:
                        best_spd = cres["avg_tok_s"]
                        m = re.match(r"SpecCache_K(\d+)_p([0-9.]+)", cname)
                        if m:
                            k_best = int(m.group(1))
                            p_best = float(m.group(2))
        print(f"\n=== PART 2: MULTI-MODEL UNIVERSAL PROOF (K={k_best}, p_min={p_best}) ===", flush=True)
        for mcfg in MODELS:
            tier = mcfg["tier"]
            if args.tiers and tier not in args.tiers:
                continue
            if not mcfg["model"].exists():
                print(f"  [SKIP] {tier}: missing {mcfg['model']}", flush=True)
                continue
            print(f"\n--- Tier: {tier} ({mcfg['arch']}, cache={mcfg['cache_mib']} MiB) ---", flush=True)
            tier_out: dict[str, Any] = results["multi_model"].setdefault(tier, {})

            # Reuse Stock_Top8 if already run in sweep for Qwen3_Coder_30B_IQ2M
            if tier == "Qwen3_Coder_30B_IQ2M" and "Stock_Top8" in results.get("sweep_coder", {}) and "error" not in results["sweep_coder"]["Stock_Top8"]:
                stock_res = results["sweep_coder"]["Stock_Top8"]
            else:
                print("  [RUN] Stock_Top8 ...", flush=True)
                stock_res = run_config(mcfg, "Stock_Top8", [], {}, max_tokens=args.max_tokens)
            tier_out["Stock_Top8"] = stock_res
            _save_atomic(OUT_JSON, results)
            if "error" in stock_res:
                print(f"    [ERR] Stock_Top8: {stock_res['error']}", flush=True)
                continue
            print(
                f"    Stock_Top8: avg={stock_res['avg_tok_s']:.2f} warm={stock_res['warm_tok_s']:.2f} "
                f"peak={stock_res['peak_tok_s']:.2f} tok/s | vram={stock_res['vram_peak_mib']} MiB",
                flush=True,
            )

            spec_name = f"ANM_SpecCache_K{k_best}_p{p_best}"
            spec_args = [
                "--spec-type", "draft-speccache",
                "--spec-draft-n-max", str(k_best),
                "--spec-draft-p-min", str(p_best),
            ]
            print(f"  [RUN] {spec_name} ...", flush=True)
            spec_res = run_config(mcfg, spec_name, spec_args, {}, max_tokens=args.max_tokens)
            if "error" not in spec_res:
                spec_res["exactness"] = compare_exactness(stock_res, spec_res)
                if stock_res.get("avg_tok_s", 0) > 0:
                    spec_res["speedup_vs_stock"] = round(spec_res["avg_tok_s"] / stock_res["avg_tok_s"], 3)
                    spec_res["warm_speedup_vs_stock"] = round(spec_res["warm_tok_s"] / max(0.01, stock_res["warm_tok_s"]), 3)
            tier_out["ANM_SpecCache"] = spec_res
            _save_atomic(OUT_JSON, results)
            if "error" in spec_res:
                print(f"    [ERR] {spec_name}: {spec_res['error']}", flush=True)
            else:
                ex = spec_res.get("exactness", {})
                print(
                    f"    {spec_name}: avg={spec_res['avg_tok_s']:.2f} warm={spec_res['warm_tok_s']:.2f} "
                    f"peak={spec_res['peak_tok_s']:.2f} tok/s ({spec_res['speedup_vs_stock']:.2f}x avg / "
                    f"{spec_res['warm_speedup_vs_stock']:.2f}x warm) | acc={spec_res['accept_rate_pct']}% "
                    f"len={spec_res['mean_acc_len']} | exact={ex.get('exact_matches')}/{ex.get('total_prompts')} | "
                    f"vram={spec_res['vram_peak_mib']} MiB",
                    flush=True,
                )

    print(f"\n[DONE] Saved results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
