"""Phase 23: Real-silicon benchmark on Qwen4-35B-A3B UD-Q4_K_M (32.77 GB MoE on 8 GB RTX 4060).

Compares Stock llama.cpp vs ANM-v13.1 (Exact AutoQ2K+N3, Balanced, Fast) vs DFlash2 combinations
under identical 8 GB VRAM / 16 GB RAM / NVMe hardware conditions, logging VRAM, boot time,
prefill/decode throughput, draft acceptance, and sanity-checked outputs.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = ROOT / "bin" / "llama-cpp"
SERVER_EXE = BIN_DIR / "llama-server.exe"
MODEL_PATH = (
    ROOT
    / "models/hf/unsloth__Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
)
DFLASH_PATH = (
    ROOT
    / "models/hf/unsloth__Qwen4-35B-A3B-GGUF/MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf"
)
OUT_JSON = ROOT / "results/phase23/qwen4_35b_q4_bench.json"

PROMPTS = [
    (
        "warmup_code",
        "Write a clean Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` with docstring and 3 assert tests. Output code only.",
        192,
    ),
    (
        "code_lru",
        "Implement an O(1) thread-safe LRU cache class in Python standard library only (`LRUCache(capacity)` with `get`, `put`, `stats`). Include concise tests.",
        256,
    ),
    (
        "reasoning_sys",
        "Explain clearly in 5 concise bullet points why PCIe 3.0 x8 bandwidth limits oversized MoE models on 8 GB GPUs and how expert caching + 2-bit shadows mitigate it.",
        224,
    ),
]


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def nvidia_vram_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            timeout=5,
            text=True,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def post_json(port: int, path: str, payload: dict, timeout: float = 900.0) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def kill_proc(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def run_config(name: str, extra_args: list[str], extra_env: dict[str, str], cache_mib: int = 4200) -> dict:
    port = free_port()
    env = os.environ.copy()
    for k in list(env.keys()):
        if k.startswith("ANM_") or k.startswith("LLAMA_MOE_CACHE"):
            del env[k]
    env.update(extra_env)

    cmd = [
        str(SERVER_EXE),
        "-m", str(MODEL_PATH),
        "-ngl", "99",
        "-c", "8192",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-b", "512",
        "-ub", "512",
        "-t", "6",
        "-cram", "0",
        "--cpu-moe",
        "--moe-cache-mib", str(cache_mib),
        "-np", "1",
        "--no-warmup",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--no-webui",
        "--jinja",
    ] + extra_args

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    log_path = OUT_JSON.parent / f"{name}.log"
    logf = open(log_path, "w", encoding="utf-8", errors="replace")

    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, cwd=str(BIN_DIR))
    entry: dict = {
        "name": name,
        "cache_mib": cache_mib,
        "extra_args": extra_args,
        "env": extra_env,
        "prompts": [],
        "error": None,
    }
    try:
        # Allow up to 15 min on first AutoQ2K shadow build of 32.77 GB model
        deadline = time.time() + 900
        while time.time() < deadline:
            if proc.poll() is not None:
                logf.flush()
                tail = Path(log_path).read_text(encoding="utf-8", errors="replace")[-1200:]
                raise RuntimeError(f"server exited rc={proc.returncode}: {tail}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        break
            except Exception:
                time.sleep(0.5)
        else:
            raise TimeoutError("server did not become healthy in 900s")

        entry["startup_s"] = round(time.perf_counter() - t0, 2)
        entry["vram_idle_mib"] = nvidia_vram_mib()
        print(f"\n[{name}] READY in {entry['startup_s']}s | VRAM={entry['vram_idle_mib']} MiB", flush=True)

        tps_all: list[float] = []
        for pname, text, n_pred in PROMPTS:
            payload = {
                "messages": [{"role": "user", "content": text}],
                "max_tokens": n_pred,
                "temperature": 0.0,
                "seed": 42,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            pt0 = time.perf_counter()
            r = post_json(port, "/v1/chat/completions", payload)
            wall = time.perf_counter() - pt0
            tm = r.get("timings", {})
            msg = r["choices"][0]["message"]
            content = (msg.get("content") or msg.get("reasoning_content") or "").strip()
            tg = round(float(tm.get("predicted_per_second", 0.0)), 2)
            pp = round(float(tm.get("prompt_per_second", 0.0)), 2)
            pn = tm.get("predicted_n", 0)
            dn = tm.get("draft_n")
            da = tm.get("draft_n_accepted")
            tps_all.append(tg)
            prow = {
                "prompt": pname,
                "prompt_n": tm.get("prompt_n"),
                "prompt_tps": pp,
                "predicted_n": pn,
                "decode_tps": tg,
                "draft_n": dn,
                "draft_n_accepted": da,
                "wall_s": round(wall, 2),
                "preview": content[:180],
            }
            entry["prompts"].append(prow)
            draft_s = f" draft={da}/{dn}" if dn else ""
            print(
                f"  [{name}] {pname:<14} pp={pp:>6.1f} tg={tg:>6.2f} tok/s (n={pn}, {wall:.1f}s){draft_s}",
                flush=True,
            )

        entry["vram_peak_mib"] = nvidia_vram_mib()
        entry["avg_decode_tps"] = round(sum(tps_all) / max(1, len(tps_all)), 2)
        entry["warm_decode_tps"] = round(sum(tps_all[1:]) / max(1, len(tps_all[1:])), 2)
        entry["peak_decode_tps"] = round(max(tps_all) if tps_all else 0.0, 2)

        # Grab ANM telemetry lines from server log
        logf.flush()
        log_txt = Path(log_path).read_text(encoding="utf-8", errors="replace")
        entry["anm_logs"] = [
            ln.strip()
            for ln in log_txt.splitlines()
            if "[ANM-" in ln or "draft" in ln.lower() and "accept" in ln.lower()
        ][-12:]
    except Exception as exc:
        entry["error"] = str(exc)
        print(f"  [{name}] ERROR: {exc}", flush=True)
    finally:
        kill_proc(proc)
        logf.close()
        time.sleep(1.5)
    return entry


def main() -> int:
    configs = [
        (
            "1_Stock_MoeCache",
            [],
            {"LLAMA_MOE_CACHE_IN_GRAPH": "0"},
            4200,
        ),
        (
            "2_ANM_Exact_AutoQ2K_N3",
            [],
            {
                "LLAMA_MOE_CACHE_IN_GRAPH": "0",
                "ANM_PROFILE": "exact",
                "ANM_HOTSET": "1",
                "ANM_CACHE_NO_EVICT_BATCH_GT": "8",
                "ANM_SHADOW_AUTO": "1",
                "ANM_SHADOW_VRAM_MIB": "1600",
                "ANM_SHADOW_PROMOTE": "6",
                "ANM_SHADOW_PROMOTE_W": "0.30",
            },
            4200,
        ),
        (
            "3_ANM_Balanced_v13",
            [],
            {
                "LLAMA_MOE_CACHE_IN_GRAPH": "0",
                "ANM_PROFILE": "balanced",
                "ANM_HOTSET": "1",
                "ANM_CACHE_NO_EVICT_BATCH_GT": "8",
                "ANM_DUAL_GRAPH": "1",
                "ANM_SURGICAL_TAU": "0.75",
                "ANM_SURGICAL_TOP1": "1",
                "ANM_SURGICAL_ON_CONF": "0",
                "ANM_SURGICAL_BOOKEND_BOOST": "0.10",
                "ANM_SPECGATE_CONF": "0.80",
                "ANM_SPECGATE_MIN_AVG_MASS": "0.85",
                "ANM_SPECGATE_MIN_LAYER_MASS": "0.35",
                "ANM_SPECGATE_MAX_TOP1_MISS": "2",
                "ANM_SPECGATE_MAX_STREAK": "16",
                "ANM_SHADOW_AUTO": "1",
                "ANM_SHADOW_VRAM_MIB": "1500",
                "ANM_SHADOW_PROMOTE": "6",
                "ANM_SHADOW_PROMOTE_W": "0.30",
            },
            4200,
        ),
        (
            "4_ANM_Fast_v13",
            [],
            {
                "LLAMA_MOE_CACHE_IN_GRAPH": "0",
                "ANM_PROFILE": "fast",
                "ANM_HOTSET": "1",
                "ANM_CACHE_NO_EVICT_BATCH_GT": "8",
                "ANM_DUAL_GRAPH": "1",
                "ANM_SURGICAL_TAU": "0.75",
                "ANM_SURGICAL_TOP1": "1",
                "ANM_SURGICAL_ON_CONF": "0",
                "ANM_SURGICAL_BOOKEND_BOOST": "0.10",
                "ANM_SPECGATE_CONF": "0.80",
                "ANM_SPECGATE_MIN_AVG_MASS": "0.85",
                "ANM_SPECGATE_MIN_LAYER_MASS": "0.35",
                "ANM_SPECGATE_MAX_TOP1_MISS": "2",
                "ANM_SPECGATE_MAX_STREAK": "16",
                "ANM_SHADOW_AUTO": "1",
                "ANM_SHADOW_VRAM_MIB": "1900",
                "ANM_SHADOW_PROMOTE": "6",
                "ANM_SHADOW_PROMOTE_W": "0.30",
            },
            4200,
        ),
    ]

    if DFLASH_PATH.exists():
        configs.extend(
            [
                (
                    "5_Stock_plus_DFlash2",
                    ["--spec-type", "draft-dflash", "-md", str(DFLASH_PATH), "-ngld", "99"],
                    {"LLAMA_MOE_CACHE_IN_GRAPH": "0", "ANM_SPEC_GATE": "1"},
                    3800,
                ),
                (
                    "6_ANM_Exact_AutoQ2K_plus_DFlash2",
                    ["--spec-type", "draft-dflash", "-md", str(DFLASH_PATH), "-ngld", "99"],
                    {
                        "LLAMA_MOE_CACHE_IN_GRAPH": "0",
                        "ANM_PROFILE": "exact",
                        "ANM_HOTSET": "1",
                        "ANM_CACHE_NO_EVICT_BATCH_GT": "8",
                        "ANM_SHADOW_AUTO": "1",
                        "ANM_SHADOW_VRAM_MIB": "1500",
                        "ANM_SHADOW_PROMOTE": "6",
                        "ANM_SHADOW_PROMOTE_W": "0.30",
                        "ANM_SPEC_GATE": "1",
                    },
                    3800,
                ),
            ]
        )

    results = {
        "model": MODEL_PATH.name,
        "model_gb": 32.77,
        "gpu": "RTX 4060 8 GB",
        "runs": [],
    }
    for name, args, env, cmib in configs:
        res = run_config(name, args, env, cmib)
        results["runs"].append(res)
        OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n================ PHASE 23 SUMMARY (Qwen4-35B-A3B UD-Q4_K_M 32.77 GB) ================")
    stock_warm = next((r.get("warm_decode_tps") for r in results["runs"] if r["name"].startswith("1_")), None) or 1.0
    for r in results["runs"]:
        if r.get("error"):
            print(f"  {r['name']:<34} ERROR: {r['error'][:90]}")
            continue
        sp = (r["warm_decode_tps"] / stock_warm) if stock_warm else 0.0
        print(
            f"  {r['name']:<34} warm={r['warm_decode_tps']:>6.2f} | peak={r['peak_decode_tps']:>6.2f} tok/s "
            f"({sp:.2f}x) | boot={r['startup_s']:>6.1f}s | vram={r['vram_peak_mib']} MiB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
