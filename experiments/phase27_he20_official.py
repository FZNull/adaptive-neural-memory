"""Phase 27 Official HumanEval-20 + Live SHA-256 Verification on RTX 4060 8 GB.

Compares 5 measured configurations on AtomicChat/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS (21.55 GB):
  0. Stock Exact (no drafter, exact Top-K, ANM_ASYNC_CPU=1)
  1. ANM-v14 Exact-ZeroDrop (DFlash2-229 + Zero-Drop Unsplit Hybrid Graph, bias=0.0, 0% routing change)
  2. ANM-v14 Balanced-ZeroDrop (DFlash2-229 + Zero-Drop Hybrid + Cache-Biased Routing b=0.30 p=4/3)
  3. ANM-v14 Fast-u24 (DFlash2-229 + Pure-GPU Unsplit u24 + Cache-Biased b=0.30 p=4/3 n4 + HotSet)
  4. ANM-v14 Max-u32 (DFlash2-229 + Pure-GPU Unsplit u32 + Cache-Biased b=0.35 p=4/3 n5 + HotSet)
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import phase18_mbpp_humaneval_100 as he18  # noqa: E402

BIN = ROOT / "bin" / "llama-cpp"
SRV = BIN / "llama-server.exe"
MODEL = ROOT / r"models\hf\AtomicChat__Qwen4-35B-A3B-Uncensored-GGUF\Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00001-of-00002.gguf"
DF229 = ROOT / r"models\hf\AtomicChat__Qwen4-35B-A3B-Uncensored-GGUF\draft\dflash-Qwen4-35B-A3B-Q4_K_M.gguf"
OUT = ROOT / "results" / "phase27" / "he20_official.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

rows, _ = he18.ensure_canonical_dataset(ROOT / "results" / "phase18" / "humaneval_100.jsonl")
HE20 = rows[:20]

SHA_PROMPT = (
    "Haz un script conciso en Python para registrar y validar usuarios con salt y SHA-256 "
    "(solo stdlib, en memoria con dict) e incluye 3 asserts al final. Solo código Python, sin explicaciones."
)


def vram_mib() -> int:
    return int(subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
    ).strip().splitlines()[0])


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def exec_py(text: str, needle: str) -> tuple[bool, str]:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    code = "\n\n".join(blocks) if blocks else text
    if needle.lower() not in code.lower() or "assert" not in code.lower():
        return False, f"missing needle/assert (len={len(text)})"
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test_script.py"
        p.write_text(code, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, str(p)], cwd=td, capture_output=True, text=True, timeout=10)
            return (r.returncode == 0), ("ok" if r.returncode == 0 else (r.stderr or r.stdout)[-120:].strip())
        except Exception as e:
            return False, str(e)


def run_cfg(name: str, draft: Path | None, cache_mib: int, cpu_share: float, extra_env: dict[str, str], nmax: int = 4) -> dict:
    port = free_port()
    env = os.environ.copy()
    for k in list(env):
        if k.startswith("ANM_") or k.startswith("LLAMA_MOE_CACHE"):
            del env[k]
    env["ANM_SPEC_GATE"] = "0"
    env["ANM_CACHE_NO_EVICT_BATCH_GT"] = "16"
    env["ANM_ASYNC_CPU"] = "1"
    env["ANM_MAX_FILLS"] = "2"
    env["ANM_PROMOTE_CRF"] = "1.2"
    env["ANM_HOTSET"] = "1"
    env["ANM_HOTSET_FRAC"] = "0.95"
    env["ANM_UNSPLIT_MIN_FILL"] = "0.90"
    env["ANM_DFLASH_VOCAB_LIMIT"] = "65536"
    env.update(extra_env)
    env["PATH"] = str(BIN) + os.pathsep + env.get("PATH", "")

    cmd = [
        str(SRV), "-m", str(MODEL),
        "-ngl", "99", "--cpu-moe",
        "--moe-cache-mib", str(cache_mib),
        "--moe-cache-cpu-share", f"{cpu_share:.2f}",
        "-c", "4096", "-fa", "on", "-ctk", "q8_0", "-ctv", "q4_0",
        "-b", "64", "-ub", "64", "-t", "6", "-cram", "0",
        "-np", "1", "--no-warmup",
        "--host", "127.0.0.1", "--port", str(port),
        "--jinja", "--no-webui", "--reasoning-budget", "0",
        "-ot", r"token_embd\.weight=CPU",
    ]
    if draft is not None:
        cmd += [
            "--spec-type", "draft-dflash", "-md", str(draft), "-ngld", "99",
            "--spec-draft-n-max", str(nmax), "--spec-draft-p-min", "0.0",
        ]

    logp = OUT.parent / f"he20_{name}.log"
    lf = open(logp, "w", encoding="utf-8", errors="replace")
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(BIN))
    res: dict = {"name": name, "draft": draft.name if draft else None, "cache_mib": cache_mib, "nmax": nmax, "env": extra_env}
    try:
        deadline = time.time() + 120.0
        while time.time() < deadline:
            if p.poll() is not None:
                raise RuntimeError(f"rc={p.returncode}: " + logp.read_text(errors="replace")[-400:])
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.5) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        break
            except Exception:
                time.sleep(0.25)
        res["boot_s"] = round(time.perf_counter() - t0, 2)
        vpeak = vram_mib()

        # Live SHA-256 execution check
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({
                "messages": [{"role": "user", "content": SHA_PROMPT}],
                "max_tokens": 768, "temperature": 0.0, "repeat_penalty": 1.0, "seed": 42,
                "chat_template_kwargs": {"enable_thinking": False},
            }).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=180) as r:
            resp = json.loads(r.read())
        tm = resp.get("timings", {})
        txt = resp["choices"][0]["message"].get("content") or ""
        sha_ok, sha_msg = exec_py(txt, "sha256")
        vpeak = max(vpeak, vram_mib())
        res["sha256"] = {
            "dec_tps": round(float(tm.get("predicted_per_second") or 0.0), 2),
            "n": int(tm.get("predicted_n") or 0),
            "exec_ok": sha_ok,
            "exec_msg": sha_msg,
        }

        # Full HumanEval-20
        passed, tot_n, tot_ms = 0, 0, 0.0
        tot_acc, tot_gen = 0, 0
        peak_task_tps = 0.0
        per_task = []
        ht0 = time.perf_counter()
        for prob in HE20:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "messages": [
                        {"role": "system", "content": he18.SYSTEM_PROMPT},
                        {"role": "user", "content": he18.format_problem_prompt(prob)},
                    ],
                    "max_tokens": 512, "temperature": 0.0, "repeat_penalty": 1.0, "seed": 42,
                    "chat_template_kwargs": {"enable_thinking": False},
                }).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                resp = json.loads(r.read())
            tm = resp.get("timings", {})
            tps = float(tm.get("predicted_per_second") or 0.0)
            if tps > peak_task_tps:
                peak_task_tps = tps
            raw = resp["choices"][0]["message"].get("content") or ""
            code = he18.extract_solution_code(raw, prob)
            ok, status_s, _ = he18.evaluate_solution(code, prob)
            passed += int(ok)
            n_t = int(tm.get("predicted_n") or 0)
            ms_t = float(tm.get("predicted_ms") or 0.0)
            tot_n += n_t
            tot_ms += ms_t
            tot_acc += int(tm.get("draft_n_accepted") or 0)
            tot_gen += int(tm.get("draft_n") or 0)
            per_task.append({"task_id": prob["task_id"], "passed": ok, "status": status_s, "tps": round(tps, 2), "n": n_t})
        vpeak = max(vpeak, vram_mib())
        log_txt = logp.read_text(encoding="utf-8", errors="replace")
        tg3s = [float(m) for m in re.findall(r"tg_3s\s*=\s*([0-9.]+)", log_txt)]
        steps = max(1, tot_n - tot_acc)
        res["he20"] = {
            "passed": passed, "total": len(HE20),
            "weighted_tps": round(tot_n * 1000.0 / max(1.0, tot_ms), 2),
            "peak_task_tps": round(peak_task_tps, 2),
            "peak_3s_tps": round(max(tg3s), 2) if tg3s else round(peak_task_tps, 2),
            "mean_len": round(tot_n / steps, 2),
            "ms_step": round(tot_ms / steps, 1),
            "wall_s": round(time.perf_counter() - ht0, 2),
            "tokens": tot_n,
            "tasks": per_task,
        }
        res["vram_peak_mib"] = vpeak
        h = res["he20"]
        s = res["sha256"]
        print(
            f"[{name:24s}] VRAM={vpeak:4d} | SHA={s['dec_tps']:5.1f}({'P' if s['exec_ok'] else 'F'}) | "
            f"HE20={h['passed']:2d}/20 wdec={h['weighted_tps']:6.2f} tok/s | "
            f"peak_task={h['peak_task_tps']:6.2f} peak3s={h['peak_3s_tps']:6.2f} | "
            f"mlen={h['mean_len']:.2f} @{h['ms_step']:4.1f}ms | wall={h['wall_s']:5.1f}s",
            flush=True,
        )
    except Exception as e:
        res["error"] = str(e)
        print(f"[{name:24s}] ERROR: {e}", flush=True)
    finally:
        p.terminate()
        try:
            p.wait(timeout=5)
        except Exception:
            p.kill()
        lf.close()
        time.sleep(0.5)
    return res


def main() -> int:
    results = [
        run_cfg("HE0_stock_exact",          None,  4400, 0.50, {"ANM_UNSPLIT_EVERY": "0"}, nmax=4),
        run_cfg("HE1_df229_exact_zd",       DF229, 4150, 0.05, {"ANM_UNSPLIT_CPU_FALLBACK": "1", "ANM_UNSPLIT_EVERY": "64", "ANM_CACHE_BIAS": "0.0"}, nmax=4),
        run_cfg("HE2_anmv14_bal_zd_b30",    DF229, 4150, 0.05, {"ANM_UNSPLIT_CPU_FALLBACK": "1", "ANM_UNSPLIT_EVERY": "64", "ANM_CACHE_BIAS": "0.30", "ANM_CACHE_PROT": "4", "ANM_CACHE_VERIFY_PROT": "3"}, nmax=4),
        run_cfg("HE3_anmv14_fast_u24_n4",   DF229, 4200, 0.05, {"ANM_UNSPLIT_CPU_FALLBACK": "0", "ANM_UNSPLIT_EVERY": "24", "ANM_CACHE_BIAS": "0.30", "ANM_CACHE_PROT": "4", "ANM_CACHE_VERIFY_PROT": "3"}, nmax=4),
        run_cfg("HE4_anmv14_max_u32_n5",    DF229, 4200, 0.05, {"ANM_UNSPLIT_CPU_FALLBACK": "0", "ANM_UNSPLIT_EVERY": "32", "ANM_CACHE_BIAS": "0.35", "ANM_CACHE_PROT": "4", "ANM_CACHE_VERIFY_PROT": "3"}, nmax=5),
    ]
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SAVED", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
