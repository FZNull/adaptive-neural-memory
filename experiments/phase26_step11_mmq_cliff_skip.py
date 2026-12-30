"""Phase 26 Step 11 — Test MMQ-Cliff-Skip Bucketing (ANM_DFLASH_BUCKET=2/3) on Lossless DF563.

In Step 10 we discovered a sharp hardware cliff on RTX 4060 IQ2_XXS:
  - batch=8  (n=7,  mmvq): 94.7 ms/step -> 49.15 tok/s HE-20
  - batch=12 (n=11, mmq):  81.3 ms/step -> 69.39 tok/s HE-20 (18/20!)
  - batch=16 (n=15, mmq):  82.7 ms/step -> 69.43 tok/s HE-20 (peak 117.5!)

ANM_DFLASH_BUCKET=2 skips the slow batch=5..8 mmvq cliff completely:
  cur_n == 0 -> 0 (batch=1)
  cur_n in 1..3 -> 3 (batch=4)
  cur_n >= 4 -> 15 (batch=16, tiled MMQ + CUDA graph hit!)
And works losslessly for BOTH temp=0.0 and temp=0.6!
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

BIN = ROOT / "_llama_src" / "build" / "bin"
SRV = BIN / "llama-server.exe"
SRC_MODEL = ROOT / r"models\hf\AtomicChat__Muse-Glimmer-1.5-30B-Uncensored-GGUF\Muse-Glimmer-1.5-30B-Uncensored-AD-IQ2_V2.gguf"
D563 = ROOT / r"models\hf\AtomicChat__Muse-Glimmer-1.5-30B-Uncensored-GGUF\draft\Glimmer-1.5-30B-DFlash2-563MiB-stock-mixed-IQ2_XXS.gguf"
OUT = ROOT / "results" / "phase26" / "step11_mmq_cliff_skip.json"

rows, _ = he18.ensure_canonical_dataset(ROOT / "results" / "phase18" / "humaneval_100.jsonl")
HE20 = rows[:20]

SHA_PROMPT = (
    "Haz un script limpio en Python para registrar y validar usuarios usando contraseñas "
    "con salt y SHA-256 (stdlib solamente) e incluye 3 asserts de prueba. Solo código."
)
TB_PROMPT = (
    "Implementa un rate limiter Token Bucket thread-safe en Python puro con clase TokenBucket "
    "y 3 asserts de prueba. Solo código."
)


def vram_mib() -> int:
    return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip().splitlines()[0])


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def exec_py(text: str, needle: str) -> tuple[bool, str, str]:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    code = "\n\n".join(blocks) if blocks else text
    if needle.lower() not in code.lower() or "assert" not in code.lower():
        return False, "missing needle/assert", code
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        p = Path(tf.name)
    try:
        r = subprocess.run([sys.executable, str(p)], capture_output=True, text=True, timeout=10)
        return (r.returncode == 0), ("ok" if r.returncode == 0 else (r.stderr or r.stdout)[-180:].strip()), code
    except Exception as e:
        return False, str(e), code
    finally:
        p.unlink(missing_ok=True)


def run_cfg(name: str, p_min: float, bucket_mode: int) -> dict:
    port = free_port()
    env = os.environ.copy()
    for k in list(env):
        if k.startswith("ANM_"):
            del env[k]
    env["ANM_SPEC_GATE"] = "0"
    env["ANM_DFLASH_BUCKET"] = str(bucket_mode)
    env["PATH"] = str(BIN) + os.pathsep + env.get("PATH", "")

    cmd = [
        str(SRV), "-m", str(SRC_MODEL), "-ngl", "99", "-c", "2048", "-fa", "on",
        "-ctk", "q4_0", "-ctv", "q4_0", "-b", "64", "-ub", "64", "-t", "6",
        "-np", "1", "--no-warmup", "--load-mode", "none",
        "--host", "127.0.0.1", "--port", str(port),
        "--jinja", "--no-webui", "-ot", "token_embd.weight=CPU",
        "--spec-type", "draft-dflash", "-md", str(D563), "-ngld", "99",
        "-otd", r"selector_(successor|predecessor)\.weight=CPU",
        "--spec-draft-n-max", "15", "--spec-draft-p-min", str(p_min),
        "--reasoning-budget", "0",
    ]
    logp = OUT.parent / f"step11_{name}.log"
    lf = open(logp, "w", encoding="utf-8", errors="replace")
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(BIN))
    res: dict = {"name": name, "p_min": p_min, "bucket_mode": bucket_mode}
    try:
        deadline = time.time() + 90.0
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

        tests = [
            ("sha_g_rp", SHA_PROMPT, "sha256", 0.0, 1.08),
            ("tb_g_rp",  TB_PROMPT,  "TokenBucket", 0.0, 1.08),
            ("sha_t06",  SHA_PROMPT, "sha256", 0.6, 1.05),
        ]
        res["tests"] = {}
        for key, ptxt, needle, temp, rp in tests:
            t1 = time.perf_counter()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "messages": [{"role": "user", "content": ptxt}],
                    "max_tokens": 1024, "temperature": temp, "repeat_penalty": rp, "seed": 42,
                    "chat_template_kwargs": {"reasoning_effort": "low"},
                }).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                resp = json.loads(r.read())
            wall = round(time.perf_counter() - t1, 2)
            tm = resp.get("timings", {})
            txt = resp["choices"][0]["message"].get("content") or ""
            ok, emsg, _ = exec_py(txt, needle)
            vpeak = max(vpeak, vram_mib())
            n_tok = int(tm.get("predicted_n") or 0)
            acc = int(tm.get("draft_n_accepted") or 0)
            steps = max(1, n_tok - acc)
            ms_step = round(float(tm.get("predicted_ms") or 0.0) / steps, 1)
            res["tests"][key] = {
                "dec_tps": round(float(tm.get("predicted_per_second", 0)), 2),
                "n": n_tok, "acc": acc, "gen": int(tm.get("draft_n") or 0),
                "steps": steps, "ms_per_step": ms_step,
                "wall_s": wall, "exec_ok": ok, "exec_msg": emsg,
            }

        passed, tot_n, tot_ms = 0, 0, 0.0
        peak_task_tps = 0.0
        ht0 = time.perf_counter()
        for prob in HE20:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "messages": [
                        {"role": "system", "content": he18.SYSTEM_PROMPT},
                        {"role": "user", "content": he18.format_problem_prompt(prob)},
                    ],
                    "max_tokens": 512, "temperature": 0.0, "repeat_penalty": 1.05, "seed": 42,
                    "chat_template_kwargs": {"reasoning_effort": "low"},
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
            ok, _, _ = he18.evaluate_solution(code, prob)
            passed += int(ok)
            tot_n += int(tm.get("predicted_n") or 0)
            tot_ms += float(tm.get("predicted_ms") or 0.0)
        vpeak = max(vpeak, vram_mib())
        res["he20"] = {
            "passed": passed, "total": len(HE20),
            "weighted_tps": round(tot_n * 1000.0 / max(1.0, tot_ms), 2),
            "peak_task_tps": round(peak_task_tps, 2),
            "wall_s": round(time.perf_counter() - ht0, 2),
            "tokens": tot_n,
        }
        res["vram_peak_mib"] = vpeak
        lf.flush()
        g_hits = re.findall(r"graphs reused\s*=\s*(\d+)", logp.read_text(errors="replace"))
        res["graphs_reused_final"] = int(g_hits[-1]) if g_hits else 0

        t = res["tests"]
        h = res["he20"]
        print(
            f"[{name:22s}] VRAM={vpeak:4d} g={res['graphs_reused_final']:4d} | "
            f"SHA_g={t['sha_g_rp']['dec_tps']:5.1f}({'P' if t['sha_g_rp']['exec_ok'] else 'F'} {t['sha_g_rp']['ms_per_step']}ms) "
            f"TB_g={t['tb_g_rp']['dec_tps']:5.1f}({'P' if t['tb_g_rp']['exec_ok'] else 'F'}) "
            f"SHA_t6={t['sha_t06']['dec_tps']:5.1f}({'P' if t['sha_t06']['exec_ok'] else 'F'}) | "
            f"HE20={h['passed']}/20 wdec={h['weighted_tps']:6.2f} peak={h['peak_task_tps']:6.2f} ({h['wall_s']}s)",
            flush=True,
        )
    except Exception as e:
        res["error"] = str(e)
        print(f"[{name:22s}] ERROR: {e}", flush=True)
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
        run_cfg("df563_bkt2_p35", 0.35, 2),
        run_cfg("df563_bkt3_p35", 0.35, 3),
        run_cfg("df563_bkt4_p35", 0.35, 4),
        run_cfg("df563_bkt4_p50", 0.50, 4),
    ]
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SAVED", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
