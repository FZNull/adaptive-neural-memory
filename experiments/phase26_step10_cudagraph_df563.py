"""Phase 26 Step 10 — Constant-Batch 99% CUDA-Graph-Reuse Sweep on Lossless DF563 & DF309.

Hypothesis:
  In Step 9, df563_otd_p35_rb0 averaged 54-69 tok/s (peaks 128.5 tok/s) with ONLY 15.7%
  CUDA graph reuse (20/127 verify steps) because variable p_min draft lengths thrash
  ggml-cuda's single-slot CUDA graph cache on Windows WDDM.
  Forcing a constant draft length (n_max in {7, 11, 15}, p_min=0.0) achieves ~99% CUDA graph
  reuse with zero WDDM launch thrash and zero quality loss.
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
SRC_MODEL = ROOT / r"models\hf\AtomicChat__Muse-Glimmer-1.5-30B-Uncensored-GGUF\Muse-Glimmer-1.5-30B-Uncensored-AD-IQ2_V2.gguf"
D309 = ROOT / r"models\hf\AtomicChat__Muse-Glimmer-1.5-30B-Uncensored-GGUF\draft\Glimmer-1.5-30B-DFlash2-309MiB-stock-IQ2_XXS.gguf"
D563 = ROOT / r"models\hf\AtomicChat__Muse-Glimmer-1.5-30B-Uncensored-GGUF\draft\Glimmer-1.5-30B-DFlash2-563MiB-stock-mixed-IQ2_XXS.gguf"
OUT = ROOT / "results" / "phase26" / "step10_cudagraph_df563.json"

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


def run_cfg(
    name: str, draft: Path, nmax: int, p_min: float,
    bucket: bool = False, otd: bool = True, run_he20: bool = True,
) -> dict:
    port = free_port()
    env = os.environ.copy()
    for k in list(env):
        if k.startswith("ANM_") or k == "GGML_CUDA_FORCE_MMQ":
            del env[k]
    env["ANM_SPEC_GATE"] = "0"
    if bucket:
        env["ANM_DFLASH_BUCKET"] = "1"
    env["PATH"] = str(BIN) + os.pathsep + env.get("PATH", "")

    cmd = [
        str(SRV), "-m", str(SRC_MODEL), "-ngl", "99", "-c", "2048", "-fa", "on",
        "-ctk", "q4_0", "-ctv", "q4_0", "-b", "64", "-ub", "64", "-t", "6",
        "-np", "1", "--no-warmup", "--load-mode", "none",
        "--host", "127.0.0.1", "--port", str(port),
        "--jinja", "--no-webui", "-ot", "token_embd.weight=CPU",
        "--spec-type", "draft-dflash", "-md", str(draft), "-ngld", "99",
        "--spec-draft-n-max", str(nmax), "--spec-draft-p-min", str(p_min),
        "--reasoning-budget", "0",
    ]
    if otd:
        cmd += ["-otd", r"selector_(successor|predecessor)\.weight=CPU"]

    logp = OUT.parent / f"step10_{name}.log"
    lf = open(logp, "w", encoding="utf-8", errors="replace")
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(BIN))
    res: dict = {"name": name, "draft": draft.name, "nmax": nmax, "p_min": p_min, "bucket": bucket, "otd": otd}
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
            gen = int(tm.get("draft_n") or 0)
            steps = max(1, n_tok - acc)
            ms_step = round(float(tm.get("predicted_ms") or 0.0) / steps, 1)
            res["tests"][key] = {
                "dec_tps": round(float(tm.get("predicted_per_second", 0)), 2),
                "n": n_tok, "acc": acc, "gen": gen, "steps": steps, "ms_per_step": ms_step,
                "wall_s": wall, "exec_ok": ok, "exec_msg": emsg,
            }

        if run_he20:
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
        log_txt = logp.read_text(errors="replace")
        g_hits = re.findall(r"graphs reused\s*=\s*(\d+)", log_txt)
        res["graphs_reused_final"] = int(g_hits[-1]) if g_hits else 0

        t = res["tests"]
        hs = f" | HE20={res['he20']['passed']}/20 wdec={res['he20']['weighted_tps']:6.2f} peak={res['he20']['peak_task_tps']:6.2f} ({res['he20']['wall_s']}s)" if "he20" in res else ""
        print(
            f"[{name:20s}] VRAM={vpeak:4d} g={res['graphs_reused_final']:4d} | "
            f"SHA_g={t['sha_g_rp']['dec_tps']:5.1f}({'P' if t['sha_g_rp']['exec_ok'] else 'F'} {t['sha_g_rp']['ms_per_step']}ms/st) "
            f"TB_g={t['tb_g_rp']['dec_tps']:5.1f}({'P' if t['tb_g_rp']['exec_ok'] else 'F'}) "
            f"SHA_t6={t['sha_t06']['dec_tps']:5.1f}({'P' if t['sha_t06']['exec_ok'] else 'F'}){hs}",
            flush=True,
        )
    except Exception as e:
        res["error"] = str(e)
        print(f"[{name:20s}] ERROR: {e}", flush=True)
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
        run_cfg("df563_fixed_n7",  D563,  7, 0.0,  bucket=False, otd=True),
        run_cfg("df563_fixed_n11", D563, 11, 0.0,  bucket=False, otd=True),
        run_cfg("df563_fixed_n15", D563, 15, 0.0,  bucket=False, otd=True),
        run_cfg("df563_p35_bkt",   D563, 15, 0.35, bucket=True,  otd=True),
        run_cfg("df309_fixed_n15", D309, 15, 0.0,  bucket=False, otd=True),
    ]
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SAVED", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
