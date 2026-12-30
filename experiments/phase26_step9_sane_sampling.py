"""Phase 26 Step 9 — Clean Non-Looping Coding + DF563 vs DF309 + MMQ/OTD Verification.

Tests lossless Muse-Glimmer-1.5-30B-AD-IQ2_V2 with:
1. Proper multi-block Python extraction (fixes exec_py when model splits code + tests across fences).
2. Anti-loop sampling (temp=0.0 + repeat_penalty=1.08 AND temp=0.6 + repeat_penalty=1.05) on user's
   exact SHA-256 prompt + TokenBucket prompt.
3. DF563 (616 MiB, 2x wider FFN) with -otd selector_.*=CPU (frees 80.2 MiB lookup tables from VRAM!)
   on FULL HumanEval-20 vs DF309 + optional GGML_CUDA_FORCE_MMQ=1 + --load-mode none.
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
D309 = ROOT / r"models\hf\AtomicChat__Muse-Glimmer-1.5-30B-Uncensored-GGUF\draft\Glimmer-1.5-30B-DFlash2-309MiB-stock-IQ2_XXS.gguf"
D563 = ROOT / r"models\hf\AtomicChat__Muse-Glimmer-1.5-30B-Uncensored-GGUF\draft\Glimmer-1.5-30B-DFlash2-563MiB-stock-mixed-IQ2_XXS.gguf"
OUT = ROOT / "results" / "phase26" / "step9_df563_and_sane_sampling.json"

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
    otd_selector: bool, force_mmq: bool, load_none: bool,
    run_he20: bool,
) -> dict:
    port = free_port()
    env = os.environ.copy()
    for k in list(env):
        if k.startswith("ANM_") or k == "GGML_CUDA_FORCE_MMQ":
            del env[k]
    env["ANM_SPEC_GATE"] = "0"
    if force_mmq:
        env["GGML_CUDA_FORCE_MMQ"] = "1"
    env["PATH"] = str(BIN) + os.pathsep + env.get("PATH", "")

    cmd = [
        str(SRV), "-m", str(SRC_MODEL), "-ngl", "99", "-c", "2048", "-fa", "on",
        "-ctk", "q4_0", "-ctv", "q4_0", "-b", "64", "-ub", "64", "-t", "6",
        "-np", "1", "--no-warmup", "--host", "127.0.0.1", "--port", str(port),
        "--jinja", "--no-webui", "-ot", "token_embd.weight=CPU",
        "--spec-type", "draft-dflash", "-md", str(draft), "-ngld", "99",
        "--spec-draft-n-max", str(nmax), "--spec-draft-p-min", str(p_min),
        "--reasoning-budget", "0",
    ]
    if load_none:
        cmd += ["--load-mode", "none"]
    if otd_selector:
        cmd += ["-otd", r"selector_(successor|predecessor)\.weight=CPU"]

    logp = OUT.parent / f"step9_{name}.log"
    lf = open(logp, "w", encoding="utf-8", errors="replace")
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(BIN))
    res: dict = {
        "name": name, "draft": draft.name, "nmax": nmax, "p_min": p_min,
        "otd_selector": otd_selector, "force_mmq": force_mmq, "load_none": load_none,
    }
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

        # Test both deterministic anti-loop (temp=0, rp=1.08) and Muse recommended sampling (temp=0.6, rp=1.05)
        tests = [
            ("sha_g_rp", SHA_PROMPT, "sha256", 0.0, 1.08),
            ("tb_g_rp", TB_PROMPT, "TokenBucket", 0.0, 1.08),
            ("sha_t06", SHA_PROMPT, "sha256", 0.6, 1.05),
            ("tb_t06", TB_PROMPT, "TokenBucket", 0.6, 1.05),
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
            ok, emsg, code = exec_py(txt, needle)
            vpeak = max(vpeak, vram_mib())
            res["tests"][key] = {
                "dec_tps": round(float(tm.get("predicted_per_second", 0)), 2),
                "n": tm.get("predicted_n", 0),
                "acc": tm.get("draft_n_accepted"),
                "gen": tm.get("draft_n"),
                "wall_s": wall,
                "exec_ok": ok,
                "exec_msg": emsg,
            }
            if key == "sha_g_rp":
                res["tests"][key]["code"] = code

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
        t = res["tests"]
        hs = f" | HE20={res['he20']['passed']}/20 wdec={res['he20']['weighted_tps']:6.2f} peak={res['he20']['peak_task_tps']:6.2f} ({res['he20']['wall_s']}s)" if "he20" in res else ""
        print(
            f"[{name:24s}] VRAM={vpeak:4d} | "
            f"SHA_g={t['sha_g_rp']['dec_tps']:5.1f}({'P' if t['sha_g_rp']['exec_ok'] else 'F'} n={t['sha_g_rp']['n']}) "
            f"TB_g={t['tb_g_rp']['dec_tps']:5.1f}({'P' if t['tb_g_rp']['exec_ok'] else 'F'} n={t['tb_g_rp']['n']}) | "
            f"SHA_t6={t['sha_t06']['dec_tps']:5.1f}({'P' if t['sha_t06']['exec_ok'] else 'F'} n={t['sha_t06']['n']}) "
            f"TB_t6={t['tb_t06']['dec_tps']:5.1f}({'P' if t['tb_t06']['exec_ok'] else 'F'} n={t['tb_t06']['n']}){hs}",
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
        run_cfg("df563_gpu_p35_rb0",      D563, 15, 0.35, otd_selector=False, force_mmq=False, load_none=True, run_he20=True),
        run_cfg("df563_otd_p35_rb0",      D563, 15, 0.35, otd_selector=True,  force_mmq=False, load_none=True, run_he20=True),
        run_cfg("df563_gpu_p25_rb0",      D563, 15, 0.25, otd_selector=False, force_mmq=False, load_none=True, run_he20=True),
        run_cfg("df563_gpu_p35_mmq_rb0",  D563, 15, 0.35, otd_selector=False, force_mmq=True,  load_none=True, run_he20=True),
        run_cfg("df309_gpu_p35_mmq_rb0",  D309, 15, 0.35, otd_selector=False, force_mmq=True,  load_none=True, run_he20=True),
    ]
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SAVED", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
