"""Phase 26 Step 4 — Evaluate carved Muse-Glimmer-CodeSlim GGUF models on RTX 4060.

Measures exact peak VRAM (nvidia-smi), fresh SHA-256 Python generation + live execution,
and HumanEval-N Pass@1 + weighted decode tok/s (both standalone and + DFlash2-309MiB).
"""

from __future__ import annotations

import argparse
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
DRAFT = ROOT / r"models\hf\AtomicChat__Muse-Glimmer-1.5-30B-Uncensored-GGUF\draft\Glimmer-1.5-30B-DFlash2-309MiB-stock-IQ2_XXS.gguf"

SHA_PROMPT = (
    "Haz un script limpio en Python para registrar y validar usuarios usando contraseñas "
    "con salt y SHA-256 (stdlib solamente) e incluye 3 asserts de prueba. Solo código."
)
BUCKET_PROMPT = (
    "Implementa un rate limiter Token Bucket thread-safe en Python puro con clase TokenBucket "
    "y 3 asserts de prueba. Solo código."
)


def vram_mib() -> int:
    return int(
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()[0]
    )


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def post(port: int, payload: dict) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())


def exec_py_test(text: str, must_contain: str) -> tuple[bool, str]:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    code = m.group(1) if m else text
    if must_contain.lower() not in code.lower() or "assert" not in code.lower():
        return False, f"missing {must_contain} or assert"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        p = Path(tf.name)
    try:
        r = subprocess.run([sys.executable, str(p)], capture_output=True, text=True, timeout=10)
        return (r.returncode == 0), ("ok" if r.returncode == 0 else (r.stderr or r.stdout)[-180:].strip())
    except Exception as e:
        return False, str(e)
    finally:
        p.unlink(missing_ok=True)


def eval_one(model_path: Path, tag: str, dflash_nmax: int, he_n: int, ctx: int = 4096) -> dict:
    rows, _ = he18.ensure_canonical_dataset(ROOT / "results" / "phase18" / "humaneval_100.jsonl")
    he_rows = rows[:he_n]

    port = free_port()
    env = os.environ.copy()
    for k in list(env):
        if k.startswith("ANM_"):
            del env[k]
    env["ANM_SPEC_GATE"] = "0"
    env["PATH"] = str(BIN) + os.pathsep + env.get("PATH", "")

    cmd = [
        str(SRV), "-m", str(model_path), "-ngl", "99", "-c", str(ctx), "-fa", "on",
        "-ctk", "q8_0", "-ctv", "q8_0", "-b", "256", "-ub", "256", "-t", "6",
        "-np", "1", "--no-warmup", "--host", "127.0.0.1", "--port", str(port),
        "--jinja", "--no-webui", "-ot", "token_embd.weight=CPU",
    ]
    if dflash_nmax > 0:
        cmd += ["--spec-type", "draft-dflash", "-md", str(DRAFT), "-ngld", "99", "--spec-draft-n-max", str(dflash_nmax)]

    log_dir = ROOT / "results" / "phase26"
    log_dir.mkdir(parents=True, exist_ok=True)
    logp = log_dir / f"eval_{tag}.log"
    lf = open(logp, "w", encoding="utf-8", errors="replace")
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(BIN))
    out: dict = {
        "tag": tag,
        "model": str(model_path.name),
        "file_mib": round(model_path.stat().st_size / 1048576.0, 1),
        "dflash_nmax": dflash_nmax,
        "ctx": ctx,
    }
    try:
        deadline = time.time() + 90.0
        ready = False
        while time.time() < deadline:
            if p.poll() is not None:
                lf.flush()
                raise RuntimeError(f"rc={p.returncode}: " + logp.read_text(errors="replace")[-600:])
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.5) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        ready = True
                        break
            except Exception:
                time.sleep(0.25)
        if not ready:
            raise TimeoutError("health timeout")

        out["boot_s"] = round(time.perf_counter() - t0, 2)
        vpeak = vram_mib()
        out["vram_idle_mib"] = vpeak

        # 1. Fresh SHA-256 user validation script + execution
        r1 = post(port, {
            "messages": [{"role": "user", "content": SHA_PROMPT}],
            "max_tokens": 512, "temperature": 0.0, "seed": 42,
            "chat_template_kwargs": {"reasoning_effort": "low", "enable_thinking": False},
        })
        tm1 = r1.get("timings", {})
        txt1 = r1["choices"][0]["message"].get("content") or ""
        ok1, msg1 = exec_py_test(txt1, "sha256")
        vpeak = max(vpeak, vram_mib())
        out["sha256"] = {
            "dec_tps": round(float(tm1.get("predicted_per_second", 0)), 2),
            "pp_tps": round(float(tm1.get("prompt_per_second", 0)), 1),
            "n": tm1.get("predicted_n", 0),
            "draft_acc": tm1.get("draft_n_accepted"),
            "draft_n": tm1.get("draft_n"),
            "exec_ok": ok1,
            "exec_msg": msg1,
            "code": txt1,
        }

        # 2. Fresh TokenBucket + execution
        r2 = post(port, {
            "messages": [{"role": "user", "content": BUCKET_PROMPT}],
            "max_tokens": 512, "temperature": 0.0, "seed": 42,
            "chat_template_kwargs": {"reasoning_effort": "low", "enable_thinking": False},
        })
        tm2 = r2.get("timings", {})
        txt2 = r2["choices"][0]["message"].get("content") or ""
        ok2, msg2 = exec_py_test(txt2, "TokenBucket")
        vpeak = max(vpeak, vram_mib())
        out["token_bucket"] = {
            "dec_tps": round(float(tm2.get("predicted_per_second", 0)), 2),
            "n": tm2.get("predicted_n", 0),
            "draft_acc": tm2.get("draft_n_accepted"),
            "draft_n": tm2.get("draft_n"),
            "exec_ok": ok2,
            "exec_msg": msg2,
        }

        # 3. HumanEval-N
        passed, tot_n, tot_ms = 0, 0, 0.0
        ht0 = time.perf_counter()
        for prob in he_rows:
            r = post(port, {
                "messages": [
                    {"role": "system", "content": he18.SYSTEM_PROMPT},
                    {"role": "user", "content": he18.format_problem_prompt(prob)},
                ],
                "max_tokens": 512, "temperature": 0.0, "seed": 42,
                "chat_template_kwargs": {"reasoning_effort": "low", "enable_thinking": False},
            })
            tm = r.get("timings", {})
            raw = r["choices"][0]["message"].get("content") or ""
            code = he18.extract_solution_code(raw, prob)
            ok, _, _ = he18.evaluate_solution(code, prob)
            passed += int(ok)
            tot_n += int(tm.get("predicted_n") or 0)
            tot_ms += float(tm.get("predicted_ms") or 0.0)
        vpeak = max(vpeak, vram_mib())
        out["vram_peak_mib"] = vpeak
        out["he"] = {
            "passed": passed, "total": len(he_rows),
            "weighted_tps": round(tot_n * 1000.0 / max(1.0, tot_ms), 2),
            "wall_s": round(time.perf_counter() - ht0, 2),
            "tokens": tot_n,
        }
        print(
            f"[{tag:28s}] VRAM={vpeak:4d} MiB | "
            f"SHA={out['sha256']['dec_tps']:6.2f} t/s ({'PASS' if ok1 else 'FAIL'}) "
            f"TB={out['token_bucket']['dec_tps']:6.2f} t/s ({'PASS' if ok2 else 'FAIL'}) | "
            f"HE={passed:2d}/{len(he_rows)} wdec={out['he']['weighted_tps']:6.2f} t/s wall={out['he']['wall_s']}s",
            flush=True,
        )
    except Exception as e:
        out["error"] = str(e)
        print(f"[{tag:28s}] ERROR: {e}", flush=True)
    finally:
        p.terminate()
        try:
            p.wait(timeout=5)
        except Exception:
            p.kill()
        lf.close()
        time.sleep(0.5)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dflash", default="0,7", help="Comma-separated dflash n_max values (0=off)")
    ap.add_argument("--he", type=int, default=10)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    mp = Path(args.model)
    res = []
    for n in [int(x) for x in args.dflash.split(",") if x.strip()]:
        subtag = f"{args.tag}_nodraft" if n == 0 else f"{args.tag}_df{n}"
        res.append(eval_one(mp, subtag, n, args.he))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
