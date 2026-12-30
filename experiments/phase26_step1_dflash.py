"""Phase 26 Step 1 — Muse-Glimmer-1.5-30B + DFlash2-309MiB-stock + token_embd=CPU on RTX 4060 8 GB."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import phase18_mbpp_humaneval_100 as he18  # noqa: E402

BIN = ROOT / "bin" / "llama-cpp"
SRV = BIN / "llama-server.exe"
MODEL = ROOT / r"models\hf\AtomicChat__Muse-Glimmer-1.5-30B-Uncensored-GGUF\Muse-Glimmer-1.5-30B-Uncensored-AD-IQ2_V2.gguf"
DRAFT = ROOT / r"models\hf\AtomicChat__Muse-Glimmer-1.5-30B-Uncensored-GGUF\draft\Glimmer-1.5-30B-DFlash2-309MiB-stock-IQ2_XXS.gguf"
OUT = ROOT / "results" / "phase26" / "step1_dflash2_baseline.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

rows, _ = he18.ensure_canonical_dataset(ROOT / "results" / "phase18" / "humaneval_100.jsonl")
he10 = rows[:10]

FRESH_PROMPTS = [
    ("sha256_user", "Haz un script limpio en Python para registrar y validar usuarios usando contraseñas con salt y SHA-256 (stdlib solamente) e incluye 3 asserts de prueba. Solo código."),
    ("token_bucket", "Implementa un rate limiter Token Bucket thread-safe en Python puro con clase TokenBucket y 3 asserts de prueba. Solo código."),
]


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


def run_cfg(name: str, extra_args: list[str], run_he: bool = False) -> dict:
    port = free_port()
    env = os.environ.copy()
    for k in list(env):
        if k.startswith("ANM_"):
            del env[k]
    env["ANM_SPEC_GATE"] = "0"
    cmd = [
        str(SRV), "-m", str(MODEL), "-ngl", "99", "-c", "4096", "-fa", "on",
        "-ctk", "q8_0", "-ctv", "q8_0", "-b", "256", "-ub", "256", "-t", "6",
        "-np", "1", "--no-warmup", "--host", "127.0.0.1", "--port", str(port),
        "--jinja", "--no-webui",
    ] + extra_args
    logp = OUT.parent / f"{name}.log"
    lf = open(logp, "w", encoding="utf-8", errors="replace")
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(BIN))
    res: dict = {"name": name, "args": extra_args, "fresh": [], "he10": None, "error": None}
    try:
        deadline = time.time() + 90.0
        ready = False
        while time.time() < deadline:
            if p.poll() is not None:
                lf.flush()
                raise RuntimeError(f"rc={p.returncode}: " + logp.read_text(errors="replace")[-800:])
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.5) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        ready = True
                        break
            except Exception:
                time.sleep(0.35)
        if not ready:
            raise TimeoutError("health timeout 90s")
        res["boot_s"] = round(time.perf_counter() - t0, 2)
        res["vram_idle_mib"] = vram_mib()
        vpeak = res["vram_idle_mib"]
        print(f"\n[{name}] READY in {res['boot_s']}s | VRAM={vpeak} MiB", flush=True)

        for pname, ptxt in FRESH_PROMPTS:
            t1 = time.perf_counter()
            r = post(port, {
                "messages": [{"role": "user", "content": ptxt}],
                "max_tokens": 512, "temperature": 0.0, "seed": 42,
                "chat_template_kwargs": {"reasoning_effort": "low", "enable_thinking": False},
            })
            wall = round(time.perf_counter() - t1, 2)
            tm = r.get("timings", {})
            vpeak = max(vpeak, vram_mib())
            row = {
                "prompt": pname,
                "decode_tps": round(float(tm.get("predicted_per_second", 0)), 2),
                "prompt_tps": round(float(tm.get("prompt_per_second", 0)), 1),
                "n": tm.get("predicted_n", 0),
                "draft_n": tm.get("draft_n"),
                "draft_acc": tm.get("draft_n_accepted"),
                "wall_s": wall,
                "preview": (r["choices"][0]["message"].get("content") or "")[:140],
            }
            res["fresh"].append(row)
            print(
                f"  [{name:22s}] {pname:13s} dec={row['decode_tps']:6.2f} tok/s  pp={row['prompt_tps']:5.1f}  "
                f"n={row['n']:3d}  draft={row['draft_acc']}/{row['draft_n']}  wall={wall:4.1f}s",
                flush=True,
            )

        if run_he:
            passed, tot_n, tot_ms = 0, 0, 0.0
            ht0 = time.perf_counter()
            for prob in he10:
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
            res["he10"] = {
                "passed": passed, "total": len(he10),
                "weighted_tps": round(tot_n * 1000.0 / max(1.0, tot_ms), 2),
                "wall_s": round(time.perf_counter() - ht0, 2),
                "tokens": tot_n,
            }
            print(
                f"  [{name:22s}] HE10: {passed}/10  wdec={res['he10']['weighted_tps']:6.2f} tok/s  "
                f"wall={res['he10']['wall_s']}s  vram={vpeak} MiB",
                flush=True,
            )
        res["vram_peak_mib"] = vpeak
    except Exception as e:
        res["error"] = str(e)
        print(f"  [{name}] ERROR: {e}", flush=True)
    finally:
        p.terminate()
        try:
            p.wait(timeout=5)
        except Exception:
            p.kill()
        lf.close()
        time.sleep(0.8)
    return res


def main() -> int:
    results = []
    for nmax in [7, 10, 15]:
        results.append(run_cfg(
            f"2_dflash309_nogate_n{nmax}",
            [
                "-ot", "token_embd.weight=CPU",
                "--spec-type", "draft-dflash",
                "-md", str(DRAFT),
                "-ngld", "99",
                "--spec-draft-n-max", str(nmax),
            ],
            run_he=(nmax == 7),
        ))
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSAVED", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
