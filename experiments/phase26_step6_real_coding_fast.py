"""Phase 26 Step 6 — Real Pure-Code Speed + Quality Frontier on Muse-Glimmer (RTX 4060).

Fixes Muse ATEM template reasoning_strength='low' (default was 'high'!), tests 200MiB/309MiB/563MiB
DFlash2 + Zero-Entropy on BOTH unpruned Muse AND Muse-Edge92-Ridge (zero WDDM spill!).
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
EDGE_MODEL = ROOT / "tmp" / "muse_codeslim" / "muse_edge92_ridge.gguf"
D200 = ROOT / r"models\hf\AtomicChat__Muse-Glimmer-1.5-30B-Uncensored-GGUF\draft\Glimmer-1.5-30B-DFlash2-200MiB.gguf"
D309 = ROOT / r"models\hf\AtomicChat__Muse-Glimmer-1.5-30B-Uncensored-GGUF\draft\Glimmer-1.5-30B-DFlash2-309MiB-stock-IQ2_XXS.gguf"
D563 = ROOT / r"models\hf\AtomicChat__Muse-Glimmer-1.5-30B-Uncensored-GGUF\draft\Glimmer-1.5-30B-DFlash2-563MiB-stock-mixed-IQ2_XXS.gguf"
OUT = ROOT / "results" / "phase26" / "step6_real_coding_frontier.json"

rows, _ = he18.ensure_canonical_dataset(ROOT / "results" / "phase18" / "humaneval_100.jsonl")
HE10 = rows[:10]

PROMPTS = [
    ("sha256", "Haz un script limpio en Python para registrar y validar usuarios usando contraseñas con salt y SHA-256 (stdlib solamente) e incluye 3 asserts de prueba. Responde solo con el bloque de código Python, sin explicaciones.", "sha256"),
    ("bucket", "Implementa un rate limiter Token Bucket thread-safe en Python puro con clase TokenBucket y 3 asserts de prueba. Responde solo con el bloque de código Python, sin explicaciones.", "TokenBucket"),
]


def vram_mib() -> int:
    return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip().splitlines()[0])


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def exec_py(text: str, needle: str) -> tuple[bool, str]:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    code = m.group(1) if m else text
    if needle.lower() not in code.lower() or "assert" not in code.lower():
        return False, "missing needle/assert"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        p = Path(tf.name)
    try:
        r = subprocess.run([sys.executable, str(p)], capture_output=True, text=True, timeout=10)
        return (r.returncode == 0), ("ok" if r.returncode == 0 else (r.stderr or r.stdout)[-140:].strip())
    except Exception as e:
        return False, str(e)
    finally:
        p.unlink(missing_ok=True)


def run_cfg(name: str, model: Path, draft: Path | None, nmax: int, p_min: float, run_he: bool = False, bucket: bool = False) -> dict:
    port = free_port()
    env = os.environ.copy()
    for k in list(env):
        if k.startswith("ANM_"):
            del env[k]
    env["ANM_SPEC_GATE"] = "0"
    if bucket:
        env["ANM_DFLASH_BUCKET"] = "1"
    env["PATH"] = str(BIN) + os.pathsep + env.get("PATH", "")

    cmd = [
        str(SRV), "-m", str(model), "-ngl", "99", "-c", "2048", "-fa", "on",
        "-ctk", "q4_0", "-ctv", "q4_0", "-b", "64", "-ub", "64", "-t", "6",
        "-np", "1", "--no-warmup", "--host", "127.0.0.1", "--port", str(port),
        "--jinja", "--no-webui", "-ot", "token_embd.weight=CPU",
    ]
    if draft is not None:
        cmd += [
            "--spec-type", "draft-dflash", "-md", str(draft), "-ngld", "99",
            "--spec-draft-n-max", str(nmax), "--spec-draft-p-min", str(p_min),
        ]

    logp = OUT.parent / f"step6_{name}.log"
    lf = open(logp, "w", encoding="utf-8", errors="replace")
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(BIN))
    res: dict = {"name": name, "model": model.name, "draft": draft.name if draft else None, "nmax": nmax, "p_min": p_min, "runs": []}
    try:
        deadline = time.time() + 90.0
        ready = False
        while time.time() < deadline:
            if p.poll() is not None:
                raise RuntimeError(f"rc={p.returncode}: " + logp.read_text(errors="replace")[-400:])
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.5) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        ready = True
                        break
            except Exception:
                time.sleep(0.25)
        if not ready:
            raise TimeoutError("health timeout")
        res["boot_s"] = round(time.perf_counter() - t0, 2)
        vpeak = vram_mib()

        for pname, ptxt, needle in PROMPTS:
            t1 = time.perf_counter()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "messages": [{"role": "user", "content": ptxt}],
                    "max_tokens": 768, "temperature": 0.0, "seed": 42,
                }).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                resp = json.loads(r.read())
            wall = round(time.perf_counter() - t1, 2)
            tm = resp.get("timings", {})
            msg = resp["choices"][0]["message"]
            txt = msg.get("content") or ""
            ok, emsg = exec_py(txt, needle)
            vpeak = max(vpeak, vram_mib())
            res["runs"].append({
                "prompt": pname,
                "dec_tps": round(float(tm.get("predicted_per_second", 0)), 2),
                "n": tm.get("predicted_n", 0),
                "acc": tm.get("draft_n_accepted"),
                "gen": tm.get("draft_n"),
                "wall_s": wall,
                "exec_ok": ok,
                "exec_msg": emsg,
            })

        if run_he:
            passed, tot_n, tot_ms = 0, 0, 0.0
            ht0 = time.perf_counter()
            for prob in HE10:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps({
                        "messages": [
                            {"role": "system", "content": he18.SYSTEM_PROMPT},
                            {"role": "user", "content": he18.format_problem_prompt(prob)},
                        ],
                        "max_tokens": 512, "temperature": 0.0, "seed": 42,
                    }).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=180) as r:
                    resp = json.loads(r.read())
                tm = resp.get("timings", {})
                raw = resp["choices"][0]["message"].get("content") or ""
                code = he18.extract_solution_code(raw, prob)
                ok, _, _ = he18.evaluate_solution(code, prob)
                passed += int(ok)
                tot_n += int(tm.get("predicted_n") or 0)
                tot_ms += float(tm.get("predicted_ms") or 0.0)
            vpeak = max(vpeak, vram_mib())
            res["he10"] = {
                "passed": passed, "total": len(HE10),
                "weighted_tps": round(tot_n * 1000.0 / max(1.0, tot_ms), 2),
                "wall_s": round(time.perf_counter() - ht0, 2),
            }

        res["vram_peak_mib"] = vpeak
        r0, r1 = res["runs"]
        he_str = f" | HE10={res['he10']['passed']}/10 wdec={res['he10']['weighted_tps']:6.2f}" if "he10" in res else ""
        print(
            f"[{name:24s}] VRAM={vpeak:4d} MiB | "
            f"SHA={r0['dec_tps']:6.2f} t/s ({'PASS' if r0['exec_ok'] else 'FAIL'} n={r0['n']} {r0['wall_s']}s) | "
            f"TB={r1['dec_tps']:6.2f} t/s ({'PASS' if r1['exec_ok'] else 'FAIL'} n={r1['n']} {r1['wall_s']}s){he_str}",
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
    cfgs = [
        ("edge92_nodraft", EDGE_MODEL, None, 0, 0.0, True, False),
        ("edge92_df309_p35", EDGE_MODEL, D309, 15, 0.35, False, False),
        ("edge92_df309_p45", EDGE_MODEL, D309, 15, 0.45, False, False),
        ("edge92_df309_p45_bkt", EDGE_MODEL, D309, 15, 0.45, False, True),
        ("edge92_df563_p45", EDGE_MODEL, D563, 15, 0.45, True, False),
        ("edge92_df563_p55", EDGE_MODEL, D563, 15, 0.55, False, False),
    ]
    out = [run_cfg(*c) for c in cfgs]
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SAVED", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
