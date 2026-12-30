"""Phase 26 Step 5 — Zero-WDDM-Spill + Adaptive Zero-Entropy DFlash2 + MMQ Tensor Core n_max=15 on unpruned Muse-Glimmer."""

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
BIN = ROOT / "_llama_src" / "build" / "bin"
SRV = BIN / "llama-server.exe"
MODEL = ROOT / r"models\hf\AtomicChat__Muse-Glimmer-1.5-30B-Uncensored-GGUF\Muse-Glimmer-1.5-30B-Uncensored-AD-IQ2_V2.gguf"
DRAFT = ROOT / r"models\hf\AtomicChat__Muse-Glimmer-1.5-30B-Uncensored-GGUF\draft\Glimmer-1.5-30B-DFlash2-309MiB-stock-IQ2_XXS.gguf"
OUT = ROOT / "results" / "phase26" / "step5_ze_dflash_unpruned.json"

PROMPTS = [
    ("sha256", "Haz un script limpio en Python para registrar y validar usuarios usando contraseñas con salt y SHA-256 (stdlib solamente) e incluye 3 asserts de prueba. Solo código.", "sha256"),
    ("bucket", "Implementa un rate limiter Token Bucket thread-safe en Python puro con clase TokenBucket y 3 asserts de prueba. Solo código.", "TokenBucket"),
]


def vram_mib() -> int:
    return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip().splitlines()[0])


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def exec_py(text: str, needle: str) -> bool:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    code = m.group(1) if m else text
    if needle.lower() not in code.lower() or "assert" not in code.lower():
        return False
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        p = Path(tf.name)
    try:
        return subprocess.run([sys.executable, str(p)], capture_output=True, timeout=10).returncode == 0
    except Exception:
        return False
    finally:
        p.unlink(missing_ok=True)


def run_cfg(name: str, nmax: int, ze_tau: float, extra_flags: list[str]) -> dict:
    port = free_port()
    env = os.environ.copy()
    for k in list(env):
        if k.startswith("ANM_"):
            del env[k]
    env["ANM_SPEC_GATE"] = "0"
    if ze_tau > 0:
        env["ANM_DFLASH_ZE_TAU"] = str(ze_tau)
    env["PATH"] = str(BIN) + os.pathsep + env.get("PATH", "")

    cmd = [
        str(SRV), "-m", str(MODEL), "-ngl", "99", "-c", "2048", "-fa", "on",
        "-ctk", "q4_0", "-ctv", "q4_0", "-b", "64", "-ub", "64", "-t", "6",
        "-np", "1", "--no-warmup", "--host", "127.0.0.1", "--port", str(port),
        "--jinja", "--no-webui", "-ot", "token_embd.weight=CPU",
        "--spec-type", "draft-dflash", "-md", str(DRAFT), "-ngld", "99",
        "--spec-draft-n-max", str(nmax),
    ] + extra_flags

    logp = OUT.parent / f"step5_{name}.log"
    lf = open(logp, "w", encoding="utf-8", errors="replace")
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(BIN))
    res: dict = {"name": name, "nmax": nmax, "ze_tau": ze_tau, "runs": []}
    try:
        deadline = time.time() + 90.0
        while time.time() < deadline:
            if p.poll() is not None:
                raise RuntimeError(f"rc={p.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.5) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        break
            except Exception:
                time.sleep(0.25)
        res["boot_s"] = round(time.perf_counter() - t0, 2)
        vpeak = vram_mib()
        for pname, ptxt, needle in PROMPTS:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "messages": [{"role": "user", "content": ptxt}],
                    "max_tokens": 512, "temperature": 0.0, "seed": 42,
                    "chat_template_kwargs": {"reasoning_effort": "low", "enable_thinking": False},
                }).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                resp = json.loads(r.read())
            tm = resp.get("timings", {})
            txt = resp["choices"][0]["message"].get("content") or ""
            ok = exec_py(txt, needle)
            vpeak = max(vpeak, vram_mib())
            row = {
                "prompt": pname,
                "dec_tps": round(float(tm.get("predicted_per_second", 0)), 2),
                "n": tm.get("predicted_n", 0),
                "acc": tm.get("draft_n_accepted"),
                "gen": tm.get("draft_n"),
                "exec_ok": ok,
            }
            res["runs"].append(row)
        res["vram_peak_mib"] = vpeak
        r0, r1 = res["runs"]
        print(
            f"[{name:24s}] boot={res['boot_s']:4.1f}s VRAM={vpeak:4d} MiB | "
            f"SHA={r0['dec_tps']:6.2f} t/s ({'PASS' if r0['exec_ok'] else 'FAIL'} {r0['acc']}/{r0['gen']}) | "
            f"TB={r1['dec_tps']:6.2f} t/s ({'PASS' if r1['exec_ok'] else 'FAIL'} {r1['acc']}/{r1['gen']})",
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
        ("df309_n4_lean", 4, 0.0, []),
        ("df309_n7_lean", 7, 0.0, []),
        ("df309_n15_mmq", 15, 0.0, []),
        ("df309_n15_ze015", 15, 0.15, []),
        ("df309_n15_ze005", 15, 0.05, []),
        ("df309_n15_pmin035", 15, 0.0, ["--spec-draft-p-min", "0.35"]),
    ]
    out = [run_cfg(*c) for c in cfgs]
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SAVED", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
