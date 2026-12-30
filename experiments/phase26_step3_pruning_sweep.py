"""Phase 26 Step 3 — Live Layer/FFN Skip + Prune&Comp Quality & Speed Sweep on Muse-Glimmer."""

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
MODEL = ROOT / r"models\hf\AtomicChat__Muse-Glimmer-1.5-30B-Uncensored-GGUF\Muse-Glimmer-1.5-30B-Uncensored-AD-IQ2_V2.gguf"
DRAFT = ROOT / r"models\hf\AtomicChat__Muse-Glimmer-1.5-30B-Uncensored-GGUF\draft\Glimmer-1.5-30B-DFlash2-309MiB-stock-IQ2_XXS.gguf"
PROBE_JSON = ROOT / "results" / "phase26" / "probe" / "muse_probe_summary.json"
OUT = ROOT / "results" / "phase26" / "step3_live_pruning_sweep.json"

rows, _ = he18.ensure_canonical_dataset(ROOT / "results" / "phase18" / "humaneval_100.jsonl")
HE10 = rows[:10]

SHA_PROMPT = (
    "Haz un script limpio en Python para registrar y validar usuarios usando contraseñas "
    "con salt y SHA-256 (stdlib solamente) e incluye 3 asserts de prueba. Solo código."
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


def test_sha_exec(text: str) -> tuple[bool, str]:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    code = m.group(1) if m else text
    if "sha256" not in code.lower() or "assert" not in code.lower():
        return False, "missing sha256 or assert"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        p = Path(tf.name)
    try:
        r = subprocess.run([sys.executable, str(p)], capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            return True, "ok"
        return False, (r.stderr or r.stdout)[-200:].strip()
    except Exception as e:
        return False, str(e)
    finally:
        p.unlink(missing_ok=True)


def run_cfg(name: str, env_extra: dict[str, str], use_dflash: bool = False) -> dict:
    port = free_port()
    env = os.environ.copy()
    for k in list(env):
        if k.startswith("ANM_"):
            del env[k]
    env.update(env_extra)
    env["ANM_SPEC_GATE"] = "0"
    env["PATH"] = str(BIN) + os.pathsep + env.get("PATH", "")

    cmd = [
        str(SRV), "-m", str(MODEL), "-ngl", "99", "-c", "4096", "-fa", "on",
        "-ctk", "q8_0", "-ctv", "q8_0", "-b", "256", "-ub", "256", "-t", "6",
        "-np", "1", "--no-warmup", "--host", "127.0.0.1", "--port", str(port),
        "--jinja", "--no-webui", "-ot", "token_embd.weight=CPU",
    ]
    if use_dflash:
        cmd += ["--spec-type", "draft-dflash", "-md", str(DRAFT), "-ngld", "99", "--spec-draft-n-max", "6"]

    logp = OUT.parent / f"step3_{name}.log"
    lf = open(logp, "w", encoding="utf-8", errors="replace")
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(BIN))
    res: dict = {"name": name, "env": env_extra, "dflash": use_dflash}
    try:
        deadline = time.time() + 90.0
        ready = False
        while time.time() < deadline:
            if p.poll() is not None:
                raise RuntimeError(f"rc={p.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.5) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        ready = True
                        break
            except Exception:
                time.sleep(0.3)
        if not ready:
            raise TimeoutError("health timeout")

        r = post(port, {
            "messages": [{"role": "user", "content": SHA_PROMPT}],
            "max_tokens": 512, "temperature": 0.0, "seed": 42,
            "chat_template_kwargs": {"reasoning_effort": "low", "enable_thinking": False},
        })
        tm = r.get("timings", {})
        txt = r["choices"][0]["message"].get("content") or ""
        sha_ok, sha_msg = test_sha_exec(txt)
        res["sha_tps"] = round(float(tm.get("predicted_per_second", 0)), 2)
        res["sha_ok"] = sha_ok
        res["sha_msg"] = sha_msg

        passed, tot_n, tot_ms = 0, 0, 0.0
        for prob in HE10:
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
        res["he10_passed"] = passed
        res["he10_tps"] = round(tot_n * 1000.0 / max(1.0, tot_ms), 2)
        print(
            f"[{name:24s}] sha={res['sha_tps']:6.2f} tok/s (exec={'PASS' if sha_ok else 'FAIL'})  "
            f"HE10={passed:2d}/10  wdec={res['he10_tps']:6.2f} tok/s",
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
    probe = json.loads(PROBE_JSON.read_text(encoding="utf-8"))
    layers = probe["layers"]

    # Protect first 3 and last 3 layers (and global attention il%4==3 for full-layer skip)
    ffn_cands = [x for x in layers if 3 <= x["layer"] <= 48]
    ffn_cands.sort(key=lambda x: x["ffn_bi"])

    layer_cands_swa = [x for x in layers if 3 <= x["layer"] <= 48 and (x["layer"] % 4 != 3)]
    layer_cands_swa.sort(key=lambda x: x["bi"])

    layer_cands_all = [x for x in layers if 3 <= x["layer"] <= 48]
    layer_cands_all.sort(key=lambda x: x["bi"])

    results = []

    # 1. FFN-only skip sweep (keeps 100% of attention intact!)
    for k in [8, 14, 20, 26]:
        drop = sorted(x["layer"] for x in ffn_cands[:k])
        env_d = {"ANM_SKIP_FFN_LAYERS": ",".join(map(str, drop))}
        results.append(run_cfg(f"skip_ffn_{k}", env_d, use_dflash=False))

    # 2. Full-layer skip sweep (SWA layers only, preserving all 13 global attention layers)
    for k in [8, 14, 20]:
        picked = layer_cands_swa[:k]
        drop = sorted(x["layer"] for x in picked)
        scales = ",".join(f"{x['layer']}:{x['norm_ratio']:.4f}" for x in picked)
        results.append(run_cfg(
            f"skip_swa_L{k}_comp",
            {"ANM_SKIP_LAYERS": ",".join(map(str, drop)), "ANM_SKIP_SCALE": scales},
            use_dflash=False,
        ))

    # 3. Also test best FFN-skip + DFlash2 to verify DFlash2 stays compatible!
    best_ffn = max((r for r in results if r["name"].startswith("skip_ffn_") and r.get("he10_passed", 0) >= 8),
                   key=lambda r: r.get("he10_tps", 0), default=None)
    if best_ffn:
        results.append(run_cfg(best_ffn["name"] + "_dflash", best_ffn["env"], use_dflash=True))

    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SAVED", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
