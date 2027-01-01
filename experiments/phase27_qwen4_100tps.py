"""Phase 27 — Push AtomicChat/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS to 100+ tok/s on RTX 4060 8 GB.

Combines ANM-v14 (GPU-native Protected Cache-Biased Routing on live g.dev.map, Online Adaptive
Speculation Cost Model Fit, HotSet, Parallel CPU+GPU in-graph MoE cache, and selector-CPU DFlash2)
and verifies real silicon throughput + live Python execution + HumanEval-20 Pass@1.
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
DF450 = ROOT / r"models\hf\AtomicChat__Qwen4-35B-A3B-Uncensored-GGUF\draft\dflash2-Qwen4-35B-A3B-Q4-K-Mixed.gguf"
DF229 = ROOT / r"models\hf\AtomicChat__Qwen4-35B-A3B-Uncensored-GGUF\draft\dflash-Qwen4-35B-A3B-Q4_K_M.gguf"
OUT = ROOT / "results" / "phase27" / "qwen4_100tps_sweep.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

rows, _ = he18.ensure_canonical_dataset(ROOT / "results" / "phase18" / "humaneval_100.jsonl")
HE20 = rows[:20]

SHA_PROMPT = (
    "Haz un script limpio en Python para registrar y validar usuarios usando contraseñas "
    "con salt y SHA-256 (stdlib solamente) e incluye 3 asserts de prueba. Solo código."
)
CODE_WARM_PROMPT = (
    "Write a complete, self-contained Python LRU+TTL cache class `TTLCache` using OrderedDict "
    "with get, put, purge_expired, and 5 unit test asserts. Output only Python code."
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
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    code = "\n\n".join(blocks) if blocks else text
    if needle.lower() not in code.lower() or "assert" not in code.lower():
        return False, "missing needle/assert"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        p = Path(tf.name)
    try:
        r = subprocess.run([sys.executable, str(p)], capture_output=True, text=True, timeout=10)
        return (r.returncode == 0), ("ok" if r.returncode == 0 else (r.stderr or r.stdout)[-160:].strip())
    except Exception as e:
        return False, str(e)
    finally:
        p.unlink(missing_ok=True)


def run_cfg(
    name: str,
    draft: Path | None,
    cache_mib: int,
    cpu_share: float,
    extra_env: dict[str, str],
    nmax: int = 7,
    p_min: float = 0.0,
    ot_embd: bool = True,
    run_he20: bool = True,
) -> dict:
    port = free_port()
    env = os.environ.copy()
    for k in list(env):
        if k.startswith("ANM_") or k.startswith("LLAMA_MOE_CACHE"):
            del env[k]
    env["ANM_SPEC_GATE"] = "0"
    env["LLAMA_MOE_CACHE_IN_GRAPH"] = "1"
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
    ]
    if ot_embd:
        cmd += ["-ot", r"token_embd\.weight=CPU"]
    if draft is not None:
        cmd += [
            "--spec-type", "draft-dflash", "-md", str(draft), "-ngld", "99",
            "--spec-draft-n-max", str(nmax), "--spec-draft-p-min", str(p_min),
            "-otd", r"selector_(successor|predecessor)\.weight=CPU",
        ]

    logp = OUT.parent / f"{name}.log"
    lf = open(logp, "w", encoding="utf-8", errors="replace")
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(BIN))
    res: dict = {
        "name": name, "draft": draft.name if draft else None,
        "cache_mib": cache_mib, "cpu_share": cpu_share, "env": extra_env,
        "nmax": nmax, "p_min": p_min,
    }
    try:
        deadline = time.time() + 180.0
        while time.time() < deadline:
            if p.poll() is not None:
                raise RuntimeError(f"rc={p.returncode}: " + logp.read_text(errors="replace")[-500:])
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.5) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        break
            except Exception:
                time.sleep(0.3)
        res["boot_s"] = round(time.perf_counter() - t0, 2)
        vpeak = vram_mib()

        # Warmup turn (fills MoE cache with real coding hot experts — mirrors warm session)
        for key, ptxt, needle in [
            ("warm_ttl", CODE_WARM_PROMPT, "TTLCache"),
            ("sha256",   SHA_PROMPT, "sha256"),
            ("sha256_2", SHA_PROMPT, "sha256"),
        ]:
            t1 = time.perf_counter()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "messages": [{"role": "user", "content": ptxt}],
                    "max_tokens": 768, "temperature": 0.0, "repeat_penalty": 1.05, "seed": 42,
                }).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                resp = json.loads(r.read())
            wall = round(time.perf_counter() - t1, 2)
            tm = resp.get("timings", {})
            txt = resp["choices"][0]["message"].get("content") or ""
            ok, emsg = exec_py(txt, needle)
            vpeak = max(vpeak, vram_mib())
            n_tok = int(tm.get("predicted_n") or 0)
            acc = tm.get("draft_n_accepted")
            gen = tm.get("draft_n")
            res[key] = {
                "dec_tps": round(float(tm.get("predicted_per_second") or 0.0), 2),
                "pp_tps": round(float(tm.get("prompt_per_second") or 0.0), 1),
                "n": n_tok, "acc": acc, "gen": gen, "wall_s": wall,
                "exec_ok": ok, "exec_msg": emsg,
            }

        if run_he20:
            passed, tot_n, tot_ms = 0, 0, 0.0
            peak_tps = 0.0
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
                    }).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=180) as r:
                    resp = json.loads(r.read())
                tm = resp.get("timings", {})
                tps = float(tm.get("predicted_per_second") or 0.0)
                if tps > peak_tps:
                    peak_tps = tps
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
                "peak_task_tps": round(peak_tps, 2),
                "wall_s": round(time.perf_counter() - ht0, 2),
                "tokens": tot_n,
            }

        res["vram_peak_mib"] = vpeak
        w, s1, s2 = res["warm_ttl"], res["sha256"], res["sha256_2"]
        hs = f" | HE20={res['he20']['passed']}/20 wdec={res['he20']['weighted_tps']:6.2f} peak={res['he20']['peak_task_tps']:6.2f} ({res['he20']['wall_s']}s)" if "he20" in res else ""
        print(
            f"[{name:28s}] VRAM={vpeak:4d} boot={res['boot_s']:4.1f}s | "
            f"TTL={w['dec_tps']:5.1f}({'P' if w['exec_ok'] else 'F'}) "
            f"SHA1={s1['dec_tps']:5.1f}({'P' if s1['exec_ok'] else 'F'}) "
            f"SHA2={s2['dec_tps']:5.1f}({'P' if s2['exec_ok'] else 'F'}){hs}",
            flush=True,
        )
    except Exception as e:
        res["error"] = str(e)
        print(f"[{name:28s}] ERROR: {e}", flush=True)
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
        run_cfg("0_stock_ingraph_exact",       None,  4850, 0.50, {}, run_he20=True),
        run_cfg("1_df450_exact_n7",            DF450, 4600, 0.50, {}, nmax=7, p_min=0.0, run_he20=True),
        run_cfg("2_df450_bias20_prot5",        DF450, 4600, 0.50, {"ANM_CACHE_BIAS": "0.20", "ANM_CACHE_PROT": "5"}, nmax=7, p_min=0.0, run_he20=True),
        run_cfg("3_df450_bias25_p5v3_fit",     DF450, 4600, 0.50, {"ANM_CACHE_BIAS": "0.25", "ANM_CACHE_PROT": "5", "ANM_CACHE_VERIFY_PROT": "3", "ANM_DFLASH_FIT": "1"}, nmax=7, p_min=0.0, run_he20=True),
        run_cfg("4_df450_bias35_p4v2_c80",     DF450, 4600, 0.80, {"ANM_CACHE_BIAS": "0.35", "ANM_CACHE_PROT": "4", "ANM_CACHE_VERIFY_PROT": "2"}, nmax=7, p_min=0.0, run_he20=True),
        run_cfg("5_df229_bias25_p5v3_c80",     DF229, 4750, 0.80, {"ANM_CACHE_BIAS": "0.25", "ANM_CACHE_PROT": "5", "ANM_CACHE_VERIFY_PROT": "3"}, nmax=7, p_min=0.0, run_he20=True),
    ]
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SAVED", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
