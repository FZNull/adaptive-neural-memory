"""Phase 27 — Fast scientific ablation sweep for Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS on RTX 4060 8 GB."""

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
BIN = ROOT / "bin" / "llama-cpp"
SRV = BIN / "llama-server.exe"
MODEL = ROOT / r"models\hf\AtomicChat__Qwen4-35B-A3B-Uncensored-GGUF\Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00001-of-00002.gguf"
DF450 = ROOT / r"models\hf\AtomicChat__Qwen4-35B-A3B-Uncensored-GGUF\draft\dflash2-Qwen4-35B-A3B-Q4-K-Mixed.gguf"
DF229 = ROOT / r"models\hf\AtomicChat__Qwen4-35B-A3B-Uncensored-GGUF\draft\dflash-Qwen4-35B-A3B-Q4_K_M.gguf"
OUT = ROOT / "results" / "phase27" / "ablation.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

WARM_PROMPT = (
    "Write a concise Python LRU+TTL cache class `TTLCache` using OrderedDict "
    "with get, put, and 4 unit test asserts. Output only Python code, no explanations."
)
SHA_PROMPT = (
    "Haz un script conciso en Python para registrar y validar usuarios con salt y SHA-256 "
    "(solo stdlib) e incluye 3 asserts al final. Solo código Python, sin explicaciones."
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
        return False, f"missing needle/assert (len={len(text)})"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        p = Path(tf.name)
    try:
        r = subprocess.run([sys.executable, str(p)], capture_output=True, text=True, timeout=10)
        return (r.returncode == 0), ("ok" if r.returncode == 0 else (r.stderr or r.stdout)[-120:].strip())
    except Exception as e:
        return False, str(e)
    finally:
        p.unlink(missing_ok=True)


def run_one(
    name: str,
    draft: Path | None,
    cache_mib: int,
    cpu_share: float,
    extra_env: dict[str, str],
    nmax: int = 7,
    p_min: float = 0.0,
    rp: float = 1.0,
    ctk: str = "q8_0",
    ctv: str = "q4_0",
) -> dict:
    port = free_port()
    env = os.environ.copy()
    for k in list(env):
        if k.startswith("ANM_") or k.startswith("LLAMA_MOE_CACHE"):
            del env[k]
    env["ANM_SPEC_GATE"] = "0"
    env["ANM_CACHE_NO_EVICT_BATCH_GT"] = "16"
    env.update(extra_env)
    env["PATH"] = str(BIN) + os.pathsep + env.get("PATH", "")

    cmd = [
        str(SRV), "-m", str(MODEL),
        "-ngl", "99", "--cpu-moe",
        "--moe-cache-mib", str(cache_mib),
        "--moe-cache-cpu-share", f"{cpu_share:.2f}",
        "-c", "4096", "-fa", "on", "-ctk", ctk, "-ctv", ctv,
        "-b", "64", "-ub", "64", "-t", "6", "-cram", "0",
        "-np", "1", "--no-warmup",
        "--host", "127.0.0.1", "--port", str(port),
        "--jinja", "--no-webui", "--reasoning-budget", "0",
        "-ot", r"token_embd\.weight=CPU",
    ]
    if draft is not None:
        cmd += [
            "--spec-type", "draft-dflash", "-md", str(draft), "-ngld", "99",
            "--spec-draft-n-max", str(nmax), "--spec-draft-p-min", str(p_min),
            "-otd", r"selector_(successor|predecessor)\.weight=CPU",
        ]

    logp = OUT.parent / f"abl_{name}.log"
    lf = open(logp, "w", encoding="utf-8", errors="replace")
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(BIN))
    res: dict = {"name": name, "draft": draft.name if draft else None, "cache_mib": cache_mib, "cpu_share": cpu_share, "env": extra_env, "nmax": nmax}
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

        for key, ptxt, needle in [
            ("warm_ttl", WARM_PROMPT, "TTLCache"),
            ("sha256",   SHA_PROMPT, "sha256"),
            ("sha256_2", SHA_PROMPT, "sha256"),
        ]:
            t1 = time.perf_counter()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "messages": [{"role": "user", "content": ptxt}],
                    "max_tokens": 1024, "temperature": 0.0, "repeat_penalty": rp, "seed": 42,
                    "chat_template_kwargs": {"enable_thinking": False},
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
            ms = float(tm.get("predicted_ms") or 0.0)
            acc = int(tm.get("draft_n_accepted") or 0)
            gen = int(tm.get("draft_n") or 0)
            steps = max(1, n_tok - acc)
            res[key] = {
                "dec_tps": round(float(tm.get("predicted_per_second") or 0.0), 2),
                "ms_step": round(ms / steps, 1),
                "mean_len": round(n_tok / steps, 2),
                "acc_pct": round(100.0 * acc / gen, 1) if gen > 0 else 0.0,
                "n": n_tok, "acc": acc, "gen": gen, "wall_s": wall,
                "exec_ok": ok, "exec_msg": emsg,
            }
        res["vram_peak_mib"] = vpeak
        w, s1, s2 = res["warm_ttl"], res["sha256"], res["sha256_2"]
        print(
            f"[{name:24s}] VRAM={vpeak:4d} | "
            f"TTL={w['dec_tps']:5.1f}({'P' if w['exec_ok'] else 'F'} {w['mean_len']:.2f}@{w['ms_step']:5.1f}ms) | "
            f"SHA1={s1['dec_tps']:5.1f}({'P' if s1['exec_ok'] else 'F'} {s1['mean_len']:.2f}@{s1['ms_step']:5.1f}ms) | "
            f"SHA2={s2['dec_tps']:5.1f}({'P' if s2['exec_ok'] else 'F'} {s2['mean_len']:.2f}@{s2['ms_step']:5.1f}ms)",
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
        time.sleep(0.4)
    return res


def main() -> int:
    results = [
        run_one("A0_stock_async_cpu",   None,  4400, 0.50, {"ANM_ASYNC_CPU": "1"}),
        run_one("A1_df450_exact_rp1",   DF450, 4150, 0.50, {}, nmax=7),
        run_one("A2_df229_exact_rp1",   DF229, 4250, 0.50, {}, nmax=7),
        run_one("A3_df450_async_lazy",  DF450, 4150, 0.05, {"ANM_ASYNC_CPU": "1", "ANM_MAX_FILLS": "1", "ANM_PROMOTE_CRF": "1.5", "ANM_DFLASH_VOCAB_LIMIT": "65536"}, nmax=7),
        run_one("A4_df450_bias20_p5",   DF450, 4150, 0.05, {"ANM_ASYNC_CPU": "1", "ANM_MAX_FILLS": "1", "ANM_PROMOTE_CRF": "1.5", "ANM_DFLASH_VOCAB_LIMIT": "65536", "ANM_CACHE_BIAS": "0.20", "ANM_CACHE_PROT": "5"}, nmax=7),
        run_one("A5_df450_bias30_p4v2", DF450, 4150, 0.05, {"ANM_ASYNC_CPU": "1", "ANM_MAX_FILLS": "1", "ANM_PROMOTE_CRF": "1.5", "ANM_DFLASH_VOCAB_LIMIT": "65536", "ANM_CACHE_BIAS": "0.30", "ANM_CACHE_PROT": "4", "ANM_CACHE_VERIFY_PROT": "2"}, nmax=7),
        run_one("A6_df450_b30_p4v2_n4", DF450, 4150, 0.05, {"ANM_ASYNC_CPU": "1", "ANM_MAX_FILLS": "1", "ANM_PROMOTE_CRF": "1.5", "ANM_DFLASH_VOCAB_LIMIT": "65536", "ANM_CACHE_BIAS": "0.30", "ANM_CACHE_PROT": "4", "ANM_CACHE_VERIFY_PROT": "2"}, nmax=4),
        run_one("A7_df450_b50_p3v2_f0", DF450, 4150, 0.05, {"ANM_ASYNC_CPU": "1", "ANM_MAX_FILLS": "0", "ANM_PROMOTE_CRF": "2.0", "ANM_DFLASH_VOCAB_LIMIT": "65536", "ANM_CACHE_BIAS": "0.50", "ANM_CACHE_PROT": "3", "ANM_CACHE_VERIFY_PROT": "2", "ANM_DFLASH_FIT": "1"}, nmax=7),
    ]
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SAVED", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
