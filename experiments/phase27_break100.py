"""Phase 27 Step 4 — Break 100+ tok/s on Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS (RTX 4060 8 GB).

Uses our X-ray profile finding:
  - Unsplit dual=1 target step: 23.5 ms (2 splits!)
  - DFlash2-229 65K-vocab draft: 1.75 ms + 0.20 ms inject = 1.95 ms
  - Combined pure-GPU step: ~25.5 ms -> 110-140 tok/s at mean_len 2.9-3.6!
  - Previous bottleneck: ANM_UNSPLIT_EVERY=16 paid a 150ms refresh every 16 steps (+9.4 ms/step!).
Now tests ANM_UNSPLIT_EVERY=48/64/96/128 + ANM_HOTSET=1 + bias/nmax tuning + live Python execution!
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
BIN = ROOT / "bin" / "llama-cpp"
SRV = BIN / "llama-server.exe"
MODEL = ROOT / r"models\hf\AtomicChat__Qwen4-35B-A3B-Uncensored-GGUF\Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00001-of-00002.gguf"
DF229 = ROOT / r"models\hf\AtomicChat__Qwen4-35B-A3B-Uncensored-GGUF\draft\dflash-Qwen4-35B-A3B-Q4_K_M.gguf"
DF450 = ROOT / r"models\hf\AtomicChat__Qwen4-35B-A3B-Uncensored-GGUF\draft\dflash2-Qwen4-35B-A3B-Q4-K-Mixed.gguf"
OUT = ROOT / "results" / "phase27" / "break100.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

WARM_PROMPT = (
    "Write a concise Python LRU+TTL cache class `TTLCache` using OrderedDict "
    "with get, put, and 4 unit test asserts. Output only Python code, no explanations."
)
SHA_PROMPT = (
    "Haz un script conciso en Python para registrar y validar usuarios con salt y SHA-256 "
    "(solo stdlib, en memoria con dict) e incluye 3 asserts al final. Solo código Python, sin explicaciones."
)
TB_PROMPT = (
    "Implementa un rate limiter TokenBucket thread-safe en Python puro (solo stdlib) "
    "con métodos allow() y 3 asserts de prueba. Solo código Python, sin explicaciones."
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
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test_script.py"
        p.write_text(code, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, str(p)], cwd=td, capture_output=True, text=True, timeout=10)
            return (r.returncode == 0), ("ok" if r.returncode == 0 else (r.stderr or r.stdout)[-120:].strip())
        except Exception as e:
            return False, str(e)


def run_one(name: str, draft: Path, cache_mib: int, extra_env: dict[str, str], nmax: int = 4, otd_cpu: bool = False) -> dict:
    port = free_port()
    env = os.environ.copy()
    for k in list(env):
        if k.startswith("ANM_") or k.startswith("LLAMA_MOE_CACHE"):
            del env[k]
    env["ANM_SPEC_GATE"] = "0"
    env["ANM_CACHE_NO_EVICT_BATCH_GT"] = "16"
    env["ANM_ASYNC_CPU"] = "1"
    env["ANM_MAX_FILLS"] = "2"
    env["ANM_PROMOTE_CRF"] = "1.2"
    env["ANM_HOTSET"] = "1"
    env.update(extra_env)
    env["PATH"] = str(BIN) + os.pathsep + env.get("PATH", "")

    cmd = [
        str(SRV), "-m", str(MODEL),
        "-ngl", "99", "--cpu-moe",
        "--moe-cache-mib", str(cache_mib),
        "--moe-cache-cpu-share", "0.05",
        "-c", "4096", "-fa", "on", "-ctk", "q8_0", "-ctv", "q4_0",
        "-b", "64", "-ub", "64", "-t", "6", "-cram", "0",
        "-np", "1", "--no-warmup",
        "--host", "127.0.0.1", "--port", str(port),
        "--jinja", "--no-webui", "--reasoning-budget", "0",
        "-ot", r"token_embd\.weight=CPU",
        "--spec-type", "draft-dflash", "-md", str(draft), "-ngld", "99",
        "--spec-draft-n-max", str(nmax), "--spec-draft-p-min", "0.0",
    ]
    if otd_cpu:
        cmd += ["-otd", r"selector_(successor|predecessor)\.weight=CPU"]

    logp = OUT.parent / f"b100_{name}.log"
    lf = open(logp, "w", encoding="utf-8", errors="replace")
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(BIN))
    res: dict = {"name": name, "draft": draft.name, "cache_mib": cache_mib, "nmax": nmax, "env": extra_env}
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
            ("tb",       TB_PROMPT, "TokenBucket"),
            ("sha256_2", SHA_PROMPT, "sha256"),
        ]:
            t1 = time.perf_counter()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "messages": [{"role": "user", "content": ptxt}],
                    "max_tokens": 768, "temperature": 0.0, "repeat_penalty": 1.0, "seed": 42,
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
        w, s1, tb, s2 = res["warm_ttl"], res["sha256"], res["tb"], res["sha256_2"]
        print(
            f"[{name:24s}] VRAM={vpeak:4d} | "
            f"TTL={w['dec_tps']:5.1f}({'P' if w['exec_ok'] else 'F'}) "
            f"SHA1={s1['dec_tps']:5.1f}({'P' if s1['exec_ok'] else 'F'} {s1['mean_len']:.2f}@{s1['ms_step']:4.1f}ms) "
            f"TB={tb['dec_tps']:5.1f}({'P' if tb['exec_ok'] else 'F'} {tb['mean_len']:.2f}@{tb['ms_step']:4.1f}ms) "
            f"SHA2={s2['dec_tps']:5.1f}({'P' if s2['exec_ok'] else 'F'} {s2['mean_len']:.2f}@{s2['ms_step']:4.1f}ms)",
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
    # Seed HotSet on run 1 (warmup=24), then runs 2..7 load pre-warmed HotSet with warmup=0!
    results = [
        run_one("B1_u64_b30_p4v3_n4_seed", DF229, 4050, {"ANM_UNSPLIT_EVERY": "64",  "ANM_UNSPLIT_WARMUP": "24", "ANM_CACHE_BIAS": "0.30", "ANM_CACHE_PROT": "4", "ANM_CACHE_VERIFY_PROT": "3", "ANM_DFLASH_VOCAB_LIMIT": "65536"}, nmax=4),
        run_one("B2_u96_b30_p4v3_n4_hs",   DF229, 4050, {"ANM_UNSPLIT_EVERY": "96",  "ANM_UNSPLIT_WARMUP": "4",  "ANM_CACHE_BIAS": "0.30", "ANM_CACHE_PROT": "4", "ANM_CACHE_VERIFY_PROT": "3", "ANM_DFLASH_VOCAB_LIMIT": "65536"}, nmax=4),
        run_one("B3_u128_b35_p4v3_n4_hs",  DF229, 4050, {"ANM_UNSPLIT_EVERY": "128", "ANM_UNSPLIT_WARMUP": "4",  "ANM_CACHE_BIAS": "0.35", "ANM_CACHE_PROT": "4", "ANM_CACHE_VERIFY_PROT": "3", "ANM_DFLASH_VOCAB_LIMIT": "65536"}, nmax=4),
        run_one("B4_u96_b35_p4v3_n5_hs",   DF229, 4050, {"ANM_UNSPLIT_EVERY": "96",  "ANM_UNSPLIT_WARMUP": "4",  "ANM_CACHE_BIAS": "0.35", "ANM_CACHE_PROT": "4", "ANM_CACHE_VERIFY_PROT": "3", "ANM_DFLASH_VOCAB_LIMIT": "65536"}, nmax=5),
        run_one("B5_u96_b35_p4v3_n6_hs",   DF229, 4050, {"ANM_UNSPLIT_EVERY": "96",  "ANM_UNSPLIT_WARMUP": "4",  "ANM_CACHE_BIAS": "0.35", "ANM_CACHE_PROT": "4", "ANM_CACHE_VERIFY_PROT": "3", "ANM_DFLASH_VOCAB_LIMIT": "65536"}, nmax=6),
        run_one("B6_u96_b35_p4v3_n7_hs",   DF229, 4050, {"ANM_UNSPLIT_EVERY": "96",  "ANM_UNSPLIT_WARMUP": "4",  "ANM_CACHE_BIAS": "0.35", "ANM_CACHE_PROT": "4", "ANM_CACHE_VERIFY_PROT": "3", "ANM_DFLASH_VOCAB_LIMIT": "65536"}, nmax=7),
        run_one("B7_u96_b40_p4v2_n5_hs",   DF229, 4050, {"ANM_UNSPLIT_EVERY": "96",  "ANM_UNSPLIT_WARMUP": "4",  "ANM_CACHE_BIAS": "0.40", "ANM_CACHE_PROT": "4", "ANM_CACHE_VERIFY_PROT": "2", "ANM_DFLASH_VOCAB_LIMIT": "65536"}, nmax=5),
    ]
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SAVED", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
