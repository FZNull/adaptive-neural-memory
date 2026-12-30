"""Capture 1,024 coding SwiGLU activation vectors per layer (FP16) for Closed-Form Ridge FFN surgery."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "_llama_src" / "build" / "bin"
SRV = BIN / "llama-server.exe"
MODEL = ROOT / r"models\hf\AtomicChat__Muse-Glimmer-1.5-30B-Uncensored-GGUF\Muse-Glimmer-1.5-30B-Uncensored-AD-IQ2_V2.gguf"
OUT_DIR = ROOT / "results" / "phase26" / "ridge_calib"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PROMPTS = [
    "Escribe una clase Python completa con hashlib, hmac, sqlite3 para autenticar usuarios con salt aleatorio y rotación de tokens.",
    "Implementa un árbol B+ en memoria en Python con inserción, búsqueda por rango y borrado, sin dependencias externas.",
    "Write a Python asyncio TCP reverse proxy with connection pooling, graceful shutdown, and exponential backoff retries.",
    "Implementa un parser recursivo descendente en Python para expresiones matemáticas con variables, paréntesis y funciones.",
    "Write clean Python implementations of Tarjan SCC, topological sort, and Bellman-Ford shortest paths with type hints.",
    "Escribe una librería en Python para validar esquemas JSON (tipos, rangos, regex, objetos anidados) y reportar rutas de error.",
    "Implement a lock-free-style ring buffer and thread-safe priority job queue with worker pool in pure Python.",
    "Escribe utilidades CLI en Python con argparse, pathlib y subprocess para hacer backups incrementales con manifiesto SHA-256.",
]


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def main() -> int:
    port = free_port()
    env = os.environ.copy()
    for k in list(env):
        if k.startswith("ANM_"):
            del env[k]
    env["ANM_MUSE_PROBE"] = str(OUT_DIR)
    env["ANM_MUSE_DUMP_SWIGLU"] = "1024"
    env["PATH"] = str(BIN) + os.pathsep + env.get("PATH", "")

    cmd = [
        str(SRV), "-m", str(MODEL), "-ngl", "99", "-c", "4096", "-fa", "on",
        "-ctk", "q8_0", "-ctv", "q8_0", "-b", "256", "-ub", "256", "-t", "6",
        "-np", "1", "--no-warmup", "--host", "127.0.0.1", "--port", str(port),
        "--jinja", "--no-webui", "-ot", "token_embd.weight=CPU",
    ]
    lf = open(OUT_DIR / "capture.log", "w", encoding="utf-8", errors="replace")
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(BIN))
    try:
        for _ in range(120):
            if p.poll() is not None:
                raise RuntimeError(f"rc={p.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.5) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        break
            except Exception:
                time.sleep(0.3)
        print("Capture server ready; collecting 1024 coding tokens across 8 prompts...", flush=True)
        for i, txt in enumerate(PROMPTS):
            t0 = time.perf_counter()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "messages": [{"role": "user", "content": txt}],
                    "max_tokens": 110, "temperature": 0.0, "seed": 42,
                    "chat_template_kwargs": {"reasoning_effort": "low", "enable_thinking": False},
                }).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                resp = json.loads(r.read())
            tm = resp.get("timings", {})
            f0 = OUT_DIR / "swi_L00.f16"
            toks_so_far = (f0.stat().st_size // (19968 * 2)) if f0.exists() else 0
            print(f"  prompt {i+1}/8: n={tm.get('predicted_n')} wall={time.perf_counter()-t0:.1f}s  captured={toks_so_far}/1024", flush=True)
            if toks_so_far >= 1024:
                break
    finally:
        p.terminate()
        try:
            p.wait(timeout=8)
        except Exception:
            p.kill()
        lf.close()

    files = sorted(OUT_DIR.glob("swi_L*.f16"))
    print(f"Captured {len(files)} layer files; L00={files[0].stat().st_size/(1048576):.1f} MiB" if files else "NO FILES!")
    return 0 if len(files) == 52 else 1


if __name__ == "__main__":
    raise SystemExit(main())
