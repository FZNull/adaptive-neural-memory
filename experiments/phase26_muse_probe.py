"""Phase 26 Step 2 — Profile Muse-Glimmer-1.5-30B's 52 layers and 52x19,968 SwiGLU neurons on coding."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "_llama_src" / "build" / "bin"
SRV = BIN / "llama-server.exe"
MODEL = ROOT / r"models\hf\AtomicChat__Muse-Glimmer-1.5-30B-Uncensored-GGUF\Muse-Glimmer-1.5-30B-Uncensored-AD-IQ2_V2.gguf"
OUT_DIR = ROOT / "results" / "phase26" / "probe"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CODING_PROMPTS = [
    "Haz un script en Python para registrar y validar usuarios usando salt y SHA-256 con hashlib, secrets y hmac.compare_digest.",
    "Implementa un LRU cache O(1) con TTL en Python usando OrderedDict y explica cada método.",
    "Escribe un servidor HTTP asíncrono en Python con asyncio y validación JSON para una API REST de tareas.",
    "Implementa el algoritmo de Dijkstra y A* en Python con heapq para grafos ponderados, incluyendo tests unitarios.",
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
    env["PATH"] = str(BIN) + os.pathsep + env.get("PATH", "")

    cmd = [
        str(SRV), "-m", str(MODEL), "-ngl", "99", "-c", "4096", "-fa", "on",
        "-ctk", "q8_0", "-ctv", "q8_0", "-b", "256", "-ub", "256", "-t", "6",
        "-np", "1", "--no-warmup", "--host", "127.0.0.1", "--port", str(port),
        "--jinja", "--no-webui",
    ]
    logp = OUT_DIR / "probe_srv.log"
    lf = open(logp, "w", encoding="utf-8", errors="replace")
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(BIN))
    try:
        for _ in range(120):
            if p.poll() is not None:
                raise RuntimeError(f"exited rc={p.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        break
            except Exception:
                time.sleep(0.3)
        print("Probe server ready; running 4 coding prompts...", flush=True)
        for i, txt in enumerate(CODING_PROMPTS):
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "messages": [{"role": "user", "content": txt}],
                    "max_tokens": 160,
                    "temperature": 0.0,
                    "seed": 42,
                    "chat_template_kwargs": {"reasoning_effort": "low", "enable_thinking": False},
                }).encode(),
                headers={"Content-Type": "application/json"},
            )
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=180) as r:
                resp = json.loads(r.read())
            tm = resp.get("timings", {})
            print(f"  prompt {i+1}: n={tm.get('predicted_n')} wall={time.perf_counter()-t0:.1f}s", flush=True)
    finally:
        # Clean SIGINT/terminate so atexit dumps JSON + f64 cleanly
        p.terminate()
        try:
            p.wait(timeout=10)
        except Exception:
            p.kill()
        lf.close()

    # Wait briefly if needed and analyze dumped summary + ffn_sq
    sp = OUT_DIR / "muse_probe_summary.json"
    bp = OUT_DIR / "muse_probe_ffn_sq.f64"
    if not sp.exists():
        print("ERROR: probe summary was not written! Check atexit / signal handling.")
        return 1
    data = json.loads(sp.read_text(encoding="utf-8"))
    layers = data["layers"]
    n_layer, n_ff = data["n_layer"], data["n_ff"]
    sq = np.fromfile(bp, dtype=np.float64).reshape(n_layer, n_ff)

    print("\n=== LOWEST BLOCK-INFLUENCE LAYERS (most prunable) ===")
    by_bi = sorted(layers, key=lambda x: x["bi"])
    for x in by_bi[:18]:
        print(f"  L{x['layer']:02d}  BI={x['bi']:.4f}  FFN_BI={x['ffn_bi']:.4f}  norm_ratio={x['norm_ratio']:.4f}  sp<0.1={x['sp_010']*100:5.1f}%  top25E={x['top25_energy']*100:5.1f}%  top50E={x['top50_energy']*100:5.1f}%")

    print("\n=== GLOBAL STATIC CODING NEURON CONCENTRATION (across all coding tokens) ===")
    for keep_frac in [0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60]:
        k = int(n_ff * keep_frac)
        e_list = []
        for l in range(n_layer):
            row = np.sort(sq[l])[::-1]
            tot = row.sum() + 1e-12
            e_list.append(row[:k].sum() / tot)
        print(f"  Keep top {int(keep_frac*100):2d}% static FFN neurons ({k:5d}/{n_ff}): avg energy={np.mean(e_list)*100:5.2f}% (min={np.min(e_list)*100:5.2f}%, max={np.max(e_list)*100:5.2f}%)")

    print("\n=== DYNAMIC PER-TOKEN SPARSITY (TEAL) ===")
    print(f"  Avg |act| < 0.05: {np.mean([x['sp_005'] for x in layers])*100:.1f}%")
    print(f"  Avg |act| < 0.10: {np.mean([x['sp_010'] for x in layers])*100:.1f}%")
    print(f"  Avg |act| < 0.20: {np.mean([x['sp_020'] for x in layers])*100:.1f}%")
    print(f"  Avg |act| < 0.50: {np.mean([x['sp_050'] for x in layers])*100:.1f}%")
    print(f"  Avg dynamic top-25% neuron energy: {np.mean([x['top25_energy'] for x in layers])*100:.1f}%")
    print(f"  Avg dynamic top-50% neuron energy: {np.mean([x['top50_energy'] for x in layers])*100:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
