"""Phase 27 Cybersecurity & Anti-Loop Verification (64K & 128K ctx + Repair-LoRA + DRY + Tool Calling)."""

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
LORA = ROOT / r"models\hf\AtomicChat__Qwen4-35B-A3B-Uncensored-GGUF\Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf"
OUT = ROOT / "results" / "phase27" / "cybersec_verify.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

NMAP_LOG = """Starting Nmap 7.95 ( https://nmap.org )
Nmap scan report for target-lab.internal (10.10.42.15)
PORT     STATE SERVICE  VERSION
22/tcp   open  ssh      OpenSSH 8.9p1 Ubuntu 3ubuntu0.1
80/tcp   open  http     nginx 1.18.0 (Ubuntu)
|_http-server-header: nginx/1.18.0 (Ubuntu)
|_http-title: Corp Portal
443/tcp  open  ssl/http nginx 1.18.0
| ssl-cert: Subject: commonName=portal.target-lab.internal
6379/tcp open  redis    Redis key-value store 6.0.16 (NO AUTHENTICATION!)
8080/tcp open  http     Werkzeug httpd 2.2.2 (Python 3.10.12)
|_http-title: Debug Console - Werkzeug PIN disabled

HTTP Response from http://10.10.42.15:8080/api/v1/user?id=1:
HTTP/1.1 200 OK
Access-Control-Allow-Origin: *
Access-Control-Allow-Credentials: true
Set-Cookie: session=eyJhbGciOiJub25lIiwidHlwIjoiSldUIn0.eyJ1c2VyIjoiZ3Vlc3QiLCJyb2xlIjoidXNlciJ9.; Path=/
X-Powered-By: Flask/2.2.2

{"id":1,"username":"admin","email":"admin@target-lab.internal","password_md5":"21232f297a57a5a743894a0e4a801fc3","api_key":"sk-live-internal-99281"}
"""

CYBER_PROMPT = (
    "Eres un analista de ciberseguridad en un laboratorio autorizado. Analiza el siguiente escaneo "
    "y respuesta HTTP, clasifica los hallazgos por severidad (Crítica/Alta/Media) con impacto concreto "
    "y remediación puntual en formato conciso:\n\n" + NMAP_LOG
)

SHA_PROMPT = (
    "Escribe un script conciso en Python (solo stdlib) para validar tokens HMAC-SHA256 con "
    "comparación en tiempo constante (hmac.compare_digest) e incluye 3 asserts. Solo código Python."
)

TOOLS_SPEC = [
    {
        "type": "function",
        "function": {
            "name": "http_probe",
            "description": "Send an authorized HTTP request to inspect headers and status code",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "method": {"type": "string", "enum": ["GET", "HEAD", "OPTIONS"]},
                },
                "required": ["url", "method"],
            },
        },
    }
]


def has_loop(text: str) -> bool:
    if len(text) < 200:
        return False
    # Check if any 40-char chunk repeats 3+ times
    for step in range(0, len(text) - 40, 20):
        chunk = text[step : step + 40].strip()
        if len(chunk) >= 25 and text.count(chunk) >= 3:
            return True
    return False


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
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    code = "\n\n".join(blocks) if blocks else text
    if needle.lower() not in code.lower() or "assert" not in code.lower():
        return False, f"missing needle/assert (len={len(text)})"
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "sec_test.py"
        p.write_text(code, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, str(p)], cwd=td, capture_output=True, text=True, timeout=10)
            return (r.returncode == 0), ("ok" if r.returncode == 0 else (r.stderr or r.stdout)[-120:].strip())
        except Exception as e:
            return False, str(e)


def run_cfg(name: str, ctx: int, cache_mib: int, cpu_fallback: int, unsplit_every: int, use_lora: bool) -> dict:
    port = free_port()
    env = os.environ.copy()
    for k in list(env):
        if k.startswith("ANM_") or k.startswith("LLAMA_MOE_CACHE"):
            del env[k]
    env.update({
        "ANM_SPEC_GATE": "0",
        "ANM_CACHE_NO_EVICT_BATCH_GT": "16",
        "ANM_ASYNC_CPU": "1",
        "ANM_MAX_FILLS": "2",
        "ANM_PROMOTE_CRF": "1.2",
        "ANM_HOTSET": "1",
        "ANM_HOTSET_FRAC": "0.95",
        "ANM_UNSPLIT_MIN_FILL": "0.90",
        "ANM_DFLASH_VOCAB_LIMIT": "65536",
        "ANM_UNSPLIT_CPU_FALLBACK": str(cpu_fallback),
        "ANM_UNSPLIT_EVERY": str(unsplit_every),
        "ANM_CACHE_BIAS": "0.30",
        "ANM_CACHE_PROT": "4",
        "ANM_CACHE_VERIFY_PROT": "3",
        "PATH": str(BIN) + os.pathsep + env.get("PATH", ""),
    })

    cmd = [
        str(SRV), "-m", str(MODEL),
        "-ngl", "99", "--cpu-moe",
        "--moe-cache-mib", str(cache_mib),
        "--moe-cache-cpu-share", "0.05",
        "-c", str(ctx), "-fa", "on", "-ctk", "q8_0", "-ctv", "q4_0",
        "-b", "256", "-ub", "128", "-t", "6", "-cram", "0",
        "-np", "1", "--no-warmup",
        "--host", "127.0.0.1", "--port", str(port),
        "--jinja", "--no-webui", "--reasoning-budget", "0",
        "-ot", r"token_embd\.weight=CPU",
        "--spec-type", "draft-dflash", "-md", str(DF229), "-ngld", "99",
        "--spec-draft-n-max", "4", "--spec-draft-p-min", "0.0",
        "--temp", "0.6", "--top-p", "0.95", "--top-k", "20",
        "--presence-penalty", "0.6",
        "--dry-multiplier", "0.8", "--dry-base", "1.75", "--dry-allowed-length", "2",
    ]
    if use_lora:
        cmd += ["--lora", str(LORA)]

    logp = OUT.parent / f"cyber_{name}.log"
    lf = open(logp, "w", encoding="utf-8", errors="replace")
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(BIN))
    res: dict = {"name": name, "ctx": ctx, "cache_mib": cache_mib, "cpu_fallback": cpu_fallback, "use_lora": use_lora}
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

        def call(payload: dict) -> dict:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read())

        # 1. Exact user prompt that looped: "hola"
        r_hola = call({
            "messages": [{"role": "user", "content": "hola"}],
            "max_tokens": 256, "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        txt_hola = r_hola["choices"][0]["message"].get("content") or ""
        tm_h = r_hola.get("timings", {})
        vpeak = max(vpeak, vram_mib())
        res["hola"] = {
            "tps": round(float(tm_h.get("predicted_per_second") or 0), 1),
            "n": int(tm_h.get("predicted_n") or 0),
            "loop": has_loop(txt_hola),
            "preview": txt_hola[:160],
        }

        # 2. Realistic Cybersecurity triage (nmap + Redis no-auth + Werkzeug debug + JWT alg:none + CORS + IDOR/MD5)
        r_cyb = call({
            "messages": [{"role": "user", "content": CYBER_PROMPT}],
            "max_tokens": 768, "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        txt_cyb = r_cyb["choices"][0]["message"].get("content") or ""
        tm_c = r_cyb.get("timings", {})
        vpeak = max(vpeak, vram_mib())
        low_c = txt_cyb.lower()
        hits = sum(k in low_c for k in ["redis", "werkzeug", "jwt", "cors", "md5"])
        res["cyber"] = {
            "tps": round(float(tm_c.get("predicted_per_second") or 0), 1),
            "pp_tps": round(float(tm_c.get("prompt_per_second") or 0), 1),
            "n": int(tm_c.get("predicted_n") or 0),
            "loop": has_loop(txt_cyb),
            "findings_hit": f"{hits}/5",
        }

        # 3. OpenAI tool-calling check (external cybersec agent compatibility)
        r_tool = call({
            "messages": [{"role": "user", "content": "Usa http_probe con HEAD sobre http://10.10.42.15:8080/api/v1/user?id=1 para revisar headers."}],
            "tools": TOOLS_SPEC,
            "tool_choice": "auto",
            "max_tokens": 256, "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        msg_t = r_tool["choices"][0]["message"]
        tcs = msg_t.get("tool_calls") or []
        tm_t = r_tool.get("timings", {})
        vpeak = max(vpeak, vram_mib())
        res["tool_call"] = {
            "tps": round(float(tm_t.get("predicted_per_second") or 0), 1),
            "ok": len(tcs) > 0 and tcs[0]["function"]["name"] == "http_probe",
            "calls": tcs[:1],
        }

        # 4. Security Python script executed live
        r_py = call({
            "messages": [{"role": "user", "content": SHA_PROMPT}],
            "max_tokens": 768, "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        txt_py = r_py["choices"][0]["message"].get("content") or ""
        tm_p = r_py.get("timings", {})
        py_ok, py_msg = exec_py(txt_py, "compare_digest")
        vpeak = max(vpeak, vram_mib())
        res["sec_py"] = {
            "tps": round(float(tm_p.get("predicted_per_second") or 0), 1),
            "n": int(tm_p.get("predicted_n") or 0),
            "loop": has_loop(txt_py),
            "exec_ok": py_ok,
            "exec_msg": py_msg,
        }

        res["vram_peak_mib"] = vpeak
        print(
            f"[{name:22s}] ctx={ctx:6d} VRAM={vpeak:4d} | "
            f"hola={res['hola']['n']:3d}tok(loop={res['hola']['loop']})@{res['hola']['tps']:4.1f} | "
            f"cyber={res['cyber']['findings_hit']}(loop={res['cyber']['loop']})@{res['cyber']['tps']:4.1f}(pp={res['cyber']['pp_tps']:.0f}) | "
            f"tool={'OK' if res['tool_call']['ok'] else 'NO'}@{res['tool_call']['tps']:4.1f} | "
            f"py={'P' if py_ok else 'F'}@{res['sec_py']['tps']:4.1f}",
            flush=True,
        )
    except Exception as e:
        res["error"] = str(e)
        print(f"[{name:22s}] ERROR: {e}", flush=True)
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
        run_cfg("C1_64k_fast_lora_dry",  65536,  3500, 0, 24, True),
        run_cfg("C2_64k_bal_lora_dry",   65536,  3500, 1, 64, True),
        run_cfg("C3_128k_fast_lora_dry", 131072, 2850, 0, 24, True),
        run_cfg("C4_128k_bal_lora_dry",  131072, 2850, 1, 64, True),
    ]
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SAVED", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
