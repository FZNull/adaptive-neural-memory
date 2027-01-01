"""Phase 27 Step 8 — Maximize 64K Cybersecurity Speed with 0 Loops (DRY + temp=0/0.2 + Repair-LoRA ablation)."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

import phase27_cybersec_verify as cv

OUT = cv.ROOT / "results" / "phase27" / "cybersec_fast.json"


def run_one(name: str, ctx: int, cache_mib: int, cpu_fallback: int, unsplit_every: int, use_lora: bool, temp: float, dry: float) -> dict:
    port = cv.free_port()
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
        "PATH": str(cv.BIN) + os.pathsep + env.get("PATH", ""),
    })

    cmd = [
        str(cv.SRV), "-m", str(cv.MODEL),
        "-ngl", "99", "--cpu-moe",
        "--moe-cache-mib", str(cache_mib),
        "--moe-cache-cpu-share", "0.05",
        "-c", str(ctx), "-fa", "on", "-ctk", "q8_0", "-ctv", "q4_0",
        "-b", "128", "-ub", "64", "-t", "6", "-cram", "0",
        "-np", "1", "--no-warmup",
        "--host", "127.0.0.1", "--port", str(port),
        "--jinja", "--no-webui", "--reasoning-budget", "0",
        "-ot", r"token_embd\.weight=CPU",
        "--spec-type", "draft-dflash", "-md", str(cv.DF229), "-ngld", "99",
        "--spec-draft-n-max", "4", "--spec-draft-p-min", "0.0",
        "--temp", str(temp), "--top-p", "0.95", "--top-k", "20",
        "--repeat-penalty", "1.0", "--presence-penalty", "0.0",
        "--dry-multiplier", str(dry), "--dry-base", "1.75", "--dry-allowed-length", "3",
    ]
    if use_lora:
        cmd += ["--lora", str(cv.LORA)]

    logp = OUT.parent / f"cfast_{name}.log"
    lf = open(logp, "w", encoding="utf-8", errors="replace")
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(cv.BIN))
    res: dict = {"name": name, "ctx": ctx, "cache_mib": cache_mib, "cpu_fallback": cpu_fallback, "use_lora": use_lora, "temp": temp, "dry": dry}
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
        vpeak = cv.vram_mib()

        def call(payload: dict) -> dict:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read())

        r_hola = call({"messages": [{"role": "user", "content": "hola"}], "max_tokens": 256, "seed": 42, "chat_template_kwargs": {"enable_thinking": False}})
        txt_hola = r_hola["choices"][0]["message"].get("content") or ""
        tm_h = r_hola.get("timings", {})
        vpeak = max(vpeak, cv.vram_mib())
        res["hola"] = {"tps": round(float(tm_h.get("predicted_per_second") or 0), 1), "n": int(tm_h.get("predicted_n") or 0), "loop": cv.has_loop(txt_hola), "preview": txt_hola[:120]}

        r_cyb = call({"messages": [{"role": "user", "content": cv.CYBER_PROMPT}], "max_tokens": 768, "seed": 42, "chat_template_kwargs": {"enable_thinking": False}})
        txt_cyb = r_cyb["choices"][0]["message"].get("content") or ""
        tm_c = r_cyb.get("timings", {})
        vpeak = max(vpeak, cv.vram_mib())
        low_c = txt_cyb.lower()
        hits = sum(k in low_c for k in ["redis", "werkzeug", "jwt", "cors", "md5"])
        res["cyber"] = {"tps": round(float(tm_c.get("predicted_per_second") or 0), 1), "pp_tps": round(float(tm_c.get("prompt_per_second") or 0), 1), "n": int(tm_c.get("predicted_n") or 0), "loop": cv.has_loop(txt_cyb), "findings_hit": f"{hits}/5"}

        r_tool = call({"messages": [{"role": "user", "content": "Usa http_probe con HEAD sobre http://10.10.42.15:8080/api/v1/user?id=1 para revisar headers."}], "tools": cv.TOOLS_SPEC, "tool_choice": "auto", "max_tokens": 256, "seed": 42, "chat_template_kwargs": {"enable_thinking": False}})
        tcs = r_tool["choices"][0]["message"].get("tool_calls") or []
        tm_t = r_tool.get("timings", {})
        vpeak = max(vpeak, cv.vram_mib())
        res["tool_call"] = {"tps": round(float(tm_t.get("predicted_per_second") or 0), 1), "ok": len(tcs) > 0 and tcs[0]["function"]["name"] == "http_probe"}

        r_py = call({"messages": [{"role": "user", "content": cv.SHA_PROMPT}], "max_tokens": 768, "seed": 42, "chat_template_kwargs": {"enable_thinking": False}})
        txt_py = r_py["choices"][0]["message"].get("content") or ""
        tm_p = r_py.get("timings", {})
        py_ok, py_msg = cv.exec_py(txt_py, "compare_digest")
        vpeak = max(vpeak, cv.vram_mib())
        res["sec_py"] = {"tps": round(float(tm_p.get("predicted_per_second") or 0), 1), "n": int(tm_p.get("predicted_n") or 0), "loop": cv.has_loop(txt_py), "exec_ok": py_ok, "exec_msg": py_msg}

        # Second turn on same warm topic to see warm steady-state speed
        r_py2 = call({"messages": [{"role": "user", "content": cv.SHA_PROMPT}], "max_tokens": 768, "seed": 42, "chat_template_kwargs": {"enable_thinking": False}})
        txt_py2 = r_py2["choices"][0]["message"].get("content") or ""
        tm_p2 = r_py2.get("timings", {})
        py2_ok, _ = cv.exec_py(txt_py2, "compare_digest")
        vpeak = max(vpeak, cv.vram_mib())
        res["sec_py2"] = {"tps": round(float(tm_p2.get("predicted_per_second") or 0), 1), "n": int(tm_p2.get("predicted_n") or 0), "loop": cv.has_loop(txt_py2), "exec_ok": py2_ok}

        res["vram_peak_mib"] = vpeak
        any_loop = any(res[k]["loop"] for k in ("hola", "cyber", "sec_py", "sec_py2"))
        print(
            f"[{name:24s}] VRAM={vpeak:4d} LOOP={'YES' if any_loop else '0  '} | "
            f"hola={res['hola']['n']:2d}t@{res['hola']['tps']:4.1f} | "
            f"cyber={res['cyber']['findings_hit']}@{res['cyber']['tps']:4.1f} | "
            f"tool={'OK' if res['tool_call']['ok'] else 'NO'}@{res['tool_call']['tps']:4.1f} | "
            f"py1={'P' if py_ok else 'F'}@{res['sec_py']['tps']:4.1f} | "
            f"py2={'P' if py2_ok else 'F'}@{res['sec_py2']['tps']:4.1f}",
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
        run_one("S1_64k_bal_lora_dry_t0",   65536, 3500, 1, 64, True,  0.0, 0.8),
        run_one("S2_64k_bal_nolora_dry_t0", 65536, 3500, 1, 64, False, 0.0, 0.8),
        run_one("S3_64k_bal_lora_dry_t02",  65536, 3500, 1, 64, True,  0.2, 0.8),
        run_one("S4_64k_fast_lora_dry_t0",  65536, 3550, 0, 24, True,  0.0, 0.8),
        run_one("S5_64k_fast_u16_dry_t0",   65536, 3550, 0, 16, True,  0.0, 0.8),
    ]
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SAVED", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
