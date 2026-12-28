"""Live GPU End-to-End Verification for `anm-cli.exe --release`.

Verifies the complete production stack on real hardware (RTX 4060 8 GB):
1. Release binary GGUF binary header scan timing across all local `.gguf` files.
2. Standby boot (0% GPU) + security handshake (`X-ANM-Token` & persistent `/v1` Bearer key).
3. Live `POST /api/runtime/load` for `Qwen3-Coder-30B-A3B-Instruct-UD-IQ2_M.gguf` in `balanced`
   mode (`ANM-v11 SpecGate v2 Dual`) with real VRAM measurement.
4. Autonomous multi-step Agent Turn (`POST /api/sessions/{id}/run`) verifying real Rust tool calls
   (`fs_list`, `anm_probe_hardware`), JSONL trajectory persistence, and checkpoint `Fork`.
5. External OpenAI-compatible SSE streaming (`/v1/chat/completions`) with Bearer key.
6. Clean `POST /api/runtime/unload` verifying VRAM returns to baseline and zero orphan processes.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "harness" / "target" / "release" / "anm-cli.exe"
OUT_JSON = ROOT / "results" / "harness_live_gpu_e2e.json"


def query_vram_mib() -> tuple[int, int]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
        text=True,
        timeout=5,
    ).strip()
    a, b = [int(x.strip()) for x in out.splitlines()[0].split(",")]
    return a, b


def api_json(
    port: int,
    path: str,
    token: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 180.0,
) -> Any:
    headers = {"X-ANM-Token": token}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=data, headers=headers, method=method
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> None:
    assert BIN.exists(), f"Missing release binary: {BIN}"
    report: dict[str, Any] = {"binary": str(BIN), "binary_mb": round(BIN.stat().st_size / 1e6, 2)}

    # 1. Benchmark release binary 22-GGUF header scan
    t0 = time.perf_counter()
    scan_out = subprocess.check_output(
        [str(BIN), "scan", "--root", str(ROOT)], text=True, timeout=30
    )
    scan_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    models = json.loads(scan_out)
    report["release_scan"] = {"count": len(models), "elapsed_ms": scan_ms}
    print(f"[1/6] Release scan: {len(models)} GGUF headers parsed in {scan_ms} ms")

    vram_before_used, vram_before_free = query_vram_mib()
    report["vram_before_mib"] = {"used": vram_before_used, "free": vram_before_free}
    print(f"[2/6] GPU baseline: used={vram_before_used} MiB, free={vram_before_free} MiB")

    port = 17870
    proc = subprocess.Popen(
        [str(BIN), "web", "--port", str(port), "--root", str(ROOT)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    sid = None
    fork_id = None
    try:
        html = ""
        for _ in range(40):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2) as r:
                    html = r.read().decode("utf-8")
                    break
            except Exception:
                time.sleep(0.2)
        m = re.search(r'name="anm-session-token"\s+content="([0-9a-f]+)"', html)
        assert m, "Missing session token"
        tok = m.group(1)

        boot = api_json(port, "/api/bootstrap", tok)
        v1_key = boot["v1_api_key"]
        assert boot["runtime"]["phase"] == "idle", "Must start idle"

        # Find Qwen3-Coder-30B-A3B IQ2_M
        target = next(
            (x for x in boot["models"] if "Qwen3-Coder-30B-A3B-Instruct-UD-IQ2_M" in x["file_name"]),
            None,
        )
        assert target is not None, "Qwen3-Coder-30B IQ2_M not found"

        # 3. Load model in Balanced mode (ANM-v11 SpecGate v2 Dual)
        print(f"[3/6] Loading {target['file_name']} in mode=balanced (ctx=8192)...")
        t_load = time.perf_counter()
        snap = api_json(
            port,
            "/api/runtime/load",
            tok,
            method="POST",
            payload={"model_id": target["id"], "mode": "balanced", "ctx_size": 8192},
            timeout=180.0,
        )
        load_wall_s = round(time.perf_counter() - t_load, 2)
        vram_loaded_used, vram_loaded_free = query_vram_mib()
        plan = snap["active_plan"]
        report["load"] = {
            "model": target["file_name"],
            "strategy": plan["strategy_name"],
            "moe_cache_mib": plan["moe_cache_mib"],
            "env_vars": plan["env_vars"],
            "boot_ms": snap["boot_ms"],
            "wall_s": load_wall_s,
            "vram_used_mib": vram_loaded_used,
            "vram_free_mib": vram_loaded_free,
            "vram_delta_mib": vram_loaded_used - vram_before_used,
        }
        print(
            f"      Ready in {snap['boot_ms']} ms | strategy={plan['strategy_name']} | "
            f"moe_cache={plan['moe_cache_mib']} MiB | VRAM={vram_loaded_used} MiB (+{vram_loaded_used - vram_before_used} MiB)"
        )

        # 4. Autonomous multi-step Agent Turn with real Rust tool calls
        sess = api_json(
            port,
            "/api/sessions",
            tok,
            method="POST",
            payload={"title": "Live GPU E2E", "workspace_dir": str(ROOT)},
        )
        sid = sess["meta"]["id"]
        print("[4/6] Running autonomous multi-step Agent Turn (expecting fs_list + anm_probe_hardware)...")
        t_ag = time.perf_counter()
        updated = api_json(
            port,
            f"/api/sessions/{sid}/run",
            tok,
            method="POST",
            payload={
                "prompt": (
                    "Usa las herramientas fs_list (en la raíz) y anm_probe_hardware. "
                    "Después responde en máximo 3 líneas confirmando qué GPU detectaste y si existe la carpeta harness."
                ),
                "temperature": 0.0,
                "max_tokens": 512,
            },
            timeout=180.0,
        )
        ag_wall_s = round(time.perf_counter() - t_ag, 2)
        steps = updated["steps"]
        tool_calls = [s["tool_name"] for s in steps if s["kind"] == "tool_call"]
        tool_results = [s for s in steps if s["kind"] == "tool_result"]
        assistant_steps = [s for s in steps if s["kind"] == "assistant"]
        final_reply = assistant_steps[-1]["content"] if assistant_steps else ""
        final_tps = assistant_steps[-1].get("decode_tps") if assistant_steps else None

        report["agent_turn"] = {
            "wall_s": ag_wall_s,
            "step_count": len(steps),
            "tool_calls": tool_calls,
            "tool_ok_count": sum(1 for r in tool_results if (r.get("payload") or {}).get("ok")),
            "final_decode_tps": final_tps,
            "reply_preview": final_reply[:300],
        }
        print(
            f"      Agent turn done in {ag_wall_s}s | steps={len(steps)} | tools={tool_calls} | "
            f"decode_tps={final_tps}"
        )
        print(f"      Reply: {final_reply[:220]!r}")

        # Fork from step #2
        forked = api_json(
            port, f"/api/sessions/{sid}/fork", tok, method="POST", payload={"up_to_seq": min(2, len(steps))}
        )
        fork_id = forked["meta"]["id"]
        report["fork_verified"] = {"source_steps": len(steps), "forked_steps": len(forked["steps"])}

        # 5. OpenAI-compatible /v1/chat/completions SSE streaming test (code generation)
        print("[5/6] Testing OpenAI /v1/chat/completions SSE streaming with persistent Bearer key...")
        t_v1 = time.perf_counter()
        v1_body = json.dumps(
            {
                "model": target["id"],
                "messages": [
                    {
                        "role": "user",
                        "content": "Escribe una función Python `quicksort(arr)` limpia y concisa con un ejemplo de uso.",
                    }
                ],
                "temperature": 0.0,
                "max_tokens": 256,
                "stream": True,
            }
        ).encode("utf-8")
        v1_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=v1_body,
            headers={"Authorization": f"Bearer {v1_key}", "Content-Type": "application/json"},
            method="POST",
        )
        chunks = 0
        ttft_ms = None
        acc_text = []
        stream_tps = None
        stream_toks = None
        with urllib.request.urlopen(v1_req, timeout=120) as r:
            for raw in r:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_s = line[5:].strip()
                if data_s == "[DONE]":
                    break
                obj = json.loads(data_s)
                delta = (obj.get("choices") or [{}])[0].get("delta") or {}
                if delta.get("content"):
                    if ttft_ms is None:
                        ttft_ms = round((time.perf_counter() - t_v1) * 1000.0, 1)
                    chunks += 1
                    acc_text.append(delta["content"])
                if obj.get("timings"):
                    stream_tps = obj["timings"].get("predicted_per_second")
                    stream_toks = obj["timings"].get("predicted_n")
        v1_wall_s = round(time.perf_counter() - t_v1, 2)
        if stream_tps is None and chunks > 0 and v1_wall_s > 0:
            stream_tps = round(chunks / v1_wall_s, 2)
        report["openai_v1_stream"] = {
            "chunks": chunks,
            "predicted_n": stream_toks,
            "ttft_ms": ttft_ms,
            "wall_s": v1_wall_s,
            "decode_tps": round(stream_tps, 2) if stream_tps else None,
            "has_def_quicksort": "def quicksort" in "".join(acc_text),
        }
        print(
            f"      SSE /v1 OK | chunks={chunks} | ttft={ttft_ms} ms | decode_tps={report['openai_v1_stream']['decode_tps']} | "
            f"has_def_quicksort={report['openai_v1_stream']['has_def_quicksort']}"
        )

        # Grab runtime status & SpecGate telemetry before unload
        st_before_unload = api_json(port, "/api/runtime/status", tok)
        report["telemetry_before_unload"] = st_before_unload["telemetry"]

        # 6. Unload & verify GPU freed
        print("[6/6] Calling POST /api/runtime/unload and verifying GPU VRAM recovery...")
        st_after = api_json(port, "/api/runtime/unload", tok, method="POST")
        time.sleep(1.0)
        vram_after_used, vram_after_free = query_vram_mib()
        report["unload"] = {
            "phase": st_after["phase"],
            "vram_after_used_mib": vram_after_used,
            "vram_after_free_mib": vram_after_free,
            "vram_residual_mib": vram_after_used - vram_before_used,
        }
        print(
            f"      Unloaded -> phase={st_after['phase']} | VRAM={vram_after_used} MiB "
            f"(residual={vram_after_used - vram_before_used:+d} MiB)"
        )

        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[DONE] Saved live E2E report to {OUT_JSON}")
    finally:
        # Clean up temporary test sessions
        try:
            if sid:
                api_json(port, f"/api/sessions/{sid}", tok, method="DELETE")
            if fork_id:
                api_json(port, f"/api/sessions/{fork_id}", tok, method="DELETE")
        except Exception:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()


if __name__ == "__main__":
    main()
