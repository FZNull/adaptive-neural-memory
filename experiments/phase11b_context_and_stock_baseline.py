"""Phase 11B-Pre Benchmark — Stock Vanilla ("Como corre originalmente en tu PC") vs ANM High-Context (16K / 24K / 32K).

Measures apples-to-apples on the EXACT same 6 pure probes (`P1-P6`, 0 shortcuts) + real filled long-context
needle retrieval (10K / 16K / 22K tokens) on RTX 4060 8 GB + Ryzen 5 5500 + 16 GB DDR4-3200:
- Part A (Stock / Vanilla defaults on this PC, ZERO ANM optimizations):
  1. Qwen3-30B-A3B Ollama-style layer split (`-ngl 20`, FP16 KV, 8K ctx, no hot-cache, no priming, Top-8)
  2. Qwen3-30B-A3B stock `--cpu-moe` (FP16 KV, 8K ctx, no hot-cache, no priming, Top-8)
  3. Qwen3-Coder-30B Ollama-style layer split (`-ngl 20`, FP16 KV, 8K ctx, no DFlash, no hot-cache, Top-8)
  4. Qwen3.5-9B vanilla (`-ngl 99`, FP16 KV, 8K ctx, no DFlash2)
- Part B (ANM High-Context Scaling in 8 GB VRAM with real filled context needle test):
  1. Qwen3-30B-A3B at 16K (`c=5000`), 24K (`c=4700`), and 32K (`c=4400`) with `Q4_0` KV + Top-6 + Priming
  2. Qwen3-Coder-30B at 24K (`c=4400`) and 32K (`c=4000`) with `Q4_0` KV + Top-6 + Gated DFlash (`p=0.55`, `ub=64`)
  3. Qwen3.5-9B Hybrid DeltaNet + DFlash2 at 32K (`Q4_0` KV)
"""

from __future__ import annotations

import json
import socket
import subprocess
import tempfile
import time
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import Any

from anm.core.backend import UniversalEngine, query_vram_mib
from anm.core.registry import ModelProfile, discover_models
from anm.core.sandbox import PersistentSandbox
from experiments.phase10_extreme_moe import SPEED_PROBES_30B, _check_pure_answer


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _build_needle_prompt(target_tokens: int) -> tuple[str, str]:
    """Build a realistic technical log/code haystack of ~target_tokens with a unique needle at ~15% depth."""
    needle = "OMEGA-7492-RTX4060"
    chunk = (
        "Registro de sistema ANM-Telemetry: bloque de métricas PCIe 3.0 x8, ancho de banda efectivo 11.4 GB/s, "
        "latencia de página DDR4-3200 single-channel 74 ns, atención FlashAttention activa, caché KV cuantizada, "
        "estado del scheduler estable sin derrame WDDM en memoria compartida de Windows. "
    )
    # ~96 tokens per Spanish technical chunk -> target_tokens / 96 chunks (leaves generous margin inside ctx_size)
    n_chunks = max(12, target_tokens // 96)
    insert_at = max(2, n_chunks // 6)
    parts = []
    for i in range(n_chunks):
        if i == insert_at:
            parts.append(f"[DOC-{i:04d}] CLAVE SECRETA VERIFICADA DEL PROYECTO: {needle} (confirmada por auditoría).\n")
        else:
            parts.append(f"[DOC-{i:04d}] {chunk}\n")
    haystack = "".join(parts)
    prompt = (
        f"Lee cuidadosamente el siguiente registro técnico largo y extrae EXACTAMENTE la 'CLAVE SECRETA VERIFICADA DEL PROYECTO' "
        f"que aparece en uno de los documentos. Responde SOLO con la clave exacta y el número de documento [DOC-XXXX].\n\n{haystack}"
    )
    return prompt, needle


def _eval_via_raw_server(
    label: str,
    server_bin: Path,
    cmd_args: list[str],
    sb: PersistentSandbox,
    max_tokens: int = 512,
) -> dict[str, Any]:
    """Launch vanilla stock llama-server directly (exact consumer PC defaults without ANM tweaks)."""
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    cmd = [str(server_bin), "--host", "127.0.0.1", "--port", str(port), "--no-ui", *cmd_args]
    tmp = tempfile.NamedTemporaryFile(mode="w", prefix="anm_stock_", suffix=".log", delete=False, encoding="utf-8")
    log_path = Path(tmp.name)
    proc = None
    try:
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, stdout=tmp, stderr=subprocess.STDOUT, text=True)
        deadline = time.perf_counter() + 120.0
        while time.perf_counter() < deadline:
            if proc.poll() is not None:
                tmp.flush()
                err = log_path.read_text(encoding="utf-8", errors="replace")[-1000:]
                return {"label": label, "status": "error", "error": f"rc={proc.returncode}: {err}"}
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=2) as r:
                    if r.status == 200 and json.loads(r.read()).get("status") == "ok":
                        break
            except Exception:
                time.sleep(0.25)
        else:
            return {"label": label, "status": "error", "error": "startup timeout"}

        startup_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        vram_mib = query_vram_mib()
        rows = []
        passed = 0
        tot_wall = 0.0
        for pid, prompt in SPEED_PROBES_30B:
            payload = {
                "messages": [
                    {"role": "system", "content": "You are an exact, concise senior engineer. Follow instructions strictly."},
                    {"role": "user", "content": prompt},
                ],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "seed": 42,
                "stream": False,
            }
            req = urllib.request.Request(
                f"{base_url}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            tp = time.perf_counter()
            with urllib.request.urlopen(req, timeout=300) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            wall_ms = round((time.perf_counter() - tp) * 1000.0, 1)
            text = (obj.get("choices") or [{}])[0].get("message", {}).get("content", "") or ""
            tim = obj.get("timings") or {}
            tps = round(float(tim.get("predicted_per_second", 0.0)), 2)
            ttft_ms = round(float(tim.get("prompt_ms", 0.0)), 1)
            toks = int(tim.get("predicted_n", 0))
            ok = _check_pure_answer(pid, text, sb)
            if ok:
                passed += 1
            tot_wall += wall_ms
            rows.append({"pid": pid, "ok": ok, "tokens": toks, "tps": tps, "ttft_ms": ttft_ms, "wall_ms": wall_ms})

        vram_peak = max(vram_mib, query_vram_mib())
        code_tps = [r["tps"] for r in rows[:3] if r["tps"] > 0]
        prose_tps = [r["tps"] for r in rows[3:] if r["tps"] > 0]
        all_tps = [r["tps"] for r in rows if r["tps"] > 0]
        return {
            "label": label,
            "status": "ok",
            "startup_ms": startup_ms,
            "vram_mib": vram_peak,
            "free_vram_mib": max(0, 8188 - vram_peak),
            "pure_score": f"{passed}/{len(SPEED_PROBES_30B)}",
            "pure_pct": round(100.0 * passed / len(SPEED_PROBES_30B), 1),
            "avg_tps": round(sum(all_tps) / max(len(all_tps), 1), 2),
            "code_avg_tps": round(sum(code_tps) / max(len(code_tps), 1), 2),
            "prose_avg_tps": round(sum(prose_tps) / max(len(prose_tps), 1), 2),
            "peak_tps": round(max(all_tps, default=0.0), 2),
            "turn1_tps": rows[0]["tps"],
            "turn1_ttft_ms": rows[0]["ttft_ms"],
            "total_wall_s": round(tot_wall / 1000.0, 2),
            "probes": rows,
        }
    except Exception as exc:
        return {"label": label, "status": "error", "error": str(exc)[:600]}
    finally:
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=3)
                except Exception:
                    pass
        try:
            tmp.close()
            log_path.unlink(missing_ok=True)
        except Exception:
            pass


def _eval_anm_context_profile(
    label: str,
    server_bin: Path,
    profile: ModelProfile,
    sb: PersistentSandbox,
    needle_tokens: int,
    max_tokens: int = 512,
) -> dict[str, Any]:
    """Evaluate ANM profile at high ctx_size on 6 pure probes + real filled long-context needle test."""
    try:
        with UniversalEngine(server_bin, profile) as eng:
            rows = []
            passed = 0
            tot_wall = 0.0
            tot_dn, tot_da = 0, 0
            for pid, prompt in SPEED_PROBES_30B:
                res = eng.chat_complete(
                    [
                        {"role": "system", "content": "You are an exact, concise senior engineer. Follow instructions strictly."},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=max_tokens,
                    temperature=0.0,
                    enable_thinking=False if profile.supports_thinking_toggle else None,
                    logprobs=False,
                )
                ok = _check_pure_answer(pid, res.text, sb)
                if ok:
                    passed += 1
                tot_wall += res.wall_ms
                tot_dn += res.draft_n
                tot_da += res.draft_accepted
                rows.append(
                    {
                        "pid": pid,
                        "ok": ok,
                        "tokens": res.predicted_tokens,
                        "tps": res.decode_tps,
                        "ttft_ms": res.ttft_ms,
                        "wall_ms": res.wall_ms,
                    }
                )

            # Real deep-context filled needle test!
            nprompt, needle = _build_needle_prompt(needle_tokens)
            nres = eng.chat_complete(
                [
                    {"role": "system", "content": "Eres un asistente técnico preciso. Responde solo con el dato exacto solicitado."},
                    {"role": "user", "content": nprompt},
                ],
                max_tokens=96,
                temperature=0.0,
                enable_thinking=False if profile.supports_thinking_toggle else None,
                logprobs=False,
            )
            needle_ok = needle in nres.text
            vram_peak = max(eng.vram_used_mib, query_vram_mib())
            code_tps = [r["tps"] for r in rows[:3] if r["tps"] > 0]
            prose_tps = [r["tps"] for r in rows[3:] if r["tps"] > 0]
            all_tps = [r["tps"] for r in rows if r["tps"] > 0]
            return {
                "label": label,
                "status": "ok",
                "ctx_size": profile.ctx_size,
                "moe_cache_mib": profile.moe_cache_mib,
                "startup_ms": eng.startup_ms,
                "warmup_ms": eng.warmup_ms,
                "vram_mib": vram_peak,
                "free_vram_mib": max(0, 8188 - vram_peak),
                "pure_score": f"{passed}/{len(SPEED_PROBES_30B)}",
                "pure_pct": round(100.0 * passed / len(SPEED_PROBES_30B), 1),
                "avg_tps": round(sum(all_tps) / max(len(all_tps), 1), 2),
                "code_avg_tps": round(sum(code_tps) / max(len(code_tps), 1), 2),
                "prose_avg_tps": round(sum(prose_tps) / max(len(prose_tps), 1), 2),
                "peak_tps": round(max(all_tps, default=0.0), 2),
                "turn1_tps": rows[0]["tps"],
                "turn1_ttft_ms": rows[0]["ttft_ms"],
                "total_wall_s": round(tot_wall / 1000.0, 2),
                "draft_acc_pct": round(100.0 * tot_da / tot_dn, 1) if tot_dn > 0 else None,
                "needle_test": {
                    "target_tokens": needle_tokens,
                    "actual_prompt_tokens": nres.prompt_tokens,
                    "needle_ok": needle_ok,
                    "prefill_ttft_ms": nres.ttft_ms,
                    "decode_tps": nres.decode_tps,
                    "answer_preview": nres.text[:140],
                },
                "probes": rows,
            }
    except Exception as exc:
        return {"label": label, "status": "error", "error": str(exc)[:600]}


def main() -> None:
    import sys

    only_missing = "--only-missing" in sys.argv
    root = Path(__file__).resolve().parent.parent
    server_bin = root / "bin" / "llama-cpp" / "llama-server.exe"
    out_path = root / "results" / "phase11" / "phase11b_context_and_stock.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    profs = discover_models(root)
    q30 = profs["qwen3_30b_moe"]
    coder = profs["qwen3_coder_30b"]
    q35 = profs["qwen35_9b"]
    sb = PersistentSandbox(timeout_s=5.0)
    results: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if (only_missing and out_path.exists()) else {}

    try:
        if not only_missing or "part_a_stock_pc_baselines" not in results:
            print("=== PART A: STOCK VANILLA BASELINES (Como corre originalmente en tu PC sin ANM) ===", flush=True)
            stock_runs = [
                (
                    "Stock_OllamaSplit_Qwen3_30B_ngl20",
                    ["-m", str(q30.model_path), "-ngl", "20", "-c", "8192", "-t", "6"],
                ),
                (
                    "Stock_CpuMoe_Qwen3_30B_noCache",
                    ["-m", str(q30.model_path), "-ngl", "99", "--cpu-moe", "-c", "8192", "-t", "6"],
                ),
                (
                    "Stock_OllamaSplit_Coder30B_ngl20",
                    ["-m", str(coder.model_path), "-ngl", "20", "-c", "8192", "-t", "6"],
                ),
                (
                    "Stock_Vanilla_Qwen35_9B_noDFlash2",
                    ["-m", str(q35.model_path), "-ngl", "99", "-c", "8192", "-t", "6"],
                ),
            ]
            part_a = []
            for lbl, args in stock_runs:
                r = _eval_via_raw_server(lbl, server_bin, args, sb, max_tokens=512)
                part_a.append(r)
                print(
                    f"  [{lbl}] status={r.get('status')} avg={r.get('avg_tps')} code={r.get('code_avg_tps')} "
                    f"prose={r.get('prose_avg_tps')} peak={r.get('peak_tps')} vram={r.get('vram_mib')}MiB "
                    f"score={r.get('pure_score')} wall={r.get('total_wall_s')}s",
                    flush=True,
                )
            results["part_a_stock_pc_baselines"] = part_a

        print("\n=== PART B: ANM HIGH-CONTEXT SCALING (16K / 24K / 32K Native VRAM + Filled Needle) ===", flush=True)
        existing_b = {x.get("label"): x for x in results.get("part_b_anm_high_context", []) if x.get("status") == "ok"}
        ctx_runs = [
            ("ANM_Qwen3_30B_16K_c5000_K6", replace(q30, ctx_size=16384, moe_cache_mib=5000), 12000),
            ("ANM_Qwen3_30B_24K_c4700_K6", replace(q30, ctx_size=24576, moe_cache_mib=4700), 20000),
            ("ANM_Qwen3_30B_32K_c4400_K6", replace(q30, ctx_size=32768, moe_cache_mib=4400), 26000),
            ("ANM_Coder30B_24K_c4400_K6_DFlash_p055", replace(coder, ctx_size=24576, moe_cache_mib=4400, draft_p_min=0.55, draft_n_ubatch=64), 20000),
            ("ANM_Coder30B_32K_c4000_K6_DFlash_p055", replace(coder, ctx_size=32768, moe_cache_mib=4000, draft_p_min=0.55, draft_n_ubatch=64), 26000),
            ("ANM_Qwen35_9B_32K_DFlash2", replace(q35, ctx_size=32768), 26000),
        ]
        part_b = []
        for lbl, prof, ntok in ctx_runs:
            if only_missing and lbl in existing_b:
                part_b.append(existing_b[lbl])
                print(f"  [{lbl}] CACHED OK", flush=True)
                continue
            r = _eval_anm_context_profile(lbl, server_bin, prof, sb, needle_tokens=ntok, max_tokens=512)
            part_b.append(r)
            nt = r.get("needle_test") or {}
            print(
                f"  [{lbl}] status={r.get('status')} ctx={prof.ctx_size} avg={r.get('avg_tps')} "
                f"code={r.get('code_avg_tps')} prose={r.get('prose_avg_tps')} peak={r.get('peak_tps')} "
                f"vram={r.get('vram_mib')}MiB score={r.get('pure_score')} "
                f"needle({nt.get('actual_prompt_tokens')}tok)={nt.get('needle_ok')}@{nt.get('decode_tps')}t/s",
                flush=True,
            )
        results["part_b_anm_high_context"] = part_b

        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved -> {out_path}", flush=True)
    finally:
        sb.close()


if __name__ == "__main__":
    main()
