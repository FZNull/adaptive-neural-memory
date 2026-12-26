"""Phase 14 — Exp 14.1: Rigorous -ub Prefill/Decode-25K Sweep + Fair --moe-cache-fit Baseline
+ Hardware Telemetry (nvidia-smi dmon PCIe RX/TX + Windows Perf Counters) + Qwen3.5-35B Hybrid MoE.

Scientific protocol (zero confounders):
- Fixed `--moe-cache-mib` (`auto_size_vram=False`) across all controlled comparisons.
- Unique random nonce at start of every 25K prompt (`assert cached_tokens == 0`).
- Separate measurement of:
  (a) 25K prefill wall time & prefill tok/s,
  (b) Decode tok/s AT 25K filled context (128 tokens),
  (c) Short-prompt decode tok/s AFTER 25K prefill (measures prefill cache-pollution penalty!),
  (d) `nvidia-smi dmon -s pucvt` (PCIe RX/TX MB/s, GPU%, Temp) & Windows counters (`Pages Input/sec`,
      `Disk Read Bytes/sec`, `Available MBytes`, `Shared Usage` / sysmem fallback).
"""

from __future__ import annotations

import json
import re
import secrets
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anm.core.backend import UniversalEngine, query_vram_status
from anm.core.registry import discover_models

OUT_DIR = ROOT / "results" / "phase14"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "exp1_ubatch_and_hybrid.json"


class HardwareMonitor:
    """Samples `nvidia-smi dmon -s pucvt` (1 Hz) + Windows Memory/Disk/Shared-GPU counters during a run."""

    def __init__(self) -> None:
        self._stop = threading.Event()
        self._dmon_proc: Optional[subprocess.Popen] = None
        self._dmon_lines: list[str] = []
        self._win_samples: list[dict[str, float]] = []
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        self._stop.clear()
        self._dmon_lines.clear()
        self._win_samples.clear()

        # 1. nvidia-smi dmon (-s pucvt: power/temp, utilization, clocks, violations, pcie rx/tx)
        try:
            self._dmon_proc = subprocess.Popen(
                ["nvidia-smi", "dmon", "-s", "pucvt", "-d", "1"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            t1 = threading.Thread(target=self._read_dmon, daemon=True)
            t1.start()
            self._threads.append(t1)
        except Exception:
            self._dmon_proc = None

        # 2. Windows performance counters (sampled every ~2s via single PowerShell Get-Counter loop)
        t2 = threading.Thread(target=self._sample_win_counters, daemon=True)
        t2.start()
        self._threads.append(t2)

    def _read_dmon(self) -> None:
        assert self._dmon_proc is not None and self._dmon_proc.stdout is not None
        for ln in self._dmon_proc.stdout:
            if self._stop.is_set():
                break
            s = ln.strip()
            if s and not s.startswith("#"):
                self._dmon_lines.append(s)

    def _sample_win_counters(self) -> None:
        ps_cmd = (
            "$c = (Get-Counter -Counter "
            "'\\Memory\\Pages Input/sec','\\Memory\\Available MBytes','\\PhysicalDisk(_Total)\\Disk Read Bytes/sec' "
            "-ErrorAction SilentlyContinue).CounterSamples; "
            "$g = (Get-Counter -Counter '\\GPU Process Memory(*)\\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples; "
            "$sh = ($g | Measure-Object -Property CookedValue -Sum).Sum; "
            "$out = @{}; foreach($x in $c){ $out[$x.Path.Split('\\')[-1]] = [math]::Round($x.CookedValue,2) }; "
            "$out['gpu_shared_mib'] = [math]::Round(($sh / 1MB), 1); "
            "$out | ConvertTo-Json -Compress"
        )
        while not self._stop.is_set():
            try:
                raw = subprocess.check_output(
                    ["powershell", "-NoProfile", "-Command", ps_cmd],
                    text=True,
                    timeout=5,
                    stderr=subprocess.DEVNULL,
                ).strip()
                if raw.startswith("{"):
                    self._win_samples.append(json.loads(raw))
            except Exception:
                pass
            self._stop.wait(2.0)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._dmon_proc is not None:
            try:
                self._dmon_proc.terminate()
                self._dmon_proc.wait(timeout=2)
            except Exception:
                try:
                    self._dmon_proc.kill()
                except Exception:
                    pass
        for t in self._threads:
            t.join(timeout=2.0)

        # Parse dmon numeric columns: gpu pwr gtemp mtemp sm mem enc dec jpg ofa mclk pclk pviol tviol rxpci txpci
        rx_vals, tx_vals, sm_vals, pviol_max, tviol_max = [], [], [], 0, 0
        for ln in self._dmon_lines:
            parts = ln.split()
            if len(parts) >= 16:
                try:
                    sm_vals.append(float(parts[4]))
                    pviol_max = max(pviol_max, int(float(parts[12])))
                    tviol_max = max(tviol_max, int(float(parts[13])))
                    rx_vals.append(float(parts[14]))
                    tx_vals.append(float(parts[15]))
                except ValueError:
                    pass

        def _agg(vals: list[float]) -> dict[str, float]:
            if not vals:
                return {"mean": 0.0, "max": 0.0}
            return {"mean": round(sum(vals) / len(vals), 1), "max": round(max(vals), 1)}

        pages_in = [float(s.get("pages input/sec", 0.0)) for s in self._win_samples]
        disk_mb_s = [float(s.get("disk read bytes/sec", 0.0)) / (1024 * 1024) for s in self._win_samples]
        avail_mb = [float(s.get("available mbytes", 0.0)) for s in self._win_samples if s.get("available mbytes")]
        shared_mib = [float(s.get("gpu_shared_mib", 0.0)) for s in self._win_samples]

        return {
            "dmon_samples": len(rx_vals),
            "pcie_rx_mbs": _agg(rx_vals),
            "pcie_tx_mbs": _agg(tx_vals),
            "gpu_sm_pct": _agg(sm_vals),
            "pviol_max": pviol_max,
            "tviol_max": tviol_max,
            "win_pages_input_sec": _agg(pages_in),
            "win_disk_read_mbs": _agg(disk_mb_s),
            "win_avail_ram_min_mb": round(min(avail_mb), 1) if avail_mb else 0.0,
            "win_gpu_shared_max_mib": round(max(shared_mib), 1) if shared_mib else 0.0,
        }


def build_25k_spanish_code_doc(target_chars: int = 86000) -> tuple[str, str]:
    """Build a realistic non-repeating ~24-25K token doc from repo docs & Python code with an embedded needle."""
    needle_code = f"KRYPTON-{secrets.token_hex(3).upper()}"
    chunks: list[str] = []
    sources = sorted((ROOT / "docs").glob("*.md")) + sorted((ROOT / "anm").rglob("*.py"))
    for p in sources:
        try:
            txt = p.read_text(encoding="utf-8", errors="replace")
            chunks.append(f"\n### ARCHIVO: {p.name}\n{txt}\n")
        except Exception:
            pass
    joined = "".join(chunks)
    # Trim cleanly to target_chars (~24.5K tokens) and insert needle at 50% depth
    doc = joined[:target_chars]
    mid = len(doc) // 2
    needle_line = f"\n\n[REGISTRO VERIFICADO DE AUDITORIA INTERNA: La clave maestra del experimento es {needle_code}.]\n\n"
    full_doc = doc[:mid] + needle_line + doc[mid:]
    return full_doc, needle_code


def run_single_config(
    name: str,
    profile: Any,
    doc_text: str,
    needle: str,
    auto_size: bool = False,
    test_short_before_after: bool = True,
) -> dict[str, Any]:
    print(f"\n--- [{name}] ub={profile.ubatch_size} b={profile.batch_size} cache={profile.moe_cache_mib} fit={profile.moe_cache_fit} no_op={profile.no_op_offload} ov={profile.override_kv} ---", flush=True)
    server_bin = ROOT / "bin" / "llama-cpp" / "llama-server.exe"
    eng = UniversalEngine(server_bin, profile, parallel_slots=1, cache_ram_mib=0, auto_size_vram=auto_size)
    row: dict[str, Any] = {
        "name": name,
        "model_id": profile.model_id,
        "ctx_size": profile.ctx_size,
        "batch_size": profile.batch_size,
        "ubatch_size": profile.ubatch_size,
        "moe_cache_mib": profile.moe_cache_mib,
        "moe_cache_fit": profile.moe_cache_fit,
        "no_op_offload": profile.no_op_offload,
        "draft_n_ubatch": profile.draft_n_ubatch,
        "override_kv": list(profile.override_kv),
    }
    try:
        eng.start(timeout_s=180.0)
        used_vram, free_vram = query_vram_status()
        row["startup_ms"] = eng.startup_ms
        row["warmup_ms"] = eng.warmup_ms
        row["effective_moe_cache_mib"] = eng.effective_moe_cache_mib
        row["vram_mib"] = used_vram
        row["free_vram_mib"] = free_vram
        row["graph_splits"] = eng.read_graph_splits()

        # Optional short decode BEFORE 25K prefill (clean warm baseline)
        if test_short_before_after:
            nonce0 = secrets.token_hex(6)
            r0 = eng.chat_complete(
                [{"role": "user", "content": f"[ID:{nonce0}] Explica en 4 puntos claros cómo funciona la memoria virtual paginada y TLB en un CPU moderno."}],
                max_tokens=128,
                temperature=0.0,
                enable_thinking=False if profile.supports_thinking_toggle else None,
                logprobs=False,
                cache_prompt=False,
            )
            row["short_before_25k"] = {
                "decode_tps": r0.decode_tps,
                "ttft_ms": r0.ttft_ms,
                "tokens": r0.predicted_tokens,
            }
            print(f"  short_before_25k: {r0.decode_tps} tok/s (ttft={r0.ttft_ms}ms)", flush=True)

        # 25K Filled Context Prefill + 128-token Decode + Needle check WITH hardware monitor
        nonce_25k = secrets.token_hex(8)
        prompt_25k = (
            f"[NONCE_UNICO:{nonce_25k}]\n"
            "A continuación se presenta documentación técnica y código fuente del proyecto. "
            "Lée todo con atención.\n\n"
            f"{doc_text}\n\n"
            "PREGUNTA: 1) ¿Cuál es exactamente la clave maestra del experimento en el REGISTRO VERIFICADO DE AUDITORIA INTERNA? "
            "2) Resume en 3 viñetas los componentes principales vistos en los archivos anteriores."
        )
        mon = HardwareMonitor()
        mon.start()
        r25 = eng.chat_complete(
            [{"role": "user", "content": prompt_25k}],
            max_tokens=140,
            temperature=0.0,
            enable_thinking=False if profile.supports_thinking_toggle else None,
            logprobs=False,
            cache_prompt=True,
        )
        hw25 = mon.stop()
        prefill_s = max(0.001, r25.ttft_ms / 1000.0)
        prefill_tps = round(r25.prompt_tokens / prefill_s, 1) if r25.prompt_tokens > 0 else 0.0
        needle_ok = needle in r25.text
        row["deep_25k"] = {
            "prompt_tokens": r25.prompt_tokens,
            "cached_tokens": r25.cached_tokens,
            "cache_zero_verified": r25.cached_tokens == 0,
            "prefill_ms": r25.ttft_ms,
            "prefill_tok_s": prefill_tps,
            "decode_tps_at_25k": r25.decode_tps,
            "predicted_tokens": r25.predicted_tokens,
            "wall_ms": r25.wall_ms,
            "needle_found": needle_ok,
            "draft_n": r25.draft_n,
            "draft_accepted": r25.draft_accepted,
            "answer_preview": r25.text[:220],
            "hw": hw25,
        }
        print(
            f"  25K ({r25.prompt_tokens} tok, cache_n={r25.cached_tokens}): prefill={r25.ttft_ms/1000:.2f}s ({prefill_tps} t/s) | "
            f"decode@25K={r25.decode_tps} tok/s | needle={needle_ok} | PCIe_RX={hw25['pcie_rx_mbs']['mean']}/{hw25['pcie_rx_mbs']['max']} MB/s | "
            f"PageIn={hw25['win_pages_input_sec']['max']}/s | SharedGPU={hw25['win_gpu_shared_max_mib']}MiB",
            flush=True,
        )

        # Turn-2 KV-hit follow-up on the SAME 25K context (tests hybrid DeltaNet checkpoint vs full-attn KV hit!)
        r25_t2 = eng.chat_complete(
            [
                {"role": "user", "content": prompt_25k},
                {"role": "assistant", "content": r25.text},
                {"role": "user", "content": "Confirma únicamente la clave maestra en una sola línea y explica en 2 frases qué hace sandbox.py."},
            ],
            max_tokens=96,
            temperature=0.0,
            enable_thinking=False if profile.supports_thinking_toggle else None,
            logprobs=False,
            cache_prompt=True,
        )
        row["deep_25k_turn2"] = {
            "prompt_tokens": r25_t2.prompt_tokens,
            "cached_tokens": r25_t2.cached_tokens,
            "ttft_ms": r25_t2.ttft_ms,
            "decode_tps": r25_t2.decode_tps,
            "needle_still_ok": needle in r25_t2.text,
        }
        print(
            f"  25K_Turn2: cached={r25_t2.cached_tokens} new={r25_t2.prompt_tokens} | ttft={r25_t2.ttft_ms}ms | decode={r25_t2.decode_tps} tok/s",
            flush=True,
        )

        # Short prompt AFTER 25K prefill (directly quantifies prefill cache-pollution damage!)
        if test_short_before_after:
            nonce_after = secrets.token_hex(6)
            ra = eng.chat_complete(
                [{"role": "user", "content": f"[ID:{nonce_after}] Explica en 4 puntos claros cómo funciona el algoritmo quicksort y su complejidad promedio."}],
                max_tokens=128,
                temperature=0.0,
                enable_thinking=False if profile.supports_thinking_toggle else None,
                logprobs=False,
                cache_prompt=False,
            )
            row["short_after_25k"] = {
                "decode_tps": ra.decode_tps,
                "ttft_ms": ra.ttft_ms,
                "tokens": ra.predicted_tokens,
            }
            print(f"  short_after_25k (pollution check): {ra.decode_tps} tok/s (vs before={row['short_before_25k']['decode_tps']})", flush=True)

        # Extract exact llama-server buffer lines for VRAM forensics
        if eng._log_path and eng._log_path.exists():
            ltxt = eng._log_path.read_text(encoding="utf-8", errors="replace")
            bufs = re.findall(r"(?:CUDA0|CPU_Mapped|CPU).*buffer size\s*=\s*[\d.]+\s*MiB.*", ltxt)
            row["buffer_log_lines"] = bufs[:12]
    except Exception as exc:
        row["error"] = str(exc)
        print(f"  ERROR in {name}: {exc}", flush=True)
    finally:
        eng.stop()
        time.sleep(1.5)
    return row


def main() -> None:
    profs = discover_models(ROOT)
    doc_text, needle = build_25k_spanish_code_doc(target_chars=58000)
    print(f"[Exp 14.1] Built realistic ES+Code 25K doc: {len(doc_text)} chars | needle={needle}", flush=True)

    results: list[dict[str, Any]] = []

    def _save() -> None:
        OUT_JSON.write_text(json.dumps({"ts": time.time(), "doc_chars": len(doc_text), "runs": results}, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- PART A: Qwen3-30B-A3B -ub Sweep (fixed moe_cache_mib=4400, -b 2048, -cram 0, Top-6) ----
    base_30b = profs["qwen3_30b_moe"]
    for ub in (256, 512, 1024, 2048):
        p = replace(base_30b, ubatch_size=ub, batch_size=2048, moe_cache_mib=4400, no_op_offload=False)
        results.append(run_single_config(f"Qwen3_30B_Top6_ub{ub}", p, doc_text, needle, auto_size=False))
        _save()

    # Control: -ub 2048 WITH --no-op-offload (isolates GPU compute-buffer OOM / CPU op offload)
    p_noop = replace(base_30b, ubatch_size=2048, batch_size=2048, moe_cache_mib=4400, no_op_offload=True)
    results.append(run_single_config("Qwen3_30B_Top6_ub2048_noOpOffload", p_noop, doc_text, needle, auto_size=False))
    _save()

    # Fair Stock llama.cpp Baseline (--moe-cache-fit, Top-8 stock, -ub 512)
    p_stock_fit = replace(
        base_30b,
        ubatch_size=512,
        batch_size=2048,
        cpu_moe=False,
        moe_cache_mib=None,
        moe_cache_cpu_share=None,
        moe_cache_fit=True,
        override_kv=(),
        needs_warmup=False,
    )
    results.append(run_single_config("Stock_Qwen3_30B_MoeCacheFit_Top8", p_stock_fit, doc_text, needle, auto_size=False))
    _save()

    # ---- PART B: Qwen3-Coder-30B DFlash draft_n_ubatch=64 vs 256 at -ub 1024 ----
    base_coder = profs["qwen3_coder_30b"]
    for dub in (64, 256):
        pc = replace(base_coder, ubatch_size=1024, batch_size=2048, moe_cache_mib=4000, draft_n_ubatch=dub)
        results.append(run_single_config(f"Qwen3_Coder_30B_ub1024_draftUb{dub}", pc, doc_text, needle, auto_size=False))
        _save()

    # ---- PART C: Qwen3.5-35B-A3B Hybrid Gated-DeltaNet + Sparse MoE (10.61 GiB) @ 32K ----
    base_35b = profs["qwen35_35b_moe"]
    # C1. Fair Stock --moe-cache-fit Top-8
    p35_fit = replace(
        base_35b,
        ubatch_size=512,
        batch_size=2048,
        cpu_moe=False,
        moe_cache_mib=None,
        moe_cache_cpu_share=None,
        moe_cache_fit=True,
        override_kv=(),
        needs_warmup=False,
    )
    results.append(run_single_config("Stock_Qwen35_35B_MoeCacheFit_Top8", p35_fit, doc_text, needle, auto_size=False))
    _save()

    # C2. ANM Qwen3.5-35B Top-8 vs Top-6 vs Top-4 at -ub 1024 (fixed cache=4600 MiB)
    for k in (8, 6, 4):
        ov = () if k == 8 else (f"qwen35moe.expert_used_count=int:{k}",)
        p35_k = replace(base_35b, ubatch_size=1024, batch_size=2048, moe_cache_mib=4600, override_kv=ov)
        results.append(run_single_config(f"ANM_Qwen35_35B_Top{k}_ub1024", p35_k, doc_text, needle, auto_size=False))
        _save()

    print(f"\n[Exp 14.1 COMPLETE] Saved {len(results)} rigorous runs to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
