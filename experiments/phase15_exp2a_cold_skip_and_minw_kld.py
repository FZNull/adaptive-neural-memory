"""Phase 15 — Exp 15.2A: Live RTX 4060 Verification of Patched C++ ANM-v9 Idea 2A:
1. Exact Real KLD (`llama-perplexity.exe --kl-divergence`) of Non-Renormalized Router-Weight Pruning
   (`ANM_TOPK_MIN_W = 0.04, 0.06, 0.08, 0.10`) vs Static Top-6 on BOTH `Qwen3-30B-A3B` and `Qwen3.5-35B-A3B`.
2. Live GPU Decode Speed + Exact `[ANM-v9 Cold-Skip]` Telemetry of Cache-Aware Cold-Miss Tail Skip
   (`ANM_COLD_MIN_W = 0.00, 0.06, 0.08, 0.10`) on BOTH `Qwen3-30B-A3B` and `Qwen3.5-35B-A3B`.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anm.core.backend import UniversalEngine
from anm.core.registry import discover_models

PATCHED_BIN = ROOT / "_llama_src" / "build" / "bin"
PPL_BIN = PATCHED_BIN / "llama-perplexity.exe"
SRV_BIN = PATCHED_BIN / "llama-server.exe"
CORPUS = ROOT / "results" / "phase14" / "eval_corpus_es_code.txt"
OUT_DIR = ROOT / "results" / "phase15"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "exp15_2a_cold_skip_and_minw_kld.json"


def parse_kld(stdout_txt: str, stderr_txt: str) -> dict[str, Any]:
    res: dict[str, Any] = {}
    both = stdout_txt + "\n" + stderr_txt
    m_ppl = re.findall(r"Final estimate:\s*PPL\s*=\s*([\d.]+)\s*\+/-\s*([\d.]+)", both)
    if m_ppl:
        res["ppl"] = float(m_ppl[-1][0])
    m_kld = re.search(r"Mean\s+KLD\s*:\s*([-\d.]+)\s*(?:±|\+/-)\s*([\d.]+)", stdout_txt)
    if m_kld:
        res["mean_kld"] = float(m_kld.group(1))
        res["mean_kld_se"] = float(m_kld.group(2))
    m_same = re.search(r"Same\s+top\s+p\s*:\s*([\d.]+)\s*(?:±|\+/-)\s*([\d.]+)\s*%", stdout_txt)
    if m_same:
        res["same_top1_pct"] = float(m_same.group(1))
    m_rms = re.search(r"RMS\s+Δp\s*:\s*([\d.]+)\s*(?:±|\+/-)\s*([\d.]+)\s*%", stdout_txt)
    if m_rms:
        res["rms_delta_p_pct"] = float(m_rms.group(1))
    m_cs = re.search(r"\[ANM-v9 Cold-Skip\].*", both)
    if m_cs:
        res["cold_skip_log"] = m_cs.group(0).strip()
    return res


def run_ppl(label: str, cmd: list[str], extra_env: dict[str, str] | None = None) -> dict[str, Any]:
    env = os.environ.copy()
    for k in ("ANM_TOPK_MIN_W", "ANM_COLD_MIN_W", "ANM_P1_TOPK", "LLAMA_MOE_CACHE_IN_GRAPH"):
        env.pop(k, None)
    if extra_env:
        env.update(extra_env)
    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    dt = round(time.perf_counter() - t0, 1)
    r = parse_kld(p.stdout or "", p.stderr or "")
    r.update({"label": label, "rc": p.returncode, "elapsed_s": dt})
    if p.returncode != 0:
        r["err_tail"] = (p.stderr or "")[-600:]
    print(f"  [{label}] ({dt}s rc={p.returncode}): {json.dumps(r)}", flush=True)
    return r


def run_live_decode(
    label: str,
    profile: Any,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run live 3-prompt RTX 4060 decode on patched llama-server.exe and capture ANM Cold-Skip telemetry."""
    saved = {k: os.environ.get(k) for k in ("ANM_TOPK_MIN_W", "ANM_COLD_MIN_W", "ANM_P1_TOPK", "LLAMA_MOE_CACHE_IN_GRAPH")}
    for k in saved:
        os.environ.pop(k, None)
    if extra_env:
        os.environ.update(extra_env)

    prompts = [
        "Escribe una implementación limpia en Python de un árbol AVL con inserción y rotaciones, explicando cada paso en español.",
        "Explica en detalle cómo funciona la arquitectura de memoria virtual con tablas de páginas multinivel, TLB y page faults en Linux.",
        "Resuelve paso a paso: un sistema MoE tiene 48 capas, 128 expertos y caché VRAM de 4.4 GiB con 25% de misses; calcula la latencia en PCIe 3.0 x8.",
    ]
    eng = UniversalEngine(SRV_BIN, profile, parallel_slots=1, cache_ram_mib=0, auto_size_vram=False)
    out: dict[str, Any] = {"label": label, "env": extra_env or {}}
    try:
        eng.start(timeout_s=150.0)
        tps_list, ttft_list = [], []
        for pr in prompts:
            r = eng.chat_complete(
                [{"role": "user", "content": pr}],
                max_tokens=220,
                temperature=0.0,
                enable_thinking=False if profile.supports_thinking_toggle else None,
                logprobs=False,
                cache_prompt=False,
            )
            tps_list.append(r.decode_tps)
            ttft_list.append(r.ttft_ms)
        out["avg_tps"] = round(sum(tps_list) / len(tps_list), 2)
        out["per_prompt_tps"] = tps_list
        out["avg_ttft_ms"] = round(sum(ttft_list) / len(ttft_list), 1)
        out["vram_mib"] = eng.vram_used_mib
    finally:
        log_path = eng._log_path
        # Stop cleanly so ~impl() flushes [ANM-v9 Cold-Skip] and MoE cache hit/miss stats!
        if eng._proc is not None:
            try:
                eng._proc.terminate()
                eng._proc.wait(timeout=6)
            except Exception:
                pass
        if log_path and log_path.exists():
            txt = log_path.read_text(encoding="utf-8", errors="replace")
            m_cs = re.findall(r"\[ANM-v9 Cold-Skip\].*", txt)
            m_st = re.findall(r"MoE cache.*(?:hit|miss|small|upload).*", txt, re.I)
            if m_cs:
                out["cold_skip_stats"] = m_cs[-1].strip()
            if m_st:
                out["cache_stats"] = m_st[-3:]
        eng.stop()
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        time.sleep(1.0)
    print(f"  [LIVE {label}] avg={out.get('avg_tps')} tok/s | per={out.get('per_prompt_tps')} | {out.get('cold_skip_stats', '')}", flush=True)
    return out


def main() -> None:
    part2_only = "--part2-only" in sys.argv
    if part2_only and OUT_JSON.exists():
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        results["live_decode_tests"] = []
    else:
        results = {"ts": time.time(), "kld_tests": [], "live_decode_tests": []}

    def _save() -> None:
        OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- PART 1: Exact KLD of Non-Renormalized Router-Weight Pruning (ANM_TOPK_MIN_W) vs Static Top-6 ----
    if not part2_only:
        for tag, mpath, arch_key in [
            ("Qwen3_30B_IQ2M", ROOT / "models" / "Qwen3-30B-A3B-Instruct-2507-UD-IQ2_M.gguf", "qwen3moe"),
            ("Qwen35_35B_IQ2M", ROOT / "models" / "qwen35_35b" / "Qwen3.5-35B-A3B-UD-IQ2_M.gguf", "qwen35moe"),
        ]:
            print(f"\n=== PART 1 KLD: {tag} (Ref = Top-8) ===", flush=True)
            logits_f = OUT_DIR / f"tmp_ref_{tag}.logits"
            base_cmd = [
                str(PPL_BIN), "-m", str(mpath), "-f", str(CORPUS),
                "-ngl", "99", "--cpu-moe", "--moe-cache-mib", "4400", "--moe-cache-cpu-share", "0",
                "-c", "512", "-ub", "512", "-t", "6", "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "--chunks", "6",
            ]
            results["kld_tests"].append(run_ppl(f"{tag}_REF_Top8", base_cmd + ["--save-all-logits", str(logits_f)]))
            _save()
            if logits_f.exists():
                results["kld_tests"].append(
                    run_ppl(
                        f"{tag}_Static_Top6",
                        base_cmd + ["--override-kv", f"{arch_key}.expert_used_count=int:6", "--kl-divergence-base", str(logits_f), "--kl-divergence"],
                    )
                )
                for mw in ("0.04", "0.06", "0.08", "0.10"):
                    results["kld_tests"].append(
                        run_ppl(
                            f"{tag}_ANM_MinW_{mw}",
                            base_cmd + ["--kl-divergence-base", str(logits_f), "--kl-divergence"],
                            extra_env={"ANM_TOPK_MIN_W": mw},
                        )
                    )
                _save()
                logits_f.unlink(missing_ok=True)

    # ---- PART 2: Live RTX 4060 Decode Speed + Cold-Miss Telemetry (ANM_COLD_MIN_W) ----
    profs = discover_models(ROOT)
    print("\n=== PART 2 LIVE GPU DECODE: Cache-Aware Cold-Miss Skip (ANM_COLD_MIN_W) ===", flush=True)
    for tag, pid, cache_mib in [("Qwen3_30B", "qwen3_30b_moe", 4400), ("Qwen35_35B", "qwen35_35b_moe", 4600)]:
        p_t8 = replace(profs[pid], override_kv=(), moe_cache_mib=cache_mib, ubatch_size=1024, needs_warmup=True)
        p_t6 = replace(profs[pid], moe_cache_mib=cache_mib, ubatch_size=1024, needs_warmup=True)
        # Controls: Top-8 in_graph=1 (stock), Top-8 in_graph=0 (host path), Static Top-6
        results["live_decode_tests"].append(run_live_decode(f"{tag}_Top8_InGraph1", p_t8, {}))
        results["live_decode_tests"].append(run_live_decode(f"{tag}_Top8_HostPath", p_t8, {"LLAMA_MOE_CACHE_IN_GRAPH": "0"}))
        results["live_decode_tests"].append(run_live_decode(f"{tag}_Static_Top6", p_t6, {}))
        # ANM-v9 Cache-Aware Cold-Miss Skip (keeps ALL 8 on VRAM hits, skips ONLY cold misses with w < min_w!)
        for cmw in ("0.06", "0.08", "0.10"):
            results["live_decode_tests"].append(run_live_decode(f"{tag}_ANM_ColdSkip_{cmw}", p_t8, {"ANM_COLD_MIN_W": cmw}))
        _save()

    print(f"\n[Exp 15.2A COMPLETE] Saved to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
