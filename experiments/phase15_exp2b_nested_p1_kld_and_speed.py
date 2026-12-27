"""Phase 15 — Exp 15.2B: Full Real-Hardware Validation of ANM-v9 Idea 2 on RTX 4060 8 GB.

Measures 4 ground-truth experiments (zero synthetic shortcuts, zero hand-typed numbers):
1. Exact real KLD (`llama-perplexity.exe --kl-divergence`, Gold Ref = Q4_K_M Top-8 f16KV) of our
   real Single-Copy Nested Bit-Plane GGUF (`UD-IQ2_M Base + Native q2_K P1`, 48 layers) sweeping
   `ANM_P1_TOPK = 0, 1, 2, 3, 4, 8`, Bookend 16-layer `P1`, and full Water-Filling (`P1 + MinW`).
2. Post-single-sync live GPU decode verification of `LLAMA_MOE_CACHE_IN_GRAPH=0` & `ANM_COLD_MIN_W`
   across ALL 4 oversized MoE tiers (`Qwen3-30B IQ2_M`, `Qwen3.5-35B IQ2_M`, `Qwen3-30B IQ3_XXS 12.9 GB`,
   and 3-tier NVMe `Qwen3-30B Q4_K_M 18.6 GB`).
3. Real 23.4K filled-context benchmark on `Qwen3.5-35B-A3B` testing `IN_GRAPH=0` + `ANM_COLD_MIN_W`
   and `IN_GRAPH=0` + `Top-6` (checking if 24K filled decode breaks 55-60+ tok/s!).
4. Live RTX 4060 decode throughput of the real Nested `Base + P1` GGUF (`ANM_P1_TOPK = 0, 1, 2, 3`,
   all-48 vs Bookend-16 layers) to establish the exact honest speed-vs-KLD Pareto frontier.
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
from anm.core.registry import ModelProfile, discover_models

PATCHED_BIN = ROOT / "_llama_src" / "build" / "bin"
PPL_BIN = PATCHED_BIN / "llama-perplexity.exe"
SRV_BIN = PATCHED_BIN / "llama-server.exe"
CORPUS = ROOT / "results" / "phase14" / "eval_corpus_es_code.txt"
OUT_DIR = ROOT / "results" / "phase15"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "exp15_2b_nested_p1_and_3tier_coldskip.json"

Q4_PATH = ROOT / "models" / "phase12_3tier" / "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
IQ3_PATH = ROOT / "models" / "phase12_3tier" / "Qwen3-30B-A3B-Instruct-2507-UD-IQ3_XXS.gguf"
NESTED_PATH = ROOT / "models" / "phase15_nested" / "Qwen3-30B-A3B-ANM-Nested-IQ2M-P1-L48_q2_K.gguf"

ENV_KEYS = ("ANM_TOPK_MIN_W", "ANM_COLD_MIN_W", "ANM_P1_TOPK", "ANM_P1_BOOKEND", "LLAMA_MOE_CACHE_IN_GRAPH")

PROMPTS_3 = [
    "Escribe una implementación limpia en Python de un árbol AVL con inserción y rotaciones, explicando cada paso en español.",
    "Explica en detalle cómo funciona la arquitectura de memoria virtual con tablas de páginas multinivel, TLB y page faults en Linux.",
    "Resuelve paso a paso: un sistema MoE tiene 48 capas, 128 expertos y caché VRAM de 4.4 GiB con 25% de misses; calcula la latencia en PCIe 3.0 x8.",
]


def parse_kld(stdout_txt: str, stderr_txt: str) -> dict[str, Any]:
    res: dict[str, Any] = {}
    both = stdout_txt + "\n" + stderr_txt
    m_ppl = re.findall(r"Final estimate:\s*PPL\s*=\s*([\d.]+)\s*\+/-\s*([\d.]+)", both)
    if m_ppl:
        res["ppl"] = float(m_ppl[-1][0])
        res["ppl_se"] = float(m_ppl[-1][1])
    m_mppl = re.search(r"Mean PPL\(Q\)\s*:\s*([\d.]+)\s*(?:±|\+/-)\s*([\d.]+)", stdout_txt)
    if m_mppl:
        res["ppl_q"] = float(m_mppl.group(1))
    m_kld = re.search(r"Mean\s+KLD\s*:\s*([-\d.]+)\s*(?:±|\+/-)\s*([\d.]+)", stdout_txt)
    if m_kld:
        res["mean_kld"] = float(m_kld.group(1))
        res["mean_kld_se"] = float(m_kld.group(2))
    m_med = re.search(r"Median\s+KLD\s*:\s*([-\d.]+)", stdout_txt)
    if m_med:
        res["median_kld"] = float(m_med.group(1))
    m_same = re.search(r"Same\s+top\s+p\s*:\s*([\d.]+)\s*(?:±|\+/-)\s*([\d.]+)\s*%", stdout_txt)
    if m_same:
        res["same_top1_pct"] = float(m_same.group(1))
    m_rms = re.search(r"RMS\s+Δp\s*:\s*([\d.]+)\s*(?:±|\+/-)\s*([\d.]+)\s*%", stdout_txt)
    if m_rms:
        res["rms_delta_p_pct"] = float(m_rms.group(1))
    return res


def run_ppl(label: str, cmd: list[str], extra_env: dict[str, str] | None = None, timeout_s: int = 600) -> dict[str, Any]:
    env = os.environ.copy()
    for k in ENV_KEYS:
        env.pop(k, None)
    if extra_env:
        env.update(extra_env)
    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s)
    dt = round(time.perf_counter() - t0, 1)
    r = parse_kld(p.stdout or "", p.stderr or "")
    r.update({"label": label, "env": extra_env or {}, "rc": p.returncode, "elapsed_s": dt})
    if p.returncode != 0:
        r["err_tail"] = (p.stderr or "")[-800:]
    print(f"  [KLD {label}] ({dt}s rc={p.returncode}): {json.dumps(r)}", flush=True)
    return r


def run_live_decode(
    label: str,
    profile: ModelProfile,
    extra_env: dict[str, str] | None = None,
    max_tokens: int = 200,
) -> dict[str, Any]:
    saved = {k: os.environ.get(k) for k in ENV_KEYS}
    for k in ENV_KEYS:
        os.environ.pop(k, None)
    if extra_env:
        os.environ.update(extra_env)

    eng = UniversalEngine(SRV_BIN, profile, parallel_slots=1, cache_ram_mib=0, auto_size_vram=False)
    out: dict[str, Any] = {"label": label, "env": extra_env or {}}
    try:
        eng.start(timeout_s=180.0)
        tps_list, ttft_list = [], []
        for pr in PROMPTS_3:
            r = eng.chat_complete(
                [{"role": "user", "content": pr}],
                max_tokens=max_tokens,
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
        out["startup_ms"] = eng.startup_ms
        out["warmup_ms"] = eng.warmup_ms
        out["graph_splits"] = eng.read_graph_splits()
    except Exception as ex:
        out["error"] = str(ex)
    finally:
        log_path = eng._log_path
        if eng._proc is not None:
            try:
                eng._proc.terminate()
                eng._proc.wait(timeout=6)
            except Exception:
                pass
        if log_path and log_path.exists():
            txt = log_path.read_text(encoding="utf-8", errors="replace")
            m_cs = re.findall(r"\[ANM-v9 Cold-Skip\].*", txt)
            m_hit = re.findall(r"moe_cache.*hit.*", txt, re.I)
            if m_cs:
                out["cold_skip_stats"] = m_cs[-1].strip()
            if m_hit:
                out["cache_stats"] = m_hit[-2:]
        eng.stop()
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        time.sleep(1.0)
    print(
        f"  [LIVE {label}] avg={out.get('avg_tps')} tok/s | per={out.get('per_prompt_tps')} | splits={out.get('graph_splits')} | {out.get('cold_skip_stats', out.get('error', ''))}",
        flush=True,
    )
    return out


def build_24k_doc() -> tuple[str, str]:
    """Assemble the exact ~23.4K-token real project document with a unique needle near 50% depth."""
    docs_dir = ROOT / "docs"
    parts: list[str] = []
    for p in sorted(docs_dir.glob("*.md")):
        txt = p.read_text(encoding="utf-8", errors="replace")
        parts.append(f"\n=== ARCHIVO: {p.name} ===\n{txt}\n")
    joined = "\n".join(parts)[:58099]
    needle = "KRYPTON-CE8D85"
    mid = len(joined) // 2
    marker = f"\n[REGISTRO VERIFICADO DE AUDITORIA INTERNA]: La clave maestra del experimento es {needle}.\n"
    doc = joined[:mid] + marker + joined[mid:]
    return doc, needle


def run_24k_filled_test(label: str, profile: ModelProfile, extra_env: dict[str, str] | None = None) -> dict[str, Any]:
    saved = {k: os.environ.get(k) for k in ENV_KEYS}
    for k in ENV_KEYS:
        os.environ.pop(k, None)
    if extra_env:
        os.environ.update(extra_env)

    doc, needle = build_24k_doc()
    nonce = f"[RUN_NONCE_{int(time.time() * 1000)}]\n"
    user_msg = (
        nonce
        + doc
        + "\n\nResponde SOLO con:\n1) La clave maestra exacta del REGISTRO VERIFICADO DE AUDITORIA INTERNA.\n2) Un resumen técnico en 3 viñetas de los componentes principales."
    )
    eng = UniversalEngine(SRV_BIN, profile, parallel_slots=1, cache_ram_mib=0, auto_size_vram=False)
    out: dict[str, Any] = {"label": label, "env": extra_env or {}}
    try:
        eng.start(timeout_s=150.0)
        r1 = eng.chat_complete(
            [{"role": "user", "content": user_msg}],
            max_tokens=160,
            temperature=0.0,
            enable_thinking=False if profile.supports_thinking_toggle else None,
            logprobs=False,
            cache_prompt=True,
        )
        r2 = eng.chat_complete(
            [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": r1.text},
                {"role": "user", "content": "Confirma la clave maestra en una sola línea y menciona una métrica clave del documento."},
            ],
            max_tokens=120,
            temperature=0.0,
            enable_thinking=False if profile.supports_thinking_toggle else None,
            logprobs=False,
            cache_prompt=True,
        )
        out.update(
            {
                "prompt_tokens": r1.prompt_tokens,
                "cached_tokens_t1": r1.cached_tokens,
                "prefill_s": round(r1.ttft_ms / 1000.0, 2),
                "prefill_tok_s": round(r1.prompt_tokens / max(r1.ttft_ms / 1000.0, 0.01), 1),
                "decode_tps_24k_t1": r1.decode_tps,
                "needle_ok_t1": needle in r1.text,
                "cached_tokens_t2": r2.cached_tokens,
                "ttft_ms_t2": r2.ttft_ms,
                "decode_tps_24k_t2": r2.decode_tps,
                "needle_ok_t2": needle in r2.text,
                "vram_mib": eng.vram_used_mib,
            }
        )
    except Exception as ex:
        out["error"] = str(ex)
    finally:
        log_path = eng._log_path
        if eng._proc is not None:
            try:
                eng._proc.terminate()
                eng._proc.wait(timeout=6)
            except Exception:
                pass
        if log_path and log_path.exists():
            txt = log_path.read_text(encoding="utf-8", errors="replace")
            m_cs = re.findall(r"\[ANM-v9 Cold-Skip\].*", txt)
            if m_cs:
                out["cold_skip_stats"] = m_cs[-1].strip()
        eng.stop()
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        time.sleep(1.0)
    print(
        f"  [24K {label}] ptok={out.get('prompt_tokens')} prefill={out.get('prefill_s')}s | T1={out.get('decode_tps_24k_t1')} tok/s | T2={out.get('decode_tps_24k_t2')} tok/s | needle={out.get('needle_ok_t1')}/{out.get('needle_ok_t2')} | {out.get('cold_skip_stats', '')}",
        flush=True,
    )
    return out


def main() -> None:
    only = set(sys.argv[1:])
    results: dict[str, Any] = json.loads(OUT_JSON.read_text(encoding="utf-8")) if (only and OUT_JSON.exists()) else {
        "ts": time.time(),
        "nested_kld_vs_q4": [],
        "coldskip_4tiers": [],
        "qwen35_24k_filled": [],
        "nested_live_decode": [],
    }

    def _save() -> None:
        OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- PART 1: Exact Real KLD of Single-Copy Nested Base+P1 GGUF vs Gold Q4_K_M Top-8 ----
    if not only or "--part1" in only:
        assert NESTED_PATH.exists(), f"Missing Nested GGUF: {NESTED_PATH}"
        results["nested_kld_vs_q4"] = []
        print("\n=== PART 1: EXACT REAL KLD OF NESTED BASE+P1 GGUF (Gold Ref = Q4_K_M Top-8 f16KV, 6 chunks) ===", flush=True)
        logits_f = OUT_DIR / "tmp_gold_q4_6ch.logits"
        common_flags = [
            "-f", str(CORPUS), "-ngl", "99", "--cpu-moe", "--moe-cache-mib", "4400", "--moe-cache-cpu-share", "0",
            "-c", "512", "-ub", "512", "-t", "6", "-fa", "on", "--chunks", "6",
        ]
        ref_cmd = [str(PPL_BIN), "-m", str(Q4_PATH)] + common_flags + ["-ctk", "f16", "-ctv", "f16", "--save-all-logits", str(logits_f)]
        results["nested_kld_vs_q4"].append(run_ppl("REF_Q4_K_M_Top8_f16KV", ref_cmd))
        _save()

        if logits_f.exists():
            kld_tail = ["-ctk", "q4_0", "-ctv", "q4_0", "--kl-divergence-base", str(logits_f), "--kl-divergence"]
            # Control: IQ3_XXS Top-8 (12.9 GB standard 3-bit model)
            results["nested_kld_vs_q4"].append(
                run_ppl("Control_IQ3_XXS_Top8", [str(PPL_BIN), "-m", str(IQ3_PATH)] + common_flags + kld_tail)
            )
            _save()
            # Nested GGUF sweep: ANM_P1_TOPK = 0 (pure UD-IQ2_M), 1, 2, 3, 4, 8
            for k in (0, 1, 2, 3, 4, 8):
                results["nested_kld_vs_q4"].append(
                    run_ppl(
                        f"Nested_P1_TopK{k}_All48",
                        [str(PPL_BIN), "-m", str(NESTED_PATH)] + common_flags + kld_tail,
                        extra_env={"ANM_P1_TOPK": str(k)},
                    )
                )
                _save()
            # Selective Bookend P1 (16 layers: L0-7 + L40-47 = 33% of P1 memory & compute!)
            for k in (2, 3):
                results["nested_kld_vs_q4"].append(
                    run_ppl(
                        f"Nested_P1_TopK{k}_Bookend16L",
                        [str(PPL_BIN), "-m", str(NESTED_PATH)] + common_flags + kld_tail,
                        extra_env={"ANM_P1_TOPK": str(k), "ANM_P1_BOOKEND": "8"},
                    )
                )
                _save()
            # FULL ANM-v9 Idea 2 Combined Water-Filling: Upgrade Top-K with P1 + Prune marginal tail without renorm!
            for k, mw in ((2, "0.06"), (3, "0.06"), (3, "0.08")):
                results["nested_kld_vs_q4"].append(
                    run_ppl(
                        f"Nested_WaterFill_P1K{k}_MinW{mw}",
                        [str(PPL_BIN), "-m", str(NESTED_PATH)] + common_flags + kld_tail,
                        extra_env={"ANM_P1_TOPK": str(k), "ANM_TOPK_MIN_W": mw},
                    )
                )
                _save()
            logits_f.unlink(missing_ok=True)

    profs = discover_models(ROOT)

    # ---- PART 2: Single-Sync ANM_COLD_MIN_W across ALL 4 Oversized MoE Tiers ----
    if not only or "--part2" in only:
        results["coldskip_4tiers"] = []
        print("\n=== PART 2: SINGLE-SYNC ANM_COLD_MIN_W ACROSS 4 OVERSIZED MoE TIERS (10.1 GB -> 18.6 GB) ===", flush=True)
        tiers = [
            ("Qwen3_30B_IQ2M", "qwen3_30b_moe", 4400, 32768),
            ("Qwen35_35B_IQ2M", "qwen35_35b_moe", 4600, 32768),
            ("Qwen3_30B_IQ3XXS_12.9GB", "qwen3_30b_iq3", 4600, 16384),
            ("Qwen3_30B_Q4KM_18.6GB_3Tier", "qwen3_30b_q4_nvme", 4600, 16384),
        ]
        for tag, pid, cmib, ctx in tiers:
            p_t8 = replace(profs[pid], override_kv=(), moe_cache_mib=cmib, ctx_size=ctx, ubatch_size=1024, needs_warmup=True)
            p_t6 = replace(profs[pid], moe_cache_mib=cmib, ctx_size=ctx, ubatch_size=1024, needs_warmup=True)
            print(f"\n  --- Tier: {tag} (cache={cmib} MiB, ctx={ctx}) ---", flush=True)
            if "IQ3" in tag or "Q4KM" in tag:
                results["coldskip_4tiers"].append(run_live_decode(f"{tag}_Top8_InGraph1_Stock", p_t8, {}))
            results["coldskip_4tiers"].append(run_live_decode(f"{tag}_Top8_HostPath", p_t8, {"LLAMA_MOE_CACHE_IN_GRAPH": "0"}))
            for cmw in ("0.06", "0.08", "0.10"):
                results["coldskip_4tiers"].append(run_live_decode(f"{tag}_ANM_ColdSkip_{cmw}", p_t8, {"ANM_COLD_MIN_W": cmw}))
            results["coldskip_4tiers"].append(run_live_decode(f"{tag}_Static_Top6_HostPath", p_t6, {"LLAMA_MOE_CACHE_IN_GRAPH": "0"}))
            _save()

    # ---- PART 3: Real 23.4K Filled-Context Check on Qwen3.5-35B-A3B ----
    if not only or "--part3" in only:
        results["qwen35_24k_filled"] = []
        print("\n=== PART 3: REAL 23.4K FILLED-CONTEXT BREAKTHROUGH ON QWEN3.5-35B-A3B ===", flush=True)
        p35_t8 = replace(profs["qwen35_35b_moe"], override_kv=(), moe_cache_mib=4600, ctx_size=32768, ubatch_size=1024, needs_warmup=True)
        p35_t6 = replace(profs["qwen35_35b_moe"], moe_cache_mib=4600, ctx_size=32768, ubatch_size=1024, needs_warmup=True)
        results["qwen35_24k_filled"].append(run_24k_filled_test("Qwen35_35B_24K_Top8_HostPath", p35_t8, {"LLAMA_MOE_CACHE_IN_GRAPH": "0"}))
        results["qwen35_24k_filled"].append(run_24k_filled_test("Qwen35_35B_24K_ANM_ColdSkip_0.08", p35_t8, {"ANM_COLD_MIN_W": "0.08"}))
        results["qwen35_24k_filled"].append(run_24k_filled_test("Qwen35_35B_24K_ANM_ColdSkip_0.10", p35_t8, {"ANM_COLD_MIN_W": "0.10"}))
        results["qwen35_24k_filled"].append(run_24k_filled_test("Qwen35_35B_24K_Top6_HostPath", p35_t6, {"LLAMA_MOE_CACHE_IN_GRAPH": "0"}))
        _save()

    # ---- PART 4: Live RTX 4060 Decode Throughput of Real Nested Base+P1 GGUF ----
    if not only or "--part4" in only:
        assert NESTED_PATH.exists(), f"Missing Nested GGUF: {NESTED_PATH}"
        results["nested_live_decode"] = []
        print("\n=== PART 4: LIVE RTX 4060 DECODE THROUGHPUT OF NESTED BASE+P1 GGUF ===", flush=True)
        p_nested = replace(
            profs["qwen3_30b_moe"],
            model_id="qwen3_30b_nested_p1",
            model_path=NESTED_PATH,
            override_kv=(),
            ctx_size=16384,
            moe_cache_mib=4400,
            ubatch_size=1024,
            load_mode="mmap",
            threads=6,
            needs_warmup=True,
        )
        configs = [
            ("Nested_P1_TopK0_BaseOnly", {"ANM_P1_TOPK": "0", "LLAMA_MOE_CACHE_IN_GRAPH": "0"}),
            ("Nested_P1_TopK1_All48", {"ANM_P1_TOPK": "1", "LLAMA_MOE_CACHE_IN_GRAPH": "0"}),
            ("Nested_P1_TopK2_All48", {"ANM_P1_TOPK": "2", "LLAMA_MOE_CACHE_IN_GRAPH": "0"}),
            ("Nested_P1_TopK3_All48", {"ANM_P1_TOPK": "3", "LLAMA_MOE_CACHE_IN_GRAPH": "0"}),
            ("Nested_P1_TopK2_Bookend16L", {"ANM_P1_TOPK": "2", "ANM_P1_BOOKEND": "8", "LLAMA_MOE_CACHE_IN_GRAPH": "0"}),
            ("Nested_P1_TopK3_Bookend16L", {"ANM_P1_TOPK": "3", "ANM_P1_BOOKEND": "8", "LLAMA_MOE_CACHE_IN_GRAPH": "0"}),
            ("Nested_P1_TopK2_Bookend16L_Cold0.10", {"ANM_P1_TOPK": "2", "ANM_P1_BOOKEND": "8", "ANM_COLD_MIN_W": "0.10"}),
        ]
        for lbl, env_d in configs:
            results["nested_live_decode"].append(run_live_decode(lbl, p_nested, env_d, max_tokens=160))
            _save()

    print(f"\n[Exp 15.2B COMPLETE] Saved to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
