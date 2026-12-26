"""Phase 8 Frontier Benchmark Suite (ANM-v6):
- Exp 8.1: Persistent Sandboxed Python Worker vs Cold Subprocess Oracle speedup.
- Exp 8.2: Hybrid Gated-DeltaNet (`Qwen3.5-4B` & `Qwen3.5-9B`) + Matched Block-Diffusion `DFlash` / `DFlash2`
           speed, acceptance rate, VRAM footprint, and zero-shot pass@1 on 28 unseen holdouts vs Qwen2.5-7B + LoRAs.
- Exp 8.3: Long-Context (16,384 tokens) VRAM scaling on Hybrid Linear Attention (`Qwen3.5-4B`) vs Dense Transformer
           (`Qwen2.5-7B`) + 3-Tier Prompt/KV Persistence (`-cram` + `-cdisk`).
- Exp 8.4: Adaptive Uncertainty Cascade (`logprobs` epistemic uncertainty + persistent oracle + GraphMemory 1-shot
           escalating ONLY uncertain/failed tasks from ultra-fast Qwen3.5-4B+DFlash to Qwen3.5-9B+DFlash2 / 7B+LoRAs).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from anm.cema_runtime import (
    CemaOrchestrator,
    check_output_invariants,
    is_high_uncertainty,
    parse_structured_code,
)
from anm.engine import Domain, ExecutionEngine, PersistentMemory
from anm.graph_memory import GraphMemory
from anm.llm_backend import LlamaServerBackend
from experiments.phase2_benchmark import PHASE2_PROBLEMS, answer_matches
from experiments.phase4_star_dataset import build_phase4_splits
from experiments.phase5_eval_multilora import DOMAIN_SYS_PROMPTS
from experiments.phase5_multilora import build_phase5_datasets
from experiments.phase7_speed_benchmark import SPEED_PROBES_7B


def run_exp_8_1_oracle_speedup() -> dict[str, Any]:
    """Benchmark 20 real oracle executions: Cold python.exe subprocess vs Persistent sandboxed worker."""
    scripts = [f"print(sum(i * i for i in range({100 + i * 25})))" for i in range(20)]

    ex_cold = ExecutionEngine(timeout_s=5.0, persistent=False)
    t0 = time.perf_counter()
    for sc in scripts:
        r = ex_cold.run_python(sc)
        assert r.ok
    cold_total_ms = (time.perf_counter() - t0) * 1000.0

    ex_pers = ExecutionEngine(timeout_s=5.0, persistent=True)
    try:
        # 1 warmup call to spawn persistent worker
        assert ex_pers.run_python("print(0)").ok
        t1 = time.perf_counter()
        for sc in scripts:
            r = ex_pers.run_python(sc)
            assert r.ok
        pers_total_ms = (time.perf_counter() - t1) * 1000.0
    finally:
        ex_pers.close()

    return {
        "n_calls": len(scripts),
        "cold_subprocess_avg_ms": round(cold_total_ms / len(scripts), 2),
        "persistent_worker_avg_ms": round(pers_total_ms / len(scripts), 2),
        "speedup_x": round(cold_total_ms / max(pers_total_ms, 0.01), 1),
    }


def _run_qwen35_probe(
    name: str,
    server_bin: Path,
    model_path: Path,
    extra_kwargs: dict[str, Any],
    enable_thinking: bool = False,
) -> dict[str, Any]:
    ex = ExecutionEngine(timeout_s=6.0, persistent=True)
    try:
        with LlamaServerBackend(
            server_bin,
            model_path,
            n_gpu_layers=99,
            ctx_size=4096,
            threads=4,
            cache_type_k="q8_0",
            cache_type_v="q8_0",
            ubatch_size=256,
            **extra_kwargs,
        ) as llm:
            vram_mib = llm.vram_used_mib
            startup_ms = round(llm.startup_ms, 1)

            # Warmup CUDA graph
            llm.chat_complete(
                messages=[{"role": "user", "content": "Output only `print(2+2)` inside a python block."}],
                max_tokens=32,
                temperature=0.0,
                enable_thinking=enable_thinking,
            )

            rows = []
            tot_tok = 0
            tot_pred_ms = 0.0
            tot_wall_ms = 0.0
            tot_dn = 0
            tot_da = 0
            correct = 0

            for prob in SPEED_PROBES_7B:
                dom: Domain = prob.category  # type: ignore[assignment]
                sys_p = DOMAIN_SYS_PROMPTS[dom]
                res = llm.chat_complete(
                    messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": prob.prompt}],
                    max_tokens=640,
                    temperature=0.0,
                    cache_prompt=True,
                    logprobs=True,
                    enable_thinking=enable_thinking,
                )
                _, code = parse_structured_code(res.text)
                pred = ""
                if code:
                    run = ex.run_python(code)
                    if run.ok and run.stdout:
                        lines = [ln.strip() for ln in run.stdout.splitlines() if ln.strip()]
                        pred = lines[-1] if lines else ""
                ok = answer_matches(pred, prob.expected, prob.tol)
                if ok:
                    correct += 1
                tot_tok += res.predicted_tokens
                tot_pred_ms += res.predicted_ms
                tot_wall_ms += res.wall_ms
                tot_dn += res.draft_n
                tot_da += res.draft_n_accepted
                rows.append(
                    {
                        "pid": prob.pid,
                        "ok": ok,
                        "expected": prob.expected,
                        "pred": pred,
                        "tokens": res.predicted_tokens,
                        "decode_tps": round(res.decode_tps, 2),
                        "wall_ms": round(res.wall_ms, 1),
                        "draft_n": res.draft_n,
                        "draft_acc": res.draft_n_accepted,
                        "mean_lp": res.mean_logprob,
                        "min_lp": res.min_logprob,
                    }
                )

            agg_tps = round(tot_tok / (tot_pred_ms / 1000.0), 2) if tot_pred_ms > 0 else 0.0
            e2e_tps = round(tot_tok / (tot_wall_ms / 1000.0), 2) if tot_wall_ms > 0 else 0.0
            acc_pct = round(100.0 * tot_da / tot_dn, 1) if tot_dn > 0 else None
            return {
                "config": name,
                "status": "ok",
                "startup_ms": startup_ms,
                "vram_used_mib": vram_mib,
                "free_vram_mib": (8188 - vram_mib) if vram_mib else None,
                "correct": f"{correct}/{len(SPEED_PROBES_7B)}",
                "total_tokens": tot_tok,
                "total_wall_s": round(tot_wall_ms / 1000.0, 2),
                "agg_decode_tps": agg_tps,
                "e2e_tps": e2e_tps,
                "draft_n": tot_dn,
                "draft_accepted": tot_da,
                "draft_acceptance_pct": acc_pct,
                "per_probe": rows,
            }
    except Exception as exc:
        return {"config": name, "status": "error", "error": str(exc)[:700]}
    finally:
        ex.close()


def _eval_holdouts_28_zeroshot(
    server_bin: Path,
    model_path: Path,
    extra_kwargs: dict[str, Any],
    enable_thinking: bool = False,
) -> dict[str, Any]:
    p4_splits = build_phase4_splits()
    p5_splits = build_phase5_datasets()
    holdouts: list[tuple[str, str, str, str, float]] = []
    for it in p4_splits["holdout_domain"]:
        holdouts.append((it.eid, "systems", it.prompt, it.expected, it.tol))
    for it in p5_splits["code"]["holdout"]:
        holdouts.append((it.eid, "code", it.prompt, it.expected, it.tol))
    for it in p5_splits["data"]["holdout"]:
        holdouts.append((it.eid, "data", it.prompt, it.expected, it.tol))

    ex = ExecutionEngine(timeout_s=6.0, persistent=True)
    rows = []
    t0 = time.perf_counter()
    try:
        with LlamaServerBackend(
            server_bin,
            model_path,
            n_gpu_layers=99,
            ctx_size=4096,
            threads=4,
            cache_type_k="q8_0",
            cache_type_v="q8_0",
            ubatch_size=256,
            **extra_kwargs,
        ) as llm:
            vram_mib = llm.vram_used_mib
            for eid, dom, prompt, exp, tol in holdouts:
                res = llm.chat_complete(
                    messages=[{"role": "system", "content": DOMAIN_SYS_PROMPTS[dom]}, {"role": "user", "content": prompt}],
                    max_tokens=700,
                    temperature=0.0,
                    cache_prompt=True,
                    logprobs=True,
                    enable_thinking=enable_thinking,
                )
                _, code = parse_structured_code(res.text)
                pred = ""
                if code:
                    run = ex.run_python(code)
                    if run.ok and run.stdout:
                        lines = [ln.strip() for ln in run.stdout.splitlines() if ln.strip()]
                        pred = lines[-1] if lines else ""
                ok = answer_matches(pred, exp, tol)
                rows.append(
                    {
                        "eid": eid,
                        "domain": dom,
                        "expected": exp,
                        "pred": pred,
                        "correct": ok,
                        "tokens": res.predicted_tokens,
                        "decode_tps": round(res.decode_tps, 2),
                        "mean_lp": res.mean_logprob,
                        "min_lp": res.min_logprob,
                    }
                )
    finally:
        ex.close()

    wall_s = round(time.perf_counter() - t0, 2)
    per_dom = {}
    for d in ("systems", "code", "data"):
        sub = [r for r in rows if r["domain"] == d]
        per_dom[d] = {
            "correct": f"{sum(r['correct'] for r in sub)}/{len(sub)}",
            "pct": round(100.0 * sum(r["correct"] for r in sub) / len(sub), 1),
            "avg_tps": round(sum(r["decode_tps"] for r in sub) / len(sub), 2),
        }
    ok_lps = [r["mean_lp"] for r in rows if r["correct"] and r["mean_lp"] is not None]
    bad_lps = [r["mean_lp"] for r in rows if (not r["correct"]) and r["mean_lp"] is not None]
    return {
        "model": model_path.name,
        "vram_used_mib": vram_mib,
        "correct": sum(r["correct"] for r in rows),
        "total": len(rows),
        "pass1_pct": round(100.0 * sum(r["correct"] for r in rows) / len(rows), 1),
        "wall_s": wall_s,
        "avg_decode_tps": round(sum(r["decode_tps"] for r in rows) / len(rows), 2),
        "per_domain": per_dom,
        "logprob_calibration": {
            "mean_lp_when_correct": round(sum(ok_lps) / len(ok_lps), 4) if ok_lps else None,
            "mean_lp_when_wrong": round(sum(bad_lps) / len(bad_lps), 4) if bad_lps else None,
        },
        "per_item": rows,
    }


def run_exp_8_3_long_context_3tier(root: Path, server_bin: Path, q35_4b: Path, q25_7b: Path) -> dict[str, Any]:
    """Compare 4k vs 16k VRAM scaling on Hybrid Linear-Attention (Qwen3.5-4B) vs Dense (Qwen2.5-7B)
    and test 3-tier KV persistence (`-cram` + `-cdisk`).
    """
    disk_cache = root / "results" / "phase8" / "kv_disk_cache"
    if disk_cache.exists():
        for f in disk_cache.glob("*"):
            f.unlink(missing_ok=True)

    # Synthetic ~5,500-token technical repository document
    repo_doc = "\n".join(
        f"def module_{i}_compute(x, scale={i % 7 + 1}):\n"
        f"    # Subsystem {i}: handles memory shard {i} with bandwidth quota {100 + i} MB/s\n"
        f"    return (x * scale + {i}) % 9973\n"
        for i in range(180)
    )
    needle_prompt = (
        f"Repository context:\n{repo_doc}\n\n"
        "Question: What exact integer constant does `module_137_compute` use for `scale` and `bandwidth quota`? "
        "Reply concisely."
    )

    out: dict[str, Any] = {}
    for label, mpath in [("Qwen3.5-4B_GatedDeltaNet", q35_4b), ("Qwen2.5-7B_DenseAttn", q25_7b)]:
        with LlamaServerBackend(
            server_bin, mpath, n_gpu_layers=99, ctx_size=4096, threads=4, cache_type_k="q4_0", cache_type_v="q4_0"
        ) as l4:
            v4 = l4.vram_used_mib
        with LlamaServerBackend(
            server_bin,
            mpath,
            n_gpu_layers=99,
            ctx_size=16384,
            threads=4,
            cache_type_k="q4_0",
            cache_type_v="q4_0",
            cache_ram_mib=2048,
            cache_disk_dir=disk_cache,
        ) as l16:
            v16 = l16.vram_used_mib
            r_cold = l16.chat_complete(
                messages=[{"role": "user", "content": needle_prompt}],
                max_tokens=48,
                temperature=0.0,
                cache_prompt=True,
                enable_thinking=False if "3.5" in label else None,
            )
            r_warm = l16.chat_complete(
                messages=[
                    {"role": "user", "content": needle_prompt + "\nAlso report `module_42_compute` bandwidth quota."}
                ],
                max_tokens=48,
                temperature=0.0,
                cache_prompt=True,
                enable_thinking=False if "3.5" in label else None,
            )
        out[label] = {
            "vram_4k_q4kv_mib": v4,
            "vram_16k_q4kv_mib": v16,
            "vram_delta_4k_to_16k_mib": (v16 - v4) if (v16 and v4) else None,
            "prompt_tokens_cold": r_cold.prompt_tokens,
            "cold_prefill_ms": round(r_cold.prompt_ms, 1),
            "warm_cached_tokens": r_warm.cached_tokens,
            "warm_prefill_ms": round(r_warm.prompt_ms, 1),
            "decode_tps_16k": round(r_warm.decode_tps, 2),
            "needle_ok": ("137" in r_cold.text or "237" in r_cold.text) and ("5" in r_cold.text),
        }
    return out


def run_exp_8_4_uncertainty_cascade(
    root: Path,
    server_bin: Path,
    q35_4b: Path,
    q35_4b_dflash: Path,
    q25_7b: Path,
    draft_7b: Path,
    lora_files: list[Path],
) -> dict[str, Any]:
    """ORIGINAL HYPOTHESIS #2: Adaptive Uncertainty Cascade on full suite_12.
    - Tier 1 (Ultra-Fast): Qwen3.5-4B + matched DFlash (~3.8 GB VRAM!) with logprob uncertainty gate + persistent oracle.
    - Escalates ONLY failed or high-uncertainty tasks to Tier 2 (Qwen2.5-7B + 3 LoRAs Turbo, mutual-exclusion VRAM!).
    """
    res_dir = root / "results" / "phase8"
    mem_p = res_dir / "cascade_mem.sqlite"
    gm_p = res_dir / "cascade_graph.sqlite"
    for p in (mem_p, gm_p):
        if p.exists():
            p.unlink()
    mem = PersistentMemory(mem_p)
    gmem = GraphMemory(gm_p)
    ex = ExecutionEngine(timeout_s=6.0, persistent=True)
    domain_to_id: dict[Domain, int] = {"systems": 0, "code": 1, "data": 2}

    tier1_results: list[dict[str, Any]] = []
    escalate_probs = []
    t_total0 = time.perf_counter()

    try:
        # Tier 1 pass: Ultra-Fast Qwen3.5-4B + matched DFlash (~3.8 GB VRAM!)
        with LlamaServerBackend(
            server_bin,
            q35_4b,
            n_gpu_layers=99,
            ctx_size=4096,
            threads=4,
            cache_type_k="q8_0",
            cache_type_v="q8_0",
            ubatch_size=256,
            spec_type="draft-dflash2",
            draft_model_path=q35_4b_dflash,
            draft_n_max=16,
            draft_ngl=99,
        ) as llm_t1:
            t1_vram = llm_t1.vram_used_mib
            for prob in PHASE2_PROBLEMS:
                dom: Domain = prob.category  # type: ignore[assignment]
                res = llm_t1.chat_complete(
                    messages=[{"role": "system", "content": DOMAIN_SYS_PROMPTS[dom]}, {"role": "user", "content": prob.prompt}],
                    max_tokens=640,
                    temperature=0.0,
                    cache_prompt=True,
                    logprobs=True,
                    enable_thinking=False,
                )
                _, code = parse_structured_code(res.text)
                pred, inv_err = "", "no_code"
                if code:
                    run = ex.run_python(code)
                    if run.ok and run.stdout:
                        lines = [ln.strip() for ln in run.stdout.splitlines() if ln.strip()]
                        pred = lines[-1] if lines else ""
                        inv_err = check_output_invariants(prob.prompt, code, pred)
                    else:
                        inv_err = run.stderr[:120] or "runtime_error"

                uncertain = is_high_uncertainty(res.min_logprob, res.mean_logprob, min_thresh=-2.4, mean_thresh=-0.065)
                needs_esc = (not pred) or (inv_err is not None) or uncertain
                ok_t1 = answer_matches(pred, prob.expected, prob.tol)
                rec = {
                    "pid": prob.pid,
                    "tier1_pred": pred,
                    "tier1_ok": ok_t1,
                    "tier1_inv_err": inv_err,
                    "tier1_min_lp": res.min_logprob,
                    "tier1_mean_lp": res.mean_logprob,
                    "tier1_uncertain": uncertain,
                    "escalated": needs_esc,
                    "tier1_tps": round(res.decode_tps, 2),
                    "tier1_wall_ms": round(res.wall_ms, 1),
                    "final_answer": pred,
                    "final_ok": ok_t1,
                    "final_lane": "tier1_qwen35_4b_dflash",
                }
                tier1_results.append(rec)
                if needs_esc:
                    escalate_probs.append((prob, rec))
                elif code:
                    gmem.record_experience(prob.pid, dom, prob.prompt, code, pred, adapter_used="qwen35_4b")

        # Tier 2 pass (mutual exclusion): run ONLY escalated tasks on Qwen2.5-7B + 3 LoRAs Turbo + GraphMemory!
        t2_vram = None
        if escalate_probs:
            with LlamaServerBackend(
                server_bin,
                q25_7b,
                n_gpu_layers=99,
                ctx_size=4096,
                threads=4,
                cache_type_k="q8_0",
                cache_type_v="q8_0",
                ubatch_size=256,
                lora_paths=lora_files,
                lora_init_without_apply=True,
                spec_type="ngram-cache,draft-simple",
                draft_model_path=draft_7b,
                draft_n_max=10,
                draft_ngl=99,
                draft_p_min=0.4,
            ) as llm_t2:
                t2_vram = llm_t2.vram_used_mib
                orch = CemaOrchestrator(
                    llm_t2,
                    mem,
                    deep_llm=None,
                    max_repairs=2,
                    lora_domain_ids=domain_to_id,
                    graph_memory=gmem,
                    use_logprob_gate=True,
                )
                for prob, rec in escalate_probs:
                    tr = orch.solve(prob.pid, prob.prompt, force_audit=False, allow_deep_escalation=False)
                    rec["final_answer"] = tr.final_answer
                    rec["final_ok"] = answer_matches(tr.final_answer, prob.expected, prob.tol)
                    rec["final_lane"] = "tier2_7b_lora_turbo"
                    rec["tier2_tps"] = tr.avg_decode_tps
                    rec["tier2_wall_ms"] = tr.total_wall_ms
    finally:
        ex.close()
        gmem.close()
        mem.close()

    total_wall_s = round(time.perf_counter() - t_total0, 2)
    t1_only_ok = sum(r["tier1_ok"] for r in tier1_results)
    final_ok = sum(r["final_ok"] for r in tier1_results)
    return {
        "tier1_vram_mib": t1_vram,
        "tier2_vram_mib": t2_vram,
        "tier1_only_correct": f"{t1_only_ok}/12",
        "escalated_count": len(escalate_probs),
        "escalated_pct": round(100.0 * len(escalate_probs) / len(PHASE2_PROBLEMS), 1),
        "cascade_final_correct": f"{final_ok}/12",
        "cascade_final_pct": round(100.0 * final_ok / len(PHASE2_PROBLEMS), 1),
        "total_wall_s_incl_tier2_load": total_wall_s,
        "tier1_avg_tps": round(sum(r["tier1_tps"] for r in tier1_results) / len(tier1_results), 2),
        "per_problem": tier1_results,
    }


def run_phase8_frontier(root: Path) -> dict[str, Any]:
    server_bin = root / "bin" / "llama-cpp" / "llama-server.exe"
    q35_dir = root / "models" / "qwen35"
    q35_4b = q35_dir / "Qwen3.5-4B-Q4_K_M.gguf"
    q35_4b_dflash = q35_dir / "qwen3.5-4b-dflash2-Q4_K_M.gguf"
    q35_9b = q35_dir / "Qwen3.5-9B-IQ4_XS.gguf"
    q35_9b_dflash2 = q35_dir / "qwen3.5-9b-dflash2-Q4_K_M.gguf"
    q25_7b = root / "models" / "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    draft_7b = root / "models" / "drafts" / "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf"
    lora_dir = root / "models" / "loras"
    lora_files = [
        lora_dir / "anm_roofline_star_r16.gguf",
        lora_dir / "anm_code_star_r8.gguf",
        lora_dir / "anm_data_star_r8.gguf",
    ]
    res_dir = root / "results" / "phase8"
    res_dir.mkdir(parents=True, exist_ok=True)

    print("=== EXP 8.1: Persistent Sandboxed Python Worker vs Cold Subprocess ===", flush=True)
    exp81 = run_exp_8_1_oracle_speedup()
    print("  EXP 8.1:", json.dumps(exp81), flush=True)

    print("=== EXP 8.2: Hybrid Gated-DeltaNet (Qwen3.5-4B & 9B) + Matched DFlash2 ===", flush=True)
    probe_cfgs = [
        ("Qwen3.5-4B_baseline", q35_4b, {}),
        (
            "Qwen3.5-4B_DFlash2_n16",
            q35_4b,
            {"spec_type": "draft-dflash2", "draft_model_path": q35_4b_dflash, "draft_n_max": 16, "draft_ngl": 99},
        ),
        ("Qwen3.5-9B_baseline", q35_9b, {}),
        (
            "Qwen3.5-9B_DFlash2_n16",
            q35_9b,
            {"spec_type": "draft-dflash2", "draft_model_path": q35_9b_dflash2, "draft_n_max": 16, "draft_ngl": 99},
        ),
    ]
    exp82_probes = []
    for cname, mpath, kw in probe_cfgs:
        r = _run_qwen35_probe(cname, server_bin, mpath, kw, enable_thinking=False)
        # Fallback check: if draft-dflash2 rejected a DFlash1-formatted GGUF, try draft-dflash
        if r["status"] == "error" and kw.get("spec_type") == "draft-dflash2":
            kw2 = dict(kw, spec_type="draft-dflash")
            r = _run_qwen35_probe(cname + "_fallback_dflash1", server_bin, mpath, kw2, enable_thinking=False)
        print(
            f"  [{r['config']}] status={r['status']} tps={r.get('agg_decode_tps')} vram={r.get('vram_used_mib')} "
            f"acc={r.get('draft_acceptance_pct')} ok={r.get('correct')} err={str(r.get('error',''))[:120]}",
            flush=True,
        )
        exp82_probes.append(r)

    # Evaluate zero-shot 28 unseen holdouts on the winning Qwen3.5-9B config (or 4B if 9B errored)
    ok_9b = [r for r in exp82_probes if r["status"] == "ok" and "9B" in r["config"]]
    if ok_9b:
        best_9b = max(ok_9b, key=lambda x: x["agg_decode_tps"])
        use_spec = "draft-dflash2" if "DFlash2" in best_9b["config"] and "fallback" not in best_9b["config"] else (
            "draft-dflash" if "DFlash" in best_9b["config"] else None
        )
        kw_9b = (
            {"spec_type": use_spec, "draft_model_path": q35_9b_dflash2, "draft_n_max": 16, "draft_ngl": 99}
            if use_spec
            else {}
        )
        print(f"=== EXP 8.2b: 28 Unseen Holdouts Zero-Shot on {best_9b['config']} ===", flush=True)
        exp82_h28 = _eval_holdouts_28_zeroshot(server_bin, q35_9b, kw_9b, enable_thinking=False)
        print(
            f"  [9B Holdout-28] {exp82_h28['correct']}/28 ({exp82_h28['pass1_pct']}%) @ {exp82_h28['avg_decode_tps']} tok/s "
            f"in {exp82_h28['wall_s']}s | cal={exp82_h28['logprob_calibration']}",
            flush=True,
        )
    else:
        exp82_h28 = {"status": "skipped"}

    print("=== EXP 8.3: 16k Long-Context VRAM Scaling (Gated DeltaNet vs Dense) + 3-Tier KV (-cram/-cdisk) ===", flush=True)
    exp83 = run_exp_8_3_long_context_3tier(root, server_bin, q35_4b, q25_7b)
    print("  EXP 8.3:", json.dumps(exp83, indent=2), flush=True)

    print("=== EXP 8.4: Adaptive Uncertainty Cascade (4B+DFlash -> Logprob Gate -> 7B+3LoRAs Turbo) ===", flush=True)
    exp84 = run_exp_8_4_uncertainty_cascade(root, server_bin, q35_4b, q35_4b_dflash, q25_7b, draft_7b, lora_files)
    print(
        f"  EXP 8.4: Tier1={exp84['tier1_only_correct']} @ {exp84['tier1_avg_tps']} tok/s ({exp84['tier1_vram_mib']} MiB) "
        f"| escalated={exp84['escalated_count']}/12 -> Final={exp84['cascade_final_correct']} ({exp84['cascade_final_pct']}%) "
        f"in {exp84['total_wall_s_incl_tier2_load']}s",
        flush=True,
    )

    report = {
        "exp_8_1_oracle_worker": exp81,
        "exp_8_2_qwen35_dflash_sweep": exp82_probes,
        "exp_8_2b_qwen35_9b_holdout_28": exp82_h28,
        "exp_8_3_long_context_3tier_kv": exp83,
        "exp_8_4_uncertainty_cascade": exp84,
    }
    (res_dir / "phase8_frontier_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out = run_phase8_frontier(root)
    print("PHASE8_FRONTIER_DONE")
