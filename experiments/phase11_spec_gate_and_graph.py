"""Phase 11A — Confidence-Gated DFlash (`--spec-draft-p-min` + `--spec-draft-n-ubatch`),
Browser-Safe VRAM (`4900/5300 MiB`), `iq4_nl` vs `q4_0` KV Cache, True <15 ms Socket Abort,
Graph-Connected Hippocampus, and Pure Reflexive Tool-Calling Proof.
"""

from __future__ import annotations

import json
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from anm.core.agent import UniversalAgent
from anm.core.backend import UniversalEngine
from anm.core.memory import ConversationMemory, IdleConsolidator
from anm.core.registry import ModelProfile, discover_models
from anm.core.sandbox import PersistentSandbox
from experiments.phase10_extreme_moe import SPEED_PROBES_30B, _check_pure_answer


def _eval_6probes(
    label: str,
    server_bin: Path,
    profile: ModelProfile,
    sb: PersistentSandbox,
    max_tokens: int = 512,
    extra_html_probe: bool = False,
) -> dict[str, Any]:
    try:
        with UniversalEngine(server_bin, profile) as eng:
            rows = []
            tot_dn, tot_da, passed = 0, 0, 0
            tot_wall = 0.0
            for pid, prompt in SPEED_PROBES_30B:
                res = eng.chat_complete(
                    [
                        {"role": "system", "content": "You are an exact, concise senior engineer. Follow instructions strictly."},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=max_tokens,
                    temperature=0.0,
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
                        "finish_reason": res.finish_reason,
                        "tps": res.decode_tps,
                        "ttft_ms": res.ttft_ms,
                        "wall_ms": res.wall_ms,
                        "draft_n": res.draft_n,
                        "draft_acc": res.draft_accepted,
                    }
                )

            html_check: dict[str, Any] = {}
            if extra_html_probe:
                hres = eng.chat_complete(
                    [
                        {"role": "system", "content": "Eres un desarrollador web senior. Entrega código limpio y completo en un bloque ```html ... ```."},
                        {
                            "role": "user",
                            "content": "Crea un archivo HTML completo (CSS y JS integrados) para un lector de cómics con login simulado, tarjetas de cómics, guardado de progreso en localStorage y visor simple.",
                        },
                    ],
                    max_tokens=3072,
                    temperature=0.15,
                    logprobs=False,
                )
                html_check = {
                    "tokens": hres.predicted_tokens,
                    "tps": hres.decode_tps,
                    "ttft_ms": hres.ttft_ms,
                    "wall_ms": hres.wall_ms,
                    "finish_reason": hres.finish_reason,
                    "complete_html": ("</html>" in hres.text.lower()) and (hres.finish_reason != "length"),
                }

            code_tps = [r["tps"] for r in rows[:3] if r["tps"] > 0]
            prose_tps = [r["tps"] for r in rows[3:] if r["tps"] > 0]
            all_tps = [r["tps"] for r in rows if r["tps"] > 0]
            return {
                "label": label,
                "status": "ok",
                "startup_ms": eng.startup_ms,
                "warmup_ms": eng.warmup_ms,
                "vram_mib": eng.vram_used_mib,
                "free_vram_mib": max(0, 8188 - eng.vram_used_mib),
                "pure_score": f"{passed}/{len(SPEED_PROBES_30B)}",
                "pure_pct": round(100.0 * passed / len(SPEED_PROBES_30B), 1),
                "avg_tps": round(sum(all_tps) / max(len(all_tps), 1), 2),
                "code_avg_tps": round(sum(code_tps) / max(len(code_tps), 1), 2),
                "prose_avg_tps": round(sum(prose_tps) / max(len(prose_tps), 1), 2),
                "peak_tps": round(max(all_tps, default=0.0), 2),
                "total_wall_s": round(tot_wall / 1000.0, 2),
                "draft_acc_pct": round(100.0 * tot_da / tot_dn, 1) if tot_dn > 0 else None,
                "html_probe": html_check or None,
                "probes": rows,
            }
    except Exception as exc:
        return {"label": label, "status": "error", "error": str(exc)[:600]}


def run_exp_11_3_socket_cancel_graph_and_tool(root: Path, server_bin: Path, profile: ModelProfile) -> dict[str, Any]:
    """Verify <20 ms socket-abort cancel, GraphMemory persistence across chats, and pure reflexive math."""
    out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        dbp = Path(td) / "hippo_graph.sqlite"
        mem = ConversationMemory(dbp, keep_recent_turns=4)
        idle = IdleConsolidator()
        elock = threading.Lock()
        try:
            with UniversalEngine(server_bin, profile) as eng:
                for i in range(6):
                    mem.add_turn(
                        f"Turno {i}: Proyecto ANM corre en RTX 4060 8 GB con estética monocromática.",
                        f"Entendido paso {i}, presupuesto VRAM 5300 MiB confirmado.",
                    )
                # 1. Idle consolidation + SQLite GraphMemory persistence
                idle.schedule(eng, mem, elock, "u5", "a5", confidence="Alta")
                deadline = time.perf_counter() + 25.0
                while mem.consolidations_done == 0 and time.perf_counter() < deadline:
                    time.sleep(0.15)
                idle.cancel()
                g_stats = mem.graph.stats()
                recalled = mem.recall_persistent_notes("Proyecto ANM RTX 4060")

                # 2. Measure TRUE socket-level cancel latency mid-generation!
                mem.add_turn("Extra 1", "Resp 1")
                mem.add_turn("Extra 2", "Resp 2")
                mem.add_turn("Extra 3", "Resp 3")
                idle.schedule(eng, mem, elock, "Extra 3", "Resp 3", confidence="Alta")
                time.sleep(0.70)  # Let consolidation actually start streaming on GPU!
                cancel_ms = idle.cancel()

                out["idle_graph"] = {
                    "consolidations_done": mem.consolidations_done,
                    "turns_after": len(mem.history) // 2,
                    "graph_nodes": g_stats["nodes"],
                    "graph_edges": g_stats["edges"],
                    "cross_session_recall_hits": len(recalled),
                    "socket_cancel_ms": cancel_ms,
                    "cancel_under_30ms": cancel_ms < 30.0,
                    "summary_preview": mem.consolidated_summary[:220],
                }
        finally:
            idle.cancel()
            mem.close()

    # 3. Pure Reflexive `<run_python>` tool proof on exact arithmetic (`3787443 * 342 = 1,295,305,506`)
    agent = UniversalAgent(root, initial_model="qwen3_30b_moe", enable_idle_worker=False)
    try:
        rec: dict[str, Any] = {}
        for ev in agent.stream_turn("Cuanto es exactamente 3787443 * 342? Usa <run_python> si lo necesitas para dar el número exacto sin errores.", use_history=False):
            if ev["type"] == "done":
                rec = ev["record"]
        ans = str(rec.get("answer", ""))
        digits_clean = ans.replace(",", "").replace(".", "").replace(" ", "")
        out["reflexive_tool_math"] = {
            "used_reflexive_tool": rec.get("used_reflexive_tool"),
            "sandbox_ok": rec.get("sandbox_ok"),
            "sandbox_ms": rec.get("sandbox_ms"),
            "exact_1295305506": "1295305506" in digits_clean,
            "no_hallucinated_1294802466": "1294802466" not in digits_clean,
            "decode_tps": rec.get("decode_tps"),
            "confidence": rec.get("confidence"),
            "answer_preview": ans[:260],
        }
    finally:
        agent.close()
    return out


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    server_bin = root / "bin" / "llama-cpp" / "llama-server.exe"
    out_path = root / "results" / "phase11" / "phase11a_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    profs = discover_models(root)
    coder_base = profs["qwen3_coder_30b"]
    q30_base = profs["qwen3_30b_moe"]
    sb = PersistentSandbox(timeout_s=5.0)
    results: dict[str, Any] = {}

    try:
        print("=== EXP 11.1: Confidence-Gated DFlash (`p-min` + `n-ubatch=64`) on Qwen3-Coder-30B ===", flush=True)
        exp11_1 = []
        coder_configs = [
            (
                "Coder30B_5300_K6_noDFlash",
                replace(coder_base, moe_cache_mib=5300, spec_type=None, draft_model_path=None, draft_n_max=None, draft_p_min=None, draft_n_ubatch=None),
            ),
            (
                "Coder30B_4900_K6_DFlash_p000_ub64",
                replace(coder_base, moe_cache_mib=4900, draft_p_min=0.0, draft_n_ubatch=64),
            ),
            (
                "Coder30B_4900_K6_DFlash_p035_ub64",
                replace(coder_base, moe_cache_mib=4900, draft_p_min=0.35, draft_n_ubatch=64),
            ),
            (
                "Coder30B_4900_K6_DFlash_p055_ub64",
                replace(coder_base, moe_cache_mib=4900, draft_p_min=0.55, draft_n_ubatch=64),
            ),
        ]
        for lbl, prof in coder_configs:
            r = _eval_6probes(lbl, server_bin, prof, sb, max_tokens=512)
            exp11_1.append(r)
            print(
                f"  [{lbl}] avg={r.get('avg_tps')} code={r.get('code_avg_tps')} prose={r.get('prose_avg_tps')} "
                f"peak={r.get('peak_tps')} acc={r.get('draft_acc_pct')}% vram={r.get('vram_mib')}MiB score={r.get('pure_score')}",
                flush=True,
            )
        results["exp_11_1_gated_dflash"] = exp11_1

        print("\n=== EXP 11.2: Browser-Safe 5300 MiB + KV `q4_0` vs `iq4_nl` + 3072-tok HTML Comic Reader ===", flush=True)
        exp11_2 = []
        for lbl, ctk in [("Qwen3_30B_5300_K6_q4_0", "q4_0"), ("Qwen3_30B_5300_K6_iq4_nl", "iq4_nl")]:
            p = replace(q30_base, moe_cache_mib=5300, cache_type_k=ctk, cache_type_v=ctk)
            r = _eval_6probes(lbl, server_bin, p, sb, max_tokens=512, extra_html_probe=True)
            exp11_2.append(r)
            hp = r.get("html_probe") or {}
            print(
                f"  [{lbl}] avg={r.get('avg_tps')} code={r.get('code_avg_tps')} prose={r.get('prose_avg_tps')} "
                f"peak={r.get('peak_tps')} vram={r.get('vram_mib')}MiB score={r.get('pure_score')} "
                f"html_ok={hp.get('complete_html')} ({hp.get('tokens')} tok @ {hp.get('tps')} tok/s)",
                flush=True,
            )
        results["exp_11_2_kv_and_html"] = exp11_2

        print("\n=== EXP 11.3: <15 ms Socket Cancel + Graph-Connected Hippocampus + Pure Reflexive Math ===", flush=True)
        r11_3 = run_exp_11_3_socket_cancel_graph_and_tool(root, server_bin, q30_base)
        results["exp_11_3_socket_graph_tool"] = r11_3
        print("  [11.3]", json.dumps(r11_3, ensure_ascii=False), flush=True)

        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved -> {out_path}", flush=True)
    finally:
        sb.close()


if __name__ == "__main__":
    main()
