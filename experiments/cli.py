"""Interactive low-VRAM Turbo CLI for ANM-v5 (Phase 7).

Resource-first + high-throughput defaults for RTX 4060 8 GB + Ryzen 5 5500 + 16 GB RAM:
- Fast Lane (7B Q4_K_M + 3 GGUF LoRAs + Q8_0 KV + 4 threads + hybrid ngram/Coder-0.5B speculative):
  ~111 tok/s avg on suite_12 at ~5.26 GB VRAM (~2.86 GB free!), or `--ultra-light` (`ngram-cache` only:
  ~73.8 tok/s at ~4.85 GB VRAM / 3.33 GB free!).
- Hybrid Deterministic->Semantic Router (<0.1 ms) + GraphMemory (0 MB VRAM).
- Optional `--allow-deep`: mutually exclusive escalation to Qwen3-30B-A3B with native Dynamic Hot-Expert
  VRAM Cache (`--moe-cache-fit` -> ~59 tok/s @ 6.48 GB VRAM, or `--ultra-light` -> 40 tok/s @ 4.80 GB VRAM).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from anm.cema_runtime import CemaOrchestrator
from anm.engine import Domain, PersistentMemory
from anm.graph_memory import GraphMemory
from anm.llm_backend import LlamaServerBackend
from experiments.phase2_agent import SHARED_CORE_PREFIX


def _discover_loras(lora_dir: Path) -> tuple[list[Path], dict[Domain, int]]:
    candidates: list[tuple[Domain, Path]] = [
        ("systems", lora_dir / "anm_roofline_star_r16.gguf"),
        ("code", lora_dir / "anm_code_star_r8.gguf"),
        ("data", lora_dir / "anm_data_star_r8.gguf"),
    ]
    paths: list[Path] = []
    mapping: dict[Domain, int] = {}
    for dom, p in candidates:
        if p.exists():
            mapping[dom] = len(paths)
            paths.append(p)
    return paths, mapping


def run_cli(
    ask: str | None = None,
    force_audit: bool = False,
    allow_deep: bool = False,
    ultra_light: bool = False,
) -> None:
    root = Path(__file__).resolve().parent.parent
    server_bin = root / "bin" / "llama-cpp" / "llama-server.exe"
    model_7b = root / "models" / "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    model_30b = root / "models" / "Qwen3-30B-A3B-Instruct-2507-UD-IQ2_M.gguf"
    draft_7b = root / "models" / "drafts" / "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf"
    lcd_path = root / "results" / "anm_ngram_lookup.bin"
    lora_paths, lora_map = _discover_loras(root / "models" / "loras")
    mem = PersistentMemory(root / "results" / "anm_live_memory.sqlite")
    gmem = GraphMemory(root / "results" / "anm_graph_memory.sqlite")

    use_neural_draft = (not ultra_light) and draft_7b.exists()
    mode_tag = "ANM-v5 Turbo" if use_neural_draft else "ANM-v5 Ultra-Light"
    spec_type = "ngram-cache,draft-simple" if use_neural_draft else "ngram-cache"

    print(
        f"[{mode_tag}] Loading {model_7b.name} (Q8_0 KV, 4t, spec={spec_type}) + {len(lora_paths)} GGUF LoRAs...",
        flush=True,
    )
    try:
        llm = LlamaServerBackend(
            server_bin,
            model_7b,
            n_gpu_layers=99,
            ctx_size=4096,
            threads=4,
            cache_type_k="q8_0",
            cache_type_v="q8_0",
            ubatch_size=256,
            lora_paths=lora_paths,
            lora_init_without_apply=True,
            spec_type=spec_type,
            draft_model_path=draft_7b if use_neural_draft else None,
            draft_n_max=10 if use_neural_draft else None,
            draft_ngl=99 if use_neural_draft else None,
            draft_p_min=0.4 if use_neural_draft else None,
            lookup_cache_dynamic=lcd_path,
        )
        llm.start()
        try:
            orch = CemaOrchestrator(
                fast_llm=llm,
                memory=mem,
                deep_llm=None,
                max_repairs=2,
                lora_domain_ids=lora_map,
            )
            print(
                f"[{mode_tag}] Ready in {llm.startup_ms:.0f} ms | VRAM={llm.vram_used_mib} MiB "
                f"| LoRAs={list(lora_map.keys())} | Graph={gmem.stats()}\n",
                flush=True,
            )

            def handle_query(q: str) -> None:
                nonlocal llm, orch
                recalled = gmem.multi_hop_retrieve(q, top_k=2)
                dom, r_ms = orch.router.route(q)
                if dom == "general":
                    if lora_paths:
                        llm.set_lora_adapters([{"id": i, "scale": 0.0} for i in range(len(lora_paths))])
                    hint = (
                        "\nRelevant graph memory:\n" + "\n".join(f"- {r['summary']}" for r in recalled)
                        if recalled
                        else ""
                    )
                    res = llm.chat_complete(
                        messages=[{"role": "system", "content": SHARED_CORE_PREFIX + hint}, {"role": "user", "content": q}],
                        max_tokens=512,
                        temperature=0.2,
                        cache_prompt=True,
                    )
                    print(f"\n[domain=general | lora=none | route={r_ms:.1f}ms | {res.decode_tps:.1f} tok/s]")
                    print(res.text.strip(), "\n")
                    return

                tr = orch.solve("live", q, force_audit=force_audit, allow_deep_escalation=False)

                # Mutual-exclusion Deep Lane escalation with Dynamic Hot-Expert MoE Cache (~40-59 tok/s!)
                if allow_deep and model_30b.exists() and (not tr.final_answer or (tr.audited and not tr.dual_agreed)):
                    print(f"[{mode_tag}] Escalating to 30B-A3B MoE Hot-Cache (freeing 7B VRAM first)...", flush=True)
                    llm.stop()
                    moe_kw = (
                        {"cpu_moe": True, "moe_cache_mib": 3200, "moe_cache_cpu_share": 0.4}
                        if ultra_light
                        else {"moe_cache_fit": True}
                    )
                    with LlamaServerBackend(
                        server_bin,
                        model_30b,
                        n_gpu_layers=99,
                        ctx_size=3072,
                        threads=4,
                        cache_type_k="q8_0",
                        cache_type_v="q8_0",
                        ubatch_size=256,
                        **moe_kw,
                    ) as deep_llm:
                        deep_orch = CemaOrchestrator(fast_llm=deep_llm, memory=mem, max_repairs=2)
                        tr = deep_orch.solve("live_deep", q, force_audit=True, allow_deep_escalation=False)
                        tr.lane_used = "deep_30b_moe_hotcache"
                    llm.start()
                    orch = CemaOrchestrator(fast_llm=llm, memory=mem, max_repairs=2, lora_domain_ids=lora_map)

                if tr.final_answer and tr.winning_code:
                    gmem.record_experience(
                        exp_id=f"{tr.routed_domain}_{abs(hash(q)) % 100000}",
                        domain=tr.routed_domain,
                        prompt=q,
                        verified_code=tr.winning_code,
                        answer=tr.final_answer,
                        adapter_used=tr.routed_domain if tr.routed_domain in lora_map else "base",
                    )

                print(
                    f"\n[lane={tr.lane_used} | domain={tr.routed_domain} | route={tr.route_ms:.1f}ms | "
                    f"audited={tr.audited} | agreed={tr.dual_agreed} | {tr.avg_decode_tps:.1f} tok/s | {tr.total_wall_ms:.0f} ms]"
                )
                print(f"ANSWER: {tr.final_answer}\n")

            if ask:
                handle_query(ask)
                return

            print("Type your prompt (or 'exit' to quit):")
            while True:
                try:
                    q = input("anm> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not q or q.lower() in ("exit", "quit"):
                    break
                handle_query(q)
        finally:
            llm.stop()
    finally:
        gmem.close()
        mem.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="ANM-v5 Turbo Low-VRAM Multi-LoRA Interactive CLI")
    ap.add_argument("--ask", type=str, default=None, help="Run a single query and exit.")
    ap.add_argument("--audit", action="store_true", help="Force independent second-pass audit.")
    ap.add_argument("--allow-deep", action="store_true", help="Allow mutual-exclusion escalation to 30B-A3B MoE Hot-Cache.")
    ap.add_argument("--ultra-light", action="store_true", help="Keep VRAM <=4.85 GB (0 MB ngram speculative + 3.2 GB MoE cache).")
    args = ap.parse_args()
    run_cli(ask=args.ask, force_audit=args.audit, allow_deep=args.allow_deep, ultra_light=args.ultra_light)
