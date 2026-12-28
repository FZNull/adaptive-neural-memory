# ANM Forensic Audit — Phases 1 through 17

**Date:** 2026-12-27  
**Scope:** Full read-only forensic review of Phases 1–17 reports, Python core (`anm/` and `anm/core/`), `tests/test_anm.py`, the C++/CUDA diff in `_llama_src` (`llama.cpp 69018f9`), and all verified JSON benchmark artifacts under `results/`.  
**Reference Hardware:** AMD Ryzen 5 5500 (`6C/12T`), NVIDIA RTX 4060 8 GB (`8,188 MiB`, PCIe 3.0 x8 `6.66 GB/s`), `1×16 GB DDR4-3200` single-channel (`19.97 GB/s`), 1 TB NVMe SSD (`2.29 GB/s` QD4 unbuffered).

---

## 1. Executive Findings

1. **Silicon-proven wins (Phases 1–17):**
   - **Cache-Aware Cold-Miss Skip (`ANM_COLD_MIN_W=0.10`, unrenormalized)** + host-side cache path (`LLAMA_MOE_CACHE_IN_GRAPH=0`, `KLD = 0.0000`, `100%` Top-1) strictly Pareto-dominates `Static Top-6`: **`1.89×–3.68×` lower real KLD** (`-b 1 -ub 1`), **`3.01×`** on A100 `122B Q4_K_M` (`25.90` vs `8.61 tok/s`), and **`2.32×`** on `Qwen3-30B Q4_K_M` (`12.98` vs `5.59 tok/s`).
   - **SRAC Gate-1 (`exp17_1`) passed via the Last-Layer Flush Law (`ANM_SRAC_FLUSH_LAST=1`)**: KLD drops **`9.34×`** on `Qwen3.5-35B` (`0.3342 → 0.0358`, `Top-1 91.86%`) and **`7.16×`** on `Qwen3-30B IQ3_XXS` (`1.1810 → 0.1649`, `Top-1 80.10%`).
   - **Adversarial hardening (`ANM-v8.3`):** Win32 Job Object fail-closed sandbox (`512 MiB` / `1` active process), CSRF/DNS-rebinding defenses, `--api-key` + `--no-slots` backend lock, and SQLite FTS5/BM25 WAL memory.
2. **Primary bottleneck identified in Phase 17:** On Windows WDDM 16 GB (`!in_graph`), `cudaLaunchHostFunc` incurs `~3.5–4.5 ms/tok` across 40–48 layers (`15–20×` higher than early analytical assumptions), limiting `SRAC` on RAM-resident tiers while excelling on NVMe overflow (`3.39×`).
3. **Actionable bugs audited and resolved in Phase 18 (`ANM-v10`):**
   - **C++ (`_llama_src/src/`):** silently disabled `ANM_COLD_MIN_W` when `ANM_SRAC_ASYNC=0 && share_q > 0`; sticky global `anm_copy_filtered` flag; missing bounds check in `serve()`; shared `hp.parts` slot collision between normal and SRAC; non-atomic `anm_total_sel`; duplicate `[ANM-v9 Async SRAC]` log lines; lack of bookend layer protection and prefill eviction isolation.
   - **Python (`anm/core/`):** legacy `Static Top-6` defaults on 3 MoE profiles; `apply_ctx_mode(..., "32k")` overwriting `16K` tight-RAM profiles; missing Phase 17/18 env var wiring in `backend.py`; `<run_python>` prompt emitted when `enable_tools=False` on `/v1/*`; aborted turns persisted to memory; `/v1/chat/completions` dropping multi-turn history, `system` prompt, and `usage.prompt_tokens`.

---

## 2. Documented Negative & Superseded Results (Preserved for Rigor)

- **Dense `>8 GB` offloading / blind prefetch (Phase 1):** `0.02–0.07 tok/s` for dense 70B–100B on 8 GB VRAM + 16 GB RAM; blind prefetch increased SSD reads by `+60%` with `0` hits.
- **Multiline GBNF over 152K vocab (Phase 3.5):** collapsed GPU decode from `53 → ~1 tok/s`.
- **Static `0.5 + 0.5` Multi-LoRA blending (Phase 5) & `systems_v2` / `ORPO v3` LoRAs (Phases 7–8):** rejected at regression gate (`1/2` composite tasks).
- **Classic draft / `ngram-cache` / mismatched `DFlash` on MoE (Phases 7 & 10):** regressed throughput due to union-of-experts CPU blowup (`40.0 → 30.1 tok/s` with `Qwen3-0.6B`; `64.8 → 52.8 tok/s` with `ngram-cache`).
- **`iq4_nl` KV cache & static `-ncmoe`/`-ot` pinning (Phases 11A–11B):** `iq4_nl` broke long-sequence FA fast path (`10.22` vs `72.73 tok/s`); static pinning fell off the cache cliff (`13.4–19.3` vs `52.9 tok/s`).
- **Early small-sample conclusions corrected in Phase 14:** `Top-6` has real KLD (`+0.051–0.060` nats, not 0% loss); `IQ3_XXS` (`0.0837` nats) genuinely beats `IQ2_M` (`0.1145` nats) despite noisy `n=10` probes.
- **Synchronous CPU Nested Bit-Planes `P1` (Phases 15–16):** strong quality (`0.0724` nats at `Top-3`) but DDR4 bandwidth capped full 48-layer decode at `16.04 tok/s`; kept as a quality PoC.

---

## 3. Resolution Status

All P0 and P1 items from this audit were fixed, unit-tested, and verified in **Phase 18** ([PHASE18_ANM_V10_ARCHITECTURE.md](PHASE18_ANM_V10_ARCHITECTURE.md)), **Phase 19** ([PHASE19_ANM_SPECCACHE_SPECGATE.md](PHASE19_ANM_SPECCACHE_SPECGATE.md)), and **Phase 20** ([PHASE20_THEORY1_THEORY2_UNIVERSAL.md](PHASE20_THEORY1_THEORY2_UNIVERSAL.md)). Legacy research modules (`anm/engine.py`, `anm/llm_backend.py`, `anm/cema_runtime.py`, `anm/v9_prototype.py`) remain isolated from the hardened `anm/core/` production path and Rust `harness/`.
