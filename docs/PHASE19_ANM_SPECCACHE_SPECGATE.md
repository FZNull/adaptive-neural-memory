# Phase 19 — `ANM-v11`: `ANM-SpecCache`, `ANM-SpecGate v2` (Dual GPU Router-Mass + Logit Gate) & Multi-Architecture Proof

**Date:** 2026-12-28  
**Hardware:** AMD Ryzen 5 5500 (`6C/12T`), NVIDIA RTX 4060 OC 8 GB (`8,188 MiB`, PCIe 3.0 x8 `6.66 GB/s`), 16 GB DDR4-3200 single-channel (`19.97 GB/s`), 1 TB NVMe SSD (`2.29 GB/s`).  
**Verified C++ Patch:** [`patches/anm_v11_speccache_specgate_llama_cpp.patch`](../patches/anm_v11_speccache_specgate_llama_cpp.patch) (`143,784 B`, base `llama.cpp 69018f9`, `git apply --check -R` exit `0`).  
**Monochrome Scorecard:** [`results/scorecards/anm_phase19_speccache_specgate_scorecard.png`](../results/scorecards/anm_phase19_speccache_specgate_scorecard.png).

---

## 1. Objective

Before building the universal Rust harness, Phase 19 investigated whether we could break the speed/fidelity Pareto frontier on VRAM-oversized MoEs **with zero external draft model (`+0` VRAM)** and **universally across MoE architectures** (`Qwen3 MoE`, `Qwen3.5 Hybrid Gated DeltaNet`, and `GLM-4.7-Flash MLA MoE`).

---

## 2. Finding #1: `ANM-SpecCache` and the Cold-Tail Disjointness Law

We implemented `--spec-type draft-speccache` directly inside `llama.cpp` (`common/speculative.cpp`, `src/llama-moe-cache.cpp`) using a `24 KB` GPU-resident slot map (`draft_map_bank`) that drafts $K$ tokens in a **single split-free CUDA graph (`0` `copy()` callbacks, `0` WDDM syncs, `0` PCIe/NVMe transfers)**, followed by exact `Top-8` batch verification of $K+1$ tokens.

### Verified Results (`results/phase19/exp19_1_speccache_gate.json`)
- **Zero-VRAM draft quality confirmed:**
  - `Qwen3-Coder-30B-A3B IQ2_M`: **`94.0%–94.3%`** acceptance, mean accepted length **`6.18` (`K=6`)** to **`6.91–8.61` (`K=8`)** at **`+0 MiB` VRAM** (`6578` vs `6584 MiB`) and **`85.5 tok/s`** raw draft speed.
  - `Qwen3-30B-A3B Q4_K_M` (`17.3 GB` NVMe): **`86.9 tok/s`** raw draft (**`13.2×`** vs Stock `6.56 tok/s`), **`78%–87%`** acceptance (`mean len = 4.07–4.42`).
- **Partial falsification on net lossless throughput — Cold-Tail Disjointness Law:**
  - On `Qwen3-30B Q4_K_M` (NVMe), strictly lossless net speed increased only **`+7.5%`** (`6.56 → 6.97 avg / 7.31 warm tok/s` at `K=4`).
  - **Physical root cause:** `Stock Top-8` (`n=1`) uploads `179.5 MiB/tok` (`65.2` misses/tok, `83.0%` hit rate); `SpecCache K=4` (`n=5`, `4.07` accepted) still uploads `169.2 MiB/tok` (`61.6` misses/tok — only **5.7% less NVMe I/O**). Once `ClassLRU` captures the Zipfian head (`83%–96%`), remaining cold misses are nearly disjoint across consecutive tokens, so batch verification cannot amortize cold-tail I/O. We also identified and fixed an upstream `llama.cpp` bug in `moe_cache_lru::plan()` (`clock[il] += n_tokens` over-penalized repeated hot experts when `n_tokens > 1`).

---

## 3. Finding #2: `ANM-SpecGate` and the Cold-Specialist Confident Hallucination Theorem

To harness the `85–110 tok/s` pure-VRAM draft without paying `Top-8` verification on trivial tokens, we built **`ANM-SpecGate`** inside `libllama` (`llama_context::decode`), including **`0.001 ms` in-VRAM 1-token rollback for `Qwen3.5` Gated DeltaNet** (extending `rs_replay_keep` to `n_seq_tokens == 1`).

### A. Universal 5-Model / 3-Architecture Benchmark (`results/phase19/exp19_2_specgate_bench.json`)

| Model (Size / Family / Tier) | Stock `Top-8` (`tok/s ↑`) | `ANM-v9 ColdSkip 0.10` (`tok/s ↑`) | `SpecGate 0.65` Exact-FB (`tok/s ↑`) | `SpecGate 0.80 + ColdSkip` (`tok/s ↑`) | Best Gain vs Stock |
|---|---|---|---|---|---|
| **`Qwen3-30B Q4_K_M`** (17.3 GB · Qwen3 · **NVMe**) | `6.68` (pk `7.68`) | `13.50` (`2.02×`) | **`16.28`** (pk `17.87` · **`2.44×`**) | **`21.00`** (pk **`24.75`** · **`3.14×`**) | **`3.14×`** |
| **`Qwen3-30B IQ3_XXS`** (12.0 GB · Qwen3 · Tight RAM) | `16.50` (pk `21.96`) | `30.28` (`1.83×`) | **`33.21`** (pk `40.23` · **`2.01×`**) | **`38.45`** (pk **`44.91`** · **`2.33×`**) | **`2.33×`** |
| **`GLM-4.7-Flash IQ2_M`** (10.2 GB · **MLA MoE**) | `16.36` (pk `18.37`) | `16.92` (`1.03×` stalled) | **`25.40`** (pk **`28.66`** · **`1.55×`**) | `21.42` (`1.31×`) | **`1.55×` where `v9` stalled** |
| **`Qwen3-Coder-30B IQ2_M`** (10.1 GB · Qwen3) | `30.26` (pk `40.18`) | `42.48` (`1.40×`) | **`40.23`** (pk `46.03` · **`1.33×`**) | `39.47` (`1.30×`) | `1.33×` exact fallback |
| **`Qwen3.5-35B IQ2_M`** (10.6 GB · **Hybrid DeltaNet**) | `30.87` (pk `33.43`) | `42.39` (`1.37×`) | **`35.01`** (pk `38.17` · **`1.13×`**) | `33.94` (`1.10×`) | `1.13×` (`0.001 ms` rollback) |

### B. Exact `-b 1` KLD vs `Stock Top-8` (1,024 tokens)

| Model | Config | PPL (`↓`) | Mean KLD (`↓`) | Same Top-1 (`↑`) | Fast % (0 PCIe) |
|---|---|---|---|---|---|
| `Qwen3-Coder-30B IQ2_M` | `Stock_Top8` (Ref) | `13.652` | `0.0000` | `100.00%` | `0.0%` |
| `Qwen3-Coder-30B IQ2_M` | `ANM_v9_ColdSkip0.10` | `13.468` | `0.0442` | `88.63%` | — |
| `Qwen3-Coder-30B IQ2_M` | **`SpecGate_0.90_S16`** | **`13.452`** | **`0.0315` (-28.7% vs v9)** | **`92.35%` (+3.72 pp)** | `31.2%` |
| `Qwen3-Coder-30B IQ2_M` | **`SpecGate_0.80_S16`** | `13.798` | **`0.0366` (-17.2% vs v9)** | **`91.77%` (+3.14 pp)** | `37.5%` |
| `GLM-4.7-Flash IQ2_M` | `Stock_Top8` (Ref) | `12.962` | `0.0000` | `100.00%` | `0.0%` |
| `GLM-4.7-Flash IQ2_M` | `ANM_v9_ColdSkip0.10` | `12.800` | `0.0411` | `88.43%` | — |
| `GLM-4.7-Flash IQ2_M` | **`SpecGate_0.90_S16`** | **`12.908`** | `0.0580` | **`89.02%` (+0.59 pp)** | `31.2%` |
| `GLM-4.7-Flash IQ2_M` | `SpecGate_0.65_S24` | `13.320` | `0.0743` | **`88.82%`** | `43.0%` |

---

## 4. Official `HumanEval/0..99` (`N = 100`) & `ANM-SpecGate v2` (Dual GPU Gate)

Running logit-only `SpecGate v1` ($p_1 \ge 0.80$) on official `HumanEval/0..99` (`Qwen3-Coder-30B IQ2_M`, `cache=4400 MiB`, `temp=0.0`, `seed=42`, no DFlash) surged to **`52.53 tok/s` (`3.85×`, peak `73.3`)**, with only `4` assertion errors and `0` runtime/timeout errors — yet `pass@1` dropped to **`77/100`** due to **`19` syntax errors** (`'(' was never closed`). When a rare syntax-specialist expert was cold, the remaining generic experts voted with false high confidence ($p_1 \ge 0.80$) for a single `)`.

**Architectural fix (`ANM-SpecGate v2`, `+48 KB` + `384 B` VRAM, 0 splits, 0 extra syncs):** added a GPU hit mask (`draft_hit_bank`) and metrics buffer (`draft_metrics_bank`) computing exact in-VRAM router mass inside the draft graph. A fast token is accepted only if **both** gates pass: $p_1 \ge 0.80$ **AND** $\text{avg\_mass} \ge 0.85$ with $\min_\ell \text{mass}_\ell \ge 0.35$.

| Configuration (`Qwen3-Coder-30B IQ2_M`, `4400 MiB`) | `pass@1` (`↑`) | `avg / med tok/s` (`↑`) | Speedup vs Stock (`↑`) | Wall Time (`↓`) | Errors (`syn / asr / to / rt`) |
|---|---|---|---|---|---|
| **`Stock Top-8`** (Phase 18) | **`95 / 100` (`95.0%`)** | `13.66 / 13.25` | `1.00×` | `1,598.3 s` (26.6 m) | `2 / 1 / 0 / 2` |
| `ANM-v10 Mass0.90+Bookend2` (Phase 18) | `92 / 100` (`92.0%`) | `14.95 / 14.86` | `1.09×` | `1,508.2 s` (25.1 m) | `1 / 6 / 0 / 1` |
| `ANM-v9 ColdSkip 0.10` (Phase 18) | `92 / 100` (`92.0%`) | `19.48 / 19.23` | `1.43×` | `1,212.3 s` (20.2 m) | `6 / 1 / 0 / 1` |
| `ANM-v11 SpecGate v1` (Logit-Only `0.80`) | `77 / 100` (`77.0%`) | **`52.53 / 52.00`** (pk `73.3`) | **`3.85×`** | **`651.8 s` (10.9 m)** | `19 / 4 / 0 / 0` |
| **`ANM-v11 SpecGate v2` (Dual GPU Mass+Logit)** | **`91 / 100` (`91.0%`)** *(+14 pp vs v1)* | **`24.29 / 23.30`** (pk `43.2`) | **`1.78×`** | **`1,026.0 s` (17.1 m)** | `6 / 2 / 0 / 1` |

Across all `17,600` generated tokens in `SpecGate v2`, **`72.6%` (`12,776`)** ran 100% in VRAM with zero PCIe transfers, and **`4,269` of `4,707`** rollbacks were caught by the GPU router-mass gate vs only `438` by logit probability — proving the router-mass gate is the true cold-specialist detector.
