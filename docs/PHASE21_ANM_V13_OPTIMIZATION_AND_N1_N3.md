# Phase 21 — `ANM-v13` Pure Engine Optimizations, `N1 HotSet`, `N3` Precision Promotion, MLA Reuse Fix & Official HumanEval Validation

**Hardware:** Consumer desktop — AMD Ryzen 5 5500 (`6C/12T`), NVIDIA RTX 4060 8 GB (`8,188 MiB`, PCIe 3.0 x8 `6.66 GB/s`), `1×16 GB DDR4-3200`, 1 TB NVMe (`2.29 GB/s` QD4).  
**Base Runtime:** `llama.cpp` `69018f9` (`b13718`, CUDA 13.5).  
**Patch:** [`patches/anm_v13_llama_cpp.patch`](../patches/anm_v13_llama_cpp.patch) (`16` files, `+3,664/-236`, reverse-check verified).

---

## 1. What Changed in `ANM-v13` (Pure C++/CUDA Engine)

Phase 21 shifts focus from adding layers to **closing every open scientific validation item from Phase 20** (`AutoQ2K` exact `-b 1` KLD and `HumanEval/0..99` under `ANM-v12/v13`) and eliminating measured bottlenecks in `_llama_src`:

1. **`N3` — Router-Weighted Q4 Precision Promotion (`ANM_SHADOW_PROMOTE_W=0.30`):**
   - When `AutoQ2K` (universal 1-file `Q2_K` shadow) serves cold misses on an NVMe-overflow `Q4_K_M` model, raw frequency-only promotion (`P0`/`P6`) initially showed `0.1806` / `0.1185` exact `-b 1` KLD vs `Stock Q4_K_M`.
   - `N3` reads the already-synchronized router weights (`w_host`, **zero extra GPU syncs, zero double compute**): high-weight cold misses (`w >= 0.30`, or `0.75×` on bookend Top-1) promote directly into full `Q4_K_M` Hot VRAM, while tail misses (`w < 0.06`) remain in fast `Q2_K` shadow without wasting hot slots.
   - **Result:** Cuts `AutoQ2K` exact KLD by **`2.97×`** (`0.1806 → 0.0608`), beating Unsloth's imatrix `UD-IQ2_M` (`0.0945`) by **`-35.7%`** from a single GGUF file.

2. **`N1` — Cross-Session HotSet Persistence (`ANM_HOTSET=1`):**
   - Compact `~12 KB` binary (`ANMH` v1, `<model>.anm_hotset.bin`) periodically snapshots the top hot + shadow `(layer, expert)` pairs ranked by `lru.crf` and preloads both VRAM banks before token #1 (`0.0000` quality impact).
   - **Result:** Prompt-0 decode jumps **`2.09×–2.74×`** across 3 distinct MoE families (`Qwen3-Coder`: `25.39 → 56.04 tok/s`, `Qwen3.5-35B`: `18.52 → 50.74 tok/s`, `GLM-4.7-Flash`: `15.62 → 32.63 tok/s`) with `3.5–4.1 s` total boot time.

3. **Upstream MLA Graph-Reuse Bugfix (`_llama_src/src/llama-graph.cpp:798`):**
   - Diagnosed why `GLM-4.7-Flash` (`deepseek2` MLA) reported `dual_reuses = 0 / 600` in Phase 20: `build_attn_inp_k_impl()` builds a raw KQ mask (`self_attn_mask.rows == nullptr`), yet `llm_graph_input_attn_k::can_reuse_impl()` called `can_reuse_attn_mask()` which rejected reuse whenever `kv_unified + fused_kv_rows` was active.
   - Checking `can_reuse_kq_mask()` when `self_attn_mask.rows == nullptr` restored **`597/600` (`99.5%`) graph reuse**, yielding a **`+14.1%` free speedup** on `GLM-4.7-Flash` (`34.25 warm / 36.10 peak tok/s` = **`2.09×` Stock**) with `0.0000` quality change.

4. **Engine Micro-Optimizations & `H6` Bookend Guard:**
   - **Opt A (`sync_draft_map` Epoch Cache):** skips `O(L×E)` map scans + 3 PCIe uploads when `anm_cache_epoch == anm_draft_synced_epoch`.
   - **Opt B (Fast Parallel `AutoQ2K` Builder):** persistent thread pool + double-buffered async NVMe writer reduces one-time shadow build from `250.9 s → 204.9 s` (`1.22×`, AVX2 compute-bound on 6C/12T).
   - **Opt C (Relaxed Shadow VRAM Cap):** raised from `25%` → `60%` of `--moe-cache-mib`, allowing `1,600–2,200 MiB` compact `Q2_K` shadow residency inside the same `4,800 MiB` budget and doubling `SpecGate` `fast_pct` (`28.3% → 56.8%`) on `17.3 GB Q4_K_M`.
   - **`H6` Lightweight (`ANM_SURGICAL_BOOKEND_BOOST=0.10`):** tightens `SurgicalGate` mass threshold on the first 2 and last 2 layers (`0 µs` overhead).

---

## 2. Exact `-b 1` KLD & Live Throughput on `Qwen3-30B-A3B Q4_K_M` (`17.3 GB` NVMe)

Source: [`results/phase21/exp21_1_autoq2k_kld_and_v13_sweep.json`](../results/phase21/exp21_1_autoq2k_kld_and_v13_sweep.json) (Ref = `Stock Q4_K_M`, `PPL = 11.3851`, `Stock warm = 6.24 tok/s`, `peak = 6.94 tok/s`, `6,777 MiB` VRAM).

| Configuration (`AutoQ2K` 1-File on `17.3 GB Q4_K_M`) | Exact KLD vs Q4 ↓ | Top-1 Match ↑ | WikiText-2 PPL ↓ | Shadow PCIe (MiB) |
|---|---:|---:|---:|---:|
| `Stock Q4_K_M` (NVMe Reference) | `0.0000` | `100.00%` | `11.385` | — |
| `Pure UD-IQ2_M` (Unsloth imatrix baseline, Phase 20) | `0.0945` | `86.27%` | `11.556` | — |
| `AutoQ2K_Exact_P0` (raw un-imatrixed Q2_K, no N3) | `0.1806` | `80.59%` | `12.535` | `207,665` |
| `AutoQ2K_Exact_P6` (Phase 20 freq-only promotion) | `0.1185` | `84.90%` | `12.003` | `108,095` |
| **`AutoQ2K_N3_WProm030`** (`ANM_SHADOW_PROMOTE_W=0.30`) | **`0.0635`** (`-64.9%`) | **`88.04%`** | **`11.110`** | `102,556` |
| **`AutoQ2K_N3_VRAM1200`** (`N3 + 1200 MiB Shadow VRAM`) | **`0.0608`** (`-35.7%` vs IQ2M) | **`88.63%`** | `11.423` | `80,635` |
| `AutoQ2K_N3_VRAM1800` (`N3 + 1800 MiB Shadow VRAM`) | `0.0682` | `88.63%` | `11.170` | `57,682` |
| `ANM-v13 Full (Dual+Surg0.75+H6+AutoQ2K+N3)` | `0.0713` (`-24.5%` vs IQ2M) | `87.26%` | `11.439` | `54,496` |

### Live Decode Throughput on `17.3 GB Q4_K_M` (4-Prompt Suite, `4,800 MiB` Cache)

| Configuration | Prompt-0 | Avg tok/s | Warm tok/s | Peak tok/s | Warm Speedup | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| `Stock Q4_K_M` (Phase 20 ref, `4600 MiB`) | `5.30` | `6.00` | `6.24` | `6.94` | `1.00×` | `6,777 MiB` |
| `V13 AutoQ2K Exact N3 + HotSet` (**No SpecGate**) | `5.33` | `16.59` | `20.35` | `23.30` | **`3.26×`** | `6,796 MiB` |
| `V13 AutoQ2K VRAM1600` (Cold → `N1 HotSet`) | `6.29 → 8.80` (`+40%`) | `16.78 → 18.07` | `20.28 → 21.16` | `25.69` | **`3.39×`** | `6,814 MiB` |
| **`V13 AutoQ2K VRAM2200 + N1 HotSet`** | `8.22` | **`19.68`** (`3.28×`) | **`23.51`** | **`29.87`** (`4.30×`) | **`3.77×`** | `6,818 MiB` |

---

## 3. Official Coding Benchmarks (`HumanEval/0..99` & `17.3 GB Q4_K_M HumanEval/0..24`)

Strict fairness parity (`temp=0.0`, `seed=42`, identical `--cache-mib` per model, isolated Python test runner, `cache_prompt=False`).  
Sources: [`humaneval_100_anm_v13_dual_surg.json`](../results/phase21/humaneval_100_anm_v13_dual_surg.json), [`humaneval_25_q4km_stock.json`](../results/phase21/humaneval_25_q4km_stock.json), [`humaneval_25_q4km_anm_v13.json`](../results/phase21/humaneval_25_q4km_anm_v13.json).

| Model & Suite | Engine | Pass@1 | Avg Decode | Median Decode | Wall Time | Mean Pred Tok | Peak VRAM | Errors (`syn/ast/rt`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `Qwen3-Coder-30B IQ2_M` (`HE-100`, `4400 MiB`) | Stock `llama.cpp` Top-8 | `95/100` (`95.0%`) | `13.66 tok/s` (`1.00×`) | `13.25 tok/s` | `1,598.3 s` | `184.3` | `7,010 MiB` | `2 / 1 / 2` |
| `Qwen3-Coder-30B IQ2_M` (`HE-100`, `4400 MiB`) | `ANM-v11 SpecGate v2` | `91/100` (`91.0%`) | `24.29 tok/s` (`1.78×`) | `23.30 tok/s` | `1,026.0 s` | `178.1` | `6,812 MiB` | `6 / 2 / 1` |
| `Qwen3-Coder-30B IQ2_M` (`HE-100`, `4400 MiB`) | `ANM-v13.0 Fast` (`Dual+Surg+H6+HotSet`) | `91/100` (`91.0%`) | `53.11 tok/s` (`3.89×`) | `52.30 tok/s` (`3.95×`) | `459.4 s` (`3.48×`) | `185.7` | `6,115 MiB` (`-895`) | `6 / 2 / 1` |
| **`Qwen3-Coder-30B IQ2_M` (`HE-100`, `4400 MiB`)** | **`ANM-v13.1 Balanced` (`Top1Miss≤2`)** | **`94/100` (`94.0%`)** | **`45.60 tok/s` (`3.34×`)** | **`45.37 tok/s` (`3.42×`)** | **`503.6 s` (`3.17×`)** | **`186.1`** | **`6,120 MiB` (`-890`)** | **`3 / 2 / 1`** |
| `Qwen3-30B Q4_K_M` (`17.3 GB`, `HE-25`, `4600 MiB`) | Stock `llama.cpp` Top-8 | `25/25` (`100.0%`) | `6.36 tok/s` (`1.00×`) | `6.41 tok/s` | `716.7 s` | `150.2` | `6,391 MiB` | `0 / 0 / 0` |
| `Qwen3-30B Q4_K_M` (`17.3 GB`, `HE-25`, `4600 MiB`) | `ANM-v13.0 Fast` (`AutoQ2K+N3`, Cold) | `23/25` (`92.0%`) | `36.59 tok/s` (`5.75×`) | `40.50 tok/s` (`6.32×`) | `273.5 s` (`2.62×`) | `153.2` | `6,404 MiB` | `2 / 0 / 0` |
| **`Qwen3-30B Q4_K_M` (`17.3 GB`, `HE-25`, `4600 MiB`)** | **`ANM-v13.1 Balanced` (`Top1Miss≤2+HotSet`)** | **`24/25` (`96.0%`)** | **`33.25 tok/s` (`5.23×`)** | **`37.38 tok/s` (`5.83×`)** | **`280.5 s` (`2.55×`)** | **`156.9`** | **`6,405 MiB`** | **`1 / 0 / 0`** |

- **`ANM-v13.1` (`Balanced` preset, `ANM_SPECGATE_MAX_TOP1_MISS=2`)** halves syntax errors (`6 → 3` vs Stock `2`), reaching **`94/100` (`94.0%`, within 1 task of Stock `95/100`) at `45.60 tok/s` (`3.34×`)** and **`24/25` (`96.0%`, `0` assertion/runtime errors) on `17.3 GB Q4_K_M` at `33.25/37.38 tok/s` (`5.23×/5.83×`)**.
- **Single-Variable Usability (`ANM_PROFILE=exact|balanced|fast`):** All 12+ tuning knobs are packaged into one C++ preset that inspects MoE weight `bpw` and live RAM automatically (auto-downgrades fragile `<2.15 bpw` quants to `exact`; auto-enables `AutoQ2K+N3` + pinned `CUDA_Host` staging when MoE weights exceed 75% of free RAM).
- **Standalone Upstream PR (`patches/upstream_pr_mla_graph_reuse_fix.patch`):** Verified on **pure Stock `llama.cpp`** (`GLM-4.7-Flash`, zero ANM hooks): `graphs reused: 0 → 317/320 (99.1%)`, warm decode `28.67 → 39.83 tok/s (+38.9%)`. See [`docs/UPSTREAM_PR_MLA_GRAPH_REUSE.md`](UPSTREAM_PR_MLA_GRAPH_REUSE.md).

- On `Qwen3-Coder-30B`, `ANM-v13` achieves **identical Pass@1 (`91/100`) and error profile (`6/2/1`) as `SpecGate v2`** while running **`2.19×` faster than `SpecGate v2` and `3.89×` faster than Stock** (`459.4 s` vs `1,598.3 s` wall, `-895 MiB` VRAM, `dual_reuse = 18,116/18,276 = 99.1%`, `SurgicalGate` skipped `55.1%` of layers).
- On `17.3 GB Q4_K_M` (cold-started with no pre-warmed hotset), both syntax errors occurred in the first 5 cold-warmup problems (`#0` and `#4`); problems **`#5..#24` passed `20/20` (`100.0%`)** at `38–51 tok/s`, averaging **`36.59 tok/s` (`5.75×` Stock)** and **`40.50` median (`6.32×` Stock)** with `0` assertion errors.

---

## 4. Multi-Architecture `N1 HotSet`, 27K Needle Prefill & `H4` Lookahead Probe

Sources: [`exp21_2_multiarch_hotset_and_24k.json`](../results/phase21/exp21_2_multiarch_hotset_and_24k.json), [`exp21_3_h4_lookahead_overlap.json`](../results/phase21/exp21_3_h4_lookahead_overlap.json).

### Multi-Architecture `N1 HotSet` + MLA Graph-Reuse Fix
| Model (`RTX 4060 8 GB`) | Cold P0 → HotSet P0 | Cold Avg → HotSet Avg | Warm / Peak (HotSet) | DualGraph Reuse | Boot (HotSet) |
|---|---:|---:|---:|---:|---:|
| `Qwen3-Coder-30B IQ2_M` (`qwen3moe`) | `25.39 → 56.04` (**`2.21×`**) | `45.69 → 56.02` | `56.01 / 58.50 tok/s` | `596/600` (`99.3%`) | `3.53 s` (`2,665` exp) |
| `Qwen3.5-35B IQ2_M` (`Gated DeltaNet`) | `18.52 → 50.74` (**`2.74×`**) | `34.44 → 48.62` | `47.91 / 50.74 tok/s` | `593/600` (`98.8%`) | `4.14 s` (`4,539` exp) |
| `GLM-4.7-Flash IQ2_M` (`MLA Reuse Fix`) | `15.62 → 32.63` (**`2.09×`**) | `26.52 → 33.84` | `34.25 / 36.10 tok/s` | `597/600` (`0→99.5%`) | `3.82 s` (`1,272` exp) |

### 27K Filled-Context Needle-in-a-Haystack (`26,957` Tokens, `Qwen3.5-35B IQ2_M`)
- **Stock `-ub 256` (`4500 MiB` cache):** Prefill **`116.34 s`** (`231.7 tok/s`), wall `117.39 s`, `needle = True`, post-27K decode `48.84 tok/s`.
- **`ANM-v13 -ub 1024 + NoEvict>8 + HotSet` (`4100 MiB` cache):** Prefill **`57.91 s`** (`465.5 tok/s`, **`2.01×` faster**), wall `59.21 s` (`1.98×`), **`needle = True`**, post-27K decode `40.12 tok/s`.
- *Honest VRAM limit:* `-ub 2048` exceeded 8 GB compute headroom at 28K context (`cache=3600 MiB` OOM on reserve).

### Offline `H4` Lookahead `L → L+1` Expert Overlap Probe (Zero Parameters, `512` Real Tokens)
Applying `Router_{L+1}(h_L)` directly to layer `L`'s input (`0` extra parameters, `0` training; random baseline = `6.25%`):
- **`Qwen3-30B Q4_K_M` (`128E, Top-8`):** `L0→L1` `56.46%` (cos `0.673`), **`L20→L21` `89.45%` Top-8 / `92.97%` mass / `99.76%` Top-16** (cos `0.914`), **`L40→L41` `89.33%` Top-8 / `93.73%` mass / `99.63%` Top-16** (cos `0.924`).
- **`GLM-4.7-Flash IQ2_M` (`64E, Top-4, MLA`):** `L20→L21` `76.95%` Top-4 / `81.86%` mass / `99.02%` Top-16 (cos `0.913`), **`L40→L41` `88.41%` Top-4 / `88.29%` Top-1 / `93.31%` mass / `100.00%` Top-16** (cos `0.952`).
- Held-out linear Ridge predictors (`44–65%`) underperformed zero-parameter `Router_{L+1}(h_L)` due to high-dimensional overfitting, validating zero-parameter `L → L+1` async lookahead prefetching as the cleanest candidate for `ANM-v14`.
