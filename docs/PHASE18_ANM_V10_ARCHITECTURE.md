# Phase 18 — `ANM-v10` Architecture: Zero-WDDM Direct-Split, Mass-Adaptive ColdSkip & Bookend/Prefill-Isolated Cache

**Verified Hardware:** AMD Ryzen 5 5500 (`6C/12T`) · NVIDIA RTX 4060 8 GB (`8,188 MiB`, PCIe 3.0 x8) · `1×16 GB DDR4-3200` single-channel · 1 TB NVMe SSD.  
**Reproducible Patch:** [`patches/anm_v9_v10_llama_cpp.patch`](../patches/anm_v9_v10_llama_cpp.patch) (`8` files vs `69018f9`, `+1093/-79`, UTF-8, `git -C _llama_src apply --check -R` exit `0`).  
**Raw Verified Data:**
- [`results/phase18/exp18_v10_ablation.json`](../results/phase18/exp18_v10_ablation.json) (`28/28` live runs + `28/28` `-b 1 -ub 1` KLD + `10/12` 25K context `needle=True`; the remaining `2` `Q4_K_M` 25K runs hit the `420 s` HTTP timeout)
- [`results/phase18/humaneval_100.jsonl`](../results/phase18/humaneval_100.jsonl) (official `openai/human-eval` `HumanEval/0..99`, SHA-256 `3b70d810e927c99be415ddc1ab7aef91d5b3f38f07aca8ec54f33ce30e848caf`)
- [`humaneval_100_stock_top8.json`](../results/phase18/humaneval_100_stock_top8.json), [`humaneval_100_anm_v9_coldskip.json`](../results/phase18/humaneval_100_anm_v9_coldskip.json), [`humaneval_100_anm_v10_best.json`](../results/phase18/humaneval_100_anm_v10_best.json)

---

## 1. `ANM-v10` Mechanisms (All Inactive by Default, Zero Stock Regressions)

Built directly from [AUDIT_PHASES_1_TO_17.md](AUDIT_PHASES_1_TO_17.md) and [PHASE17_SRAC_IDEA1.md](PHASE17_SRAC_IDEA1.md):

| Mechanism | Env Var (Default) | What It Solves |
| :--- | :--- | :--- |
| **Fix 17B — Zero-WDDM Direct-Split** | `ANM_SRAC_ASYNC=0`, `ANM_COLD_MIN_W=<f>`, `--moe-cache-cpu-share > 0` | Combines ColdSkip with direct `cpu_ids` CPU splits at `n_tokens == 1` without paying the Windows WDDM `cudaLaunchHostFunc` tax. |
| **Mass-Adaptive ColdSkip** | `ANM_COLD_MASS_KEEP=<f>` (`0.0`) | Reuses `w_host` (`0` extra GPU syncs) via shared `anm_filter_cold_token()`. Always preserves hits + `k=0` + misses with `w >= min_w`, then rescues top misses until `kept_mass >= mass_keep * total_mass`. |
| **Bookend Layer Protection** | `ANM_CACHE_BOOKEND_PROTECT=<N>` (`0`) | Protects layers `il < N \|\| il >= n_layer_main - N` inside `moe_cache_lru::victim()` via a two-pass search with mandatory fallback (`bookend_fallbacks`, zero abort risk). |
| **Prefill Eviction Isolation** | `ANM_CACHE_NO_EVICT_BATCH_GT=<B>` (`0`) | Routes host-layer prefill ubatches (`n_tokens > B`) through read-only `copy_experts()` so long prefills do not evict hot decode slots. |

Also incorporated all Phase 17 audit fixes (`anm_layer_filtered` per layer, `serve()` bounds checks, split `hp.parts` slots for normal vs SRAC, atomic `anm_total_sel`, NaN/Inf env sanitization, Python `registry.py`/`backend.py`/`agent.py`/`memory.py`/`server.py` fixes).

---

## 2. Verified Ablation Results (`exp18_v10_ablation.json`, 4 Tiers)

### 2.1 `Qwen3.5-35B-A3B IQ2_M` (`cache=4600 MiB`, `40L × 256E`)

| Config | Avg / Warm / Peak `tok/s` | Mean KLD ↓ (nats) | Top-1 ↑ | Skipped (all) | Rescued / Avg Mass |
| :--- | :---: | ---: | ---: | ---: | :---: |
| `Stock Top-8 CS=0` | `34.59 / 41.10 / 44.45` | `0.0000` (`PPL 8.7626`) | `100.00%` | — | — |
| `ANM-v9 ColdSkip 0.10 CS=0` | `56.41 / 58.34 / 61.50` | `0.017772` | `93.53%` | `4.4%` | — |
| `Fix17B DirectSplit Cold0.10 CS=0.5` | `51.37 / 53.09 / 53.59` | `0.017333` | `94.02%` | `4.8%` | — |
| `ANM-v10 Mass0.90 CS=0` | `57.03 / 59.37 / 61.24` | `0.016949` | `93.04%` | `3.2%` | `4,496 / 0.9423` |
| **`ANM-v10 Mass0.90 + Bookend2 CS=0`** | **`57.76 / 60.09 / 60.86`** | **`0.015173`** | **`94.31%`** | `3.1%` | `4,507 / 0.9416` |
| **`ANM-v10 Mass0.95 + Bookend2 CS=0`** | `51.00 / 52.82 / 53.42` | **`0.009892`** | **`95.59%`** | `0.2%` | `19,169 / 0.9979` |
| `ANM-v10 DirectSplit Mass0.90+Bk2 CS=0.5` | `48.56 / 50.24 / 53.20` | `0.015463` | `93.33%` | `3.4%` | `5,748 / 0.9422` |

In `Qwen3.5-35B`, **`ANM-v10 Mass0.90 + Bookend2`** strictly Pareto-dominates `ANM-v9 ColdSkip 0.10` (`+2.4%` faster, **`+67.0%`** over Stock, **`-14.6%` KLD**, higher Top-1). At `mass_keep=0.95`, KLD drops **`1.80×`** vs v9 (`0.009892`, **`95.59%` Top-1**).

### 2.2 `Qwen3-Coder-30B-A3B IQ2_M` (`cache=4400 MiB`, `48L × 128E`)

| Config | Avg / Warm / Peak `tok/s` | Mean KLD ↓ (nats) | Top-1 ↑ | Skipped (all) | Rescued / Avg Mass |
| :--- | :---: | ---: | ---: | ---: | :---: |
| `Stock Top-8 CS=0` | `40.31 / 46.62 / 51.03` | `0.0000` (`PPL 10.2116`) | `100.00%` | — | — |
| `ANM-v9 ColdSkip 0.10 CS=0` | **`59.97 / 62.37 / 63.19`** | `0.045170` | `88.33%` | `3.4%` | — |
| `Fix17B DirectSplit Cold0.10 CS=0.5` | `47.84 / 49.71 / 53.39` | `0.046222` | `88.24%` | `4.0%` | — |
| `ANM-v10 Mass0.90 CS=0` | `53.39 / 58.26 / 59.47` | `0.041783` | `89.41%` | `2.8%` | `3,441 / 0.9452` |
| `ANM-v10 Mass0.90 + Bookend2 CS=0` | `51.55 / 55.34 / 60.15` | `0.042003` | `89.51%` | `2.9%` | `4,362 / 0.9454` |
| **`ANM-v10 Mass0.95 + Bookend2 CS=0`** | `44.81 / 46.99 / 50.39` | **`0.033498`** | **`89.90%`** | `0.3%` | `20,928 / 0.9973` |
| `ANM-v10 DirectSplit Mass0.90+Bk2 CS=0.5` | `46.83 / 49.14 / 51.26` | `0.036397` | `89.51%` | `3.3%` | `5,466 / 0.9456` |

### 2.3 `Qwen3-30B-A3B IQ3_XXS` (`cache=4600 MiB`, `12.9 GB`)

| Config | Avg / Warm / Peak `tok/s` | Mean KLD ↓ (nats) | Top-1 ↑ | Skipped (all) | Rescued / Avg Mass |
| :--- | :---: | ---: | ---: | ---: | :---: |
| `Stock Top-8 CS=0` | `18.75 / 19.53 / 22.36` | `0.0000` (`PPL 8.4631`) | `100.00%` | — | — |
| `ANM-v9 ColdSkip 0.10 CS=0` | **`33.98 / 36.80 / 43.95`** | `0.049356` | `89.80%` | `6.2%` | — |
| `Fix17B DirectSplit Cold0.10 CS=0.5` | `27.34 / 30.76 / 32.68` | `0.051227` | `90.59%` | `7.0%` | — |
| `ANM-v10 Mass0.90 CS=0` | `28.48 / 30.68 / 37.01` | `0.048091` | `91.18%` | `4.6%` | `8,690 / 0.9436` |
| `ANM-v10 Mass0.90 + Bookend2 CS=0` | `24.96 / 26.04 / 33.77` | `0.042239` | `90.59%` | `4.8%` | `10,850 / 0.9432` |
| **`ANM-v10 Mass0.95 + Bookend2 CS=0`** | `17.00 / 17.50 / 22.12` | **`0.032743`** | **`91.37%`** | `0.4%` | `38,513 / 0.9973` |
| `ANM-v10 DirectSplit Mass0.90+Bk2 CS=0.5` | `26.23 / 27.90 / 33.47` | `0.042265` | `91.18%` | `5.2%` | `12,986 / 0.9435` |

### 2.4 `Qwen3-30B-A3B Q4_K_M` (`cache=4400 MiB`, `18.6 GB`, 3-Tier NVMe)

| Config | Avg / Warm / Peak `tok/s` | Mean KLD ↓ (nats) | Top-1 ↑ | Uploaded (KLD) | Skipped (all) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `Stock Top-8 CS=0` | `6.99 / 7.26 / 8.02` | `0.0000` (`PPL 8.6611`) | `100.00%` | `368,897.98 MiB` | — |
| `ANM-v9 ColdSkip 0.10 CS=0` | `15.01 / 15.60 / 18.46` | `0.046900` | `89.31%` | `164,108.99 MiB` | `11.9%` |
| **`Fix17B DirectSplit Cold0.10 CS=0.5`** | **`15.30 / 17.14 / 18.35`** | `0.049781` | `89.31%` | **`92,703.20 MiB`** (`-43.5%`) | `12.8%` |
| `ANM-v10 Mass0.90 CS=0` | `11.09 / 11.31 / 13.34` | `0.041849` | `90.59%` | `230,458.22 MiB` | `7.5%` |
| `ANM-v10 Mass0.90 + Bookend2 CS=0` | `7.73 / 7.91 / 9.03` | `0.041807` | `90.59%` | `301,935.69 MiB` | `7.9%` |
| **`ANM-v10 Mass0.95 + Bookend2 CS=0`** | `5.23 / 5.30 / 5.99` | **`0.029886`** | **`91.86%`** | `443,821.29 MiB` | `0.6%` |
| `ANM-v10 DirectSplit Mass0.90+Bk2 CS=0.5` | `9.67 / 10.74 / 11.64` | `0.039970` | `90.20%` | `167,454.21 MiB` | `8.2%` |

*(Honest note on `Bookend2`: pinning 4 full layers consistently lowers KLD across all tiers with `bookend_fallbacks=0`, but in `Q4_K_M` on an 8 GB GPU it consumes a large share of the `4.4 GB` cache, dropping hit rate from `88.37% → 84.90%` and throughput from `11.09 → 7.73 tok/s`. Use `Bookend=0/1` on tight `Q4_K_M` tiers.)*

---

## 3. Official Coding Benchmark — `HumanEval/0..99` (`Qwen3-Coder-30B-A3B`)

![ANM Phase 18 HumanEval-100 & ANM-v10 Scorecard](../results/scorecards/anm_phase18_humaneval100_v10_scorecard.png)

Strict parity: `Qwen3-Coder-30B-A3B-Instruct-UD-IQ2_M.gguf`, `cache=4400 MiB`, `threads=6`, `ctx=4096`, `temp=0.0`, `seed=42`, `max_tokens=512`, `cache_prompt=False`, no DFlash, `5.0 s` execution timeout.

| Config (JSON) | Pass@1 | Avg / Med `tok/s` | Avg / Med TTFT (ms) | Wall (s) | Errors (`syn / asr / to / rt`) | ColdSkip Telemetry |
| :--- | :---: | :---: | :---: | ---: | :---: | :--- |
| [`stock_top8`](../results/phase18/humaneval_100_stock_top8.json) | **`95/100 (95.0%)`** | `13.66 / 13.25` | `2,782.9 / 2,622.8` | `1,598.29` | `2 / 1 / 0 / 2` | — |
| [`anm_v9_coldskip`](../results/phase18/humaneval_100_anm_v9_coldskip.json) (`ANM_COLD_MIN_W=0.10`) | `92/100 (92.0%)` | **`19.48 / 19.23`** (`+42.6%`) | `3,005.9 / 2,810.2` | **`1,212.28`** (`-24.2%`) | `6 / 1 / 0 / 1` | `421,131 / 817,672` (`51.5%` misses, `6.1%` all) |
| [`anm_v10_best`](../results/phase18/humaneval_100_anm_v10_best.json) (`anm_v10_mass_bookend`) | `92/100 (92.0%)` | `14.95 / 14.86` (`+9.4%`) | **`2,689.4 / 2,483.8`** | `1,508.16` (`-5.6%`) | **`1`** `/ 6 / 0 / 1` | `310,981 / 962,066` (`32.3%` misses, `4.3%` all) |

`ANM-v10` cut syntax errors **`6 → 1`** (`-83.3%` vs `v9`) and achieved the lowest TTFT (`2,689 ms`), while `ANM-v9 ColdSkip` achieved the fastest wall time (`1,212 s`, `-24.2%` vs Stock) — directly motivating Phase 19's `ANM-SpecGate v2` and Phase 20's `ANM-DualGraph + SurgicalGate`.
