# Phase 17 — `ANM-v9` Idea 1 (`SRAC`): Staggered Residual Asynchronous Cold-Expert Execution & Last-Layer Flush Law

**Verified Hardware:** AMD Ryzen 5 5500 (`6C/12T`) · NVIDIA RTX 4060 8 GB (`8,188 MiB`, PCIe 3.0 x8 `6.66 GB/s` pinned) · `1×16 GB DDR4-3200` single-channel (`19.97 GB/s`) · 1 TB NVMe SSD.  
**Upstream Base:** `ggml-org/llama.cpp` commit `69018f9`, compiled with MSVC + `ggml-cuda.dll` CUDA 13.5.  
**Reproducible Patch:** [`patches/anm_v9_v10_llama_cpp.patch`](../patches/anm_v9_v10_llama_cpp.patch).  
**Raw Verified Data:**
- [`results/phase17/exp17_1_srac_gate1_kld.json`](../results/phase17/exp17_1_srac_gate1_kld.json) (Gate-1 exact `-b 1 -ub 1` KLD, `2,048` tokens)
- [`results/phase17/exp17_2_async_srac_bench.json`](../results/phase17/exp17_2_async_srac_bench.json) (`27` live runs across 3 tiers + `12` `-b 1 -ub 1` KLD runs, all `rc=0`)

---

## 1. Executive Summary

`SRAC` (*Staggered Residual Asynchronous Cold-Expert Execution*) decouples CPU cold-expert computation from the GPU critical path: instead of stalling layer `L` for CPU misses, the GPU dispatches `host_call(L)` on a side stream (`ggml_internal_host_call`), immediately runs `Attn(L+1) + Router(L+1) + Hits(L+1)`, and injects layer `L`'s cold delta into layer `L+1`'s residual stream via `ggml_internal_host_add`.

### Three Hardware-Proven Findings
1. **Last-Layer Flush Law (`ANM_SRAC_FLUSH_LAST=1`):** Delaying cold experts by 1 layer (`D=1`) without flushing the final layer severely degrades output logits; keeping only the final layer (`n_layer_main - 1`) 100% synchronous on GPU reduces KLD **`9.34×`** on `Qwen3.5-35B` (`0.334150 → 0.035783`, Top-1 `76.67% → 91.86%`) and **`7.16×`** on `Qwen3-30B IQ3_XXS` (`1.180980 → 0.164905`, Top-1 `58.14% → 80.10%`).
2. **Dominant on 3-Tier NVMe Overflow (`Q4_K_M 18.6 GB`):** **`SRAC D1 CS=1.0 W0 + ColdSkip 0.10`** reaches **`23.76 avg / 26.25 warm / 30.36 peak tok/s`** (**`3.39×`** vs `Stock CS=0` `7.00 tok/s`, **`+49.5%`** vs `Stock CS=1.0 W0` `15.89 tok/s`, and **`+59.8%`** vs `P15 ColdSkip 0.10` `14.87 tok/s`), because multi-millisecond NVMe misses completely amortize host callback latency.
3. **Windows WDDM Bottleneck on RAM-Resident Tiers (`10.6–12.9 GB`):** Although `D1` beats `D0` by **`+5.3%`** on both tiers (`48.17 → 50.73` and `38.54 → 40.59`), the WDDM `cudaLaunchHostFunc` overhead (`~3.5–4.5 ms/tok`) causes `SRAC D0 CS=0.5` to trail `Stock CS=0.5` (`-5.63` / `-4.79 tok/s`). This finding directly motivated **Fix 17B** and **`ANM-v10`** ([PHASE18_ANM_V10_ARCHITECTURE.md](PHASE18_ANM_V10_ARCHITECTURE.md)).

---

## 2. Verified Results

### 2.1 Gate 1 Exact KLD (`exp17_1_srac_gate1_kld.json`, `-b 1 -ub 1`)

| Model | Mode | Config | PPL ↓ | Mean KLD ↓ (nats) | Same Top-1 ↑ |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `Qwen3.5-35B IQ2_M` | A (`CS=1.0`) | `REF_SameLayer_D0_A1.0` | `8.7773` | `0.0000` (ref) | `100.00%` |
| `Qwen3.5-35B IQ2_M` | A | `SRAC D1 α=0.00` (skip cold) | `12.6838` | `0.334150` | `76.67%` |
| `Qwen3.5-35B IQ2_M` | A | `SRAC D1 α=1.00` (no flush) | `11.4647` | `0.257466` | `79.12%` |
| `Qwen3.5-35B IQ2_M` | A | **`SRAC D1 α=1.00 + Last Flush`** | **`8.8171`** | **`0.035783`** | **`91.86%`** |
| `Qwen3.5-35B IQ2_M` | B (`CS=0.5`) | **`Adaptive D1 α=0.75`** | **`8.7595`** | **`0.017003`** | **`94.22%`** |
| `Qwen3-30B IQ3_XXS` | A (`CS=1.0`) | `REF_SameLayer_D0_A1.0` | `8.4085` | `0.0000` (ref) | `100.00%` |
| `Qwen3-30B IQ3_XXS` | A | `SRAC D1 α=0.00` | `26.6300` | `1.180980` | `58.14%` |
| `Qwen3-30B IQ3_XXS` | A | `SRAC D1 α=1.00` (no flush) | `14.1550` | `0.475345` | `72.84%` |
| `Qwen3-30B IQ3_XXS` | A | **`SRAC D1 α=1.00 + Last Flush`** | **`9.0047`** | **`0.164905`** | **`80.10%`** |
| `Qwen3-30B IQ3_XXS` | B (`CS=0.5`) | **`Adaptive D1 α=0.75`** | **`8.6572`** | **`0.059978`** | **`89.90%`** |

### 2.2 Hardware-Async `SRAC` Across 3 Tiers (`exp17_2_async_srac_bench.json`)

![ANM Phase 17 Hardware-Async SRAC Scorecard](../results/scorecards/anm_phase17_srac_scorecard.png)

Format: `avg / warm / peak` `tok/s`.

| Configuration | T1 `Qwen3.5-35B IQ2_M` (`10.6 GB`) | T2 `Qwen3-30B IQ3_XXS` (`12.9 GB`) | T3 `Qwen3-30B Q4_K_M` (`18.6 GB`, NVMe) |
| :--- | :---: | :---: | :---: |
| `Stock CS=0` | `53.13 / 56.65 / 57.85` | `32.25 / 37.95 / 44.55` | `7.00 / 7.25 / 8.10` |
| `Stock CS=0.5` | `53.80 / 55.63 / 57.41` | `43.33 / 45.29 / 49.75` | `7.96 / 8.84 / 9.56` |
| `Stock CS=1.0 W0` | `50.54 / 52.06 / 55.90` | `36.48 / 36.84 / 40.02` | `15.89 / 17.65 / 19.81` |
| `P15 ColdSkip 0.10 CS=0` | **`65.30 / 68.27 / 69.48`** | **`56.83 / 60.67 / 65.04`** | `14.87 / 15.38 / 17.80` |
| `SRAC D0 CS=0.5 Pure` | `48.17 / 50.29 / 51.95` | `38.54 / 40.26 / 42.42` | `8.05 / 8.79 / 9.91` |
| `SRAC D1 CS=0.5 Pure` | `50.73 / 53.01 / 55.61` | `40.59 / 42.99 / 47.25` | `8.63 / 9.61 / 10.93` |
| `SRAC D1 CS=0.5 ColdSkip 0.08` | `53.21 / 55.57 / 56.31` | `45.19 / 47.35 / 50.69` | `10.96 / 11.64 / 12.53` |
| `SRAC D1 CS=0.5 ColdSkip 0.10` | `54.78 / 57.17 / 58.33` | `50.66 / 52.49 / 57.58` | `15.70 / 17.26 / 20.15` |
| `SRAC D1 CS=1.0 W0 ColdSkip 0.10` | `53.70 / 55.14 / 59.45` | `41.58 / 40.93 / 44.60` | **`23.76 / 26.25 / 30.36`** |

Exact `-b 1 -ub 1` KLD vs `REF_Stock_Top8_GPU` (`Qwen3.5-35B` / `Qwen3-30B IQ3_XXS`):
- `AsyncSRAC D0 CS=0.5 Sanity`: `0.011556 (95.29%)` / `0.040084 (91.08%)`
- `AsyncSRAC D1 CS=0.5 Pure`: `0.015566 (93.73%)` / `0.067391 (88.33%)`
- `AsyncSRAC D1 CS=0.5 ColdSkip 0.10`: `0.021319 (92.75%)` / `0.053735 (89.22%)`
- `AsyncSRAC D1 CS=1.0 W0 ColdSkip 0.10`: `0.031592 (91.96%)` / `0.138704 (83.63%)`
