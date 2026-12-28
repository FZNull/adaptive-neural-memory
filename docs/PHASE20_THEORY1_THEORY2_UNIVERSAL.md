# Phase 20 — Universal `ANM-v12`: Theory 1 (`DualGraph` + `SurgicalGate`), Theory 2 (`ColdShadow` Dual-Precision) & Rust Harness Redesign

**Date:** 2026-12-28  
**Hardware:** AMD Ryzen 5 5500 (`6C/12T`), NVIDIA RTX 4060 OC 8 GB (`8,188 MiB`, PCIe 3.0 x8 `6.66 GB/s`), 16 GB DDR4-3200 (`19.97 GB/s`), 1 TB NVMe SSD (`2.29 GB/s`).  
**Verified Unified C++ Patch:** [`patches/anm_v12_theory1_theory2_llama_cpp.patch`](../patches/anm_v12_theory1_theory2_llama_cpp.patch) (`216,050 B`, `git apply --check -R` exit `0`).  
**Monochrome Scorecard:** [`results/scorecards/anm_phase20_theory1_theory2_scorecard.png`](../results/scorecards/anm_phase20_theory1_theory2_scorecard.png).

---

## 1. Theory 1 — `ANM-DualGraph` + `ANM-SurgicalGate` (100% Universal Across MoE Families)

Implemented directly in `llama-context.cpp` and `llama-moe-cache.cpp` with zero per-model constants (`n_layer`, `n_expert`, `n_expert_used` are derived dynamically from any MoE GGUF):
- **`ANM-DualGraph` (`ANM_DUAL_GRAPH=1`):** maintains a persistent secondary `ggml_backend_sched` (`sched_draft`, ~`6 MiB` VRAM overhead) dedicated to the split-free 1-token draft graph alongside the primary verification scheduler (`G_surgical`). Eliminates repeated graph rebuild/reallocation overhead (`~17.5 ms × 2` per rollback) with **`99.8%` graph reuse (`599/600`)** and **zero quality change (bit-exact)**.
- **`ANM-SurgicalGate` (`ANM_SURGICAL_TAU=0.75–0.80`, `ANM_SURGICAL_TOP1=1`):** uses per-layer GPU router-mass telemetry (`draft_metrics_bank`) plus a live cascade guard inside `copy()`. Only layers missing a cold specialist (`m_l < τ` or Top-1 missing) fetch experts over PCIe/NVMe; the remaining **`50%–78%` healthy layers skip uploads and stop evicting hot experts from VRAM**.

### Measured Throughput Across 4 MoE Architectures (`results/phase20/exp20_1_theory1_surgicalgate.json`)

| Model / Architecture | `SpecGate v2` (Phase 19) | **T1A: DualGraph (0 Loss)** | **T1B: Dual + Surgical 0.80** | **T1C: Dual + Surgical 0.75 + Conf** | T1 Gain vs Phase 19 |
|---|---:|---:|---:|---:|---:|
| **`Qwen3-Coder-30B IQ2_M`** *(qwen3moe)* | `28.27` / `31.75` warm | **`35.89` / `40.06`** (`+27.0%`) | **`37.43` / `40.79`** (`+32.4%`, `63.9%` skip) | `36.59` / **`41.78`** (pk `45.42`, `78.1%` skip) | **`+32.4%` avg / `+41.8%` pk** |
| **`Qwen3.5-35B IQ2_M`** *(Hybrid DeltaNet)* | `27.83` / `28.79` warm | **`35.89` / `37.45`** (`+29.0%`, `+0 MiB`) | `36.81` / `38.39` (`+32.3%`, `75.9%` skip) | **`39.76` / `41.04`** (pk `42.84`, `77.5%` skip) | **`+42.9%` avg / `+44.9%` pk** |
| **`GLM-4.7-Flash IQ2_M`** *(MLA MoE)* | `13.79` / `14.15` warm | **`15.80` / `16.38`** (`+14.6%`) | `17.50` / `17.75` (`+26.9%`, `67.2%` skip) | **`18.64` / `19.22`** (pk `20.93`, `65.5%` skip) | **`+35.2%` avg / `+35.8%` warm** |
| **`Qwen3-30B Q4_K_M`** *(17.3 GB NVMe)* | `7.67` / `7.85` warm | **`8.29` / `8.60`** (`+8.1%`) | `9.35` / `9.80` (`+21.9%`, `49.8%` skip) | **`9.44` / `9.86`** (`+23.1%`) | **`+23.1%` avg / `+25.6%` warm** |

### Exact KLD (`-b 1 -ub 1` vs `Stock Top-8`)
- **`Qwen3-Coder-30B IQ2_M`:** `SpecGate v2` (`KLD 0.01241`, `Top-1 95.69%`) → **T1A** (`0.01241`, `95.69%`, bit-exact) → **T1C Surgical** (**`KLD 0.01210`**, **`Top-1 96.47%`**, `+0.78 pp` *higher* than SpecGate v2).
- **`GLM-4.7-Flash IQ2_M`:** `SpecGate v2` (`KLD 0.02282`, `Top-1 96.08%`) → **T1B Surgical** (**`KLD 0.01849` `-19%`**, **`Top-1 96.67%`**) → **T1C** (`Top-1 97.06%`).

---

## 2. Theory 2 — Real-Activation Surrogate Lab & Universal `ANM-v12 ColdShadow` Engine

### A. Falsification of Weight Centroids / Unwhitened SVD on Real Activations (`exp20_2_theory2_*_lab.json`)
Using a universal GPU activation hook (`ANM_DUMP_MOE_ACTS`), we measured exact SwiGLU expert output reconstruction $y_e(x)$ over `412` held-out tokens in `Qwen3-30B Q4_K_M` (`L0/L20/L40`) and `GLM-4.7-Flash` (`L20/L40`):
- **Weight centroid:** `3.12% = 1/32` (pure noise; experts are nearly orthogonal in weight space, `cos ≈ 0.000–0.002`).
- **Unwhitened SVD (`r=64`):** `cos = 0.09–0.21` (`R² = 0.003–0.04`).
- **Activation-whitened SVD `T2A` ($W C_\ell^{1/2}$, `r=64`):** `2.5×–4.5×` improvement (`cos = 0.44–0.53`, `R² = 0.19–0.28`), bounded by SwiGLU nonlinearity.
- **Zero-calibration 2-bit Shadow `T2C` (100% universal):** **`cos = 0.79–0.91` (`R² = 0.49–0.75`)** and fits entirely in 16 GB system RAM.

### B. `ANM-v12 ColdShadow` + Combined `T1 + T2` on `Qwen3-30B Q4_K_M` (`17.3 GB` NVMe) (`exp20_3_theory2_coldshadow_bench.json`)

Hot `Q4_K_M` bank in VRAM (`~3.8 GiB`) + cold 2-bit shadow bank (`Q2_K`/`IQ2_M`) in VRAM (`600 MiB` carved from the same `--moe-cache-mib` budget → `+0 MiB` extra VRAM) and RAM (**0 NVMe reads** on cold tail) + Zipfian hot promotion (`ANM_SHADOW_PROMOTE=6`) + universal 1-file auto-quantizer (`ANM_SHADOW_AUTO=q2_k` with reusable `.anm_shadow_q2k.bin` cache):

| Configuration (`Qwen3-30B Q4_K_M`, `17.3 GB` NVMe) | `avg / warm / peak` (`tok/s ↑`) | Speedup vs Stock | Exact KLD vs `Q4_K_M` (`↓`) | Same Top-1 vs `Q4_K_M` (`↑`) | PPL (`↓`) | VRAM (`MiB`) |
|---|---:|---:|---:|---:|---:|---:|
| **`Stock Q4_K_M` (NVMe)** | `6.00 / 6.24 / 6.94` | `1.00×` | `0.0000` (Ref) | `100.00%` | `11.385` (Ref) | `6,777` |
| `Pure IQ2_M Stock` (2-bit baseline) | — | — | `0.09446` | `86.28%` | `11.489` | — |
| `T2 ColdShadow IQ2_M P0` (Exact Top-8, 0 NVMe) | `11.25 / 13.47 / 16.01` | `2.16×` warm | `0.05411` (`-42.7%`) | `87.26%` | `11.282` | `6,726` |
| **`T2 ColdShadow IQ2_M P6` (+ Hot Promotion)** | `11.82 / 14.76 / 17.84` | **`2.37×` warm / `2.57×` pk** | **`0.02265` (`-76.0%` vs IQ2!)** | **`91.57%` (`+5.29 pp`)** | **`10.995`** | `6,798` |
| **`T1+T2 AutoQ2K P6` (1-File Universal, cached)** | **`16.36 / 19.21 / 21.13`** | **`2.73×` avg / `3.08×` warm** | *(1 GGUF file, `11.8 s` cached boot)* | — | — | **`6,713`** |

*(First-time generation of `.anm_shadow_q2k.bin` took `250.9 s` once; subsequent cached boots take `11.8 s`. Exact KLD for `AutoQ2K` and `HumanEval/0..99` under `ANM-v12` are queued as follow-up verification.)*

---

## 3. Rust Harness Redesign & Automatic `ANM-v12` Integration (`ANM-Harness.exe` v0.3)

- **Main-Workspace Hot-Swap Model Switcher:** consolidated top nav to 3 spring-animated pills (`Agent · Download · Plugins`), added an active-model pill + `Free GPU` button in the main header, and built [`ModelSwitcherSheet.tsx`](../harness/ui/src/components/ModelSwitcherSheet.tsx) for live model switching, fidelity/context controls, ANM plan inspection, and external OpenAI API configuration.
- **Live Loading UX & Clean Scroll:** animated inline boot banner (`400 ms` polling, elapsed timer, active strategy, latest real `llama-server` log line, `Cancel` action) plus a bottom gradient fade above the composer.
- **Multi-Shard Hugging Face Hub Downloader:** groups split GGUF shards (`-00001-of-0000N`) in [`hf.rs`](../harness/src/hf.rs) and [`gguf.rs`](../harness/src/gguf.rs), downloads shards sequentially with resumable progress (`MB/s`, `ETA`, `Part k/N`, `Clear`, `Load now`), and flags incomplete local multi-shard sets.
- **Automatic `ANM-v12` Planner (`planner.rs`):** enables Theory 1 (`ANM_DUAL_GRAPH=1` + `ANM_SURGICAL_TAU`) universally for all MoEs and Theory 2 (`ANM_SHADOW_AUTO=q2_k` + `ANM_SHADOW_PROMOTE=6` + `ANM_SHADOW_VRAM_MIB=600`) automatically for NVMe-overflow heavy quants (`bpw >= 3.5`).
- **Verification:** `cargo test` `14/14 PASS`, `npm test` `8/8 PASS`, `python -m unittest` `20/20 PASS`, `impeccable detect` **`0` anti-patterns / `0` advisories**, `ANM-Harness.exe` `PE_SUBSYSTEM=2` (no console window).
