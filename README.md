# ANM — Adaptive Neural Memory (`ANM-v13` C++/CUDA Engine + Universal Rust Harness)

Applied systems research and inference engineering for running **oversized Mixture-of-Experts (MoE) LLMs (`10–122B`, `10.1–76.5 GB`) on memory-constrained GPUs** (consumer `8 GB` RTX 4060 + `16 GB` RAM, and `40 GB` A100), combining a **model-agnostic C++/CUDA patch set on top of `llama.cpp`** ([`patches/anm_v13_llama_cpp.patch`](patches/anm_v13_llama_cpp.patch)) with a **native Rust desktop harness** ([`harness/`](harness/)).

Every claim below is backed by raw JSON benchmarks in [`results/`](results/) and reproducible scorecards generated directly from those JSONs via `python -m anm scorecard`.

---

## Verified Reference Hardware
- **Desktop Consumer Target:** AMD Ryzen 5 5500 (`6C / 12T`), NVIDIA RTX 4060 8 GB (`8,188 MiB`, PCIe 3.0 x8 `6.66 GB/s` pinned), `1×16 GB DDR4-3200` single-channel (`19.97 GB/s`), 1 TB NVMe (`2.29 GB/s` unbuffered QD4).
- **Datacenter Scaling Target (Phase 16):** NVIDIA A100-SXM4-40GB (`40,960 MiB`).
- **Upstream Runtime Base:** `llama.cpp` commit `69018f9` (`b13718`, CUDA 13.5).

---

## Measured & Estimated Speedups by GPU Tier (Models Exceeding VRAM)

> Applies to **sparse MoE models (`>1.25×` GPU VRAM)** where Stock `llama.cpp` must stream cold experts over PCIe/RAM/NVMe. Dense models exceeding VRAM remain memory-bandwidth bound and are not accelerated by MoE expert caching. Rows marked **Measured** come directly from raw JSON runs in `results/`; rows marked **Projected** are roofline estimates anchored to our RTX 4060 (`8 GB`) and A100 (`40 GB`) measurements, scaled by PCIe bandwidth and VRAM hot-cache ratio.

| GPU Tier (VRAM) | Example Cards & Bus | Oversized MoE Workload (`>VRAM`) | Stock `llama.cpp` (`--moe-cache`) | `ANM-v13.1` (`ANM_PROFILE=balanced` / `fast`) | Speedup | Status |
|---|---|---|---:|---:|---:|---|
| **6 GB** | RTX 3060 Laptop / RTX 4050 (PCIe 4.0 x8) | `16B–35B` MoE (`IQ2_M` / `Q4_K_M`, `10–18 GB`) | `~5–10 tok/s` | `~16–32 tok/s` (`AutoQ2K+N3` on Q4) | **`2.5×–4.5×`** | Projected |
| **8 GB** | **RTX 4060** (PCIe 3.0 x8, 16 GB RAM) | `30B–35B` MoE `IQ2_M` (`10.1–10.6 GB`) | `13.7–30.3 tok/s` | **`45.6–58.5 tok/s`** (`94%` HE-100) | **`2.1×–3.9×`** | **Measured** |
| **8 GB** | **RTX 4060** (PCIe 3.0 x8, 16 GB RAM) | `30B` MoE `Q4_K_M` (`17.3 GB` NVMe overflow) | `6.2–6.4 tok/s` | **`33.3–40.5 tok/s`** (`96%` HE-25, `51.4` peak) | **`5.2×–6.3×`** | **Measured** |
| **12 GB** | RTX 3060 / 4070 / 4070 Super (PCIe 4.0 x16) | `30B–70B` MoE `Q4_K_M` (`17–40 GB`) | `~10–18 tok/s` | `~35–65 tok/s` | **`2.8×–4.5×`** | Projected |
| **16 GB** | RTX 4060 Ti 16G / 4080 / 5070 Ti / 5080 | `35B–122B` MoE `Q4_K_M` (`20–76 GB`) | `~7–16 tok/s` | `~25–55 tok/s` | **`2.8×–5.0×`** | Projected |
| **24 GB** | RTX 3090 / 4090 (PCIe 4.0 x16, 64 GB RAM) | `100B–235B` MoE (`IQ2_M` / `Q4_K_M`, `60–130 GB`) | `~6–12 tok/s` | `~20–42 tok/s` | **`2.8×–4.5×`** | Projected |
| **32 GB** | RTX 5090 (PCIe 5.0 x16) | `122B–400B` MoE (`76–220 GB`) | `~9–16 tok/s` | `~30–60 tok/s` | **`2.6×–4.2×`** | Projected |
| **40 GB** | **A100-SXM4-40GB** (Colab, Phase 16) | `Qwen3.5-122B-A10B Q4_K_M` (`76.54 GB`) | `8.61–9.87 tok/s` | **`25.9–28.0 tok/s`** (v9 measured; est. `35–48` v13.1) | **`2.6×–3.0×`** *(est. `3.6×–4.8×`)* | **Measured (v9)** / Projected (v13.1) |
| **80 GB** | A100-80GB / H100 / H200 | `235B–671B` MoE (`DeepSeek-V3/R1 Q4_K_M`, `140–400 GB`) | `~6–12 tok/s` | `~20–45 tok/s` | **`2.5×–4.0×`** | Projected |

*Notes: Speedup scales up when `Model / VRAM` is `1.5×–2.5×` (where Stock suffers heavy PCIe misses while `ANM-v13.1` retains the active working set in VRAM + compact `Q2_K` shadow) and peaks (`5×–6×`) when heavy `Q4_K_M` models spill past host RAM to NVMe (`AutoQ2K+N3`). Actual throughput varies with PCIe generation, host RAM channels, active experts per token (`A3B` vs `A10B+`), and context length.*

---

## Key Breakthroughs (`ANM-v13`, Phases 15–21)

0. **Phase 21 — `ANM-v13.1` (`N1 HotSet`, `N3` AutoQ2K Precision, Upstream MLA Reuse Fix, `ANM_PROFILE` & Official HumanEval Proof):**
   - **Official `HumanEval/0..99` (`Qwen3-Coder-30B IQ2_M`, `4,400 MiB` parity, RTX 4060 8 GB):**
     - **`ANM_PROFILE=balanced` (`Top1Miss≤2`):** **`94/100` (`94.0%`, within 1 task of Stock `95/100`, syntax errors halved `6 → 3`)** at **`45.60 avg / 45.37 median tok/s` (`3.34×` / `3.42×` Stock `13.66 tok/s`)**, wall time `26.6 min → 8.4 min` (`3.17×`), `-890 MiB` VRAM vs Stock.
     - **`ANM_PROFILE=fast`:** **`91/100` (`91.0%`)** at **`53.11 avg / 52.30 median tok/s` (`3.89×` / `3.95×` Stock)**, wall time **`7.7 min`** (`3.48×`), `-895 MiB` VRAM vs Stock.
   - **Official `HumanEval/0..24` on `17.3 GB Q4_K_M` (`Qwen3-30B Q4_K_M`, `4,600 MiB` parity):**
     - **`ANM_PROFILE=balanced` (`AutoQ2K+N3 + Top1Miss≤2`):** **`24/25` (`96.0%`, `0` assertion/runtime errors)** at **`33.25 avg / 37.38 median tok/s` (`5.23×` / `5.83×` vs Stock `6.36 tok/s`)**, wall time `11.9 → 4.7 min`.
     - **`ANM_PROFILE=fast`:** **`23/25` (`92.0%`, `0` assertion errors)** at **`36.59 avg / 40.50 median / 51.40 peak tok/s` (`5.75×` / `6.32×` Stock)**.
   - **`N3` Router-Weighted Precision Promotion (`ANM_SHADOW_PROMOTE_W=0.30`):** closes the `AutoQ2K` quality gap with zero extra GPU syncs — exact `-b 1` KLD vs `Q4_K_M` drops **`2.97×`** (`0.1806 → 0.0608`, **`-35.7%` better than Unsloth imatrix `UD-IQ2_M` `0.0945`**), Top-1 **`88.63%`**; with `2,200 MiB` Shadow VRAM, `17.3 GB Q4_K_M` reaches **`23.51 warm (3.77×) / 29.87 peak tok/s (4.30× Stock)`**.
   - **One-Variable Presets (`ANM_PROFILE=exact|balanced|fast`):** replaces 12+ env vars with a single model- and RAM-aware C++ preset (auto-downgrades fragile `<2.15 bpw` models to `exact`; auto-activates `AutoQ2K+N3` + pinned `CUDA_Host` staging on NVMe-overflow heavy quants).
   - **Standalone Upstream MLA Graph-Reuse PR ([`patches/upstream_pr_mla_graph_reuse_fix.patch`](patches/upstream_pr_mla_graph_reuse_fix.patch)):** 5-line fix in `llama-graph.cpp` restores MLA graph reuse on **pure Stock `llama.cpp`** (`GLM-4.7-Flash`: `graphs reused: 0 → 317/320 (99.1%)`, warm decode `28.67 → 39.83 tok/s`, **`+38.9%`** free). See [`docs/UPSTREAM_PR_MLA_GRAPH_REUSE.md`](docs/UPSTREAM_PR_MLA_GRAPH_REUSE.md).
   - **`N1 HotSet` (`~12 KB`), 27K Needle Prefill & `H4` Lookahead Probe:** Prompt-0 jumps `2.09×–2.74×` across 3 MoE families (`Qwen3-Coder` peak `59.68 tok/s`); `-ub 1024 + NoEvict>8 + HotSet` cuts 27K prefill `2.01×` (`116.3 s → 57.9 s`, `needle=True`); zero-param `Router_{L+1}(h_L)` predicts `88.4%–89.5%` Top-K (`99.6%–100%` Top-16).

1. **Phase 20A — Theory 1: `ANM-DualGraph` + `ANM-SurgicalGate` (Universal across 4 MoE Families):**
   - **`ANM-DualGraph` (`ANM_DUAL_GRAPH=1`):** keeps a persistent 1-token draft scheduler (`sched_draft`, `+0–6 MiB` VRAM, **99.8% graph reuse**) alongside the full verification graph, eliminating graph rebuild overhead with **0.0000 quality loss** (`+15%–30%` free speedup over `SpecGate v2`).
   - **`ANM-SurgicalGate` (`ANM_SURGICAL_TAU=0.75–0.80`):** on token fallback, repairs **only the layers whose VRAM router-mass fell below `τ` or missed Top-1** (skipping **50%–78%** of layers with a live cascade guard).
   - **Measured on 4 distinct MoE families (RTX 4060 8 GB, warm decode vs `SpecGate v2`):** `Qwen3.5-35B IQ2_M` (Gated DeltaNet) `28.79 → 41.04 tok/s` (**+42.5%**, peak `42.84`), `Qwen3-Coder-30B IQ2_M` `31.75 → 41.78 tok/s` (**+31.6%**, peak `45.42`), `GLM-4.7-Flash IQ2_M` (MLA MoE) `14.15 → 19.22 tok/s` (**+35.8%**, peak `20.93`), `Qwen3-30B Q4_K_M` (`17.3 GB` NVMe) `7.85 → 9.86 tok/s` (**+25.6%**).
   - **Quality improves alongside speed:** skipping healthy layers prevents evicting hot working-set experts from VRAM — `GLM-4.7-Flash` exact `-b 1` KLD drops **-19%** (`0.0228 → 0.0185`, Top-1 up to **`97.06%`**) and `Qwen3-Coder-30B` Top-1 rises `+0.78 pp` to **`96.47%`**.

2. **Phase 20B — Theory 2: `ANM-v12 ColdShadow` Dual-Precision Engine + Universal 1-File `AutoQ2K`:**
   - **Real-activation lab (`412` held-out tokens on `Qwen3-30B` and `GLM-4.7`):** falsified weight centroids (`3.12%` = `1/E` noise; experts are nearly orthogonal `cos ≈ 0.000–0.002`) and showed activation-whitened SVD (`r=64`, `cos 0.44–0.53`, `R² 0.19–0.28`) hits a SwiGLU nonlinearity ceiling, whereas a **zero-calibration 2-bit shadow** reaches **`cos 0.79–0.91` (`R² 0.49–0.75`)** and fits entirely in 16 GB RAM.
   - **C++ Dual-Precision Engine on `Qwen3-30B-A3B Q4_K_M` (`17.3 GB` NVMe on 8 GB GPU):** hot experts stay `Q4_K_M` in VRAM; cold misses run from the 2-bit shadow in RAM/VRAM (carved out of `--moe-cache-mib`, **+0 MiB extra VRAM**) with Zipfian hot promotion (`ANM_SHADOW_PROMOTE=6`):
     - **`T2 ColdShadow IQ2_M Exact P6` (Exact Top-8):** **`14.76` warm / `17.84` peak tok/s (`2.37×` vs Stock `6.24`)**, exact `-b 1` KLD vs `Q4_K_M` = **`0.0226` (-76.0% vs Pure IQ2_M `0.0945`)**, Top-1 **`91.57%` (+5.29 pp)**, WikiText-2 PPL **`10.995`**.
     - **`T1+T2 AutoQ2K P6` (Universal 1-File Mode):** auto-builds and caches `.anm_shadow_q2k.bin` from any single heavy MoE GGUF (`250.9 s` once, **`11.8 s`** cached boot) and reaches **`19.21` warm / `21.13` peak / `16.36` avg tok/s (`3.08×` warm vs Stock)** using **64 MiB less VRAM than Stock** (`6,713` vs `6,777 MiB`).

3. **Phase 19 — `ANM-SpecCache`, `ANM-SpecGate v2` (Dual GPU Router-Mass + Logit Gate) & Official `HumanEval/0..99`:**
   - Diagnosed the **Cold-Tail Disjointness Law** (pure lossless speculative verification only amortizes `5.7%` of cold-tail NVMe traffic) and the **Cold-Specialist Confident Hallucination Theorem** (logit-only gating `SpecGate v1` hits `52.53 tok/s` / `3.85×` on `HumanEval` but drops to `77%` pass@1 from 19 syntax errors).
   - Adding a `+48 KB` in-graph GPU router-mass gate (`SpecGate v2`) recovers **`91/100` (`91.0%`) pass@1** vs Stock `95/100` (`95.0%`) at **`24.29 tok/s` (`1.78×`, `17.1 min` vs `26.6 min`)**, and accelerates `GLM-4.7-Flash MLA` by `1.55×`, `IQ3_XXS` by `2.33×`, and `Q4_K_M` NVMe by `3.14×`.

4. **Phase 16 — Datacenter Scaling Proof (`Qwen3.5-122B-A10B Q4_K_M`, `76.54 GB` on `A100-40GB`):**
   - `ANM ColdSkip 0.10` reaches **`25.90 avg / 28.00 peak tok/s`**: **`3.01×`** vs Stock fixed cache (`8.61`), **`2.62×`** vs Stock `--moe-cache-fit` (`9.87`), **`7.17×`** vs `--cpu-moe` (`3.61`), and **`2.18×`** at `25.4K` filled context (`14.64` vs `6.71 tok/s`, `100%` needle accuracy).

5. **Native Universal Desktop App — `ANM-Harness` (Rust + React/Motion + Win32 WebView2):**
   - Zero-GPU standby (`0%` VRAM until a model is loaded), guaranteed kernel-level `llama-server` cleanup on exit via Win32 Job Objects (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`), OpenAI-compatible `/v1/*` API, hot-swap model switcher, resumable multi-shard Hugging Face Hub downloader, autonomous workspace agent with JSONL trajectory forking, and automatic `ANM-v12` hardware/GGUF planner. See [`harness/README.md`](harness/README.md).

---

## Verified Quality & Performance Scorecards

> Every PNG table below is auto-generated from raw JSON logs in `results/` via `python -m anm scorecard`.

### Phase 21 — `ANM-v13` (`HumanEval/0..99`, `17.3 GB Q4_K_M AutoQ2K+N3`, `N1 HotSet`, MLA Fix & `H4` Probe)
![ANM Phase 21 ANM-v13 Scorecard](results/scorecards/anm_phase21_anm_v13_scorecard.png)

### Phase 20 — Theory 1 (`ANM-DualGraph` + `SurgicalGate`) & Theory 2 (`ANM-v12 ColdShadow`)
![ANM Phase 20 Theory 1 & Theory 2 Scorecard](results/scorecards/anm_phase20_theory1_theory2_scorecard.png)

### Phase 19 — `ANM-v11 SpecGate v1/v2` (`HumanEval/0..99` + 5-Model Multi-Arch Proof)
![ANM Phase 19 SpecCache & SpecGate Scorecard](results/scorecards/anm_phase19_speccache_specgate_scorecard.png)

### Phase 18 — `ANM-v10` Ablation & Official `HumanEval/0..99` (`Stock` vs `v9` vs `v10`)
![ANM Phase 18 HumanEval-100 & ANM-v10 Scorecard](results/scorecards/anm_phase18_humaneval100_v10_scorecard.png)

### Phase 17 — `ANM-v9` Idea 1 (`SRAC` Hardware-Async Residual Pipeline & Last-Layer Flush Law)
![ANM Phase 17 Hardware-Async SRAC Scorecard](results/scorecards/anm_phase17_srac_scorecard.png)

### Phase 16 — `122B Q4_K_M` (`76.54 GB`) Scaling Proof on `NVIDIA A100-SXM4-40GB`
![ANM Phase 16 A100-40GB 122B Scaling Scorecard](results/scorecards/anm_phase16_a100_122b_scorecard.png)

<details>
<summary>Earlier Phase Scorecards (Phases 7–15)</summary>

- **Phase 15A — C++ `ANM-v9` Cold-Miss Skip (4 Tiers):** ![Phase 15A](results/scorecards/anm_phase15_coldskip_4tiers_scorecard.png)
- **Phase 15B — Single-Copy Nested Bit-Planes (`Base + P1 q2_K`):** ![Phase 15B](results/scorecards/anm_phase15_nested_bitplanes_scorecard.png)
- **Phase 14 — Fair `--moe-cache-fit` vs ANM @ 24K Filled + Real KLD:** ![Phase 14](results/scorecards/anm_phase14_fair_25k_and_kld_scorecard.png)
- **Phase 11B–13 — Stock PC vs ANM 32K & 3-Tier NVMe:** ![Stock vs 32K](results/scorecards/anm_stock_vs_anm_context_scorecard.png) · ![3-Tier NVMe](results/scorecards/anm_phase12_three_tier_scorecard.png)
- **Phases 7–11A — 30B Progression & Local Fleet Matrix:** ![30B Evolution](results/scorecards/anm_30b_evolution_scorecard.png) · ![Fleet](results/scorecards/anm_fleet_quality_scorecard.png)

</details>

---

## Honest Limitations & Open Validation Items
- **Cold-start vs warmed coding fidelity on `17.3 GB Q4_K_M`:** On `HumanEval/0..24`, `ANM-v13 AutoQ2K+N3` passed `23/25` (`92.0%`, `0` assertion errors, `20/20` post-warmup) at `5.75×` decode speed; pre-warming or expanding to full `HumanEval/0..99` on `Q4_K_M` remains future work.
- **Long-context prefill ceiling on 8 GB VRAM:** `-ub 1024 + NoEvict>8 + HotSet` cuts 27K prefill `2.01×` (`116.3 s → 57.9 s`, `needle=True`) on `Qwen3.5-35B`, while `-ub 2048` exceeds 8 GB compute headroom at 28K context (`cache=3600 MiB`).
- **One-time `AutoQ2K` shadow build:** First load of an NVMe-overflow heavy MoE quant builds and caches `.anm_shadow_q2k.bin` next to the GGUF (~`205 s` on 6C/12T Ryzen 5500, AVX2 compute-bound; cached boots take `~8–13 s`).
- **Documented negative results (preserved in reports):** Raw un-promoted `AutoQ2K P0` KLD (`0.1806`, fixed `2.97×` by `N3`), dense `>8 GB` offloading on single-channel DDR4 (`2–6 tok/s`), `iq4_nl` KV cache (`7.1×` slower FA path), WDDM `cudaLaunchHostFunc` overhead on RAM-resident tiers (`Phase 17`), weight centroids & whitened SVD surrogates under SwiGLU (`Phase 20`), held-out Ridge lookahead overfitting (`Phase 21`), and logit-only `SpecGate v1` syntax collapse (`Phase 19`).

---

## Quick Start

### 1. Native Desktop App (`ANM-Harness`, Rust + WebView2)
```powershell
# Build frontend + Rust release binary and launch native Windows app (0% GPU standby)
.\start_anm_harness.ps1

# Or run as a standalone local web server + OpenAI-compatible /v1 API
.\start_anm_harness.ps1 -Web -Port 7860
```

### 2. Python Runtime & Scorecard Generator
```powershell
# List discovered local GGUF models
python -m anm models

# Check live GPU VRAM budget
python -m anm vram

# Start hardened local SSE UI + OpenAI /v1/* server
python -m anm serve --model qwen35_35b_moe --ctx 32k --port 8765

# Regenerate all 12 publication PNG scorecards from results/
python -m anm scorecard

# Run automated test suites (Python, Rust, UI)
python -m unittest discover -s tests -v
cargo test --manifest-path harness/Cargo.toml
npm --prefix harness/ui test
```

### 3. Rebuilding `llama.cpp` with the `ANM-v13` C++/CUDA Patch
```bash
git clone https://github.com/ggml-org/llama.cpp _llama_src
git -C _llama_src checkout 69018f9
git -C _llama_src apply ../patches/anm_v13_llama_cpp.patch

# Run any MoE model with a single preset variable (`exact` | `balanced` | `fast`):
ANM_PROFILE=balanced ./llama-server -m model.gguf -ngl 99 --cpu-moe --moe-cache-mib 4600 -fa on -ctk q4_0 -ctv q4_0
```
*(Model `.gguf` weights, auto-generated `.anm_shadow_*.bin` caches, and compiled `llama-server` binaries are excluded from git for size; place GGUFs in `models/` and `llama-server` in `bin/llama-cpp/` or `_llama_src/build/bin/`.)*

---

## Complete Phase Index & Raw Evidence

| Phase | Focus | Technical Report | Raw JSON Data |
|---|---|---|---|
| **Phase 21** | **`ANM-v13` Pure Engine:** `N1 HotSet`, `N3` AutoQ2K Precision (`-35.7%` KLD vs IQ2M), MLA Reuse Fix (`+14.1%`), `H4` Probe (`89.5%`), `HumanEval/0..99` (`91%` @ `3.89×`) & `Q4_K_M HE-25` (`92%` @ `5.75×`) | [PHASE21_ANM_V13_OPTIMIZATION_AND_N1_N3.md](docs/PHASE21_ANM_V13_OPTIMIZATION_AND_N1_N3.md) | [exp21_1](results/phase21/exp21_1_autoq2k_kld_and_v13_sweep.json) · [exp21_2](results/phase21/exp21_2_multiarch_hotset_and_24k.json) · [exp21_3](results/phase21/exp21_3_h4_lookahead_overlap.json) · [he100_v13](results/phase21/humaneval_100_anm_v13_dual_surg.json) · [he25_q4](results/phase21/humaneval_25_q4km_anm_v13.json) |
| **Phase 20** | **`ANM-v12` Universal:** Theory 1 (`DualGraph` + `SurgicalGate`), Theory 2 (`ColdShadow` + `AutoQ2K` 1-File) & Rust Harness v0.3 | [PHASE20_THEORY1_THEORY2_UNIVERSAL.md](docs/PHASE20_THEORY1_THEORY2_UNIVERSAL.md) | [exp20_1](results/phase20/exp20_1_theory1_surgicalgate.json) · [exp20_2_qwen3](results/phase20/exp20_2_theory2_qwen3_lab.json) · [exp20_2_glm47](results/phase20/exp20_2_theory2_glm47_lab.json) · [exp20_3](results/phase20/exp20_3_theory2_coldshadow_bench.json) |
| **Phase 19** | **`ANM-v11`:** `SpecCache`, `SpecGate v2` (Dual GPU Router-Mass + Logit Gate) & `HumanEval/0..99` (`91%` @ `1.78×`) | [PHASE19_ANM_SPECCACHE_SPECGATE.md](docs/PHASE19_ANM_SPECCACHE_SPECGATE.md) | [exp19_1](results/phase19/exp19_1_speccache_gate.json) · [exp19_2](results/phase19/exp19_2_specgate_bench.json) · [humaneval_v2](results/phase19/humaneval_100_anm_v11_specgate_v2_100.json) |
| **Phase 18** | **`ANM-v10`:** Zero-WDDM Direct-Split, Mass-Adaptive ColdSkip, Bookend Protection & `HumanEval/0..99` | [PHASE18_ANM_V10_ARCHITECTURE.md](docs/PHASE18_ANM_V10_ARCHITECTURE.md) | [exp18_v10_ablation.json](results/phase18/exp18_v10_ablation.json) · [humaneval_stock](results/phase18/humaneval_100_stock_top8.json) · [humaneval_v9](results/phase18/humaneval_100_anm_v9_coldskip.json) · [humaneval_v10](results/phase18/humaneval_100_anm_v10_best.json) |
| **Phase 17** | **`ANM-v9` Idea 1 (`SRAC`):** Async Staggered Residual Pipeline (`3.39×` NVMe) & Last-Layer Flush Law (`9.34×` ↓ KLD) | [PHASE17_SRAC_IDEA1.md](docs/PHASE17_SRAC_IDEA1.md) · [AUDIT_PHASES_1_TO_17.md](docs/AUDIT_PHASES_1_TO_17.md) | [exp17_1_srac_gate1_kld.json](results/phase17/exp17_1_srac_gate1_kld.json) · [exp17_2_async_srac_bench.json](results/phase17/exp17_2_async_srac_bench.json) |
| **Phase 16** | `122B Q4_K_M` (`76.54 GB`) Scaling on `A100-40GB` (`3.01×`), true `-ub 1` KLD & Architecture PDF | [FASE16_A100_122B_SCALING_PROOF.md](docs/FASE16_A100_122B_SCALING_PROOF.md) · [PDF (ES, 10p)](docs/ANM_Arquitectura_e_Investigacion_Completa.pdf) | [anm_a100_122b_results.json](results/phase16/anm_a100_122b_results.json) · [exp16_2](results/phase16/exp16_2_true_coldskip_kld_ub1.json) |
| **Phase 15** | `ANM-v9` Idea 2 C++ Cold-Miss Skip (`2.32×` NVMe) & Single-Copy Nested Bit-Planes (`Base+P1`) | [FASE15_ANM_V9_IDEA2_CPP_REAL.md](docs/FASE15_ANM_V9_IDEA2_CPP_REAL.md) | [exp15_2a](results/phase15/exp15_2a_cold_skip_and_minw_kld.json) · [exp15_2b](results/phase15/exp15_2b_nested_p1_and_3tier_coldskip.json) |
| **Phase 14** | Hardened Core `ANM-v8.3`, Fair `--moe-cache-fit` @ 24K Filled, `-ub 2048` Prefill & Real KLD | [FASE14_HARDENING_BENCHMARKS_Y_ANM_V9.md](docs/FASE14_HARDENING_BENCHMARKS_Y_ANM_V9.md) | [exp1](results/phase14/exp1_ubatch_and_hybrid.json) · [exp2](results/phase14/exp2_kld_real.json) · [exp3](results/phase14/exp3_pase_c_and_anm_v9_gates.json) |
| **Phases 1–13** | Roofline Calibration, QLoRA `masked-lm_head`, Multi-LoRA, `DFlash2`, `32K` Context & 3-Tier NVMe | [`docs/`](docs/) · [RFC-01](docs/RFC_LAYER_ADAPTIVE_TOPK_LLAMACPP.md) | [`results/`](results/) |
| **C++ Patches** | Reproducible unified diffs on `llama.cpp 69018f9` | [v13.1 (Latest)](patches/anm_v13_llama_cpp.patch) · [MLA PR (5 lines)](patches/upstream_pr_mla_graph_reuse_fix.patch) · [v12](patches/anm_v12_theory1_theory2_llama_cpp.patch) · [v11](patches/anm_v11_speccache_specgate_llama_cpp.patch) | — |

---

## Repository Layout
- `harness/` — Native Rust desktop app + Axum OpenAI-compatible server (`src/`) and React + Tailwind + Motion UI (`ui/`).
- `patches/` — Clean, reproducible UTF-8 diffs against upstream `llama.cpp` (`69018f9`).
- `anm/core/` — Hardened Python universal runtime (`registry.py`, `backend.py`, `memory.py`, `sandbox.py`, `router.py`, `agent.py`, `server.py`).
- `anm/` — CLI entrypoint (`__main__.py`), publication scorecard renderer (`scorecard.py`), SQLite graph memory (`graph_memory.py`), and early research prototypes (`roofline.py`, `quant.py`, `v9_prototype.py`).
- `experiments/` — End-to-end reproducible benchmark and ablation scripts (Phases 1–20).
- `docs/` — Phase technical reports and RFCs.
- `results/` — Raw JSON benchmark outputs and generated PNG scorecards in `results/scorecards/`.
- `tests/` — Automated Python unit and integration tests (`test_anm.py`, `test_harness_integration.py`).
