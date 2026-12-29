<p align="center">
  <img src="docs/assets/anm_banner.png" width="100%" alt="ANM — Adaptive Neural Memory: C++/CUDA MoE & PageKV engine on llama.cpp + Rust Harness">
</p>

<h1 align="center">ANM: Run 30B–122B Models &amp; 1M Context On An 8 GB GPU</h1>

<p align="center">
  <b>Up to 97 tok/s</b> with universal model-free speculation · <b>5.75×</b> on 17.3 GB Q4 MoE · <b>1M context</b> in 8 GB VRAM<br>
  C++/CUDA patch set on top of <code>llama.cpp</code> + native Rust desktop harness. 100% local, offline, backed by raw JSON logs.
</p>

<p align="center">
  <img src="docs/assets/badge-engine.svg" alt="Engine: C++ / CUDA">&nbsp;
  <img src="docs/assets/badge-harness.svg" alt="Harness: Rust">&nbsp;
  <img src="docs/assets/badge-base.svg" alt="Base: llama.cpp">
  <br>
  <img src="docs/assets/badge-target.svg" alt="Target: 8 GB VRAM">&nbsp;
  <img src="docs/assets/badge-ctx.svg" alt="PageKV: 1M Context">&nbsp;
  <img src="docs/assets/badge-license.svg" alt="License: MIT">
</p>

---

## Install &amp; Quick Start

### Launch Native Desktop App (`ANM-Harness`)

<table>
<tr><th width="170" align="left">Mode</th><th width="720" align="left">Command (starts in 0% GPU / 0 MiB VRAM standby)</th></tr>
<tr><td><b>Windows Desktop</b><br>(Win32 WebView2)</td><td><code>.\start_anm_harness.ps1</code></td></tr>
<tr><td><b>Local Web + /v1 API</b><br>(OpenAI compatible)</td><td><code>.\start_anm_harness.ps1 -Web -Port 7860</code></td></tr>
<tr><td><b>Manual Rust Build</b></td><td><code>npm --prefix harness/ui run build &amp;&amp; cargo build --release --manifest-path harness/Cargo.toml</code></td></tr>
</table>

### Build Patched `llama.cpp` Engine (`ANM-v13.1 + PageKV v3 + SuffixSpec`)

<table>
<tr><th width="170" align="left">Step</th><th width="720" align="left">Command</th></tr>
<tr><td><b>1. Clone &amp; Patch</b></td><td><code>git clone https://github.com/ggml-org/llama.cpp _llama_src &amp;&amp; git -C _llama_src checkout 69018f9 &amp;&amp; git -C _llama_src apply ../patches/anm_v13_llama_cpp.patch</code></td></tr>
<tr><td><b>2. Run MoE (&gt;VRAM)</b></td><td><code>ANM_PROFILE=balanced ./llama-server -m model.gguf -ngl 99 --cpu-moe --moe-cache-mib 4600 -fa on -ctk q4_0 -ctv q4_0</code></td></tr>
<tr><td><b>3. Run 1M PageKV + SuffixSpec</b></td><td><code>ANM_PAGEKV=1 ANM_PAGEKV_BUDGET=4096 ANM_SPEC_GATE=1 ./llama-server -m model.gguf -c 1048576 -ngl 99 -ctk q8_0 -ctv q8_0 -np 1 --spec-type ngram-mod</code></td></tr>
</table>

*(Model `.gguf` weights, generated `.anm_shadow_*.bin` caches, and compiled `llama-server` binaries are excluded from git; place GGUFs in `models/` and compiled binaries in `bin/llama-cpp/` or `_llama_src/build/bin/`.)*

### Minimum Requirements

<table>
<tr><th width="170" align="left">Requirement</th><th width="360" align="left">Consumer Desktop (Recommended)</th><th width="360" align="left">Datacenter Scaling</th></tr>
<tr><td><b>Graphics</b></td><td>NVIDIA CUDA GPU with 8 GB VRAM (6 GB+ for smaller MoEs)</td><td>40 GB+ HBM GPU (verified on A100-SXM4-40GB)</td></tr>
<tr><td><b>Memory</b></td><td>16 GB RAM (single-channel DDR4 tested; 32 GB ideal)</td><td>64–128 GB host RAM for 122B Q4</td></tr>
<tr><td><b>CPU</b></td><td>AVX2 x86-64 (Ryzen 5 5500 6C/12T tested)</td><td>Multi-core x86-64</td></tr>
<tr><td><b>System</b></td><td>Windows 10/11 (Harness + Engine) or Linux (Engine + CLI)</td><td>Linux x86-64 + CUDA 12/13</td></tr>
<tr><td><b>Storage</b></td><td>NVMe SSD (10–20 GB per 30B quant)</td><td>Fast local NVMe / SSD</td></tr>
</table>

### Tested On

<table>
<tr><th width="160" align="left">System</th><th width="260" align="left">Device</th><th width="220" align="left">Memory</th><th width="250" align="left">Measured Bandwidth</th></tr>
<tr><td><b>Windows 11</b></td><td>NVIDIA GeForce RTX 4060<br>AMD Ryzen 5 5500 (6C/12T)</td><td>8,188 MiB GDDR6<br>1×16 GB DDR4-3200</td><td>272 GB/s VRAM · PCIe 3.0 x8 (6.66 GB/s)<br>19.97 GB/s RAM · 2.29 GB/s NVMe QD4</td></tr>
<tr><td><b>Linux (Colab)</b></td><td>NVIDIA A100-SXM4-40GB</td><td>40,960 MiB HBM2e</td><td>1,555 GB/s HBM2e</td></tr>
</table>

Every number in this repository comes directly from these two real machines — **no projected or extrapolated GPU tables**.

---

## Measured Speeds (Real Silicon Only)

<p align="center">
  <img src="docs/assets/anm_speed_chart.png" width="100%" alt="Measured real-silicon throughput comparing Stock llama.cpp vs ANM across 6 workloads on RTX 4060 8 GB and A100 40 GB">
</p>

### 1. Coding Quality &amp; Wall-Clock Speed (RTX 4060 8 GB)

<table>
<tr><th width="230" align="left">Model &amp; Benchmark</th><th width="175" align="left">Stock <code>llama.cpp</code></th><th width="205" align="left">ANM Engine</th><th width="110" align="left">Speedup</th><th width="170" align="left">Quality &amp; Evidence</th></tr>
<tr><td><b>Qwen3-Coder-30B <code>IQ2_M</code></b><br>10.1 GB · <code>HumanEval/0..99</code></td><td>13.66 tok/s<br>26.6 min · <b>95/100</b></td><td><b>45.60 tok/s</b> (<code>balanced</code>)<br><b>8.4 min</b> · -890 MiB VRAM</td><td><b>3.34×</b> decode<br><b>3.17×</b> wall</td><td><b>94/100</b> (-1 task, syntax err 6→3) · <a href="results/phase21/humaneval_100_anm_v13_dual_surg.json">JSON</a></td></tr>
<tr><td><b>Qwen3-Coder-30B <code>IQ2_M</code></b><br>10.1 GB · <code>HumanEval/0..99</code></td><td>13.66 tok/s<br>26.6 min · <b>95/100</b></td><td><b>53.11 tok/s</b> (<code>fast</code>)<br><b>7.7 min</b> · -895 MiB VRAM</td><td><b>3.89×</b> decode<br><b>3.48×</b> wall</td><td><b>91/100</b> · <a href="results/phase21/humaneval_100_anm_v13_dual_surg.json">JSON</a></td></tr>
<tr><td><b>Qwen3-30B <code>Q4_K_M</code></b><br>17.3 GB NVMe · <code>HumanEval/0..24</code></td><td>6.36 tok/s<br>11.9 min</td><td><b>33.25 tok/s</b> (<code>AutoQ2K+N3</code>)<br><b>4.7 min</b> · 37.38 median</td><td><b>5.23×</b> avg<br><b>5.83×</b> median</td><td><b>24/25 (96.0%)</b>, 0 assert/runtime err · <a href="results/phase21/humaneval_25_q4km_anm_v13.json">JSON</a></td></tr>
<tr><td><b>Qwen3-30B <code>Q4_K_M</code></b><br>17.3 GB NVMe · <code>HumanEval/0..24</code></td><td>6.36 tok/s<br>11.9 min</td><td><b>36.59 tok/s</b> (<code>fast</code>)<br>51.40 peak · 40.50 median</td><td><b>5.75×</b> avg<br><b>6.32×</b> median</td><td><b>23/25 (92.0%)</b>, 0 assert err · <a href="results/phase21/humaneval_25_q4km_anm_v13.json">JSON</a></td></tr>
</table>

### 2. 1M Context (`ANM-PageKV v3`) + Universal `SuffixSpec` (`0` Extra VRAM, RTX 4060 8 GB)

Measured on `Muse-Glimmer-1.5-30B-Uncensored AD-IQ2_V2` (`6.71 GB`, `-c 1048576 -ngl 99 -ctk q8_0 -ctv q8_0`), where Stock `llama.cpp` crashes with `cudaMalloc failed (1,568 MiB)` on graph reserve:

<table>
<tr><th width="190" align="left">Task (1M Window Open)</th><th width="150" align="left"><code>PageKV v2</code> Base</th><th width="170" align="left"><code>PageKV v3</code> (No Spec)</th><th width="205" align="left"><code>PageKV v3</code> + <code>SuffixSpec</code></th><th width="175" align="left">Exactness &amp; Speedup</th></tr>
<tr><td><b>Code Edit</b> (965 tok)</td><td>23.73 tok/s (34.49 s)</td><td>25.11 tok/s (32.69 s)</td><td><b>97.19 tok/s (9.43 s)</b></td><td><b>4.10×</b> decode · <b>3.66×</b> wall</td></tr>
<tr><td><b>27.4K Context Code</b></td><td>12.01 tok/s (108.03 s)</td><td>12.83 tok/s (101.60 s)</td><td><b>44.15 tok/s (59.06 s)</b></td><td><b>3.68×</b> · <b>789/789 (100%)</b></td></tr>
<tr><td><b>JSON Edit</b> (1,044 tok)</td><td>18.85 tok/s (55.07 s)</td><td>25.48 tok/s (41.11 s)</td><td><b>28.65 tok/s (36.69 s)</b></td><td><b>1.52×</b> · 238/427 drafts</td></tr>
<tr><td><b>NIAH 13.3K</b> (<code>ZIRCON</code>)</td><td>13.80 tok/s · <code>True</code></td><td>16.65 tok/s · <code>True</code></td><td><b>16.00 tok/s · <code>True</code></b></td><td><b>1.16×</b> · <b>10/10 (100%)</b></td></tr>
<tr><td><b>NIAH 30.8K</b> (<code>ZIRCON</code>)</td><td>11.71 tok/s · <code>True</code></td><td>12.52 tok/s · <code>True</code></td><td><b>11.80 tok/s · <code>True</code></b></td><td><b>1.01×</b> · <b>10/10 (100%)</b></td></tr>
</table>

*Raw JSONs: [`base.json`](results/phase22/base.json) · [`new_nospec.json`](results/phase22/new_nospec.json) · [`new_spec.json`](results/phase22/new_spec.json). Pure `PageKV v3` without speculation matches `2,859/2,859` (`100.0%`) tokens bit-for-bit and boots in `5.06 s` with `573 MiB` free VRAM.*

### 3. Multi-Architecture &amp; Datacenter Scaling

<table>
<tr><th width="230" align="left">Workload &amp; GPU</th><th width="180" align="left">Baseline</th><th width="210" align="left">ANM Engine</th><th width="110" align="left">Delta</th><th width="160" align="left">Evidence</th></tr>
<tr><td><b>GLM-4.7-Flash <code>IQ2_M</code></b><br>MLA MoE · RTX 4060 8 GB</td><td>28.67 tok/s<br>0/320 graphs reused</td><td><b>39.83 tok/s</b><br>317/320 graphs reused</td><td><b>+38.9%</b><br>(lossless)</td><td><a href="patches/upstream_pr_mla_graph_reuse_fix.patch">5-line MLA PR</a></td></tr>
<tr><td><b>Qwen3.5-35B <code>IQ2_M</code></b><br>Gated DeltaNet · RTX 4060 8 GB</td><td>28.79 tok/s<br>(<code>SpecGate v2</code>)</td><td><b>41.04 tok/s</b> warm<br>42.84 peak (<code>Dual+Surg</code>)</td><td><b>+42.5%</b></td><td><a href="results/phase20/exp20_1_theory1_surgicalgate.json">exp20_1 JSON</a></td></tr>
<tr><td><b>Qwen3.5-122B-A10B <code>Q4_K_M</code></b><br>76.54 GB · <b>A100-SXM4-40GB</b></td><td>8.61–9.87 tok/s<br>(<code>--moe-cache</code>)</td><td><b>25.90 avg / 28.00 peak</b><br>14.64 vs 6.71 @ 25.4K</td><td><b>2.62×–3.01×</b><br>(7.17× vs CPU)</td><td><a href="results/phase16/anm_a100_122b_results.json">A100 122B JSON</a></td></tr>
</table>

---

## ANM-Harness: Native Rust Desktop App

<p align="center">
  <img src="docs/assets/anm_harness_ui.png" width="100%" alt="ANM-Harness native dark monochrome desktop interface showing the Bayer-dithered emblem, date-grouped sessions, two-tier composer with live context ring, and 4-tab operations panel">
</p>

Built in **Rust (Axum + Win32 WebView2)** and **React + Tailwind + Motion** with a pure dark monochrome interface. It starts at **0% GPU / 0 MiB VRAM** in standby and guarantees kernel-level `llama-server` cleanup on exit via Win32 Job Objects (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`).

### Everything ANM-Harness Includes

<table>
<tr><th width="200" align="left">Area</th><th width="690" align="left">What You Get</th></tr>
<tr><td><b>Chat &amp; Live HUD</b></td><td>Live Prefill and Decode <code>tok/s</code> HUD in the header, circular SVG context ring, inline <code>4K–1M</code> context selector, user-controlled Thinking levels (<code>Auto / Off / Low / Medium / High / Xhigh</code>), Markdown code blocks with copy/wrap, and conversation forking from any step.</td></tr>
<tr><td><b>Agent Tools &amp; Panel</b></td><td>Collapsible 4-tab operations panel (<b>Contexto</b>, <b>Terminal</b>, <b>Tareas</b>, <b>Módulos</b>), workspace-jailed filesystem tools (<code>fs_list</code>, <code>fs_read</code>, <code>fs_write</code>, <code>fs_search</code>), bounded PowerShell execution, anti-loop tool guards, and JSONL trajectory export.</td></tr>
<tr><td><b>Universal Speculation</b></td><td>Computes an FNV-1a fingerprint of <code>tokenizer.ggml.tokens</code> from any GGUF header and automatically picks the safest exact accelerator: native <b>MTP</b> layers → opt-in <b>DFlash2</b> → matched-vocab local mini-drafter → model-free <b>SuffixSpec</b> (<code>ANM_SPEC_GATE=1</code>), automatically disabled on recurrent hybrids that cannot rewind cheaply.</td></tr>
<tr><td><b>Model Hub &amp; Privacy</b></td><td>Direct Hugging Face GGUF search with remote header range-probing, resumable multi-shard downloads, automatic hardware/RAM fit tiers, localhost-only OpenAI <code>/v1/*</code> API with persistent Bearer auth and DNS-rebinding guards, zero telemetry.</td></tr>
</table>

---

## How It Works

<p align="center">
  <img src="docs/assets/anm_architecture.png" width="100%" alt="ANM three-tier memory architecture: 8 GB GPU VRAM hot Q4 experts and Q2_K shadow, Host RAM demand-paged 1M PageKV with AVX2 scoring, and NVMe streaming overflow">
</p>

1. **ColdShadow + AutoQ2K + N3 Promotion:** Keeps frequently routed MoE experts in exact `Q4_K_M` inside VRAM while serving cold misses from a compact `Q2_K` shadow (`AutoQ2K` generates and caches `.anm_shadow_q2k.bin` once; cached boots take `11.8 s`). Router-weighted promotion (`N3`, `ANM_SHADOW_PROMOTE_W=0.30`) lowers exact `-b 1` KLD vs `Q4_K_M` by `2.97×` (`0.1806 → 0.0608`, `-35.7%` lower than standalone `UD-IQ2_M`).
2. **DualGraph + SurgicalGate:** Keeps a persistent 1-token draft scheduler (`99.8%` graph reuse) next to the full graph. On uncertain tokens, `SurgicalGate` repairs only layers whose VRAM router mass falls below threshold `τ` (skipping `50%–78%` of layers), reducing cache thrashing and improving both speed and KLD.
3. **ANM-PageKV v3 + Gated SuffixSpec:** Allocates full-attention KV demand-paged in Host RAM (`VirtualAlloc`/`mmap`) while keeping SWA KV (`~35 MiB`) and weights 100% in VRAM. Multi-threaded AVX2 batched multi-query `Q8_0 × Q8_0` scoring shares a single Host-RAM pass across speculative verify batches (`n_tokens > 1`) with per-query exact top-k selection (`page=32`, `sinks=256`, `recent=1024`, `p+1` halo), paired with adaptive n-gram speculation (`ANM_SPEC_GATE=1`) that activates only when matches pay off.

---

## How Is ANM Different From Stock `llama.cpp`, Ollama Or LM Studio?

<table>
<tr><th width="200" align="left">Capability</th><th width="345" align="left">Stock <code>llama.cpp</code> / Ollama / LM Studio</th><th width="345" align="left">ANM Engine + Harness</th></tr>
<tr><td><b>Oversized MoE (&gt;VRAM)</b></td><td>Static layer split or cache misses that stall on PCIe/NVMe (~6–13 tok/s on 8 GB).</td><td><b>ColdShadow + AutoQ2K + DualGraph + SurgicalGate</b> keep active experts in VRAM and reach <b>33–53 tok/s</b> (3.3×–5.75×).</td></tr>
<tr><td><b>1M Context on 8 GB</b></td><td>CUDA OOM during KV/graph allocation (<code>cudaMalloc 1,568 MiB</code> on Muse-Glimmer 30B).</td><td><b>ANM-PageKV v3</b> demand-pages full KV in Host RAM and gathers top-K pages into CUDA FlashAttention with <b>573 MiB free VRAM</b>.</td></tr>
<tr><td><b>Speculative Decoding</b></td><td>Usually requires downloading a family-specific drafter (Qwen/DeepSeek only).</td><td><b>Universal 4-tier planner:</b> native MTP → matched-vocab drafter → <b>model-free SuffixSpec (<code>ANM_SPEC_GATE=1</code>)</b> at 0 MB VRAM.</td></tr>
<tr><td><b>Standby &amp; Cleanup</b></td><td>Often keeps background VRAM allocated or leaves orphan server processes.</td><td><b>0 MiB VRAM standby</b> until you load a model + kernel-enforced Win32 Job Object teardown on exit.</td></tr>
</table>

---

## Honest Limits &amp; Documented Negative Results

We keep failed experiments and real hardware ceilings visible in [`docs/`](docs/) instead of hiding them:

- **Approximate vs exact modes:** `ColdSkip`, `ColdShadow`, and `SurgicalGate` are approximate MoE acceleration modes bounded by measured KLD and HumanEval pass@1 — **not** `KLD = 0.000` modes. Only `PageKV v3` (`new_nospec`: `2,859/2,859` identical) and gated `SuffixSpec` against the batch verifier preserve exact model distribution.
- **Dense models exceeding VRAM:** Dense models larger than GPU VRAM stay host-memory-bandwidth bound (`2–6 tok/s` on single-channel DDR4) and do not benefit from MoE expert caching.
- **First-run `AutoQ2K` build:** Building `.anm_shadow_q2k.bin` on first launch of a `17.3 GB` Q4 MoE takes `~205–251 s` on a 6-core Ryzen 5500; subsequent launches load from cache in `8–13 s`.
- **Pending items:** Full `HumanEval/0..99` on `17.3 GB Q4_K_M` (currently verified on `HumanEval/0..24` at `96%`), and eliminating the remaining per-layer host synchronizations inside `llama-moe-cache.cpp` when `anm_shadow_enabled` is active.
- **Documented negative results:** Axis-aligned Quest `[k_min, k_max]` KV page bounds failed NIAH under `llama.cpp` Walsh-Hadamard `k_rot` rotation (replaced by exact AVX2 `Q8_0 × Q8_0` scoring); weight centroids and whitened SVD surrogates collapsed under SwiGLU nonlinearity (Phase 20); logit-only `SpecGate v1` without router-mass awareness dropped HumanEval pass@1 from `95%` to `77%` (fixed in `SpecGate v2` / `Top1Miss≤2`); `iq4_nl` KV cache triggered a `7.1×` slower FlashAttention path.

---

## FAQ

### Does ANM work with any GGUF from Hugging Face?
Yes for inference through the patched `llama.cpp` runtime (over 150 compiled architectures). MoE expert-caching (`ColdShadow`, `DualGraph`, `SurgicalGate`) activates automatically only on sparse MoE architectures; dense models use standard CUDA + `ANM-PageKV v3` (when eligible for long context) + universal `SuffixSpec` / matched-vocab drafter planning.

### Why use `SuffixSpec` + Tokenizer-Fingerprint Catalog instead of only DFlash2?
DFlash2 and EAGLE tie acceleration to specific model families (e.g., Qwen or DeepSeek) where someone trained a matching drafter. ANM treats DFlash2 and native MTP as **optional accelerators** when available, while providing **universal model-free `SuffixSpec` (`ANM_SPEC_GATE=1`, 0 VRAM)** and automatic same-vocabulary drafter matching for everything else.

### Does ANM send any data to the cloud?
No. Everything runs locally on `127.0.0.1`. Network access happens only when you explicitly search or download GGUF files from Hugging Face Hub, or if you configure an optional external OpenAI-compatible provider.

### How do I run all automated tests?
```powershell
cargo test --manifest-path harness/Cargo.toml     # 33 Rust unit tests
npm --prefix harness/ui test                      # 10 frontend logic tests
python -m unittest discover -s tests -v           # 21 Python & Harness integration tests
python -m anm scorecard                           # Regenerate PNG scorecards from results/
```

---

## Scorecards &amp; Complete Evidence Archive

<details>
<summary><b>View Generated PNG Scorecards (Phases 7–21)</b></summary>

<br>

- **Phase 21 (`ANM-v13` HumanEval-100, `17.3 GB Q4_K_M`, `N1 HotSet`, MLA Fix):**
  ![Phase 21](results/scorecards/anm_phase21_anm_v13_scorecard.png)
- **Phase 20 (`DualGraph + SurgicalGate` &amp; `ColdShadow / AutoQ2K`):**
  ![Phase 20](results/scorecards/anm_phase20_theory1_theory2_scorecard.png)
- **Phase 19 (`SpecGate v1/v2` &amp; Multi-Arch Proof):**
  ![Phase 19](results/scorecards/anm_phase19_speccache_specgate_scorecard.png)
- **Phase 18 (`ANM-v10` Ablation &amp; `HumanEval/0..99`):**
  ![Phase 18](results/scorecards/anm_phase18_humaneval100_v10_scorecard.png)
- **Phase 16 (`122B Q4_K_M` on `A100-40GB`):**
  ![Phase 16](results/scorecards/anm_phase16_a100_122b_scorecard.png)

</details>

<details>
<summary><b>Full Phase Reports, Patches &amp; Raw JSON Index</b></summary>

<br>

| Phase | Focus | Report / Script | Raw JSON |
|---|---|---|---|
| **Phase 22** | `ANM-PageKV v3` (Batched Multi-Query AVX2), Gated `SuffixSpec` (`97.19 tok/s` code edit / `44.15 tok/s` @ `27.4K` ctx `100%` identical), Tokenizer-Fingerprint Planner &amp; Ground-Up Monochrome Harness UI | [phase22_pagekv_spec_bench.py](experiments/phase22_pagekv_spec_bench.py) | [base](results/phase22/base.json) · [new_nospec](results/phase22/new_nospec.json) · [new_spec](results/phase22/new_spec.json) |
| **Phase 21** | `ANM-v13.1`: `N1 HotSet`, `N3` AutoQ2K KLD (`-35.7%` vs `IQ2_M`), MLA Reuse Fix, `HumanEval/0..99` &amp; `Q4_K_M HE-25` | [PHASE21_ANM_V13_OPTIMIZATION_AND_N1_N3.md](docs/PHASE21_ANM_V13_OPTIMIZATION_AND_N1_N3.md) | [exp21_1](results/phase21/exp21_1_autoq2k_kld_and_v13_sweep.json) · [he100](results/phase21/humaneval_100_anm_v13_dual_surg.json) · [he25_q4](results/phase21/humaneval_25_q4km_anm_v13.json) |
| **Phase 20** | `DualGraph + SurgicalGate`, `ColdShadow + AutoQ2K` 1-File &amp; Rust Harness | [PHASE20_THEORY1_THEORY2_UNIVERSAL.md](docs/PHASE20_THEORY1_THEORY2_UNIVERSAL.md) | [exp20_1](results/phase20/exp20_1_theory1_surgicalgate.json) · [exp20_3](results/phase20/exp20_3_theory2_coldshadow_bench.json) |
| **Phase 19** | `SpecCache`, `SpecGate v2` &amp; `HumanEval/0..99` | [PHASE19_ANM_SPECCACHE_SPECGATE.md](docs/PHASE19_ANM_SPECCACHE_SPECGATE.md) | [exp19_2](results/phase19/exp19_2_specgate_bench.json) · [he100_v2](results/phase19/humaneval_100_anm_v11_specgate_v2_100.json) |
| **Phase 18** | `ANM-v10` Direct-Split, Mass-Adaptive ColdSkip &amp; `HumanEval/0..99` | [PHASE18_ANM_V10_ARCHITECTURE.md](docs/PHASE18_ANM_V10_ARCHITECTURE.md) | [ablation](results/phase18/exp18_v10_ablation.json) · [stock](results/phase18/humaneval_100_stock_top8.json) · [v10](results/phase18/humaneval_100_anm_v10_best.json) |
| **Phase 17** | `SRAC` Async Residual Pipeline &amp; Last-Layer Flush | [PHASE17_SRAC_IDEA1.md](docs/PHASE17_SRAC_IDEA1.md) · [AUDIT_PHASES_1_TO_17.md](docs/AUDIT_PHASES_1_TO_17.md) | [exp17_1](results/phase17/exp17_1_srac_gate1_kld.json) · [exp17_2](results/phase17/exp17_2_async_srac_bench.json) |
| **Phase 16** | `122B Q4_K_M` Scaling on `A100-40GB` &amp; Architecture PDF | [FASE16_A100_122B_SCALING_PROOF.md](docs/FASE16_A100_122B_SCALING_PROOF.md) · [PDF (ES)](docs/ANM_Arquitectura_e_Investigacion_Completa.pdf) | [a100_122b](results/phase16/anm_a100_122b_results.json) |
| **Phase 14–15** | Cold-Miss Skip, Nested Bit-Planes, Fair 24K &amp; Real KLD | [FASE15](docs/FASE15_ANM_V9_IDEA2_CPP_REAL.md) · [FASE14](docs/FASE14_HARDENING_BENCHMARKS_Y_ANM_V9.md) | [exp15_2a](results/phase15/exp15_2a_cold_skip_and_minw_kld.json) · [exp14](results/phase14/exp2_kld_real.json) |
| **Patches** | Clean UTF-8 unified diffs on `llama.cpp 69018f9` | [v13.1 + PageKV v3 + SuffixSpec](patches/anm_v13_llama_cpp.patch) · [MLA PR (5 lines)](patches/upstream_pr_mla_graph_reuse_fix.patch) | — |

</details>

---

## Repository Layout

- `patches/` — Reproducible C++/CUDA unified diffs against upstream `llama.cpp` (`69018f9`).
- `harness/` — Native Rust desktop app + Axum OpenAI `/v1` server (`src/`) and monochrome React + Motion UI (`ui/`).
- `anm/` — Python CLI, runtime helpers, and scorecard renderer (`python -m anm scorecard`).
- `experiments/` — Reproducible benchmark and ablation scripts.
- `docs/` — Phase technical reports, RFCs, and dark-monochrome repo graphics (`docs/assets/`).
- `results/` — Raw JSON benchmark outputs and generated PNG scorecards.
- `tests/` — Python unit and Harness integration test suites.
