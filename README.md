# ANM — running MoE models larger than your VRAM on an 8 GB GPU

Patch set for [llama.cpp](https://github.com/ggml-org/llama.cpp) (C++/CUDA) plus a small Rust CLI (`anm-cli`)
that plans, launches and serves a patched `llama-server`. Everything below was measured on one machine:
**RTX 4060 8 GB · Ryzen 5 5500 · 16 GB RAM · Windows**. Raw JSON for every number is in [`results/`](results).

## What works (measured)

### Qwen3-Coder-30B-A3B, IQ2_M — HumanEval (100 problems, greedy, 4K ctx)

| Setup | pass@1 | wall time | avg decode |
|---|---|---|---|
| Stock llama.cpp (`--cpu-moe` style offload) | 95 / 100 | 1598 s | 13.7 tok/s |
| ANM v13.1 (expert cache + HotSet + DualGraph + SurgicalGate) | 94 / 100 | 504 s | 45.6 tok/s |
| ANM v13 "fast" (more aggressive gate) | 91 / 100 | 459 s | 53.1 tok/s |

Files: [`stock`](results/phase18/humaneval_100_stock_top8.json),
[`v13.1`](results/phase21/humaneval_100_anm_v13_1_top1miss2.json),
[`v13 fast`](results/phase21/humaneval_100_anm_v13_dual_surg.json).
Same model file, same prompts, same seed. Speed-up ≈ 3.2× wall clock for −1 point pass@1.
Caveat: one model, one quant, one run per configuration — differences of 1–3 problems are inside run-to-run noise.

### Qwen4-35B-A3B Uncensored, IQ2_XXS (21.5 GB, does not fit in 8 GB) — HumanEval-20, 4K ctx

| Mode | pass | avg tok/s | peak tok/s | wall |
|---|---|---|---|---|
| Stock-exact (no drafter) | 20 / 20 | 42.4 | 47.0 | 103 s |
| ANM-v14 exact (DFlash2, 0 dropped experts) | 19 / 20 | 57.9 | 76.9 | 87 s |
| ANM-v14 balanced | 18 / 20 | 69.4 | 93.1 | 88 s |
| ANM-v14 fast (unsplit graph) | 18 / 20 | 82.4 | 104.8 | 70 s |

File: [`results/phase27/he20_official.json`](results/phase27/he20_official.json).
**Only 20 problems** — treat as a smoke test, not a benchmark. "Stock-exact" here already uses our HotSet/expert cache;
the fast path loses ~2 problems and is not lossless.

### 64K context + anti-loop sampling (same model, security-triage workload)

| Metric | Result |
|---|---|
| Context | 65,536 (KV q8_0/q4_0), peak VRAM 7.5–7.7 GiB |
| Repetition loops | 0 / 5 prompts (`hola` answered in 14 tokens) |
| Decode speed at 64K | 46–66 tok/s |
| OpenAI `tools` call | valid `tool_calls` returned |

File: [`results/phase27/cybersec_fast.json`](results/phase27/cybersec_fast.json).

### ColdShadow / AutoQ2K (Qwen3-30B Q4_K_M, 17.3 GB)

Stock 6.24 tok/s → 19.21 tok/s warm (3.08×) using an auto-built Q2 "shadow" of the experts kept in VRAM.
First start builds the shadow (~251 s); cached start ~12 s. **KLD of AutoQ2K itself was never measured** — the
ColdShadow IQ2_M KLD is, AutoQ2K's is not. See [`results/phase20`](results/phase20).

## What did not work

- **Dense models that already fit in VRAM get nothing from ANM.** Muse-Glimmer-30B IQ2_V2 ran at stock speed either way.
- **Optimizations are not additive.** DualGraph + ColdShadow + SurgicalGate was *slower* than ColdShadow alone (12.7 vs 14.8 tok/s).
- **`presence_penalty` / `temp=0.6` with a DFlash2 drafter** cut draft acceptance length from ~3.0 to ~1.8 (−45% speed). Use DRY instead.
- **`temp=0`, `repeat_penalty=1`, no DRY on an IQ2 model loops** on short Spanish chat. DRY (0.8 / 1.75 / 3) fixed it at no speed cost.
- **Cache expert bias ≥ 1.5** drifts target logits away from the drafter and hurts quality.
- **128K context with an oversized expert cache** crosses the Windows WDDM VRAM cliff (~7.7 GiB) and speed collapses.
- **Turbo mode** (15/20 on HumanEval-20) is too lossy for code.
- **The old desktop GUI harness** (agent loop, plugins, sessions, web UI) was unreliable and has been removed. Only the CLI remains.
- Earlier "projected" speed-ups for GPUs we do not own (H200, 5090, …) were extrapolations and have been deleted.

## Repo layout

| Path | What |
|---|---|
| [`patches/anm_v14_llama_cpp.patch`](patches) | Full engine diff against llama.cpp `69018f9` (22 files, ~6.6k lines) |
| [`harness/`](harness) | `anm-cli`: `scan`, `probe`, `plan`, `chat`, `serve`, `hf-search` (Rust) |
| [`experiments/`](experiments) | Scripts that produced the phase 18/27 results |
| [`results/`](results) | Raw JSON behind every number above |
| [`docs/LEARNINGS.md`](docs/LEARNINGS.md) | Engineering notes worth reusing |

## Build & run (Windows, CUDA)

```powershell
git clone https://github.com/ggml-org/llama.cpp _llama_src
git -C _llama_src checkout 69018f9
git -C _llama_src apply ..\patches\anm_v14_llama_cpp.patch
cmake -S _llama_src -B _llama_src/build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build _llama_src/build --config Release -j
cd harness; cargo build --release --bin anm-cli
```

Put GGUF files under `models/`, then:

```powershell
anm-cli scan                          # list models and detected architecture
anm-cli plan <model> --mode fast      # show the exact llama-server flags/env it will use
anm-cli chat  <model> --mode fast     # terminal chat
anm-cli serve <model> --ctx 65536     # OpenAI API at http://127.0.0.1:8080/v1 (localhost only, no key)
```

`serve` auto-attaches a companion `*Repair*LoRA*.gguf` and a matching DFlash2 drafter if they sit next to the model.

## Limits

One GPU, one OS, a handful of models (Qwen3 / Qwen3-Coder / Qwen4 MoE, GLM-4.7-Flash). Other MoE architectures are
untested; the planner refuses to apply MoE tricks to dense models. Quality numbers use small samples.
