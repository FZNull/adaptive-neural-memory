# Engineering notes (what transferred, what did not)

Measured on RTX 4060 8 GB / 16 GB RAM / Windows. Model: Qwen4-35B-A3B IQ2_XXS (256 experts, top-8) unless stated.

## 1. Speculative decoding and sampling
- **DRY beats presence/repeat penalties when a drafter is in use.** Presence penalty 0.6 + temp 0.6 dropped DFlash2
  mean accepted length 2.9–3.2 → 1.65–2.13 (speed −45%). DRY (`multiplier 0.8, base 1.75, allowed_length 3`) penalises
  only ≥3-token repeats, so normal tokens keep full acceptance. It removed the short-chat loop (`hola` → 14 tokens).
- **Truncate the drafter's output vocab** (`lm_head` rows) to the first 65,536 tokens: draft step 1.75 ms, no change to the
  target's output distribution because the target still verifies every token. (Only valid if the drafter rarely proposes
  rarer tokens; verification keeps it lossless.)
- Drafter at `n_max=4` beat larger `n_max` on the MoE target: extra draft tokens touch more experts per verify step.

## 2. MoE expert cache (`--cpu-moe` + VRAM cache)
- A LoRA that only targets `output.weight` should not disable expert caching. Guard per tensor (does any LoRA touch an
  expert tensor?) instead of "any LoRA loaded".
- Cache-biased routing: add a small bias to router logits for experts already resident, but **protect the top-k**
  (bias 0.30, protect top-4, verify top-3). Hit rate went to 97–99%. Bias ≥ 1.5 hurt quality.
- Persist the hot-expert set across runs (HotSet file) and save it after the cache is ~90% filled, including during
  speculative batches (`n_tokens` 1..8), otherwise it never saves when a drafter is active.
- On WDDM, every host↔device sync costs ~3–4 ms. Capturing the decode step as one CUDA graph and refreshing the LRU only
  every N steps ("unsplit", N=24) cut 82 graph splits (150 ms) to 2 splits (23 ms) per step.
- Rare cold experts can be computed on the CPU inside the captured graph (host callback) instead of being dropped;
  that is the "zero-drop" mode: slower (~69 vs ~82 tok/s) but with no approximation.

## 3. VRAM budgeting on 8 GB Windows
- Performance falls off a cliff above ~7.6–7.7 GiB used (WDDM spill). Budget expert cache from what is left after
  weights-on-GPU + target KV + drafter KV + sparse-indexer growth (+1.5 MiB per 1K ctx past 16K on `qwen4exp`) + compute buffer.
- Working points for this model: 4K ctx → ~4.1 GiB cache; 64K → ~3.4 GiB; 128K → ≤ 2.65 GiB.
- KV q8_0 for K and q4_0 for V was safe here; q4_0 K corrupts some models.
- Put `token_embd` on CPU for 248K-vocab models; it frees ~450 MiB for cache at negligible cost.

## 4. Things that looked good on paper and did not pay off
- Stacking every optimisation (DualGraph + ColdShadow + SurgicalGate) — not additive, sometimes slower.
- Speculation on a dense model that already fits in VRAM — no gain.
- Aggressive "turbo" gating — syntax errors in code (15/20 vs 18/20).
- Rule-of-thumb projections for GPUs we could not test. Do not publish them.

## 5. Process lessons
- Report wall-clock for a fixed task set plus pass@k, not peak tok/s. Peak numbers (104.8 tok/s) came from a single easy task.
- Keep a stock baseline in the same harness, same seed, same prompts.
- A planner must decide MoE vs dense from GGUF metadata, not from file names.
