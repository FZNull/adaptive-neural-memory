# Upstream PR Draft — `llama : fix MLA graph reuse when kv_unified + fused_kv_rows is active`

**Target Repository:** `ggml-org/llama.cpp`  
**Base Commit:** `69018f9` (`b13718`)  
**Standalone Patch:** [`patches/upstream_pr_mla_graph_reuse_fix.patch`](../patches/upstream_pr_mla_graph_reuse_fix.patch) (`1` file, `+4/-1` lines, zero external dependencies).

---

## Summary / Root Cause

On MLA architectures (`deepseek2`, `GLM-4.7-Flash`, DeepSeek-V2/V3/R1, Kimi-K2) running under `llama-server` (where `cparams.kv_unified = true` and `cparams.fused_kv_rows = true` with Flash Attention enabled), **computation graph reuse is completely broken (`graphs reused = 0` on every decode token)**:

1. `build_attn_inp_k_impl()` (`src/llama-graph.cpp:4057`) intentionally constructs only a raw KQ mask without `kv_rows`:
   ```cpp
   inp->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, mctx_cur, ubatch, cparams);
   ```
   leaving `inp->self_attn_mask.rows == nullptr`.
2. However, `llm_graph_input_attn_k::can_reuse_impl()` (`src/llama-graph.cpp:798`) calls `can_reuse_attn_mask(self_attn_mask, mctx, params.ubatch, params.cparams)`.
3. Inside `can_reuse_attn_mask()`, when `cparams.fused_kv_rows && cparams.kv_unified` is true, `use_rows` evaluates to `true`, so:
   ```cpp
   if (use_rows != (attn_mask.rows != nullptr)) {
       return false;
   }
   ```
   **always returns `false`**, forcing `llama-server` to rebuild and reallocate the full computation graph (e.g., 3,642 nodes on GLM-4.7-Flash) on **every single generated token**.

## Fix (`src/llama-graph.cpp`)

When `self_attn_mask.rows == nullptr`, check `can_reuse_kq_mask()` directly (matching the raw mask created by `build_attn_inp_k_impl()`):

```cpp
bool llm_graph_input_attn_k::can_reuse_impl(const llm_graph_params & params) {
    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;

    res &= self_attn_mask.rows != nullptr
        ? can_reuse_attn_mask(self_attn_mask, mctx, params.ubatch, params.cparams)
        : can_reuse_kq_mask(self_attn_mask.raw, mctx, params.ubatch, params.cparams);

    return res;
}
```

## Verification (Pure Stock `llama.cpp`, Zero Other Modifications)

- **Model:** `GLM-4.7-Flash-UD-IQ2_M.gguf` (`deepseek2` MLA + MoE, 47 layers)
- **Hardware:** NVIDIA RTX 4060 8 GB, Ryzen 5 5500, Windows 11, CUDA 13.5
- **Command:** `llama-server -m GLM-4.7-Flash-UD-IQ2_M.gguf -c 4096 -b 512 -ub 256 -t 6 -ngl 99 --cpu-moe --moe-cache-mib 4600 -fa on -ctk q4_0 -ctv q4_0 -cram 0 --reasoning-budget 0`
- **Workload:** 2 deterministic prompts (`temp=0`, `seed=42`, `max_tokens=160`, `cache_prompt=false`):

| Metric (`GLM-4.7-Flash`, pure Stock `llama-server`) | Before (`69018f9`) | After (5-line fix) | Delta |
|---|---:|---:|---:|
| `graphs reused` (Prompt 1, 160 tok) | `0` (`0.0%`) | **`159`** (`99.4%`) | `0 → 99.4%` |
| `graphs reused` (Cumulative, 320 tok) | `0` (`0.0%`) | **`317`** (`99.1%`) | `0 → 99.1%` |
| Warm Decode Speed (Prompt 2) | `28.67 tok/s` | **`39.83 tok/s`** | **`+38.9%`** |
| Bit-exactness / Output quality | Reference | **Identical** (`0` numerical change) | Bit-exact |

- Also verified `LLAMA_KV_ROWS_DISABLE=1` reproduced the exact same reuse restoration before patching, confirming `use_rows != (attn_mask.rows != nullptr)` as the sole root cause.
