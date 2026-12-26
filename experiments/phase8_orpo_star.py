"""Phase 8 Pillar 2 — ORPO-STaR (Contrastive Oracle-Failure Learning) + rsLoRA (Attn + MLP)
over VRAM-safe masked-lm_head on an 8 GB RTX 4060 (ZERO reference model in VRAM!).

Replaces naive 3-epoch SFT (which overfit at loss=0.0002 on systems_v2) with:
1. Reference-free ORPO (Odds Ratio Preference Optimization, Hong et al. 2024):
   Pairs every verified training trace (`chosen`) with a realistic oracle-caught failure bug
   (`rejected`, e.g., FIFO missing `move_to_end`, omitting `kv_gb`, `bpw*8` unit bug, missing `deq_eff`).
2. `rsLoRA` (`use_rslora=True`) targeting BOTH Attention (`q/k/v/o`) AND MLP (`gate/up/down`),
   where algorithmic and arithmetic weights live, exported with exact `alpha * sqrt(r)` GGUF scaling.
3. 2 epochs with cosine decay to prevent overfitting while keeping peak VRAM <= 6.5 GB (0% WDDM spill).
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path

from anm.engine import ExecutionEngine
from experiments.phase2_benchmark import answer_matches
from experiments.phase4_star_dataset import StarExample, build_phase4_splits
from experiments.phase7_systems_v2 import build_composite_systems_train


def _synthesize_realistic_bug(ex: StarExample) -> str:
    """Create a realistic failure trace matching actual Phase 3-7 observed LLM bugs (for ORPO rejected)."""
    code = ex.verified_code
    # 1. LRU bugs (observed in COMP_2 & S2: forgetting move_to_end -> FIFO!)
    if "move_to_end" in code:
        return code.replace("        c.move_to_end(k)\n", "        pass\n").replace(
            "        cache.move_to_end(k)\n", "        pass\n"
        )
    # 2. Roofline bugs (observed in S1 & COMP_1: dropping KV cache or multiplying bpw by 8)
    if "/ 8.0" in code and "+ " in code:
        buggy = re.sub(r"\+\s*[0-9.]+(?=\)\s*/)", "", code, count=1)
        if buggy != code:
            return buggy
        return code.replace("/ 8.0", "* 8.0", 1)
    # 3. KV cache formula bug: omitting factor of 2 (K and V)
    if "kv_bytes = 2 *" in code:
        return code.replace("kv_bytes = 2 *", "kv_bytes =", 1)
    # 4. PCIe vs CPU speedup bug: inverting ratio (t_cpu / t_pcie)
    if "t_pcie / t_cpu" in code:
        return code.replace("t_pcie / t_cpu", "t_cpu / t_pcie", 1)
    # Fallback: omitting dequant efficiency or scaling factor
    return code.replace("1.0 /", "1.0 *", 1)


def build_orpo_pairs(out_jsonl: Path) -> dict:
    """Construct verified (prompt, chosen_code, rejected_bug_code) pairs with zero holdout leakage."""
    all_train = list(build_phase4_splits()["train"]) + build_composite_systems_train()
    eng = ExecutionEngine(timeout_s=5.0, persistent=True)
    pairs: list[dict] = []
    verified_diff = 0
    try:
        for it in all_train:
            r_ok = eng.run_python(it.verified_code)
            if not (r_ok.ok and answer_matches(r_ok.stdout, it.expected, it.tol)):
                raise RuntimeError(f"Chosen trace failed oracle on {it.eid}")
            rej = _synthesize_realistic_bug(it)
            r_bad = eng.run_python(rej)
            if not (r_bad.ok and answer_matches(r_bad.stdout, it.expected, it.tol)):
                verified_diff += 1
            pairs.append(
                {
                    "eid": it.eid,
                    "prompt": it.prompt,
                    "chosen": it.verified_code,
                    "rejected": rej,
                    "expected": it.expected,
                }
            )
    finally:
        eng.close()

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    return {"total_pairs": len(pairs), "verified_wrong_rejected": verified_diff, "jsonl": str(out_jsonl)}


def _masked_avg_logp(model, inp, lbl):
    """Compute (nll_loss, avg_logp) strictly on unmasked response tokens (labels != -100) without 152k spill."""
    import torch

    base_out = model.base_model.model.model(input_ids=inp, use_cache=False)
    hidden = base_out.last_hidden_state[:, :-1, :]
    shift_lbl = lbl[:, 1:]
    valid_mask = shift_lbl != -100
    valid_hidden = hidden[valid_mask]
    valid_targets = shift_lbl[valid_mask]
    logits = model.base_model.model.lm_head(valid_hidden)
    nll = torch.nn.functional.cross_entropy(logits.float(), valid_targets, reduction="mean")
    avg_logp = -nll
    return nll, avg_logp


def train_orpo_rslora_attn_mlp(
    pairs_jsonl: Path,
    peft_out_dir: Path,
    gguf_out_path: Path,
    epochs: int = 2,
    grad_accum: int = 4,
    lr: float = 1.5e-4,
    orpo_lambda: float = 0.25,
    rank: int = 16,
    alpha: int = 16,
    max_len: int = 448,
) -> dict:
    """Reference-free ORPO + rsLoRA (Attn + MLP) trained strictly inside <= 6.5 GB VRAM on RTX 4060."""
    import bitsandbytes as bnb
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from anm.cema_runtime import LORA_TRAINED_SYS_PROMPTS
    from experiments.phase4_eval_gate import export_peft_qwen2_to_gguf
    from experiments.phase4_qlora_train import MODEL_ID, _extract_ids

    assert torch.cuda.is_available()
    torch.manual_seed(2026)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    sys_prompt = LORA_TRAINED_SYS_PROMPTS["systems"]
    rows = [json.loads(ln) for ln in pairs_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]

    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_cfg,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        dtype=torch.bfloat16,
        use_kernels=False,
    )
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    # rsLoRA targeting BOTH Attention AND MLP layers!
    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        use_rslora=True,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    load_s = time.perf_counter() - t_load0

    def _encode_pair(prompt: str, code: str):
        pref = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": prompt}]
        full = pref + [{"role": "assistant", "content": f"```python\n{code}\n```"}]
        p_ids = _extract_ids(tokenizer.apply_chat_template(pref, tokenize=True, add_generation_prompt=True))
        f_ids = _extract_ids(tokenizer.apply_chat_template(full, tokenize=True, add_generation_prompt=False))[:max_len]
        inp = torch.tensor([f_ids], dtype=torch.long)
        lbl = inp.clone()
        lbl[:, : min(len(p_ids), len(f_ids))] = -100
        return inp, lbl

    encoded = [(_encode_pair(r["prompt"], r["chosen"]), _encode_pair(r["prompt"], r["rejected"])) for r in rows]

    optimizer = bnb.optim.PagedAdamW8bit(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )
    total_steps = math.ceil(len(encoded) / grad_accum) * epochs
    step_metrics: list[dict] = []
    opt_step = 0

    model.train()
    t0 = time.perf_counter()
    for ep in range(epochs):
        perm = torch.randperm(len(encoded)).tolist()
        optimizer.zero_grad(set_to_none=True)
        a_tot, a_sft, a_or, a_margin, acnt = 0.0, 0.0, 0.0, 0.0, 0
        for i, si in enumerate(perm):
            (w_inp, w_lbl), (l_inp, l_lbl) = encoded[si]
            w_inp, w_lbl = w_inp.to("cuda", non_blocking=True), w_lbl.to("cuda", non_blocking=True)
            l_inp, l_lbl = l_inp.to("cuda", non_blocking=True), l_lbl.to("cuda", non_blocking=True)

            sft_loss, w_logp = _masked_avg_logp(model, w_inp, w_lbl)
            _rej_nll, l_logp = _masked_avg_logp(model, l_inp, l_lbl)

            # Stable log-odds: log(p / (1 - p)) = logp - log(1 - exp(logp))
            w_odds = w_logp - torch.log1p(-torch.exp(w_logp.clamp(max=-1e-5)))
            l_odds = l_logp - torch.log1p(-torch.exp(l_logp.clamp(max=-1e-5)))
            log_ratio = w_odds - l_odds
            or_loss = -F.logsigmoid(log_ratio)
            loss = sft_loss + orpo_lambda * or_loss
            (loss / grad_accum).backward()

            a_tot += float(loss.detach().cpu())
            a_sft += float(sft_loss.detach().cpu())
            a_or += float(or_loss.detach().cpu())
            a_margin += float(log_ratio.detach().cpu())
            acnt += 1

            if acnt == grad_accum or i == len(perm) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_step += 1
                cur_lr = max(lr * 0.5 * (1.0 + math.cos(math.pi * opt_step / max(total_steps, 1))), lr * 0.1)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                m = {
                    "step": opt_step,
                    "loss": round(a_tot / acnt, 4),
                    "sft": round(a_sft / acnt, 4),
                    "or": round(a_or / acnt, 4),
                    "odds_margin": round(a_margin / acnt, 3),
                }
                step_metrics.append(m)
                print(
                    f"[ORPO-rsLoRA ep {ep+1}/{epochs} step {opt_step}/{total_steps}] "
                    f"loss={m['loss']:.4f} sft={m['sft']:.4f} or={m['or']:.4f} margin={m['odds_margin']:+.3f}",
                    flush=True,
                )
                a_tot = a_sft = a_or = a_margin = 0.0
                acnt = 0

    train_s = time.perf_counter() - t0
    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    peak_res = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    peft_out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(peft_out_dir))
    export_peft_qwen2_to_gguf(peft_out_dir, gguf_out_path)

    del model, optimizer
    torch.cuda.empty_cache()

    return {
        "method": "ORPO-STaR + rsLoRA (Attn+MLP) + masked-lm_head",
        "rank": rank,
        "alpha_peft": alpha,
        "alpha_gguf_effective": round(alpha * math.sqrt(rank), 2),
        "orpo_lambda": orpo_lambda,
        "epochs": epochs,
        "trainable_params": trainable,
        "train_pairs": len(rows),
        "model_load_s": round(load_s, 2),
        "train_time_s": round(train_s, 2),
        "peak_vram_allocated_mib": peak_alloc,
        "peak_vram_reserved_mib": peak_res,
        "initial_step": step_metrics[0],
        "final_step": step_metrics[-1],
        "gguf_path": str(gguf_out_path),
        "gguf_size_mib": round(gguf_out_path.stat().st_size / (1024 * 1024), 2),
    }


def eval_systems_v3_gate(root: Path) -> dict:
    """Strict Regression Gate for ORPO-rsLoRA `systems_v3` on COMP_1, COMP_2, and all 12 unseen holdouts."""
    from anm.cema_runtime import LORA_TRAINED_SYS_PROMPTS
    from anm.llm_backend import LlamaServerBackend
    from experiments.phase5_eval_multilora import COMPOSITE_TASKS, _eval_holdout_item

    server_bin = root / "bin" / "llama-cpp" / "llama-server.exe"
    model_7b = root / "models" / "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    draft_7b = root / "models" / "drafts" / "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf"
    v3_lora = root / "models" / "loras" / "anm_roofline_orpo_v3_r16.gguf"
    ex = ExecutionEngine(timeout_s=6.0, persistent=True)
    sys_p = LORA_TRAINED_SYS_PROMPTS["systems"]
    holdouts = build_phase4_splits()["holdout_domain"]

    try:
        with LlamaServerBackend(
            server_bin,
            model_7b,
            n_gpu_layers=99,
            ctx_size=4096,
            threads=4,
            cache_type_k="q8_0",
            cache_type_v="q8_0",
            ubatch_size=256,
            lora_paths=[v3_lora],
            lora_init_without_apply=True,
            spec_type="ngram-cache,draft-simple",
            draft_model_path=draft_7b,
            draft_n_max=10,
            draft_ngl=99,
            draft_p_min=0.4,
        ) as llm:
            lora_on = [{"id": 0, "scale": 1.0}]
            comp_rows = []
            for cid, cprompt, cexp, ctol in COMPOSITE_TASKS:
                r = _eval_holdout_item(llm, ex, cprompt, sys_p, lora_on, cexp, ctol)
                r["cid"] = cid
                comp_rows.append(r)

            ho_rows = []
            for it in holdouts:
                r = _eval_holdout_item(llm, ex, it.prompt, sys_p, lora_on, it.expected, it.tol)
                r["eid"] = it.eid
                ho_rows.append(r)

            vram_mib = llm.vram_used_mib
    finally:
        ex.close()

    comp_ok = sum(r["correct"] for r in comp_rows)
    ho_ok = sum(r["correct"] for r in ho_rows)
    promoted = (comp_ok == len(comp_rows)) and (ho_ok >= 9)
    res = {
        "adapter": str(v3_lora),
        "vram_used_mib": vram_mib,
        "composite_correct": f"{comp_ok}/{len(comp_rows)}",
        "composite_pct": round(100.0 * comp_ok / len(comp_rows), 1),
        "systems_holdout_12_correct": f"{ho_ok}/{len(ho_rows)}",
        "systems_holdout_12_pct": round(100.0 * ho_ok / len(ho_rows), 1),
        "decision": "PROMOTE_V3" if promoted else "REJECT_V3",
        "composite_details": comp_rows,
        "holdout_details": ho_rows,
    }
    (root / "results" / "phase8" / "systems_v3_orpo_gate.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    res_dir = root / "results" / "phase8"
    res_dir.mkdir(parents=True, exist_ok=True)
    pairs_path = res_dir / "orpo_systems_v3_pairs.jsonl"
    meta = build_orpo_pairs(pairs_path)
    print("ORPO_PAIRS:", json.dumps(meta, indent=2), flush=True)

    if "--train" in sys.argv:
        rep = train_orpo_rslora_attn_mlp(
            pairs_jsonl=pairs_path,
            peft_out_dir=res_dir / "peft_systems_v3_orpo_r16",
            gguf_out_path=root / "models" / "loras" / "anm_roofline_orpo_v3_r16.gguf",
        )
        (res_dir / "systems_v3_orpo_train.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print("ORPO_TRAIN_DONE:", json.dumps(rep, indent=2), flush=True)

    if "--eval" in sys.argv:
        gate = eval_systems_v3_gate(root)
        print("ORPO_GATE:", json.dumps({k: v for k, v in gate.items() if k != "holdout_details"}, indent=2), flush=True)
