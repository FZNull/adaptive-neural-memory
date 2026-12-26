"""Phase 4 Offline QLoRA 4-bit STaR Trainer for RTX 4060 8 GB.

Trains a real rank-16 LoRA adapter (`q_proj, k_proj, v_proj, o_proj`) atop
Qwen/Qwen2.5-7B-Instruct using 4-bit NF4 double quantization, gradient checkpointing,
and paged 8-bit AdamW so peak VRAM stays safely under 7.4 GB on an 8 GB RTX 4060.
Only trains on oracle-verified STaR traces from `results/phase4/star_train.jsonl`,
and computes loss ONLY on assistant response tokens (proper instruction-tuning masking).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

SPECIALIST_SYSTEM_PROMPT = (
    "You are ANM-v2, a precise local technical intelligence engine. "
    "Active Specialist: SYSTEMS & ROOFLINE ENGINEERING. "
    "Write concise, exact Python 3 stdlib code verifying all units (bits/8->bytes, GB, 1/s, KV cache in VRAM) "
    "inside a single ```python``` block printing ONLY the final answer on the last line."
)


def _extract_ids(obj) -> list[int]:
    if isinstance(obj, list):
        return obj
    if hasattr(obj, "get") and "input_ids" in obj:
        return list(obj["input_ids"])
    return list(obj)


def build_chat_tensors(tokenizer, prompt: str, code: str, max_len: int = 448) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenize system+user+assistant chat and mask prompt tokens with -100 so loss trains only the solution."""
    prefix_msgs = [
        {"role": "system", "content": SPECIALIST_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    full_msgs = prefix_msgs + [{"role": "assistant", "content": f"```python\n{code}\n```"}]

    prefix_ids = _extract_ids(tokenizer.apply_chat_template(prefix_msgs, tokenize=True, add_generation_prompt=True))
    full_ids = _extract_ids(tokenizer.apply_chat_template(full_msgs, tokenize=True, add_generation_prompt=False))
    if len(full_ids) > max_len:
        full_ids = full_ids[:max_len]

    input_ids = torch.tensor([full_ids], dtype=torch.long)
    labels = input_ids.clone()
    mask_len = min(len(prefix_ids), len(full_ids))
    labels[:, :mask_len] = -100
    return input_ids, labels


def train_star_qlora(
    dataset_jsonl: Path,
    peft_out_dir: Path,
    epochs: int = 3,
    grad_accum: int = 4,
    lr: float = 2e-4,
    rank: int = 16,
    alpha: int = 16,
) -> dict:
    assert torch.cuda.is_available(), "CUDA GPU required for Phase 4 QLoRA training."
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()

    rows = [json.loads(line) for line in dataset_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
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
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    load_s = time.perf_counter() - t_load0

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in model.parameters())

    # Use 8-bit paged AdamW from bitsandbytes to minimize VRAM optimizer state on 8 GB GPU
    import bitsandbytes as bnb

    optimizer = bnb.optim.PagedAdamW8bit(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )

    samples = [build_chat_tensors(tokenizer, r["prompt"], r["verified_code"]) for r in rows]
    total_opt_steps = math.ceil(len(samples) / grad_accum) * epochs

    model.train()
    t_train0 = time.perf_counter()
    step_losses: list[float] = []
    opt_step = 0

    for ep in range(epochs):
        perm = torch.randperm(len(samples)).tolist()
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_count = 0

        for idx_i, s_idx in enumerate(perm):
            inp, lbl = samples[s_idx]
            inp = inp.to("cuda", non_blocking=True)
            lbl = lbl.to("cuda", non_blocking=True)

            out = model(input_ids=inp, labels=lbl)
            loss = out.loss / grad_accum
            loss.backward()
            accum_loss += float(out.loss.detach().cpu())
            accum_count += 1

            if accum_count == grad_accum or idx_i == len(perm) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                # Linear cosine-like warmup/decay schedule
                opt_step += 1
                frac = opt_step / max(total_opt_steps, 1)
                cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * frac))
                for pg in optimizer.param_groups:
                    pg["lr"] = max(cur_lr, lr * 0.1)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                avg_l = accum_loss / accum_count
                step_losses.append(round(avg_l, 4))
                print(f"[epoch {ep+1}/{epochs} step {opt_step}/{total_opt_steps}] loss={avg_l:.4f} lr={cur_lr:.2e}", flush=True)
                accum_loss = 0.0
                accum_count = 0

    train_s = time.perf_counter() - t_train0
    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    peak_reserved_mib = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1)

    peft_out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(peft_out_dir))
    tokenizer.save_pretrained(str(peft_out_dir))

    metrics = {
        "base_model": MODEL_ID,
        "train_examples": len(rows),
        "epochs": epochs,
        "rank": rank,
        "alpha": alpha,
        "trainable_params": trainable,
        "total_params_4bit": total_p,
        "trainable_pct": round(100.0 * trainable / max(total_p, 1), 3),
        "model_load_s": round(load_s, 2),
        "train_time_s": round(train_s, 2),
        "peak_vram_allocated_mib": peak_vram_mib,
        "peak_vram_reserved_mib": peak_reserved_mib,
        "initial_loss": step_losses[0] if step_losses else None,
        "final_loss": step_losses[-1] if step_losses else None,
        "loss_curve": step_losses,
        "peft_adapter_dir": str(peft_out_dir),
    }
    (peft_out_dir.parent / "train_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out = train_star_qlora(
        dataset_jsonl=root / "results" / "phase4" / "star_train.jsonl",
        peft_out_dir=root / "results" / "phase4" / "peft_roofline_r16",
        epochs=3,
        grad_accum=4,
        lr=2e-4,
        rank=16,
        alpha=16,
    )
    print(json.dumps(out, indent=2))
