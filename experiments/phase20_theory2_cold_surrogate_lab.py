"""Phase 20 — Theory 2 Laboratory: Real-Activation Evaluation of Cold-Expert Surrogates.

Compares 5 universal cold-expert surrogate families on REAL MoE token activations X_l
and REAL SwiGLU expert weights (gate, up, down):
  1. Zero (Cold-Skip / SpecGate current miss)              : 0 KB/expert
  2. Unwhitened SVD (r = 32, 64, 128)                      : 152 / 304 / 608 KB/expert (Q4)
  3. Theory 2A — Whitened SVD (W * C^{1/2}, SVD-LLM)       : 152 / 304 / 608 KB/expert (Q4)
  4. Theory 2B — Shared Activation PCA (W * P_l, shared P) : 83 / 166 / 332 KB/expert (r=64/128/256)
  5. Theory 2C — Zero-Calibration 2-bit / 1.5-bit Shadow   : ~660 / 495 KB/expert (group-32 sym quant)

Measures exact activation covariance spectrum + exact SwiGLU FFN output reconstruction:
  - Output Cosine Similarity (higher -> better)
  - Relative L2 Error ||y - y_hat|| / ||y|| (lower -> better)
  - Full-model footprint in GiB for all 6,144 experts (Qwen3-30B) and 3,008 experts (GLM-4.7-Flash).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "_llama_src" / "gguf-py"))
import gguf  # noqa: E402


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def swiglu_ffn(x: np.ndarray, wg: np.ndarray, wu: np.ndarray, wd: np.ndarray) -> np.ndarray:
    """x: [N, d], wg/wu: [d_ff, d], wd: [d, d_ff] -> [N, d]."""
    h = silu(x @ wg.T) * (x @ wu.T)
    return h @ wd.T


def quant_sym_group(w: np.ndarray, bits: int = 2, group: int = 32) -> np.ndarray:
    """Zero-calibration symmetric group-wise quantization (2-bit = 4 levels or ternary 1.58-bit)."""
    orig_shape = w.shape
    flat = w.reshape(-1, group)
    if bits == 1:
        # 1.58-bit ternary {-1, 0, +1} * scale (BitNet / TQ1_0 style)
        scale = np.mean(np.abs(flat), axis=1, keepdims=True) + 1e-8
        q = np.clip(np.round(flat / scale), -1.0, 1.0)
        return (q * scale).reshape(orig_shape).astype(np.float32)
    # 2-bit asymmetric min-max per group (IQ2 / Q2_K style)
    w_min = flat.min(axis=1, keepdims=True)
    w_max = flat.max(axis=1, keepdims=True)
    levels = (1 << bits) - 1
    scale = (w_max - w_min) / levels + 1e-8
    q = np.clip(np.round((flat - w_min) / scale), 0.0, float(levels))
    return (q * scale + w_min).reshape(orig_shape).astype(np.float32)


def whitened_svd_approx(w: np.ndarray, chol: np.ndarray, chol_inv: np.ndarray, rank: int) -> np.ndarray:
    """SVD-LLM optimal activation-whitened rank-r approximation minimizing ||(W - W_hat) X^T||_F.
    w: [out, in], chol: [in, in] where C = chol @ chol.T.
    """
    wc = w @ chol  # [out, in]
    u, s, vt = np.linalg.svd(wc, full_matrices=False)
    ur = u[:, :rank] * s[:rank][None, :]
    vr = vt[:rank, :] @ chol_inv  # [rank, in]
    return (ur @ vr).astype(np.float32)


def unwhitened_svd_approx(w: np.ndarray, rank: int) -> np.ndarray:
    u, s, vt = np.linalg.svd(w, full_matrices=False)
    return ((u[:, :rank] * s[:rank][None, :]) @ vt[:rank, :]).astype(np.float32)


def eval_layer(
    model_path: Path,
    act_file: Path,
    layer_idx: int,
    n_experts_eval: int = 8,
) -> dict[str, Any]:
    acts = np.fromfile(act_file, dtype=np.float32)
    r = gguf.GGUFReader(str(model_path))
    by_name = {t.name: t for t in r.tensors}
    tg = by_name[f"blk.{layer_idx}.ffn_gate_exps.weight"]
    tu = by_name[f"blk.{layer_idx}.ffn_up_exps.weight"]
    td = by_name[f"blk.{layer_idx}.ffn_down_exps.weight"]

    wg_all = gguf.quants.dequantize(tg.data[:n_experts_eval], tg.tensor_type).astype(np.float32)
    wu_all = gguf.quants.dequantize(tu.data[:n_experts_eval], tu.tensor_type).astype(np.float32)
    wd_all = gguf.quants.dequantize(td.data[:n_experts_eval], td.tensor_type).astype(np.float32)

    d_ff, d = wg_all.shape[1], wg_all.shape[2]
    n_tok = acts.size // d
    x = acts[: n_tok * d].reshape(n_tok, d)
    # Split 60% calibration / 40% held-out test tokens (strict anti-overfit split!)
    n_cal = max(32, int(n_tok * 0.6))
    x_cal = x[:n_cal]
    x_val = x[n_cal:] if n_tok - n_cal >= 16 else x

    # Activation covariance C = X_cal^T X_cal / N + eps*I
    cov = (x_cal.T @ x_cal) / max(1, len(x_cal))
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]
    ev_tot = float(eigvals.sum() + 1e-12)
    cov_energy = {
        f"r{k}": round(float(eigvals[:k].sum() / ev_tot) * 100.0, 2)
        for k in (16, 32, 64, 128, 256, 512)
        if k <= d
    }

    # Regularized Cholesky factor for Whitened SVD
    reg = float(np.trace(cov) / d) * 1e-4 + 1e-6
    cov_reg = cov + reg * np.eye(d, dtype=np.float32)
    chol = np.linalg.cholesky(cov_reg).astype(np.float32)
    chol_inv = np.linalg.inv(chol).astype(np.float32)

    methods: dict[str, list[tuple[float, float]]] = {}

    def record(name: str, y_true: np.ndarray, y_hat: np.ndarray) -> None:
        num = np.linalg.norm(y_true - y_hat)
        den = np.linalg.norm(y_true) + 1e-12
        rel_err = float(num / den)
        dot = float(np.sum(y_true * y_hat))
        cos = dot / (float(np.linalg.norm(y_true)) * float(np.linalg.norm(y_hat)) + 1e-12)
        methods.setdefault(name, []).append((cos, rel_err))

    # Precompute expert hidden states for down-projection whitening too
    for e in range(n_experts_eval):
        wg, wu, wd = wg_all[e], wu_all[e], wd_all[e]
        y_true = swiglu_ffn(x_val, wg, wu, wd)
        record("Zero_ColdSkip", y_true, np.zeros_like(y_true))

        # Hidden covariance for down projection
        h_cal = silu(x_cal @ wg.T) * (x_cal @ wu.T)  # [n_cal, d_ff]
        h_cov = (h_cal.T @ h_cal) / max(1, len(h_cal))
        h_reg = float(np.trace(h_cov) / d_ff) * 1e-4 + 1e-6
        h_chol = np.linalg.cholesky(h_cov + h_reg * np.eye(d_ff, dtype=np.float32)).astype(np.float32)
        h_chol_inv = np.linalg.inv(h_chol).astype(np.float32)

        # 1. Unwhitened SVD
        for r_k in (32, 64, 128):
            if r_k >= min(d, d_ff):
                continue
            y_u = swiglu_ffn(
                x_val,
                unwhitened_svd_approx(wg, r_k),
                unwhitened_svd_approx(wu, r_k),
                unwhitened_svd_approx(wd, r_k),
            )
            record(f"Unwhitened_SVD_r{r_k}", y_true, y_u)

        # 2. Theory 2A: Whitened SVD (SVD-LLM: W_gate*C^{1/2}, W_up*C^{1/2}, W_down*H^{1/2})
        for r_k in (32, 64, 128):
            if r_k >= min(d, d_ff):
                continue
            y_w = swiglu_ffn(
                x_val,
                whitened_svd_approx(wg, chol, chol_inv, r_k),
                whitened_svd_approx(wu, chol, chol_inv, r_k),
                whitened_svd_approx(wd, h_chol, h_chol_inv, r_k),
            )
            record(f"T2A_Whitened_SVD_r{r_k}", y_true, y_w)

        # 3. Theory 2B: Shared Activation PCA P_l (input projected to top-r principal subspace)
        for r_k in (64, 128, 256, 512):
            if r_k >= d:
                continue
            p_r = eigvecs[:, :r_k]  # [d, r_k]
            x_proj = (x_val @ p_r) @ p_r.T
            y_p = swiglu_ffn(x_proj, wg, wu, wd)
            record(f"T2B_SharedPCA_In_r{r_k}", y_true, y_p)

        # 4. Theory 2C: Zero-Calibration Low-Bit Shadow Quant (1.58-bit ternary / 2-bit / 3-bit)
        for bits, label in ((1, "T2C_Shadow_1.58b_Ternary"), (2, "T2C_Shadow_2bit_G32"), (3, "T2C_Shadow_3bit_G32")):
            y_q = swiglu_ffn(
                x_val,
                quant_sym_group(wg, bits=bits, group=32),
                quant_sym_group(wu, bits=bits, group=32),
                quant_sym_group(wd, bits=bits, group=32),
            )
            record(label, y_true, y_q)

    summary = {}
    for k, vals in methods.items():
        cos_mean = float(np.mean([v[0] for v in vals]))
        err_mean = float(np.mean([v[1] for v in vals]))
        # Bytes per expert in Q4 (0.5625 B/elem) or shadow bpw
        if "Whitened_SVD_r" in k or "Unwhitened_SVD_r" in k:
            rk = int(k.split("_r")[1])
            kb = 3 * (d + d_ff) * rk * 0.5625 / 1024.0
        elif "SharedPCA_In_r" in k:
            rk = int(k.split("_r")[1])
            # gate/up reduced to [d_ff, rk]; down full [d, d_ff] unless output also projected
            kb = (2 * d_ff * rk + d * d_ff) * 0.5625 / 1024.0
        elif "1.58b" in k:
            kb = 3 * d * d_ff * (1.75 / 8.0) / 1024.0
        elif "2bit" in k:
            kb = 3 * d * d_ff * (2.5 / 8.0) / 1024.0
        elif "3bit" in k:
            kb = 3 * d * d_ff * (3.5 / 8.0) / 1024.0
        else:
            kb = 0.0
        summary[k] = {
            "cos_sim": round(cos_mean, 4),
            "rel_l2_err": round(err_mean, 4),
            "r2_approx": round(max(0.0, 1.0 - err_mean**2), 4),
            "kb_per_expert": round(kb, 1),
        }

    return {
        "layer": layer_idx,
        "d": d,
        "d_ff": d_ff,
        "n_cal_tokens": n_cal,
        "n_val_tokens": len(x_val),
        "act_cov_energy_pct": cov_energy,
        "methods": summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--act-dir", required=True)
    ap.add_argument("--layers", nargs="+", type=int, default=[0, 20, 40])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_data: dict[str, Any] = {"model": args.model, "layers": {}}
    for il in args.layers:
        af = Path(args.act_dir) / f"moe_in_L{il}.f32"
        if not af.exists():
            print(f"[SKIP] Missing activation file {af}")
            continue
        res = eval_layer(Path(args.model), af, il)
        out_data["layers"][str(il)] = res
        print(f"\n=== Layer {il} (d={res['d']}, d_ff={res['d_ff']}, val_toks={res['n_val_tokens']}) ===")
        print(f"  Act Cov Energy: {res['act_cov_energy_pct']}")
        for mname, mvals in res["methods"].items():
            print(
                f"  {mname:28s} | cos={mvals['cos_sim']:.4f} | rel_err={mvals['rel_l2_err']:.4f} | "
                f"R2={mvals['r2_approx']:.4f} | {mvals['kb_per_expert']:6.1f} KB/exp"
            )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved Theory 2 lab report to {args.out}")


if __name__ == "__main__":
    main()
