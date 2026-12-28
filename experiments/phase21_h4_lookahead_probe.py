"""Phase 21 Exp 3 — Offline H4 Lookahead Prefetch (L -> L+1) Top-K Expert Overlap Probe.

Empirically measures whether hidden state h_L (after attention, entering MoE layer L)
predicts the Top-K experts chosen by Router_{L+1}(h_{L+1}) on REAL token activations across
two distinct MoE architectures:
  1. Qwen3-30B-A3B Q4_K_M (48L, 128E, Top-8, softmax routing)
  2. GLM-4.7-Flash IQ2_M  (47L MLA, 64E, Top-4, sigmoid + exp_probs_b routing)

Evaluates both:
  - Zero-parameter Lookahead: Router_{L+1}(h_L) -> Top-K / Top-12 / Top-16 overlap & mass recall
  - Calibrated Linear Lookahead: Ridge map h_L -> h_{L+1} (60% train / 40% held-out tokens)

Saves verified metrics to `results/phase21/exp21_3_h4_lookahead_overlap.json`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "_llama_src" / "gguf-py"))
import gguf  # noqa: E402

BIN_DIR = ROOT / "_llama_src" / "build" / "bin"
PPL_BIN = BIN_DIR / "llama-perplexity.exe"
CORPUS = ROOT / "results" / "phase14" / "eval_corpus_es_code.txt"
OUT_JSON = ROOT / "results" / "phase21" / "exp21_3_h4_lookahead_overlap.json"


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / (e.sum(axis=-1, keepdims=True) + 1e-12)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _dump_acts(model_path: Path, out_dir: Path, cache_mib: int = 3800) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PATH"] = str(BIN_DIR) + os.pathsep + env.get("PATH", "")
    env["ANM_DUMP_MOE_ACTS"] = str(out_dir)
    cmd = [
        str(PPL_BIN), "-m", str(model_path), "-f", str(CORPUS),
        "-c", "256", "-b", "1", "-ub", "1", "--chunks", "1",
        "-t", "6", "-ngl", "99", "--cpu-moe", "--moe-cache-mib", str(cache_mib),
        "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "--no-warmup",
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"activation dump failed rc={res.returncode}: {res.stderr[-400:]}")


def _eval_pair(
    by_name: dict[str, Any],
    act_dir: Path,
    l_prev: int,
    l_next: int,
    top_k: int,
    use_sigmoid: bool,
) -> dict[str, Any] | None:
    w_name = f"blk.{l_next}.ffn_gate_inp.weight"
    f_prev = act_dir / f"moe_in_L{l_prev}.f32"
    f_next = act_dir / f"moe_in_L{l_next}.f32"
    if w_name not in by_name or not f_prev.exists() or not f_next.exists():
        return None

    wt = by_name[w_name]
    w_router = gguf.quants.dequantize(wt.data, wt.tensor_type).astype(np.float32)  # [n_exp, d]
    n_exp, d = w_router.shape
    bias_name = f"blk.{l_next}.exp_probs_b.bias"
    bias = None
    if bias_name in by_name:
        bt = by_name[bias_name]
        bias = gguf.quants.dequantize(bt.data, bt.tensor_type).astype(np.float32).reshape(1, -1)

    a_prev = np.fromfile(f_prev, dtype=np.float32)
    a_next = np.fromfile(f_next, dtype=np.float32)
    n_tok = min(a_prev.size // d, a_next.size // d)
    if n_tok < 32:
        return None
    h_prev = a_prev[: n_tok * d].reshape(n_tok, d)
    h_next = a_next[: n_tok * d].reshape(n_tok, d)

    # Cosine similarity cos(h_L, h_{L+1})
    dot = np.sum(h_prev * h_next, axis=-1)
    norms = np.linalg.norm(h_prev, axis=-1) * np.linalg.norm(h_next, axis=-1) + 1e-12
    mean_cos = float(np.mean(dot / norms))

    def score_logits(h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logits = h @ w_router.T
        probs = _sigmoid(logits) if use_sigmoid else _softmax(logits)
        sel = probs + bias if bias is not None else probs
        return sel, probs

    def eval_pred(h_src: np.ndarray, h_tgt: np.ndarray) -> dict[str, float]:
        sel_t, prob_t = score_logits(h_tgt)
        sel_p, _ = score_logits(h_src)
        n = len(h_tgt)
        top_t = np.argsort(-sel_t, axis=-1)[:, :top_k]
        top_p_k = np.argsort(-sel_p, axis=-1)[:, :top_k]
        top_p_12 = np.argsort(-sel_p, axis=-1)[:, : min(12, n_exp)]
        top_p_16 = np.argsort(-sel_p, axis=-1)[:, : min(16, n_exp)]

        ov_k, ov_12, ov_16, top1_hits, mass_rec = [], [], [], [], []
        for i in range(n):
            st = set(int(x) for x in top_t[i])
            sp = set(int(x) for x in top_p_k[i])
            sp12 = set(int(x) for x in top_p_12[i])
            sp16 = set(int(x) for x in top_p_16[i])
            ov_k.append(len(st & sp) / top_k)
            ov_12.append(len(st & sp12) / top_k)
            ov_16.append(len(st & sp16) / top_k)
            top1_hits.append(1.0 if int(top_t[i, 0]) == int(top_p_k[i, 0]) else 0.0)
            w_t = prob_t[i, top_t[i]]
            w_hit = sum(float(prob_t[i, e]) for e in (st & sp))
            mass_rec.append(w_hit / (float(np.sum(w_t)) + 1e-12))
        return {
            "topk_overlap_pct": round(100.0 * float(np.mean(ov_k)), 2),
            "top1_match_pct": round(100.0 * float(np.mean(top1_hits)), 2),
            "mass_recall_pct": round(100.0 * float(np.mean(mass_rec)), 2),
            "top12_recall_pct": round(100.0 * float(np.mean(ov_12)), 2),
            "top16_recall_pct": round(100.0 * float(np.mean(ov_16)), 2),
        }

    # 1. Zero-parameter direct lookahead: Router_{L+1}(h_L) across ALL tokens
    n_cal = int(n_tok * 0.6)
    zero_param = eval_pred(h_prev[n_cal:], h_next[n_cal:])

    # 2. Held-out Ridge linear predictor: h_hat_{L+1} = h_L @ M (trained on first 60%, tested on last 40%)
    x_tr, y_tr = h_prev[:n_cal], h_next[:n_cal]
    x_va, y_va = h_prev[n_cal:], h_next[n_cal:]
    lam = float(np.trace(x_tr.T @ x_tr) / d) * 1e-2 + 1e-3
    m_ridge = np.linalg.solve(x_tr.T @ x_tr + lam * np.eye(d, dtype=np.float32), x_tr.T @ y_tr)
    h_pred_ridge = x_va @ m_ridge
    ridge_res = eval_pred(h_pred_ridge, y_va)

    return {
        "pair": f"L{l_prev}->L{l_next}",
        "n_tokens_total": n_tok,
        "n_tokens_val": len(x_va),
        "n_experts": n_exp,
        "top_k": top_k,
        "random_baseline_pct": round(100.0 * top_k / n_exp, 2),
        "mean_hidden_cosine": round(mean_cos, 4),
        "zero_param_lookahead": zero_param,
        "ridge_linear_lookahead": ridge_res,
    }


def main() -> None:
    targets = [
        {
            "name": "Qwen3_30B_Q4KM",
            "model": ROOT / "models" / "phase12_3tier" / "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf",
            "top_k": 8,
            "use_sigmoid": False,
            "pairs": [(0, 1), (20, 21), (40, 41)],
        },
        {
            "name": "GLM47_Flash_IQ2M",
            "model": ROOT / "models" / "glm" / "GLM-4.7-Flash-UD-IQ2_M.gguf",
            "top_k": 4,
            "use_sigmoid": True,
            "pairs": [(20, 21), (40, 41)],
        },
    ]

    out: dict[str, Any] = {"models": {}}
    for t in targets:
        mp = t["model"]
        if not mp.exists():
            continue
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"anm_h4_{t['name']}_"))
        try:
            print(f"[H4] Dumping activations for {t['name']}...", flush=True)
            _dump_acts(mp, tmp_dir)
            reader = gguf.GGUFReader(str(mp))
            by_name = {ten.name: ten for ten in reader.tensors}
            pair_results = []
            for lp, ln in t["pairs"]:
                r = _eval_pair(by_name, tmp_dir, lp, ln, t["top_k"], t["use_sigmoid"])
                if r:
                    pair_results.append(r)
                    zp = r["zero_param_lookahead"]
                    rg = r["ridge_linear_lookahead"]
                    print(
                        f"  [{t['name']} {r['pair']}] cos={r['mean_hidden_cosine']} | "
                        f"ZeroParam TopK={zp['topk_overlap_pct']}% Top1={zp['top1_match_pct']}% Mass={zp['mass_recall_pct']}% Top16={zp['top16_recall_pct']}% | "
                        f"Ridge TopK={rg['topk_overlap_pct']}% (rand={r['random_baseline_pct']}%)",
                        flush=True,
                    )
            out["models"][t["name"]] = {"pairs": pair_results}
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved H4 Lookahead overlap probe to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
