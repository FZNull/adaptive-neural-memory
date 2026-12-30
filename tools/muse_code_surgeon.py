"""ANM Muse-Glimmer Surgical Coding Slimmer (Wanda + Per-Layer n_ff + Mixed IQ1_S/IQ2_XXS + Ridge).

Carves Muse-Glimmer-1.5-30B-Uncensored-AD-IQ2_V2.gguf into a lean, coding-specialized GGUF
using native ggml-base.dll IQ2_XXS/IQ1_S/IQ1_M kernels across 6 CPU threads.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "_llama_src" / "gguf-py"))
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType, GGUFValueType  # noqa: E402

DLL_DIR = ROOT / "_llama_src" / "build" / "bin"
os.add_dll_directory(str(DLL_DIR))
_GGML = ctypes.CDLL(str(DLL_DIR / "ggml-base.dll"))

_TO_FLOAT = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64)
_FROM_FLOAT = ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_int64)


class _GgmlTraits(ctypes.Structure):
    _fields_ = [
        ("type_name", ctypes.c_char_p),
        ("blck_size", ctypes.c_int64),
        ("blck_size_interleave", ctypes.c_int64),
        ("type_size", ctypes.c_size_t),
        ("is_quantized", ctypes.c_bool),
        ("to_float", _TO_FLOAT),
        ("from_float_ref", _FROM_FLOAT),
    ]


_GGML.ggml_get_type_traits.argtypes = [ctypes.c_int]
_GGML.ggml_get_type_traits.restype = ctypes.POINTER(_GgmlTraits)
_GGML.ggml_quantize_init.argtypes = [ctypes.c_int]
_GGML.ggml_quantize_init.restype = None
_GGML.ggml_quantize_chunk.argtypes = [
    ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
]
_GGML.ggml_quantize_chunk.restype = ctypes.c_size_t

QTYPE_MAP = {
    "iq2_xxs": (16, GGMLQuantizationType.IQ2_XXS),
    "iq2_xs":  (17, GGMLQuantizationType.IQ2_XS),
    "iq1_s":   (19, GGMLQuantizationType.IQ1_S),
    "iq1_m":   (29, GGMLQuantizationType.IQ1_M),
}


def dequantize_2d(raw_u8: np.ndarray, qtype_id: int, n_rows: int, n_cols: int, pool: ThreadPoolExecutor) -> np.ndarray:
    tr = _GGML.ggml_get_type_traits(qtype_id).contents
    row_bytes = (n_cols // tr.blck_size) * tr.type_size
    src = np.ascontiguousarray(raw_u8).reshape(n_rows, row_bytes)
    out = np.empty((n_rows, n_cols), dtype=np.float32)

    def _chunk(r0: int, r1: int) -> None:
        s_ptr = src[r0:r1].ctypes.data
        d_ptr = out[r0:r1].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        tr.to_float(s_ptr, d_ptr, (r1 - r0) * n_cols)

    step = max(64, (n_rows + 5) // 6)
    futs = [pool.submit(_chunk, r0, min(n_rows, r0 + step)) for r0 in range(0, n_rows, step)]
    for f in futs:
        f.result()
    return out


def quantize_2d(mat_f32: np.ndarray, qtype_id: int, imatrix: np.ndarray | None, pool: ThreadPoolExecutor) -> np.ndarray:
    _GGML.ggml_quantize_init(qtype_id)
    tr = _GGML.ggml_get_type_traits(qtype_id).contents
    n_rows, n_cols = mat_f32.shape
    assert n_cols % tr.blck_size == 0, f"n_cols={n_cols} not multiple of {tr.blck_size}"
    row_bytes = (n_cols // tr.blck_size) * tr.type_size
    mat = np.ascontiguousarray(mat_f32, dtype=np.float32)
    dst = np.empty((n_rows, row_bytes), dtype=np.uint8)
    im = np.ascontiguousarray(imatrix, dtype=np.float32) if imatrix is not None else np.ones(n_cols, dtype=np.float32)
    im = np.maximum(im, 1e-6).astype(np.float32, copy=False)

    def _chunk(r0: int, r1: int) -> None:
        _GGML.ggml_quantize_chunk(
            qtype_id,
            mat[r0:r1].ctypes.data,
            dst[r0:r1].ctypes.data,
            0, r1 - r0, n_cols,
            im.ctypes.data,
        )

    step = max(64, (n_rows + 5) // 6)
    futs = [pool.submit(_chunk, r0, min(n_rows, r0 + step)) for r0 in range(0, n_rows, step)]
    for f in futs:
        f.result()
    return dst


def copy_metadata(reader: GGUFReader, writer: GGUFWriter, overrides: dict[str, tuple[GGUFValueType, object]]) -> None:
    for k, field in reader.fields.items():
        if k.startswith("GGUF.") or k == "general.architecture":
            continue
        if k in overrides:
            vtype, val = overrides[k]
            if vtype == GGUFValueType.ARRAY:
                writer.add_array(k, val)
            elif vtype == GGUFValueType.UINT32:
                writer.add_uint32(k, int(val))
            elif vtype == GGUFValueType.STRING:
                writer.add_string(k, str(val))
            continue

        t0 = field.types[0]
        val = field.contents()
        if t0 == GGUFValueType.STRING:
            writer.add_string(k, str(val))
        elif t0 == GGUFValueType.UINT32:
            writer.add_uint32(k, int(val))
        elif t0 == GGUFValueType.INT32:
            writer.add_int32(k, int(val))
        elif t0 == GGUFValueType.FLOAT32:
            writer.add_float32(k, float(val))
        elif t0 == GGUFValueType.BOOL:
            writer.add_bool(k, bool(val))
        elif t0 == GGUFValueType.ARRAY:
            writer.add_array(k, val)
        else:
            raise ValueError(f"Unhandled GGUF field type {t0} for key {k}")


def parse_int_set(s: str) -> set[int]:
    if not s.strip():
        return set()
    return {int(x) for x in s.split(",") if x.strip()}


def build_n_ff_schedule(
    n_layer: int, n_ff_orig: int, probe_layers: list[dict],
    spec: str, drop_ffn: set[int], ffn_sq: np.ndarray | None = None,
) -> list[int]:
    if spec.startswith("edge:"):
        assert ffn_sq is not None
        target = float(spec.split(":")[1])
        out = []
        for l in range(n_layer):
            if l in drop_ffn:
                out.append(0)
            elif 10 <= l <= 44:
                out.append(n_ff_orig)
            else:
                row = np.sort(ffn_sq[l])[::-1]
                cs = np.cumsum(row) / (row.sum() + 1e-12)
                idx = int(np.searchsorted(cs, target)) + 1
                k = max(2048, min(n_ff_orig, ((idx + 255) // 256) * 256))
                out.append(k)
        return out
    if spec.startswith("energy:"):
        assert ffn_sq is not None
        target = float(spec.split(":")[1])
        out = []
        for l in range(n_layer):
            if l in drop_ffn:
                out.append(0)
                continue
            row = np.sort(ffn_sq[l])[::-1]
            cs = np.cumsum(row) / (row.sum() + 1e-12)
            idx = int(np.searchsorted(cs, target)) + 1
            k = max(2048, min(n_ff_orig, ((idx + 255) // 256) * 256))
            out.append(k)
        return out
    if spec.startswith("adaptive:"):
        target_avg = int(spec.split(":")[1])
        # Weight each active layer by ffn_bi^0.75 (more neurons where FFN matters most!)
        weights = []
        for l in range(n_layer):
            if l in drop_ffn:
                weights.append(0.0)
            else:
                fb = float(probe_layers[l]["ffn_bi"])
                # Protect input/output edge layers slightly more
                edge = 1.20 if (l <= 2 or l >= n_layer - 3) else 1.0
                weights.append((fb ** 0.75) * edge)
        active = sum(1 for w in weights if w > 0)
        budget = target_avg * active
        wsum = sum(weights) + 1e-12
        out = []
        for l in range(n_layer):
            if weights[l] == 0.0:
                out.append(0)
            else:
                raw = budget * (weights[l] / wsum)
                k = int(round(raw / 256.0)) * 256
                k = max(2048, min(n_ff_orig, k))
                out.append(k)
        return out
    k_uni = int(spec)
    assert k_uni % 256 == 0, "--ffn-keep must be a multiple of 256"
    return [0 if l in drop_ffn else k_uni for l in range(n_layer)]


def _self_test() -> int:
    pool = ThreadPoolExecutor(max_workers=2)
    try:
        rng = np.random.default_rng(42)
        x = (rng.standard_normal((8, 256)).astype(np.float32)) * 0.05
        for qname, min_cos in [("iq2_xxs", 0.92), ("iq1_s", 0.87), ("iq1_m", 0.88)]:
            tid, _ = QTYPE_MAP[qname]
            q = quantize_2d(x, tid, np.ones(256, dtype=np.float32), pool)
            rec = dequantize_2d(q, tid, 8, 256, pool)
            cos = float(np.dot(x.ravel(), rec.ravel()) / (np.linalg.norm(x) * np.linalg.norm(rec) + 1e-9))
            assert cos >= min_cos, f"{qname} cos={cos:.4f} < {min_cos}"
        # Verify Closed-Form Ridge strictly reduces out-of-sample L2 error on correlated neurons
        X = rng.standard_normal((128, 32)).astype(np.float32)
        X[:, 16:] = X[:, :16] @ rng.standard_normal((16, 16)).astype(np.float32) * 0.5 + rng.standard_normal((128, 16)).astype(np.float32) * 0.1
        W = rng.standard_normal((12, 32)).astype(np.float32)
        X_tr, X_va = X[:100], X[100:]
        R = X_tr[:, 16:] @ W[:, 16:].T
        G = X_tr[:, :16] @ X_tr[:, :16].T
        G[np.diag_indices_from(G)] += 0.05 * float(np.mean(np.diag(G)))
        W_rdg = W[:, :16] + np.linalg.solve(G, R).T @ X_tr[:, :16]
        Y_va = X_va @ W.T
        e_raw = float(np.linalg.norm(X_va[:, :16] @ W[:, :16].T - Y_va))
        e_rdg = float(np.linalg.norm(X_va[:, :16] @ W_rdg.T - Y_va))
        assert e_rdg < e_raw * 0.5, f"Ridge did not reduce error: {e_raw:.3f} -> {e_rdg:.3f}"
        print(f"SELF-TEST PASS (ridge val err {e_raw:.2f} -> {e_rdg:.2f})")
        return 0
    finally:
        pool.shutdown()


def main() -> int:
    if "--self-test" in sys.argv:
        return _self_test()
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--probe-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ffn-keep", default="8192", help="Multiple of 256, or adaptive:<avg>")
    ap.add_argument("--drop-ffn-layers", default="", help="Comma-separated layers to drop FFN (n_ff=0)")
    ap.add_argument("--drop-layers", default="", help="Comma-separated whole layers to physically remove")
    ap.add_argument("--ffn-quant", default="keep", choices=["keep", "iq2_xxs", "iq1_s", "iq1_m"])
    ap.add_argument("--mid-ffn-quant", default="", help="Optional <iq1_s|iq1_m>:<start>-<end> to quantize ONLY middle layers FFN")
    ap.add_argument("--attn-quant", default="keep", choices=["keep", "swa_iq1_s", "all_iq1_s", "all_iq1_m"])
    ap.add_argument("--wanda", action="store_true", help="Rank neurons by sqrt(act_sq) * ||W_down[:, j]||_2")
    ap.add_argument("--ridge-dir", default="", help="Directory with swi_L%02d.f16 for Closed-Form Ridge FFN reconstruction")
    ap.add_argument("--ridge-lambda", type=float, default=0.10, help="Relative Ridge regularization strength")
    ap.add_argument("--down-scale", type=float, default=1.0, help="Optional energy compensation scale on pruned ffn_down (0=auto sqrt(E_tot/E_kept))")
    ap.add_argument("--name", default="Muse-Glimmer-1.5-CodeSlim")
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()

    t0 = time.perf_counter()
    probe_dir = Path(args.probe_dir)
    probe = json.loads((probe_dir / "muse_probe_summary.json").read_text(encoding="utf-8"))
    n_layer_orig = int(probe["n_layer"])
    n_ff_orig = int(probe["n_ff"])
    ffn_sq = np.fromfile(probe_dir / "muse_probe_ffn_sq.f64", dtype=np.float64).reshape(n_layer_orig, n_ff_orig)

    drop_layers = parse_int_set(args.drop_layers)
    drop_ffn = parse_int_set(args.drop_ffn_layers)
    kept_layers = [l for l in range(n_layer_orig) if l not in drop_layers]
    old_to_new = {old_l: new_l for new_l, old_l in enumerate(kept_layers)}

    n_ff_full = build_n_ff_schedule(n_layer_orig, n_ff_orig, probe["layers"], args.ffn_keep, drop_ffn, ffn_sq)
    n_ff_new = [n_ff_full[l] for l in kept_layers]

    print(f"Source: {args.src}")
    print(f"Kept layers: {len(kept_layers)}/{n_layer_orig} (dropped {sorted(drop_layers)})")
    print(f"n_ff schedule: min={min(n_ff_new)} max={max(n_ff_new)} avg={np.mean(n_ff_new):.0f} zeros={sum(1 for x in n_ff_new if x==0)}")
    print(f"Quant: ffn={args.ffn_quant} attn={args.attn_quant} wanda={args.wanda} down_scale={args.down_scale}")

    reader = GGUFReader(args.src)
    swa_orig = list(reader.fields["muse-glimmer.attention.sliding_window_pattern"].contents())
    swa_new = [bool(swa_orig[l]) for l in kept_layers]

    # Map tensors by name for fast lookup
    tmap = {t.name: t for t in reader.tensors}

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = GGUFWriter(str(out_path), arch="muse-glimmer", use_temp_file=True)

    overrides: dict[str, tuple[GGUFValueType, object]] = {
        "general.name": (GGUFValueType.STRING, args.name),
        "muse-glimmer.block_count": (GGUFValueType.UINT32, len(kept_layers)),
        "muse-glimmer.attention.sliding_window_pattern": (GGUFValueType.ARRAY, swa_new),
        "muse-glimmer.feed_forward_length": (
            GGUFValueType.ARRAY if len(set(n_ff_new)) > 1 else GGUFValueType.UINT32,
            n_ff_new if len(set(n_ff_new)) > 1 else n_ff_new[0],
        ),
    }
    copy_metadata(reader, writer, overrides)

    # Pre-compute per-layer kept neuron indices (sorted ascending for cache locality)
    pool = ThreadPoolExecutor(max_workers=args.threads)
    keep_idx_by_old: dict[int, np.ndarray] = {}
    down_cache: dict[int, np.ndarray] = {}

    # Emit non-block tensors verbatim
    for t in reader.tensors:
        if t.name.startswith("blk."):
            continue
        raw = np.asarray(t.data, dtype=np.uint8)
        if t.tensor_type in (GGMLQuantizationType.F32, GGMLQuantizationType.F16):
            writer.add_tensor(t.name, t.data)
        else:
            tr = _GGML.ggml_get_type_traits(int(t.tensor_type)).contents
            n_cols = int(t.shape[0])
            n_rows = int(t.shape[1]) if len(t.shape) > 1 else 1
            row_bytes = (n_cols // tr.blck_size) * tr.type_size
            writer.add_tensor(t.name, raw.reshape(n_rows, row_bytes), raw_dtype=t.tensor_type)

    # Process each kept layer
    ffn_pat = re.compile(r"^blk\.(\d+)\.(.*)$")
    by_layer: dict[int, list] = {l: [] for l in kept_layers}
    for t in reader.tensors:
        m = ffn_pat.match(t.name)
        if m:
            ol = int(m.group(1))
            if ol in old_to_new:
                by_layer[ol].append((m.group(2), t))

    total_out_bytes = 0
    for old_l in kept_layers:
        new_l = old_to_new[old_l]
        k_ff = n_ff_full[old_l]
        is_swa = bool(swa_orig[old_l])
        lt_map = dict(by_layer[old_l])

        # Compute kept FFN indices (Wanda or activation-L2) if k_ff > 0 and k_ff < n_ff_orig
        keep_idx = None
        w_down_f32 = None
        if 0 < k_ff < n_ff_orig:
            t_down = lt_map["ffn_down.weight"]
            w_down_f32 = dequantize_2d(
                np.asarray(t_down.data, dtype=np.uint8),
                int(t_down.tensor_type),
                int(t_down.shape[1]), int(t_down.shape[0]), pool,
            )  # [6656, 19968]
            act_rms = np.sqrt(np.maximum(ffn_sq[old_l], 0.0))
            if args.wanda:
                col_norm = np.linalg.norm(w_down_f32, axis=0)
                score = act_rms * col_norm
            else:
                score = act_rms
            top_idx = np.argpartition(score, -k_ff)[-k_ff:]
            keep_idx = np.sort(top_idx)
            keep_idx_by_old[old_l] = keep_idx

        for suffix, t in by_layer[old_l]:
            new_name = f"blk.{new_l}.{suffix}"
            is_ffn_tensor = suffix.startswith("ffn_")
            if is_ffn_tensor and k_ff == 0:
                continue

            # F32 norms copied verbatim
            if t.tensor_type in (GGMLQuantizationType.F32, GGMLQuantizationType.F16):
                writer.add_tensor(new_name, t.data)
                total_out_bytes += t.n_bytes
                continue

            raw_u8 = np.asarray(t.data, dtype=np.uint8)
            orig_tid = int(t.tensor_type)
            tr_orig = _GGML.ggml_get_type_traits(orig_tid).contents
            n_cols = int(t.shape[0])
            n_rows = int(t.shape[1])
            row_bytes_orig = (n_cols // tr_orig.blck_size) * tr_orig.type_size

            # Decide target quant type
            tgt_q = t.tensor_type
            tgt_tid = orig_tid
            if suffix in ("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"):
                if args.mid_ffn_quant:
                    mq, mrange = args.mid_ffn_quant.split(":")
                    m0, m1 = [int(x) for x in mrange.split("-")]
                    if m0 <= old_l <= m1:
                        tgt_tid, tgt_q = QTYPE_MAP[mq]
                elif args.ffn_quant != "keep":
                    tgt_tid, tgt_q = QTYPE_MAP[args.ffn_quant]
            elif suffix in ("attn_q.weight", "attn_gate.weight", "attn_output.weight"):
                if args.attn_quant == "all_iq1_s" or (args.attn_quant == "swa_iq1_s" and is_swa):
                    tgt_tid, tgt_q = QTYPE_MAP["iq1_s"]
                elif args.attn_quant == "all_iq1_m":
                    tgt_tid, tgt_q = QTYPE_MAP["iq1_m"]

            if suffix in ("ffn_gate.weight", "ffn_up.weight"):
                rows_u8 = raw_u8.reshape(n_rows, row_bytes_orig)
                if keep_idx is not None:
                    rows_u8 = np.ascontiguousarray(rows_u8[keep_idx])
                if tgt_tid == orig_tid:
                    out_u8 = rows_u8
                else:
                    mat = dequantize_2d(rows_u8, orig_tid, rows_u8.shape[0], n_cols, pool)
                    out_u8 = quantize_2d(mat, tgt_tid, None, pool)
                writer.add_tensor(new_name, out_u8, raw_dtype=tgt_q)
                total_out_bytes += out_u8.nbytes

            elif suffix == "ffn_down.weight":
                if keep_idx is not None:
                    assert w_down_f32 is not None
                    mat = np.ascontiguousarray(w_down_f32[:, keep_idx])
                    im = np.maximum(ffn_sq[old_l][keep_idx], 1e-6).astype(np.float32)
                    if args.ridge_dir:
                        swi_p = Path(args.ridge_dir) / f"swi_L{old_l:02d}.f16"
                        if swi_p.exists():
                            X = np.fromfile(swi_p, dtype=np.float16).reshape(-1, n_ff_orig).astype(np.float32)
                            # Hold out last 15% of tokens to monitor true out-of-sample Ridge gain
                            n_tot = X.shape[0]
                            n_tr = max(64, int(n_tot * 0.85))
                            X_tr, X_va = X[:n_tr], X[n_tr:]
                            drop_mask = np.ones(n_ff_orig, dtype=bool)
                            drop_mask[keep_idx] = False
                            X_S = X_tr[:, keep_idx]
                            X_D = X_tr[:, drop_mask]
                            W_D = w_down_f32[:, drop_mask]
                            R_tr = X_D @ W_D.T  # [n_tr, 6656]
                            G = X_S @ X_S.T     # [n_tr, n_tr]
                            lam = float(args.ridge_lambda) * float(np.mean(np.diag(G)) + 1e-6)
                            G[np.diag_indices_from(G)] += lam
                            A = np.linalg.solve(G, R_tr)
                            delta_W = A.T @ X_S  # [6656, k_ff]
                            mat_new = mat + delta_W
                            if X_va.shape[0] >= 16:
                                Y_va = X_va @ w_down_f32.T
                                yn = float(np.linalg.norm(Y_va)) + 1e-9
                                e_raw = float(np.linalg.norm(X_va[:, keep_idx] @ mat.T - Y_va)) / yn
                                e_rdg = float(np.linalg.norm(X_va[:, keep_idx] @ mat_new.T - Y_va)) / yn
                                if old_l % 8 == 0 or old_l == n_layer_orig - 1:
                                    print(f"    [Ridge L{old_l:02d}] val_rel_err: {e_raw*100:5.2f}% -> {e_rdg*100:5.2f}% (kept={k_ff})", flush=True)
                                if e_rdg < e_raw:
                                    mat = mat_new
                            else:
                                mat = mat_new
                            im = np.maximum(np.sum(X[:, keep_idx] ** 2, axis=0), 1e-6).astype(np.float32)
                    elif args.down_scale == 0.0:
                        e_tot = float(ffn_sq[old_l].sum()) + 1e-12
                        e_kept = float(ffn_sq[old_l][keep_idx].sum()) + 1e-12
                        sc = min(1.35, float(np.sqrt(e_tot / e_kept)))
                        mat = mat * sc
                    elif args.down_scale != 1.0:
                        mat = mat * args.down_scale
                    out_u8 = quantize_2d(mat, tgt_tid, im, pool)
                elif tgt_tid != orig_tid:
                    mat = dequantize_2d(raw_u8, orig_tid, n_rows, n_cols, pool)
                    im = np.maximum(ffn_sq[old_l], 1e-6).astype(np.float32)
                    out_u8 = quantize_2d(mat, tgt_tid, im, pool)
                else:
                    out_u8 = raw_u8.reshape(n_rows, row_bytes_orig)
                writer.add_tensor(new_name, out_u8, raw_dtype=tgt_q)
                total_out_bytes += out_u8.nbytes

            else:
                if tgt_tid == orig_tid:
                    out_u8 = raw_u8.reshape(n_rows, row_bytes_orig)
                else:
                    mat = dequantize_2d(raw_u8, orig_tid, n_rows, n_cols, pool)
                    out_u8 = quantize_2d(mat, tgt_tid, None, pool)
                writer.add_tensor(new_name, out_u8, raw_dtype=tgt_q)
                total_out_bytes += out_u8.nbytes

        if (new_l + 1) % 8 == 0 or new_l == len(kept_layers) - 1:
            print(f"  processed layer {new_l+1:2d}/{len(kept_layers)} (old L{old_l:02d}, n_ff={k_ff:5d})  elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    pool.shutdown()
    print("Writing final GGUF...", flush=True)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    sz_mib = out_path.stat().st_size / 1048576.0
    print(f"DONE in {time.perf_counter()-t0:.1f}s -> {out_path} ({sz_mib:.1f} MiB / {sz_mib/1024:.2f} GiB)")
    if drop_layers:
        dflash_orig = [2, 14, 26, 38, 50]
        mapped = [old_to_new.get(x, min(range(len(kept_layers)), key=lambda i: abs(kept_layers[i]-x))) for x in dflash_orig]
        print(f"Remapped DFlash2 target_layers: {dflash_orig} -> {mapped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
