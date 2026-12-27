"""Phase 15 — Single-Copy Nested Bit-Plane GGUF v3 Builder (ANM-v9 Idea 2B).

Creates a 100% valid, backward-compatible GGUF v3 file containing:
1. All verbatim metadata & Base tensors from `UD-IQ2_M` (`10.10 GiB`, untouched!)
2. Appended native GGML residual bit-plane tensors (`blk.{L}.ffn_{gate,up,down}_exps_p1.weight`)
   computed as `P1 = ggml_quantize_chunk(deq(Q4_K_M) - deq(UD-IQ2_M), type=q2_K|iq2_xxs)`
   using `bin/llama-cpp/ggml-base.dll` in parallel across CPU threads.

Standard llama.cpp ignores unknown `_exps_p1` tensors (or loads Base cleanly), while our
patched ANM-v9 `llama.cpp` loads `_exps_p1` (`TENSOR_NOT_REQUIRED`) and applies `Base + P1`
ONLY to the Top-K_p1 highest-weight experts per token (`ANM_P1_TOPK=0..8`).
"""

from __future__ import annotations

import argparse
import ctypes
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.phase15_exp1_all48_native_bitplanes import GgmlBaseLib, index_gguf_tensors


def parse_gguf_layout(gguf_path: Path) -> tuple[bytes, int, list[tuple[str, tuple[int, ...], int, int]], int]:
    """Return `(verbatim_kv_bytes, alignment, tensor_infos, orig_data_offset)` for exact GGUF rewriting."""
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with open(gguf_path, "rb") as f:
        assert f.read(4) == b"GGUF"
        ver = struct.unpack("<I", f.read(4))[0]
        assert ver == 3, f"Expected GGUF v3, got v{ver}"
        nt, nkv = struct.unpack("<QQ", f.read(16))
        kv_start = f.tell()

        def rs() -> str:
            return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", "replace")

        def skip(vt: int) -> None:
            if vt == 8:
                f.seek(struct.unpack("<Q", f.read(8))[0], 1)
            elif vt == 9:
                at, an = struct.unpack("<IQ", f.read(12))
                if at == 8:
                    for _ in range(an):
                        f.seek(struct.unpack("<Q", f.read(8))[0], 1)
                else:
                    f.seek(an * sizes[at], 1)
            else:
                f.seek(sizes[vt], 1)

        alignment = 32
        for _ in range(nkv):
            k = rs()
            vt = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment" and vt == 4:
                alignment = struct.unpack("<I", f.read(4))[0]
            else:
                skip(vt)
        kv_end = f.tell()

        infos: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(nt):
            name = rs()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt, off = struct.unpack("<IQ", f.read(12))
            infos.append((name, dims, tt, off))

        pos = f.tell()
        orig_data_off = ((pos + alignment - 1) // alignment) * alignment
        f.seek(kv_start)
        kv_bytes = f.read(kv_end - kv_start)
        return kv_bytes, alignment, infos, orig_data_off, nkv


def pad_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def quantize_residual_tensor_bytes(
    q4_path: Path,
    iq2_path: Path,
    q4_meta: tuple[int, tuple[int, ...], int],
    iq2_meta: tuple[int, tuple[int, ...], int],
    ggml: GgmlBaseLib,
    p1_tid: int,
    workers: int = 6,
) -> bytes:
    """Compute native GGML residual tensor bytes for all 128 experts of one 3D MoE tensor in parallel."""
    off_q4, dims, tid_q4 = q4_meta
    off_iq2, dims2, tid_iq2 = iq2_meta
    assert dims == dims2 and len(dims) == 3
    in_dim, out_dim, n_exp = int(dims[0]), int(dims[1]), int(dims[2])
    elems_e = in_dim * out_dim

    _, ts_q4, bs_q4, _ = ggml.type_info(tid_q4)
    _, ts_iq2, bs_iq2, _ = ggml.type_info(tid_iq2)
    _, ts_p1, bs_p1, _ = ggml.type_info(p1_tid)
    b_q4 = (elems_e // bs_q4) * ts_q4
    b_iq2 = (elems_e // bs_iq2) * ts_iq2
    b_p1 = (elems_e // bs_p1) * ts_p1

    # Read entire 3D tensor once (sequential disk read, ~110 MB Q4 + ~60 MB IQ2)
    with open(q4_path, "rb") as f1:
        f1.seek(off_q4)
        raw_q4 = f1.read(n_exp * b_q4)
    with open(iq2_path, "rb") as f2:
        f2.seek(off_iq2)
        raw_iq2 = f2.read(n_exp * b_iq2)

    ggml.lib.ggml_quantize_init(p1_tid)
    req_im = bool(ggml.lib.ggml_quantize_requires_imatrix(p1_tid))
    im_arr = np.ones(in_dim, dtype=np.float32) if req_im else None
    im_ptr = im_arr.ctypes.data_as(ctypes.c_void_p) if im_arr is not None else None

    out_buf = bytearray(n_exp * b_p1)
    out_mv = memoryview(out_buf)

    def _do_expert(e: int) -> None:
        wq = ggml.dequantize(raw_q4[e * b_q4 : (e + 1) * b_q4], tid_q4, elems_e)
        wi = ggml.dequantize(raw_iq2[e * b_iq2 : (e + 1) * b_iq2], tid_iq2, elems_e)
        res = np.ascontiguousarray((wq - wi).reshape(out_dim, in_dim), dtype=np.float32)
        dst = ctypes.create_string_buffer(b_p1)
        written = int(
            ggml.lib.ggml_quantize_chunk(
                p1_tid,
                res.ctypes.data_as(ctypes.c_void_p),
                ctypes.cast(dst, ctypes.c_void_p),
                0,
                int(out_dim),
                int(in_dim),
                im_ptr,
            )
        )
        assert written == b_p1, f"Expected {b_p1}, got {written}"
        out_mv[e * b_p1 : (e + 1) * b_p1] = dst.raw[:b_p1]

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_do_expert, range(n_exp)))
    return bytes(out_buf)


def parse_layers_arg(spec: str, n_layers: int = 48) -> list[int]:
    if spec == "all":
        return list(range(n_layers))
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return sorted(set(x for x in out if 0 <= x < n_layers))


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Single-Copy Nested Bit-Plane GGUF (UD-IQ2_M Base + Native P1)")
    ap.add_argument("--p1-type", default="q2_K", choices=("q2_K", "iq2_xxs", "iq2_xs"))
    ap.add_argument("--layers", default="all", help="'all' or comma ranges like '0-7,32-47'")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    q4_path = ROOT / "models" / "phase12_3tier" / "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
    iq2_path = ROOT / "models" / "Qwen3-30B-A3B-Instruct-2507-UD-IQ2_M.gguf"
    layers = parse_layers_arg(args.layers, n_layers=48)
    out_dir = ROOT / "models" / "phase15_nested"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"L{len(layers)}_{args.p1_type}"
    out_path = Path(args.out) if args.out else (out_dir / f"Qwen3-30B-A3B-ANM-Nested-IQ2M-P1-{tag}.gguf")

    ggml = GgmlBaseLib()
    p1_tid = ggml.name_to_id[args.p1_type]
    _, ts_p1, bs_p1, bpw_p1 = ggml.type_info(p1_tid)
    print(f"[Nested Builder] Base={iq2_path.name} + P1={args.p1_type} ({bpw_p1:.3f} bpw) on {len(layers)} layers -> {out_path.name}", flush=True)

    kv_bytes, alignment, orig_infos, orig_data_off, nkv = parse_gguf_layout(iq2_path)
    idx_q4 = index_gguf_tensors(q4_path)
    idx_iq2 = index_gguf_tensors(iq2_path)
    orig_data_len = iq2_path.stat().st_size - orig_data_off

    # Build new tensor info table: original Base tensors + appended P1 residual tensors
    p1_specs: list[tuple[str, str, tuple[int, ...], int, int]] = []  # (new_name, src_name, dims, nbytes, rel_off)
    cur_rel_off = pad_up(orig_data_len, alignment)
    for L in layers:
        for proj in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
            src_name = f"blk.{L}.{proj}.weight"
            new_name = f"blk.{L}.{proj}_p1.weight"
            dims = idx_iq2[src_name][1]
            elems = int(dims[0]) * int(dims[1]) * int(dims[2])
            nbytes = (elems // bs_p1) * ts_p1
            p1_specs.append((new_name, src_name, dims, nbytes, cur_rel_off))
            cur_rel_off = pad_up(cur_rel_off + nbytes, alignment)

    total_tensors = len(orig_infos) + len(p1_specs)
    est_gb = (orig_data_off + cur_rel_off) / (1024 ** 3)
    print(f"  Total tensors={total_tensors} (+{len(p1_specs)} P1) | Estimated output size={est_gb:.2f} GiB", flush=True)

    t0 = time.perf_counter()
    with open(out_path, "wb") as fout:
        # 1. Header + verbatim KV section
        fout.write(b"GGUF")
        fout.write(struct.pack("<IQQ", 3, total_tensors, nkv))
        fout.write(kv_bytes)

        # 2. Original tensor infos (exact same relative offsets inside Base data blob!)
        for name, dims, tt, off in orig_infos:
            fout.write(pack_str(name))
            fout.write(struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, tt, off))

        # 3. New P1 tensor infos
        for new_name, _src, dims, _nb, rel_off in p1_specs:
            fout.write(pack_str(new_name))
            fout.write(struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, p1_tid, rel_off))

        # 4. Pad header to alignment
        cur_pos = fout.tell()
        pad_hdr = pad_up(cur_pos, alignment) - cur_pos
        if pad_hdr:
            fout.write(b"\x00" * pad_hdr)
        new_data_start = fout.tell()

        # 5. Stream-copy Base UD-IQ2_M payload verbatim (~10.1 GiB)
        print("  Copying Base UD-IQ2_M tensor payload verbatim...", flush=True)
        with open(iq2_path, "rb") as fin:
            fin.seek(orig_data_off)
            rem = orig_data_len
            while rem > 0:
                chunk = fin.read(min(64 * 1024 * 1024, rem))
                if not chunk:
                    break
                fout.write(chunk)
                rem -= len(chunk)
        # Pad between Base blob and first P1 tensor
        cur_rel = fout.tell() - new_data_start
        pad_mid = pad_up(cur_rel, alignment) - cur_rel
        if pad_mid:
            fout.write(b"\x00" * pad_mid)

        # 6. Compute & write each native GGML P1 residual tensor sequentially
        for i, (new_name, src_name, _dims, nbytes, rel_off) in enumerate(p1_specs):
            assert fout.tell() - new_data_start == rel_off, f"Offset mismatch on {new_name}"
            ts = time.perf_counter()
            raw_p1 = quantize_residual_tensor_bytes(q4_path, iq2_path, idx_q4[src_name], idx_iq2[src_name], ggml, p1_tid, workers=args.workers)
            assert len(raw_p1) == nbytes
            fout.write(raw_p1)
            cur_rel = fout.tell() - new_data_start
            pad_t = pad_up(cur_rel, alignment) - cur_rel
            if pad_t:
                fout.write(b"\x00" * pad_t)
            if (i + 1) % 6 == 0 or (i + 1) == len(p1_specs):
                dt = time.perf_counter() - t0
                print(f"  [{i+1:3d}/{len(p1_specs)}] wrote {new_name} ({nbytes/1e6:.1f} MB) | elapsed={dt:.1f}s", flush=True)

    print(f"[DONE] Built {out_path} ({out_path.stat().st_size / (1024**3):.2f} GiB) in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
