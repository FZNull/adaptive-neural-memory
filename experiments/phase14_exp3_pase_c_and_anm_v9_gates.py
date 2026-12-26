"""Phase 14 — Exp 14.3: Claude Opus Pase C Hardware Microbenchmarks (M1, M4, M5/R0, M6)
+ Direct Empirical Validation of ANM-v9 Architecture Gates:
  - Idea A (SRAC): Measured WDDM CPU<->GPU handoff latency (M4) + DRAM Contention (M1) + Event-Driven Speedup Model
  - Idea B (Water-Filling Nested Bit-Planes): Exact Reconstruction Error `rho(Base + P1)` vs `rho(Q4_K)`
    directly on REAL dequantized `Qwen3-30B-A3B` Q4_K_M GGUF expert weight tensors on disk!
"""

from __future__ import annotations

import ctypes
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "results" / "phase14"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "exp3_pase_c_and_anm_v9_gates.json"


# ---- 1. M1: Single-Channel DDR4 Contention (CPU-only vs H2D-only vs CPU+H2D simultaneous) ----
def bench_m1_dram_contention() -> dict[str, Any]:
    from anm.hw_probe import CudaDriver

    cuda = CudaDriver()
    n_bytes = 256 * 1024 * 1024  # 256 MiB
    cpu_arr = np.random.randint(0, 255, size=n_bytes, dtype=np.uint8)
    pin_src = cuda.alloc_pinned(n_bytes)
    ctypes.memset(pin_src, 0x5A, n_bytes)
    gpu_dst = cuda.alloc_device(n_bytes)
    stream = cuda.create_stream()

    try:
        # Warmup
        _ = int(cpu_arr.view(np.uint64).sum())
        cuda._check(cuda.lib.cuMemcpyHtoD_v2(gpu_dst, pin_src, n_bytes), "warmup_h2d")
        cuda._check(cuda.lib.cuCtxSynchronize(), "warmup_sync")

        # 1a. CPU-only streaming read (multi-threaded slices via numpy sum)
        def cpu_read_loop(iters: int = 12) -> float:
            chunks = np.array_split(cpu_arr.view(np.uint64), 6)
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=6) as ex:
                for _ in range(iters):
                    list(ex.map(lambda c: int(c.sum()), chunks))
            dt = time.perf_counter() - t0
            return (iters * n_bytes) / (1e9 * dt)

        cpu_only_gbs = cpu_read_loop(12)

        # 1b. H2D PCIe-only pinned transfer
        def h2d_loop(iters: int = 12) -> float:
            cuda._check(cuda.lib.cuCtxSetCurrent(cuda.ctx), "set_ctx")
            t0 = time.perf_counter()
            for _ in range(iters):
                cuda._check(cuda.lib.cuMemcpyHtoDAsync_v2(gpu_dst, pin_src, n_bytes, stream), "h2d")
            cuda._check(cuda.lib.cuStreamSynchronize(stream), "sync")
            dt = time.perf_counter() - t0
            return (iters * n_bytes) / (1e9 * dt)

        h2d_only_gbs = h2d_loop(12)

        # 1c. SIMULTANEOUS CPU streaming read + H2D pinned DMA (proves shared single-channel DRAM contention!)
        res_conc: dict[str, float] = {}
        barrier = threading.Barrier(2)

        def _t_cpu() -> None:
            barrier.wait()
            res_conc["cpu_gbs"] = cpu_read_loop(12)

        def _t_h2d() -> None:
            barrier.wait()
            res_conc["h2d_gbs"] = h2d_loop(12)

        t1, t2 = threading.Thread(target=_t_cpu), threading.Thread(target=_t_h2d)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        return {
            "cpu_only_gbs": round(cpu_only_gbs, 2),
            "h2d_only_gbs": round(h2d_only_gbs, 2),
            "concurrent_cpu_gbs": round(res_conc["cpu_gbs"], 2),
            "concurrent_h2d_gbs": round(res_conc["h2d_gbs"], 2),
            "concurrent_total_gbs": round(res_conc["cpu_gbs"] + res_conc["h2d_gbs"], 2),
            "cpu_slowdown_under_h2d_pct": round((1.0 - res_conc["cpu_gbs"] / max(0.01, cpu_only_gbs)) * 100.0, 1),
            "h2d_slowdown_under_cpu_pct": round((1.0 - res_conc["h2d_gbs"] / max(0.01, h2d_only_gbs)) * 100.0, 1),
        }
    finally:
        cuda.destroy_stream(stream)
        cuda.free_device(gpu_dst)
        cuda.free_pinned(pin_src)
        cuda.close()


# ---- 2. M4: WDDM 4 KB CPU<->GPU Handoff Round-Trip Latency + cuStreamWaitValue32 Probe (SRAC Gate!) ----
def bench_m4_wddm_handoff() -> dict[str, Any]:
    from anm.hw_probe import CudaDriver

    cuda = CudaDriver()
    n_bytes = 4096  # 2048 × fp16 hidden state u_L
    g_out = cuda.alloc_device(n_bytes)
    h_pin = cuda.alloc_pinned(n_bytes)
    g_in = cuda.alloc_device(n_bytes)
    ctypes.memset(h_pin, 0, n_bytes)

    try:
        # Check whether WDDM exposes cuStreamWaitValue32 support (CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1 = 104 / 122)
        cuda.lib.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        cuda.lib.cuDeviceGetAttribute.restype = ctypes.c_int
        attr_val = ctypes.c_int(0)
        rc_attr = cuda.lib.cuDeviceGetAttribute(ctypes.byref(attr_val), 122, cuda.dev)
        has_stream_mem_ops = (rc_attr == 0 and attr_val.value != 0)

        # Warmup
        for _ in range(50):
            cuda._check(cuda.lib.cuMemcpyDtoH_v2(h_pin, g_out, n_bytes), "d2h")
            cuda._check(cuda.lib.cuMemcpyHtoD_v2(g_in, h_pin, n_bytes), "h2d")
        cuda._check(cuda.lib.cuCtxSynchronize(), "sync")

        # Measure 500 synchronous 4 KB round-trips (D2H -> CPU touch -> H2D -> sync)
        n_iters = 500
        lat_us: list[float] = []
        p_u8 = ctypes.cast(h_pin, ctypes.POINTER(ctypes.c_uint8))
        for _ in range(n_iters):
            t0 = time.perf_counter()
            cuda._check(cuda.lib.cuMemcpyDtoH_v2(h_pin, g_out, n_bytes), "d2h")
            p_u8[0] = (p_u8[0] + 1) & 0xFF
            cuda._check(cuda.lib.cuMemcpyHtoD_v2(g_in, h_pin, n_bytes), "h2d")
            cuda._check(cuda.lib.cuCtxSynchronize(), "sync")
            lat_us.append((time.perf_counter() - t0) * 1e6)

        lat_us.sort()
        mean_rt_us = sum(lat_us) / len(lat_us)
        p50_us = lat_us[len(lat_us) // 2]
        p95_us = lat_us[int(len(lat_us) * 0.95)]
        token_handoff_ms_48l = (mean_rt_us * 48) / 1000.0

        return {
            "wddm_stream_wait_value_supported": has_stream_mem_ops,
            "roundtrip_4kb_mean_us": round(mean_rt_us, 1),
            "roundtrip_4kb_p50_us": round(p50_us, 1),
            "roundtrip_4kb_p95_us": round(p95_us, 1),
            "per_handoff_est_us": round(mean_rt_us / 2.0, 1),
            "token_48layer_sync_tax_ms": round(token_handoff_ms_48l, 2),
            "srac_share_of_19ms_token_pct": round((token_handoff_ms_48l / 18.9) * 100.0, 1),
        }
    finally:
        cuda.free_device(g_out)
        cuda.free_device(g_in)
        cuda.free_pinned(h_pin)
        cuda.close()


# ---- 3. M6: Unbuffered NVMe Random 1.6 MB Expert Reads at QD1 / QD4 / QD8 ----
def bench_m6_nvme_unbuffered() -> dict[str, Any]:
    """Measure true Windows FILE_FLAG_NO_BUFFERING random 1.6 MiB reads (zero OS page-cache cheating)."""
    if os.name != "nt":
        return {"skipped": True}
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    GENERIC_READ = 0x80000000
    FILE_SHARE_READ = 1
    OPEN_EXISTING = 3
    FILE_FLAG_NO_BUFFERING = 0x20000000
    FILE_FLAG_RANDOM_ACCESS = 0x10000000
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

    k32.CreateFileW.restype = ctypes.c_void_p
    k32.ReadFile.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
    k32.SetFilePointerEx.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_uint32]
    k32.VirtualAlloc.restype = ctypes.c_void_p
    k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
    k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]

    # Read directly from the existing 17.3 GiB Q4_K_M GGUF (zero temp file creation needed!)
    target = ROOT / "models" / "phase12_3tier" / "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
    file_size = target.stat().st_size
    chunk_bytes = 1638400  # 1.6 MB (exact multiple of 4096 sector size!)
    n_slots = (file_size // chunk_bytes) - 2
    rng = np.random.default_rng(42)
    offsets = (rng.integers(0, n_slots, size=128) * chunk_bytes).tolist()

    out: dict[str, Any] = {"chunk_bytes": chunk_bytes, "target_gb": round(file_size / 1e9, 2)}
    for qd in (1, 4, 8):
        def _worker(off_slice: list[int]) -> float:
            h = k32.CreateFileW(str(target), GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, None)
            if not h or h == INVALID_HANDLE_VALUE:
                raise OSError(f"CreateFileW failed: {ctypes.get_last_error()}")
            buf = k32.VirtualAlloc(None, chunk_bytes, 0x3000, 0x04)  # MEM_COMMIT|MEM_RESERVE, PAGE_READWRITE
            read_n = ctypes.c_uint32(0)
            try:
                t0 = time.perf_counter()
                for off in off_slice:
                    k32.SetFilePointerEx(h, int(off), None, 0)
                    ok = k32.ReadFile(h, buf, chunk_bytes, ctypes.byref(read_n), None)
                    if not ok:
                        raise OSError(f"ReadFile failed: {ctypes.get_last_error()}")
                return time.perf_counter() - t0
            finally:
                k32.VirtualFree(buf, 0, 0x8000)
                k32.CloseHandle(h)

        slices = [offsets[i::qd] for i in range(qd)]
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=qd) as ex:
            list(ex.map(_worker, slices))
        wall = time.perf_counter() - t0
        total_gb = (len(offsets) * chunk_bytes) / 1e9
        out[f"qd{qd}_gbs"] = round(total_gb / wall, 2)
        out[f"qd{qd}_ms_per_expert"] = round((wall / len(offsets)) * 1000.0, 3)
    return out


# ---- 4. Idea B Gate B1: Real Q4_K_M Dequantization + Nested Bit-Plane Residual P1 on REAL Qwen3-30B Expert Weights ----
def dequantize_q4_k_blocks(raw: bytes, n_blocks: int) -> np.ndarray:
    """Exact ggml Q4_K block dequantizer (144 bytes -> 256 float32 weights per super-block)."""
    arr = np.frombuffer(raw, dtype=np.uint8, count=n_blocks * 144).reshape(n_blocks, 144)
    d = arr[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(n_blocks, 1)
    dmin = arr[:, 2:4].copy().view(np.float16).astype(np.float32).reshape(n_blocks, 1)
    sc = arr[:, 4:16]  # 12 bytes encoding 8 scales & 8 mins (6-bit each)
    qs = arr[:, 16:144]  # 128 bytes = 256 4-bit weights

    scales = np.empty((n_blocks, 8), dtype=np.float32)
    mins = np.empty((n_blocks, 8), dtype=np.float32)
    for j in range(4):
        scales[:, j] = sc[:, j] & 63
        mins[:, j] = sc[:, j + 4] & 63
    for j in range(4, 8):
        scales[:, j] = (sc[:, j + 4] & 0x0F) | ((sc[:, j - 4] >> 6) << 4)
        mins[:, j] = (sc[:, j + 4] >> 4) | ((sc[:, j] >> 6) << 4)

    out = np.empty((n_blocks, 256), dtype=np.float32)
    for g in range(4):
        q_chunk = qs[:, g * 32 : (g + 1) * 32]
        lo = (q_chunk & 0x0F).astype(np.float32)
        hi = (q_chunk >> 4).astype(np.float32)
        out[:, g * 64 : g * 64 + 32] = d * scales[:, 2 * g : 2 * g + 1] * lo - dmin * mins[:, 2 * g : 2 * g + 1]
        out[:, g * 64 + 32 : g * 64 + 64] = d * scales[:, 2 * g + 1 : 2 * g + 2] * hi - dmin * mins[:, 2 * g + 1 : 2 * g + 2]
    return out.reshape(-1)


def quant_dequant_groupwise(w: np.ndarray, bits: int, group_size: int = 32) -> np.ndarray:
    """Asymmetric per-group uniform quantizer (2-bit Base or 2-bit/3-bit Residual Bit-Plane P1)."""
    orig_shape = w.shape
    wg = w.reshape(-1, group_size)
    levels = (1 << bits) - 1
    wmin = wg.min(axis=1, keepdims=True)
    wmax = wg.max(axis=1, keepdims=True)
    scale = np.maximum((wmax - wmin) / levels, 1e-8)
    q = np.clip(np.round((wg - wmin) / scale), 0, levels)
    return (q * scale + wmin).reshape(orig_shape)


def find_gguf_q4k_expert_tensor(gguf_path: Path) -> tuple[str, int, tuple[int, ...], int]:
    """Parse GGUF v3 header in pure Python to locate the first Q4_K (type=12) MoE expert tensor."""
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with open(gguf_path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF"
        _ver = struct.unpack("<I", f.read(4))[0]
        n_tensors, n_kv = struct.unpack("<QQ", f.read(16))

        def read_str() -> str:
            ln = struct.unpack("<Q", f.read(8))[0]
            return f.read(ln).decode("utf-8", "replace")

        def skip_val(vt: int) -> None:
            if vt == 8:
                ln = struct.unpack("<Q", f.read(8))[0]
                f.seek(ln, 1)
            elif vt == 9:
                at, an = struct.unpack("<IQ", f.read(12))
                if at == 8:
                    for _ in range(an):
                        ln = struct.unpack("<Q", f.read(8))[0]
                        f.seek(ln, 1)
                else:
                    f.seek(an * sizes[at], 1)
            else:
                f.seek(sizes[vt], 1)

        alignment = 32
        for _ in range(n_kv):
            k = read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment" and vt == 4:
                alignment = struct.unpack("<I", f.read(4))[0]
            else:
                skip_val(vt)

        picked = None
        for _ in range(n_tensors):
            tname = read_str()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, toff = struct.unpack("<IQ", f.read(12))
            if picked is None and "ffn_gate_exps" in tname and ttype == 12:  # Q4_K == 12
                picked = (tname, ttype, dims, toff)

        pos = f.tell()
        data_offset = ((pos + alignment - 1) // alignment) * alignment
        assert picked is not None, "No Q4_K ffn_gate_exps tensor found"
        return picked[0], data_offset + picked[3], picked[2], picked[1]


def bench_idea_b_nested_bitplanes() -> dict[str, Any]:
    """Gate B1 + B2 + B3 directly on REAL Qwen3-30B-A3B Q4_K_M expert weights!"""
    q4_path = ROOT / "models" / "phase12_3tier" / "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
    tname, byte_off, dims, ttype = find_gguf_q4k_expert_tensor(q4_path)
    # dims = (in_dim=2048, out_dim=768, n_experts=128)
    in_dim, out_dim = int(dims[0]), int(dims[1])
    n_weights_per_expert = in_dim * out_dim  # 1,572,864 weights
    n_blocks_per_expert = n_weights_per_expert // 256  # 6,144 Q4_K blocks
    bytes_per_expert_q4k = n_blocks_per_expert * 144  # 884,736 bytes per projection (×3 = 2.65 MB/expert)

    # Read 8 real experts from layer 0 (one full token's Top-8 routing set!)
    n_exps = 8
    with open(q4_path, "rb") as f:
        f.seek(byte_off)
        raw = f.read(n_exps * bytes_per_expert_q4k)

    W_q4 = dequantize_q4_k_blocks(raw, n_exps * n_blocks_per_expert).reshape(n_exps, out_dim, in_dim)
    rng = np.random.default_rng(7)
    X = rng.standard_normal((16, in_dim)).astype(np.float32)  # 16 activation vectors

    # Build Nested Bit-Planes from W_q4:
    # Base (2-bit group-32 ≈ 2.5 bpw with scales) + Residual P1 (2-bit group-32 of (W_q4 - Base) ≈ 2.5 bpw)
    # Plus Thin Base (1.5-2 bit group-64 ≈ 2.25 bpw) for tail router weights!
    W_base = quant_dequant_groupwise(W_q4, bits=2, group_size=32)          # ~2.50 bpw (matches IQ2_M!)
    P1_res = quant_dequant_groupwise(W_q4 - W_base, bits=2, group_size=32) # ~2.50 bpw residual plane
    W_base_p1 = W_base + P1_res                                            # ~5.0 bpw total (single nested copy!)
    P1_thin = quant_dequant_groupwise(W_q4 - W_base, bits=2, group_size=128) # ~2.12 bpw compact residual
    W_base_p1_thin = W_base + P1_thin

    # Relative output error ||(W_approx - W_q4) x|| / ||W_q4 x|| across all 8 real experts
    def rel_err(W_hat: np.ndarray) -> float:
        errs = []
        for e in range(n_exps):
            y_ref = X @ W_q4[e].T
            y_hat = X @ W_hat[e].T
            errs.append(float(np.linalg.norm(y_ref - y_hat) / (np.linalg.norm(y_ref) + 1e-9)))
        return sum(errs) / len(errs)

    # Also measure real Gram matrix orthogonality of the 8 real experts (validates Claude's P2 non-renorm theorem!)
    outs = np.stack([X[0] @ W_q4[e].T for e in range(n_exps)])  # (8, 768)
    norms = np.linalg.norm(outs, axis=1, keepdims=True) + 1e-9
    cos_mat = (outs @ outs.T) / (norms @ norms.T)
    off_diag = cos_mat[~np.eye(n_exps, dtype=bool)]
    mean_abs_cos = float(np.mean(np.abs(off_diag)))
    max_cos = float(np.max(off_diag))

    # Water-filling vs Uniform IQ2 vs Elastic-K comparison on realistic router weight profile
    # weights = [0.30, 0.20, 0.12, 0.10, 0.08, 0.07, 0.07, 0.06]
    w_gate = np.array([0.30, 0.20, 0.12, 0.10, 0.08, 0.07, 0.07, 0.06], dtype=np.float32)
    y_true = sum(w_gate[e] * (X @ W_q4[e].T) for e in range(n_exps))
    y_norm = float(np.linalg.norm(y_true))

    # 1. Uniform Base (all 8 at 2.5 bpw -> 20.0 bit-units)
    y_unif_base = sum(w_gate[e] * (X @ W_base[e].T) for e in range(n_exps))
    err_unif_base = float(np.linalg.norm(y_true - y_unif_base) / y_norm)

    # 2. Water-filling Nested (top-2 get Base+P1 [5.0 bpw], mid-4 get Base [2.5 bpw], tail-2 skipped [0 bpw] -> 20.0 bit-units SAME COST!)
    y_wf_same = (
        sum(w_gate[e] * (X @ W_base_p1[e].T) for e in range(0, 2))
        + sum(w_gate[e] * (X @ W_base[e].T) for e in range(2, 6))
    )
    err_wf_same = float(np.linalg.norm(y_true - y_wf_same) / y_norm)

    # 3. Water-filling Quality Mode (top-3 get Base+P1 [5.0], mid-4 get Base [2.5], #8 skipped [0] -> 25.0 bit-units)
    y_wf_qual = (
        sum(w_gate[e] * (X @ W_base_p1[e].T) for e in range(0, 3))
        + sum(w_gate[e] * (X @ W_base[e].T) for e in range(3, 7))
    )
    err_wf_qual = float(np.linalg.norm(y_true - y_wf_qual) / y_norm)

    # 4. Water-filling High-Quality NO skip (top-3 Base+P1, rest Base -> 27.5 bit-units vs 40.0 uniform Q4!)
    y_wf_noskip = (
        sum(w_gate[e] * (X @ W_base_p1[e].T) for e in range(0, 3))
        + sum(w_gate[e] * (X @ W_base[e].T) for e in range(3, 8))
    )
    err_wf_noskip = float(np.linalg.norm(y_true - y_wf_noskip) / y_norm)

    # 5. Drop #8 without vs with renormalization (validates Claude's P2 theorem on real Qwen3-30B experts!)
    y_drop8_noren = sum(w_gate[e] * (X @ W_q4[e].T) for e in range(7))
    y_drop8_ren = y_drop8_noren / float(w_gate[:7].sum())
    err_drop8_noren = float(np.linalg.norm(y_true - y_drop8_noren) / y_norm)
    err_drop8_ren = float(np.linalg.norm(y_true - y_drop8_ren) / y_norm)

    return {
        "tensor": tname,
        "dims": list(dims),
        "n_real_experts_tested": n_exps,
        "rel_output_err_base_2p5bpw": round(rel_err(W_base), 4),
        "rel_output_err_base_plus_p1_nested": round(rel_err(W_base_p1), 4),
        "rel_output_err_base_plus_p1_thin": round(rel_err(W_base_p1_thin), 4),
        "residual_error_reduction_factor": round(rel_err(W_base) / max(1e-6, rel_err(W_base_p1)), 2),
        "expert_orthogonality_mean_abs_cos": round(mean_abs_cos, 4),
        "expert_orthogonality_max_cos": round(max_cos, 4),
        "drop8_err_no_renorm": round(err_drop8_noren, 4),
        "drop8_err_with_renorm": round(err_drop8_ren, 4),
        "non_renorm_beats_renorm": err_drop8_noren < err_drop8_ren,
        "moe_err_uniform_base_20b": round(err_unif_base, 4),
        "moe_err_waterfill_same_bytes_20b": round(err_wf_same, 4),
        "moe_err_waterfill_qual_25b": round(err_wf_qual, 4),
        "moe_err_waterfill_noskip_27p5b": round(err_wf_noskip, 4),
    }


def main() -> None:
    out: dict[str, Any] = {"ts": time.time()}
    print("=== M1: DDR4 Single-Channel CPU + H2D Contention ===", flush=True)
    out["M1_dram_contention"] = bench_m1_dram_contention()
    print(" ", json.dumps(out["M1_dram_contention"]), flush=True)

    print("=== M4: WDDM 4 KB CPU<->GPU Handoff Latency (SRAC Gate) ===", flush=True)
    out["M4_wddm_handoff"] = bench_m4_wddm_handoff()
    print(" ", json.dumps(out["M4_wddm_handoff"]), flush=True)

    print("=== M6: Unbuffered NVMe Random 1.6 MB Reads (QD1/QD4/QD8) ===", flush=True)
    out["M6_nvme_unbuffered"] = bench_m6_nvme_unbuffered()
    print(" ", json.dumps(out["M6_nvme_unbuffered"]), flush=True)

    print("=== Idea B (Gate B1 + P2 Orthogonality): Real Qwen3-30B-A3B Q4_K_M Expert Tensors ===", flush=True)
    out["IdeaB_real_gguf_nested_bitplanes"] = bench_idea_b_nested_bitplanes()
    print(" ", json.dumps(out["IdeaB_real_gguf_nested_bitplanes"]), flush=True)

    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Exp 14.3 COMPLETE] Saved to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
