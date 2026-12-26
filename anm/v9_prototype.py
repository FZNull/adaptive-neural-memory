"""ANM-v9 Architectural Prototype: SRAC + Router Water-Filling over Single-Copy Nested Bit-Planes.

Jointly co-designed and audited by Antigravity + Claude Opus (xhigh) for consumer
8 GB VRAM + 16 GB Single-Channel DDR4 + PCIe 3.0 x8 systems (RTX 4060 / Ryzen 5 5500).
Prior art acknowledged: Any-Precision LLM (2024) & Matryoshka Quantization (2025) for nested
single-copy bit-planes, HOBBIT (2024) for mixed-precision MoE experts, AdapMoE (2024) for
adaptive Top-K; ANM-v9 combines router-weight reverse water-filling + memory-tier cost + skip
(b=0) + non-renormalized orthogonal pruning + deferred cold-expert residual injection (SRAC).

1. Single-Copy Nested Bit-Plane Experts (`NestedBitPlaneExpert`):
   - Exact storage accounting: 2-bit packed weights + 2×fp16 (4 B) metadata per group:
     * `group_size=32`  -> 12 B / 32 weights = **3.00 bpw** per plane (Base+P1 = 6.00 bpw)
     * `group_size=64`  -> 20 B / 64 weights = **2.50 bpw** per plane (Base+P1 = 5.00 bpw)
     * `group_size=128` -> 36 B / 128 weights = **2.25 bpw** per plane (Base+P1 = 4.50 bpw)
   - Linear forward `(B + P1) @ x = B @ x + P1 @ x` (zero custom CUDA kernels needed).
2. Router Water-Filling Allocator (`allocate_waterfill_levels`):
   - Solves `argmin_{level in {skip, base, base+p1}} kappa * w^2 * D(level) + lam * lat_ms(level, tier)`
     using identical physical tier latency formulas as `simulate_anm_v9_decode`.
   - Applies non-renormalized tail pruning (verified optimal on real Qwen3-30B weights, |cos|=0.0289).
3. Hardware-Calibrated SRAC Discrete-Event Model (`simulate_anm_v9_decode`):
   - Models Staggered Residual Asynchronous Cold-Expert Execution (`h_{L+1} = h_L + a_L + hot_L + cold_{L-1}`).
   - Explicitly accounts for M1 single-channel DDR4 contention (`19.97` CPU-only vs `16.52` GB/s under
     concurrent H2D DMA, `23.17` GB/s combined cap), M4 (`26.8 us` sync round-trip, `cuStreamWaitValue32`),
     and M6 (`2.29` GB/s unbuffered QD4 NVMe).
   - NOTE: End-to-end SRAC KLD impact and async `cuStreamWaitValue32` wait latency (modeled as an
     assumed 5 us vs measured 26.8 us sync round-trip) remain unmeasured until C++ prototype execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

PrecisionLevel = Literal["skip", "base", "base_p1"]
MemoryTier = Literal["VRAM", "RAM", "NVME"]


@dataclass(frozen=True)
class CalibratedHardware:
    """Empirical silicon constants measured directly on Ryzen 5 5500 + RTX 4060 8GB (Exp 14.3)."""

    vram_gbs: float = 240.0                # Effective RTX 4060 GDDR6 streaming BW
    dram_cpu_only_gbs: float = 19.97       # Measured M1 CPU-only DDR4-3200 single-channel
    dram_concurrent_cpu_gbs: float = 16.52 # Measured M1 CPU BW under concurrent pinned H2D DMA
    dram_shared_cap_gbs: float = 23.17     # Measured M1 CPU+H2D combined DDR4 saturation ceiling
    pcie_h2d_gbs: float = 6.66             # Measured M1 pinned PCIe 3.0 x8 H2D
    nvme_qd4_gbs: float = 2.29             # Measured M6 FILE_FLAG_NO_BUFFERING random 1.6 MB QD4
    wddm_roundtrip_us: float = 26.8        # Measured M4 synchronous 4 KB D2H+H2D round-trip
    srac_wait_assumed_us: float = 5.0      # Unmeasured assumption for cuStreamWaitValue32 hardware wait
    stream_wait_value32: bool = True       # Verified M4 native WDDM hardware sync support


def plane_bpw(group_size: int = 32) -> float:
    """Exact effective bits-per-weight of a 2-bit packed plane with 2×fp16 (32 bits) metadata per group."""
    return 2.0 + (32.0 / float(group_size))


@dataclass
class QuantPlane:
    """Packed per-group 2-bit asymmetric quantized matrix (4 weights/byte + fp16 min/scale per group)."""

    q_packed: np.ndarray   # uint8, shape (n_groups, group_size // 4)
    wmin: np.ndarray       # float16, shape (n_groups, 1)
    scale: np.ndarray      # float16, shape (n_groups, 1)
    orig_shape: tuple[int, ...]
    group_size: int = 32

    @property
    def nbytes(self) -> int:
        return int(self.q_packed.nbytes + self.wmin.nbytes + self.scale.nbytes)

    @property
    def effective_bpw(self) -> float:
        return plane_bpw(self.group_size)

    def dequantize(self) -> np.ndarray:
        p = self.q_packed
        q0 = p & 0x03
        q1 = (p >> 2) & 0x03
        q2 = (p >> 4) & 0x03
        q3 = (p >> 6) & 0x03
        q = np.stack([q0, q1, q2, q3], axis=-1).reshape(-1, self.group_size).astype(np.float32)
        w = q * self.scale.astype(np.float32) + self.wmin.astype(np.float32)
        return w.reshape(self.orig_shape)


def quantize_2bit_plane(w: np.ndarray, group_size: int = 32) -> QuantPlane:
    """Quantize a float32 weight matrix into a packed 2-bit plane (3.00 bpw @ g=32, 2.50 bpw @ g=64)."""
    assert w.size % group_size == 0 and group_size % 4 == 0
    wg = w.astype(np.float32).reshape(-1, group_size)
    wmin = wg.min(axis=1, keepdims=True)
    wmax = wg.max(axis=1, keepdims=True)
    scale = np.maximum((wmax - wmin) / 3.0, 1e-8)
    q = np.clip(np.round((wg - wmin) / scale), 0, 3).astype(np.uint8)
    q4 = q.reshape(-1, group_size // 4, 4)
    packed = q4[:, :, 0] | (q4[:, :, 1] << 2) | (q4[:, :, 2] << 4) | (q4[:, :, 3] << 6)
    return QuantPlane(
        q_packed=packed,
        wmin=wmin.astype(np.float16),
        scale=scale.astype(np.float16),
        orig_shape=w.shape,
        group_size=group_size,
    )


class NestedBitPlaneExpert:
    """Single-copy Base + Additive Residual Plane P1 expert with linear `(B + P1)@x = B@x + P1@x`."""

    def __init__(self, base: QuantPlane, residual_p1: QuantPlane) -> None:
        self.base = base
        self.residual_p1 = residual_p1

    @classmethod
    def from_weights(cls, w_ref: np.ndarray, group_size: int = 32, p1_group_size: int | None = None) -> "NestedBitPlaneExpert":
        base = quantize_2bit_plane(w_ref, group_size=group_size)
        residual = w_ref.astype(np.float32) - base.dequantize()
        p1 = quantize_2bit_plane(residual, group_size=p1_group_size or group_size)
        return cls(base=base, residual_p1=p1)

    def matvec(self, x: np.ndarray, level: PrecisionLevel = "base_p1") -> np.ndarray:
        if level == "skip":
            return np.zeros(self.base.orig_shape[0], dtype=np.float32)
        y = self.base.dequantize() @ x.astype(np.float32)
        if level == "base_p1":
            y = y + (self.residual_p1.dequantize() @ x.astype(np.float32))
        return y


def tier_read_ms(mb: float, tier: MemoryTier, hw: CalibratedHardware, concurrent_dma: bool = False) -> float:
    """Unified physical streaming latency (ms) used identically by allocator & discrete-event simulator."""
    if mb <= 0.0:
        return 0.0
    if tier == "VRAM":
        return mb / hw.vram_gbs
    dram_bw = hw.dram_concurrent_cpu_gbs if concurrent_dma else hw.dram_cpu_only_gbs
    if tier == "RAM":
        return mb / dram_bw
    # NVMe -> RAM -> CPU counts 2× on shared single-channel DRAM (DMA write + CPU read), bounded by max(NVMe, 2×DRAM)
    return max(mb / hw.nvme_qd4_gbs, (2.0 * mb) / hw.dram_shared_cap_gbs)


def allocate_waterfill_levels(
    router_weights: list[float],
    tiers: list[MemoryTier],
    lam: float = 0.08,
    kappa_layer: float = 1.0,
    base_mb: float = 1.77,
    p1_mb: float = 1.77,
    hw: CalibratedHardware = CalibratedHardware(),
    allow_skip: bool = True,
) -> list[PrecisionLevel]:
    """Closed-form Lagrangian water-filling allocator unifying Elastic-K (skip) and Nested Bit-Planes.

    Calibrated from Exp 14.3 on real Qwen3-30B-A3B Q4_K_M weights (4.72M params/expert, g=32 -> 1.77 MB/plane at 3.0 bpw):
    - skip:    D = 1.000 (entire expert omitted; NEVER renormalize orthogonal outputs!)
    - base:    D = 0.157 (rel_err^2 ≈ 0.396^2)
    - base_p1: D = 0.0123 (rel_err^2 ≈ 0.111^2 -> 12.8× MSE reduction for full g=32 P1)
    """
    distortion = {"skip": 1.000, "base": 0.157, "base_p1": 0.0123}
    size_mb = {"skip": 0.0, "base": base_mb, "base_p1": base_mb + p1_mb}
    levels: tuple[PrecisionLevel, ...] = ("skip", "base", "base_p1") if allow_skip else ("base", "base_p1")

    chosen: list[PrecisionLevel] = []
    for w, tier in zip(router_weights, tiers, strict=True):
        best_lv: PrecisionLevel = "base"
        best_cost = float("inf")
        for lv in levels:
            if lv == "skip" and tier == "VRAM":
                continue
            err_term = kappa_layer * (w * w) * distortion[lv]
            lat_term = lam * tier_read_ms(size_mb[lv], tier, hw, concurrent_dma=False)
            total = err_term + lat_term
            if total < best_cost:
                best_cost = total
                best_lv = lv
        chosen.append(best_lv)
    return chosen


def simulate_anm_v9_decode(
    n_layers: int,
    top_k: int,
    expert_base_mb: float,
    expert_p1_mb: float,
    vram_hit_rate: float,
    ram_hit_rate: float,
    attn_kv_ms_per_tok: float,
    mode: Literal["serial", "srac", "srac_waterfill"],
    waterfill_cold_byte_factor: float = 0.78,
    concurrent_h2d_prefetch: bool = False,
    hw: CalibratedHardware = CalibratedHardware(),
) -> dict[str, float]:
    """Hardware-calibrated per-token latency & throughput model for Serial vs SRAC vs SRAC+Water-Filling.

    Uses M1 concurrent CPU DRAM BW (`16.52 GB/s`) whenever overlapping H2D transfers share the
    23.17 GB/s single-channel DDR4 bus, and `dram_shared_cap_gbs` for NVMe 2× DRAM accounting.
    """
    n_hot = top_k * vram_hit_rate
    n_cold_total = top_k * (1.0 - vram_hit_rate)
    cold_ram_frac = min(1.0, ram_hit_rate / max(1e-6, 1.0 - vram_hit_rate))
    n_cold_ram = n_cold_total * cold_ram_frac
    n_cold_nvme = max(0.0, n_cold_total - n_cold_ram)

    # Effective bytes per layer
    hot_mb = n_hot * (expert_base_mb + (expert_p1_mb if mode == "srac_waterfill" else 0.0))
    cold_scale = waterfill_cold_byte_factor if mode == "srac_waterfill" else 1.0
    cold_ram_mb = n_cold_ram * expert_base_mb * cold_scale
    cold_nvme_mb = n_cold_nvme * expert_base_mb * cold_scale

    # Under SRAC with concurrent H2D promotion or NVMe DMA, CPU DRAM drops to measured 16.52 GB/s (M1)
    dram_contended = (mode != "serial") and (concurrent_h2d_prefetch or cold_nvme_mb > 0.0)
    t_gpu_l = (attn_kv_ms_per_tok / n_layers) + 0.035 + tier_read_ms(hot_mb, "VRAM", hw)
    t_cold_ram_l = tier_read_ms(cold_ram_mb, "RAM", hw, concurrent_dma=dram_contended)
    t_cold_nvme_l = tier_read_ms(cold_nvme_mb, "NVME", hw, concurrent_dma=dram_contended)
    # Combined DRAM bus ceiling (23.17 GB/s) caps simultaneous RAM read + 2× NVMe DMA
    t_dram_cap_l = (cold_ram_mb + 2.0 * cold_nvme_mb) / hw.dram_shared_cap_gbs
    t_cold_l = max(t_cold_ram_l + t_cold_nvme_l, t_dram_cap_l)
    t_sync_l = hw.wddm_roundtrip_us / 1000.0 if n_cold_total > 0.05 else 0.0

    if mode == "serial":
        t_layer_ms = t_gpu_l + t_cold_l + t_sync_l
        t_tok_ms = n_layers * t_layer_ms
    else:
        # SRAC: GPU layer L+1 overlaps CPU cold_L; 1 final drain at layer N-1 + assumed hardware wait
        t_layer_ms = max(t_gpu_l, t_cold_l) + (hw.srac_wait_assumed_us / 1000.0)
        t_tok_ms = n_layers * t_layer_ms + t_cold_l

    return {
        "tok_s": round(1000.0 / max(0.1, t_tok_ms), 2),
        "token_ms": round(t_tok_ms, 2),
        "gpu_ms_per_tok": round(n_layers * t_gpu_l, 2),
        "cold_ms_per_tok": round(n_layers * t_cold_l, 2),
        "sync_tax_ms": round(0.0 if mode != "serial" else n_layers * t_sync_l, 2),
        "cold_mb_per_tok": round(n_layers * (cold_ram_mb + cold_nvme_mb), 1),
    }
