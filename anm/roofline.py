"""Analytical & hardware-calibrated roofline calculator for LLM local inference.

Models 7B, 14B, 32B, 70B, 100B dense architectures and sparse MoE comparators
across FP16, INT8, INT4, INT3, and INT2 on the target hardware (Ryzen 5 5500 +
RTX 4060 8GB PCIe 3.0 x8 + 1x16GB single-channel vs 2x32GB dual-channel DDR4-3200
+ GIGABYTE G325E1TB NVMe Gen3).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params_b: float
    active_params_b: float
    layers: int
    n_kv_heads: int
    head_dim: int
    is_moe: bool = False


@dataclass(frozen=True)
class QuantSpec:
    name: str
    bpw: float          # Realistic effective bits-per-weight incl. group scales/headers
    cpu_dequant_eff: float  # Efficiency factor on Ryzen 5 5500 AVX2 (no AVX-512)
    quality_note: str


@dataclass(frozen=True)
class MachineConfig:
    name: str
    vram_usable_gb: float
    ram_usable_gb: float
    vram_bw_gb_s: float        # Effective sustained GDDR6 decode BW
    pcie_h2d_gb_s: float       # Effective pinned PCIe 3.0 x8 H2D BW
    ram_bw_gb_s: float         # Effective DDR4 sustained read BW
    ssd_seq_gb_s: float        # Effective NVMe sequential read BW
    ssd_rand_gb_s: float       # Effective NVMe random/unbundled read BW
    gpu_fp16_tflops: float     # Sustained RTX 4060 FP16 Tensor prefill TFLOPS
    cpu_gflops: float          # Sustained Ryzen 5 5500 AVX2 prefill GFLOPS


MODELS: list[ModelSpec] = [
    ModelSpec("7B-Dense", 7.0, 7.0, layers=32, n_kv_heads=8, head_dim=128),
    ModelSpec("14B-Dense", 14.0, 14.0, layers=40, n_kv_heads=8, head_dim=128),
    ModelSpec("32B-Dense", 32.0, 32.0, layers=64, n_kv_heads=8, head_dim=128),
    ModelSpec("70B-Dense", 70.0, 70.0, layers=80, n_kv_heads=8, head_dim=128),
    ModelSpec("100B-Dense", 100.0, 100.0, layers=96, n_kv_heads=8, head_dim=128),
    ModelSpec("30B-A3B-MoE", 30.0, 3.3, layers=48, n_kv_heads=4, head_dim=128, is_moe=True),
    ModelSpec("100B-A6B-MoE", 100.0, 6.0, layers=64, n_kv_heads=8, head_dim=128, is_moe=True),
]

QUANTS: list[QuantSpec] = [
    QuantSpec("FP16", 16.0, 0.95, "Referencia sin perdida"),
    QuantSpec("INT8 (Q8_0)", 8.5, 0.90, "Casi sin perdida (+0.01 PPL)"),
    QuantSpec("INT4 (Q4_K_M)", 4.85, 0.82, "Punto optimo (+0.15 PPL)"),
    QuantSpec("INT3 (IQ3_XS)", 3.45, 0.72, "Degradacion moderada; requiere imatrix"),
    QuantSpec("INT2 (IQ2_XXS)", 2.35, 0.62, "Colapso en <=14B; usable con cautela en >=70B"),
]

# Calibrated clean-system machine profiles anchored to live hw_probe measurements:
# Measured on this PC: PCIe 3.0 x8 pinned H2D = 6.06 GB/s, NVMe cold seq = 1.88 GB/s,
# NVMe cold rand 64KB = 0.261 GB/s, live 1x16GB OpenBLAS matvec = 14.43 GB/s (clean C/AVX2 ~18.5 GB/s).
TARGET_16GB_SINGLE = MachineConfig(
    name="Target Actual (RTX 4060 8GB + 1x16GB Single-Ch DDR4-3200 + NVMe Gen3)",
    vram_usable_gb=7.0,
    ram_usable_gb=11.5,
    vram_bw_gb_s=212.0,   # ~78% of 272 GB/s GDDR6 (idle SM kernel sustained)
    pcie_h2d_gb_s=6.06,   # Empirically measured PCIe 3.0 x8 pinned H2D
    ram_bw_gb_s=18.5,     # Clean dedicated single-channel DDR4-3200 (measured 14.43 GB/s under live load)
    ssd_seq_gb_s=1.88,    # Empirically measured GIGABYTE G325E1TB cold unbuffered 4MB seq
    ssd_rand_gb_s=0.261,  # Empirically measured GIGABYTE G325E1TB cold unbuffered 64KB rand
    gpu_fp16_tflops=20.0, # ~66% of 30.2 TFLOPS dense FP16
    cpu_gflops=180.0,     # Ryzen 5 5500 6C AVX2 clean sustained (measured 136 GFLOPS under live load)
)

UPGRADED_64GB_DUAL = MachineConfig(
    name="Target Ampliado (RTX 4060 8GB + 2x32GB Dual-Ch DDR4-3200 + NVMe Gen3)",
    vram_usable_gb=7.0,
    ram_usable_gb=56.0,
    vram_bw_gb_s=212.0,
    pcie_h2d_gb_s=6.06,
    ram_bw_gb_s=37.0,     # ~2x single-channel in dual-channel DDR4-3200 (51.2 GB/s peak)
    ssd_seq_gb_s=1.88,
    ssd_rand_gb_s=0.261,
    gpu_fp16_tflops=20.0,
    cpu_gflops=200.0,
)

UPGRADED_128GB_DUAL = MachineConfig(
    name="Target Ampliado (RTX 4060 8GB + 4x32GB Dual-Ch DDR4-3200 + NVMe Gen3)",
    vram_usable_gb=7.0,
    ram_usable_gb=118.0,
    vram_bw_gb_s=212.0,
    pcie_h2d_gb_s=6.06,
    ram_bw_gb_s=36.0,
    ssd_seq_gb_s=1.88,
    ssd_rand_gb_s=0.261,
    gpu_fp16_tflops=20.0,
    cpu_gflops=200.0,
)


@dataclass
class RooflineResult:
    machine: str
    model: str
    quant: str
    weights_gb: float
    active_weights_gb: float
    kv_cache_4k_gb: float
    runtime_overhead_gb: float
    total_mem_needed_gb: float
    vram_weights_gb: float
    ram_weights_gb: float
    ssd_weights_gb: float
    bw_req_for_15tps_gb_s: float
    cold_load_time_s: float
    pcie_full_transfer_s: float
    decode_tps_split_inplace: float
    decode_tps_naive_pcie_stream: float
    prefill_512tok_time_s: float
    regime: str


def kv_cache_gb(model: ModelSpec, seq_len: int = 4096, bytes_per_elem: int = 2) -> float:
    """FP16 KV cache size in GB (1e9 bytes) for GQA Transformer."""
    total_bytes = 2 * model.layers * model.n_kv_heads * model.head_dim * seq_len * bytes_per_elem
    return total_bytes / 1e9


def evaluate_config(
    model: ModelSpec,
    quant: QuantSpec,
    hw: MachineConfig,
    seq_len: int = 4096,
) -> RooflineResult:
    weights_gb = model.params_b * (quant.bpw / 8.0)
    active_gb = model.active_params_b * (quant.bpw / 8.0)
    kv_gb = kv_cache_gb(model, seq_len=seq_len, bytes_per_elem=2)
    runtime_gb = 0.65  # CUDA driver context + activation scratchpad (batch=1)
    total_needed = weights_gb + kv_gb + runtime_gb

    # VRAM always prioritizes runtime + KV cache + attention/shared layers first.
    vram_for_weights = max(0.0, hw.vram_usable_gb - kv_gb - runtime_gb)
    w_vram = min(weights_gb, vram_for_weights)
    rem_after_vram = max(0.0, weights_gb - w_vram)

    w_ram = min(rem_after_vram, hw.ram_usable_gb)
    w_ssd = max(0.0, rem_after_vram - w_ram)

    # Active byte distribution per generated token (batch=1)
    if not model.is_moe:
        act_vram = w_vram
        act_ram = w_ram
        act_ssd = w_ssd
    else:
        # MoE hybrid (KTransformers/llama.cpp --n-cpu-moe): attention + shared experts pinned in VRAM;
        # sparse routed experts sit in RAM/SSD proportional to overflow.
        shared_fraction = min(0.30, w_vram / max(active_gb, 1e-9))
        act_vram = active_gb * shared_fraction
        sparse_active = max(0.0, active_gb - act_vram)
        total_offload = w_ram + w_ssd
        if total_offload <= 1e-9:
            act_vram = active_gb
            act_ram = 0.0
            act_ssd = 0.0
        else:
            ram_share = w_ram / total_offload
            act_ram = sparse_active * ram_share
            act_ssd = sparse_active * (1.0 - ram_share)

    # Decode time per token (seconds) — Strategy B: compute-in-place on CPU for RAM weights
    # Include KV cache read per token (resides in VRAM).
    t_vram = (act_vram + kv_gb) / hw.vram_bw_gb_s
    t_ram_cpu = act_ram / (hw.ram_bw_gb_s * quant.cpu_dequant_eff)
    # Activation transfer overhead between GPU and CPU across layers (~16 KB per boundary)
    t_act_pcie = (model.layers * 32e-6) / hw.pcie_h2d_gb_s if act_ram > 0 else 0.0
    # SSD overflow is streamed sequentially (optimistic bundled layout) or worse if random
    t_ssd = act_ssd / hw.ssd_seq_gb_s
    t_tok_inplace = t_vram + t_ram_cpu + t_act_pcie + t_ssd
    tps_inplace = 1.0 / max(t_tok_inplace, 1e-9)

    # Naive PCIe weight streaming (moving RAM/SSD weights to GPU every token — AirLLM/naive style)
    t_naive = (act_vram + kv_gb) / hw.vram_bw_gb_s + act_ram / hw.pcie_h2d_gb_s + act_ssd / hw.ssd_seq_gb_s
    tps_naive = 1.0 / max(t_naive, 1e-9)

    # Prefill 512 tokens (compute-bound: 2 * P_act * 512 FLOPs)
    frac_gpu = act_vram / max(active_gb, 1e-9)
    frac_cpu = 1.0 - frac_gpu
    flops_512 = 2.0 * (model.active_params_b * 1e9) * 512
    t_prefill_gpu = (flops_512 * frac_gpu) / (hw.gpu_fp16_tflops * 1e12)
    t_prefill_cpu = (flops_512 * frac_cpu) / (hw.cpu_gflops * 1e9)
    t_prefill_ssd = act_ssd / hw.ssd_seq_gb_s
    t_prefill = t_prefill_gpu + t_prefill_cpu + t_prefill_ssd

    # Cold load time (NVMe -> RAM/VRAM to fill resident portions)
    cold_load_s = (w_vram + w_ram) / hw.ssd_seq_gb_s + w_vram / hw.pcie_h2d_gb_s
    # Note: overlapped NVMe->RAM->VRAM pipeline reduces load to max(nvme, pcie) + pipeline fill;
    # here we report conservative sequential worst-case; pipelined is ~max(w/ssd, w_vram/pcie).
    cold_load_pipelined_s = max((w_vram + w_ram) / hw.ssd_seq_gb_s, w_vram / hw.pcie_h2d_gb_s)

    if w_ram == 0.0 and w_ssd == 0.0:
        regime = "100% VRAM (Interactivo rapido)"
    elif w_ssd == 0.0 and tps_inplace >= 8.0:
        regime = "Hibrido VRAM+RAM (Usable interactivo)"
    elif w_ssd == 0.0 and tps_inplace >= 2.0:
        regime = "Hibrido VRAM+RAM (Lento / batch)"
    elif w_ssd == 0.0:
        regime = "RAM-bound severo (<2 tok/s)"
    else:
        regime = "SSD-thrashing (Inviable interactivo)"

    return RooflineResult(
        machine=hw.name,
        model=model.name,
        quant=quant.name,
        weights_gb=round(weights_gb, 2),
        active_weights_gb=round(active_gb, 2),
        kv_cache_4k_gb=round(kv_gb, 2),
        runtime_overhead_gb=runtime_gb,
        total_mem_needed_gb=round(total_needed, 2),
        vram_weights_gb=round(w_vram, 2),
        ram_weights_gb=round(w_ram, 2),
        ssd_weights_gb=round(w_ssd, 2),
        bw_req_for_15tps_gb_s=round((active_gb + kv_gb) * 15.0, 1),
        cold_load_time_s=round(cold_load_pipelined_s, 2),
        pcie_full_transfer_s=round(weights_gb / hw.pcie_h2d_gb_s, 2),
        decode_tps_split_inplace=round(tps_inplace, 2),
        decode_tps_naive_pcie_stream=round(tps_naive, 2),
        prefill_512tok_time_s=round(t_prefill, 2),
        regime=regime,
    )


def generate_full_matrix(hw: MachineConfig) -> list[RooflineResult]:
    return [evaluate_config(m, q, hw) for m in MODELS for q in QUANTS]


if __name__ == "__main__":
    out = {
        "target_16gb_single": [asdict(r) for r in generate_full_matrix(TARGET_16GB_SINGLE)],
        "upgraded_64gb_dual": [asdict(r) for r in generate_full_matrix(UPGRADED_64GB_DUAL)],
        "upgraded_128gb_dual": [asdict(r) for r in generate_full_matrix(UPGRADED_128GB_DUAL)],
    }
    print(json.dumps(out["target_16gb_single"][:10], indent=2))
