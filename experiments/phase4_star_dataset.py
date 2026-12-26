"""Phase 4 STaR Dataset Generator & Strict Oracle Verifier.

Builds a narrow, high-precision specialist domain ("ANM Roofline & Memory-Hierarchy Engineering")
with strict train / unseen-holdout separation plus a general regression holdout to test
catastrophic forgetting. Every single training trace is executed through ExecutionEngine
and verified against an independent mathematical reference before entering SQLite (`star_candidates`).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from anm.engine import ExecutionEngine, PersistentMemory
from experiments.phase2_benchmark import PHASE2_PROBLEMS, answer_matches


@dataclass(frozen=True)
class StarExample:
    eid: str
    split: str  # "train" | "holdout_domain" | "holdout_general"
    prompt: str
    verified_code: str
    expected: str
    tol: float = 0.05


def _make_roofline_example(
    eid: str,
    split: str,
    total_b: float,
    act_b: float,
    bpw: float,
    kv_gb: float,
    vram_frac: float,
    vram_bw: float,
    ram_bw: float,
    deq_eff: float,
    ssd_frac: float = 0.0,
    ssd_bw: float = 1.88,
) -> StarExample:
    ram_frac = round(1.0 - vram_frac - ssd_frac, 4)
    w_act = act_b * bpw / 8.0
    t_vram = (vram_frac * w_act + kv_gb) / vram_bw
    t_ram = (ram_frac * w_act) / (ram_bw * deq_eff) if ram_frac > 0 else 0.0
    t_ssd = (ssd_frac * w_act) / ssd_bw if ssd_frac > 0 else 0.0
    tps = round(1.0 / (t_vram + t_ram + t_ssd), 2)

    ssd_clause = (
        f", {int(round(ram_frac*100))}% in CPU RAM ({ram_bw} GB/s, dequant eff {deq_eff}), "
        f"and {int(round(ssd_frac*100))}% spilled to NVMe SSD ({ssd_bw} GB/s)"
        if ssd_frac > 0
        else f" and {int(round(ram_frac*100))}% in CPU RAM (bandwidth {ram_bw} GB/s, dequantization efficiency {deq_eff})"
    )
    prompt = (
        f"A {total_b}B sparse MoE model has {act_b}B active parameters quantized at {bpw} bits per weight, "
        f"plus a {kv_gb} GB KV cache in VRAM. Exactly {int(round(vram_frac*100))}% of active weights reside in VRAM "
        f"(effective bandwidth {vram_bw} GB/s){ssd_clause}. Ignore PCIe activation latency. "
        "Compute the exact theoretical decode throughput in tokens/sec rounded to 2 decimal places."
    )
    code = (
        f"act_gb = {act_b} * {bpw} / 8.0\n"
        f"t_vram = ({vram_frac} * act_gb + {kv_gb}) / {vram_bw}\n"
        f"t_ram = ({ram_frac} * act_gb) / ({ram_bw} * {deq_eff})\n"
        f"t_ssd = ({ssd_frac} * act_gb) / {ssd_bw}\n"
        "tps = 1.0 / (t_vram + t_ram + t_ssd)\n"
        "print(f'{tps:.2f}')"
    )
    return StarExample(eid=eid, split=split, prompt=prompt, verified_code=code, expected=f"{tps:.2f}", tol=0.05)


def _make_kv_example(eid: str, split: str, layers: int, n_kv: int, head_dim: int, seq_len: int, b_kv: int) -> StarExample:
    gb = (2 * layers * n_kv * head_dim * seq_len * b_kv) / 1e9
    dtype_str = "FP16 (2 bytes)" if b_kv == 2 else "INT8 (1 byte)"
    prompt = (
        f"Compute the exact KV cache size in gigabytes (base-10, 1 GB = 1e9 bytes, rounded to 3 decimal places) "
        f"for a GQA Transformer with {layers} layers, {n_kv} KV heads, head_dim={head_dim}, "
        f"context length {seq_len} tokens, stored in {dtype_str}."
    )
    code = (
        f"kv_bytes = 2 * {layers} * {n_kv} * {head_dim} * {seq_len} * {b_kv}\n"
        "kv_gb = kv_bytes / 1e9\n"
        "print(f'{kv_gb:.3f}')"
    )
    return StarExample(eid=eid, split=split, prompt=prompt, verified_code=code, expected=f"{gb:.3f}", tol=0.005)


def _make_pcie_vs_cpu_example(eid: str, split: str, expert_mb: float, pcie_gb_s: float, ram_gb_s: float, deq_eff: float) -> StarExample:
    w_gb = expert_mb / 1000.0
    t_pcie_ms = (w_gb / pcie_gb_s) * 1000.0
    t_cpu_ms = (w_gb / (ram_gb_s * deq_eff)) * 1000.0
    speedup = round(t_pcie_ms / t_cpu_ms, 2)
    prompt = (
        f"An offloaded MoE expert shard of {expert_mb} MB (base-10) resides in host RAM. "
        f"Streaming it to GPU over PCIe takes bandwidth {pcie_gb_s} GB/s; computing it in-place on CPU uses "
        f"RAM bandwidth {ram_gb_s} GB/s with dequantization efficiency {deq_eff}. "
        "Compute the exact speedup factor (t_pcie / t_cpu) of CPU in-place execution over PCIe streaming, rounded to 2 decimal places."
    )
    code = (
        f"w_gb = {expert_mb} / 1000.0\n"
        f"t_pcie = w_gb / {pcie_gb_s}\n"
        f"t_cpu = w_gb / ({ram_gb_s} * {deq_eff})\n"
        "print(f'{t_pcie / t_cpu:.2f}')"
    )
    return StarExample(eid=eid, split=split, prompt=prompt, verified_code=code, expected=f"{speedup:.2f}", tol=0.05)


def _make_lru_example(eid: str, split: str, cap: int, seq: list[str]) -> StarExample:
    from collections import OrderedDict

    c: OrderedDict[str, int] = OrderedDict()
    misses = 0
    for k in seq:
        if k in c:
            c.move_to_end(k)
        else:
            misses += 1
            if len(c) == cap:
                c.popitem(last=False)
            c[k] = 1
    prompt = (
        f"Simulate an initially empty {cap}-slot LRU cache on the exact access sequence:\n"
        f"{seq}\nCompute the exact total number of cache misses (integer)."
    )
    code = (
        "from collections import OrderedDict\n"
        f"seq = {seq!r}\n"
        f"cap = {cap}\n"
        "c = OrderedDict()\n"
        "misses = 0\n"
        "for k in seq:\n"
        "    if k in c:\n"
        "        c.move_to_end(k)\n"
        "    else:\n"
        "        misses += 1\n"
        "        if len(c) == cap:\n"
        "            c.popitem(last=False)\n"
        "        c[k] = 1\n"
        "print(misses)"
    )
    return StarExample(eid=eid, split=split, prompt=prompt, verified_code=code, expected=str(misses), tol=1e-4)


def build_phase4_splits() -> dict[str, list[StarExample]]:
    """Construct 48 train examples + 12 unseen domain holdout + 6 general regression holdout."""
    train: list[StarExample] = []
    # 24 Roofline decode problems (varying dense/MoE, bpw, KV, single/dual channel, SSD spill)
    rf_train_specs = [
        (30, 3.0, 4.85, 0.40, 0.30, 212, 37, 0.82, 0.0),
        (30, 3.3, 3.45, 0.40, 0.40, 212, 18.5, 0.72, 0.0),
        (60, 4.5, 4.85, 0.80, 0.25, 220, 38, 0.82, 0.0),
        (80, 5.0, 4.50, 0.90, 0.20, 210, 40, 0.80, 0.0),
        (100, 6.0, 4.85, 1.07, 0.30, 212, 37, 0.82, 0.0),
        (14, 14.0, 4.85, 0.67, 0.67, 212, 18.5, 0.82, 0.0),
        (14, 14.0, 4.85, 0.67, 0.67, 212, 37, 0.82, 0.0),
        (7, 7.0, 8.50, 0.54, 0.78, 212, 18.5, 0.90, 0.0),
        (24, 2.5, 4.00, 0.35, 0.50, 240, 32, 0.85, 0.0),
        (47, 13.0, 4.50, 0.60, 0.20, 212, 37, 0.82, 0.0),
        (70, 70.0, 4.85, 1.34, 0.12, 212, 37, 0.82, 0.0),
        (30, 3.3, 4.85, 0.40, 0.30, 212, 18.5, 0.82, 0.04),
        (100, 6.0, 3.45, 1.07, 0.30, 212, 37, 0.72, 0.0),
        (16, 2.8, 4.85, 0.32, 0.45, 200, 24, 0.80, 0.0),
        (40, 4.0, 5.00, 0.50, 0.35, 250, 42, 0.85, 0.0),
        (72, 8.0, 4.00, 1.20, 0.25, 215, 36, 0.80, 0.0),
        (12, 12.0, 4.00, 0.48, 0.80, 212, 20, 0.82, 0.0),
        (50, 5.5, 3.50, 0.75, 0.30, 212, 35, 0.75, 0.0),
        (90, 6.5, 4.85, 1.00, 0.25, 212, 38, 0.82, 0.0),
        (35, 3.2, 6.00, 0.55, 0.40, 225, 39, 0.88, 0.0),
        (20, 2.0, 4.85, 0.25, 0.60, 212, 18.5, 0.82, 0.0),
        (64, 4.8, 4.20, 0.85, 0.30, 212, 34, 0.80, 0.05),
        (110, 7.0, 3.80, 1.15, 0.20, 212, 37, 0.76, 0.0),
        (28, 3.6, 4.50, 0.42, 0.35, 210, 28, 0.80, 0.0),
    ]
    for i, sp in enumerate(rf_train_specs):
        train.append(_make_roofline_example(f"TR_RF_{i:02d}", "train", *sp))

    # 8 KV cache calculations
    kv_train_specs = [
        (28, 4, 128, 4096, 2), (32, 8, 128, 4096, 2), (40, 8, 128, 8192, 2),
        (48, 4, 128, 16384, 1), (64, 8, 128, 4096, 2), (80, 8, 128, 2048, 2),
        (36, 4, 128, 8192, 1), (60, 8, 128, 12288, 2),
    ]
    for i, sp in enumerate(kv_train_specs):
        train.append(_make_kv_example(f"TR_KV_{i:02d}", "train", *sp))

    # 8 PCIe vs CPU in-place speedup calculations
    pc_train_specs = [
        (64, 6.06, 18.5, 0.82), (128, 6.06, 37.0, 0.82), (200, 5.7, 36.0, 0.80),
        (48, 6.1, 20.0, 0.75), (96, 12.0, 38.0, 0.85), (150, 6.0, 42.0, 0.80),
        (80, 5.8, 22.0, 0.82), (256, 6.2, 39.0, 0.78),
    ]
    for i, sp in enumerate(pc_train_specs):
        train.append(_make_pcie_vs_cpu_example(f"TR_PC_{i:02d}", "train", *sp))

    # 8 LRU simulation examples
    lru_train_specs = [
        (3, ["A", "B", "C", "A", "D", "E", "A", "B", "C", "D"]),
        (2, ["X", "Y", "X", "Z", "Y", "W", "X", "Z", "Y"]),
        (4, ["1", "2", "3", "4", "2", "5", "1", "6", "3", "4", "5", "2"]),
        (3, ["P", "Q", "R", "S", "P", "Q", "T", "R", "S", "P", "T"]),
        (3, ["K", "L", "K", "M", "N", "L", "K", "O", "M", "N", "L", "P"]),
        (4, ["A", "B", "C", "D", "E", "A", "B", "F", "C", "D", "E", "F"]),
        (2, ["A", "B", "C", "B", "A", "D", "C", "B", "D", "A"]),
        (3, ["M", "N", "O", "N", "P", "Q", "O", "M", "P", "N", "Q", "O"]),
    ]
    for i, sp in enumerate(lru_train_specs):
        train.append(_make_lru_example(f"TR_LRU_{i:02d}", "train", *sp))

    # 12 UNSEEN DOMAIN HOLDOUT problems (including exact S1_roofline_math & S2_lru_misses!)
    holdout_domain: list[StarExample] = [
        # Exact S1_roofline_math from Phase 2/3!
        _make_roofline_example("HO_S1_exact", "holdout_domain", 32, 3.5, 4.5, 0.45, 0.30, 210, 36, 0.80, 0.0),
        _make_roofline_example("HO_RF_01", "holdout_domain", 45, 4.2, 4.85, 0.62, 0.35, 212, 37, 0.82, 0.0),
        _make_roofline_example("HO_RF_02", "holdout_domain", 120, 7.5, 4.0, 1.40, 0.20, 215, 38, 0.80, 0.0),
        _make_roofline_example("HO_RF_03", "holdout_domain", 24, 3.1, 3.45, 0.38, 0.45, 212, 18.5, 0.72, 0.0),
        _make_roofline_example("HO_RF_04", "holdout_domain", 70, 7.0, 4.85, 1.10, 0.25, 212, 36, 0.82, 0.05),
        _make_roofline_example("HO_RF_05", "holdout_domain", 18, 18.0, 4.25, 0.72, 0.55, 220, 35, 0.80, 0.0),
        _make_kv_example("HO_KV_01", "holdout_domain", 48, 4, 128, 8192, 2),
        _make_kv_example("HO_KV_02", "holdout_domain", 64, 8, 128, 32768, 1),
        _make_pcie_vs_cpu_example("HO_PC_01", "holdout_domain", 180, 6.06, 37.0, 0.82),
        _make_pcie_vs_cpu_example("HO_PC_02", "holdout_domain", 90, 5.7, 18.5, 0.75),
        _make_lru_example("HO_S2_exact", "holdout_domain", 3, ["A", "B", "C", "A", "D", "B", "E", "C", "A", "D", "B", "F", "A", "C"]),
        _make_lru_example("HO_LRU_02", "holdout_domain", 4, ["A", "B", "C", "D", "A", "E", "B", "F", "C", "G", "A", "D", "E", "F"]),
    ]

    # 6 General Regression Holdout problems (unchanged from Phase 2, zero overlap with training domain!)
    gen_ids = {"M1_prime_mod4", "M2_modexp", "C1_balanced_parity", "C2_coin_change_dp", "D1_csv_latency", "D2_json_revenue"}
    holdout_general = [
        StarExample(eid=p.pid, split="holdout_general", prompt=p.prompt, verified_code="", expected=p.expected, tol=p.tol)
        for p in PHASE2_PROBLEMS
        if p.pid in gen_ids
    ]

    return {"train": train, "holdout_domain": holdout_domain, "holdout_general": holdout_general}


def harvest_verified_star_dataset(out_dir: Path) -> dict:
    """Verify every training trace through ExecutionEngine before admitting to SQLite & JSONL."""
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = build_phase4_splits()
    ex = ExecutionEngine(timeout_s=5.0)
    db_path = out_dir / "phase4_star.sqlite"
    if db_path.exists():
        db_path.unlink()
    mem = PersistentMemory(db_path)

    verified_train: list[dict] = []
    try:
        for item in splits["train"]:
            res = ex.run_python(item.verified_code)
            ok = res.ok and answer_matches(res.stdout, item.expected, item.tol)
            if not ok:
                raise RuntimeError(f"Training trace {item.eid} failed oracle: got {res.stdout!r}, expected {item.expected!r}")
            mem.save_skill("systems", item.eid, item.verified_code, verified=True)
            mem.record_star_candidate("systems", item.prompt, item.verified_code, oracle_passed=True)
            verified_train.append(asdict(item))

        # Verify holdout domain ground-truth scripts independently (never exposed to training!)
        for item in splits["holdout_domain"]:
            res = ex.run_python(item.verified_code)
            if not (res.ok and answer_matches(res.stdout, item.expected, item.tol)):
                raise RuntimeError(f"Holdout ground truth {item.eid} failed check!")

        jsonl_path = out_dir / "star_train.jsonl"
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for row in verified_train:
                f.write(json.dumps(row) + "\n")

        meta = {
            "train_verified_count": len(verified_train),
            "holdout_domain_count": len(splits["holdout_domain"]),
            "holdout_general_count": len(splits["holdout_general"]),
            "star_db_counts": mem.star_ready_counts(),
            "jsonl_path": str(jsonl_path),
        }
        (out_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta
    finally:
        mem.close()


if __name__ == "__main__":
    info = harvest_verified_star_dataset(Path(__file__).resolve().parent.parent / "results" / "phase4")
    print(json.dumps(info, indent=2))
