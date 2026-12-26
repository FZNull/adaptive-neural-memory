"""Phase 7 Exp 7.3 — Composite Multi-Domain `systems_v2` STaR QLoRA Trainer & Regression Gate.

Closes the ONLY remaining Phase 6 failure (0/2 on composite CSV+Roofline and JSON+LRU tasks)
using our Phase 6 VRAM-safe masked-lm_head QLoRA trainer (~5.8 GB VRAM, 0% WDDM spill, ~3.4 s/step).

Strict anti-leakage guarantee:
- Zero overlap with COMP_1_csv_roofline, COMP_2_json_lru_cost, or any of the 12 unseen Phase 4 holdouts.
- Promotion gate requires:
    1) Pass BOTH unseen composite tasks (`COMP_1` and `COMP_2` -> 2/2).
    2) Maintain or beat Phase 4/6 peak (`>= 9/12 = 75.0%`) on the 12 unseen single-domain `systems` holdouts.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

from anm.engine import ExecutionEngine
from experiments.phase2_benchmark import answer_matches
from experiments.phase4_star_dataset import StarExample, build_phase4_splits


def _make_csv_roofline_composite(
    eid: str,
    rows: list[tuple[str, float, float, float]],
    vram_frac: float,
    vram_bw: float,
    ram_bw: float,
    deq_eff: float,
    pick: str = "fastest",
) -> StarExample:
    ram_frac = round(1.0 - vram_frac, 4)
    csv_lines = ["model,active_b,bpw,kv_gb"] + [f"{m},{a},{b},{k}" for m, a, b, k in rows]
    csv_text = "\n".join(csv_lines)
    vals = []
    for _m, a, b, k in rows:
        w = a * b / 8.0
        t = (vram_frac * w + k) / vram_bw + (ram_frac * w) / (ram_bw * deq_eff)
        vals.append(1.0 / t)
    target = max(vals) if pick == "fastest" else min(vals)
    verb = "FASTEST" if pick == "fastest" else "SLOWEST"
    fn_name = "max" if pick == "fastest" else "min"

    prompt = (
        f"Parse this CSV of {len(rows)} quantized MoE candidates and compute the exact decode tok/s of the {verb} candidate "
        f"(rounded to 2 decimals) assuming {int(round(vram_frac*100))}% of active weights + kv_gb reside in VRAM ({vram_bw} GB/s) "
        f"and {int(round(ram_frac*100))}% in CPU RAM ({ram_bw} GB/s, dequant eff {deq_eff}):\n"
        f"{csv_text}"
    )
    code = (
        "import csv, io\n"
        f"text = {csv_text!r}\n"
        "tps_list = []\n"
        "for r in csv.DictReader(io.StringIO(text)):\n"
        "    w = float(r['active_b']) * float(r['bpw']) / 8.0\n"
        f"    t = ({vram_frac} * w + float(r['kv_gb'])) / {vram_bw} + ({ram_frac} * w) / ({ram_bw} * {deq_eff})\n"
        "    tps_list.append(1.0 / t)\n"
        f"print(f'{{{fn_name}(tps_list):.2f}}')"
    )
    return StarExample(eid=eid, split="train", prompt=prompt, verified_code=code, expected=f"{target:.2f}", tol=0.05)


def _make_json_lru_composite(eid: str, capacity: int, shard_mb: int, accesses: list[str]) -> StarExample:
    from collections import OrderedDict

    c: OrderedDict[str, int] = OrderedDict()
    misses = 0
    for k in accesses:
        if k in c:
            c.move_to_end(k)
        else:
            misses += 1
            if len(c) == capacity:
                c.popitem(last=False)
            c[k] = 1
    total_mb = misses * shard_mb
    jstr = json.dumps({"capacity": capacity, "shard_mb": shard_mb, "accesses": accesses})
    prompt = (
        "Given this JSON workload of shard accesses and slot capacity, simulate an initially empty LRU cache and "
        "compute the total SSD read cost in MB (integer) assuming every cache miss reads shard_mb from NVMe:\n"
        f"{jstr}"
    )
    code = (
        "import json\n"
        "from collections import OrderedDict\n"
        f"cfg = json.loads({jstr!r})\n"
        "cache = OrderedDict()\n"
        "misses = 0\n"
        "for k in cfg['accesses']:\n"
        "    if k in cache:\n"
        "        cache.move_to_end(k)\n"
        "    else:\n"
        "        misses += 1\n"
        "        if len(cache) == cfg['capacity']:\n"
        "            cache.popitem(last=False)\n"
        "        cache[k] = 1\n"
        "print(misses * cfg['shard_mb'])"
    )
    return StarExample(eid=eid, split="train", prompt=prompt, verified_code=code, expected=str(total_mb), tol=1e-2)


def build_composite_systems_train() -> list[StarExample]:
    """Build 20 diverse composite CSV+Roofline and JSON+LRU examples (zero overlap with COMP_1 / COMP_2)."""
    csv_specs = [
        ("SC_RF0", [("x1", 2.5, 4.0, 0.35), ("x2", 5.0, 4.5, 0.80), ("x3", 3.8, 3.2, 0.50)], 0.35, 220, 34, 0.80, "fastest"),
        ("SC_RF1", [("a", 4.0, 4.8, 0.60), ("b", 2.2, 3.5, 0.30), ("c", 7.0, 4.2, 1.10)], 0.40, 200, 32, 0.78, "fastest"),
        ("SC_RF2", [("m1", 3.0, 4.2, 0.45), ("m2", 6.5, 4.8, 1.20), ("m3", 4.2, 3.6, 0.55)], 0.25, 215, 40, 0.84, "slowest"),
        ("SC_RF3", [("n1", 1.8, 4.5, 0.25), ("n2", 3.2, 4.5, 0.50), ("n3", 5.5, 3.0, 0.70)], 0.50, 240, 25, 0.75, "fastest"),
        ("SC_RF4", [("p1", 8.0, 4.0, 1.40), ("p2", 3.6, 4.85, 0.42), ("p3", 2.8, 3.8, 0.38)], 0.30, 210, 38, 0.85, "fastest"),
        ("SC_RF5", [("q1", 4.4, 3.5, 0.55), ("q2", 2.9, 4.6, 0.48), ("q3", 5.2, 4.2, 0.90)], 0.45, 225, 36, 0.80, "slowest"),
        ("SC_RF6", [("r1", 3.1, 4.0, 0.32), ("r2", 4.8, 4.4, 0.75), ("r3", 2.4, 3.6, 0.28)], 0.20, 230, 42, 0.86, "fastest"),
        ("SC_RF7", [("s1", 6.2, 3.5, 0.85), ("s2", 3.4, 4.2, 0.44), ("s3", 2.6, 4.8, 0.36)], 0.35, 205, 30, 0.80, "fastest"),
        ("SC_RF8", [("t1", 5.0, 4.0, 0.70), ("t2", 2.7, 3.4, 0.33), ("t3", 3.9, 4.6, 0.62)], 0.40, 218, 35, 0.83, "fastest"),
        ("SC_RF9", [("u1", 7.5, 4.5, 1.15), ("u2", 3.0, 3.9, 0.41), ("u3", 4.1, 4.1, 0.58)], 0.25, 212, 39, 0.81, "fastest"),
    ]
    lru_specs = [
        ("SC_LRU0", 2, 32, ["X", "Y", "X", "Z", "Y", "W", "Z", "X"]),
        ("SC_LRU1", 3, 48, ["P", "Q", "R", "Q", "S", "P", "T", "R", "S"]),
        ("SC_LRU2", 4, 128, ["S1", "S2", "S3", "S4", "S2", "S5", "S1", "S6", "S3", "S5"]),
        ("SC_LRU3", 2, 16, ["K1", "K2", "K3", "K2", "K1", "K4", "K3", "K4", "K2"]),
        ("SC_LRU4", 3, 96, ["M", "N", "O", "M", "P", "O", "Q", "N", "P", "M", "R"]),
        ("SC_LRU5", 4, 64, ["A", "B", "C", "D", "A", "E", "B", "C", "F", "D", "A"]),
        ("SC_LRU6", 3, 120, ["L0", "L1", "L2", "L0", "L3", "L1", "L4", "L2", "L0"]),
        ("SC_LRU7", 2, 80, ["T1", "T2", "T1", "T3", "T4", "T3", "T2", "T1"]),
        ("SC_LRU8", 3, 40, ["W1", "W2", "W3", "W4", "W2", "W1", "W5", "W3", "W4", "W5"]),
        ("SC_LRU9", 4, 32, ["E0", "E1", "E2", "E3", "E1", "E4", "E0", "E5", "E2", "E4", "E6"]),
    ]
    out: list[StarExample] = [_make_csv_roofline_composite(*sp) for sp in csv_specs]
    out += [_make_json_lru_composite(*sp) for sp in lru_specs]
    return out


def harvest_systems_v2_dataset(out_jsonl: Path) -> dict:
    p4_train = build_phase4_splits()["train"]
    comp_train = build_composite_systems_train()
    all_train = list(p4_train) + comp_train

    ex = ExecutionEngine(timeout_s=5.0)
    for it in all_train:
        res = ex.run_python(it.verified_code)
        if not (res.ok and answer_matches(res.stdout, it.expected, it.tol)):
            raise RuntimeError(f"Oracle mismatch on {it.eid}: got {res.stdout!r}, expected {it.expected!r}")

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for it in all_train:
            f.write(json.dumps(asdict(it)) + "\n")
    return {"base_train": len(p4_train), "composite_train": len(comp_train), "total": len(all_train), "jsonl": str(out_jsonl)}


def eval_systems_v2_gate(root: Path) -> dict:
    """Strict Phase 7 Regression Gate for `anm_roofline_v2_r16.gguf`:
    1) Unseen composite tasks (`COMP_1_csv_roofline`, `COMP_2_json_lru_cost`) via direct `systems_v2` pass@1.
    2) All 12 unseen Phase 4 `systems` holdouts (pass@1) to verify zero regression (>= 9/12).
    """
    from anm.cema_runtime import LORA_TRAINED_SYS_PROMPTS
    from anm.llm_backend import LlamaServerBackend
    from experiments.phase5_eval_multilora import COMPOSITE_TASKS, _eval_holdout_item

    server_bin = root / "bin" / "llama-cpp" / "llama-server.exe"
    model_7b = root / "models" / "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    draft_7b = root / "models" / "drafts" / "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf"
    v2_lora = root / "models" / "loras" / "anm_roofline_v2_r16.gguf"
    ex = ExecutionEngine(timeout_s=6.0)
    sys_p = LORA_TRAINED_SYS_PROMPTS["systems"]
    holdouts = build_phase4_splits()["holdout_domain"]

    with LlamaServerBackend(
        server_bin,
        model_7b,
        n_gpu_layers=99,
        ctx_size=4096,
        threads=4,
        cache_type_k="q8_0",
        cache_type_v="q8_0",
        ubatch_size=256,
        lora_paths=[v2_lora],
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

    comp_ok = sum(r["correct"] for r in comp_rows)
    ho_ok = sum(r["correct"] for r in ho_rows)
    promoted = (comp_ok == len(comp_rows)) and (ho_ok >= 9)
    res = {
        "adapter": str(v2_lora),
        "vram_used_mib": vram_mib,
        "composite_correct": f"{comp_ok}/{len(comp_rows)}",
        "composite_pct": round(100.0 * comp_ok / len(comp_rows), 1),
        "systems_holdout_12_correct": f"{ho_ok}/{len(ho_rows)}",
        "systems_holdout_12_pct": round(100.0 * ho_ok / len(ho_rows), 1),
        "decision": "PROMOTE_V2" if promoted else "REJECT_V2",
        "composite_details": comp_rows,
        "holdout_details": ho_rows,
    }
    (root / "results" / "phase7" / "systems_v2_gate_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    res_dir = root / "results" / "phase7"
    jsonl_path = res_dir / "star_systems_v2_train.jsonl"
    meta = harvest_systems_v2_dataset(jsonl_path)
    print("DATASET_V2:", json.dumps(meta, indent=2), flush=True)

    if "--train" in sys.argv:
        from experiments.phase5_multilora import train_vram_safe_qlora

        rep = train_vram_safe_qlora(
            domain="systems",
            dataset_jsonl=jsonl_path,
            peft_out_dir=res_dir / "peft_systems_v2_r16",
            gguf_out_path=root / "models" / "loras" / "anm_roofline_v2_r16.gguf",
            epochs=3,
            grad_accum=4,
            lr=2.0e-4,
            rank=16,
            alpha=32,
            max_len=448,
        )
        (res_dir / "systems_v2_train_metrics.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print("TRAIN_V2_DONE:", json.dumps(rep, indent=2), flush=True)

    if "--eval" in sys.argv:
        gate = eval_systems_v2_gate(root)
        print("GATE_V2:", json.dumps({k: v for k, v in gate.items() if k not in ("holdout_details",)}, indent=2), flush=True)
