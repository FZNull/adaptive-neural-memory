"""Run Phase 26 Surgical Muse-Glimmer-CodeSlim build + live RTX 4060 evaluation sweep."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / r"models\hf\AtomicChat__Muse-Glimmer-1.5-30B-Uncensored-GGUF\Muse-Glimmer-1.5-30B-Uncensored-AD-IQ2_V2.gguf"
PROBE_DIR = ROOT / "results" / "phase26" / "probe"
RIDGE_DIR = ROOT / "results" / "phase26" / "ridge_calib"
OUT_MODELS = ROOT / "tmp" / "muse_codeslim"
OUT_MODELS.mkdir(parents=True, exist_ok=True)
OUT_JSON = ROOT / "results" / "phase26" / "step4_codeslim_sweep.json"

VARIANTS = [
    (
        "codeslim_10k_iq2_ridge",
        ["--ffn-keep", "adaptive:10240", "--wanda", "--ridge-dir", str(RIDGE_DIR), "--ridge-lambda", "0.10", "--ffn-quant", "keep", "--attn-quant", "keep"],
        "0,7",
    ),
    (
        "codeslim_6k_iq1s_ridge",
        ["--ffn-keep", "adaptive:6144", "--wanda", "--ridge-dir", str(RIDGE_DIR), "--ridge-lambda", "0.10", "--ffn-quant", "iq1_s", "--attn-quant", "swa_iq1_s"],
        "0,7",
    ),
    (
        "codeslim_4k_iq1s_ridge",
        ["--ffn-keep", "adaptive:4096", "--wanda", "--ridge-dir", str(RIDGE_DIR), "--ridge-lambda", "0.10", "--ffn-quant", "iq1_s", "--attn-quant", "all_iq1_s"],
        "0,7",
    ),
]


def main() -> int:
    all_res = []
    for tag, s_args, dflash_spec in VARIANTS:
        out_gguf = OUT_MODELS / f"{tag}.gguf"
        print(f"\n================ CARVING {tag} ================", flush=True)
        rc = subprocess.call([
            sys.executable, "-u", str(ROOT / "tools" / "muse_code_surgeon.py"),
            "--src", str(SRC),
            "--probe-dir", str(PROBE_DIR),
            "--out", str(out_gguf),
            "--name", f"Muse-Glimmer-{tag}",
            *s_args,
        ])
        if rc != 0:
            print(f"CARVE FAILED for {tag} (rc={rc})", flush=True)
            continue

        eval_json = ROOT / "results" / "phase26" / f"eval_{tag}.json"
        print(f"\n================ EVALUATING {tag} ================", flush=True)
        rc2 = subprocess.call([
            sys.executable, "-u", str(ROOT / "experiments" / "phase26_step4_eval_codeslim.py"),
            "--model", str(out_gguf),
            "--tag", tag,
            "--dflash", dflash_spec,
            "--he", "10",
            "--out", str(eval_json),
        ])
        if rc2 == 0 and eval_json.exists():
            all_res.extend(json.loads(eval_json.read_text(encoding="utf-8")))
            OUT_JSON.write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nALL DONE ->", OUT_JSON, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
