"""Phase 25: one-config runner on Qwen4-35B-A3B UD-Q4_K_M (3988 MiB cache), reusing the Phase 24 flow.

Runs warm prompts + HumanEval/0..N-1 for one server config, records timings, draft stats,
the raw answer of every request (for output-parity checks between configs) and the [ANM-Timing] lines.

Example:
  python experiments/phase25_qwen4_moe_bench.py --cfg anm_balanced --preset anm --env ANM_TIMING=1 --he 30
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import phase24_qwen4_35b_quality_and_warm_bench as p24  # noqa: E402

OUT_DIR = ROOT / "results" / "phase25"
_TIMING_RE = re.compile(r"\[ANM-Timing\].*")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--preset", choices=["stock", "anm"], default="anm")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--arg", action="append", default=[], help="extra server arg, use --arg=--flag")
    ap.add_argument("--bin", default=str(ROOT / "_llama_src" / "build" / "bin"))
    ap.add_argument("--he", type=int, default=30)
    ap.add_argument("--cache", type=int, default=3988)
    a = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / f"{a.cfg}.json"
    bin_dir = Path(a.bin)
    p24.OUT_DIR = OUT_DIR
    p24.OUT_JSON = out_json
    p24.BIN_DIR = bin_dir
    p24.SERVER_EXE = bin_dir / "llama-server.exe"
    p24.HUMANEVAL_N = a.he
    p24.CACHE_MIB = a.cache

    env = dict(p24.STOCK_ENV if a.preset == "stock" else p24.ANM_ENV)
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v

    answers: list[dict] = []
    orig_post = p24._post_json

    def post_hook(port, path, payload, timeout=300.0):
        r = orig_post(port, path, payload, timeout=max(timeout, 900.0))
        if path == "/v1/chat/completions":
            tm = r.get("timings", {})
            answers.append({
                "content": (r["choices"][0]["message"].get("content") or ""),
                "predicted_n": tm.get("predicted_n"),
                "decode_tps": tm.get("predicted_per_second"),
                "prompt_n": tm.get("prompt_n"),
                "prompt_tps": tm.get("prompt_per_second"),
                "draft_n": tm.get("draft_n"),
                "draft_n_accepted": tm.get("draft_n_accepted"),
            })
        return r

    p24._post_json = post_hook

    orig_popen = p24.subprocess.Popen

    def popen_hook(cmd, *args, **kw):
        if cmd and str(cmd[0]).endswith("llama-server.exe"):
            cmd = list(cmd) + a.arg
        return orig_popen(cmd, *args, **kw)

    p24.subprocess.Popen = popen_hook

    rows, _meta = p24.he18.ensure_canonical_dataset(p24.DATASET_PATH)
    problems = rows[: a.he]
    report = {"model": p24.MODEL_PATH.name, "cache_mib": p24.CACHE_MIB, "cfg": a.cfg, "bin": str(bin_dir),
              "extra_args": a.arg, "part_b_server": {}}
    p24.run_part_b_config(a.cfg, env, problems, report)

    entry = report["part_b_server"][a.cfg]
    entry["answers"] = answers
    drafted = sum(x["draft_n"] or 0 for x in answers)
    accepted = sum(x["draft_n_accepted"] or 0 for x in answers)
    entry["draft_n_total"] = drafted
    entry["draft_accepted_total"] = accepted
    entry["draft_accept_rate"] = round(accepted / drafted, 4) if drafted else None
    pp = [x["prompt_tps"] for x in answers[3:] if x.get("prompt_tps")]
    entry["he_prompt_tps_avg"] = round(sum(pp) / len(pp), 2) if pp else None
    log_txt = (OUT_DIR / f"srv_{a.cfg}.log").read_text(encoding="utf-8", errors="replace")
    entry["timing_lines"] = _TIMING_RE.findall(log_txt)[-6:]
    out_json.write_text(json.dumps(report, indent=1), encoding="utf-8")

    he = entry.get("humaneval", {})
    print(f"[{a.cfg}] warm={entry.get('warm_avg_tps')} | HE pass={he.get('n_passed')}/{he.get('n_done')} "
          f"weighted={he.get('weighted_decode_tps')} median={he.get('median_decode_tps')} wall={he.get('wall_total_s')}s "
          f"pp_avg={entry['he_prompt_tps_avg']} | draft acc={entry['draft_accept_rate']} | peak_tg3s={entry.get('peak_tg_3s')}", flush=True)
    for line in entry["timing_lines"][-2:]:
        print("   ", line, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
