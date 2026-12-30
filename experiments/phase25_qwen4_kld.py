"""Phase 25: exact KLD of ANM AutoQ2K+N3 on Qwen4-35B-A3B Q4 for the single-token path (-ub 1)
and for the batch ColdShadow path (-ub 8), both against the same Stock -ub 1 logits (1024 tokens)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import phase24_qwen4_35b_quality_and_warm_bench as p24  # noqa: E402

OUT_DIR = ROOT / "results" / "phase25"
BASE_BIN = OUT_DIR / "kld_base_qwen4_stock_ub1.bin"


def run(name: str, env: dict, ub: int, extra: list[str]) -> dict:
    cmd = [str(p24.PPL_EXE), "-m", str(p24.MODEL_PATH), "-f", str(p24.CORPUS_PATH), "-c", "512",
           "-b", "512" if ub > 1 else "1", "-ub", str(ub), "--chunks", "2", "-t", "6", "-ngl", "99",
           "--cpu-moe", "--moe-cache-mib", str(p24.CACHE_MIB), "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"] + extra
    t0 = time.perf_counter()
    r = subprocess.run(cmd, env=p24._clean_env(env, p24.BUILD_BIN), cwd=str(p24.BUILD_BIN),
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    txt = r.stdout + "\n" + r.stderr
    (OUT_DIR / f"kld_{name}.log").write_text(txt, encoding="utf-8", errors="replace")
    km, tm, pm, bm = p24._KLD_RE.search(txt), p24._TOP1_RE.search(txt), p24._MPPL_RE.search(txt), p24._BASE_PPL_RE.search(txt)
    out = {"rc": r.returncode, "elapsed_s": round(time.perf_counter() - t0, 1), "ub": ub,
           "mean_kld": float(km.group(1)) if km else None, "kld_se": float(km.group(2)) if km else None,
           "same_top1_pct": float(tm.group(1)) if tm else None, "mean_ppl_q": float(pm.group(1)) if pm else None,
           "base_ppl": float(bm.group(1)) if bm else None}
    print(name, out, flush=True)
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rep = {}
    if not BASE_BIN.exists():
        rep["stock_base_ub1"] = run("stock_base_ub1", p24.STOCK_ENV, 1, ["--kl-divergence-base", str(BASE_BIN)])
    kl = ["--kl-divergence-base", str(BASE_BIN), "--kl-divergence"]
    rep["anm_ub1"] = run("anm_ub1", p24.ANM_ENV, 1, kl)
    rep["anm_shadow_ub8"] = run("anm_shadow_ub8", p24.ANM_ENV, 8, kl)
    rep["stock_ub8"] = run("stock_ub8", p24.STOCK_ENV, 8, kl)
    (OUT_DIR / "kld_qwen4.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
