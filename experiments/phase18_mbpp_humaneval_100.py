"""Phase 18 — Official 100-Problem Coding Benchmark Harness (HumanEval/0..99 or MBPP-100).

Evaluates Stock Top-8 vs ANM-v9 ColdSkip vs ANM-v10 configurations with strict parity:
- Real canonical dataset downloaded from official OpenAI HumanEval GitHub (never synthetic!).
  Cached at `results/phase18/humaneval_100.jsonl` with verified count == 100 and SHA-256.
  Falls back to HuggingFace `google-research-datasets/mbpp` sanitized 100 if GitHub is unreachable.
- Leak-free prompt formatting (exact signature/docstring, zero hints, zero tests, zero answers).
- Identical sampling & runtime settings across every config: temperature=0.0, seed=42, ctx_size,
  batch_size, ubatch_size, threads, cache_mib, Q4_0 KV, FlashAttention, NO DFlash.
- Isolated subprocess execution of official `check(candidate)` tests with strict timeout (default 5s),
  minimal safe env, isolated temporary cwd, and Windows process-tree termination on timeout.
- Atomic incremental JSON save after EVERY problem (`results/phase18/humaneval_100_<tag>.json`).
"""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import http.client
import json
import os
import re
import secrets
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "phase18"
DEFAULT_MODEL = ROOT / "models" / "qwen3_coder" / "Qwen3-Coder-30B-A3B-Instruct-UD-IQ2_M.gguf"
DEFAULT_DATASET = OUT_DIR / "humaneval_100.jsonl"

HUMANEVAL_URL = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
HUMANEVAL_CANONICAL_GZ_SHA256 = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"
HUMANEVAL_100_SHA256 = "3b70d810e927c99be415ddc1ab7aef91d5b3f38f07aca8ec54f33ce30e848caf"

MBPP_SANITIZED_API = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=google-research-datasets%2Fmbpp&config=sanitized&split=test&offset=0&length=100"
)

ALL_ANM_ENV_KEYS = (
    "ANM_TOPK_MIN_W",
    "ANM_COLD_MIN_W",
    "ANM_COLD_MASS_KEEP",
    "ANM_P1_TOPK",
    "ANM_P1_BOOKEND",
    "ANM_SRAC_ASYNC",
    "ANM_SRAC_ALPHA",
    "ANM_SRAC_DELAY",
    "ANM_SRAC_FLUSH_LAST",
    "ANM_CACHE_BOOKEND_PROTECT",
    "ANM_CACHE_NO_EVICT_BATCH_GT",
    "ANM_SPECGATE_CONF",
    "ANM_SPECGATE_MIN_MARGIN",
    "ANM_SPECGATE_MIN_AVG_MASS",
    "ANM_SPECGATE_MIN_LAYER_MASS",
    "ANM_SPECGATE_MAX_TOP1_MISS",
    "ANM_SPECGATE_MAX_STREAK",
    "ANM_DUAL_GRAPH",
    "ANM_SURGICAL_TAU",
    "ANM_SURGICAL_TOP1",
    "ANM_SURGICAL_ON_CONF",
    "ANM_SURGICAL_BOOKEND_BOOST",
    "ANM_SHADOW_GGUF",
    "ANM_SHADOW_AUTO",
    "ANM_SHADOW_VRAM_MIB",
    "ANM_SHADOW_PROMOTE",
    "ANM_SHADOW_PROMOTE_W",
    "ANM_HOTSET",
    "ANM_HOTSET_FRAC",
    "ANM_HOTSET_PATH",
    "LLAMA_MOE_CACHE_IN_GRAPH",
    "LLAMA_MOE_CACHE_WARMUP",
    "GGML_CUDA_DISABLE_FUSION",
)

CONFIG_PRESETS: dict[str, dict[str, Any]] = {
    "stock_top8": {
        "env": {},
        "default_cpu_share": 0.0,
        "description": "Unmodified Stock --moe-cache-mib Top-8 (all ANM env vars unset).",
    },
    "anm_v9_coldskip": {
        "env": {"ANM_COLD_MIN_W": "0.10"},
        "default_cpu_share": 0.0,
        "description": "ANM-v9 ColdSkip fixed threshold w < 0.10.",
    },
    "anm_v10_mass_bookend": {
        "env": {
            "ANM_COLD_MIN_W": "0.10",
            "ANM_COLD_MASS_KEEP": "0.90",
            "ANM_CACHE_BOOKEND_PROTECT": "2",
            "ANM_CACHE_NO_EVICT_BATCH_GT": "8",
        },
        "default_cpu_share": 0.0,
        "description": "ANM-v10 Mass-Adaptive ColdSkip + Bookend Protection + Prefill Isolation.",
    },
    "anm_v10_direct_split": {
        "env": {
            "ANM_COLD_MIN_W": "0.10",
            "ANM_COLD_MASS_KEEP": "0.90",
            "ANM_CACHE_BOOKEND_PROTECT": "2",
            "ANM_CACHE_NO_EVICT_BATCH_GT": "8",
            "ANM_SRAC_ASYNC": "0",
        },
        "default_cpu_share": 0.5,
        "description": "ANM-v10 Zero-WDDM Direct-Split ColdSkip + cpu_share=0.5 + Bookend/Prefill guards.",
    },
    "anm_v10_custom": {
        "env": {},
        "default_cpu_share": 0.0,
        "description": "Custom env passed via repeatable --env KEY=VAL flags.",
    },
}

_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)(?:\r?\n[ \t]*```|```)", re.S | re.I)

SYSTEM_PROMPT = (
    "You are an expert Python programmer. Complete the given Python function accurately. "
    "Return only valid Python code inside a single ```python code block, preserving the "
    "exact function name, signature, and any required imports. Do not include tests or examples."
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _resolve_server_bin(root: Path, explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"Server binary not found: {p}")
        return p
    override = os.environ.get("ANM_LLAMA_SERVER_BIN")
    if override and Path(override).exists():
        return Path(override)
    patched = root / "_llama_src" / "build" / "bin" / "llama-server.exe"
    if patched.exists():
        return patched
    return root / "bin" / "llama-cpp" / "llama-server.exe"


def _query_vram_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def ensure_canonical_dataset(dataset_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load cached canonical 100-problem dataset, or download from official GitHub/HuggingFace."""
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    source_url = ""
    raw_archive_sha = ""
    dataset_kind = "mbpp" if "mbpp" in dataset_path.name.lower() else "humaneval"

    if not dataset_path.exists():
        # Primary: official OpenAI HumanEval.jsonl.gz (first 100: HumanEval/0..99)
        try:
            raw_gz = urllib.request.urlopen(HUMANEVAL_URL, timeout=30).read()
            raw_archive_sha = _sha256_bytes(raw_gz)
            text = gzip.decompress(raw_gz).decode("utf-8")
            rows = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
            if len(rows) < 100:
                raise RuntimeError(f"Expected >=100 HumanEval rows, got {len(rows)}")
            rows = rows[:100]
            dataset_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8",
            )
            source_url = HUMANEVAL_URL
            dataset_kind = "humaneval"
        except Exception as gh_exc:
            # Fallback: HuggingFace google-research-datasets/mbpp sanitized 100
            try:
                raw_json = urllib.request.urlopen(MBPP_SANITIZED_API, timeout=30).read()
                raw_archive_sha = _sha256_bytes(raw_json)
                payload = json.loads(raw_json.decode("utf-8"))
                hf_rows = [item["row"] for item in payload.get("rows", [])]
                if len(hf_rows) < 100:
                    raise RuntimeError(f"Expected >=100 MBPP rows, got {len(hf_rows)}")
                rows = []
                for item in hf_rows[:100]:
                    rows.append({
                        "task_id": f"MBPP/{item['task_id']}",
                        "prompt": item["prompt"],
                        "entry_point": "",
                        "test_imports": item.get("test_imports", []),
                        "test_list": item.get("test_list", []),
                    })
                mbpp_path = dataset_path.parent / "mbpp_100.jsonl"
                mbpp_path.write_text(
                    "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                    encoding="utf-8",
                )
                dataset_path = mbpp_path
                source_url = MBPP_SANITIZED_API
                dataset_kind = "mbpp"
            except Exception as hf_exc:
                raise RuntimeError(
                    f"Failed to download canonical dataset. GitHub error: {gh_exc}; HF error: {hf_exc}"
                ) from hf_exc

    rows = [json.loads(ln) for ln in dataset_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(rows) != 100:
        raise ValueError(f"Canonical dataset {dataset_path} must contain exactly 100 problems, found {len(rows)}")
    file_sha = _sha256_file(dataset_path)
    if not source_url:
        if dataset_kind == "humaneval":
            source_url = HUMANEVAL_URL
            if file_sha == HUMANEVAL_100_SHA256:
                raw_archive_sha = HUMANEVAL_CANONICAL_GZ_SHA256
        else:
            source_url = MBPP_SANITIZED_API
    meta = {
        "dataset_kind": dataset_kind,
        "dataset_path": str(dataset_path),
        "dataset_source_url": source_url,
        "dataset_sha256": file_sha,
        "dataset_archive_sha256": raw_archive_sha,
        "dataset_count": len(rows),
    }
    return rows, meta


def strip_thinking_text(text: str) -> str:
    """Remove `<think>...</think>` blocks (and any unclosed trailing `<think>` block).

    Preserves leading horizontal indentation on line 1 so bare HumanEval body completions
    retain their 4-space Python indentation.
    """
    cleaned = _THINK_RE.sub("", text)
    if "<think>" in cleaned.lower():
        m = re.search(r"<think>", cleaned, re.I)
        if m:
            cleaned = cleaned[: m.start()]
    return cleaned.strip("\r\n")


def format_problem_prompt(problem: dict[str, Any], dataset_kind: str = "humaneval") -> str:
    """Leak-free prompt formatting: exact signature/docstring (HumanEval) or problem text (MBPP)."""
    if dataset_kind == "humaneval":
        # Exact HumanEval prompt only — zero hints, zero tests, zero canonical_solution.
        return f"Complete the following Python function:\n\n```python\n{problem['prompt']}```"
    return f"Write a Python function to solve the following task:\n\n{problem['prompt']}"


def _prompt_preamble(prompt: str, entry_point: str) -> str:
    """Return all prompt text before `def <entry_point>(` (imports + helper funcs/classes)."""
    if entry_point:
        m_ep = re.search(rf"^def\s+{re.escape(entry_point)}\s*\(", prompt, re.M)
        if m_ep:
            return prompt[: m_ep.start()].rstrip()
    imps: list[str] = []
    for ln in prompt.splitlines():
        s = ln.strip()
        if s.startswith(("def ", "class ")):
            break
        if s.startswith(("import ", "from ")):
            imps.append(ln)
    return "\n".join(imps).rstrip()


def _preamble_needs_prepend(preamble: str, candidate: str) -> bool:
    if not preamble.strip():
        return False
    # Check missing import lines or missing top-level helper def/class symbols
    for ln in preamble.splitlines():
        s = ln.strip()
        if s.startswith(("import ", "from ")) and s not in candidate:
            return True
    for m in re.finditer(r"^(def|class)\s+([A-Za-z_]\w*)\b", preamble, re.M):
        kind, sym = m.group(1), m.group(2)
        if not re.search(rf"^\s*{kind}\s+{re.escape(sym)}\b", candidate, re.M):
            return True
    return False


def validate_resume_compat(
    record: dict[str, Any],
    *,
    config: str,
    model_path: str,
    effective_env: dict[str, str],
    fairness: dict[str, Any],
    dataset_sha256: str,
) -> None:
    """Abort --resume if stored run metadata mismatches current CLI args."""
    mismatches: list[str] = []
    for key, expected in (
        ("config", config),
        ("model_path", model_path),
        ("effective_env", effective_env),
        ("dataset_sha256", dataset_sha256),
    ):
        actual = record.get(key)
        if actual != expected:
            mismatches.append(f"{key}: saved={actual!r} != current={expected!r}")
    saved_fair = record.get("fairness") or {}
    if saved_fair != fairness:
        diff_keys = sorted(
            k for k in (set(saved_fair) | set(fairness)) if saved_fair.get(k) != fairness.get(k)
        )
        mismatches.append(
            "fairness mismatch on "
            + ", ".join(f"{k}(saved={saved_fair.get(k)!r}, current={fairness.get(k)!r})" for k in diff_keys)
        )
    if mismatches:
        raise ValueError("Cannot --resume mismatched benchmark output: " + "; ".join(mismatches))


def extract_solution_code(raw_text: str, problem: dict[str, Any], dataset_kind: str = "humaneval") -> str:
    """Extract clean runnable Python code from a model reply (fenced block or bare completion)."""
    visible = strip_thinking_text(raw_text)
    if not visible.strip():
        return ""

    entry_point = str(problem.get("entry_point") or "").strip()
    blocks = [m.strip("\r\n") for m in _FENCE_RE.findall(visible) if m.strip()]
    if blocks:
        candidate = ""
        if entry_point:
            def_pat = re.compile(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", re.M)
            for blk in blocks:
                if def_pat.search(blk):
                    candidate = blk
                    break
        if not candidate:
            # Handle rare unclosed leading ```python block? Already skipped by _FENCE_RE.
            candidate = blocks[0]
    else:
        # Handle unclosed ```python fence or bare completion
        m_open = re.search(r"```(?:python|py)?[ \t]*\r?\n(.*)$", visible, re.S | re.I)
        candidate = m_open.group(1) if m_open else visible
        candidate = candidate.rstrip("`").strip("\r\n")

    if not candidate.strip():
        return ""

    if dataset_kind != "humaneval":
        return candidate

    prompt = str(problem.get("prompt") or "")
    def_pat = re.compile(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", re.M) if entry_point else None

    if def_pat and def_pat.search(candidate):
        # Full/entry-point-only function returned: prepend prompt preamble (imports + helper
        # defs/classes before `def <entry_point>`) if any symbol/import is missing. Because the
        # preamble precedes `candidate`, any redefinitions written by the model still win.
        preamble = _prompt_preamble(prompt, entry_point)
        if _preamble_needs_prepend(preamble, candidate):
            return preamble + "\n\n" + candidate
        return candidate

    # Body-only completion: attach directly onto the official prompt signature + docstring.
    # Only indent if every non-empty line starts at column 0 (model emitted unindented body).
    body_lines = candidate.splitlines()
    nonempty = [ln for ln in body_lines if ln.strip()]
    if nonempty and all(not ln.startswith((" ", "\t")) for ln in nonempty):
        body = "\n".join(("    " + ln if ln.strip() else "") for ln in body_lines)
    else:
        body = "\n".join(body_lines)
    base_prompt = prompt if prompt.endswith("\n") else prompt + "\n"
    return base_prompt + body


def build_test_harness(candidate_code: str, problem: dict[str, Any], dataset_kind: str = "humaneval") -> str:
    """Combine candidate solution with the official unmodified unit test check."""
    if dataset_kind == "humaneval":
        entry_point = str(problem["entry_point"])
        test_src = str(problem["test"])
        return (
            f"{candidate_code.rstrip()}\n\n"
            f"{test_src.rstrip()}\n\n"
            f"if __name__ == '__main__':\n"
            f"    check({entry_point})\n"
        )
    imps = "\n".join(problem.get("test_imports") or [])
    asserts = "\n".join(problem.get("test_list") or [])
    return (
        f"{imps}\n"
        f"{candidate_code.rstrip()}\n\n"
        f"if __name__ == '__main__':\n"
        + "\n".join(f"    {ln}" for ln in asserts.splitlines() if ln.strip())
        + "\n"
    )


def _kill_process_tree(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
        except Exception:
            pass
    try:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=3)
    except Exception:
        pass


def _classify_stderr(stderr_txt: str) -> str:
    lines = [ln.strip() for ln in stderr_txt.splitlines() if ln.strip()]
    tail = "\n".join(lines[-5:]) if lines else ""
    if re.search(r"\b(SyntaxError|IndentationError|TabError)\b", tail):
        return "syntax"
    if re.search(r"\bAssertionError\b", tail):
        return "assertion"
    return "runtime"


def evaluate_solution(
    candidate_code: str,
    problem: dict[str, Any],
    dataset_kind: str = "humaneval",
    timeout_s: float = 5.0,
) -> tuple[bool, str, str]:
    """Execute official unit tests in an isolated subprocess with strict timeout and minimal env.

    Returns `(passed, error_type, error_detail)` where `error_type` is one of:
    `ok | syntax | assertion | timeout | runtime`.
    """
    if not candidate_code.strip():
        return False, "syntax", "empty_completion"

    try:
        ast.parse(candidate_code, filename="<candidate>", mode="exec")
    except SyntaxError as exc:
        return False, "syntax", f"{type(exc).__name__}: {exc.msg} (line {exc.lineno})"

    harness = build_test_harness(candidate_code, problem, dataset_kind=dataset_kind)
    try:
        ast.parse(harness, filename="<harness>", mode="exec")
    except SyntaxError as exc:
        return False, "syntax", f"harness {type(exc).__name__}: {exc.msg} (line {exc.lineno})"

    with tempfile.TemporaryDirectory(prefix="anm_eval_") as td:
        script_path = Path(td) / "eval_task.py"
        script_path.write_text(harness, encoding="utf-8")

        min_env: dict[str, str] = {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "TEMP": td,
            "TMP": td,
        }
        if os.name == "nt":
            min_env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
        else:
            min_env["PATH"] = "/usr/bin:/bin"

        proc = subprocess.Popen(
            [sys.executable, "-I", "-B", str(script_path)],
            cwd=td,
            env=min_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        try:
            _stdout, stderr = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            _kill_process_tree(proc)
            try:
                proc.communicate(timeout=2)
            except Exception:
                pass
            return False, "timeout", f"exceeded {timeout_s:.1f}s timeout"

        if proc.returncode == 0:
            return True, "ok", ""
        err_type = _classify_stderr(stderr or "")
        tail = " | ".join(ln.strip() for ln in (stderr or "").splitlines() if ln.strip())[-300:]
        return False, err_type, tail or f"exit_code={proc.returncode}"


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)


def _compute_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    passed_count = sum(1 for r in rows if r.get("passed"))
    tps_vals = [float(r["decode_tps"]) for r in rows if float(r.get("decode_tps") or 0.0) > 0]
    ttft_vals = [float(r["ttft_ms"]) for r in rows if float(r.get("ttft_ms") or 0.0) > 0]
    wall_vals = [float(r.get("wall_s") or 0.0) for r in rows]
    breakdown = {"ok": 0, "syntax": 0, "assertion": 0, "timeout": 0, "runtime": 0}
    for r in rows:
        et = str(r.get("error_type") or "runtime")
        breakdown[et] = breakdown.get(et, 0) + 1
    return {
        "pass_at_1_pct": round((passed_count / total) * 100.0, 2) if total else 0.0,
        "passed_count": passed_count,
        "total": total,
        "avg_decode_tps": round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else 0.0,
        "median_decode_tps": round(statistics.median(tps_vals), 2) if tps_vals else 0.0,
        "avg_ttft_ms": round(sum(ttft_vals) / len(ttft_vals), 1) if ttft_vals else 0.0,
        "median_ttft_ms": round(statistics.median(ttft_vals), 1) if ttft_vals else 0.0,
        "total_wall_s": round(sum(wall_vals), 2),
        "error_breakdown": breakdown,
    }


def _parse_server_logs(log_path: Path) -> dict[str, str]:
    if not log_path.exists():
        return {
            "cold_skip_log": "",
            "mass_adaptive_log": "",
            "cache_log": "",
            "v10_cache_log": "",
            "srac_log": "",
        }
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    m_cs = re.findall(r"\[ANM-v9 Cold-Skip\].*", txt)
    m_mass = re.findall(r"\[ANM-v10 Mass-Adaptive\].*", txt)
    m_v10c = re.findall(r"\[ANM-v10 Cache\].*", txt)
    m_cache = re.findall(r"llama_moe_cache:\s*ubatch <= 8:.*", txt)
    m_srac = re.findall(r"llama_moe_cache:\s*\[ANM-v9 Async SRAC\].*", txt)
    m_sg = re.findall(r"\[ANM-SpecGate\].*", txt)
    return {
        "cold_skip_log": m_cs[-1].strip() if m_cs else "",
        "mass_adaptive_log": m_mass[-1].strip() if m_mass else "",
        "cache_log": m_cache[-1].strip() if m_cache else "",
        "v10_cache_log": m_v10c[-1].strip() if m_v10c else "",
        "srac_log": m_srac[-1].strip() if m_srac else "",
        "specgate_log": m_sg[-1].strip() if m_sg else "",
    }


def _wait_health(port: int, api_key: str, proc: subprocess.Popen[str], timeout_s: float = 180.0) -> bool:
    deadline = time.perf_counter() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            return False
        try:
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.3)
    return False


def _stream_completion(
    port: int,
    api_key: str,
    user_prompt: str,
    max_tokens: int,
    no_think: bool,
) -> dict[str, Any]:
    """Stream a deterministic (temp=0.0, seed=42) completion so TTFT and timings are exact."""
    payload: dict[str, Any] = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "cache_prompt": False,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if no_think:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    content_parts: list[str] = []
    think_parts: list[str] = []
    timings: dict[str, Any] = {}
    usage: dict[str, Any] = {}
    finish_reason = ""
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
        )
        resp = conn.getresponse()
        if resp.status >= 400:
            err_txt = resp.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"llama-server HTTP {resp.status}: {err_txt}")
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_s = line[5:].strip()
            if data_s == "[DONE]":
                break
            try:
                chunk = json.loads(data_s)
            except json.JSONDecodeError:
                continue
            if isinstance(chunk.get("timings"), dict):
                timings = chunk["timings"]
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            if ch.get("finish_reason"):
                finish_reason = str(ch["finish_reason"])
            delta = ch.get("delta") or {}
            r_tok = delta.get("reasoning_content")
            if r_tok:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                think_parts.append(r_tok)
            c_tok = delta.get("content")
            if c_tok:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                content_parts.append(c_tok)
    finally:
        conn.close()

    wall_s = time.perf_counter() - t0
    raw_content = "".join(content_parts)
    if think_parts and not raw_content.strip():
        # Model placed everything in reasoning_content before max_tokens
        raw_text = ""
    else:
        raw_text = raw_content
    pred_n = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
    prompt_n = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
    decode_tps = float(timings.get("predicted_per_second") or 0.0)
    prompt_tps = float(timings.get("prompt_per_second") or 0.0)
    if decode_tps <= 0.0 and pred_n > 0 and wall_s > 0:
        decode_tps = pred_n / wall_s

    return {
        "raw_text": raw_text,
        "decode_tps": round(decode_tps, 2),
        "prompt_tps": round(prompt_tps, 2),
        "ttft_ms": round(ttft_ms if ttft_ms is not None else wall_s * 1000.0, 1),
        "prompt_tokens": prompt_n,
        "predicted_tokens": pred_n,
        "wall_s": round(wall_s, 3),
        "finish_reason": finish_reason,
    }


def _parse_kv_overrides(items: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--env expects KEY=VAL, got: {item!r}")
        k, v = item.split("=", 1)
        k = k.strip()
        if not k:
            raise ValueError(f"Empty env key in --env {item!r}")
        out[k] = v.strip()
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Phase 18 Official 100-Problem Coding Benchmark (HumanEval/MBPP)")
    ap.add_argument("--model", type=str, default=str(DEFAULT_MODEL))
    ap.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET))
    ap.add_argument("--config", type=str, default="stock_top8", choices=tuple(CONFIG_PRESETS))
    ap.add_argument("--cache-mib", type=int, default=4400)
    ap.add_argument("--cpu-share", type=float, default=None, help="Default 0.0 (0.5 for anm_v10_direct_split).")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--ctx-size", type=int, default=4096)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--ubatch-size", type=int, default=256)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--timeout", type=float, default=5.0, help="Strict per-problem unit test timeout in seconds.")
    ap.add_argument("--tag", type=str, default=None)
    ap.add_argument("--out", type=str, default=None, help="Optional explicit output JSON path.")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VAL", help="Repeatable env override.")
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--server-bin", type=str, default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    server_bin = _resolve_server_bin(ROOT, args.server_bin)
    if not server_bin.exists():
        raise FileNotFoundError(f"llama-server binary not found: {server_bin}")

    problems, ds_meta = ensure_canonical_dataset(Path(args.dataset))
    dataset_kind = ds_meta["dataset_kind"]
    selected = problems[: max(1, min(args.limit, len(problems)))]

    preset = CONFIG_PRESETS[args.config]
    cpu_share = preset["default_cpu_share"] if args.cpu_share is None else args.cpu_share
    eff_env_overrides = dict(preset["env"])
    eff_env_overrides.update(_parse_kv_overrides(args.env))

    tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", (args.tag or args.config).strip())
    out_json = Path(args.out) if args.out else (OUT_DIR / f"{dataset_kind}_100_{tag}.json")

    fairness_params = {
        "temperature": 0.0,
        "seed": 42,
        "ctx_size": args.ctx_size,
        "batch_size": args.batch_size,
        "ubatch_size": args.ubatch_size,
        "threads": args.threads,
        "cache_mib": args.cache_mib,
        "cpu_share": cpu_share,
        "max_tokens": args.max_tokens,
        "cache_type_k": "q4_0",
        "cache_type_v": "q4_0",
        "flash_attn": "on",
        "dflash": False,
        "no_think": bool(args.no_think),
        "cache_prompt": False,
        "test_timeout_s": args.timeout,
        "system_prompt_sha256": _sha256_bytes(SYSTEM_PROMPT.encode("utf-8")),
    }
    if args.resume and out_json.exists():
        record = json.loads(out_json.read_text(encoding="utf-8"))
        validate_resume_compat(
            record,
            config=args.config,
            model_path=str(model_path),
            effective_env=eff_env_overrides,
            fairness=fairness_params,
            dataset_sha256=ds_meta["dataset_sha256"],
        )
        done_ids = {str(r["task_id"]) for r in record.get("results", [])}
        results_rows: list[dict[str, Any]] = list(record.get("results", []))
    else:
        done_ids = set()
        results_rows = []
        record = {}

    pending = [p for p in selected if str(p["task_id"]) not in done_ids]
    record.update({
        "config": args.config,
        "tag": tag,
        "model_path": str(model_path),
        "server_bin": str(server_bin),
        "effective_env": eff_env_overrides,
        "fairness": fairness_params,
        **ds_meta,
        "results": results_rows,
        "summary": _compute_summary(results_rows),
        "updated_ts": round(time.time(), 2),
    })

    if not pending:
        _atomic_write_json(out_json, record)
        print(f"[SKIP] All {len(selected)} problems already completed in {out_json}: {record['summary']}", flush=True)
        return 0

    port = args.port if args.port > 0 else _free_port()
    api_key = secrets.token_urlsafe(24)
    child_env = os.environ.copy()
    for k in ALL_ANM_ENV_KEYS:
        child_env.pop(k, None)
    child_env.update(eff_env_overrides)

    cmd = [
        str(server_bin),
        "-m", str(model_path),
        "-ngl", "99",
        "--cpu-moe",
        "--moe-cache-mib", str(args.cache_mib),
        "--moe-cache-cpu-share", str(cpu_share),
        "-c", str(args.ctx_size),
        "-b", str(args.batch_size),
        "-ub", str(args.ubatch_size),
        "-t", str(args.threads),
        "-fa", "on",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "-np", "1",
        "-cram", "0",
        "--no-slots",
        "--api-key", api_key,
        "--no-ui",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]

    log_tmp = tempfile.NamedTemporaryFile(
        mode="w",
        prefix=f"anm_p18_{tag}_",
        suffix=".log",
        delete=False,
        encoding="utf-8",
    )
    log_path = Path(log_tmp.name)
    proc: subprocess.Popen[str] | None = None
    try:
        t_boot = time.perf_counter()
        proc = subprocess.Popen(cmd, env=child_env, stdout=log_tmp, stderr=subprocess.STDOUT, text=True)
        if not _wait_health(port, api_key, proc, timeout_s=180.0):
            log_tmp.flush()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
            raise RuntimeError(f"llama-server failed to start for {tag}: {tail}")
        boot_s = round(time.perf_counter() - t_boot, 2)
        record["boot_s"] = boot_s
        print(
            f"[START] {dataset_kind}_100 tag={tag} config={args.config} model={model_path.name} "
            f"pending={len(pending)}/{len(selected)} boot={boot_s}s env={eff_env_overrides} cpu_share={cpu_share}",
            flush=True,
        )

        for idx, prob in enumerate(pending, start=len(results_rows) + 1):
            tid = str(prob["task_id"])
            user_prompt = format_problem_prompt(prob, dataset_kind=dataset_kind)
            gen = _stream_completion(port, api_key, user_prompt, args.max_tokens, args.no_think)
            code = extract_solution_code(gen["raw_text"], prob, dataset_kind=dataset_kind)
            passed, err_type, err_detail = evaluate_solution(
                code,
                prob,
                dataset_kind=dataset_kind,
                timeout_s=args.timeout,
            )
            log_tmp.flush()
            logs = _parse_server_logs(log_path)
            vram = _query_vram_mib()
            row = {
                "task_id": tid,
                "passed": bool(passed),
                "error_type": err_type,
                "error_detail": err_detail,
                "decode_tps": gen["decode_tps"],
                "prompt_tps": gen["prompt_tps"],
                "ttft_ms": gen["ttft_ms"],
                "prompt_tokens": gen["prompt_tokens"],
                "predicted_tokens": gen["predicted_tokens"],
                "wall_s": gen["wall_s"],
                "finish_reason": gen["finish_reason"],
                "vram_mib": vram,
                "completion": gen["raw_text"],
                "code": code,
                "cold_skip_log": logs["cold_skip_log"],
                "mass_adaptive_log": logs["mass_adaptive_log"],
                "cache_log": logs["cache_log"],
                "v10_cache_log": logs["v10_cache_log"],
                "srac_log": logs["srac_log"],
            }
            results_rows.append(row)
            record["results"] = results_rows
            record["summary"] = _compute_summary(results_rows)
            record["updated_ts"] = round(time.time(), 2)
            _atomic_write_json(out_json, record)
            print(
                f"  [{idx:3d}/{len(selected):3d}] {tid:12s} | {'PASS' if passed else err_type.upper():9s} | "
                f"{gen['decode_tps']:6.2f} tok/s | ttft={gen['ttft_ms']:6.1f} ms | "
                f"pred={gen['predicted_tokens']:3d} | pass@1={record['summary']['pass_at_1_pct']:5.1f}%",
                flush=True,
            )
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                _kill_process_tree(proc)
        try:
            log_tmp.flush()
            log_tmp.close()
        except Exception:
            pass
        # Capture final shutdown summary lines from llama_moe_cache / ANM hooks
        final_logs = _parse_server_logs(log_path)
        record["server_logs"] = final_logs
        record["summary"] = _compute_summary(results_rows)
        record["updated_ts"] = round(time.time(), 2)
        _atomic_write_json(out_json, record)
        try:
            log_path.unlink(missing_ok=True)
        except Exception:
            pass

    print(f"[DONE] {out_json} -> {json.dumps(record['summary'])}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
