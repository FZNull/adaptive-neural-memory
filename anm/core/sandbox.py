"""Standalone Persistent Sandboxed Python Worker (0.2 ms/call) for ANM-v8 Pure Core.

Zero pre-solving / zero AST cheating shortcuts: the sandbox executes ONLY code written by the model,
guards against interactive `input()` hangs (instant error instead of 6s timeout), and auto-respawns on crash.
"""

from __future__ import annotations

import atexit
import json
import queue
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Optional

_WORKER_LOOP = r"""
import ast, builtins, contextlib, io, json, sys, traceback

def _blocked_input(*_a, **_kw):
    raise RuntimeError("Interactive input() blocked in non-interactive verification sandbox.")

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    req = json.loads(raw)
    out, err = io.StringIO(), io.StringIO()
    ok = True
    try:
        safe_builtins = dict(vars(builtins))
        safe_builtins["input"] = _blocked_input
        ns = {"__name__": "__main__", "__builtins__": safe_builtins}
        tree = ast.parse(req["code"], filename="<anm_sandbox>", mode="exec")
        last_expr = tree.body.pop() if (tree.body and isinstance(tree.body[-1], ast.Expr)) else None
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            if tree.body:
                exec(compile(tree, "<anm_sandbox>", "exec"), ns, ns)
            if last_expr is not None:
                val = eval(compile(ast.Expression(last_expr.value), "<anm_sandbox>", "eval"), ns, ns)
                if val is not None and not out.getvalue().strip():
                    print(val)
    except BaseException:
        ok = False
        traceback.print_exc(file=err)
    sys.stdout.write(json.dumps({"ok": ok, "stdout": out.getvalue(), "stderr": err.getvalue()}) + "\n")
    sys.stdout.flush()
"""

_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_RUN_PY_RE = re.compile(r"<run_python>\s*(?:```(?:python|py)?\s*\n)?(.*?)(?:\n```)?\s*</run_python>", re.S | re.I)
_INTERACTIVE_IO_RE = re.compile(r"\b(?:input\s*\(|getpass\.|tkinter\b|pygame\b|curses\b|socket\.|http\.server|flask\b|fastapi\b|uvicorn\b)")


def extract_reflexive_python(text: str) -> Optional[str]:
    """Extract model-initiated reflexive tool call `<run_python>...</run_python>`."""
    _, visible = strip_thinking(text)
    m = _RUN_PY_RE.search(visible)
    return m.group(1).strip() if m and m.group(1).strip() else None


def strip_thinking(text: str) -> tuple[str, str]:
    """Split `(thinking_text, visible_answer)` cleanly for reasoning models."""
    thoughts = [m.strip() for m in re.findall(r"<think>(.*?)</think>", text, re.S | re.I) if m.strip()]
    clean = _THINK_RE.sub("", text).strip()
    if "<think>" in clean and "</think>" not in clean:
        parts = clean.split("<think>", 1)
        thoughts.append(parts[1].strip())
        clean = parts[0].strip()
    return "\n\n".join(thoughts), clean


def has_interactive_io(code: str) -> bool:
    """Detect interactive CLI/GUI/network code that should NOT be auto-executed in a headless sandbox."""
    return bool(_INTERACTIVE_IO_RE.search(code))


def extract_python_block(text: str) -> Optional[str]:
    """Extract executable Python code from model output after stripping <think> tags."""
    _, visible = strip_thinking(text)
    m = re.search(r"```(?:python|py)\s*\n(.*?)```", visible, re.S | re.I)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```\s*\n(.*?)```", visible, re.S)
    if m2:
        cand = m2.group(1).strip()
        if any(tok in cand for tok in ("print(", "def ", "import ", "=", "for ", "return ")):
            return cand
    return None


@dataclass
class SandboxResult:
    ok: bool
    stdout: str
    stderr: str
    elapsed_ms: float


class PersistentSandbox:
    """Isolated long-lived Python worker (~0.2 ms/exec) with input() protection and timeout respawn."""

    def __init__(self, timeout_s: float = 5.0) -> None:
        self.timeout_s = timeout_s
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        atexit.register(self.close)

    def _ensure(self) -> subprocess.Popen:
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                [sys.executable, "-I", "-u", "-c", _WORKER_LOOP],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        return self._proc

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=1.5)
                except Exception:
                    pass
            for pipe in (proc.stdin, proc.stdout):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass

    def run(self, code: str) -> SandboxResult:
        t0 = time.perf_counter()
        with self._lock:
            proc = self._ensure()
            assert proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write(json.dumps({"code": code}) + "\n")
                proc.stdin.flush()
            except Exception:
                self.close()
                return SandboxResult(False, "", "Sandbox write error; worker reset", (time.perf_counter() - t0) * 1000.0)

            q: queue.Queue[Optional[str]] = queue.Queue(maxsize=1)

            def _read() -> None:
                try:
                    q.put(proc.stdout.readline())  # type: ignore[union-attr]
                except Exception:
                    q.put(None)

            threading.Thread(target=_read, daemon=True).start()
            try:
                line = q.get(timeout=self.timeout_s)
            except queue.Empty:
                self.close()
                return SandboxResult(
                    False,
                    "",
                    f"Timeout after {self.timeout_s}s (sandbox worker killed & reset)",
                    (time.perf_counter() - t0) * 1000.0,
                )

            dt = (time.perf_counter() - t0) * 1000.0
            if not line:
                self.close()
                return SandboxResult(False, "", "Sandbox worker exited unexpectedly", dt)
            resp = json.loads(line)
            return SandboxResult(bool(resp.get("ok")), str(resp.get("stdout", "")).strip(), str(resp.get("stderr", "")).strip(), dt)
