"""Hardened OS-Bounded Python Sandbox for ANM-v8.3 Pure Core.

Security layers (defense in depth):
1. OS Kernel Boundary (Windows Job Object via ctypes):
   - `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`: kills entire process tree on timeout/close (zero orphans).
   - `JOB_OBJECT_LIMIT_ACTIVE_PROCESS (1)`: blocks child process spawning (`os.system`/`subprocess`) at kernel level.
   - `JOB_OBJECT_LIMIT_PROCESS_MEMORY (512 MiB)`: blocks RAM bombs (`'x'*10**10`) from evicting GGUF page cache.
2. Fresh Process Per Execution (with pre-warmed spare process):
   - Never reuses a Python process after untrusted code runs (prevents `sys.modules` / `json.dumps` poisoning).
3. Strict AST Validator + Curated `SimpleNamespace` Pure-Function Proxies:
   - Blocks all `_`-prefixed attributes, frame/code attributes (`gi_frame`, `f_back`, `co_*`, etc.),
     `format`/`format_map`, `open`/`exec`/`eval`/`getattr`/etc., and NEVER exposes real module objects
     (prevents `random._os`, `typing.sys`, `collections._sys`, `string.Formatter` escapes).
"""

from __future__ import annotations

import ast
import atexit
import ctypes
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import Optional

_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_RUN_PY_RE = re.compile(r"<run_python>\s*(?:```(?:python|py)?\s*\n)?(.*?)(?:\n```)?\s*</run_python>", re.S | re.I)
_INTERACTIVE_IO_RE = re.compile(
    r"\b(?:input\s*\(|getpass\.|tkinter\b|pygame\b|curses\b|socket\.|http\.server|flask\b|fastapi\b|uvicorn\b)"
)

ALLOWED_MODULES = frozenset(
    {
        "math",
        "cmath",
        "random",
        "hashlib",
        "re",
        "json",
        "collections",
        "heapq",
        "itertools",
        "functools",
        "statistics",
        "datetime",
        "decimal",
        "fractions",
        "bisect",
    }
)

FORBIDDEN_NAMES = frozenset(
    {
        "open",
        "exec",
        "eval",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "vars",
        "dir",
        "globals",
        "locals",
        "object",
        "super",
        "type",
        "breakpoint",
        "help",
        "memoryview",
        "input",
        "exit",
        "quit",
        "license",
        "credits",
        "copyright",
    }
)

FORBIDDEN_ATTRS = frozenset(
    {
        "gi_frame",
        "gi_code",
        "gi_yieldfrom",
        "cr_frame",
        "cr_code",
        "cr_await",
        "ag_frame",
        "ag_code",
        "f_back",
        "f_globals",
        "f_locals",
        "f_builtins",
        "f_code",
        "tb_frame",
        "tb_next",
        "func_globals",
        "func_code",
        "mro",
        "format",
        "format_map",
    }
)


def validate_sandbox_ast(code: str) -> Optional[str]:
    """Static AST security check (returns error string if unsafe, None if allowed)."""
    try:
        tree = ast.parse(code, filename="<anm_sandbox>", mode="exec")
    except SyntaxError as exc:
        return f"SyntaxError: {exc.msg} (line {exc.lineno})"

    for node in ast.walk(tree):
        if isinstance(node, ast.MatchClass):
            for a in node.kwd_attrs:
                if a.startswith("_") or a.startswith("co_") or a in FORBIDDEN_ATTRS:
                    return f"Blocked pattern attribute: '{a}'"
        for fld in ("name", "asname", "rest", "arg"):
            v = getattr(node, fld, None)
            if isinstance(v, str) and v.startswith("__"):
                return f"Blocked identifier: '{v}'"
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in ALLOWED_MODULES:
                    return f"Blocked import: '{alias.name}' (only pure computation stdlib modules allowed)"
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if node.level != 0 or top not in ALLOWED_MODULES:
                return f"Blocked from-import: '{node.module}'"
            for alias in node.names:
                if alias.name == "*" or alias.name.startswith("_"):
                    return f"Blocked import symbol: '{alias.name}'"
        elif isinstance(node, ast.Attribute):
            a = node.attr
            if a.startswith("_") or a.startswith("co_") or a in FORBIDDEN_ATTRS:
                return f"Blocked attribute access: '.{a}'"
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or node.id.startswith("__"):
                return f"Blocked identifier: '{node.id}'"
    return None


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
    """Detect interactive CLI/GUI/network code that should NOT be executed in a headless sandbox."""
    return bool(_INTERACTIVE_IO_RE.search(code))


def extract_reflexive_python(text: str) -> Optional[str]:
    """Extract model-initiated reflexive tool call `<run_python>...</run_python>`."""
    _, visible = strip_thinking(text)
    m = _RUN_PY_RE.search(visible)
    return m.group(1).strip() if m and m.group(1).strip() else None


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


# Single-shot worker code: runs ONE request with curated SimpleNamespace proxies, then exits immediately!
_SINGLE_SHOT_WORKER = r"""
import ast, bisect, cmath, collections, contextlib, datetime, decimal, fractions, functools, hashlib, heapq, io, itertools, json, math, random, re, statistics, sys, traceback
from types import SimpleNamespace

_PROXIES = {
    "math": SimpleNamespace(**{k: getattr(math, k) for k in dir(math) if not k.startswith("_")}),
    "cmath": SimpleNamespace(**{k: getattr(cmath, k) for k in dir(cmath) if not k.startswith("_")}),
    "random": SimpleNamespace(**{k: getattr(random, k) for k in ("random","randint","randrange","choice","choices","sample","shuffle","uniform","gauss","seed","betavariate","expovariate")}),
    "hashlib": SimpleNamespace(**{k: getattr(hashlib, k) for k in ("sha256","sha512","sha1","md5","blake2b","blake2s","pbkdf2_hmac","new")}),
    "re": SimpleNamespace(**{k: getattr(re, k) for k in ("match","search","findall","finditer","sub","subn","split","compile","escape","IGNORECASE","MULTILINE","DOTALL","I","M","S")}),
    "json": SimpleNamespace(loads=json.loads, dumps=json.dumps, JSONDecodeError=json.JSONDecodeError),
    "collections": SimpleNamespace(**{k: getattr(collections, k) for k in ("Counter","defaultdict","deque","OrderedDict","namedtuple","ChainMap")}),
    "heapq": SimpleNamespace(**{k: getattr(heapq, k) for k in ("heappush","heappop","heapify","heapreplace","heappushpop","nlargest","nsmallest","merge")}),
    "itertools": SimpleNamespace(**{k: getattr(itertools, k) for k in dir(itertools) if not k.startswith("_")}),
    "functools": SimpleNamespace(**{k: getattr(functools, k) for k in ("reduce","lru_cache","cache","partial","cmp_to_key")}),
    "statistics": SimpleNamespace(**{k: getattr(statistics, k) for k in ("mean","fmean","median","median_low","median_high","mode","multimode","pstdev","pvariance","stdev","variance","quantiles","correlation","covariance","linear_regression","StatisticsError")}),
    "datetime": SimpleNamespace(date=datetime.date, time=datetime.time, datetime=datetime.datetime, timedelta=datetime.timedelta, timezone=datetime.timezone),
    "decimal": SimpleNamespace(Decimal=decimal.Decimal, getcontext=decimal.getcontext, ROUND_HALF_UP=decimal.ROUND_HALF_UP, ROUND_HALF_EVEN=decimal.ROUND_HALF_EVEN),
    "fractions": SimpleNamespace(Fraction=fractions.Fraction),
    "bisect": SimpleNamespace(**{k: getattr(bisect, k) for k in ("bisect","bisect_left","bisect_right","insort","insort_left","insort_right")}),
}

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0:
        raise ImportError("Relative imports blocked in sandbox")
    top = name.split(".")[0]
    if top not in _PROXIES:
        raise ImportError(f"Module '{name}' is blocked in sandbox")
    return _PROXIES[top]

_SAFE_BUILTINS = {
    "__import__": _safe_import,
    "abs": abs, "all": all, "any": any, "ascii": ascii, "bin": bin, "bool": bool,
    "bytearray": bytearray, "bytes": bytes, "callable": callable, "chr": chr, "complex": complex,
    "dict": dict, "divmod": divmod, "enumerate": enumerate, "filter": filter, "float": float,
    "frozenset": frozenset, "hex": hex, "int": int, "isinstance": isinstance, "issubclass": issubclass,
    "iter": iter, "len": len, "list": list, "map": map, "max": max, "min": min, "next": next,
    "oct": oct, "ord": ord, "pow": pow, "print": print, "range": range, "repr": repr,
    "reversed": reversed, "round": round, "set": set, "slice": slice, "sorted": sorted,
    "str": str, "sum": sum, "tuple": tuple, "zip": zip,
    "Exception": Exception, "ValueError": ValueError, "TypeError": TypeError, "KeyError": KeyError,
    "IndexError": IndexError, "ZeroDivisionError": ZeroDivisionError, "RuntimeError": RuntimeError,
    "StopIteration": StopIteration, "AssertionError": AssertionError, "OverflowError": OverflowError,
    "ArithmeticError": ArithmeticError, "LookupError": LookupError, "ImportError": ImportError,
    "True": True, "False": False, "None": None,
}

raw = sys.stdin.readline()
if raw:
    req = json.loads(raw)
    out, err = io.StringIO(), io.StringIO()
    ok = True
    try:
        ns = {"__name__": "__main__", "__builtins__": dict(_SAFE_BUILTINS)}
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
    # Use bound reference to real json.dumps & sys.stdout outside user namespace
    sys.stdout.write(json.dumps({"ok": ok, "stdout": out.getvalue()[:16000], "stderr": err.getvalue()[:8000]}) + "\n")
    sys.stdout.flush()
"""


# ---- Windows OS Job Object Isolation (KILL_ON_JOB_CLOSE + ActiveProcessLimit=1 + ProcessMemoryLimit) ----
class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def _create_windows_job(mem_limit_mb: int = 512) -> Optional[int]:
    """Create a Windows Job Object enforcing memory cap, 1 active process, and kill-on-close."""
    if os.name != "nt":
        return None
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.SetInformationJobObject.restype = wintypes.BOOL
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        # KILL_ON_JOB_CLOSE (0x2000) | DIE_ON_UNHANDLED_EXCEPTION (0x0400) | ACTIVE_PROCESS (0x0008) | PROCESS_MEMORY (0x0100)
        info.BasicLimitInformation.LimitFlags = 0x2000 | 0x0400 | 0x0008 | 0x0100
        info.BasicLimitInformation.ActiveProcessLimit = 1
        info.ProcessMemoryLimit = mem_limit_mb * 1024 * 1024
        ok = k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
        if not ok:
            k32.CloseHandle(job)
            return None
        return int(job)
    except Exception:
        return None


def _assign_pid_to_job(job: Optional[int], pid: int) -> bool:
    if not job or os.name != "nt":
        return False
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL
        # PROCESS_SET_QUOTA (0x0100) | PROCESS_TERMINATE (0x0001)
        hproc = k32.OpenProcess(0x0100 | 0x0001, False, pid)
        if not hproc:
            return False
        try:
            return bool(k32.AssignProcessToJobObject(wintypes.HANDLE(job), hproc))
        finally:
            k32.CloseHandle(hproc)
    except Exception:
        return False


def _close_windows_job(job: Optional[int]) -> None:
    if job and os.name == "nt":
        try:
            ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle(wintypes.HANDLE(job))
        except Exception:
            pass


@dataclass
class SandboxResult:
    ok: bool
    stdout: str
    stderr: str
    elapsed_ms: float


class PersistentSandbox:
    """OS-isolated single-shot sandbox with a pre-warmed spare worker for low latency & zero state reuse."""

    def __init__(self, timeout_s: float = 5.0, mem_limit_mb: int = 512) -> None:
        self.timeout_s = timeout_s
        self.mem_limit_mb = mem_limit_mb
        self._spare: Optional[tuple[subprocess.Popen, Optional[int]]] = None
        self._lock = threading.Lock()
        self._closed = False
        atexit.register(self.close)
        self._prewarm_async()

    def _spawn_isolated(self) -> tuple[subprocess.Popen, Optional[int]]:
        job = _create_windows_job(mem_limit_mb=self.mem_limit_mb)
        if os.name == "nt" and not job:
            raise RuntimeError("Windows Job Object unavailable (fail-closed)")
        clean_env = {"SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows")}
        try:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-u", "-c", _SINGLE_SHOT_WORKER],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=clean_env,
            )
        except Exception:
            _close_windows_job(job)
            raise
        if os.name == "nt" and not _assign_pid_to_job(job, proc.pid):
            self._dispose(proc, job)
            raise RuntimeError("AssignProcessToJobObject failed (fail-closed)")
        return proc, job

    def _prewarm_async(self) -> None:
        def _bg() -> None:
            with self._lock:
                if self._closed or self._spare is not None:
                    return
                try:
                    self._spare = self._spawn_isolated()
                except Exception:
                    pass

        threading.Thread(target=_bg, daemon=True).start()

    @staticmethod
    def _dispose(proc: subprocess.Popen, job: Optional[int]) -> None:
        _close_windows_job(job)  # KILL_ON_JOB_CLOSE terminates entire process tree immediately
        try:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=1.0)
        except Exception:
            pass
        for pipe in (proc.stdin, proc.stdout):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass

    def close(self) -> None:
        with self._lock:
            self._closed = True
            sp = self._spare
            self._spare = None
        if sp is not None:
            self._dispose(sp[0], sp[1])

    def run(self, code: str) -> SandboxResult:
        t0 = time.perf_counter()
        if has_interactive_io(code):
            return SandboxResult(False, "", "Blocked interactive I/O in headless sandbox.", round((time.perf_counter() - t0) * 1000.0, 2))
        ast_err = validate_sandbox_ast(code)
        if ast_err:
            return SandboxResult(False, "", ast_err, round((time.perf_counter() - t0) * 1000.0, 2))

        try:
            with self._lock:
                if self._spare is not None and self._spare[0].poll() is None:
                    proc, job = self._spare
                    self._spare = None
                else:
                    if self._spare is not None:
                        self._dispose(self._spare[0], self._spare[1])
                        self._spare = None
                    proc, job = self._spawn_isolated()
        except Exception as exc:
            return SandboxResult(False, "", f"Sandbox init failed: {exc}", round((time.perf_counter() - t0) * 1000.0, 2))

        try:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps({"code": code}) + "\n")
            proc.stdin.flush()

            q: queue.Queue[Optional[str]] = queue.Queue(maxsize=1)

            def _read() -> None:
                try:
                    q.put(proc.stdout.readline(1 << 20))  # type: ignore[union-attr]
                except Exception:
                    q.put(None)

            threading.Thread(target=_read, daemon=True).start()
            try:
                line = q.get(timeout=self.timeout_s)
            except queue.Empty:
                return SandboxResult(
                    False,
                    "",
                    f"Timeout after {self.timeout_s}s (Job Object terminated)",
                    round((time.perf_counter() - t0) * 1000.0, 2),
                )
            if not line:
                return SandboxResult(
                    False,
                    "",
                    "Sandbox process exited (memory/process limit or crash)",
                    round((time.perf_counter() - t0) * 1000.0, 2),
                )
            data = json.loads(line)
            return SandboxResult(
                bool(data.get("ok")),
                str(data.get("stdout", "")).strip(),
                str(data.get("stderr", "")).strip(),
                round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except Exception as exc:
            return SandboxResult(False, "", f"Sandbox error: {exc}", round((time.perf_counter() - t0) * 1000.0, 2))
        finally:
            self._dispose(proc, job)
            if not self._closed:
                self._prewarm_async()
