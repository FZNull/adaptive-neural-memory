"""ANM-v2 (CEMA): Hybrid Router, Adaptive Reasoning, Deterministic Execution, and Persistent Memory.

Implements the complete revised architectural stack:
1. HybridRouter: deterministic rules + lightweight TF-IDF cosine classifier + DAG task planner.
2. ExecutionEngine: isolated Python subprocess acting as both compute offload and ground-truth verifier.
3. PersistentMemory: SQLite + FTS5 separating episodic reflections, procedural skills, semantic facts,
   and oracle-verified STaR offline training candidates (never conflating retrieval with weight learning).
4. ANMRuntime: Resident Shared Core + Dynamic LoRA Adapters + Compute-in-Place CPU Sparse Experts +
   Plan-Driven Async Prefetching + Adaptive Effort Escalation (FAST / NORMAL / DEEP).
"""

from __future__ import annotations

import atexit
import json
import math
import queue
import re
import sqlite3
import subprocess
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

import numpy as np

from anm.memory_manager import TieredMemoryManager
from anm.quant import LoRAAdapter, QuantizedMatrix

EffortLevel = Literal["FAST", "NORMAL", "DEEP"]
Domain = Literal["general", "code", "math", "data", "systems", "reasoning"]


@dataclass
class RouteStep:
    step_id: int
    domain: Domain
    use_execution_engine: bool
    description: str


@dataclass
class RoutePlan:
    primary_domain: Domain
    effort: EffortLevel
    confidence: float
    method: Literal["rule", "classifier", "planner"]
    steps: list[RouteStep]
    routing_latency_ms: float


class HybridRouter:
    """3-stage cascade router: O(1) rules -> lightweight TF-IDF cosine -> multi-step DAG planner."""

    DOMAIN_CORPUS: dict[Domain, str] = {
        "code": "python script function debug refactor algorithm unittest api class async bug test",
        "math": "equation integral matrix derivative prime fibonacci probability optimize solve algebra sum",
        "data": "csv json table statistics mean median variance filter aggregate dataframe sql query",
        "systems": "linux windows memory pcie vram nvme disk cpu process network benchmark latency",
        "reasoning": "compare analyze tradeoff architecture design proof hypothesis evaluate verify plan",
        "general": "explain summarize translate define hello overview list concept",
    }

    RULE_PATTERNS: list[tuple[re.Pattern[str], Domain, bool]] = [
        (re.compile(r"\b(def |import |python|script|unittest|codigo|refactor)\b", re.I), "code", True),
        (re.compile(r"\b(csv|json|sql|tabla|dataset|estadistica|mean|median|mediana|varianza|aggregate)\b", re.I), "data", True),
        (re.compile(r"\b(solve|ecuacion|matriz|matrix|prime|primos|fibonacci|integral|determinant)\b", re.I), "math", True),
        (re.compile(r"\b(vram|pcie|nvme|ddr4|cpu|gpu|memoria|latencia|kernel|sistema)\b", re.I), "systems", False),
    ]

    MULTI_STEP_RE = re.compile(
        r"\b(y luego|and then|and also|verificar|verify|optimiza y prueba|compara y diseña|paso a paso)\b",
        re.I,
    )

    def __init__(self) -> None:
        self._idf, self._centroids = self._build_index()

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-zA-Záéíóúñ0-9_]+", text.lower())

    def _build_index(self) -> tuple[dict[str, float], dict[Domain, dict[str, float]]]:
        docs = {d: self._tokenize(txt) for d, txt in self.DOMAIN_CORPUS.items()}
        n_docs = len(docs)
        df: Counter[str] = Counter()
        for toks in docs.values():
            for t in set(toks):
                df[t] += 1
        idf = {t: math.log((n_docs + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        centroids: dict[Domain, dict[str, float]] = {}
        for d, toks in docs.items():
            tf = Counter(toks)
            vec = {t: (cnt / len(toks)) * idf[t] for t, cnt in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            centroids[d] = {t: v / norm for t, v in vec.items()}
        return idf, centroids

    def _classify(self, query: str) -> tuple[Domain, float, float]:
        toks = self._tokenize(query)
        if not toks:
            return "general", 0.5, 0.0
        tf = Counter(toks)
        qvec = {t: (cnt / len(toks)) * self._idf.get(t, 1.0) for t, cnt in tf.items() if t in self._idf}
        norm = math.sqrt(sum(v * v for v in qvec.values()))
        if norm == 0.0:
            return "general", 0.35, 0.0
        qvec = {t: v / norm for t, v in qvec.items()}
        scores = {
            d: sum(qvec.get(t, 0.0) * w for t, w in cvec.items())
            for d, cvec in self._centroids.items()
        }
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        best_d, best_s = ranked[0]
        second_s = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = best_s - second_s
        return best_d, best_s, margin

    def route(self, query: str) -> RoutePlan:
        t0 = time.perf_counter()
        matched_domains: list[tuple[Domain, bool]] = []
        for pat, dom, needs_exec in self.RULE_PATTERNS:
            if pat.search(query):
                matched_domains.append((dom, needs_exec))

        is_multi = bool(self.MULTI_STEP_RE.search(query)) or len(query) > 180
        cls_domain, cls_score, margin = self._classify(query)

        if matched_domains and not is_multi:
            # First matching specific domain (ordered: code > data > math > systems) avoids over-escalation
            dom, needs_exec = matched_domains[0]
            effort: EffortLevel = "NORMAL" if needs_exec else "FAST"
            steps = [RouteStep(1, dom, needs_exec, f"Single-step {dom} resolution")]
            return RoutePlan(dom, effort, 0.92, "rule", steps, (time.perf_counter() - t0) * 1000.0)

        if is_multi:
            # Build explicit DAG so plan-driven prefetching knows step k+1 before step k finishes
            step_domains: list[tuple[Domain, bool]] = list(dict.fromkeys(matched_domains))
            if not step_domains:
                step_domains = [(cls_domain, cls_domain in ("code", "math", "data"))]
            if all(d != "reasoning" for d, _ in step_domains):
                step_domains.append(("reasoning", False))
            steps = [
                RouteStep(i + 1, d, ex, f"DAG step {i + 1}: {d}")
                for i, (d, ex) in enumerate(step_domains)
            ]
            return RoutePlan(
                primary_domain=step_domains[0][0],
                effort="DEEP",
                confidence=round(max(0.65, min(0.95, cls_score + 0.3)), 3),
                method="planner",
                steps=steps,
                routing_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        effort = "FAST" if (cls_domain == "general" and margin >= 0.1) else "NORMAL"
        needs_exec = cls_domain in ("code", "math", "data")
        steps = [RouteStep(1, cls_domain, needs_exec, f"Classified {cls_domain} resolution")]
        return RoutePlan(
            primary_domain=cls_domain,
            effort=effort,
            confidence=round(max(0.4, min(0.95, cls_score + margin)), 3),
            method="classifier",
            steps=steps,
            routing_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


@dataclass
class ExecutionResult:
    ok: bool
    stdout: str
    stderr: str
    returncode: int
    elapsed_ms: float


_PERSISTENT_WORKER_CODE = r"""
import contextlib, io, json, sys, traceback
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    req = json.loads(raw)
    out, err = io.StringIO(), io.StringIO()
    ok = True
    try:
        ns = {"__name__": "__main__"}
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            exec(compile(req["code"], "<anm_oracle>", "exec"), ns, ns)
    except BaseException:
        ok = False
        traceback.print_exc(file=err)
    sys.stdout.write(json.dumps({"ok": ok, "stdout": out.getvalue(), "stderr": err.getvalue()}) + "\n")
    sys.stdout.flush()
"""


class ExecutionEngine:
    """Isolated deterministic Python execution engine & verification oracle.

    Uses a persistent sandboxed Python worker subprocess (~1-3 ms/call instead of ~90 ms cold spawn)
    with hard per-call timeouts and automatic kill+respawn on hangs or worker crashes.
    """

    def __init__(self, timeout_s: float = 5.0, persistent: bool = True) -> None:
        self.timeout_s = timeout_s
        self.persistent = persistent
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        atexit.register(self.close)

    def _ensure_worker(self) -> subprocess.Popen:
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                [sys.executable, "-I", "-u", "-c", _PERSISTENT_WORKER_CODE],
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

    def _run_oneshot(self, code: str) -> ExecutionResult:
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", code],
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return ExecutionResult(
                ok=(proc.returncode == 0),
                stdout=proc.stdout.strip(),
                stderr=proc.stderr.strip(),
                returncode=proc.returncode,
                elapsed_ms=dt_ms,
            )
        except subprocess.TimeoutExpired as exc:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return ExecutionResult(
                ok=False,
                stdout="",
                stderr=f"Timeout after {self.timeout_s}s: {exc}",
                returncode=-1,
                elapsed_ms=dt_ms,
            )

    def run_python(self, code: str) -> ExecutionResult:
        if not self.persistent:
            return self._run_oneshot(code)
        t0 = time.perf_counter()
        with self._lock:
            proc = self._ensure_worker()
            assert proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write(json.dumps({"code": code}) + "\n")
                proc.stdin.flush()
            except Exception:
                self.close()
                return self._run_oneshot(code)

            q: queue.Queue[Optional[str]] = queue.Queue(maxsize=1)

            def _reader() -> None:
                try:
                    q.put(proc.stdout.readline())  # type: ignore[union-attr]
                except Exception:
                    q.put(None)

            th = threading.Thread(target=_reader, daemon=True)
            th.start()
            try:
                line = q.get(timeout=self.timeout_s)
            except queue.Empty:
                self.close()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                return ExecutionResult(
                    ok=False,
                    stdout="",
                    stderr=f"Timeout after {self.timeout_s}s (worker terminated and reset)",
                    returncode=-1,
                    elapsed_ms=dt_ms,
                )

            dt_ms = (time.perf_counter() - t0) * 1000.0
            if not line:
                self.close()
                return ExecutionResult(
                    ok=False,
                    stdout="",
                    stderr="Worker exited unexpectedly during execution",
                    returncode=-1,
                    elapsed_ms=dt_ms,
                )
            try:
                resp = json.loads(line)
            except json.JSONDecodeError:
                self.close()
                return self._run_oneshot(code)
            ok = bool(resp.get("ok", False))
            return ExecutionResult(
                ok=ok,
                stdout=str(resp.get("stdout", "")).strip(),
                stderr=str(resp.get("stderr", "")).strip(),
                returncode=0 if ok else 1,
                elapsed_ms=dt_ms,
            )


class PersistentMemory:
    """SQLite + FTS5 stratified external memory (retrieval & procedural skills, NOT weight training)."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS procedural_skills (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                domain TEXT NOT NULL,
                title TEXT NOT NULL,
                code TEXT NOT NULL,
                verified INTEGER NOT NULL DEFAULT 1,
                uses INTEGER NOT NULL DEFAULT 0,
                created_ts REAL NOT NULL
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS skills_fts USING fts5(
                title, domain, code, content='procedural_skills', content_rowid='id'
            );
            CREATE TRIGGER IF NOT EXISTS skills_ai AFTER INSERT ON procedural_skills BEGIN
                INSERT INTO skills_fts(rowid, title, domain, code) VALUES (new.id, new.title, new.domain, new.code);
            END;

            CREATE TABLE IF NOT EXISTS episodic_reflections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                domain TEXT NOT NULL,
                query_sig TEXT NOT NULL,
                error_summary TEXT NOT NULL,
                verified_fix TEXT NOT NULL,
                created_ts REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS star_candidates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                domain TEXT NOT NULL,
                prompt TEXT NOT NULL,
                solution_trace TEXT NOT NULL,
                oracle_passed INTEGER NOT NULL,
                created_ts REAL NOT NULL
            );
            """
        )
        self.conn.commit()

    def save_skill(self, domain: str, title: str, code: str, verified: bool = True) -> int:
        cur = self.conn.execute(
            "INSERT INTO procedural_skills(domain, title, code, verified, created_ts) VALUES (?, ?, ?, ?, ?)",
            (domain, title, code, int(verified), time.time()),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def search_skills(self, query: str, limit: int = 3) -> list[dict]:
        tokens = re.findall(r"[a-zA-Z0-9_]{3,}", query.lower())
        if not tokens:
            return []
        fts_query = " OR ".join(tokens[:6])
        rows = self.conn.execute(
            """
            SELECT p.id, p.domain, p.title, p.code, p.verified, p.uses
            FROM skills_fts f
            JOIN procedural_skills p ON p.id = f.rowid
            WHERE skills_fts MATCH ? AND p.verified = 1
            ORDER BY rank LIMIT ?
            """,
            (fts_query, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def record_reflection(self, domain: str, query_sig: str, error_summary: str, verified_fix: str) -> None:
        self.conn.execute(
            "INSERT INTO episodic_reflections(domain, query_sig, error_summary, verified_fix, created_ts) VALUES (?, ?, ?, ?, ?)",
            (domain, query_sig, error_summary, verified_fix, time.time()),
        )
        self.conn.commit()

    def record_star_candidate(self, domain: str, prompt: str, trace: str, oracle_passed: bool) -> None:
        # Only oracle-verified traces can ever qualify for offline STaR/QLoRA adaptation
        if not oracle_passed:
            return
        self.conn.execute(
            "INSERT INTO star_candidates(domain, prompt, solution_trace, oracle_passed, created_ts) VALUES (?, ?, ?, 1, ?)",
            (domain, prompt, trace, time.time()),
        )
        self.conn.commit()

    def star_ready_counts(self) -> dict[str, int]:
        rows = self.conn.execute(
            "SELECT domain, COUNT(*) AS n FROM star_candidates WHERE oracle_passed = 1 GROUP BY domain"
        ).fetchall()
        return {r["domain"]: int(r["n"]) for r in rows}

    def close(self) -> None:
        self.conn.close()


@dataclass
class TaskStepTrace:
    step_id: int
    domain: Domain
    shard_id: str
    load_ms: float
    compute_ms: float
    oracle_ms: float
    verified: bool
    escalated: bool


@dataclass
class TaskExecutionReport:
    query: str
    plan: RoutePlan
    steps: list[TaskStepTrace]
    total_ms: float
    ttft_ms: float
    tokens_generated: int
    tps: float
    verified_success: bool


class ANMRuntime:
    """Executes ANM-v2 (CEMA) pipeline over real 3-tier memory shards, LoRAs, and execution oracle."""

    def __init__(
        self,
        mem: TieredMemoryManager,
        core_shard_id: str,
        lora_map: dict[Domain, str],
        moe_expert_ids: list[str],
        memory_db: PersistentMemory,
        use_plan_prefetch: bool = True,
    ) -> None:
        self.mem = mem
        self.core_shard_id = core_shard_id
        self.lora_map = lora_map
        self.moe_expert_ids = moe_expert_ids
        self.memory_db = memory_db
        self.use_plan_prefetch = use_plan_prefetch
        self.router = HybridRouter()
        self.executor = ExecutionEngine()
        self._parsed_core: Optional[QuantizedMatrix] = None
        self._parsed_loras: dict[str, LoRAAdapter] = {}
        self._parsed_experts: dict[str, QuantizedMatrix] = {}

    def _get_core(self) -> tuple[QuantizedMatrix, float]:
        entry, load_ms = self.mem.ensure_resident(self.core_shard_id, target="VRAM")
        if self._parsed_core is None:
            self._parsed_core = QuantizedMatrix.from_bytes(entry.ram_bytes, verify_crc=False)
        return self._parsed_core, load_ms

    def _get_lora(self, shard_id: str) -> tuple[LoRAAdapter, float]:
        entry, load_ms = self.mem.ensure_resident(shard_id, target="VRAM")
        if shard_id not in self._parsed_loras:
            self._parsed_loras[shard_id] = LoRAAdapter.from_bytes(shard_id, entry.ram_bytes, verify_crc=False)
        return self._parsed_loras[shard_id], load_ms

    def _get_cpu_expert(self, shard_id: str) -> tuple[QuantizedMatrix, float]:
        # Compute-in-Place (Fiddler / KTransformers rule): stage to RAM only, zero PCIe weight transfer!
        entry, load_ms = self.mem.ensure_resident(shard_id, target="RAM")
        if shard_id not in self._parsed_experts:
            self._parsed_experts[shard_id] = QuantizedMatrix.from_bytes(entry.ram_bytes, verify_crc=False)
        return self._parsed_experts[shard_id], load_ms

    @staticmethod
    def _matches_expected(actual: str, expected: Optional[str]) -> bool:
        if expected is None:
            return True
        if actual.strip() == expected.strip():
            return True
        try:
            return math.isclose(float(actual.strip()), float(expected.strip()), rel_tol=1e-6, abs_tol=1e-6)
        except ValueError:
            return False

    def run_task(
        self,
        query: str,
        tokens_per_step: int = 24,
        oracle_code: Optional[str] = None,
        expected_stdout: Optional[str] = None,
        simulate_initial_error: bool = False,
    ) -> TaskExecutionReport:
        t_start = time.perf_counter()
        plan = self.router.route(query)
        core_mat, core_load_ms = self._get_core()

        traces: list[TaskStepTrace] = []
        ttft_ms = 0.0
        total_tokens = 0
        all_verified = True
        rng = np.random.default_rng(abs(hash(query)) % (2**31))
        x = rng.standard_normal(core_mat.cols).astype(np.float32)

        for idx, step in enumerate(plan.steps):
            lora_id = self.lora_map.get(step.domain, self.lora_map["general"])
            lora, lora_load_ms = self._get_lora(lora_id)

            # Plan-driven deterministic prefetch of NEXT step's LoRA while THIS step executes!
            if self.use_plan_prefetch and idx + 1 < len(plan.steps):
                next_dom = plan.steps[idx + 1].domain
                next_lora = self.lora_map.get(next_dom, self.lora_map["general"])
                if next_lora != lora_id:
                    self.mem.prefetch_async(next_lora, target="VRAM")

            # Real quantized base + LoRA forward passes for tokens_per_step tokens
            t_comp0 = time.perf_counter()
            y = np.zeros(core_mat.rows, dtype=np.float32)
            for tok in range(tokens_per_step):
                y = core_mat.matvec(x) + lora.apply(x)
                # Feed normalized activation back for next autoregressive step
                norm = float(np.linalg.norm(y)) or 1.0
                x = np.resize(y / norm, core_mat.cols)
                if idx == 0 and tok == 0:
                    ttft_ms = (time.perf_counter() - t_start) * 1000.0
            comp_ms = (time.perf_counter() - t_comp0) * 1000.0
            total_tokens += tokens_per_step

            # Deterministic Execution Engine & Adaptive Escalation on verification failure
            oracle_ms = 0.0
            verified = True
            escalated = False
            if step.use_execution_engine and oracle_code is not None:
                if simulate_initial_error:
                    # Simulate first-pass bug detected by oracle -> escalate to DEEP + CPU sparse expert + reflection
                    bad_res = self.executor.run_python("raise ValueError('simulated_first_pass_error')")
                    oracle_ms += bad_res.elapsed_ms
                    escalated = True
                    # Compute-in-Place sparse expert escalation on CPU RAM (never pushed over PCIe!)
                    exp_id = self.moe_expert_ids[idx % len(self.moe_expert_ids)]
                    exp_mat, exp_load_ms = self._get_cpu_expert(exp_id)
                    lora_load_ms += exp_load_ms
                    t_e0 = time.perf_counter()
                    _ = exp_mat.matvec(np.resize(x, exp_mat.cols))
                    comp_ms += (time.perf_counter() - t_e0) * 1000.0
                    # Second verified pass
                    res = self.executor.run_python(oracle_code)
                    oracle_ms += res.elapsed_ms
                    verified = res.ok and self._matches_expected(res.stdout, expected_stdout)
                    if verified:
                        self.memory_db.record_reflection(
                            step.domain, query[:80], bad_res.stderr[:120], oracle_code[:200]
                        )
                else:
                    res = self.executor.run_python(oracle_code)
                    oracle_ms += res.elapsed_ms
                    verified = res.ok and self._matches_expected(res.stdout, expected_stdout)

                if verified:
                    self.memory_db.save_skill(step.domain, query[:60], oracle_code, verified=True)
                    self.memory_db.record_star_candidate(step.domain, query, oracle_code, oracle_passed=True)
            all_verified = all_verified and verified
            traces.append(
                TaskStepTrace(
                    step_id=step.step_id,
                    domain=step.domain,
                    shard_id=lora_id,
                    load_ms=round(lora_load_ms + (core_load_ms if idx == 0 else 0.0), 3),
                    compute_ms=round(comp_ms, 3),
                    oracle_ms=round(oracle_ms, 3),
                    verified=verified,
                    escalated=escalated,
                )
            )

        total_ms = (time.perf_counter() - t_start) * 1000.0
        return TaskExecutionReport(
            query=query,
            plan=plan,
            steps=traces,
            total_ms=round(total_ms, 2),
            ttft_ms=round(ttft_ms, 2),
            tokens_generated=total_tokens,
            tps=round(total_tokens / max(total_ms / 1000.0, 1e-6), 2),
            verified_success=all_verified,
        )
