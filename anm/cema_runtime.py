"""ANM-v3 (CEMA Production Runtime): Two-Lane Orchestrator + GBNF Structured Code Emitter
+ 1-Token Semantic Router + Selective Dimensional Dual-Audit + Anti-Poison STaR Gate.

Incorporates all 5 architectural changes from Phase 3 empirical findings:
1. Two lanes on llama.cpp: Fast Lane (7B Q4_K_M @ ~53 tok/s) + Deep Escalation Lane (30B-A3B MoE @ ~29 tok/s).
2. GBNF JSON Schema (`response_format`) eliminates markdown/prose truncation before Python code blocks.
3. Selective dual-audit runs ONLY on dimensional/physical/financial risk tasks, repaired runs, or STaR export.
4. 100% of VRAM/RAM/KV-cache/LoRA management delegated natively to llama-server.
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from typing import Any, Optional

from anm.engine import Domain, ExecutionEngine, PersistentMemory
from anm.llm_backend import LlamaServerBackend
from experiments.phase2_agent import SHARED_CORE_PREFIX, SPECIALIST_DIRECTIVES, extract_python_code
from experiments.phase3_benchmark import Core1TokenRouter

# Native GBNF-compiled JSON Schema enforced by llama-server: guarantees valid JSON with executable code.
STRUCTURED_CODE_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "anm_python_solution",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "unit_or_edge_check": {
                    "type": "string",
                    "description": "One concise sentence checking units (bits/8->bytes, GB, 1/s) or edge cases.",
                },
                "python_code": {
                    "type": "string",
                    "description": "Self-contained Python 3 stdlib code printing ONLY the final answer on the last line.",
                },
            },
            "required": ["unit_or_edge_check", "python_code"],
            "additionalProperties": False,
        },
    },
}

HIGH_RISK_AUDIT_RE = re.compile(
    r"\b(gb/s|mb/s|bits|bytes|bandwidth|throughput|efficiency|roofline|kv cache|vram|pcie|tax|discount|revenue|pearson|correlation)\b",
    re.I,
)

# High-precision deterministic routing rules (<0.1 ms) checked BEFORE falling back to 1-token LLM router.
# Directly fixes the 5 Phase 5 misroutes (HO_KV_02, HO_PC_01, HO_PC_02, DH_D3_exact, DH_P1).
SYSTEMS_FAST_RE = re.compile(
    r"\b(kv\s*cache|roofline|pcie|vram|gb/s|mb/s|bits\s+per\s+weight|bpw|dequant|lru\s+cache|lfu\s+cache|cache\s+misses|nvme|active\s+parameters|decode\s+throughput|tokens/sec)\b",
    re.I,
)
DATA_FAST_RE = re.compile(
    r"\b(csv|json|pearson|correlation\s+coefficient|net\s+revenue|latency_ms|refunded|discount|arithmetic\s+mean|dataframe|orders)\b",
    re.I,
)
CODE_FAST_RE = re.compile(
    r"\b(longest\s+contiguous\s+subarray|dynamic\s+programming|minimum\s+(?:number\s+of\s+)?coins|merge.*intervals|half-open\s+intervals|dijkstra|shortest\s+path|directed\s+weighted\s+graph|write\s+a\s+python\s+algorithm)\b",
    re.I,
)
MATH_FAST_RE = re.compile(
    r"\b(prime\s+numbers|mod\s+\d+|divisible\s+by|digit\s+sum|fibonacci|modulo|factorial)\b",
    re.I,
)


def detect_composite_domains(problem: str) -> list[Domain]:
    """Detect cross-domain tasks that need sequential Multi-LoRA DAG execution (e.g. data -> systems)."""
    has_data = bool(DATA_FAST_RE.search(problem))
    has_sys = bool(SYSTEMS_FAST_RE.search(problem))
    if has_data and has_sys:
        return ["data", "systems"]
    return []


class HybridFastSemanticRouter:
    """2-stage router: O(1) high-precision domain rules (<0.1 ms) -> 1-token VRAM LLM fallback."""

    def __init__(self, llm: LlamaServerBackend, base_lora_spec: Optional[list[dict]] = None) -> None:
        self.llm = llm
        self.semantic = Core1TokenRouter(llm)
        self.base_lora_spec = base_lora_spec

    def route(self, query: str) -> tuple[Domain, float]:
        t0 = time.perf_counter()
        # Check unambiguous single-domain triggers first (zero GPU/HTTP overhead!)
        is_sys = bool(SYSTEMS_FAST_RE.search(query))
        is_data = bool(DATA_FAST_RE.search(query))
        is_code = bool(CODE_FAST_RE.search(query))
        is_math = bool(MATH_FAST_RE.search(query))

        if is_sys and not is_data:
            return "systems", round((time.perf_counter() - t0) * 1000.0, 2)
        if is_data and not is_sys:
            return "data", round((time.perf_counter() - t0) * 1000.0, 2)
        if is_code and not is_sys and not is_data:
            return "code", round((time.perf_counter() - t0) * 1000.0, 2)
        if is_math and not is_code and not is_data and not is_sys:
            return "math", round((time.perf_counter() - t0) * 1000.0, 2)
        # Drop to clean base weights ONLY when actually falling back to the 1-token LLM router
        if self.base_lora_spec is not None:
            self.llm.set_lora_adapters(self.base_lora_spec)
        return self.semantic.route(query)


def is_high_uncertainty(
    min_logprob: Optional[float],
    mean_logprob: Optional[float],
    min_thresh: float = -2.4,
    mean_thresh: float = -0.065,
) -> bool:
    """Epistemic uncertainty trigger derived directly from token log-probabilities (0 ms extra latency).

    Threshold `mean_thresh=-0.065` is empirically calibrated from Phase 8 Exp 8.2b/8.4:
    correct code generations clustered in [-0.051, -0.015] while silent logic bugs fell in [-0.313, -0.080].
    """
    if min_logprob is not None and min_logprob < min_thresh:
        return True
    if mean_logprob is not None and mean_logprob < mean_thresh:
        return True
    return False


# Exact system prompts used during Phase 4 & 5 STaR QLoRA training.
# Must match at inference time whenever a trained domain LoRA is active to avoid prompt-distribution shift.
LORA_TRAINED_SYS_PROMPTS: dict[Domain, str] = {
    "systems": (
        "You are ANM-v2, a precise local technical intelligence engine. "
        "Active Specialist: SYSTEMS & ROOFLINE ENGINEERING. "
        "Write concise, exact Python 3 stdlib code verifying all units (bits/8->bytes, GB, 1/s, KV cache in VRAM) "
        "inside a single ```python``` block printing ONLY the final answer on the last line."
    ),
    "code": (
        "You are ANM-v2, a precise local technical intelligence engine. "
        "Active Specialist: CODING & ALGORITHMS. Write clean, exact Python 3 stdlib code "
        "inside a single ```python``` block printing ONLY the final answer on the last line."
    ),
    "data": (
        "You are ANM-v2, a precise local technical intelligence engine. "
        "Active Specialist: DATA & STATISTICS. Parse CSV/JSON or compute exact statistics with Python 3 stdlib "
        "inside a single ```python``` block printing ONLY the final answer on the last line."
    ),
}


def needs_selective_audit(
    domain: Domain,
    problem: str,
    primary_attempts: int,
    force_audit: bool = False,
    has_domain_lora: bool = False,
    uncertain: bool = False,
) -> bool:
    """Decide whether a task warrants an independent second-pass audit script.

    Policy (ANM-v6):
    - Always audit if `force_audit` or Pass 1 required error recovery (`primary_attempts > 1`).
    - When a promoted domain LoRA succeeds cleanly on Attempt 1 and passes invariants, skip
      overwriting it with a weaker Base auditor UNLESS mathematical uncertainty (`logprobs`) is high.
    - Otherwise (no specialist LoRA), audit `systems`, high-uncertainty generations, or high-risk prompts.
    """
    if force_audit:
        return True
    if primary_attempts > 1:
        return True
    if has_domain_lora:
        return False
    if uncertain:
        return True
    if domain == "systems":
        return True
    return bool(HIGH_RISK_AUDIT_RE.search(problem))


def parse_structured_code(raw_text: str) -> tuple[str, Optional[str]]:
    """Extract (unit_check, python_code) from JSON, closed ```python``` block, or unclosed fence fallback."""
    try:
        obj = json.loads(raw_text)
        if isinstance(obj, dict) and isinstance(obj.get("python_code"), str):
            return str(obj.get("unit_or_edge_check", "")), obj["python_code"].strip()
    except json.JSONDecodeError:
        pass
    code = extract_python_code(raw_text)
    if code:
        return "", code
    # Fallback for unclosed ```python fence or bare Python script
    m = re.search(r"```(?:python|py)?\s*\n(.*)", raw_text, re.S | re.I)
    if m:
        return "", m.group(1).strip()
    if "print(" in raw_text and ("=" in raw_text or "import " in raw_text or "def " in raw_text):
        return "", raw_text.strip()
    return "", None


def values_agree(a: str, b: str) -> bool:
    if not a or not b:
        return False
    sa, sb = a.strip().replace(",", ""), b.strip().replace(",", "")
    if sa == sb:
        return True
    try:
        return math.isclose(float(sa), float(sb), rel_tol=1e-3, abs_tol=0.05)
    except ValueError:
        return False


def check_output_invariants(problem: str, code: str, answer: str) -> Optional[str]:
    """Fast O(1) deterministic sanity & prompt-term coverage check.

    Returns an error explanation string if an invariant is violated, else None.
    Catches silent physical/dimensional omissions (like dropping KV cache in S1_roofline_math).
    """
    if not answer:
        return "Empty answer."
    p_low = problem.lower()
    try:
        val = float(answer.strip().replace(",", ""))
    except ValueError:
        return None  # Non-numeric answers skip numeric range checks

    if "pearson" in p_low or "correlation coefficient" in p_low:
        if not (-1.0001 <= val <= 1.0001):
            return f"Pearson correlation r={val} violates mathematical bound [-1, 1]."
    if ("tokens/sec" in p_low or "decode throughput" in p_low) and ("vram" in p_low or "ram" in p_low):
        if not (0.001 <= val <= 1000.0):
            return f"Local LLM decode throughput {val} tok/s violates physical sanity range [0.001, 1000]."
        # Verify KV cache number mentioned in prompt is actually used in the Python script
        m_kv = re.search(r"(\d+(?:\.\d+)?)\s*gb\s+kv\s+cache", p_low)
        if m_kv and m_kv.group(1) not in code:
            return f"Prompt specifies '{m_kv.group(1)} GB KV cache' but script omits '{m_kv.group(1)}' from calculation."
    if "cache misses" in p_low or "shortest path" in p_low or "minimum number" in p_low:
        if val < 0:
            return f"Count/distance {val} cannot be negative."
    return None


@dataclass
class CemaTaskResult:
    pid: str
    lane_used: str
    routed_domain: str
    route_ms: float
    audited: bool
    dual_agreed: bool
    reconciled: bool
    escalated_to_deep_lane: bool
    admitted_to_star: bool
    ans_primary: str
    ans_audit: str
    final_answer: str
    attempts_primary: int
    total_wall_ms: float
    total_predicted_tokens: int
    avg_decode_tps: float
    winning_code: str
    min_logprob: Optional[float] = None
    mean_logprob: Optional[float] = None
    uncertain: bool = False


class CemaOrchestrator:
    """ANM-v6 cognitive runtime: Fast Lane + Uncertainty Cascade + GraphMemory 1-Shot + Deep Lane."""

    def __init__(
        self,
        fast_llm: LlamaServerBackend,
        memory: PersistentMemory,
        deep_llm: Optional[LlamaServerBackend] = None,
        max_repairs: int = 2,
        lora_domain_ids: Optional[dict[Domain, int]] = None,
        graph_memory: Any = None,
        use_logprob_gate: bool = False,
        enable_thinking: Optional[bool] = None,
    ) -> None:
        self.fast_llm = fast_llm
        self.deep_llm = deep_llm
        self.memory = memory
        self.lora_domain_ids = lora_domain_ids or {}
        self.router = HybridFastSemanticRouter(fast_llm, base_lora_spec=self._base_lora_spec())
        self.executor = ExecutionEngine(timeout_s=6.0, persistent=True)
        self.max_repairs = max_repairs
        self.graph_memory = graph_memory
        self.use_logprob_gate = use_logprob_gate
        self.enable_thinking = enable_thinking

    def _base_lora_spec(self) -> Optional[list[dict]]:
        if not self.lora_domain_ids:
            return None
        return [{"id": aid, "scale": 0.0} for aid in sorted(set(self.lora_domain_ids.values()))]

    def _lora_spec(self, domain: Domain) -> Optional[list[dict]]:
        if not self.lora_domain_ids:
            return None
        tid = self.lora_domain_ids.get(domain)
        return [{"id": aid, "scale": 1.0 if aid == tid else 0.0} for aid in sorted(set(self.lora_domain_ids.values()))]

    def _run_structured_pass(
        self,
        llm: LlamaServerBackend,
        messages: list[dict[str, str]],
        max_repairs: int,
        lora: Optional[list[dict]] = None,
        domain: Optional[str] = None,
    ) -> tuple[str, str, int, int, list[float], Optional[float], Optional[float]]:
        """Execute direct zero-prose Python code generation at full GPU speed with traceback repair."""
        pred_tokens = 0
        tps_list: list[float] = []
        last_code = ""
        attempts = 0
        last_min_lp: Optional[float] = None
        last_mean_lp: Optional[float] = None

        for attempt in range(1, max_repairs + 2):
            attempts = attempt
            # Attempt 1 uses the domain LoRA prior; multi-turn traceback repairs drop to Base (`scale=0`),
            # since 1-shot domain LoRAs are not fine-tuned for multi-turn error-correction dialogues.
            step_lora = self._base_lora_spec() if (attempt > 1 and lora is not None) else lora
            res = llm.chat_complete(
                messages,
                max_tokens=800,
                temperature=0.0 if attempt == 1 else 0.1,
                cache_prompt=True,
                lora=step_lora,
                logprobs=self.use_logprob_gate,
                enable_thinking=self.enable_thinking,
            )
            pred_tokens += res.predicted_tokens
            if res.decode_tps > 0:
                tps_list.append(res.decode_tps)
            last_min_lp = res.min_logprob
            last_mean_lp = res.mean_logprob

            _check, code = parse_structured_code(res.text)
            if code:
                last_code = code
                ex = self.executor.run_python(code)
                if ex.ok and ex.stdout:
                    lines = [ln.strip() for ln in ex.stdout.splitlines() if ln.strip()]
                    if lines:
                        cand = lines[-1]
                        inv_err = check_output_invariants(messages[1]["content"], code, cand)
                        if inv_err is None:
                            return cand, code, attempts, pred_tokens, tps_list, last_min_lp, last_mean_lp
                        err = f"Invariant check failed: {inv_err}"
                    else:
                        err = "Script printed empty stdout."
                else:
                    err = ex.stderr or "Script printed empty stdout."
            else:
                err = "Missing executable ```python``` block."

            hint_block = ""
            if attempt == 1 and self.graph_memory is not None:
                g_hint = self.graph_memory.format_1shot_hint(messages[1]["content"], domain=domain)
                if g_hint:
                    hint_block = f"\n{g_hint}\n"

            messages.append({"role": "assistant", "content": res.text})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Execution Oracle error: {err[:500]}{hint_block}\n"
                        "Output ONLY a corrected ```python``` block (no prose) that runs cleanly and prints ONLY the final answer."
                    ),
                }
            )
        return "", last_code, attempts, pred_tokens, tps_list, last_min_lp, last_mean_lp

    def _solve_on_lane(
        self,
        llm: LlamaServerBackend,
        domain: Domain,
        problem: str,
        force_audit: bool,
        lora: Optional[list[dict]] = None,
    ) -> tuple[str, str, str, str, int, bool, bool, bool, int, list[float], Optional[float], Optional[float], bool]:
        has_dom_lora = bool(lora and domain in self.lora_domain_ids and any(x.get("scale", 0) > 0 for x in lora))
        if has_dom_lora and domain in LORA_TRAINED_SYS_PROMPTS:
            # Match exact training prompt distribution of the active specialist LoRA
            sys_p1 = LORA_TRAINED_SYS_PROMPTS[domain]
        else:
            sys_p1 = (
                f"{SHARED_CORE_PREFIX}\n{SPECIALIST_DIRECTIVES[domain]}\n"
                "Output ONLY a single ```python ... ``` block with NO prose before or after. "
                "Use Python 3 stdlib only, verify units explicitly in comments, and print ONLY the final answer on the last line."
            )
        m1 = [{"role": "system", "content": sys_p1}, {"role": "user", "content": problem}]
        ans1, code1, att1, tok1, tps1, min_lp, mean_lp = self._run_structured_pass(
            llm, m1, max_repairs=self.max_repairs, lora=lora, domain=domain
        )

        total_tok = tok1
        all_tps = list(tps1)
        uncertain = self.use_logprob_gate and is_high_uncertainty(min_lp, mean_lp)
        run_audit = needs_selective_audit(
            domain, problem, att1, force_audit=force_audit, has_domain_lora=has_dom_lora, uncertain=uncertain
        )

        if not run_audit:
            return ans1, "", ans1, code1, att1, False, bool(ans1), False, total_tok, all_tps, min_lp, mean_lp, uncertain

        # Independent audit runs on the frozen Base model (`scale=0`) to avoid correlated LoRA bias
        audit_lora = self._base_lora_spec() if lora is not None else None
        sys_audit = (
            f"{SHARED_CORE_PREFIX}\n"
            "Active Specialist: INDEPENDENT DIMENSIONAL AUDITOR. Verify every unit conversion "
            "(weights_GB = params_B * bpw / 8; time_s = bytes_GB / bw_GB_s; "
            "effective_ram_bw = ram_bw * dequant_eff; tps = 1 / total_time_s) and boundary conditions. "
            "Output ONLY a single independent ```python ... ``` block (NO prose) printing ONLY the verified final answer."
        )
        m2 = [
            {"role": "system", "content": sys_audit},
            {
                "role": "user",
                "content": (
                    f"Problem:\n{problem}\n\n"
                    f"Prior script gave: {ans1}\n```python\n{code1}\n```\n"
                    "Check for ANY unit error, missing term (KV cache, tax, <= vs <), or logic bug, "
                    "then output ONLY an independent ```python``` verification script."
                ),
            },
        ]
        ans2, code2, _att2, tok2, tps2, _m2, _mn2 = self._run_structured_pass(llm, m2, max_repairs=1, lora=audit_lora)
        total_tok += tok2
        all_tps.extend(tps2)

        agreed = values_agree(ans1, ans2)
        if agreed:
            return ans1, ans2, ans1, code1, att1, True, True, False, total_tok, all_tps, min_lp, mean_lp, uncertain

        # Discrepancy -> DEEP reconciliation pass on Base model
        m3 = [
            {"role": "system", "content": sys_audit},
            {
                "role": "user",
                "content": (
                    f"DISCREPANCY DETECTED on problem:\n{problem}\n"
                    f"Attempt 1 -> {ans1}\n```python\n{code1}\n```\n"
                    f"Audit 2 -> {ans2}\n```python\n{code2}\n```\n"
                    "Identify the exact bug (units, missing term, or off-by-one) and output ONLY the definitive ```python``` script."
                ),
            },
        ]
        ans3, code3, _att3, tok3, tps3, _m3, _mn3 = self._run_structured_pass(llm, m3, max_repairs=1, lora=audit_lora)
        total_tok += tok3
        all_tps.extend(tps3)

        if ans3:
            reconciled_agree = values_agree(ans3, ans2) or values_agree(ans3, ans1)
            return ans1, ans2, ans3, code3, att1, True, reconciled_agree, True, total_tok, all_tps, min_lp, mean_lp, uncertain
        return ans1, ans2, (ans2 or ans1), (code2 or code1), att1, True, False, True, total_tok, all_tps, min_lp, mean_lp, uncertain

    def solve_composite_dag(self, pid: str, problem: str, domains: list[Domain]) -> CemaTaskResult:
        """Sequential Multi-LoRA DAG execution."""
        t0 = time.perf_counter()
        total_tok = 0
        all_tps: list[float] = []

        # Step 1: Data specialist parses structured CSV/JSON into compact 1-line JSON stdout
        step1_dom = domains[0]
        step1_sys = LORA_TRAINED_SYS_PROMPTS.get(step1_dom, f"{SHARED_CORE_PREFIX}\n{SPECIALIST_DIRECTIVES[step1_dom]}")
        m1 = [
            {"role": "system", "content": step1_sys},
            {
                "role": "user",
                "content": (
                    "Extract ONLY the embedded CSV table or JSON object from the task below into Python dicts/lists "
                    "(convert numeric strings to float/int) and print it on ONE single line via `print(json.dumps(data))` "
                    "(no indent). Do NOT compute the final metric yet.\n\n"
                    f"{problem}"
                ),
            },
        ]
        extracted_json, _c1, _a1, tok1, tps1, _m1, _mn1 = self._run_structured_pass(
            self.fast_llm, m1, max_repairs=1, lora=self._lora_spec(step1_dom)
        )
        total_tok += tok1
        all_tps.extend(tps1)
        parsed_block = ""
        try:
            json.loads(extracted_json)
            parsed_block = f"\n\nVerified parsed JSON data from Step 1:\n{extracted_json}"
        except (TypeError, json.JSONDecodeError):
            parsed_block = ""

        step2_dom = domains[-1]
        step2_prompt = f"{problem}{parsed_block}"
        a1, a2, fin, code2, att2, aud, agr, rec, tok2, tps2, min_lp, mean_lp, unc = self._solve_on_lane(
            self.fast_llm,
            step2_dom,
            step2_prompt,
            force_audit=True,
            lora=self._lora_spec(step2_dom),
        )
        total_tok += tok2
        all_tps.extend(tps2)

        return CemaTaskResult(
            pid=pid,
            lane_used=f"dag_{'->'.join(domains)}",
            routed_domain=f"{'+'.join(domains)}",
            route_ms=0.1,
            audited=aud,
            dual_agreed=agr,
            reconciled=rec,
            escalated_to_deep_lane=False,
            admitted_to_star=bool(aud and agr and fin),
            ans_primary=extracted_json[:120],
            ans_audit=a2,
            final_answer=fin,
            attempts_primary=att2,
            total_wall_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            total_predicted_tokens=total_tok,
            avg_decode_tps=round(sum(all_tps) / max(len(all_tps), 1), 2),
            winning_code=code2,
            min_logprob=min_lp,
            mean_logprob=mean_lp,
            uncertain=unc,
        )

    def solve(
        self,
        pid: str,
        problem: str,
        force_audit: bool = False,
        allow_deep_escalation: bool = True,
    ) -> CemaTaskResult:
        t0 = time.perf_counter()
        comp = detect_composite_domains(problem)
        if comp and all(d in self.lora_domain_ids for d in comp):
            return self.solve_composite_dag(pid, problem, comp)

        # Router drops to base weights ONLY when deterministic rules don't match (saves HTTP/adapter churn)
        domain, route_ms = self.router.route(problem)
        lora = self._lora_spec(domain)

        ans1, ans2, final_ans, win_code, att1, audited, agreed, reconciled, tok, tps_list, min_lp, mean_lp, unc = (
            self._solve_on_lane(self.fast_llm, domain, problem, force_audit=force_audit, lora=lora)
        )
        lane_used = "fast_7b"
        escalated_deep = False

        # Escalate to Deep Lane ONLY when Fast Lane failed execution, failed audit agreement, OR stayed high-uncertainty!
        if (
            allow_deep_escalation
            and self.deep_llm is not None
            and (not final_ans or (audited and not agreed) or (unc and not audited))
        ):
            escalated_deep = True
            lane_used = "deep_30b_moe"
            d_a1, d_a2, d_fin, d_code, _da, d_aud, d_agr, d_rec, d_tok, d_tps, d_mlp, d_mnlp, d_unc = (
                self._solve_on_lane(self.deep_llm, domain, problem, force_audit=True, lora=None)
            )
            tok += d_tok
            tps_list.extend(d_tps)
            if d_fin:
                ans1, ans2, final_ans, win_code = d_a1, d_a2, d_fin, d_code
                audited, agreed, reconciled = d_aud, d_agr, d_rec
                min_lp, mean_lp, unc = d_mlp, d_mnlp, d_unc

        admitted = bool(final_ans and ((audited and agreed) or (not audited and att1 == 1)))
        if admitted and win_code:
            self.memory.save_skill(domain, problem[:80], win_code, verified=True)
            if audited and agreed:
                self.memory.record_star_candidate(domain, problem, win_code, oracle_passed=True)
            if reconciled:
                self.memory.record_reflection(domain, problem[:80], f"Reconciled {ans1} vs {ans2}", final_ans)

        return CemaTaskResult(
            pid=pid,
            lane_used=lane_used,
            routed_domain=domain,
            route_ms=round(route_ms, 1),
            audited=audited,
            dual_agreed=agreed,
            reconciled=reconciled,
            escalated_to_deep_lane=escalated_deep,
            admitted_to_star=bool(audited and agreed and final_ans),
            ans_primary=ans1,
            ans_audit=ans2,
            final_answer=final_ans,
            attempts_primary=att1,
            total_wall_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            total_predicted_tokens=tok,
            avg_decode_tps=round(sum(tps_list) / max(len(tps_list), 1), 2),
            winning_code=win_code,
            min_logprob=min_lp,
            mean_logprob=mean_lp,
            uncertain=unc,
        )
