"""ANM-v2 (CEMA) Phase 2 Agent: connects HybridRouter, ExecutionEngine, and PersistentMemory
to a real local LLM running on RTX 4060 CUDA via llama-server.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Optional

from anm.engine import Domain, ExecutionEngine, HybridRouter, PersistentMemory
from anm.llm_backend import GenerationResult, LlamaServerBackend

# Shared static prefix across all specialists so llama-server maximizes KV-cache prefix reuse (`cache_n`).
SHARED_CORE_PREFIX = (
    "You are ANM-v2, a precise local technical intelligence engine. "
    "Follow instructions strictly. Never guess numerical results when exact computation is possible. "
    "Be concise, exact, and rigorous."
)

SPECIALIST_DIRECTIVES: dict[Domain, str] = {
    "code": (
        "Active Specialist: CODING. Write clean, bug-free, self-contained Python 3 code using only the "
        "Python standard library. Include quick sanity assertions inside your script and print ONLY the "
        "requested final answer on the last line."
    ),
    "math": (
        "Active Specialist: MATHEMATICS. Do NOT calculate large numbers mentally. Write a short, exact "
        "Python 3 script using integer arithmetic or stdlib math/fractions to compute the exact answer "
        "and print ONLY the final numeric answer on the last line."
    ),
    "data": (
        "Active Specialist: DATA ANALYSIS. Parse the exact input data in Python 3 using stdlib csv/json/"
        "statistics/math and print ONLY the requested final numeric result on the last line."
    ),
    "systems": (
        "Active Specialist: SYSTEMS & ALGORITHMS. Model the system or algorithm explicitly in Python 3 "
        "(using exact simulation or exact formulas) and print ONLY the final numeric answer on the last line."
    ),
    "reasoning": (
        "Active Specialist: DEEP REASONING. Verify every step explicitly with a short Python 3 script "
        "and print ONLY the final answer on the last line."
    ),
    "general": "Active Specialist: GENERAL. Answer clearly and concisely.",
}


def extract_python_code(text: str) -> Optional[str]:
    """Extract the first fenced Python code block (or generic code block) from LLM output."""
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    if m:
        return m.group(1).strip()
    return None


def extract_final_answer(text: str) -> str:
    """Extract value after FINAL_ANSWER: marker, falling back to last non-empty line."""
    m = re.search(r"FINAL_ANSWER\s*:\s*([^\n]+)", text, re.I)
    if m:
        ans = m.group(1).strip().strip("`*$ ")
        ans = ans.rstrip(".,;:")
        return ans
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


@dataclass
class AgentRunTrace:
    mode: str
    domain: str
    answer: str
    attempts: int
    escalated: bool
    used_oracle: bool
    oracle_ok: bool
    total_wall_ms: float
    total_prompt_tokens: int
    total_cached_tokens: int
    total_predicted_tokens: int
    avg_decode_tps: float
    raw_output: str


class ANMPhase2Agent:
    """Runs either Baseline 1-Shot Direct LLM or full ANM-v2 (CEMA) Adaptive Oracle Loop."""

    def __init__(
        self,
        llm: LlamaServerBackend,
        memory: PersistentMemory,
        lora_domain_ids: Optional[dict[Domain, int]] = None,
        max_repairs: int = 2,
    ) -> None:
        self.llm = llm
        self.memory = memory
        self.router = HybridRouter()
        self.executor = ExecutionEngine(timeout_s=6.0)
        self.lora_domain_ids = lora_domain_ids or {}
        self.max_repairs = max_repairs

    def _lora_spec(self, domain: Domain) -> Optional[list[dict]]:
        if not self.lora_domain_ids:
            return None
        target_id = self.lora_domain_ids.get(domain)
        return [
            {"id": aid, "scale": 1.0 if aid == target_id else 0.0}
            for aid in sorted(set(self.lora_domain_ids.values()))
        ]

    def solve_baseline_1shot(self, problem: str) -> AgentRunTrace:
        """Pure neural 1-shot baseline: no Python execution engine, no verifier, no retries."""
        t0 = time.perf_counter()
        messages = [
            {
                "role": "system",
                "content": (
                    f"{SHARED_CORE_PREFIX}\n"
                    "Solve the problem directly without external tools. "
                    "End your response with a single line formatted exactly as: FINAL_ANSWER: <value>"
                ),
            },
            {"role": "user", "content": problem},
        ]
        res = self.llm.chat_complete(messages, max_tokens=512, temperature=0.0, cache_prompt=True)
        ans = extract_final_answer(res.text)
        return AgentRunTrace(
            mode="baseline_1shot",
            domain="direct",
            answer=ans,
            attempts=1,
            escalated=False,
            used_oracle=False,
            oracle_ok=False,
            total_wall_ms=(time.perf_counter() - t0) * 1000.0,
            total_prompt_tokens=res.prompt_tokens,
            total_cached_tokens=res.cached_tokens,
            total_predicted_tokens=res.predicted_tokens,
            avg_decode_tps=res.decode_tps,
            raw_output=res.text,
        )

    def solve_anm_v2(self, problem: str) -> AgentRunTrace:
        """ANM-v2 (CEMA): Hybrid Router -> Specialist + KV Cache -> Python Oracle -> Reflexion Escalation."""
        t0 = time.perf_counter()
        plan = self.router.route(problem)
        domain = plan.primary_domain
        # Pull prior verified procedural skills if relevant (without conflating with weight learning)
        skills = self.memory.search_skills(problem, limit=1)
        skill_hint = f"\nRelevant verified prior procedure:\n{skills[0]['code'][:300]}" if skills else ""

        sys_prompt = (
            f"{SHARED_CORE_PREFIX}\n"
            f"{SPECIALIST_DIRECTIVES[domain]}\n"
            "Wrap your complete executable Python 3 code in a single ```python ... ``` block. "
            "The script MUST print ONLY the exact final answer on its last stdout line."
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": problem + skill_hint},
        ]

        total_prompt = 0
        total_cached = 0
        total_pred = 0
        tps_samples: list[float] = []
        lora_spec = self._lora_spec(domain)

        last_text = ""
        last_answer = ""
        oracle_ok = False
        escalated = False
        attempts = 0
        first_error = ""

        for attempt in range(1, self.max_repairs + 2):
            attempts = attempt
            temp = 0.0 if attempt == 1 else 0.2
            max_tok = 512 if attempt == 1 else 768
            res: GenerationResult = self.llm.chat_complete(
                messages,
                max_tokens=max_tok,
                temperature=temp,
                cache_prompt=True,
                lora=lora_spec,
            )
            last_text = res.text
            total_prompt += res.prompt_tokens
            total_cached += res.cached_tokens
            total_pred += res.predicted_tokens
            if res.decode_tps > 0:
                tps_samples.append(res.decode_tps)

            code = extract_python_code(res.text)
            if not code:
                err_msg = "No ```python``` block found. Emit ONLY a valid self-contained Python 3 script."
                if not first_error:
                    first_error = err_msg
                escalated = True
                messages.append({"role": "assistant", "content": res.text})
                messages.append({"role": "user", "content": f"Execution Oracle feedback: {err_msg}"})
                continue

            exec_res = self.executor.run_python(code)
            if exec_res.ok and exec_res.stdout:
                lines = [ln.strip() for ln in exec_res.stdout.splitlines() if ln.strip()]
                last_answer = lines[-1] if lines else ""
                oracle_ok = bool(last_answer)
                if oracle_ok:
                    # Persist verified procedural skill & STaR offline training candidate
                    self.memory.save_skill(domain, problem[:80], code, verified=True)
                    self.memory.record_star_candidate(domain, problem, code, oracle_passed=True)
                    if escalated and first_error:
                        self.memory.record_reflection(domain, problem[:80], first_error[:200], code[:400])
                    break

            err_detail = exec_res.stderr or "Script produced empty stdout."
            if not first_error:
                first_error = err_detail
            escalated = True
            messages.append({"role": "assistant", "content": res.text})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Execution Oracle ERROR (exit={exec_res.returncode}):\n{err_detail[:600]}\n"
                        "Diagnose the root cause briefly and emit a corrected ```python``` script "
                        "that runs cleanly and prints ONLY the exact final answer on the last line."
                    ),
                }
            )

        if not oracle_ok and not last_answer:
            last_answer = extract_final_answer(last_text)

        return AgentRunTrace(
            mode="anm_v2_cema",
            domain=domain,
            answer=last_answer,
            attempts=attempts,
            escalated=escalated,
            used_oracle=True,
            oracle_ok=oracle_ok,
            total_wall_ms=(time.perf_counter() - t0) * 1000.0,
            total_prompt_tokens=total_prompt,
            total_cached_tokens=total_cached,
            total_predicted_tokens=total_pred,
            avg_decode_tps=round(sum(tps_samples) / max(len(tps_samples), 1), 2),
            raw_output=last_text,
        )
