"""Pure Bilingual (<0.1 ms) Intent Router for ANM-v8.

ZERO answer-bypass shortcuts: EVERY user prompt is answered genuinely by the neural model.
The router only selects conversation mode (`chat`, `code`, `deep_reason`) and adaptive thinking.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Literal

Intent = Literal["code", "deep_reason", "chat"]
Domain = Literal["code", "systems", "data", "math", "general"]

_CODE_REQ_RE = re.compile(
    r"\b("
    r"haz\s+un\s+script|crea\s+un\s+script|dame\s+(?:un\s+)?(?:el\s+)?(?:c[oó]digo|script)|"
    r"escribe\s+un\s+(?:script|programa|c[oó]digo)|programa\s+en|funci[oó]n\s+en|"
    r"c[oó]digo\s+(?:en\s+)?python|script\s+(?:en\s+)?python|"
    r"write\s+a\s+(?:python|script|function|program)|give\s+me\s+the\s+code|implement\s+|refactor|debug|"
    r"def\s+\w+|class\s+\w+|python\s+script|script\s+de"
    r")\b",
    re.I,
)
_SYSTEMS_RE = re.compile(
    r"\b(kv\s*cache|roofline|pcie|vram|gb/s|mb/s|bpw|dequant|lru\s+cache|nvme|moe|tokens/sec)\b",
    re.I,
)
_DATA_RE = re.compile(r"\b(csv|json|pearson|correlaci[oó]n|dataframe|estad[ií]stica|varianza)\b", re.I)
_MATH_RE = re.compile(
    r"\b(cu[aá]ntos?\s+es|calcula|resuelve|primos?|prime|m[oó]dulo|factorial|fibonacci|ecuaci[oó]n|integral|derivada)\b",
    re.I,
)
_DEEP_REASON_RE = re.compile(
    r"\b("
    r"dise[ñn]a\s+una?\s+arquitectura|compara\s+en\s+profundidad|analiza\s+cr[ií]ticamente|demuestra|"
    r"paso\s+a\s+paso|trade-?offs?|por\s+qu[eé]\s+falla|investiga|"
    r"prove\s+that|design\s+an?\s+architecture|compare\s+tradeoffs|deep\s+analysis|step\s+by\s+step"
    r")\b",
    re.I,
)


@dataclass(frozen=True)
class RouteDecision:
    intent: Intent
    domain: Domain
    enable_thinking: bool
    route_ms: float


def route_prompt(prompt: str) -> RouteDecision:
    """Zero-LLM O(1) bilingual mode selector (<0.1 ms) with zero answer-bypassing."""
    t0 = time.perf_counter()

    is_code = bool(_CODE_REQ_RE.search(prompt))
    is_sys = bool(_SYSTEMS_RE.search(prompt))
    is_data = bool(_DATA_RE.search(prompt))
    is_math = bool(_MATH_RE.search(prompt))
    is_deep = bool(_DEEP_REASON_RE.search(prompt)) or len(prompt) > 450

    dom: Domain = (
        "code" if is_code else "systems" if is_sys else "data" if is_data else "math" if is_math else "general"
    )

    if is_code:
        return RouteDecision("code", "code", enable_thinking=is_deep, route_ms=round((time.perf_counter() - t0) * 1000.0, 3))
    if is_deep:
        return RouteDecision("deep_reason", dom, enable_thinking=True, route_ms=round((time.perf_counter() - t0) * 1000.0, 3))
    return RouteDecision("chat", dom, enable_thinking=False, route_ms=round((time.perf_counter() - t0) * 1000.0, 3))
