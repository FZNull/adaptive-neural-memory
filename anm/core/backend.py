"""Streaming SSE + Synchronous llama.cpp CUDA Engine for ANM-v8.3 Pure Core.

Hardened & calibrated upgrades (joint Antigravity + Claude Opus xhigh review):
- Closes llama-server localhost side-door with random `--api-key <secret>` and `--no-slots`.
- Slot isolation (`-np 2 -kvu`, `id_slot=0` for chat, `id_slot=1` for idle/v1) so background work
  never evicts the user's active KV cache, allowing `-cram 0` on oversized MoEs to return 2 GB to Windows page cache.
- Client-side `client_stop_substr` evaluated ONLY on `delta.content` (never aborts inside `<think>`!).
- Optional `auto_size_vram=False` for reproducible benchmarks with strictly fixed `--moe-cache-mib`.
"""

from __future__ import annotations

import http.client
import json
import os
import secrets
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Generator, IO, Optional, Union

from anm.core.registry import ModelProfile
from anm.core.sandbox import strip_thinking


class CancelHandle:
    """Thread-safe per-request cooperative cancel handle that closes active HTTP sockets immediately."""

    def __init__(self) -> None:
        self.event = threading.Event()
        self._lock = threading.Lock()
        self._closers: list[Callable[[], None]] = []

    def is_set(self) -> bool:
        return self.event.is_set()

    def reset(self) -> None:
        with self._lock:
            self.event.clear()
            self._closers.clear()

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self.event.wait(timeout=timeout)

    def register(self, close_fn: Callable[[], None]) -> None:
        with self._lock:
            if self.event.is_set():
                try:
                    close_fn()
                except Exception:
                    pass
            else:
                self._closers.append(close_fn)

    def unregister(self, close_fn: Callable[[], None]) -> None:
        with self._lock:
            self._closers = [c for c in self._closers if c is not close_fn]

    def cancel(self) -> None:
        with self._lock:
            self.event.set()
            closers = list(self._closers)
            self._closers.clear()
        for fn in closers:
            try:
                fn()
            except Exception:
                pass


AbortLike = Optional[Union[threading.Event, CancelHandle]]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def query_vram_status() -> tuple[int, int]:
    """Return `(used_mib, free_mib)` from nvidia-smi so MoE cache auto-sizes around Firefox/apps."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=4,
        ).strip()
        parts = [int(x.strip()) for x in out.splitlines()[0].split(",")]
        return parts[0], parts[1]
    except Exception:
        return 0, 0


def query_vram_mib() -> int:
    return query_vram_status()[0]


def resolve_llama_server_bin(root: Path) -> Path:
    """Prefer explicit env override, then local patched ANM build (with llama.dll), else stock `bin/llama-cpp`."""
    override = os.environ.get("ANM_LLAMA_SERVER_BIN")
    if override and Path(override).exists():
        ov_p = Path(override)
        if (ov_p.parent / "llama.dll").exists():
            return ov_p
    patched = root / "_llama_src" / "build" / "bin" / "llama-server.exe"
    if patched.exists() and (patched.parent / "llama.dll").exists():
        return patched
    return root / "bin" / "llama-cpp" / "llama-server.exe"


@dataclass
class StreamResult:
    text: str
    thinking: str
    prompt_tokens: int
    cached_tokens: int
    predicted_tokens: int
    ttft_ms: float
    wall_ms: float
    decode_tps: float
    mean_logprob: Optional[float] = None
    min_logprob: Optional[float] = None
    digit_min_logprob: Optional[float] = None
    finish_reason: str = ""
    draft_n: int = 0
    draft_accepted: int = 0
    aborted: bool = False


class UniversalEngine:
    """Single-model-resident llama-server controller with API-key auth, slot isolation, and client-side tool stops."""

    def __init__(
        self,
        server_bin: Path,
        profile: ModelProfile,
        kv_disk_dir: Optional[Path] = None,
        cache_ram_mib: Optional[int] = None,
        parallel_slots: int = 2,
        auto_size_vram: bool = True,
    ) -> None:
        self.server_bin = server_bin
        self.profile = profile
        self.kv_disk_dir = kv_disk_dir
        # Default `-cram 0` on oversized MoEs (>8 GB) with 2 isolated slots returns 2 GB to OS page cache
        self.parallel_slots = max(1, parallel_slots)
        if cache_ram_mib is None:
            is_oversized_moe = profile.cpu_moe or profile.moe_cache_fit or (profile.n_cpu_moe is not None)
            self.cache_ram_mib = 0 if is_oversized_moe else 1024
        else:
            self.cache_ram_mib = cache_ram_mib
        self.auto_size_vram = auto_size_vram
        self.port = _free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._api_key = secrets.token_urlsafe(24)
        self._proc: Optional[subprocess.Popen] = None
        self._log_file: Optional[IO[str]] = None
        self._log_path: Optional[Path] = None
        self._active_lora_key: Optional[tuple[tuple[int, float], ...]] = None
        self.startup_ms: float = 0.0
        self.warmup_ms: float = 0.0
        self.vram_used_mib: int = 0
        self.effective_moe_cache_mib: Optional[int] = None

    def build_subprocess_env(self, base_env: Optional[dict[str, str]] = None) -> dict[str, str]:
        """Build child-process env with Phase 15/17/18 ANM-v9/v10 tuning flags without mutating `os.environ`."""
        env = dict(os.environ if base_env is None else base_env)
        p = self.profile
        if p.moe_cache_in_graph is not None and "LLAMA_MOE_CACHE_IN_GRAPH" not in env:
            env["LLAMA_MOE_CACHE_IN_GRAPH"] = "1" if p.moe_cache_in_graph else "0"
        if p.anm_topk_min_w is not None and "ANM_TOPK_MIN_W" not in env:
            env["ANM_TOPK_MIN_W"] = f"{p.anm_topk_min_w:.4f}"
        if p.anm_cold_min_w is not None and "ANM_COLD_MIN_W" not in env:
            env["ANM_COLD_MIN_W"] = f"{p.anm_cold_min_w:.4f}"
        if p.anm_cold_mass_keep is not None and "ANM_COLD_MASS_KEEP" not in env:
            env["ANM_COLD_MASS_KEEP"] = f"{p.anm_cold_mass_keep:.4f}"
        if p.anm_p1_topk is not None and "ANM_P1_TOPK" not in env:
            env["ANM_P1_TOPK"] = str(p.anm_p1_topk)
        if p.anm_p1_bookend is not None and "ANM_P1_BOOKEND" not in env:
            env["ANM_P1_BOOKEND"] = str(p.anm_p1_bookend)
        if p.anm_srac_async is not None and "ANM_SRAC_ASYNC" not in env:
            env["ANM_SRAC_ASYNC"] = "1" if p.anm_srac_async else "0"
        if p.anm_srac_alpha is not None and "ANM_SRAC_ALPHA" not in env:
            env["ANM_SRAC_ALPHA"] = f"{p.anm_srac_alpha:.4f}"
        if p.anm_srac_delay is not None and "ANM_SRAC_DELAY" not in env:
            env["ANM_SRAC_DELAY"] = str(p.anm_srac_delay)
        if p.anm_srac_flush_last is not None and "ANM_SRAC_FLUSH_LAST" not in env:
            env["ANM_SRAC_FLUSH_LAST"] = "1" if p.anm_srac_flush_last else "0"
        if p.anm_cache_bookend_protect is not None and "ANM_CACHE_BOOKEND_PROTECT" not in env:
            env["ANM_CACHE_BOOKEND_PROTECT"] = str(p.anm_cache_bookend_protect)
        if p.anm_cache_no_evict_batch_gt is not None and "ANM_CACHE_NO_EVICT_BATCH_GT" not in env:
            env["ANM_CACHE_NO_EVICT_BATCH_GT"] = str(p.anm_cache_no_evict_batch_gt)
        # ANM-v11..v13 SpecGate + DualGraph + SurgicalGate + ColdShadow + N1 HotSet + N3 + H6 + Unified Preset
        if p.anm_profile is not None and "ANM_PROFILE" not in env:
            env["ANM_PROFILE"] = str(p.anm_profile)
        if p.anm_specgate_conf is not None and "ANM_SPECGATE_CONF" not in env:
            env["ANM_SPECGATE_CONF"] = f"{p.anm_specgate_conf:.4f}"
        if p.anm_specgate_min_margin is not None and "ANM_SPECGATE_MIN_MARGIN" not in env:
            env["ANM_SPECGATE_MIN_MARGIN"] = f"{p.anm_specgate_min_margin:.4f}"
        if p.anm_specgate_min_avg_mass is not None and "ANM_SPECGATE_MIN_AVG_MASS" not in env:
            env["ANM_SPECGATE_MIN_AVG_MASS"] = f"{p.anm_specgate_min_avg_mass:.4f}"
        if p.anm_specgate_min_layer_mass is not None and "ANM_SPECGATE_MIN_LAYER_MASS" not in env:
            env["ANM_SPECGATE_MIN_LAYER_MASS"] = f"{p.anm_specgate_min_layer_mass:.4f}"
        if p.anm_specgate_max_top1_miss is not None and "ANM_SPECGATE_MAX_TOP1_MISS" not in env:
            env["ANM_SPECGATE_MAX_TOP1_MISS"] = str(p.anm_specgate_max_top1_miss)
        if p.anm_specgate_max_streak is not None and "ANM_SPECGATE_MAX_STREAK" not in env:
            env["ANM_SPECGATE_MAX_STREAK"] = str(p.anm_specgate_max_streak)
        if p.anm_dual_graph is not None and "ANM_DUAL_GRAPH" not in env:
            env["ANM_DUAL_GRAPH"] = "1" if p.anm_dual_graph else "0"
        if p.anm_surgical_tau is not None and "ANM_SURGICAL_TAU" not in env:
            env["ANM_SURGICAL_TAU"] = f"{p.anm_surgical_tau:.4f}"
        if p.anm_surgical_top1 is not None and "ANM_SURGICAL_TOP1" not in env:
            env["ANM_SURGICAL_TOP1"] = "1" if p.anm_surgical_top1 else "0"
        if p.anm_surgical_on_conf is not None and "ANM_SURGICAL_ON_CONF" not in env:
            env["ANM_SURGICAL_ON_CONF"] = "1" if p.anm_surgical_on_conf else "0"
        if p.anm_surgical_bookend_boost is not None and "ANM_SURGICAL_BOOKEND_BOOST" not in env:
            env["ANM_SURGICAL_BOOKEND_BOOST"] = f"{p.anm_surgical_bookend_boost:.4f}"
        if p.anm_shadow_auto is not None and "ANM_SHADOW_AUTO" not in env:
            env["ANM_SHADOW_AUTO"] = "1" if p.anm_shadow_auto else "0"
        if p.anm_shadow_vram_mib is not None and "ANM_SHADOW_VRAM_MIB" not in env:
            env["ANM_SHADOW_VRAM_MIB"] = str(p.anm_shadow_vram_mib)
        if p.anm_shadow_promote is not None and "ANM_SHADOW_PROMOTE" not in env:
            env["ANM_SHADOW_PROMOTE"] = str(p.anm_shadow_promote)
        if p.anm_shadow_promote_w is not None and "ANM_SHADOW_PROMOTE_W" not in env:
            env["ANM_SHADOW_PROMOTE_W"] = f"{p.anm_shadow_promote_w:.4f}"
        if p.anm_hotset is not None and "ANM_HOTSET" not in env:
            env["ANM_HOTSET"] = "1" if p.anm_hotset else "0"
        if p.anm_hotset_path is not None and "ANM_HOTSET_PATH" not in env:
            env["ANM_HOTSET_PATH"] = str(p.anm_hotset_path)
        return env

    def _compute_safe_moe_cache_mib(self) -> Optional[int]:
        """Dynamically clamp `moe_cache_mib` to live free VRAM when `auto_size_vram=True`."""
        p = self.profile
        if p.moe_cache_mib is None:
            return None
        if not self.auto_size_vram:
            return p.moe_cache_mib
        _used, free_mib = query_vram_status()
        if free_mib <= 0:
            return min(p.moe_cache_mib, 3500)
        # Accurate KV byte estimate per 1K tokens (hybrid DeltaNet models use ~1/4 KV of full attention)
        is_hybrid = p.family == "qwen35_moe" or p.arch_kind == "hybrid_linear"
        kv_scale = 0.28 if is_hybrid else 1.0
        kv_per_k = (
            27.0 if (p.cache_type_k == "q4_0" and p.cache_type_v == "q4_0") else (
                40.0 if (p.cache_type_k == "q8_0" and p.cache_type_v == "q4_0") else 52.0
            )
        ) * kv_scale
        slot1_extra = 4096 if self.parallel_slots > 1 else 0
        total_ctx = p.ctx_size + slot1_extra
        kv_est = int((total_ctx / 1024.0) * kv_per_k)
        ub_extra = max(0, (p.ubatch_size - 256) // 4)
        draft_est = 450 if p.draft_model_path is not None else 0
        pinned_est = max(0, (48 - p.n_cpu_moe) * 210) if p.n_cpu_moe is not None else 0
        safe_cap = max(1800, free_mib - p.nonexpert_reserve_mib - kv_est - ub_extra - draft_est - pinned_est - 650)
        return min(p.moe_cache_mib, safe_cap)

    def start(self, timeout_s: float = 120.0) -> None:
        if self._proc is not None:
            return
        p = self.profile
        # Unified KV buffer with headroom for isolated slot 1 (idle / /v1)
        total_ctx = p.ctx_size + (4096 if self.parallel_slots > 1 else 0)
        cmd = [
            str(self.server_bin),
            "-m", str(p.model_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--api-key", self._api_key,
            "--no-slots",
            "-ngl", "99",
            "-c", str(total_ctx),
            "-np", str(self.parallel_slots),
            "-kvu",
            "-t", str(p.threads),
            "-fa", "on",
            "-ctk", p.cache_type_k,
            "-ctv", p.cache_type_v,
            "-b", str(p.batch_size),
            "-ub", str(p.ubatch_size),
            "--cache-reuse", "256",
            "-cram", str(self.cache_ram_mib),
            "--reasoning-format", "deepseek",
            "--no-ui",
        ]
        if p.no_op_offload:
            cmd.append("--no-op-offload")
        if self.kv_disk_dir is not None and self.cache_ram_mib > 0:
            self.kv_disk_dir.mkdir(parents=True, exist_ok=True)
            cmd.extend(["-cdisk", str(self.kv_disk_dir)])
        if p.load_mode:
            cmd.extend(["--load-mode", p.load_mode])
        if p.override_kv:
            cmd.extend(["--override-kv", ",".join(p.override_kv)])
        if p.override_tensors:
            cmd.extend(["-ot", ",".join(p.override_tensors)])
        if p.moe_cache_fit:
            cmd.append("--moe-cache-fit")
        else:
            if p.n_cpu_moe is not None:
                cmd.extend(["-ncmoe", str(p.n_cpu_moe)])
            elif p.cpu_moe:
                cmd.append("--cpu-moe")
            eff_cache = self._compute_safe_moe_cache_mib()
            self.effective_moe_cache_mib = eff_cache
            if eff_cache is not None:
                cmd.extend(["--moe-cache-mib", str(eff_cache)])
            if p.moe_cache_cpu_share is not None:
                cmd.extend(["--moe-cache-cpu-share", str(p.moe_cache_cpu_share)])
        if p.spec_type:
            cmd.extend(["--spec-type", p.spec_type])
        if p.draft_model_path is not None:
            cmd.extend(["-md", str(p.draft_model_path), "-ngld", "99", "-ctkd", p.cache_type_k, "-ctvd", p.cache_type_v])
        if p.draft_n_max is not None:
            cmd.extend(["--spec-draft-n-max", str(p.draft_n_max)])
        if p.draft_p_min is not None:
            cmd.extend(["--spec-draft-p-min", str(p.draft_p_min)])
        if p.draft_n_ubatch is not None:
            cmd.extend(["--spec-draft-n-ubatch", str(p.draft_n_ubatch)])
        if p.lora_paths:
            cmd.extend(["--lora", ",".join(str(lp) for lp in p.lora_paths), "--lora-init-without-apply"])

        tmp = tempfile.NamedTemporaryFile(mode="w", prefix="anm_v8_", suffix=".log", delete=False, encoding="utf-8")
        self._log_file = tmp
        self._log_path = Path(tmp.name)

        t0 = time.perf_counter()
        self._proc = subprocess.Popen(
            cmd,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            text=True,
            env=self.build_subprocess_env(),
        )

        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            if self._proc.poll() is not None:
                rc = self._proc.returncode
                err = self._read_log_tail()
                self.stop()
                raise RuntimeError(f"llama-server failed (rc={rc}): {err[-1200:]}")
            try:
                req = urllib.request.Request(f"{self.base_url}/health", headers={"Authorization": f"Bearer {self._api_key}"})
                with urllib.request.urlopen(req, timeout=2) as resp:
                    if resp.status == 200 and json.loads(resp.read()).get("status") == "ok":
                        self.startup_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        break
            except Exception:
                time.sleep(0.2)
        else:
            self.stop()
            raise TimeoutError(f"llama-server did not become ready within {timeout_s}s")

        # Session Expert Priming on isolated slot 1 so slot 0 starts clean
        if p.needs_warmup and p.priming_prompts:
            tw = time.perf_counter()
            w_slot = 1 if self.parallel_slots > 1 else 0
            for pp in p.priming_prompts:
                try:
                    _ = self.chat_complete(
                        [{"role": "user", "content": pp}],
                        max_tokens=96 if "moe" in p.arch_kind else 32,
                        temperature=0.0,
                        enable_thinking=False if p.supports_thinking_toggle else None,
                        logprobs=False,
                        id_slot=w_slot,
                    )
                except Exception:
                    pass
            self.warmup_ms = round((time.perf_counter() - tw) * 1000.0, 1)

        self.vram_used_mib = query_vram_mib()

    def set_lora(self, domain: Optional[str]) -> None:
        if not self.profile.lora_domain_ids:
            return
        tid = self.profile.lora_domain_ids.get(domain) if domain else None
        scales = [
            {"id": aid, "scale": 1.0 if aid == tid else 0.0}
            for aid in sorted(set(self.profile.lora_domain_ids.values()))
        ]
        key = tuple((x["id"], x["scale"]) for x in scales)
        if key == self._active_lora_key:
            return
        req = urllib.request.Request(
            f"{self.base_url}/lora-adapters",
            data=json.dumps(scales).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15):
            pass
        self._active_lora_key = key

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 2048,
        temperature: float = 0.2,
        enable_thinking: Optional[bool] = None,
        lora_domain: Optional[str] = None,
        logprobs: bool = True,
        abort_event: AbortLike = None,
        stop: Optional[list[str]] = None,
        client_stop_substr: Optional[str] = None,
        id_slot: Optional[int] = None,
        cache_prompt: bool = True,
    ) -> Generator[dict[str, Any], None, StreamResult]:
        """Yield live SSE events (`think`, `token`) with client-side content stop & socket-level cancellation."""
        if self.profile.lora_domain_ids:
            self.set_lora(lora_domain)

        payload: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "cache_prompt": cache_prompt,
            "stream": True,
            "stream_options": {"include_usage": True},
            "seed": 42,
        }
        if id_slot is not None and 0 <= id_slot < self.parallel_slots:
            payload["id_slot"] = id_slot
        if stop:
            payload["stop"] = stop
        if logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = 1
        if enable_thinking is not None and self.profile.supports_thinking_toggle:
            payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}

        body = json.dumps(payload).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=240)

        def _force_close() -> None:
            try:
                sk = conn.sock
                if sk is not None:
                    sk.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass

        if isinstance(abort_event, CancelHandle):
            abort_event.register(_force_close)

        t0 = time.perf_counter()
        ttft_ms: Optional[float] = None
        think_parts: list[str] = []
        text_parts: list[str] = []
        lp_vals: list[float] = []
        digit_lps: list[float] = []
        timings: dict[str, Any] = {}
        finish_reason = ""
        in_inline_think = False
        aborted = False
        client_stopped = False

        try:
            if abort_event is not None and abort_event.is_set():
                aborted = True
            else:
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=body,
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._api_key}"},
                )
                resp = conn.getresponse()
                if resp.status >= 400:
                    err_txt = resp.read().decode("utf-8", errors="replace")[:400]
                    raise RuntimeError(f"llama-server HTTP {resp.status}: {err_txt}")

                while True:
                    if abort_event is not None and abort_event.is_set():
                        aborted = True
                        break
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

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    ch = choices[0]
                    fr = ch.get("finish_reason")
                    if fr:
                        finish_reason = str(fr)
                    delta = ch.get("delta") or {}

                    lp_obj = ch.get("logprobs")
                    if isinstance(lp_obj, dict):
                        for item in lp_obj.get("content") or []:
                            if isinstance(item, dict) and item.get("logprob") is not None:
                                lp = float(item["logprob"])
                                lp_vals.append(lp)
                                tok_s = str(item.get("token", ""))
                                if any(c.isdigit() for c in tok_s):
                                    digit_lps.append(lp)

                    r_tok = delta.get("reasoning_content")
                    if r_tok:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        think_parts.append(r_tok)
                        yield {"type": "think", "text": r_tok}

                    c_tok = delta.get("content")
                    if c_tok:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        if "<think>" in c_tok:
                            in_inline_think = True
                            c_tok = c_tok.replace("<think>", "")
                        if "</think>" in c_tok:
                            before, after = c_tok.split("</think>", 1)
                            if before:
                                think_parts.append(before)
                                yield {"type": "think", "text": before}
                            in_inline_think = False
                            c_tok = after
                            if not c_tok:
                                continue
                        if in_inline_think:
                            think_parts.append(c_tok)
                            yield {"type": "think", "text": c_tok}
                        else:
                            text_parts.append(c_tok)
                            yield {"type": "token", "text": c_tok}
                            # Client-side content-only stop (never fires inside <think>!)
                            if client_stop_substr:
                                joined = "".join(text_parts)
                                idx = joined.find(client_stop_substr)
                                if idx != -1:
                                    text_parts = [joined[: idx + len(client_stop_substr)]]
                                    client_stopped = True
                                    finish_reason = "client_stop"
                                    _force_close()
                                    break
        except Exception:
            if not client_stopped and not (abort_event is not None and abort_event.is_set()):
                raise
        finally:
            if isinstance(abort_event, CancelHandle):
                abort_event.unregister(_force_close)
            try:
                conn.close()
            except Exception:
                pass
        if not client_stopped and abort_event is not None and abort_event.is_set():
            aborted = True

        wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        pred_n = int(timings.get("predicted_n", len(lp_vals) or max(1, len("".join(text_parts)) // 4)))
        pred_tps = float(timings.get("predicted_per_second", 0.0))
        if pred_tps <= 0.0 and pred_n > 0 and wall_ms > 0:
            pred_tps = pred_n / (wall_ms / 1000.0)

        mean_lp = round(sum(lp_vals) / len(lp_vals), 4) if lp_vals else None
        min_lp = round(min(lp_vals), 4) if lp_vals else None
        dig_min_lp = round(min(digit_lps), 4) if digit_lps else None
        extra_think, clean_text = strip_thinking("".join(text_parts))
        full_think = ("".join(think_parts) + ("\n" + extra_think if extra_think else "")).strip()

        return StreamResult(
            text=clean_text,
            thinking=full_think,
            prompt_tokens=int(timings.get("prompt_n", 0)),
            cached_tokens=int(timings.get("cache_n", 0)),
            predicted_tokens=pred_n,
            ttft_ms=round(ttft_ms if ttft_ms is not None else wall_ms, 1),
            wall_ms=wall_ms,
            decode_tps=round(pred_tps, 2),
            mean_logprob=mean_lp,
            min_logprob=min_lp,
            digit_min_logprob=dig_min_lp,
            finish_reason=finish_reason or ("aborted" if aborted else "stop"),
            draft_n=int(timings.get("draft_n", 0)),
            draft_accepted=int(timings.get("draft_n_accepted", 0)),
            aborted=aborted,
        )

    def chat_complete(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 2048,
        temperature: float = 0.2,
        enable_thinking: Optional[bool] = None,
        lora_domain: Optional[str] = None,
        logprobs: bool = True,
        abort_event: AbortLike = None,
        stop: Optional[list[str]] = None,
        client_stop_substr: Optional[str] = None,
        id_slot: Optional[int] = None,
        cache_prompt: bool = True,
    ) -> StreamResult:
        gen = self.chat_stream(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            enable_thinking=enable_thinking,
            lora_domain=lora_domain,
            logprobs=logprobs,
            abort_event=abort_event,
            stop=stop,
            client_stop_substr=client_stop_substr,
            id_slot=id_slot,
            cache_prompt=cache_prompt,
        )
        try:
            while True:
                next(gen)
        except StopIteration as stop_ev:
            return stop_ev.value

    def _read_log_tail(self) -> str:
        try:
            if self._log_file:
                self._log_file.flush()
            if self._log_path and self._log_path.exists():
                return self._log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
        except Exception:
            pass
        return ""

    def read_graph_splits(self) -> Optional[int]:
        """Parse `graph splits = N` from full llama-server log to detect silent CPU fallbacks."""
        import re

        try:
            if self._log_file:
                self._log_file.flush()
            if self._log_path and self._log_path.exists():
                full = self._log_path.read_text(encoding="utf-8", errors="replace")
                m = re.findall(r"graph splits\s*=\s*(\d+)", full)
                return int(m[-1]) if m else None
        except Exception:
            pass
        return None

    def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=3)
                except Exception:
                    pass
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None
        if self._log_path is not None:
            try:
                self._log_path.unlink(missing_ok=True)
            except Exception:
                pass
            self._log_path = None
        self._active_lora_key = None

    def __enter__(self) -> "UniversalEngine":
        self.start()
        return self

    def __exit__(self, *_a: Any) -> None:
        self.stop()
