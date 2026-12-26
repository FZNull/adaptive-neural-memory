"""Streaming SSE + Synchronous llama.cpp CUDA Engine for ANM-v8.1 Pure Core.

Upgrades over v8.0:
- `CancelHandle`: closes the active `http.client.HTTPConnection` socket synchronously so cooperative
  abort (Idle Hippocampus & UI Stop button) completes in <15 ms instead of ~410 ms.
- Captures `finish_reason` (`stop` vs `length`) and per-digit `digit_min_logprob` for domain-aware
  epistemic confidence calibration.
- Supports `--spec-draft-n-ubatch`, `--spec-draft-p-min`, `--override-kv`, and Session Expert Priming.
"""

from __future__ import annotations

import http.client
import json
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
    """Thread-safe cooperative cancel handle that aborts active HTTP sockets immediately (<15 ms)."""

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
    """Single-model-resident llama-server controller with SSE streaming, Top-K overrides, & Session Priming."""

    def __init__(
        self,
        server_bin: Path,
        profile: ModelProfile,
        kv_disk_dir: Optional[Path] = None,
        cache_ram_mib: int = 2048,
    ) -> None:
        self.server_bin = server_bin
        self.profile = profile
        self.kv_disk_dir = kv_disk_dir
        self.cache_ram_mib = cache_ram_mib
        self.port = _free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._proc: Optional[subprocess.Popen] = None
        self._log_file: Optional[IO[str]] = None
        self._log_path: Optional[Path] = None
        self._active_lora_key: Optional[tuple[tuple[int, float], ...]] = None
        self.startup_ms: float = 0.0
        self.warmup_ms: float = 0.0
        self.vram_used_mib: int = 0
        self.effective_moe_cache_mib: Optional[int] = None

    def _compute_safe_moe_cache_mib(self) -> Optional[int]:
        """Dynamically clamp `moe_cache_mib` to live free VRAM (empirically calibrated on RTX 4060 8 GB).

        Phase 11B proved a sharp MoE working-set cliff near ~4.1 GiB (`52.9` tok/s @ 4400 MiB vs `19.7` @ 3893 MiB),
        so we use exact measured fixed GPU overhead (~1050 MiB base + ~27 MiB/1K Q4_0 KV + ~450 MiB draft + 650 MiB WDDM/Firefox margin).
        """
        p = self.profile
        if p.moe_cache_mib is None:
            return None
        _used, free_mib = query_vram_status()
        if free_mib <= 0:
            return p.moe_cache_mib
        kv_est = int((p.ctx_size / 1024.0) * (27.0 if p.cache_type_k == "q4_0" else 52.0))
        draft_est = 450 if p.draft_model_path is not None else 0
        pinned_est = max(0, (48 - p.n_cpu_moe) * 210) if p.n_cpu_moe is not None else 0
        safe_cap = max(1800, free_mib - 1050 - kv_est - draft_est - pinned_est - 650)
        return min(p.moe_cache_mib, safe_cap)

    def start(self, timeout_s: float = 120.0) -> None:
        if self._proc is not None:
            return
        p = self.profile
        cmd = [
            str(self.server_bin),
            "-m", str(p.model_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-ngl", "99",
            "-c", str(p.ctx_size),
            "-t", str(p.threads),
            "-fa", "on",
            "-ctk", p.cache_type_k,
            "-ctv", p.cache_type_v,
            "-ub", str(p.ubatch_size),
            "--cache-reuse", "256",
            "-cram", str(self.cache_ram_mib),
            "--reasoning-format", "deepseek",
            "--no-ui",
        ]
        if self.kv_disk_dir is not None:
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
        self._proc = subprocess.Popen(cmd, stdout=self._log_file, stderr=subprocess.STDOUT, text=True)

        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            if self._proc.poll() is not None:
                rc = self._proc.returncode
                err = self._read_log_tail()
                self.stop()
                raise RuntimeError(f"llama-server failed (rc={rc}): {err[-1200:]}")
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=2) as resp:
                    if resp.status == 200 and json.loads(resp.read()).get("status") == "ok":
                        self.startup_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        break
            except Exception:
                time.sleep(0.2)
        else:
            self.stop()
            raise TimeoutError(f"llama-server did not become ready within {timeout_s}s")

        # Session Expert Priming: populates hot Spanish + Python MoE experts in VRAM BEFORE Turn 1!
        if p.needs_warmup and p.priming_prompts:
            tw = time.perf_counter()
            for pp in p.priming_prompts:
                try:
                    _ = self.chat_complete(
                        [{"role": "user", "content": pp}],
                        max_tokens=96 if "moe" in p.arch_kind else 32,
                        temperature=0.0,
                        enable_thinking=False if p.supports_thinking_toggle else None,
                        logprobs=False,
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
            headers={"Content-Type": "application/json"},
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
    ) -> Generator[dict[str, Any], None, StreamResult]:
        """Yield live SSE events (`think`, `token`) with true <15 ms socket-level cancellation."""
        if self.profile.lora_domain_ids:
            self.set_lora(lora_domain)

        payload: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "cache_prompt": True,
            "stream": True,
            "stream_options": {"include_usage": True},
            "seed": 42,
        }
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

        try:
            if abort_event is not None and abort_event.is_set():
                aborted = True
            else:
                conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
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
                            if after:
                                text_parts.append(after)
                                yield {"type": "token", "text": after}
                            continue
                        if in_inline_think:
                            think_parts.append(c_tok)
                            yield {"type": "think", "text": c_tok}
                        else:
                            text_parts.append(c_tok)
                            yield {"type": "token", "text": c_tok}
        except (OSError, http.client.HTTPException):
            if abort_event is not None and abort_event.is_set():
                aborted = True
            else:
                raise
        finally:
            if isinstance(abort_event, CancelHandle):
                abort_event.unregister(_force_close)
            try:
                conn.close()
            except Exception:
                pass

        wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        pred_n = int(timings.get("predicted_n", len(lp_vals)))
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
