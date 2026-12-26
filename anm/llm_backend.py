"""Real llama.cpp CUDA server backend for ANM-v2 (CEMA) Phase 2.

Manages llama-server.exe over local HTTP using only Python stdlib, exposing:
- Exact per-request prefill/decode timings and KV-cache prefix reuse (`cache_n`).
- Native LoRA hot-swapping (`/lora-adapters` + per-request `lora` scales).
- Live GPU VRAM monitoring via nvidia-smi.
"""

from __future__ import annotations

import json
import socket
import struct
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, IO, Optional

import numpy as np


def save_tensors_to_gguf_lora(
    path: str | Path,
    tensors: list[tuple[str, tuple[int, int], np.ndarray]],
    architecture: str = "qwen2",
    alpha: float = 16.0,
) -> Path:
    """Serialize explicit (gguf_name, (ne0, ne1), fp16_array) LoRA tensors into a valid GGUF v3 adapter."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def pack_str(s: str) -> bytes:
        bs = s.encode("utf-8")
        return struct.pack("<Q", len(bs)) + bs

    kvs = [
        ("general.type", 8, pack_str("adapter")),
        ("general.architecture", 8, pack_str(architecture)),
        ("adapter.type", 8, pack_str("lora")),
        ("adapter.lora.alpha", 6, struct.pack("<f", float(alpha))),
    ]

    header = bytearray()
    header += struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kvs))
    for k, vtype, vbytes in kvs:
        header += pack_str(k) + struct.pack("<I", vtype) + vbytes

    align = 32
    offset = 0
    for name, (ne0, ne1), arr in tensors:
        arr_f16 = np.ascontiguousarray(arr, dtype=np.float16)
        header += pack_str(name)
        header += struct.pack("<IQQIQ", 2, ne0, ne1, 1, offset)  # type=1 is GGML_TYPE_F16
        sz = arr_f16.nbytes
        offset += ((sz + align - 1) // align) * align

    pad_hdr = (-len(header)) % align
    header += b"\x00" * pad_hdr

    with open(out_path, "wb") as f:
        f.write(header)
        for _name, _dims, arr in tensors:
            raw = np.ascontiguousarray(arr, dtype=np.float16).tobytes()
            f.write(raw)
            pad = (-len(raw)) % align
            if pad:
                f.write(b"\x00" * pad)
    return out_path


def write_gguf_lora_adapter(
    path: str | Path,
    architecture: str = "qwen2",
    n_layers: int = 28,
    rank: int = 16,
    alpha: float = 16.0,
    hidden_dim: int = 3584,
    kv_dim: int = 512,
    seed: int = 42,
) -> Path:
    """Write a valid GGUF v3 FP16 LoRA adapter (attn Q/K/V/O across all layers) for llama-server.

    Uses small random A and zero-initialized B (standard LoRA init) so the adapter exercises
    real CUDA LoRA kernels, VRAM allocation, and hot-swap paths without perturbing base quality.
    """
    rng = np.random.default_rng(seed)

    # GGML tensor dims are (ne0=in_dim, ne1=out_dim)
    targets = [
        ("attn_q.weight", hidden_dim, hidden_dim),
        ("attn_k.weight", hidden_dim, kv_dim),
        ("attn_v.weight", hidden_dim, kv_dim),
        ("attn_output.weight", hidden_dim, hidden_dim),
    ]
    tensors: list[tuple[str, tuple[int, int], np.ndarray]] = []
    for layer in range(n_layers):
        for suffix, in_d, out_d in targets:
            a = (rng.standard_normal((rank, in_d)) * 0.005).astype(np.float16)
            b = np.zeros((out_d, rank), dtype=np.float16)
            tensors.append((f"blk.{layer}.{suffix}.lora_a", (in_d, rank), a))
            tensors.append((f"blk.{layer}.{suffix}.lora_b", (rank, out_d), b))
    return save_tensors_to_gguf_lora(path, tensors, architecture=architecture, alpha=alpha)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def query_vram_used_mib() -> Optional[int]:
    """Read current GPU VRAM usage in MiB from nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int
    cached_tokens: int
    predicted_tokens: int
    prompt_ms: float
    predicted_ms: float
    prompt_tps: float
    decode_tps: float
    wall_ms: float
    draft_n: int = 0
    draft_n_accepted: int = 0
    mean_logprob: Optional[float] = None
    min_logprob: Optional[float] = None
    low_conf_tokens: int = 0


def _summarize_logprobs(choice: dict[str, Any]) -> tuple[Optional[float], Optional[float], int]:
    """Extract (mean_logprob, min_logprob, low_conf_count) from OpenAI-style llama-server logprobs."""
    lp_obj = choice.get("logprobs")
    if not isinstance(lp_obj, dict):
        return None, None, 0
    content = lp_obj.get("content")
    if not isinstance(content, list) or not content:
        return None, None, 0
    vals = [float(item["logprob"]) for item in content if isinstance(item, dict) and item.get("logprob") is not None]
    if not vals:
        return None, None, 0
    mean_lp = round(sum(vals) / len(vals), 4)
    min_lp = round(min(vals), 4)
    low_cnt = sum(1 for v in vals if v < -1.5)
    return mean_lp, min_lp, low_cnt


class LlamaServerBackend:
    """Lifecycle and HTTP client wrapper for llama.cpp's llama-server.exe."""

    def __init__(
        self,
        server_bin: str | Path,
        model_path: str | Path,
        n_gpu_layers: int = 99,
        ctx_size: int = 4096,
        threads: int = 4,
        flash_attn: bool = True,
        cache_type_k: str = "q8_0",
        cache_type_v: str = "q8_0",
        ubatch_size: int = 256,
        lora_paths: Optional[list[str | Path]] = None,
        lora_init_without_apply: bool = True,
        n_cpu_moe: Optional[int] = None,
        cpu_moe: bool = False,
        moe_cache_mib: Optional[int] = None,
        moe_cache_cpu_share: Optional[float] = None,
        moe_cache_fit: bool = False,
        spec_type: Optional[str] = None,
        draft_model_path: Optional[str | Path] = None,
        draft_n_max: Optional[int] = None,
        draft_n_min: Optional[int] = None,
        draft_ngl: Optional[int] = None,
        draft_p_min: Optional[float] = None,
        lookup_cache_dynamic: Optional[str | Path] = None,
        cache_ram_mib: Optional[int] = None,
        cache_disk_dir: Optional[str | Path] = None,
        port: Optional[int] = None,
    ) -> None:
        self.server_bin = Path(server_bin)
        self.model_path = Path(model_path)
        self.n_gpu_layers = n_gpu_layers
        self.ctx_size = ctx_size
        self.threads = threads
        self.flash_attn = flash_attn
        self.cache_type_k = cache_type_k
        self.cache_type_v = cache_type_v
        self.ubatch_size = ubatch_size
        self.lora_paths = [Path(p) for p in (lora_paths or [])]
        self.lora_init_without_apply = lora_init_without_apply
        self.n_cpu_moe = n_cpu_moe
        self.cpu_moe = cpu_moe
        self.moe_cache_mib = moe_cache_mib
        self.moe_cache_cpu_share = moe_cache_cpu_share
        self.moe_cache_fit = moe_cache_fit
        self.spec_type = spec_type
        self.draft_model_path = Path(draft_model_path) if draft_model_path else None
        self.draft_n_max = draft_n_max
        self.draft_n_min = draft_n_min
        self.draft_ngl = draft_ngl
        self.draft_p_min = draft_p_min
        self.lookup_cache_dynamic = Path(lookup_cache_dynamic) if lookup_cache_dynamic else None
        self.cache_ram_mib = cache_ram_mib
        self.cache_disk_dir = Path(cache_disk_dir) if cache_disk_dir else None
        self.port = port or _find_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._proc: Optional[subprocess.Popen] = None
        self._log_file: Optional[IO[str]] = None
        self._log_path: Optional[Path] = None
        self.startup_ms: float = 0.0
        self.vram_used_mib: Optional[int] = None
        self._active_lora_key: Optional[tuple[tuple[int, float], ...]] = None

    def start(self, timeout_s: float = 120.0) -> None:
        if self._proc is not None:
            return
        if not self.server_bin.exists():
            raise FileNotFoundError(f"llama-server binary not found: {self.server_bin}")
        if not self.model_path.exists():
            raise FileNotFoundError(f"GGUF model not found: {self.model_path}")

        cmd = [
            str(self.server_bin),
            "-m", str(self.model_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-ngl", str(self.n_gpu_layers),
            "-c", str(self.ctx_size),
            "-t", str(self.threads),
            "-fa", "on" if self.flash_attn else "off",
            "-ctk", self.cache_type_k,
            "-ctv", self.cache_type_v,
            "-ub", str(self.ubatch_size),
            "--cache-reuse", "256",
            "--no-ui",
        ]
        if self.cpu_moe:
            cmd.append("--cpu-moe")
        elif self.n_cpu_moe is not None:
            cmd.extend(["--n-cpu-moe", str(self.n_cpu_moe)])
        if self.moe_cache_mib is not None:
            cmd.extend(["--moe-cache-mib", str(self.moe_cache_mib)])
        if self.moe_cache_cpu_share is not None:
            cmd.extend(["--moe-cache-cpu-share", str(self.moe_cache_cpu_share)])
        if self.moe_cache_fit:
            cmd.append("--moe-cache-fit")
        if self.spec_type:
            cmd.extend(["--spec-type", self.spec_type])
        if self.draft_model_path is not None:
            if not self.draft_model_path.exists():
                raise FileNotFoundError(f"Draft GGUF not found: {self.draft_model_path}")
            cmd.extend(["-md", str(self.draft_model_path)])
            cmd.extend(["-ctkd", self.cache_type_k, "-ctvd", self.cache_type_v])
        if self.draft_n_max is not None:
            cmd.extend(["--spec-draft-n-max", str(self.draft_n_max)])
        if self.draft_n_min is not None:
            cmd.extend(["--spec-draft-n-min", str(self.draft_n_min)])
        if self.draft_ngl is not None:
            cmd.extend(["-ngld", str(self.draft_ngl)])
        if self.draft_p_min is not None:
            cmd.extend(["--spec-draft-p-min", str(self.draft_p_min)])
        if self.lookup_cache_dynamic is not None:
            self.lookup_cache_dynamic.parent.mkdir(parents=True, exist_ok=True)
            cmd.extend(["-lcd", str(self.lookup_cache_dynamic)])
        if self.cache_ram_mib is not None:
            cmd.extend(["-cram", str(self.cache_ram_mib)])
        if self.cache_disk_dir is not None:
            self.cache_disk_dir.mkdir(parents=True, exist_ok=True)
            cmd.extend(["-cdisk", str(self.cache_disk_dir)])
        for lp in self.lora_paths:
            cmd.extend(["--lora", str(lp)])
        if self.lora_paths and self.lora_init_without_apply:
            cmd.append("--lora-init-without-apply")

        # Redirect stdout/stderr to a temp file instead of PIPE so long multi-request runs never deadlock
        # when Windows' 64 KiB anonymous pipe buffer fills up.
        tmp = tempfile.NamedTemporaryFile(mode="w", prefix="llama_srv_", suffix=".log", delete=False, encoding="utf-8")
        self._log_file = tmp
        self._log_path = Path(tmp.name)

        t0 = time.perf_counter()
        self._proc = subprocess.Popen(
            cmd,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )

        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            if self._proc.poll() is not None:
                rc = self._proc.returncode
                err = self._read_log_tail()
                self.stop()
                raise RuntimeError(f"llama-server exited early (rc={rc}): {err[-1200:]}")
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=2) as resp:
                    if resp.status == 200:
                        body = json.loads(resp.read().decode("utf-8"))
                        if body.get("status") == "ok":
                            self.startup_ms = (time.perf_counter() - t0) * 1000.0
                            self.vram_used_mib = query_vram_used_mib()
                            return
            except Exception:
                time.sleep(0.25)
        self.stop()
        raise TimeoutError(f"llama-server failed to become ready within {timeout_s}s")

    def _post_json(self, path: str, payload: Any, timeout_s: float = 180.0) -> Any:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _get_json(self, path: str, timeout_s: float = 15.0) -> Any:
        with urllib.request.urlopen(f"{self.base_url}{path}", timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def list_lora_adapters(self) -> list[dict]:
        return self._get_json("/lora-adapters")

    def set_lora_adapters(self, scales: list[dict[str, Any]], force: bool = False) -> tuple[Any, float]:
        """Hot-swap LoRA adapter scales via POST /lora-adapters (cached to avoid redundant switches)."""
        key = tuple((int(x["id"]), round(float(x["scale"]), 4)) for x in scales)
        if not force and key == self._active_lora_key:
            return {"cached": True}, 0.0
        t0 = time.perf_counter()
        res = self._post_json("/lora-adapters", scales)
        self._active_lora_key = key
        return res, (time.perf_counter() - t0) * 1000.0

    def raw_complete(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.0,
        cache_prompt: bool = True,
        lora: Optional[list[dict[str, Any]]] = None,
        stop: Optional[list[str]] = None,
    ) -> GenerationResult:
        """Native /completion call returning exact KV cache hit counts (`tokens_cached`)."""
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": temperature,
            "cache_prompt": cache_prompt,
            "seed": 42,
        }
        if lora is not None:
            payload["lora"] = lora
        if stop:
            payload["stop"] = stop

        t0 = time.perf_counter()
        data = self._post_json("/completion", payload)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        tim = data.get("timings", {})
        return GenerationResult(
            text=data.get("content", ""),
            prompt_tokens=int(tim.get("prompt_n", data.get("tokens_evaluated", 0))),
            cached_tokens=int(tim.get("cache_n", data.get("tokens_cached", 0))),
            predicted_tokens=int(tim.get("predicted_n", data.get("tokens_predicted", 0))),
            prompt_ms=float(tim.get("prompt_ms", 0.0)),
            predicted_ms=float(tim.get("predicted_ms", 0.0)),
            prompt_tps=float(tim.get("prompt_per_second", 0.0)),
            decode_tps=float(tim.get("predicted_per_second", 0.0)),
            wall_ms=wall_ms,
            draft_n=int(tim.get("draft_n", 0)),
            draft_n_accepted=int(tim.get("draft_n_accepted", 0)),
        )

    def chat_complete(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.0,
        cache_prompt: bool = True,
        lora: Optional[list[dict[str, Any]]] = None,
        response_format: Optional[dict[str, Any]] = None,
        logprobs: bool = False,
        enable_thinking: Optional[bool] = None,
    ) -> GenerationResult:
        """OpenAI-compatible /v1/chat/completions with timings, logprob uncertainty & safe LoRA switching."""
        if lora is not None:
            self.set_lora_adapters(lora)
        payload: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "cache_prompt": cache_prompt,
            "seed": 42,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        if logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = 1
        if enable_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}

        t0 = time.perf_counter()
        data = self._post_json("/v1/chat/completions", payload)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        choice = data["choices"][0]
        text = choice["message"]["content"] or ""
        mean_lp, min_lp, low_cnt = _summarize_logprobs(choice)
        tim = data.get("timings", {})
        return GenerationResult(
            text=text,
            prompt_tokens=int(tim.get("prompt_n", 0)),
            cached_tokens=int(tim.get("cache_n", 0)),
            predicted_tokens=int(tim.get("predicted_n", 0)),
            prompt_ms=float(tim.get("prompt_ms", 0.0)),
            predicted_ms=float(tim.get("predicted_ms", 0.0)),
            prompt_tps=float(tim.get("prompt_per_second", 0.0)),
            decode_tps=float(tim.get("predicted_per_second", 0.0)),
            wall_ms=wall_ms,
            draft_n=int(tim.get("draft_n", 0)),
            draft_n_accepted=int(tim.get("draft_n_accepted", 0)),
            mean_logprob=mean_lp,
            min_logprob=min_lp,
            low_conf_tokens=low_cnt,
        )

    def _read_log_tail(self) -> str:
        if self._log_file is not None:
            try:
                self._log_file.flush()
            except Exception:
                pass
        if self._log_path and self._log_path.exists():
            try:
                return self._log_path.read_text(encoding="utf-8", errors="replace")
            except Exception:
                return ""
        return ""

    def stop(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=8)
            except Exception:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=3)
                except Exception:
                    pass
            finally:
                self._proc = None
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

    def __enter__(self) -> "LlamaServerBackend":
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.stop()
