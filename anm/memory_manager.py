"""Three-tier Adaptive Neural Memory Engine (VRAM <-> Pinned RAM <-> NVMe SSD).

Enforces strict VRAM and RAM byte budgets, performs real CUDA H2D/D2H transfers
(including async stream prefetching overlapped with compute), supports unbuffered
cold NVMe reads (FILE_FLAG_NO_BUFFERING) vs warm mmap reads, and tracks full
hardware transfer telemetry.
"""

from __future__ import annotations

import ctypes
import mmap
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

from anm.hw_probe import CudaDriver, read_file_unbuffered_to_bytes

Tier = Literal["SSD", "RAM", "VRAM"]
EvictionPolicy = Literal["LRU", "LFU", "COST_AWARE"]


@dataclass
class ShardEntry:
    shard_id: str
    path: Path
    size_bytes: int
    pinned: bool = False
    kind: Literal["core", "lora", "expert", "layer"] = "expert"
    tier: Tier = "SSD"
    access_count: int = 0
    last_access_ts: float = 0.0
    last_load_ms: float = 0.0
    # Backing buffers when resident in RAM or VRAM
    ram_bytes: Optional[bytearray] = None
    pinned_host_ptr: Optional[ctypes.c_void_p] = None
    vram_ptr: Optional[ctypes.c_uint64] = None


@dataclass
class MemoryTelemetry:
    ssd_bytes_read: int = 0
    ram_to_vram_bytes: int = 0
    vram_to_ram_bytes: int = 0
    ssd_read_time_s: float = 0.0
    pcie_transfer_time_s: float = 0.0
    vram_hits: int = 0
    ram_hits: int = 0
    ssd_misses: int = 0
    evictions_vram: int = 0
    evictions_ram: int = 0
    prefetch_issued: int = 0
    prefetch_hits: int = 0
    prefetch_wasted: int = 0
    peak_vram_bytes: int = 0
    peak_ram_bytes: int = 0


class TieredMemoryManager:
    """Manages neural shards across NVMe SSD, host RAM (pinned when GPU active), and GPU VRAM."""

    def __init__(
        self,
        vram_budget_bytes: int,
        ram_budget_bytes: int,
        policy: EvictionPolicy = "COST_AWARE",
        use_cuda: bool = True,
        unbuffered_nvme: bool = True,
    ) -> None:
        self.vram_budget = vram_budget_bytes
        self.ram_budget = ram_budget_bytes
        self.policy = policy
        self.unbuffered_nvme = unbuffered_nvme
        self.telemetry = MemoryTelemetry()
        self.shards: dict[str, ShardEntry] = {}
        self._lock = threading.RLock()
        self._vram_used = 0
        self._ram_used = 0
        self._prefetched_unread: set[str] = set()
        self._prefetch_futures: dict[str, Future] = {}
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="anm-prefetch")

        self.cuda: Optional[CudaDriver] = None
        self._prefetch_stream = None
        if use_cuda:
            try:
                self.cuda = CudaDriver()
                self._prefetch_stream = self.cuda.create_stream()
            except Exception:
                self.cuda = None

    def register(
        self,
        shard_id: str,
        path: Path,
        kind: Literal["core", "lora", "expert", "layer"] = "expert",
        pinned: bool = False,
    ) -> ShardEntry:
        size = os.path.getsize(path)
        entry = ShardEntry(shard_id=shard_id, path=path, size_bytes=size, pinned=pinned, kind=kind)
        with self._lock:
            self.shards[shard_id] = entry
        return entry

    @property
    def vram_used(self) -> int:
        return self._vram_used

    @property
    def ram_used(self) -> int:
        return self._ram_used

    def _eviction_score(self, e: ShardEntry) -> float:
        if self.policy == "LRU":
            return e.last_access_ts
        if self.policy == "LFU":
            return float(e.access_count)
        # COST_AWARE: prefer keeping high-frequency, expensive-to-reload, compact entries (LoRA/hot experts)
        age = max(time.perf_counter() - e.last_access_ts, 1e-4)
        size_mb = max(e.size_bytes / (1024 * 1024), 0.1)
        return (e.access_count * max(e.last_load_ms, 0.5)) / (size_mb * (1.0 + age))

    def _evict_from_vram(self, needed_bytes: int, protect_id: str) -> None:
        while self._vram_used + needed_bytes > self.vram_budget:
            candidates = [
                e for e in self.shards.values()
                if e.tier == "VRAM" and not e.pinned and e.shard_id != protect_id
            ]
            if not candidates:
                raise MemoryError(
                    f"VRAM budget ({self.vram_budget} B) exceeded even after evicting all unpinned shards "
                    f"(used={self._vram_used}, needed={needed_bytes})."
                )
            victim = min(candidates, key=self._eviction_score)
            if victim.shard_id in self._prefetched_unread:
                self._prefetched_unread.discard(victim.shard_id)
                self.telemetry.prefetch_wasted += 1
            if self.cuda and victim.vram_ptr is not None:
                self.cuda.free_device(victim.vram_ptr)
                victim.vram_ptr = None
            self._vram_used -= victim.size_bytes
            self.telemetry.evictions_vram += 1
            # Demote to RAM if host copy still exists, otherwise SSD
            if victim.ram_bytes is not None:
                victim.tier = "RAM"
            else:
                victim.tier = "SSD"

    def _evict_from_ram(self, needed_bytes: int, protect_id: str) -> None:
        while self._ram_used + needed_bytes > self.ram_budget:
            candidates = [
                e for e in self.shards.values()
                if e.ram_bytes is not None and not e.pinned and e.shard_id != protect_id and e.tier != "VRAM"
            ]
            if not candidates:
                # Allow dropping host shadow copy of unpinned VRAM shards if necessary
                candidates = [
                    e for e in self.shards.values()
                    if e.ram_bytes is not None and not e.pinned and e.shard_id != protect_id
                ]
            if not candidates:
                raise MemoryError(
                    f"RAM budget ({self.ram_budget} B) exceeded (used={self._ram_used}, needed={needed_bytes})."
                )
            victim = min(candidates, key=self._eviction_score)
            if victim.shard_id in self._prefetched_unread and victim.tier == "RAM":
                self._prefetched_unread.discard(victim.shard_id)
                self.telemetry.prefetch_wasted += 1
            self._free_host_buffer(victim)
            self._ram_used -= victim.size_bytes
            self.telemetry.evictions_ram += 1
            if victim.tier == "RAM":
                victim.tier = "SSD"

    def _free_host_buffer(self, e: ShardEntry) -> None:
        if self.cuda and e.pinned_host_ptr is not None:
            self.cuda.free_pinned(e.pinned_host_ptr)
            e.pinned_host_ptr = None
        e.ram_bytes = None

    def _read_nvme(self, e: ShardEntry) -> bytearray:
        t0 = time.perf_counter()
        if self.unbuffered_nvme and os.name == "nt":
            raw = read_file_unbuffered_to_bytes(e.path)
        else:
            with open(e.path, "rb") as f:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                try:
                    raw = bytearray(mm[:])
                finally:
                    mm.close()
        dt = time.perf_counter() - t0
        self.telemetry.ssd_bytes_read += len(raw)
        self.telemetry.ssd_read_time_s += dt
        return raw

    def _load_into_ram(self, e: ShardEntry) -> None:
        if e.ram_bytes is not None:
            return
        self._evict_from_ram(e.size_bytes, protect_id=e.shard_id)
        raw = self._read_nvme(e)
        e.ram_bytes = raw
        if self.cuda is not None:
            p = self.cuda.alloc_pinned(e.size_bytes)
            ctypes.memmove(p, (ctypes.c_char * len(raw)).from_buffer(raw), len(raw))
            e.pinned_host_ptr = p
        self._ram_used += e.size_bytes
        if self._ram_used > self.telemetry.peak_ram_bytes:
            self.telemetry.peak_ram_bytes = self._ram_used
        if e.tier == "SSD":
            e.tier = "RAM"

    def _upload_to_vram(self, e: ShardEntry, async_stream: bool = False) -> None:
        if e.tier == "VRAM":
            return
        self._evict_from_vram(e.size_bytes, protect_id=e.shard_id)
        if e.ram_bytes is None:
            self._load_into_ram(e)
        t0 = time.perf_counter()
        if self.cuda is not None:
            dptr = self.cuda.alloc_device(e.size_bytes)
            if async_stream and self._prefetch_stream is not None and e.pinned_host_ptr is not None:
                self.cuda.h2d_async(dptr, e.pinned_host_ptr, e.size_bytes, self._prefetch_stream)
                self.cuda.stream_sync(self._prefetch_stream)
            elif e.pinned_host_ptr is not None:
                self.cuda.h2d(dptr, e.pinned_host_ptr, e.size_bytes)
                self.cuda.sync()
            else:
                buf = (ctypes.c_char * len(e.ram_bytes)).from_buffer(e.ram_bytes)
                self.cuda.h2d(dptr, ctypes.byref(buf), e.size_bytes)
                self.cuda.sync()
            e.vram_ptr = dptr
        dt = time.perf_counter() - t0
        self.telemetry.ram_to_vram_bytes += e.size_bytes
        self.telemetry.pcie_transfer_time_s += dt
        self._vram_used += e.size_bytes
        if self._vram_used > self.telemetry.peak_vram_bytes:
            self.telemetry.peak_vram_bytes = self._vram_used
        e.tier = "VRAM"

    def ensure_resident(self, shard_id: str, target: Literal["RAM", "VRAM"] = "VRAM") -> tuple[ShardEntry, float]:
        """Ensure shard is resident on target tier; returns (entry, load_latency_ms)."""
        # Wait if an async prefetch for this shard is currently in flight
        fut = self._prefetch_futures.pop(shard_id, None)
        if fut is not None:
            fut.result()

        with self._lock:
            e = self.shards[shard_id]
            t0 = time.perf_counter()
            if shard_id in self._prefetched_unread:
                self._prefetched_unread.discard(shard_id)
                self.telemetry.prefetch_hits += 1

            if target == "VRAM":
                if e.tier == "VRAM":
                    self.telemetry.vram_hits += 1
                elif e.tier == "RAM":
                    self.telemetry.ram_hits += 1
                    self._upload_to_vram(e, async_stream=False)
                else:
                    self.telemetry.ssd_misses += 1
                    self._load_into_ram(e)
                    self._upload_to_vram(e, async_stream=False)
            else:  # target == "RAM" (Compute-in-Place on CPU!)
                if e.tier in ("RAM", "VRAM") and e.ram_bytes is not None:
                    self.telemetry.ram_hits += 1
                else:
                    self.telemetry.ssd_misses += 1
                    self._load_into_ram(e)

            dt_ms = (time.perf_counter() - t0) * 1000.0
            e.access_count += 1
            e.last_access_ts = time.perf_counter()
            if dt_ms > 0.05:
                e.last_load_ms = dt_ms
            return e, dt_ms

    def prefetch_async(self, shard_id: str, target: Literal["RAM", "VRAM"] = "RAM") -> None:
        """Asynchronously stage a shard from NVMe into RAM (or VRAM) without blocking compute."""
        with self._lock:
            e = self.shards.get(shard_id)
            if e is None:
                return
            if (target == "RAM" and e.ram_bytes is not None) or (target == "VRAM" and e.tier == "VRAM"):
                return
            if shard_id in self._prefetch_futures:
                return
            self.telemetry.prefetch_issued += 1

        def _worker() -> None:
            if self.cuda is not None:
                self.cuda.bind_current_thread()
            # Read NVMe off the main lock so compute threads never block on disk I/O
            raw = self._read_nvme(e)
            with self._lock:
                if e.ram_bytes is None:
                    self._evict_from_ram(e.size_bytes, protect_id=e.shard_id)
                    e.ram_bytes = raw
                    if self.cuda is not None:
                        p = self.cuda.alloc_pinned(e.size_bytes)
                        ctypes.memmove(p, (ctypes.c_char * len(raw)).from_buffer(raw), len(raw))
                        e.pinned_host_ptr = p
                    self._ram_used += e.size_bytes
                    if self._ram_used > self.telemetry.peak_ram_bytes:
                        self.telemetry.peak_ram_bytes = self._ram_used
                    if e.tier == "SSD":
                        e.tier = "RAM"
                if target == "VRAM" and e.tier != "VRAM":
                    self._upload_to_vram(e, async_stream=True)
                self._prefetched_unread.add(shard_id)

        self._prefetch_futures[shard_id] = self._executor.submit(_worker)

    def readback_vram_bytes(self, shard_id: str) -> bytes:
        """Read back exact bytes from GPU VRAM (used to verify DMA transfer integrity)."""
        with self._lock:
            e = self.shards[shard_id]
            if not self.cuda or e.vram_ptr is None:
                return bytes(e.ram_bytes or b"")
            out = bytearray(e.size_bytes)
            buf = (ctypes.c_char * e.size_bytes).from_buffer(out)
            self.cuda.d2h(ctypes.byref(buf), e.vram_ptr, e.size_bytes)
            self.cuda.sync()
            self.telemetry.vram_to_ram_bytes += e.size_bytes
            return bytes(out)

    def flush_unpinned(self) -> None:
        """Drop all unpinned shards back to SSD (useful between isolated benchmark runs)."""
        for fut in list(self._prefetch_futures.values()):
            fut.result()
        self._prefetch_futures.clear()
        with self._lock:
            self._prefetched_unread.clear()
            for e in self.shards.values():
                if e.pinned:
                    continue
                if e.tier == "VRAM":
                    if self.cuda and e.vram_ptr is not None:
                        self.cuda.free_device(e.vram_ptr)
                        e.vram_ptr = None
                    self._vram_used -= e.size_bytes
                if e.ram_bytes is not None:
                    self._free_host_buffer(e)
                    self._ram_used -= e.size_bytes
                e.tier = "SSD"

    def close(self) -> None:
        for fut in list(self._prefetch_futures.values()):
            fut.result()
        self._prefetch_futures.clear()
        self._executor.shutdown(wait=True)
        with self._lock:
            for e in self.shards.values():
                if self.cuda and e.vram_ptr is not None:
                    self.cuda.free_device(e.vram_ptr)
                    e.vram_ptr = None
                self._free_host_buffer(e)
                e.tier = "SSD"
            self._vram_used = 0
            self._ram_used = 0
            if self.cuda is not None:
                if self._prefetch_stream is not None:
                    self.cuda.destroy_stream(self._prefetch_stream)
                    self._prefetch_stream = None
                self.cuda.close()
                self.cuda = None
