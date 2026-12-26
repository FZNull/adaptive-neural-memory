"""Empirical hardware calibration for RTX 4060 (CUDA Driver API), DDR4 RAM, and NVMe SSD.

Uses only Python stdlib + ctypes + numpy so it runs cleanly with zero third-party
GPU framework dependencies, while enforcing strict memory caps to stay safe on a
live desktop system.
"""

from __future__ import annotations

import ctypes
import json
import mmap
import os
import platform
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np

# CUDA Driver API constants / types
CUresult = ctypes.c_int
CUdevice = ctypes.c_int
CUcontext = ctypes.c_void_p
CUstream = ctypes.c_void_p
CUevent = ctypes.c_void_p
CUdeviceptr = ctypes.c_uint64


class CudaDriver:
    """Minimal ctypes binding to nvcuda.dll (CUDA Driver API)."""

    def __init__(self) -> None:
        self.lib = ctypes.CDLL("nvcuda.dll")
        self._bind()
        self._check(self.lib.cuInit(0), "cuInit")
        self.dev = CUdevice(0)
        self._check(self.lib.cuDeviceGet(ctypes.byref(self.dev), 0), "cuDeviceGet")
        self.ctx = CUcontext()
        self._check(self.lib.cuCtxCreate_v2(ctypes.byref(self.ctx), 0, self.dev), "cuCtxCreate_v2")
        self._closed = False

    def _bind(self) -> None:
        L = self.lib
        L.cuInit.argtypes = [ctypes.c_uint]
        L.cuInit.restype = CUresult
        L.cuDeviceGet.argtypes = [ctypes.POINTER(CUdevice), ctypes.c_int]
        L.cuDeviceGet.restype = CUresult
        L.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, CUdevice]
        L.cuDeviceGetName.restype = CUresult
        L.cuCtxCreate_v2.argtypes = [ctypes.POINTER(CUcontext), ctypes.c_uint, CUdevice]
        L.cuCtxCreate_v2.restype = CUresult
        L.cuCtxSetCurrent.argtypes = [CUcontext]
        L.cuCtxSetCurrent.restype = CUresult
        L.cuCtxDestroy_v2.argtypes = [CUcontext]
        L.cuCtxDestroy_v2.restype = CUresult
        L.cuCtxSynchronize.argtypes = []
        L.cuCtxSynchronize.restype = CUresult
        L.cuMemGetInfo_v2.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        L.cuMemGetInfo_v2.restype = CUresult
        L.cuMemAlloc_v2.argtypes = [ctypes.POINTER(CUdeviceptr), ctypes.c_size_t]
        L.cuMemAlloc_v2.restype = CUresult
        L.cuMemFree_v2.argtypes = [CUdeviceptr]
        L.cuMemFree_v2.restype = CUresult
        L.cuMemAllocHost_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        L.cuMemAllocHost_v2.restype = CUresult
        L.cuMemFreeHost.argtypes = [ctypes.c_void_p]
        L.cuMemFreeHost.restype = CUresult
        L.cuMemcpyHtoD_v2.argtypes = [CUdeviceptr, ctypes.c_void_p, ctypes.c_size_t]
        L.cuMemcpyHtoD_v2.restype = CUresult
        L.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, CUdeviceptr, ctypes.c_size_t]
        L.cuMemcpyDtoH_v2.restype = CUresult
        L.cuMemcpyDtoD_v2.argtypes = [CUdeviceptr, CUdeviceptr, ctypes.c_size_t]
        L.cuMemcpyDtoD_v2.restype = CUresult
        L.cuMemcpyHtoDAsync_v2.argtypes = [CUdeviceptr, ctypes.c_void_p, ctypes.c_size_t, CUstream]
        L.cuMemcpyHtoDAsync_v2.restype = CUresult
        L.cuStreamCreate.argtypes = [ctypes.POINTER(CUstream), ctypes.c_uint]
        L.cuStreamCreate.restype = CUresult
        L.cuStreamSynchronize.argtypes = [CUstream]
        L.cuStreamSynchronize.restype = CUresult
        L.cuStreamDestroy_v2.argtypes = [CUstream]
        L.cuStreamDestroy_v2.restype = CUresult
        L.cuEventCreate.argtypes = [ctypes.POINTER(CUevent), ctypes.c_uint]
        L.cuEventCreate.restype = CUresult
        L.cuEventRecord.argtypes = [CUevent, CUstream]
        L.cuEventRecord.restype = CUresult
        L.cuEventSynchronize.argtypes = [CUevent]
        L.cuEventSynchronize.restype = CUresult
        L.cuEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), CUevent, CUevent]
        L.cuEventElapsedTime.restype = CUresult
        L.cuEventDestroy_v2.argtypes = [CUevent]
        L.cuEventDestroy_v2.restype = CUresult

    @staticmethod
    def _check(err: int, op: str) -> None:
        if err != 0:
            raise RuntimeError(f"CUDA Driver error {err} in {op}")

    def device_name(self) -> str:
        buf = ctypes.create_string_buffer(256)
        self._check(self.lib.cuDeviceGetName(buf, 256, self.dev), "cuDeviceGetName")
        return buf.value.decode("utf-8", errors="replace")

    def mem_info(self) -> tuple[int, int]:
        free_b, total_b = ctypes.c_size_t(), ctypes.c_size_t()
        self._check(self.lib.cuMemGetInfo_v2(ctypes.byref(free_b), ctypes.byref(total_b)), "cuMemGetInfo_v2")
        return int(free_b.value), int(total_b.value)

    def alloc_device(self, nbytes: int) -> CUdeviceptr:
        ptr = CUdeviceptr()
        self._check(self.lib.cuMemAlloc_v2(ctypes.byref(ptr), nbytes), "cuMemAlloc_v2")
        return ptr

    def free_device(self, ptr: CUdeviceptr) -> None:
        if ptr.value:
            self._check(self.lib.cuMemFree_v2(ptr), "cuMemFree_v2")

    def alloc_pinned(self, nbytes: int) -> ctypes.c_void_p:
        ptr = ctypes.c_void_p()
        self._check(self.lib.cuMemAllocHost_v2(ctypes.byref(ptr), nbytes), "cuMemAllocHost_v2")
        return ptr

    def free_pinned(self, ptr: ctypes.c_void_p) -> None:
        if ptr.value:
            self._check(self.lib.cuMemFreeHost(ptr), "cuMemFreeHost")

    def create_stream(self) -> CUstream:
        s = CUstream()
        self._check(self.lib.cuStreamCreate(ctypes.byref(s), 0), "cuStreamCreate")
        return s

    def destroy_stream(self, s: CUstream) -> None:
        if s.value:
            self._check(self.lib.cuStreamDestroy_v2(s), "cuStreamDestroy_v2")

    def stream_sync(self, s: CUstream) -> None:
        self._check(self.lib.cuStreamSynchronize(s), "cuStreamSynchronize")

    def h2d(self, dst: CUdeviceptr, src_ptr: int | ctypes.c_void_p, nbytes: int) -> None:
        self._check(self.lib.cuMemcpyHtoD_v2(dst, src_ptr, nbytes), "cuMemcpyHtoD_v2")

    def h2d_async(self, dst: CUdeviceptr, src_ptr: int | ctypes.c_void_p, nbytes: int, stream: CUstream) -> None:
        self._check(self.lib.cuMemcpyHtoDAsync_v2(dst, src_ptr, nbytes, stream), "cuMemcpyHtoDAsync_v2")

    def d2h(self, dst_ptr: int | ctypes.c_void_p, src: CUdeviceptr, nbytes: int) -> None:
        self._check(self.lib.cuMemcpyDtoH_v2(dst_ptr, src, nbytes), "cuMemcpyDtoH_v2")

    def d2d(self, dst: CUdeviceptr, src: CUdeviceptr, nbytes: int) -> None:
        self._check(self.lib.cuMemcpyDtoD_v2(dst, src, nbytes), "cuMemcpyDtoD_v2")

    def bind_current_thread(self) -> None:
        self._check(self.lib.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")

    def sync(self) -> None:
        self._check(self.lib.cuCtxSynchronize(), "cuCtxSynchronize")

    def time_gpu_op(self, fn) -> float:
        """Measure GPU op duration in seconds using CUDA events."""
        ev0, ev1 = CUevent(), CUevent()
        self._check(self.lib.cuEventCreate(ctypes.byref(ev0), 0), "cuEventCreate")
        self._check(self.lib.cuEventCreate(ctypes.byref(ev1), 0), "cuEventCreate")
        try:
            self._check(self.lib.cuEventRecord(ev0, None), "cuEventRecord")
            fn()
            self._check(self.lib.cuEventRecord(ev1, None), "cuEventRecord")
            self._check(self.lib.cuEventSynchronize(ev1), "cuEventSynchronize")
            ms = ctypes.c_float()
            self._check(self.lib.cuEventElapsedTime(ctypes.byref(ms), ev0, ev1), "cuEventElapsedTime")
            return float(ms.value) / 1000.0
        finally:
            self.lib.cuEventDestroy_v2(ev0)
            self.lib.cuEventDestroy_v2(ev1)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.lib.cuCtxDestroy_v2(self.ctx)


# Win32 unbuffered direct I/O helpers (bypasses OS page cache for honest NVMe reads)
GENERIC_READ = 0x80000000
FILE_SHARE_READ = 0x00000001
OPEN_EXISTING = 3
FILE_FLAG_NO_BUFFERING = 0x20000000
FILE_FLAG_SEQUENTIAL_SCAN = 0x08000000
MEM_COMMIT = 0x1000
MEM_RESERVE = 0x2000
MEM_RELEASE = 0x8000
PAGE_READWRITE = 0x04
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value


def read_file_unbuffered(path: str | Path, chunk_bytes: int = 4 * 1024 * 1024) -> tuple[int, float]:
    """Read an entire file bypassing Windows OS page cache (FILE_FLAG_NO_BUFFERING).

    Returns (bytes_read, elapsed_seconds). File size should be a multiple of 4096 bytes.
    """
    k32 = ctypes.windll.kernel32
    k32.CreateFileW.restype = ctypes.c_void_p
    k32.CreateFileW.argtypes = [
        ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
    ]
    k32.VirtualAlloc.restype = ctypes.c_void_p
    k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
    k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
    k32.ReadFile.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p,
    ]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]

    chunk_bytes = max(4096, (chunk_bytes // 4096) * 4096)
    handle = k32.CreateFileW(
        str(path), GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING,
        FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN, None,
    )
    if handle == INVALID_HANDLE_VALUE:
        raise OSError(f"CreateFileW failed for {path}: winerr={ctypes.GetLastError()}")

    buf = k32.VirtualAlloc(None, chunk_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
    if not buf:
        k32.CloseHandle(handle)
        raise MemoryError("VirtualAlloc failed")

    total = 0
    read_out = ctypes.c_uint32(0)
    t0 = time.perf_counter()
    try:
        while True:
            ok = k32.ReadFile(handle, buf, chunk_bytes, ctypes.byref(read_out), None)
            if not ok:
                raise OSError(f"ReadFile failed: winerr={ctypes.GetLastError()}")
            n = int(read_out.value)
            if n == 0:
                break
            total += n
    finally:
        t1 = time.perf_counter()
        k32.VirtualFree(buf, 0, MEM_RELEASE)
        k32.CloseHandle(handle)
    return total, t1 - t0


def read_file_unbuffered_to_bytes(path: str | Path, chunk_bytes: int = 4 * 1024 * 1024) -> bytearray:
    """Read a 4 KiB-aligned file directly from NVMe bypassing OS cache into a bytearray."""
    file_size = os.path.getsize(path)
    aligned_size = ((file_size + 4095) // 4096) * 4096
    k32 = ctypes.windll.kernel32
    k32.CreateFileW.restype = ctypes.c_void_p
    k32.CreateFileW.argtypes = [
        ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
    ]
    k32.VirtualAlloc.restype = ctypes.c_void_p
    k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
    k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
    k32.ReadFile.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p,
    ]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]

    chunk_bytes = max(4096, (chunk_bytes // 4096) * 4096)
    handle = k32.CreateFileW(
        str(path), GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING,
        FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN, None,
    )
    if handle == INVALID_HANDLE_VALUE:
        raise OSError(f"CreateFileW failed for {path}: winerr={ctypes.GetLastError()}")

    buf = k32.VirtualAlloc(None, chunk_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
    if not buf:
        k32.CloseHandle(handle)
        raise MemoryError("VirtualAlloc failed")

    out = bytearray(aligned_size)
    dst_arr = (ctypes.c_ubyte * aligned_size).from_buffer(out)
    dst_base = ctypes.addressof(dst_arr)
    pos = 0
    read_out = ctypes.c_uint32(0)
    try:
        while True:
            ok = k32.ReadFile(handle, buf, chunk_bytes, ctypes.byref(read_out), None)
            if not ok:
                raise OSError(f"ReadFile failed: winerr={ctypes.GetLastError()}")
            n = int(read_out.value)
            if n == 0:
                break
            ctypes.memmove(dst_base + pos, buf, n)
            pos += n
    finally:
        del dst_arr
        k32.VirtualFree(buf, 0, MEM_RELEASE)
        k32.CloseHandle(handle)
    return out[:file_size]


def read_random_blocks_unbuffered(path: str | Path, block_bytes: int = 65536, count: int = 256) -> tuple[int, float]:
    """Read random aligned blocks bypassing OS page cache (simulates unbundled sparse disk fetch)."""
    k32 = ctypes.windll.kernel32
    k32.CreateFileW.restype = ctypes.c_void_p
    k32.CreateFileW.argtypes = [
        ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
    ]
    k32.VirtualAlloc.restype = ctypes.c_void_p
    k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
    k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
    k32.ReadFile.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p,
    ]
    k32.SetFilePointerEx.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_uint32,
    ]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]

    file_size = os.path.getsize(path)
    num_blocks = file_size // block_bytes
    rng = np.random.default_rng(42)
    offsets = rng.integers(0, num_blocks, size=count) * block_bytes

    handle = k32.CreateFileW(
        str(path), GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING,
        FILE_FLAG_NO_BUFFERING, None,
    )
    if handle == INVALID_HANDLE_VALUE:
        raise OSError(f"CreateFileW failed: winerr={ctypes.GetLastError()}")

    buf = k32.VirtualAlloc(None, block_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
    if not buf:
        k32.CloseHandle(handle)
        raise MemoryError("VirtualAlloc failed")

    total = 0
    read_out = ctypes.c_uint32(0)
    new_pos = ctypes.c_int64(0)
    t0 = time.perf_counter()
    try:
        for off in offsets:
            k32.SetFilePointerEx(handle, int(off), ctypes.byref(new_pos), 0)
            ok = k32.ReadFile(handle, buf, block_bytes, ctypes.byref(read_out), None)
            if not ok:
                raise OSError(f"ReadFile failed: winerr={ctypes.GetLastError()}")
            total += int(read_out.value)
    finally:
        t1 = time.perf_counter()
        k32.VirtualFree(buf, 0, MEM_RELEASE)
        k32.CloseHandle(handle)
    return total, t1 - t0


@dataclass
class HardwareProfile:
    gpu_name: str
    vram_total_gb: float
    vram_free_at_probe_gb: float
    vram_d2d_gb_s: float
    pcie_pinned_h2d_gb_s: float
    pcie_pinned_d2h_gb_s: float
    pcie_pageable_h2d_gb_s: float
    pcie_small_4mb_latency_ms: float
    pcie_async_overlap_speedup: float
    ram_seq_copy_gb_s: float
    cpu_fp32_matvec_gb_s: float
    cpu_fp32_matmul_gflops: float
    nvme_cold_seq_4mb_gb_s: float
    nvme_cold_rand_64kb_gb_s: float
    nvme_mmap_warm_gb_s: float
    probe_note: str


def run_hardware_probe(
    work_dir: str | Path | None = None,
    gpu_buf_mb: int = 48,
    nvme_file_mb: int = 128,
) -> HardwareProfile:
    """Measure real empirical bandwidths and latencies on the local machine."""
    # 1) CUDA GPU VRAM & PCIe benchmarks (small safe allocation <= 96 MiB total)
    cuda = CudaDriver()
    try:
        gpu_name = cuda.device_name()
        vram_free_b, vram_total_b = cuda.mem_info()
        nbytes = gpu_buf_mb * 1024 * 1024

        d_a = cuda.alloc_device(nbytes)
        d_b = cuda.alloc_device(nbytes)
        h_pin = cuda.alloc_pinned(nbytes)
        h_page = np.empty(nbytes, dtype=np.uint8)
        h_page[:] = 0x5A
        ctypes.memset(h_pin, 0x5A, nbytes)
        try:
            # Warmup
            cuda.h2d(d_a, h_pin, nbytes)
            cuda.d2d(d_b, d_a, nbytes)
            cuda.sync()

            # VRAM D2D (2x bytes moved: read + write)
            iters = 10
            dt_d2d = cuda.time_gpu_op(lambda: [cuda.d2d(d_b, d_a, nbytes) for _ in range(iters)])
            vram_d2d_gb_s = (2.0 * nbytes * iters) / dt_d2d / 1e9

            # Pinned H2D
            iters_pcie = 8
            dt_h2d = cuda.time_gpu_op(lambda: [cuda.h2d(d_a, h_pin, nbytes) for _ in range(iters_pcie)])
            pcie_pinned_h2d_gb_s = (nbytes * iters_pcie) / dt_h2d / 1e9

            # Pinned D2H
            dt_d2h = cuda.time_gpu_op(lambda: [cuda.d2h(h_pin, d_a, nbytes) for _ in range(iters_pcie)])
            pcie_pinned_d2h_gb_s = (nbytes * iters_pcie) / dt_d2h / 1e9

            # Pageable H2D
            iters_page = 6
            t0 = time.perf_counter()
            for _ in range(iters_page):
                cuda.h2d(d_a, h_page.ctypes.data, nbytes)
            cuda.sync()
            dt_page = time.perf_counter() - t0
            pcie_pageable_h2d_gb_s = (nbytes * iters_page) / dt_page / 1e9

            # Small LoRA-sized transfer latency (4 MiB)
            small_b = 4 * 1024 * 1024
            iters_s = 20
            dt_s = cuda.time_gpu_op(lambda: [cuda.h2d(d_a, h_pin, small_b) for _ in range(iters_s)])
            pcie_small_4mb_latency_ms = (dt_s / iters_s) * 1000.0

            # Async H2D overlapped with CPU matvec work
            stream = cuda.create_stream()
            try:
                W_cpu = np.random.default_rng(1).standard_normal((2048, 2048), dtype=np.float32)
                x_cpu = np.ones(2048, dtype=np.float32)
                # Warmup
                _ = W_cpu @ x_cpu

                # Sequential: H2D then CPU work
                t0 = time.perf_counter()
                for _ in range(4):
                    cuda.h2d(d_a, h_pin, nbytes)
                    cuda.sync()
                    _ = W_cpu @ x_cpu
                t_seq = time.perf_counter() - t0

                # Overlapped: H2D async while CPU computes
                t0 = time.perf_counter()
                for _ in range(4):
                    cuda.h2d_async(d_a, h_pin, nbytes, stream)
                    _ = W_cpu @ x_cpu
                    cuda.stream_sync(stream)
                t_ovl = time.perf_counter() - t0
                pcie_async_overlap_speedup = t_seq / max(t_ovl, 1e-9)
            finally:
                cuda.destroy_stream(stream)
        finally:
            cuda.free_device(d_a)
            cuda.free_device(d_b)
            cuda.free_pinned(h_pin)
    finally:
        cuda.close()

    # 2) DDR4 RAM bandwidth & CPU compute (Ryzen 5 5500)
    # Use 64 MiB arrays (> 16 MB L3 cache!) so we measure true DRAM, not L3 cache.
    arr_n = 16 * 1024 * 1024  # 64 MiB float32
    a = np.ones(arr_n, dtype=np.float32)
    b = np.empty_like(a)
    np.copyto(b, a)
    t0 = time.perf_counter()
    for _ in range(10):
        np.copyto(b, a)
    dt_ram = time.perf_counter() - t0
    # copyto reads a (64 MiB) + writes b (64 MiB) = 128 MiB per iter
    ram_seq_copy_gb_s = (2.0 * a.nbytes * 10) / dt_ram / 1e9

    # Memory-bound CPU FP32 matvec (matrix 4096x4096 = 64 MiB > 16 MB L3)
    M = np.random.default_rng(7).standard_normal((4096, 4096), dtype=np.float32)
    v = np.ones(4096, dtype=np.float32)
    _ = M @ v
    t0 = time.perf_counter()
    for _ in range(12):
        _ = M @ v
    dt_mv = time.perf_counter() - t0
    cpu_fp32_matvec_gb_s = (M.nbytes * 12) / dt_mv / 1e9

    # Compute-bound CPU FP32 GEMM (simulates prompt prefill batch=256)
    A_gemm = np.random.default_rng(2).standard_normal((1024, 1024), dtype=np.float32)
    B_gemm = np.random.default_rng(3).standard_normal((1024, 256), dtype=np.float32)
    _ = A_gemm @ B_gemm
    t0 = time.perf_counter()
    for _ in range(12):
        _ = A_gemm @ B_gemm
    dt_gemm = time.perf_counter() - t0
    flops = 2.0 * 1024 * 1024 * 256 * 12
    cpu_fp32_matmul_gflops = flops / dt_gemm / 1e9

    # 3) NVMe SSD cold unbuffered sequential, random 64 KiB, and warm mmap
    base_dir = Path(work_dir) if work_dir else Path(tempfile.gettempdir())
    base_dir.mkdir(parents=True, exist_ok=True)
    probe_file = base_dir / "_anm_nvme_probe.bin"
    block_1mb = os.urandom(1024 * 1024)
    try:
        with open(probe_file, "wb") as f:
            for _ in range(nvme_file_mb):
                f.write(block_1mb)
            f.flush()
            os.fsync(f.fileno())

        n_seq, dt_seq = read_file_unbuffered(probe_file, chunk_bytes=4 * 1024 * 1024)
        nvme_cold_seq_4mb_gb_s = n_seq / dt_seq / 1e9

        n_rnd, dt_rnd = read_random_blocks_unbuffered(probe_file, block_bytes=65536, count=256)
        nvme_cold_rand_64kb_gb_s = n_rnd / dt_rnd / 1e9

        # Warm OS page-cache mmap sequential sum
        with open(probe_file, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                view = np.frombuffer(mm, dtype=np.uint64)
                _ = int(view[::1024].sum())  # prime page cache
                t0 = time.perf_counter()
                _ = int(view.sum())
                dt_mm = time.perf_counter() - t0
                nvme_mmap_warm_gb_s = (nvme_file_mb * 1024 * 1024) / dt_mm / 1e9
            finally:
                del view
                mm.close()
    finally:
        if probe_file.exists():
            probe_file.unlink()

    return HardwareProfile(
        gpu_name=gpu_name,
        vram_total_gb=round(vram_total_b / 1e9, 3),
        vram_free_at_probe_gb=round(vram_free_b / 1e9, 3),
        vram_d2d_gb_s=round(vram_d2d_gb_s, 2),
        pcie_pinned_h2d_gb_s=round(pcie_pinned_h2d_gb_s, 2),
        pcie_pinned_d2h_gb_s=round(pcie_pinned_d2h_gb_s, 2),
        pcie_pageable_h2d_gb_s=round(pcie_pageable_h2d_gb_s, 2),
        pcie_small_4mb_latency_ms=round(pcie_small_4mb_latency_ms, 3),
        pcie_async_overlap_speedup=round(pcie_async_overlap_speedup, 3),
        ram_seq_copy_gb_s=round(ram_seq_copy_gb_s, 2),
        cpu_fp32_matvec_gb_s=round(cpu_fp32_matvec_gb_s, 2),
        cpu_fp32_matmul_gflops=round(cpu_fp32_matmul_gflops, 1),
        nvme_cold_seq_4mb_gb_s=round(nvme_cold_seq_4mb_gb_s, 2),
        nvme_cold_rand_64kb_gb_s=round(nvme_cold_rand_64kb_gb_s, 3),
        nvme_mmap_warm_gb_s=round(nvme_mmap_warm_gb_s, 2),
        probe_note=(
            f"Windows {platform.release()} live desktop probe; "
            f"allocations capped at {gpu_buf_mb} MiB/buf GPU and {nvme_file_mb} MiB NVMe."
        ),
    )


if __name__ == "__main__":
    prof = run_hardware_probe(work_dir=Path(__file__).resolve().parent.parent / "results")
    print(json.dumps(asdict(prof), indent=2))
