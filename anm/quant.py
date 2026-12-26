"""Block-wise INT4/INT8 quantization, LoRA adapter format, and 4 KiB-aligned shard I/O.

Designed so every shard on NVMe is 4096-byte aligned for direct FILE_FLAG_NO_BUFFERING
reads (avoiding Windows OS page cache distortion during cold-start benchmarks) and
contiguous to prevent the 7.2x NVMe random-read penalty.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SHARD_MAGIC = b"ANM2"
HEADER_FMT = "<4sIIIIIII"  # magic, dtype_id, rows, cols, group_size, payload_bytes, crc32, reserved
HEADER_SIZE = struct.calcsize(HEADER_FMT)
ALIGN_BYTES = 4096

DTYPE_INT4 = 4
DTYPE_INT8 = 8
DTYPE_FP16 = 16


@dataclass
class QuantizedMatrix:
    """Group-wise symmetric quantized weight matrix (INT4 packed 2/byte or INT8)."""

    dtype_id: int
    rows: int
    cols: int
    group_size: int
    packed: np.ndarray  # uint8 for INT4, int8 for INT8
    scales: np.ndarray  # float16 of shape (rows, cols // group_size)

    @property
    def nbytes(self) -> int:
        return int(self.packed.nbytes + self.scales.nbytes)

    @property
    def effective_bpw(self) -> float:
        return (self.nbytes * 8.0) / (self.rows * self.cols)

    def dequantize(self) -> np.ndarray:
        g = self.group_size
        n_groups = self.cols // g
        if self.dtype_id == DTYPE_INT4:
            lo = (self.packed & 0x0F).astype(np.int8) - 8
            hi = ((self.packed >> 4) & 0x0F).astype(np.int8) - 8
            q = np.empty((self.rows, self.cols), dtype=np.float32)
            q[:, 0::2] = lo
            q[:, 1::2] = hi
        elif self.dtype_id == DTYPE_INT8:
            q = self.packed.astype(np.float32)
        else:
            raise ValueError(f"Unsupported dtype_id={self.dtype_id}")
        q = q.reshape(self.rows, n_groups, g)
        w = q * self.scales.astype(np.float32)[:, :, None]
        return w.reshape(self.rows, self.cols)

    def matvec(self, x: np.ndarray) -> np.ndarray:
        """Compute W @ x in float32 using block-wise dequantization on CPU."""
        # shortcut: dequantizes block-by-block in NumPy; upgrade to C/AVX2 fused kernel for production speed
        g = self.group_size
        n_groups = self.cols // g
        xg = x.astype(np.float32, copy=False).reshape(n_groups, g)
        if self.dtype_id == DTYPE_INT4:
            lo = (self.packed & 0x0F).astype(np.float32) - 8.0
            hi = ((self.packed >> 4) & 0x0F).astype(np.float32) - 8.0
            q = np.empty((self.rows, self.cols), dtype=np.float32)
            q[:, 0::2] = lo
            q[:, 1::2] = hi
        else:
            q = self.packed.astype(np.float32)
        qg = q.reshape(self.rows, n_groups, g)
        # Dot within each group, then scale and sum across groups
        dots = np.einsum("rng,ng->rn", qg, xg, optimize=True)
        return (dots * self.scales.astype(np.float32)).sum(axis=1)

    def to_aligned_bytes(self) -> bytes:
        payload = self.scales.tobytes() + self.packed.tobytes()
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        hdr = struct.pack(
            HEADER_FMT,
            SHARD_MAGIC,
            self.dtype_id,
            self.rows,
            self.cols,
            self.group_size,
            len(payload),
            crc,
            0,
        )
        raw = hdr + payload
        pad = (-len(raw)) % ALIGN_BYTES
        return raw + (b"\x00" * pad)

    @classmethod
    def from_bytes(cls, data: bytes | bytearray | memoryview, verify_crc: bool = True) -> "QuantizedMatrix":
        magic, dtype_id, rows, cols, group_size, payload_len, crc_expected, _ = struct.unpack_from(
            HEADER_FMT, data, 0
        )
        if magic != SHARD_MAGIC:
            raise ValueError(f"Invalid shard magic: {magic!r}")
        payload = memoryview(data)[HEADER_SIZE : HEADER_SIZE + payload_len]
        if verify_crc:
            crc_actual = zlib.crc32(payload) & 0xFFFFFFFF
            if crc_actual != crc_expected:
                raise ValueError(f"Shard CRC mismatch: expected {crc_expected:#x}, got {crc_actual:#x}")
        n_groups = cols // group_size
        scales_bytes = rows * n_groups * 2  # float16
        scales = np.frombuffer(payload[:scales_bytes], dtype=np.float16).reshape(rows, n_groups).copy()
        if dtype_id == DTYPE_INT4:
            packed = np.frombuffer(payload[scales_bytes:], dtype=np.uint8).reshape(rows, cols // 2).copy()
        elif dtype_id == DTYPE_INT8:
            packed = np.frombuffer(payload[scales_bytes:], dtype=np.int8).reshape(rows, cols).copy()
        else:
            raise ValueError(f"Unsupported dtype_id={dtype_id}")
        return cls(dtype_id=dtype_id, rows=rows, cols=cols, group_size=group_size, packed=packed, scales=scales)


def quantize_int4(w: np.ndarray, group_size: int = 32) -> QuantizedMatrix:
    """Symmetric group-wise 4-bit quantization (range [-7, 7], offset +8 -> [1, 15])."""
    rows, cols = w.shape
    if cols % group_size != 0 or cols % 2 != 0:
        raise ValueError(f"cols={cols} must be divisible by group_size={group_size} and 2")
    wg = w.astype(np.float32, copy=False).reshape(rows, cols // group_size, group_size)
    max_abs = np.max(np.abs(wg), axis=2, keepdims=True)
    scales = np.where(max_abs > 0, max_abs / 7.0, 1.0).astype(np.float16)
    scales_f32 = scales.astype(np.float32)
    q = np.clip(np.round(wg / scales_f32), -7, 7).astype(np.int8).reshape(rows, cols)
    u = (q + 8).astype(np.uint8)
    packed = (u[:, 0::2] & 0x0F) | ((u[:, 1::2] & 0x0F) << 4)
    return QuantizedMatrix(
        dtype_id=DTYPE_INT4,
        rows=rows,
        cols=cols,
        group_size=group_size,
        packed=np.ascontiguousarray(packed),
        scales=np.ascontiguousarray(scales[:, :, 0]),
    )


def quantize_int8(w: np.ndarray, group_size: int = 32) -> QuantizedMatrix:
    """Symmetric group-wise 8-bit quantization (range [-127, 127])."""
    rows, cols = w.shape
    if cols % group_size != 0:
        raise ValueError(f"cols={cols} must be divisible by group_size={group_size}")
    wg = w.astype(np.float32, copy=False).reshape(rows, cols // group_size, group_size)
    max_abs = np.max(np.abs(wg), axis=2, keepdims=True)
    scales = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float16)
    q = np.clip(np.round(wg / scales.astype(np.float32)), -127, 127).astype(np.int8).reshape(rows, cols)
    return QuantizedMatrix(
        dtype_id=DTYPE_INT8,
        rows=rows,
        cols=cols,
        group_size=group_size,
        packed=np.ascontiguousarray(q),
        scales=np.ascontiguousarray(scales[:, :, 0]),
    )


@dataclass
class LoRAAdapter:
    """Low-rank specialist adapter: delta_y = (alpha / rank) * B @ (A @ x)."""

    name: str
    rank: int
    alpha: float
    A: np.ndarray  # float16 (rank, in_dim)
    B: np.ndarray  # float16 (out_dim, rank)

    @property
    def nbytes(self) -> int:
        return int(self.A.nbytes + self.B.nbytes)

    def apply(self, x: np.ndarray) -> np.ndarray:
        h = self.A.astype(np.float32) @ x.astype(np.float32, copy=False)
        return (self.alpha / self.rank) * (self.B.astype(np.float32) @ h)

    def to_aligned_bytes(self) -> bytes:
        out_dim, rank = self.B.shape
        _, in_dim = self.A.shape
        payload = self.A.astype(np.float16).tobytes() + self.B.astype(np.float16).tobytes()
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        hdr = struct.pack(
            HEADER_FMT,
            SHARD_MAGIC,
            DTYPE_FP16,
            out_dim,
            in_dim,
            rank,
            len(payload),
            crc,
            int(round(self.alpha * 1000)),
        )
        raw = hdr + payload
        pad = (-len(raw)) % ALIGN_BYTES
        return raw + (b"\x00" * pad)

    @classmethod
    def from_bytes(cls, name: str, data: bytes | bytearray | memoryview, verify_crc: bool = True) -> "LoRAAdapter":
        magic, dtype_id, out_dim, in_dim, rank, payload_len, crc_expected, alpha_milli = struct.unpack_from(
            HEADER_FMT, data, 0
        )
        if magic != SHARD_MAGIC or dtype_id != DTYPE_FP16:
            raise ValueError(f"Invalid LoRA shard header for {name}")
        payload = memoryview(data)[HEADER_SIZE : HEADER_SIZE + payload_len]
        if verify_crc and (zlib.crc32(payload) & 0xFFFFFFFF) != crc_expected:
            raise ValueError(f"LoRA shard CRC mismatch for {name}")
        a_bytes = rank * in_dim * 2
        A = np.frombuffer(payload[:a_bytes], dtype=np.float16).reshape(rank, in_dim).copy()
        B = np.frombuffer(payload[a_bytes:], dtype=np.float16).reshape(out_dim, rank).copy()
        return cls(name=name, rank=rank, alpha=alpha_milli / 1000.0, A=A, B=B)


def write_aligned_shard(path: Path, data: bytes) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    pad = (-len(data)) % ALIGN_BYTES
    aligned = data + (b"\x00" * pad)
    path.write_bytes(aligned)
    return len(aligned)
