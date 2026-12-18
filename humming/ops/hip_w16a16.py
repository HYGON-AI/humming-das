# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""HCU pure W16A16 (BF16/FP16 on gfx936/gfx938) with lockstep K32 N32 MMAC layout."""

from __future__ import annotations

import dataclasses
from enum import IntEnum
import threading

import torch
from torch._subclasses.fake_tensor import FakeTensor

from humming.jit.hip import device_arch, device_cu_count, launch
from humming.ops.utils import register_op
from humming.tune.hcu_config import get_last_decision_source
from humming.tune.recorder import is_recording_enabled, record_hcu_workload
from humming.utils.math import ceil_div

_W16_DTYPES = (torch.bfloat16, torch.float16)
_OUT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MODES = ("dense", "grouped_masked", "grouped_contiguous", "indexed", "grouped_strided", "batched")
_DEFAULT_WORKSPACE_BYTES = 16 * 1024 * 1024
_workspace_lock = threading.Lock()
_stream_workspaces: dict[tuple[int, int], torch.Tensor] = {}
_device_reserves: dict[int, torch.Tensor] = {}
_retired_workspaces: list[torch.Tensor] = []


class W16A16ScheduleId(IntEnum):
    """Independent runtime schedule identifiers decoded by ``humming_gemm_w16a16_n32``."""

    AUTO = 0
    # Pipelined Decode / Small-to-Mid-M (Dense / Batched / Grouped-Strided; T=4 schedules support multi-M-tile M >= 1)
    DENSE_N32_W1 = 1
    DENSE_N32_W2 = 2
    DENSE_N32_W4 = 3
    DENSE_N32_W8 = 4
    DENSE_N64_W1 = 5
    DENSE_N64_W2 = 6
    DENSE_N64_W4 = 7
    DENSE_N32_W2_S2 = 8
    DENSE_N32_W2_S4 = 9
    DENSE_N32_W2_S7 = 10
    DENSE_N32_W2_S8 = 11
    DENSE_N128 = 12
    DENSE_N256 = 13
    DENSE_N128_S2 = 14
    DENSE_N128_S4 = 15
    DENSE_N128_S8 = 16
    # Static Prefill (Dense / Batched / Grouped-Strided / MoE)
    PREFILL_BM64_BN128_BK32 = 20
    PREFILL_BM128_BN128_BK32 = 21
    PREFILL_BM128_BN128_BK64 = 22
    PREFILL_BM128_BN256_BK32_GN0 = 23
    PREFILL_BM128_BN256_BK32_GN2 = 24
    PREFILL_BM128_BN256_BK32_GN4 = 25
    PREFILL_BM128_BN256_BK32_NW8 = 26
    PREFILL_BM128_BN256_BK64_NW8 = 27
    PREFILL_BM128_BN512_BK64_NW8_GN0 = 28
    PREFILL_BM128_BN512_BK64_NW8_GN2 = 29
    # Persistent MoE / Dense Sliders
    SLIDER_BM16_BN128_BK32 = 30
    SLIDER_BM32_BN128_BK32 = 31
    SLIDER_BM64_BN128_BK32 = 32
    SLIDER_BM16_BN256_BK32 = 33
    SLIDER_BM32_BN256_BK32 = 34
    SLIDER_BM128_BN256_BK32 = 35
    SLIDER_ADAPT = 36
    # Indexed MoE
    INDEXED_SLIDER_BN128 = 40


@dataclasses.dataclass(frozen=True, slots=True)
class W16A16ScheduleSpec:
    """Resource and legality specification for an HCU W16A16 N32 kernel schedule."""

    schedule_id: W16A16ScheduleId
    name: str
    block_m: int
    block_n: int
    block_k: int
    n_waves: int = 4
    group_n: int = 0
    ctas_per_cu: int = 0
    smem_bytes: int = 0
    is_persistent: bool = False
    is_split_k: bool = False
    split_count: int = 1
    max_m: int = 0  # 0 means unbounded


W16A16_SCHEDULE_SPECS: dict[W16A16ScheduleId, W16A16ScheduleSpec] = {
    W16A16ScheduleId.AUTO: W16A16ScheduleSpec(W16A16ScheduleId.AUTO, "auto", 128, 128, 32),
    W16A16ScheduleId.DENSE_N32_W1: W16A16ScheduleSpec(W16A16ScheduleId.DENSE_N32_W1, "dense_n32_w1", 64, 32, 32, n_waves=1, max_m=0),
    W16A16ScheduleId.DENSE_N32_W2: W16A16ScheduleSpec(W16A16ScheduleId.DENSE_N32_W2, "dense_n32_w2", 64, 32, 32, n_waves=2, smem_bytes=8192, max_m=0),
    W16A16ScheduleId.DENSE_N32_W4: W16A16ScheduleSpec(W16A16ScheduleId.DENSE_N32_W4, "dense_n32_w4", 64, 32, 32, n_waves=4, smem_bytes=24576, max_m=0),
    W16A16ScheduleId.DENSE_N32_W8: W16A16ScheduleSpec(W16A16ScheduleId.DENSE_N32_W8, "dense_n32_w8", 48, 32, 32, n_waves=8, smem_bytes=43008, max_m=48),
    W16A16ScheduleId.DENSE_N64_W1: W16A16ScheduleSpec(W16A16ScheduleId.DENSE_N64_W1, "dense_n64_w1", 48, 64, 32, n_waves=1, max_m=48),
    W16A16ScheduleId.DENSE_N64_W2: W16A16ScheduleSpec(W16A16ScheduleId.DENSE_N64_W2, "dense_n64_w2", 48, 64, 32, n_waves=2, smem_bytes=12288, max_m=48),
    W16A16ScheduleId.DENSE_N64_W4: W16A16ScheduleSpec(W16A16ScheduleId.DENSE_N64_W4, "dense_n64_w4", 48, 64, 32, n_waves=4, smem_bytes=36864, max_m=48),
    W16A16ScheduleId.DENSE_N32_W2_S2: W16A16ScheduleSpec(W16A16ScheduleId.DENSE_N32_W2_S2, "dense_n32_w2_s2", 64, 32, 32, n_waves=2, smem_bytes=8192, is_split_k=True, split_count=2, max_m=0),
    W16A16ScheduleId.DENSE_N32_W2_S4: W16A16ScheduleSpec(W16A16ScheduleId.DENSE_N32_W2_S4, "dense_n32_w2_s4", 64, 32, 32, n_waves=2, smem_bytes=8192, is_split_k=True, split_count=4, max_m=0),
    W16A16ScheduleId.DENSE_N32_W2_S7: W16A16ScheduleSpec(W16A16ScheduleId.DENSE_N32_W2_S7, "dense_n32_w2_s7", 48, 32, 32, n_waves=2, smem_bytes=6144, is_split_k=True, split_count=7, max_m=48),
    W16A16ScheduleId.DENSE_N32_W2_S8: W16A16ScheduleSpec(W16A16ScheduleId.DENSE_N32_W2_S8, "dense_n32_w2_s8", 64, 32, 32, n_waves=2, smem_bytes=8192, is_split_k=True, split_count=8, max_m=0),
    W16A16ScheduleId.DENSE_N128: W16A16ScheduleSpec(W16A16ScheduleId.DENSE_N128, "dense_n128", 64, 128, 32, n_waves=4, smem_bytes=8192, max_m=0),
    W16A16ScheduleId.DENSE_N256: W16A16ScheduleSpec(W16A16ScheduleId.DENSE_N256, "dense_n256", 48, 256, 32, n_waves=4, smem_bytes=6144, max_m=48),
    W16A16ScheduleId.DENSE_N128_S2: W16A16ScheduleSpec(W16A16ScheduleId.DENSE_N128_S2, "dense_n128_s2", 64, 128, 32, n_waves=4, smem_bytes=8192, is_split_k=True, split_count=2, max_m=0),
    W16A16ScheduleId.DENSE_N128_S4: W16A16ScheduleSpec(W16A16ScheduleId.DENSE_N128_S4, "dense_n128_s4", 64, 128, 32, n_waves=4, smem_bytes=8192, is_split_k=True, split_count=4, max_m=0),
    W16A16ScheduleId.DENSE_N128_S8: W16A16ScheduleSpec(W16A16ScheduleId.DENSE_N128_S8, "dense_n128_s8", 64, 128, 32, n_waves=4, smem_bytes=8192, is_split_k=True, split_count=8, max_m=0),
    W16A16ScheduleId.PREFILL_BM64_BN128_BK32: W16A16ScheduleSpec(W16A16ScheduleId.PREFILL_BM64_BN128_BK32, "prefill_bm64_bn128_bk32", 64, 128, 32, n_waves=4, group_n=2, smem_bytes=8192),
    W16A16ScheduleId.PREFILL_BM128_BN128_BK32: W16A16ScheduleSpec(W16A16ScheduleId.PREFILL_BM128_BN128_BK32, "prefill_bm128_bn128_bk32", 128, 128, 32, n_waves=4, group_n=2, smem_bytes=16384),
    W16A16ScheduleId.PREFILL_BM128_BN128_BK64: W16A16ScheduleSpec(W16A16ScheduleId.PREFILL_BM128_BN128_BK64, "prefill_bm128_bn128_bk64", 128, 128, 64, n_waves=4, group_n=2, smem_bytes=32768),
    W16A16ScheduleId.PREFILL_BM128_BN256_BK32_GN0: W16A16ScheduleSpec(W16A16ScheduleId.PREFILL_BM128_BN256_BK32_GN0, "prefill_bm128_bn256_bk32_gn0", 128, 256, 32, n_waves=4, group_n=0, smem_bytes=16384),
    W16A16ScheduleId.PREFILL_BM128_BN256_BK32_GN2: W16A16ScheduleSpec(W16A16ScheduleId.PREFILL_BM128_BN256_BK32_GN2, "prefill_bm128_bn256_bk32_gn2", 128, 256, 32, n_waves=4, group_n=2, smem_bytes=16384),
    W16A16ScheduleId.PREFILL_BM128_BN256_BK32_GN4: W16A16ScheduleSpec(W16A16ScheduleId.PREFILL_BM128_BN256_BK32_GN4, "prefill_bm128_bn256_bk32_gn4", 128, 256, 32, n_waves=4, group_n=4, smem_bytes=16384),
    W16A16ScheduleId.PREFILL_BM128_BN256_BK32_NW8: W16A16ScheduleSpec(W16A16ScheduleId.PREFILL_BM128_BN256_BK32_NW8, "prefill_bm128_bn256_bk32_nw8", 128, 256, 32, n_waves=8, group_n=2, smem_bytes=16384),
    W16A16ScheduleId.PREFILL_BM128_BN256_BK64_NW8: W16A16ScheduleSpec(W16A16ScheduleId.PREFILL_BM128_BN256_BK64_NW8, "prefill_bm128_bn256_bk64_nw8", 128, 256, 64, n_waves=8, group_n=2, smem_bytes=32768),
    W16A16ScheduleId.PREFILL_BM128_BN512_BK64_NW8_GN0: W16A16ScheduleSpec(W16A16ScheduleId.PREFILL_BM128_BN512_BK64_NW8_GN0, "prefill_bm128_bn512_bk64_nw8_gn0", 128, 512, 64, n_waves=8, group_n=0, smem_bytes=32768),
    W16A16ScheduleId.PREFILL_BM128_BN512_BK64_NW8_GN2: W16A16ScheduleSpec(W16A16ScheduleId.PREFILL_BM128_BN512_BK64_NW8_GN2, "prefill_bm128_bn512_bk64_nw8_gn2", 128, 512, 64, n_waves=8, group_n=2, smem_bytes=32768),
    W16A16ScheduleId.SLIDER_BM16_BN128_BK32: W16A16ScheduleSpec(W16A16ScheduleId.SLIDER_BM16_BN128_BK32, "slider_bm16_bn128_bk32", 16, 128, 32, n_waves=4, ctas_per_cu=3, smem_bytes=2048, is_persistent=True),
    W16A16ScheduleId.SLIDER_BM32_BN128_BK32: W16A16ScheduleSpec(W16A16ScheduleId.SLIDER_BM32_BN128_BK32, "slider_bm32_bn128_bk32", 32, 128, 32, n_waves=4, ctas_per_cu=3, smem_bytes=4096, is_persistent=True),
    W16A16ScheduleId.SLIDER_BM64_BN128_BK32: W16A16ScheduleSpec(W16A16ScheduleId.SLIDER_BM64_BN128_BK32, "slider_bm64_bn128_bk32", 64, 128, 32, n_waves=4, group_n=2, ctas_per_cu=3, smem_bytes=8192, is_persistent=True),
    W16A16ScheduleId.SLIDER_BM16_BN256_BK32: W16A16ScheduleSpec(W16A16ScheduleId.SLIDER_BM16_BN256_BK32, "slider_bm16_bn256_bk32", 16, 256, 32, n_waves=4, ctas_per_cu=3, smem_bytes=2048, is_persistent=True),
    W16A16ScheduleId.SLIDER_BM32_BN256_BK32: W16A16ScheduleSpec(W16A16ScheduleId.SLIDER_BM32_BN256_BK32, "slider_bm32_bn256_bk32", 32, 256, 32, n_waves=4, ctas_per_cu=3, smem_bytes=4096, is_persistent=True),
    W16A16ScheduleId.SLIDER_BM128_BN256_BK32: W16A16ScheduleSpec(W16A16ScheduleId.SLIDER_BM128_BN256_BK32, "slider_bm128_bn256_bk32", 128, 256, 32, n_waves=4, group_n=2, ctas_per_cu=2, smem_bytes=16384, is_persistent=True),
    W16A16ScheduleId.SLIDER_ADAPT: W16A16ScheduleSpec(W16A16ScheduleId.SLIDER_ADAPT, "slider_adapt", 64, 128, 32, n_waves=4, ctas_per_cu=3, smem_bytes=16384, is_persistent=True),
    W16A16ScheduleId.INDEXED_SLIDER_BN128: W16A16ScheduleSpec(W16A16ScheduleId.INDEXED_SLIDER_BN128, "indexed_slider_bn128", 64, 128, 32, n_waves=4, ctas_per_cu=3, smem_bytes=16384, is_persistent=True),
}

W16A16_DECODE_SCHEDULES = frozenset(
    sid for sid in W16A16ScheduleId if 1 <= int(sid) <= 16
)


def ensure_w16a16_workspace(
    device: torch.device | str | int, min_bytes: int = _DEFAULT_WORKSPACE_BYTES,
) -> torch.Tensor | None:
    """Warm up stream-local FP32 scratch and a reserve for a private HIP Graph capture stream.

    Capture may claim the reserve once and never allocates on a miss. Concurrent
    HIP graphs captured on the same stream and replayed across streams MUST pass
    distinct private ``workspace`` tensors kept alive for each graph's lifetime.
    """
    if min_bytes <= 0:
        raise ValueError("min_bytes must be positive")
    with torch.cuda.device(device), _workspace_lock:
        index = torch.cuda.current_device()
        key = (index, torch.cuda.current_stream().cuda_stream)
        cached = _stream_workspaces.get(key)
        reserve = _device_reserves.get(index)
        if torch.cuda.is_current_stream_capturing():
            if cached is not None and cached.nbytes >= min_bytes:
                return cached
            if reserve is None or reserve.nbytes < min_bytes:
                return None
            replacement = _device_reserves.pop(index)
        else:
            capacity = max(_DEFAULT_WORKSPACE_BYTES, 1 << (min_bytes - 1).bit_length())
            target = torch.device("cuda", index)
            if reserve is None or reserve.nbytes < capacity:
                _device_reserves[index] = torch.empty(capacity // 4, device=target, dtype=torch.float32)
            if cached is not None and cached.nbytes >= min_bytes:
                return cached
            replacement = torch.empty(capacity // 4, device=target, dtype=torch.float32)
        if cached is not None:
            _retired_workspaces.append(cached)
        _stream_workspaces[key] = replacement
        return replacement


def _peek_w16a16_workspace_bytes(device: torch.device | str | int, capturing: bool) -> int:
    """Return workspace capacity available to AUTO without allocating or consuming capture reserves."""
    with torch.cuda.device(device), _workspace_lock:
        index = torch.cuda.current_device()
        key = (index, torch.cuda.current_stream().cuda_stream)
        cached = _stream_workspaces.get(key)
        reserve = _device_reserves.get(index)
        best = max(cached.nbytes if cached is not None else 0, reserve.nbytes if reserve is not None else 0)
        return best if capturing else max(_DEFAULT_WORKSPACE_BYTES, best)


def w16a16_workspace_bytes(rows: int, n: int, schedule_id: int, groups: int = 1) -> int:
    """Size in bytes of FP32 split-K partials for a resolved W16A16 schedule."""
    try:
        sid = W16A16ScheduleId(int(schedule_id))
    except ValueError as exc:
        raise ValueError(f"unknown W16A16 schedule_id {schedule_id}") from exc
    spec = W16A16_SCHEDULE_SPECS.get(sid)
    if spec is None or spec.split_count <= 1:
        return 0
    return groups * ceil_div(n, 32) * 32 * rows * spec.split_count * 4


def _normalize_w16_dtype(
    a_dtype: torch.dtype,
    weight_dtype: torch.dtype | str | None,
) -> torch.dtype:
    if isinstance(weight_dtype, torch.dtype):
        return weight_dtype
    if isinstance(weight_dtype, str):
        mapping = {
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "half": torch.float16,
        }
        if weight_dtype not in mapping:
            raise ValueError(f"unsupported W16A16 weight_dtype {weight_dtype!r}")
        return mapping[weight_dtype]
    return a_dtype


_W16A16_MAX_PACK_K = 65535 * 32


def _w16a16_a_span_ok(gemm_type: str, rows: int, experts: int, k: int) -> bool:
    """Check that the A buffer descriptor span fits 32-bit signed offsets (<= 0x7fffffff)."""
    if rows <= 0 or k <= 0:
        return True
    if gemm_type == "grouped_strided":
        m = rows // max(1, experts)
        tile_rows = min(max(1, m), 128)
        row_step = max(1, experts)
    elif gemm_type in ("batched", "grouped_masked"):
        tile_rows = min(max(1, rows // max(1, experts)), 128)
        row_step = 1
    else:
        tile_rows = min(max(1, rows), 128)
        row_step = 1
    return ((tile_rows - 1) * row_step + 1) * k * 2 <= 0x7FFFFFFF


def can_pack_w16a16_n32(weight: torch.Tensor) -> bool:
    if weight.device.type not in ("cpu", "cuda") or not weight.is_contiguous() or weight.ndim not in (2, 3):
        return False
    if weight.dtype not in _W16_DTYPES or weight.data_ptr() % 4 != 0:
        return False
    experts = weight.size(0) if weight.ndim == 3 else 1
    n, k = weight.shape[-2:]
    return 1 <= experts <= 65535 and n > 0 and n % 8 == 0 and 0 < k <= _W16A16_MAX_PACK_K and k % 32 == 0


def pack_w16a16_n32(weight: torch.Tensor) -> torch.Tensor:
    """Pack contiguous [N, K] or [E, N, K] BF16/FP16 weights to lockstep K32 N32 int32 layout."""
    if weight.ndim not in (2, 3) or not weight.is_contiguous():
        raise ValueError("expected contiguous 2D or 3D W16A16 weight tensor")
    if weight.dtype not in _W16_DTYPES:
        raise ValueError(f"expected bfloat16 or float16 weight, got {weight.dtype}")
    experts = weight.size(0) if weight.ndim == 3 else 1
    n, k = weight.shape[-2:]
    if not (1 <= experts <= 65535 and n > 0 and n % 8 == 0 and 0 < k <= _W16A16_MAX_PACK_K and k % 32 == 0):
        raise ValueError(
            f"native W16A16 N32 packing requires 1<=E<=65535, N%8==0, K%32==0, and K<={_W16A16_MAX_PACK_K}"
        )
    if weight.data_ptr() % 4 != 0:
        if weight.is_cuda:
            with torch.cuda.device(weight.device):
                if torch.cuda.is_current_stream_capturing():
                    raise ValueError("pack W16A16 weights requires 4-byte alignment during capture")
        weight = weight.clone()

    n_tiles = ceil_div(n, 32)
    prefix = (experts,) if weight.ndim == 3 else ()
    if weight.device.type == "cpu":
        words = weight.view(torch.int32)
        if n % 32:
            words = torch.nn.functional.pad(words, (0, 0, 0, n_tiles * 32 - n), value=0)
        p = len(prefix)
        return (
            words.view(*prefix, n_tiles, 4, 4, 2, k // 32, 4, 2, 2)
            .permute(
                *range(p),
                p + 4,  # k tile (K/32)
                p,      # n tile (ceil(N/32))
                p + 6,  # half_k (0, 1)
                p + 5,  # lane group g (0..3)
                p + 2,  # r >> 2
                p + 1,  # r & 3
                p + 3,  # even / odd col
                p + 7,  # 2 uint32 per half_k per col
            )
            .contiguous()
            .view(*prefix, k // 32, n_tiles, 2, 64, 4)
        )

    with torch.cuda.device(weight.device):
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("pack W16A16 weights before HIP graph capture")
    ensure_w16a16_workspace(weight.device)
    result = torch.empty((*prefix, k // 32, n_tiles, 2, 64, 4), dtype=torch.int32, device=weight.device)
    launch("w16a16_n32", "humming_pack_w16a16_n32", "ppiii", weight.device, weight, result, experts, n, k)
    return result


_W16A16_INF_M = 1 << 30
W16A16PolicyBuckets = tuple[tuple[int, W16A16ScheduleId, int], ...]

# Step3.5 gfx938 (64 CU) W16A16 BF16 MoE decode (EP8/EP16/EP32 -> E_local=44/22/11).
GFX938_W16A16_MASKED_TABLE: dict[tuple[int, int, int], W16A16PolicyBuckets] = {
    (44, 3072, 4096): (
        (1, W16A16ScheduleId.SLIDER_BM16_BN128_BK32, 4),
        (_W16A16_INF_M, W16A16ScheduleId.PREFILL_BM64_BN128_BK32, 0),
    ),
    (44, 4096, 1536): (
        (1, W16A16ScheduleId.SLIDER_BM16_BN128_BK32, 4),
        (_W16A16_INF_M, W16A16ScheduleId.SLIDER_BM16_BN256_BK32, 4),
    ),
    (22, 3072, 4096): (
        (1, W16A16ScheduleId.SLIDER_BM16_BN128_BK32, 4),
        (_W16A16_INF_M, W16A16ScheduleId.PREFILL_BM64_BN128_BK32, 0),
    ),
    (22, 4096, 1536): (
        (1, W16A16ScheduleId.SLIDER_BM16_BN128_BK32, 4),
        (_W16A16_INF_M, W16A16ScheduleId.SLIDER_BM16_BN256_BK32, 3),
    ),
    (11, 3072, 4096): (
        (1, W16A16ScheduleId.SLIDER_BM16_BN128_BK32, 4),
        (6, W16A16ScheduleId.SLIDER_BM16_BN256_BK32, 3),
        (16, W16A16ScheduleId.SLIDER_BM32_BN256_BK32, 4),
        (_W16A16_INF_M, W16A16ScheduleId.PREFILL_BM64_BN128_BK32, 0),
    ),
    (11, 4096, 1536): (
        (1, W16A16ScheduleId.SLIDER_BM16_BN128_BK32, 4),
        (16, W16A16ScheduleId.SLIDER_BM16_BN256_BK32, 4),
        (_W16A16_INF_M, W16A16ScheduleId.SLIDER_BM32_BN256_BK32, 4),
    ),
}

# Step3.5 gfx938 (64 CU) W16A16 BF16 MoE prefill (DP8 EP8, E_local=44).
GFX938_W16A16_CONTIGUOUS_TABLE: dict[tuple[int, int, int], W16A16PolicyBuckets] = {
    (44, 3072, 4096): (
        (16, W16A16ScheduleId.SLIDER_BM16_BN128_BK32, 4),
        (64, W16A16ScheduleId.SLIDER_BM16_BN256_BK32, 3),
        (512, W16A16ScheduleId.SLIDER_BM128_BN256_BK32, 2),
        (1024, W16A16ScheduleId.PREFILL_BM128_BN512_BK64_NW8_GN2, 0),
        (_W16A16_INF_M, W16A16ScheduleId.PREFILL_BM128_BN512_BK64_NW8_GN0, 0),
    ),
    (44, 4096, 1536): (
        (16, W16A16ScheduleId.SLIDER_BM16_BN128_BK32, 4),
        (64, W16A16ScheduleId.SLIDER_BM16_BN256_BK32, 3),
        (512, W16A16ScheduleId.PREFILL_BM128_BN512_BK64_NW8_GN2, 0),
        (1024, W16A16ScheduleId.PREFILL_BM128_BN512_BK64_NW8_GN0, 0),
        (_W16A16_INF_M, W16A16ScheduleId.PREFILL_BM128_BN512_BK64_NW8_GN2, 0),
    ),
}


def _select_analytical_w16a16_schedule(
    *,
    arch: str,
    gemm_type: str,
    experts: int,
    n: int,
    k: int,
    rows: int,
    valid_shape_m: int,
    block_size: int,
    cu_count: int,
    ws_bytes: int,
) -> tuple[int, int]:
    """Analytical dual-arch schedule selector (gfx936 80 CU / gfx938 64 CU)."""
    cus = max(1, cu_count)
    if gemm_type == "indexed":
        if block_size in (16, 32, 64, 128):
            return int(W16A16ScheduleId.INDEXED_SLIDER_BN128), 3 * cus
        return int(W16A16ScheduleId.AUTO), 0

    if gemm_type in ("dense", "batched", "grouped_strided"):
        groups = 1 if gemm_type == "dense" else experts
        m = rows if gemm_type == "dense" else (rows // max(1, groups))
        n32 = ceil_div(n, 32)
        if m <= 64:
            # Decode / Small-M regime
            g_n32 = n32 * groups
            g_n128 = ceil_div(n, 128) * groups
            if m <= 16:
                if g_n32 < cus and k >= 1024:
                    target_s = ceil_div(cus, g_n32)
                    if target_s >= 7 and k >= 2048 and m <= 48:
                        cand = W16A16ScheduleId.DENSE_N32_W2_S7 if (arch == "gfx938" and g_n32 * 7 <= cus + 8) else W16A16ScheduleId.DENSE_N32_W2_S8
                        if w16a16_workspace_bytes(m, n, int(cand), groups) <= ws_bytes:
                            return int(cand), 0
                    if target_s >= 3 and k >= 1024:
                        cand = W16A16ScheduleId.DENSE_N32_W2_S4
                        if w16a16_workspace_bytes(m, n, int(cand), groups) <= ws_bytes:
                            return int(cand), 0
                    if target_s >= 2 and k >= 512:
                        cand = W16A16ScheduleId.DENSE_N32_W2_S2
                        if w16a16_workspace_bytes(m, n, int(cand), groups) <= ws_bytes:
                            return int(cand), 0
                if ceil_div(n, 256) * groups >= cus and n >= 16384:
                    return int(W16A16ScheduleId.DENSE_N256), 0
                if g_n128 >= 2 * cus and n >= 4096:
                    return int(W16A16ScheduleId.DENSE_N128), 0
                if g_n32 >= 2 * cus and k <= 2048:
                    return int(W16A16ScheduleId.DENSE_N32_W2), 0
                return int(W16A16ScheduleId.DENSE_N32_W4), 0

            if m <= 48:
                if ceil_div(n, 256) * groups >= cus and n >= 16384:
                    return int(W16A16ScheduleId.DENSE_N256), 0
                if g_n128 < cus and k >= 1024:
                    target_s = ceil_div(cus, max(1, g_n128))
                    if g_n32 < cus:
                        cand = W16A16ScheduleId.DENSE_N32_W2_S8 if (target_s >= 6 and g_n32 * 4 < cus) else W16A16ScheduleId.DENSE_N32_W2_S4
                        if w16a16_workspace_bytes(m, n, int(cand), groups) <= ws_bytes:
                            return int(cand), 0
                    elif target_s >= 3 and w16a16_workspace_bytes(m, n, int(W16A16ScheduleId.DENSE_N128_S4), groups) <= ws_bytes:
                        return int(W16A16ScheduleId.DENSE_N128_S4), 0
                    elif target_s >= 2 and w16a16_workspace_bytes(m, n, int(W16A16ScheduleId.DENSE_N128_S2), groups) <= ws_bytes:
                        return int(W16A16ScheduleId.DENSE_N128_S2), 0
                if g_n128 >= cus:
                    return int(W16A16ScheduleId.DENSE_N128), 0
                return int(W16A16ScheduleId.DENSE_N32_W4), 0

            # 49 <= m <= 64
            if g_n128 < cus and k >= 1024:
                cands_49_64 = (
                    (W16A16ScheduleId.DENSE_N32_W2_S8, W16A16ScheduleId.DENSE_N32_W2_S4, W16A16ScheduleId.DENSE_N32_W2_S2)
                    if g_n32 < cus
                    else (W16A16ScheduleId.DENSE_N128_S2, W16A16ScheduleId.DENSE_N128_S4, W16A16ScheduleId.DENSE_N128_S8)
                )
                best_under: tuple[int, W16A16ScheduleId] | None = None
                for cand in cands_49_64:
                    spec = W16A16_SCHEDULE_SPECS[cand]
                    if w16a16_workspace_bytes(m, n, int(cand), groups) > ws_bytes:
                        continue
                    eff = ceil_div(n, spec.block_n) * groups * spec.split_count
                    if eff >= cus:
                        return int(cand), 0
                    if best_under is None or eff > best_under[0]:
                        best_under = (eff, cand)
                if best_under is not None and best_under[0] > g_n128:
                    return int(best_under[1]), 0
            if g_n128 >= cus:
                return int(W16A16ScheduleId.DENSE_N128), 0
            return int(W16A16ScheduleId.PREFILL_BM64_BN128_BK32), 0

        # Prefill regime (m > 64)
        ctas_64x128 = ceil_div(m, 64) * ceil_div(n, 128) * groups
        ctas_128x128 = ceil_div(m, 128) * ceil_div(n, 128) * groups
        ctas_128x256 = ceil_div(m, 128) * ceil_div(n, 256) * groups
        ctas_128x512 = ceil_div(m, 128) * ceil_div(n, 512) * groups
        # Two-tier Multi-M-tile Split-K for wave-starved narrow/mid N (calibrated on gfx936):
        # 1) prefer widest BN + smallest split S that hits target CTA fill (2x CUs for deep K),
        # 2) if no candidate hits target (ultra-narrow N=64..128), pick highest CTA count > ctas_64x128.
        if ctas_64x128 < int(cus * 1.25) and k >= 1024 and m <= 512:
            target_ctas = 2 * cus if (k >= 4096 and m <= 256) else cus
            cands_multi_m = (
                W16A16ScheduleId.DENSE_N128_S2,
                W16A16ScheduleId.DENSE_N128_S4,
                W16A16ScheduleId.DENSE_N128_S8,
                W16A16ScheduleId.DENSE_N32_W2_S4,
                W16A16ScheduleId.DENSE_N32_W2_S8,
            )
            best_under: tuple[int, W16A16ScheduleId] | None = None
            for cand in cands_multi_m:
                spec = W16A16_SCHEDULE_SPECS[cand]
                if w16a16_workspace_bytes(m, n, int(cand), groups) > ws_bytes:
                    continue
                eff_ctas = ceil_div(m, 64) * ceil_div(n, spec.block_n) * groups * spec.split_count
                if eff_ctas >= target_ctas:
                    return int(cand), 0
                if best_under is None or eff_ctas > best_under[0]:
                    best_under = (eff_ctas, cand)
            if best_under is not None and best_under[0] > ctas_64x128:
                return int(best_under[1]), 0
        can_bk64 = k % 64 == 0 and k >= 256 and ceil_div(n, 32) * 2048 <= 0x30000000
        if m <= 128 or ctas_128x128 < cus:
            if ctas_64x128 >= ctas_128x128 and ctas_128x128 < cus:
                return int(W16A16ScheduleId.PREFILL_BM64_BN128_BK32), 0
            if can_bk64:
                return int(W16A16ScheduleId.PREFILL_BM128_BN128_BK64), 0
            return int(W16A16ScheduleId.PREFILL_BM128_BN128_BK32), 0
        if m >= 1024 and ctas_128x512 >= cus and can_bk64 and n >= 4096:
            return int(W16A16ScheduleId.PREFILL_BM128_BN512_BK64_NW8_GN2), 0
        if ctas_128x256 >= cus and n >= 4096:
            if ctas_128x256 >= 2 * cus and can_bk64:
                return int(W16A16ScheduleId.PREFILL_BM128_BN256_BK64_NW8), 0
            return int(W16A16ScheduleId.PREFILL_BM128_BN256_BK32_GN4), 0
        if can_bk64:
            return int(W16A16ScheduleId.PREFILL_BM128_BN128_BK64), 0
        return int(W16A16ScheduleId.PREFILL_BM128_BN128_BK32), 0

    # Grouped Masked / Grouped Contiguous MoE
    if arch == "gfx938" and cus == 64 and gemm_type in ("grouped_masked", "grouped_contiguous"):
        table = (
            GFX938_W16A16_MASKED_TABLE
            if gemm_type == "grouped_masked"
            else GFX938_W16A16_CONTIGUOUS_TABLE
        )
        buckets = table.get((max(1, experts), n, k))
        if buckets is not None:
            eff_rows = valid_shape_m if valid_shape_m > 0 else rows
            m_per_e = max(1, ceil_div(eff_rows, max(1, experts)))
            for upper, sched, ctas_per_cu in buckets:
                if m_per_e <= upper:
                    ctas = max(1, min(65535, ctas_per_cu * cus)) if ctas_per_cu > 0 else 0
                    return int(sched), ctas
            _, sched, ctas_per_cu = buckets[-1]
            ctas = max(1, min(65535, ctas_per_cu * cus)) if ctas_per_cu > 0 else 0
            return int(sched), ctas

    if gemm_type == "grouped_masked" and valid_shape_m <= 0:
        cap = max(1, rows // max(1, experts))
        if cap <= 16:
            sched = W16A16ScheduleId.SLIDER_BM16_BN128_BK32
            mult = 4 if arch == "gfx938" else 3
        elif cap <= 32:
            sched = W16A16ScheduleId.SLIDER_BM32_BN128_BK32
            mult = 3
        else:
            sched = W16A16ScheduleId.SLIDER_ADAPT
            mult = 3
        max_tasks = experts * ceil_div(n, 128) * ceil_div(cap, 16)
        return int(sched), max(1, min(mult * cus, max_tasks))

    eff_rows = valid_shape_m if valid_shape_m > 0 else rows
    m_per_e = max(1, ceil_div(eff_rows, max(1, experts)))
    if m_per_e <= 16:
        sched = W16A16ScheduleId.SLIDER_BM16_BN128_BK32
        max_tasks = experts * ceil_div(n, 128)
        return int(sched), max(1, min((4 if arch == "gfx938" else 3) * cus, max_tasks))
    if m_per_e <= 32:
        sched = W16A16ScheduleId.SLIDER_BM32_BN128_BK32
        max_tasks = experts * ceil_div(n, 128) * 2
        return int(sched), max(1, min(3 * cus, max_tasks))
    if m_per_e <= 64:
        sched = W16A16ScheduleId.SLIDER_BM64_BN128_BK32
        max_tasks = experts * ceil_div(n, 128) * 2
        return int(sched), max(1, min(3 * cus, max_tasks))
    if k % 64 == 0 and k >= 256 and ceil_div(n, 32) * 2048 <= 0x30000000:
        return int(W16A16ScheduleId.PREFILL_BM128_BN128_BK64), 0
    return int(W16A16ScheduleId.PREFILL_BM128_BN128_BK32), 0


def _reference_w16a16_fallback(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    outputs: torch.Tensor,
    *,
    gemm_type: str,
    expert_layout: torch.Tensor | None,
    sorted_ids: torch.Tensor | None,
    expert_ids: torch.Tensor | None,
    num_tokens_padded: torch.Tensor | None,
    top_k: int,
    block_size: int | None,
) -> torch.Tensor:
    """Exact FP32 reference fallback for unaligned raw W16A16 shapes."""
    x_f = inputs.float()
    w_f = weight.float()
    if gemm_type == "dense":
        y = x_f.reshape(-1, inputs.size(-1)) @ w_f.t()
        outputs.copy_(y.to(outputs.dtype).view_as(outputs))
        return outputs
    if gemm_type == "batched":
        y = torch.bmm(x_f, w_f.transpose(-2, -1))
        outputs.copy_(y.to(outputs.dtype))
        return outputs
    if gemm_type == "grouped_strided":
        # A[M, G, K] @ B[G, N, K]^T -> C[M, G, N]
        y = torch.einsum("mgk,gnk->mgn", x_f, w_f)
        outputs.copy_(y.to(outputs.dtype))
        return outputs

    experts, n, k = w_f.shape
    x_2d = x_f.reshape(-1, k)
    if gemm_type == "grouped_masked":
        cap = x_2d.size(0) // experts
        x_3d = x_2d.view(experts, cap, k)
        out_3d = outputs.view(experts, cap, n)
        counts = expert_layout.tolist()
        for e in range(experts):
            live = max(0, min(cap, int(counts[e])))
            if live > 0:
                out_3d[e, :live].copy_((x_3d[e, :live] @ w_f[e].t()).to(outputs.dtype))
        return outputs
    if gemm_type == "grouped_contiguous":
        offs = expert_layout.tolist()
        total = x_2d.size(0)
        for e in range(experts):
            s = max(0, min(total, int(offs[e])))
            ed = max(s, min(total, int(offs[e + 1])))
            if ed > s:
                outputs[s:ed].copy_((x_2d[s:ed] @ w_f[e].t()).to(outputs.dtype))
        return outputs

    padded = min(int(num_tokens_padded.item()), sorted_ids.numel())
    bs = block_size or 1
    limit = x_2d.size(0) * top_k
    for blk in range(expert_ids.numel()):
        first = blk * bs
        if first >= padded:
            break
        e = int(expert_ids[blk].item())
        if e < 0 or e >= experts:
            continue
        for idx in range(first, min(padded, first + bs)):
            dst = int(sorted_ids[idx].item())
            if 0 <= dst < limit:
                src = dst // top_k
                outputs[dst : dst + 1].copy_((x_2d[src : src + 1] @ w_f[e].t()).to(outputs.dtype))
    return outputs


def hip_w16a16_gemm(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    *,
    gemm_type: str | None = None,
    weight_format: str = "mmac_n32",
    weight_dtype: torch.dtype | str | None = None,
    logical_n: int | None = None,
    expert_layout: torch.Tensor | None = None,
    sorted_ids: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
    num_tokens_padded: torch.Tensor | None = None,
    top_k: int = 1,
    block_size: int | None = None,
    outputs: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
    valid_shape_m: int = 0,
    schedule_id: int = 0,
    persistent_ctas: int = 0,
    workspace: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pure BF16/FP16 GEMM / BMM / MoE on HCU (gfx936 & gfx938) with FP32 accumulation.

    Supports ``dense``, ``batched`` (``[B,M,K] @ [B,N,K]^T``), ``grouped_strided``
    (``[M,G,K] @ [G,N,K]^T``), ``grouped_masked``, ``grouped_contiguous``, and ``indexed``.
    Outputs may be BF16, FP16, or FP32 (e.g. for ``lm_head``).
    For packed weights with ``N % 32 != 0`` (``N % 8 == 0``), pass ``logical_n`` or a
    preallocated ``outputs`` tensor so logical N is unambiguous.
    For concurrent HIP graphs captured on the same stream and replayed concurrently,
    pass distinct private ``workspace`` tensors kept alive for each graph's lifetime.
    """
    if output_dtype is None:
        output_dtype = outputs.dtype if outputs is not None else inputs.dtype
    if output_dtype not in _OUT_DTYPES:
        raise ValueError(f"expected BF16, FP16, or FP32 output_dtype, got {output_dtype}")
    if outputs is not None and outputs.dtype != output_dtype:
        raise ValueError(f"outputs.dtype={outputs.dtype} disagrees with requested output_dtype={output_dtype}")

    is_packed_nd = weight_format in ("mmac", "mmac_n32") and weight.ndim in (5, 6) and weight.dtype == torch.int32
    if is_packed_nd:
        k_tiles, n_tiles, *tile = weight.shape[-5:]
        if tuple(tile) != (2, 64, 4) or k_tiles * 32 != inputs.size(-1):
            raise ValueError("invalid HCU K32 N32 packed W16A16 weights")
        prefix = (weight.shape[0],) if weight.ndim == 6 else ()
        physical_n = n_tiles * 32
        weight_flat = weight.view(*prefix, physical_n, k_tiles * 16)
        eff_format = "mmac_n32"
    elif weight_format in ("mmac", "mmac_n32") and weight.dtype == torch.int32 and weight.ndim in (2, 3):
        physical_n = weight.size(-2)
        if physical_n % 32 != 0 or inputs.size(-1) % 32 != 0 or weight.size(-1) * 2 != inputs.size(-1):
            raise ValueError("invalid flattened HCU K32 N32 packed W16A16 weights")
        weight_flat = weight
        eff_format = "mmac_n32"
    elif weight_format in ("raw", "mmac", "mmac_n32") and weight.dtype in _W16_DTYPES and weight.ndim in (2, 3):
        physical_n = weight.size(-2)
        weight_flat = weight
        eff_format = "raw"
    else:
        raise ValueError(f"incompatible W16A16 weight format {weight_format!r}, dtype={weight.dtype}, shape={tuple(weight.shape)}")

    if eff_format == "mmac_n32":
        if logical_n is not None:
            n = int(logical_n)
        elif outputs is not None:
            n = outputs.size(-1)
        else:
            n = physical_n
        if n <= 0 or n % 8 != 0 or ceil_div(n, 32) * 32 != physical_n:
            raise ValueError(f"logical_n={n} does not match packed W16A16 physical_n={physical_n}")
    else:
        n = physical_n
        if logical_n is not None and int(logical_n) != n:
            raise ValueError(f"logical_n={logical_n} does not match raw weight N={n}")

    # Resolve routing mode and output shape BEFORE torch.compile/FakeTensor dispatch so eager and compiled agree.
    if gemm_type is None:
        if expert_layout is not None:
            gemm_type = "grouped_masked"
        elif sorted_ids is not None:
            gemm_type = "indexed"
        elif weight_flat.ndim == 3 and inputs.ndim == 3:
            gemm_type = "batched"
        else:
            gemm_type = "dense"
    if gemm_type not in _MODES:
        raise ValueError(f"unknown W16A16 routing mode {gemm_type!r}")

    expected_out_shape = (
        (inputs.size(0) * top_k, n)
        if gemm_type == "indexed"
        else (*inputs.shape[:-1], n)
    )
    if outputs is not None and tuple(outputs.shape) != tuple(expected_out_shape):
        raise ValueError(
            f"invalid output shape {tuple(outputs.shape)} or dtype {outputs.dtype}, "
            f"expected {expected_out_shape} {output_dtype}"
        )

    if torch.compiler.is_compiling() or isinstance(inputs, FakeTensor):
        if outputs is None:
            outputs = inputs.new_empty(expected_out_shape, dtype=output_dtype)
        w_dtype_str = str(weight_dtype).replace("torch.", "") if weight_dtype is not None else ""
        torch.ops.humming.hip_w16a16_out(
            inputs,
            weight_flat,
            outputs,
            gemm_type,
            eff_format,
            w_dtype_str,
            n,
            expert_layout,
            sorted_ids,
            expert_ids,
            num_tokens_padded,
            top_k,
            block_size,
            valid_shape_m,
            schedule_id,
            persistent_ctas,
            workspace,
        )
        return outputs

    if not inputs.is_cuda or torch.version.hip is None:
        raise ValueError("hip_w16a16_gemm requires a HIP device")
    arch = device_arch(inputs.device)

    if not isinstance(persistent_ctas, int) or not (0 <= persistent_ctas <= 65535):
        raise ValueError("persistent_ctas must fit an unsigned 16-bit integer (0..65535)")

    masked = gemm_type == "grouped_masked"
    contiguous = gemm_type == "grouped_contiguous"
    indexed = gemm_type == "indexed"
    strided = gemm_type == "grouped_strided"
    batched = gemm_type == "batched"
    grouped = gemm_type != "dense"

    if top_k < 1 or (not indexed and top_k != 1):
        raise ValueError("top_k applies only to indexed routing")
    if inputs.dtype not in _W16_DTYPES or inputs.ndim not in (2, 3):
        raise ValueError("expected bfloat16 or float16 inputs [M,K] or 3D grouped/batched inputs")
    b_dtype = weight_flat.dtype if eff_format == "raw" else _normalize_w16_dtype(inputs.dtype, weight_dtype)
    if b_dtype != inputs.dtype:
        raise ValueError(f"W16A16 requires matching input/weight dtypes, got a={inputs.dtype}, b={b_dtype}")
    if weight_flat.ndim != (3 if grouped else 2):
        raise ValueError("expected 2D dense or 3D grouped/batched W16A16 weights")
    if inputs.ndim == 3 and not (masked or strided or batched):
        raise ValueError(f"3D inputs not supported for routing mode {gemm_type!r}")

    experts = weight_flat.size(0) if grouped else 1
    k = inputs.size(-1)
    if eff_format == "raw" and weight_flat.size(-1) != k:
        raise ValueError("incompatible raw W16A16 weight K dimension")
    if k <= 0 or n <= 0 or experts <= 0 or experts > 65535:
        raise ValueError("invalid W16A16 dimensions")

    if strided:
        if inputs.ndim != 3 or inputs.size(1) != experts:
            raise ValueError("grouped_strided expects inputs [M, G, K] and weights [G, N, K]")
    if batched:
        if inputs.ndim != 3 or inputs.size(0) != experts:
            raise ValueError("batched expects inputs [B, M, K] and weights [B, N, K]")

    rows = inputs.numel() // k
    if not _w16a16_a_span_ok(gemm_type, rows, experts, k):
        raise ValueError("W16A16 A tile span exceeds 32-bit buffer descriptor range")
    if masked and (rows % experts or (inputs.ndim == 3 and inputs.size(0) != experts)):
        raise ValueError("masked inputs must have equal physical capacity per expert")
    if (masked or contiguous) != (expert_layout is not None):
        raise ValueError("unexpected presence of expert_layout")
    if expert_layout is not None:
        layout_size = experts + int(contiguous)
        if expert_layout.shape != (layout_size,) or expert_layout.dtype not in (torch.int32, torch.int64):
            raise ValueError("expected integer expert counts or contiguous row offsets")

    routing = (sorted_ids, expert_ids, num_tokens_padded)
    if indexed:
        if any(t is None or t.dtype != torch.int32 for t in routing):
            raise ValueError("indexed routing requires three int32 metadata tensors")
        if sorted_ids.ndim != 1 or expert_ids.ndim != 1 or num_tokens_padded.numel() != 1:
            raise ValueError("invalid indexed metadata shape")
        if block_size is None:
            if expert_ids.numel() == 0 and sorted_ids.numel() == 0:
                block_size = 1
            elif expert_ids.numel() and sorted_ids.numel() % expert_ids.numel() == 0:
                block_size = sorted_ids.numel() // expert_ids.numel()
        if not block_size or block_size < 1 or block_size * expert_ids.numel() < sorted_ids.numel():
            raise ValueError("pass the routing block_size for overallocated metadata")
    elif any(t is not None for t in routing) or block_size is not None:
        raise ValueError("indexed metadata requires indexed routing")

    sorted_capacity = sorted_ids.numel() if indexed else 0
    if max(rows, n, k, top_k, rows * top_k, block_size or 1, sorted_capacity) > 2**31 - 1:
        raise ValueError("W16A16 dimensions exceed HIP int32 arguments")
    if indexed and expert_ids.numel() > 2**31 - 1:
        raise ValueError("W16A16 indexed expert_ids exceeds HIP int32 arguments")

    # Validate explicit schedule_id upfront even when M == 0 so invalid IDs fail fast.
    if isinstance(schedule_id, bool) or not isinstance(schedule_id, int) or not (0 <= schedule_id <= 255):
        raise ValueError(f"unknown W16A16 schedule_id {schedule_id}")
    if schedule_id != 0:
        try:
            sid_enum = W16A16ScheduleId(int(schedule_id))
        except ValueError as exc:
            raise ValueError(f"unknown W16A16 schedule_id {schedule_id}") from exc
        spec = W16A16_SCHEDULE_SPECS[sid_enum]
        if n % 8 != 0 or k % spec.block_k != 0:
            raise ValueError(
                f"schedule {spec.name} requires N%8==0 and K divisible by {spec.block_k}, got N={n}, K={k}"
            )
        if spec.block_k == 64 and ceil_div(n, 32) * 2048 > 0x30000000:
            raise ValueError(f"schedule {spec.name} exceeds 32-bit BK64 B-descriptor stride range for N={n}")
        if sid_enum in W16A16_DECODE_SCHEDULES:
            if gemm_type not in ("dense", "batched", "grouped_strided"):
                raise ValueError(f"decode schedule {spec.name} does not support routing mode {gemm_type!r}")
            m_eff = rows if gemm_type == "dense" else (rows // experts)
            if spec.max_m > 0 and m_eff > spec.max_m:
                raise ValueError(f"decode schedule {spec.name} supports M <= {spec.max_m}, got M={m_eff}")
        elif 20 <= int(sid_enum) <= 29:
            if gemm_type == "indexed":
                raise ValueError(f"prefill schedule {spec.name} does not support routing mode 'indexed'")
        elif 30 <= int(sid_enum) <= 36:
            if gemm_type not in ("dense", "grouped_masked", "grouped_contiguous"):
                raise ValueError(f"slider schedule {spec.name} does not support routing mode {gemm_type!r}")
        elif sid_enum == W16A16ScheduleId.INDEXED_SLIDER_BN128:
            if not indexed or block_size not in (16, 32, 64, 128):
                raise ValueError(f"schedule {spec.name} requires indexed mode with block_size in (16,32,64,128)")

    shape = expected_out_shape
    with torch.cuda.device(inputs.device):
        capturing = torch.cuda.is_current_stream_capturing()
    if capturing:
        if outputs is None or eff_format != "mmac_n32":
            raise ValueError("HIP graph capture requires prepacked W16A16 weights and preallocated outputs")
        if inputs.data_ptr() % 16 or weight_flat.data_ptr() % 16:
            raise ValueError("HIP graph capture requires 16-byte aligned inputs and packed weights")

    if outputs is None:
        outputs = torch.empty(shape, device=inputs.device, dtype=output_dtype)

    readonly_tensors = [inputs, weight_flat]
    if expert_layout is not None:
        readonly_tensors.append(expert_layout)
    readonly_tensors.extend(t for t in routing if t is not None)
    tensors = [*readonly_tensors, outputs]
    if any(t.device != inputs.device or not t.is_contiguous() for t in tensors):
        raise ValueError("all W16A16 tensors must be contiguous and on the same HIP device")

    # Guard against outputs aliasing any read-only input/weight/routing storage (violates __restrict__ & cross-CTA safety).
    if outputs.nbytes > 0:
        out_lo = outputs.data_ptr()
        out_hi = out_lo + outputs.nbytes
        for t in readonly_tensors:
            if t.nbytes > 0 and t.data_ptr() < out_hi and out_lo < t.data_ptr() + t.nbytes:
                raise ValueError("W16A16 outputs must not overlap inputs, weights, or routing metadata")

    if rows == 0 or (indexed and (expert_ids.numel() == 0 or sorted_ids.numel() == 0)):
        return outputs

    can_n32 = n % 8 == 0 and k % 32 == 0 and k <= _W16A16_MAX_PACK_K and ceil_div(n, 32) * 2048 <= 0x60000000
    if eff_format == "mmac_n32" and not can_n32:
        raise ValueError("unsupported packed W16A16 dimensions")
    if eff_format != "mmac_n32":
        if can_n32:
            packed_nd = pack_w16a16_n32(weight_flat)
            prefix = (experts,) if grouped else ()
            weight_flat = packed_nd.view(*prefix, ceil_div(n, 32) * 32, k // 2)
            eff_format = "mmac_n32"
        else:
            if schedule_id != 0:
                raise ValueError(f"explicit W16A16 schedule_id={schedule_id} requires N%8==0 and K%32==0")
            return _reference_w16a16_fallback(
                inputs,
                weight_flat,
                outputs,
                gemm_type=gemm_type,
                expert_layout=expert_layout,
                sorted_ids=sorted_ids,
                expert_ids=expert_ids,
                num_tokens_padded=num_tokens_padded,
                top_k=top_k,
                block_size=block_size,
            )

    if inputs.data_ptr() % 16:
        inputs = inputs.clone()
    if weight_flat.data_ptr() % 16:
        weight_flat = weight_flat.clone()

    if indexed and block_size not in (16, 32, 64, 128) and expert_ids.numel() > 65535:
        raise ValueError("W16A16 indexed fallback exceeds HIP gridDim.y limit (65535)")

    groups_for_ws = 1 if gemm_type == "dense" else (experts if gemm_type in ("batched", "grouped_strided") else 1)
    m_for_ws = rows if gemm_type == "dense" else (rows // experts if gemm_type in ("batched", "grouped_strided") else rows)

    # Validate user-supplied workspace if any; never allocate or consume capture reserve unless Split-K is actually needed.
    user_workspace = workspace
    if user_workspace is not None:
        if user_workspace.device != inputs.device or user_workspace.dtype not in (torch.float32, torch.int32):
            raise ValueError("W16A16 workspace must be FP32 or INT32 on the input device")
        if not user_workspace.is_contiguous() or user_workspace.data_ptr() % 16:
            raise ValueError("W16A16 workspace must be contiguous and 16-byte aligned")

    cu_cnt = device_cu_count(inputs.device)
    resolved_schedule = schedule_id
    resolved_ctas = persistent_ctas
    from humming.tune.hcu import hcu_heuristics_map

    out_dt_str = (
        "bfloat16" if output_dtype == torch.bfloat16 else ("float16" if output_dtype == torch.float16 else "float32")
    )
    policy = hcu_heuristics_map.get(arch)
    if resolved_schedule == 0:
        avail_ws_bytes = (
            user_workspace.nbytes
            if user_workspace is not None
            else _peek_w16a16_workspace_bytes(inputs.device, capturing)
        )
        if policy is not None and hasattr(policy, "select_w16a16_n32_schedule"):
            resolved_schedule, auto_ctas = policy.select_w16a16_n32_schedule(
                gemm_type=gemm_type,
                experts=experts,
                n=n,
                k=k,
                rows=rows,
                valid_shape_m=valid_shape_m,
                block_size=block_size or 1,
                cu_count=cu_cnt,
                ws_bytes=avail_ws_bytes,
                out_dtype=out_dt_str,
            )
        else:
            resolved_schedule, auto_ctas = _select_analytical_w16a16_schedule(
                arch=arch,
                gemm_type=gemm_type,
                experts=experts,
                n=n,
                k=k,
                rows=rows,
                valid_shape_m=valid_shape_m,
                block_size=block_size or 1,
                cu_count=cu_cnt,
                ws_bytes=avail_ws_bytes,
            )
        if resolved_ctas <= 0 and auto_ctas > 0:
            resolved_ctas = auto_ctas
    elif resolved_ctas <= 0:
        if policy is not None and hasattr(policy, "resolve_w16a16_persistent_ctas"):
            resolved_ctas = policy.resolve_w16a16_persistent_ctas(resolved_schedule, cu_count=cu_cnt)
        else:
            spec = W16A16_SCHEDULE_SPECS[W16A16ScheduleId(resolved_schedule)]
            if spec.is_persistent and spec.ctas_per_cu > 0:
                resolved_ctas = spec.ctas_per_cu * cu_cnt

    required = w16a16_workspace_bytes(m_for_ws, n, resolved_schedule, groups_for_ws)
    active_workspace: torch.Tensor | None = None
    if required > 0:
        if user_workspace is not None:
            if user_workspace.nbytes < required:
                if capturing and schedule_id == 0:
                    resolved_schedule = (
                        int(W16A16ScheduleId.DENSE_N32_W4)
                        if m_for_ws <= 64
                        else int(W16A16ScheduleId.PREFILL_BM64_BN128_BK32)
                    )
                    required = 0
                else:
                    raise ValueError(
                        f"W16A16 schedule {resolved_schedule} requires {required} workspace bytes, "
                        f"got {user_workspace.nbytes}"
                    )
            else:
                active_workspace = user_workspace
        else:
            active_workspace = ensure_w16a16_workspace(inputs.device, required)
            if active_workspace is None or active_workspace.nbytes < required:
                if capturing and schedule_id == 0:
                    resolved_schedule = (
                        int(W16A16ScheduleId.DENSE_N32_W4)
                        if m_for_ws <= 64
                        else int(W16A16ScheduleId.PREFILL_BM64_BN128_BK32)
                    )
                    required = 0
                    active_workspace = None
                else:
                    raise ValueError(
                        f"explicit W16A16 schedule {resolved_schedule} requires {required} workspace bytes during capture"
                    )
        if required > 0 and active_workspace is not None:
            address = active_workspace.data_ptr()
            if any(t.nbytes > 0 and t.data_ptr() < address + required and address < t.data_ptr() + t.nbytes for t in tensors):
                raise ValueError("W16A16 workspace overlaps an input or output tensor")

    blocks = expert_ids.numel() if indexed else resolved_ctas
    packed_mode = _MODES.index(gemm_type) | ((resolved_schedule & 0xFF) << 4)
    if indexed and resolved_ctas > 0:
        packed_mode |= (resolved_ctas & 0xFFFF) << 12

    out_mode = 0 if output_dtype == torch.bfloat16 else (1 if output_dtype == torch.float16 else 2)
    if is_recording_enabled():
        in_dt_str = "float16" if inputs.dtype == torch.float16 else "bfloat16"
        record_hcu_workload(
            family="w16a16",
            arch=arch,
            num_cu=cu_cnt,
            gemm_type=gemm_type,
            experts=experts,
            n=n,
            k=k,
            rows=rows,
            valid_shape_m=valid_shape_m,
            a_dtype=in_dt_str,
            b_dtype=in_dt_str,
            out_dtype=out_dt_str,
            block_size=block_size or 0,
            top_k=top_k,
            expert_layout=expert_layout,
            capturing=capturing,
            selected_schedule=int(resolved_schedule),
            selected_ctas=int(resolved_ctas),
            source="explicit" if schedule_id else (get_last_decision_source() or "analytical"),
        )
    launch(
        "w16a16_n32",
        "humming_gemm_w16a16_n32",
        "p" * 7 + "i" * 12 + "pq",
        inputs.device,
        inputs,
        weight_flat,
        outputs,
        expert_layout,
        *routing,
        rows,
        experts,
        n,
        k,
        packed_mode,
        blocks,
        top_k,
        block_size or 1,
        sorted_capacity,
        int(inputs.dtype == torch.bfloat16),
        out_mode,
        int(expert_layout is not None and expert_layout.dtype == torch.int64),
        active_workspace,
        active_workspace.nbytes if active_workspace is not None else 0,
    )
    return outputs


@register_op("humming::hip_w16a16_out", mutates_args=["outputs", "workspace"])
def _hip_w16a16_out(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    outputs: torch.Tensor,
    gemm_type: str | None = None,
    weight_format: str = "mmac_n32",
    weight_dtype: str = "",
    logical_n: int = 0,
    expert_layout: torch.Tensor | None = None,
    sorted_ids: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
    num_tokens_padded: torch.Tensor | None = None,
    top_k: int = 1,
    block_size: int | None = None,
    valid_shape_m: int = 0,
    schedule_id: int = 0,
    persistent_ctas: int = 0,
    workspace: torch.Tensor | None = None,
) -> None:
    if isinstance(inputs, FakeTensor):
        if weight_format == "mmac_n32" and logical_n > 0:
            if logical_n % 8 != 0 or weight.size(-2) != ceil_div(logical_n, 32) * 32:
                raise ValueError("invalid logical_n for packed W16A16")
        return
    hip_w16a16_gemm(
        inputs,
        weight,
        gemm_type=gemm_type,
        weight_format=weight_format,
        weight_dtype=weight_dtype or None,
        logical_n=logical_n if logical_n > 0 else None,
        expert_layout=expert_layout,
        sorted_ids=sorted_ids,
        expert_ids=expert_ids,
        num_tokens_padded=num_tokens_padded,
        top_k=top_k,
        block_size=block_size,
        outputs=outputs,
        output_dtype=outputs.dtype,
        valid_shape_m=valid_shape_m,
        schedule_id=schedule_id,
        persistent_ctas=persistent_ctas,
        workspace=workspace,
    )
