# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""HCU W8A8 (INT8 on gfx936/gfx938, native FP8 on gfx938) with wave64 N32 MMAC layout."""

from __future__ import annotations

import threading

import torch
from torch._subclasses.fake_tensor import FakeTensor

from humming.jit.hip import device_arch, device_cu_count, launch
from humming.ops.utils import register_op
from humming.tune.hcu import (
    GFX938_W8A8_DENSE_SCHEDULES,
    W8A8ScheduleId,
    hcu_heuristics_map,
)
from humming.tune.hcu_config import get_last_decision_source
from humming.tune.recorder import is_recording_enabled, record_hcu_workload
from humming.utils.math import ceil_div

# Includes split-K, prefill and explicit dense schedules.
DENSE_INT8_BF16_SCALE_FIRST = True

_FP8_E4M3 = torch.float8_e4m3fn
_FP8_E5M2 = torch.float8_e5m2
_FP8_DTYPES = (_FP8_E4M3, _FP8_E5M2)
_MODES = ("dense", "grouped_masked", "grouped_contiguous", "indexed", "grouped_strided")
_DEFAULT_WORKSPACE_BYTES = 16 * 1024 * 1024
_DENSE_SPLITS = {int(sid): spec[2] for sid, spec in GFX938_W8A8_DENSE_SCHEDULES.items()}
_W8A8_COMMON_LEGACY_IDS = frozenset({
    1, 2, 3, 4, 5, 6, 7, 8,
    10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 33, 34, 35,
})
_W8A8_PROJ_LEGACY_IDS = frozenset({24, 25, 26, 27, 28, 29, 31, 32, 36})
_W8A8_RAW_DTYPES = (torch.int8, _FP8_E4M3, _FP8_E5M2)
_W8A8_MAX_PACK_K = 65535 * 64
_workspace_lock = threading.Lock()
_stream_workspaces: dict[tuple[int, int], torch.Tensor] = {}
_device_reserves: dict[int, torch.Tensor] = {}
# An instantiated graph retains the original address even after a larger warmup.
_retired_workspaces: list[torch.Tensor] = []


def ensure_w8a8_workspace(
    device: torch.device | str | int, min_bytes: int = _DEFAULT_WORKSPACE_BYTES,
) -> torch.Tensor | None:
    """Warm up stream-local scratch and a spare for a private graph capture stream.

    Capture may claim the spare once and never allocates on a miss. Concurrent
    graphs captured on the same stream must pass distinct explicit workspaces.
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
            # Replenish even on a stream cache hit. Capture can switch streams
            # after warmup, and a previous capture may have claimed the spare.
            if reserve is None or reserve.nbytes < capacity:
                _device_reserves[index] = torch.empty(capacity // 4, device=target, dtype=torch.int32)
            if cached is not None and cached.nbytes >= min_bytes:
                return cached
            replacement = torch.empty(capacity // 4, device=target, dtype=torch.int32)
        if cached is not None:
            _retired_workspaces.append(cached)
        _stream_workspaces[key] = replacement
        return replacement


def w8a8_workspace_bytes(rows: int, n: int, schedule_id: int) -> int:
    """Bytes for [N32, splits, 2, 4, rows, 4] INT32 or FP32 partials."""
    splits = _DENSE_SPLITS.get(schedule_id, 1)
    return ceil_div(n, 32) * 32 * rows * splits * 4 if splits > 1 else 0


def _supports_dense_schedule(arch: str, fmt: int, bf16: bool, rows: int, schedule: int) -> bool:
    """Mirror the instantiation tiers in dispatch_decode_w8, independent of AUTO policy."""
    if schedule in (57, 58):
        return True
    if rows > 64:
        return False
    if rows > 48:
        if fmt >= 2:
            return schedule in (42, 51)
        return schedule in ((41, 42, 51, 53, 56) if bf16 else (42, 51, 53))
    if fmt >= 2:
        return schedule in (42, 44, 47, 51, 55)
    if not bf16:
        return schedule in (41, 42, 44, 46, 47, 51, 53, 55, 56)
    if arch == "gfx938" and fmt == 0:
        return 40 <= schedule <= 56
    return schedule in (41, 42, 43, 44, 46, 47, 50, 51, 52, 53, 55, 56) or (fmt == 1 and schedule == 48)


def _supports_compact_schedule(
    mode: str, rows: int, n: int, k: int, block_size: int | None, schedule: int,
) -> bool:
    """Exact legacy kernels in dispatch_w8_compact for FMT 2 through 4."""
    if mode == "dense":
        if rows <= 64:
            return schedule == 7 or (schedule == 6 and k % 256 == 0)
        return schedule == 10 and n % 256 == 0
    if n % 256:
        return False
    if mode == "indexed":
        return schedule == 30 and block_size in (16, 32, 64, 128)
    return (mode == "grouped_masked" and schedule == 4) or (mode == "grouped_contiguous" and schedule == 16)


def _w8a8_a_span_ok(gemm_type: str, rows: int, experts: int, k: int) -> bool:
    """Check that the A buffer descriptor span fits 32-bit offsets for the active tile."""
    if rows <= 0 or k <= 0:
        return True
    if gemm_type == "grouped_strided":
        m = rows // max(1, experts)
        tile_rows = min(max(1, m), 128)
        return ((tile_rows - 1) * max(1, experts) + 1) * k < 2**31
    if gemm_type == "grouped_masked":
        tile_rows = min(max(1, rows // max(1, experts)), 128)
    else:
        tile_rows = min(max(1, rows), 256)
    return tile_rows * k < 2**31


def _supports_legacy_w8_schedule(
    arch: str, fmt: int, bf16: bool, mode: str, n: int, block_size: int | None, schedule: int,
) -> bool:
    if schedule == 0:
        return True
    if mode == "indexed":
        return schedule == 30 and block_size in (16, 32, 64, 128) and n % 256 == 0
    if schedule == 30:
        return False
    if schedule in _W8A8_PROJ_LEGACY_IDS:
        return arch == "gfx936" and fmt == 0 and bf16 and mode in ("dense", "grouped_strided")
    return schedule in _W8A8_COMMON_LEGACY_IDS


def _normalize_b_dtype(
    a_dtype: torch.dtype,
    weight: torch.Tensor,
    weight_dtype: torch.dtype | str | None,
) -> torch.dtype:
    if isinstance(weight_dtype, torch.dtype):
        return weight_dtype
    if isinstance(weight_dtype, str):
        mapping = {
            "int8": torch.int8,
            "uint8": torch.uint8,
            "float8e4m3": _FP8_E4M3,
            "float8_e4m3fn": _FP8_E4M3,
            "e4m3": _FP8_E4M3,
            "float8e5m2": _FP8_E5M2,
            "float8_e5m2": _FP8_E5M2,
            "e5m2": _FP8_E5M2,
        }
        if weight_dtype not in mapping:
            raise ValueError(f"unsupported W8A8 weight_dtype {weight_dtype!r}")
        return mapping[weight_dtype]
    if weight.dtype in (torch.int8, _FP8_E4M3, _FP8_E5M2):
        return weight.dtype
    return a_dtype


def _resolve_w8a8_fmt(arch: str, a_dtype: torch.dtype, b_dtype: torch.dtype) -> int:
    if a_dtype == torch.int8 and b_dtype in (torch.int8, torch.uint8):
        return 0
    if a_dtype in _FP8_DTYPES and b_dtype in _FP8_DTYPES:
        if arch != "gfx938":
            raise ValueError(f"native W8A8 FP8 requires gfx938, got {arch}")
        if a_dtype == _FP8_E4M3 and b_dtype == _FP8_E4M3:
            return 1
        if a_dtype == _FP8_E5M2 and b_dtype == _FP8_E4M3:
            return 2
        if a_dtype == _FP8_E4M3 and b_dtype == _FP8_E5M2:
            return 3
        return 4
    raise ValueError(f"unsupported W8A8 operand dtypes: a={a_dtype}, b={b_dtype}")


def can_pack_w8a8_n32(
    weight: torch.Tensor,
    scale: torch.Tensor | None = None,
    *,
    canonical_offset_binary: bool = False,
) -> bool:
    if weight.device.type not in ("cpu", "cuda") or not weight.is_contiguous() or weight.ndim not in (2, 3):
        return False
    if canonical_offset_binary:
        if weight.dtype != torch.int32:
            return False
        n, words = weight.shape[-2:]
        k = words * 4
    else:
        if weight.dtype not in _W8A8_RAW_DTYPES:
            return False
        n, k = weight.shape[-2:]
    if weight.is_cuda and weight.dtype in _FP8_DTYPES and device_arch(weight.device) != "gfx938":
        return False
    if weight.ndim == 3 and weight.size(0) == 0:
        return False
    if n <= 0 or k <= 0 or k > _W8A8_MAX_PACK_K or n % (8 if weight.ndim == 2 else 32) or k % 64:
        return False
    if weight.data_ptr() % 4 != 0:
        return False
    if scale is not None and scale.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        return False
    return True


def pack_w8a8_n32(
    weight: torch.Tensor,
    *,
    canonical_offset_binary: bool = False,
) -> torch.Tensor:
    """Pack [N,K] or [E,N,K] 1-byte weights (or canonical [E,N,K/4] uint8 words) to N32 layout."""
    if weight.ndim not in (2, 3) or not weight.is_contiguous():
        raise ValueError("expected contiguous 2D or 3D W8A8 weight tensor")
    if canonical_offset_binary:
        if weight.dtype != torch.int32:
            raise ValueError("canonical offset-binary W8A8 weights must be int32 [..., N, K/4]")
        n, words = weight.shape[-2:]
        k = words * 4
    else:
        if weight.dtype not in _W8A8_RAW_DTYPES:
            raise ValueError(
                f"unsupported raw W8A8 weight dtype {weight.dtype}; "
                "use int8/fp8 for raw weights or weight_format='humming' for canonical offset-binary uint8"
            )
        n, k = weight.shape[-2:]
        if weight.is_cuda and weight.dtype in _FP8_DTYPES:
            arch = device_arch(weight.device)
            if arch != "gfx938":
                raise ValueError(f"native W8A8 FP8 packing requires gfx938, got {arch}")
    experts = weight.size(0) if weight.ndim == 3 else 1
    dense = weight.ndim == 2
    cpu = weight.device.type == "cpu"
    alignment = 8 if dense else 32
    if experts <= 0 or n <= 0 or k <= 0 or k > _W8A8_MAX_PACK_K or n % alignment or k % 64:
        raise ValueError(
            f"native W8A8 N32 packing requires N divisible by {alignment}, K divisible by 64, and K <= {_W8A8_MAX_PACK_K}"
        )
    if weight.data_ptr() % 4 != 0:
        if not cpu:
            with torch.cuda.device(weight.device):
                if torch.cuda.is_current_stream_capturing():
                    raise ValueError("pack W8A8 weights requires 4-byte alignment during capture")
        weight = weight.clone()
    n_tiles = ceil_div(n, 32)
    prefix = (experts,) if weight.ndim == 3 else ()
    if cpu:
        # Match GPU packing. Offset-binary zero becomes signed zero after XOR.
        words = weight if canonical_offset_binary else weight.view(torch.int32)
        if n % 32:
            fill = -2139062144 if canonical_offset_binary else 0
            words = torch.nn.functional.pad(words, (0, 0, 0, n_tiles * 32 - n), value=fill)
        p = len(prefix)
        packed = (
            words.view(*prefix, n_tiles, 4, 4, 2, k // 64, 4, 2, 2)
            .permute(
                *range(p),
                p + 4,  # k tile
                p,  # n tile
                p + 6,  # half K
                p + 5,  # lane group
                p + 2,
                p + 1,
                p + 3,
                p + 7,
            )
            .contiguous()
            .view(*prefix, k // 64, n_tiles, 2, 64, 4)
        )
        if canonical_offset_binary:
            packed.bitwise_xor_(-2139062144)  # 0x80808080
        return packed
    if dense:
        with torch.cuda.device(weight.device):
            if torch.cuda.is_current_stream_capturing():
                raise ValueError("pack dense W8A8 weights before graph capture")
        ensure_w8a8_workspace(weight.device)
    result = torch.empty((*prefix, k // 64, n_tiles, 2, 64, 4), dtype=torch.int32, device=weight.device)
    launch(
        "w8a8_n32",
        "humming_pack_w8a8_n32",
        "ppiiii",
        weight.device,
        weight,
        result,
        experts,
        n,
        k,
        int(canonical_offset_binary),
    )
    return result


def _pack_layer_w8a8(
    weight: torch.Tensor,
    *,
    canonical_offset_binary: bool = False,
) -> torch.Tensor:
    return pack_w8a8_n32(weight, canonical_offset_binary=canonical_offset_binary)


def _reference_w8a8_fallback(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    outputs: torch.Tensor,
    *,
    gemm_type: str,
    expert_layout: torch.Tensor | None,
    sorted_ids: torch.Tensor | None,
    expert_ids: torch.Tensor | None,
    num_tokens_padded: torch.Tensor | None,
    top_k: int,
    block_size: int | None,
    canonical_offset_binary: bool,
) -> torch.Tensor:
    if canonical_offset_binary:
        k = inputs.size(-1)
        prefix = weight.shape[:-2]
        n = weight.size(-2)
        w_bytes = weight.view(torch.uint8).view(*prefix, n, k)
        w_f = (w_bytes.to(torch.int16) - 128).float()
    else:
        w_f = weight.float()

    x_2d = inputs.reshape(-1, inputs.size(-1)).float()
    sx_1d = input_scale.reshape(-1).float()
    sw_f = weight_scale.float()

    if gemm_type == "dense":
        y = (x_2d @ w_f.t()) * sx_1d.unsqueeze(-1) * sw_f.reshape(1, -1)
        outputs.copy_(y.to(outputs.dtype).view_as(outputs))
        return outputs

    experts = w_f.size(0)
    n = w_f.size(1)
    sw_2d = sw_f.reshape(experts, n)

    if gemm_type == "grouped_masked":
        cap = x_2d.size(0) // experts
        x_3d = x_2d.view(experts, cap, -1)
        sx_2d = sx_1d.view(experts, cap)
        out_3d = outputs.view(experts, cap, n)
        counts = expert_layout.tolist()
        for e in range(experts):
            live = max(0, min(cap, int(counts[e])))
            if live > 0:
                ye = (x_3d[e, :live] @ w_f[e].t()) * sx_2d[e, :live].unsqueeze(-1) * sw_2d[e].unsqueeze(0)
                out_3d[e, :live].copy_(ye.to(outputs.dtype))
        return outputs

    if gemm_type == "grouped_contiguous":
        offs = expert_layout.tolist()
        total = x_2d.size(0)
        for e in range(experts):
            s = max(0, min(total, int(offs[e])))
            ed = max(s, min(total, int(offs[e + 1])))
            if ed > s:
                ye = (x_2d[s:ed] @ w_f[e].t()) * sx_1d[s:ed].unsqueeze(-1) * sw_2d[e].unsqueeze(0)
                outputs[s:ed].copy_(ye.to(outputs.dtype))
        return outputs

    # indexed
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
        end = min(padded, first + bs)
        for idx in range(first, end):
            dst = int(sorted_ids[idx].item())
            if 0 <= dst < limit:
                src = dst // top_k
                ye = (x_2d[src : src + 1] @ w_f[e].t()) * sx_1d[src] * sw_2d[e].unsqueeze(0)
                outputs[dst : dst + 1].copy_(ye.to(outputs.dtype))
    return outputs


def hip_w8a8_gemm(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    expert_layout: torch.Tensor | None = None,
    gemm_type: str | None = None,
    sorted_ids: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
    num_tokens_padded: torch.Tensor | None = None,
    top_k: int = 1,
    block_size: int | None = None,
    outputs: torch.Tensor | None = None,
    output_dtype: torch.dtype = torch.bfloat16,
    weight_format: str = "mmac",
    weight_dtype: torch.dtype | str | None = None,
    valid_shape_m: int = 0,
    schedule_id: int = 0,
    persistent_ctas: int = 0,
    workspace: torch.Tensor | None = None,
) -> torch.Tensor:
    """W8A8 GEMM/MoE (INT8 on gfx936/gfx938, FP8 on gfx938).

    grouped_strided directly projects [M,G,K] onto [M,G,N] with packed
    [G,N,K] weights and scales [M,G] and [G,N], without a transpose.

    For capture, pass packed weights, FP32 scales and fixed outputs. Keep an
    explicit workspace alive for the graph lifetime if replays can overlap.
    Each concurrent graph needs separate contiguous, 16-byte aligned INT32
    storage (FP32 storage also works for FP8). Split-K writes every valid slot.
    Dense N must be divisible by 8, grouped N by 32, and K by 64 for N32.
    Schedules 40-56 cover up to 64 rows. 57/58 use 64/128 rows per CTA.
    Without an explicit workspace, warm up outside capture to reserve scratch.
    """
    is_packed_nd = weight_format in ("mmac", "mmac_n32") and weight.ndim in (5, 6) and weight.dtype == torch.int32
    if is_packed_nd:
        k_tiles, n_tiles, *tile = weight.shape[-5:]
        if tuple(tile) != (2, 64, 4) or k_tiles * 64 != inputs.size(-1):
            raise ValueError("invalid HCU N32 packed W8A8 weights")
        prefix = (weight.shape[0],) if weight.ndim == 6 else ()
        physical_n = n_tiles * 32
        weight_flat = weight.view(*prefix, physical_n, k_tiles * 16)
        eff_format = "mmac_n32"
    else:
        weight_flat = weight
        eff_format = "raw" if (weight_format == "mmac" and weight.element_size() == 1) else weight_format

    # This also covers the flattened weight passed through the compiled out op.
    physical_n = weight_flat.size(-2)
    n = physical_n
    if eff_format == "mmac_n32" and (
        weight_flat.dtype != torch.int32 or physical_n % 32 or inputs.size(-1) % 64
        or weight_flat.size(-1) * 4 != inputs.size(-1)
    ):
        raise ValueError("invalid flattened HCU N32 packed W8A8 weights")
    if eff_format == "mmac_n32" and weight_flat.ndim == 2:
        n = weight_scale.numel()
        if weight_scale.shape not in ((n,), (n, 1), (1, n)):
            raise ValueError("expected a vector of dense channel scales")
        if n <= 0 or n % 8 or ceil_div(n, 32) * 32 != physical_n:
            raise ValueError("logical N does not match packed W8A8 N32 storage")
        if outputs is not None and (
            outputs.shape != (*inputs.shape[:-1], n) or outputs.dtype != output_dtype
        ):
            raise ValueError("invalid W8A8 output shape or dtype")

    if torch.compiler.is_compiling() or isinstance(inputs, FakeTensor):
        if outputs is None:
            shape = (
                (inputs.size(0) * top_k, n)
                if gemm_type == "indexed"
                else (*inputs.shape[:-1], n)
            )
            outputs = inputs.new_empty(shape, dtype=output_dtype)
        w_dtype_str = (
            str(weight_dtype).replace("torch.", "") if weight_dtype is not None else ""
        )
        torch.ops.humming.hip_w8a8_out(
            inputs,
            weight_flat,
            input_scale,
            weight_scale,
            outputs,
            expert_layout,
            gemm_type,
            sorted_ids,
            expert_ids,
            num_tokens_padded,
            top_k,
            block_size,
            eff_format,
            w_dtype_str,
            valid_shape_m,
            schedule_id,
            persistent_ctas,
            workspace,
        )
        return outputs

    if not inputs.is_cuda or torch.version.hip is None:
        raise ValueError("hip_w8a8_gemm requires a HIP device")
    arch = device_arch(inputs.device)
    if gemm_type is None:
        gemm_type = "grouped_masked" if expert_layout is not None else "dense"
    if gemm_type not in _MODES:
        raise ValueError(f"unknown routing mode {gemm_type!r}")

    masked = gemm_type == "grouped_masked"
    contiguous = gemm_type == "grouped_contiguous"
    indexed = gemm_type == "indexed"
    strided = gemm_type == "grouped_strided"
    grouped = gemm_type != "dense"

    if top_k < 1 or (not indexed and top_k != 1):
        raise ValueError("top_k applies only to indexed routing")
    if inputs.dtype not in (torch.int8, *_FP8_DTYPES) or inputs.ndim not in (2, 3):
        raise ValueError("expected int8 or fp8 inputs [M,K] or [E,capacity,K]")
    if weight_flat.ndim != (3 if grouped else 2) or (inputs.ndim == 3 and not (masked or strided)):
        raise ValueError("expected [N,K] dense or [E,N,K] grouped weights")

    b_dtype = _normalize_b_dtype(inputs.dtype, weight_flat, weight_dtype)
    fmt = _resolve_w8a8_fmt(arch, inputs.dtype, b_dtype)

    experts = weight_flat.shape[0] if grouped else 1
    packed_k = weight_flat.size(-1)
    k = inputs.shape[-1]
    if isinstance(schedule_id, bool) or not isinstance(schedule_id, int) or not 0 <= schedule_id <= 255:
        raise ValueError(f"invalid W8A8 schedule {schedule_id}")
    if isinstance(persistent_ctas, bool) or not isinstance(persistent_ctas, int) or not 0 <= persistent_ctas <= 65535:
        raise ValueError("persistent_ctas must fit an unsigned 16-bit integer (0..65535)")

    if eff_format == "raw":
        if weight_flat.dtype == torch.uint8 and weight_dtype is not None and b_dtype == torch.int8:
            weight_flat = weight_flat.view(torch.int8)
        elif weight_flat.dtype not in _W8A8_RAW_DTYPES:
            raise ValueError(
                f"unsupported raw W8A8 weight dtype {weight_flat.dtype}; "
                "use int8/fp8 for raw weights or weight_format='humming' for canonical offset-binary uint8"
            )
        if b_dtype != weight_flat.dtype:
            raise ValueError(f"raw W8A8 weight_dtype ({b_dtype}) must match weight.dtype ({weight_flat.dtype})")
        valid_packing = packed_k == k
    elif eff_format == "humming":
        if fmt != 0:
            raise ValueError("canonical offset-binary W8A8 (weight_format='humming') requires INT8 operands")
        valid_packing = weight_flat.dtype == torch.int32 and packed_k * 4 == k
    elif eff_format == "mmac_n32":
        valid_packing = weight_flat.dtype == torch.int32 and packed_k * 4 == k
    else:
        raise ValueError(f"unknown W8A8 weight format {weight_format!r}")
    if not valid_packing or k <= 0 or n <= 0 or experts <= 0:
        raise ValueError("incompatible W8A8 weight dtype or dimensions")
    if fmt == 0 and k > (2**31 - 1) // 16384:
        raise ValueError("K exceeds the safe INT32 accumulation range for W8A8")

    rows = inputs.numel() // k
    if strided:
        if inputs.ndim != 3 or inputs.size(1) != experts:
            raise ValueError("grouped_strided expects inputs [M,G,K] and weights [G,N,K]")
        if arch != "gfx936" or fmt != 0 or output_dtype != torch.bfloat16:
            raise ValueError("grouped_strided requires gfx936 INT8 with BF16 output")
        # The A buffer descriptor spans up to 128 interleaved rows within 31-bit signed offsets.
        if (experts > 65535 or n % 256 or k % 256 or not _w8a8_a_span_ok("grouped_strided", rows, experts, k)
                or experts * n >= 2**31 or n * k >= 2**31):
            raise ValueError("unsupported grouped_strided projection dimensions")
        if schedule_id not in (
            W8A8ScheduleId.AUTO, W8A8ScheduleId.W8_PROJECT,
            W8A8ScheduleId.W8_PROJECT_SPLITK, W8A8ScheduleId.W8_PROJECT_ROWS,
        ):
            raise ValueError("unsupported grouped_strided schedule")
    if masked and (rows % experts or (inputs.ndim == 3 and inputs.shape[0] != experts)):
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

    if input_scale is None or input_scale.dtype != torch.float32:
        raise ValueError("expected FP32 per-token input scales")
    capacity = rows // experts if masked else rows
    row_shapes = {(rows,), (rows, 1)}
    if masked:
        row_shapes.update({(experts, capacity), (experts, capacity, 1)})
    if strided:
        row_shapes.update({(inputs.size(0), experts), (inputs.size(0), experts, 1)})
    channel_shape = (experts, n) if grouped else (n,)
    channel_shapes = {channel_shape, (*channel_shape, 1)}
    if not grouped:
        channel_shapes.add((1, n))
    if input_scale.shape not in row_shapes or weight_scale.shape not in channel_shapes:
        raise ValueError("expected one scale per physical input row and per expert output channel")
    if weight_scale.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("unsupported channel scale dtype")
    if output_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("expected BF16 or FP16 output")

    sorted_capacity = sorted_ids.numel() if indexed else 0
    if max(rows, n, k, top_k, rows * top_k, block_size or 1, sorted_capacity) > 2**31 - 1:
        raise ValueError("W8A8 dimensions exceed HIP int32 arguments")
    if indexed and expert_ids.numel() > 2**31 - 1:
        raise ValueError("W8A8 indexed expert_ids exceeds HIP int32 arguments")

    packed_n = ceil_div(n, 32) * 32
    can_n32 = (
        n % (32 if grouped else 8) == 0
        and k % 64 == 0
        and k <= _W8A8_MAX_PACK_K
        and packed_n * k <= 2**31
        and experts <= 65535
        and _w8a8_a_span_ok(gemm_type, rows, experts, k)
    )
    if eff_format == "mmac_n32" and not can_n32:
        raise ValueError("unsupported packed W8A8 dimensions")

    shape = (rows * top_k, n) if indexed else (*inputs.shape[:-1], n)
    with torch.cuda.device(inputs.device):
        capturing = torch.cuda.is_current_stream_capturing()
    if capturing:
        if not grouped:
            if outputs is None or eff_format != "mmac_n32" or weight_scale.dtype != torch.float32:
                raise ValueError("capture requires prepacked weights, FP32 scales and preallocated outputs")
            if inputs.data_ptr() % 16 or weight_flat.data_ptr() % 16:
                raise ValueError("capture requires 16-byte aligned activations and packed weights")
        elif eff_format != "mmac_n32" and not (can_n32 and arch == "gfx938" and experts == 1 and fmt == 0):
            raise ValueError("grouped capture requires prepacked mmac_n32 weights")
    if outputs is None:
        outputs = torch.empty(shape, device=inputs.device, dtype=output_dtype)
    elif outputs.shape != shape or outputs.dtype != output_dtype:
        raise ValueError("invalid output shape or dtype")

    readonly_tensors = [inputs, weight_flat, input_scale, weight_scale]
    if expert_layout is not None:
        readonly_tensors.append(expert_layout)
    readonly_tensors.extend(t for t in routing if t is not None)
    tensors = [*readonly_tensors, outputs]
    if any(t.device != inputs.device or not t.is_contiguous() for t in tensors):
        raise ValueError("all tensors must be contiguous and on the same HIP device")
    if outputs.nbytes > 0 and not isinstance(outputs, FakeTensor):
        out_lo = outputs.data_ptr()
        out_hi = out_lo + outputs.nbytes
        for t in readonly_tensors:
            if t.nbytes > 0 and not isinstance(t, FakeTensor) and t.data_ptr() < out_hi and out_lo < t.data_ptr() + t.nbytes:
                raise ValueError("W8A8 outputs must not overlap inputs, weights, scales, or routing metadata")

    if schedule_id >= 40:
        supported = not grouped and can_n32 and _supports_dense_schedule(
            arch, fmt, output_dtype == torch.bfloat16, rows, schedule_id,
        )
        if not supported:
            raise ValueError(
                f"unsupported W8A8 schedule {schedule_id} for {arch} FMT={fmt} {output_dtype} M={rows}"
            )
    elif fmt >= 2 and schedule_id:
        if not can_n32 or not _supports_compact_schedule(gemm_type, rows, n, k, block_size, schedule_id):
            raise ValueError(f"unsupported W8A8 schedule {schedule_id} for FMT={fmt} {gemm_type}")
    elif schedule_id:
        if not can_n32 or not _supports_legacy_w8_schedule(
            arch, fmt, output_dtype == torch.bfloat16, gemm_type, n, block_size, schedule_id,
        ):
            raise ValueError(f"unsupported W8A8 schedule {schedule_id} for {arch} FMT={fmt} {gemm_type}")

    if rows == 0 or (indexed and expert_ids.numel() == 0):
        return outputs

    if eff_format != "mmac_n32":
        if can_n32:
            packed_nd = pack_w8a8_n32(weight_flat, canonical_offset_binary=(eff_format == "humming"))
            prefix = (experts,) if grouped else ()
            weight_flat = packed_nd.view(*prefix, packed_n, k // 4)
            eff_format = "mmac_n32"
        else:
            if weight_flat.dtype == torch.uint8 and b_dtype == torch.int8:
                weight_flat = weight_flat.view(torch.int8)
            return _reference_w8a8_fallback(
                inputs,
                weight_flat,
                input_scale,
                weight_scale,
                outputs,
                gemm_type=gemm_type,
                expert_layout=expert_layout,
                sorted_ids=sorted_ids,
                expert_ids=expert_ids,
                num_tokens_padded=num_tokens_padded,
                top_k=top_k,
                block_size=block_size,
                canonical_offset_binary=(eff_format == "humming"),
            )

    if weight_scale.dtype != torch.float32:
        weight_scale = weight_scale.float().contiguous()
    if inputs.data_ptr() % 16:
        inputs = inputs.clone()
    if weight_flat.data_ptr() % 16:
        weight_flat = weight_flat.clone()

    if indexed:
        blocks = expert_ids.numel()
    elif contiguous:
        denom = 16 * experts
        blocks = max(1, min(1024, (rows + denom - 1) // denom))
    elif masked:
        blocks = 1
    else:
        blocks = min((capacity + 15) // 16, 1024)

    policy = hcu_heuristics_map[arch]
    is_fp8 = fmt != 0
    resolved_schedule = schedule_id
    resolved_ctas = persistent_ctas
    cu_cnt = device_cu_count(inputs.device)
    if resolved_schedule == 0 and hasattr(policy, "select_w8a8_n32_schedule"):
        resolved_schedule, auto_ctas = policy.select_w8a8_n32_schedule(
            gemm_type=gemm_type,
            experts=experts,
            n=n,
            k=k,
            rows=rows,
            valid_shape_m=valid_shape_m,
            block_size=block_size or 1,
            cu_count=cu_cnt,
            is_fp8=is_fp8,
            bf16_output=output_dtype == torch.bfloat16,
            is_compact_fp8=fmt >= 2,
        )
        if fmt >= 2:
            resolved_schedule = 0
        if resolved_ctas <= 0 and auto_ctas > 0:
            resolved_ctas = auto_ctas
        if not grouped and fmt < 2 and rows > 64 and n % 256 and resolved_schedule == 0:
            # Preserve calibrated prefill overrides (e.g., ID 8) and aligned fast paths.
            resolved_schedule = 57 if rows <= 128 else 58
    elif (
        0 < resolved_schedule < 40 and resolved_ctas <= 0
        and hasattr(policy, "resolve_w8a8_persistent_ctas")
    ):
        resolved_ctas = policy.resolve_w8a8_persistent_ctas(
            resolved_schedule,
            gemm_type=gemm_type,
            experts=experts,
            n=n,
            rows=rows,
            valid_shape_m=valid_shape_m,
            cu_count=cu_cnt,
        )

    if not grouped and rows <= 64:
        required = w8a8_workspace_bytes(rows, n, resolved_schedule)
        if workspace is None:
            if required or not capturing:
                workspace = ensure_w8a8_workspace(inputs.device, required or _DEFAULT_WORKSPACE_BYTES)
        elif workspace.device != inputs.device or not (
            workspace.dtype == torch.int32 or (is_fp8 and workspace.dtype == torch.float32)
        ):
            raise ValueError("W8A8 workspace must be INT32 (or FP32 for FP8) on the input device")
        elif not workspace.is_contiguous() or workspace.data_ptr() % 16:
            raise ValueError("W8A8 workspace must be contiguous and 16-byte aligned")
        if required and (workspace is None or workspace.nbytes < required):
            if not capturing or (fmt >= 2 and schedule_id):
                raise ValueError(f"W8A8 schedule {resolved_schedule} requires {required} workspace bytes")
            resolved_schedule = W8A8ScheduleId.W8_DENSE_N32_W4
            workspace = None
        if required and workspace is not None:
            address = workspace.data_ptr()
            if any(t.nbytes > 0 and t.data_ptr() < address + required and address < t.data_ptr() + t.nbytes for t in tensors):
                raise ValueError("W8A8 workspace overlaps an input or output tensor")
    else:
        workspace = None

    packed_mode = _MODES.index(gemm_type) | ((resolved_schedule & 0xFF) << 4)
    if indexed and resolved_ctas > 0:
        packed_mode |= (resolved_ctas & 0xFFFF) << 12
    elif not indexed and resolved_ctas > 0:
        blocks = resolved_ctas

    if is_recording_enabled():
        record_hcu_workload(
            family="w8a8_fp8" if is_fp8 else "w8a8_int8",
            arch=arch,
            num_cu=cu_cnt,
            gemm_type=gemm_type,
            experts=experts,
            n=n,
            k=k,
            rows=rows,
            valid_shape_m=valid_shape_m,
            a_dtype=str(inputs.dtype).replace("torch.", ""),
            b_dtype=str(b_dtype).replace("torch.", ""),
            out_dtype="float16" if output_dtype == torch.float16 else "bfloat16",
            block_size=block_size or 0,
            top_k=top_k,
            expert_layout=expert_layout,
            capturing=capturing,
            selected_schedule=int(resolved_schedule),
            selected_ctas=int(resolved_ctas),
            source="explicit" if schedule_id else (get_last_decision_source() or "builtin"),
        )

    launch(
        "w8a8_n32",
        "humming_gemm_w8a8_n32",
        "p" * 9 + "i" * 12 + "pq",
        inputs.device,
        inputs,
        weight_flat,
        input_scale,
        weight_scale,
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
        sorted_ids.numel() if indexed else 0,
        int(output_dtype == torch.float16),
        int(expert_layout is not None and expert_layout.dtype == torch.int64),
        fmt,
        workspace,
        workspace.nbytes if workspace is not None else 0,
    )
    return outputs


@register_op("humming::hip_w8a8_out", mutates_args=["outputs", "workspace"])
def _hip_w8a8_out(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    outputs: torch.Tensor,
    expert_layout: torch.Tensor | None = None,
    gemm_type: str | None = None,
    sorted_ids: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
    num_tokens_padded: torch.Tensor | None = None,
    top_k: int = 1,
    block_size: int | None = None,
    weight_format: str = "mmac",
    weight_dtype: str = "",
    valid_shape_m: int = 0,
    schedule_id: int = 0,
    persistent_ctas: int = 0,
    workspace: torch.Tensor | None = None,
) -> None:
    if isinstance(inputs, FakeTensor):
        if weight_format == "mmac_n32" and weight.ndim == 2:
            n = weight_scale.numel()
            if (
                n <= 0 or n % 8 or weight.size(0) != ceil_div(n, 32) * 32
                or weight_scale.shape not in ((n,), (n, 1), (1, n)) or outputs.shape != (inputs.size(0), n)
            ):
                raise ValueError("invalid logical N or output shape for packed W8A8")
        return
    hip_w8a8_gemm(
        inputs,
        weight,
        input_scale,
        weight_scale,
        expert_layout=expert_layout,
        gemm_type=gemm_type,
        sorted_ids=sorted_ids,
        expert_ids=expert_ids,
        num_tokens_padded=num_tokens_padded,
        top_k=top_k,
        block_size=block_size,
        outputs=outputs,
        output_dtype=outputs.dtype,
        weight_format=weight_format,
        weight_dtype=weight_dtype or None,
        valid_shape_m=valid_shape_m,
        schedule_id=schedule_id,
        persistent_ctas=persistent_ctas,
        workspace=workspace,
    )
