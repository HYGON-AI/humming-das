"""HCU W4A8 with a wave64 MMAC layout and canonical packed-weight support."""

import math
import threading

import torch
import triton
import triton.language as tl
from torch._subclasses.fake_tensor import FakeTensor

from humming.jit.hip import device_arch, device_cu_count, launch
from humming.ops.utils import register_op
from humming.tune.hcu import hcu_heuristics_map
from humming.tune.hcu_config import get_last_decision_source
from humming.tune.recorder import is_recording_enabled, record_hcu_workload
from humming.utils.math import ceil_div

_DEFAULT_WORKSPACE_BYTES = 16 * 1024 * 1024
_DENSE_SPLITS = {47: 4, 48: 7, 49: 7, 50: 8, 53: 4, 54: 8, 55: 2, 56: 2}
_N32_FORMATS = ("mmac_n32", "mmac_n32_linear")
_workspace_lock = threading.Lock()
_stream_workspaces: dict[tuple[int, int], torch.Tensor] = {}
_device_reserves: dict[int, torch.Tensor] = {}
# An instantiated graph retains the original address even after a larger warmup.
_retired_workspaces: list[torch.Tensor] = []


def ensure_w4a8_workspace(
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


def w4a8_workspace_bytes(rows: int, n: int, schedule_id: int) -> int:
    """Bytes for [N32, splits, 2, 4, rows, 4] INT32 partials."""
    splits = _DENSE_SPLITS.get(schedule_id, 1)
    return ceil_div(n, 32) * 32 * rows * splits * 4 if splits > 1 else 0


def _supports_schedule(
    schedule: int, mode: str, macro_panel: bool, rows: int, experts: int, block_size: int, k: int,
) -> bool:
    if schedule == 0:
        return True
    if mode == "indexed":
        supported_block = block_size in (16, 32, 64, 128)
        return schedule == 30 and supported_block and (macro_panel or rows * k < 2**31)
    if 40 <= schedule <= 58:
        return mode == "dense" and (rows <= 64 or schedule >= 57)
    if not macro_panel:
        return False
    if schedule in (1, 2, 3, 7, 10, 11, 14, 15, 16, 17, 23):
        return True
    if schedule == 4:
        return mode != "dense"
    if schedule == 5:
        return mode == "grouped_masked" and experts <= 256
    if schedule == 6:
        return mode == "dense"
    return mode != "grouped_masked" and schedule in (12, 13, 19, 20, 21, 22)


def _dense_schedule(rows: int, n: int, k: int, cus: int) -> int:
    """Initial candidates for direct AUTO launches, before device calibration."""
    if rows > 64:
        return 57 if rows <= 128 or ceil_div(rows, 128) * ceil_div(n, 128) < cus else 58
    tiles = ceil_div(n, 32)
    chunks = k // 64
    if tiles * 2 < cus and chunks >= 32:
        return 50 if tiles * 4 < cus and chunks >= 64 else 47
    if tiles < cus and chunks >= 16:
        return 55
    if chunks <= 4:
        return 40 if tiles < 2 * cus else 44
    if rows > 32 and chunks >= 64 and 2 * cus <= tiles < 4 * cus:
        return 56
    if tiles >= 4 * cus:
        return 51
    return 41 if chunks < 16 else 42


def _dense_workspace(
    inputs: torch.Tensor,
    tensors: list[torch.Tensor],
    workspace: torch.Tensor | None,
    rows: int,
    n: int,
    schedule: int,
    capturing: bool,
) -> tuple[int, torch.Tensor | None]:
    required = w4a8_workspace_bytes(rows, n, schedule)
    if workspace is None:
        if required or not capturing:
            workspace = ensure_w4a8_workspace(inputs.device, required or _DEFAULT_WORKSPACE_BYTES)
    elif workspace.device != inputs.device or workspace.dtype != torch.int32:
        raise ValueError("W4A8 workspace must be INT32 on the input device")
    elif not workspace.is_contiguous() or workspace.data_ptr() % 16:
        raise ValueError("W4A8 workspace must be contiguous and 16-byte aligned")
    if required:
        if workspace is None or workspace.nbytes < required:
            if capturing:
                return 42, None
            raise ValueError(f"W4A8 schedule {schedule} requires {required} workspace bytes")
        address = workspace.data_ptr()
        if any(t.data_ptr() < address + required and address < t.data_ptr() + t.nbytes for t in tensors):
            raise ValueError("W4A8 workspace overlaps an input or output tensor")
    return schedule, workspace if required else None


@triton.jit
def _w4a8_kernel(
    inputs,
    weight,
    input_scale,
    weight_scale,
    outputs,
    counts,
    CAPACITY: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    MASKED: tl.constexpr,
    SPARK_PACKED: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    expert = tl.program_id(2).to(tl.int64)
    columns = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    live_rows = CAPACITY
    if MASKED:
        live_rows = tl.minimum(tl.load(counts + expert), CAPACITY)

    for tile in range(tl.program_id(1), tl.cdiv(live_rows, BLOCK_M), tl.num_programs(1)):
        rows = tile * BLOCK_M + tl.arange(0, BLOCK_M)
        physical_rows = expert * CAPACITY + rows
        acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.int32)
        for k_tile in range(tl.cdiv(K, BLOCK_K)):
            ks = k_tile * BLOCK_K + tl.arange(0, BLOCK_K)
            a = tl.load(
                inputs + physical_rows[:, None] * K + ks[None, :],
                (rows[:, None] < live_rows) & (ks[None, :] < K),
                other=0,
            )
            packed_rows = expert * N + columns
            if SPARK_PACKED:
                addresses = packed_rows[None, :] * (K // 2) + ks[:, None] // 2
                shifts = (1 - ks % 2) * 4
            else:
                addresses = packed_rows[None, :] * (K // 8) + ks[:, None] // 8
                shifts = (ks % 8) * 4
            packed = tl.load(weight + addresses, (ks[:, None] < K) & (columns[None, :] < N), other=0)
            nibbles = (packed.to(tl.uint32) >> shifts[:, None]) & 15
            if SPARK_PACKED:
                nibbles = nibbles ^ 8
            b = (nibbles.to(tl.int32) - 8).to(tl.int8)
            acc += tl.dot(a, b, out_dtype=tl.int32)
        token_scale = tl.load(input_scale + physical_rows, rows < live_rows, other=0).to(tl.float32)
        channel_scale = tl.load(weight_scale + expert * N + columns, columns < N, other=0).to(tl.float32)
        result = (acc.to(tl.float32) * token_scale[:, None]) * channel_scale[None, :]
        tl.store(
            outputs + physical_rows[:, None] * N + columns[None, :],
            result,
            (rows[:, None] < live_rows) & (columns[None, :] < N),
        )


def can_pack_mmac(weight: torch.Tensor, scale: torch.Tensor) -> bool:
    n, words = weight.shape[-2:]
    return (
        weight.is_cuda
        and weight.dtype == torch.int32
        and weight.is_contiguous()
        and n > 0
        and n % 64 == 0
        and words > 0
        and words % 4 == 0
        and words * 8 < 131072
        and scale.dtype in (torch.float32, torch.bfloat16, torch.float16)
    )


def can_pack_layer_w4a8(weight: torch.Tensor, scale: torch.Tensor) -> bool:
    """Return True if checkpoint words can enter either W4A8 N32 (macro/linear) or legacy MMAC."""
    if can_pack_mmac(weight, scale):
        return True
    if not (
        weight.is_cuda
        and weight.dtype == torch.int32
        and weight.is_contiguous()
        and weight.ndim in (2, 3)
        and scale.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return False
    arch = device_arch(weight.device)
    n, words = weight.shape[-2:]
    experts = weight.size(0) if weight.ndim == 3 else 1
    return hcu_heuristics_map[arch].supports_w4a8_n32(
        experts, n, words * 8, is_dense=(weight.ndim == 2),
    )


def pack_mmac_w4a8(weight: torch.Tensor) -> torch.Tensor:
    """Convert canonical checkpoint words to wave64 operand order once at load time."""
    if weight.ndim not in (2, 3) or not weight.is_contiguous() or weight.dtype != torch.int32:
        raise ValueError("expected contiguous INT32 checkpoint words in [E,] N,K/8 order")
    n, words = weight.shape[-2:]
    experts = weight.size(0) if weight.ndim == 3 else 1
    if n <= 0 or words <= 0 or n % 64 or words % 4 or experts <= 0:
        raise ValueError("native W4A8 packing requires N divisible by 64 and K divisible by 32")
    result = torch.empty_like(weight)
    launch("w4a8", "humming_pack_w4a8", "ppiii", weight.device, weight, result, experts, n, words * 8)
    return result


def _validate_n32_shape(experts: int, n: int, k: int, grouped: bool) -> None:
    if not 1 <= experts <= 65535 or n <= 0 or n % (32 if grouped else 8) or k <= 0 or k % 64:
        raise ValueError("W4A8 requires N % 8 == 0 (N % 32 for MoE), K % 64 == 0 and 1..65535 experts")
    # Each MMAC sees a signed INT4 shifted left by four, so the maximum product is 16384.
    if k >= 131072:
        raise ValueError("W4A8 N32 K exceeds the safe scaled INT32 accumulation range")
    if ceil_div(n, 32) * 32 * k // 2 > 2**31:
        raise ValueError("W4A8 N32 weights exceed the 2 GiB buffer range per expert")


def pack_w4a8_n32(weight: torch.Tensor) -> torch.Tensor:
    """Pack contiguous offset-binary INT32 words [E?, N, K/8] on CPU or HIP.

    Aligned matrices keep the 64 KiB macro-panel. Otherwise the result is
    [E?, K/64, ceil(N/32), 64, 4] with zeroed tail columns. Keep logical
    per-channel scales unpadded and unmodified for both layouts.
    """
    if weight.ndim not in (2, 3) or weight.dtype != torch.int32 or not weight.is_contiguous():
        raise ValueError("expected contiguous INT32 checkpoint words in [E,] N,K/8 order")
    prefix = weight.shape[:-2]
    experts = weight.size(0) if prefix else 1
    n, words = weight.shape[-2:]
    k = words * 8
    _validate_n32_shape(experts, n, k, bool(prefix))
    macro_panel = n % 512 == 0 and k % 256 == 0
    tiles = ceil_div(n, 32)
    if weight.device.type == "cpu":
        signed = weight ^ -2004318072  # 0x88888888
        packed = torch.zeros_like(signed)
        for j in range(4):
            hi = (signed >> (4 * j)) & 15
            lo = (signed >> (16 + 4 * j)) & 15
            packed |= ((hi << 4) | lo) << (8 * j)
        if n % 32:
            packed = torch.nn.functional.pad(packed, (0, 0, 0, tiles * 32 - n))
        p = len(prefix)
        # lane = group * 16 + r, column = tile * 32 + r % 4 * 8 + r // 4 * 2 + parity
        packed = (
            packed.view(*prefix, tiles, 4, 4, 2, k // 64, 4, 2)
            .permute(*range(p), p + 4, p, p + 5, p + 2, p + 1, p + 3, p + 6)
            .contiguous()
            .view(*prefix, k // 64, tiles, 64, 4)
        )
        if macro_panel:
            packed = packed.view(*prefix, k // 256, 4, n // 512, 16, 64, 4)
            packed = packed.transpose(p + 1, p + 2).contiguous()
        return packed
    if not weight.is_cuda or torch.version.hip is None:
        raise ValueError("pack_w4a8_n32 requires CPU or HIP weights")
    with torch.cuda.device(weight.device):
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("pack W4A8 weights before graph capture")
    if not prefix:
        ensure_w4a8_workspace(weight.device)
    if macro_panel:
        result = weight.new_empty((*prefix, k // 256, n // 512, 4, 16, 64, 4))
        symbol = "humming_pack_n32"
    else:
        result = weight.new_empty((*prefix, k // 64, tiles, 64, 4))
        symbol = "humming_pack_w4a8_linear_n32"
    launch("w4a8_n32", symbol, "ppiii", weight.device, weight, result, experts, n, k)
    return result


def _pack_layer_w4a8(weight: torch.Tensor) -> torch.Tensor:
    arch = device_arch(weight.device)
    if weight.ndim in (2, 3):
        n, words = weight.shape[-2:]
        experts = weight.size(0) if weight.ndim == 3 else 1
        if hcu_heuristics_map[arch].supports_w4a8_n32(
            experts, n, words * 8, is_dense=(weight.ndim == 2),
        ):
            return pack_w4a8_n32(weight)
    return pack_mmac_w4a8(weight)


def hip_w4a8_gemm(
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
    weight_format: str = "humming",
    use_gate_lds: bool = False,
    valid_shape_m: int = 0,
    schedule_id: int = 0,
    persistent_ctas: int = 0,
    workspace: torch.Tensor | None = None,
) -> torch.Tensor:
    """Quantized GEMM. Masked counts, contiguous offsets and indexed routes are device data.

    Humming uses offset-binary nibbles in int32 words, low nibble first.
    Spark uses two's-complement nibbles in bytes, high nibble first, before
    HIPC repacking. Both take the original (unadjusted) per-channel scales.
    Only valid output rows are written. Supply outputs to preserve padding.
    use_gate_lds selects shared activation loads for supported masked Gate + Up shapes.
    For dense N32 graph capture use prepacked weights, FP32 scales and fixed outputs.
    Warm up the stream or supply a private INT32 workspace for concurrent replays.
    Capture without sufficient scratch uses the non-split schedule 42.
    """
    if weight.ndim < 2:
        raise ValueError("expected a packed weight matrix or expert batch")
    if weight.ndim in (4, 5, 6, 7) and weight_format in ("humming", "mmac", "mmac_n32"):
        if not weight.is_contiguous():
            raise ValueError("expected contiguous packed W4A8 N32 weights")
        prefix = (weight.size(0),) if weight.ndim in (5, 7) else ()
        if weight.ndim in (6, 7):
            k_panels, n_panels, *tile = weight.shape[-6:]
            if tuple(tile) != (4, 16, 64, 4) or k_panels * 256 != inputs.size(-1):
                raise ValueError("invalid W4A8 macro-panel shape")
            weight = weight.view(*prefix, n_panels * 512, k_panels * 32)
            weight_format = "mmac_n32"
        else:
            chunks, tiles, lanes, words = weight.shape[-4:]
            if (lanes, words) != (64, 4) or chunks * 64 != inputs.size(-1):
                raise ValueError("invalid W4A8 linear N32 shape")
            weight = weight.view(*prefix, tiles * 32, chunks * 8)
            weight_format = "mmac_n32_linear"
    is_n32 = weight_format in _N32_FORMATS
    macro_panel = weight_format == "mmac_n32"
    logical_n = weight.size(-2)
    if weight_format == "mmac_n32_linear" and weight.ndim == 2:
        logical_n = weight_scale.numel()
        if logical_n <= 0 or logical_n % 8 or weight.size(0) != ceil_div(logical_n, 32) * 32:
            raise ValueError("invalid logical N for W4A8 linear N32 weights")
    if schedule_id and not is_n32:
        raise ValueError("explicit W4A8 schedule requires N32 packed weights")
    if not isinstance(schedule_id, int) or not 0 <= schedule_id <= 255:
        raise ValueError(f"unsupported W4A8 schedule {schedule_id}")
    if not 0 <= persistent_ctas <= 65535:
        raise ValueError("persistent_ctas must fit an unsigned 16-bit integer")
    if torch.compiler.is_compiling() or isinstance(inputs, FakeTensor):
        if outputs is None:
            shape = (
                (inputs.size(0) * top_k, logical_n)
                if gemm_type == "indexed"
                else (*inputs.shape[:-1], logical_n)
            )
            outputs = inputs.new_empty(shape, dtype=output_dtype)
        torch.ops.humming.hip_w4a8_out(
            inputs,
            weight,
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
            weight_format,
            use_gate_lds,
            valid_shape_m,
            schedule_id,
            persistent_ctas,
            workspace,
        )
        return outputs
    if not inputs.is_cuda or torch.version.hip is None:
        raise ValueError("hip_w4a8_gemm requires a HIP device")
    arch = device_arch(inputs.device)
    modes = ("dense", "grouped_masked", "grouped_contiguous", "indexed")
    if gemm_type is None:
        gemm_type = "grouped_masked" if expert_layout is not None else "dense"
    if gemm_type not in modes:
        raise ValueError(f"unknown routing mode {gemm_type!r}")
    masked = gemm_type == "grouped_masked"
    contiguous = gemm_type == "grouped_contiguous"
    indexed = gemm_type == "indexed"
    grouped = gemm_type != "dense"
    if (indexed or contiguous) and weight_format != "mmac" and not is_n32:
        raise ValueError("indexed and contiguous routing require native-packed weights")
    if top_k < 1 or (not indexed and top_k != 1):
        raise ValueError("top_k applies only to indexed routing")
    if inputs.dtype != torch.int8 or inputs.ndim not in (2, 3):
        raise ValueError("expected signed int8 inputs [M,K] or [E,capacity,K]")
    if weight.ndim != (3 if grouped else 2) or (inputs.ndim == 3 and not masked):
        raise ValueError("expected [N,packed_K] dense or [E,N,packed_K] masked weights")
    experts = weight.shape[0] if grouped else 1
    n, packed_k = logical_n, weight.size(-1)
    k = inputs.shape[-1]
    if weight_format == "spark":
        valid_packing = weight.dtype in (torch.uint8, torch.int8) and packed_k * 2 == k
    elif weight_format in ("humming", "mmac") or is_n32:
        valid_packing = weight.dtype == torch.int32 and packed_k * 8 == k
    else:
        raise ValueError(f"unknown INT4 weight format {weight_format!r}")
    if not valid_packing or k == 0 or n == 0 or experts == 0:
        raise ValueError("incompatible packed weight dtype or dimensions")
    # Worst-case signed INT8 x signed INT4 product is 1024.
    if k > (2**31 - 1) // 1024:
        raise ValueError("K exceeds the safe INT32 accumulation range")
    rows = inputs.numel() // k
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
    capturing = False
    if is_n32:
        _validate_n32_shape(experts, n, k, grouped)
        if macro_panel and (n % 512 or k % 256):
            raise ValueError("invalid W4A8 macro-panel alignment")
        if not _supports_schedule(schedule_id, gemm_type, macro_panel, rows, experts, block_size or 1, k):
            raise ValueError(f"unsupported W4A8 schedule {schedule_id} for {gemm_type} and this shape/layout")
        if not grouped:
            with torch.cuda.device(inputs.device):
                capturing = torch.cuda.is_current_stream_capturing()
            if capturing:
                if outputs is None or weight_scale.dtype != torch.float32:
                    raise ValueError("capture requires FP32 scales and preallocated outputs")
                if inputs.data_ptr() % 16 or weight.data_ptr() % 16:
                    raise ValueError("capture requires 16-byte aligned activations and packed weights")
    shape = (rows * top_k, n) if indexed else (*inputs.shape[:-1], n)
    if outputs is None:
        outputs = torch.empty(shape, device=inputs.device, dtype=output_dtype)
    elif outputs.shape != shape or outputs.dtype != output_dtype:
        raise ValueError("invalid output shape or dtype")
    readonly_tensors = [inputs, weight, input_scale, weight_scale]
    if expert_layout is not None:
        readonly_tensors.append(expert_layout)
    readonly_tensors.extend(t for t in routing if t is not None)
    tensors = [*readonly_tensors, outputs]
    if any(t.device != inputs.device or not t.is_contiguous() for t in tensors):
        raise ValueError("all tensors must be contiguous and on the same HIP device")
    if outputs.nbytes > 0:
        out_lo = outputs.data_ptr()
        out_hi = out_lo + outputs.nbytes
        for t in readonly_tensors:
            if t.nbytes > 0 and t.data_ptr() < out_hi and out_lo < t.data_ptr() + t.nbytes:
                raise ValueError("W4A8 outputs must not overlap inputs, weights, scales, or routing metadata")
    if weight_format == "mmac" or is_n32:
        if (not is_n32 and not can_pack_mmac(weight, weight_scale)) or weight_scale.dtype != torch.float32:
            raise ValueError("invalid native W4A8 shape or channel scale format")
        if indexed:
            blocks = expert_ids.numel() if sorted_ids.numel() else 0
        elif masked or contiguous:
            blocks = 1
        else:
            blocks = min(triton.cdiv(capacity, 16), 1024)
        sorted_capacity = sorted_ids.numel() if indexed else 0
        if max(rows, n, k, top_k, rows * top_k, block_size or 1, sorted_capacity) > 2**31 - 1:
            raise ValueError("W4A8 dimensions exceed HIP int32 arguments")
        if blocks > 65535 or experts > 65535:
            raise ValueError("W4A8 grid exceeds HIP grid dimensions")
        if capacity and blocks:
            if inputs.data_ptr() % 16:
                inputs = inputs.clone()
            if weight.data_ptr() % 16:
                weight = weight.clone()
            if is_n32:
                policy = hcu_heuristics_map[arch]
                cus = device_cu_count(inputs.device)
                resolved_schedule = schedule_id
                resolved_ctas = persistent_ctas
                out_dt_str = "float16" if output_dtype == torch.float16 else "bfloat16"
                if not schedule_id:
                    resolved_schedule, auto_ctas = policy.select_w4a8_n32_schedule(
                        gemm_type=gemm_type,
                        experts=experts,
                        n=n,
                        k=k,
                        rows=rows,
                        valid_shape_m=valid_shape_m,
                        block_size=block_size or 1,
                        cu_count=cus,
                        out_dtype=out_dt_str,
                    )
                    if not _supports_schedule(
                        resolved_schedule, gemm_type, macro_panel, rows, experts, block_size or 1, k,
                    ):
                        resolved_schedule = _dense_schedule(rows, n, k, cus) if not grouped else 0
                        auto_ctas = (3 * cus) if (grouped and not macro_panel) else 0
                    resolved_ctas = resolved_ctas or auto_ctas
                elif macro_panel and schedule_id < 40 and not resolved_ctas:
                    resolved_ctas = policy.resolve_w4a8_persistent_ctas(
                        resolved_schedule,
                        gemm_type=gemm_type,
                        experts=experts,
                        n=n,
                        rows=rows,
                        valid_shape_m=valid_shape_m,
                        cu_count=cus,
                    )
                elif grouped and not macro_panel and not resolved_ctas:
                    resolved_ctas = 3 * cus
                if not grouped and rows <= 64:
                    resolved_schedule, workspace = _dense_workspace(
                        inputs, tensors, workspace, rows, n, resolved_schedule, capturing,
                    )
                else:
                    workspace = None
                if contiguous:
                    blocks = max(1, min(1024, triton.cdiv(rows, 16 * experts)))
                packed_mode = modes.index(gemm_type) | (int(resolved_schedule) << 4)
                if indexed and resolved_ctas > 0:
                    packed_mode |= (resolved_ctas & 0xFFFF) << 12
                elif not indexed and resolved_ctas > 0:
                    blocks = resolved_ctas
                if is_recording_enabled():
                    record_hcu_workload(
                        family="w4a8_int8",
                        arch=arch,
                        num_cu=cus,
                        gemm_type=gemm_type,
                        experts=experts,
                        n=n,
                        k=k,
                        rows=rows,
                        valid_shape_m=valid_shape_m,
                        a_dtype="int8",
                        b_dtype="uint4",
                        out_dtype=out_dt_str,
                        block_size=block_size or 0,
                        top_k=top_k,
                        expert_layout=expert_layout,
                        capturing=capturing if not grouped else None,
                        selected_schedule=int(resolved_schedule),
                        selected_ctas=int(resolved_ctas),
                        source="explicit" if schedule_id else (get_last_decision_source() or "builtin"),
                    )
                launch(
                    "w4a8_n32", "humming_gemm_w4a8_n32", "p" * 9 + "i" * 12 + "pq", inputs.device,
                    inputs, weight, input_scale, weight_scale, outputs, expert_layout, *routing,
                    rows, experts, n, k, packed_mode, blocks, top_k, block_size or 1,
                    sorted_capacity, int(output_dtype == torch.float16),
                    int(expert_layout is not None and expert_layout.dtype == torch.int64),
                    int(macro_panel), workspace, workspace.nbytes if workspace is not None else 0,
                )
                return outputs
            if masked and hcu_heuristics_map[arch].supports_masked_w4a8_split_k(experts, n, k):
                gate_lds = use_gate_lds and arch in ("gfx936", "gfx938") and k == 4096 and inputs.data_ptr() % 16 == 0
                launch(
                    "w4a8",
                    "humming_masked_w4a8_gate_lds" if gate_lds else "humming_masked_w4a8_split_k",
                    "p" * 6 + "i" * 6,
                    inputs.device,
                    inputs,
                    weight,
                    input_scale,
                    weight_scale,
                    outputs,
                    expert_layout,
                    capacity,
                    experts,
                    n,
                    k,
                    int(output_dtype == torch.float16),
                    int(expert_layout.dtype == torch.int64),
                )
                return outputs
            launch(
                "w4a8",
                "humming_w4a8",
                "p" * 9 + "i" * 11,
                inputs.device,
                inputs,
                weight,
                input_scale,
                weight_scale,
                outputs,
                expert_layout,
                *routing,
                rows,
                experts,
                n,
                k,
                modes.index(gemm_type),
                blocks,
                block_size or 1,
                top_k,
                sorted_ids.numel() if indexed else 0,
                int(output_dtype == torch.float16),
                int(expert_layout is not None and expert_layout.dtype == torch.int64),
            )
        return outputs
    if capacity:
        grid = (triton.cdiv(n, 32), min(triton.cdiv(capacity, 16), 8), experts)
        with torch.cuda.device(inputs.device):
            _w4a8_kernel[grid](
                inputs,
                weight,
                input_scale,
                weight_scale,
                outputs,
                expert_layout,
                capacity,
                n,
                k,
                masked,
                weight_format == "spark",
                16,
                32,
                64,
            )
    return outputs


def hip_w4a8_prefill_gate_up_swiglu(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    expert_offsets: torch.Tensor,
    silu_table: torch.Tensor,
    activated: torch.Tensor,
    partial_amax: torch.Tensor,
    outputs: torch.Tensor,
    output_scale: torch.Tensor,
    *,
    activation_limit: float,
) -> None:
    """Run V4.1 grouped gate/up and SwiGLU using N32 weights and the native BF16 SiLU table.

    Scratch is BF16 [capacity, 2304] and FP32 [capacity, 9]. The INT8 output
    and its scales may reuse the input storage. The second launch writes
    them after the GEMM and activation writes on the same stream.
    """
    device = inputs.device
    if device_arch(device) != "gfx936" or device_cu_count(device) != 80:
        raise ValueError("Prefill W4A8 gate/up SwiGLU requires gfx936 with 80 CUs")
    if inputs.ndim != 2 or inputs.shape[1] != 5120 or weight.ndim != 3:
        raise ValueError("expected INT8 inputs [capacity, 5120] and grouped N32 weights")
    capacity, experts = inputs.shape[0], weight.shape[0]
    if not 1 <= experts <= 64 or not math.isfinite(activation_limit) or activation_limit <= 0:
        raise ValueError("expected 1 to 64 experts and a finite positive activation limit")
    expected = (
        (inputs, torch.int8, ((capacity, 5120),)),
        (weight, torch.int32, ((experts, 4608, 640),)),
        (input_scale, torch.float32, ((capacity,), (capacity, 1))),
        (weight_scale, torch.float32, ((experts, 4608), (experts, 4608, 1))),
        (expert_offsets, torch.int32, ((experts + 1,),)),
        (silu_table, torch.int16, ((65536,),)),
        (activated, torch.bfloat16, ((capacity, 2304),)),
        (partial_amax, torch.float32, ((capacity, 9),)),
        (outputs, torch.int8, ((capacity, 2304),)),
        (output_scale, torch.float32, ((capacity,), (capacity, 1))),
    )
    if any(t.dtype != dtype or t.shape not in shapes or t.device != device or not t.is_contiguous()
           for t, dtype, shapes in expected):
        raise ValueError("invalid tensor shape, dtype, layout or device for Prefill W4A8 gate/up SwiGLU")
    if any(t.data_ptr() % 16 for t in (inputs, weight, activated)) or outputs.data_ptr() % 4:
        raise ValueError("misaligned Prefill W4A8 gate/up SwiGLU tensors")
    if capacity:
        launch(
            "w4a8_n32", "humming_prefill_gate_up_swiglu", "ppppppppppiif", device,
            inputs, weight, input_scale, weight_scale, activated, expert_offsets, silu_table,
            partial_amax, outputs, output_scale, capacity, experts, activation_limit,
        )


@register_op("humming::hip_w4a8_out", mutates_args=["outputs", "workspace"])
def _w4a8_out(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    outputs: torch.Tensor,
    expert_layout: torch.Tensor | None,
    gemm_type: str | None,
    sorted_ids: torch.Tensor | None,
    expert_ids: torch.Tensor | None,
    num_tokens_padded: torch.Tensor | None,
    top_k: int,
    block_size: int | None,
    weight_format: str,
    use_gate_lds: bool = False,
    valid_shape_m: int = 0,
    schedule_id: int = 0,
    persistent_ctas: int = 0,
    workspace: torch.Tensor | None = None,
) -> None:
    if isinstance(inputs, FakeTensor):
        return
    hip_w4a8_gemm(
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
        weight_format=weight_format,
        use_gate_lds=use_gate_lds,
        valid_shape_m=valid_shape_m,
        schedule_id=schedule_id,
        persistent_ctas=persistent_ctas,
        workspace=workspace,
        outputs=outputs,
        output_dtype=outputs.dtype,
    )
