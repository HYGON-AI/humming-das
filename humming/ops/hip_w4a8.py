"""HCU W4A8 with a wave64 MMAC layout and canonical packed-weight support."""

import math

import torch
import triton
import triton.language as tl
from torch._subclasses.fake_tensor import FakeTensor

from humming.jit.hip import device_arch, device_cu_count, launch
from humming.ops.utils import register_op
from humming.tune.hcu import hcu_heuristics_map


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


def _pack_layer_w4a8(weight: torch.Tensor) -> torch.Tensor:
    arch = device_arch(weight.device)
    if weight.ndim in (2, 3):
        n, words = weight.shape[-2:]
        experts = weight.size(0) if weight.ndim == 3 else 1
        if hcu_heuristics_map[arch].supports_w4a8_n32(experts, n, words * 8):
            # Shape tags the physical layout, so persisted legacy MMAC weights
            # retain their meaning and all routes can consume this single buffer.
            prefix = (experts,) if weight.ndim == 3 else ()
            result = weight.new_empty((*prefix, words // 32, n // 512, 4, 16, 64, 4))
            launch("w4a8_n32", "humming_pack_n32", "ppiii", weight.device, weight, result, experts, n, words * 8)
            return result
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
) -> torch.Tensor:
    """Quantized GEMM. Masked counts, contiguous offsets and indexed routes are device data.

    Humming uses offset-binary nibbles in int32 words, low nibble first.
    Spark uses two's-complement nibbles in bytes, high nibble first, before
    HIPC repacking. Both take the original (unadjusted) per-channel scales.
    Only valid output rows are written. Supply outputs to preserve padding.
    use_gate_lds selects shared activation loads for supported masked Gate + Up shapes.
    """
    if weight_format == "mmac" and weight.ndim in (6, 7):
        k_panels, n_panels, *tile = weight.shape[-6:]
        if tuple(tile) != (4, 16, 64, 4) or k_panels * 256 != inputs.size(-1):
            raise ValueError("invalid HCU N32/K64 packed weights")
        prefix = (weight.shape[0],) if weight.ndim == 7 else ()
        weight = weight.view(*prefix, n_panels * 512, k_panels * 32)
        weight_format = "mmac_n32"
    if torch.compiler.is_compiling() or isinstance(inputs, FakeTensor):
        if outputs is None:
            shape = (
                (inputs.size(0) * top_k, weight.size(-2))
                if gemm_type == "indexed"
                else (*inputs.shape[:-1], weight.size(-2))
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
    if (indexed or contiguous) and weight_format not in ("mmac", "mmac_n32"):
        raise ValueError("indexed and contiguous routing require native-packed weights")
    if top_k < 1 or (not indexed and top_k != 1):
        raise ValueError("top_k applies only to indexed routing")
    if inputs.dtype != torch.int8 or inputs.ndim not in (2, 3):
        raise ValueError("expected signed int8 inputs [M,K] or [E,capacity,K]")
    if weight.ndim != (3 if grouped else 2) or (inputs.ndim == 3 and not masked):
        raise ValueError("expected [N,packed_K] dense or [E,N,packed_K] masked weights")
    experts = weight.shape[0] if grouped else 1
    n, packed_k = weight.shape[-2:]
    k = inputs.shape[-1]
    if weight_format == "spark":
        valid_packing = weight.dtype in (torch.uint8, torch.int8) and packed_k * 2 == k
    elif weight_format in ("humming", "mmac", "mmac_n32"):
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
    channel_shape = weight.shape[:-1]
    if input_scale.shape not in row_shapes or weight_scale.shape not in (channel_shape, (*channel_shape, 1)):
        raise ValueError("expected one scale per physical input row and per expert output channel")
    if weight_scale.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("unsupported channel scale dtype")
    if output_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("expected BF16 or FP16 output")
    shape = (rows * top_k, n) if indexed else (*inputs.shape[:-1], n)
    if outputs is None:
        outputs = torch.empty(shape, device=inputs.device, dtype=output_dtype)
    elif outputs.shape != shape or outputs.dtype != output_dtype:
        raise ValueError("invalid output shape or dtype")
    tensors = [inputs, weight, input_scale, weight_scale, outputs]
    if expert_layout is not None:
        tensors.append(expert_layout)
    tensors.extend(t for t in routing if t is not None)
    if any(t.device != inputs.device or not t.is_contiguous() for t in tensors):
        raise ValueError("all tensors must be contiguous and on the same HIP device")
    if weight_format in ("mmac", "mmac_n32"):
        if not can_pack_mmac(weight, weight_scale) or weight_scale.dtype != torch.float32:
            raise ValueError("invalid native W4A8 shape or channel scale format")
        if indexed:
            blocks = expert_ids.numel()
        elif masked or contiguous:
            blocks = 1
        else:
            blocks = min(triton.cdiv(capacity, 16), 1024)
        if max(rows, n, k, top_k, rows * top_k, block_size or 1) > 2**31 - 1:
            raise ValueError("W4A8 dimensions exceed HIP int32 arguments")
        if blocks > 65535 or experts > 65535:
            raise ValueError("W4A8 grid exceeds HIP grid dimensions")
        if capacity and blocks:
            if inputs.data_ptr() % 16:
                inputs = inputs.clone()
            if weight.data_ptr() % 16:
                weight = weight.clone()
            if weight_format == "mmac_n32":
                policy = hcu_heuristics_map[arch]
                if not policy.supports_w4a8_n32(experts, n, k):
                    raise ValueError("unsupported shape or architecture for HCU N32/K64")
                if contiguous:
                    blocks = max(1, min(1024, triton.cdiv(rows, 16 * experts)))
                resolved_schedule = schedule_id
                resolved_ctas = persistent_ctas
                if resolved_schedule == 0 and hasattr(policy, "select_w4a8_n32_schedule"):
                    from humming.jit.hip import device_cu_count

                    resolved_schedule, auto_ctas = policy.select_w4a8_n32_schedule(
                        gemm_type=gemm_type,
                        experts=experts,
                        n=n,
                        k=k,
                        rows=rows,
                        valid_shape_m=valid_shape_m,
                        block_size=block_size or 1,
                        cu_count=device_cu_count(inputs.device),
                    )
                    if resolved_ctas <= 0 and auto_ctas > 0:
                        resolved_ctas = auto_ctas
                elif resolved_schedule != 0 and resolved_ctas <= 0 and hasattr(policy, "resolve_w4a8_persistent_ctas"):
                    from humming.jit.hip import device_cu_count

                    resolved_ctas = policy.resolve_w4a8_persistent_ctas(
                        resolved_schedule,
                        gemm_type=gemm_type,
                        experts=experts,
                        n=n,
                        rows=rows,
                        valid_shape_m=valid_shape_m,
                        cu_count=device_cu_count(inputs.device),
                    )
                packed_mode = modes.index(gemm_type) | ((resolved_schedule & 0xFF) << 4)
                if indexed and resolved_ctas > 0:
                    packed_mode |= (resolved_ctas & 0xFFFF) << 12
                elif not indexed and resolved_ctas > 0:
                    blocks = resolved_ctas
                launch(
                    "w4a8_n32", "humming_gemm_n32", "p" * 9 + "i" * 11, inputs.device,
                    inputs, weight, input_scale, weight_scale, outputs, expert_layout, *routing,
                    rows, experts, n, k, packed_mode, blocks, top_k, block_size or 1,
                    sorted_ids.numel() if indexed else 0, int(output_dtype == torch.float16),
                    int(expert_layout is not None and expert_layout.dtype == torch.int64),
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


@register_op("humming::hip_w4a8_out", mutates_args=["outputs"])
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
        outputs=outputs,
        output_dtype=outputs.dtype,
    )
