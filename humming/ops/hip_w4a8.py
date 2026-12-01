"""gfx936 W4A8, using row-major checkpoint weights before hardware-specific repacking."""

import torch
import triton
import triton.language as tl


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


def hip_w4a8_gemm(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    expert_layout: torch.Tensor | None = None,
    outputs: torch.Tensor | None = None,
    output_dtype: torch.dtype = torch.bfloat16,
    weight_format: str = "humming",
) -> torch.Tensor:
    """Dense or masked GEMM. Masked counts are live device data, one per expert.

    Humming uses offset-binary nibbles in int32 words, low nibble first.
    Spark uses two's-complement nibbles in bytes, high nibble first, before
    HIPC repacking. Both take the original (unadjusted) per-channel scales.
    Only valid output rows are written. Supply outputs to preserve padding.
    """
    if not inputs.is_cuda or torch.version.hip is None:
        raise ValueError("hip_w4a8_gemm requires a HIP device")
    arch = torch.cuda.get_device_properties(inputs.device).gcnArchName.split(":")[0]
    if arch != "gfx936":
        raise NotImplementedError(f"HIP W4A8 is only validated on gfx936 (got {arch})")
    masked = expert_layout is not None
    if inputs.dtype != torch.int8 or inputs.ndim not in (2, 3):
        raise ValueError("expected signed int8 inputs [M,K] or [E,capacity,K]")
    if weight.ndim != (3 if masked else 2) or (inputs.ndim == 3 and not masked):
        raise ValueError("expected [N,packed_K] dense or [E,N,packed_K] masked weights")
    experts = weight.shape[0] if masked else 1
    n, packed_k = weight.shape[-2:]
    k = inputs.shape[-1]
    if weight_format == "spark":
        valid_packing = weight.dtype in (torch.uint8, torch.int8) and packed_k * 2 == k
    elif weight_format == "humming":
        valid_packing = weight.dtype == torch.int32 and packed_k * 8 == k
    else:
        raise ValueError(f"unknown INT4 weight format {weight_format!r}")
    if not valid_packing or k == 0 or n == 0 or experts == 0:
        raise ValueError("incompatible packed weight dtype or dimensions")
    # Worst-case signed INT8 x signed INT4 product is 1024.
    if k > (2**31 - 1) // 1024:
        raise ValueError("K exceeds the safe INT32 accumulation range")
    rows = inputs.numel() // k
    if rows % experts or (inputs.ndim == 3 and inputs.shape[0] != experts):
        raise ValueError("masked inputs must have equal physical capacity per expert")
    if expert_layout is not None:
        if expert_layout.shape != (experts,) or expert_layout.dtype not in (torch.int32, torch.int64):
            raise ValueError("expert_layout must be an int32/int64 vector of expert counts")
    if input_scale is None or input_scale.dtype != torch.float32:
        raise ValueError("expected FP32 per-token input scales")
    capacity = rows // experts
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
    shape = (*inputs.shape[:-1], n)
    if outputs is None:
        outputs = torch.empty(shape, device=inputs.device, dtype=output_dtype)
    elif outputs.shape != shape or outputs.dtype != output_dtype:
        raise ValueError("invalid output shape or dtype")
    tensors = [inputs, weight, input_scale, weight_scale, outputs]
    if expert_layout is not None:
        tensors.append(expert_layout)
    if any(t.device != inputs.device or not t.is_contiguous() for t in tensors):
        raise ValueError("all tensors must be contiguous and on the same HIP device")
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
