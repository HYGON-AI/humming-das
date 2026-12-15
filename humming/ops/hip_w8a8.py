# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""HCU W8A8 (INT8 on gfx936/gfx938, native FP8 on gfx938) with wave64 N32 MMAC layout."""

from __future__ import annotations

import torch
from torch._subclasses.fake_tensor import FakeTensor

from humming.jit.hip import device_arch, device_cu_count, launch
from humming.ops.utils import register_op
from humming.tune.hcu import W8A8ScheduleId, hcu_heuristics_map

_FP8_E4M3 = torch.float8_e4m3fn
_FP8_E5M2 = torch.float8_e5m2
_FP8_DTYPES = (_FP8_E4M3, _FP8_E5M2)
_MODES = ("dense", "grouped_masked", "grouped_contiguous", "indexed", "grouped_strided")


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
    if not weight.is_cuda or not weight.is_contiguous() or weight.ndim not in (2, 3):
        return False
    if canonical_offset_binary:
        if weight.dtype != torch.int32:
            return False
        n, words = weight.shape[-2:]
        k = words * 4
    else:
        if weight.dtype not in (torch.int8, torch.uint8, _FP8_E4M3, _FP8_E5M2):
            return False
        n, k = weight.shape[-2:]
    if n <= 0 or k <= 0 or (n % 32 != 0) or (k % 64 != 0):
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
        if weight.dtype not in (torch.int8, torch.uint8, _FP8_E4M3, _FP8_E5M2):
            raise ValueError(f"unsupported raw W8A8 weight dtype {weight.dtype}")
        n, k = weight.shape[-2:]
        if weight.dtype == _FP8_E4M3 or weight.dtype == _FP8_E5M2:
            arch = device_arch(weight.device)
            if arch != "gfx938":
                raise ValueError(f"native W8A8 FP8 packing requires gfx938, got {arch}")
    experts = weight.size(0) if weight.ndim == 3 else 1
    if experts <= 0 or n <= 0 or k <= 0 or (n % 32 != 0) or (k % 64 != 0):
        raise ValueError("native W8A8 N32 packing requires N divisible by 32 and K divisible by 64")
    prefix = (experts,) if weight.ndim == 3 else ()
    if weight.device.type == "cpu":
        # Match pack_w8a8_n32_kernel's lane mapping while staging large MoE
        # weights off GPU.  The input and output have the same byte count.
        words = weight if canonical_offset_binary else weight.view(torch.int32)
        p = len(prefix)
        packed = (
            words.view(*prefix, n // 32, 4, 4, 2, k // 64, 4, 2, 2)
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
            .view(*prefix, k // 64, n // 32, 2, 64, 4)
        )
        if canonical_offset_binary:
            packed.bitwise_xor_(-2139062144)  # 0x80808080
        return packed
    result = torch.empty((*prefix, k // 64, n // 32, 2, 64, 4), dtype=torch.int32, device=weight.device)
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
) -> torch.Tensor:
    """W8A8 GEMM/MoE (INT8 on gfx936/gfx938, FP8 on gfx938).

    grouped_strided directly projects [M,G,K] onto [M,G,N] with packed
    [G,N,K] weights and scales [M,G] and [G,N], without a transpose.
    """
    is_packed_nd = weight_format in ("mmac", "mmac_n32") and weight.ndim in (5, 6) and weight.dtype == torch.int32
    if is_packed_nd:
        k_tiles, n_tiles, *tile = weight.shape[-5:]
        if tuple(tile) != (2, 64, 4) or k_tiles * 64 != inputs.size(-1):
            raise ValueError("invalid HCU N32 packed W8A8 weights")
        prefix = (weight.shape[0],) if weight.ndim == 6 else ()
        n_out = n_tiles * 32
        weight_flat = weight.view(*prefix, n_out, k_tiles * 16)
        eff_format = "mmac_n32"
    else:
        n_out = weight.size(-2)
        weight_flat = weight
        eff_format = "raw" if (weight_format == "mmac" and weight.element_size() == 1) else weight_format

    if torch.compiler.is_compiling() or isinstance(inputs, FakeTensor):
        if outputs is None:
            shape = (
                (inputs.size(0) * top_k, n_out)
                if gemm_type == "indexed"
                else (*inputs.shape[:-1], n_out)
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
    n, packed_k = weight_flat.shape[-2:]
    k = inputs.shape[-1]

    if eff_format == "raw":
        valid_packing = weight_flat.element_size() == 1 and packed_k == k
    elif eff_format in ("humming", "mmac_n32"):
        valid_packing = weight_flat.dtype == torch.int32 and packed_k * 4 == k
    else:
        raise ValueError(f"unknown W8A8 weight format {weight_format!r}")
    if not valid_packing or k <= 0 or n <= 0 or experts <= 0:
        raise ValueError("incompatible W8A8 weight dtype or dimensions")
    if fmt == 0 and k > (2**31 - 1) // 16384:
        raise ValueError("K exceeds the safe INT32 accumulation range for W8A8")

    if strided:
        if inputs.ndim != 3 or inputs.size(1) != experts:
            raise ValueError("grouped_strided expects inputs [M,G,K] and weights [G,N,K]")
        if arch != "gfx936" or fmt != 0 or output_dtype != torch.bfloat16:
            raise ValueError("grouped_strided requires gfx936 INT8 with BF16 output")
        # The A buffer descriptor spans up to 128 interleaved rows in 32 bits.
        if (experts > 65535 or n % 256 or k % 256 or 128 * experts * k >= 2**32
                or experts * n >= 2**31 or n * k >= 2**31):
            raise ValueError("unsupported grouped_strided projection dimensions")
        if schedule_id not in (
            W8A8ScheduleId.AUTO, W8A8ScheduleId.W8_PROJECT,
            W8A8ScheduleId.W8_PROJECT_SPLITK, W8A8ScheduleId.W8_PROJECT_ROWS,
        ):
            raise ValueError("unsupported grouped_strided schedule")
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
    if strided:
        row_shapes.update({(inputs.size(0), experts), (inputs.size(0), experts, 1)})
    channel_shape = weight_flat.shape[:-1]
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

    tensors = [inputs, weight_flat, input_scale, weight_scale, outputs]
    if expert_layout is not None:
        tensors.append(expert_layout)
    tensors.extend(t for t in routing if t is not None)
    if any(t.device != inputs.device or not t.is_contiguous() for t in tensors):
        raise ValueError("all tensors must be contiguous and on the same HIP device")

    if rows == 0 or (indexed and expert_ids.numel() == 0):
        return outputs

    policy = hcu_heuristics_map[arch]
    is_fp8 = fmt != 0
    can_n32 = (n % 32 == 0) and (k % 64 == 0) and experts <= 65535
    if eff_format != "mmac_n32":
        if can_n32 and policy.supports_w8a8_n32(experts, n, k, is_fp8=is_fp8):
            packed_nd = pack_w8a8_n32(weight_flat, canonical_offset_binary=(eff_format == "humming"))
            prefix = (experts,) if grouped else ()
            weight_flat = packed_nd.view(*prefix, n, k // 4)
            eff_format = "mmac_n32"
        else:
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
        )
        if resolved_ctas <= 0 and auto_ctas > 0:
            resolved_ctas = auto_ctas
    elif resolved_schedule != 0 and resolved_ctas <= 0 and hasattr(policy, "resolve_w8a8_persistent_ctas"):
        resolved_ctas = policy.resolve_w8a8_persistent_ctas(
            resolved_schedule,
            gemm_type=gemm_type,
            experts=experts,
            n=n,
            rows=rows,
            valid_shape_m=valid_shape_m,
            cu_count=cu_cnt,
        )

    packed_mode = _MODES.index(gemm_type) | ((resolved_schedule & 0xFF) << 4)
    if indexed and resolved_ctas > 0:
        packed_mode |= (resolved_ctas & 0xFFFF) << 12
    elif not indexed and resolved_ctas > 0:
        blocks = resolved_ctas

    launch(
        "w8a8_n32",
        "humming_gemm_w8a8_n32",
        "p" * 9 + "i" * 12,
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
    )
    return outputs


@register_op("humming::hip_w8a8_out", mutates_args=["outputs"])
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
) -> None:
    if isinstance(inputs, FakeTensor):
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
    )
