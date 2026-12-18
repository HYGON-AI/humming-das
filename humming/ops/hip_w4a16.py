# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""HCU W4A16 (BF16/FP16 activations x 4-bit group/channel weights) with wave64 N32 MMAC layout."""

from __future__ import annotations

import torch
from torch._subclasses.fake_tensor import FakeTensor

from humming.jit.hip import device_arch, device_cu_count, launch
from humming.ops.utils import register_op
from humming.tune.hcu import hcu_heuristics_map
from humming.tune.hcu_config import get_last_decision_source
from humming.tune.recorder import is_recording_enabled, record_hcu_workload

_MODES = ("dense", "grouped_masked", "grouped_contiguous", "indexed")
_ACT_DTYPES = (torch.bfloat16, torch.float16)


def _signed_i8_to_u8_nibbles(signed_weight: torch.Tensor) -> torch.Tensor:
    if signed_weight.size(-1) % 2 != 0:
        raise ValueError("signed INT4 weight K dimension must be even")
    pairs = ((signed_weight.to(torch.int16) + 8) & 0xF).unflatten(-1, (-1, 2))
    return (pairs[..., 0] | (pairs[..., 1] << 4)).to(torch.uint8).contiguous()


def pack_w4a16_n32(weight: torch.Tensor) -> torch.Tensor:
    """Pack [E,] N,K/8 int32 (or N,K/2 uint8, or signed [-8..7] N,K int8) to W4A16 N32 layout."""
    if weight.ndim not in (2, 3) or not weight.is_contiguous() or not weight.is_cuda:
        raise ValueError("expected contiguous CUDA 2D or 3D W4A16 weight tensor")
    if weight.dtype == torch.int32:
        n, words = weight.shape[-2:]
        k = words * 8
        raw_u8 = weight
    elif weight.dtype == torch.uint8:
        n, half_k = weight.shape[-2:]
        k = half_k * 2
        raw_u8 = weight
    elif weight.dtype == torch.int8:
        n, k = weight.shape[-2:]
        raw_u8 = _signed_i8_to_u8_nibbles(weight)
    else:
        raise ValueError(f"unsupported W4A16 weight dtype {weight.dtype}")

    experts = weight.size(0) if weight.ndim == 3 else 1
    if experts <= 0 or n <= 0 or k <= 0 or (n % 32 != 0) or (k % 64 != 0):
        raise ValueError("native W4A16 N32 packing requires N divisible by 32 and K divisible by 64")

    prefix = (experts,) if weight.ndim == 3 else ()
    result = torch.empty((*prefix, k // 64, n // 32, 64, 4), dtype=torch.int32, device=weight.device)
    launch("w4a16_n32", "humming_pack_w4a16_n32", "ppiii", weight.device, raw_u8, result, experts, n, k)
    return result


def pack_w4a16_scale(
    weight_scale: torch.Tensor,
    *,
    n: int,
    k: int,
    group_size: int = 0,
    act_dtype: torch.dtype | None = None,
    experts: int | None = None,
) -> torch.Tensor:
    """Transpose [E,] N, G scales to N32-coalesced [E,] G, N, 1 layout."""
    eff_gs = group_size if (group_size and group_size < k) else k
    if k % eff_gs != 0:
        raise ValueError(f"K={k} is not divisible by group_size={eff_gs}")
    groups = k // eff_gs
    if weight_scale.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError(f"unsupported W4A16 scale dtype {weight_scale.dtype}")
    target_dt = weight_scale.dtype
    if act_dtype is not None and target_dt != torch.float32 and target_dt != act_dtype:
        target_dt = torch.float32

    is_dense = (experts == 0) if experts is not None else (weight_scale.ndim <= 2)
    if is_dense:
        if weight_scale.numel() != n * groups:
            raise ValueError(f"unexpected dense W4A16 weight_scale shape {tuple(weight_scale.shape)}")
        s_ng = weight_scale.to(target_dt).reshape(n, groups)
        return s_ng.transpose(0, 1).contiguous().view(groups, n, 1)

    num_experts = experts if (experts is not None and experts > 0) else (weight_scale.numel() // (n * groups))
    if num_experts <= 0 or num_experts * n * groups != weight_scale.numel():
        raise ValueError(f"unexpected W4A16 weight_scale shape {tuple(weight_scale.shape)}")
    s_eng = weight_scale.to(target_dt).reshape(num_experts, n, groups)
    return s_eng.transpose(1, 2).contiguous().view(num_experts, groups, n, 1)


def _pack_layer_w4a16(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    experts: int,
    n: int,
    k: int,
    group_size: int,
    act_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    qw = pack_w4a16_n32(weight)
    qs = pack_w4a16_scale(
        weight_scale,
        n=n,
        k=k,
        group_size=group_size,
        act_dtype=act_dtype,
        experts=experts,
    )
    return qw, qs


def _reference_w4a16_fallback(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    outputs: torch.Tensor,
    *,
    gemm_type: str,
    group_size: int,
    expert_layout: torch.Tensor | None,
    sorted_ids: torch.Tensor | None,
    expert_ids: torch.Tensor | None,
    num_tokens_padded: torch.Tensor | None,
    top_k: int,
    block_size: int | None,
) -> torch.Tensor:
    k = inputs.size(-1)
    grouped = gemm_type != "dense"
    prefix = (weight.size(0),) if grouped else ()
    n = weight.size(-2)

    if weight.dtype == torch.int8:
        w_q = weight.float()
    else:
        w_u8 = weight.view(torch.uint8).reshape(*prefix, n, k // 2)
        lo = (w_u8 & 0xF).to(torch.float32) - 8.0
        hi = ((w_u8 >> 4) & 0xF).to(torch.float32) - 8.0
        w_q = torch.stack((lo, hi), dim=-1).reshape(*prefix, n, k)

    eff_gs = group_size if (0 < group_size < k) else k
    groups = k // eff_gs
    if weight_scale.ndim == (4 if grouped else 3) and weight_scale.size(-1) == 1 and weight_scale.size(-2) == n:
        sw = weight_scale.squeeze(-1).transpose(-2, -1).float()
    else:
        sw = weight_scale.reshape(*prefix, n, groups).float()
    w_deq = (w_q.unflatten(-1, (groups, eff_gs)) * sw.unsqueeze(-1)).reshape(*prefix, n, k)
    x_2d = inputs.reshape(-1, k).float()

    if gemm_type == "dense":
        outputs.copy_((x_2d @ w_deq.t()).to(outputs.dtype).view_as(outputs))
        return outputs

    experts = w_deq.size(0)
    if gemm_type == "grouped_masked":
        cap = x_2d.size(0) // experts
        x_3d = x_2d.view(experts, cap, k)
        out_3d = outputs.view(experts, cap, n)
        counts = expert_layout.tolist()
        for e in range(experts):
            live = max(0, min(cap, int(counts[e])))
            if live > 0:
                out_3d[e, :live].copy_((x_3d[e, :live] @ w_deq[e].t()).to(outputs.dtype))
        return outputs

    if gemm_type == "grouped_contiguous":
        offs = expert_layout.tolist()
        total = x_2d.size(0)
        for e in range(experts):
            s = max(0, min(total, int(offs[e])))
            ed = max(s, min(total, int(offs[e + 1])))
            if ed > s:
                outputs[s:ed].copy_((x_2d[s:ed] @ w_deq[e].t()).to(outputs.dtype))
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
                outputs[dst : dst + 1].copy_((x_2d[src : src + 1] @ w_deq[e].t()).to(outputs.dtype))
    return outputs


def hip_w4a16_gemm(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    group_size: int = 0,
    expert_layout: torch.Tensor | None = None,
    gemm_type: str | None = None,
    sorted_ids: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
    num_tokens_padded: torch.Tensor | None = None,
    top_k: int = 1,
    block_size: int | None = None,
    outputs: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
    weight_format: str = "mmac",
    valid_shape_m: int = 0,
    schedule_id: int = 0,
    persistent_ctas: int = 0,
) -> torch.Tensor:
    """W4A16 GEMM/MoE (BF16/FP16 activations x 4-bit weights) across dense, masked, contiguous, indexed."""
    if output_dtype is None:
        output_dtype = inputs.dtype

    is_packed_nd = weight_format in ("mmac", "mmac_n32") and weight.ndim in (4, 5) and weight.dtype == torch.int32
    if is_packed_nd:
        k_tiles, n_tiles, *tile = weight.shape[-4:]
        if tuple(tile) != (64, 4) or k_tiles * 64 != inputs.size(-1):
            raise ValueError("invalid HCU N32 packed W4A16 weights")
        prefix = (weight.shape[0],) if weight.ndim == 5 else ()
        n_out = n_tiles * 32
        weight_flat = weight.view(*prefix, n_out, k_tiles * 8)
        eff_format = "mmac_n32"
    else:
        n_out = weight.size(-2)
        weight_flat = weight
        eff_format = "raw" if weight_format == "mmac" else weight_format

    if torch.compiler.is_compiling() or isinstance(inputs, FakeTensor):
        if outputs is None:
            shape = (
                (inputs.size(0) * top_k, n_out)
                if gemm_type == "indexed"
                else (*inputs.shape[:-1], n_out)
            )
            outputs = inputs.new_empty(shape, dtype=output_dtype)
        torch.ops.humming.hip_w4a16_out(
            inputs,
            weight_flat,
            weight_scale,
            outputs,
            group_size,
            expert_layout,
            gemm_type,
            sorted_ids,
            expert_ids,
            num_tokens_padded,
            top_k,
            block_size,
            eff_format,
            valid_shape_m,
            schedule_id,
            persistent_ctas,
        )
        return outputs

    if not inputs.is_cuda or torch.version.hip is None:
        raise ValueError("hip_w4a16_gemm requires a HIP device")
    arch = device_arch(inputs.device)
    if gemm_type is None:
        gemm_type = "grouped_masked" if expert_layout is not None else "dense"
    if gemm_type not in _MODES:
        raise ValueError(f"unknown routing mode {gemm_type!r}")

    masked = gemm_type == "grouped_masked"
    contiguous = gemm_type == "grouped_contiguous"
    indexed = gemm_type == "indexed"
    grouped = gemm_type != "dense"

    if top_k < 1 or (not indexed and top_k != 1):
        raise ValueError("top_k applies only to indexed routing")
    if inputs.dtype not in _ACT_DTYPES or inputs.ndim not in (2, 3):
        raise ValueError("expected BF16 or FP16 inputs [M,K] or [E,capacity,K]")
    if output_dtype != inputs.dtype:
        raise ValueError("W4A16 output_dtype must match BF16/FP16 input dtype")
    if weight_flat.ndim != (3 if grouped else 2) or (inputs.ndim == 3 and not masked):
        raise ValueError("expected [N,K/...] dense or [E,N,K/...] grouped weights")

    experts = weight_flat.shape[0] if grouped else 1
    n, packed_k = weight_flat.shape[-2:]
    k = inputs.shape[-1]

    if eff_format in ("mmac_n32", "humming", "raw"):
        if weight_flat.dtype == torch.int32:
            valid_packing = packed_k * 8 == k
        elif weight_flat.dtype == torch.uint8:
            valid_packing = packed_k * 2 == k
        elif weight_flat.dtype == torch.int8:
            valid_packing = packed_k == k
        else:
            valid_packing = False
    else:
        raise ValueError(f"unknown W4A16 weight format {weight_format!r}")
    if not valid_packing or k <= 0 or n <= 0 or experts <= 0:
        raise ValueError("incompatible W4A16 weight dtype or dimensions")

    eff_gs = group_size if (group_size and group_size > 0 and group_size < k) else k
    if k % eff_gs != 0:
        raise ValueError(f"K={k} must be divisible by group_size={eff_gs}")
    groups = k // eff_gs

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

    if weight_scale is None or weight_scale.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError("unsupported W4A16 weight_scale dtype")
    if weight_scale.numel() != experts * n * groups:
        raise ValueError(f"expected {experts * n * groups} scale elements, got {weight_scale.numel()}")

    shape = (rows * top_k, n) if indexed else (*inputs.shape[:-1], n)
    if outputs is None:
        outputs = torch.empty(shape, device=inputs.device, dtype=output_dtype)
    elif outputs.shape != shape or outputs.dtype != output_dtype:
        raise ValueError("invalid output shape or dtype")

    tensors = [inputs, weight_flat, weight_scale, outputs]
    if expert_layout is not None:
        tensors.append(expert_layout)
    tensors.extend(t for t in routing if t is not None)
    if any(t.device != inputs.device or not t.is_contiguous() for t in tensors):
        raise ValueError("all tensors must be contiguous and on the same HIP device")

    if rows == 0 or (indexed and expert_ids.numel() == 0):
        return outputs

    policy = hcu_heuristics_map[arch]
    group_ok = (eff_gs == k) or (eff_gs == 32) or (eff_gs % 64 == 0)
    can_n32 = (n % 32 == 0) and (k % 64 == 0) and group_ok and experts <= 65535

    if eff_format != "mmac_n32":
        if can_n32:
            packed_nd = pack_w4a16_n32(weight_flat)
            prefix = (experts,) if grouped else ()
            weight_flat = packed_nd.view(*prefix, n, k // 8)
            eff_format = "mmac_n32"
        else:
            return _reference_w4a16_fallback(
                inputs,
                weight_flat,
                weight_scale,
                outputs,
                gemm_type=gemm_type,
                group_size=eff_gs,
                expert_layout=expert_layout,
                sorted_ids=sorted_ids,
                expert_ids=expert_ids,
                num_tokens_padded=num_tokens_padded,
                top_k=top_k,
                block_size=block_size,
            )
    elif not group_ok:
        raise ValueError(f"native W4A16 N32 requires channel scale, group_size=32, or multiple of 64; got {eff_gs}")

    is_pretransposed_scale = (
        (weight_scale.ndim == (4 if grouped else 3) and weight_scale.size(-1) == 1 and weight_scale.size(-2) == n)
        or (groups == 1)
    )
    if not is_pretransposed_scale:
        weight_scale = pack_w4a16_scale(
            weight_scale,
            n=n,
            k=k,
            group_size=eff_gs,
            act_dtype=inputs.dtype,
            experts=experts if grouped else 0,
        )
    elif weight_scale.dtype != torch.float32 and weight_scale.dtype != inputs.dtype:
        weight_scale = weight_scale.float().contiguous()

    scale_code = 0 if weight_scale.dtype == torch.float32 else 1

    if inputs.data_ptr() % 16:
        inputs = inputs.clone()
    if weight_flat.data_ptr() % 16:
        weight_flat = weight_flat.clone()
    if weight_scale.data_ptr() % 16:
        weight_scale = weight_scale.clone()

    capacity = rows // experts if masked else rows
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
    out_dt_str = "float16" if output_dtype == torch.float16 else "bfloat16"
    if resolved_schedule == 0 and hasattr(policy, "select_w4a16_n32_schedule"):
        resolved_schedule, auto_ctas = policy.select_w4a16_n32_schedule(
            gemm_type=gemm_type,
            experts=experts,
            n=n,
            k=k,
            group_size=eff_gs,
            rows=rows,
            valid_shape_m=valid_shape_m,
            block_size=block_size or 1,
            cu_count=cu_cnt,
            out_dtype=out_dt_str,
        )
        if resolved_ctas <= 0 and auto_ctas > 0:
            resolved_ctas = auto_ctas
    elif resolved_schedule != 0 and resolved_ctas <= 0 and hasattr(policy, "resolve_w4a16_persistent_ctas"):
        resolved_ctas = policy.resolve_w4a16_persistent_ctas(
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

    kernel_group_k = 0 if eff_gs >= k else eff_gs
    if is_recording_enabled():
        with torch.cuda.device(inputs.device):
            w4a16_capturing = torch.cuda.is_current_stream_capturing()
        record_hcu_workload(
            family="w4a16_bf16",
            arch=arch,
            num_cu=cu_cnt,
            gemm_type=gemm_type,
            experts=experts,
            n=n,
            k=k,
            rows=rows,
            valid_shape_m=valid_shape_m,
            a_dtype=out_dt_str,
            b_dtype="uint4",
            out_dtype=out_dt_str,
            group_size=kernel_group_k,
            block_size=block_size or 0,
            top_k=top_k,
            expert_layout=expert_layout,
            capturing=w4a16_capturing,
            selected_schedule=int(resolved_schedule),
            selected_ctas=int(resolved_ctas),
            source="explicit" if schedule_id else (get_last_decision_source() or "builtin"),
        )
    launch(
        "w4a16_n32",
        "humming_gemm_w4a16_n32",
        "p" * 8 + "i" * 13,
        inputs.device,
        inputs,
        weight_flat,
        weight_scale,
        outputs,
        expert_layout,
        *routing,
        rows,
        experts,
        n,
        k,
        kernel_group_k,
        scale_code,
        packed_mode,
        blocks,
        top_k,
        block_size or 1,
        sorted_ids.numel() if indexed else 0,
        int(output_dtype == torch.float16),
        int(expert_layout is not None and expert_layout.dtype == torch.int64),
    )
    return outputs


@register_op("humming::hip_w4a16_out", mutates_args=["outputs"])
def _hip_w4a16_out(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    outputs: torch.Tensor,
    group_size: int = 0,
    expert_layout: torch.Tensor | None = None,
    gemm_type: str | None = None,
    sorted_ids: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
    num_tokens_padded: torch.Tensor | None = None,
    top_k: int = 1,
    block_size: int | None = None,
    weight_format: str = "mmac",
    valid_shape_m: int = 0,
    schedule_id: int = 0,
    persistent_ctas: int = 0,
) -> None:
    if isinstance(inputs, FakeTensor):
        return
    hip_w4a16_gemm(
        inputs,
        weight,
        weight_scale,
        group_size=group_size,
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
        valid_shape_m=valid_shape_m,
        schedule_id=schedule_id,
        persistent_ctas=persistent_ctas,
    )
