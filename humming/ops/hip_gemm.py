"""Native wave64 GEMM over canonical Humming checkpoint words."""

import ctypes
import dataclasses
import functools
import json
import math

import torch
from torch._subclasses.fake_tensor import FakeTensor

from humming import dtypes
from humming.config import LayerConfig
from humming.jit.hip import LaunchConfig, compile_template, device_arch, device_cu_count, launch, launch_template, template_function
from humming.ops.utils import _should_use_torch_op, register_op
from humming.utils.math import ceil_div
from humming.utils.weight import decode_e5m3_scale

ROUTING = ("dense", "grouped_masked", "grouped_contiguous", "indexed")
ACTIVATIONS = (
    dtypes.float16,
    dtypes.bfloat16,
    dtypes.int8,
    dtypes.int4,
    dtypes.float8e4m3,
    dtypes.float8e5m2,
    dtypes.float8e3m4,
    dtypes.float4e2m1,
    dtypes.float4e0m3,
)


def use_w4a8_layout(c):
    n, k = c.shape_n - c.pad_shape_n, c.shape_k - c.pad_shape_k
    is_dense = not c.num_experts
    n32_aligned = (
        k % 64 == 0
        and n % (8 if is_dense else 32) == 0
        and ceil_div(n, 32) * 32 * k // 2 <= 2**31
    )
    mmac_aligned = n % 64 == 0 and k % 32 == 0
    return (
        c.a_dtype == dtypes.int8
        and c.b_dtype in (dtypes.uint4, dtypes.float4e0m3)
        and c.is_token_input_scale
        and c.is_channel_weight_scale
        and c.as_dtype == dtypes.float32
        and not c.has_zero_point
        and not c.has_bias
        and not (c.is_tensor_weight_scale_2 or c.is_channel_weight_scale_2)
        and n > 0
        and 0 < k < 131072
        and (n32_aligned or mmac_aligned)
    )


def use_w8a8_n32_layout(c):
    from humming.tune.hcu import hcu_heuristics_map

    policy = hcu_heuristics_map.get(c.hip_arch or "")
    if policy is None or not hasattr(policy, "supports_w8a8_n32"):
        return False
    n, k = c.shape_n - c.pad_shape_n, c.shape_k - c.pad_shape_k
    is_i8 = c.a_dtype == dtypes.int8 and c.b_dtype == dtypes.uint8
    is_fp8 = c.a_dtype in (dtypes.float8e4m3, dtypes.float8e5m2) and c.b_dtype in (
        dtypes.float8e4m3,
        dtypes.float8e5m2,
    )
    if not (is_i8 or is_fp8):
        return False
    return (
        c.is_token_input_scale
        and c.is_channel_weight_scale
        and not c.weight_scale_group_size
        and c.as_dtype == dtypes.float32
        and not c.has_zero_point
        and not c.has_bias
        and not c.has_input_scale_2
        and not (c.is_tensor_weight_scale_2 or c.is_channel_weight_scale_2)
        and not c.use_int_weight_scale
        and not c.use_fused_e8m0_scale
        and (c.weight_scale_group_size_n or 1) == 1
        and 0 < k < 131072
        and policy.supports_w8a8_n32(c.num_experts or 1, n, k, is_fp8=is_fp8, is_dense=not c.num_experts)
    )


def use_w4a16_n32_layout(c):
    from humming.tune.hcu import hcu_heuristics_map

    policy = hcu_heuristics_map.get(c.hip_arch or "")
    if policy is None or not hasattr(policy, "supports_w4a16_n32"):
        return False
    n, k = c.shape_n - c.pad_shape_n, c.shape_k - c.pad_shape_k
    return (
        c.a_dtype == c.c_dtype
        and c.a_dtype in (dtypes.bfloat16, dtypes.float16)
        and c.b_dtype in (dtypes.uint4, dtypes.float4e0m3)
        and not c.has_input_scale
        and not c.has_input_scale_2
        and (c.is_group_weight_scale or c.is_channel_weight_scale)
        and c.bs_dtype in (dtypes.float32, dtypes.bfloat16, dtypes.float16)
        and not c.has_zero_point
        and not c.has_bias
        and not (c.is_tensor_weight_scale_2 or c.is_channel_weight_scale_2)
        and not c.use_int_weight_scale
        and not c.use_fused_e8m0_scale
        and (c.weight_scale_group_size_n or 1) == 1
        and 0 < k < 131072
        and policy.supports_w4a16_n32(c.num_experts or 1, n, k, group_size=c.weight_scale_group_size or 0)
    )


@functools.lru_cache(maxsize=512)
def _fp8_panel_layout(c):
    from humming.tune.hcu import hcu_heuristics_map

    policy = hcu_heuristics_map.get(c.hip_arch or "")
    if policy is None:
        return None
    supports_native_fp8 = policy.use_fp8_mmac(c.a_dtype, c.b_dtype, c.has_zero_point)
    supports_mxfp8 = policy.supports_mxfp8_panel(c)
    if not (supports_native_fp8 or supports_mxfp8):
        return None
    n, k = c.shape_n - c.pad_shape_n, c.shape_k - c.pad_shape_k
    if n <= 0 or k <= 0 or n % 16 or k % 32 or c.input_scale_group_size % 32 or c.weight_scale_group_size % 32:
        return None
    prefix = (c.num_experts,) if c.num_experts else ()
    return (*prefix, n // 16, k // 32, 4, 16, c.b_dtype.num_bits // 4)


@functools.lru_cache(maxsize=512)
def _integer_panel_layout(c):
    """Return the shape of a wave-ordered weight, or None for the canonical layout."""
    n, k = c.shape_n - c.pad_shape_n, c.shape_k - c.pad_shape_k
    if (
        c.hip_arch not in ("gfx936", "gfx938")
        or n <= 0 or k <= 0 or n % 16
        or c.has_bias or c.has_zero_point or c.has_input_scale_2
        or c.is_tensor_weight_scale_2 or c.is_channel_weight_scale_2
        or c.use_int_weight_scale or c.use_fused_e8m0_scale
        or (c.weight_scale_group_size_n or 1) != 1
    ):
        return None
    prefix = (c.num_experts,) if c.num_experts else ()
    if (
        (c.a_dtype, c.b_dtype) in ((dtypes.int8, dtypes.uint8), (dtypes.int4, dtypes.uint4))
        and c.is_channel_weight_scale and not c.weight_scale_group_size
        and c.is_token_input_scale and c.as_dtype == dtypes.float32
    ):
        bits = c.a_dtype.num_bits
        tile_k = 512 // bits
        if k % tile_k == 0 and k * (1 << (2 * bits - 2)) <= 2**31 - 1:
            # N32 loads complete 512-column panels and its sparse split covers 1024 K values.
            if (
                bits == 4 and 0 < (c.num_experts or 0) <= 64 and n % 512 == 0
                and k % 1024 == 0 and n * k // 2 < 2**31
            ):
                return (*prefix, k // 256, n // 512, 4, 16, 64, 4)
            return (*prefix, k // tile_k, n // 16, 4, 16, 4)
    if (
        c.a_dtype == c.c_dtype and c.a_dtype in (dtypes.bfloat16, dtypes.float16)
        and c.b_dtype == dtypes.uint4 and not c.has_input_scale
        and (c.is_group_weight_scale or c.is_channel_weight_scale) and k % 128 == 0
    ):
        group = c.weight_scale_group_size or k
        if group % 32 == 0 and k % group == 0:
            return (*prefix, k // 128, n // 16, 4, 16, 4)
    return None


def _pack_integer_panel(c, prepared, shape):
    # Within a wave the lane is the K group times 16 plus the output column.
    # W8A8 and W4A4 both retain two matrix operands per 16-byte lane load.
    w = prepared["weight"]
    n, words = w.shape[-2:]
    leading = w.shape[:-2]
    if c.a_dtype == dtypes.int4 and len(shape) == 7:
        result = w.new_empty(shape)
        launch("w4a8_n32", "humming_pack_i4_n32", "ppiii", w.device, w, result, c.num_experts, n, words * 8)
        prepared["weight"] = result
        return
    if c.a_dtype in (dtypes.int4, dtypes.int8):
        # Convert offset binary to two's complement without widening the weight.
        sign_bits = -2004318072 if c.a_dtype == dtypes.int4 else -2139062144
        w = torch.bitwise_xor(w, sign_bits)  # 0x88888888 or 0x80808080
        w = w.view(-1, n // 16, 16, words // 16, 2, 4, 2)
        w = w.permute(0, 3, 1, 5, 2, 4, 6).contiguous()
    else:
        w = w.view(torch.int16).view(-1, n // 16, 16, words // 16, 4, 2, 4)
        w = w.permute(0, 3, 1, 6, 2, 4, 5).contiguous().view(torch.int32)
        scale = prepared["weight_scale"].reshape(*leading, n, -1)
        if c.weight_scale_group_size == 32:
            # Four output scales are contiguous for each accumulator lane.
            scale = scale.view(-1, n // 16, 4, 4, words // 16, 4)
            scale = scale.permute(0, 4, 1, 3, 5, 2).contiguous().view(*leading, words // 16, n // 16, 4, 4, 4)
        else:
            scale = scale.transpose(-2, -1).contiguous()
        prepared["weight_scale"] = scale
    prepared["weight"] = w.view(shape)


def weight_scale_encoding(config):
    if config.use_int_weight_scale:
        return 1
    if config.use_fused_e8m0_scale:
        return 2
    return 3 if config.supports_raw_e8m0_weight_scale else 0


def prepare_weights(config, tensors):
    from humming import ops
    from humming.transform import process_fused_e8m0_scale, process_int_weight_scale

    tensors = tensors.copy()
    if config.use_fused_e8m0_scale:
        unpadded = dataclasses.replace(
            config,
            shape_n=config.shape_n - config.pad_shape_n,
            shape_k=config.shape_k - config.pad_shape_k,
            pad_shape_n=0,
            pad_shape_k=0,
        )
        tensors["weight"], scale, tensors["weight_scale_2"] = process_fused_e8m0_scale(
            unpadded, tensors["weight"], tensors["weight_scale"], tensors.get("weight_scale_2")
        )
        tensors["weight_scale"] = scale.view(torch.uint8)
    elif config.use_int_weight_scale:
        scale = tensors["weight_scale"]
        if scale.dtype not in (torch.float16, torch.bfloat16):
            scale = scale.to(dtypes.torch_dtype_map[config.c_dtype])
        scale, tensors["weight_scale_2"] = process_int_weight_scale(
            config, scale, tensors.get("weight_scale_2")
        )
        tensors["weight_scale"] = scale.view(torch.int16)
    shape = _integer_panel_layout(config)
    is_w4a16_n32 = use_w4a16_n32_layout(config)
    prepared = {"weight": tensors["weight"].contiguous()}
    for name in ("weight_scale", "weight_scale_2", "zero_point", "bias"):
        tensor = tensors.get(name)
        if tensor is None:
            continue
        if name == "zero_point" and tensor.dtype == torch.int32:
            tensor = ops.unpack_weight(tensor.transpose(-2, -1).contiguous(), config.b_dtype.num_bits)
            tensor = tensor.transpose(-2, -1)
        if name == "weight_scale" and config.bs_dtype == dtypes.float8e5m3:
            tensor = decode_e5m3_scale(tensor)
        keep_scale_dtype = (
            (shape is not None or is_w4a16_n32)
            and config.a_dtype == config.c_dtype
            and config.bs_dtype == config.c_dtype
            and tensor.dtype == dtypes.torch_dtype_map[config.c_dtype]
        )
        if name == "weight_scale" and (keep_scale_dtype or config.use_int_weight_scale or config.use_fused_e8m0_scale):
            prepared[name] = tensor.contiguous()
        elif name == "weight_scale" and config.supports_raw_e8m0_weight_scale:
            if tensor.dtype != torch.uint8:
                tensor = tensor.to(torch.float8_e8m0fnu)
            prepared[name] = tensor.view(torch.uint8).contiguous()
        else:
            prepared[name] = tensor.float().contiguous()
    if use_w4a8_layout(config):
        from humming.ops.hip_w4a8 import _pack_layer_w4a8

        # The upstream schema may express symmetric INT4 as E0M3 sign-magnitude.
        # Normalize packed words during loading, before applying the native wave layout.
        weight = prepared["weight"]
        if config.b_dtype == dtypes.float4e0m3:
            weight = ops.convert_weight(weight, "float4e0m3", "uint4")
        prepared["weight"] = _pack_layer_w4a8(weight)
    elif use_w8a8_n32_layout(config):
        from humming.ops.hip_w8a8 import _pack_layer_w8a8

        weight = prepared["weight"]
        prefix = (config.num_experts,) if config.num_experts else ()
        n = config.shape_n - config.pad_shape_n
        k = config.shape_k - config.pad_shape_k
        if config.b_dtype == dtypes.uint8:
            if weight.shape != (*prefix, n, k // 4) or weight.dtype != torch.int32:
                raise ValueError("expected canonical W8A8 words with logical dimensions [..., N, K/4]")
            prepared["weight"] = _pack_layer_w8a8(weight, canonical_offset_binary=True)
        else:
            raw_fp8 = weight.view(dtypes.torch_dtype_map[config.b_dtype]).view(*prefix, n, k)
            prepared["weight"] = _pack_layer_w8a8(raw_fp8, canonical_offset_binary=False)
    elif is_w4a16_n32:
        from humming.ops.hip_w4a16 import _pack_layer_w4a16

        weight = prepared["weight"]
        if config.b_dtype == dtypes.float4e0m3:
            weight = ops.convert_weight(weight, "float4e0m3", "uint4")
        n = config.shape_n - config.pad_shape_n
        k = config.shape_k - config.pad_shape_k
        prepared["weight"], prepared["weight_scale"] = _pack_layer_w4a16(
            weight,
            prepared["weight_scale"],
            experts=config.num_experts or 0,
            n=n,
            k=k,
            group_size=config.weight_scale_group_size or 0,
            act_dtype=dtypes.torch_dtype_map[config.c_dtype],
        )
    elif shape is not None:
        _pack_integer_panel(config, prepared, shape)
    else:
        fp8_shape = _fp8_panel_layout(config)
        if fp8_shape is not None:
            nt, kt, _, _, words_per_lane = fp8_shape[-5:]
            words = prepared["weight"].view(-1, nt, 16, kt, 4, words_per_lane)
            prepared["weight"] = words.permute(0, 1, 3, 4, 2, 5).contiguous().view(fp8_shape)
            from humming.tune.hcu import hcu_heuristics_map

            policy = hcu_heuristics_map.get(config.hip_arch or "")
            if (
                policy is not None
                and policy.supports_mxfp8_panel(config)
                and config.supports_raw_e8m0_weight_scale
                and "weight_scale" in prepared
                and prepared["weight_scale"].dtype == torch.uint8
            ):
                prefix = (config.num_experts,) if config.num_experts else ()
                ws = prepared["weight_scale"].view(-1, nt, 4, 4, kt)
                prepared["weight_scale"] = ws.permute(0, 1, 4, 3, 2).contiguous().view(*prefix, nt, kt, 4, 4)
    return prepared


@functools.cache
def compile_mixed(
    a, b, scale, out, mode, wide, arch, integer_mmac=False, metadata="", half_accum=False, scale_encoding=0,
    *, has_zero_point=False, block_n=64, fp8_panel=False,
):
    if a not in ACTIVATIONS or not 1 <= b.num_bits <= 8:
        raise ValueError(f"unsupported HCU operand types {a}, {b}")
    if half_accum and (
        out != dtypes.float16 or a not in (dtypes.float16, dtypes.float8e4m3, dtypes.float8e5m2)
    ):
        raise ValueError("FP16 accumulation requires FP16/FP8 activation and FP16 output")
    from humming.tune.hcu import hcu_heuristics_map

    native_fp8 = hcu_heuristics_map[arch].use_fp8_mmac(a, b, has_zero_point, half_accum)
    is_fp8_pair = a in (dtypes.float8e4m3, dtypes.float8e5m2) and b in (dtypes.float8e4m3, dtypes.float8e5m2)
    if fp8_panel and not (hcu_heuristics_map[arch].use_fp8_mmac(a, b, has_zero_point) or (is_fp8_pair and not has_zero_point)):
        raise ValueError("FP8 panel requires supported FP8 operands without zero points")
    if block_n not in (16, 32, 64):
        raise ValueError(f"unsupported HCU output tile width {block_n}")
    output = {dtypes.bfloat16: "hip_bfloat16", dtypes.float16: "half"}[out]
    args = [
        a.to_cpp_str(),
        b.to_cpp_str(),
        scale.to_cpp_str(),
        output,
        str(mode),
        str(wide).lower(),
        str(a == dtypes.bfloat16).lower(),
        str(integer_mmac).lower(),
        str(half_accum).lower(),
        str(scale_encoding),
        str(native_fp8).lower(),
        str(block_n // 16),
        str(fp8_panel).lower(),
    ]
    expr = "humming::hip::mixed_gemm<" + ", ".join(args) + ">"
    from humming.jit.hip import describe_gemm

    artifact = compile_template("#include <humming/mma/hip/gemm.cuh>\n", expr, arch)
    return describe_gemm(artifact, metadata) if metadata else artifact


@functools.lru_cache(maxsize=512)
def _config(text):
    values = json.loads(text)
    values.pop("sublayer_name", None)
    return LayerConfig(**values)


@functools.lru_cache(maxsize=512)
def _parse_json(text: str | None):
    return json.loads(text) if text else {}


def _check_count(tensor, count, dtype, name):
    if tensor is None or tensor.numel() != count or tensor.dtype != dtype:
        raise ValueError(f"expected {count} {dtype} values in {name}")


@register_op("humming::hip_mixed_gemm_out", mutates_args=["outputs", "workspace"])
def _mixed_out(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    outputs: torch.Tensor,
    layer_config: str,
    compute_config: str | None,
    tuning_config: str | None,
    input_scale: torch.Tensor | None,
    input_scale_2: torch.Tensor | None,
    zero_point: torch.Tensor | None,
    bias: torch.Tensor | None,
    weight_scale_2: torch.Tensor | None,
    expert_layout: torch.Tensor | None,
    sorted_ids: torch.Tensor | None,
    expert_ids: torch.Tensor | None,
    num_tokens_padded: torch.Tensor | None,
    top_k: int,
    kernel_path: str | None = None,
    valid_shape_m: int = 0,
    infer_route_block: bool = False,
    workspace: torch.Tensor | None = None,
) -> None:
    if isinstance(inputs, FakeTensor):
        return
    c = _config(layer_config)
    arch = device_arch(inputs.device)
    if c.hip_arch != arch:
        raise ValueError(f"weight configuration targets {c.hip_arch}, activations are on {arch}")
    compute = _parse_json(compute_config)
    mode = ROUTING.index(compute.get("gemm_type") or "dense")
    m_major = bool(compute.get("use_m_major_input_scale", False))
    n, k = c.shape_n - c.pad_shape_n, c.shape_k - c.pad_shape_k
    experts = c.num_experts or 1
    a, w = c.a_dtype, c.b_dtype
    if n <= 0 or k <= 0 or k * w.num_bits % 32:
        raise ValueError("invalid packed weight dimensions")
    prefix = (experts,) if c.num_experts else ()
    packed_shape = (*prefix, n, k * w.num_bits // 32)
    if use_w4a8_layout(c):
        if (weight.ndim == 7 and c.num_experts) or (weight.ndim == 6 and not c.num_experts):
            packed_shape = (*prefix, k // 256, n // 512, 4, 16, 64, 4)
        elif (weight.ndim == 5 and c.num_experts) or (weight.ndim == 4 and not c.num_experts):
            packed_shape = (*prefix, k // 64, ceil_div(n, 32), 64, 4)
    w8a8_shape = (*prefix, k // 64, ceil_div(n, 32), 2, 64, 4)
    w8a8_n32 = (
        ((weight.ndim == 6 and c.num_experts) or (weight.ndim == 5 and not c.num_experts))
        and use_w8a8_n32_layout(c)
        and tuple(weight.shape) == w8a8_shape
    )
    if w8a8_n32:
        packed_shape = w8a8_shape
    w4a16_n32 = (
        ((weight.ndim == 5 and c.num_experts) or (weight.ndim == 4 and not c.num_experts))
        and use_w4a16_n32_layout(c)
        and tuple(weight.shape) == (*prefix, k // 64, n // 32, 64, 4)
    )
    if w4a16_n32:
        packed_shape = (*prefix, k // 64, n // 32, 64, 4)
    panel = weight.ndim > len(prefix) + 2 and tuple(weight.shape) == _integer_panel_layout(c)
    fp8_panel = weight.ndim > len(prefix) + 2 and tuple(weight.shape) == _fp8_panel_layout(c)
    if panel or fp8_panel:
        packed_shape = tuple(weight.shape)
    if weight.shape != packed_shape or weight.dtype != torch.int32:
        raise ValueError("unexpected packed INT32 weight shape or dtype")
    if inputs.ndim != 2 or inputs.shape[-1] != k * min(a.num_bits, 8) // 8:
        raise ValueError("invalid activation matrix shape")
    if inputs.dtype != dtypes.torch_dtype_map.get(a, torch.uint8):
        raise ValueError(f"unexpected activation storage type for {a}")
    rows = inputs.size(0)
    if mode in (1, 2):
        top_k = 1
    if top_k < 1 or (mode == 0 and top_k != 1):
        raise ValueError("top_k applies only to indexed GEMM")
    if outputs.shape != (rows * top_k, n) or outputs.dtype != dtypes.torch_dtype_map[c.c_dtype]:
        raise ValueError("invalid GEMM output tensor")
    if (mode == 0) == bool(c.num_experts):
        raise ValueError("routing mode and expert dimension disagree")
    if mode == 1 and rows % experts:
        raise ValueError("masked layout requires equal expert capacities")
    if (expert_layout is not None) != (mode in (1, 2)):
        raise ValueError("unexpected presence of expert layout")
    wide = False
    if expert_layout is not None:
        if expert_layout.shape != (experts + int(mode == 2),) or expert_layout.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError("invalid expert counts or offsets")
        wide = expert_layout.dtype == torch.int64
    tuning = _parse_json(tuning_config)
    if isinstance(tuning, list):
        # Dense piecewise schedules must be keyed on physical rows so Decode (40..56) is never picked for M > 64.
        m = max(1, rows if mode == 0 else (valid_shape_m or rows))
        tuning = next(cfg for lo, hi, cfg in tuning if lo < m and (hi <= 0 or m <= hi))
    # Historical descriptors used arbitrary CUDA tile hints with a fixed 64-column HIP kernel.
    tile = tuning.get("hip_block_n", 64)
    route_block = 1
    sorted_capacity = 0
    blocks = min(ceil_div(rows, 16), 1024) if mode == 0 else 1
    routing = (sorted_ids, expert_ids, num_tokens_padded)
    if mode == 3:
        if any(t is None or t.dtype != torch.int32 for t in routing):
            raise ValueError("indexed routing requires INT32 metadata")
        if sorted_ids.ndim != 1 or expert_ids.ndim != 1 or num_tokens_padded.numel() != 1:
            raise ValueError("invalid indexed metadata")
        blocks, sorted_capacity = expert_ids.numel(), sorted_ids.numel()
        if not infer_route_block and "block_shape" in tuning:
            route_block = tuning["block_shape"][0]
        elif blocks and sorted_capacity % blocks == 0:
            route_block = sorted_capacity // blocks
        if not route_block or blocks * route_block < sorted_capacity:
            raise ValueError("pass the routing block_shape for overallocated buffers")
    elif any(t is not None for t in routing):
        raise ValueError("indexed metadata requires indexed routing")

    wg, ag = c.weight_scale_group_size or k, c.input_scale_group_size or k
    ng = n if c.is_tensor_weight_scale else (c.weight_scale_group_size_n or 1)
    groups = ceil_div(k, wg)
    encoding = weight_scale_encoding(c)
    # Previously transformed layers stored unfused scales expanded to FP32.
    if encoding == 3 and weight_scale is not None and weight_scale.dtype == torch.float32:
        encoding = 0
    ws_dtype = (torch.float32, torch.int16, torch.uint8, torch.uint8)[encoding]
    compact_scale = (
        (panel or w4a16_n32) and a == c.c_dtype and c.bs_dtype == c.c_dtype
        and weight_scale is not None and weight_scale.dtype == outputs.dtype
    )
    if compact_scale:
        ws_dtype = outputs.dtype
    _check_count(weight_scale, experts * ceil_div(n, ng) * groups, ws_dtype, "weight scales")
    optional = (
        (zero_point, c.has_zero_point, experts * n * groups, "zero points"),
        (bias, c.has_bias, experts * n, "bias"),
        (
            weight_scale_2,
            c.is_tensor_weight_scale_2 or c.is_channel_weight_scale_2,
            experts * (n if c.is_channel_weight_scale_2 else 1),
            "secondary weight scales",
        ),
    )
    for tensor, needed, count, name in optional:
        if needed:
            _check_count(tensor, count, torch.float32, name)
        elif tensor is not None:
            raise ValueError(f"unexpected {name}")
    as_type = c.as_dtype or dtypes.float32
    as_rows = 1 if c.is_tensor_input_scale else rows
    if c.has_input_scale:
        in_groups = ceil_div(k, ag)
        width = ceil_div(in_groups, 4) if as_type.num_bits == 8 else in_groups
        stride = ceil_div(rows, 4) * 4 if m_major and c.is_group_input_scale else as_rows
        _check_count(
            input_scale,
            width * stride,
            torch.int32 if as_type.num_bits == 8 else torch.float32,
            "input scales",
        )
    elif input_scale is not None:
        raise ValueError("unexpected input scales")
    as2_rows = 1 if c.is_tensor_input_scale_2 else rows
    if c.has_input_scale_2:
        _check_count(input_scale_2, as2_rows, torch.float32, "secondary input scales")
    elif input_scale_2 is not None:
        raise ValueError("unexpected secondary input scales")
    tensors = (
        inputs,
        weight,
        weight_scale,
        zero_point,
        weight_scale_2,
        bias,
        input_scale,
        input_scale_2,
        outputs,
        expert_layout,
        *routing,
    )
    if any(t is not None and (not t.is_contiguous() or t.device != inputs.device) for t in tensors):
        raise ValueError("GEMM tensors must be contiguous and on the same device")
    explicit_sched = bool(tuning.get("hcu_explicit_schedule", True))
    if w4a16_n32:
        from humming.ops.hip_w4a16 import hip_w4a16_gemm

        w4a16_sched = int(tuning.get("hcu_w4a8_schedule", 0) or 0) if explicit_sched else 0
        w4a16_ctas = int(tuning.get("hcu_persistent_ctas", 0) or 0) if explicit_sched else 0
        hip_w4a16_gemm(
            inputs,
            weight,
            weight_scale,
            group_size=c.weight_scale_group_size or 0,
            outputs=outputs,
            expert_layout=expert_layout,
            gemm_type=ROUTING[mode],
            sorted_ids=sorted_ids,
            expert_ids=expert_ids,
            num_tokens_padded=num_tokens_padded,
            top_k=top_k,
            block_size=route_block if mode == 3 else None,
            output_dtype=outputs.dtype,
            weight_format="mmac",
            valid_shape_m=valid_shape_m,
            schedule_id=w4a16_sched,
            persistent_ctas=w4a16_ctas,
        )
        return
    if w8a8_n32:
        from humming.ops.hip_w8a8 import _resolve_w8a8_fmt, _supports_dense_schedule, hip_w8a8_gemm

        b_torch = torch.int8 if w == dtypes.uint8 else dtypes.torch_dtype_map[w]
        w8_sched = int(tuning.get("hcu_w4a8_schedule", 0) or 0) if explicit_sched else 0
        w8_ctas = int(tuning.get("hcu_persistent_ctas", 0) or 0) if explicit_sched else 0
        if mode == 0 and w8_sched >= 40:
            w8_arch = device_arch(inputs.device)
            w8_fmt = _resolve_w8a8_fmt(w8_arch, inputs.dtype, b_torch)
            if not _supports_dense_schedule(w8_arch, w8_fmt, outputs.dtype == torch.bfloat16, rows, w8_sched):
                w8_sched = 0
        hip_w8a8_gemm(
            inputs,
            weight,
            input_scale.reshape(rows),
            weight_scale,
            outputs=outputs,
            expert_layout=expert_layout,
            gemm_type=ROUTING[mode],
            sorted_ids=sorted_ids,
            expert_ids=expert_ids,
            num_tokens_padded=num_tokens_padded,
            top_k=top_k,
            block_size=route_block if mode == 3 else None,
            output_dtype=outputs.dtype,
            weight_format="mmac",
            weight_dtype=b_torch,
            workspace=workspace,
            valid_shape_m=valid_shape_m,
            schedule_id=w8_sched,
            persistent_ctas=w8_ctas,
        )
        return
    if use_w4a8_layout(c):
        from humming.ops.hip_w4a8 import hip_w4a8_gemm

        use_gate_lds = mode == 1 and tuning.get("use_gate_lds", False)
        w4_sched = int(tuning.get("hcu_w4a8_schedule", 0) or 0) if explicit_sched else 0
        w4_ctas = int(tuning.get("hcu_persistent_ctas", 0) or 0) if explicit_sched else 0
        if mode == 0 and rows > 64 and 40 <= w4_sched <= 56:
            w4_sched = 0
        hip_w4a8_gemm(
            inputs,
            weight,
            input_scale.reshape(rows),
            weight_scale,
            outputs=outputs,
            expert_layout=expert_layout,
            gemm_type=ROUTING[mode],
            sorted_ids=sorted_ids,
            expert_ids=expert_ids,
            num_tokens_padded=num_tokens_padded,
            top_k=top_k,
            block_size=route_block if mode == 3 else None,
            output_dtype=outputs.dtype,
            weight_format="mmac",
            use_gate_lds=use_gate_lds,
            valid_shape_m=valid_shape_m,
            schedule_id=w4_sched,
            persistent_ctas=w4_ctas,
            workspace=workspace,
        )
        return
    if not rows or not blocks:
        return
    if blocks > 65535 or experts > 65535 or max(n, k, rows * top_k, sorted_capacity) > 2**31 - 1:
        raise ValueError("GEMM dimensions exceed HIP launch limits")
    from humming.tune.hcu import hcu_heuristics_map

    policy = hcu_heuristics_map[arch]
    if mode in (1, 2):
        # Masked storage can be mostly padding. A host-side hint is optional;
        # the device counts always determine which rows may be read or written.
        total = valid_shape_m if mode == 1 else rows
        blocks = policy.grouped_row_blocks(total, experts)
    if panel:
        if a == dtypes.int4 and weight.ndim == 7:
            # The N32 path vector-loads the packed activation and weight.
            if inputs.data_ptr() % 8:
                inputs = inputs.clone()
            if weight.data_ptr() % 16:
                weight = weight.clone()
            launch(
                "w4a8_n32", "humming_gemm_i4_n32", "p" * 9 + "i" * 11, inputs.device,
                inputs, weight, input_scale, weight_scale, outputs, expert_layout, *routing,
                rows, experts, n, k, mode, blocks, top_k, route_block, sorted_capacity,
                int(outputs.dtype == torch.float16), int(wide),
            )
            return
        half_accum = bool(compute.get("use_f16_accum"))
        waves, grid_size, column_tiles = policy.integer_panel_config(
            mode, n, experts, a.num_bits, wg, valid_shape_m, outputs.dtype == torch.float16,
            half_accum, compact_scale, device_cu_count(inputs.device),
        )
        launch(
            "panel_gemm", "humming_panel_gemm", "p" * 9 + "i" * 18, inputs.device,
            inputs, weight, weight_scale, input_scale, outputs, expert_layout, *routing,
            mode, rows, experts, n, k, wg, top_k, route_block, sorted_capacity, blocks,
            a.num_bits, waves, grid_size, int(outputs.dtype == torch.float16), int(wide),
            int(half_accum), column_tiles, int(compact_scale),
        )
        return
    half_accum = bool(compute.get("use_f16_accum"))
    if (
        fp8_panel
        and not half_accum
        and policy.supports_mxfp8_panel(c)
        and weight_scale is not None
        and weight_scale.dtype == torch.uint8
    ):
        cus = device_cu_count(inputs.device)
        packed_ws = int(weight_scale.ndim == len(prefix) + 4)
        launch(
            "mxfp8",
            "humming_mxfp8_gemm",
            "p" * 12 + "i" * 18,
            inputs.device,
            inputs,
            weight,
            weight_scale,
            weight_scale_2,
            bias,
            input_scale,
            input_scale_2,
            outputs,
            expert_layout,
            *routing,
            mode,
            rows,
            n,
            k,
            experts,
            top_k,
            route_block,
            sorted_capacity,
            n if c.is_channel_weight_scale_2 else 1,
            as_rows,
            as2_rows,
            int(m_major),
            int(valid_shape_m),
            int(cus),
            int(blocks),
            int(outputs.dtype == torch.float16),
            int(wide),
            packed_ws,
        )
        return
    if weight_scale is not None and weight_scale.ndim == len(prefix) + 4:
        weight_scale = (
            weight_scale.view(-1, n // 16, groups, 4, 4)
            .permute(0, 1, 4, 3, 2)
            .reshape(*prefix, n, groups)
            .contiguous()
        )
        tensors = (
            inputs,
            weight,
            weight_scale,
            zero_point,
            weight_scale_2,
            bias,
            input_scale,
            input_scale_2,
            outputs,
            expert_layout,
            *routing,
        )
    integer_mmac = policy.use_integer_mmac(c)
    registered_layout_matches = fp8_panel == tuning.get("hip_fp8_panel", False)
    registered_encoding = tuning.get("hip_scale_encoding", 1 if c.use_int_weight_scale else 2 if c.use_fused_e8m0_scale else 0)
    path = (
        kernel_path
        if kernel_path is not None and not wide and registered_layout_matches and registered_encoding == encoding
        else compile_mixed(
            a,
            w,
            as_type,
            c.c_dtype,
            mode,
            wide,
            arch,
            integer_mmac,
            half_accum=bool(compute.get("use_f16_accum")),
            scale_encoding=encoding,
            has_zero_point=c.has_zero_point,
            block_n=tile,
            fp8_panel=fp8_panel,
        )
    )
    grid = LaunchConfig()
    grid.gridDimX, grid.gridDimY, grid.gridDimZ = ceil_div(n, tile), blocks, experts if mode != 3 else 1
    grid.blockDimX = tile // 16 * 64
    grid.hStream = torch.cuda.current_stream(inputs.device).cuda_stream
    scalar_args = [
        rows,
        n,
        k,
        experts,
        top_k,
        route_block,
        sorted_capacity,
        ag,
        wg,
        ng,
        math.gcd(ag, wg),
        n if c.is_channel_weight_scale_2 else 1,
        as_rows,
        as2_rows,
    ]
    args = [t.data_ptr() if t is not None else 0 for t in tensors] + scalar_args + [m_major]
    types = [ctypes.c_void_p] * len(tensors) + [ctypes.c_int] * len(scalar_args) + [ctypes.c_bool]
    launch_template(grid, template_function(path), (args, types), 0)


@register_op("humming::hip_registered_gemm_out", mutates_args=["outputs", "workspace"])
def _registered_out(
    inputs: torch.Tensor,
    configs: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    outputs: torch.Tensor,
    input_scale: torch.Tensor | None,
    input_scale_2: torch.Tensor | None,
    zero_point: torch.Tensor | None,
    bias: torch.Tensor | None,
    weight_scale_2: torch.Tensor | None,
    expert_layout: torch.Tensor | None,
    sorted_ids: torch.Tensor | None,
    expert_ids: torch.Tensor | None,
    num_tokens_padded: torch.Tensor | None,
    top_k: int,
    valid_shape_m: int,
    infer_route_block: bool,
    workspace: torch.Tensor | None = None,
) -> None:
    if isinstance(inputs, FakeTensor):
        return
    from humming.jit.hip import registered_config

    is_dense = expert_layout is None and sorted_ids is None
    query_m = inputs.size(0) if is_dense else (valid_shape_m or inputs.size(0))
    meta = registered_config(configs, query_m)
    _mixed_out(
        inputs, weight, weight_scale, outputs, meta["layer"], meta["compute"], meta["tuning"],
        input_scale, input_scale_2, zero_point, bias, weight_scale_2, expert_layout,
        sorted_ids, expert_ids, num_tokens_padded, top_k, meta["path"], valid_shape_m, infer_route_block,
        workspace,
    )


def _launch_registered(
    inputs, configs, weight, weight_scale, outputs, input_scale, input_scale_2, zero_point,
    bias, weight_scale_2, expert_layout, sorted_ids, expert_ids, num_tokens_padded, top_k, valid_shape_m,
    *, infer_route_block=False, workspace=None,
):
    if outputs is None:
        from humming.jit.hip import registered_config
        from humming.ops.gemm import _get_humming_gemm_output_meta

        is_dense = expert_layout is None and sorted_ids is None
        query_m = inputs.size(0) if is_dense else (valid_shape_m or inputs.size(0))
        meta = registered_config(configs, query_m)
        n, dtype, indexed = _get_humming_gemm_output_meta(meta["layer"], meta["compute"])
        outputs = inputs.new_empty((inputs.size(0) * (top_k if indexed else 1), n), dtype=dtype)
    launch = torch.ops.humming.hip_registered_gemm_out if _should_use_torch_op(inputs) else _registered_out
    launch(
        inputs, configs, weight, weight_scale, outputs, input_scale, input_scale_2, zero_point,
        bias, weight_scale_2, expert_layout, sorted_ids, expert_ids, num_tokens_padded, top_k, valid_shape_m,
        infer_route_block, workspace,
    )
    return outputs
