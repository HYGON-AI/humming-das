# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.

import json

import torch
from torch._subclasses.fake_tensor import FakeTensor

from humming import dtypes
from humming.kernel.humming import HummingKernel
from humming.ops.launcher import launch_kernel
from humming.ops.utils import _should_use_torch_op, init_humming_launcher, register_op


@torch.compiler.assume_constant_result
def _get_humming_gemm_output_meta(layer_config: str, compute_config: str | None):
    layer_obj = json.loads(layer_config)
    compute_obj = json.loads(compute_config or "{}")
    shape_n = int(layer_obj["shape_n"]) - int(layer_obj.get("pad_shape_n", 0))
    c_dtype = dtypes.DataType.from_str(layer_obj["c_dtype"])
    output_dtype = dtypes.torch_dtype_map[c_dtype]
    return shape_n, output_dtype, compute_obj.get("gemm_type") == "indexed"


@register_op("humming::prepare_kernels")
def _prepare_kernels_op(
    device_guard: torch.Tensor,
    layer_config: str,
    compute_config: str | None = None,
    tuning_config: str | None = None,
) -> torch.Tensor:
    device = device_guard.device
    if isinstance(device_guard, FakeTensor):
        with torch.cuda.device(device):
            if not torch.version.hip:
                init_humming_launcher()
            _, _, tuning_obj = HummingKernel._resolve_configs(
                layer_config,
                compute_config,
                tuning_config,
                device,
            )
        num_configs = len(tuning_obj) if isinstance(tuning_obj, list) else 1
        return torch.empty((num_configs * 4,), dtype=torch.int64, device="cpu")

    return HummingKernel.prepare_kernels(layer_config, compute_config, tuning_config, device)


def humming_gemm(
    *,
    layer_config: str,
    inputs: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor | None = None,
    compute_config: str | None = None,
    tuning_config: str | None = None,
    input_scale: torch.Tensor | None = None,
    input_scale_2: torch.Tensor | None = None,
    zero_point: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    outputs: torch.Tensor | None = None,
    sorted_ids: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
    num_tokens_padded: torch.Tensor | None = None,
    expert_layout: torch.Tensor | None = None,
    locks: torch.Tensor | None = None,
    top_k: int = 1,
    valid_shape_m: int = 0,
    workspace: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run GEMM with FP8 input group scales packed four per int32.

    The layer configuration determines the numerical scale format. Packed scales
    have shape (rows, packed_groups), or (packed_groups, padded_rows) for m-major.
    """
    use_ops = _should_use_torch_op(inputs)
    if outputs is None and (use_ops or torch.version.hip):
        if (
            torch.version.hip and not use_ops and inputs.dtype == torch.int8
            and weight.ndim == 5 and weight.shape[-3:] == (2, 64, 4)
        ):
            from humming.jit.hip import device_arch

            with torch.cuda.device(inputs.device):
                if device_arch(inputs.device) == "gfx938" and torch.cuda.is_current_stream_capturing():
                    raise ValueError("pass preallocated outputs for dense W8A8 graph capture")
        shape_n, output_dtype, is_indexed = _get_humming_gemm_output_meta(layer_config, compute_config)
        shape_m = inputs.size(0) * (top_k if is_indexed else 1)
        outputs = inputs.new_empty((shape_m, shape_n), dtype=output_dtype)
    if use_ops:
        configs = torch.ops.humming.prepare_kernels(inputs, layer_config, compute_config, tuning_config)
    else:
        configs = _prepare_kernels_op(inputs, layer_config, compute_config, tuning_config)

    if torch.version.hip:
        from humming.ops.hip_gemm import _launch_registered

        return _launch_registered(
            inputs, configs, weight, weight_scale, outputs, input_scale, input_scale_2, zero_point,
            bias, weight_scale_2, expert_layout, sorted_ids, expert_ids, num_tokens_padded, top_k, valid_shape_m,
            infer_route_block=not tuning_config,
            workspace=workspace,
        )
    return launch_kernel(
        configs=configs,
        inputs=inputs,
        weight=weight,
        weight_scale=weight_scale,
        weight_scale_2=weight_scale_2,
        input_scale=input_scale,
        input_scale_2=input_scale_2,
        zero_point=zero_point,
        bias=bias,
        outputs=outputs,
        sorted_ids=sorted_ids,
        expert_ids=expert_ids,
        num_tokens_padded=num_tokens_padded,
        expert_layout=expert_layout,
        locks=locks,
        top_k=top_k,
        valid_shape_m=valid_shape_m,
    )
