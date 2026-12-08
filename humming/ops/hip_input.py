"""HIP launch for process_input, with fast HCU group/token quantization paths."""

import ctypes
import functools
import math

import torch

from humming import dtypes
from humming.config import ProcessInputLayoutType, ProcessInputTuningConfig
from humming.config import ProcessInputQuantizationPhase as Phase
from humming.jit.hip import LaunchConfig, TARGETS, device_arch, launch, launch_template
from humming.kernel.process_input import ProcessInputKernel, ProcessInputScaleKernel
from humming.utils.math import ceil_div, round_up


@functools.lru_cache(maxsize=512)
def _cached_process_input_cubin(device_index: int, problem_items: tuple, tuning_items: tuple, phase: Phase):
    with torch.cuda.device(device_index):
        options = dict(problem_items) | dict(tuning_items)
        return ProcessInputKernel(**options, quantization_phase=phase).load_cubin()


@functools.lru_cache(maxsize=256)
def _cached_scale_finalizer_cubin(device_index: int, problem_items: tuple, tuning_items: tuple):
    with torch.cuda.device(device_index):
        options = dict(problem_items) | dict(tuning_items)
        return ProcessInputScaleKernel(**options).load_cubin()


def launch_process_input(
    problem, inputs, outputs, group_scales, token_scales, expert_tokens, scatter_idx, num_valid_tokens
):
    rows, output_rows = inputs.size(0), outputs.size(0)
    mode = problem.quant_mode
    scatter = problem.layout == ProcessInputLayoutType.Scatter
    masked = problem.layout == ProcessInputLayoutType.GroupedMask
    if scatter != (scatter_idx is not None) or masked != (expert_tokens is not None):
        raise ValueError("routing metadata does not match process_input layout")
    if scatter and (scatter_idx.shape != (rows, problem.scatter_width) or output_rows < scatter_idx.numel()):
        raise ValueError("invalid scatter indices or output capacity")
    if not scatter and output_rows != rows:
        raise ValueError("invalid output row count")
    if masked and (
        expert_tokens.ndim != 1
        or not expert_tokens.numel()
        or rows % expert_tokens.numel()
        or num_valid_tokens is not None
    ):
        raise ValueError("invalid grouped-mask row counts")
    if num_valid_tokens is not None and num_valid_tokens.numel() != 1:
        raise ValueError("num_valid_tokens must be scalar")
    metadata = (expert_tokens, scatter_idx, num_valid_tokens)
    if any(t is not None and t.dtype not in (torch.int32, torch.int64) for t in metadata):
        raise ValueError("routing metadata must contain integer indices")
    if outputs.shape != (output_rows, problem.output_row_size) or outputs.dtype != problem.output_torch_dtype:
        raise ValueError("invalid process_input output tensor")
    if mode.has_group_scale != (group_scales is not None):
        raise ValueError("incorrect presence of group scales")
    if group_scales is not None and (
        group_scales.shape != problem.get_group_scale_shape(output_rows)
        or group_scales.dtype != problem.group_scale_torch_dtype
    ):
        raise ValueError("invalid group scale shape or dtype")
    if (mode.has_tensor_scale or mode.has_token_scale) != (token_scales is not None):
        raise ValueError("incorrect presence of token scales")
    if token_scales is not None:
        size = 1 if mode.has_tensor_scale else output_rows
        if token_scales.numel() != size or token_scales.dtype != torch.float32:
            raise ValueError("invalid token scale size or dtype")
    if any(
        t is not None and (not t.is_contiguous() or t.device != inputs.device)
        for t in (inputs, outputs, group_scales, token_scales, *metadata)
    ):
        raise ValueError("process_input requires contiguous tensors on the same device")
    if outputs is inputs and (mode.should_quantize or scatter or problem.activation_type.is_binary):
        raise ValueError("in-place process_input requires a shape-preserving operation")
    if not rows:
        return

    size = problem.hidden_size
    has_plain_input = problem.activation_type.value == "none" and problem.hadamard_block_size <= 1
    is_supported_target = device_arch(inputs.device) in TARGETS

    can_use_fast_masked_i4 = (
        is_supported_target
        and masked
        and has_plain_input
        and mode.value == "dynamic_token"
        and problem.quant_dtype == dtypes.int4
        and not problem.zero_invalid
        and size in (2048, 4096)
        and inputs.dtype in (torch.float16, torch.bfloat16)
        and expert_tokens.numel() <= 65535
        and rows <= 2**31 - 1
    )
    if can_use_fast_masked_i4:
        launch(
            "panel_gemm",
            "humming_masked_token_i4",
            "ppppiiiii",
            inputs.device,
            inputs,
            outputs,
            token_scales,
            expert_tokens,
            rows // expert_tokens.numel(),
            expert_tokens.numel(),
            size,
            int(inputs.dtype == torch.float16),
            int(expert_tokens.dtype == torch.int64),
        )
        return

    can_use_fast_mxfp8 = (
        is_supported_target
        and has_plain_input
        and not scatter
        and num_valid_tokens is None
        and mode.value == "dynamic_group"
        and problem.quant_dtype == dtypes.float8e4m3
        and problem.quant_group_size == 32
        and problem.group_scale_dtype == dtypes.float8e8m0
        and size > 0
        and size % 32 == 0
        and inputs.dtype in (torch.float16, torch.bfloat16)
        and rows <= 2**31 - 1
    )
    if can_use_fast_mxfp8:
        capacity = rows // expert_tokens.numel() if masked else rows
        wide_counts = int(expert_tokens is not None and expert_tokens.dtype == torch.int64)
        launch(
            "mxfp8",
            "humming_quant_mxfp8",
            "ppppiiiiiiii",
            inputs.device,
            inputs,
            outputs,
            group_scales,
            expert_tokens,
            rows,
            size,
            capacity,
            int(inputs.dtype == torch.float16),
            wide_counts,
            int(masked),
            int(problem.use_m_major_input_scale),
            int(problem.zero_invalid),
        )
        return

    alignment = math.gcd(size, problem.quant_group_size)
    if problem.hadamard_block_size > 1:
        alignment = math.gcd(alignment, problem.hadamard_block_size)
    padded = round_up(size, problem.quant_group_size) if mode.has_group_scale else size
    values = min(alignment & -alignment, max(8, 1 << (ceil_div(padded, 512) - 1).bit_length()))
    threads = max(32, 1 << (ceil_div(padded, values) - 1).bit_length())
    partition = threads > 1024
    split_token = partition and mode.has_token_scale and not mode.has_group_scale
    threads = min(threads, 1024)
    tuning = ProcessInputTuningConfig(
        threads_per_task=threads, values_per_thread=values, use_tile_partition=partition
    )
    dev_idx = inputs.device.index or 0
    problem_items = tuple(problem.to_dict().items())
    tuning_items = tuple(tuning.to_dict().items())
    with torch.cuda.device(inputs.device):
        main_phase = Phase.CollectAbsmax if split_token else Phase.Fused
        main_cubin = _cached_process_input_cubin(dev_idx, problem_items, tuning_items, main_phase)
        cfg = LaunchConfig()
        cfg.gridDimX = rows * (ceil_div(size, threads * values) if partition else 1)
        cfg.blockDimX = threads
        cfg.hStream = torch.cuda.current_stream().cuda_stream
        output_scales = group_scales if mode.has_group_scale else token_scales
        if split_token:
            output_scales = torch.zeros(output_rows, device=inputs.device, dtype=torch.float32)
        staged = partition and mode.has_token_scale and mode.has_group_scale
        if staged:
            output_scales = torch.empty(
                (output_rows, ceil_div(size, problem.quant_group_size)),
                dtype=torch.int16,
                device=inputs.device,
            )
        tensors = [
            inputs,
            outputs,
            token_scales if mode.has_tensor_scale else None,
            output_scales,
            token_scales if mode.has_token_scale else None,
            *metadata,
        ]
        args = [t.data_ptr() if t is not None else 0 for t in tensors]
        args.extend(
            [
                rows,
                output_rows,
                rows // expert_tokens.numel() if masked else 1,
                round_up(output_rows, 4) if problem.use_m_major_input_scale else output_rows,
            ]
        )
        args.extend(t is not None and t.dtype == torch.int64 for t in metadata)
        types = (
            [ctypes.c_void_p] * 8
            + [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint64]
            + [ctypes.c_bool] * 3
        )
        launch_template(cfg, main_cubin, (args, types), 0)
        if split_token:
            quant_cubin = _cached_process_input_cubin(dev_idx, problem_items, tuning_items, Phase.Quantize)
            launch_template(cfg, quant_cubin, (args, types), 0)
        if staged:
            final_cubin = _cached_scale_finalizer_cubin(dev_idx, problem_items, tuning_items)
            cfg.blockDimX = tuning.finalize_tokens_per_block * 32
            cfg.gridDimX = ceil_div(rows, tuning.finalize_tokens_per_block)
            final_ptrs = (output_scales, group_scales, token_scales, *metadata)
            final_args = [t.data_ptr() if t is not None else 0 for t in final_ptrs] + args[8:]
            launch_template(cfg, final_cubin, (final_args, types[2:]), 0)
