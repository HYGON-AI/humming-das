import torch

from humming.ops.utils import _prepare_output_arg, init_humming_launcher


def register_kernel(cubin_path: str) -> tuple[int, str]:
    if torch.version.hip:
        from humming.jit.hip import register

        return register(cubin_path, "gemm")
    init_humming_launcher()
    return torch.ops.humming.register_kernel(cubin_path)


def register_process_input_kernel(cubin_path: str) -> tuple[int, str]:
    if torch.version.hip:
        from humming.jit.hip import register

        return register(cubin_path, "process_input")
    init_humming_launcher()
    return torch.ops.humming.register_process_input_kernel(cubin_path)


def get_kernel_smem_size(kernel_id: int) -> int:
    if torch.version.hip:
        from humming.jit.hip import static_smem

        return static_smem(kernel_id)
    init_humming_launcher()
    return torch.ops.humming.get_kernel_smem_size(kernel_id)


def launch_kernel(
    *,
    configs: torch.Tensor | list[int],
    inputs: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor | None = None,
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
) -> torch.Tensor:
    assert weight_scale is not None, "weight_scale is required (a lone scale also rides this slot)"
    if torch.version.hip:
        from humming.jit.hip import registered_config
        from humming.ops.gemm import humming_gemm

        meta = registered_config(configs, valid_shape_m or inputs.size(0))
        return humming_gemm(
            layer_config=meta["layer"],
            compute_config=meta["compute"],
            tuning_config=meta["tuning"],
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
            _hip_kernel_path=meta["path"],
        )
    if isinstance(configs, list):
        configs = torch.tensor(configs, dtype=torch.int64, device="cpu")

    outputs = _prepare_output_arg(inputs, outputs, inputs.dtype)
    if outputs.nelement() > 0 and locks is None:
        locks = inputs.new_empty((0,), dtype=torch.int32)
    launch_args = (
        configs,
        inputs,
        weight,
        weight_scale,
        weight_scale_2,
        input_scale,
        input_scale_2,
        zero_point,
        bias,
        outputs if outputs.nelement() > 0 else None,
        sorted_ids,
        expert_ids,
        num_tokens_padded,
        expert_layout,
        locks,
        top_k,
        valid_shape_m,
    )
    if outputs.nelement() == 0:
        return torch.ops.humming.launch_kernel.default(*launch_args)
    torch.ops.humming.launch_kernel.out(*launch_args)
    return outputs
