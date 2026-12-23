# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.

import torch

from humming.ops.bench import tops_bench
from humming.ops.gemm import humming_gemm
from humming.ops.input import process_input
from humming.ops.launcher import (
    get_kernel_smem_size,
    launch_kernel,
    register_kernel,
    register_process_input_kernel,
)
from humming.ops.weight import (
    convert_weight,
    dequant_weight,
    pack_weight,
    process_mxfp4_w4a8_weight,
    quant_weight,
    repack_weight,
    unpack_weight,
)

__all__ = [
    "register_kernel",
    "register_process_input_kernel",
    "get_kernel_smem_size",
    "launch_kernel",
    "process_input",
    "convert_weight",
    "quant_weight",
    "dequant_weight",
    "repack_weight",
    "pack_weight",
    "unpack_weight",
    "humming_gemm",
    "process_mxfp4_w4a8_weight",
    "tops_bench",
]


def __getattr__(name: str):
    if name == "hip_w4a8_gemm" and torch.version.hip:
        from humming.ops.hip_w4a8 import hip_w4a8_gemm

        return hip_w4a8_gemm
    if name in ("hip_w4a8_lut_gemm", "pack_w4a8_lut_n32", "encode_w4a8_lut_v2") and torch.version.hip:
        from humming.ops import hip_w4a8_lut

        return getattr(hip_w4a8_lut, name)
    if name == "hip_w8a8_gemm" and torch.version.hip:
        from humming.ops.hip_w8a8 import hip_w8a8_gemm

        return hip_w8a8_gemm
    if name == "hip_w4a16_gemm" and torch.version.hip:
        from humming.ops.hip_w4a16 import hip_w4a16_gemm

        return hip_w4a16_gemm
    if name == "hip_w16a16_gemm" and torch.version.hip:
        from humming.ops.hip_w16a16 import hip_w16a16_gemm

        return hip_w16a16_gemm
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
