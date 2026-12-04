# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.

import torch
import triton

from humming import dtypes
from humming.device import current_device
from humming.kernel.tops_bench import TopsBenchKernel


def tops_bench(dtype: str, mma_type: str | None = None, use_f16_accum: bool = False) -> float:
    if torch.version.hip:
        from humming.jit.hip import device_arch, launch

        device = torch.device("cuda", torch.cuda.current_device())
        arch = device_arch(device)
        native = ["int8", "float16", "bfloat16"]
        if arch == "gfx938":
            native.extend(("float8e4m3", "float8e5m2"))
        if dtype not in native or mma_type not in (None, "mmac", "mma") or use_f16_accum:
            raise ValueError(
                f"{arch} supports native MMAC benchmarks for {', '.join(native)} with 32-bit accumulation"
            )
        tiles_k = 32 if dtype in ("int8", "float8e4m3", "float8e5m2") else 16
        blocks = torch.cuda.get_device_properties(device).multi_processor_count * 8
        repeat = 4096
        output = torch.empty(blocks * 4, dtype=torch.float32, device=device)

        def run():
            launch("tops", "humming_tops", "piii", device, output, native.index(dtype), blocks, repeat)

        run()
        ms = triton.testing.do_bench(run, warmup=25, rep=100)
        return blocks * 4 * repeat * (2 * 16 * 16 * tiles_k) / ms / 1e9
    if mma_type is None:
        mma_type = "wgmma" if current_device.sm_major == 9 else "mma"

    if mma_type == "mma":
        mma_shape_m = 8 if current_device.sm_version == 75 and dtype != "float16" else 16
        mma_shape_n = 16 if current_device.is_ppu else 8
        mma_k_bits = 128 if current_device.sm_version == 75 else 256
        dtype_bits = dtypes.DataType.from_str(dtype).num_bits
        mma_shape_k = mma_k_bits // dtype_bits
    else:
        mma_shape_m = 256
        mma_shape_n = 64
        mma_shape_k = 256 // dtypes.DataType.from_str(dtype).num_bits

    if "float" in dtype:
        out_dtype = "float32"
    else:
        out_dtype = "int32"

    if use_f16_accum:
        assert dtype in ["float16", "float8e4m3", "float8e5m2"]
        out_dtype = "float16"

    kernel = TopsBenchKernel(
        mma_type=mma_type,
        mma_shape_m=mma_shape_m,
        mma_shape_n=mma_shape_n,
        mma_shape_k=mma_shape_k,
        ab_dtype=dtype,
        cd_dtype=out_dtype,
        repeat_count=65536,
        unroll_count=64,
    )

    ops_per_call = kernel.ops_per_call
    t = triton.testing.do_bench(kernel, warmup=100, rep=1000)
    return 65536 * ops_per_call / t / 1e9
