# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.

"""Build native artifacts shipped in Humming wheels."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from torch.utils.cpp_extension import include_paths

import humming.utils.jit as jit_utils
from humming.utils.cubin import build_cubin_patcher
from humming.utils.cuda import get_cuda_library_path
from humming.utils.device import build_device_info_extension
from humming.utils.nvrtc import build_nvrtc_compile_binary

ROOT = Path(__file__).resolve().parents[1]
TARGET_TORCH_VERSION = "0x020B000000000000"


def _architecture() -> str:
    arch = jit_utils.get_native_arch()
    if arch is None:
        raise RuntimeError("Unsupported architecture")
    return arch


def _find_cuda_include() -> Path:
    candidates: list[Path] = []
    for variable in ("CUDA_HOME", "CUDA_PATH"):
        if value := os.environ.get(variable):
            candidates.append(Path(value) / "include")
    candidates.extend(Path(entry) / "nvidia" / "cuda_runtime" / "include" for entry in sys.path if entry)
    candidates.extend(Path(entry) / "nvidia" / "cu13" / "include" for entry in sys.path if entry)
    for candidate in candidates:
        if (candidate / "cuda.h").is_file():
            return candidate.resolve()
    raise RuntimeError("CUDA headers were not found; install nvidia-cuda-runtime-cu12 or set CUDA_HOME")


def _torch_library(name: str) -> Path:
    library = Path(torch.__file__).resolve().parent / "lib" / name
    if not library.is_file():
        raise RuntimeError(f"{name} is required; build with a CUDA-enabled torch wheel")
    return library


def _run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def _build_cuda_stub(output_dir: Path) -> None:
    empty_source = output_dir / "empty.c"
    cuda_stub = output_dir / "libcuda.so"
    empty_source.write_text("void humming_cuda_stub(void) {}\n")
    _run(["cc", "-shared", str(empty_source), "-Wl,-soname,libcuda.so.1", "-o", str(cuda_stub)])


def build_launcher(output: Path, compiler: str, cuda_library_dir: Path) -> None:
    cuda_include = _find_cuda_include()
    if jit_utils.IS_WINDOWS:
        jit_utils.build_msvc_native(
            ROOT / "humming/csrc/launcher/launcher.cpp",
            output,
            compiler,
            include_paths=[*include_paths(), str(cuda_include)],
            defines=["USE_TORCH_STABLE_API=1", f"TORCH_TARGET_VERSION={TARGET_TORCH_VERSION}"],
            link_args=[
                str(cuda_library_dir / "cuda.lib"),
                str(_torch_library("torch_cpu.lib")),
                str(_torch_library("torch_cuda.lib")),
                "delayimp.lib",
                "/DELAYLOAD:nvcuda.dll",
            ],
        )
        return
    torch_cpu = _torch_library("libtorch_cpu.so")
    torch_cuda = _torch_library("libtorch_cuda.so")

    command = [
        compiler,
        "-std=c++17",
        "-O3",
        "-fPIC",
        "-shared",
        "-DUSE_TORCH_STABLE_API=1",
        f"-DTORCH_TARGET_VERSION={TARGET_TORCH_VERSION}",
        str(ROOT / "humming/csrc/launcher/launcher.cpp"),
        "-o",
        str(output),
    ]
    command.extend(f"-I{path}" for path in include_paths())
    command.extend((f"-I{cuda_include}", f"-L{cuda_library_dir}"))
    command.extend(
        (
            "-Wl,--no-as-needed",
            "-lcuda",
            str(torch_cpu),
            str(torch_cuda),
            "-Wl,-rpath,$ORIGIN/../../../torch/lib",
            "-Wl,--as-needed",
        )
    )
    _run(command)

    print(f"Built {output} for {_architecture()} with torch {torch.__version__}")


def build_hip(output_dir: str | Path | None, targets: tuple[str, ...]) -> Path:
    """Ahead-of-time build of the native GEMM and representative JIT specializations."""
    from humming import dtypes
    from humming.config import ProcessInputQuantizationPhase
    from humming.jit.hip import TARGETS, build_target, compile_library
    from humming.kernel.convert_weight import ConvertWeightKernel
    from humming.kernel.dequant_weight import DequantKernel
    from humming.kernel.pack_weight import PackWeightKernel
    from humming.kernel.process_input import ProcessInputKernel, ProcessInputScaleKernel
    from humming.kernel.process_mxfp4 import ProcessMxfp4W4A8Kernel
    from humming.kernel.quant_weight import QuantWeightKernel
    from humming.kernel.repack_weight import RepackWeightKernel
    from humming.kernel.unpack_weight import UnpackWeightKernel
    from humming.ops.hip_gemm import compile_mixed

    dest = Path(output_dir).resolve() if output_dir else ROOT / "humming" / "_native"
    for arch in targets or TARGETS:
        token = build_target.set(arch)
        try:
            artifacts = [
                compile_library(unit, arch)
                for unit in (
                    "w4a8",
                    "w4a8_n32",
                    "w4a8_lut_n32",
                    "w8a8_n32",
                    "w4a16_n32",
                    "w16a16_n32",
                    "panel_gemm",
                    "mxfp8",
                    "tops",
                )
            ]
            kernels = [
                DequantKernel(),
                ProcessMxfp4W4A8Kernel(),
                PackWeightKernel(num_bits=4),
                UnpackWeightKernel(num_bits=4),
                PackWeightKernel(num_bits=8),
                UnpackWeightKernel(num_bits=8),
                RepackWeightKernel(weight_bits=4, activation_bits=8, is_weight_packed=True),
                ConvertWeightKernel(source_dtype=dtypes.uint4, target_dtype=dtypes.float4e0m3),
                QuantWeightKernel(
                    source_dtype=dtypes.bfloat16,
                    target_dtype=dtypes.uint4,
                    group_size=32,
                    has_scale=True,
                    use_e8m0_scale=False,
                ),
                QuantWeightKernel(
                    source_dtype=dtypes.bfloat16,
                    target_dtype=dtypes.float8e4m3,
                    group_size=32,
                    has_scale=True,
                    use_e8m0_scale=True,
                ),
            ]
            for dtype in ("int8", "float8e4m3", "float8e5m2", "float4e2m1", "float4e0m3", "float8e3m4"):
                kernels.append(
                    ProcessInputKernel(
                        input_dtype=dtypes.bfloat16,
                        hidden_size=256,
                        quant_mode="dynamic_token",
                        quant_dtype=dtype,
                        threads_per_task=32,
                        values_per_thread=8,
                    )
                )
            for a, b in [
                (dtypes.float16, dtypes.uint4),
                (dtypes.bfloat16, dtypes.uint4),
                (dtypes.float8e4m3, dtypes.float4e2m1),
                (dtypes.float8e5m2, dtypes.float8e5m2),
                (dtypes.float8e4m3, dtypes.float8e4m3),
                (dtypes.float8e4m3, dtypes.float8e5m2),
                (dtypes.float8e5m2, dtypes.float8e4m3),
                (dtypes.float8e5m2, dtypes.float4e0m3),
                (dtypes.int8, dtypes.float4e2m1),
                (dtypes.int8, dtypes.float4e0m3),
                (dtypes.float4e2m1, dtypes.float4e2m1),
                (dtypes.float8e3m4, dtypes.uint4),
                (dtypes.float4e0m3, dtypes.uint2),
                (dtypes.int8, dtypes.uint8),
                (dtypes.int4, dtypes.uint3),
            ]:
                artifacts.append(
                    compile_mixed(a, b, dtypes.float32, dtypes.bfloat16, 0, False, arch, a.is_integer_type)
                )
            if arch == "gfx938":
                # Representative native FP8 panels. Other widths and scale types are JIT specializations.
                for weight, encoding in ((dtypes.float8e4m3, 0), (dtypes.uint4, 0), (dtypes.float4e2m1, 3)):
                    for mode, width in ((0, 64), (1, 16), (2, 64), (3, 16)):
                        artifacts.append(
                            compile_mixed(
                                dtypes.float8e4m3, weight, dtypes.float32, dtypes.bfloat16, mode, False, arch,
                                block_n=width, scale_encoding=encoding, fp8_panel=True,
                            )
                        )
                for quant_mode in ("dynamic_token", "dynamic_group"):
                    kernels.append(
                        ProcessInputKernel(
                            input_dtype=dtypes.bfloat16, hidden_size=2048, quant_dtype=dtypes.float8e4m3,
                            quant_mode=quant_mode, quant_group_size=128, layout="grouped_mask",
                            activation_type="binary_split", activation_impl="(a / (1.0f + expf(-a))) * b",
                            threads_per_task=256, values_per_thread=8,
                        )
                    )
            # Small-M heuristics and explicit tile overrides share the same ABI across HCU targets.
            for weight in (dtypes.uint4, dtypes.float4e2m1):
                artifacts.append(
                    compile_mixed(
                        dtypes.int8, weight, dtypes.float32, dtypes.bfloat16, 0, False, arch,
                        integer_mmac=True, block_n=16,
                    )
                )
            for mode, wide in ((1, False), (1, True), (2, False), (2, True), (3, False)):
                artifacts.append(
                    compile_mixed(
                        dtypes.float8e4m3,
                        dtypes.float4e2m1,
                        dtypes.float32,
                        dtypes.bfloat16,
                        mode,
                        wide,
                        arch,
                    )
                )
            for a, b, scale, out, integer, half, encoding in [
                (dtypes.int8, dtypes.uint4, dtypes.float32, dtypes.bfloat16, True, False, 1),
                (dtypes.int8, dtypes.float4e2m1, dtypes.float32, dtypes.bfloat16, True, False, 2),
                (dtypes.float8e4m3, dtypes.float4e2m1, dtypes.float8e8m0, dtypes.bfloat16, False, False, 2),
                (dtypes.float8e4m3, dtypes.float8e4m3, dtypes.float8e8m0, dtypes.bfloat16, False, False, 3),
                (dtypes.float16, dtypes.uint4, dtypes.float32, dtypes.float16, False, True, 0),
            ]:
                artifacts.append(
                    compile_mixed(
                        a, b, scale, out, 0, False, arch, integer, half_accum=half, scale_encoding=encoding
                    )
                )
            for phase in (
                ProcessInputQuantizationPhase.CollectAbsmax,
                ProcessInputQuantizationPhase.Quantize,
            ):
                kernels.append(
                    ProcessInputKernel(
                        input_dtype=dtypes.float32,
                        hidden_size=8202,
                        quant_mode="dynamic_token",
                        quant_dtype="int8",
                        use_tile_partition=True,
                        threads_per_task=1024,
                        values_per_thread=2,
                        quantization_phase=phase,
                    )
                )
            kernels.append(
                ProcessInputScaleKernel(
                    input_dtype=dtypes.bfloat16,
                    hidden_size=32800,
                    quant_mode="dynamic_group_token",
                    quant_dtype="float4e2m1",
                    quant_group_size=16,
                    group_scale_dtype="float8e4m3",
                    use_tile_partition=True,
                    threads_per_task=1024,
                    values_per_thread=16,
                )
            )
            artifacts.extend(kernel.kernel_filename for kernel in kernels)
            for path in artifacts:
                target = dest / arch / path.parent.name / path.name
                target.parent.mkdir(exist_ok=True, parents=True)
                if path.resolve() != target.resolve():
                    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
                        staged = Path(temporary) / path.name
                        shutil.copy2(path, staged)
                        os.replace(staged, target)
            print(f"{arch}: built {len(artifacts)} HIP libraries in {dest / arch}", flush=True)
        finally:
            build_target.reset(token)
    return dest


def build_tune_configs(output_root: str | Path | None = None) -> dict:
    """Compile HCU base/ + models/ tuning configs into Default Pool and Manifest."""
    from humming.tune.hcu_config import build_defaults_and_manifest

    src_cfg = ROOT / "humming" / "tune" / "configs"
    dest_cfg = Path(output_root).resolve() if output_root is not None else src_cfg
    built = build_defaults_and_manifest(src_cfg, write=(output_root is not None), output_root=dest_cfg)
    if not built["ok"]:
        details = "; ".join([*built["errors"], *(str(c) for c in built["conflicts"])])
        raise RuntimeError(f"HCU tuning config compilation failed: {details}")
    return built


def build_native(output_dir: str | Path | None = None, hip_targets: tuple[str, ...] = ()) -> Path:
    build_tune_configs(output_root=None)
    if torch.version.hip:
        return build_hip(output_dir, hip_targets)
    if hip_targets:
        raise ValueError("HIP targets require a DTK/PyTorch HIP build environment")
    compiler = jit_utils.get_cpp_compiler()
    native_dir = (
        Path(output_dir).resolve()
        if output_dir is not None
        else ROOT / "humming" / "_native" / _architecture()
    )
    native_dir.mkdir(parents=True, exist_ok=True)
    launcher_name = jit_utils.get_native_artifact_name("launcher")
    device_info_name = jit_utils.get_native_artifact_name("device_info")
    cubin_patcher_name = jit_utils.get_native_artifact_name("cubin_patcher")
    nvrtc_compile_name = jit_utils.get_native_artifact_name("nvrtc_compile")
    with tempfile.TemporaryDirectory(prefix="humming-link-") as temporary_dir:
        if jit_utils.IS_WINDOWS:
            cuda_library_dir = get_cuda_library_path("cuda.lib").parent
        else:
            cuda_library_dir = Path(temporary_dir)
            _build_cuda_stub(cuda_library_dir)
        build_launcher(native_dir / launcher_name, compiler, cuda_library_dir)
        build_device_info_extension(native_dir / device_info_name, compiler, cuda_library_dir)
    build_cubin_patcher(native_dir / cubin_patcher_name, compiler=compiler)
    build_nvrtc_compile_binary(native_dir / nvrtc_compile_name, compiler=compiler)
    jit_utils.write_precompiled_artifact_manifest(
        native_dir,
        {
            launcher_name: ROOT / "humming/csrc/launcher",
            cubin_patcher_name: ROOT / "humming/csrc/patch_cubin.cpp",
            nvrtc_compile_name: ROOT / "humming/csrc/nvrtc_compile.cpp",
            device_info_name: ROOT / "humming/csrc/device_info.cpp",
        },
    )
    return native_dir
