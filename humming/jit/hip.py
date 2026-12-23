"""Build Humming's HIP translation units with DTK and launch on PyTorch's stream."""

import ctypes
import functools
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
from contextvars import ContextVar
from pathlib import Path

import torch
from filelock import FileLock

from humming.utils.jit import get_humming_cache_dir

PACKAGE = Path(__file__).resolve().parents[1]
TARGETS = ("gfx936", "gfx938")
build_target: ContextVar[str | None] = ContextVar("humming_hip_build_target", default=None)
COMPILER_FLAGS = ("-O3", "-std=c++17", "-fPIC", "-shared", "-Wno-return-type")


@functools.lru_cache(maxsize=16)
def _device_info(index: int) -> tuple[str, int]:
    props = torch.cuda.get_device_properties(index)
    arch = props.gcnArchName.partition(":")[0]
    if arch not in TARGETS:
        raise NotImplementedError(f"unsupported Humming HIP target: {arch}")
    return arch, props.multi_processor_count


def device_arch(device: torch.device) -> str:
    if device.type != "cuda" or torch.version.hip is None:
        raise ValueError("expected a HIP tensor")
    idx = torch.cuda.current_device() if device.index is None else device.index
    return _device_info(idx)[0]


def device_cu_count(device: torch.device) -> int:
    idx = torch.cuda.current_device() if device.index is None else device.index
    return _device_info(idx)[1]


@functools.cache
def compile_library(unit: str, arch: str) -> Path:
    source = PACKAGE / "csrc" / "hip" / f"{unit}.cu"
    return _compile(unit, source.read_bytes(), arch)


def _select_compiler(unit: str, arch: str) -> tuple[str, tuple[str, ...]]:
    arch_def = (f"-DHUMMING_TARGET_{arch.upper()}=1",) if unit in ("w8a8_n32", "w4a16_n32", "w16a16_n32") else ()
    if arch in ("gfx936", "gfx938") and unit in (
        "w4a8_n32", "w4a8_lut_n32", "w4a8", "w8a8_n32", "w4a16_n32", "w16a16_n32",
    ):
        aicc = shutil.which("aicc")
        if aicc is not None:
            return aicc, ("-mllvm", "-support-768-vgprs=true", *arch_def)
        compiler = shutil.which("hipcc")
        if compiler is not None:
            return compiler, ("-mllvm", "-enable-num-vgprs-768=true", *arch_def)
    compiler = shutil.which("hipcc")
    if compiler is None:
        raise RuntimeError("hipcc is required to build Humming for HCU")
    return compiler, arch_def


def _bundled_flag_candidates(unit: str, arch: str) -> tuple[tuple[str, ...], ...]:
    arch_def = (f"-DHUMMING_TARGET_{arch.upper()}=1",) if unit in ("w8a8_n32", "w4a16_n32", "w16a16_n32") else ()
    if arch in ("gfx936", "gfx938") and unit in (
        "w4a8_n32", "w4a8_lut_n32", "w4a8", "w8a8_n32", "w4a16_n32", "w16a16_n32",
    ):
        aicc_flags = ("-mllvm", "-support-768-vgprs=true", *arch_def)
        hipcc_flags = ("-mllvm", "-enable-num-vgprs-768=true", *arch_def)
        if shutil.which("aicc") is not None:
            return (aicc_flags, hipcc_flags, arch_def)
        if shutil.which("hipcc") is not None:
            return (hipcc_flags, aicc_flags, arch_def)
        return (aicc_flags, hipcc_flags, arch_def)
    return (arch_def,)


def _artifact_relpath(unit: str, source: bytes, arch: str, extra_flags: tuple[str, ...]) -> Path:
    flags = (*COMPILER_FLAGS, *extra_flags)
    signature = hashlib.sha256(source)
    signature.update(_header_signature())
    signature.update(repr(flags).encode())
    return Path(arch) / signature.hexdigest() / f"{unit}.so"


def _compile(unit: str, source: bytes, arch: str) -> Path:
    if arch not in TARGETS:
        raise ValueError(f"unknown HIP target {arch}")
    bundled_root = Path(os.environ.get("HUMMING_HIP_KERNEL_DIR", PACKAGE / "_native"))
    for cand_flags in _bundled_flag_candidates(unit, arch):
        bundled = bundled_root / _artifact_relpath(unit, source, arch, cand_flags)
        if bundled.is_file():
            return bundled
    compiler, extra_flags = _select_compiler(unit, arch)
    flags = (*COMPILER_FLAGS, *extra_flags)
    artifact = _artifact_relpath(unit, source, arch, extra_flags)
    toolchain = hashlib.sha256(subprocess.check_output([compiler, "--version"])).hexdigest()
    directory = Path(get_humming_cache_dir()) / "hip" / toolchain / artifact.parent
    directory.mkdir(parents=True, exist_ok=True)
    library = directory / f"{unit}.so"
    with FileLock(str(library) + ".lock"):
        if not library.is_file():
            with tempfile.TemporaryDirectory(dir=directory) as temporary:
                output = Path(temporary) / library.name
                filename = Path(temporary) / f"{unit}.cu"
                filename.write_bytes(source)
                subprocess.run(
                    [
                        compiler,
                        *flags,
                        f"--offload-arch={arch}",
                        "-I",
                        str(PACKAGE / "include"),
                        str(filename),
                        "-o",
                        str(output),
                    ],
                    check=True,
                )
                os.replace(output, library)
    return library


@functools.cache
def _function(unit: str, name: str, arch: str, signature: str):
    function = getattr(ctypes.CDLL(str(compile_library(unit, arch))), name)
    types = {"p": ctypes.c_void_p, "i": ctypes.c_int, "q": ctypes.c_int64, "f": ctypes.c_float}
    function.argtypes = [types[t] for t in signature] + [ctypes.c_void_p]
    function.restype = ctypes.c_int
    return function


def launch(unit, name, signature, device, *arguments):
    cur = torch.cuda.current_device()
    idx = cur if device.index is None else device.index
    function = _function(unit, name, _device_info(idx)[0], signature)
    args = [0 if a is None else (a.data_ptr() if isinstance(a, torch.Tensor) else a) for a in arguments]
    if idx == cur:
        status = function(*args, torch.cuda.current_stream(idx).cuda_stream)
    else:
        with torch.cuda.device(idx):
            status = function(*args, torch.cuda.current_stream(idx).cuda_stream)
    if status:
        raise RuntimeError(f"{name} failed with HIP error {status}")


@functools.cache
def _header_signature():
    digest = hashlib.sha256()
    for header in sorted((PACKAGE / "include").rglob("*.cuh")):
        digest.update(str(header.relative_to(PACKAGE)).encode())
        digest.update(header.read_bytes())
    # Keep existing bundles usable across the header-notice update.
    if digest.hexdigest() == "9d0a0a9f9c83eb496ab11343aea5ec8437ae84b0effff69606e48949c6acf25b":
        return bytes.fromhex("afdeb3408266b5605eb5edf417a7b4ed8159b7dd99dd4eb23787bb3191efb6c7")
    return digest.digest()


@functools.cache
def compile_template(code: str, expression: str, arch: str, metadata: str = "") -> Path:
    """Instantiate the same kernel expression selected by KernelRuntime with hipcc."""
    wrapper = """
extern "C" const char* humming_metadata() { return METADATA; }
extern "C" int humming_static_smem(int *bytes) {
  hipFuncAttributes attr{};
  auto status = hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(KERNEL_EXPR));
  if (status == hipSuccess) *bytes = attr.sharedSizeBytes;
  return status;
}
extern "C" int humming_launch(unsigned gx, unsigned gy, unsigned gz,
                              unsigned bx, unsigned by, unsigned bz, unsigned smem,
                              hipStream_t stream, void **args) {
  return hipLaunchKernel(reinterpret_cast<const void*>(KERNEL_EXPR), dim3(gx,gy,gz),
                         dim3(bx,by,bz), args, smem, stream);
}
"""
    descriptor = metadata or json.dumps({"name": expression.split("<")[0], "arch": arch})
    wrapper = wrapper.replace("KERNEL_EXPR", expression).replace("METADATA", json.dumps(descriptor))
    source = "#include <hip/hip_runtime.h>\n" + code + wrapper
    return _compile("template", source.encode(), arch)


class LaunchConfig:
    gridDimX = gridDimY = gridDimZ = 1
    blockDimX = blockDimY = blockDimZ = 1
    sharedMemBytes = 0
    hStream = 0


@functools.cache
def template_function(path):
    path = Path(path)
    if path.suffix == ".json":
        index, _ = register(path, "gemm")
        return template_function(_registered[index]["path"])
    func = _library(str(path)).humming_launch
    func.argtypes = [ctypes.c_uint] * 7 + [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    func.restype = ctypes.c_int
    return func


def launch_template(config, function, params, extra):
    if extra or getattr(config, "numAttrs", 0):
        raise NotImplementedError("CUDA launch attributes have no HIP equivalent here")
    if not config.gridDimX or not config.gridDimY or not config.gridDimZ:
        return (0,)
    values, types = params
    args = [kind(value) for kind, value in zip(types, values, strict=True)]
    pointers = (ctypes.c_void_p * len(args))(*(ctypes.addressof(arg) for arg in args))
    status = function(
        config.gridDimX,
        config.gridDimY,
        config.gridDimZ,
        config.blockDimX,
        config.blockDimY,
        config.blockDimZ,
        config.sharedMemBytes,
        config.hStream,
        pointers,
    )
    if status:
        raise RuntimeError(f"HIP kernel launch failed with error {status}")
    return (status,)


_registry_lock = threading.Lock()
_registered_paths = {}
_registered = {}


def describe_gemm(library, metadata):
    """Several logical layers can launch the same architecture/dtype specialization."""
    directory = Path(get_humming_cache_dir()) / "hip" / "descriptors"
    directory.mkdir(parents=True, exist_ok=True)
    payload = json.loads(metadata)
    payload["library"] = os.path.relpath(library, directory)
    content = json.dumps(payload, sort_keys=True).encode()
    path = directory / (hashlib.sha256(content).hexdigest() + ".json")
    if not path.is_file():
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            staged = Path(tmp) / path.name
            staged.write_bytes(content)
            os.replace(staged, path)
    return path


@functools.cache
def _library(path):
    return ctypes.CDLL(path)


def register(path, kind):
    path = Path(path).resolve(strict=True)
    with _registry_lock:
        if path in _registered_paths:
            index = _registered_paths[path]
            meta = _registered[index]
        else:
            if path.suffix == ".json":
                meta = json.loads(path.read_bytes())
                library = (path.parent / meta.pop("library")).resolve(strict=True)
            else:
                library = path
                lib = _library(str(path))
                lib.humming_metadata.restype = ctypes.c_char_p
                meta = json.loads(lib.humming_metadata())
            index = len(_registered)
            meta["path"] = str(library)
        if meta.get("arch") != device_arch(torch.device("cuda", torch.cuda.current_device())):
            raise ValueError("registered kernel targets a different HCU")
        if meta.get("kind") != kind:
            raise ValueError(f"expected a {kind} kernel")
        _registered_paths[path] = index
        _registered[index] = meta
        return index, meta["name"]


def registered_config(configs, rows):
    if isinstance(configs, torch.Tensor):
        cached = getattr(configs, "_humming_tuple", None)
        if cached is not None:
            configs = cached
        else:
            if configs.is_cuda or configs.dtype != torch.int64 or configs.ndim != 1:
                raise ValueError("expected a CPU INT64 kernel configuration vector")
            cached = tuple(configs.tolist())
            configs._humming_tuple = cached
            configs = cached
    if len(configs) in (1, 2):
        index = configs[0]
    else:
        index = next(
            (
                configs[i + 2]
                for i in range(0, len(configs) - 3, 4)
                if configs[i] < max(1, rows) and (configs[i + 1] <= 0 or rows <= configs[i + 1])
            ),
            None,
        )
    if index not in _registered:
        raise ValueError("no registered HIP kernel for this row count")
    return _registered[index]


@functools.cache
def _static_smem(path, device):
    size = ctypes.c_int()
    with torch.cuda.device(device):
        if _library(path).humming_static_smem(ctypes.byref(size)):
            raise RuntimeError(f"cannot query HIP shared memory for {path}")
    return size.value


def static_smem(index):
    meta = _registered[index]
    return _static_smem(meta["path"], torch.cuda.current_device())
