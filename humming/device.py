# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.

from types import SimpleNamespace
from typing import Any, ClassVar

import torch

from humming.utils.device import _get_device_info_extension


def get_device_index(device: int | torch.device | None = None) -> int:
    if device is None:
        return torch.cuda.current_device()
    if isinstance(device, int):
        return device
    device = torch.device(device)
    if device.index is None:
        return torch.cuda.current_device()
    return device.index


def _device_properties(index):
    if not torch.version.hip:
        return _get_device_info_extension()._DeviceInfo(index)
    if index == -1:
        index = torch.cuda.current_device()
    p = torch.cuda.get_device_properties(index)
    l1_cache_size = getattr(p, "L1_cache_size", 0)
    return SimpleNamespace(
        index=index,
        name=p.name,
        hip_arch=p.gcnArchName.partition(":")[0],
        is_ppu=False,
        sm_version=0,
        sm_major=0,
        sm_minor=0,
        sm_count=p.multi_processor_count,
        max_threads_per_block=p.max_threads_per_block,
        max_threads_per_sm=p.max_threads_per_multi_processor,
        max_registers_per_sm=p.regs_per_multiprocessor,
        l1_cache_size=l1_cache_size,
        l1_cache_size_kb=l1_cache_size / 1024,
        l2_cache_size=p.L2_cache_size,
        l2_cache_size_mb=p.L2_cache_size / 2**20,
        default_smem_size=p.shared_memory_per_block,
        max_smem_size=p.shared_memory_per_block,
        max_smem_size_kb=p.shared_memory_per_block / 1024,
        memory_clock_khz=p.memory_clock_rate,
        sm_clock_khz=p.clock_rate,
        memory_bus_width=p.memory_bus_width,
        memory_bandwidth_gbps=2 * p.memory_clock_rate * p.memory_bus_width / 8e6,
        tensorcore_tops={},
    )


class DeviceInfo:
    __slots__ = ("_index", "_value")
    _index: int
    _value: Any
    _instances: ClassVar[dict[int, "DeviceInfo"]] = {}

    def __new__(cls, index: int | torch.device | None = None) -> "DeviceInfo":
        if isinstance(index, torch.device) and index.type != "cuda":
            raise ValueError(f"expected a CUDA device, got {index}")
        if index == -1:
            instance = super().__new__(cls)
            instance._index = -1
            instance._value = None
            return instance

        # Share one instance per device: torch.compile cannot trace the
        # extension constructor, but can read an existing instance.
        index = get_device_index(index)
        if index not in cls._instances:
            instance = super().__new__(cls)
            instance._index = index
            instance._value = _device_properties(index)
            cls._instances[index] = instance
        return cls._instances[index]

    def _get_value(self) -> Any:
        if self._index == -1 and torch.version.hip:
            return DeviceInfo(torch.cuda.current_device())._value
        if self._value is None:
            self._value = _device_properties(self._index)
        return self._value

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
        return getattr(self._get_value(), name)

    def __reduce__(self) -> tuple[type["DeviceInfo"], tuple[int]]:
        return type(self), (self._index,)

    def __repr__(self) -> str:
        return f"DeviceInfo(index={self._index})"

    def print(self) -> None:
        if torch.version.hip:
            print(self._get_value())
        else:
            self._get_value().print()

    @property
    def index(self) -> int:
        return self._get_value().index

    @property
    def name(self) -> str:
        return self._get_value().name

    @property
    def is_ppu(self) -> bool:
        return self._get_value().is_ppu

    @property
    def sm_count(self) -> int:
        return self._get_value().sm_count

    @property
    def max_threads_per_block(self) -> int:
        return self._get_value().max_threads_per_block

    @property
    def max_threads_per_sm(self) -> int:
        return self._get_value().max_threads_per_sm

    @property
    def max_registers_per_sm(self) -> int:
        return self._get_value().max_registers_per_sm

    @property
    def sm_major(self) -> int:
        return self._get_value().sm_major

    @property
    def sm_minor(self) -> int:
        return self._get_value().sm_minor

    @property
    def sm_version(self) -> int:
        return self._get_value().sm_version

    @property
    def l2_cache_size(self) -> int:
        return self._get_value().l2_cache_size

    @property
    def l2_cache_size_mb(self) -> float:
        return self._get_value().l2_cache_size_mb

    @property
    def l1_cache_size(self) -> int:
        return self._get_value().l1_cache_size

    @property
    def l1_cache_size_kb(self) -> float:
        return self._get_value().l1_cache_size_kb

    @property
    def default_smem_size(self) -> int:
        return self._get_value().default_smem_size

    @property
    def max_smem_size(self) -> int:
        return self._get_value().max_smem_size

    @property
    def max_smem_size_kb(self) -> float:
        return self._get_value().max_smem_size_kb

    @property
    def memory_clock_khz(self) -> int:
        return self._get_value().memory_clock_khz

    @property
    def memory_bus_width(self) -> int:
        return self._get_value().memory_bus_width

    @property
    def sm_clock_khz(self) -> int:
        return self._get_value().sm_clock_khz

    @property
    def memory_bandwidth_gbps(self) -> float:
        return self._get_value().memory_bandwidth_gbps

    @property
    def tensorcore_tops(self) -> dict[str, float]:
        return self._get_value().tensorcore_tops


current_device = DeviceInfo(-1)
