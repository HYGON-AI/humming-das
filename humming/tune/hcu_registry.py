# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Extensible registries for HCU hardware targets, operator families, schedules, and adapters.

Provides the single source of truth for:
- ``TargetRegistry``: hardware architecture specs, CU counts, ISA features, and Roofline peaks.
- ``FamilyRegistry``: operator family ABI versions, schedule lifecycle (EXPERIMENTAL / ACTIVE /
  DEPRECATED / REMOVED + permanent tombstones), AOT legality checks, and capability classification.
- ``AdapterRegistry``: orthogonal Model, Framework, and Quantization adapters.
- ``introspect_capabilities``: machine-readable ``humming-tune capabilities --json`` contract
  consumed by ``.agent/skills/humming-autotune/`` so documentation never rots.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace as _dc_replace
from types import MappingProxyType
from typing import Any, Union

CAPABILITIES_API_VERSION = 1

ENV_VAR_SPECS: tuple[dict[str, str], ...] = (
    {
        "name": "HUMMING_TUNE_MODEL",
        "default": "",
        "purpose": "Explicit production model selector '<model>[@<variant>]' (e.g. 'step5' or 'step5@skew').",
    },
    {
        "name": "HUMMING_TUNE_CONFIG",
        "default": "",
        "purpose": "External model config (meta.kind='model') or sparse hotfix patch (meta.kind='patch') path/dir.",
    },
    {
        "name": "HUMMING_TUNE_STRICT",
        "default": "0",
        "purpose": "Strict runtime compatibility, ABI isolation, and external zero-hit enforcement (0 or 1).",
    },
    {
        "name": "HUMMING_RECORD_SHAPES",
        "default": "",
        "purpose": "Zero-intrusion, rank-sharded, HIP-Graph-safe workload trace recording output directory.",
    },
)


@dataclass(frozen=True, slots=True)
class TargetSpec:
    """Hardware architecture capability and Roofline specification."""

    arch: str
    supported_num_cu: tuple[int, ...]
    default_num_cu: int
    wave_size: int = 64
    max_smem_bytes: int = 64 * 1024
    l2_cache_mb: float = 8.0
    hbm_bandwidth_gbps: float = 1843.2
    sustained_hbm_gbps: float = 1450.0
    mmac_tops: Mapping[str, float] = field(default_factory=dict)
    features: frozenset[str] = field(default_factory=frozenset)
    description: str = ""


@dataclass(frozen=True, slots=True)
class ScheduleLifecycle:
    """Lifecycle metadata for a permanent, never-reassigned schedule ID within a family."""

    schedule_id: int
    name: str
    status: str = "ACTIVE"  # EXPERIMENTAL | ACTIVE | DEPRECATED | REMOVED
    family_abi: int = 1
    introduced_in: str = "1.0"
    deprecated_in: str = ""
    removed_in: str = ""
    replacement: str = ""
    reason: str = ""


LegalityValidator = Callable[..., list[str]]
ScheduleResolver = Callable[[Union[int, str]], tuple[int, str]]


@dataclass(frozen=True, slots=True)
class FamilySpec:
    """Operator family capability, ABI, and lifecycle contract."""

    name: str
    current_abi: int
    supported_modes: tuple[str, ...]
    required_features: frozenset[str]
    allowed_out_dtypes: tuple[str, ...]
    source_files: tuple[str, ...]
    elem_weight_bytes: float
    elem_act_bytes: float
    peak_tops_key: str
    supports_bias: bool = False
    supports_zero_point: bool = False
    resolve_schedule_fn: ScheduleResolver | None = None
    validate_entry_fn: LegalityValidator | None = None
    lifecycle_overrides: Mapping[int, ScheduleLifecycle] = field(
        default_factory=lambda: MappingProxyType({})
    )
    tombstones: Mapping[int, ScheduleLifecycle] = field(
        default_factory=lambda: MappingProxyType({})
    )
    description: str = ""


class TargetRegistry:
    """Registry of supported HCU/GPU targets."""

    def __init__(self) -> None:
        self._targets: dict[str, TargetSpec] = {}

    def register(self, spec: TargetSpec, *, replace: bool = False) -> None:
        key = spec.arch.strip().lower()
        if not key:
            raise ValueError("TargetSpec.arch cannot be empty")
        if key in self._targets and not replace:
            raise ValueError(f"target {key!r} is already registered")
        self._targets[key] = spec

    def unregister(self, arch: str) -> None:
        self._targets.pop(arch.strip().lower(), None)

    def get(self, arch: str) -> TargetSpec | None:
        return self._targets.get(arch.strip().lower())

    def require(self, arch: str) -> TargetSpec:
        spec = self.get(arch)
        if spec is None:
            avail = ", ".join(sorted(self._targets.keys()))
            raise KeyError(f"unsupported target arch {arch!r} (registered: {avail})")
        return spec

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._targets.keys()))

    def all(self) -> list[TargetSpec]:
        return [self._targets[k] for k in sorted(self._targets.keys())]


class FamilyRegistry:
    """Registry of tunable GEMM / Grouped GEMM operator families."""

    def __init__(self) -> None:
        self._families: dict[str, FamilySpec] = {}
        self._order: list[str] = []

    def register(self, spec: FamilySpec, *, replace: bool = False) -> None:
        key = spec.name.strip().lower()
        if not key:
            raise ValueError("FamilySpec.name cannot be empty")
        if key in self._families and not replace:
            raise ValueError(f"operator family {key!r} is already registered")
        old_tombstones = dict(self._families[key].tombstones) if key in self._families else {}
        if old_tombstones:
            merged_tb = dict(old_tombstones)
            for t_sid, tb in spec.tombstones.items():
                if t_sid in merged_tb and merged_tb[t_sid].name != tb.name:
                    raise ValueError(
                        f"family {key!r} cannot rename historical tombstone id={t_sid} "
                        f"({merged_tb[t_sid].name!r} -> {tb.name!r})"
                    )
                merged_tb[t_sid] = tb
            spec = _dc_replace(spec, tombstones=MappingProxyType(merged_tb))
        # Guard against tombstone reassignment (including historical tombstones across replace=True)
        overlap = set(spec.tombstones.keys()) & {
            sid for sid, lc in spec.lifecycle_overrides.items() if lc.status != "REMOVED"
        }
        if overlap:
            raise ValueError(f"family {key!r} reuses tombstoned schedule IDs: {sorted(overlap)}")
        self._families[key] = spec
        if key not in self._order:
            self._order.append(key)

    def unregister(self, name: str) -> None:
        key = name.strip().lower()
        self._families.pop(key, None)
        if key in self._order:
            self._order.remove(key)

    def get(self, name: str) -> FamilySpec | None:
        return self._families.get(name.strip().lower())

    def require(self, name: str) -> FamilySpec:
        spec = self.get(name)
        if spec is None:
            avail = ", ".join(self._order)
            raise KeyError(f"unknown operator family {name!r} (registered: {avail})")
        return spec

    def names(self) -> tuple[str, ...]:
        return tuple(self._order)

    def all(self) -> list[FamilySpec]:
        return [self._families[k] for k in self._order]


class AdapterRegistry:
    """Orthogonal registry for Model, Framework, and Quantization adapters."""

    def __init__(self) -> None:
        self.model_adapters: dict[str, Callable[..., Any]] = {}
        self.framework_adapters: dict[str, dict[str, Any]] = {}
        self.quant_adapters: dict[str, Callable[..., Any]] = {}

    def register_model_adapter(self, name: str, fn: Callable[..., Any], *, replace: bool = True) -> None:
        key = name.strip().lower()
        if key in self.model_adapters and not replace:
            raise ValueError(f"model adapter {key!r} already registered")
        self.model_adapters[key] = fn

    def register_framework_adapter(self, name: str, spec: dict[str, Any], *, replace: bool = True) -> None:
        key = name.strip().lower()
        if key in self.framework_adapters and not replace:
            raise ValueError(f"framework adapter {key!r} already registered")
        self.framework_adapters[key] = dict(spec)

    def register_quant_adapter(self, name: str, fn: Callable[..., Any], *, replace: bool = True) -> None:
        key = name.strip().lower()
        if key in self.quant_adapters and not replace:
            raise ValueError(f"quant adapter {key!r} already registered")
        self.quant_adapters[key] = fn


TARGET_REGISTRY = TargetRegistry()
FAMILY_REGISTRY = FamilyRegistry()
ADAPTER_REGISTRY = AdapterRegistry()


def _register_builtin_targets() -> None:
    TARGET_REGISTRY.register(
        TargetSpec(
            arch="gfx936",
            supported_num_cu=(80, 56, 64),
            default_num_cu=80,
            wave_size=64,
            max_smem_bytes=64 * 1024,
            l2_cache_mb=8.0,
            hbm_bandwidth_gbps=1843.2,
            sustained_hbm_gbps=1420.0,
            mmac_tops=MappingProxyType({
                "int4": 1769.4,
                "int8": 884.7,
                "bfloat16": 442.4,
                "float16": 442.4,
            }),
            features=frozenset({"int4_mmac", "int8_mmac", "bf16_mmac", "fp16_mmac", "grouped_strided_w8a8"}),
            description="Hygon gfx936 HCU (default 80 CU, 8 MB L2)",
        ),
        replace=True,
    )
    TARGET_REGISTRY.register(
        TargetSpec(
            arch="gfx938",
            supported_num_cu=(64,),
            default_num_cu=64,
            wave_size=64,
            max_smem_bytes=64 * 1024,
            l2_cache_mb=32.0,
            hbm_bandwidth_gbps=1843.2,
            sustained_hbm_gbps=1480.0,
            mmac_tops=MappingProxyType({
                "int4": 1415.6,
                "int8": 707.8,
                "fp8": 707.8,
                "bfloat16": 353.9,
                "float16": 353.9,
            }),
            features=frozenset({"int4_mmac", "int8_mmac", "fp8_mmac", "bf16_mmac", "fp16_mmac"}),
            description="Hygon gfx938 HCU (64 CU, 32 MB L2, native FP8 MMAC)",
        ),
        replace=True,
    )


def _register_builtin_families() -> None:
    FAMILY_REGISTRY.register(
        FamilySpec(
            name="w4a8_int8",
            current_abi=1,
            supported_modes=("dense", "grouped_masked", "grouped_contiguous", "indexed"),
            required_features=frozenset({"int4_mmac", "int8_mmac"}),
            allowed_out_dtypes=("bfloat16", "float16"),
            source_files=("csrc/hip/w4a8_n32.cu", "include/humming/mma/hip/mmac.cuh"),
            elem_weight_bytes=0.5,
            elem_act_bytes=1.0,
            peak_tops_key="int8",
            description="INT8 activation x INT4 weight N32 MMAC GEMM / Grouped GEMM",
        ),
        replace=True,
    )
    FAMILY_REGISTRY.register(
        FamilySpec(
            name="w8a8_int8",
            current_abi=1,
            supported_modes=("dense", "grouped_masked", "grouped_contiguous", "indexed", "grouped_strided"),
            required_features=frozenset({"int8_mmac"}),
            allowed_out_dtypes=("bfloat16", "float16"),
            source_files=("csrc/hip/w8a8_n32.cu", "include/humming/mma/hip/mmac.cuh"),
            elem_weight_bytes=1.0,
            elem_act_bytes=1.0,
            peak_tops_key="int8",
            description="INT8 activation x INT8 weight N32 MMAC GEMM / Grouped GEMM",
        ),
        replace=True,
    )
    FAMILY_REGISTRY.register(
        FamilySpec(
            name="w8a8_fp8",
            current_abi=1,
            supported_modes=("dense", "grouped_masked", "grouped_contiguous", "indexed"),
            required_features=frozenset({"fp8_mmac"}),
            allowed_out_dtypes=("bfloat16", "float16"),
            source_files=("csrc/hip/w8a8_n32.cu", "include/humming/mma/hip/mmac.cuh"),
            elem_weight_bytes=1.0,
            elem_act_bytes=1.0,
            peak_tops_key="fp8",
            description="Native FP8 E4M3/E5M2 N32 MMAC GEMM / Grouped GEMM",
        ),
        replace=True,
    )
    FAMILY_REGISTRY.register(
        FamilySpec(
            name="w4a16_bf16",
            current_abi=1,
            supported_modes=("dense", "grouped_masked", "grouped_contiguous", "indexed"),
            required_features=frozenset({"bf16_mmac"}),
            allowed_out_dtypes=("bfloat16", "float16"),
            source_files=("csrc/hip/w4a16_n32.cu", "include/humming/mma/hip/mmac.cuh"),
            elem_weight_bytes=0.5,
            elem_act_bytes=2.0,
            peak_tops_key="bfloat16",
            description="BF16/FP16 activation x INT4 weight N32 dequant-MMAC GEMM / Grouped GEMM",
        ),
        replace=True,
    )
    FAMILY_REGISTRY.register(
        FamilySpec(
            name="w16a16",
            current_abi=1,
            supported_modes=("dense", "grouped_masked", "grouped_contiguous", "indexed", "grouped_strided", "batched"),
            required_features=frozenset({"bf16_mmac"}),
            allowed_out_dtypes=("bfloat16", "float16", "float32"),
            source_files=("csrc/hip/w16a16_n32.cu", "include/humming/mma/hip/mmac.cuh"),
            elem_weight_bytes=2.0,
            elem_act_bytes=2.0,
            peak_tops_key="bfloat16",
            supports_bias=False,
            description="Pure BF16/FP16 K32 N32 MMAC GEMM / Grouped GEMM",
        ),
        replace=True,
    )


def _register_builtin_adapters() -> None:
    ADAPTER_REGISTRY.register_framework_adapter(
        "vllm",
        {
            "fuse_qkv": True,
            "fuse_gate_up": True,
            "kv_replication_when_tp_gt_kv_heads": True,
            "moe_prefill_mode": "grouped_contiguous",
            "moe_decode_mode": "grouped_masked",
        },
    )
    ADAPTER_REGISTRY.register_framework_adapter(
        "sglang",
        {
            "fuse_qkv": True,
            "fuse_gate_up": True,
            "kv_replication_when_tp_gt_kv_heads": True,
            "moe_prefill_mode": "grouped_contiguous",
            "moe_decode_mode": "grouped_masked",
        },
    )


_register_builtin_targets()
_register_builtin_families()
_register_builtin_adapters()


def family_supported_on_target(family_name: str, arch: str) -> tuple[bool, list[str]]:
    """Feature-based compatibility check between a FamilySpec and a TargetSpec."""
    t_spec = TARGET_REGISTRY.get(arch)
    if t_spec is None:
        return False, [f"unregistered target arch {arch!r}"]
    f_spec = FAMILY_REGISTRY.get(family_name)
    if f_spec is None:
        return False, [f"unregistered operator family {family_name!r}"]
    missing = sorted(f_spec.required_features - t_spec.features)
    if missing:
        return False, [f"family {family_name} requires hardware features {missing} missing on {arch}"]
    return True, []


def get_schedule_lifecycle(family_name: str, schedule_id: int, schedule_name: str = "") -> ScheduleLifecycle:
    """Return lifecycle status for ``(family, schedule_id)`` (tombstones take precedence)."""
    f_spec = FAMILY_REGISTRY.require(family_name)
    if schedule_id in f_spec.tombstones:
        return f_spec.tombstones[schedule_id]
    if schedule_id in f_spec.lifecycle_overrides:
        return f_spec.lifecycle_overrides[schedule_id]
    return ScheduleLifecycle(
        schedule_id=int(schedule_id),
        name=schedule_name or str(schedule_id),
        status="ACTIVE",
        family_abi=f_spec.current_abi,
    )


def introspect_capabilities(
    *,
    target_filter: str | None = None,
    family_filter: str | None = None,
    subcommands: list[str] | None = None,
) -> dict[str, Any]:
    """Build machine-readable ``humming-tune capabilities --json`` output."""
    from humming.tune.hcu_config import SCHEDULE_VERSION, SCHEMA_VERSION, _enumerate_family_schedules

    arch_only = target_filter.split("_", 1)[0].lower() if target_filter else None
    targets_out: list[dict[str, Any]] = []
    for t in TARGET_REGISTRY.all():
        if arch_only and t.arch != arch_only:
            continue
        targets_out.append({
            "arch": t.arch,
            "default_num_cu": t.default_num_cu,
            "supported_num_cu": list(t.supported_num_cu),
            "wave_size": t.wave_size,
            "max_smem_bytes": t.max_smem_bytes,
            "l2_cache_mb": t.l2_cache_mb,
            "hbm_bandwidth_gbps": t.hbm_bandwidth_gbps,
            "sustained_hbm_gbps": t.sustained_hbm_gbps,
            "mmac_tops": dict(t.mmac_tops),
            "features": sorted(t.features),
            "description": t.description,
        })

    families_out: list[dict[str, Any]] = []
    for f in FAMILY_REGISTRY.all():
        if family_filter and f.name != family_filter.strip().lower():
            continue
        compatible_targets = [
            t.arch for t in TARGET_REGISTRY.all() if family_supported_on_target(f.name, t.arch)[0]
        ]
        if arch_only and arch_only not in compatible_targets:
            continue
        families_out.append({
            "family": f.name,
            "current_abi": f.current_abi,
            "supported_modes": list(f.supported_modes),
            "compatible_targets": compatible_targets,
            "required_features": sorted(f.required_features),
            "allowed_out_dtypes": list(f.allowed_out_dtypes),
            "supports_bias": f.supports_bias,
            "supports_zero_point": f.supports_zero_point,
            "schedules": _enumerate_family_schedules(f.name),
            "tombstoned_schedule_ids": sorted(f.tombstones.keys()),
            "description": f.description,
        })

    return {
        "capabilities_api_version": CAPABILITIES_API_VERSION,
        "schema_version": SCHEMA_VERSION,
        "schedule_version": SCHEDULE_VERSION,
        "targets": targets_out,
        "families": families_out,
        "adapters": {
            "models": sorted(ADAPTER_REGISTRY.model_adapters.keys()),
            "frameworks": sorted(ADAPTER_REGISTRY.framework_adapters.keys()),
            "quantization": sorted(ADAPTER_REGISTRY.quant_adapters.keys()),
        },
        "environment_variables": list(ENV_VAR_SPECS),
        "subcommands": list(subcommands or []),
    }
