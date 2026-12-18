# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Model-oriented HCU Auto-Tuning configuration engine, compiler, resolver, and lifecycle tools.

Implements the finalized 3-round architecture:
- Registry-driven target and operator-family validation (``TARGET_REGISTRY``, ``FAMILY_REGISTRY``)
  so future hardware targets and operator families plug in without modifying the core resolver.
- Single-file-per-model-per-target layout under ``humming/tune/configs/``:
  - ``base/<arch>_<cu>cu.json``: general defaults and explicit cross-model conflict resolution.
  - ``models/<model>/<arch>_<cu>cu.json``: single-file model config with ``meta.aliases``
    (exact aliases and strict single-segment decimal version wildcards ``<prefix>.*``),
    optional single-level ``extends`` (inherits parent top-level policies ONLY, never variants),
    and optional inline ``variants`` (sparse M-interval overrides).
- Derived ``manifest.json`` and ``defaults/<arch>_<cu>cu.json`` are NOT checked into Git
  (zero multi-contributor PR merge conflicts): packaged into wheels at build time and compiled
  lazily once in memory during source/editable development (zero hot-path I/O).
- ``meta.kind`` (``"model"`` vs ``"patch"``) resolves ``HUMMING_TUNE_CONFIG`` + ``HUMMING_TUNE_MODEL``
  cleanly without a 4th environment variable:
  - ``kind="patch"`` + ``MODEL=step5[@skew]`` overlays hotfix buckets atop official ``step5``.
  - ``kind="model"`` + ``MODEL=step5[@skew]`` validates identity and selects inline variant inside
    that external file, isolated from official model files.
- Four-dimensional versioning: ``schema_version``, per-family ``meta.family_abi``, permanent
  ``schedule_id`` lifecycle (``EXPERIMENTAL / ACTIVE / DEPRECATED / REMOVED`` + tombstones),
  and L3 ``source_sha`` provenance.
"""

from __future__ import annotations

import atexit
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
import copy
from dataclasses import dataclass, field
import difflib
from enum import IntEnum
from functools import lru_cache
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shlex
import threading
from types import MappingProxyType
from typing import Any

from humming.tune.hcu_registry import (
    FAMILY_REGISTRY,
    TARGET_REGISTRY,
    family_supported_on_target,
    get_schedule_lifecycle,
)

logger = logging.getLogger("humming.tune.hcu_config")

SCHEMA_VERSION = 1
SCHEDULE_VERSION = 1
COMPILER_VERSION = 1

FAMILIES: tuple[str, ...] = (
    "w4a8_int8",
    "w8a8_int8",
    "w8a8_fp8",
    "w4a16_bf16",
    "w16a16",
)
MODES: tuple[str, ...] = (
    "dense",
    "grouped_masked",
    "grouped_contiguous",
    "indexed",
    "grouped_strided",
    "batched",
)
_INF_M = 1 << 30
_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_BUILTIN_CONFIG_DIR = Path(__file__).resolve().parent / "configs"

_MODEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_VARIANT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_TARGET_STEM_RE = re.compile(r"^([a-z0-9]+)_(\d+)cu$")
_DECIMAL_SEGMENT_RE = re.compile(r"^\d+$")


class ConfigValidationError(ValueError):
    """Raised when an HCU tuning config or model selector violates structural/safety rules."""


def registered_families() -> tuple[str, ...]:
    return FAMILY_REGISTRY.names()


def registered_targets() -> tuple[str, ...]:
    return TARGET_REGISTRY.names()


@dataclass(frozen=True, slots=True)
class CompiledRange:
    """Validated, immutable M interval entry inside a single shape policy."""

    m_min: int
    m_max: int | None  # None means unbounded upper tail
    schedule_id: int
    schedule_name: str
    ctas: int
    ctas_mode: str = "per_cu"  # "per_cu" or "abs"
    out_dtype: str = ""  # "" = wildcard, or exact dtype e.g. "bfloat16"
    default_pool: bool = True


@dataclass(frozen=True, slots=True)
class CompiledShapePolicy:
    """Fast immutable lookup structure for one (family, mode, shape_key)."""

    shape_key: str
    ranges: tuple[CompiledRange, ...]
    small_lut: tuple[CompiledRange | None, ...]  # 1-indexed [0..64] for single-dtype fast path
    has_dtype_variants: bool = False
    default_pool: bool = True

    def match(self, m: int, out_dtype: str = "") -> CompiledRange | None:
        if m <= 0:
            return None
        if not self.has_dtype_variants:
            if m < len(self.small_lut):
                r = self.small_lut[m]
                if r is not None and (not r.out_dtype or not out_dtype or r.out_dtype == out_dtype):
                    return r
                return None
            lo, hi = 0, len(self.ranges) - 1
            while lo <= hi:
                mid = (lo + hi) >> 1
                r = self.ranges[mid]
                if m < r.m_min:
                    hi = mid - 1
                elif r.m_max is not None and m > r.m_max:
                    lo = mid + 1
                else:
                    if not r.out_dtype or not out_dtype or r.out_dtype == out_dtype:
                        return r
                    return None
            return None
        wildcard_hit: CompiledRange | None = None
        for r in self.ranges:
            if m < r.m_min or (r.m_max is not None and m > r.m_max):
                continue
            if out_dtype and r.out_dtype == out_dtype:
                return r
            if not r.out_dtype:
                wildcard_hit = r
            elif not out_dtype:
                return r
        return wildcard_hit


@dataclass(frozen=True, slots=True)
class LoadedPolicySnapshot:
    """Immutable read-only runtime snapshot loaded from a single config JSON."""

    source: str  # "external" | "model" | "base" | "default_pool"
    path: str
    name: str
    config_id: str
    arch: str
    num_cu: int
    schema_version: int
    schedule_version: int
    fingerprints: Mapping[str, str]
    policies: Mapping[tuple[str, str, str], CompiledShapePolicy]
    shape_count: int
    bucket_count: int
    warnings: tuple[str, ...] = ()
    kind: str = "model"  # "model" or "patch"
    kind_explicit: bool = True
    model_id: str = ""
    patch_variant: str = ""
    base_policy_digest: str = ""
    extends: str = ""
    aliases: tuple[str, ...] = ()
    family_abi: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({}))
    isolated_families: frozenset[str] = field(default_factory=frozenset)
    deprecated_schedules: tuple[str, ...] = ()
    variants: Mapping[str, Mapping[tuple[str, str, str], CompiledShapePolicy]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    variant_descriptions: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    deployments: tuple[str, ...] = ()


def effective_m_for_policy(mode: str, experts: int, rows: int, valid_shape_m: int = 0) -> int:
    """Unified M evaluation contract across hcu.py, hcu_config.py, and autotuner.py."""
    if mode == "dense":
        return max(1, int(rows))
    eff_e = max(1, int(experts))
    if mode in ("batched", "grouped_strided"):
        return max(1, int(rows) // eff_e)
    eff_rows = int(valid_shape_m) if valid_shape_m > 0 else int(rows)
    return max(1, (max(1, eff_rows) + eff_e - 1) // eff_e)


@dataclass(slots=True)
class ValidationReport:
    """Structured result of validating a config JSON or directory."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    config_id: str = ""
    name: str = ""
    path: str = ""
    kind: str = "model"
    arch: str = ""
    num_cu: int = 0
    shape_count: int = 0
    bucket_count: int = 0
    variant_count: int = 0
    fingerprint_mismatches: list[str] = field(default_factory=list)
    deprecated_schedules: list[str] = field(default_factory=list)
    isolated_families: list[str] = field(default_factory=list)
    trace_coverage: dict[str, Any] | None = None

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


@dataclass(frozen=True, slots=True)
class LookupResult:
    """Result of resolving a shape through the layered config lookup chain."""

    source: str  # "external_patch" | "external_variant" | "external" | "model_variant" | "model" | "model_parent" | "base" | "default_pool"
    config_name: str
    config_id: str
    shape_key: str
    schedule_id: int
    schedule_name: str
    ctas: int
    ctas_mode: str
    m_min: int
    m_max: int | None
    model_id: str = ""
    variant_id: str = ""
    resolved_path: str = ""
    match_kind: str = ""


def target_key(arch: str, num_cu: int) -> str:
    return f"{arch.strip().lower()}_{int(num_cu)}cu"


def parse_model_selector(raw: str) -> tuple[str, str]:
    """Parse ``<model>[@<variant>]`` strictly rejecting paths, traversal, and nested variants."""
    text = raw.strip().lower()
    if not text:
        raise ConfigValidationError("empty model selector")
    if "/" in text or "\\" in text or ".." in text:
        raise ConfigValidationError(f"invalid model selector {raw!r}: path separators and '..' are forbidden")
    if text.count("@") > 1:
        raise ConfigValidationError(
            f"invalid model selector {raw!r}: nested '@' variants are unsupported (use '<model>@<variant>')"
        )
    if "@" in text:
        model_part, var_part = text.split("@", 1)
    else:
        model_part, var_part = text, ""
    if not model_part or model_part in (".", "..") or not _MODEL_ID_RE.match(model_part):
        raise ConfigValidationError(
            f"invalid model id {model_part!r} in selector {raw!r} (allowed: a-z, 0-9, '-', '_', '.')"
        )
    if "@" in text and not var_part:
        raise ConfigValidationError(f"empty variant id in model selector {raw!r}")
    if var_part and not _VARIANT_ID_RE.match(var_part):
        raise ConfigValidationError(
            f"invalid variant id {var_part!r} in selector {raw!r} (allowed: a-z, 0-9, '-', '_')"
        )
    return model_part, var_part


def validate_alias_pattern(alias: str) -> tuple[str, bool]:
    """Validate an alias string -> ``(normalized_alias, is_version_wildcard)``.

    Version wildcards are strictly restricted to ``<literal_prefix>.*`` (must end with ``.*``)
    and at match time ``*`` matches ONLY a single non-empty decimal version segment (``^\\d+$``).
    Broad wildcards like ``glm*`` or ``glm-5*`` are rejected to prevent cross-series swallowing.
    """
    if not isinstance(alias, str):
        raise ConfigValidationError(f"alias must be a string, got {type(alias).__name__}")
    norm = alias.strip().lower()
    if not norm:
        raise ConfigValidationError("empty alias in meta.aliases")
    if "/" in norm or "\\" in norm or ".." in norm or "@" in norm:
        raise ConfigValidationError(f"invalid alias {alias!r}: forbidden characters")
    if "*" in norm:
        if norm.count("*") != 1 or not norm.endswith(".*"):
            raise ConfigValidationError(
                f"invalid wildcard alias {alias!r}: only version-suffix wildcards '<prefix>.*' are allowed "
                f"(e.g. 'glm-5.*'; broad patterns like 'glm*' or 'glm-5*' are forbidden)"
            )
        base = norm[:-2]
        if not base or not _MODEL_ID_RE.match(base) or base.endswith("."):
            raise ConfigValidationError(f"invalid wildcard alias prefix in {alias!r}")
        return norm, True
    if norm in (".", "..") or norm.endswith(".") or not _MODEL_ID_RE.match(norm):
        raise ConfigValidationError(f"invalid alias {alias!r}")
    return norm, False


def match_version_wildcard(pattern: str, candidate: str) -> bool:
    """Match ``<prefix>.*`` where ``*`` matches a single non-empty decimal version segment."""
    if not pattern.endswith(".*"):
        return False
    prefix = pattern[:-1]  # includes trailing '.'
    if not candidate.startswith(prefix):
        return False
    tail = candidate[len(prefix):]
    return bool(_DECIMAL_SEGMENT_RE.match(tail))


@lru_cache(maxsize=32)
def compute_kernel_fingerprints(families: tuple[str, ...] | None = None) -> dict[str, str]:
    """Compute stable family-level SHA-256[:12] source provenance hashes from native HIP sources."""
    fams = families if families is not None else registered_families()
    out: dict[str, str] = {}
    for fam in fams:
        f_spec = FAMILY_REGISTRY.get(fam)
        if f_spec is None:
            raise ValueError(f"unknown HCU family {fam!r}")
        h = hashlib.sha256()
        h.update(f"family={fam}\n".encode())
        for rel in f_spec.source_files:
            p = _PACKAGE_ROOT / rel
            h.update(rel.encode() + b"\n")
            if p.is_file():
                h.update(p.read_bytes())
            else:
                h.update(b"<missing>")
        out[fam] = h.hexdigest()[:12]
    return out


def compute_config_id(data: dict[str, Any]) -> str:
    """Deterministic 8-hex content hash identifying a loaded config snapshot."""
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:8]


def make_shape_key(
    family: str,
    mode: str,
    experts: int,
    n: int,
    k: int,
    *,
    group_size: int = 0,
    block_size: int = 0,
) -> str:
    """Build canonical shape_key string."""
    parts = [str(n), str(k)] if mode == "dense" else [str(experts), str(n), str(k)]
    if family == "w4a16_bf16" and group_size > 0:
        parts.append(f"g{group_size}")
    if mode == "indexed" and block_size > 0:
        parts.append(f"b{block_size}")
    return ":".join(parts)


def parse_shape_key(family: str, mode: str, key: str) -> tuple[int, int, int, int, int]:
    """Parse canonical shape_key -> (experts, n, k, group_size, block_size)."""
    if not isinstance(key, str) or not key:
        raise ConfigValidationError(f"empty shape_key in {family}/{mode}")
    tokens = key.split(":")
    group_size = 0
    block_size = 0
    nums: list[int] = []
    for tok in tokens:
        if tok.startswith("g") and tok[1:].isdigit():
            group_size = int(tok[1:])
        elif tok.startswith("b") and tok[1:].isdigit():
            block_size = int(tok[1:])
        elif tok.isdigit():
            nums.append(int(tok))
        else:
            raise ConfigValidationError(f"malformed shape_key {key!r} in {family}/{mode}")
    if mode == "dense":
        if len(nums) != 2:
            raise ConfigValidationError(f"dense shape_key {key!r} must be 'N:K[:gG]'")
        experts, n, k = 1, nums[0], nums[1]
    else:
        if len(nums) != 3:
            raise ConfigValidationError(f"{mode} shape_key {key!r} must be 'E:N:K[:gG][:bB]'")
        experts, n, k = nums[0], nums[1], nums[2]
    if experts < 1 or experts > 65535 or n <= 0 or k <= 0:
        raise ConfigValidationError(f"invalid dimensions in shape_key {key!r}: E={experts}, N={n}, K={k}")
    canonical = make_shape_key(
        family, mode, experts, n, k, group_size=group_size, block_size=block_size,
    )
    if canonical != key:
        raise ConfigValidationError(
            f"non-canonical shape_key {key!r} for {family}/{mode} (expected {canonical!r})"
        )
    return experts, n, k, group_size, block_size


# Note: schedule ID 8 (SLIDER_BM32_BN128_BK128) is NOT implemented in w4a8_n32.cu / hip_w4a8.py.
_W4A8_ALLOWED_IDS: frozenset[int] = frozenset({
    0, 1, 2, 3, 4, 5, 6, 7,
    10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23,
    30,
    40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58,
})
_W8A8_ALLOWED_IDS: frozenset[int] = frozenset({
    0, 1, 2, 3, 4, 5, 6, 7, 8,
    10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23,
    24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36,
    40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58,
})
_W4A16_ALLOWED_IDS: frozenset[int] = frozenset({
    0, 1, 2, 3, 4, 5, 6, 7, 8,
    10, 11, 12, 13, 14, 15, 16, 17, 19, 23,
    30,
})


@dataclass(frozen=True, slots=True)
class _StandaloneScheduleSpec:
    name: str
    block_k: int = 32
    max_m: int = 0


class _StandaloneN32ScheduleId(IntEnum):
    AUTO = 0
    SLIDER_BM16_BK128 = 1
    SLIDER_BM32_BK128 = 2
    SLIDER_BM64_8KB = 3
    SLIDER_ADAPT = 4
    MASKED_SPLITK4_N32 = 5
    DENSE_SPLITK4_N32 = 6
    SLIDER_BM16_BN128_BK128 = 7
    SLIDER_BM32_BN128_BK128 = 8
    STATIC_BM128_NW4_GN0 = 10
    STATIC_BM128_NW4_GN1 = 11
    STATIC_BM128_NW4_GN2 = 12
    STATIC_BM128_NW4_GN2_STREAM = 13
    STATIC_BM128_NW8_GN1_STREAM = 14
    STATIC_BM128_NW8_GN1 = 15
    SLIDER_BM128_NW4_GN2 = 16
    SLIDER_BM128_NW8_GN2 = 17
    STATIC_BM128_NW4_GN4 = 19
    STATIC_BM256_2X4_GN4 = 20
    SLIDER_BM256_2X4_GN4 = 21
    STATIC_BM256_2X4_GN0 = 22
    STATIC_BM128_NW8_GN0 = 23
    W8_PROJECT = 24
    W8_PROJECT_SPLITK = 25
    W8_PROJECT_NARROW = 26
    W8_PROJECT_ROWS = 27
    W8_PROJECT_WIDE = 28
    W8_PROJECT_PERSISTENT = 29
    INDEXED_SLIDER_NW4 = 30
    W8_PROJECT_VOCAB = 31
    W8_PROJECT_SHORT_K = 32
    STATIC_BM128_NW8_GN2 = 33
    STATIC_BM128_NW8_BK128_GN0 = 34
    STATIC_BM128_NW8_BK128_GN2 = 35
    W8_PROJECT_GEMV = 36
    W8_DENSE_N32_W1 = 40
    W8_DENSE_N32_W2 = 41
    W8_DENSE_N32_W4 = 42
    W8_DENSE_N32_W8 = 43
    W8_DENSE_N64_W1 = 44
    W8_DENSE_N64_W2 = 45
    W8_DENSE_N64_W4 = 46
    W8_DENSE_N32_W2_S4 = 47
    W8_DENSE_N32_W4_S7 = 48
    W8_DENSE_N32_W2_S7 = 49
    W8_DENSE_N32_W2_S8 = 50
    W8_DENSE_N128 = 51
    W8_DENSE_N256 = 52
    W8_DENSE_N128_S4 = 53
    W8_DENSE_N128_S8 = 54
    W8_DENSE_N32_W2_S2 = 55
    W8_DENSE_N128_S2 = 56
    W8_DENSE_PREFILL_BM64_BN128 = 57
    W8_DENSE_PREFILL_BM128_BN128 = 58


class _StandaloneW16ScheduleId(IntEnum):
    AUTO = 0
    DENSE_N32_W1 = 1
    DENSE_N32_W2 = 2
    DENSE_N32_W4 = 3
    DENSE_N32_W8 = 4
    DENSE_N64_W1 = 5
    DENSE_N64_W2 = 6
    DENSE_N64_W4 = 7
    DENSE_N32_W2_S2 = 8
    DENSE_N32_W2_S4 = 9
    DENSE_N32_W2_S7 = 10
    DENSE_N32_W2_S8 = 11
    DENSE_N128 = 12
    DENSE_N256 = 13
    DENSE_N128_S2 = 14
    DENSE_N128_S4 = 15
    DENSE_N128_S8 = 16
    PREFILL_BM64_BN128_BK32 = 20
    PREFILL_BM128_BN128_BK32 = 21
    PREFILL_BM128_BN128_BK64 = 22
    PREFILL_BM128_BN256_BK32_GN0 = 23
    PREFILL_BM128_BN256_BK32_GN2 = 24
    PREFILL_BM128_BN256_BK32_GN4 = 25
    PREFILL_BM128_BN256_BK32_NW8 = 26
    PREFILL_BM128_BN256_BK64_NW8 = 27
    PREFILL_BM128_BN512_BK64_NW8_GN0 = 28
    PREFILL_BM128_BN512_BK64_NW8_GN2 = 29
    SLIDER_BM16_BN128_BK32 = 30
    SLIDER_BM32_BN128_BK32 = 31
    SLIDER_BM64_BN128_BK32 = 32
    SLIDER_BM16_BN256_BK32 = 33
    SLIDER_BM32_BN256_BK32 = 34
    SLIDER_BM128_BN256_BK32 = 35
    SLIDER_ADAPT = 36
    INDEXED_SLIDER_BN128 = 40


_STANDALONE_N32_SPECS: dict[_StandaloneN32ScheduleId, _StandaloneScheduleSpec] = {
    m: _StandaloneScheduleSpec(name=m.name.lower(), block_k=64) for m in _StandaloneN32ScheduleId
}
_STANDALONE_W16_BK64_IDS = frozenset({22, 27, 28, 29})
_STANDALONE_W16_MAX48_IDS = frozenset({4, 5, 6, 7, 10, 13})
_STANDALONE_W16_SPECS: dict[_StandaloneW16ScheduleId, _StandaloneScheduleSpec] = {
    m: _StandaloneScheduleSpec(
        name=m.name.lower(),
        block_k=64 if int(m) in _STANDALONE_W16_BK64_IDS else 32,
        max_m=48 if int(m) in _STANDALONE_W16_MAX48_IDS else 0,
    )
    for m in _StandaloneW16ScheduleId
}
_STANDALONE_GFX936_W8_PARTIAL_N = frozenset({(16160, 5120), (16160, 256), (128, 512)})
_STANDALONE_GFX936_W8_DENSE = _STANDALONE_GFX936_W8_PARTIAL_N | frozenset({
    (1280, 4096), (512, 4096), (1792, 4096), (32768, 1280), (4096, 8192),
    (20480, 6144), (16384, 4096), (131072, 4096), (28672, 4096), (4096, 14336),
    (4096, 4096), (4096, 2048),
    (1280, 5120), (512, 5120), (1792, 5120), (5120, 8192), (4608, 5120),
    (2304, 5120), (5120, 2304), (25600, 6144), (4096, 1280),
})


def _standalone_w8a8_dense_legal(arch: str, is_fp8: bool, bf16_output: bool, rows: int, schedule: int) -> bool:
    if schedule in (57, 58):
        return True
    if not (40 <= schedule <= 56) or rows > 64:
        return False
    if rows > 48:
        return schedule in ((41, 42, 51, 53, 56) if bf16_output else (42, 51, 53))
    if not bf16_output:
        return schedule in (41, 42, 44, 46, 47, 51, 53, 55, 56)
    if arch == "gfx938" and not is_fp8:
        return 40 <= schedule <= 56
    return schedule in (41, 42, 43, 44, 46, 47, 50, 51, 52, 53, 55, 56) or (is_fp8 and schedule == 48)


def _standalone_supports_shape(
    family: str, arch: str, experts: int, n: int, k: int, *, is_dense: bool = False, group_size: int = 0
) -> bool:
    if arch not in ("gfx936", "gfx938"):
        return False
    if family == "w4a8_int8":
        if not (1 <= experts <= 65535 and n > 0 and k >= 64 and k % 64 == 0 and k < 131072):
            return False
        if n % (8 if is_dense else 32) != 0:
            return False
        return ((n + 31) // 32) * 32 * k // 2 <= 2**31
    if family in ("w8a8_int8", "w8a8_fp8"):
        is_fp8 = family == "w8a8_fp8"
        if is_fp8 and arch != "gfx938":
            return False
        if k < 64 or k % 64 != 0 or k > 65535 * 64 or n <= 0:
            return False
        if not is_fp8 and k > (2**31 - 1) // 16384:
            return False
        if ((n + 31) // 32) * 32 * k > 2**31:
            return False
        if is_dense and experts in (0, 1):
            return n % 8 == 0
        return 1 <= experts <= 65535 and n >= 256 and n % 256 == 0
    if family == "w4a16_bf16":
        if not (1 <= experts <= 65535 and n >= 256 and n % 256 == 0 and k >= 64 and k % 64 == 0):
            return False
        if group_size in (0, 32, k):
            return k % (group_size or k) == 0
        return group_size > 0 and group_size % 64 == 0 and k % group_size == 0
    if family == "w16a16":
        return (
            1 <= experts <= 65535
            and n > 0
            and n % 8 == 0
            and k >= 32
            and k % 32 == 0
            and k <= 65535 * 32
            and ((n + 31) // 32) * 2048 <= 0x60000000
        )
    return False


def _family_schedule_table(family: str) -> tuple[type, dict[Any, Any], frozenset[int] | None]:
    """Return (ScheduleIdEnum, SPECS_DICT, allowed_ids) strictly isolated per operator family."""
    if family == "w16a16":
        try:
            from humming.ops.hip_w16a16 import W16A16_SCHEDULE_SPECS, W16A16ScheduleId

            return W16A16ScheduleId, W16A16_SCHEDULE_SPECS, None
        except Exception:
            return _StandaloneW16ScheduleId, _STANDALONE_W16_SPECS, None
    if family in ("w4a8_int8", "w8a8_int8", "w8a8_fp8", "w4a16_bf16"):
        try:
            from humming.tune.hcu import (
                W4A8_SCHEDULE_SPECS,
                W4A8ScheduleId,
                W4A16_SCHEDULE_SPECS,
                W4A16ScheduleId,
                W8A8_SCHEDULE_SPECS,
                W8A8ScheduleId,
            )

            if family == "w4a8_int8":
                return W4A8ScheduleId, W4A8_SCHEDULE_SPECS, _W4A8_ALLOWED_IDS
            if family in ("w8a8_int8", "w8a8_fp8"):
                return W8A8ScheduleId, W8A8_SCHEDULE_SPECS, _W8A8_ALLOWED_IDS
            return W4A16ScheduleId, W4A16_SCHEDULE_SPECS, _W4A16_ALLOWED_IDS
        except Exception:
            allowed = (
                _W4A8_ALLOWED_IDS
                if family == "w4a8_int8"
                else (_W8A8_ALLOWED_IDS if family in ("w8a8_int8", "w8a8_fp8") else _W4A16_ALLOWED_IDS)
            )
            return _StandaloneN32ScheduleId, _STANDALONE_N32_SPECS, allowed
    raise ConfigValidationError(f"unknown HCU family {family!r}")


def _enumerate_family_schedules(family: str) -> list[dict[str, Any]]:
    f_spec = FAMILY_REGISTRY.require(family)
    if f_spec.resolve_schedule_fn is not None and family not in FAMILIES:
        out = []
        for sid, lc in sorted(f_spec.lifecycle_overrides.items()):
            out.append({"id": sid, "name": lc.name, "status": lc.status})
        return out
    enum_cls, specs, allowed = _family_schedule_table(family)
    items: list[dict[str, Any]] = []
    for member in enum_cls:
        sid = int(member)
        if allowed is not None and sid not in allowed:
            continue
        spec = specs.get(member)
        sname = spec.name if spec is not None else member.name.lower()
        lc = get_schedule_lifecycle(family, sid, sname)
        items.append({"id": sid, "name": sname, "status": lc.status})
    return items


def resolve_schedule_id(family: str, raw_schedule: int | str) -> tuple[int, str]:
    """Resolve an integer ID or schedule name strictly within ``family``'s own namespace."""
    f_spec = FAMILY_REGISTRY.get(family)
    if f_spec is None:
        raise ConfigValidationError(f"unknown HCU family {family!r}")
    if isinstance(raw_schedule, bool):
        raise ConfigValidationError(f"invalid boolean schedule {raw_schedule!r} for {family}")

    # Check tombstones BEFORE enum resolution so removed IDs produce actionable lifecycle errors!
    if isinstance(raw_schedule, int) and raw_schedule in f_spec.tombstones:
        tb = f_spec.tombstones[raw_schedule]
        repl = f" (replacement: {tb.replacement})" if tb.replacement else ""
        raise ConfigValidationError(
            f"schedule_id {raw_schedule} ({tb.name}) in family {family} was REMOVED in {tb.removed_in or 'prior release'}{repl}"
        )
    if isinstance(raw_schedule, str):
        needle_tb = raw_schedule.strip().lower()
        for tb in f_spec.tombstones.values():
            if tb.name.lower() == needle_tb:
                repl = f" (replacement: {tb.replacement})" if tb.replacement else ""
                raise ConfigValidationError(
                    f"schedule {raw_schedule!r} (id={tb.schedule_id}) in family {family} was REMOVED{repl}"
                )

    if f_spec.resolve_schedule_fn is not None:
        return f_spec.resolve_schedule_fn(raw_schedule)

    enum_cls, specs, allowed = _family_schedule_table(family)
    if isinstance(raw_schedule, int):
        try:
            member = enum_cls(raw_schedule)
        except ValueError as exc:
            raise ConfigValidationError(f"unknown schedule_id {raw_schedule} for family {family}") from exc
        if allowed is not None and int(member) not in allowed:
            raise ConfigValidationError(f"schedule_id {raw_schedule} is not supported by family {family}")
        spec = specs.get(member)
        name = spec.name if spec is not None else member.name.lower()
        return int(member), name
    if isinstance(raw_schedule, str):
        needle = raw_schedule.strip().lower()
        for member, spec in specs.items():
            if allowed is not None and int(member) not in allowed:
                continue
            if spec.name.lower() == needle or member.name.lower() == needle:
                return int(member), spec.name
        for member in enum_cls:
            if allowed is not None and int(member) not in allowed:
                continue
            if member.name.lower() == needle:
                return int(member), member.name.lower()
        raise ConfigValidationError(f"unknown schedule name {raw_schedule!r} for family {family}")
    raise ConfigValidationError(f"unsupported schedule value {raw_schedule!r} for family {family}")


def validate_schedule_entry(
    *,
    family: str,
    arch: str,
    mode: str,
    experts: int,
    n: int,
    k: int,
    m_min: int,
    m_max: int | None,
    schedule_id: int,
    ctas: int,
    ctas_mode: str = "per_cu",
    group_size: int = 0,
    block_size: int = 0,
    out_dtype: str = "bfloat16",
    forbid_experimental: bool = False,
    forbid_deprecated: bool = False,
) -> list[str]:
    """Unified L1 AOT & Registry legality check."""
    errors: list[str] = []
    f_spec = FAMILY_REGISTRY.get(family)
    if f_spec is None:
        return [f"unknown family {family!r}"]
    t_spec = TARGET_REGISTRY.get(arch)
    if t_spec is None:
        return [f"unsupported arch {arch!r} (registered: {', '.join(registered_targets())})"]
    compat_ok, compat_errs = family_supported_on_target(family, arch)
    if not compat_ok:
        return compat_errs
    if mode not in f_spec.supported_modes:
        return [f"{family} does not support mode {mode!r} (supported: {list(f_spec.supported_modes)})"]
    if not isinstance(ctas, int) or isinstance(ctas, bool) or not (0 <= ctas <= 65535):
        errors.append(f"invalid ctas={ctas!r} (must be integer 0..65535)")
    if ctas_mode not in ("per_cu", "abs"):
        errors.append(f"invalid ctas_mode={ctas_mode!r} (expected 'per_cu' or 'abs')")
    m_min_valid = isinstance(m_min, int) and not isinstance(m_min, bool) and m_min >= 1
    if not m_min_valid:
        errors.append(f"invalid m_min={m_min!r} (must be integer >= 1)")
    if m_max is not None:
        if not isinstance(m_max, int) or isinstance(m_max, bool):
            errors.append(f"invalid m_max={m_max!r} (must be integer or null)")
        elif m_min_valid and m_max < m_min:
            errors.append(f"invalid m_max={m_max!r} < m_min={m_min!r}")
    if out_dtype not in f_spec.allowed_out_dtypes:
        errors.append(f"{family} unsupported out_dtype={out_dtype!r} (expected {list(f_spec.allowed_out_dtypes)})")
    if errors:
        return errors

    try:
        sid, sname = resolve_schedule_id(family, schedule_id)
    except ConfigValidationError as exc:
        return [str(exc)]

    lc = get_schedule_lifecycle(family, sid, sname)
    if lc.status == "REMOVED":
        errors.append(f"{family} schedule {sname}({sid}) has been REMOVED")
        return errors
    if lc.status == "EXPERIMENTAL" and forbid_experimental:
        errors.append(f"{family} experimental schedule {sname}({sid}) is forbidden in official configs")
        return errors
    if lc.status == "DEPRECATED" and forbid_deprecated:
        errors.append(f"{family} schedule {sname}({sid}) is DEPRECATED (replacement: {lc.replacement or 'N/A'})")
        return errors

    # Custom registered plugin family validator hook
    if f_spec.validate_entry_fn is not None:
        return f_spec.validate_entry_fn(
            family=family, arch=arch, mode=mode, experts=experts, n=n, k=k,
            m_min=m_min, m_max=m_max, schedule_id=sid, schedule_name=sname,
            ctas=ctas, ctas_mode=ctas_mode, group_size=group_size, block_size=block_size, out_dtype=out_dtype,
        )

    try:
        from humming.tune.hcu import _GFX936_W8_DENSE, _GFX936_W8_PARTIAL_N, _w8a8_dense_schedule_legal, hcu_heuristics_map

        policy = hcu_heuristics_map.get(arch)
        if policy is None:
            return [f"target arch {arch!r} is registered in TARGET_REGISTRY but has no built-in HCU heuristics backend"]
    except Exception:
        policy = None
        _GFX936_W8_DENSE = _STANDALONE_GFX936_W8_DENSE
        _GFX936_W8_PARTIAL_N = _STANDALONE_GFX936_W8_PARTIAL_N
        _w8a8_dense_schedule_legal = _standalone_w8a8_dense_legal
        if arch not in ("gfx936", "gfx938"):
            return [f"target arch {arch!r} is registered in TARGET_REGISTRY but has no built-in HCU heuristics backend"]

    is_dense = mode == "dense"
    eff_max_m = m_max if m_max is not None else _INF_M

    if family == "w4a8_int8":
        shape_ok = (
            policy.supports_w4a8_n32(experts, n, k, is_dense=is_dense)
            if policy is not None
            else _standalone_supports_shape(family, arch, experts, n, k, is_dense=is_dense)
        )
        if not shape_ok:
            errors.append(f"w4a8_int8 unsupported shape E={experts}, N={n}, K={k}, mode={mode}")
            return errors
        macro_panel = (n % 512 == 0) and (k % 256 == 0)
        if mode == "indexed" and block_size > 0 and block_size not in (16, 32, 64, 128):
            errors.append(f"w4a8_int8 indexed rejects block_size={block_size}")
            return errors
        if sid != 0:
            if mode == "indexed":
                if sid != 30:
                    errors.append(f"w4a8_int8 indexed rejects schedule {sname}({sid}) block_size={block_size}")
            elif 40 <= sid <= 58:
                if not is_dense:
                    errors.append(f"w4a8_int8 dense schedule {sname}({sid}) forbidden for mode {mode}")
                elif sid < 57 and eff_max_m > 64:
                    errors.append(f"w4a8_int8 decode schedule {sname}({sid}) requires m_max <= 64, got {m_max}")
            elif not macro_panel:
                errors.append(f"w4a8_int8 macro-panel schedule {sname}({sid}) invalid for linear shape N={n}, K={k}")
            else:
                if sid == 4 and is_dense:
                    errors.append(f"w4a8_int8 schedule {sname}({sid}) unsupported for dense")
                elif sid == 5 and (mode != "grouped_masked" or experts > 256):
                    errors.append(f"w4a8_int8 schedule {sname}({sid}) requires grouped_masked with E<=256")
                elif sid == 6 and not is_dense:
                    errors.append(f"w4a8_int8 schedule {sname}({sid}) requires dense mode")
                elif sid in (12, 13, 19, 20, 21, 22) and mode == "grouped_masked":
                    errors.append(f"w4a8_int8 schedule {sname}({sid}) unsupported for grouped_masked")
                elif sid not in (1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23):
                    errors.append(f"w4a8_int8 rejects schedule {sname}({sid}) for mode={mode}")

    elif family in ("w8a8_int8", "w8a8_fp8"):
        is_fp8 = family == "w8a8_fp8"
        if mode == "grouped_strided":
            if "grouped_strided_w8a8" not in t_spec.features or is_fp8:
                errors.append(f"{family} grouped_strided requires gfx936 INT8")
                return errors
            if out_dtype != "bfloat16":
                errors.append(f"{family} grouped_strided requires out_dtype='bfloat16', got {out_dtype!r}")
                return errors
            if n % 256 != 0 or k % 256 != 0:
                errors.append(f"{family} grouped_strided requires N%256==0 and K%256==0, got N={n}, K={k}")
                return errors
        if mode == "indexed" and ((block_size > 0 and block_size not in (16, 32, 64, 128)) or n % 256 != 0):
            errors.append(f"{family} indexed requires N%256==0 and block_size in (16,32,64,128)")
            return errors
        shape_ok = (
            policy.supports_w8a8_n32(experts, n, k, is_fp8=is_fp8, is_dense=(is_dense or mode == "grouped_strided"))
            if policy is not None
            else _standalone_supports_shape(family, arch, experts, n, k, is_dense=(is_dense or mode == "grouped_strided"))
        )
        if not shape_ok:
            if not (mode == "grouped_strided" and n % 256 == 0 and k % 256 == 0):
                errors.append(f"{family} unsupported shape E={experts}, N={n}, K={k}, mode={mode}")
                return errors
        if sid != 0:
            if mode == "indexed":
                if sid != 30:
                    errors.append(f"{family} indexed rejects schedule {sname}({sid})")
            elif sid == 30:
                errors.append(f"{family} schedule {sname}(30) is only legal for indexed mode")
            elif mode == "grouped_strided":
                if sid not in (24, 25, 27):
                    errors.append(f"{family} grouped_strided rejects schedule {sname}({sid})")
            elif 40 <= sid <= 58:
                if not is_dense:
                    errors.append(f"{family} dense schedule {sname}({sid}) forbidden for mode {mode}")
                elif sid == 57 and m_max is not None and m_max > 65535 * 64:
                    errors.append(f"{family} schedule {sname}(57) exceeds grid.y<=65535 (max M=4194240), got {m_max}")
                elif sid == 58 and m_max is not None and m_max > 65535 * 128:
                    errors.append(f"{family} schedule {sname}(58) exceeds grid.y<=65535 (max M=8388480), got {m_max}")
                elif sid < 57:
                    if eff_max_m > 64:
                        errors.append(f"{family} decode schedule {sname}({sid}) requires m_max <= 64, got {m_max}")
                    else:
                        bf16 = out_dtype != "float16"
                        for probe_m in (m_min, eff_max_m):
                            if not _w8a8_dense_schedule_legal(arch, is_fp8, bf16, probe_m, sid):
                                errors.append(
                                    f"{family} schedule {sname}({sid}) not instantiated on {arch} for M={probe_m} out={out_dtype}"
                                )
                                break
            elif sid in (24, 25, 26, 27, 28, 29, 31, 32, 36):
                if arch != "gfx936" or is_fp8 or not is_dense or out_dtype != "bfloat16":
                    errors.append(f"{family} projection schedule {sname}({sid}) requires gfx936 INT8 BF16 dense")
                elif sid == 36 and (eff_max_m > 2 or (n, k) != (32768, 1280)):
                    errors.append(f"{family} schedule {sname}(36) requires (N,K)=(32768,1280) and m_max<=2")
                elif sid == 31 and n != 16160:
                    errors.append(f"{family} schedule {sname}(31) requires N==16160, got N={n}")
                elif sid == 32 and k not in (256, 512):
                    errors.append(f"{family} schedule {sname}(32) requires K in (256, 512), got K={k}")
                elif sid in (28, 29) and n % 512 != 0:
                    errors.append(f"{family} schedule {sname}({sid}) requires N%512==0, got N={n}")
                elif sid == 24 and (n, k) in _GFX936_W8_PARTIAL_N:
                    errors.append(f"{family} schedule {sname}(24) unsupported for partial-N shape N={n}, K={k}")
                elif (n, k) not in _GFX936_W8_DENSE and not (n % 256 == 0 and k % 256 == 0):
                    errors.append(f"{family} projection schedule {sname}({sid}) invalid for unaligned shape N={n}, K={k}")
            elif sid in (34, 35):
                if arch != "gfx938" or not is_fp8 or k % 128 != 0 or (not is_dense and n % 512 != 0):
                    errors.append(f"{family} BK128 FP8 schedule {sname}({sid}) requires gfx938 FP8 K%128==0")
            elif sid == 4 and is_dense:
                errors.append(f"{family} schedule {sname}(4) unsupported for dense")
            elif sid == 5 and (mode != "grouped_masked" or experts > 256):
                errors.append(f"{family} schedule {sname}(5) requires grouped_masked with E<=256")
            elif sid == 6 and not is_dense:
                errors.append(f"{family} schedule {sname}(6) requires dense mode")
            elif sid in (14, 15, 17, 23, 33) and not is_dense and n % 512 != 0:
                errors.append(f"{family} grouped NW8 schedule {sname}({sid}) requires N%512==0, got N={n}")
            elif sid in (1, 2, 3, 4, 7, 8, 10, 11, 12, 13, 16, 19, 20, 21, 22) and not is_dense and n % 256 != 0:
                errors.append(f"{family} grouped schedule {sname}({sid}) requires N%256==0, got N={n}")

    elif family == "w4a16_bf16":
        shape_ok = (
            policy.supports_w4a16_n32(experts, n, k, group_size=group_size)
            if policy is not None
            else _standalone_supports_shape(family, arch, experts, n, k, group_size=group_size)
        )
        if not shape_ok:
            errors.append(f"w4a16_bf16 unsupported shape E={experts}, N={n}, K={k}, group_size={group_size}")
            return errors
        if mode == "indexed" and ((block_size > 0 and block_size not in (16, 32, 64, 128)) or n % 256 != 0):
            errors.append(f"w4a16_bf16 indexed rejects block_size={block_size} N={n}")
            return errors
        if sid != 0:
            if mode == "indexed":
                if sid != 30:
                    errors.append(f"w4a16_bf16 indexed rejects schedule {sname}({sid})")
            elif sid == 30:
                errors.append(f"w4a16_bf16 schedule {sname}(30) requires indexed mode")
            elif sid == 4 and mode != "grouped_masked":
                errors.append(f"w4a16_bf16 schedule {sname}(4) requires grouped_masked mode")
            elif sid == 5 and (mode != "grouped_masked" or k % 256 != 0):
                errors.append(f"w4a16_bf16 schedule {sname}(5) requires grouped_masked with K%256==0")
            elif sid == 6 and (not is_dense or eff_max_m > 64 or k % 256 != 0):
                errors.append(f"w4a16_bf16 schedule {sname}(6) requires dense with m_max<=64 and K%256==0")
            elif sid in (14, 15, 17, 23) and n % 512 != 0:
                errors.append(f"w4a16_bf16 NW8 schedule {sname}({sid}) requires N%512==0, got N={n}")
            elif sid in (1, 2, 3, 4, 10, 11, 12, 13, 16, 19) and n % 256 != 0:
                errors.append(f"w4a16_bf16 BN256 schedule {sname}({sid}) requires N%256==0, got N={n}")

    elif family == "w16a16":
        try:
            from humming.ops.hip_w16a16 import (
                W16A16_DECODE_SCHEDULES,
                W16A16_SCHEDULE_SPECS,
                W16A16ScheduleId,
            )

            w16_enum = W16A16ScheduleId
            w16_specs = W16A16_SCHEDULE_SPECS
            w16_decode_ids = {int(x) for x in W16A16_DECODE_SCHEDULES}
        except Exception:
            w16_enum = _StandaloneW16ScheduleId
            w16_specs = _STANDALONE_W16_SPECS
            w16_decode_ids = set(range(1, 17))

        shape_ok = (
            policy.supports_w16a16_n32(experts, n, k)
            if policy is not None
            else _standalone_supports_shape(family, arch, experts, n, k)
        )
        if not shape_ok:
            errors.append(f"w16a16 unsupported shape E={experts}, N={n}, K={k}")
            return errors
        if mode == "indexed" and block_size > 0 and block_size not in (16, 32, 64, 128):
            errors.append(f"w16a16 indexed requires block_size in (16,32,64,128), got {block_size}")
            return errors
        if sid != 0:
            enum_sid = w16_enum(sid)
            spec = w16_specs[enum_sid]
            if k % spec.block_k != 0:
                errors.append(f"w16a16 schedule {sname}({sid}) requires K%{spec.block_k}==0, got K={k}")
            if spec.block_k == 64 and ((n + 31) // 32) * 2048 > 0x30000000:
                errors.append(f"w16a16 BK64 schedule {sname}({sid}) exceeds 32-bit B-descriptor stride for N={n}")
            if sid in w16_decode_ids:
                if mode not in ("dense", "batched", "grouped_strided"):
                    errors.append(f"w16a16 decode schedule {sname}({sid}) unsupported for mode {mode}")
                elif spec.max_m > 0 and eff_max_m > spec.max_m:
                    errors.append(f"w16a16 decode schedule {sname}({sid}) requires m_max <= {spec.max_m}, got {m_max}")
            elif 20 <= sid <= 29:
                if mode == "indexed":
                    errors.append(f"w16a16 prefill schedule {sname}({sid}) unsupported for indexed mode")
            elif 30 <= sid <= 36:
                if mode not in ("dense", "grouped_masked", "grouped_contiguous"):
                    errors.append(f"w16a16 slider schedule {sname}({sid}) unsupported for mode {mode}")
            elif sid == 40:
                if mode != "indexed" or (block_size > 0 and block_size not in (16, 32, 64, 128)):
                    errors.append(f"w16a16 schedule {sname}({sid}) requires indexed mode with block_size in (16,32,64,128)")

    return errors


def assess_operator_capability(
    *,
    family: str,
    arch: str,
    mode: str,
    experts: int,
    n: int,
    k: int,
    group_size: int = 0,
    block_size: int = 0,
    out_dtype: str = "bfloat16",
    has_bias: bool = False,
    has_zero_point: bool = False,
    is_compact_fp8: bool = False,
    requires_fp32_out: bool = False,
) -> dict[str, Any]:
    """Single-source-of-truth Gate 1 capability query."""
    f_spec = FAMILY_REGISTRY.get(family)
    if f_spec is None:
        return {
            "native_supported": False,
            "external_tunable": False,
            "status": "UNSUPPORTED",
            "execution_path": "none",
            "reason_codes": [f"UNKNOWN_FAMILY:{family}"],
        }
    t_spec = TARGET_REGISTRY.get(arch)
    if t_spec is None:
        return {
            "native_supported": False,
            "external_tunable": False,
            "status": "UNSUPPORTED",
            "execution_path": "none",
            "reason_codes": [f"UNSUPPORTED_ARCH:{arch}"],
        }
    reasons: list[str] = []
    compat_ok, compat_errs = family_supported_on_target(family, arch)
    if not compat_ok:
        reasons.extend(compat_errs)
    if has_bias and not f_spec.supports_bias:
        reasons.append("BIAS_UNSUPPORTED_NATIVE")
    if has_zero_point and not f_spec.supports_zero_point:
        reasons.append("ZERO_POINT_UNSUPPORTED_NATIVE")
    if requires_fp32_out and "float32" not in f_spec.allowed_out_dtypes:
        reasons.append("FP32_OUTPUT_UNSUPPORTED_NATIVE")
    if reasons:
        return {
            "native_supported": False,
            "external_tunable": False,
            "status": "UNSUPPORTED",
            "execution_path": "none",
            "reason_codes": reasons,
        }

    eff_out = "float32" if (requires_fp32_out and "float32" in f_spec.allowed_out_dtypes) else out_dtype
    base_errs = validate_schedule_entry(
        family=family, arch=arch, mode=mode, experts=experts, n=n, k=k,
        m_min=1, m_max=16, schedule_id=0, ctas=0,
        group_size=group_size, block_size=block_size, out_dtype=eff_out,
    )
    if base_errs:
        return {
            "native_supported": False,
            "external_tunable": False,
            "status": "UNSUPPORTED",
            "execution_path": "none",
            "reason_codes": base_errs,
        }

    if family == "w8a8_fp8" and is_compact_fp8:
        return {
            "native_supported": True,
            "external_tunable": False,
            "status": "AUTO_ONLY",
            "execution_path": "compact_fp8",
            "reason_codes": ["COMPACT_FP8_AUTO_ONLY"],
        }

    if family == "w4a8_int8":
        macro_panel = (n % 512 == 0) and (k % 256 == 0)
        if not macro_panel:
            if n % 512 != 0:
                reasons.append("N_NOT_MULTIPLE_OF_512")
            if k % 256 != 0:
                reasons.append("K_NOT_MULTIPLE_OF_256")
            return {
                "native_supported": True,
                "external_tunable": True,
                "status": "TUNABLE_LINEAR",
                "execution_path": "linear_n32",
                "reason_codes": reasons,
            }
        return {
            "native_supported": True,
            "external_tunable": True,
            "status": "TUNABLE_FAST",
            "execution_path": "macro_panel_n32",
            "reason_codes": [],
        }

    if family in ("w8a8_int8", "w8a8_fp8") and mode == "dense" and n % 256 != 0:
        reasons.append("N_NOT_MULTIPLE_OF_256_DENSE_PREFILL_OR_BN128_ONLY")
        return {
            "native_supported": True,
            "external_tunable": True,
            "status": "TUNABLE_LINEAR",
            "execution_path": "dense_n8_aligned",
            "reason_codes": reasons,
        }

    return {
        "native_supported": True,
        "external_tunable": True,
        "status": "TUNABLE_FAST",
        "execution_path": "native_n32",
        "reason_codes": [],
    }


def _compile_shape_entry(
    *,
    family: str,
    arch: str,
    mode: str,
    shape_key: str,
    raw_entry: Any,
    prefix: str = "",
    forbid_experimental: bool = False,
    forbid_deprecated: bool = False,
    deprecated_out: list[str] | None = None,
) -> tuple[CompiledShapePolicy | None, list[str]]:
    """Compile and validate a single shape entry (supports ``buckets`` and explicit ``ranges``)."""
    errors: list[str] = []
    ctx = f"{prefix}{family}/{mode}/{shape_key}"
    try:
        experts, n, k, group_size, block_size = parse_shape_key(family, mode, shape_key)
    except ConfigValidationError as exc:
        return None, [f"{prefix}{exc}"]

    if not isinstance(raw_entry, dict):
        return None, [f"{ctx}: policy entry must be a JSON object"]

    default_ctas_mode = str(raw_entry.get("ctas_mode", "per_cu"))
    shape_out_dtype = str(raw_entry.get("out_dtype", ""))
    shape_default_pool = bool(raw_entry.get("default_pool", True))
    f_spec = FAMILY_REGISTRY.require(family)
    fallback_dt = f_spec.allowed_out_dtypes[0] if f_spec.allowed_out_dtypes else "bfloat16"
    parsed_ranges: list[CompiledRange] = []

    def _record_lifecycle(sid: int, sname: str) -> None:
        if deprecated_out is not None:
            lc = get_schedule_lifecycle(family, sid, sname)
            if lc.status == "DEPRECATED":
                deprecated_out.append(f"{ctx}: schedule {sname}({sid}) is DEPRECATED")

    if "ranges" in raw_entry:
        raw_ranges = raw_entry["ranges"]
        if not isinstance(raw_ranges, list) or not raw_ranges:
            return None, [f"{ctx}: 'ranges' must be a non-empty list"]
        for idx, item in enumerate(raw_ranges):
            if not isinstance(item, dict):
                errors.append(f"{ctx}: ranges[{idx}] must be an object")
                continue
            r_min = item.get("m_min")
            r_max = item.get("m_max")
            raw_sched = item.get("schedule")
            ctas = item.get("ctas", 0)
            c_mode = str(item.get("ctas_mode", default_ctas_mode))
            r_out_dt = str(item.get("out_dtype", shape_out_dtype))
            r_dp = bool(item.get("default_pool", shape_default_pool))
            val_out_dt = r_out_dt or fallback_dt
            if r_max is not None and isinstance(r_max, int) and r_max >= _INF_M:
                r_max = None
            try:
                sid, sname = resolve_schedule_id(family, raw_sched)
            except ConfigValidationError as exc:
                errors.append(f"{ctx}: ranges[{idx}]: {exc}")
                continue
            entry_errs = validate_schedule_entry(
                family=family, arch=arch, mode=mode, experts=experts, n=n, k=k,
                m_min=r_min, m_max=r_max, schedule_id=sid, ctas=ctas, ctas_mode=c_mode,
                group_size=group_size, block_size=block_size, out_dtype=val_out_dt,
                forbid_experimental=forbid_experimental, forbid_deprecated=forbid_deprecated,
            )
            if entry_errs:
                errors.extend(f"{ctx}: ranges[{idx}]: {e}" for e in entry_errs)
                continue
            _record_lifecycle(sid, sname)
            parsed_ranges.append(CompiledRange(r_min, r_max, sid, sname, ctas, c_mode, r_out_dt, r_dp))
    elif "buckets" in raw_entry:
        buckets = raw_entry["buckets"]
        if not isinstance(buckets, list) or not buckets:
            return None, [f"{ctx}: 'buckets' must be a non-empty list"]
        cur_min = raw_entry.get("m_min", 1)
        if not isinstance(cur_min, int) or isinstance(cur_min, bool) or cur_min < 1:
            return None, [f"{ctx}: invalid m_min={cur_min!r}"]
        val_out_dt = shape_out_dtype or fallback_dt
        for idx, b in enumerate(buckets):
            if not isinstance(b, (list, tuple)) or len(b) not in (3, 4):
                errors.append(f"{ctx}: buckets[{idx}] must be [m_max, schedule, ctas(, ctas_mode)]")
                continue
            raw_max, raw_sched, ctas = b[0], b[1], b[2]
            c_mode = str(b[3]) if len(b) == 4 else default_ctas_mode
            if raw_max is None or (isinstance(raw_max, int) and raw_max >= _INF_M):
                r_max = None
            elif isinstance(raw_max, int) and not isinstance(raw_max, bool):
                r_max = raw_max
            else:
                errors.append(f"{ctx}: buckets[{idx}] invalid m_max={raw_max!r}")
                continue
            if cur_min is None:
                errors.append(f"{ctx}: buckets[{idx}] follows unbounded bucket (overlap)")
                continue
            try:
                sid, sname = resolve_schedule_id(family, raw_sched)
            except ConfigValidationError as exc:
                errors.append(f"{ctx}: buckets[{idx}]: {exc}")
                continue
            entry_errs = validate_schedule_entry(
                family=family, arch=arch, mode=mode, experts=experts, n=n, k=k,
                m_min=cur_min, m_max=r_max, schedule_id=sid, ctas=ctas, ctas_mode=c_mode,
                group_size=group_size, block_size=block_size, out_dtype=val_out_dt,
                forbid_experimental=forbid_experimental, forbid_deprecated=forbid_deprecated,
            )
            if entry_errs:
                errors.extend(f"{ctx}: buckets[{idx}]: {e}" for e in entry_errs)
                continue
            _record_lifecycle(sid, sname)
            parsed_ranges.append(
                CompiledRange(cur_min, r_max, sid, sname, ctas, c_mode, shape_out_dtype, shape_default_pool)
            )
            cur_min = None if r_max is None else r_max + 1
    else:
        return None, [f"{ctx}: must contain 'buckets' or 'ranges'"]

    if errors:
        return None, errors

    parsed_ranges.sort(key=lambda r: (r.out_dtype, r.m_min, _INF_M if r.m_max is None else r.m_max))
    distinct_dtypes = {r.out_dtype for r in parsed_ranges}
    has_dtype_variants = len(distinct_dtypes) > 1
    for i in range(len(parsed_ranges)):
        r1 = parsed_ranges[i]
        for j in range(i + 1, len(parsed_ranges)):
            r2 = parsed_ranges[j]
            if r1.out_dtype and r2.out_dtype and r1.out_dtype != r2.out_dtype:
                continue
            r1_max = _INF_M if r1.m_max is None else r1.m_max
            r2_max = _INF_M if r2.m_max is None else r2.m_max
            if r1.m_min <= r2_max and r2.m_min <= r1_max:
                errors.append(
                    f"{ctx}: overlapping M intervals [{r1.m_min}, {r1.m_max}] and [{r2.m_min}, {r2.m_max}]"
                )
    if errors:
        return None, errors

    lut: list[CompiledRange | None] = [None] * 65
    if not has_dtype_variants:
        for r in parsed_ranges:
            lo = max(1, r.m_min)
            hi = min(64, r.m_max if r.m_max is not None else 64)
            for m in range(lo, hi + 1):
                lut[m] = r
    return CompiledShapePolicy(shape_key, tuple(parsed_ranges), tuple(lut), has_dtype_variants, shape_default_pool), []


def _compile_policies_tree(
    policies_raw: Any,
    *,
    arch: str,
    prefix: str = "",
    isolated_families: set[str] | None = None,
    forbid_experimental: bool = False,
    forbid_deprecated: bool = False,
    deprecated_out: list[str] | None = None,
) -> tuple[dict[tuple[str, str, str], CompiledShapePolicy], set[str], int, int, list[str]]:
    errors: list[str] = []
    if not isinstance(policies_raw, dict):
        return {}, set(), 0, 0, [f"{prefix}missing or invalid 'policies' object"]
    compiled: dict[tuple[str, str, str], CompiledShapePolicy] = {}
    active_families: set[str] = set()
    shape_count = 0
    bucket_count = 0
    skip_fams = isolated_families or set()
    reg_fams = set(registered_families())

    for fam, mode_map in policies_raw.items():
        if fam not in reg_fams:
            errors.append(f"{prefix}unknown operator family {fam!r} in policies")
            continue
        if fam in skip_fams:
            continue
        f_spec = FAMILY_REGISTRY.require(fam)
        if not isinstance(mode_map, dict):
            errors.append(f"{prefix}policies[{fam!r}] must be a JSON object mapping mode -> shapes")
            continue
        for mode, shape_map in mode_map.items():
            if mode not in MODES or mode not in f_spec.supported_modes:
                errors.append(f"{prefix}unsupported routing mode {mode!r} in policies[{fam!r}]")
                continue
            if not isinstance(shape_map, dict):
                errors.append(f"{prefix}policies[{fam!r}][{mode!r}] must be a JSON object")
                continue
            for shape_key, raw_entry in shape_map.items():
                active_families.add(fam)
                pol, errs = _compile_shape_entry(
                    family=fam, arch=arch, mode=mode, shape_key=shape_key, raw_entry=raw_entry,
                    prefix=prefix, forbid_experimental=forbid_experimental,
                    forbid_deprecated=forbid_deprecated, deprecated_out=deprecated_out,
                )
                if errs:
                    errors.extend(errs)
                elif pol is not None:
                    compiled[(fam, mode, shape_key)] = pol
                    shape_count += 1
                    bucket_count += len(pol.ranges)
    return compiled, active_families, shape_count, bucket_count, errors


def load_config_file(path: str | Path) -> dict[str, Any]:
    """Read and parse a JSON tuning config file, raising ConfigValidationError on failure."""
    p = Path(path)
    if not p.exists():
        raise ConfigValidationError(f"tuning config file does not exist: {p}")
    if not p.is_file():
        raise ConfigValidationError(f"tuning config path is not a regular file: {p}")
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigValidationError(f"cannot read tuning config {p}: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigValidationError(f"invalid JSON syntax in {p}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigValidationError(f"tuning config root in {p} must be a JSON object")
    return data


def _extract_source_sha_map(meta: dict[str, Any]) -> dict[str, str]:
    tuning = meta.get("tuning") if isinstance(meta.get("tuning"), dict) else {}
    src_sha = tuning.get("source_sha") if isinstance(tuning.get("source_sha"), dict) else {}
    legacy = meta.get("kernel_fingerprint") if isinstance(meta.get("kernel_fingerprint"), dict) else {}
    merged: dict[str, str] = {}
    for k, v in legacy.items():
        if v:
            merged[str(k)] = str(v)
    for k, v in src_sha.items():
        if v:
            merged[str(k)] = str(v)
    return merged


def _compile_config_dict(
    data: dict[str, Any],
    *,
    source: str,
    path: str,
    expected_arch: str | None = None,
    expected_num_cu: int | None = None,
    strict: bool = False,
    check_source_drift: bool = False,
    forbid_deprecated: bool = False,
) -> tuple[LoadedPolicySnapshot | None, ValidationReport]:
    report = ValidationReport(path=path)
    schema_ver = data.get("schema_version", SCHEMA_VERSION)
    sched_ver = data.get("schedule_version", SCHEDULE_VERSION)
    if schema_ver != SCHEMA_VERSION:
        report.errors.append(f"incompatible schema_version={schema_ver!r} (expected {SCHEMA_VERSION})")
    if sched_ver != SCHEDULE_VERSION:
        report.errors.append(f"incompatible schedule_version={sched_ver!r} (expected {SCHEDULE_VERSION})")

    meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
    target = data.get("target")
    if not isinstance(target, dict) and isinstance(meta.get("target"), dict):
        target = meta.get("target")
    if not isinstance(target, dict):
        report.errors.append("missing or invalid 'target' object (expected {arch, num_cu})")
        return None, report
    arch = str(target.get("arch") or "").strip().lower()
    num_cu = target.get("num_cu")
    if TARGET_REGISTRY.get(arch) is None:
        report.errors.append(f"unsupported target.arch={arch!r}")
    if not isinstance(num_cu, int) or isinstance(num_cu, bool) or num_cu <= 0:
        report.errors.append(f"invalid target.num_cu={num_cu!r}")
    if expected_arch is not None and arch != expected_arch:
        report.errors.append(f"config arch={arch!r} does not match target device arch={expected_arch!r}")
    if expected_num_cu is not None and num_cu != expected_num_cu:
        report.errors.append(f"config num_cu={num_cu!r} does not match target device num_cu={expected_num_cu!r}")

    # meta.kind ("model" vs "patch")
    kind_explicit = "kind" in meta
    kind = str(meta.get("kind") or "model").strip().lower()
    report.kind = kind
    if kind not in ("model", "patch"):
        report.errors.append(f"invalid meta.kind={kind!r} (expected 'model' or 'patch')")

    is_official = source in ("base", "model", "model_variant", "model_parent", "default_pool", "builtin")
    if is_official and kind == "patch":
        report.errors.append("official configs in base/ or models/ cannot use meta.kind='patch'")

    name = str(data.get("name") or Path(path).name)
    report.name = name
    report.arch = arch
    report.num_cu = int(num_cu) if isinstance(num_cu, int) and not isinstance(num_cu, bool) else 0
    report.config_id = compute_config_id(data)

    # Validate optional single-level extends
    raw_extends = data.get("extends")
    extends_id = ""
    if raw_extends is not None and raw_extends != "":
        if kind == "patch":
            report.errors.append("meta.kind='patch' cannot declare 'extends'")
        elif not isinstance(raw_extends, str):
            report.errors.append(f"invalid 'extends' field: expected string model id, got {type(raw_extends).__name__}")
        else:
            try:
                ext_m, ext_v = parse_model_selector(raw_extends)
                if ext_v:
                    report.errors.append(f"invalid 'extends'={raw_extends!r}: cannot extend a variant")
                else:
                    extends_id = ext_m
            except ConfigValidationError as exc:
                report.errors.append(f"invalid 'extends': {exc}")

    # Validate meta.model, meta.variant (patch binding), meta.aliases
    model_id = str(meta.get("model") or "").strip().lower()
    if kind == "patch":
        if not model_id or model_id in (
            "custom", "default", "none", "auto", "test_model", "external", "default_pool", "base",
        ):
            report.errors.append(
                f"meta.kind='patch' requires a valid canonical meta.model (got {model_id!r})"
            )
        else:
            try:
                pm, pv = parse_model_selector(model_id)
                if pv:
                    report.errors.append(
                        f"meta.model={model_id!r} in patch cannot include '@variant' (use meta.variant)"
                    )
                else:
                    model_id = pm
            except ConfigValidationError as exc:
                report.errors.append(f"invalid meta.model in patch: {exc}")
    patch_variant = str(meta.get("variant") or "").strip().lower()
    if patch_variant and not _VARIANT_ID_RE.match(patch_variant):
        report.errors.append(f"invalid meta.variant={patch_variant!r}")
    base_policy_digest = str(meta.get("base_policy_digest") or "").strip()

    aliases: list[str] = []
    raw_aliases = meta.get("aliases")
    if raw_aliases is not None:
        if kind == "patch":
            report.errors.append("meta.kind='patch' cannot declare meta.aliases")
        elif not isinstance(raw_aliases, list):
            report.errors.append("meta.aliases must be a list of strings")
        else:
            for item in raw_aliases:
                try:
                    norm_a, _ = validate_alias_pattern(item)
                    if norm_a not in aliases:
                        aliases.append(norm_a)
                except ConfigValidationError as exc:
                    report.errors.append(str(exc))

    if kind == "patch" and data.get("variants") is not None:
        report.errors.append("meta.kind='patch' cannot declare inline 'variants' (use meta.variant to bind a variant)")

    # Validate per-family ABI (meta.family_abi)
    raw_fabi = meta.get("family_abi")
    family_abi_map: dict[str, int] = {}
    isolated_families: set[str] = set()
    if raw_fabi is not None:
        if not isinstance(raw_fabi, dict):
            report.errors.append("meta.family_abi must be an object mapping family -> integer ABI version")
        else:
            for fk, fv in raw_fabi.items():
                f_spec = FAMILY_REGISTRY.get(str(fk))
                if f_spec is None:
                    report.errors.append(f"unknown family {fk!r} in meta.family_abi")
                    continue
                if not isinstance(fv, int) or isinstance(fv, bool) or fv < 1:
                    report.errors.append(f"invalid ABI version {fv!r} for {fk!r} in meta.family_abi")
                    continue
                family_abi_map[str(fk)] = fv

    # Check ABI compatibility for families actually present in policies / variants
    referenced_fams: set[str] = set()
    if isinstance(data.get("policies"), dict):
        referenced_fams.update(str(k) for k in data["policies"].keys())
    if isinstance(data.get("variants"), dict):
        for vobj in data["variants"].values():
            if isinstance(vobj, dict) and isinstance(vobj.get("policies"), dict):
                referenced_fams.update(str(k) for k in vobj["policies"].keys())
    for fam in sorted(referenced_fams):
        f_spec = FAMILY_REGISTRY.get(fam)
        if f_spec is None:
            continue
        declared_abi = family_abi_map.get(fam, 1)
        family_abi_map.setdefault(fam, declared_abi)
        if declared_abi != f_spec.current_abi:
            msg = (
                f"family_abi mismatch for {fam}: config ABI={declared_abi}, runtime ABI={f_spec.current_abi}"
            )
            if strict or is_official:
                report.errors.append(msg)
            else:
                isolated_families.add(fam)
                report.isolated_families.append(fam)
                report.warnings.append(f"{msg}; isolating {fam} policies and falling back safely")

    raw_deployments = meta.get("deployments")
    deployments: list[str] = []
    if isinstance(raw_deployments, list):
        deployments = [str(d) for d in raw_deployments if str(d).strip()]
    elif isinstance(meta.get("deployment"), str) and meta["deployment"].strip():
        deployments = [meta["deployment"].strip()]

    if report.errors:
        return None, report

    deprecated_msgs: list[str] = []
    compiled_policies, active_families, shape_count, bucket_count, pol_errs = _compile_policies_tree(
        data.get("policies"),
        arch=arch,
        isolated_families=isolated_families,
        forbid_experimental=is_official,
        forbid_deprecated=forbid_deprecated,
        deprecated_out=deprecated_msgs,
    )
    report.errors.extend(pol_errs)

    compiled_variants: dict[str, Mapping[tuple[str, str, str], CompiledShapePolicy]] = {}
    variant_descs: dict[str, str] = {}
    raw_variants = data.get("variants")
    if raw_variants is not None:
        if not isinstance(raw_variants, dict):
            report.errors.append("'variants' must be a JSON object mapping variant_id -> {description?, policies}")
        else:
            for raw_vid, raw_vobj in raw_variants.items():
                vid = str(raw_vid).strip().lower()
                if not vid or not _VARIANT_ID_RE.match(vid):
                    report.errors.append(f"invalid variant id {raw_vid!r} (allowed: a-z, 0-9, '-', '_')")
                    continue
                if not isinstance(raw_vobj, dict):
                    report.errors.append(f"variants[{raw_vid!r}] must be a JSON object")
                    continue
                v_pols, v_fams, _, _, v_errs = _compile_policies_tree(
                    raw_vobj.get("policies"),
                    arch=arch,
                    prefix=f"variants[{vid}].",
                    isolated_families=isolated_families,
                    forbid_experimental=is_official,
                    forbid_deprecated=forbid_deprecated,
                    deprecated_out=deprecated_msgs,
                )
                report.errors.extend(v_errs)
                active_families.update(v_fams)
                compiled_variants[vid] = MappingProxyType(v_pols)
                variant_descs[vid] = str(raw_vobj.get("description") or "")

    for dmsg in deprecated_msgs:
        report.deprecated_schedules.append(dmsg)
        report.warnings.append(dmsg)

    # L3 Source Provenance check
    recorded_fps = _extract_source_sha_map(meta)
    current_fps = compute_kernel_fingerprints(tuple(sorted(active_families))) if active_families else {}
    for fam in sorted(active_families):
        rec_fp = recorded_fps.get(fam)
        cur_fp = current_fps.get(fam)
        if not rec_fp:
            if not is_official or check_source_drift:
                msg = f"missing source_sha / kernel_fingerprint for active family {fam} in {path}"
                if check_source_drift:
                    report.errors.append(msg)
                else:
                    report.warnings.append(msg)
        elif cur_fp and rec_fp != cur_fp:
            report.fingerprint_mismatches.append(fam)
            if not is_official or check_source_drift:
                msg = (
                    f"source_sha drift for {fam}: config={rec_fp}, current={cur_fp}. "
                    f"Re-verify with: humming-tune validate {path} --trace ./trace --check-performance"
                )
                if check_source_drift:
                    report.errors.append(msg)
                else:
                    report.warnings.append(msg)

    report.shape_count = shape_count
    report.bucket_count = bucket_count
    report.variant_count = len(compiled_variants)
    if report.errors:
        return None, report

    snap = LoadedPolicySnapshot(
        source=source,
        path=path,
        name=name,
        config_id=report.config_id,
        arch=arch,
        num_cu=num_cu,
        schema_version=schema_ver,
        schedule_version=sched_ver,
        fingerprints=MappingProxyType(recorded_fps),
        policies=MappingProxyType(compiled_policies),
        shape_count=shape_count,
        bucket_count=bucket_count,
        warnings=tuple(report.warnings),
        kind=kind,
        kind_explicit=kind_explicit,
        model_id=model_id,
        patch_variant=patch_variant,
        base_policy_digest=base_policy_digest,
        extends=extends_id,
        aliases=tuple(aliases),
        family_abi=MappingProxyType(family_abi_map),
        isolated_families=frozenset(isolated_families),
        deprecated_schedules=tuple(deprecated_msgs),
        variants=MappingProxyType(compiled_variants),
        variant_descriptions=MappingProxyType(variant_descs),
        deployments=tuple(deployments),
    )
    return snap, report


# ---------------------------------------------------------------------------
# Deterministic Config Compiler (Default Pool + Manifest + Zero-Regression CI)
# ---------------------------------------------------------------------------


def _normalize_ranges_to_segments(
    pol: CompiledShapePolicy,
    *,
    only_default_pool: bool = False,
) -> dict[str, list[tuple[int, int, tuple[int, str, int, str]]]]:
    by_dt: dict[str, list[tuple[int, int, tuple[int, str, int, str]]]] = {}
    for r in pol.ranges:
        if only_default_pool and not r.default_pool:
            continue
        hi = _INF_M if r.m_max is None else r.m_max
        dec = (r.schedule_id, r.schedule_name, r.ctas, r.ctas_mode)
        by_dt.setdefault(r.out_dtype, []).append((r.m_min, hi, dec))
    return by_dt


def _lookup_segment_decision(
    segs: list[tuple[int, int, tuple[int, str, int, str]]],
    m_lo: int,
    m_hi: int,
) -> tuple[int, str, int, str] | None:
    for s_lo, s_hi, dec in segs:
        if s_lo <= m_lo and m_hi <= s_hi:
            return dec
    return None


def _segments_to_policy_entry(
    dt_segments: dict[str, list[tuple[int, int, tuple[int, str, int, str]]]],
) -> dict[str, Any]:
    all_ranges: list[dict[str, Any]] = []
    for out_dt in sorted(dt_segments.keys()):
        segs = sorted(dt_segments[out_dt], key=lambda s: s[0])
        merged: list[list[Any]] = []
        for lo, hi, dec in segs:
            if merged and merged[-1][2] == dec and merged[-1][1] + 1 == lo and not (
                dec[2] > 0 and dec[3] == "per_cu" and merged[-1][1] == 48
            ):
                merged[-1][1] = hi
            else:
                merged.append([lo, hi, dec])
        for lo, hi, (_, sname, ctas, ctas_mode) in merged:
            item: dict[str, Any] = {
                "m_min": int(lo),
                "m_max": None if hi >= _INF_M else int(hi),
                "schedule": sname,
                "ctas": int(ctas),
                "ctas_mode": ctas_mode,
            }
            if out_dt:
                item["out_dtype"] = out_dt
            all_ranges.append(item)

    dtypes_used = {r.get("out_dtype", "") for r in all_ranges}
    cmodes_used = {r.get("ctas_mode", "per_cu") for r in all_ranges}
    if len(dtypes_used) == 1 and len(cmodes_used) == 1 and all_ranges:
        ordered = sorted(all_ranges, key=lambda r: r["m_min"])
        contiguous = ordered[0]["m_min"] == 1 and all(
            ordered[i]["m_max"] is not None and ordered[i]["m_max"] + 1 == ordered[i + 1]["m_min"]
            for i in range(len(ordered) - 1)
        )
        if contiguous:
            entry: dict[str, Any] = {
                "m_min": 1,
                "ctas_mode": next(iter(cmodes_used)),
                "buckets": [[r["m_max"], r["schedule"], r["ctas"]] for r in ordered],
            }
            only_dt = next(iter(dtypes_used))
            if only_dt:
                entry["out_dtype"] = only_dt
            return entry
    return {"ranges": all_ranges}


def build_defaults_and_manifest(
    config_root: str | Path = _BUILTIN_CONFIG_DIR,
    *,
    write: bool = False,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    """Deterministically compile ``base/`` + ``models/`` into Default Pool & Manifest.

    Note: ``write`` defaults to ``False`` because ``manifest.json`` and ``defaults/*.json``
    are NOT checked into Git (zero multi-contributor PR merge conflicts). Wheel builds pass
    ``write=True, output_root=<build_pkg_dir>``, while source checkouts compile lazily in memory.
    """
    root = Path(config_root)
    out_root = Path(output_root) if output_root is not None else root
    if write:
        try:
            if out_root.resolve() == _BUILTIN_CONFIG_DIR.resolve():
                raise ConfigValidationError(
                    f"refusing to write derived manifest.json / defaults/ into official source tree {out_root}; "
                    f"pass an explicit external output directory (-o <build_dir>)"
                )
        except OSError:
            pass
    base_dir = root / "base"
    models_dir = root / "models"

    errors: list[str] = []
    conflicts: list[dict[str, Any]] = []

    base_snaps: dict[str, LoadedPolicySnapshot] = {}
    if base_dir.is_dir():
        for fp in sorted(f for f in base_dir.glob("*.json") if not f.name.startswith(".")):
            m = _TARGET_STEM_RE.match(fp.stem)
            if not m:
                errors.append(f"invalid base filename {fp.name}: expected '<arch>_<num_cu>cu.json'")
                continue
            exp_arch, exp_cu = m.group(1), int(m.group(2))
            try:
                data = load_config_file(fp)
            except ConfigValidationError as exc:
                errors.append(str(exc))
                continue
            snap, rep = _compile_config_dict(
                data, source="base", path=str(fp), expected_arch=exp_arch, expected_num_cu=exp_cu, strict=False,
            )
            if snap is None:
                errors.extend(f"base/{fp.name}: {e}" for e in rep.errors)
                continue
            base_snaps[target_key(exp_arch, exp_cu)] = snap

    model_snaps: dict[str, dict[str, LoadedPolicySnapshot]] = {}
    if models_dir.is_dir():
        for mdir in sorted(p for p in models_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
            mid = mdir.name.strip().lower()
            if not _MODEL_ID_RE.match(mid):
                errors.append(f"invalid model directory name {mdir.name!r}")
                continue
            for fp in sorted(f for f in mdir.glob("*.json") if not f.name.startswith(".")):
                m = _TARGET_STEM_RE.match(fp.stem)
                if not m:
                    errors.append(
                        f"invalid model config filename {mdir.name}/{fp.name}: expected '<arch>_<num_cu>cu.json' "
                        f"(variants must live inline under 'variants')"
                    )
                    continue
                exp_arch, exp_cu = m.group(1), int(m.group(2))
                try:
                    data = load_config_file(fp)
                except ConfigValidationError as exc:
                    errors.append(str(exc))
                    continue
                snap, rep = _compile_config_dict(
                    data, source="model", path=str(fp), expected_arch=exp_arch, expected_num_cu=exp_cu, strict=False,
                )
                if snap is None:
                    errors.extend(f"models/{mid}/{fp.name}: {e}" for e in rep.errors)
                    continue
                if snap.model_id and snap.model_id != mid:
                    errors.append(
                        f"models/{mid}/{fp.name}: meta.model={snap.model_id!r} disagrees with directory name {mid!r}"
                    )
                    continue
                model_snaps.setdefault(mid, {})[target_key(exp_arch, exp_cu)] = snap

    # Cross-target consistency, single-level canonical extends, & global alias/wildcard uniqueness
    exact_alias_owner: dict[str, str] = {}
    wildcard_alias_owner: dict[str, str] = {}
    manifest_models: dict[str, Any] = {}

    for mid, tmap in sorted(model_snaps.items()):
        per_target_aliases: dict[str, tuple[str, ...]] = {}
        per_target_extends: dict[str, str] = {}
        model_exact_aliases: list[str] = []
        model_wildcards: list[str] = []
        model_deployments: list[str] = []
        model_precisions: set[str] = set()
        target_summaries: dict[str, Any] = {}

        for tkey, snap in sorted(tmap.items()):
            per_target_aliases[tkey] = tuple(sorted(snap.aliases))
            per_target_extends[tkey] = snap.extends

            if snap.extends:
                if snap.extends == mid:
                    errors.append(f"models/{mid}/{tkey}.json: self-referential extends {mid!r}")
                elif snap.extends not in model_snaps:
                    errors.append(
                        f"models/{mid}/{tkey}.json: extends={snap.extends!r} must reference an official canonical model id"
                    )
                elif tkey not in model_snaps[snap.extends]:
                    errors.append(
                        f"models/{mid}/{tkey}.json: extends={snap.extends!r} missing matching target "
                        f"models/{snap.extends}/{tkey}.json"
                    )
                elif model_snaps[snap.extends][tkey].extends:
                    errors.append(
                        f"models/{mid}/{tkey}.json: chained extends ({mid} -> {snap.extends} -> "
                        f"{model_snaps[snap.extends][tkey].extends}) forbidden; max depth is 1"
                    )

            for raw_a in snap.aliases:
                norm_a, is_wc = validate_alias_pattern(raw_a)
                if is_wc:
                    if norm_a in wildcard_alias_owner and wildcard_alias_owner[norm_a] != mid:
                        errors.append(
                            f"duplicate wildcard alias {norm_a!r} claimed by both "
                            f"{wildcard_alias_owner[norm_a]!r} and {mid!r}"
                        )
                    else:
                        wildcard_alias_owner[norm_a] = mid
                        if norm_a not in model_wildcards:
                            model_wildcards.append(norm_a)
                else:
                    if norm_a == mid:
                        continue
                    if norm_a in model_snaps and norm_a != mid:
                        errors.append(
                            f"alias {norm_a!r} on model {mid!r} collides with official canonical model id {norm_a!r}"
                        )
                    elif norm_a in exact_alias_owner and exact_alias_owner[norm_a] != mid:
                        errors.append(
                            f"duplicate exact alias {norm_a!r} claimed by both "
                            f"{exact_alias_owner[norm_a]!r} and {mid!r}"
                        )
                    else:
                        exact_alias_owner[norm_a] = mid
                        if norm_a not in model_exact_aliases:
                            model_exact_aliases.append(norm_a)

            for d in snap.deployments:
                if d not in model_deployments:
                    model_deployments.append(d)
            for fam, _, _ in snap.policies:
                model_precisions.add(fam)
            target_summaries[tkey] = {
                "arch": snap.arch,
                "num_cu": snap.num_cu,
                "file": f"models/{mid}/{tkey}.json",
                "config_id": snap.config_id,
                "shape_count": snap.shape_count,
                "bucket_count": snap.bucket_count,
                "variants": sorted(snap.variants.keys()),
                "extends": snap.extends,
            }

        if len(set(per_target_aliases.values())) > 1:
            errors.append(f"model {mid!r} has inconsistent meta.aliases across targets: {per_target_aliases}")
        if len(set(per_target_extends.values())) > 1:
            errors.append(f"model {mid!r} has inconsistent 'extends' across targets: {per_target_extends}")

        manifest_models[mid] = {
            "model": mid,
            "aliases": sorted(model_exact_aliases),
            "wildcard_aliases": sorted(model_wildcards),
            "extends": next(iter(per_target_extends.values())) if per_target_extends else "",
            "deployments": model_deployments,
            "precisions": sorted(model_precisions),
            "targets": target_summaries,
        }

    # L2 schedule_index reverse lookup
    schedule_index: dict[str, dict[str, list[dict[str, Any]]]] = {}
    all_target_keys = sorted(set(base_snaps.keys()) | {tk for tmap in model_snaps.values() for tk in tmap.keys()})

    def _index_snapshot(owner: str, tkey: str, snap: LoadedPolicySnapshot) -> None:
        counts: dict[tuple[str, str], tuple[set[str], int]] = {}
        for (fam, mode, sk), pol in snap.policies.items():
            for r in pol.ranges:
                s_set, r_cnt = counts.setdefault((fam, r.schedule_name), (set(), 0))
                s_set.add(f"{mode}/{sk}")
                counts[(fam, r.schedule_name)] = (s_set, r_cnt + 1)
        for vid, v_pols in snap.variants.items():
            for (fam, mode, sk), pol in v_pols.items():
                for r in pol.ranges:
                    s_set, r_cnt = counts.setdefault((fam, r.schedule_name), (set(), 0))
                    s_set.add(f"@{vid}:{mode}/{sk}")
                    counts[(fam, r.schedule_name)] = (s_set, r_cnt + 1)
        for (fam, sname), (s_set, r_cnt) in sorted(counts.items()):
            schedule_index.setdefault(fam, {}).setdefault(sname, []).append({
                "owner": owner,
                "target": tkey,
                "shape_count": len(s_set),
                "range_count": r_cnt,
            })

    for tkey, bsnap in sorted(base_snaps.items()):
        _index_snapshot("base", tkey, bsnap)
    for mid, tmap in sorted(model_snaps.items()):
        for tkey, msnap in sorted(tmap.items()):
            _index_snapshot(f"model:{mid}", tkey, msnap)

    # Synthesize Default Pool per target (base + top-level official models ONLY, excluding variants)
    defaults_payloads: dict[str, dict[str, Any]] = {}
    manifest_defaults: dict[str, Any] = {}
    for tkey in all_target_keys:
        m_t = _TARGET_STEM_RE.match(tkey)
        assert m_t is not None
        arch, num_cu = m_t.group(1), int(m_t.group(2))
        bsnap = base_snaps.get(tkey)
        ms_for_target: dict[str, LoadedPolicySnapshot] = {
            mid: tmap[tkey] for mid, tmap in sorted(model_snaps.items()) if tkey in tmap
        }

        all_policy_keys: set[tuple[str, str, str]] = set()
        if bsnap is not None:
            all_policy_keys.update(bsnap.policies.keys())
        for msnap in ms_for_target.values():
            all_policy_keys.update(msnap.policies.keys())

        out_policies: dict[str, dict[str, dict[str, Any]]] = {}
        active_fams: set[str] = set()
        merged_fps: dict[str, str] = {}
        if bsnap is not None:
            merged_fps.update(bsnap.fingerprints)
        for msnap in ms_for_target.values():
            for fk, fv in msnap.fingerprints.items():
                merged_fps.setdefault(fk, fv)

        for fam, mode, sk in sorted(all_policy_keys):
            base_segs_by_dt = (
                _normalize_ranges_to_segments(bsnap.policies[(fam, mode, sk)], only_default_pool=True)
                if (bsnap is not None and (fam, mode, sk) in bsnap.policies)
                else {}
            )
            model_segs_by_dt: dict[str, dict[str, list[tuple[int, int, tuple[int, str, int, str]]]]] = {}
            all_dtypes: set[str] = set(base_segs_by_dt.keys())
            for mid, msnap in ms_for_target.items():
                if (fam, mode, sk) in msnap.policies:
                    msegs = _normalize_ranges_to_segments(msnap.policies[(fam, mode, sk)], only_default_pool=True)
                    model_segs_by_dt[mid] = msegs
                    all_dtypes.update(msegs.keys())

            # If mixed wildcard ("") and explicit dtypes appear on the same shape, expand over allowed dtypes
            # so wildcard and explicit ranges never overlap in the compiled Default Pool.
            non_empty_dts = {dt for dt in all_dtypes if dt}
            if "" in all_dtypes and non_empty_dts:
                f_spec_pool = FAMILY_REGISTRY.get(fam)
                eval_dtypes = sorted(
                    set(f_spec_pool.allowed_out_dtypes) | non_empty_dts
                    if f_spec_pool is not None
                    else non_empty_dts
                )
            else:
                eval_dtypes = sorted(all_dtypes)

            resolved_dt_segs: dict[str, list[tuple[int, int, tuple[int, str, int, str]]]] = {}
            for out_dt in eval_dtypes:
                b_segs = base_segs_by_dt.get(out_dt) or base_segs_by_dt.get("", [])
                m_segs_map: dict[str, list[tuple[int, int, tuple[int, str, int, str]]]] = {}
                for mid, msegs in model_segs_by_dt.items():
                    s_list = msegs.get(out_dt) or msegs.get("", [])
                    if s_list:
                        m_segs_map[mid] = s_list

                boundaries: set[int] = set()
                for s_lo, s_hi, _ in b_segs:
                    boundaries.add(s_lo)
                    boundaries.add(min(_INF_M, s_hi) + 1)
                for s_list in m_segs_map.values():
                    for s_lo, s_hi, _ in s_list:
                        boundaries.add(s_lo)
                        boundaries.add(min(_INF_M, s_hi) + 1)

                pts = sorted(boundaries)
                out_segs: list[tuple[int, int, tuple[int, str, int, str]]] = []
                for idx in range(len(pts) - 1):
                    seg_lo = pts[idx]
                    seg_hi = pts[idx + 1] - 1
                    if seg_lo > seg_hi or seg_lo > _INF_M:
                        continue
                    b_dec = _lookup_segment_decision(b_segs, seg_lo, seg_hi)
                    if b_dec is not None:
                        out_segs.append((seg_lo, seg_hi, b_dec))
                        continue
                    m_decs: dict[tuple[int, str, int, str], list[str]] = {}
                    for mid, s_list in m_segs_map.items():
                        dec = _lookup_segment_decision(s_list, seg_lo, seg_hi)
                        if dec is not None:
                            m_decs.setdefault(dec, []).append(mid)
                    if len(m_decs) == 1:
                        only_dec = next(iter(m_decs.keys()))
                        out_segs.append((seg_lo, seg_hi, only_dec))
                    elif len(m_decs) > 1:
                        conflicts.append({
                            "target": tkey,
                            "family": fam,
                            "mode": mode,
                            "shape_key": sk,
                            "out_dtype": out_dt or "wildcard",
                            "m_min": seg_lo,
                            "m_max": None if seg_hi >= _INF_M else seg_hi,
                            "candidates": [
                                {
                                    "models": mids,
                                    "schedule": dec[1],
                                    "schedule_id": dec[0],
                                    "ctas": dec[2],
                                    "ctas_mode": dec[3],
                                }
                                for dec, mids in sorted(m_decs.items(), key=lambda item: item[1][0])
                            ],
                        })
                if out_segs:
                    resolved_dt_segs[out_dt] = out_segs

            if resolved_dt_segs:
                active_fams.add(fam)
                out_policies.setdefault(fam, {}).setdefault(mode, {})[sk] = _segments_to_policy_entry(resolved_dt_segs)

        shape_cnt = sum(len(sm) for fm in out_policies.values() for sm in fm.values())
        cur_fps = compute_kernel_fingerprints(tuple(sorted(active_fams))) if active_fams else {}
        for fam in active_fams:
            if fam in cur_fps:
                merged_fps.setdefault(fam, cur_fps[fam])

        default_payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "schedule_version": SCHEDULE_VERSION,
            "name": f"default_pool_{tkey}",
            "target": {"arch": arch, "num_cu": num_cu},
            "meta": {
                "kind": "model",
                "model": "default_pool",
                "compiler_version": COMPILER_VERSION,
                "generated_from": {
                    "base": f"base/{tkey}.json" if bsnap is not None else None,
                    "models": sorted(ms_for_target.keys()),
                },
                "precisions": sorted(active_fams),
                "kernel_fingerprint": {f: merged_fps[f] for f in sorted(active_fams) if f in merged_fps},
                "tuning": {
                    "status": "derived_default_pool",
                    "verified_workloads": shape_cnt,
                    "source_sha": {f: merged_fps[f] for f in sorted(active_fams) if f in merged_fps},
                },
            },
            "policies": out_policies,
        }
        # Round-trip compile verification of synthesized Default Pool payload
        ver_snap, ver_rep = _compile_config_dict(
            default_payload,
            source="default_pool",
            path=f"<compiled:defaults/{tkey}.json>",
            expected_arch=arch,
            expected_num_cu=num_cu,
            strict=True,
        )
        if ver_snap is None or not ver_rep.ok:
            for e in ver_rep.errors:
                errors.append(f"compiled default_pool {tkey}: {e}")

        defaults_payloads[tkey] = default_payload
        manifest_defaults[tkey] = {
            "arch": arch,
            "num_cu": num_cu,
            "file": f"defaults/{tkey}.json",
            "config_id": compute_config_id(default_payload),
            "shape_count": shape_cnt,
            "models_included": sorted(ms_for_target.keys()),
        }

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "schedule_version": SCHEDULE_VERSION,
        "compiler_version": COMPILER_VERSION,
        "targets": all_target_keys,
        "bases": {
            tk: {
                "file": f"base/{tk}.json",
                "config_id": snap.config_id,
                "shape_count": snap.shape_count,
                "bucket_count": snap.bucket_count,
            }
            for tk, snap in sorted(base_snaps.items())
        },
        "defaults": manifest_defaults,
        "models": manifest_models,
        "alias_map": dict(sorted(exact_alias_owner.items())),
        "wildcard_map": dict(sorted(wildcard_alias_owner.items())),
        "schedule_index": schedule_index,
    }

    ok = (len(errors) == 0) and (len(conflicts) == 0)
    if write and ok:
        write_compiled_defaults_bundle(out_root, manifest, defaults_payloads, src_root=root)

    return {
        "ok": ok,
        "errors": errors,
        "conflicts": conflicts,
        "manifest": manifest,
        "defaults": defaults_payloads,
    }


def write_compiled_defaults_bundle(
    output_root: str | Path,
    manifest: dict[str, Any],
    defaults_payloads: dict[str, dict[str, Any]],
    *,
    src_root: str | Path = _BUILTIN_CONFIG_DIR,
) -> None:
    """Materialize pre-verified ``defaults/*.json`` and ``manifest.json`` into an external output root."""
    out_root = Path(output_root).resolve()
    builtin_resolved = _BUILTIN_CONFIG_DIR.resolve()
    src_resolved = Path(src_root).resolve()
    if out_root == builtin_resolved or (
        src_resolved == builtin_resolved and (out_root == src_resolved or builtin_resolved in out_root.parents)
    ):
        raise ConfigValidationError(
            "refusing to write derived manifest.json / defaults/*.json into the official source tree "
            f"({out_root}); pass an external output_root (e.g. setuptools build_lib or -o /tmp/out)"
        )
    defaults_dir = out_root / "defaults"
    defaults_dir.mkdir(parents=True, exist_ok=True)
    for tkey, payload in sorted(defaults_payloads.items()):
        (defaults_dir / f"{tkey}.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
        )
    (out_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )


def check_default_pool_regression(
    prev_default: dict[str, Any],
    cand_default: dict[str, Any],
) -> list[dict[str, Any]]:
    """CI zero-regression guard: detect disappeared, narrowed, or altered M-intervals in Default Pool."""
    prev_snap, prev_rep = _compile_config_dict(prev_default, source="default_pool", path="<prev_default>")
    cand_snap, cand_rep = _compile_config_dict(cand_default, source="default_pool", path="<cand_default>")
    if prev_snap is None:
        raise ConfigValidationError(f"invalid previous default pool: {'; '.join(prev_rep.errors)}")
    if cand_snap is None:
        raise ConfigValidationError(f"invalid candidate default pool: {'; '.join(cand_rep.errors)}")

    regressions: list[dict[str, Any]] = []
    for (fam, mode, sk), prev_pol in sorted(prev_snap.policies.items()):
        prev_by_dt = _normalize_ranges_to_segments(prev_pol)
        cand_pol = cand_snap.policies.get((fam, mode, sk))
        if cand_pol is None:
            regressions.append({
                "kind": "shape_removed",
                "family": fam,
                "mode": mode,
                "shape_key": sk,
                "detail": "previously covered shape disappeared from Default Pool",
            })
            continue
        cand_by_dt = _normalize_ranges_to_segments(cand_pol)
        for out_dt, p_segs in prev_by_dt.items():
            c_segs = cand_by_dt.get(out_dt) or cand_by_dt.get("", [])
            boundaries: set[int] = set()
            for s_lo, s_hi, _ in p_segs:
                boundaries.add(s_lo)
                boundaries.add(min(_INF_M, s_hi) + 1)
            for s_lo, s_hi, _ in c_segs:
                boundaries.add(s_lo)
                boundaries.add(min(_INF_M, s_hi) + 1)
            pts = sorted(boundaries)
            for idx in range(len(pts) - 1):
                lo, hi = pts[idx], pts[idx + 1] - 1
                if lo > hi or lo > _INF_M:
                    continue
                p_dec = _lookup_segment_decision(p_segs, lo, hi)
                if p_dec is None:
                    continue
                c_dec = _lookup_segment_decision(c_segs, lo, hi)
                if c_dec is None:
                    regressions.append({
                        "kind": "interval_removed",
                        "family": fam,
                        "mode": mode,
                        "shape_key": sk,
                        "out_dtype": out_dt or "wildcard",
                        "m_min": lo,
                        "m_max": None if hi >= _INF_M else hi,
                        "previous": p_dec[1],
                    })
                elif c_dec != p_dec:
                    regressions.append({
                        "kind": "decision_changed",
                        "family": fam,
                        "mode": mode,
                        "shape_key": sk,
                        "out_dtype": out_dt or "wildcard",
                        "m_min": lo,
                        "m_max": None if hi >= _INF_M else hi,
                        "previous": {"schedule": p_dec[1], "ctas": p_dec[2], "ctas_mode": p_dec[3]},
                        "candidate": {"schedule": c_dec[1], "ctas": c_dec[2], "ctas_mode": c_dec[3]},
                    })
    return regressions


# ---------------------------------------------------------------------------
# Discovery, Global Selector Resolution, Deployment Card, Doctor & Migrate
# ---------------------------------------------------------------------------


_IN_MEMORY_COMPILER_LOCK = threading.Lock()
_IN_MEMORY_COMPILED_CACHE: dict[str, dict[str, Any]] = {}


def _get_compiled_bundle(config_root: str | Path = _BUILTIN_CONFIG_DIR) -> dict[str, Any]:
    """Return compiled ``{manifest, defaults, ok, errors, conflicts}`` cached once per config_root."""
    key = str(Path(config_root).resolve())
    with _IN_MEMORY_COMPILER_LOCK:
        cached = _IN_MEMORY_COMPILED_CACHE.get(key)
        if cached is not None:
            return cached
        built = build_defaults_and_manifest(config_root, write=False)
        _IN_MEMORY_COMPILED_CACHE[key] = built
        return built


_MANIFEST_FILE_CACHE: dict[tuple[str, int], dict[str, Any]] = {}


def clear_compiled_bundle_cache() -> None:
    with _IN_MEMORY_COMPILER_LOCK:
        _IN_MEMORY_COMPILED_CACHE.clear()
        _MANIFEST_FILE_CACHE.clear()


def load_manifest(config_root: str | Path = _BUILTIN_CONFIG_DIR) -> dict[str, Any]:
    """Load prebuilt wheel ``manifest.json`` if present, else compile lazily once in memory."""
    root = Path(config_root)
    mp = root / "manifest.json"
    if mp.is_file():
        ckey = (str(mp.resolve()), get_config_generation())
        with _IN_MEMORY_COMPILER_LOCK:
            cached = _MANIFEST_FILE_CACHE.get(ckey)
            if cached is not None:
                return cached
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("schema_version") == SCHEMA_VERSION:
                with _IN_MEMORY_COMPILER_LOCK:
                    _MANIFEST_FILE_CACHE[ckey] = data
                return data
        except Exception:
            pass
    return _get_compiled_bundle(root)["manifest"]


def resolve_model_selector(
    selector: str,
    *,
    config_root: str | Path = _BUILTIN_CONFIG_DIR,
) -> tuple[str, str, str]:
    """Global model resolution BEFORE target check -> ``(canonical_model_id, variant_id, match_kind)``.

    Precedence:
    1. Exact canonical model ID (``EXACT``)
    2. Exact alias (``ALIAS``)
    3. Strict decimal version-suffix wildcard ``<prefix>.*`` (``VERSION_WILDCARD:<pattern>``)
    """
    model_raw, variant_id = parse_model_selector(selector)
    manifest = load_manifest(config_root)
    models = manifest.get("models") or {}
    alias_map = manifest.get("alias_map") or {}
    wildcard_map = manifest.get("wildcard_map") or {}

    if model_raw in models:
        return model_raw, variant_id, "EXACT"
    if model_raw in alias_map:
        return str(alias_map[model_raw]), variant_id, "ALIAS"

    wc_matches: list[tuple[int, str, str]] = []
    for pat, owner in wildcard_map.items():
        if match_version_wildcard(pat, model_raw):
            wc_matches.append((len(pat), pat, str(owner)))
    if wc_matches:
        wc_matches.sort(key=lambda item: (-item[0], item[1]))
        return wc_matches[0][2], variant_id, f"VERSION_WILDCARD:{wc_matches[0][1]}"

    all_known = sorted(set(models.keys()) | set(alias_map.keys()))
    suggestions = difflib.get_close_matches(model_raw, all_known, n=3, cutoff=0.5)
    avail = ", ".join(sorted(models.keys())) if models else "<none>"
    hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
    raise ConfigValidationError(
        f"unknown HUMMING_TUNE_MODEL={selector!r}.{hint} Available models: {avail}"
    )


def list_models(
    *,
    arch: str | None = None,
    config_root: str | Path = _BUILTIN_CONFIG_DIR,
) -> list[dict[str, Any]]:
    manifest = load_manifest(config_root)
    out: list[dict[str, Any]] = []
    for mid, info in sorted((manifest.get("models") or {}).items()):
        targets = info.get("targets") or {}
        if arch:
            targets = {tk: tv for tk, tv in targets.items() if tv.get("arch") == arch}
            if not targets:
                continue
        out.append({
            "model": mid,
            "aliases": list(info.get("aliases") or []),
            "wildcard_aliases": list(info.get("wildcard_aliases") or []),
            "extends": info.get("extends") or "",
            "deployments": list(info.get("deployments") or []),
            "precisions": list(info.get("precisions") or []),
            "targets": targets,
        })
    return out


def get_model_info(
    selector: str,
    *,
    arch: str | None = None,
    config_root: str | Path = _BUILTIN_CONFIG_DIR,
) -> dict[str, Any]:
    canonical, variant, match_kind = resolve_model_selector(selector, config_root=config_root)
    manifest = load_manifest(config_root)
    info = dict((manifest.get("models") or {})[canonical])
    targets = dict(info.get("targets") or {})
    if arch:
        targets = {tk: tv for tk, tv in targets.items() if tv.get("arch") == arch}
    root = Path(config_root)
    variant_details: dict[str, dict[str, Any]] = {}
    for tk, tv in targets.items():
        fp = root / tv["file"]
        if fp.is_file():
            data = load_config_file(fp)
            for vid, vobj in (data.get("variants") or {}).items():
                v_shapes = sum(
                    len(sm)
                    for fm in (vobj.get("policies") or {}).values()
                    if isinstance(fm, dict)
                    for sm in fm.values()
                    if isinstance(sm, dict)
                )
                variant_details.setdefault(vid, {"description": str(vobj.get("description") or ""), "targets": {}})[
                    "targets"
                ][tk] = v_shapes
    if variant and variant not in variant_details:
        parent_id = str(info.get("extends") or "")
        parent_note = ""
        if parent_id and parent_id in (manifest.get("models") or {}):
            p_info = (manifest.get("models") or {})[parent_id]
            p_vars = {
                v for tv in (p_info.get("targets") or {}).values() for v in (tv.get("variants") or [])
            }
            if variant in p_vars:
                parent_note = f" Parent {parent_id!r} provides {variant!r}, but parent variants are not inherited."
        avail_v = ", ".join(sorted(variant_details.keys())) or "none"
        raise ConfigValidationError(
            f"variant {variant!r} is not defined for model {canonical!r}.{parent_note} "
            f"Available variants for {canonical}: {avail_v}"
        )
    validation_status = "NOT_MODEL_SPECIFIC" if match_kind.startswith("VERSION_WILDCARD") else "MODEL_SPECIFIC"
    return {
        "selector": selector,
        "model": canonical,
        "variant": variant,
        "match_kind": match_kind,
        "validation": validation_status,
        "aliases": list(info.get("aliases") or []),
        "wildcard_aliases": list(info.get("wildcard_aliases") or []),
        "extends": info.get("extends") or "",
        "deployments": list(info.get("deployments") or []),
        "precisions": list(info.get("precisions") or []),
        "targets": targets,
        "variants": variant_details,
    }


def query_schedule_impact(
    family: str,
    schedule: int | str,
    *,
    config_root: str | Path = _BUILTIN_CONFIG_DIR,
) -> dict[str, Any]:
    """L2 Performance Impact Analysis: find all official models/bases referencing a schedule."""
    sid, sname = resolve_schedule_id(family, schedule)
    manifest = load_manifest(config_root)
    refs = list(((manifest.get("schedule_index") or {}).get(family) or {}).get(sname) or [])
    return {
        "family": family,
        "schedule_id": sid,
        "schedule_name": sname,
        "affected_count": len(refs),
        "affected": refs,
    }


def format_env_instructions(
    *,
    output_path: str | Path | None = None,
    model: str = "",
    variant: str = "",
    kind: str = "model",
    available_variants: list[str] | None = None,
    is_official_model: bool = False,
    status: str = "VERIFIED",
    arch: str = "",
    num_cu: int = 0,
    shape_count: int = 0,
    bucket_count: int = 0,
) -> dict[str, Any]:
    """Build structured Deployment Guide Card commands + text banner."""
    base_model = (model or "").strip()
    eff_variant = (variant or "").strip()
    if "@" in base_model:
        bm, bv = base_model.split("@", 1)
        base_model = bm.strip()
        if not eff_variant:
            eff_variant = bv.strip()
    model = base_model
    variant = eff_variant
    selector = f"{model}@{variant}" if (model and variant) else model
    exports: list[str] = []
    rollback: list[str] = []
    notes: list[str] = []

    is_builtin_file = output_path is None
    if output_path is not None:
        try:
            Path(output_path).resolve().relative_to(_BUILTIN_CONFIG_DIR.resolve())
            is_builtin_file = True
        except ValueError:
            is_builtin_file = False

    q_sel = shlex.quote(selector) if selector else "''"
    if status in ("PLANNED", "NEEDS_INPUT", "FAILED") or (
        status in ("PARTIAL", "VERIFIED")
        and not (is_official_model and is_builtin_file)
        and shape_count == 0
        and output_path is not None
    ):
        # Zero deployable overrides produced yet -> show safe default guidance rather than empty external file
        if model and is_official_model:
            exports = [
                "unset HUMMING_TUNE_CONFIG",
                f"export HUMMING_TUNE_MODEL={q_sel}",
                "export HUMMING_TUNE_STRICT=1",
            ]
            notes.append(
                "No additional external overrides committed; using built-in official model policy directly."
            )
        else:
            exports = ["unset HUMMING_TUNE_CONFIG HUMMING_TUNE_MODEL"]
            notes.append(
                "No custom policy overrides committed yet; Humming will safely use Default Pool / Analytical."
            )
        rollback = ["unset HUMMING_TUNE_CONFIG HUMMING_TUNE_MODEL HUMMING_TUNE_STRICT"]
    elif is_official_model and model and is_builtin_file:
        exports = [
            "unset HUMMING_TUNE_CONFIG",
            f"export HUMMING_TUNE_MODEL={q_sel}",
            "export HUMMING_TUNE_STRICT=1",
        ]
        rollback = ["unset HUMMING_TUNE_CONFIG HUMMING_TUNE_MODEL HUMMING_TUNE_STRICT"]
        if not variant and available_variants:
            for v in available_variants:
                notes.append(f"Optional specialized variant: export HUMMING_TUNE_MODEL={shlex.quote(f'{model}@{v}')}")
        notes.append("Zero-config note: installed Default Pool auto-applies non-conflicting top-level policies.")
    elif kind == "patch" and output_path is not None:
        abs_p = shlex.quote(str(Path(output_path).resolve()))
        req_sel = shlex.quote(selector) if selector else "'<base_model>'"
        exports = [
            f"export HUMMING_TUNE_MODEL={req_sel}",
            f"export HUMMING_TUNE_CONFIG={abs_p}",
            "export HUMMING_TUNE_STRICT=1",
        ]
        rollback = ["unset HUMMING_TUNE_CONFIG  # keeps official HUMMING_TUNE_MODEL active"]
        notes.append("Sparse hotfix patch overlays only tuned buckets; unmatched layers use the official model.")
    else:
        abs_p = shlex.quote(str(Path(output_path).resolve())) if output_path is not None else "'<config.json>'"
        if (variant or is_official_model) and model:
            exports = [
                f"export HUMMING_TUNE_MODEL={q_sel}",
                f"export HUMMING_TUNE_CONFIG={abs_p}",
                "export HUMMING_TUNE_STRICT=1",
            ]
        else:
            exports = [
                "unset HUMMING_TUNE_MODEL",
                f"export HUMMING_TUNE_CONFIG={abs_p}",
                "export HUMMING_TUNE_STRICT=1",
            ]
        rollback = ["unset HUMMING_TUNE_CONFIG HUMMING_TUNE_MODEL HUMMING_TUNE_STRICT"]
        if not variant and available_variants and model:
            for v in available_variants:
                notes.append(
                    f"To activate inline variant @{v} in this file: export HUMMING_TUNE_MODEL={shlex.quote(f'{model}@{v}')}"
                )
        if is_official_model and model and not is_builtin_file:
            notes.append(
                f"Once promoted to humming/tune/configs/models/{model}/, unset HUMMING_TUNE_CONFIG and use only HUMMING_TUNE_MODEL={q_sel}."
            )
        notes.append("Restart serving workers (and re-capture HIP Graphs) after updating environment variables.")

    verify_cmd = "humming-tune explain --env --check"
    if arch:
        verify_cmd += f" --arch {arch}"
    if num_cu > 0:
        verify_cmd += f" --num-cu {num_cu}"

    tgt_str = f"{arch} / {num_cu} CU" if (arch and num_cu) else (arch or "auto-detect")
    var_str = ", ".join(available_variants) if available_variants else (variant or "none")
    card_lines = [
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        " Humming Auto-Tune · Deployment Guide",
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        f" Model    : {model or 'custom'} ({kind}) | Target: {tgt_str} | Status: {status}",
        f" Policies : {shape_count} shapes / {bucket_count} buckets | Variants: {var_str}",
        "",
        " # 1) Deploy (copy & paste)",
        *[f" {c}" for c in exports],
        "",
        " # 2) Verify loaded resolution",
        f" {verify_cmd}",
        "",
        " # 3) Rollback",
        *[f" {c}" for c in rollback],
    ]
    if notes:
        card_lines.append("")
        for n_line in notes:
            card_lines.append(f" Note: {n_line}")
    card_lines.append("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

    return {
        "status": status,
        "kind": kind,
        "exports": exports,
        "verify_cmd": verify_cmd,
        "rollback": rollback,
        "notes": notes,
        "card": "\n".join(card_lines),
    }


def _resolve_config_in_dir(directory: Path, arch: str, num_cu: int | None) -> Path:
    if not directory.is_dir():
        raise ConfigValidationError(f"tuning config directory does not exist: {directory}")
    if num_cu is not None:
        canonical = directory / f"{target_key(arch, num_cu)}.json"
        if canonical.is_file():
            return canonical
    candidates = sorted(
        p for p in directory.glob("*.json")
        if p.is_file() and p.name != "manifest.json" and not p.name.startswith(".")
    )
    if not candidates:
        raise ConfigValidationError(f"no .json config files found in directory: {directory}")
    matches: list[Path] = []
    for cand in candidates:
        try:
            data = load_config_file(cand)
        except ConfigValidationError:
            continue
        tgt = data.get("target") or (data.get("meta") or {}).get("target")
        if not isinstance(tgt, dict):
            continue
        if tgt.get("arch") == arch and (num_cu is None or tgt.get("num_cu") == num_cu):
            matches.append(cand)
    if not matches:
        raise ConfigValidationError(
            f"no tuning config matching arch={arch}"
            + (f", num_cu={num_cu}" if num_cu is not None else "")
            + f" in directory {directory}"
        )
    if len(matches) > 1:
        names = ", ".join(m.name for m in matches)
        raise ConfigValidationError(
            f"ambiguous tuning configs matching arch={arch}, num_cu={num_cu} in {directory}: {names}"
        )
    return matches[0]


def _diagnose_zero_hit(
    snapshot: LoadedPolicySnapshot,
    observed: list[tuple[str, str, int, int, int]],
) -> str:
    if not observed or not snapshot.policies:
        return "Config has no matching entries for observed workloads."
    obs_experts = {e for _, m, e, _, _ in observed if m != "dense"}
    cfg_experts: set[int] = set()
    cfg_nk: set[tuple[int, int]] = set()
    obs_nk = {(n, k) for _, _, _, n, k in observed}
    cfg_families: set[str] = set()
    obs_families = {f for f, _, _, _, _ in observed}
    for (fam, mode, sk) in snapshot.policies:
        cfg_families.add(fam)
        try:
            e, n, k, _, _ = parse_shape_key(fam, mode, sk)
            cfg_nk.add((n, k))
            if mode != "dense":
                cfg_experts.add(e)
        except ConfigValidationError:
            pass
    hints: list[str] = []
    if obs_families and not (obs_families & cfg_families):
        hints.append(
            f"precision/family mismatch: runtime uses {sorted(obs_families)}, "
            f"config defines {sorted(cfg_families)}"
        )
    if obs_experts and cfg_experts and not (obs_experts & cfg_experts):
        hints.append(f"Likely mismatch: E_local={sorted(obs_experts)}, config expects E_local={sorted(cfg_experts)}")
    elif obs_nk and cfg_nk and not (obs_nk & cfg_nk):
        hints.append("(N,K) shapes do not overlap (TP/model size mismatch)")
    return "; ".join(hints) if hints else "Observed (family, mode, shape, M) did not hit any config bucket."


def validate_config(
    path: str | Path,
    *,
    arch: str | None = None,
    num_cu: int | None = None,
    strict: bool = False,
    check_source_drift: bool = False,
    forbid_deprecated: bool = False,
    trace_workloads: list[Any] | None = None,
    is_official: bool = False,
) -> ValidationReport:
    """Validate a config JSON file or directory against the 3-tier validation matrix."""
    p = Path(path)
    if not p.exists():
        return ValidationReport(path=str(p), errors=[f"tuning config path does not exist: {p}"])
    if p.is_dir():
        # If validating the official configs root (contains base/ or models/), run full compiler validation too!
        if (p / "base").is_dir() or (p / "models").is_dir():
            built = build_defaults_and_manifest(p, write=False)
            agg = ValidationReport(path=str(p), name=p.name)
            agg.errors.extend(built["errors"])
            for c in built["conflicts"]:
                agg.errors.append(
                    f"unresolved Default Pool conflict on {c['target']} {c['family']}/{c['mode']}/{c['shape_key']} "
                    f"M=[{c['m_min']},{c['m_max']}]: {c['candidates']}"
                )
            seen_errs = set(agg.errors)
            for sub_dir_name in ("base", "models"):
                sd = p / sub_dir_name
                if sd.is_dir():
                    for cand in sorted(c for c in sd.rglob("*.json") if not c.name.startswith(".")):
                        sub = validate_config(
                            cand, strict=strict, check_source_drift=check_source_drift,
                            forbid_deprecated=forbid_deprecated, is_official=True,
                        )
                        rel = str(cand.relative_to(p))
                        for e in sub.errors:
                            prefixed = f"{rel}: {e}"
                            if e not in seen_errs and prefixed not in seen_errs:
                                seen_errs.add(prefixed)
                                agg.errors.append(prefixed)
                        agg.warnings.extend(f"{rel}: {w}" for w in sub.warnings)
                        agg.fingerprint_mismatches.extend(sub.fingerprint_mismatches)
                        agg.deprecated_schedules.extend(sub.deprecated_schedules)
                        agg.shape_count += sub.shape_count
                        agg.bucket_count += sub.bucket_count
                        agg.variant_count += sub.variant_count
            return agg

        if arch is None:
            jsons = sorted(
                c for c in p.rglob("*.json")
                if c.is_file() and c.name != "manifest.json" and not c.name.startswith(".")
            )
            if not jsons:
                return ValidationReport(path=str(p), errors=[f"no .json files found in directory {p}"])
            agg = ValidationReport(path=str(p), name=p.name)
            for cand in jsons:
                sub = validate_config(
                    cand,
                    strict=strict,
                    check_source_drift=check_source_drift,
                    forbid_deprecated=forbid_deprecated,
                    trace_workloads=trace_workloads,
                    is_official=is_official,
                )
                rel = str(cand.relative_to(p))
                agg.errors.extend(f"{rel}: {e}" for e in sub.errors)
                agg.warnings.extend(f"{rel}: {w}" for w in sub.warnings)
                agg.fingerprint_mismatches.extend(sub.fingerprint_mismatches)
                agg.deprecated_schedules.extend(sub.deprecated_schedules)
                agg.shape_count += sub.shape_count
                agg.bucket_count += sub.bucket_count
                agg.variant_count += sub.variant_count
            return agg
        try:
            p = _resolve_config_in_dir(p, arch, num_cu)
        except ConfigValidationError as exc:
            return ValidationReport(path=str(p), errors=[str(exc)])

    try:
        data = load_config_file(p)
    except ConfigValidationError as exc:
        return ValidationReport(path=str(p), errors=[str(exc)])

    snap, report = _compile_config_dict(
        data,
        source="model" if is_official else "external",
        path=str(p),
        expected_arch=arch,
        expected_num_cu=num_cu,
        strict=strict,
        check_source_drift=check_source_drift,
        forbid_deprecated=forbid_deprecated,
    )
    if snap is None:
        return report

    if trace_workloads is not None:
        from humming.tune.recorder import parse_point_key

        total_w = 0
        hit_w = 0
        total_freq = 0
        hit_freq = 0
        missed_keys: list[str] = []
        observed_tuples: list[tuple[str, str, int, int, int]] = []
        for w in trace_workloads:
            if w.arch and w.arch != snap.arch:
                continue
            if getattr(w, "num_cu", 0) and int(w.num_cu) != snap.num_cu:
                continue
            if w.family == "w8a8_fp8" and (
                "e5m2" in getattr(w, "a_dtype", "").lower() or "e5m2" in getattr(w, "b_dtype", "").lower()
            ):
                continue
            total_w += 1
            observed_tuples.append((w.family, w.gemm_type, w.experts, w.n, w.k))
            sk = make_shape_key(
                w.family, w.gemm_type, w.experts, w.n, w.k,
                group_size=getattr(w, "group_size", 0),
                block_size=getattr(w, "block_size", 0),
            )
            pol = snap.policies.get((w.family, w.gemm_type, sk))
            if pol is None:
                pol = snap.policies.get((w.family, w.gemm_type, make_shape_key(w.family, w.gemm_type, w.experts, w.n, w.k)))
            w_out_dt = getattr(w, "out_dtype", "bfloat16") or "bfloat16"

            point_counts = getattr(w, "point_counts", None) or {}
            if point_counts:
                points = [(parse_point_key(pk)[0], parse_point_key(pk)[1], max(1, int(f))) for pk, f in point_counts.items()]
            else:
                m_counts = getattr(w, "m_counts", None) or {}
                vm_default = getattr(w, "valid_shape_m", 0)
                if m_counts:
                    points = [(int(m), vm_default, max(1, int(f))) for m, f in m_counts.items()]
                else:
                    points = [(max(1, getattr(w, "rows", 1)), vm_default, max(1, int(getattr(w, "count", 1))))]

            w_total_f = 0
            w_hit_f = 0
            for p_rows, p_vm, p_freq in points:
                w_total_f += p_freq
                eff_m = effective_m_for_policy(w.gemm_type, w.experts, p_rows, p_vm)
                if pol is not None:
                    matched = pol.match(eff_m, w_out_dt)
                    if matched is not None and not validate_schedule_entry(
                        family=w.family, arch=snap.arch, mode=w.gemm_type, experts=w.experts,
                        n=w.n, k=w.k, m_min=eff_m, m_max=eff_m, schedule_id=matched.schedule_id,
                        ctas=matched.ctas, ctas_mode=matched.ctas_mode,
                        group_size=getattr(w, "group_size", 0), block_size=getattr(w, "block_size", 0),
                        out_dtype=w_out_dt,
                    ):
                        w_hit_f += p_freq
            total_freq += w_total_f
            hit_freq += w_hit_f
            if w_hit_f == w_total_f and w_total_f > 0:
                hit_w += 1
            else:
                missed_keys.append(f"{w.family}/{w.gemm_type}/{sk}")

        if total_w == 0:
            report.trace_coverage = {
                "total_workloads": 0,
                "hit_workloads": 0,
                "weighted_coverage_pct": 0.0,
                "missed": [],
            }
            msg = f"0/{len(trace_workloads)} trace workloads matched config target ({snap.arch}/{snap.num_cu}CU)"
            if strict:
                report.errors.append(msg)
            else:
                report.warnings.append(msg)
        else:
            cov_pct = (100.0 * hit_freq / total_freq) if total_freq > 0 else 100.0
            report.trace_coverage = {
                "total_workloads": total_w,
                "hit_workloads": hit_w,
                "weighted_coverage_pct": round(cov_pct, 2),
                "missed": missed_keys[:20],
            }
            if total_w > 0 and hit_freq == 0:
                diag = _diagnose_zero_hit(snap, observed_tuples)
                msg = f"external config matched 0/{total_w} trace workloads ({diag})"
                if strict:
                    report.errors.append(msg)
                else:
                    report.warnings.append(msg)
            elif missed_keys:
                msg = f"{len(missed_keys)}/{total_w} trace workloads not fully covered by config (weighted coverage {cov_pct:.1f}%)"
                if strict and snap.kind != "patch":
                    report.errors.append(msg)
                else:
                    report.warnings.append(msg)

    return report


def diff_configs(old_path: str | Path, new_path: str | Path) -> dict[str, Any]:
    """Compare two HCU tuning config JSONs (including inline variants) and return structured diff."""
    old_data = load_config_file(old_path)
    new_data = load_config_file(new_path)
    old_snap, old_rep = _compile_config_dict(old_data, source="external", path=str(old_path))
    new_snap, new_rep = _compile_config_dict(new_data, source="external", path=str(new_path))
    if old_snap is None:
        raise ConfigValidationError(f"invalid old config {old_path}: {'; '.join(old_rep.errors)}")
    if new_snap is None:
        raise ConfigValidationError(f"invalid new config {new_path}: {'; '.join(new_rep.errors)}")

    def _fmt_ranges(pol: CompiledShapePolicy) -> list[dict[str, Any]]:
        return [
            {
                "m_min": r.m_min,
                "m_max": r.m_max,
                "schedule": r.schedule_name,
                "schedule_id": r.schedule_id,
                "ctas": r.ctas,
                "ctas_mode": r.ctas_mode,
                "out_dtype": r.out_dtype,
            }
            for r in pol.ranges
        ]

    old_keys = set(old_snap.policies.keys())
    new_keys = set(new_snap.policies.keys())
    added = []
    removed = []
    changed = []
    for k in sorted(new_keys - old_keys):
        added.append({"family": k[0], "mode": k[1], "shape_key": k[2], "new": _fmt_ranges(new_snap.policies[k])})
    for k in sorted(old_keys - new_keys):
        removed.append({"family": k[0], "mode": k[1], "shape_key": k[2], "old": _fmt_ranges(old_snap.policies[k])})
    for k in sorted(old_keys & new_keys):
        o_r = _fmt_ranges(old_snap.policies[k])
        n_r = _fmt_ranges(new_snap.policies[k])
        if o_r != n_r:
            changed.append({"family": k[0], "mode": k[1], "shape_key": k[2], "old": o_r, "new": n_r})

    variant_changes: dict[str, Any] = {}
    for vid in sorted(set(old_snap.variants.keys()) | set(new_snap.variants.keys())):
        ov = old_snap.variants.get(vid, {})
        nv = new_snap.variants.get(vid, {})
        o_fmt = {f"{k[0]}/{k[1]}/{k[2]}": _fmt_ranges(v) for k, v in sorted(ov.items())}
        n_fmt = {f"{k[0]}/{k[1]}/{k[2]}": _fmt_ranges(v) for k, v in sorted(nv.items())}
        if o_fmt != n_fmt:
            variant_changes[vid] = {"old_shapes": len(o_fmt), "new_shapes": len(n_fmt)}

    meta_changes: dict[str, Any] = {}
    for field_name, o_v, n_v in (
        ("name", old_snap.name, new_snap.name),
        ("kind", old_snap.kind, new_snap.kind),
        ("arch", old_snap.arch, new_snap.arch),
        ("num_cu", old_snap.num_cu, new_snap.num_cu),
        ("extends", old_snap.extends, new_snap.extends),
        ("aliases", list(old_snap.aliases), list(new_snap.aliases)),
        ("kernel_fingerprint", dict(old_snap.fingerprints), dict(new_snap.fingerprints)),
    ):
        if o_v != n_v:
            meta_changes[field_name] = {"old": o_v, "new": n_v}

    return {
        "old": {"path": str(old_path), "name": old_snap.name, "id": old_snap.config_id},
        "new": {"path": str(new_path), "name": new_snap.name, "id": new_snap.config_id},
        "meta_changes": meta_changes,
        "variant_changes": variant_changes,
        "added": added,
        "removed": removed,
        "changed": changed,
        "summary": {
            "added": len(added),
            "removed": len(removed),
            "changed": len(changed),
            "unchanged": len(old_keys & new_keys) - len(changed),
        },
    }


def run_doctor(config_root: str | Path = _BUILTIN_CONFIG_DIR) -> dict[str, Any]:
    """Offline long-term health check across official ``base/`` and ``models/`` configs."""
    root = Path(config_root)
    built = build_defaults_and_manifest(root, write=False)
    issues: list[dict[str, str]] = []

    for err in built["errors"]:
        issues.append({"severity": "ERROR", "category": "validation", "detail": err})
    for c in built["conflicts"]:
        issues.append({
            "severity": "ERROR",
            "category": "default_pool_conflict",
            "detail": f"{c['target']} {c['family']}/{c['mode']}/{c['shape_key']} M=[{c['m_min']},{c['m_max']}]",
        })

    # Inspect individual files for DEPRECATED schedules, STALE source_sha, redundant/empty models
    checked_files = 0
    for sub in ("base", "models"):
        sd = root / sub
        if not sd.is_dir():
            continue
        for fp in sorted(f for f in sd.rglob("*.json") if not f.name.startswith(".")):
            checked_files += 1
            rep = validate_config(fp, check_source_drift=True, is_official=True)
            rel = str(fp.relative_to(root))
            for err in rep.errors:
                if "source_sha drift for " in err:
                    continue  # reported under STALE source_sha_drift below
                issues.append({"severity": "ERROR", "category": "validation", "detail": f"{rel}: {err}"})
            for dep in rep.deprecated_schedules:
                issues.append({"severity": "WARNING", "category": "deprecated_schedule", "detail": f"{rel}: {dep}"})
            for fam in rep.fingerprint_mismatches:
                issues.append({
                    "severity": "STALE",
                    "category": "source_sha_drift",
                    "detail": f"{rel}: {fam} source_sha differs from current .cu sources",
                })
            if sub == "models" and rep.shape_count == 0 and rep.variant_count == 0:
                issues.append({
                    "severity": "INFO",
                    "category": "empty_model",
                    "detail": f"{rel}: defines 0 top-level and 0 variant policies",
                })

    has_error = any(i["severity"] == "ERROR" for i in issues)
    return {
        "ok": not has_error,
        "config_root": str(root),
        "checked_files": checked_files,
        "models_count": len((built["manifest"].get("models") or {})),
        "targets": built["manifest"].get("targets") or [],
        "issues": issues,
    }


def migrate_configs(
    source_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    to_schema: int = SCHEMA_VERSION,
    family: str | None = None,
    to_abi: int | None = None,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Idempotent, non-destructive config normalizer/migrator (defaults to dry-run preview)."""
    if to_schema != SCHEMA_VERSION:
        raise ConfigValidationError(f"unsupported target schema_version={to_schema} (supported: {SCHEMA_VERSION})")
    src = Path(source_path)
    if not src.exists():
        raise ConfigValidationError(f"migration source path does not exist: {src}")
    files = [src] if src.is_file() else sorted(
        f for f in src.rglob("*.json") if f.name != "manifest.json" and not f.name.startswith(".")
    )
    results: list[dict[str, Any]] = []

    for fp in files:
        raw = load_config_file(fp)
        migrated = copy.deepcopy(raw)
        migrated["schema_version"] = to_schema
        migrated.setdefault("schedule_version", SCHEDULE_VERSION)
        meta = migrated.setdefault("meta", {})
        meta.setdefault("kind", "model")
        status = "LOSSLESS"

        if family and to_abi is not None:
            f_spec = FAMILY_REGISTRY.require(family)
            fabi = meta.setdefault("family_abi", {})
            old_abi = int(fabi.get(family, 1))
            if old_abi != to_abi:
                fabi[family] = int(to_abi)
                status = "NEEDS_REVALIDATION"
        else:
            for fam_k, abi_v in (meta.get("family_abi") or {}).items():
                f_spec = FAMILY_REGISTRY.get(str(fam_k))
                if f_spec is not None and int(abi_v) != f_spec.current_abi:
                    status = "NEEDS_REVALIDATION"
                    break

        # Normalize legacy kernel_fingerprint into meta.tuning.source_sha without dropping anything
        fps = _extract_source_sha_map(meta)
        if fps:
            meta.setdefault("tuning", {})["source_sha"] = fps

        changed = migrated != raw
        rel = fp.name if src.is_file() else str(fp.relative_to(src))
        out_fp: Path | None = None
        if not dry_run and output_dir is not None:
            out_base = Path(output_dir)
            out_fp = (out_base / fp.name) if src.is_file() else (out_base / rel)
            out_fp.parent.mkdir(parents=True, exist_ok=True)
            out_fp.write_text(json.dumps(migrated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        results.append({
            "file": rel,
            "status": status,
            "changed": changed,
            "written_to": str(out_fp) if out_fp is not None else None,
        })

    return {
        "ok": True,
        "dry_run": dry_run,
        "to_schema": to_schema,
        "files_processed": len(results),
        "results": results,
    }


def export_base_config(
    arch: str,
    *,
    exclude_shapes: set[tuple[str, str, str]] | None = None,
) -> dict[str, Any]:
    """Losslessly export in-code calibrated HCU strategy tables for ``arch`` to v1 JSON."""
    if arch not in ("gfx936", "gfx938"):
        raise ValueError(f"unsupported HCU arch {arch!r}")

    from humming.tune import hcu

    excl = exclude_shapes or set()
    num_cu = 80 if arch == "gfx936" else 64
    policies: dict[str, dict[str, dict[str, Any]]] = {}

    def _add_table(
        family: str,
        mode: str,
        table: dict[Any, Any],
        *,
        out_dtype: str = "",
    ) -> None:
        if not table:
            return
        for raw_key, buckets in sorted(table.items()):
            if mode == "dense":
                n, k = raw_key
                experts = 1
            else:
                experts, n, k = raw_key
            sk = make_shape_key(family, mode, experts, n, k)
            if (family, mode, sk) in excl:
                continue
            json_buckets = []
            for max_m, sched_enum, ctas_per_cu in buckets:
                _, sname = resolve_schedule_id(family, int(sched_enum))
                m_lim = None if max_m >= _INF_M else int(max_m)
                json_buckets.append([m_lim, sname, int(ctas_per_cu)])
            entry: dict[str, Any] = {
                "m_min": 1,
                "ctas_mode": "per_cu",
                "buckets": json_buckets,
            }
            if out_dtype:
                entry["out_dtype"] = out_dtype
            policies.setdefault(family, {}).setdefault(mode, {})[sk] = entry

    if arch == "gfx936":
        _add_table("w4a8_int8", "grouped_contiguous", hcu.GFX936_W4A8_CONTIGUOUS_TABLE)
        _add_table("w4a8_int8", "grouped_masked", hcu.GFX936_W4A8_MASKED_TABLE)
        _add_table("w4a8_int8", "dense", hcu.GFX936_W4A8_DENSE_TABLE)
        _add_table("w4a8_int8", "indexed", hcu.GFX936_W4A8_INDEXED_TABLE)
        _add_table("w8a8_int8", "grouped_contiguous", hcu.GFX936_W8A8_CONTIGUOUS_TABLE)
        _add_table("w8a8_int8", "grouped_masked", hcu.GFX936_W8A8_MASKED_TABLE)
        _add_table("w8a8_int8", "dense", hcu.GFX936_W8A8_DENSE_TABLE)
        _add_table("w8a8_int8", "indexed", hcu.GFX936_W8A8_INDEXED_TABLE)
        _add_table("w4a16_bf16", "grouped_contiguous", hcu.GFX936_W4A16_CONTIGUOUS_TABLE)
        _add_table("w4a16_bf16", "grouped_masked", hcu.GFX936_W4A16_MASKED_TABLE)
        _add_table("w4a16_bf16", "dense", hcu.GFX936_W4A16_DENSE_TABLE)
        _add_table("w4a16_bf16", "indexed", hcu.GFX936_W4A16_INDEXED_TABLE)
        precisions = ["w4a8_int8", "w8a8_int8", "w4a16_bf16", "w16a16"]
    else:
        from humming.ops.hip_w16a16 import GFX938_W16A16_CONTIGUOUS_TABLE, GFX938_W16A16_MASKED_TABLE

        _add_table("w4a8_int8", "grouped_contiguous", hcu.GFX938_W4A8_CONTIGUOUS_TABLE)
        _add_table("w4a8_int8", "grouped_masked", hcu.GFX938_W4A8_MASKED_TABLE)
        _add_table("w4a8_int8", "dense", hcu.GFX938_W4A8_DENSE_TABLE)
        _add_table("w4a8_int8", "indexed", hcu.GFX938_W4A8_INDEXED_TABLE)
        _add_table("w8a8_int8", "grouped_contiguous", hcu.GFX938_W8A8_INT8_CONTIGUOUS_TABLE)
        _add_table("w8a8_int8", "grouped_masked", hcu.GFX938_W8A8_INT8_MASKED_TABLE)
        _add_table("w8a8_int8", "dense", hcu.GFX938_W8A8_COMMON_DENSE_TABLE)

        all_w8_dense_keys = sorted(
            set(hcu.GFX938_W8A8_INT8_DECODE_TABLE.keys()) | set(hcu.GFX938_W8A8_INT8_PREFILL_TABLE.keys())
        )
        for n, k in all_w8_dense_keys:
            sk = make_shape_key("w8a8_int8", "dense", 1, n, k)
            if ("w8a8_int8", "dense", sk) in excl:
                continue
            dec_b = hcu.GFX938_W8A8_INT8_DECODE_TABLE.get((n, k), ())
            pre_b = hcu.GFX938_W8A8_INT8_PREFILL_TABLE.get((n, k), ())
            combined: list[list[Any]] = []
            for max_m, sched_enum, ctas_per_cu in dec_b:
                _, sname = resolve_schedule_id("w8a8_int8", int(sched_enum))
                combined.append([None if max_m >= _INF_M else int(max_m), sname, int(ctas_per_cu)])
            for max_m, sched_enum, ctas_per_cu in pre_b:
                _, sname = resolve_schedule_id("w8a8_int8", int(sched_enum))
                combined.append([None if max_m >= _INF_M else int(max_m), sname, int(ctas_per_cu)])
            if combined:
                policies.setdefault("w8a8_int8", {}).setdefault("dense", {})[sk] = {
                    "m_min": 1,
                    "ctas_mode": "per_cu",
                    "out_dtype": "bfloat16",
                    "buckets": combined,
                }

        _add_table("w8a8_int8", "indexed", hcu.GFX938_W8A8_INDEXED_TABLE)
        _add_table("w8a8_fp8", "grouped_contiguous", hcu.GFX938_W8A8_FP8_CONTIGUOUS_TABLE)
        _add_table("w8a8_fp8", "grouped_masked", hcu.GFX938_W8A8_FP8_MASKED_TABLE)
        _add_table("w8a8_fp8", "dense", hcu.GFX938_W8A8_FP8_DENSE_TABLE)
        _add_table("w8a8_fp8", "indexed", hcu.GFX938_W8A8_INDEXED_TABLE)
        _add_table("w4a16_bf16", "grouped_contiguous", hcu.GFX938_W4A16_CONTIGUOUS_TABLE)
        _add_table("w4a16_bf16", "grouped_masked", hcu.GFX938_W4A16_MASKED_TABLE)
        _add_table("w4a16_bf16", "dense", hcu.GFX938_W4A16_DENSE_TABLE)
        _add_table("w4a16_bf16", "indexed", hcu.GFX938_W4A16_INDEXED_TABLE)
        _add_table("w16a16", "grouped_masked", GFX938_W16A16_MASKED_TABLE)
        _add_table("w16a16", "grouped_contiguous", GFX938_W16A16_CONTIGUOUS_TABLE)
        precisions = ["w4a8_int8", "w8a8_int8", "w8a8_fp8", "w4a16_bf16", "w16a16"]

    fps = compute_kernel_fingerprints(tuple(precisions))
    total_shapes = sum(len(sm) for fm in policies.values() for sm in fm.values())
    return {
        "schema_version": SCHEMA_VERSION,
        "schedule_version": SCHEDULE_VERSION,
        "name": f"base_{arch}_{num_cu}cu",
        "target": {"arch": arch, "num_cu": num_cu},
        "meta": {
            "kind": "model",
            "model": "base",
            "precisions": precisions,
            "family_abi": {f: 1 for f in precisions},
            "kernel_fingerprint": fps,
            "tuning": {
                "status": "base_calibrated",
                "preset": "calibrated",
                "verified_workloads": total_shapes,
                "source_sha": fps,
            },
        },
        "policies": policies,
    }


export_builtin_config = export_base_config


# ---------------------------------------------------------------------------
# Runtime TLS, CTA Resolution, 5-Layer HcuConfigManager & Explain
# ---------------------------------------------------------------------------


_CONFIG_GENERATION = 0
_CONFIG_GEN_LOCK = threading.Lock()
_BYPASS_TLS = threading.local()


def set_last_decision_source(source: str) -> None:
    _BYPASS_TLS.last_source = source


def get_last_decision_source() -> str:
    return getattr(_BYPASS_TLS, "last_source", "")


def get_config_generation() -> int:
    return _CONFIG_GENERATION


def is_external_config_bypassed() -> bool:
    return getattr(_BYPASS_TLS, "depth", 0) > 0


def is_model_config_bypassed() -> bool:
    return getattr(_BYPASS_TLS, "model_depth", 0) > 0


def is_all_config_bypassed() -> bool:
    return getattr(_BYPASS_TLS, "all_depth", 0) > 0


def is_observation_recording_suppressed() -> bool:
    return getattr(_BYPASS_TLS, "suppress_obs", 0) > 0


@contextmanager
def suppress_observation_recording() -> Iterator[None]:
    depth = getattr(_BYPASS_TLS, "suppress_obs", 0)
    _BYPASS_TLS.suppress_obs = depth + 1
    try:
        yield
    finally:
        _BYPASS_TLS.suppress_obs = depth


@contextmanager
def bypass_external_config(*, also_bypass_model: bool = False, bypass_all: bool = False) -> Iterator[None]:
    depth = getattr(_BYPASS_TLS, "depth", 0)
    m_depth = getattr(_BYPASS_TLS, "model_depth", 0)
    a_depth = getattr(_BYPASS_TLS, "all_depth", 0)
    _BYPASS_TLS.depth = depth + 1
    if also_bypass_model or bypass_all:
        _BYPASS_TLS.model_depth = m_depth + 1
    if bypass_all:
        _BYPASS_TLS.all_depth = a_depth + 1
    try:
        yield
    finally:
        _BYPASS_TLS.depth = depth
        if also_bypass_model or bypass_all:
            _BYPASS_TLS.model_depth = m_depth
        if bypass_all:
            _BYPASS_TLS.all_depth = a_depth


@contextmanager
def bypass_all_configs() -> Iterator[None]:
    with bypass_external_config(also_bypass_model=True, bypass_all=True):
        yield


def resolve_ctas_for_lookup(
    *,
    family: str,
    res: LookupResult,
    cu_count: int,
    mode: str,
    experts: int,
    n: int,
    m_per_expert: int,
    arch: str = "",
) -> int:
    ctas = int(res.ctas)
    if res.ctas_mode != "per_cu" or ctas <= 0:
        return max(0, min(65535, ctas))
    if mode == "indexed" or family == "w16a16" or family not in FAMILIES:
        return max(1, min(65535, ctas * max(1, cu_count)))
    from humming.tune.hcu import (
        W4A8ScheduleId,
        W4A16ScheduleId,
        W8A8ScheduleId,
        _clamp_persistent_ctas,
        _clamp_w4a16_persistent_ctas,
    )

    eff_e = 1 if mode == "dense" else max(1, experts)
    if family == "w4a16_bf16":
        return _clamp_w4a16_persistent_ctas(
            W4A16ScheduleId(res.schedule_id), ctas, cu_count, eff_e, n, m_per_expert
        )
    sched_enum = W8A8ScheduleId(res.schedule_id) if family.startswith("w8a8") else W4A8ScheduleId(res.schedule_id)
    # Match gfx938 prefill table grid stability across point and get_configs() queries.
    clamp_m = (
        res.m_max
        if (arch == "gfx938" and mode == "dense" and family == "w8a8_int8" and res.m_min > 48 and res.m_max is not None)
        else m_per_expert
    )
    return _clamp_persistent_ctas(sched_enum, ctas, cu_count, eff_e, n, clamp_m)


def _match_policy_map(
    policies: Mapping[tuple[str, str, str], CompiledShapePolicy],
    *,
    family: str,
    arch: str,
    mode: str,
    experts: int,
    n: int,
    k: int,
    m: int,
    sk_candidates: list[str],
    group_size: int,
    block_size: int,
    out_dtype: str,
) -> tuple[str, CompiledRange] | None:
    for sk in sk_candidates:
        pol = policies.get((family, mode, sk))
        if pol is None:
            continue
        matched = pol.match(m, out_dtype)
        if matched is None:
            continue
        errs = validate_schedule_entry(
            family=family, arch=arch, mode=mode, experts=experts, n=n, k=k,
            m_min=m, m_max=m, schedule_id=matched.schedule_id,
            ctas=matched.ctas, ctas_mode=matched.ctas_mode,
            group_size=group_size, block_size=block_size, out_dtype=out_dtype,
        )
        if not errs:
            return sk, matched
    return None


def _external_model_matches_selector(snap: LoadedPolicySnapshot, req_model: str, config_root: Path) -> bool:
    """Verify whether an external ``kind=model`` or ``kind=patch`` file matches ``req_model``."""
    if snap.kind == "patch":
        if not snap.model_id or snap.model_id in ("custom", "test_model", "external", "default_pool", "base"):
            return False
    elif not snap.model_id or snap.model_id in ("custom", "test_model", "external"):
        return True

    # Prefer global canonical resolution first so local broad aliases cannot swallow another official model
    try:
        c_req, _, _ = resolve_model_selector(req_model, config_root=config_root)
    except ConfigValidationError:
        c_req = ""
    try:
        c_ext, _, _ = resolve_model_selector(snap.model_id, config_root=config_root)
    except ConfigValidationError:
        c_ext = ""
    if c_req and c_ext:
        return c_req == c_ext

    if snap.model_id == req_model or req_model in snap.aliases:
        return True
    for a in snap.aliases:
        if match_version_wildcard(a, req_model):
            return True
    return False


class HcuConfigManager:
    """Process-local immutable snapshot manager implementing the finalized 5-layer lookup chain."""

    def __init__(self, config_root: str | Path = _BUILTIN_CONFIG_DIR) -> None:
        self._config_root = Path(config_root)
        self._lock = threading.Lock()
        self._external_cache: dict[tuple[str, str, int | None, bool], LoadedPolicySnapshot | None] = {}
        self._model_cache: dict[tuple[str, str, int], LoadedPolicySnapshot] = {}
        self._base_cache: dict[tuple[str, int], LoadedPolicySnapshot | None] = {}
        self._default_pool_cache: dict[tuple[str, int], LoadedPolicySnapshot | None] = {}
        self._logged_loads: set[tuple[str, str]] = set()
        self._observed: dict[tuple[str, str, str], dict[tuple[str, str, str, int, int, int], str]] = {}
        self._generation: int = 0

    @property
    def config_root(self) -> Path:
        return self._config_root

    def reset(self, *, config_root: str | Path | None = None) -> None:
        global _CONFIG_GENERATION
        with self._lock:
            self._generation += 1
            if config_root is not None:
                self._config_root = Path(config_root)
            self._external_cache.clear()
            self._model_cache.clear()
            self._base_cache.clear()
            self._default_pool_cache.clear()
            self._logged_loads.clear()
            self._observed.clear()
        clear_compiled_bundle_cache()
        with _CONFIG_GEN_LOCK:
            _CONFIG_GENERATION += 1

    @staticmethod
    def is_strict() -> bool:
        val = os.environ.get("HUMMING_TUNE_STRICT", "0").strip().lower()
        return val in ("1", "true", "yes", "on")

    @staticmethod
    def configured_path() -> str:
        return os.environ.get("HUMMING_TUNE_CONFIG", "").strip()

    @staticmethod
    def configured_model() -> str:
        return os.environ.get("HUMMING_TUNE_MODEL", "").strip()

    def _log_once(self, snap: LoadedPolicySnapshot, tag: str = "") -> None:
        log_key = (snap.config_id, f"{tag}:{snap.path}")
        if log_key not in self._logged_loads:
            self._logged_loads.add(log_key)
            extra = f" ({tag})" if tag else ""
            rank = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))
            logger.info(
                "[Humming] Loaded %s%s | rank=%s | %s/%dCU | kind=%s | %d shapes | %d buckets | id=%s",
                snap.name, extra, rank, snap.arch, snap.num_cu, snap.kind,
                snap.shape_count, snap.bucket_count, snap.config_id,
            )
            for w in snap.warnings:
                logger.warning("[Humming] %s", w)

    def get_external(
        self,
        arch: str,
        num_cu: int | None = None,
        *,
        config_path: str | Path | None = None,
        strict: bool | None = None,
    ) -> LoadedPolicySnapshot | None:
        raw_path = str(config_path) if config_path is not None else self.configured_path()
        if not raw_path:
            return None
        eff_strict = self.is_strict() if strict is None else strict
        cache_key = (raw_path, arch, num_cu, eff_strict)
        with self._lock:
            if cache_key in self._external_cache:
                return self._external_cache[cache_key]
            gen_before = self._generation
            root_before = self._config_root

        p = Path(raw_path)
        if not p.exists():
            raise ConfigValidationError(f"HUMMING_TUNE_CONFIG path does not exist: {p}")
        if p.is_dir():
            p = _resolve_config_in_dir(p, arch, num_cu)
        data = load_config_file(p)
        snap, report = _compile_config_dict(
            data,
            source="external",
            path=str(p),
            expected_arch=arch,
            expected_num_cu=num_cu,
            strict=eff_strict,
            check_source_drift=False,
        )
        if snap is None:
            raise ConfigValidationError(f"invalid HUMMING_TUNE_CONFIG {p}: {'; '.join(report.errors)}")

        with self._lock:
            if self._generation == gen_before and self._config_root == root_before:
                self._external_cache[cache_key] = snap
                self._log_once(snap, f"L4 external:{snap.kind}")
        return snap

    def _load_model_snapshot(self, canonical_model: str, arch: str, num_cu: int) -> LoadedPolicySnapshot:
        ckey = (canonical_model, arch, num_cu)
        with self._lock:
            cached = self._model_cache.get(ckey)
            if cached is not None:
                return cached
            gen_before = self._generation
            root_before = self._config_root
        tkey = target_key(arch, num_cu)
        p = root_before / "models" / canonical_model / f"{tkey}.json"
        if not p.is_file():
            mdir = root_before / "models" / canonical_model
            supported = sorted(c.stem for c in mdir.glob("*.json") if not c.name.startswith(".")) if mdir.is_dir() else []
            raise ConfigValidationError(
                f"HUMMING_TUNE_MODEL={canonical_model!r} has no config for target {tkey} "
                f"(supported targets: {', '.join(supported) or 'none'})"
            )
        data = load_config_file(p)
        snap, rep = _compile_config_dict(
            data, source="model", path=str(p), expected_arch=arch, expected_num_cu=num_cu, strict=False,
        )
        if snap is None:
            raise ConfigValidationError(f"invalid official model config {p}: {'; '.join(rep.errors)}")
        with self._lock:
            if self._generation == gen_before and self._config_root == root_before:
                self._model_cache[ckey] = snap
                self._log_once(snap, f"L2 model:{canonical_model}")
        return snap

    def get_model_chain(
        self,
        selector: str,
        arch: str,
        num_cu: int,
    ) -> tuple[str, str, str, LoadedPolicySnapshot, LoadedPolicySnapshot | None]:
        """Resolve selector -> ``(canonical_model, variant_id, match_kind, model_snap, parent_snap)``.

        Note: Parent ``extends`` inherits ONLY parent top-level ``policies``, NEVER parent ``variants``.
        """
        canonical, variant_id, match_kind = resolve_model_selector(selector, config_root=self._config_root)
        snap = self._load_model_snapshot(canonical, arch, num_cu)
        parent_snap: LoadedPolicySnapshot | None = None
        if snap.extends:
            parent_snap = self._load_model_snapshot(snap.extends, arch, num_cu)
        if variant_id and variant_id not in snap.variants:
            parent_note = ""
            if parent_snap is not None and variant_id in parent_snap.variants:
                parent_note = (
                    f" Parent {snap.extends!r} provides {variant_id!r}, but parent variants are not inherited."
                )
            avail = ", ".join(sorted(snap.variants.keys())) or "none"
            raise ConfigValidationError(
                f"Variant {variant_id!r} is not defined for {canonical!r}.{parent_note} "
                f"Available variants for {canonical}: {avail}"
            )
        return canonical, variant_id, match_kind, snap, parent_snap

    def get_base(self, arch: str, num_cu: int | None = None) -> LoadedPolicySnapshot | None:
        t_spec = TARGET_REGISTRY.get(arch)
        eff_cu = num_cu if (num_cu and num_cu > 0) else (t_spec.default_num_cu if t_spec else 64)
        ckey = (arch, eff_cu)
        with self._lock:
            if ckey in self._base_cache:
                return self._base_cache[ckey]
            gen_before = self._generation
            root_before = self._config_root
        p = root_before / "base" / f"{target_key(arch, eff_cu)}.json"
        snap: LoadedPolicySnapshot | None = None
        if p.is_file():
            try:
                data = load_config_file(p)
                snap, rep = _compile_config_dict(
                    data, source="base", path=str(p), expected_arch=arch, expected_num_cu=eff_cu, strict=False,
                )
                if snap is None:
                    logger.warning("[Humming] Base config %s invalid (%s)", p, "; ".join(rep.errors))
            except ConfigValidationError as exc:
                logger.warning("[Humming] Base config %s unreadable (%s)", p, exc)
        with self._lock:
            if self._generation == gen_before and self._config_root == root_before:
                self._base_cache[ckey] = snap
        return snap

    def get_default_pool(self, arch: str, num_cu: int | None = None) -> LoadedPolicySnapshot | None:
        """Load prebuilt wheel ``defaults/<arch>_<cu>cu.json`` or compile lazily once in memory."""
        t_spec = TARGET_REGISTRY.get(arch)
        eff_cu = num_cu if (num_cu and num_cu > 0) else (t_spec.default_num_cu if t_spec else 64)
        ckey = (arch, eff_cu)
        with self._lock:
            if ckey in self._default_pool_cache:
                return self._default_pool_cache[ckey]
            gen_before = self._generation
            root_before = self._config_root

        tkey = target_key(arch, eff_cu)
        p = root_before / "defaults" / f"{tkey}.json"
        snap: LoadedPolicySnapshot | None = None
        if p.is_file():
            try:
                data = load_config_file(p)
                snap, rep = _compile_config_dict(
                    data, source="default_pool", path=str(p), expected_arch=arch, expected_num_cu=eff_cu, strict=False,
                )
                if snap is None:
                    logger.warning("[Humming] Default Pool %s invalid (%s)", p, "; ".join(rep.errors))
            except ConfigValidationError as exc:
                logger.warning("[Humming] Default Pool %s unreadable (%s)", p, exc)
        else:
            # Source/editable mode: compile once in memory (zero disk writes, zero hot-path overhead)
            bundle = _get_compiled_bundle(root_before)
            payload = (bundle.get("defaults") or {}).get(tkey)
            if payload is not None:
                snap, _ = _compile_config_dict(
                    payload,
                    source="default_pool",
                    path=f"<in-memory:defaults/{tkey}.json>",
                    expected_arch=arch,
                    expected_num_cu=eff_cu,
                    strict=False,
                )

        if snap is None:
            snap = self.get_base(arch, eff_cu)
        with self._lock:
            if self._generation == gen_before and self._config_root == root_before:
                self._default_pool_cache[ckey] = snap
        return snap

    def get_builtin(self, arch: str, num_cu: int | None = None) -> LoadedPolicySnapshot | None:
        return self.get_default_pool(arch, num_cu)

    def _resolve_active_layers(
        self,
        *,
        arch: str,
        num_cu: int,
        config_path: str | Path | None = None,
        model: str | None = None,
        strict: bool | None = None,
        include_builtin_layers: bool = True,
    ) -> list[tuple[str, LoadedPolicySnapshot, Mapping[tuple[str, str, str], CompiledShapePolicy], str, str, str]]:
        """Build ordered list of ``(source, snap, policy_map, model_id, variant_id, match_kind)`` per truth table."""
        layers: list[
            tuple[str, LoadedPolicySnapshot, Mapping[tuple[str, str, str], CompiledShapePolicy], str, str, str]
        ] = []

        if is_all_config_bypassed():
            return layers

        eff_strict = self.is_strict() if strict is None else bool(strict)
        has_ext = config_path is not None or (bool(self.configured_path()) and not is_external_config_bypassed())
        ext: LoadedPolicySnapshot | None = (
            self.get_external(arch, num_cu, config_path=config_path, strict=eff_strict) if has_ext else None
        )

        raw_model = (
            model.strip()
            if model is not None
            else (self.configured_model() if not is_model_config_bypassed() else "")
        )

        if ext is not None:
            if ext.kind == "patch":
                if not raw_model:
                    raise ConfigValidationError(
                        f"HUMMING_TUNE_CONFIG {ext.path} has meta.kind='patch' and requires HUMMING_TUNE_MODEL "
                        f"to specify the underlying base model"
                    )
                req_m, req_v = parse_model_selector(raw_model)
                if not _external_model_matches_selector(ext, req_m, self._config_root):
                    raise ConfigValidationError(
                        f"patch config {ext.path} (meta.model={ext.model_id!r}) does not match "
                        f"HUMMING_TUNE_MODEL={raw_model!r}"
                    )
                if ext.patch_variant != req_v:
                    raise ConfigValidationError(
                        f"patch config {ext.path} (meta.variant={ext.patch_variant!r}) does not match "
                        f"requested variant @{req_v or 'default'} in HUMMING_TUNE_MODEL={raw_model!r}"
                    )
                # Always validate underlying base model target/variant/digest even when include_builtin_layers=False!
                canonical, vid, mkind, msnap, psnap = self.get_model_chain(raw_model, arch, num_cu)
                if ext.base_policy_digest and ext.base_policy_digest != msnap.config_id:
                    msg = (
                        f"patch config {ext.path} expects base_policy_digest={ext.base_policy_digest!r}, "
                        f"but official {canonical} has config_id={msnap.config_id!r}"
                    )
                    if eff_strict:
                        raise ConfigValidationError(msg)
                    logger.warning("[Humming] WARNING: %s", msg)
                layers.append(("external_patch", ext, ext.policies, canonical, req_v, "PATCH"))
                if include_builtin_layers:
                    if vid:
                        layers.append(("model_variant", msnap, msnap.variants[vid], canonical, vid, mkind))
                    layers.append(("model", msnap, msnap.policies, canonical, "", mkind))
                    if psnap is not None:
                        layers.append(("model_parent", psnap, psnap.policies, psnap.model_id or msnap.extends, "", mkind))
                    bsnap = self.get_base(arch, num_cu)
                    if bsnap is not None:
                        layers.append(("base", bsnap, bsnap.policies, "base", "", ""))
                    dpsnap = self.get_default_pool(arch, num_cu)
                    if dpsnap is not None and dpsnap.source == "default_pool":
                        layers.append(("default_pool", dpsnap, dpsnap.policies, dpsnap.model_id, "", ""))
                return layers

            # ext.kind == "model" (standalone external model config)
            if raw_model:
                req_m, req_v = parse_model_selector(raw_model)
                if not _external_model_matches_selector(ext, req_m, self._config_root):
                    raise ConfigValidationError(
                        f"external model config {ext.path} (meta.model={ext.model_id!r}) does not match "
                        f"HUMMING_TUNE_MODEL={raw_model!r}"
                    )
                if req_v:
                    if req_v not in ext.variants:
                        avail = ", ".join(sorted(ext.variants.keys())) or "none"
                        raise ConfigValidationError(
                            f"external config {ext.path} does not define variant @{req_v} "
                            f"(available variants: {avail})"
                        )
                    layers.append(("external_variant", ext, ext.variants[req_v], ext.model_id or req_m, req_v, "EXTERNAL"))
                layers.append(("external", ext, ext.policies, ext.model_id or req_m, "", "EXTERNAL"))
            else:
                layers.append(("external", ext, ext.policies, ext.model_id, "", "EXTERNAL"))

            if include_builtin_layers:
                dpsnap = self.get_default_pool(arch, num_cu)
                if dpsnap is not None:
                    src_l = "default_pool" if dpsnap.source == "default_pool" else "base"
                    layers.append((src_l, dpsnap, dpsnap.policies, dpsnap.model_id, "", ""))
            return layers

        # No external config
        if not include_builtin_layers:
            return layers

        if raw_model:
            try:
                canonical, vid, mkind, msnap, psnap = self.get_model_chain(raw_model, arch, num_cu)
            except ConfigValidationError as exc:
                if eff_strict:
                    raise
                logger.warning("[Humming] WARNING: %s; falling back to Default Pool (HUMMING_TUNE_STRICT=0).", exc)
            else:
                if vid:
                    layers.append(("model_variant", msnap, msnap.variants[vid], canonical, vid, mkind))
                layers.append(("model", msnap, msnap.policies, canonical, "", mkind))
                if psnap is not None:
                    layers.append(("model_parent", psnap, psnap.policies, psnap.model_id or msnap.extends, "", mkind))
                bsnap = self.get_base(arch, num_cu)
                if bsnap is not None:
                    layers.append(("base", bsnap, bsnap.policies, "base", "", ""))
                dpsnap = self.get_default_pool(arch, num_cu)
                if dpsnap is not None and dpsnap.source == "default_pool":
                    layers.append(("default_pool", dpsnap, dpsnap.policies, dpsnap.model_id, "", ""))
                return layers

        dpsnap = self.get_default_pool(arch, num_cu)
        if dpsnap is not None:
            src_l = "default_pool" if dpsnap.source == "default_pool" else "base"
            layers.append((src_l, dpsnap, dpsnap.policies, dpsnap.model_id, "", ""))
        return layers

    def get_active_shape_policies(
        self,
        *,
        family: str,
        arch: str,
        num_cu: int,
        mode: str,
        experts: int,
        n: int,
        k: int,
        group_size: int = 0,
        block_size: int = 0,
        model: str | None = None,
        config_path: str | Path | None = None,
    ) -> list[CompiledShapePolicy]:
        """Collect all active CompiledShapePolicy objects across the current lookup stack."""
        sk_candidates = [make_shape_key(family, mode, experts, n, k, group_size=group_size, block_size=block_size)]
        base_sk = make_shape_key(family, mode, experts, n, k)
        if base_sk != sk_candidates[0]:
            sk_candidates.append(base_sk)

        found: list[CompiledShapePolicy] = []
        try:
            layers = self._resolve_active_layers(
                arch=arch, num_cu=num_cu, config_path=config_path, model=model, strict=False,
            )
        except ConfigValidationError:
            return found

        for _, _, pmap, _, _, _ in layers:
            for sk in sk_candidates:
                pol = pmap.get((family, mode, sk))
                if pol is not None:
                    found.append(pol)
        return found

    def lookup(
        self,
        *,
        family: str,
        arch: str,
        num_cu: int,
        mode: str,
        experts: int,
        n: int,
        k: int,
        m: int,
        group_size: int = 0,
        block_size: int = 0,
        out_dtype: str = "bfloat16",
        is_compact_fp8: bool = False,
        config_path: str | Path | None = None,
        model: str | None = None,
        strict: bool | None = None,
        record_observation: bool = True,
        include_builtin_layers: bool = True,
    ) -> LookupResult | None:
        """Resolve ``(family, mode, shape, m)`` through the finalized layered lookup chain."""
        if is_compact_fp8:
            return None

        sk_candidates = [make_shape_key(family, mode, experts, n, k, group_size=group_size, block_size=block_size)]
        base_sk = make_shape_key(family, mode, experts, n, k)
        if base_sk != sk_candidates[0]:
            sk_candidates.append(base_sk)

        layers = self._resolve_active_layers(
            arch=arch,
            num_cu=num_cu,
            config_path=config_path,
            model=model,
            strict=strict,
            include_builtin_layers=include_builtin_layers,
        )
        for src, snap, pmap, mid, vid, mkind in layers:
            hit = _match_policy_map(
                pmap,
                family=family, arch=arch, mode=mode, experts=experts, n=n, k=k, m=m,
                sk_candidates=sk_candidates, group_size=group_size, block_size=block_size, out_dtype=out_dtype,
            )
            if hit is not None:
                obs_src = "external" if src.startswith("external") else src
                if record_observation:
                    self.record_applied(arch, family, mode, hit[0], experts, n, k, obs_src)
                return LookupResult(
                    source=src,
                    config_name=snap.name,
                    config_id=snap.config_id,
                    shape_key=hit[0],
                    schedule_id=hit[1].schedule_id,
                    schedule_name=hit[1].schedule_name,
                    ctas=hit[1].ctas,
                    ctas_mode=hit[1].ctas_mode,
                    m_min=hit[1].m_min,
                    m_max=hit[1].m_max,
                    model_id=mid,
                    variant_id=vid,
                    resolved_path=snap.path,
                    match_kind=mkind,
                )
        return None

    def record_applied(
        self,
        arch: str,
        family: str,
        mode: str,
        shape_key: str,
        experts: int,
        n: int,
        k: int,
        source: str,
    ) -> None:
        norm_src = "external" if source.startswith("external") else source
        rank = {
            "analytical": 0,
            "builtin": 1,
            "base": 1,
            "default_pool": 2,
            "model_parent": 3,
            "model": 4,
            "model_variant": 5,
            "external": 6,
        }
        ctx_key = (arch, self.configured_path(), self.configured_model())
        with self._lock:
            obs = self._observed.setdefault(ctx_key, {})
            key = (family, mode, shape_key, experts, n, k)
            prev = obs.get(key)
            if prev is None or rank.get(norm_src, 0) >= rank.get(prev, 0):
                obs[key] = norm_src

    def applied_summary(self, arch: str) -> dict[str, Any]:
        cfg_p = self.configured_path()
        cfg_m = self.configured_model()
        ctx_key = (arch, cfg_p, cfg_m)
        with self._lock:
            obs = dict(self._observed.get(ctx_key, {}))
            ext_snaps = [
                s
                for (raw_p, a, _, _), s in self._external_cache.items()
                if a == arch and (not cfg_p or raw_p == cfg_p) and s is not None
            ]
        counts = {
            "external": 0,
            "model_variant": 0,
            "model": 0,
            "model_parent": 0,
            "base": 0,
            "default_pool": 0,
            "builtin": 0,
            "analytical": 0,
        }
        for src in obs.values():
            if src in counts:
                counts[src] += 1
        total = len(obs)
        ext_snap = ext_snaps[-1] if ext_snaps else None
        diagnosis = ""
        if ext_snap is not None and total > 0 and counts["external"] == 0:
            obs_tuples = [(f, m, e, n, k) for (f, m, _, e, n, k) in obs.keys()]
            diagnosis = _diagnose_zero_hit(ext_snap, obs_tuples)
        builtin_total = (
            counts["model_variant"] + counts["model"] + counts["model_parent"]
            + counts["base"] + counts["default_pool"] + counts["builtin"]
        )
        return {
            "arch": arch,
            "observed_shapes": total,
            "external": counts["external"],
            "model_variant": counts["model_variant"],
            "model": counts["model"],
            "model_parent": counts["model_parent"],
            "base": counts["base"],
            "default_pool": counts["default_pool"],
            "builtin": builtin_total,
            "analytical": counts["analytical"],
            "external_config": ext_snap.name if ext_snap is not None else None,
            "zero_hit_diagnosis": diagnosis,
        }

    def check_applied_strict(self, arch: str) -> None:
        if not self.is_strict():
            return
        summary = self.applied_summary(arch)
        if summary["zero_hit_diagnosis"]:
            raise ConfigValidationError(
                f"HUMMING_TUNE_STRICT=1: External config {summary['external_config']} had 0 hits on {arch}! "
                f"{summary['zero_hit_diagnosis']}"
            )

    def emit_applied_summary(self, arch: str | None = None) -> list[str]:
        lines: list[str] = []
        with self._lock:
            arches = [arch] if arch is not None else sorted({k[0] for k in self._observed.keys()})
        for a in arches:
            summary = self.applied_summary(a)
            if summary["observed_shapes"] == 0:
                continue
            hit = summary["external"] + summary["builtin"]
            line = (
                f"[Humming] Applied external={summary['external']}/{summary['observed_shapes']} "
                f"(table_total={hit}/{summary['observed_shapes']}, "
                f"model={summary['model'] + summary['model_variant'] + summary['model_parent']}, "
                f"default_pool={summary['default_pool']}, base={summary['base']}, "
                f"analytical={summary['analytical']}) | {a}"
            )
            logger.info(line)
            lines.append(line)
            if summary["zero_hit_diagnosis"]:
                warn_line = (
                    f"[Humming] WARNING: External config {summary['external_config']} had 0 hits! "
                    f"{summary['zero_hit_diagnosis']}"
                )
                logger.warning(warn_line)
                lines.append(warn_line)
        return lines


_GLOBAL_CONFIG_MANAGER = HcuConfigManager()
atexit.register(_GLOBAL_CONFIG_MANAGER.emit_applied_summary)


def get_config_manager() -> HcuConfigManager:
    return _GLOBAL_CONFIG_MANAGER


def explain_environment(
    *,
    arch: str | None = None,
    num_cu: int | None = None,
    config_path: str | Path | None = None,
    model: str | None = None,
    check: bool = False,
    config_root: str | Path = _BUILTIN_CONFIG_DIR,
) -> dict[str, Any]:
    """Verify current environment resolution (``humming-tune explain --env --check``)."""
    eff_arch = arch
    eff_cu = num_cu
    if not eff_arch:
        try:
            import torch
            if torch.cuda.is_available() and getattr(torch.version, "hip", None) is not None:
                from humming.jit.hip import device_arch, device_cu_count
                dev = torch.device("cuda", 0)
                eff_arch = device_arch(dev)
                eff_cu = eff_cu or device_cu_count(dev)
        except Exception:
            pass
    eff_arch = eff_arch or "gfx938"
    t_spec = TARGET_REGISTRY.require(eff_arch)
    eff_cu = eff_cu if (eff_cu and eff_cu > 0) else t_spec.default_num_cu

    mgr = HcuConfigManager(config_root=config_root)
    raw_cfg = str(config_path) if config_path is not None else mgr.configured_path()
    raw_model = model if model is not None else mgr.configured_model()
    strict = True if check else mgr.is_strict()

    layers = mgr._resolve_active_layers(
        arch=eff_arch, num_cu=eff_cu, config_path=config_path, model=model, strict=strict,
    )
    stack_desc = [
        {
            "layer": src,
            "config_name": snap.name,
            "config_id": snap.config_id,
            "kind": snap.kind,
            "model_id": mid,
            "variant_id": vid,
            "match_kind": mkind,
            "shape_count": len(pmap),
            "path": snap.path,
        }
        for src, snap, pmap, mid, vid, mkind in layers
    ]
    return {
        "ok": True,
        "target": target_key(eff_arch, eff_cu),
        "arch": eff_arch,
        "num_cu": eff_cu,
        "env": {
            "HUMMING_TUNE_MODEL": raw_model,
            "HUMMING_TUNE_CONFIG": raw_cfg,
            "HUMMING_TUNE_STRICT": int(strict),
        },
        "active_layers": stack_desc,
    }


def explain_decision(
    *,
    family: str,
    arch: str,
    gemm_type: str,
    experts: int,
    n: int,
    k: int,
    rows: int,
    valid_shape_m: int = 0,
    cu_count: int | None = None,
    group_size: int = 0,
    block_size: int = 1,
    a_dtype: str = "",
    b_dtype: str = "",
    out_dtype: str = "bfloat16",
    config_path: str | Path | None = None,
    model: str | None = None,
    config_root: str | Path = _BUILTIN_CONFIG_DIR,
) -> dict[str, Any]:
    """Explain the exact schedule selection and layer resolution for a workload."""
    f_spec = FAMILY_REGISTRY.get(family)
    if f_spec is None:
        raise ConfigValidationError(f"unknown family {family!r}")
    t_spec = TARGET_REGISTRY.get(arch)
    if t_spec is None:
        raise ConfigValidationError(f"unsupported arch {arch!r}")
    if gemm_type not in MODES or gemm_type not in f_spec.supported_modes:
        raise ConfigValidationError(f"unsupported mode {gemm_type!r} for {family}")

    valid_shape_m = int(valid_shape_m or 0)
    cus = cu_count if (cu_count and cu_count > 0) else t_spec.default_num_cu
    eff_experts = 1 if gemm_type == "dense" else max(1, experts)
    m_per_e = effective_m_for_policy(gemm_type, eff_experts, rows, valid_shape_m)
    sk = make_shape_key(
        family, gemm_type, eff_experts, n, k,
        group_size=group_size if family == "w4a16_bf16" else 0,
        block_size=block_size if gemm_type == "indexed" else 0,
    )
    is_fp8 = family == "w8a8_fp8"
    is_compact = is_fp8 and bool(a_dtype or b_dtype) and not (
        a_dtype in ("float8e4m3", "float8_e4m3fn", "e4m3") and b_dtype in ("float8e4m3", "float8_e4m3fn", "e4m3")
    )

    mgr = HcuConfigManager(config_root=config_root)
    warnings: list[str] = []
    unknown_masked_m = gemm_type == "grouped_masked" and valid_shape_m <= 0
    eff_strict = mgr.is_strict()
    hit_res = mgr.lookup(
        family=family,
        arch=arch,
        num_cu=cus,
        mode=gemm_type,
        experts=eff_experts,
        n=n,
        k=k,
        m=m_per_e,
        group_size=group_size if family == "w4a16_bf16" else 0,
        block_size=block_size if gemm_type == "indexed" else 0,
        out_dtype=out_dtype,
        is_compact_fp8=is_compact,
        config_path=config_path,
        model=model,
        strict=eff_strict,
        record_observation=False,
        include_builtin_layers=not unknown_masked_m,
    )
    if hit_res is not None:
        if hit_res.source.startswith("external"):
            ext_snap = mgr.get_external(arch, cus, config_path=config_path, strict=False)
            if ext_snap is not None:
                warnings.extend(ext_snap.warnings)
        if hit_res.match_kind.startswith("VERSION_WILDCARD"):
            warnings.append(
                f"matched via version wildcard ({hit_res.match_kind} -> {hit_res.model_id}); "
                f"Validation=NOT_MODEL_SPECIFIC"
            )
        ctas = resolve_ctas_for_lookup(
            family=family, res=hit_res, cu_count=cus, mode=gemm_type,
            experts=eff_experts, n=n, m_per_expert=m_per_e, arch=arch,
        )
        # Preserve backward-compatible "external" label for top-level external model hits
        reported_src = "external" if hit_res.source == "external" else hit_res.source
        return {
            "source": reported_src,
            "config_name": hit_res.config_name,
            "config_id": hit_res.config_id,
            "model_id": hit_res.model_id,
            "variant_id": hit_res.variant_id,
            "match_kind": hit_res.match_kind,
            "resolved_path": hit_res.resolved_path,
            "family": family,
            "arch": arch,
            "num_cu": cus,
            "gemm_type": gemm_type,
            "shape_key": hit_res.shape_key,
            "m_evaluated": m_per_e,
            "bucket": {"m_min": hit_res.m_min, "m_max": hit_res.m_max, "ctas_mode": hit_res.ctas_mode},
            "schedule_id": hit_res.schedule_id,
            "schedule_name": hit_res.schedule_name,
            "persistent_ctas": ctas,
            "reason": (
                f"matched {hit_res.source} ({hit_res.config_name}, id={hit_res.config_id}) "
                f"range [{hit_res.m_min}, {hit_res.m_max}]"
            ),
            "warnings": warnings,
        }

    # Custom registered plugin family analytical fallback
    if family not in FAMILIES:
        sid, sname = resolve_schedule_id(family, 0)
        return {
            "source": "analytical",
            "config_name": f"{arch}_analytical",
            "config_id": "",
            "model_id": model or mgr.configured_model(),
            "variant_id": "",
            "match_kind": "",
            "resolved_path": "",
            "family": family,
            "arch": arch,
            "num_cu": cus,
            "gemm_type": gemm_type,
            "shape_key": sk,
            "m_evaluated": m_per_e,
            "bucket": None,
            "schedule_id": sid,
            "schedule_name": sname,
            "persistent_ctas": 0,
            "reason": f"L0 analytical fallback on {arch} for registered plugin family {family}",
            "warnings": warnings,
        }

    from humming.tune.hcu import hcu_heuristics_map

    policy = hcu_heuristics_map.get(arch)
    if policy is None:
        raise ConfigValidationError(f"target arch {arch!r} has no built-in HCU analytical heuristics backend")
    bf16 = out_dtype != "float16"
    with bypass_all_configs():
        if family == "w4a8_int8":
            sid, ctas = policy.select_w4a8_n32_schedule(
                gemm_type=gemm_type, experts=eff_experts, n=n, k=k, rows=rows,
                valid_shape_m=valid_shape_m, block_size=block_size, cu_count=cus, out_dtype=out_dtype,
            )
        elif family in ("w8a8_int8", "w8a8_fp8"):
            sid, ctas = policy.select_w8a8_n32_schedule(
                gemm_type=gemm_type, experts=eff_experts, n=n, k=k, rows=rows,
                valid_shape_m=valid_shape_m, block_size=block_size, cu_count=cus,
                is_fp8=is_fp8, bf16_output=bf16, is_compact_fp8=is_compact,
            )
        elif family == "w4a16_bf16":
            sid, ctas = policy.select_w4a16_n32_schedule(
                gemm_type=gemm_type, experts=eff_experts, n=n, k=k, group_size=group_size,
                rows=rows, valid_shape_m=valid_shape_m, block_size=block_size, cu_count=cus, out_dtype=out_dtype,
            )
        else:
            sid, ctas = policy.select_w16a16_n32_schedule(
                gemm_type=gemm_type, experts=eff_experts, n=n, k=k, rows=rows,
                valid_shape_m=valid_shape_m, block_size=block_size, cu_count=cus, out_dtype=out_dtype,
            )

    _, sname = resolve_schedule_id(family, sid)
    return {
        "source": "analytical",
        "config_name": f"{arch}_analytical",
        "config_id": "",
        "model_id": model or mgr.configured_model(),
        "variant_id": "",
        "match_kind": "",
        "resolved_path": "",
        "family": family,
        "arch": arch,
        "num_cu": cus,
        "gemm_type": gemm_type,
        "shape_key": sk,
        "m_evaluated": m_per_e,
        "bucket": None,
        "schedule_id": sid,
        "schedule_name": sname,
        "persistent_ctas": ctas,
        "reason": f"L0 analytical fallback on {arch} for {family}/{gemm_type} (M={m_per_e}, N={n}, K={k})",
        "warnings": warnings,
    }
