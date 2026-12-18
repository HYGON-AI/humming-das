# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Anytime HCU Auto-Tuning & 1-GPU / 8-GPU Benchmark Engine with HCU Correctness Suite v1.

Supports all 5 HCU operator families:
``w4a8_int8``, ``w8a8_int8``, ``w8a8_fp8``, ``w4a16_bf16``, ``w16a16``.

Key capabilities:
- Accepts either recorded traces (``--trace``) or static/hybrid onboarding plans (``--plan``).
- Default auto-resume (with ``--force`` to restart) and non-destructive L3 ``source_sha`` handling.
- Excludes ``DEPRECATED`` and ``EXPERIMENTAL`` schedules from candidate generation.
- Single-task state machine: PENDING -> BENCHMARKED -> CORRECTNESS_PASSED -> REGRESSION_PASSED -> COMMITTED.
- 1-GPU and 8-GPU Benchmark Engine (``run_benchmark``):
  - ``concurrent`` mode: ``multiprocessing.Barrier`` synchronized 8-GPU full-load ABBA timing,
    ``slowest_rank_us`` tail-latency reporting, cross-rank config consistency verification, and
    MoE ``gate_up -> silu_quant -> down`` chain + useful bandwidth benchmarking.
  - ``sharded`` mode: 8-GPU sharded workload sweep for ~8x faster full-model benchmarking.
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
import copy
from dataclasses import dataclass
import datetime
import gc
import json
import logging
import math
import multiprocessing
import os
from pathlib import Path
import queue as _queue_mod
import signal
import subprocess
import time
from typing import Any
import uuid

import torch

from humming.tune.hcu_config import (
    FAMILIES,
    SCHEDULE_VERSION,
    SCHEMA_VERSION,
    ConfigValidationError,
    HcuConfigManager,
    _compile_config_dict,
    bypass_external_config,
    compute_config_id,
    compute_kernel_fingerprints,
    effective_m_for_policy,
    explain_environment,
    format_env_instructions,
    get_config_manager,
    get_last_decision_source,
    load_config_file,
    load_manifest,
    make_shape_key,
    resolve_ctas_for_lookup,
    resolve_model_selector,
    resolve_schedule_id,
    target_key,
    validate_config,
    validate_schedule_entry,
)
from humming.tune.hcu_registry import FAMILY_REGISTRY, TARGET_REGISTRY, get_schedule_lifecycle
from humming.tune.recorder import TraceWorkload, make_point_key, merge_trace_dir, parse_point_key

logger = logging.getLogger("humming.tune.autotuner")

_PRESET_BUDGETS = {
    "fast": 300,
    "balanced": 1800,
    "full": 7200,
}
_INF_M = 1 << 30
_MAX_ABBA_DRIFT_PCT = 15.0


@dataclass(slots=True)
class AutoTuneOptions:
    """Configuration for ``humming-tune run`` (supports ``--trace`` or ``--plan``)."""

    trace_path: Path | None = None
    output_path: Path | None = None
    plan_dir: Path | None = None
    preset: str = "fast"
    budget_seconds: int | None = None
    devices: list[int] | None = None
    resume: bool = True
    force: bool = False
    families: list[str] | None = None
    arch: str | None = None
    num_cu: int | None = None
    model_name: str = ""
    kind: str = "model"
    variant: str = ""
    tune_skew: bool = False
    consolidate: bool = True
    tp: int = 1
    ep: int = 1
    min_gain_pct: float = 3.0
    min_decode_gain_us: float = 0.2
    max_regression_pct: float = 2.0
    dry_run: bool = False


@dataclass(slots=True)
class BenchOptions:
    """Configuration for ``humming-tune bench`` (1-GPU and 8-GPU ``concurrent`` / ``sharded``)."""

    plan_dir: Path | None = None
    trace_path: Path | None = None
    config_path: Path | None = None
    model: str = ""
    output_path: Path | None = None
    gpus: int = 1
    devices: list[int] | None = None
    mode: str = "auto"  # "auto" | "concurrent" | "sharded"
    arch: str | None = None
    num_cu: int | None = None
    families: list[str] | None = None
    max_workloads: int = 24
    iters: int = 7
    timeout_seconds: int = 600


@dataclass(slots=True)
class TuneTask:
    """Single prioritized, policy-key-deduplicated (workload, rows, valid_m) unit."""

    workload: TraceWorkload
    target_m: int
    valid_shape_m: int
    point_key: str
    m_bucket: int
    frequency: int
    priority: float
    shape_key: str
    state: str = "PENDING"


@dataclass(slots=True)
class TaskOutcome:
    """Result returned by a worker for one TuneTask."""

    family: str
    mode: str
    shape_key: str
    target_m: int
    m_bucket_val: int
    state: str  # COMMITTED | SKIPPED | FAILED
    baseline_schedule: int = 0
    baseline_ctas: int = 0
    baseline_us: float = 0.0
    winner_schedule: int = 0
    winner_name: str = ""
    winner_ctas: int = 0
    winner_us: float = 0.0
    gain_pct: float = 0.0
    gain_us: float = 0.0
    worst_regression_pct: float = 0.0
    reason: str = ""
    out_dtype: str = "bfloat16"
    verified: bool = True
    retryable: bool = False


def _git_short_commit() -> str:
    try:
        root = Path(__file__).resolve().parents[2]
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _is_compact_fp8_workload(w: TraceWorkload) -> bool:
    if w.family != "w8a8_fp8":
        return False
    a_dt = w.a_dtype.lower()
    b_dt = w.b_dtype.lower()
    return ("e5m2" in a_dt) or ("e5m2" in b_dt)


def _estimate_task_priority(w: TraceWorkload, target_m: int, valid_shape_m: int, freq: int) -> float:
    """Priority = (Frequency * EstBaselineUs * PotentialGain) / EstCost."""
    eff_m = max(1, target_m)
    elem_bytes = 0.5 if w.family in ("w4a8_int8", "w4a16_bf16") else (1.0 if w.family.startswith("w8a8") else 2.0)
    weight_bytes = max(1, w.experts) * w.n * w.k * elem_bytes
    act_bytes = eff_m * w.k * (2.0 if w.family in ("w4a16_bf16", "w16a16") else 1.0)
    est_bw_us = (weight_bytes + act_bytes) / 1.2e6
    est_flops_us = (2.0 * eff_m * w.n * w.k) / (400e6 if w.family in ("w4a16_bf16", "w16a16") else 700e6)
    est_us = max(8.0, est_bw_us, est_flops_us)

    potential = 1.0
    if w.observed_sources.get("analytical", 0) > 0:
        potential *= 2.0
    if w.gemm_type == "grouped_masked" and valid_shape_m > 0 and target_m > 2 * valid_shape_m:
        potential *= 1.5
    if w.gemm_type == "dense" and eff_m <= 64:
        potential *= 1.3
    est_cost = max(1.0, min(10.0, est_us / 100.0 + 1.0))
    return (max(1, freq) * est_us * potential) / est_cost


def _select_stage_preserving_points(
    candidates: list[tuple[int, int, str, int, int, float]],
    max_pts: int,
) -> list[tuple[int, int, str, int, int, float]]:
    """Select up to ``max_pts`` points while preserving Decode/Prefill stage & regime anchors.

    Each element is ``(p_rows, p_vm, pk, freq, m_bucket, priority)``.
    """
    if len(candidates) <= max_pts:
        return candidates
    chosen: list[tuple[int, int, str, int, int, float]] = []
    chosen_pks: set[str] = set()

    def _add(item: tuple[int, int, str, int, int, float]) -> None:
        if len(chosen) < max_pts and item[2] not in chosen_pks:
            chosen.append(item)
            chosen_pks.add(item[2])

    decode_pts = sorted((c for c in candidates if c[4] <= 64), key=lambda x: (x[4], x[0]))
    prefill_pts = sorted((c for c in candidates if c[4] > 64), key=lambda x: (x[4], x[0]))

    # Reserve stage anchors so mixed Decode + Prefill shapes never drop Prefill chunks or M=48/64 boundaries
    if decode_pts:
        _add(decode_pts[0])
        _add(decode_pts[-1])
        for boundary in (48, 64):
            b_hit = next((c for c in decode_pts if c[4] == boundary), None)
            if b_hit is not None:
                _add(b_hit)
    if prefill_pts:
        _add(prefill_pts[-1])
        _add(prefill_pts[0])
        if len(prefill_pts) >= 3:
            _add(prefill_pts[len(prefill_pts) // 2])
    if decode_pts and len(decode_pts) >= 3:
        _add(decode_pts[len(decode_pts) // 2])

    # Fill remaining budget strictly by highest value priority
    for item in sorted(candidates, key=lambda x: (-x[5], -x[3], x[4], x[0])):
        if len(chosen) >= max_pts:
            break
        _add(item)
    return chosen


def build_priority_queue(
    workloads: list[TraceWorkload],
    *,
    families: list[str] | None = None,
    arch: str | None = None,
    already_committed: set[tuple[str, str, str, int, str]] | None = None,
    preset: str = "fast",
) -> list[TuneTask]:
    """Build value-prioritized, policy-key-deduplicated, stage-preserving round-robin queue."""
    allowed_fams = set(families) if families else set(FAMILIES)
    done = already_committed or set()
    max_pts = 16 if preset == "full" else 8

    dedup: dict[tuple[str, str, str, int, str], tuple[TuneTask, int]] = {}
    for w in workloads:
        if w.family not in allowed_fams:
            continue
        if arch and w.arch and w.arch != arch:
            continue
        if _is_compact_fp8_workload(w):
            logger.info("Skipping compact FP8 workload %s/%s (uses dedicated compact dispatcher)", w.family, w.gemm_type)
            continue
        sk = make_shape_key(
            w.family, w.gemm_type, w.experts, w.n, w.k,
            group_size=w.group_size, block_size=w.block_size,
        )
        if w.point_counts:
            raw_pts = [(parse_point_key(pk)[0], parse_point_key(pk)[1], pk, int(f)) for pk, f in w.point_counts.items()]
        elif w.m_counts:
            vm = w.valid_shape_m
            raw_pts = [(int(m), vm, make_point_key(int(m), vm), int(f)) for m, f in w.m_counts.items()]
        else:
            raw_pts = [(w.rows, w.valid_shape_m, make_point_key(w.rows, w.valid_shape_m), max(1, w.count))]

        # Filter already_committed and score priority BEFORE applying per-workload max_pts cap
        eligible: list[tuple[int, int, str, int, int, float]] = []
        for p_rows, p_vm, pk, freq in raw_pts:
            m_bucket = effective_m_for_policy(w.gemm_type, w.experts, p_rows, p_vm)
            pkey = (w.family, w.gemm_type, sk, m_bucket, w.out_dtype)
            if pkey in done or (w.family, w.gemm_type, sk, m_bucket, "") in done:
                continue
            prio = _estimate_task_priority(w, p_rows, p_vm, freq)
            eligible.append((p_rows, p_vm, pk, freq, m_bucket, prio))

        selected_pts = _select_stage_preserving_points(eligible, max_pts)
        for p_rows, p_vm, pk, freq, m_bucket, prio in selected_pts:
            pkey = (w.family, w.gemm_type, sk, m_bucket, w.out_dtype)
            cand_task = TuneTask(
                workload=w,
                target_m=int(p_rows),
                valid_shape_m=int(p_vm),
                point_key=pk,
                m_bucket=int(m_bucket),
                frequency=int(freq),
                priority=prio,
                shape_key=sk,
            )
            existing = dedup.get(pkey)
            if existing is None:
                dedup[pkey] = (cand_task, freq)
            else:
                prev_task, prev_best_freq = existing
                total_freq = prev_task.frequency + freq
                if freq > prev_best_freq:
                    cand_task.frequency = total_freq
                    cand_task.priority = _estimate_task_priority(w, p_rows, p_vm, total_freq)
                    dedup[pkey] = (cand_task, freq)
                else:
                    prev_task.frequency = total_freq
                    prev_task.priority = _estimate_task_priority(
                        prev_task.workload, prev_task.target_m, prev_task.valid_shape_m, total_freq
                    )
                    dedup[pkey] = (prev_task, prev_best_freq)

    by_family: dict[str, list[TuneTask]] = {}
    for task, _ in dedup.values():
        by_family.setdefault(task.workload.family, []).append(task)
    for fam_tasks in by_family.values():
        fam_tasks.sort(key=lambda t: (-t.priority, t.shape_key, t.m_bucket))

    ordered: list[TuneTask] = []
    fam_order = sorted(by_family.keys(), key=lambda f: -by_family[f][0].priority)
    idx = 0
    while True:
        added = False
        for fam in fam_order:
            lst = by_family[fam]
            if idx < len(lst):
                ordered.append(lst[idx])
                added = True
        if not added:
            break
        idx += 1
    return ordered


def generate_candidates(
    *,
    family: str,
    arch: str,
    num_cu: int,
    mode: str,
    experts: int,
    n: int,
    k: int,
    rows: int,
    valid_shape_m: int = 0,
    group_size: int = 0,
    block_size: int = 1,
    out_dtype: str = "bfloat16",
    preset: str = "fast",
    baseline: tuple[int, int] | None = None,
) -> list[tuple[int, int]]:
    """Enumerate strictly legal ``ACTIVE`` ``(schedule_id, persistent_ctas)`` candidates."""
    m_eff = effective_m_for_policy(mode, experts, rows, valid_shape_m)
    raw_cands: list[tuple[int, int]] = []
    if baseline is not None:
        raw_cands.append(baseline)

    if family == "w16a16":
        from humming.ops.hip_w16a16 import W16A16_SCHEDULE_SPECS, W16A16ScheduleId

        if mode in ("dense", "batched", "grouped_strided"):
            m_grp = rows if mode == "dense" else max(1, rows // max(1, experts))
            if m_grp <= 64:
                fast_ids = [3, 4, 6, 9, 11, 12, 13, 14, 15, 16]
                all_ids = list(range(1, 17)) + [20]
            elif m_grp <= 512:
                fast_ids = [11, 14, 15, 16, 20, 22, 25, 27]
                all_ids = [11, 14, 15, 16, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29]
            else:
                fast_ids = [22, 24, 25, 27, 28, 29]
                all_ids = [20, 21, 22, 23, 24, 25, 26, 27, 28, 29]
            chosen = fast_ids[:6] if preset == "fast" else (fast_ids if preset == "balanced" else all_ids)
            raw_cands.extend((sid, 0) for sid in chosen)
        elif mode in ("grouped_masked", "grouped_contiguous"):
            s_ids = [30, 31, 32, 33, 36, 22] if preset != "full" else [30, 31, 32, 33, 34, 35, 36, 20, 21, 22, 24, 27]
            ctas_grid = [3 * num_cu] if preset == "fast" else [2 * num_cu, 3 * num_cu, 4 * num_cu]
            for sid in s_ids:
                spec = W16A16_SCHEDULE_SPECS[W16A16ScheduleId(sid)]
                if spec.is_persistent:
                    for c in ctas_grid:
                        raw_cands.append((sid, c))
                else:
                    raw_cands.append((sid, 0))
        elif mode == "indexed":
            for c in ([3 * num_cu] if preset == "fast" else [2 * num_cu, 3 * num_cu, 4 * num_cu]):
                raw_cands.append((40, c))

    elif family in ("w4a8_int8", "w8a8_int8", "w8a8_fp8"):
        if mode == "dense":
            if rows <= 64:
                fast_ids = [42, 43, 45, 50, 51, 53, 54, 55, 56]
                all_ids = list(range(40, 57))
                if family == "w4a8_int8":
                    all_ids.append(6)
            else:
                fast_ids = [57, 58, 10, 14, 15, 19, 23]
                if family == "w8a8_fp8" and arch == "gfx938":
                    fast_ids = [34, 35, 19, 10, 57, 58]
                all_ids = [57, 58, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 22, 23, 33, 34, 35]
            chosen = fast_ids[:6] if preset == "fast" else (fast_ids if preset == "balanced" else all_ids)
            raw_cands.extend((sid, 0) for sid in chosen)
        elif mode == "grouped_strided" and family == "w8a8_int8":
            raw_cands.extend((sid, 0) for sid in (24, 25, 27))
        elif mode in ("grouped_masked", "grouped_contiguous"):
            slider_ids = [1, 2, 3, 4, 5, 7, 16] if mode == "grouped_masked" else [1, 2, 3, 16, 17]
            static_ids = [10, 11, 14, 15, 19, 23]
            if family == "w8a8_fp8" and arch == "gfx938":
                static_ids = [34, 35, 10, 11, 19]
            chosen_sliders = slider_ids[:4] if preset == "fast" else slider_ids
            chosen_statics = static_ids[:3] if preset == "fast" else static_ids
            ctas_grid = [2 * num_cu, 3 * num_cu] if preset != "full" else [2 * num_cu, 3 * num_cu, 4 * num_cu]
            for sid in chosen_sliders:
                for c in ctas_grid[: (1 if preset == "fast" else len(ctas_grid))]:
                    raw_cands.append((sid, c))
            for sid in chosen_statics:
                raw_cands.append((sid, 0))
            if family == "w4a8_int8" and (n % 512 != 0 or k % 256 != 0):
                raw_cands.append((0, 3 * num_cu))
        elif mode == "indexed":
            for c in ([3 * num_cu] if preset == "fast" else [2 * num_cu, 3 * num_cu, 4 * num_cu]):
                raw_cands.append((30, c))

    elif family == "w4a16_bf16":
        if mode == "dense":
            ids = [6, 7, 8, 3, 16, 10, 11, 19]
            chosen = ids[:5] if preset == "fast" else ids
            raw_cands.extend((sid, 0 if sid in (6, 10, 11, 19) else 2 * num_cu) for sid in chosen)
        elif mode in ("grouped_masked", "grouped_contiguous"):
            ids = [1, 2, 3, 4, 5, 16, 10, 11, 19]
            chosen = ids[:5] if preset == "fast" else ids
            for sid in chosen:
                raw_cands.append((sid, 0 if sid in (5, 10, 11, 19) else 3 * num_cu))
        elif mode == "indexed":
            for c in ([3 * num_cu] if preset == "fast" else [2 * num_cu, 3 * num_cu, 4 * num_cu]):
                raw_cands.append((30, c))

    seen: set[tuple[int, int]] = set()
    legal: list[tuple[int, int]] = []
    for sid, ctas in raw_cands:
        key = (int(sid), int(ctas))
        if key in seen:
            continue
        is_base = baseline is not None and key == (int(baseline[0]), int(baseline[1]))
        if not is_base:
            try:
                _, sname = resolve_schedule_id(family, int(sid))
                if get_schedule_lifecycle(family, int(sid), sname).status != "ACTIVE":
                    continue
            except ConfigValidationError:
                continue
        errs = validate_schedule_entry(
            family=family,
            arch=arch,
            mode=mode,
            experts=experts,
            n=n,
            k=k,
            m_min=m_eff,
            m_max=m_eff,
            schedule_id=int(sid),
            ctas=int(ctas),
            ctas_mode="abs",
            group_size=group_size,
            block_size=block_size if mode == "indexed" else 0,
            out_dtype=out_dtype,
            forbid_experimental=not is_base,
            forbid_deprecated=not is_base,
        )
        if not errs:
            seen.add(key)
            legal.append(key)
    return legal


def _synthetic_moe_distributions(experts: int, total_or_cap: int, mode: str) -> list[tuple[str, list[int]]]:
    """Generate Uniform, Sparse, and Skew expert count distributions for fallback / graph traces."""
    e = max(1, experts)
    if mode == "grouped_masked":
        cap = max(1, total_or_cap)
        u_val = max(1, min(cap, max(1, cap // 2)))
        uniform = [u_val] * e
        sparse = [u_val if (i % 4 == 0) else 0 for i in range(e)]
        if sum(sparse) == 0:
            sparse[0] = 1
        skew = [0] * e
        skew[0] = cap
        skew[-1] = max(1, cap // 4)
        return [("uniform", uniform), ("sparse", sparse), ("skew", skew)]
    total = max(1, total_or_cap)
    base, rem = divmod(total, e)
    uniform = [base + (1 if i < rem else 0) for i in range(e)]
    active = max(1, e // 4)
    sb, sr = divmod(total, active)
    sparse = [(sb + (1 if i < sr else 0)) if i < active else 0 for i in range(e)]
    skew = [0] * e
    hot = max(1, int(total * 0.7))
    skew[0] = hot
    if e > 1:
        skew[-1] = total - hot
    else:
        skew[0] = total
    return [("uniform", uniform), ("sparse", sparse), ("skew", skew)]


def _counts_to_layout_tensor(counts: list[int], mode: str, dev: torch.device) -> torch.Tensor:
    if mode == "grouped_masked":
        return torch.tensor(counts, dtype=torch.int32, device=dev)
    offs = [0]
    for c in counts:
        offs.append(offs[-1] + int(c))
    return torch.tensor(offs, dtype=torch.int32, device=dev)


def _select_representative_samples(samples: list[list[int]], max_pick: int = 3) -> list[list[int]]:
    if len(samples) <= max_pick:
        return list(samples)
    idxs = [0, len(samples) // 2, len(samples) - 1]
    out: list[list[int]] = []
    seen: set[int] = set()
    for i in idxs:
        if i not in seen:
            seen.add(i)
            out.append(samples[i])
    return out


def _measure_fn_us_stats(
    fn, *, reps: int = 10, iters: int = 7, use_graph: bool = True,
) -> tuple[float, float, bool]:
    """Measure ``(median_us, p95_us, used_graph)`` GPU kernel latency."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    if use_graph:
        try:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(reps):
                    fn()
            torch.cuda.synchronize()
            times: list[float] = []
            for _ in range(iters):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                g.replay()
                e.record()
                torch.cuda.synchronize()
                times.append(s.elapsed_time(e) * 1000.0 / reps)
            times.sort()
            p95_idx = min(len(times) - 1, max(0, int(math.ceil(0.95 * len(times))) - 1))
            return times[len(times) // 2], times[p95_idx], True
        except Exception:
            return _measure_fn_us_stats(fn, reps=reps, iters=iters, use_graph=False)
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(reps):
            fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000.0 / reps)
    times.sort()
    p95_idx = min(len(times) - 1, max(0, int(math.ceil(0.95 * len(times))) - 1))
    return times[len(times) // 2], times[p95_idx], False


def _measure_fn_us(fn, *, reps: int = 10, iters: int = 7, use_graph: bool = True) -> tuple[float, bool]:
    med, _, used_g = _measure_fn_us_stats(fn, reps=reps, iters=iters, use_graph=use_graph)
    return med, used_g


def _abba_measure(
    base_fn,
    cand_fn,
    *,
    reps: int = 10,
    iters: int = 7,
    use_graph: bool = True,
    max_retries: int = 1,
) -> tuple[float, float, float]:
    """Paired ABBA measurement on ONE GPU with matched timing mode and drift detection."""
    best: tuple[float, float, float] | None = None
    for _ in range(max(1, max_retries + 1)):
        a1, ga1 = _measure_fn_us(base_fn, reps=reps, iters=iters, use_graph=use_graph)
        b1, gb1 = _measure_fn_us(cand_fn, reps=reps, iters=iters, use_graph=ga1)
        if ga1 and not gb1:
            return _abba_measure(base_fn, cand_fn, reps=reps, iters=iters, use_graph=False, max_retries=max_retries)
        b2, gb2 = _measure_fn_us(cand_fn, reps=reps, iters=iters, use_graph=gb1)
        a2, ga2 = _measure_fn_us(base_fn, reps=reps, iters=iters, use_graph=gb1)
        if gb1 and (not gb2 or not ga2):
            return _abba_measure(base_fn, cand_fn, reps=reps, iters=iters, use_graph=False, max_retries=max_retries)
        mean_a = 0.5 * (a1 + a2)
        mean_b = 0.5 * (b1 + b2)
        drift_a = abs(a1 - a2) / max(1e-6, mean_a) * 100.0
        drift_b = abs(b1 - b2) / max(1e-6, mean_b) * 100.0
        res = (mean_a, mean_b, max(drift_a, drift_b))
        if best is None or res[2] < best[2]:
            best = res
        if res[2] <= _MAX_ABBA_DRIFT_PCT:
            return res
    assert best is not None
    return best


def _out_torch_dtype(name: str) -> torch.dtype:
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}.get(
        name, torch.bfloat16
    )


_IN_DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "torch.bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "torch.float16": torch.float16,
    "fp16": torch.float16,
}


def _in_torch_dtype(a_dtype: str, out_dtype: torch.dtype) -> torch.dtype:
    key = a_dtype.strip().lower()
    if key in _IN_DTYPE_MAP:
        return _IN_DTYPE_MAP[key]
    return torch.float16 if out_dtype == torch.float16 else torch.bfloat16


def _make_family_fixture(
    *,
    family: str,
    mode: str,
    experts: int,
    n: int,
    k: int,
    rows: int,
    out_dtype: torch.dtype,
    a_dtype: str = "",
    group_size: int = 0,
    block_size: int = 1,
    top_k: int = 1,
    dev: torch.device,
    seed: int,
    counts: list[int] | None = None,
) -> dict[str, Any]:
    """Build deterministic non-zero signed-mixed tensors with O(1) output dynamic range."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    grouped = mode != "dense"
    eff_e = experts if grouped else 1
    e_prefix = (eff_e,) if grouped else ()

    if mode == "grouped_masked":
        cap = max(1, rows // eff_e)
        if counts is None or len(counts) != eff_e:
            counts = [max(1, cap // 2)] * eff_e
        counts = [max(0, min(cap, int(c))) for c in counts]
        layout = _counts_to_layout_tensor(counts, mode, dev)
        x_shape = (eff_e, cap, k)
        out_shape = (eff_e, cap, n)
        scale_rows = eff_e * cap
    elif mode == "grouped_contiguous":
        if counts is None or len(counts) != eff_e or any(int(c) < 0 for c in counts) or sum(counts) > rows:
            base, rem = divmod(rows, eff_e)
            counts = [base + (1 if i < rem else 0) for i in range(eff_e)]
        counts = [int(c) for c in counts]
        layout = _counts_to_layout_tensor(counts, mode, dev)
        x_shape = (rows, k)
        out_shape = (rows, n)
        scale_rows = rows
    elif mode == "batched":
        m_grp = max(1, rows // eff_e)
        layout = None
        x_shape = (eff_e, m_grp, k)
        out_shape = (eff_e, m_grp, n)
        scale_rows = eff_e * m_grp
    elif mode == "grouped_strided":
        m_grp = max(1, rows // eff_e)
        layout = None
        x_shape = (m_grp, eff_e, k)
        out_shape = (m_grp, eff_e, n)
        scale_rows = m_grp * eff_e
    elif mode == "indexed":
        layout = None
        eff_topk = max(1, int(top_k))
        x_shape = (rows, k)
        out_shape = (rows * eff_topk, n)
        scale_rows = rows
    else:
        layout = None
        x_shape = (rows, k)
        out_shape = (rows, n)
        scale_rows = rows

    sorted_ids = expert_ids = num_padded = None
    if mode == "indexed":
        eff_topk = max(1, int(top_k))
        total_slots = rows * eff_topk
        bs = block_size if block_size in (16, 32, 64, 128) else 16
        assign = torch.randint(0, eff_e, (total_slots,), generator=gen)
        chunks: list[int] = []
        eids: list[int] = []
        for e in range(eff_e):
            idxs = torch.nonzero(assign == e, as_tuple=False).flatten().tolist()
            for off in range(0, len(idxs), bs):
                c = idxs[off : off + bs]
                c += [total_slots] * (bs - len(c))
                chunks.extend(c)
                eids.append(e)
        chunks.extend([total_slots] * bs)
        eids.append(-1)
        sorted_ids = torch.tensor(chunks, dtype=torch.int32, device=dev)
        expert_ids = torch.tensor(eids, dtype=torch.int32, device=dev)
        num_padded = torch.tensor([len(chunks)], dtype=torch.int32, device=dev)

    sa_shape = (
        (eff_e, rows // eff_e)
        if mode == "grouped_masked"
        else ((rows // eff_e, eff_e) if mode == "grouped_strided" else (scale_rows,))
    )

    if family == "w16a16":
        from humming.ops.hip_w16a16 import ensure_w16a16_workspace, pack_w16a16_n32

        in_dt = _in_torch_dtype(a_dtype, out_dtype)
        inv_s = 1.0 / max(1.0, (k / 16.0) ** 0.25)
        x = (torch.randn(x_shape, generator=gen) * inv_s).to(in_dt).to(dev)
        w_raw = (torch.randn((*e_prefix, n, k), generator=gen) * inv_s).to(in_dt).to(dev)
        if grouped:
            e_mult = torch.linspace(0.6, 1.4, eff_e, device=dev, dtype=in_dt).view(eff_e, 1, 1)
            w_raw = (w_raw * e_mult).contiguous()
        wp = pack_w16a16_n32(w_raw)
        ensure_w16a16_workspace(dev, 16 * 1024 * 1024)
        return {
            "x": x, "w_raw": w_raw, "wp": wp, "sa": None, "sb": None, "w_deq": w_raw,
            "layout": layout, "sorted_ids": sorted_ids, "expert_ids": expert_ids,
            "num_padded": num_padded, "out_shape": out_shape, "counts": counts, "top_k": max(1, int(top_k)),
        }

    if family == "w4a8_int8":
        from humming.ops.hip_w4a8 import ensure_w4a8_workspace, pack_w4a8_n32

        x = torch.randint(-64, 65, x_shape, generator=gen, dtype=torch.int8).to(dev)
        q4 = torch.randint(1, 16, (*e_prefix, n, k), generator=gen, dtype=torch.int32)
        words = torch.zeros((*e_prefix, n, k // 8), dtype=torch.int32)
        for j in range(8):
            words |= (q4[..., j::8] & 15) << (4 * j)
        w_raw = words.to(dev)
        wp = pack_w4a8_n32(w_raw)
        sa = (0.04 + 0.04 * torch.rand(sa_shape, generator=gen)).to(torch.float32).to(dev)
        sb = (0.04 + 0.04 * torch.rand((*e_prefix, n), generator=gen)).to(torch.float32).to(dev)
        ensure_w4a8_workspace(dev, 16 * 1024 * 1024)
        return {
            "x": x, "w_raw": w_raw, "wp": wp, "sa": sa, "sb": sb, "w_deq": (q4 - 8).to(torch.int8).to(dev),
            "layout": layout, "sorted_ids": sorted_ids, "expert_ids": expert_ids,
            "num_padded": num_padded, "out_shape": out_shape, "counts": counts, "top_k": max(1, int(top_k)),
        }

    if family in ("w8a8_int8", "w8a8_fp8"):
        from humming.ops.hip_w8a8 import ensure_w8a8_workspace, pack_w8a8_n32

        if family == "w8a8_fp8":
            inv_s = 1.0 / max(1.0, (k / 64.0) ** 0.25)
            x = (torch.randn(x_shape, generator=gen) * inv_s).clamp(-3.5, 3.5).to(torch.float8_e4m3fn).to(dev)
            w_raw = (torch.randn((*e_prefix, n, k), generator=gen) * inv_s).clamp(-3.5, 3.5).to(torch.float8_e4m3fn).to(dev)
            sa = (0.8 + 0.4 * torch.rand(sa_shape, generator=gen)).to(torch.float32).to(dev)
            sb = (0.8 + 0.4 * torch.rand((*e_prefix, n), generator=gen)).to(torch.float32).to(dev)
        else:
            x = torch.randint(-64, 65, x_shape, generator=gen, dtype=torch.int8).to(dev)
            w_raw = torch.randint(-64, 65, (*e_prefix, n, k), generator=gen, dtype=torch.int8).to(dev)
            sa = (0.02 + 0.02 * torch.rand(sa_shape, generator=gen)).to(torch.float32).to(dev)
            sb = (0.02 + 0.02 * torch.rand((*e_prefix, n), generator=gen)).to(torch.float32).to(dev)
        wp = pack_w8a8_n32(w_raw)
        ensure_w8a8_workspace(dev, 16 * 1024 * 1024)
        return {
            "x": x, "w_raw": w_raw, "wp": wp, "sa": sa, "sb": sb, "w_deq": w_raw,
            "layout": layout, "sorted_ids": sorted_ids, "expert_ids": expert_ids,
            "num_padded": num_padded, "out_shape": out_shape, "counts": counts, "top_k": max(1, int(top_k)),
        }

    if family == "w4a16_bf16":
        from humming.ops.hip_w4a16 import pack_w4a16_n32, pack_w4a16_scale

        in_dt = _in_torch_dtype(a_dtype, out_dtype)
        inv_s = 1.0 / max(1.0, (k / 64.0) ** 0.25)
        x = (torch.randn(x_shape, generator=gen) * inv_s).to(in_dt).to(dev)
        q4 = torch.randint(1, 16, (*e_prefix, n, k), generator=gen, dtype=torch.int32)
        words = torch.zeros((*e_prefix, n, k // 8), dtype=torch.int32)
        for j in range(8):
            words |= (q4[..., j::8] & 15) << (4 * j)
        w_raw = words.to(dev)
        gs = group_size if group_size > 0 else k
        sb_raw = (0.08 + 0.08 * torch.rand((*e_prefix, n, k // gs), generator=gen)).to(in_dt).to(dev)
        wp = pack_w4a16_n32(w_raw)
        sbp = pack_w4a16_scale(
            sb_raw, n=n, k=k, group_size=group_size, act_dtype=in_dt, experts=(eff_e if grouped else 0),
        )
        w_deq = ((q4.to(dev).float() - 8.0).unflatten(-1, (k // gs, gs)) * sb_raw.float().unsqueeze(-1)).reshape(*e_prefix, n, k)
        return {
            "x": x, "w_raw": w_raw, "wp": wp, "sa": None, "sb": sbp, "w_deq": w_deq,
            "layout": layout, "sorted_ids": sorted_ids, "expert_ids": expert_ids,
            "num_padded": num_padded, "out_shape": out_shape, "counts": counts, "top_k": max(1, int(top_k)),
        }

    raise ValueError(f"unsupported family {family!r}")


def _verify_independent_fp32_ref(
    actual: torch.Tensor,
    *,
    family: str,
    mode: str,
    fix: dict[str, Any],
    experts: int,
    out_dtype: torch.dtype,
    k: int,
) -> tuple[bool, str]:
    """Always verify candidate output against an independent PyTorch FP32 reference."""
    w_deq = fix.get("w_deq")
    if w_deq is None:
        return False, "missing dequantized weights for independent FP32 reference"
    x_raw = fix["x"]
    sa = fix["sa"]
    sb = fix["sb"]
    n = w_deq.size(-2)

    if mode == "dense":
        rows = x_raw.size(0)
        w_f = w_deq.float()
        if rows * n <= 16_777_216:
            ref = x_raw.float() @ w_f.t()
            if sa is not None and sb is not None:
                ref = ref * sa.reshape(-1, 1) * sb.reshape(1, -1)
            ok = _outputs_close(actual, ref, family, out_dtype, k)
            return ok, "" if ok else "dense candidate disagrees with independent FP32 reference"
        idx = torch.tensor(list(range(min(64, rows))) + list(range(max(64, rows - 64), rows)), device=x_raw.device)
        ref_s = x_raw.index_select(0, idx).float() @ w_f.t()
        if sa is not None and sb is not None:
            ref_s = ref_s * sa.reshape(-1).index_select(0, idx).unsqueeze(-1) * sb.reshape(1, -1)
        ok = _outputs_close(actual.index_select(0, idx), ref_s, family, out_dtype, k)
        return ok, "" if ok else "large dense candidate disagrees with sliced independent FP32 reference"

    if mode == "batched":
        ref = torch.bmm(x_raw.float(), w_deq.float().transpose(1, 2))
        ok = _outputs_close(actual, ref, family, out_dtype, k)
        return ok, "" if ok else "batched candidate disagrees with independent FP32 reference"

    if mode == "grouped_strided":
        ref = torch.einsum("mgk,gnk->mgn", x_raw.float(), w_deq.float())
        if sa is not None and sb is not None:
            ref = ref * sa.unsqueeze(-1) * sb.unsqueeze(0)
        ok = _outputs_close(actual, ref, family, out_dtype, k)
        return ok, "" if ok else "grouped_strided candidate disagrees with independent FP32 reference"

    if mode == "grouped_masked":
        counts = fix["counts"] or []
        for e in range(experts):
            lv = counts[e] if e < len(counts) else 0
            if lv > 0:
                ye = x_raw[e, :lv].float() @ w_deq[e].float().t()
                if sa is not None and sb is not None:
                    ye = ye * sa[e, :lv].unsqueeze(-1) * sb[e].unsqueeze(0)
                if not _outputs_close(actual[e, :lv], ye, family, out_dtype, k):
                    return False, f"grouped_masked expert={e} disagrees with independent FP32 reference"
        return True, ""

    if mode == "grouped_contiguous":
        counts = fix["counts"] or []
        off = 0
        for e in range(experts):
            lv = counts[e] if e < len(counts) else 0
            if lv > 0:
                ye = x_raw[off : off + lv].float() @ w_deq[e].float().t()
                if sa is not None and sb is not None:
                    ye = ye * sa[off : off + lv].unsqueeze(-1) * sb[e].unsqueeze(0)
                if not _outputs_close(actual[off : off + lv], ye, family, out_dtype, k):
                    return False, f"grouped_contiguous expert={e} disagrees with independent FP32 reference"
                off += lv
        return True, ""

    x_f = x_raw.float()
    w_f = w_deq.float()

    if mode == "indexed":
        top_k = max(1, int(fix.get("top_k", 1)))
        limit = actual.size(0)
        sorted_ids = fix["sorted_ids"].cpu().tolist()
        expert_ids = fix["expert_ids"].cpu().tolist()
        num_padded = int(fix["num_padded"].item())
        bs = max(1, len(sorted_ids) // max(1, len(expert_ids)))
        ref = torch.zeros_like(actual, dtype=torch.float32)
        sa_1d = sa.reshape(-1) if sa is not None else None
        for b_idx, eid in enumerate(expert_ids):
            if eid < 0 or eid >= experts:
                continue
            start = b_idx * bs
            if start >= num_padded:
                break
            end = min(start + bs, num_padded)
            dsts = [d for d in sorted_ids[start:end] if 0 <= d < limit]
            if not dsts:
                continue
            srcs = [d // top_k for d in dsts]
            src_t = torch.tensor(srcs, device=x_f.device, dtype=torch.long)
            dst_t = torch.tensor(dsts, device=x_f.device, dtype=torch.long)
            ye = x_f.index_select(0, src_t) @ w_f[eid].t()
            if sa_1d is not None and sb is not None:
                ye = ye * sa_1d.index_select(0, src_t).unsqueeze(-1) * sb[eid].unsqueeze(0)
            ref.index_copy_(0, dst_t, ye)
        ok = _outputs_close(actual, ref, family, out_dtype, k)
        return ok, "" if ok else "indexed candidate disagrees with independent FP32 reference"

    return False, f"unsupported mode {mode!r} for independent FP32 reference"


def _launch_candidate(
    *,
    family: str,
    mode: str,
    fix: dict[str, Any],
    outputs: torch.Tensor,
    n: int,
    out_dtype: torch.dtype,
    group_size: int,
    block_size: int,
    schedule_id: int,
    persistent_ctas: int,
    valid_shape_m: int = 0,
    workspace: torch.Tensor | None = None,
) -> torch.Tensor:
    top_k = int(fix.get("top_k", 1)) if mode == "indexed" else 1
    if family == "w16a16":
        from humming.ops.hip_w16a16 import hip_w16a16_gemm

        return hip_w16a16_gemm(
            fix["x"], fix["wp"],
            gemm_type=mode, logical_n=n,
            expert_layout=fix["layout"],
            sorted_ids=fix["sorted_ids"],
            expert_ids=fix["expert_ids"],
            num_tokens_padded=fix["num_padded"],
            top_k=top_k,
            block_size=block_size if mode == "indexed" else None,
            outputs=outputs, output_dtype=out_dtype,
            valid_shape_m=valid_shape_m,
            schedule_id=schedule_id, persistent_ctas=persistent_ctas,
            workspace=workspace,
        )
    if family == "w4a8_int8":
        from humming.ops.hip_w4a8 import hip_w4a8_gemm

        return hip_w4a8_gemm(
            fix["x"], fix["wp"], fix["sa"], fix["sb"],
            gemm_type=mode,
            expert_layout=fix["layout"],
            sorted_ids=fix["sorted_ids"],
            expert_ids=fix["expert_ids"],
            num_tokens_padded=fix["num_padded"],
            top_k=top_k,
            block_size=block_size if mode == "indexed" else None,
            outputs=outputs, output_dtype=out_dtype,
            valid_shape_m=valid_shape_m,
            schedule_id=schedule_id, persistent_ctas=persistent_ctas,
            workspace=workspace,
        )
    if family in ("w8a8_int8", "w8a8_fp8"):
        from humming.ops.hip_w8a8 import hip_w8a8_gemm

        w_dt = torch.float8_e4m3fn if family == "w8a8_fp8" else torch.int8
        return hip_w8a8_gemm(
            fix["x"], fix["wp"], fix["sa"], fix["sb"],
            gemm_type=mode,
            weight_dtype=w_dt,
            expert_layout=fix["layout"],
            sorted_ids=fix["sorted_ids"],
            expert_ids=fix["expert_ids"],
            num_tokens_padded=fix["num_padded"],
            top_k=top_k,
            block_size=block_size if mode == "indexed" else None,
            outputs=outputs, output_dtype=out_dtype,
            valid_shape_m=valid_shape_m,
            schedule_id=schedule_id, persistent_ctas=persistent_ctas,
            workspace=workspace,
        )
    if family == "w4a16_bf16":
        from humming.ops.hip_w4a16 import hip_w4a16_gemm

        return hip_w4a16_gemm(
            fix["x"], fix["wp"], fix["sb"],
            group_size=group_size,
            gemm_type=mode,
            expert_layout=fix["layout"],
            sorted_ids=fix["sorted_ids"],
            expert_ids=fix["expert_ids"],
            num_tokens_padded=fix["num_padded"],
            top_k=top_k,
            block_size=block_size if mode == "indexed" else None,
            outputs=outputs, output_dtype=out_dtype,
            valid_shape_m=valid_shape_m,
            schedule_id=schedule_id, persistent_ctas=persistent_ctas,
        )
    raise ValueError(f"unsupported family {family!r}")


def _outputs_close(actual: torch.Tensor, ref: torch.Tensor, family: str, out_dtype: torch.dtype, k: int) -> bool:
    if actual.numel() == 0 and ref.numel() == 0:
        return True
    if out_dtype == torch.float32:
        max_rel_l2 = 5e-3
        atol = 2e-3 * max(1.0, (k / 128.0) ** 0.5)
        rtol = 2e-3
    elif family == "w8a8_fp8":
        max_rel_l2 = 6e-2
        atol = 1.5e-1 * max(1.0, (k / 256.0) ** 0.5)
        rtol = 5e-2
    else:
        max_rel_l2 = 3e-2
        atol = 1e-1 * max(1.0, (k / 256.0) ** 0.5)
        rtol = 3e-2

    chunk_sz = 16_777_216
    if actual.numel() > chunk_sz:
        flat_a = actual.reshape(-1)
        flat_r = ref.reshape(-1)
        ref_sq = 0.0
        act_sq = 0.0
        diff_sq = 0.0
        for s in range(0, flat_a.numel(), chunk_sz):
            ca = flat_a[s : s + chunk_sz]
            if torch.isnan(ca).any() or torch.isinf(ca).any():
                return False
            af = ca.float()
            rf = flat_r[s : s + chunk_sz].float()
            ref_sq += float(torch.dot(rf, rf).item())
            act_sq += float(torch.dot(af, af).item())
            df = af - rf
            diff_sq += float(torch.dot(df, df).item())
            if not torch.allclose(af, rf, atol=atol, rtol=rtol):
                return False
        ref_norm = math.sqrt(ref_sq)
        act_norm = math.sqrt(act_sq)
        if ref_norm > 1e-3 and act_norm < 1e-4 * ref_norm:
            return False
        return (math.sqrt(diff_sq) / max(ref_norm, 1e-6)) <= max_rel_l2

    if torch.isnan(actual).any() or torch.isinf(actual).any():
        return False
    a_f = actual.float()
    r_f = ref.float()
    ref_norm = float(torch.linalg.vector_norm(r_f).item())
    act_norm = float(torch.linalg.vector_norm(a_f).item())
    if ref_norm > 1e-3 and act_norm < 1e-4 * ref_norm:
        return False
    rel_l2 = float(torch.linalg.vector_norm(a_f - r_f).item()) / max(ref_norm, 1e-6)
    if rel_l2 > max_rel_l2:
        return False
    return bool(torch.allclose(a_f, r_f, atol=atol, rtol=rtol))


def _outputs_close_for_mode(
    actual: torch.Tensor,
    ref: torch.Tensor,
    *,
    mode: str,
    counts: list[int] | None,
    family: str,
    out_dtype: torch.dtype,
    k: int,
) -> bool:
    if mode == "grouped_masked" and counts is not None:
        for e, lv in enumerate(counts):
            if lv > 0 and not _outputs_close(actual[e, :lv], ref[e, :lv], family, out_dtype, k):
                return False
        return True
    if mode == "grouped_contiguous" and counts is not None:
        total_valid = sum(counts)
        if total_valid == 0:
            return True
        return _outputs_close(actual[:total_valid], ref[:total_valid], family, out_dtype, k)
    return _outputs_close(actual, ref, family, out_dtype, k)


def _required_workspace_bytes(family: str, rows: int, n: int, schedule_id: int, groups: int = 1) -> int:
    if family == "w4a8_int8":
        from humming.ops.hip_w4a8 import w4a8_workspace_bytes

        return w4a8_workspace_bytes(rows, n, schedule_id)
    if family in ("w8a8_int8", "w8a8_fp8"):
        from humming.ops.hip_w8a8 import w8a8_workspace_bytes

        return w8a8_workspace_bytes(rows, n, schedule_id)
    if family == "w16a16":
        from humming.ops.hip_w16a16 import w16a16_workspace_bytes

        return w16a16_workspace_bytes(rows, n, schedule_id, groups)
    return 0


def run_hcu_correctness_suite_v1(
    *,
    family: str,
    arch: str,
    mode: str,
    experts: int,
    n: int,
    k: int,
    rows: int,
    out_dtype: torch.dtype,
    a_dtype: str = "",
    group_size: int = 0,
    block_size: int = 1,
    top_k: int = 1,
    valid_shape_m: int = 0,
    counts: list[int] | None = None,
    baseline_schedule: int,
    baseline_ctas: int,
    winner_schedule: int,
    winner_ctas: int,
    dev: torch.device,
) -> tuple[bool, str]:
    """Line 3 of Safety Defense: HCU Correctness Suite v1 run on EVERY winner before COMMITTED."""
    canary = 97.5
    try:
        fix = _make_family_fixture(
            family=family, mode=mode, experts=experts, n=n, k=k, rows=rows,
            out_dtype=out_dtype, a_dtype=a_dtype, group_size=group_size,
            block_size=block_size, top_k=top_k, dev=dev, seed=701, counts=counts,
        )
        out_shape = fix["out_shape"]
        ref_out = torch.full(out_shape, canary, dtype=out_dtype, device=dev)
        _launch_candidate(
            family=family, mode=mode, fix=fix, outputs=ref_out, n=n, out_dtype=out_dtype,
            group_size=group_size, block_size=block_size,
            schedule_id=baseline_schedule, persistent_ctas=baseline_ctas, valid_shape_m=valid_shape_m,
        )
        flat_rows = ref_out.numel() // n
        buf = torch.full((flat_rows + 2, n), canary, dtype=out_dtype, device=dev)
        cand_view = buf[1:-1].view(out_shape)
        _launch_candidate(
            family=family, mode=mode, fix=fix, outputs=cand_view, n=n, out_dtype=out_dtype,
            group_size=group_size, block_size=block_size,
            schedule_id=winner_schedule, persistent_ctas=winner_ctas, valid_shape_m=valid_shape_m,
        )
        torch.cuda.synchronize()
        if not (torch.all(buf[0] == canary) and torch.all(buf[-1] == canary)):
            return False, "Canary OOB write detected around output buffer"
        if mode == "grouped_contiguous" and fix["counts"] is not None:
            valid_total = sum(fix["counts"])
            if valid_total < rows and not torch.all(cand_view[valid_total:] == canary):
                return False, "grouped_contiguous Canary padding rows overwritten"
        if not _outputs_close_for_mode(
            cand_view, ref_out, mode=mode, counts=fix["counts"], family=family, out_dtype=out_dtype, k=k,
        ):
            return False, "Winner disagrees with baseline on Canary target check"

        if mode in ("grouped_masked", "grouped_contiguous") and fix["counts"] is not None and sum(fix["counts"]) == 0:
            nonempty_counts = [0] * experts
            cap_or_r = max(1, rows // experts) if mode == "grouped_masked" else rows
            nonempty_counts[0] = max(1, min(cap_or_r, 2))
            fix_ne = _make_family_fixture(
                family=family, mode=mode, experts=experts, n=n, k=k, rows=rows,
                out_dtype=out_dtype, a_dtype=a_dtype, group_size=group_size,
                block_size=block_size, top_k=top_k, dev=dev, seed=703, counts=nonempty_counts,
            )
            cand_ne = torch.full(fix_ne["out_shape"], canary, dtype=out_dtype, device=dev)
            _launch_candidate(
                family=family, mode=mode, fix=fix_ne, outputs=cand_ne, n=n, out_dtype=out_dtype,
                group_size=group_size, block_size=block_size,
                schedule_id=winner_schedule, persistent_ctas=winner_ctas, valid_shape_m=valid_shape_m,
            )
            torch.cuda.synchronize()
            fp32_ok, fp32_msg = _verify_independent_fp32_ref(
                cand_ne, family=family, mode=mode, fix=fix_ne, experts=experts, out_dtype=out_dtype, k=k,
            )
            if not fp32_ok:
                return False, fp32_msg
        else:
            fp32_ok, fp32_msg = _verify_independent_fp32_ref(
                cand_view, family=family, mode=mode, fix=fix, experts=experts, out_dtype=out_dtype, k=k,
            )
            if not fp32_ok:
                return False, fp32_msg

        cand2 = torch.full(out_shape, canary, dtype=out_dtype, device=dev)
        _launch_candidate(
            family=family, mode=mode, fix=fix, outputs=cand2, n=n, out_dtype=out_dtype,
            group_size=group_size, block_size=block_size,
            schedule_id=winner_schedule, persistent_ctas=winner_ctas, valid_shape_m=valid_shape_m,
        )
        torch.cuda.synchronize()
        if not torch.equal(cand_view, cand2):
            return False, "Winner failed bitwise determinism check"

        if mode == "dense":
            alt_rows = max(1, 8 if rows != 8 else 16)
            alt_errs = validate_schedule_entry(
                family=family, arch=arch, mode=mode, experts=1, n=n, k=k,
                m_min=alt_rows, m_max=alt_rows, schedule_id=winner_schedule, ctas=winner_ctas,
                ctas_mode="abs", group_size=group_size, out_dtype=str(out_dtype).replace("torch.", ""),
            )
            b_rows = alt_rows if not alt_errs else rows
            fix_b = _make_family_fixture(
                family=family, mode=mode, experts=1, n=n, k=k, rows=b_rows,
                out_dtype=out_dtype, a_dtype=a_dtype, group_size=group_size,
                block_size=block_size, dev=dev, seed=709,
            )
            fix_c = _make_family_fixture(
                family=family, mode=mode, experts=1, n=n, k=k, rows=rows,
                out_dtype=out_dtype, a_dtype=a_dtype, group_size=group_size,
                block_size=block_size, dev=dev, seed=727,
            )

            ws: torch.Tensor | None = None
            if family in ("w4a8_int8", "w8a8_int8", "w8a8_fp8", "w16a16"):
                ws_dtype = torch.float32 if family in ("w16a16", "w8a8_fp8") else torch.int32
                req_bytes = max(
                    16 * 1024 * 1024,
                    _required_workspace_bytes(family, rows, n, winner_schedule),
                    _required_workspace_bytes(family, b_rows, n, winner_schedule),
                    _required_workspace_bytes(family, rows, n, baseline_schedule),
                )
                ws = torch.empty((req_bytes + 3) // 4, dtype=ws_dtype, device=dev)

            out_a1 = torch.empty(out_shape, dtype=out_dtype, device=dev)
            out_b = torch.empty(fix_b["out_shape"], dtype=out_dtype, device=dev)
            ref_b = torch.empty(fix_b["out_shape"], dtype=out_dtype, device=dev)
            out_a2 = torch.empty(out_shape, dtype=out_dtype, device=dev)
            out_c = torch.empty(out_shape, dtype=out_dtype, device=dev)
            ref_c = torch.empty(out_shape, dtype=out_dtype, device=dev)

            _launch_candidate(
                family=family, mode=mode, fix=fix, outputs=out_a1, n=n, out_dtype=out_dtype,
                group_size=group_size, block_size=block_size,
                schedule_id=winner_schedule, persistent_ctas=winner_ctas, workspace=ws,
            )
            _launch_candidate(
                family=family, mode=mode, fix=fix_b, outputs=out_b, n=n, out_dtype=out_dtype,
                group_size=group_size, block_size=block_size,
                schedule_id=winner_schedule, persistent_ctas=winner_ctas, workspace=ws,
            )
            _launch_candidate(
                family=family, mode=mode, fix=fix, outputs=out_a2, n=n, out_dtype=out_dtype,
                group_size=group_size, block_size=block_size,
                schedule_id=winner_schedule, persistent_ctas=winner_ctas, workspace=ws,
            )
            empty_fix = dict(fix, x=fix["x"][:0])
            if fix["sa"] is not None:
                empty_fix["sa"] = fix["sa"][:0]
            empty_out = torch.empty((0, n), dtype=out_dtype, device=dev)
            _launch_candidate(
                family=family, mode=mode, fix=empty_fix, outputs=empty_out, n=n, out_dtype=out_dtype,
                group_size=group_size, block_size=block_size,
                schedule_id=winner_schedule, persistent_ctas=winner_ctas, workspace=ws,
            )
            _launch_candidate(
                family=family, mode=mode, fix=fix_c, outputs=out_c, n=n, out_dtype=out_dtype,
                group_size=group_size, block_size=block_size,
                schedule_id=winner_schedule, persistent_ctas=winner_ctas, workspace=ws,
            )
            _launch_candidate(
                family=family, mode=mode, fix=fix_b, outputs=ref_b, n=n, out_dtype=out_dtype,
                group_size=group_size, block_size=block_size,
                schedule_id=baseline_schedule, persistent_ctas=baseline_ctas,
            )
            _launch_candidate(
                family=family, mode=mode, fix=fix_c, outputs=ref_c, n=n, out_dtype=out_dtype,
                group_size=group_size, block_size=block_size,
                schedule_id=baseline_schedule, persistent_ctas=baseline_ctas,
            )
            torch.cuda.synchronize()
            if not torch.equal(out_a1, out_a2):
                return False, "Failed A->B->A->Empty->C workspace reuse invariance (A1 != A2)"
            if not _outputs_close(out_b, ref_b, family, out_dtype, k):
                return False, "Failed heterogeneous B step in A->B->A->Empty->C sequence"
            if not _outputs_close(out_c, ref_c, family, out_dtype, k):
                return False, "Failed distinct C step in A->B->A->Empty->C sequence"

            orig_x = fix["x"].clone()
            g_out = torch.empty(out_shape, dtype=out_dtype, device=dev)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _launch_candidate(
                    family=family, mode=mode, fix=fix, outputs=g_out, n=n, out_dtype=out_dtype,
                    group_size=group_size, block_size=block_size,
                    schedule_id=winner_schedule, persistent_ctas=winner_ctas, workspace=ws,
                )
            for step, src_x in enumerate((fix_c["x"], orig_x)):
                fix["x"].copy_(src_x)
                g.replay()
                torch.cuda.synchronize()
                ref_step = torch.empty(out_shape, dtype=out_dtype, device=dev)
                _launch_candidate(
                    family=family, mode=mode, fix=fix, outputs=ref_step, n=n, out_dtype=out_dtype,
                    group_size=group_size, block_size=block_size,
                    schedule_id=baseline_schedule, persistent_ctas=baseline_ctas,
                )
                torch.cuda.synchronize()
                if not _outputs_close(g_out, ref_step, family, out_dtype, k):
                    return False, f"HIP Graph same-address replay mismatch at step {step}"

        if mode == "grouped_masked":
            cap = max(1, rows // experts)
            skew_first = [0] * experts
            skew_first[0] = cap
            skew_last = [0] * experts
            skew_last[-1] = cap
            skew_both = [0] * experts
            skew_both[0] = cap
            skew_both[-1] = 1
            for label, test_counts, m_hint in (
                ("all_empty", [0] * experts, 0),
                ("hot_first", skew_first, 1),
                ("hot_last", skew_last, rows),
                ("hot_both", skew_both, cap),
            ):
                fix["layout"].copy_(torch.tensor(test_counts, dtype=torch.int32, device=dev))
                ref_m = torch.full(out_shape, canary, dtype=out_dtype, device=dev)
                cand_m = torch.full(out_shape, canary, dtype=out_dtype, device=dev)
                _launch_candidate(
                    family=family, mode=mode, fix=fix, outputs=ref_m, n=n, out_dtype=out_dtype,
                    group_size=group_size, block_size=block_size,
                    schedule_id=baseline_schedule, persistent_ctas=baseline_ctas, valid_shape_m=m_hint,
                )
                _launch_candidate(
                    family=family, mode=mode, fix=fix, outputs=cand_m, n=n, out_dtype=out_dtype,
                    group_size=group_size, block_size=block_size,
                    schedule_id=winner_schedule, persistent_ctas=winner_ctas, valid_shape_m=m_hint,
                )
                torch.cuda.synchronize()
                for e, lv in enumerate(test_counts):
                    if lv > 0 and not _outputs_close(cand_m[e, :lv], ref_m[e, :lv], family, out_dtype, k):
                        return False, f"MoE masked mismatch on {label} expert={e}"
                    if lv < cap and not torch.all(cand_m[e, lv:] == canary):
                        return False, f"MoE masked Canary overwritten on {label} expert={e}"

            g_out = torch.full(out_shape, canary, dtype=out_dtype, device=dev)
            gm = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gm):
                _launch_candidate(
                    family=family, mode=mode, fix=fix, outputs=g_out, n=n, out_dtype=out_dtype,
                    group_size=group_size, block_size=block_size,
                    schedule_id=winner_schedule, persistent_ctas=winner_ctas,
                )
            for dyn_counts in ([0] * experts, skew_both):
                g_out.fill_(canary)
                fix["layout"].copy_(torch.tensor(dyn_counts, dtype=torch.int32, device=dev))
                gm.replay()
                torch.cuda.synchronize()
                ref_m = torch.full(out_shape, canary, dtype=out_dtype, device=dev)
                _launch_candidate(
                    family=family, mode=mode, fix=fix, outputs=ref_m, n=n, out_dtype=out_dtype,
                    group_size=group_size, block_size=block_size,
                    schedule_id=baseline_schedule, persistent_ctas=baseline_ctas,
                )
                torch.cuda.synchronize()
                for e, lv in enumerate(dyn_counts):
                    if lv > 0 and not _outputs_close(g_out[e, :lv], ref_m[e, :lv], family, out_dtype, k):
                        return False, f"MoE masked Graph replay mismatch expert={e}"
                    if lv < cap and not torch.all(g_out[e, lv:] == canary):
                        return False, f"MoE masked Graph replay Canary overwritten expert={e}"

        if mode == "grouped_contiguous":
            skew_first = [0] * experts
            skew_first[0] = rows
            padded_last = [0] * experts
            padded_last[-1] = max(1, rows // 2)
            g_out = torch.full(out_shape, canary, dtype=out_dtype, device=dev)
            gc_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gc_graph):
                _launch_candidate(
                    family=family, mode=mode, fix=fix, outputs=g_out, n=n, out_dtype=out_dtype,
                    group_size=group_size, block_size=block_size,
                    schedule_id=winner_schedule, persistent_ctas=winner_ctas, valid_shape_m=valid_shape_m,
                )
            for dyn_c in (skew_first, padded_last):
                g_out.fill_(canary)
                fix["layout"].copy_(_counts_to_layout_tensor(dyn_c, mode, dev))
                gc_graph.replay()
                torch.cuda.synchronize()
                ref_c = torch.full(out_shape, canary, dtype=out_dtype, device=dev)
                _launch_candidate(
                    family=family, mode=mode, fix=fix, outputs=ref_c, n=n, out_dtype=out_dtype,
                    group_size=group_size, block_size=block_size,
                    schedule_id=baseline_schedule, persistent_ctas=baseline_ctas, valid_shape_m=valid_shape_m,
                )
                torch.cuda.synchronize()
                vt = sum(dyn_c)
                if vt > 0 and not _outputs_close(g_out[:vt], ref_c[:vt], family, out_dtype, k):
                    return False, "MoE contiguous Graph replay mismatch on dynamic offsets"
                if vt < rows and not torch.all(g_out[vt:] == canary):
                    return False, "MoE contiguous Graph replay overwrote padding Canary"

        return True, "HCU Correctness Suite v1 passed"
    except Exception as exc:
        return False, f"HCU Correctness Suite v1 exception: {exc}"
    finally:
        gc.collect()
        torch.cuda.empty_cache()


def _resolve_baseline(
    w: TraceWorkload,
    target_m: int,
    valid_shape_m: int,
    arch: str,
    num_cu: int,
    *,
    also_bypass_model: bool = False,
    baseline_model: str = "",
) -> tuple[int, int]:
    from humming.tune.hcu import hcu_heuristics_map

    policy = hcu_heuristics_map[arch]
    bf16 = w.out_dtype != "float16"
    prev_model = os.environ.get("HUMMING_TUNE_MODEL")
    changed_model = False
    if baseline_model:
        if prev_model != baseline_model:
            os.environ["HUMMING_TUNE_MODEL"] = baseline_model
            changed_model = True
        eff_bypass_model = False
    else:
        eff_bypass_model = bool(also_bypass_model)
    try:
        with bypass_external_config(also_bypass_model=eff_bypass_model):
            if w.family == "w4a8_int8":
                return policy.select_w4a8_n32_schedule(
                    gemm_type=w.gemm_type, experts=w.experts, n=w.n, k=w.k,
                    rows=target_m, valid_shape_m=valid_shape_m, block_size=w.block_size or 1,
                    cu_count=num_cu, out_dtype=w.out_dtype,
                )
            if w.family in ("w8a8_int8", "w8a8_fp8"):
                return policy.select_w8a8_n32_schedule(
                    gemm_type=w.gemm_type, experts=w.experts, n=w.n, k=w.k,
                    rows=target_m, valid_shape_m=valid_shape_m, block_size=w.block_size or 1,
                    cu_count=num_cu, is_fp8=(w.family == "w8a8_fp8"), bf16_output=bf16,
                )
            if w.family == "w4a16_bf16":
                return policy.select_w4a16_n32_schedule(
                    gemm_type=w.gemm_type, experts=w.experts, n=w.n, k=w.k, group_size=w.group_size,
                    rows=target_m, valid_shape_m=valid_shape_m, block_size=w.block_size or 1,
                    cu_count=num_cu, out_dtype=w.out_dtype,
                )
            return policy.select_w16a16_n32_schedule(
                gemm_type=w.gemm_type, experts=w.experts, n=w.n, k=w.k,
                rows=target_m, valid_shape_m=valid_shape_m, block_size=w.block_size or 1,
                cu_count=num_cu, out_dtype=w.out_dtype,
            )
    finally:
        if changed_model:
            if prev_model is None:
                os.environ.pop("HUMMING_TUNE_MODEL", None)
            else:
                os.environ["HUMMING_TUNE_MODEL"] = prev_model


def _resolve_active_policy(
    w: TraceWorkload,
    target_m: int,
    valid_shape_m: int,
    arch: str,
    num_cu: int,
) -> tuple[int, int]:
    """Resolve active schedule under current HUMMING_TUNE_MODEL / HUMMING_TUNE_CONFIG."""
    from humming.tune.hcu import hcu_heuristics_map

    policy = hcu_heuristics_map[arch]
    bf16 = w.out_dtype != "float16"
    if w.family == "w4a8_int8":
        return policy.select_w4a8_n32_schedule(
            gemm_type=w.gemm_type, experts=w.experts, n=w.n, k=w.k,
            rows=target_m, valid_shape_m=valid_shape_m, block_size=w.block_size or 1,
            cu_count=num_cu, out_dtype=w.out_dtype,
        )
    if w.family in ("w8a8_int8", "w8a8_fp8"):
        return policy.select_w8a8_n32_schedule(
            gemm_type=w.gemm_type, experts=w.experts, n=w.n, k=w.k,
            rows=target_m, valid_shape_m=valid_shape_m, block_size=w.block_size or 1,
            cu_count=num_cu, is_fp8=(w.family == "w8a8_fp8"), bf16_output=bf16,
        )
    if w.family == "w4a16_bf16":
        return policy.select_w4a16_n32_schedule(
            gemm_type=w.gemm_type, experts=w.experts, n=w.n, k=w.k, group_size=w.group_size,
            rows=target_m, valid_shape_m=valid_shape_m, block_size=w.block_size or 1,
            cu_count=num_cu, out_dtype=w.out_dtype,
        )
    return policy.select_w16a16_n32_schedule(
        gemm_type=w.gemm_type, experts=w.experts, n=w.n, k=w.k,
        rows=target_m, valid_shape_m=valid_shape_m, block_size=w.block_size or 1,
        cu_count=num_cu, out_dtype=w.out_dtype,
    )


def _primary_counts_for_task(task: TuneTask) -> list[int] | None:
    """Resolve exact expert count distribution matching ``task.point_key`` / ``valid_shape_m``."""
    w = task.workload
    if w.gemm_type not in ("grouped_masked", "grouped_contiguous"):
        return None
    eff_e = max(1, int(w.experts))
    cap = max(1, task.target_m // eff_e) if w.gemm_type == "grouped_masked" else task.target_m
    if not w.graph_captured:
        for _, pk_map in sorted(w.rank_point_counts.items()):
            for sample in pk_map.get(task.point_key) or []:
                if len(sample) == eff_e and (w.gemm_type != "grouped_contiguous" or 0 <= sum(sample) <= task.target_m):
                    return [min(cap, max(0, int(c))) for c in sample]
        for _, samples in sorted(w.rank_counts.items()):
            for sample in samples:
                if len(sample) == eff_e and (w.gemm_type != "grouped_contiguous" or 0 <= sum(sample) <= task.target_m):
                    return [min(cap, max(0, int(c))) for c in sample]
    total = task.valid_shape_m if task.valid_shape_m > 0 else (
        eff_e * max(1, cap // 2) if w.gemm_type == "grouped_masked" else task.target_m
    )
    if w.gemm_type == "grouped_contiguous":
        total = min(total, task.target_m)
    base, rem = divmod(max(1, total), eff_e)
    return [min(cap, base + (1 if i < rem else 0)) for i in range(eff_e)]


def _evaluate_task_on_device(
    task: TuneTask,
    *,
    device_id: int,
    arch: str,
    num_cu: int,
    preset: str,
    min_gain_pct: float,
    min_decode_gain_us: float,
    max_regression_pct: float,
    baseline_model: str = "",
) -> TaskOutcome:
    """Execute full single-task state machine on ONE pinned GPU."""
    w = task.workload
    m_bucket = task.m_bucket
    torch.cuda.set_device(device_id)
    dev = torch.device("cuda", device_id)
    out_dt = _out_torch_dtype(w.out_dtype)

    base_sched, base_ctas = _resolve_baseline(
        w, task.target_m, task.valid_shape_m, arch, num_cu,
        also_bypass_model=not bool(baseline_model),
        baseline_model=baseline_model,
    )
    cands = generate_candidates(
        family=w.family, arch=arch, num_cu=num_cu, mode=w.gemm_type,
        experts=w.experts, n=w.n, k=w.k, rows=task.target_m, valid_shape_m=task.valid_shape_m,
        group_size=w.group_size, block_size=w.block_size or 1,
        out_dtype=w.out_dtype, preset=preset, baseline=(base_sched, base_ctas),
    )
    if not cands:
        return TaskOutcome(
            family=w.family, mode=w.gemm_type, shape_key=task.shape_key,
            target_m=task.target_m, m_bucket_val=m_bucket, state="SKIPPED",
            reason="no legal candidates", out_dtype=w.out_dtype,
            verified=False, retryable=False,
        )

    distributions: list[tuple[str, list[int] | None]] = []
    if w.gemm_type in ("grouped_masked", "grouped_contiguous"):
        cap_eff = max(1, task.target_m // max(1, w.experts)) if w.gemm_type == "grouped_masked" else task.target_m
        if not w.graph_captured:
            for rk, pk_map in sorted(w.rank_point_counts.items()):
                exact_samples = pk_map.get(task.point_key) or []
                for idx_s, sample in enumerate(_select_representative_samples(exact_samples, max_pick=3)):
                    if len(sample) == w.experts and (w.gemm_type != "grouped_contiguous" or 0 <= sum(sample) <= task.target_m):
                        norm_s = [max(0, min(cap_eff, int(c))) for c in sample] if w.gemm_type == "grouped_masked" else [max(0, int(c)) for c in sample]
                        distributions.append((f"rank{rk}_s{idx_s}", norm_s))
            if not distributions and w.rank_counts:
                for rk, samples in sorted(w.rank_counts.items()):
                    matching = [
                        s for s in samples
                        if len(s) == w.experts and (w.gemm_type != "grouped_contiguous" or 0 <= sum(s) <= task.target_m)
                    ]
                    for idx_s, sample in enumerate(_select_representative_samples(matching, max_pick=3)):
                        norm_s = [max(0, min(cap_eff, int(c))) for c in sample] if w.gemm_type == "grouped_masked" else [max(0, int(c)) for c in sample]
                        distributions.append((f"rank{rk}_s{idx_s}", norm_s))
        if not distributions:
            total_or_cap = cap_eff if w.gemm_type == "grouped_masked" else task.target_m
            distributions.extend(_synthetic_moe_distributions(w.experts, total_or_cap, w.gemm_type))
        # Always enforce upper-bound full-expert regression gate for grouped_masked regardless of sample origin
        if w.gemm_type == "grouped_masked":
            upper_cnt = [min(cap_eff, max(1, m_bucket))] * max(1, w.experts)
            if all(d[1] != upper_cnt for d in distributions):
                distributions.append(("bucket_upper_uniform", upper_cnt))
    else:
        distributions.append(("dense", None))

    try:
        primary_counts = distributions[0][1]
        fix = _make_family_fixture(
            family=w.family, mode=w.gemm_type, experts=w.experts, n=w.n, k=w.k, rows=task.target_m,
            out_dtype=out_dt, a_dtype=w.a_dtype, group_size=w.group_size,
            block_size=w.block_size or 1, top_k=w.top_k, dev=dev, seed=42, counts=primary_counts,
        )
        ref_out = torch.zeros(fix["out_shape"], dtype=out_dt, device=dev)
        _launch_candidate(
            family=w.family, mode=w.gemm_type, fix=fix, outputs=ref_out, n=w.n, out_dtype=out_dt,
            group_size=w.group_size, block_size=w.block_size or 1,
            schedule_id=base_sched, persistent_ctas=base_ctas, valid_shape_m=task.valid_shape_m,
        )
        torch.cuda.synchronize()

        cand_out = torch.zeros(fix["out_shape"], dtype=out_dt, device=dev)
        reps = 10 if task.target_m <= 256 else 5
        timings: list[tuple[float, int, int]] = []
        cand_errors: list[str] = []
        base_screen_us = 1e9
        for sid, ctas in cands:
            try:
                cand_out.zero_()
                _launch_candidate(
                    family=w.family, mode=w.gemm_type, fix=fix, outputs=cand_out, n=w.n, out_dtype=out_dt,
                    group_size=w.group_size, block_size=w.block_size or 1,
                    schedule_id=sid, persistent_ctas=ctas, valid_shape_m=task.valid_shape_m,
                )
                torch.cuda.synchronize()
                if not _outputs_close_for_mode(
                    cand_out, ref_out, mode=w.gemm_type, counts=fix["counts"], family=w.family, out_dtype=out_dt, k=w.k,
                ):
                    cand_errors.append(f"sched={sid}: numerical mismatch")
                    continue
                t_us, _ = _measure_fn_us(
                    lambda sid=sid, ctas=ctas: _launch_candidate(
                        family=w.family, mode=w.gemm_type, fix=fix, outputs=cand_out, n=w.n, out_dtype=out_dt,
                        group_size=w.group_size, block_size=w.block_size or 1,
                        schedule_id=sid, persistent_ctas=ctas, valid_shape_m=task.valid_shape_m,
                    ),
                    reps=reps, iters=5,
                )
                timings.append((t_us, sid, ctas))
                if (sid, ctas) == (base_sched, base_ctas):
                    base_screen_us = t_us
            except Exception as exc:
                cand_errors.append(f"sched={sid}: {exc}")
                continue

        if not timings:
            return TaskOutcome(
                family=w.family, mode=w.gemm_type, shape_key=task.shape_key,
                target_m=task.target_m, m_bucket_val=m_bucket, state="FAILED",
                reason=f"all candidates failed ({'; '.join(cand_errors[:3])})", out_dtype=w.out_dtype,
            )

        timings.sort(key=lambda item: item[0])
        best_us, win_sched, win_ctas = timings[0]
        _, win_name = resolve_schedule_id(w.family, win_sched)

        if (win_sched, win_ctas) == (base_sched, base_ctas):
            return TaskOutcome(
                family=w.family, mode=w.gemm_type, shape_key=task.shape_key,
                target_m=task.target_m, m_bucket_val=m_bucket, state="SKIPPED",
                baseline_schedule=base_sched, baseline_ctas=base_ctas, baseline_us=base_screen_us,
                winner_schedule=win_sched, winner_name=win_name, winner_ctas=win_ctas, winner_us=best_us,
                reason="baseline is already fastest", out_dtype=w.out_dtype,
            )

        base_times: list[float] = []
        win_times: list[float] = []
        worst_reg_pct = 0.0
        max_drift_pct = 0.0
        for _, dist_counts in distributions:
            if dist_counts is not None and fix["layout"] is not None:
                if w.gemm_type == "grouped_contiguous" and sum(dist_counts) > fix["x"].size(0):
                    continue
                fix["layout"].copy_(_counts_to_layout_tensor(dist_counts, w.gemm_type, dev))
            b_us, w_us, drift_pct = _abba_measure(
                lambda: _launch_candidate(
                    family=w.family, mode=w.gemm_type, fix=fix, outputs=cand_out, n=w.n, out_dtype=out_dt,
                    group_size=w.group_size, block_size=w.block_size or 1,
                    schedule_id=base_sched, persistent_ctas=base_ctas, valid_shape_m=task.valid_shape_m,
                ),
                lambda: _launch_candidate(
                    family=w.family, mode=w.gemm_type, fix=fix, outputs=cand_out, n=w.n, out_dtype=out_dt,
                    group_size=w.group_size, block_size=w.block_size or 1,
                    schedule_id=win_sched, persistent_ctas=win_ctas, valid_shape_m=task.valid_shape_m,
                ),
                reps=reps, iters=7,
            )
            base_times.append(b_us)
            win_times.append(w_us)
            max_drift_pct = max(max_drift_pct, drift_pct)
            reg_pct = ((w_us - b_us) / max(1e-6, b_us)) * 100.0
            worst_reg_pct = max(worst_reg_pct, reg_pct)

        mean_base = sum(base_times) / len(base_times)
        mean_win = sum(win_times) / len(win_times)
        gain_us = mean_base - mean_win
        gain_pct = (gain_us / max(1e-6, mean_base)) * 100.0
        is_decode = m_bucket <= 64
        eff_min_gain_pct = max(min_gain_pct, 5.0) if w.graph_captured else min_gain_pct

        if max_drift_pct > _MAX_ABBA_DRIFT_PCT:
            return TaskOutcome(
                family=w.family, mode=w.gemm_type, shape_key=task.shape_key,
                target_m=task.target_m, m_bucket_val=m_bucket, state="SKIPPED",
                baseline_schedule=base_sched, baseline_ctas=base_ctas, baseline_us=mean_base,
                winner_schedule=win_sched, winner_name=win_name, winner_ctas=win_ctas, winner_us=mean_win,
                gain_pct=gain_pct, gain_us=gain_us, worst_regression_pct=worst_reg_pct,
                reason=f"unstable ABBA measurement (drift={max_drift_pct:.1f}% > {_MAX_ABBA_DRIFT_PCT:.0f}%)",
                out_dtype=w.out_dtype,
                verified=False, retryable=True,
            )

        if gain_pct < eff_min_gain_pct or (is_decode and gain_us < min_decode_gain_us) or worst_reg_pct > max_regression_pct:
            return TaskOutcome(
                family=w.family, mode=w.gemm_type, shape_key=task.shape_key,
                target_m=task.target_m, m_bucket_val=m_bucket, state="SKIPPED",
                baseline_schedule=base_sched, baseline_ctas=base_ctas, baseline_us=mean_base,
                winner_schedule=win_sched, winner_name=win_name, winner_ctas=win_ctas, winner_us=mean_win,
                gain_pct=gain_pct, gain_us=gain_us, worst_regression_pct=worst_reg_pct,
                reason=f"below ABBA gate (gain={gain_pct:.2f}% / {gain_us:.2f}us, worst_reg={worst_reg_pct:.2f}%)",
                out_dtype=w.out_dtype,
            )

        del fix, ref_out, cand_out
        gc.collect()
        torch.cuda.empty_cache()

        ok, suite_msg = run_hcu_correctness_suite_v1(
            family=w.family, arch=arch, mode=w.gemm_type, experts=w.experts,
            n=w.n, k=w.k, rows=task.target_m, out_dtype=out_dt, a_dtype=w.a_dtype,
            group_size=w.group_size, block_size=w.block_size or 1, top_k=w.top_k,
            valid_shape_m=task.valid_shape_m, counts=primary_counts,
            baseline_schedule=base_sched, baseline_ctas=base_ctas,
            winner_schedule=win_sched, winner_ctas=win_ctas, dev=dev,
        )
        if not ok:
            return TaskOutcome(
                family=w.family, mode=w.gemm_type, shape_key=task.shape_key,
                target_m=task.target_m, m_bucket_val=m_bucket, state="FAILED",
                baseline_schedule=base_sched, baseline_ctas=base_ctas, baseline_us=mean_base,
                winner_schedule=win_sched, winner_name=win_name, winner_ctas=win_ctas, winner_us=mean_win,
                gain_pct=gain_pct, gain_us=gain_us, reason=suite_msg, out_dtype=w.out_dtype,
            )

        return TaskOutcome(
            family=w.family, mode=w.gemm_type, shape_key=task.shape_key,
            target_m=task.target_m, m_bucket_val=m_bucket, state="COMMITTED",
            baseline_schedule=base_sched, baseline_ctas=base_ctas, baseline_us=mean_base,
            winner_schedule=win_sched, winner_name=win_name, winner_ctas=win_ctas, winner_us=mean_win,
            gain_pct=gain_pct, gain_us=gain_us, worst_regression_pct=worst_reg_pct,
            reason=f"ABBA +{gain_pct:.2f}% ({gain_us:.2f}us) & Correctness Suite v1 passed",
            out_dtype=w.out_dtype,
        )
    except Exception as exc:
        return TaskOutcome(
            family=w.family, mode=w.gemm_type, shape_key=task.shape_key,
            target_m=task.target_m, m_bucket_val=m_bucket, state="FAILED",
            reason=f"worker error: {exc}", out_dtype=w.out_dtype,
        )
    finally:
        gc.collect()
        torch.cuda.empty_cache()


def _buckets_to_ranges(entry: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    cur_min = int(entry.get("m_min", 1))
    default_cm = str(entry.get("ctas_mode", "per_cu"))
    for b in entry.get("buckets") or []:
        raw_max, raw_sched, ctas = b[0], b[1], b[2]
        cm = str(b[3]) if len(b) == 4 else default_cm
        r_max = None if (raw_max is None or (isinstance(raw_max, int) and raw_max >= _INF_M)) else int(raw_max)
        out.append({"m_min": cur_min, "m_max": r_max, "schedule": raw_sched, "ctas": int(ctas), "ctas_mode": cm})
        if r_max is None:
            break
        cur_min = r_max + 1
    return out


def _merge_committed_outcome(config: dict[str, Any], outcome: TaskOutcome) -> None:
    """Safely insert an exact-point [m, m] patch isolated by out_dtype without dropping or overlapping."""
    policies = config.setdefault("policies", {})
    fam_map = policies.setdefault(outcome.family, {})
    mode_map = fam_map.setdefault(outcome.mode, {})
    entry = mode_map.get(outcome.shape_key)
    m_pt = int(outcome.m_bucket_val)
    new_range = {
        "m_min": m_pt,
        "m_max": m_pt,
        "schedule": outcome.winner_name,
        "ctas": outcome.winner_ctas,
        "ctas_mode": "abs",
        "out_dtype": outcome.out_dtype,
    }
    if entry is None:
        mode_map[outcome.shape_key] = {
            "ctas_mode": "abs",
            "ranges": [new_range],
        }
        return

    shape_dt = str(entry.get("out_dtype", ""))
    existing_ranges = list(entry["ranges"]) if "ranges" in entry else _buckets_to_ranges(entry)
    entry.pop("buckets", None)
    entry.pop("m_min", None)
    entry.pop("out_dtype", None)
    split_ranges: list[dict[str, Any]] = []
    for r in existing_ranges:
        r_copy = dict(r)
        r_dt = str(r_copy.get("out_dtype", shape_dt))
        if r_dt:
            r_copy["out_dtype"] = r_dt
        if r_dt and outcome.out_dtype and r_dt != outcome.out_dtype:
            split_ranges.append(r_copy)
            continue
        r_min = int(r_copy["m_min"])
        r_max = r_copy.get("m_max")
        r_max_eff = _INF_M if r_max is None else int(r_max)
        if m_pt < r_min or m_pt > r_max_eff:
            split_ranges.append(r_copy)
        else:
            if r_min < m_pt:
                left = dict(r_copy)
                left["m_max"] = m_pt - 1
                split_ranges.append(left)
            if r_max is None or r_max_eff > m_pt:
                right = dict(r_copy)
                right["m_min"] = m_pt + 1
                split_ranges.append(right)
    split_ranges.append(new_range)
    split_ranges.sort(
        key=lambda r: (int(r["m_min"]), _INF_M if r.get("m_max") is None else int(r["m_max"]), str(r.get("out_dtype", "")))
    )
    entry["ranges"] = split_ranges


def _merge_and_validate_config(
    config: dict[str, Any],
    outcome: TaskOutcome,
    *,
    arch: str,
    num_cu: int,
    output_path: Path,
) -> dict[str, Any]:
    candidate = copy.deepcopy(config)
    _merge_committed_outcome(candidate, outcome)
    fps = candidate.setdefault("meta", {}).setdefault("kernel_fingerprint", {})
    if outcome.family not in fps:
        fps[outcome.family] = compute_kernel_fingerprints((outcome.family,))[outcome.family]
    fspec = FAMILY_REGISTRY.get(outcome.family)
    cur_abi = int(fspec.current_abi) if fspec is not None else 1
    fabi = candidate["meta"].setdefault("family_abi", {})
    if outcome.family in fabi and int(fabi[outcome.family]) != cur_abi:
        raise ConfigValidationError(
            f"refusing to overwrite quarantined family_abi[{outcome.family!r}]={fabi[outcome.family]} with {cur_abi}"
        )
    fabi[outcome.family] = cur_abi
    candidate["meta"]["tuning"]["verified_workloads"] = len(_extract_committed_points(candidate))
    candidate["meta"]["tuning"]["status"] = "partial"
    candidate["meta"]["tuning"]["source_sha"] = dict(fps)
    snap, rep = _compile_config_dict(
        candidate, source="external", path=str(output_path), expected_arch=arch, expected_num_cu=num_cu, strict=False,
    )
    if snap is None:
        raise ConfigValidationError(f"pre-commit validation failed for {outcome.shape_key}: {'; '.join(rep.errors)}")
    return candidate


def _extract_committed_points(config: dict[str, Any]) -> set[tuple[str, str, str, int, str]]:
    committed: set[tuple[str, str, str, int, str]] = set()
    for fam, mode_map in (config.get("policies") or {}).items():
        if not isinstance(mode_map, dict):
            continue
        for mode, shape_map in mode_map.items():
            if not isinstance(shape_map, dict):
                continue
            for sk, entry in shape_map.items():
                if not isinstance(entry, dict):
                    continue
                shape_dt = str(entry.get("out_dtype", ""))
                for r in entry.get("ranges") or []:
                    if r.get("m_min") == r.get("m_max") and isinstance(r.get("m_min"), int):
                        r_dt = str(r.get("out_dtype", shape_dt))
                        committed.add((fam, mode, sk, int(r["m_min"]), r_dt))
    return committed


def _dedupe_and_validate_devices(devices: list[int] | None, arch: str, num_cu: int) -> list[int]:
    raw = devices if devices else [0]
    seen: set[int] = set()
    uniq: list[int] = []
    for d in raw:
        if d not in seen:
            seen.add(d)
            uniq.append(int(d))
    if torch.cuda.is_available() and getattr(torch.version, "hip", None) is not None:
        from humming.jit.hip import device_arch, device_cu_count

        total = torch.cuda.device_count()
        for d in uniq:
            if d < 0 or d >= total:
                raise ValueError(f"invalid device index {d} (available: 0..{total - 1})")
            dev = torch.device("cuda", d)
            d_arch = device_arch(dev)
            d_cu = device_cu_count(dev)
            if d_arch != arch or d_cu != num_cu:
                raise ConfigValidationError(
                    f"device {d} ({d_arch}/{d_cu}CU) does not match target ({arch}/{num_cu}CU)"
                )
    return uniq


def _resolve_plan_or_trace_inputs(
    plan_dir: Path | None,
    trace_path: Path | None,
    arch_hint: str | None,
    num_cu_hint: int | None,
    model_hint: str,
) -> tuple[Path, str, int, str, dict[str, Any] | None]:
    plan_data: dict[str, Any] | None = None
    eff_trace: Path | None = trace_path
    eff_arch = arch_hint
    eff_cu = num_cu_hint
    eff_model = model_hint

    if plan_dir is not None:
        p_file = plan_dir / "model_plan.json"
        if p_file.is_file():
            plan_data = load_config_file(p_file)
            if not eff_model:
                eff_model = str(plan_data.get("model") or "")
            ptgt = plan_data.get("target") or {}
            if not eff_arch:
                eff_arch = str(ptgt.get("arch") or "")
            if not eff_cu and ptgt.get("num_cu"):
                eff_cu = int(ptgt["num_cu"])
        if eff_trace is None:
            cand_wl = plan_dir / "workloads.jsonl"
            if not cand_wl.is_file():
                raise ConfigValidationError(f"workloads.jsonl not found in plan directory {plan_dir}")
            eff_trace = cand_wl

    if eff_trace is None:
        raise ConfigValidationError("specify either --plan <run_dir> or --trace <trace_path>")

    workloads = merge_trace_dir(eff_trace)
    if not eff_arch:
        if workloads and workloads[0].arch:
            eff_arch = workloads[0].arch
        elif torch.cuda.is_available() and getattr(torch.version, "hip", None) is not None:
            from humming.jit.hip import device_arch

            eff_arch = device_arch(torch.device("cuda", 0))
        else:
            eff_arch = "gfx938"
    if not eff_cu:
        if workloads and workloads[0].num_cu > 0:
            eff_cu = workloads[0].num_cu
        elif torch.cuda.is_available() and getattr(torch.version, "hip", None) is not None:
            from humming.jit.hip import device_cu_count

            eff_cu = device_cu_count(torch.device("cuda", 0))
        else:
            eff_cu = TARGET_REGISTRY.require(eff_arch).default_num_cu

    return eff_trace, eff_arch, int(eff_cu), eff_model, plan_data


def _sanitize_rocblas_tensile_env() -> None:
    """Clear broken ROCBLAS_TENSILE_LIBPATH entries (e.g. directory TensileLibrary.dat causing Illegal seek)."""
    lib_p = os.environ.get("ROCBLAS_TENSILE_LIBPATH")
    if lib_p:
        dat = Path(lib_p) / "TensileLibrary.dat"
        if not dat.is_file():
            os.environ.pop("ROCBLAS_TENSILE_LIBPATH", None)


def _median(sorted_vals: list[float]) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return float(sorted_vals[mid])
    return 0.5 * (float(sorted_vals[mid - 1]) + float(sorted_vals[mid]))


def _terminate_procs(procs: list[Any], *, wait_s: float = 5.0) -> None:
    """Bounded process cleanup: terminate -> join(wait_s) -> kill -> join(2s)."""
    for p in procs:
        try:
            if p.is_alive():
                p.terminate()
        except Exception:
            pass
    deadline = time.monotonic() + max(0.5, wait_s)
    for p in procs:
        rem = max(0.05, deadline - time.monotonic())
        try:
            if p.is_alive():
                p.join(timeout=rem)
        except Exception:
            pass
    for p in procs:
        try:
            if p.is_alive():
                p.kill()
                p.join(timeout=2.0)
        except Exception:
            pass


def _force_shutdown_executor(ex: ProcessPoolExecutor, *, wait_s: float = 5.0) -> None:
    # Capture worker process handles BEFORE shutdown() because CPython sets ex._processes = None!
    raw_procs = getattr(ex, "_processes", None)
    procs = list(raw_procs.values()) if isinstance(raw_procs, dict) else []
    try:
        ex.shutdown(wait=False, cancel_futures=True)
    except Exception:
        pass
    if procs:
        _terminate_procs(procs, wait_s=wait_s)


def _compute_workloads_digest(workloads: list[TraceWorkload], families: list[str] | None = None) -> str:
    """Stable content digest over workload shapes, dtypes, points, top_k, and MoE routing distributions."""
    import hashlib

    fam_set = set(families) if families else None
    rows: list[Any] = []
    for w in workloads:
        if fam_set is not None and w.family not in fam_set:
            continue
        rows.append([
            w.family, w.gemm_type, int(w.experts), int(w.n), int(w.k),
            int(w.group_size), int(w.block_size), int(w.top_k),
            w.a_dtype, w.b_dtype, w.out_dtype,
            bool(w.graph_captured),
            sorted((str(k), int(v)) for k, v in (w.m_counts or {}).items()),
            sorted((str(k), int(v)) for k, v in (w.point_counts or {}).items()),
            sorted((int(rk), samples) for rk, samples in (w.rank_counts or {}).items()),
            sorted(
                (int(rk), sorted((str(pk), samples) for pk, samples in pk_map.items()))
                for rk, pk_map in (w.rank_point_counts or {}).items()
            ),
        ])
    rows.sort()
    blob = json.dumps(rows, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _resolve_baseline_identity(
    *,
    kind: str,
    model_name: str,
    variant: str,
    arch: str,
    num_cu: int,
) -> tuple[str, str, str, str]:
    """Lock explicit ``(baseline_selector, baseline_digest, canonical_model, canonical_variant)``.

    For ``kind='patch'``, strictly validates official model existence, target arch/CU support,
    requested variant existence, and a non-empty official ``base_policy_digest`` via ``get_model_chain()``.
    """
    tkey = target_key(arch, num_cu)
    manifest: dict[str, Any] = {}
    try:
        manifest = load_manifest()
    except Exception:
        pass
    models_map = manifest.get("models") if isinstance(manifest.get("models"), dict) else {}

    if kind == "patch":
        norm_m = model_name.strip().lower()
        if not norm_m or norm_m in (
            "custom", "default", "none", "auto", "test_model", "external", "default_pool", "base",
        ):
            raise ConfigValidationError(
                f"kind='patch' requires a valid official target --model (got {norm_m!r})"
            )
        from humming.tune.hcu_config import parse_model_selector

        pm, pv = parse_model_selector(norm_m)
        if pv and variant and pv != variant:
            raise ConfigValidationError(
                f"conflicting patch variant: --model={model_name!r} vs --variant={variant!r}"
            )
        eff_var = variant or pv
        sel = f"{pm}@{eff_var}" if eff_var else pm
        mgr = get_config_manager()
        canonical, vid, _, msnap, _ = mgr.get_model_chain(sel, arch, num_cu)
        digest = str(msnap.config_id or "").strip()
        if not digest:
            raise ConfigValidationError(
                f"cannot create patch for {sel!r} on {tkey}: official base_policy_digest is empty"
            )
        eff_sel = f"{canonical}@{vid}" if vid else canonical
        return eff_sel, digest, canonical, vid

    # kind == "model": lock explicit ambient HUMMING_TUNE_MODEL if set, otherwise Default Pool baseline
    ambient_model = os.environ.get("HUMMING_TUNE_MODEL", "").strip()
    if ambient_model:
        try:
            canon, var_s, _ = resolve_model_selector(ambient_model)
            t_info = (((models_map.get(canon) or {}).get("targets") or {}).get(tkey)) if isinstance(models_map, dict) else None
            digest = str(t_info.get("config_id") or "") if isinstance(t_info, dict) else ""
            sel = f"{canon}@{var_s}" if var_s else canon
            return sel, digest, (model_name.strip().lower() or "custom"), variant
        except Exception:
            return ambient_model, "", (model_name.strip().lower() or "custom"), variant

    def_info = ((manifest.get("defaults") or {}).get(tkey)) if isinstance(manifest.get("defaults"), dict) else None
    def_digest = str(def_info.get("config_id") or "") if isinstance(def_info, dict) else ""
    return "", def_digest, (model_name.strip().lower() or "custom"), variant


def _serialize_point_set(pts: set[tuple[str, str, str, int, str]]) -> list[list[Any]]:
    return [[f, m, sk, int(mb), dt] for f, m, sk, mb, dt in sorted(pts)]


def _deserialize_point_set(raw: Any) -> set[tuple[str, str, str, int, str]]:
    out: set[tuple[str, str, str, int, str]] = set()
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, (list, tuple)) and len(item) >= 4:
                dt = str(item[4]) if len(item) >= 5 else ""
                out.add((str(item[0]), str(item[1]), str(item[2]), int(item[3]), dt))
    return out


def _serialize_rejected_map(rej: dict[tuple[str, str, str, str], set[int]]) -> list[list[Any]]:
    return [[f, m, sk, dt, sorted(ms)] for (f, m, sk, dt), ms in sorted(rej.items()) if ms]


def _deserialize_rejected_map(raw: Any) -> dict[tuple[str, str, str, str], set[int]]:
    out: dict[tuple[str, str, str, str], set[int]] = {}
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, (list, tuple)) and len(item) >= 5 and isinstance(item[4], list):
                k = (str(item[0]), str(item[1]), str(item[2]), str(item[3]))
                out[k] = {int(x) for x in item[4]}
    return out


def run_autotune(options: AutoTuneOptions) -> dict[str, Any]:
    """Run Anytime HCU auto-tuning with pre-commit validation, identity-verified resume, and safe consolidation."""
    t_start = time.monotonic()
    budget = options.budget_seconds if options.budget_seconds is not None else _PRESET_BUDGETS.get(options.preset, 300)

    eff_trace, arch, num_cu, eff_model, plan_data = _resolve_plan_or_trace_inputs(
        options.plan_dir, options.trace_path, options.arch, options.num_cu, options.model_name,
    )
    tkey = target_key(arch, num_cu)
    out_path = options.output_path
    if out_path is None:
        base_out_dir = options.plan_dir if options.plan_dir is not None else Path.cwd()
        out_path = base_out_dir / f"{tkey}.json"

    norm_variant = (options.variant or "").strip().lower()
    baseline_model, baseline_digest, norm_model, norm_variant = _resolve_baseline_identity(
        kind=options.kind,
        model_name=eff_model or "",
        variant=norm_variant,
        arch=arch,
        num_cu=num_cu,
    )
    workloads = merge_trace_dir(eff_trace)
    workloads_digest = _compute_workloads_digest(workloads, options.families)
    job_identity = {
        "model": norm_model,
        "kind": options.kind,
        "variant": norm_variant,
        "arch": arch,
        "num_cu": num_cu,
        "baseline_model": baseline_model,
        "baseline_digest": baseline_digest,
        "workloads_digest": workloads_digest,
    }
    state_path = (
        (options.plan_dir / "run_manifest.json")
        if options.plan_dir is not None
        else out_path.with_name(f".{out_path.stem}.manifest.json")
    )
    prev_manifest: dict[str, Any] = {}
    if state_path.is_file():
        try:
            prev_manifest = load_config_file(state_path)
        except Exception:
            prev_manifest = {}

    do_resume = bool(options.resume and not options.force)

    already_committed: set[tuple[str, str, str, int, str]] = set()
    rejected_points: dict[tuple[str, str, str, str], set[int]] = {}
    if do_resume and out_path.is_file():
        rep_old = validate_config(out_path, arch=arch, num_cu=num_cu, strict=False)
        if not rep_old.ok:
            raise ConfigValidationError(f"cannot resume from invalid config {out_path}: {'; '.join(rep_old.errors)}")
        config = load_config_file(out_path)
        old_meta = config.get("meta") if isinstance(config.get("meta"), dict) else {}
        old_kind = str(old_meta.get("kind") or "model").strip().lower()
        old_model = str(old_meta.get("model") or "custom").strip().lower()
        old_variant = str(old_meta.get("variant") or "").strip().lower()
        if old_kind != options.kind:
            raise ConfigValidationError(
                f"resume mismatch on {out_path}: existing kind={old_kind!r} != requested kind={options.kind!r}; pass --force to restart"
            )
        if old_model != norm_model:
            raise ConfigValidationError(
                f"resume mismatch on {out_path}: existing model={old_model!r} != requested model={norm_model!r}; pass --force to restart"
            )
        if old_variant != norm_variant:
            raise ConfigValidationError(
                f"resume mismatch on {out_path}: existing variant={old_variant!r} != requested variant={norm_variant!r}; pass --force to restart"
            )
        if options.kind == "patch":
            old_bpd = str(old_meta.get("base_policy_digest") or "").strip()
            if old_bpd != baseline_digest:
                raise ConfigValidationError(
                    f"resume mismatch on {out_path}: existing base_policy_digest={old_bpd!r} != current official digest={baseline_digest!r}; pass --force to restart"
                )
        # Guard quarantined family ABI versions: NEVER silently resume or reactivate ABI-mismatched families!
        old_abi = old_meta.get("family_abi") if isinstance(old_meta.get("family_abi"), dict) else {}
        for fam_k, abi_v in old_abi.items():
            fspec = FAMILY_REGISTRY.get(str(fam_k))
            if fspec is not None and int(abi_v) != int(fspec.current_abi):
                raise ConfigValidationError(
                    f"cannot resume {out_path}: family {fam_k!r} has quarantined family_abi={abi_v} "
                    f"(runtime ABI={fspec.current_abi}); migrate or pass --force to restart"
                )
        _req_id_keys = (
            "model", "kind", "variant", "arch", "num_cu",
            "baseline_model", "baseline_digest", "workloads_digest",
        )
        prev_id = prev_manifest.get("job_identity") if isinstance(prev_manifest.get("job_identity"), dict) else None
        if prev_id is None:
            raise ConfigValidationError(
                f"cannot resume {out_path}: missing run_manifest job_identity credentials in {state_path}; pass --force to restart"
            )
        for k_id in _req_id_keys:
            if k_id not in prev_id:
                raise ConfigValidationError(
                    f"cannot resume {out_path}: run_manifest missing required identity field {k_id!r}; pass --force to restart"
                )
            if prev_id[k_id] != job_identity[k_id]:
                raise ConfigValidationError(
                    f"resume job_identity mismatch on {k_id}: existing={prev_id[k_id]!r} != requested={job_identity[k_id]!r}; pass --force to restart"
                )
        actual_cfg_id = compute_config_id(config)
        prev_cfg_id = str(prev_manifest.get("config_id") or "").strip()
        if not prev_cfg_id or prev_cfg_id != actual_cfg_id:
            raise ConfigValidationError(
                f"resume config_id mismatch on {out_path}: manifest={prev_cfg_id[:12] if prev_cfg_id else 'missing'} != on-disk={actual_cfg_id[:12]}; pass --force to restart"
            )
        if rep_old.fingerprint_mismatches:
            logger.info(
                "[humming-tune] Resume noticed L3 source_sha drift for %s; preserving L1-valid committed entries.",
                rep_old.fingerprint_mismatches,
            )
        already_committed = _extract_committed_points(config) | _deserialize_point_set(
            prev_manifest.get("verified_points")
        )
        rejected_points = _deserialize_rejected_map(prev_manifest.get("rejected_points"))
    else:
        fams_present = sorted({w.family for w in workloads if not options.families or w.family in options.families})
        active_fams = tuple(fams_present) if fams_present else FAMILIES
        fps = compute_kernel_fingerprints(active_fams)
        config = {
            "schema_version": SCHEMA_VERSION,
            "schedule_version": SCHEDULE_VERSION,
            "name": out_path.stem,
            "target": {"arch": arch, "num_cu": num_cu},
            "meta": {
                "kind": options.kind,
                "model": norm_model,
                "tp": options.tp,
                "ep": options.ep,
                "execution_profile": f"autotune_{options.preset}",
                "precisions": list(active_fams),
                "family_abi": {f: 1 for f in active_fams},
                "humming_commit": _git_short_commit(),
                "kernel_fingerprint": fps,
                "tuning": {
                    "status": "in_progress",
                    "preset": options.preset,
                    "verified_workloads": 0,
                    "min_gain_pct": options.min_gain_pct,
                    "min_decode_gain_us": options.min_decode_gain_us,
                    "max_regression_pct": options.max_regression_pct,
                    "source_sha": fps,
                },
            },
            "policies": {},
        }
        if options.kind == "patch":
            if norm_variant:
                config["meta"]["variant"] = norm_variant
            if baseline_digest:
                config["meta"]["base_policy_digest"] = baseline_digest

    queue = build_priority_queue(
        workloads, families=options.families, arch=arch, already_committed=already_committed, preset=options.preset,
    )
    src_flag = f"--plan {options.plan_dir}" if options.plan_dir is not None else f"--trace {eff_trace} -o {out_path}"
    resume_cmd = f"humming-tune run {src_flag} --preset {options.preset}"
    if options.devices:
        resume_cmd += f" --devices {','.join(map(str, options.devices))}"
    if options.families:
        resume_cmd += f" --families {','.join(options.families)}"
    if options.arch:
        resume_cmd += f" --arch {options.arch}"
    if options.num_cu:
        resume_cmd += f" --num-cu {options.num_cu}"

    if options.dry_run:
        return {
            "status": "dry_run",
            "output_path": str(out_path),
            "arch": arch,
            "num_cu": num_cu,
            "model": norm_model,
            "baseline_model": baseline_model,
            "planned_tasks": len(queue),
            "already_committed": len(already_committed),
            "committed": 0,
            "skipped": 0,
            "failed": 0,
            "elapsed_s": round(time.monotonic() - t_start, 3),
            "tasks": [
                {
                    "family": t.workload.family,
                    "mode": t.workload.gemm_type,
                    "shape_key": t.shape_key,
                    "target_m": t.target_m,
                    "m_bucket": t.m_bucket,
                    "priority": round(t.priority, 2),
                }
                for t in queue[:20]
            ],
            "resume_cmd": resume_cmd,
        }

    _sanitize_rocblas_tensile_env()
    devices = _dedupe_and_validate_devices(options.devices, arch, num_cu)
    interrupted = False
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_signal(signum, frame):  # noqa: ANN001
        nonlocal interrupted
        interrupted = True
        logger.warning("[humming-tune] Signal %s received; halting dispatch and keeping all COMMITTED results.", signum)

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    committed = 0
    skipped = 0
    unverified_skipped = 0
    unstable_skipped = 0
    failed = 0
    outcomes: list[dict[str, Any]] = []
    budget_exhausted = False
    verified_points = set(already_committed)

    def _checkpoint_manifest(cur_status: str) -> None:
        ck: dict[str, Any] = {
            "created_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "humming_commit": _git_short_commit(),
            "job_identity": job_identity,
            "model": norm_model,
            "target": tkey,
            "devices": devices,
            "status": cur_status,
            "output_path": str(out_path) if out_path.is_file() else "",
            "config_id": compute_config_id(config) if out_path.is_file() else "",
            "committed": committed,
            "skipped": skipped,
            "failed": failed,
            "verified_points": _serialize_point_set(verified_points),
            "rejected_points": _serialize_rejected_map(rejected_points),
        }
        if isinstance(prev_manifest.get("benchmarks"), dict) and not options.force:
            ck["benchmarks"] = prev_manifest["benchmarks"]
        _atomic_write_json(state_path, ck)

    def _record_outcome(out: TaskOutcome) -> None:
        nonlocal config, committed, skipped, unverified_skipped, unstable_skipped, failed
        outcomes.append({
            "family": out.family, "mode": out.mode, "shape_key": out.shape_key,
            "target_m": out.target_m, "m_bucket": out.m_bucket_val, "state": out.state,
            "baseline_us": round(out.baseline_us, 2), "winner_us": round(out.winner_us, 2),
            "winner": out.winner_name, "gain_pct": round(out.gain_pct, 2), "reason": out.reason,
        })
        pt_tuple = (out.family, out.mode, out.shape_key, int(out.m_bucket_val), out.out_dtype)
        rej_key = (out.family, out.mode, out.shape_key, out.out_dtype)
        if out.state == "COMMITTED":
            try:
                validated_cfg = _merge_and_validate_config(
                    config, out, arch=arch, num_cu=num_cu, output_path=out_path,
                )
            except ConfigValidationError as exc:
                failed += 1
                outcomes[-1]["state"] = "FAILED"
                outcomes[-1]["reason"] = str(exc)
                rejected_points.setdefault(rej_key, set()).add(int(out.m_bucket_val))
                return
            config = validated_cfg
            committed += 1
            verified_points.add(pt_tuple)
            if rej_key in rejected_points:
                rejected_points[rej_key].discard(int(out.m_bucket_val))
            _atomic_write_json(out_path, config)
            _checkpoint_manifest("partial")
        elif out.state == "SKIPPED":
            skipped += 1
            if out.verified:
                verified_points.add(pt_tuple)
            elif out.retryable:
                unstable_skipped += 1
            else:
                unverified_skipped += 1
            rejected_points.setdefault(rej_key, set()).add(int(out.m_bucket_val))
        else:
            failed += 1
            rejected_points.setdefault(rej_key, set()).add(int(out.m_bucket_val))

    task_timeout_s = max(300.0, float(budget) if budget > 0 else 600.0)
    try:
        if len(devices) == 1:
            dev_id = devices[0]
            for task in queue:
                if interrupted:
                    break
                if budget > 0 and (time.monotonic() - t_start) >= budget:
                    budget_exhausted = True
                    break
                out = _evaluate_task_on_device(
                    task,
                    device_id=dev_id,
                    arch=arch,
                    num_cu=num_cu,
                    preset=options.preset,
                    min_gain_pct=options.min_gain_pct,
                    min_decode_gain_us=options.min_decode_gain_us,
                    max_regression_pct=options.max_regression_pct,
                    baseline_model=baseline_model,
                )
                _record_outcome(out)
        else:
            ctx = multiprocessing.get_context("spawn")
            executors: dict[int, ProcessPoolExecutor] = {
                d: ProcessPoolExecutor(max_workers=1, mp_context=ctx) for d in devices
            }
            try:
                pending: dict[Future[TaskOutcome], tuple[int, TuneTask, float]] = {}
                next_idx = 0
                for d in devices:
                    if next_idx >= len(queue):
                        break
                    t = queue[next_idx]
                    fut = executors[d].submit(
                        _evaluate_task_on_device,
                        t,
                        device_id=d,
                        arch=arch,
                        num_cu=num_cu,
                        preset=options.preset,
                        min_gain_pct=options.min_gain_pct,
                        min_decode_gain_us=options.min_decode_gain_us,
                        max_regression_pct=options.max_regression_pct,
                        baseline_model=baseline_model,
                    )
                    pending[fut] = (d, t, time.monotonic())
                    next_idx += 1

                while pending:
                    if interrupted:
                        break
                    done_futs, _ = wait(list(pending.keys()), timeout=1.0, return_when=FIRST_COMPLETED)
                    now_ts = time.monotonic()
                    if not done_futs:
                        # Check for hung worker tasks exceeding bounded timeout
                        timed_out = [
                            (f, info) for f, info in list(pending.items()) if (now_ts - info[2]) >= task_timeout_s
                        ]
                        for f_to, (d_to, t_to, _) in timed_out:
                            pending.pop(f_to, None)
                            f_to.cancel()
                            _force_shutdown_executor(executors[d_to], wait_s=3.0)
                            executors[d_to] = ProcessPoolExecutor(max_workers=1, mp_context=ctx)
                            _record_outcome(
                                TaskOutcome(
                                    family=t_to.workload.family, mode=t_to.workload.gemm_type,
                                    shape_key=t_to.shape_key, target_m=t_to.target_m,
                                    m_bucket_val=t_to.m_bucket, state="FAILED",
                                    reason=f"worker task timed out after {task_timeout_s:.0f}s",
                                    out_dtype=t_to.workload.out_dtype,
                                )
                            )
                        continue
                    for fut in done_futs:
                        dev_id, task, _ = pending.pop(fut)
                        try:
                            out = fut.result()
                        except Exception as exc:
                            out = TaskOutcome(
                                family=task.workload.family, mode=task.workload.gemm_type,
                                shape_key=task.shape_key, target_m=task.target_m,
                                m_bucket_val=task.m_bucket, state="FAILED",
                                reason=f"worker process exception: {exc}", out_dtype=task.workload.out_dtype,
                            )
                        _record_outcome(out)
                        if not interrupted and (budget <= 0 or (time.monotonic() - t_start) < budget) and next_idx < len(queue):
                            nt = queue[next_idx]
                            next_idx += 1
                            try:
                                nfut = executors[dev_id].submit(
                                    _evaluate_task_on_device,
                                    nt,
                                    device_id=dev_id,
                                    arch=arch,
                                    num_cu=num_cu,
                                    preset=options.preset,
                                    min_gain_pct=options.min_gain_pct,
                                    min_decode_gain_us=options.min_decode_gain_us,
                                    max_regression_pct=options.max_regression_pct,
                                    baseline_model=baseline_model,
                                )
                                pending[nfut] = (dev_id, nt, time.monotonic())
                            except Exception:
                                _force_shutdown_executor(executors[dev_id], wait_s=3.0)
                                executors[dev_id] = ProcessPoolExecutor(max_workers=1, mp_context=ctx)
                                nfut = executors[dev_id].submit(
                                    _evaluate_task_on_device,
                                    nt,
                                    device_id=dev_id,
                                    arch=arch,
                                    num_cu=num_cu,
                                    preset=options.preset,
                                    min_gain_pct=options.min_gain_pct,
                                    min_decode_gain_us=options.min_decode_gain_us,
                                    max_regression_pct=options.max_regression_pct,
                                    baseline_model=baseline_model,
                                )
                                pending[nfut] = (dev_id, nt, time.monotonic())
                        elif budget > 0 and (time.monotonic() - t_start) >= budget:
                            budget_exhausted = True
            finally:
                for ex in executors.values():
                    if interrupted or pending:
                        _force_shutdown_executor(ex, wait_s=5.0)
                    else:
                        try:
                            ex.shutdown(wait=True, cancel_futures=False)
                        except Exception:
                            _force_shutdown_executor(ex, wait_s=3.0)
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)

    # Honest final status state machine: ANY hard failure, unstable ABBA, or unverified-only run MUST NOT report VERIFIED!
    if failed > 0:
        final_status = "failed" if committed == 0 else "partial_with_errors"
    elif interrupted:
        final_status = "interrupted"
    elif budget_exhausted or unstable_skipped > 0:
        final_status = "partial"
    elif len(queue) == 0:
        final_status = "already_verified" if len(already_committed) > 0 else "no_matching_workloads"
    elif len(verified_points) == 0 and unverified_skipped > 0:
        final_status = "unverified"
    else:
        final_status = "complete"

    final_candidate = copy.deepcopy(config)
    final_candidate["meta"]["tuning"]["status"] = final_status
    final_candidate["meta"]["tuning"]["verified_workloads"] = len(verified_points)
    snap_final, rep_final = _compile_config_dict(
        final_candidate, source="external", path=str(out_path),
        expected_arch=arch, expected_num_cu=num_cu, strict=False,
    )
    if snap_final is None:
        raise ConfigValidationError(f"internal error: produced invalid final config: {'; '.join(rep_final.errors)}")

    old_disk_status = str(((config.get("meta") or {}).get("tuning") or {}).get("status") or "").strip().lower()
    old_disk_verified = int(((config.get("meta") or {}).get("tuning") or {}).get("verified_workloads") or 0)
    status_upgraded = (
        out_path.is_file()
        and final_status in ("complete", "partial", "interrupted", "partial_with_errors")
        and (old_disk_status != final_status or old_disk_verified != len(verified_points))
    )
    wrote_file = False
    if (
        committed > 0
        or status_upgraded
        or (options.force and final_status not in ("failed",))
        or (final_status not in ("failed", "no_matching_workloads") and not out_path.is_file())
    ):
        _atomic_write_json(out_path, final_candidate)
        wrote_file = True
    elif options.force and final_status == "failed" and out_path.is_file():
        # --force failed cleanly with 0 commits: do NOT retain stale previous-run output!
        try:
            out_path.unlink()
        except OSError:
            pass

    # Optional skew variant pass + failure propagation
    skew_out: Path | None = None
    skew_status: str | None = None
    if (
        options.tune_skew
        and options.plan_dir is not None
        and (options.plan_dir / "workloads_skew.jsonl").is_file()
        and final_status in ("complete", "already_verified")
        and options.kind == "model"
    ):
        skew_tmp = options.plan_dir / f".skew_{tkey}.json"
        sk_res = run_autotune(
            AutoTuneOptions(
                trace_path=options.plan_dir / "workloads_skew.jsonl",
                output_path=skew_tmp,
                preset=options.preset,
                budget_seconds=max(60, budget // 2) if budget > 0 else 0,
                devices=devices,
                resume=do_resume,
                force=options.force,
                families=options.families,
                arch=arch,
                num_cu=num_cu,
                model_name=eff_model,
                consolidate=False,
                min_gain_pct=options.min_gain_pct,
                min_decode_gain_us=options.min_decode_gain_us,
                max_regression_pct=options.max_regression_pct,
            )
        )
        skew_status = str(sk_res.get("status") or "")
        if skew_status in ("failed", "partial_with_errors") or int(sk_res.get("failed", 0) or 0) > 0:
            failed += max(1, int(sk_res.get("failed", 0) or 0))
            final_status = "failed" if committed == 0 else "partial_with_errors"
        elif skew_status == "interrupted":
            final_status = "interrupted"
        elif skew_status in ("partial", "budget_reached", "unverified"):
            final_status = "partial"
        elif skew_tmp.is_file() and sk_res.get("total_verified", 0) > 0:
            skew_out = skew_tmp
        if final_status not in ("complete", "already_verified"):
            final_candidate["meta"]["tuning"]["status"] = final_status
            if out_path.is_file():
                _atomic_write_json(out_path, final_candidate)

    if (
        options.consolidate
        and options.plan_dir is not None
        and out_path.is_file()
        and final_status in ("complete", "already_verified")
        and (not options.force or wrote_file)
    ):
        from humming.tune.onboarding import consolidate_config

        consolidate_config(
            out_path,
            output_path=out_path,
            model=norm_model,
            kind=options.kind,
            variant=norm_variant,
            skew_config_path=skew_out,
            rejected_points=rejected_points,
        )
        final_candidate = load_config_file(out_path)

    on_disk_cfg = load_config_file(out_path) if out_path.is_file() else None
    stats_cfg = on_disk_cfg if on_disk_cfg is not None else final_candidate
    shape_cnt = sum(
        len(sm)
        for fm in (stats_cfg.get("policies") or {}).values() if isinstance(fm, dict)
        for sm in fm.values() if isinstance(sm, dict)
    )
    bucket_cnt = sum(
        len(ent.get("ranges") or ent.get("buckets") or [])
        for fm in (stats_cfg.get("policies") or {}).values() if isinstance(fm, dict)
        for sm in fm.values() if isinstance(sm, dict)
        for ent in sm.values() if isinstance(ent, dict)
    )
    avail_vars = sorted((stats_cfg.get("variants") or {}).keys())

    is_official = False
    try:
        is_official = norm_model in (load_manifest().get("models") or {})
    except Exception:
        pass

    if final_status == "failed":
        card_status = "FAILED"
    elif final_status == "partial_with_errors":
        card_status = "PARTIAL_WITH_ERRORS"
    elif final_status in ("no_matching_workloads", "unverified"):
        card_status = "UNVERIFIED"
    elif final_status in ("complete", "already_verified") and len(verified_points) > 0:
        card_status = "VERIFIED"
    else:
        card_status = "PARTIAL"

    card = format_env_instructions(
        output_path=out_path if (out_path.is_file() or wrote_file) else None,
        model=norm_model,
        variant=norm_variant,
        kind=options.kind,
        available_variants=avail_vars,
        is_official_model=is_official,
        status=card_status,
        arch=arch,
        num_cu=num_cu,
        shape_count=shape_cnt,
        bucket_count=bucket_cnt,
    )

    manifest_out: dict[str, Any] = {
        "created_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "humming_commit": _git_short_commit(),
        "job_identity": job_identity,
        "model": norm_model,
        "target": tkey,
        "devices": devices,
        "status": final_status,
        "skew_status": skew_status,
        "output_path": str(out_path) if out_path.is_file() else "",
        "config_id": compute_config_id(on_disk_cfg) if on_disk_cfg is not None else "",
        "shape_count": shape_cnt,
        "bucket_count": bucket_cnt,
        "committed": committed,
        "skipped": skipped,
        "failed": failed,
        "verified_points": _serialize_point_set(verified_points),
        "rejected_points": _serialize_rejected_map(rejected_points),
        "elapsed_s": round(time.monotonic() - t_start, 2),
    }
    if isinstance(prev_manifest.get("benchmarks"), dict) and not options.force:
        manifest_out["benchmarks"] = prev_manifest["benchmarks"]
    _atomic_write_json(state_path, manifest_out)

    report_status = "skipped"
    if options.plan_dir is not None and plan_data is not None:
        from humming.tune.onboarding import render_integration_report

        try:
            render_integration_report(options.plan_dir, config_path=out_path if out_path.is_file() else None)
            report_status = "ok"
        except Exception as rep_exc:
            report_status = f"error: {rep_exc}"
            logger.warning("[humming-tune run] Failed to render integration report: %s", rep_exc)

    return {
        "status": final_status,
        "output_path": str(out_path),
        "arch": arch,
        "num_cu": num_cu,
        "model": norm_model,
        "baseline_model": baseline_model,
        "committed": committed,
        "skipped": skipped,
        "failed": failed,
        "total_verified": shape_cnt if options.plan_dir is not None else len(verified_points),
        "shape_count": shape_cnt,
        "bucket_count": bucket_cnt,
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "outcomes": outcomes,
        "report_status": report_status,
        "resume_cmd": resume_cmd if final_status in ("interrupted", "partial", "partial_with_errors") else "",
        "deployment_card": card,
    }


def revalidate_performance(
    config_path: Path,
    trace_workloads: list[TraceWorkload],
    *,
    devices: list[int] | None = None,
    max_regression_pct: float = 2.0,
) -> dict[str, Any]:
    """Re-verify covered entries in ``config_path`` on real HCU hardware against current baseline."""
    data = load_config_file(config_path)
    arch = str(data["target"]["arch"])
    num_cu = int(data["target"]["num_cu"])
    dev_id = _dedupe_and_validate_devices(devices, arch, num_cu)[0]
    torch.cuda.set_device(dev_id)
    dev = torch.device("cuda", dev_id)

    mgr = HcuConfigManager()
    checked = 0
    errors: list[str] = []
    details: list[dict[str, Any]] = []

    for w in trace_workloads:
        if w.arch and w.arch != arch:
            continue
        if _is_compact_fp8_workload(w):
            continue
        if w.point_counts:
            pts = sorted(
                [(parse_point_key(pk)[0], parse_point_key(pk)[1], pk, int(f)) for pk, f in w.point_counts.items()],
                key=lambda item: (-item[3], item[0], item[1]),
            )[:4]
        else:
            pts = [(w.rows, w.valid_shape_m, make_point_key(w.rows, w.valid_shape_m), max(1, w.count))]
        for m_val, vm_val, pk, _ in pts:
            m_bucket = effective_m_for_policy(w.gemm_type, w.experts, m_val, vm_val)
            res = mgr.lookup(
                family=w.family, arch=arch, num_cu=num_cu, mode=w.gemm_type,
                experts=w.experts, n=w.n, k=w.k, m=m_bucket,
                group_size=w.group_size, block_size=w.block_size,
                out_dtype=w.out_dtype,
                config_path=config_path, strict=False, record_observation=False,
                include_builtin_layers=False,
            )
            if res is None:
                continue
            checked += 1
            out_dt = _out_torch_dtype(w.out_dtype)
            base_sched, base_ctas = _resolve_baseline(w, m_val, vm_val, arch, num_cu)
            cfg_ctas = resolve_ctas_for_lookup(
                family=w.family, res=res, cu_count=num_cu, mode=w.gemm_type,
                experts=w.experts, n=w.n, m_per_expert=m_bucket, arch=arch,
            )
            sample_counts: list[int] | None = None
            if w.gemm_type in ("grouped_masked", "grouped_contiguous") and not w.graph_captured:
                for _, pk_map in sorted(w.rank_point_counts.items()):
                    ex = pk_map.get(pk) or []
                    if ex and len(ex[0]) == w.experts and (w.gemm_type != "grouped_contiguous" or sum(ex[0]) <= m_val):
                        sample_counts = ex[0]
                        break
            fix = _make_family_fixture(
                family=w.family, mode=w.gemm_type, experts=w.experts, n=w.n, k=w.k, rows=m_val,
                out_dtype=out_dt, a_dtype=w.a_dtype, group_size=w.group_size,
                block_size=w.block_size or 1, top_k=w.top_k, dev=dev, seed=99, counts=sample_counts,
            )
            out_base = torch.zeros(fix["out_shape"], dtype=out_dt, device=dev)
            out_cfg = torch.zeros(fix["out_shape"], dtype=out_dt, device=dev)
            _launch_candidate(
                family=w.family, mode=w.gemm_type, fix=fix, outputs=out_base, n=w.n, out_dtype=out_dt,
                group_size=w.group_size, block_size=w.block_size or 1,
                schedule_id=base_sched, persistent_ctas=base_ctas, valid_shape_m=vm_val,
            )
            _launch_candidate(
                family=w.family, mode=w.gemm_type, fix=fix, outputs=out_cfg, n=w.n, out_dtype=out_dt,
                group_size=w.group_size, block_size=w.block_size or 1,
                schedule_id=res.schedule_id, persistent_ctas=cfg_ctas, valid_shape_m=vm_val,
            )
            torch.cuda.synchronize()
            if not _outputs_close_for_mode(
                out_cfg, out_base, mode=w.gemm_type, counts=fix["counts"], family=w.family, out_dtype=out_dt, k=w.k,
            ):
                errors.append(f"{w.family}/{w.gemm_type}/{res.shape_key} M={m_val}: correctness mismatch")
                continue
            b_us, c_us, drift_pct = _abba_measure(
                lambda: _launch_candidate(
                    family=w.family, mode=w.gemm_type, fix=fix, outputs=out_base, n=w.n, out_dtype=out_dt,
                    group_size=w.group_size, block_size=w.block_size or 1,
                    schedule_id=base_sched, persistent_ctas=base_ctas, valid_shape_m=vm_val,
                ),
                lambda: _launch_candidate(
                    family=w.family, mode=w.gemm_type, fix=fix, outputs=out_cfg, n=w.n, out_dtype=out_dt,
                    group_size=w.group_size, block_size=w.block_size or 1,
                    schedule_id=res.schedule_id, persistent_ctas=cfg_ctas, valid_shape_m=vm_val,
                ),
                reps=8, iters=5,
            )
            reg_pct = ((c_us - b_us) / max(1e-6, b_us)) * 100.0
            details.append({
                "family": w.family, "mode": w.gemm_type, "shape_key": res.shape_key, "m": m_val,
                "baseline_us": round(b_us, 2), "config_us": round(c_us, 2),
                "regression_pct": round(reg_pct, 2), "drift_pct": round(drift_pct, 2),
            })
            if drift_pct > _MAX_ABBA_DRIFT_PCT:
                errors.append(
                    f"{w.family}/{w.gemm_type}/{res.shape_key} M={m_val}: unstable ABBA drift {drift_pct:.1f}%"
                )
            elif reg_pct > max_regression_pct:
                errors.append(
                    f"{w.family}/{w.gemm_type}/{res.shape_key} M={m_val}: "
                    f"regressed {reg_pct:.2f}% ({c_us:.1f}us vs {b_us:.1f}us)"
                )
            del fix, out_base, out_cfg
            gc.collect()
            torch.cuda.empty_cache()

    if checked == 0:
        errors.append("0 config entries matched trace workloads for performance revalidation")

    return {"ok": len(errors) == 0, "checked": checked, "errors": errors, "details": details}


# ---------------------------------------------------------------------------
# 1-GPU & 8-GPU Benchmark Engine (concurrent barrier-synced & sharded sweep)
# ---------------------------------------------------------------------------


def _make_torch_gpu_ref_fn(fix: dict[str, Any], mode: str, experts: int, out_dt: torch.dtype, dev: torch.device):
    """Build a workload-equivalent GPU-resident PyTorch BF16/FP16 reference callable."""
    x_bf = fix["x"].to(out_dt)
    w_bf = fix["w_deq"].to(out_dt)
    if mode == "dense":
        wt = w_bf.t().contiguous()
        out_r = torch.empty(fix["out_shape"], dtype=out_dt, device=dev)
        return lambda: torch.matmul(x_bf, wt, out=out_r)
    if mode == "batched":
        wt3 = w_bf.transpose(1, 2).contiguous()
        out_r = torch.empty(fix["out_shape"], dtype=out_dt, device=dev)
        return lambda: torch.bmm(x_bf, wt3, out=out_r)
    if mode == "grouped_masked":
        # Slice strictly the active counts[e] rows per expert so reference FLOPs match valid tokens
        counts = fix["counts"] or [0] * experts
        wt_list = [w_bf[e].t().contiguous() for e in range(experts)]
        out_r = torch.empty(fix["out_shape"], dtype=out_dt, device=dev)
        active = [(e, int(lv)) for e, lv in enumerate(counts) if int(lv) > 0]

        def _run_masked_ref():
            for e, lv in active:
                torch.matmul(x_bf[e, :lv], wt_list[e], out=out_r[e, :lv])
            return out_r

        return _run_masked_ref
    if mode == "grouped_strided":
        return lambda: torch.einsum("mgk,gnk->mgn", x_bf, w_bf)

    if mode == "indexed":
        # Replay real sorted_ids / expert_ids / top_k routing per expert
        wt_list = [w_bf[e].t().contiguous() for e in range(experts)]
        out_r = torch.empty(fix["out_shape"], dtype=out_dt, device=dev)
        sorted_ids = fix.get("sorted_ids")
        expert_ids = fix.get("expert_ids")
        num_padded = fix.get("num_padded")
        top_k = max(1, int(fix.get("top_k", 1)))
        total_slots = x_bf.size(0) * top_k
        e_routes: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        if sorted_ids is not None and expert_ids is not None and num_padded is not None:
            s_cpu = sorted_ids.cpu().tolist()
            e_cpu = expert_ids.cpu().tolist()
            n_pad = min(int(num_padded.item()), len(s_cpu))
            bs = max(1, len(s_cpu) // max(1, len(e_cpu)))
            per_e_dst: dict[int, list[int]] = {}
            for blk, eid in enumerate(e_cpu):
                if eid < 0 or eid >= experts:
                    continue
                start = blk * bs
                if start >= n_pad:
                    break
                for pos in range(start, min(n_pad, start + bs)):
                    dst = s_cpu[pos]
                    if 0 <= dst < total_slots:
                        per_e_dst.setdefault(eid, []).append(dst)
            for eid, dst_list in sorted(per_e_dst.items()):
                dst_t = torch.tensor(dst_list, dtype=torch.long, device=dev)
                src_t = dst_t // top_k
                e_routes.append((eid, src_t, dst_t))

        def _run_indexed_ref():
            for eid, src_t, dst_t in e_routes:
                out_r.index_copy_(0, dst_t, torch.matmul(x_bf.index_select(0, src_t), wt_list[eid]))
            return out_r

        return _run_indexed_ref

    # grouped_contiguous: active expert BF16 GEMM loop over contiguous offset slices
    counts = fix["counts"] or [max(1, x_bf.size(0) // max(1, experts))] * experts
    wt_list = [w_bf[e].t().contiguous() for e in range(experts)]
    out_r = torch.empty((x_bf.size(0), w_bf.size(-2)), dtype=out_dt, device=dev)
    slices: list[tuple[int, int, int]] = []
    off = 0
    for e, lv in enumerate(counts):
        if lv > 0 and off + lv <= x_bf.size(0):
            slices.append((e, off, off + lv))
            off += lv

    def _run_grouped_ref():
        for e, s, ed in slices:
            torch.matmul(x_bf[s:ed], wt_list[e], out=out_r[s:ed])
        return out_r

    return _run_grouped_ref


def _benchmark_activation_chain_on_device(
    moes: list[TuneTask],
    *,
    dev: torch.device,
    arch: str,
    num_cu: int,
    iters: int,
    clamp_limit: float = 0.0,
    barrier: Any = None,
) -> list[dict[str, Any]]:
    """Measure MoE ``gate_up -> activation(+quant) -> down`` true chained latency & useful HBM bandwidth.

    Never fabricates ``down_us`` via an estimate when no matching ``down`` workload exists; feeds the
    real quantized activation output directly into ``down`` when a matching pair is present.
    """
    t_spec = TARGET_REGISTRY.require(arch)
    sustained_gbps = t_spec.sustained_hbm_gbps
    eff_clamp = float(clamp_limit) if (clamp_limit and clamp_limit > 0) else 0.0
    has_clamp = int(eff_clamp > 0.0)

    by_fam_e_list: dict[tuple[str, str, int], list[TuneTask]] = {}
    for t in moes:
        w = t.workload
        if w.gemm_type not in ("grouped_masked", "grouped_contiguous"):
            continue
        by_fam_e_list.setdefault((w.family, w.gemm_type, w.experts), []).append(t)

    # Strictly match (gate_up, down) on (family, mode, experts, N_gu == 2*K_dn, K_gu == N_dn, target_m, valid_shape_m)
    matched_pairs: list[tuple[tuple[str, str, int], dict[str, TuneTask]]] = []
    for key_fe, tlist in sorted(by_fam_e_list.items()):
        seen_dims: set[tuple[int, int]] = set()
        for gu_cand in tlist:
            if gu_cand.workload.n % 2 != 0:
                continue
            dim_k = (gu_cand.workload.n, gu_cand.workload.k)
            if dim_k in seen_dims:
                continue
            dn_match = next(
                (
                    dn for dn in tlist
                    if dn is not gu_cand
                    and gu_cand.workload.n == 2 * dn.workload.k
                    and gu_cand.workload.k == dn.workload.n
                    and gu_cand.target_m == dn.target_m
                    and gu_cand.valid_shape_m == dn.valid_shape_m
                ),
                None,
            )
            if dn_match is not None:
                seen_dims.add(dim_k)
                matched_pairs.append((key_fe, {"gate_up": gu_cand, "down": dn_match}))
        if not seen_dims:
            for gu_cand in tlist:
                if gu_cand.workload.n % 2 == 0 and gu_cand.workload.n > gu_cand.workload.k:
                    matched_pairs.append((key_fe, {"gate_up": gu_cand}))
                    break

    results: list[dict[str, Any]] = []
    for (fam, mode, experts), pair in matched_pairs:
        gu_task = pair["gate_up"]
        gu_w = gu_task.workload
        inter_dim = gu_w.n // 2
        if inter_dim <= 0:
            continue
        rows = gu_task.target_m
        out_dt = _out_torch_dtype(gu_w.out_dtype)

        gu_counts = _primary_counts_for_task(gu_task)
        if gu_counts is not None:
            r_valid = sum(int(c) for c in gu_counts)
            if r_valid <= 0:
                results.append({
                    "family": fam,
                    "mode": mode,
                    "gemm_type": mode,
                    "experts": experts,
                    "rows": rows,
                    "gate_up_n": gu_w.n,
                    "intermediate_dim": inter_dim,
                    "inter_dim": inter_dim,
                    "r_valid": 0,
                    "status": "SKIPPED_EMPTY_ROUTING",
                    "kernel": "",
                    "gate_up_us": None,
                    "activation_us": None,
                    "act_quant_us": None,
                    "down_us": None,
                    "chain_total_us": None,
                    "moe_chain_share_pct": None,
                    "act_share_pct": None,
                    "useful_bw_gbps": None,
                    "act_useful_gbps": None,
                    "useful_bw_pct": None,
                    "act_roofline_pct": None,
                })
                continue
        else:
            r_valid = gu_task.valid_shape_m if gu_task.valid_shape_m > 0 else rows

        fix_gu = _make_family_fixture(
            family=fam, mode=mode, experts=experts, n=gu_w.n, k=gu_w.k, rows=rows,
            out_dtype=out_dt, a_dtype=gu_w.a_dtype, group_size=gu_w.group_size,
            dev=dev, seed=313, counts=gu_counts,
        )
        gu_sid, gu_ctas = _resolve_active_policy(gu_w, rows, gu_task.valid_shape_m, arch, num_cu)
        gu_out = torch.empty(fix_gu["out_shape"], dtype=out_dt, device=dev)

        def _run_gu():
            _launch_candidate(
                family=fam, mode=mode, fix=fix_gu, outputs=gu_out, n=gu_w.n, out_dtype=out_dt,
                group_size=gu_w.group_size, block_size=1, schedule_id=gu_sid,
                persistent_ctas=gu_ctas, valid_shape_m=gu_task.valid_shape_m,
            )

        _run_gu()
        torch.cuda.synchronize()
        if barrier is not None:
            barrier.wait(timeout=180)
        gu_us, _, _ = _measure_fn_us_stats(_run_gu, reps=8, iters=iters)

        # Measure intermediate activation + quantization stage and capture REAL quantized outputs for down!
        flat_gu = gu_out.reshape(-1, 2 * inter_dim).contiguous()
        act_out_tensor: torch.Tensor
        act_scales_tensor: torch.Tensor | None = None
        if fam in ("w4a8_int8", "w8a8_int8"):
            from humming.jit.hip import launch as hip_launch

            act_out_tensor = torch.empty((flat_gu.size(0), inter_dim), dtype=torch.int8, device=dev)
            act_scales_tensor = torch.empty((flat_gu.size(0),), dtype=torch.float32, device=dev)
            is_masked = int(mode == "grouped_masked")
            cap = flat_gu.size(0) // experts if is_masked else flat_gu.size(0)
            counts_t = fix_gu["layout"] if is_masked else None
            act_kernel_name = "silu_quant.cu::humming_silu_mul_token_i8"

            def _run_act():
                hip_launch(
                    "silu_quant",
                    "humming_silu_mul_token_i8",
                    "ppppqiiifiiiii",
                    dev,
                    flat_gu,
                    act_out_tensor,
                    act_scales_tensor,
                    counts_t,
                    flat_gu.size(0),
                    experts if is_masked else 1,
                    cap,
                    inter_dim,
                    eff_clamp,
                    int(out_dt == torch.float16),
                    is_masked,
                    has_clamp,
                    0,
                    0,
                )

            _run_act()
            torch.cuda.synchronize()
            act_us, _, _ = _measure_fn_us_stats(_run_act, reps=10, iters=iters)
            out_elem_b = 1
            scale_b = 4 * r_valid
        elif fam == "w8a8_fp8":
            act_out_tensor = torch.empty((flat_gu.size(0), inter_dim), dtype=torch.float8_e4m3fn, device=dev)
            act_scales_tensor = torch.empty((flat_gu.size(0),), dtype=torch.float32, device=dev)
            act_kernel_name = "torch::clamped_swiglu_fp8_quant" if has_clamp else "torch::swiglu_fp8_quant"

            def _run_act():
                a, b = flat_gu.chunk(2, dim=-1)
                if has_clamp:
                    # Match humming/csrc/hip/silu_quant.cu:35-36: gate=min(gate, limit), up=clamp(up, -limit, limit)
                    a = a.clamp(max=eff_clamp)
                    b = b.clamp(min=-eff_clamp, max=eff_clamp)
                y = (torch.nn.functional.silu(a.float()) * b.float())
                amax = y.abs().amax(dim=-1).clamp(min=1e-6)
                scale = amax / 448.0
                act_scales_tensor.copy_(scale)
                act_out_tensor.copy_((y / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))

            _run_act()
            torch.cuda.synchronize()
            act_us, _, _ = _measure_fn_us_stats(_run_act, reps=10, iters=iters)
            out_elem_b = 1
            scale_b = 4 * r_valid
        else:
            act_out_tensor = torch.empty((flat_gu.size(0), inter_dim), dtype=out_dt, device=dev)
            act_kernel_name = "framework::clamped_swiglu" if has_clamp else "framework::silu_and_mul"

            def _run_act():
                a, b = flat_gu.chunk(2, dim=-1)
                if has_clamp:
                    # Match humming/csrc/hip/silu_quant.cu:35-36: gate=min(gate, limit), up=clamp(up, -limit, limit)
                    a = a.clamp(max=eff_clamp)
                    b = b.clamp(min=-eff_clamp, max=eff_clamp)
                act_out_tensor.copy_((torch.nn.functional.silu(a) * b).to(out_dt))

            _run_act()
            torch.cuda.synchronize()
            act_us, _, _ = _measure_fn_us_stats(_run_act, reps=10, iters=iters)
            out_elem_b = 2
            scale_b = 0

        # Feed real activation output into matching down projection; NEVER estimate down_us!
        down_us: float | None = None
        chain_total_us: float | None = None
        chain_share_pct: float | None = None
        chain_status = "INCOMPLETE_NO_MATCHING_DOWN"
        if "down" in pair:
            dn_task = pair["down"]
            dn_w = dn_task.workload
            fix_dn = _make_family_fixture(
                family=fam, mode=mode, experts=experts, n=dn_w.n, k=dn_w.k, rows=rows,
                out_dtype=out_dt, a_dtype=dn_w.a_dtype, group_size=dn_w.group_size,
                dev=dev, seed=317, counts=gu_counts,
            )
            # Wire real chained activation output + scales + layout directly into down projection!
            fix_dn["x"] = act_out_tensor.view(fix_dn["x"].shape).contiguous()
            if act_scales_tensor is not None and fix_dn.get("sa") is not None:
                fix_dn["sa"] = act_scales_tensor.view(fix_dn["sa"].shape).contiguous()
            if fix_gu.get("layout") is not None:
                fix_dn["layout"] = fix_gu["layout"]

            dn_sid, dn_ctas = _resolve_active_policy(dn_w, rows, dn_task.valid_shape_m, arch, num_cu)
            dn_out = torch.empty(fix_dn["out_shape"], dtype=out_dt, device=dev)
            down_us, _, _ = _measure_fn_us_stats(
                lambda: _launch_candidate(
                    family=fam, mode=mode, fix=fix_dn, outputs=dn_out, n=dn_w.n, out_dtype=out_dt,
                    group_size=dn_w.group_size, block_size=1, schedule_id=dn_sid,
                    persistent_ctas=dn_ctas, valid_shape_m=dn_task.valid_shape_m,
                ),
                reps=8, iters=iters,
            )
            chain_total_us = gu_us + act_us + down_us
            chain_share_pct = 100.0 * act_us / max(1e-6, chain_total_us)
            chain_status = "MEASURED_CHAIN"
            del fix_dn, dn_out

        useful_bytes = float(r_valid * (4 * inter_dim + out_elem_b * inter_dim) + scale_b)
        useful_gbps = (useful_bytes / max(1e-3, act_us)) / 1e3
        # Keep raw unclamped Roofline % so anomalies are never hidden
        useful_bw_pct = 100.0 * useful_gbps / max(1.0, sustained_gbps)

        results.append({
            "family": fam,
            "mode": mode,
            "gemm_type": mode,
            "experts": experts,
            "rows": rows,
            "gate_up_n": gu_w.n,
            "intermediate_dim": inter_dim,
            "inter_dim": inter_dim,
            "clamp_limit": eff_clamp if has_clamp else None,
            "r_valid": r_valid,
            "status": chain_status,
            "kernel": act_kernel_name,
            "gate_up_us": round(gu_us, 2),
            "activation_us": round(act_us, 2),
            "act_quant_us": round(act_us, 2),
            "down_us": round(down_us, 2) if down_us is not None else None,
            "chain_total_us": round(chain_total_us, 2) if chain_total_us is not None else None,
            "moe_chain_share_pct": round(chain_share_pct, 2) if chain_share_pct is not None else None,
            "act_share_pct": round(chain_share_pct, 2) if chain_share_pct is not None else None,
            "useful_bw_gbps": round(useful_gbps, 1),
            "act_useful_gbps": round(useful_gbps, 1),
            "useful_bw_pct": round(useful_bw_pct, 1),
            "act_roofline_pct": round(useful_bw_pct, 1),
        })
        del fix_gu, gu_out, flat_gu, act_out_tensor, act_scales_tensor
        gc.collect()
        torch.cuda.empty_cache()
    return results


def _bench_worker_process(
    rank_idx: int,
    dev_id: int,
    barrier: Any,
    result_queue: Any,
    tasks_payload: list[tuple[int, TuneTask]],
    arch: str,
    num_cu: int,
    config_str: str,
    model_str: str,
    iters: int,
    run_act_chain: bool,
    act_chain_candidates: list[TuneTask] | None = None,
    clamp_limit: float = 0.0,
) -> None:
    """Pinned GPU worker for 1-GPU or 8-GPU ``concurrent`` / ``sharded`` benchmark execution.

    Always calls ``barrier.abort()`` on exception to prevent peer ranks from blocking until barrier
    timeout, and restores environment variables & active CUDA device in ``finally``.
    """
    prev_cfg_env = os.environ.get("HUMMING_TUNE_CONFIG")
    prev_mod_env = os.environ.get("HUMMING_TUNE_MODEL")
    prev_dev: int | None = None
    if torch.cuda.is_available():
        try:
            prev_dev = torch.cuda.current_device()
        except Exception:
            prev_dev = None
    try:
        if config_str:
            os.environ["HUMMING_TUNE_CONFIG"] = config_str
        else:
            os.environ.pop("HUMMING_TUNE_CONFIG", None)
        if model_str:
            os.environ["HUMMING_TUNE_MODEL"] = model_str
        else:
            os.environ.pop("HUMMING_TUNE_MODEL", None)
        get_config_manager().reset()

        torch.cuda.set_device(dev_id)
        dev = torch.device("cuda", dev_id)
        env_info = explain_environment(arch=arch, num_cu=num_cu)
        layer_sig = "|".join(
            f"{ly['layer']}:{ly['config_id']}:{ly['model_id']}:{ly['variant_id']}"
            for ly in env_info["active_layers"]
        )

        rows_out: list[dict[str, Any]] = []
        for item_idx, task in tasks_payload:
            w = task.workload
            out_dt = _out_torch_dtype(w.out_dtype)
            def_sid, def_ctas = _resolve_baseline(
                w, task.target_m, task.valid_shape_m, arch, num_cu, also_bypass_model=True,
            )
            tun_sid, tun_ctas = _resolve_active_policy(w, task.target_m, task.valid_shape_m, arch, num_cu)
            tun_src = get_last_decision_source() or "unknown"
            _, def_name = resolve_schedule_id(w.family, def_sid)
            _, tun_name = resolve_schedule_id(w.family, tun_sid)

            task_counts = _primary_counts_for_task(task)
            fix = _make_family_fixture(
                family=w.family, mode=w.gemm_type, experts=w.experts, n=w.n, k=w.k, rows=task.target_m,
                out_dtype=out_dt, a_dtype=w.a_dtype, group_size=w.group_size,
                block_size=w.block_size or 1, top_k=w.top_k, dev=dev, seed=101 + item_idx,
                counts=task_counts,
            )
            out_buf = torch.empty(fix["out_shape"], dtype=out_dt, device=dev)
            def_fn = lambda: _launch_candidate(
                family=w.family, mode=w.gemm_type, fix=fix, outputs=out_buf, n=w.n, out_dtype=out_dt,
                group_size=w.group_size, block_size=w.block_size or 1,
                schedule_id=def_sid, persistent_ctas=def_ctas, valid_shape_m=task.valid_shape_m,
            )
            tun_fn = lambda: _launch_candidate(
                family=w.family, mode=w.gemm_type, fix=fix, outputs=out_buf, n=w.n, out_dtype=out_dt,
                group_size=w.group_size, block_size=w.block_size or 1,
                schedule_id=tun_sid, persistent_ctas=tun_ctas, valid_shape_m=task.valid_shape_m,
            )

            reps = 10 if task.target_m <= 256 else 5
            # Warm up before barrier so all GPUs synchronize right at steady-state measurement
            def_fn()
            tun_fn()
            torch.cuda.synchronize()
            if barrier is not None:
                barrier.wait(timeout=180)

            def_med, tun_med_abba, _ = _abba_measure(def_fn, tun_fn, reps=reps, iters=iters)
            tun_med_st, tun_p95_st, _ = _measure_fn_us_stats(tun_fn, reps=reps, iters=iters)
            tun_med = tun_med_abba
            tun_p95 = max(tun_med, tun_p95_st)

            # NEVER substitute def_med on reference OOM/failure! Record ref_us=None + ref_error.
            ref_med: float | None = None
            ref_err: str | None = None
            try:
                ref_fn = _make_torch_gpu_ref_fn(fix, w.gemm_type, w.experts, out_dt, dev)
                ref_med, _, _ = _measure_fn_us_stats(
                    ref_fn, reps=max(2, reps // 2), iters=max(3, iters - 2), use_graph=False,
                )
                del ref_fn
            except RuntimeError as ref_exc:
                if "out of memory" in str(ref_exc).lower():
                    ref_err = "oom"
                    torch.cuda.empty_cache()
                else:
                    ref_err = str(ref_exc)

            rows_out.append({
                "item_idx": item_idx,
                "rank": rank_idx,
                "device": dev_id,
                "family": w.family,
                "gemm_type": w.gemm_type,
                "shape_key": task.shape_key,
                "target_m": task.target_m,
                "valid_shape_m": task.valid_shape_m,
                "m_bucket": task.m_bucket,
                "m_display": f"{task.valid_shape_m} (m/e={task.m_bucket})" if w.gemm_type != "dense" and task.valid_shape_m > 0 else str(task.target_m),
                "default_schedule": f"{def_name}({def_sid})",
                "tuned_schedule": f"{tun_name}({tun_sid})",
                "tuned_schedule_id": int(tun_sid),
                "tuned_ctas": int(tun_ctas),
                "tuned_source": tun_src,
                "ref_us": ref_med,
                "ref_error": ref_err,
                "default_us": def_med,
                "tuned_median_us": tun_med,
                "tuned_p95_us": tun_p95,
            })
            del fix, out_buf
            gc.collect()
            torch.cuda.empty_cache()

        act_chain = (
            _benchmark_activation_chain_on_device(
                act_chain_candidates if act_chain_candidates is not None else [t for _, t in tasks_payload],
                dev=dev, arch=arch, num_cu=num_cu, iters=iters,
                clamp_limit=clamp_limit, barrier=barrier if run_act_chain else None,
            )
            if run_act_chain
            else []
        )
        result_queue.put({
            "ok": True,
            "rank": rank_idx,
            "device": dev_id,
            "layer_sig": layer_sig,
            "rows": rows_out,
            "act_chain": act_chain,
        })
    except Exception as exc:
        if barrier is not None:
            try:
                barrier.abort()
            except Exception:
                pass
        try:
            result_queue.put({
                "ok": False,
                "rank": rank_idx,
                "device": dev_id,
                "error": str(exc),
            })
        except Exception:
            pass
    finally:
        if prev_cfg_env is None:
            os.environ.pop("HUMMING_TUNE_CONFIG", None)
        else:
            os.environ["HUMMING_TUNE_CONFIG"] = prev_cfg_env
        if prev_mod_env is None:
            os.environ.pop("HUMMING_TUNE_MODEL", None)
        else:
            os.environ["HUMMING_TUNE_MODEL"] = prev_mod_env
        get_config_manager().reset()
        if prev_dev is not None and torch.cuda.is_available():
            try:
                torch.cuda.set_device(prev_dev)
            except Exception:
                pass


def _collect_bench_packets_bounded(
    procs: list[Any],
    res_q: Any,
    barrier: Any,
    *,
    timeout_seconds: float,
) -> list[dict[str, Any]]:
    """Poll worker result queue & process exitcodes with bounded abort/cleanup on crash or hang."""
    num_gpus = len(procs)
    packets_by_rank: dict[int, dict[str, Any]] = {}
    hard_errors: list[str] = []
    deadline = time.monotonic() + max(1.0, float(timeout_seconds))

    try:
        while len(packets_by_rank) < num_gpus:
            if time.monotonic() >= deadline:
                if barrier is not None:
                    try:
                        barrier.abort()
                    except Exception:
                        pass
                hard_errors.append(f"benchmark workers timed out after {timeout_seconds:.0f}s")
                break
            try:
                pkt = res_q.get(timeout=0.5)
                rk = int(pkt.get("rank", len(packets_by_rank)))
                packets_by_rank[rk] = pkt
                if not pkt.get("ok"):
                    if barrier is not None:
                        try:
                            barrier.abort()
                        except Exception:
                            pass
                    hard_errors.append(
                        f"rank {pkt.get('rank')} (gpu {pkt.get('device')}): {pkt.get('error')}"
                    )
                    break
            except _queue_mod.Empty:
                # Inspect worker liveness so a hard-killed/crashed worker aborts parent immediately
                crashed = False
                for r_idx, p in enumerate(procs):
                    if r_idx not in packets_by_rank and p.exitcode is not None and p.exitcode != 0:
                        if barrier is not None:
                            try:
                                barrier.abort()
                            except Exception:
                                pass
                        hard_errors.append(f"rank {r_idx} exited unexpectedly with exitcode={p.exitcode}")
                        crashed = True
                if crashed:
                    break
                # All processes finished cleanly without sending packets -> break immediately
                if all(p.exitcode is not None for p in procs) and len(packets_by_rank) < num_gpus:
                    # Drain any packets enqueued right before exit
                    while True:
                        try:
                            pkt = res_q.get_nowait()
                            rk = int(pkt.get("rank", len(packets_by_rank)))
                            packets_by_rank[rk] = pkt
                        except _queue_mod.Empty:
                            break
                    if len(packets_by_rank) < num_gpus:
                        hard_errors.append(
                            f"workers exited without returning all packets ({len(packets_by_rank)}/{num_gpus})"
                        )
                    break
    except BaseException:
        if barrier is not None:
            try:
                barrier.abort()
            except Exception:
                pass
        raise
    finally:
        _terminate_procs(procs, wait_s=5.0)

    if hard_errors:
        raise RuntimeError(f"Benchmark worker failure: {'; '.join(hard_errors)}")
    return [packets_by_rank[rk] for rk in sorted(packets_by_rank.keys())]


def run_benchmark(options: BenchOptions) -> dict[str, Any]:
    """Execute 1-GPU or 8-GPU HCU Benchmark (``concurrent`` barrier-synced or ``sharded`` sweep)."""
    t_start = time.monotonic()
    eff_trace, arch, num_cu, eff_model, plan_data = _resolve_plan_or_trace_inputs(
        options.plan_dir, options.trace_path, options.arch, options.num_cu, options.model,
    )
    tkey = target_key(arch, num_cu)

    # Do NOT silently overlay plan_dir's tuned JSON if user explicitly requested a DIFFERENT --model without --config
    cfg_path = options.config_path
    if cfg_path is None and options.plan_dir is not None:
        plan_model = str((plan_data or {}).get("model") or "").strip().lower()
        req_model = (options.model or "").strip().lower()
        if not req_model or not plan_model or req_model == plan_model:
            cand_cfg = options.plan_dir / f"{tkey}.json"
            if cand_cfg.is_file():
                cfg_path = cand_cfg

    if options.devices:
        devices = _dedupe_and_validate_devices(options.devices, arch, num_cu)
    else:
        req_gpus = max(1, int(options.gpus))
        devices = _dedupe_and_validate_devices(list(range(req_gpus)), arch, num_cu)
    num_gpus = len(devices)

    eff_mode = options.mode.strip().lower()
    if eff_mode == "auto":
        eff_mode = "concurrent" if num_gpus > 1 else "single"
    elif eff_mode not in ("concurrent", "sharded", "single"):
        raise ConfigValidationError(f"invalid bench --mode={options.mode!r} (expected auto, concurrent, or sharded)")
    if num_gpus == 1 and eff_mode == "concurrent":
        eff_mode = "single"

    workloads = merge_trace_dir(eff_trace)
    full_queue = build_priority_queue(workloads, families=options.families, arch=arch, preset="balanced")
    queue = full_queue[: options.max_workloads] if (options.max_workloads and options.max_workloads > 0) else full_queue
    indexed_tasks = list(enumerate(queue))

    config_str = str(cfg_path) if cfg_path is not None else os.environ.get("HUMMING_TUNE_CONFIG", "")
    model_str = eff_model or os.environ.get("HUMMING_TUNE_MODEL", "")
    plan_clamp = float(((plan_data or {}).get("architecture_summary") or {}).get("swiglu_clamp_limit") or 0.0)

    _sanitize_rocblas_tensile_env()
    rank_packets: list[dict[str, Any]] = []
    if num_gpus == 1:
        q_local: list[dict[str, Any]] = []

        class _LocalQueue:
            def put(self, obj: dict[str, Any]) -> None:
                q_local.append(obj)

        _bench_worker_process(
            0, devices[0], None, _LocalQueue(), indexed_tasks,
            arch, num_cu, config_str, model_str, options.iters, True, full_queue, plan_clamp,
        )
        rank_packets = q_local
        errors = [f"rank {pkt.get('rank')} (gpu {pkt.get('device')}): {pkt.get('error')}" for pkt in rank_packets if not pkt.get("ok")]
        if errors:
            raise RuntimeError(f"Benchmark worker failure: {'; '.join(errors)}")
    else:
        ctx = multiprocessing.get_context("spawn")
        barrier = ctx.Barrier(num_gpus) if eff_mode == "concurrent" else None
        res_q = ctx.Queue()
        procs = []
        try:
            for r_idx, d_id in enumerate(devices):
                r_tasks = indexed_tasks if eff_mode == "concurrent" else indexed_tasks[r_idx::num_gpus]
                run_act = (eff_mode == "concurrent") or (r_idx == 0)
                p = ctx.Process(
                    target=_bench_worker_process,
                    args=(
                        r_idx, d_id, barrier, res_q, r_tasks,
                        arch, num_cu, config_str, model_str, options.iters, run_act,
                        full_queue if run_act else None, plan_clamp,
                    ),
                )
                p.start()
                procs.append(p)
        except Exception:
            _terminate_procs(procs, wait_s=3.0)
            raise
        rank_packets = _collect_bench_packets_bounded(
            procs, res_q, barrier, timeout_seconds=float(options.timeout_seconds),
        )

    sigs = {pkt["layer_sig"] for pkt in rank_packets}
    cross_rank_consistent = len(sigs) <= 1
    consistency_mismatches: list[str] = []
    if len(sigs) > 1:
        consistency_mismatches.append(f"active layer signatures diverged across ranks ({len(sigs)} distinct)")

    by_item: dict[int, list[dict[str, Any]]] = {}
    act_chains_by_rank: list[list[dict[str, Any]]] = []
    for pkt in sorted(rank_packets, key=lambda x: x["rank"]):
        for row in pkt["rows"]:
            by_item.setdefault(int(row["item_idx"]), []).append(row)
        if pkt.get("act_chain"):
            act_chains_by_rank.append(pkt["act_chain"])

    # Aggregate activation chain across ranks (in concurrent mode report median & slowest across GPUs)
    act_chain_out: list[dict[str, Any]] = []
    if act_chains_by_rank:
        if len(act_chains_by_rank) == 1:
            act_chain_out = list(act_chains_by_rank[0])
        else:
            for idx_a, base_ac in enumerate(act_chains_by_rank[0]):
                peers = [rc[idx_a] for rc in act_chains_by_rank if idx_a < len(rc)]
                merged_ac = dict(base_ac)
                gu_vals = sorted(float(p["gate_up_us"]) for p in peers if p.get("gate_up_us") is not None)
                a_vals = sorted(float(p["activation_us"]) for p in peers if p.get("activation_us") is not None)
                dn_vals = sorted(float(p["down_us"]) for p in peers if p.get("down_us") is not None)
                c_vals = sorted(float(p["chain_total_us"]) for p in peers if p.get("chain_total_us") is not None)
                bw_vals = sorted(float(p["useful_bw_gbps"]) for p in peers if p.get("useful_bw_gbps") is not None)
                rf_vals = sorted(float(p["useful_bw_pct"]) for p in peers if p.get("useful_bw_pct") is not None)
                if gu_vals:
                    merged_ac["gate_up_us"] = round(_median(gu_vals), 2)
                if a_vals:
                    med_a = _median(a_vals)
                    merged_ac["activation_us"] = round(med_a, 2)
                    merged_ac["act_quant_us"] = merged_ac["activation_us"]
                    merged_ac["slowest_rank_act_us"] = round(a_vals[-1], 2)
                if dn_vals:
                    merged_ac["down_us"] = round(_median(dn_vals), 2)
                if c_vals:
                    med_c = _median(c_vals)
                    merged_ac["chain_total_us"] = round(med_c, 2)
                    merged_ac["slowest_rank_chain_us"] = round(c_vals[-1], 2)
                    if a_vals and med_c > 0:
                        share = round(100.0 * _median(a_vals) / med_c, 2)
                        merged_ac["moe_chain_share_pct"] = share
                        merged_ac["act_share_pct"] = share
                if bw_vals:
                    med_bw = round(_median(bw_vals), 1)
                    merged_ac["useful_bw_gbps"] = med_bw
                    merged_ac["act_useful_gbps"] = med_bw
                if rf_vals:
                    med_rf = round(_median(rf_vals), 1)
                    merged_ac["useful_bw_pct"] = med_rf
                    merged_ac["act_roofline_pct"] = med_rf
                act_chain_out.append(merged_ac)

    agg_rows: list[dict[str, Any]] = []
    log_sp_def: list[float] = []
    log_sp_ref: list[float] = []
    is_sharded = eff_mode == "sharded"
    for item_idx in sorted(by_item.keys()):
        r_list = by_item[item_idx]
        first = r_list[0]

        # Per-workload cross-rank schedule / CTA / source consistency check
        if not is_sharded and num_gpus > 1:
            if len(r_list) != num_gpus:
                cross_rank_consistent = False
                consistency_mismatches.append(
                    f"item {item_idx} ({first['shape_key']}): expected {num_gpus} ranks, got {len(r_list)}"
                )
            decisions = {
                (r.get("tuned_schedule_id", r.get("tuned_schedule")), r.get("tuned_ctas", 0), r.get("tuned_source", ""))
                for r in r_list
            }
            if len(decisions) > 1:
                cross_rank_consistent = False
                consistency_mismatches.append(
                    f"item {item_idx} ({first['family']}/{first['shape_key']}): rank decisions diverged {sorted(decisions)}"
                )

        valid_refs = sorted(float(r["ref_us"]) for r in r_list if r.get("ref_us") is not None)
        ref_errs = sorted({str(r["ref_error"]) for r in r_list if r.get("ref_error")})
        def_vals = sorted(float(r["default_us"]) for r in r_list)
        tun_vals = sorted(float(r["tuned_median_us"]) for r in r_list)
        p95_vals = sorted(float(r["tuned_p95_us"]) for r in r_list)

        ref_med: float | None = _median(valid_refs) if valid_refs else None
        def_med = _median(def_vals)
        tun_med = _median(tun_vals)
        tun_p95 = p95_vals[-1]

        sp_def = def_med / max(1e-6, tun_med)
        log_sp_def.append(math.log(max(1e-6, sp_def)))
        sp_ref: float | None = None
        if ref_med is not None:
            sp_ref = ref_med / max(1e-6, tun_med)
            log_sp_ref.append(math.log(max(1e-6, sp_ref)))

        if is_sharded:
            slowest_rank_us: float | None = None
            fastest_rank_us: float | None = None
            spread_pct: float | None = None
        else:
            slowest_rank_us = round(tun_vals[-1], 2)
            fastest_rank_us = round(tun_vals[0], 2)
            spread_pct = round(((tun_vals[-1] - tun_vals[0]) / max(1e-6, tun_med)) * 100.0, 2)

        agg_rows.append({
            "family": first["family"],
            "gemm_type": first["gemm_type"],
            "shape_key": first["shape_key"],
            "target_m": first["target_m"],
            "valid_shape_m": first["valid_shape_m"],
            "m_display": first["m_display"],
            "default_schedule": first["default_schedule"],
            "tuned_schedule": first["tuned_schedule"],
            "tuned_schedule_id": first.get("tuned_schedule_id"),
            "tuned_ctas": first.get("tuned_ctas"),
            "tuned_source": first.get("tuned_source", ""),
            "ranks_measured": len(r_list),
            "ref_us": round(ref_med, 2) if ref_med is not None else None,
            "ref_error": "; ".join(ref_errs) if ref_errs else None,
            "default_us": round(def_med, 2),
            "tuned_median_us": round(tun_med, 2),
            "tuned_p95_us": round(tun_p95, 2),
            "slowest_rank_us": slowest_rank_us,
            "fastest_rank_us": fastest_rank_us,
            "rank_spread_pct": spread_pct,
            "speedup_vs_default": round(sp_def, 4),
            "speedup_vs_ref": round(sp_ref, 4) if sp_ref is not None else None,
        })

    geomean_def = math.exp(sum(log_sp_def) / len(log_sp_def)) if log_sp_def else None
    geomean_ref = math.exp(sum(log_sp_ref) / len(log_sp_ref)) if log_sp_ref else None
    bench_ok = bool(cross_rank_consistent and len(agg_rows) > 0)

    is_official = False
    try:
        is_official = (eff_model or "") in (load_manifest().get("models") or {})
    except Exception:
        pass
    # Resolve actual active config snapshot (handles file OR directory HUMMING_TUNE_CONFIG, official model, or Default Pool)
    mgr_b = get_config_manager()
    ext_arg: Path | None = cfg_path if cfg_path is not None else (Path(config_str) if config_str else None)
    eff_cfg_fp: Path | None = None
    cfg_data: dict[str, Any] = {}
    cfg_id = ""
    shape_cnt = 0
    bucket_cnt = 0
    if ext_arg is not None:
        ext_snap = mgr_b.get_external(arch, num_cu, config_path=ext_arg, strict=False)
        if ext_snap is not None:
            eff_cfg_fp = Path(ext_snap.path)
            cfg_id = ext_snap.config_id
            shape_cnt = ext_snap.shape_count
            bucket_cnt = ext_snap.bucket_count
            if eff_cfg_fp.is_file():
                cfg_data = load_config_file(eff_cfg_fp)
    if not cfg_id:
        if model_str:
            try:
                _, _, _, msnap_b, _ = mgr_b.get_model_chain(model_str, arch, num_cu)
                cfg_id = msnap_b.config_id
                shape_cnt = msnap_b.shape_count
                bucket_cnt = msnap_b.bucket_count
            except Exception:
                pass
        if not cfg_id:
            dp_b = mgr_b.get_default_pool(arch, num_cu)
            if dp_b is not None:
                cfg_id = dp_b.config_id
                shape_cnt = dp_b.shape_count
                bucket_cnt = dp_b.bucket_count
    card = format_env_instructions(
        output_path=eff_cfg_fp,
        model=eff_model,
        variant=str(((cfg_data.get("meta") or {}).get("variant")) or ""),
        kind=str(((cfg_data.get("meta") or {}).get("kind")) or "model"),
        available_variants=sorted((cfg_data.get("variants") or {}).keys()),
        is_official_model=is_official,
        status="VERIFIED" if bench_ok else "FAILED",
        arch=arch,
        num_cu=num_cu,
        shape_count=shape_cnt,
        bucket_count=bucket_cnt,
    )

    out_fp = options.output_path
    mode_fp: Path | None = None
    if out_fp is None and options.plan_dir is not None:
        if num_gpus == 1:
            mode_fp = options.plan_dir / "bench_1gpu.json"
        else:
            mode_fp = options.plan_dir / f"bench_{num_gpus}gpu_{eff_mode}.json"
        out_fp = mode_fp

    bench_payload: dict[str, Any] = {
        "ok": bench_ok,
        "created_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": eff_model or "custom",
        "target": tkey,
        "arch": arch,
        "num_cu": num_cu,
        "config_id": cfg_id,
        "gpus": num_gpus,
        "devices": devices,
        "mode": eff_mode,
        "cross_rank_consistent": cross_rank_consistent,
        "cross_rank_tail_applicable": not is_sharded,
        "consistency_mismatches": consistency_mismatches,
        "workloads_benchmarked": len(agg_rows),
        "reference_coverage_count": len(log_sp_ref),
        "geomean_vs_default": round(geomean_def, 4) if geomean_def is not None else None,
        "geomean_vs_reference": round(geomean_ref, 4) if geomean_ref is not None else None,
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "results": agg_rows,
        "activation_chain": act_chain_out,
        "deployment_card": card,
    }

    report_status = "skipped"
    if out_fp is not None:
        _atomic_write_json(out_fp, bench_payload)
        bench_payload["output_path"] = str(out_fp)
        if options.plan_dir is not None:
            # Also keep bench_results.json pointing to latest AND index mode-specific file in run_manifest.json
            if mode_fp is not None:
                _atomic_write_json(options.plan_dir / "bench_results.json", bench_payload)
            mf_path = options.plan_dir / "run_manifest.json"
            mf_data: dict[str, Any] = {}
            if mf_path.is_file():
                try:
                    mf_data = load_config_file(mf_path)
                except Exception:
                    mf_data = {}
            benches_idx = mf_data.setdefault("benchmarks", {})
            if isinstance(benches_idx, dict):
                benches_idx[f"{num_gpus}gpu_{eff_mode}"] = {
                    "path": str(out_fp),
                    "ok": bench_ok,
                    "config_id": cfg_id,
                    "mode": eff_mode,
                    "gpus": num_gpus,
                    "updated_at": bench_payload["created_at"],
                }
                _atomic_write_json(mf_path, mf_data)
            if plan_data is not None:
                from humming.tune.onboarding import render_integration_report

                try:
                    render_integration_report(options.plan_dir, config_path=cfg_path)
                    report_status = "ok"
                except Exception as rep_exc:
                    report_status = f"error: {rep_exc}"
                    logger.warning("[humming-tune bench] Failed to render integration report: %s", rep_exc)

    bench_payload["report_status"] = report_status
    return bench_payload
