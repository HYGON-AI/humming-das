# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Zero-intrusion, rank-sharded HCU workload recorder for Auto-Tuning (RFC v2).

Design invariants:
- Activated ONLY when ``HUMMING_RECORD_SHAPES`` points to an output directory;
  when unset, ``is_recording_enabled()`` returns False in O(1) with zero hot-path overhead.
- Multi-rank lock-free JSONL sharding:
  ``<dir>/run-<ts>/<host>-rank<r>-pid<p>-<rand8>.jsonl`` (zero file locks, zero barriers, fork-safe).
- Joint ``(rows, valid_shape_m)`` tracking + bounded reservoir sampling of real MoE
  ``counts`` / ``offsets`` (first 8 kept, cap 32; reservoir slot decided BEFORE D2H sync).
- Graph-capture safe degradation: NEVER invokes ``.item()``, ``.cpu()``, or ``.tolist()``
  on GPU tensors while HIP Graph capture is active on the input device; if capture detection
  raises, conservatively skips device reads and marks ``graph_captured=True``.
"""

from __future__ import annotations

import atexit
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import random
import socket
import threading
import time
from typing import Any
import uuid

import torch

logger = logging.getLogger("humming.tune.recorder")

_DEFAULT_RESERVOIR_CAP = 32
_DEFAULT_INITIAL_KEEP = 8
_FLUSH_EVERY_RECORDS = 64


def make_point_key(rows: int, valid_shape_m: int) -> str:
    return f"{int(rows)}:{int(valid_shape_m)}"


def parse_point_key(key: str) -> tuple[int, int]:
    parts = key.split(":")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        return int(parts[0]), int(parts[1])
    if key.isdigit():
        return int(key), 0
    raise ValueError(f"invalid trace point key {key!r}")


@dataclass(slots=True)
class TraceWorkload:
    """Merged workload statistics across one or more rank-sharded trace JSONL files."""

    family: str
    arch: str
    num_cu: int
    gemm_type: str
    experts: int
    n: int
    k: int
    a_dtype: str = ""
    b_dtype: str = ""
    out_dtype: str = "bfloat16"
    group_size: int = 0
    block_size: int = 0
    top_k: int = 1
    count: int = 0
    m_counts: dict[int, int] = field(default_factory=dict)  # physical rows -> freq
    valid_m_counts: dict[int, int] = field(default_factory=dict)
    point_counts: dict[str, int] = field(default_factory=dict)  # "rows:valid_m" -> freq
    rank_counts: dict[int, list[list[int]]] = field(default_factory=dict)  # rank -> list of counts
    rank_point_counts: dict[int, dict[str, list[list[int]]]] = field(default_factory=dict)
    graph_captured: bool = False
    observed_schedules: dict[int, int] = field(default_factory=dict)
    observed_ctas: dict[int, int] = field(default_factory=dict)
    observed_sources: dict[str, int] = field(default_factory=dict)

    @property
    def key(self) -> tuple[Any, ...]:
        return (
            self.family,
            self.arch,
            self.num_cu,
            self.gemm_type,
            self.experts,
            self.n,
            self.k,
            self.a_dtype,
            self.b_dtype,
            self.out_dtype,
            self.group_size,
            self.block_size,
            self.top_k,
        )

    @property
    def rows(self) -> int:
        if self.point_counts:
            best_pk = max(self.point_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
            return parse_point_key(best_pk)[0]
        if not self.m_counts:
            return 1
        return max(self.m_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]

    @property
    def valid_shape_m(self) -> int:
        if self.point_counts:
            best_pk = max(self.point_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
            return parse_point_key(best_pk)[1]
        if not self.valid_m_counts:
            return 0
        return max(self.valid_m_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]


def _detect_rank() -> int:
    for var in ("RANK", "LOCAL_RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK"):
        raw = os.environ.get(var)
        if raw is not None and raw.strip().lstrip("-").isdigit():
            return max(0, int(raw.strip()))
    return 0


def is_stream_capturing_safe(device: torch.device | int | None = None) -> bool:
    """Safely check if HIP/CUDA Graph capture is active; returns True conservatively on error."""
    if not torch.cuda.is_available():
        return False
    try:
        if device is not None:
            with torch.cuda.device(device):
                return bool(torch.cuda.is_current_stream_capturing())
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return True


def _extract_expert_counts(
    expert_layout: torch.Tensor,
    gemm_type: str,
    experts: int,
    capacity_or_rows: int,
) -> list[int] | None:
    """Safely convert masked counts or contiguous offsets to per-expert live counts (Eager ONLY)."""
    raw = [int(v) for v in expert_layout.detach().cpu().tolist()]
    if gemm_type == "grouped_masked":
        if len(raw) < experts:
            return None
        return [max(0, min(capacity_or_rows, raw[e])) for e in range(experts)]
    if gemm_type == "grouped_contiguous":
        if len(raw) < experts + 1:
            return None
        out: list[int] = []
        for e in range(experts):
            s = max(0, min(capacity_or_rows, raw[e]))
            ed = max(s, min(capacity_or_rows, raw[e + 1]))
            out.append(ed - s)
        return out
    return None


@dataclass(slots=True)
class _WorkloadAccumulator:
    family: str
    arch: str
    num_cu: int
    gemm_type: str
    experts: int
    n: int
    k: int
    a_dtype: str
    b_dtype: str
    out_dtype: str
    group_size: int
    block_size: int
    top_k: int
    rank: int
    count: int = 0
    m_counts: dict[int, int] = field(default_factory=dict)
    valid_m_counts: dict[int, int] = field(default_factory=dict)
    point_counts: dict[str, int] = field(default_factory=dict)
    counts_samples: list[list[int]] = field(default_factory=list)
    counts_seen: int = 0
    point_samples: dict[str, list[list[int]]] = field(default_factory=dict)
    point_seen: dict[str, int] = field(default_factory=dict)
    graph_captured: bool = False
    observed_schedules: dict[int, int] = field(default_factory=dict)
    observed_ctas: dict[int, int] = field(default_factory=dict)
    observed_sources: dict[str, int] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return {
            "version": 1,
            "family": self.family,
            "arch": self.arch,
            "num_cu": self.num_cu,
            "gemm_type": self.gemm_type,
            "experts": self.experts,
            "n": self.n,
            "k": self.k,
            "a_dtype": self.a_dtype,
            "b_dtype": self.b_dtype,
            "out_dtype": self.out_dtype,
            "group_size": self.group_size,
            "block_size": self.block_size,
            "top_k": self.top_k,
            "rank": self.rank,
            "count": self.count,
            "m_counts": {str(m): c for m, c in sorted(self.m_counts.items())},
            "valid_m_counts": {str(m): c for m, c in sorted(self.valid_m_counts.items())},
            "point_counts": dict(sorted(self.point_counts.items())),
            "counts_samples": [list(s) for s in self.counts_samples if s],
            "point_samples": {
                pk: [list(s) for s in samples if s] for pk, samples in sorted(self.point_samples.items())
            },
            "graph_captured": self.graph_captured,
            "observed_schedules": {str(s): c for s, c in sorted(self.observed_schedules.items())},
            "observed_ctas": {str(c): n for c, n in sorted(self.observed_ctas.items())},
            "observed_sources": dict(sorted(self.observed_sources.items())),
        }


class HcuWorkloadRecorder:
    """Thread-safe, fork-safe, rank-sharded workload recorder with Graph-capture protection."""

    def __init__(
        self,
        output_dir: str | Path | None = None,
        *,
        max_counts_samples: int = _DEFAULT_RESERVOIR_CAP,
        initial_keep: int = _DEFAULT_INITIAL_KEEP,
        seed: int = 0x5EED,
    ) -> None:
        self._lock = threading.Lock()
        self._flush_lock = threading.Lock()
        self._output_dir = Path(output_dir) if output_dir else None
        self._max_samples = max(1, int(max_counts_samples))
        self._initial_keep = max(1, min(int(initial_keep), self._max_samples))
        self._seed = int(seed)
        self._rng = random.Random(self._seed)
        self._rank = _detect_rank()
        self._run_id = time.strftime("%Y%m%d-%H%M%S")
        self._host = socket.gethostname().replace("/", "_")
        self._pid = os.getpid()
        self._shard_token = uuid.uuid4().hex[:8]
        self._shard_path: Path | None = None
        self._entries: dict[tuple[Any, ...], _WorkloadAccumulator] = {}
        self._records_since_flush = 0
        self._saw_graph_capture = False
        self._graph_warning_emitted = False
        if hasattr(os, "register_at_fork"):
            try:
                os.register_at_fork(after_in_child=self._after_fork_child)
            except Exception:
                pass

    def _after_fork_child(self) -> None:
        """Recreate locks and isolate shard state cleanly in a forked child BEFORE acquiring any lock."""
        self._lock = threading.Lock()
        self._flush_lock = threading.Lock()
        self._reset_after_fork_locked()

    def _reset_after_fork_locked(self) -> None:
        """Isolate shard identity and state if process was forked after initialization."""
        cur_pid = os.getpid()
        if cur_pid != self._pid:
            self._pid = cur_pid
            self._rank = _detect_rank()
            self._shard_token = uuid.uuid4().hex[:8]
            self._shard_path = None
            self._entries.clear()
            self._records_since_flush = 0
            self._saw_graph_capture = False
            self._graph_warning_emitted = False
            self._rng = random.Random(self._seed ^ cur_pid)

    @property
    def enabled(self) -> bool:
        return self._output_dir is not None

    @property
    def shard_path(self) -> Path | None:
        if self._output_dir is None:
            return None
        with self._lock:
            self._reset_after_fork_locked()
            if self._shard_path is None:
                run_dir = self._output_dir / f"run-{self._run_id}"
                fname = f"{self._host}-rank{self._rank}-pid{self._pid}-{self._shard_token}.jsonl"
                self._shard_path = run_dir / fname
            return self._shard_path

    def _choose_reservoir_slot_locked(self, seen_after_inc: int, current_len: int) -> int | None:
        """Decide reservoir slot index BEFORE triggering any D2H copy (returns None to skip D2H)."""
        if current_len < self._max_samples:
            return current_len  # append
        tail_seen = seen_after_inc - self._initial_keep
        tail_cap = self._max_samples - self._initial_keep
        if tail_cap > 0 and tail_seen > 0:
            j = self._rng.randint(0, tail_seen - 1)
            if j < tail_cap:
                return self._initial_keep + j
        return None

    def record(
        self,
        *,
        family: str,
        arch: str,
        num_cu: int,
        gemm_type: str,
        experts: int,
        n: int,
        k: int,
        rows: int,
        valid_shape_m: int = 0,
        a_dtype: str = "",
        b_dtype: str = "",
        out_dtype: str = "bfloat16",
        group_size: int = 0,
        block_size: int = 0,
        top_k: int = 1,
        expert_layout: torch.Tensor | None = None,
        capturing: bool | None = None,
        selected_schedule: int = 0,
        selected_ctas: int = 0,
        source: str = "",
    ) -> None:
        if self._output_dir is None:
            return

        # CRITICAL RFC v2 INVARIANT: verify capture state on the tensor's own device even if
        # caller passed capturing=False on a grouped path! Conservatively treat errors as capturing.
        eff_capturing = bool(capturing) if capturing is not None else False
        if not eff_capturing and expert_layout is not None:
            dev = getattr(expert_layout, "device", None)
            if isinstance(dev, torch.device) and dev.type == "cuda":
                eff_capturing = is_stream_capturing_safe(dev)
            elif capturing is None:
                eff_capturing = is_stream_capturing_safe(None)
        elif capturing is None:
            eff_capturing = is_stream_capturing_safe(None)

        wkey = (
            family,
            arch,
            int(num_cu),
            gemm_type,
            int(experts),
            int(n),
            int(k),
            str(a_dtype),
            str(b_dtype),
            str(out_dtype),
            int(group_size),
            int(block_size),
            max(1, int(top_k)),
        )
        pk = make_point_key(rows, valid_shape_m)
        want_counts = (
            not eff_capturing
            and expert_layout is not None
            and gemm_type in ("grouped_masked", "grouped_contiguous")
        )

        # Decide reservoir eligibility AND reserve placeholder slots BEFORE D2H so concurrent
        # threads never overwrite the same append slot.
        slot_global: int | None = None
        slot_point: int | None = None
        should_flush = False
        with self._lock:
            self._reset_after_fork_locked()
            acc = self._entries.get(wkey)
            if acc is None:
                acc = _WorkloadAccumulator(
                    family=family,
                    arch=arch,
                    num_cu=int(num_cu),
                    gemm_type=gemm_type,
                    experts=int(experts),
                    n=int(n),
                    k=int(k),
                    a_dtype=str(a_dtype),
                    b_dtype=str(b_dtype),
                    out_dtype=str(out_dtype),
                    group_size=int(group_size),
                    block_size=int(block_size),
                    top_k=max(1, int(top_k)),
                    rank=self._rank,
                )
                self._entries[wkey] = acc
            acc.count += 1
            eff_m = int(rows)
            acc.m_counts[eff_m] = acc.m_counts.get(eff_m, 0) + 1
            if valid_shape_m > 0:
                vm = int(valid_shape_m)
                acc.valid_m_counts[vm] = acc.valid_m_counts.get(vm, 0) + 1
            acc.point_counts[pk] = acc.point_counts.get(pk, 0) + 1
            if selected_schedule >= 0:
                acc.observed_schedules[int(selected_schedule)] = (
                    acc.observed_schedules.get(int(selected_schedule), 0) + 1
                )
            if selected_ctas >= 0:
                acc.observed_ctas[int(selected_ctas)] = (
                    acc.observed_ctas.get(int(selected_ctas), 0) + 1
                )
            if source:
                acc.observed_sources[source] = acc.observed_sources.get(source, 0) + 1
            if eff_capturing:
                acc.graph_captured = True
                self._saw_graph_capture = True
            elif want_counts:
                acc.counts_seen += 1
                slot_global = self._choose_reservoir_slot_locked(acc.counts_seen, len(acc.counts_samples))
                if slot_global is not None and slot_global == len(acc.counts_samples):
                    acc.counts_samples.append([])
                p_seen = acc.point_seen.get(pk, 0) + 1
                acc.point_seen[pk] = p_seen
                p_list = acc.point_samples.setdefault(pk, [])
                slot_point = self._choose_reservoir_slot_locked(p_seen, len(p_list))
                if slot_point is not None and slot_point == len(p_list):
                    p_list.append([])

            self._records_since_flush += 1
            if not eff_capturing and self._records_since_flush >= _FLUSH_EVERY_RECORDS:
                should_flush = True

        # Perform D2H ONLY if selected by reservoir sampling (and guaranteed eager).
        if want_counts and (slot_global is not None or slot_point is not None) and expert_layout is not None:
            cap_or_rows = (rows // max(1, experts)) if gemm_type == "grouped_masked" else rows
            try:
                sampled_counts = _extract_expert_counts(expert_layout, gemm_type, max(1, experts), cap_or_rows)
            except Exception:
                sampled_counts = None
            with self._lock:
                acc2 = self._entries.get(wkey)
                if acc2 is not None and sampled_counts is not None:
                    if slot_global is not None and slot_global < len(acc2.counts_samples):
                        acc2.counts_samples[slot_global] = list(sampled_counts)
                    if slot_point is not None:
                        plist = acc2.point_samples.setdefault(pk, [])
                        if slot_point < len(plist):
                            plist[slot_point] = list(sampled_counts)

        if should_flush:
            self.flush()

    def flush(self) -> Path | None:
        """Atomically write current rank-sharded snapshot as JSONL (thread-, fork-, and rank-safe)."""
        if self._output_dir is None:
            return None
        with self._flush_lock:
            with self._lock:
                self._reset_after_fork_locked()
                if not self._entries:
                    return None
                records = [acc.to_record() for acc in self._entries.values()]
                self._records_since_flush = 0
                saw_capture = self._saw_graph_capture
                emit_warn = saw_capture and not self._graph_warning_emitted
                if emit_warn:
                    self._graph_warning_emitted = True
                if self._shard_path is None:
                    run_dir = self._output_dir / f"run-{self._run_id}"
                    fname = f"{self._host}-rank{self._rank}-pid{self._pid}-{self._shard_token}.jsonl"
                    self._shard_path = run_dir / fname
                target = self._shard_path

            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
            payload = "\n".join(json.dumps(rec, separators=(",", ":")) for rec in records) + "\n"
            try:
                tmp.write_text(payload, encoding="utf-8")
                os.replace(tmp, target)
            finally:
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
            if emit_warn:
                logger.warning(
                    "[Humming] HUMMING_RECORD_SHAPES detected HIP Graph capture; replay frequencies and "
                    "device expert counts were not sampled to keep capture safe. Auto-Tuner will fall back "
                    "to synthetic uniform/sparse/skew distributions with a conservative gate. "
                    "For best results, disable CUDA/HIP graphs during a 20-50 step recording run."
                )
            return target


_RECORDER_LOCK = threading.Lock()
_RECORDER_ENABLED: bool = False
_RECORDER_ENV_DIR: str = ""
_GLOBAL_RECORDER: HcuWorkloadRecorder | None = None


def refresh_recorder_from_env() -> HcuWorkloadRecorder | None:
    """Re-read ``HUMMING_RECORD_SHAPES`` from the environment and update fast-path flag."""
    global _RECORDER_ENABLED, _RECORDER_ENV_DIR, _GLOBAL_RECORDER
    raw = os.environ.get("HUMMING_RECORD_SHAPES", "").strip()
    old_rec: HcuWorkloadRecorder | None = None
    with _RECORDER_LOCK:
        if raw == _RECORDER_ENV_DIR and (_GLOBAL_RECORDER is not None or not raw):
            return _GLOBAL_RECORDER
        old_rec = _GLOBAL_RECORDER
        _RECORDER_ENV_DIR = raw
        if raw:
            _GLOBAL_RECORDER = HcuWorkloadRecorder(raw)
            _RECORDER_ENABLED = True
        else:
            _GLOBAL_RECORDER = None
            _RECORDER_ENABLED = False
        new_rec = _GLOBAL_RECORDER
    if old_rec is not None:
        try:
            old_rec.flush()
        except Exception:
            pass
    return new_rec


def is_recording_enabled() -> bool:
    """O(1) hot-path check; returns False with zero allocations when recording is off."""
    return _RECORDER_ENABLED


def get_recorder() -> HcuWorkloadRecorder | None:
    return _GLOBAL_RECORDER


def record_hcu_workload(**kwargs: Any) -> None:
    """Zero-overhead entry point called from hip_w4a8/w8a8/w4a16/w16a16 launchers."""
    if not _RECORDER_ENABLED:
        return
    rec = _GLOBAL_RECORDER
    if rec is not None:
        rec.record(**kwargs)


def _atexit_flush() -> None:
    rec = _GLOBAL_RECORDER
    if rec is not None:
        try:
            rec.flush()
        except Exception:
            pass


refresh_recorder_from_env()
atexit.register(_atexit_flush)


def merge_trace_dir(trace_path: str | Path) -> list[TraceWorkload]:
    """Load and merge a single JSONL trace file or recursively all rank shards in a directory.

    Preserves independent per-rank ``rank_counts`` and per-point ``rank_point_counts`` so the
    Auto-Tuner evaluates every ``(rows, valid_shape_m)`` point on its exact matching expert counts.
    """
    p = Path(trace_path)
    if not p.exists():
        raise FileNotFoundError(f"trace path does not exist: {p}")
    files = [p] if p.is_file() else sorted(f for f in p.rglob("*.jsonl") if f.is_file() and not f.name.startswith("."))
    if not files:
        raise FileNotFoundError(f"no .jsonl trace files found under: {p}")

    merged: dict[tuple[Any, ...], TraceWorkload] = {}
    for fp in files:
        for lineno, line in enumerate(fp.read_text(encoding="utf-8").splitlines(), start=1):
            text = line.strip()
            if not text:
                continue
            try:
                rec = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"corrupt JSONL in {fp}:{lineno}: {exc}") from exc
            if not isinstance(rec, dict):
                continue
            w = TraceWorkload(
                family=str(rec["family"]),
                arch=str(rec["arch"]),
                num_cu=int(rec["num_cu"]),
                gemm_type=str(rec["gemm_type"]),
                experts=int(rec.get("experts", 1)),
                n=int(rec["n"]),
                k=int(rec["k"]),
                a_dtype=str(rec.get("a_dtype", "")),
                b_dtype=str(rec.get("b_dtype", "")),
                out_dtype=str(rec.get("out_dtype", "bfloat16")),
                group_size=int(rec.get("group_size", 0)),
                block_size=int(rec.get("block_size", 0)),
                top_k=max(1, int(rec.get("top_k", 1))),
            )
            dst = merged.get(w.key)
            if dst is None:
                dst = w
                merged[w.key] = dst
            dst.count += max(1, int(rec.get("count", 1)))
            dst.graph_captured = dst.graph_captured or bool(rec.get("graph_captured", False))
            for m_str, freq in (rec.get("m_counts") or {}).items():
                mi = int(m_str)
                dst.m_counts[mi] = dst.m_counts.get(mi, 0) + int(freq)
            for vm_str, freq in (rec.get("valid_m_counts") or {}).items():
                vmi = int(vm_str)
                dst.valid_m_counts[vmi] = dst.valid_m_counts.get(vmi, 0) + int(freq)
            raw_pc = rec.get("point_counts") or {}
            if raw_pc:
                for pk_str, freq in raw_pc.items():
                    dst.point_counts[str(pk_str)] = dst.point_counts.get(str(pk_str), 0) + int(freq)
            else:
                # Backward-compatible reconstruction for traces without point_counts
                vm_default = 0
                raw_vm = rec.get("valid_m_counts") or {}
                if raw_vm:
                    vm_default = int(max(raw_vm.items(), key=lambda kv: (int(kv[1]), int(kv[0])))[0])
                for m_str, freq in (rec.get("m_counts") or {}).items():
                    pk_str = make_point_key(int(m_str), vm_default)
                    dst.point_counts[pk_str] = dst.point_counts.get(pk_str, 0) + int(freq)

            rank = int(rec.get("rank", 0))
            samples = rec.get("counts_samples") or []
            if samples:
                bucket = dst.rank_counts.setdefault(rank, [])
                for s in samples:
                    if isinstance(s, list):
                        bucket.append([int(x) for x in s])
            p_samples = rec.get("point_samples") or {}
            if isinstance(p_samples, dict) and p_samples:
                rk_map = dst.rank_point_counts.setdefault(rank, {})
                for pk_str, slist in p_samples.items():
                    if isinstance(slist, list):
                        pb = rk_map.setdefault(str(pk_str), [])
                        for s in slist:
                            if isinstance(s, list):
                                pb.append([int(x) for x in s])

            for s_str, freq in (rec.get("observed_schedules") or {}).items():
                si = int(s_str)
                dst.observed_schedules[si] = dst.observed_schedules.get(si, 0) + int(freq)
            for c_str, freq in (rec.get("observed_ctas") or {}).items():
                ci = int(c_str)
                dst.observed_ctas[ci] = dst.observed_ctas.get(ci, 0) + int(freq)
            for src, freq in (rec.get("observed_sources") or {}).items():
                dst.observed_sources[str(src)] = dst.observed_sources.get(str(src), 0) + int(freq)

    return sorted(merged.values(), key=lambda item: (-item.count, item.family, item.gemm_type, item.n, item.k))
