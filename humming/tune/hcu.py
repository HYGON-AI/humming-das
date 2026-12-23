"""HCU device heuristics, W4A8 schedule policies, and tuning tables."""

from __future__ import annotations

import dataclasses
from enum import IntEnum
import functools
import math
import os

from humming import dtypes
from humming.config import GemmType, LayerConfig, WeightScaleType
from humming.device import current_device
from humming.tune.base import DeviceHeuristics
from humming.tune.candidate import (
    CandidateAnalysis,
    DeviceProfile,
    ScheduleCandidate,
    TuningDecision,
    TuningProblem,
)
from humming.tune.workload_policy import schedule as workload_schedule


class W4A8ScheduleId(IntEnum):
    """Runtime schedule identifiers decoded by ``humming_gemm_n32``."""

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
    LUT_SLIDER_BM64_BN128_BK128 = 60
    LUT_SLIDER_BM64_BN512_BK128 = 61
    LUT_SLIDER_BM16_BN128_BK128_DBUF = 62
    LUT_SLIDER_BM32_BN128_BK128_DBUF = 63
    LUT_SLIDER_BM32_NW8_BK128_DBUF = 64
    LUT_SLIDER_BM64_NW8_BK128 = 65


@dataclasses.dataclass(frozen=True, slots=True)
class W4A8ScheduleSpec:
    """Hardware-calibrated execution schedule for HCU N32 W4A8 kernels."""

    schedule_id: W4A8ScheduleId
    name: str
    block_m: int
    block_n: int
    block_k: int
    n_waves: int = 4
    group_n: int = 0
    ctas_per_cu: int = 0
    smem_bytes: int = 16384
    is_persistent: bool = False
    is_split_k: bool = False
    use_stream_weights: bool = False
    split_count: int = 1


W4A8_SCHEDULE_SPECS: dict[W4A8ScheduleId, W4A8ScheduleSpec] = {
    W4A8ScheduleId.AUTO: W4A8ScheduleSpec(
        schedule_id=W4A8ScheduleId.AUTO,
        name="auto",
        block_m=128,
        block_n=256,
        block_k=64,
    ),
    W4A8ScheduleId.SLIDER_BM16_BK128: W4A8ScheduleSpec(
        schedule_id=W4A8ScheduleId.SLIDER_BM16_BK128,
        name="slider_bm16_bk128",
        block_m=16,
        block_n=256,
        block_k=128,
        ctas_per_cu=2,
        smem_bytes=2048,
        is_persistent=True,
        use_stream_weights=True,
    ),
    W4A8ScheduleId.SLIDER_BM32_BK128: W4A8ScheduleSpec(
        schedule_id=W4A8ScheduleId.SLIDER_BM32_BK128,
        name="slider_bm32_bk128",
        block_m=32,
        block_n=256,
        block_k=128,
        ctas_per_cu=2,
        smem_bytes=4096,
        is_persistent=True,
        use_stream_weights=True,
    ),
    W4A8ScheduleId.SLIDER_BM64_8KB: W4A8ScheduleSpec(
        schedule_id=W4A8ScheduleId.SLIDER_BM64_8KB,
        name="slider_bm64_8kb",
        block_m=64,
        block_n=256,
        block_k=64,
        ctas_per_cu=2,
        smem_bytes=8192,
        is_persistent=True,
        use_stream_weights=True,
    ),
    W4A8ScheduleId.SLIDER_ADAPT: W4A8ScheduleSpec(
        schedule_id=W4A8ScheduleId.SLIDER_ADAPT,
        name="slider_adapt",
        block_m=64,
        block_n=256,
        block_k=64,
        ctas_per_cu=3,
        smem_bytes=16384,
        is_persistent=True,
    ),
    W4A8ScheduleId.MASKED_SPLITK4_N32: W4A8ScheduleSpec(
        schedule_id=W4A8ScheduleId.MASKED_SPLITK4_N32,
        name="masked_splitk4_n32",
        block_m=16,
        block_n=32,
        block_k=64,
        ctas_per_cu=2,
        smem_bytes=8192,
        is_persistent=True,
        use_stream_weights=True,
    ),
    W4A8ScheduleId.DENSE_SPLITK4_N32: W4A8ScheduleSpec(
        schedule_id=W4A8ScheduleId.DENSE_SPLITK4_N32,
        name="dense_splitk4_n32",
        block_m=16,
        block_n=32,
        block_k=64,
        ctas_per_cu=0,
        smem_bytes=8192,
        is_split_k=True,
        use_stream_weights=True,
    ),
    W4A8ScheduleId.SLIDER_BM16_BN128_BK128: W4A8ScheduleSpec(
        schedule_id=W4A8ScheduleId.SLIDER_BM16_BN128_BK128,
        name="slider_bm16_bn128_bk128",
        block_m=16,
        block_n=128,
        block_k=128,
        n_waves=4,
        ctas_per_cu=3,
        smem_bytes=2048,
        is_persistent=True,
        use_stream_weights=True,
    ),
    W4A8ScheduleId.SLIDER_BM32_BN128_BK128: W4A8ScheduleSpec(
        schedule_id=W4A8ScheduleId.SLIDER_BM32_BN128_BK128,
        name="slider_bm32_bn128_bk128",
        block_m=32,
        block_n=128,
        block_k=128,
        n_waves=4,
        ctas_per_cu=3,
        smem_bytes=4096,
        is_persistent=True,
        use_stream_weights=True,
    ),
    W4A8ScheduleId.STATIC_BM128_NW4_GN0: W4A8ScheduleSpec(
        schedule_id=W4A8ScheduleId.STATIC_BM128_NW4_GN0,
        name="static_bm128_nw4_gn0",
        block_m=128,
        block_n=256,
        block_k=64,
        n_waves=4,
        group_n=0,
    ),
    W4A8ScheduleId.STATIC_BM128_NW4_GN1: W4A8ScheduleSpec(
        schedule_id=W4A8ScheduleId.STATIC_BM128_NW4_GN1,
        name="static_bm128_nw4_gn1",
        block_m=128,
        block_n=256,
        block_k=64,
        n_waves=4,
        group_n=1,
    ),
    W4A8ScheduleId.STATIC_BM128_NW4_GN2: W4A8ScheduleSpec(
        schedule_id=W4A8ScheduleId.STATIC_BM128_NW4_GN2,
        name="static_bm128_nw4_gn2",
        block_m=128,
        block_n=256,
        block_k=64,
        n_waves=4,
        group_n=2,
    ),
    W4A8ScheduleId.STATIC_BM128_NW4_GN2_STREAM: W4A8ScheduleSpec(
        schedule_id=W4A8ScheduleId.STATIC_BM128_NW4_GN2_STREAM,
        name="static_bm128_nw4_gn2_stream",
        block_m=128,
        block_n=256,
        block_k=64,
        n_waves=4,
        group_n=2,
        use_stream_weights=True,
    ),
    W4A8ScheduleId.STATIC_BM128_NW8_GN1_STREAM: W4A8ScheduleSpec(
        schedule_id=W4A8ScheduleId.STATIC_BM128_NW8_GN1_STREAM,
        name="static_bm128_nw8_gn1_stream",
        block_m=128,
        block_n=512,
        block_k=64,
        n_waves=8,
        group_n=1,
        use_stream_weights=True,
    ),
    W4A8ScheduleId.STATIC_BM128_NW8_GN1: W4A8ScheduleSpec(
        schedule_id=W4A8ScheduleId.STATIC_BM128_NW8_GN1,
        name="static_bm128_nw8_gn1",
        block_m=128,
        block_n=512,
        block_k=64,
        n_waves=8,
        group_n=2,
    ),
    W4A8ScheduleId.SLIDER_BM128_NW4_GN2: W4A8ScheduleSpec(
        schedule_id=W4A8ScheduleId.SLIDER_BM128_NW4_GN2,
        name="slider_bm128_nw4_gn2",
        block_m=128,
        block_n=256,
        block_k=64,
        n_waves=4,
        group_n=2,
        ctas_per_cu=3,
        is_persistent=True,
    ),
    W4A8ScheduleId.SLIDER_BM128_NW8_GN2: W4A8ScheduleSpec(
        schedule_id=W4A8ScheduleId.SLIDER_BM128_NW8_GN2,
        name="slider_bm128_nw8_gn2",
        block_m=128,
        block_n=512,
        block_k=64,
        n_waves=8,
        group_n=2,
        ctas_per_cu=1,
        is_persistent=True,
    ),
    W4A8ScheduleId.STATIC_BM128_NW4_GN4: W4A8ScheduleSpec(
        schedule_id=W4A8ScheduleId.STATIC_BM128_NW4_GN4,
        name="static_bm128_nw4_gn4",
        block_m=128,
        block_n=256,
        block_k=64,
        n_waves=4,
        group_n=4,
    ),
    W4A8ScheduleId.STATIC_BM256_2X4_GN4: W4A8ScheduleSpec(
        schedule_id=W4A8ScheduleId.STATIC_BM256_2X4_GN4,
        name="static_bm256_2x4_gn4",
        block_m=256,
        block_n=256,
        block_k=64,
        n_waves=8,
        group_n=4,
        smem_bytes=32768,
    ),
    W4A8ScheduleId.SLIDER_BM256_2X4_GN4: W4A8ScheduleSpec(
        schedule_id=W4A8ScheduleId.SLIDER_BM256_2X4_GN4,
        name="slider_bm256_2x4_gn4",
        block_m=256,
        block_n=256,
        block_k=64,
        n_waves=8,
        group_n=4,
        ctas_per_cu=1,
        smem_bytes=32768,
        is_persistent=True,
    ),
    W4A8ScheduleId.STATIC_BM256_2X4_GN0: W4A8ScheduleSpec(
        schedule_id=W4A8ScheduleId.STATIC_BM256_2X4_GN0,
        name="static_bm256_2x4_gn0",
        block_m=256,
        block_n=256,
        block_k=64,
        n_waves=8,
        group_n=0,
        smem_bytes=32768,
    ),
    W4A8ScheduleId.STATIC_BM128_NW8_GN0: W4A8ScheduleSpec(
        schedule_id=W4A8ScheduleId.STATIC_BM128_NW8_GN0,
        name="static_bm128_nw8_gn0",
        block_m=128,
        block_n=512,
        block_k=64,
        n_waves=8,
        group_n=0,
        smem_bytes=16384,
    ),
    W4A8ScheduleId.W8_PROJECT: W4A8ScheduleSpec(
        W4A8ScheduleId.W8_PROJECT, "w8_project", 128, 256, 64, group_n=8, use_stream_weights=True,
    ),
    W4A8ScheduleId.W8_PROJECT_SPLITK: W4A8ScheduleSpec(
        W4A8ScheduleId.W8_PROJECT_SPLITK, "w8_project_splitk", 48, 32, 64, smem_bytes=18432, is_split_k=True,
    ),
    W4A8ScheduleId.W8_PROJECT_NARROW: W4A8ScheduleSpec(
        W4A8ScheduleId.W8_PROJECT_NARROW, "w8_project_narrow", 128, 128, 64, use_stream_weights=True,
    ),
    W4A8ScheduleId.W8_PROJECT_ROWS: W4A8ScheduleSpec(
        W4A8ScheduleId.W8_PROJECT_ROWS, "w8_project_rows", 16, 128, 64, smem_bytes=2048, use_stream_weights=True,
    ),
    W4A8ScheduleId.W8_PROJECT_WIDE: W4A8ScheduleSpec(
        W4A8ScheduleId.W8_PROJECT_WIDE, "w8_project_wide", 128, 512, 64, n_waves=8,
    ),
    W4A8ScheduleId.W8_PROJECT_PERSISTENT: W4A8ScheduleSpec(
        W4A8ScheduleId.W8_PROJECT_PERSISTENT, "w8_project_persistent", 128, 512, 64,
        n_waves=8, group_n=2, ctas_per_cu=2, is_persistent=True,
    ),
    W4A8ScheduleId.W8_PROJECT_VOCAB: W4A8ScheduleSpec(
        W4A8ScheduleId.W8_PROJECT_VOCAB, "w8_project_vocab", 128, 256, 64, group_n=4, use_stream_weights=True,
    ),
    W4A8ScheduleId.W8_PROJECT_SHORT_K: W4A8ScheduleSpec(
        W4A8ScheduleId.W8_PROJECT_SHORT_K, "w8_project_short_k", 16, 32, 64, n_waves=1, smem_bytes=0,
    ),
    W4A8ScheduleId.STATIC_BM128_NW8_GN2: W4A8ScheduleSpec(
        schedule_id=W4A8ScheduleId.STATIC_BM128_NW8_GN2,
        name="static_bm128_nw8_gn2",
        block_m=128,
        block_n=512,
        block_k=64,
        n_waves=8,
        group_n=2,
        smem_bytes=16384,
    ),
    W4A8ScheduleId.STATIC_BM128_NW8_BK128_GN0: W4A8ScheduleSpec(
        schedule_id=W4A8ScheduleId.STATIC_BM128_NW8_BK128_GN0,
        name="static_bm128_nw8_bk128_gn0",
        block_m=128,
        block_n=512,
        block_k=128,
        n_waves=8,
        group_n=0,
        smem_bytes=32768,
    ),
    W4A8ScheduleId.STATIC_BM128_NW8_BK128_GN2: W4A8ScheduleSpec(
        schedule_id=W4A8ScheduleId.STATIC_BM128_NW8_BK128_GN2,
        name="static_bm128_nw8_bk128_gn2",
        block_m=128,
        block_n=512,
        block_k=128,
        n_waves=8,
        group_n=2,
        smem_bytes=32768,
    ),
    W4A8ScheduleId.W8_PROJECT_GEMV: W4A8ScheduleSpec(
        W4A8ScheduleId.W8_PROJECT_GEMV, "w8_project_gemv", 2, 256, 64, n_waves=8, smem_bytes=0,
    ),
    W4A8ScheduleId.INDEXED_SLIDER_NW4: W4A8ScheduleSpec(
        schedule_id=W4A8ScheduleId.INDEXED_SLIDER_NW4,
        name="indexed_slider_nw4",
        block_m=64,
        block_n=256,
        block_k=64,
        n_waves=4,
        ctas_per_cu=3,
        is_persistent=True,
    ),
}


# Each entry is a tuple of (max_m_per_expert_inclusive, schedule_id, ctas_per_cu).
# Empirically calibrated on gfx936 (80 CUs, 8 MB L2, 64 KB LDS).
W4A8PolicyBuckets = tuple[tuple[int, W4A8ScheduleId, int], ...]
_INF_M = 1 << 30

GFX936_W4A8_CONTIGUOUS_TABLE: dict[tuple[int, int, int], W4A8PolicyBuckets] = {
    (64, 4096, 4096): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 2),
        (28, W4A8ScheduleId.SLIDER_BM32_BK128, 2),
        (64, W4A8ScheduleId.SLIDER_BM64_8KB, 2),
        (104, W4A8ScheduleId.SLIDER_BM64_8KB, 4),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (64, 4096, 2048): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 2),
        (28, W4A8ScheduleId.SLIDER_BM32_BK128, 2),
        (64, W4A8ScheduleId.SLIDER_BM64_8KB, 2),
        (104, W4A8ScheduleId.SLIDER_BM64_8KB, 4),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (32, 4096, 4096): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 2),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 2),
        (64, W4A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
        (192, W4A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (64, 7168, 2048): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 2),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 2),
        (64, W4A8ScheduleId.SLIDER_BM64_8KB, 2),
        (160, W4A8ScheduleId.STATIC_BM128_NW4_GN2_STREAM, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
    ),
    (64, 2048, 7168): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 2),
        (64, W4A8ScheduleId.SLIDER_BM32_BK128, 3),
        (160, W4A8ScheduleId.SLIDER_BM128_NW4_GN2, 4),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
    ),
    (8, 14336, 4096): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 2),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 2),
        (64, W4A8ScheduleId.SLIDER_BM64_8KB, 2),
        (160, W4A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (8, 4096, 14336): (
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 2),
        (64, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
    ),
    (48, 4608, 5120): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 2),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 2),
        (128, W4A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
    ),
    (48, 5120, 2304): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 2),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 2),
        (128, W4A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (512, W4A8ScheduleId.STATIC_BM128_NW8_GN0, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (16, 4608, 5120): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 2),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 2),
        (128, W4A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW8_GN0, 0),
    ),
    (16, 5120, 2304): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 2),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 2),
        (128, W4A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (512, W4A8ScheduleId.STATIC_BM128_NW8_GN0, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (24, 4608, 5120): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 2),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 2),
        (128, W4A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
    ),
    (24, 5120, 2304): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 2),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 2),
        (128, W4A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (512, W4A8ScheduleId.STATIC_BM128_NW8_GN0, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (8, 4608, 5120): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 2),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 2),
        (128, W4A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW8_GN0, 0),
    ),
    (8, 5120, 2304): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 2),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 2),
        (128, W4A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (512, W4A8ScheduleId.STATIC_BM128_NW8_GN0, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (32, 4096, 6144): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 2),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 2),
        (128, W4A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (512, W4A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW8_GN0, 0),
    ),
    (32, 6144, 2048): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 2),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 2),
        (128, W4A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
}

_GFX936_W4A8_MASKED_BUCKETS: W4A8PolicyBuckets = (
    (32, W4A8ScheduleId.MASKED_SPLITK4_N32, 2),
    (64, W4A8ScheduleId.SLIDER_BM64_8KB, 2),
    (_INF_M, W4A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
)

GFX936_W4A8_MASKED_TABLE: dict[tuple[int, int, int], W4A8PolicyBuckets] = {
    **{(e, 4096, 4096): _GFX936_W4A8_MASKED_BUCKETS for e in (18, 32, 36, 64, 72, 128, 144)},
    **{(e, 4096, 2048): _GFX936_W4A8_MASKED_BUCKETS for e in (18, 32, 36, 64, 72, 128, 144)},
    **{(e, 4608, 5120): _GFX936_W4A8_MASKED_BUCKETS for e in (8, 16, 24, 32, 48, 64, 96, 192)},
    **{(e, 5120, 2304): _GFX936_W4A8_MASKED_BUCKETS for e in (8, 16, 24, 32, 48, 64, 96, 192)},
    **{(e, 4096, 6144): _GFX936_W4A8_MASKED_BUCKETS for e in (16, 32, 64)},
    **{(e, 6144, 2048): _GFX936_W4A8_MASKED_BUCKETS for e in (16, 32, 64)},
    **{(e, 2048, 6144): _GFX936_W4A8_MASKED_BUCKETS for e in (16, 32, 64)},
    **{(e, 6144, 1024): _GFX936_W4A8_MASKED_BUCKETS for e in (16, 32, 64)},
}

GFX936_W4A8_DENSE_TABLE: dict[tuple[int, int], W4A8PolicyBuckets] = {
    (4096, 4096): (
        (128, W4A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (512, W4A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
        (1024, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (2048, W4A8ScheduleId.STATIC_BM256_2X4_GN0, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (4096, 2048): (
        (128, W4A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (512, W4A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (14336, 4096): (
        (16, W4A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (128, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (1024, W4A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
        (2048, W4A8ScheduleId.STATIC_BM128_NW4_GN2, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (4096, 14336): (
        (32, W4A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (128, W4A8ScheduleId.SLIDER_BM32_BK128, 2),
        (512, W4A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
        (2048, W4A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM256_2X4_GN0, 0),
    ),
    (7168, 2048): (
        (64, W4A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (256, W4A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
        (2048, W4A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (2048, 7168): (
        (128, W4A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (1024, W4A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
        (2048, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (4096, W4A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (4608, 5120): (
        (64, W4A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (5120, 2304): (
        (64, W4A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (4096, 6144): (
        (64, W4A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (6144, 2048): (
        (64, W4A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (24576, 6144): (
        (64, W4A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (2048, W4A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW8_GN0, 0),
    ),
    (6144, 12288): (
        (64, W4A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
    ),
}

GFX936_W4A8_INDEXED_TABLE: dict[tuple[int, int, int], W4A8PolicyBuckets] = {
    (64, 4096, 4096): ((_INF_M, W4A8ScheduleId.INDEXED_SLIDER_NW4, 3),),
    (64, 4096, 2048): ((_INF_M, W4A8ScheduleId.INDEXED_SLIDER_NW4, 3),),
    (64, 7168, 2048): ((_INF_M, W4A8ScheduleId.INDEXED_SLIDER_NW4, 3),),
    (64, 2048, 7168): ((_INF_M, W4A8ScheduleId.INDEXED_SLIDER_NW4, 3),),
}


# 64-CU W4A8 policy tables for gfx938 (64 CUs, 32 MB L2, 64 KB LDS).
GFX938_W4A8_CONTIGUOUS_TABLE: dict[tuple[int, int, int], W4A8PolicyBuckets] = {
    (64, 4096, 4096): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 2),
        (28, W4A8ScheduleId.SLIDER_BM32_BK128, 2),
        (64, W4A8ScheduleId.SLIDER_BM64_8KB, 2),
        (128, W4A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (320, W4A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (64, 4096, 2048): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 2),
        (28, W4A8ScheduleId.SLIDER_BM32_BK128, 2),
        (64, W4A8ScheduleId.SLIDER_BM64_8KB, 2),
        (128, W4A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
    ),
    (32, 4096, 4096): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 2),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 2),
        (64, W4A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
        (192, W4A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (64, 7168, 2048): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 2),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 2),
        (64, W4A8ScheduleId.SLIDER_BM64_8KB, 2),
        (160, W4A8ScheduleId.STATIC_BM128_NW4_GN2_STREAM, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
    ),
    (64, 2048, 7168): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 2),
        (64, W4A8ScheduleId.SLIDER_BM32_BK128, 3),
        (160, W4A8ScheduleId.SLIDER_BM128_NW4_GN2, 4),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
    ),
    (8, 14336, 4096): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 2),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 2),
        (64, W4A8ScheduleId.SLIDER_BM64_8KB, 2),
        (160, W4A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (8, 4096, 14336): (
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 2),
        (64, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
    ),
    (48, 4608, 5120): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 4),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W4A8ScheduleId.SLIDER_BM64_8KB, 2),
        (128, W4A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (48, 5120, 2304): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 4),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W4A8ScheduleId.SLIDER_BM64_8KB, 2),
        (128, W4A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (16, 4608, 5120): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 4),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W4A8ScheduleId.SLIDER_BM64_8KB, 2),
        (128, W4A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (16, 5120, 2304): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 4),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W4A8ScheduleId.SLIDER_BM64_8KB, 2),
        (128, W4A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (32, 4096, 6144): (
        (24, W4A8ScheduleId.SLIDER_BM32_BK128, 4),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (32, 6144, 2048): (
        (24, W4A8ScheduleId.SLIDER_BM32_BK128, 4),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (36, 6144, 7168): (
        (16, W4A8ScheduleId.SLIDER_BM16_BN128_BK128, 6),
        (32, W4A8ScheduleId.SLIDER_BM64_8KB, 4),
        (64, W4A8ScheduleId.STATIC_BM128_NW8_GN1_STREAM, 0),
        (200, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (364, W4A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
        (1920, W4A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW8_GN0, 0),
    ),
    (36, 7168, 3072): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 4),
        (24, W4A8ScheduleId.SLIDER_BM32_BK128, 4),
        (32, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (64, W4A8ScheduleId.STATIC_BM128_NW8_GN1_STREAM, 0),
        (128, W4A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
        (1920, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (72, 6144, 7168): (
        (32, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (64, W4A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
        (200, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (256, W4A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
        (1920, W4A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW8_GN0, 0),
    ),
    (72, 7168, 3072): (
        (32, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (64, W4A8ScheduleId.STATIC_BM128_NW8_GN1_STREAM, 0),
        (1920, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW8_GN0, 0),
    ),
    (18, 6144, 7168): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 4),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 4),
        (64, W4A8ScheduleId.SLIDER_BM64_8KB, 4),
        (128, W4A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
        (728, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
    ),
    (18, 7168, 3072): (
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 4),
        (64, W4A8ScheduleId.STATIC_BM128_NW8_GN1_STREAM, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    # Step3.5 gfx938 (64 CU) W4A8 MoE prefill (DP8 EP8, E_local=44).
    (44, 3072, 4096): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 4),
        (64, W4A8ScheduleId.SLIDER_BM64_8KB, 3),
        (512, W4A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (44, 4096, 1536): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 4),
        (64, W4A8ScheduleId.SLIDER_BM64_8KB, 3),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
}

GFX938_W4A8_MASKED_TABLE: dict[tuple[int, int, int], W4A8PolicyBuckets] = {
    (64, 4096, 4096): (
        (16, W4A8ScheduleId.MASKED_SPLITK4_N32, 0),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 2),
        (128, W4A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (64, 4096, 2048): (
        (16, W4A8ScheduleId.MASKED_SPLITK4_N32, 0),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 2),
        (128, W4A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (32, 4096, 4096): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 4),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 4),
        (64, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (48, 4608, 5120): (
        (1, W4A8ScheduleId.SLIDER_BM16_BK128, 6),
        (16, W4A8ScheduleId.SLIDER_BM16_BN128_BK128, 6),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 4),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (48, 5120, 2304): (
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 6),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 4),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (16, 4608, 5120): (
        (1, W4A8ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 6),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 4),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (16, 5120, 2304): (
        (1, W4A8ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 6),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 4),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (32, 4096, 6144): (
        (4, W4A8ScheduleId.MASKED_SPLITK4_N32, 6),
        (16, W4A8ScheduleId.MASKED_SPLITK4_N32, 4),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 4),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (32, 6144, 2048): (
        (1, W4A8ScheduleId.MASKED_SPLITK4_N32, 4),
        (4, W4A8ScheduleId.SLIDER_BM16_BN128_BK128, 6),
        (16, W4A8ScheduleId.MASKED_SPLITK4_N32, 4),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 4),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (36, 6144, 7168): (
        (4, W4A8ScheduleId.SLIDER_BM16_BN128_BK128, 6),
        (16, W4A8ScheduleId.SLIDER_BM32_BK128, 4),
        (32, W4A8ScheduleId.SLIDER_BM64_8KB, 4),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
    ),
    (36, 7168, 3072): (
        (4, W4A8ScheduleId.SLIDER_BM16_BN128_BK128, 6),
        (16, W4A8ScheduleId.SLIDER_BM32_BK128, 4),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 3),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
    ),
    (18, 6144, 7168): (
        (16, W4A8ScheduleId.MASKED_SPLITK4_N32, 4),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 4),
        (_INF_M, W4A8ScheduleId.SLIDER_BM64_8KB, 4),
    ),
    (18, 7168, 3072): (
        (4, W4A8ScheduleId.SLIDER_BM16_BN128_BK128, 6),
        (16, W4A8ScheduleId.SLIDER_BM32_BK128, 6),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 4),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
    ),
    (9, 6144, 7168): (
        (16, W4A8ScheduleId.MASKED_SPLITK4_N32, 4),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 6),
        (_INF_M, W4A8ScheduleId.SLIDER_BM64_8KB, 6),
    ),
    (9, 7168, 3072): (
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 6),
        (_INF_M, W4A8ScheduleId.SLIDER_BM64_8KB, 6),
    ),
    # Step3.5 gfx938 (64 CU) W4A8 MoE decode (EP8/EP16/EP32 -> E_local=44/22/11).
    (44, 3072, 4096): (
        (16, W4A8ScheduleId.MASKED_SPLITK4_N32, 4),
        (_INF_M, W4A8ScheduleId.SLIDER_BM32_BK128, 3),
    ),
    (44, 4096, 1536): (
        (1, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (2, W4A8ScheduleId.SLIDER_BM16_BK128, 3),
        (16, W4A8ScheduleId.MASKED_SPLITK4_N32, 4),
        (_INF_M, W4A8ScheduleId.SLIDER_BM32_BK128, 4),
    ),
    (22, 3072, 4096): (
        (16, W4A8ScheduleId.MASKED_SPLITK4_N32, 4),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 3),
        (_INF_M, W4A8ScheduleId.SLIDER_BM64_8KB, 4),
    ),
    (22, 4096, 1536): (
        (1, W4A8ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (16, W4A8ScheduleId.SLIDER_BM16_BK128, 3),
        (32, W4A8ScheduleId.SLIDER_BM32_BK128, 4),
        (_INF_M, W4A8ScheduleId.SLIDER_BM64_8KB, 4),
    ),
    (11, 3072, 4096): (
        (1, W4A8ScheduleId.MASKED_SPLITK4_N32, 4),
        (32, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (_INF_M, W4A8ScheduleId.SLIDER_BM32_BK128, 4),
    ),
    (11, 4096, 1536): (
        (1, W4A8ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (32, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (64, W4A8ScheduleId.SLIDER_BM32_BK128, 4),
        (_INF_M, W4A8ScheduleId.SLIDER_BM128_NW4_GN2, 4),
    ),
}

GFX938_W4A8_DENSE_TABLE: dict[tuple[int, int], W4A8PolicyBuckets] = {
    (4096, 4096): (
        (128, W4A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (512, W4A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
        (1024, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (2048, W4A8ScheduleId.STATIC_BM256_2X4_GN0, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (4096, 2048): (
        (128, W4A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (512, W4A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (14336, 4096): (
        (16, W4A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (128, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (1024, W4A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
        (2048, W4A8ScheduleId.STATIC_BM128_NW4_GN2, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (4096, 14336): (
        (32, W4A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (128, W4A8ScheduleId.SLIDER_BM32_BK128, 2),
        (512, W4A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
        (2048, W4A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM256_2X4_GN0, 0),
    ),
    (7168, 2048): (
        (64, W4A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (256, W4A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
        (2048, W4A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (2048, 7168): (
        (128, W4A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (1024, W4A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
        (2048, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (4096, W4A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (4608, 5120): (
        (64, W4A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (5120, 2304): (
        (64, W4A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (4096, 6144): (
        (64, W4A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (6144, 2048): (
        (64, W4A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (24576, 6144): (
        (64, W4A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (6144, 12288): (
        (64, W4A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (_INF_M, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
}

GFX938_W4A8_INDEXED_TABLE: dict[tuple[int, int, int], W4A8PolicyBuckets] = {
    (64, 4096, 4096): ((_INF_M, W4A8ScheduleId.INDEXED_SLIDER_NW4, 3),),
    (64, 4096, 2048): ((_INF_M, W4A8ScheduleId.INDEXED_SLIDER_NW4, 3),),
    (64, 7168, 2048): ((_INF_M, W4A8ScheduleId.INDEXED_SLIDER_NW4, 3),),
    (64, 2048, 7168): ((_INF_M, W4A8ScheduleId.INDEXED_SLIDER_NW4, 3),),
}

W8A8ScheduleId = W4A8ScheduleId
W8A8ScheduleSpec = W4A8ScheduleSpec
W8A8_SCHEDULE_SPECS = W4A8_SCHEDULE_SPECS.copy()
W8A8PolicyBuckets = W4A8PolicyBuckets

# Dual-arch W8A8/W4A8 pipelined dense decode schedules (M <= 64).
# Tuple: (N32 panels per wave, waves per CTA, cross-CTA K partitions).
GFX938_W8A8_DENSE_SCHEDULES = {
    W8A8ScheduleId.W8_DENSE_N32_W1: (1, 1, 1),
    W8A8ScheduleId.W8_DENSE_N32_W2: (1, 2, 1),
    W8A8ScheduleId.W8_DENSE_N32_W4: (1, 4, 1),
    W8A8ScheduleId.W8_DENSE_N32_W8: (1, 8, 1),
    W8A8ScheduleId.W8_DENSE_N64_W1: (2, 1, 1),
    W8A8ScheduleId.W8_DENSE_N64_W2: (2, 2, 1),
    W8A8ScheduleId.W8_DENSE_N64_W4: (2, 4, 1),
    W8A8ScheduleId.W8_DENSE_N32_W2_S4: (1, 2, 4),
    W8A8ScheduleId.W8_DENSE_N32_W4_S7: (1, 4, 7),
    W8A8ScheduleId.W8_DENSE_N32_W2_S7: (1, 2, 7),
    W8A8ScheduleId.W8_DENSE_N32_W2_S8: (1, 2, 8),
    W8A8ScheduleId.W8_DENSE_N128: (1, 4, 1),
    W8A8ScheduleId.W8_DENSE_N256: (2, 4, 1),
    W8A8ScheduleId.W8_DENSE_N128_S4: (1, 4, 4),
    W8A8ScheduleId.W8_DENSE_N128_S8: (1, 4, 8),
    W8A8ScheduleId.W8_DENSE_N32_W2_S2: (1, 2, 2),
    W8A8ScheduleId.W8_DENSE_N128_S2: (1, 4, 2),
}
_DENSE_LDS_A_SCHEDULES = frozenset({
    W8A8ScheduleId.W8_DENSE_N128,
    W8A8ScheduleId.W8_DENSE_N256,
    W8A8ScheduleId.W8_DENSE_N128_S4,
    W8A8ScheduleId.W8_DENSE_N128_S8,
    W8A8ScheduleId.W8_DENSE_N128_S2,
})
for _schedule, (_panels, _waves, _splits) in GFX938_W8A8_DENSE_SCHEDULES.items():
    # LDS-A waves span N. All other multi-wave CTAs reduce along K.
    _share_a = _schedule in _DENSE_LDS_A_SCHEDULES
    _block_n = 32 * _panels * (_waves if _share_a else 1)
    _dense_spec = W8A8ScheduleSpec(
        _schedule, _schedule.name.lower(), 16, _block_n, 64,
        n_waves=_waves,
        smem_bytes=2048 if _share_a else 2048 * _panels * (_waves - 1),
        is_split_k=(_waves > 1 and not _share_a) or _splits > 1,
        use_stream_weights=True,
        split_count=_splits,
    )
    W8A8_SCHEDULE_SPECS[_schedule] = _dense_spec
    W4A8_SCHEDULE_SPECS[_schedule] = _dense_spec

for _schedule, _bm, _smem in (
    (W8A8ScheduleId.W8_DENSE_PREFILL_BM64_BN128, 64, 8192),
    (W8A8ScheduleId.W8_DENSE_PREFILL_BM128_BN128, 128, 16384),
):
    _prefill_spec = W8A8ScheduleSpec(
        _schedule, _schedule.name.lower(), _bm, 128, 64,
        n_waves=4, smem_bytes=_smem, use_stream_weights=True,
    )
    W8A8_SCHEDULE_SPECS[_schedule] = _prefill_spec
    W4A8_SCHEDULE_SPECS[_schedule] = _prefill_spec

# Per-rank (N, K) of gfx936 INT8 projections. M is the runtime token count.
_GFX936_W8_PROJECTIONS = frozenset({
    (1280, 4096), (512, 4096), (1792, 4096), (32768, 1280), (4096, 8192),
    (20480, 6144), (16384, 4096), (131072, 4096), (28672, 4096), (4096, 14336),
    (4096, 4096), (4096, 2048),
})

# DeepSeek V4.1 Flash. Only these dense shapes need the non-BN256 layout exception.
_GFX936_W8_PARTIAL_N = frozenset({(16160, 5120), (16160, 256), (128, 512)})
_GFX936_W8_FLASH = _GFX936_W8_PARTIAL_N | {
    (1280, 5120), (512, 5120), (1792, 5120), (5120, 8192), (4608, 5120),
    (2304, 5120), (5120, 2304), (25600, 6144), (4096, 1280),
}
_GFX936_W8_DENSE = _GFX936_W8_PROJECTIONS | _GFX936_W8_FLASH


def _gfx938_w8_dense_schedule(
    m: int, n: int, k: int, *, is_fp8: bool = False, bf16_output: bool = True,
) -> W8A8ScheduleId:
    """Fallback for unmeasured dense decode shapes on a 64-CU gfx938."""
    if m > 48:
        if n <= 10240 and k >= 4096:
            return W8A8ScheduleId.W8_DENSE_N128_S4
        if n >= 16384:
            return W8A8ScheduleId.W8_DENSE_N128
        return W8A8ScheduleId.W8_DENSE_N128_S2 if bf16_output else W8A8ScheduleId.W8_DENSE_N128
    if k <= 1536:
        if n >= 32768:
            sched = W8A8ScheduleId.W8_DENSE_N128 if m > 24 else W8A8ScheduleId.W8_DENSE_N64_W1
        else:
            sched = W8A8ScheduleId.W8_DENSE_N32_W4 if m <= 16 else W8A8ScheduleId.W8_DENSE_N32_W2
    elif n <= 352 and k >= 4096:
        sched = W8A8ScheduleId.W8_DENSE_N32_W4_S7
    elif n <= 3072:
        if k >= 4096 and m > 24:
            sched = W8A8ScheduleId.W8_DENSE_N128_S8 if n >= 1536 else W8A8ScheduleId.W8_DENSE_N32_W2_S7
        elif n <= 1024 and k >= 4096:
            sched = W8A8ScheduleId.W8_DENSE_N32_W2_S4
        else:
            sched = W8A8ScheduleId.W8_DENSE_N32_W8 if k >= 4096 else W8A8ScheduleId.W8_DENSE_N32_W4
    elif n >= 16384:
        if n >= 40960:
            sched = W8A8ScheduleId.W8_DENSE_N256
        else:
            sched = W8A8ScheduleId.W8_DENSE_N128 if m > 32 else W8A8ScheduleId.W8_DENSE_N64_W1
    elif n <= 10240 and k >= 4096 and (m > 32 or (m > 16 and k >= 7168)):
        sched = W8A8ScheduleId.W8_DENSE_N128_S4
    elif m > 16 or n > 9216:
        sched = W8A8ScheduleId.W8_DENSE_N64_W4 if k >= 4096 else W8A8ScheduleId.W8_DENSE_N64_W2
    else:
        sched = W8A8ScheduleId.W8_DENSE_N32_W4

    # Project onto exact instantiated tiers for FP16 output or FP8 E4M3.
    if not bf16_output:
        fp16_map = {
            W8A8ScheduleId.W8_DENSE_N32_W1: W8A8ScheduleId.W8_DENSE_N32_W2,
            W8A8ScheduleId.W8_DENSE_N32_W8: W8A8ScheduleId.W8_DENSE_N32_W4,
            W8A8ScheduleId.W8_DENSE_N64_W2: W8A8ScheduleId.W8_DENSE_N64_W4,
            W8A8ScheduleId.W8_DENSE_N32_W4_S7: W8A8ScheduleId.W8_DENSE_N32_W2_S4,
            W8A8ScheduleId.W8_DENSE_N32_W2_S7: W8A8ScheduleId.W8_DENSE_N32_W2_S4,
            W8A8ScheduleId.W8_DENSE_N32_W2_S8: W8A8ScheduleId.W8_DENSE_N32_W2_S4,
            W8A8ScheduleId.W8_DENSE_N256: W8A8ScheduleId.W8_DENSE_N128,
            W8A8ScheduleId.W8_DENSE_N128_S8: W8A8ScheduleId.W8_DENSE_N128_S4,
        }
        return fp16_map.get(sched, sched)
    if is_fp8:
        fp8_map = {
            W8A8ScheduleId.W8_DENSE_N32_W1: W8A8ScheduleId.W8_DENSE_N32_W2,
            W8A8ScheduleId.W8_DENSE_N64_W2: W8A8ScheduleId.W8_DENSE_N64_W4,
            W8A8ScheduleId.W8_DENSE_N32_W2_S7: W8A8ScheduleId.W8_DENSE_N32_W4_S7,
            W8A8ScheduleId.W8_DENSE_N128_S8: W8A8ScheduleId.W8_DENSE_N128_S4,
        }
        return fp8_map.get(sched, sched)
    return sched


def _gfx936_w8_dense_schedule(m: int, n: int, k: int, *, bf16_output: bool = True) -> W8A8ScheduleId:
    """Calibrated dense decode selector for 80-CU gfx936 INT8 (M <= 64)."""
    if m > 48:
        if n <= 10240 and k >= 4096:
            return W8A8ScheduleId.W8_DENSE_N128_S4
        if n >= 16384:
            return W8A8ScheduleId.W8_DENSE_N128
        return W8A8ScheduleId.W8_DENSE_N128_S2 if bf16_output else W8A8ScheduleId.W8_DENSE_N128
    if k < 4096:
        if n >= 16384:
            return W8A8ScheduleId.W8_DENSE_N128 if m > 16 else W8A8ScheduleId.W8_DENSE_N64_W1
        return W8A8ScheduleId.W8_DENSE_N32_W4 if m <= 16 else W8A8ScheduleId.W8_DENSE_N128
    if n <= 512:
        return W8A8ScheduleId.W8_DENSE_N32_W2_S8 if bf16_output else W8A8ScheduleId.W8_DENSE_N32_W2_S4
    if n <= 2048:
        if m > 32:
            return W8A8ScheduleId.W8_DENSE_N128_S4
        if n <= 1024:
            return W8A8ScheduleId.W8_DENSE_N32_W2_S4
        return W8A8ScheduleId.W8_DENSE_N32_W8 if bf16_output else W8A8ScheduleId.W8_DENSE_N32_W4
    if n >= 16384:
        if m > 16:
            return W8A8ScheduleId.W8_DENSE_N128
        if n >= 40960 and bf16_output:
            return W8A8ScheduleId.W8_DENSE_N256
        return W8A8ScheduleId.W8_DENSE_N64_W1
    if m > 32:
        return W8A8ScheduleId.W8_DENSE_N128_S4
    if m > 16 and n <= 8192:
        return W8A8ScheduleId.W8_DENSE_N128_S2
    return W8A8ScheduleId.W8_DENSE_N32_W4


def _w4a8_dense_schedule(
    arch: str, m: int, n: int, k: int, cus: int, macro_panel: bool,
) -> W4A8ScheduleId:
    """Dual-arch calibrated W4A8 dense schedule (gfx936 80-CU & gfx938 64-CU)."""
    tiles = (n + 31) // 32
    chunks = k // 64
    is_gfx938 = arch == "gfx938"
    if m <= 16:
        if tiles * 4 < cus and chunks >= 64:
            return W4A8ScheduleId.W8_DENSE_N32_W2_S8
        if tiles <= 3 * cus and chunks >= 32:
            return W4A8ScheduleId.W8_DENSE_N32_W8
        if tiles >= 6 * cus and chunks >= 16:
            return W4A8ScheduleId.W8_DENSE_N64_W2
        if chunks <= 4:
            return W4A8ScheduleId.W8_DENSE_N32_W1 if tiles < 2 * cus else W4A8ScheduleId.W8_DENSE_N64_W1
        return W4A8ScheduleId.W8_DENSE_N32_W4
    if m <= 64:
        if tiles * 3 < cus and chunks >= 32:
            return W4A8ScheduleId.W8_DENSE_N32_W2_S8
        if tiles <= cus and chunks >= 32:
            return W4A8ScheduleId.W8_DENSE_N128_S8
        if tiles <= 4 * cus and chunks >= 32:
            return W4A8ScheduleId.W8_DENSE_N128_S4
        if tiles >= 4 * cus:
            return W4A8ScheduleId.W8_DENSE_N128
        return W4A8ScheduleId.W8_DENSE_N32_W4
    if not macro_panel:
        return (
            W4A8ScheduleId.W8_DENSE_PREFILL_BM64_BN128
            if m <= 128 or ((m + 127) // 128) * ((n + 127) // 128) < cus
            else W4A8ScheduleId.W8_DENSE_PREFILL_BM128_BN128
        )
    if m <= 128:
        if not is_gfx938 and n >= 16384:
            return W4A8ScheduleId.STATIC_BM128_NW8_GN1
        return W4A8ScheduleId.W8_DENSE_PREFILL_BM64_BN128
    if m <= 512:
        if not is_gfx938 and n >= 16384:
            return W4A8ScheduleId.STATIC_BM128_NW8_GN1_STREAM
        return W4A8ScheduleId.W8_DENSE_PREFILL_BM128_BN128
    if not is_gfx938:
        if n >= 16384 and k > 4096 and m >= 4096:
            return W4A8ScheduleId.STATIC_BM128_NW8_GN0
        if k >= 8192 and m >= 4096 and n <= 4096:
            return W4A8ScheduleId.STATIC_BM256_2X4_GN0
        if k >= 7168 and n >= 7168:
            return W4A8ScheduleId.STATIC_BM128_NW8_GN1_STREAM
        if n >= 4096:
            return W4A8ScheduleId.STATIC_BM128_NW4_GN4
        return W4A8ScheduleId.W8_DENSE_PREFILL_BM128_BN128
    if k >= 8192 and m >= 4096 and n <= 4096:
        return W4A8ScheduleId.STATIC_BM256_2X4_GN0
    if k >= 7168 and m >= 1024 and n >= 4096:
        return W4A8ScheduleId.STATIC_BM128_NW8_GN1
    if n >= 8192 and m >= 2048:
        return W4A8ScheduleId.STATIC_BM128_NW4_GN4
    return W4A8ScheduleId.STATIC_BM128_NW4_GN0 if n >= 4096 else W4A8ScheduleId.W8_DENSE_PREFILL_BM128_BN128


_W8A8_DENSE_COMMON_LEGACY_IDS = frozenset({
    0, 1, 2, 3, 6, 7, 8,
    10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23, 33, 34, 35,
})
_W8A8_PROJ_LEGACY_IDS = frozenset({24, 25, 26, 27, 28, 29, 31, 32, 36})


def _w8a8_dense_override_legal(
    arch: str, is_fp8: bool, bf16_output: bool, rows: int, n: int, k: int, schedule: int, ctas: int,
) -> tuple[int, int] | None:
    """Validate and normalize a dense W8A8 workload_policy override; return None if illegal."""
    if not (0 <= ctas <= 65535):
        return None
    sid = 17 if schedule == 18 else schedule
    if 40 <= sid <= 58:
        return (sid, ctas) if _w8a8_dense_schedule_legal(arch, is_fp8, bf16_output, rows, sid) else None
    if sid in _W8A8_PROJ_LEGACY_IDS:
        if arch != "gfx936" or is_fp8 or not bf16_output:
            return None
        if sid == 36 and (rows > 2 or (n, k) != (32768, 1280)):
            return None
        if sid == 31 and n != 16160:
            return None
        if sid == 32 and k not in (256, 512):
            return None
        if sid in (28, 29) and n % 512 != 0:
            return None
        if sid == 24 and (n, k) in _GFX936_W8_PARTIAL_N:
            return None
        if (n, k) not in _GFX936_W8_DENSE and not (n % 256 == 0 and k % 256 == 0 and n * k < (1 << 31)):
            return None
        return (sid, ctas)
    if sid in (34, 35) and (arch != "gfx938" or not is_fp8 or k % 128 != 0):
        return None
    if sid in _W8A8_DENSE_COMMON_LEGACY_IDS:
        return (sid, ctas)
    return None


def _w8a8_dense_schedule_legal(
    arch: str, is_fp8: bool, bf16_output: bool, rows: int, schedule: int,
) -> bool:
    """Mirror w8a8_n32.cu dense instantiation tiers so overrides never dispatch uncompiled IDs."""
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


def _n32_schedule_spec(schedule_id: W4A8ScheduleId, m: int, n: int, k: int) -> W4A8ScheduleSpec:
    """Describe the actual launch tile for adaptive N32 dense/projection schedules."""
    spec = W8A8_SCHEDULE_SPECS[schedule_id]
    if schedule_id in GFX938_W8A8_DENSE_SCHEDULES:
        tiles = min(4, max(1, (m + 15) // 16))
        return dataclasses.replace(spec, block_m=16 * tiles, smem_bytes=spec.smem_bytes * tiles)
    if schedule_id == W8A8ScheduleId.W8_PROJECT_SPLITK:
        tiles = max(1, (m + 15) // 16) if m <= 64 else 3
        panels = n // 32
        cus = Gfx936Heuristics.default_cu_count
        power_of_two_k = (k & (k - 1)) == 0
        waves = 4
        if tiles == 1 and n <= 2048:
            waves = 8
        if tiles <= 2 and panels < cus and k >= 2048 and power_of_two_k:
            waves = 8
        if 32 < m <= 64 and panels >= 2 * cus and power_of_two_k:
            waves = 2
        return dataclasses.replace(spec, block_m=16 * tiles, n_waves=waves, smem_bytes=2048 * tiles * (waves - 1))
    if schedule_id == W8A8ScheduleId.W8_PROJECT_VOCAB and k == 256:
        return dataclasses.replace(spec, group_n=(n + 255) // 256, use_stream_weights=False)
    if schedule_id == W8A8ScheduleId.W8_PROJECT_ROWS and n >= 16160:
        return dataclasses.replace(spec, block_m=64, smem_bytes=8192)
    return spec


# 80-CU W8A8 (pure INT8) calibrated strategy tables for gfx936.
GFX936_W8A8_CONTIGUOUS_TABLE: dict[tuple[int, int, int], W8A8PolicyBuckets] = {
    (48, 4608, 5120): (
        (16, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 2),
        (32, W8A8ScheduleId.SLIDER_BM32_BK128, 2),
        (64, W8A8ScheduleId.SLIDER_BM64_8KB, 2),
        (128, W8A8ScheduleId.SLIDER_BM128_NW4_GN2, 2),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
    ),
    (48, 5120, 2304): (
        (16, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 2),
        (32, W8A8ScheduleId.SLIDER_BM32_BK128, 2),
        (64, W8A8ScheduleId.SLIDER_BM64_8KB, 2),
        (128, W8A8ScheduleId.SLIDER_BM128_NW4_GN2, 2),
        (512, W8A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
    ),
    (16, 4608, 5120): (
        (16, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 2),
        (32, W8A8ScheduleId.SLIDER_BM32_BK128, 2),
        (64, W8A8ScheduleId.SLIDER_BM64_8KB, 2),
        (128, W8A8ScheduleId.SLIDER_BM128_NW4_GN2, 2),
        (1024, W8A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW8_GN0, 0),
    ),
    (16, 5120, 2304): (
        (16, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 2),
        (32, W8A8ScheduleId.SLIDER_BM32_BK128, 2),
        (64, W8A8ScheduleId.SLIDER_BM64_8KB, 2),
        (128, W8A8ScheduleId.SLIDER_BM128_NW4_GN2, 2),
        (1024, W8A8ScheduleId.STATIC_BM128_NW4_GN2_STREAM, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (32, 4096, 6144): (
        (16, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 2),
        (32, W8A8ScheduleId.SLIDER_BM32_BK128, 2),
        (64, W8A8ScheduleId.SLIDER_BM64_8KB, 2),
        (_INF_M, W8A8ScheduleId.SLIDER_BM128_NW8_GN2, 2),
    ),
    (32, 6144, 2048): (
        (16, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 2),
        (32, W8A8ScheduleId.SLIDER_BM32_BK128, 2),
        (64, W8A8ScheduleId.SLIDER_BM64_8KB, 2),
        (128, W8A8ScheduleId.SLIDER_BM128_NW4_GN2, 2),
        (1024, W8A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
}

_GFX936_W8A8_MASKED_BUCKETS: W8A8PolicyBuckets = (
    (32, W8A8ScheduleId.MASKED_SPLITK4_N32, 2),
    (64, W8A8ScheduleId.SLIDER_BM64_8KB, 2),
    (_INF_M, W8A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
)

GFX936_W8A8_MASKED_TABLE: dict[tuple[int, int, int], W8A8PolicyBuckets] = {
    **{(e, 4096, 4096): _GFX936_W8A8_MASKED_BUCKETS for e in (18, 32, 36, 64, 72, 128, 144)},
    **{(e, 4096, 2048): _GFX936_W8A8_MASKED_BUCKETS for e in (18, 32, 36, 64, 72, 128, 144)},
    **{(e, 4608, 5120): _GFX936_W8A8_MASKED_BUCKETS for e in (8, 16, 24, 32, 48, 64, 96, 192)},
    **{(e, 5120, 2304): _GFX936_W8A8_MASKED_BUCKETS for e in (8, 16, 24, 32, 48, 64, 96, 192)},
    **{(e, 4096, 6144): _GFX936_W8A8_MASKED_BUCKETS for e in (16, 32, 64)},
    **{(e, 6144, 2048): _GFX936_W8A8_MASKED_BUCKETS for e in (16, 32, 64)},
    **{(e, 2048, 6144): _GFX936_W8A8_MASKED_BUCKETS for e in (16, 32, 64)},
    **{(e, 6144, 1024): _GFX936_W8A8_MASKED_BUCKETS for e in (16, 32, 64)},
}

GFX936_W8A8_DENSE_TABLE: dict[tuple[int, int], W8A8PolicyBuckets] = {
    (32768, 1280): (
        (48, W8A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
        (512, W8A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (28672, 4096): (
        (32, W8A8ScheduleId.SLIDER_BM32_BK128, 2),
        (64, W8A8ScheduleId.SLIDER_BM64_8KB, 2),
        (2048, W8A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (24576, 4096): (
        (32, W8A8ScheduleId.SLIDER_BM32_BK128, 2),
        (64, W8A8ScheduleId.SLIDER_BM64_8KB, 2),
        (2048, W8A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (4096, 14336): (
        (32, W8A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (96, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 3),
        (256, W8A8ScheduleId.SLIDER_BM16_BK128, 2),
        (2048, W8A8ScheduleId.STATIC_BM128_NW8_GN0, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (4096, 12288): (
        (32, W8A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (96, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 3),
        (256, W8A8ScheduleId.SLIDER_BM16_BK128, 2),
        (2048, W8A8ScheduleId.STATIC_BM128_NW8_GN0, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (4096, 4096): (
        (48, W8A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (96, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 3),
        (256, W8A8ScheduleId.SLIDER_BM16_BK128, 2),
        (2048, W8A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (4096, 2048): (
        (48, W8A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (96, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 3),
        (256, W8A8ScheduleId.SLIDER_BM16_BK128, 2),
        (2048, W8A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (4608, 5120): (
        (32, W8A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (64, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 2),
        (4096, W8A8ScheduleId.STATIC_BM128_NW8_GN0, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (5120, 2304): (
        (64, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 3),
        (4096, W8A8ScheduleId.STATIC_BM128_NW8_GN0, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (4096, 6144): (
        (32, W8A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (64, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 2),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW8_GN0, 0),
    ),
    (6144, 2048): (
        (64, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 2),
        (4096, W8A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (24576, 6144): (
        (32, W8A8ScheduleId.SLIDER_BM32_BK128, 2),
        (64, W8A8ScheduleId.SLIDER_BM64_8KB, 2),
        (4096, W8A8ScheduleId.STATIC_BM128_NW8_GN1_STREAM, 0),
        (_INF_M, W8A8ScheduleId.SLIDER_BM128_NW8_GN2, 2),
    ),
    (6144, 12288): (
        (32, W8A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (64, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (4096, W8A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW8_GN0, 0),
    ),
}

GFX936_W8A8_INDEXED_TABLE: dict[tuple[int, int, int], W8A8PolicyBuckets] = {
    (48, 4608, 5120): ((_INF_M, W8A8ScheduleId.INDEXED_SLIDER_NW4, 3),),
    (48, 5120, 2304): ((_INF_M, W8A8ScheduleId.INDEXED_SLIDER_NW4, 3),),
    (16, 4608, 5120): ((_INF_M, W8A8ScheduleId.INDEXED_SLIDER_NW4, 3),),
    (16, 5120, 2304): ((_INF_M, W8A8ScheduleId.INDEXED_SLIDER_NW4, 3),),
    (32, 4096, 6144): ((_INF_M, W8A8ScheduleId.INDEXED_SLIDER_NW4, 3),),
    (32, 6144, 2048): ((_INF_M, W8A8ScheduleId.INDEXED_SLIDER_NW4, 3),),
}

# 64-CU W8A8 (INT8 & native FP8) calibrated strategy tables for gfx938.
GFX938_W8A8_INT8_CONTIGUOUS_TABLE: dict[tuple[int, int, int], W8A8PolicyBuckets] = {
    (48, 4608, 5120): (
        (16, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (32, W8A8ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W8A8ScheduleId.SLIDER_BM64_8KB, 3),
        (128, W8A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
    ),
    (48, 5120, 2304): (
        (16, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (32, W8A8ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W8A8ScheduleId.SLIDER_BM64_8KB, 3),
        (128, W8A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
    ),
    (16, 4608, 5120): (
        (16, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (32, W8A8ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W8A8ScheduleId.SLIDER_BM64_8KB, 3),
        (128, W8A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (1024, W8A8ScheduleId.STATIC_BM128_NW4_GN2, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (16, 5120, 2304): (
        (16, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (32, W8A8ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W8A8ScheduleId.SLIDER_BM64_8KB, 3),
        (128, W8A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (1024, W8A8ScheduleId.STATIC_BM128_NW4_GN2_STREAM, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN2, 0),
    ),
    (32, 4096, 6144): (
        (16, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (32, W8A8ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W8A8ScheduleId.SLIDER_BM64_8KB, 3),
        (128, W8A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (1024, W8A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (32, 6144, 2048): (
        (16, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (32, W8A8ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W8A8ScheduleId.SLIDER_BM64_8KB, 3),
        (128, W8A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
    ),
}

GFX938_W8A8_INT8_MASKED_TABLE: dict[tuple[int, int, int], W8A8PolicyBuckets] = {
    (48, 4608, 5120): (
        (1, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 6),
        (2, W8A8ScheduleId.MASKED_SPLITK4_N32, 0),
        (6, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (14, W8A8ScheduleId.SLIDER_BM64_8KB, 2),
        (32, W8A8ScheduleId.SLIDER_BM32_BK128, 2),
        (_INF_M, W8A8ScheduleId.SLIDER_ADAPT, 3),
    ),
    (48, 5120, 2304): (
        (6, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 6),
        (32, W8A8ScheduleId.SLIDER_BM64_8KB, 3),
        (_INF_M, W8A8ScheduleId.SLIDER_ADAPT, 3),
    ),
    (16, 4608, 5120): (
        (2, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (5, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 6),
        (10, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 3),
        (18, W8A8ScheduleId.SLIDER_BM32_BK128, 3),
        (36, W8A8ScheduleId.SLIDER_BM64_8KB, 3),
        (_INF_M, W8A8ScheduleId.SLIDER_ADAPT, 3),
    ),
    (16, 5120, 2304): (
        (10, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 6),
        (18, W8A8ScheduleId.SLIDER_BM32_BK128, 3),
        (36, W8A8ScheduleId.SLIDER_BM64_8KB, 3),
        (_INF_M, W8A8ScheduleId.SLIDER_ADAPT, 3),
    ),
    (32, 4096, 6144): (
        (1, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 6),
        (2, W8A8ScheduleId.MASKED_SPLITK4_N32, 0),
        (5, W8A8ScheduleId.SLIDER_BM16_BK128, 3),
        (10, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 6),
        (20, W8A8ScheduleId.SLIDER_BM32_BK128, 3),
        (_INF_M, W8A8ScheduleId.SLIDER_ADAPT, 3),
    ),
    (32, 6144, 2048): (
        (1, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 6),
        (2, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (10, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 6),
        (40, W8A8ScheduleId.SLIDER_BM64_8KB, 3),
        (_INF_M, W8A8ScheduleId.SLIDER_ADAPT, 3),
    ),
}

GFX938_W8A8_COMMON_DENSE_TABLE: dict[tuple[int, int], W8A8PolicyBuckets] = {
    (4608, 5120): (
        (64, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 3),
        (4096, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN2, 0),
    ),
    (5120, 2304): (
        (64, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 3),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (4096, 6144): (
        (64, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 3),
        (4096, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN2, 0),
    ),
    (6144, 2048): (
        (64, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 3),
        (4096, W8A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (24576, 6144): (
        (16, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (32, W8A8ScheduleId.SLIDER_BM32_BN128_BK128, 3),
        (64, W8A8ScheduleId.SLIDER_BM64_8KB, 2),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (6144, 12288): (
        (32, W8A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (64, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 3),
        (4096, W8A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN2, 0),
    ),
}

# GLM dense decode, gfx938 (64 CUs), cold weights in HIP Graph replay. Each bound
# includes its upper M.
GFX938_W8A8_INT8_DECODE_TABLE: dict[tuple[int, int], W8A8PolicyBuckets] = {
    (7168, 16384): (
        (2, W8A8ScheduleId.W8_DENSE_N64_W4, 0),
        (6, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
        (24, W8A8ScheduleId.W8_DENSE_N64_W4, 0),
        (48, W8A8ScheduleId.W8_DENSE_N128_S4, 0),
    ),
    (7168, 8192): (
        (1, W8A8ScheduleId.W8_DENSE_N128_S4, 0),
        (8, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
        (32, W8A8ScheduleId.W8_DENSE_N64_W4, 0),
        (48, W8A8ScheduleId.W8_DENSE_N128_S4, 0),
    ),
    (7168, 4096): (
        (16, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
        (32, W8A8ScheduleId.W8_DENSE_N64_W4, 0),
        (48, W8A8ScheduleId.W8_DENSE_N128_S4, 0),
    ),
    (7168, 3072): (
        (16, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
        (32, W8A8ScheduleId.W8_DENSE_N64_W4, 0),
        (48, W8A8ScheduleId.W8_DENSE_N64_W2, 0),
    ),
    (7168, 1536): (
        (16, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
        (48, W8A8ScheduleId.W8_DENSE_N32_W2, 0),
    ),
    (7168, 768): (
        (16, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
        (48, W8A8ScheduleId.W8_DENSE_N32_W2, 0),
    ),
    (576, 7168): ((48, W8A8ScheduleId.W8_DENSE_N32_W4_S7, 0),),
    (352, 7168): ((48, W8A8ScheduleId.W8_DENSE_N32_W4_S7, 0),),
    (304, 7168): ((48, W8A8ScheduleId.W8_DENSE_N32_W4_S7, 0),),
    (280, 7168): ((48, W8A8ScheduleId.W8_DENSE_N32_W4_S7, 0),),
    (1536, 7168): (
        (8, W8A8ScheduleId.W8_DENSE_N32_W8, 0),
        (12, W8A8ScheduleId.W8_DENSE_N32_W2_S7, 0),
        (16, W8A8ScheduleId.W8_DENSE_N32_W8, 0),
        (24, W8A8ScheduleId.W8_DENSE_N32_W2_S7, 0),
        (32, W8A8ScheduleId.W8_DENSE_N32_W8, 0),
        (48, W8A8ScheduleId.W8_DENSE_N32_W2_S7, 0),
    ),
    (2176, 7168): (
        (16, W8A8ScheduleId.W8_DENSE_N32_W8, 0),
        (48, W8A8ScheduleId.W8_DENSE_N128_S8, 0),
    ),
    (2048, 7168): (
        (8, W8A8ScheduleId.W8_DENSE_N32_W8, 0),
        (12, W8A8ScheduleId.W8_DENSE_N32_W2_S8, 0),
        (16, W8A8ScheduleId.W8_DENSE_N32_W8, 0),
        (24, W8A8ScheduleId.W8_DENSE_N32_W2_S8, 0),
        (48, W8A8ScheduleId.W8_DENSE_N128_S8, 0),
    ),
    (36864, 7168): (
        (32, W8A8ScheduleId.W8_DENSE_N64_W1, 0),
        (48, W8A8ScheduleId.W8_DENSE_N128, 0),
    ),
    (18432, 7168): (
        (8, W8A8ScheduleId.W8_DENSE_N32_W2, 0),
        (24, W8A8ScheduleId.W8_DENSE_N64_W2, 0),
        (32, W8A8ScheduleId.SLIDER_BM32_BN128_BK128, 3),
        (48, W8A8ScheduleId.W8_DENSE_N64_W1, 0),
    ),
    (9216, 7168): (
        (24, W8A8ScheduleId.W8_DENSE_N32_W2, 0),
        (48, W8A8ScheduleId.W8_DENSE_N128_S4, 0),
    ),
    (7168, 12288): (
        (8, W8A8ScheduleId.W8_DENSE_N128_S4, 0),
        (24, W8A8ScheduleId.W8_DENSE_N64_W4, 0),
        (48, W8A8ScheduleId.W8_DENSE_N128_S4, 0),
    ),
    (7168, 6144): (
        (12, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
        (32, W8A8ScheduleId.W8_DENSE_N64_W4, 0),
        (48, W8A8ScheduleId.W8_DENSE_N128_S4, 0),
    ),
    (6144, 7168): (
        (1, W8A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (16, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
        (48, W8A8ScheduleId.W8_DENSE_N128_S4, 0),
    ),
    (3072, 7168): (
        (16, W8A8ScheduleId.W8_DENSE_N32_W8, 0),
        (24, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
        (48, W8A8ScheduleId.W8_DENSE_N128_S8, 0),
    ),
    (65536, 1536): (
        (6, W8A8ScheduleId.W8_DENSE_N256, 0),
        (16, W8A8ScheduleId.SLIDER_BM16_BK128, 2),
        (24, W8A8ScheduleId.W8_DENSE_N256, 0),
        (48, W8A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
    ),
    (32768, 1536): (
        (1, W8A8ScheduleId.W8_DENSE_N64_W1, 0),
        (2, W8A8ScheduleId.W8_DENSE_N128, 0),
        (12, W8A8ScheduleId.W8_DENSE_N64_W1, 0),
        (16, W8A8ScheduleId.W8_DENSE_N32_W1, 0),
        (24, W8A8ScheduleId.W8_DENSE_N64_W1, 0),
        (48, W8A8ScheduleId.W8_DENSE_N128, 0),
    ),
    (16384, 1536): (
        (16, W8A8ScheduleId.W8_DENSE_N32_W2, 0),
        (48, W8A8ScheduleId.W8_DENSE_N64_W2, 0),
    ),
    (43008, 7168): ((48, W8A8ScheduleId.W8_DENSE_N256, 0),),
    (21504, 7168): (
        (16, W8A8ScheduleId.W8_DENSE_N32_W1, 0),
        (32, W8A8ScheduleId.SLIDER_BM32_BN128_BK128, 3),
        (48, W8A8ScheduleId.W8_DENSE_N128, 0),
    ),
    (10752, 7168): (
        (4, W8A8ScheduleId.W8_DENSE_N64_W4, 0),
        (16, W8A8ScheduleId.W8_DENSE_N32_W2, 0),
        (48, W8A8ScheduleId.W8_DENSE_N64_W2, 0),
    ),
    (7168, 21504): ((48, W8A8ScheduleId.W8_DENSE_N128_S4, 0),),
    (7168, 10752): (
        (8, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
        (24, W8A8ScheduleId.W8_DENSE_N64_W4, 0),
        (48, W8A8ScheduleId.W8_DENSE_N128_S4, 0),
    ),
    (7168, 5376): (
        (12, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
        (32, W8A8ScheduleId.W8_DENSE_N64_W4, 0),
        (48, W8A8ScheduleId.W8_DENSE_N128_S4, 0),
    ),
    # Step3.5 gfx938 (64 CU) W8A8 INT8 dense decode (TP4 and TP1 projections, M <= 48).
    (3456, 4096): (
        (16, W8A8ScheduleId.W8_DENSE_N32_W8, 0),
        (48, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
    ),
    (3584, 4096): (
        (16, W8A8ScheduleId.W8_DENSE_N32_W8, 0),
        (48, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
    ),
    (3472, 4096): (
        (16, W8A8ScheduleId.W8_DENSE_N32_W8, 0),
        (48, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
    ),
    (16, 4096): (
        (1, W8A8ScheduleId.W8_DENSE_N32_W4_S7, 0),
        (4, W8A8ScheduleId.W8_DENSE_N32_W8, 0),
        (16, W8A8ScheduleId.W8_DENSE_N32_W4_S7, 0),
        (32, W8A8ScheduleId.W8_DENSE_N32_W2_S8, 0),
        (48, W8A8ScheduleId.W8_DENSE_N128_S4, 0),
    ),
    (64, 4096): (
        (16, W8A8ScheduleId.W8_DENSE_N32_W8, 0),
        (48, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
    ),
    (4096, 3072): (
        (16, W8A8ScheduleId.W8_DENSE_N32_W8, 0),
        (32, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
        (48, W8A8ScheduleId.W8_DENSE_N128_S4, 0),
    ),
    (768, 4096): (
        (16, W8A8ScheduleId.W8_DENSE_N32_W8, 0),
        (32, W8A8ScheduleId.W8_DENSE_N32_W2_S8, 0),
        (48, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
    ),
    (4096, 384): (
        (16, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
        (32, W8A8ScheduleId.W8_DENSE_N32_W2, 0),
        (48, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 4),
    ),
    (3072, 4096): (
        (16, W8A8ScheduleId.W8_DENSE_N32_W8, 0),
        (32, W8A8ScheduleId.W8_DENSE_N128_S8, 0),
        (48, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
    ),
    (4096, 1536): (
        (16, W8A8ScheduleId.W8_DENSE_N32_W8, 0),
        (48, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
    ),
    (6912, 4096): (
        (16, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
        (32, W8A8ScheduleId.W8_DENSE_N64_W4, 0),
        (48, W8A8ScheduleId.W8_DENSE_N128_S4, 0),
    ),
    (4096, 3456): (
        (16, W8A8ScheduleId.W8_DENSE_N32_W8, 0),
        (48, W8A8ScheduleId.W8_DENSE_N128_S4, 0),
    ),
    (32224, 4096): ((48, W8A8ScheduleId.W8_DENSE_N128, 0),),
    (13824, 4096): (
        (16, W8A8ScheduleId.W8_DENSE_N32_W8, 0),
        (48, W8A8ScheduleId.W8_DENSE_N128, 0),
    ),
    (14080, 4096): (
        (16, W8A8ScheduleId.W8_DENSE_N32_W8, 0),
        (48, W8A8ScheduleId.W8_DENSE_N128, 0),
    ),
    (13888, 4096): (
        (16, W8A8ScheduleId.W8_DENSE_N32_W8, 0),
        (48, W8A8ScheduleId.W8_DENSE_N128, 0),
    ),
    (4096, 12288): (
        (16, W8A8ScheduleId.W8_DENSE_N32_W8, 0),
        (48, W8A8ScheduleId.W8_DENSE_N128_S4, 0),
    ),
    (27648, 4096): (
        (16, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
        (48, W8A8ScheduleId.W8_DENSE_N128, 0),
    ),
    (4096, 13824): (
        (16, W8A8ScheduleId.W8_DENSE_N32_W8, 0),
        (48, W8A8ScheduleId.W8_DENSE_N128_S4, 0),
    ),
    (128896, 4096): (
        (16, W8A8ScheduleId.W8_DENSE_N32_W8, 0),
        (48, W8A8ScheduleId.W8_DENSE_N128, 0),
    ),
}

GFX938_W8A8_INT8_DENSE_TABLE = {
    **GFX938_W8A8_COMMON_DENSE_TABLE,
    **GFX938_W8A8_INT8_DECODE_TABLE,
}

# Finite overrides after M=48 on 64 CUs. Resume the analytical policy past the last bound.
_GFX938_W8A8_N7168: W8A8PolicyBuckets = (
    (96, W8A8ScheduleId.SLIDER_BM32_BN128_BK128, 3),
    (256, W8A8ScheduleId.SLIDER_BM64_8KB, 2),
)
GFX938_W8A8_INT8_PREFILL_TABLE: dict[tuple[int, int], W8A8PolicyBuckets] = {
    **{(7168, k): _GFX938_W8A8_N7168 for k in (768, 1536, 3072, 4096, 5376, 6144, 8192)},
    **{
        (7168, k): (
            *_GFX938_W8A8_N7168,
            (2047, W8A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
            (2048, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
            (8192, W8A8ScheduleId.STATIC_BM128_NW8_GN1_STREAM, 0),
        )
        for k in (10752, 12288, 21504)
    },
    (7168, 16384): (
        *_GFX938_W8A8_N7168,
        (1023, W8A8ScheduleId.STATIC_BM128_NW4_GN1, 0),
        (8192, W8A8ScheduleId.STATIC_BM128_NW8_GN1_STREAM, 0),
    ),
    **{
        (n, 7168): (
            (64, W8A8ScheduleId.DENSE_SPLITK4_N32, 0),
            (slider_limit, W8A8ScheduleId.SLIDER_BM32_BN128_BK128, 3),
            (end, W8A8ScheduleId.SLIDER_BM64_8KB, 2),
        )
        for n, slider_limit, end in ((1536, 512, 1024), (2048, 256, 1024), (2176, 256, 512), (3072, 256, 512))
    },
    (576, 7168): (
        (64, W8A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (1024, W8A8ScheduleId.SLIDER_BM32_BN128_BK128, 3),
    ),
    (6144, 7168): (
        (128, W8A8ScheduleId.SLIDER_BM32_BN128_BK128, 3),
        (256, W8A8ScheduleId.SLIDER_BM64_8KB, 2),
    ),
    **{
        (n, 7168): (
            (64, W8A8ScheduleId.SLIDER_BM32_BN128_BK128, 3),
            (128, W8A8ScheduleId.SLIDER_BM64_8KB, 2),
        )
        for n in (9216, 10752)
    },
    (18432, 7168): ((64, W8A8ScheduleId.SLIDER_BM64_8KB, 2),),
    (21504, 7168): ((64, W8A8ScheduleId.SLIDER_BM64_8KB, 2),),
    (36864, 7168): ((64, W8A8ScheduleId.STATIC_BM128_NW4_GN0, 0),),
    (43008, 7168): ((64, W8A8ScheduleId.STATIC_BM128_NW4_GN0, 0),),
    (16384, 1536): ((128, W8A8ScheduleId.SLIDER_BM64_8KB, 2),),
    (32768, 1536): ((64, W8A8ScheduleId.SLIDER_BM64_8KB, 2),),
    (65536, 1536): (
        (512, W8A8ScheduleId.STATIC_BM128_NW8_GN1_STREAM, 0),
        (767, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
        (2304, W8A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (6143, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
        (8192, W8A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    # Step3.5 gfx938 (64 CU) W8A8 INT8 dense overrides for M > 48 (TP4 decode bs=64..128 and TP1 prefill).
    (3456, 4096): (
        (64, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
        (128, W8A8ScheduleId.W8_DENSE_PREFILL_BM64_BN128, 0),
        (_INF_M, W8A8ScheduleId.W8_DENSE_PREFILL_BM128_BN128, 0),
    ),
    (3584, 4096): (
        (64, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
        (128, W8A8ScheduleId.SLIDER_BM16_BK128, 2),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN2, 0),
    ),
    (3472, 4096): (
        (64, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
        (128, W8A8ScheduleId.W8_DENSE_PREFILL_BM64_BN128, 0),
        (_INF_M, W8A8ScheduleId.W8_DENSE_PREFILL_BM128_BN128, 0),
    ),
    (16, 4096): (
        (64, W8A8ScheduleId.W8_DENSE_N128_S4, 0),
        (4_194_240, W8A8ScheduleId.W8_DENSE_PREFILL_BM64_BN128, 0),
        (_INF_M, W8A8ScheduleId.SLIDER_BM32_BN128_BK128, 3),
    ),
    (64, 4096): (
        (64, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
        (2048, W8A8ScheduleId.W8_DENSE_PREFILL_BM64_BN128, 0),
        (_INF_M, W8A8ScheduleId.W8_DENSE_PREFILL_BM128_BN128, 0),
    ),
    (4096, 3072): (
        (64, W8A8ScheduleId.W8_DENSE_N128_S4, 0),
        (128, W8A8ScheduleId.SLIDER_BM16_BK128, 2),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW8_GN1_STREAM, 0),
    ),
    (768, 4096): (
        (64, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
        (128, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (4096, 384): (
        (64, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (128, W8A8ScheduleId.SLIDER_BM16_BK128, 3),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (3072, 4096): (
        (64, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
        (128, W8A8ScheduleId.SLIDER_BM16_BK128, 4),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (4096, 1536): (
        (64, W8A8ScheduleId.W8_DENSE_N32_W4, 0),
        (128, W8A8ScheduleId.SLIDER_BM16_BK128, 2),
        (2048, W8A8ScheduleId.STATIC_BM128_NW8_GN1_STREAM, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (6912, 4096): (
        (64, W8A8ScheduleId.W8_DENSE_N128_S4, 0),
        (128, W8A8ScheduleId.W8_DENSE_PREFILL_BM64_BN128, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (4096, 3456): (
        (64, W8A8ScheduleId.W8_DENSE_N128_S4, 0),
        (128, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW8_GN1_STREAM, 0),
    ),
    (32224, 4096): (
        (64, W8A8ScheduleId.W8_DENSE_PREFILL_BM64_BN128, 0),
        (_INF_M, W8A8ScheduleId.W8_DENSE_PREFILL_BM128_BN128, 0),
    ),
    (13824, 4096): (
        (64, W8A8ScheduleId.W8_DENSE_N128, 0),
        (2048, W8A8ScheduleId.STATIC_BM128_NW4_GN2, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (14080, 4096): (
        (64, W8A8ScheduleId.W8_DENSE_N128, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (13888, 4096): (
        (64, W8A8ScheduleId.W8_DENSE_N128, 0),
        (_INF_M, W8A8ScheduleId.W8_DENSE_PREFILL_BM128_BN128, 0),
    ),
    (4096, 12288): (
        (64, W8A8ScheduleId.W8_DENSE_N128_S4, 0),
        (2048, W8A8ScheduleId.STATIC_BM128_NW8_GN1_STREAM, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW8_GN2, 0),
    ),
    (27648, 4096): (
        (64, W8A8ScheduleId.W8_DENSE_N128, 0),
        (2048, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW8_GN2, 0),
    ),
    (4096, 13824): (
        (64, W8A8ScheduleId.W8_DENSE_N128_S4, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW8_GN1_STREAM, 0),
    ),
    (128896, 4096): (
        (64, W8A8ScheduleId.W8_DENSE_N128, 0),
        (_INF_M, W8A8ScheduleId.W8_DENSE_PREFILL_BM128_BN128, 0),
    ),
}

GFX938_W8A8_FP8_CONTIGUOUS_TABLE: dict[tuple[int, int, int], W8A8PolicyBuckets] = {
    (48, 4608, 5120): (
        (16, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (32, W8A8ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W8A8ScheduleId.SLIDER_BM64_8KB, 3),
        (128, W8A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW8_BK128_GN2, 0),
    ),
    (48, 5120, 2304): (
        (16, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (32, W8A8ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W8A8ScheduleId.SLIDER_BM64_8KB, 3),
        (128, W8A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW8_BK128_GN2, 0),
    ),
    (16, 4608, 5120): (
        (16, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (32, W8A8ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W8A8ScheduleId.SLIDER_BM64_8KB, 3),
        (128, W8A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW8_BK128_GN0, 0),
    ),
    (16, 5120, 2304): (
        (16, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (32, W8A8ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W8A8ScheduleId.SLIDER_BM64_8KB, 3),
        (128, W8A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW8_BK128_GN0, 0),
    ),
    (32, 4096, 6144): (
        (16, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (32, W8A8ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W8A8ScheduleId.SLIDER_BM64_8KB, 3),
        (128, W8A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW8_BK128_GN0, 0),
    ),
    (32, 6144, 2048): (
        (16, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (32, W8A8ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W8A8ScheduleId.SLIDER_BM64_8KB, 3),
        (128, W8A8ScheduleId.SLIDER_BM128_NW4_GN2, 3),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW8_BK128_GN0, 0),
    ),
}

GFX938_W8A8_FP8_MASKED_TABLE: dict[tuple[int, int, int], W8A8PolicyBuckets] = {
    (48, 4608, 5120): (
        (1, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (4, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 6),
        (8, W8A8ScheduleId.SLIDER_BM64_8KB, 4),
        (16, W8A8ScheduleId.SLIDER_BM32_BN128_BK128, 4),
        (32, W8A8ScheduleId.SLIDER_BM32_BK128, 2),
        (_INF_M, W8A8ScheduleId.SLIDER_ADAPT, 3),
    ),
    (48, 5120, 2304): (
        (2, W8A8ScheduleId.MASKED_SPLITK4_N32, 6),
        (4, W8A8ScheduleId.MASKED_SPLITK4_N32, 4),
        (8, W8A8ScheduleId.MASKED_SPLITK4_N32, 6),
        (16, W8A8ScheduleId.SLIDER_BM32_BK128, 3),
        (32, W8A8ScheduleId.SLIDER_BM64_8KB, 3),
        (_INF_M, W8A8ScheduleId.SLIDER_ADAPT, 3),
    ),
    (16, 4608, 5120): (
        (4, W8A8ScheduleId.MASKED_SPLITK4_N32, 4),
        (8, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 6),
        (16, W8A8ScheduleId.SLIDER_BM32_BN128_BK128, 6),
        (36, W8A8ScheduleId.SLIDER_BM64_8KB, 3),
        (_INF_M, W8A8ScheduleId.SLIDER_ADAPT, 3),
    ),
    (16, 5120, 2304): (
        (1, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 8),
        (2, W8A8ScheduleId.MASKED_SPLITK4_N32, 6),
        (4, W8A8ScheduleId.MASKED_SPLITK4_N32, 4),
        (8, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 6),
        (16, W8A8ScheduleId.SLIDER_BM16_BK128, 3),
        (36, W8A8ScheduleId.SLIDER_BM64_8KB, 3),
        (_INF_M, W8A8ScheduleId.SLIDER_ADAPT, 3),
    ),
    (32, 4096, 6144): (
        (1, W8A8ScheduleId.MASKED_SPLITK4_N32, 6),
        (2, W8A8ScheduleId.SLIDER_BM32_BK128, 6),
        (4, W8A8ScheduleId.SLIDER_BM32_BK128, 4),
        (8, W8A8ScheduleId.SLIDER_BM32_BN128_BK128, 6),
        (16, W8A8ScheduleId.MASKED_SPLITK4_N32, 6),
        (40, W8A8ScheduleId.SLIDER_BM64_8KB, 3),
        (_INF_M, W8A8ScheduleId.SLIDER_ADAPT, 3),
    ),
    (32, 6144, 2048): (
        (2, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 8),
        (4, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 6),
        (8, W8A8ScheduleId.MASKED_SPLITK4_N32, 6),
        (40, W8A8ScheduleId.SLIDER_BM64_8KB, 3),
        (_INF_M, W8A8ScheduleId.SLIDER_ADAPT, 3),
    ),
}

GFX938_W8A8_FP8_DENSE_TABLE: dict[tuple[int, int], W8A8PolicyBuckets] = {
    **GFX938_W8A8_COMMON_DENSE_TABLE,
    (4608, 5120): (
        (64, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 3),
        (4096, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW8_BK128_GN0, 0),
    ),
    (5120, 2304): (
        (64, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 3),
        (2048, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW8_BK128_GN0, 0),
    ),
    (4096, 6144): (
        (64, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 3),
        (1024, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW8_BK128_GN0, 0),
    ),
    (6144, 2048): (
        (64, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 3),
        (1024, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW8_BK128_GN0, 0),
    ),
    (6144, 12288): (
        (32, W8A8ScheduleId.DENSE_SPLITK4_N32, 0),
        (64, W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 3),
        (4096, W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
        (_INF_M, W8A8ScheduleId.STATIC_BM128_NW4_GN2, 0),
    ),
}

GFX938_W8A8_INDEXED_TABLE: dict[tuple[int, int, int], W8A8PolicyBuckets] = {
    (48, 4608, 5120): ((_INF_M, W8A8ScheduleId.INDEXED_SLIDER_NW4, 3),),
    (48, 5120, 2304): ((_INF_M, W8A8ScheduleId.INDEXED_SLIDER_NW4, 3),),
    (16, 4608, 5120): ((_INF_M, W8A8ScheduleId.INDEXED_SLIDER_NW4, 3),),
    (16, 5120, 2304): ((_INF_M, W8A8ScheduleId.INDEXED_SLIDER_NW4, 3),),
    (32, 4096, 6144): ((_INF_M, W8A8ScheduleId.INDEXED_SLIDER_NW4, 3),),
    (32, 6144, 2048): ((_INF_M, W8A8ScheduleId.INDEXED_SLIDER_NW4, 3),),
}

W4A16ScheduleId = W4A8ScheduleId
W4A16ScheduleSpec = W4A8ScheduleSpec
W4A16_SCHEDULE_SPECS = W4A8_SCHEDULE_SPECS
W4A16PolicyBuckets = W4A8PolicyBuckets

# 80-CU W4A16 (BF16/FP16 activations x 4-bit weights) calibrated strategy tables for gfx936.
GFX936_W4A16_CONTIGUOUS_TABLE: dict[tuple[int, int, int], W4A16PolicyBuckets] = {
    (48, 4608, 5120): (
        (16, W4A16ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (32, W4A16ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W4A16ScheduleId.SLIDER_BM64_8KB, 3),
        (128, W4A16ScheduleId.SLIDER_BM128_NW4_GN2, 2),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN1, 0),
    ),
    (48, 5120, 2304): (
        (16, W4A16ScheduleId.SLIDER_BM16_BK128, 8),
        (32, W4A16ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W4A16ScheduleId.SLIDER_BM64_8KB, 3),
        (128, W4A16ScheduleId.SLIDER_BM128_NW4_GN2, 2),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (16, 4608, 5120): (
        (16, W4A16ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (32, W4A16ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W4A16ScheduleId.SLIDER_BM64_8KB, 3),
        (128, W4A16ScheduleId.SLIDER_BM128_NW4_GN2, 2),
        (1024, W4A16ScheduleId.STATIC_BM128_NW4_GN1, 0),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (16, 5120, 2304): (
        (16, W4A16ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (32, W4A16ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W4A16ScheduleId.SLIDER_BM64_8KB, 3),
        (128, W4A16ScheduleId.SLIDER_BM128_NW4_GN2, 2),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (32, 4096, 6144): (
        (16, W4A16ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (32, W4A16ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W4A16ScheduleId.SLIDER_BM64_8KB, 3),
        (128, W4A16ScheduleId.SLIDER_BM128_NW4_GN2, 2),
        (1024, W4A16ScheduleId.STATIC_BM128_NW4_GN1, 0),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (32, 6144, 2048): (
        (16, W4A16ScheduleId.SLIDER_BM16_BN128_BK128, 6),
        (32, W4A16ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W4A16ScheduleId.SLIDER_BM64_8KB, 3),
        (128, W4A16ScheduleId.SLIDER_BM128_NW4_GN2, 2),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN1, 0),
    ),
}

GFX936_W4A16_MASKED_TABLE: dict[tuple[int, int, int], W4A16PolicyBuckets] = {
    (48, 4608, 5120): (
        (1, W4A16ScheduleId.SLIDER_BM16_BN128_BK128, 6),
        (2, W4A16ScheduleId.MASKED_SPLITK4_N32, 0),
        (10, W4A16ScheduleId.SLIDER_BM16_BK128, 12),
        (64, W4A16ScheduleId.SLIDER_ADAPT, 4),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN1, 0),
    ),
    (48, 5120, 2304): (
        (1, W4A16ScheduleId.SLIDER_BM16_BK128, 8),
        (2, W4A16ScheduleId.SLIDER_BM16_BK128, 5),
        (10, W4A16ScheduleId.SLIDER_BM16_BK128, 12),
        (64, W4A16ScheduleId.SLIDER_ADAPT, 4),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (16, 4608, 5120): (
        (8, W4A16ScheduleId.MASKED_SPLITK4_N32, 0),
        (18, W4A16ScheduleId.SLIDER_BM32_BK128, 3),
        (36, W4A16ScheduleId.SLIDER_BM64_8KB, 3),
        (64, W4A16ScheduleId.SLIDER_ADAPT, 4),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN1, 0),
    ),
    (16, 5120, 2304): (
        (2, W4A16ScheduleId.SLIDER_BM16_BN128_BK128, 4),
        (5, W4A16ScheduleId.SLIDER_BM16_BK128, 4),
        (9, W4A16ScheduleId.SLIDER_BM16_BK128, 8),
        (18, W4A16ScheduleId.SLIDER_BM32_BK128, 3),
        (36, W4A16ScheduleId.SLIDER_BM64_8KB, 3),
        (64, W4A16ScheduleId.SLIDER_ADAPT, 4),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (32, 4096, 6144): (
        (1, W4A16ScheduleId.MASKED_SPLITK4_N32, 0),
        (2, W4A16ScheduleId.SLIDER_BM16_BK128, 3),
        (8, W4A16ScheduleId.MASKED_SPLITK4_N32, 0),
        (64, W4A16ScheduleId.SLIDER_ADAPT, 4),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN1, 0),
    ),
    (32, 6144, 2048): (
        (1, W4A16ScheduleId.SLIDER_BM16_BN128_BK128, 6),
        (2, W4A16ScheduleId.SLIDER_BM16_BN128_BK128, 8),
        (9, W4A16ScheduleId.SLIDER_BM16_BK128, 12),
        (64, W4A16ScheduleId.SLIDER_ADAPT, 4),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN1, 0),
    ),
}

GFX936_W4A16_DENSE_TABLE: dict[tuple[int, int], W4A16PolicyBuckets] = {
    (4608, 5120): (
        (24, W4A16ScheduleId.DENSE_SPLITK4_N32, 0),
        (64, W4A16ScheduleId.SLIDER_BM32_BN128_BK128, 3),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (5120, 2304): (
        (24, W4A16ScheduleId.DENSE_SPLITK4_N32, 0),
        (64, W4A16ScheduleId.SLIDER_BM32_BN128_BK128, 3),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (4096, 6144): (
        (24, W4A16ScheduleId.DENSE_SPLITK4_N32, 0),
        (64, W4A16ScheduleId.SLIDER_BM32_BN128_BK128, 3),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (6144, 2048): (
        (12, W4A16ScheduleId.DENSE_SPLITK4_N32, 0),
        (32, W4A16ScheduleId.SLIDER_BM32_BN128_BK128, 2),
        (64, W4A16ScheduleId.SLIDER_BM32_BN128_BK128, 3),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (24576, 6144): (
        (12, W4A16ScheduleId.DENSE_SPLITK4_N32, 0),
        (32, W4A16ScheduleId.SLIDER_BM32_BN128_BK128, 2),
        (64, W4A16ScheduleId.SLIDER_BM32_BN128_BK128, 3),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (6144, 12288): (
        (12, W4A16ScheduleId.DENSE_SPLITK4_N32, 0),
        (32, W4A16ScheduleId.SLIDER_BM32_BN128_BK128, 2),
        (64, W4A16ScheduleId.SLIDER_BM32_BN128_BK128, 3),
        (2048, W4A16ScheduleId.SLIDER_BM128_NW4_GN2, 2),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
}

GFX936_W4A16_INDEXED_TABLE: dict[tuple[int, int, int], W4A16PolicyBuckets] = {
    (48, 4608, 5120): ((_INF_M, W4A16ScheduleId.INDEXED_SLIDER_NW4, 3),),
    (48, 5120, 2304): ((_INF_M, W4A16ScheduleId.INDEXED_SLIDER_NW4, 3),),
    (16, 4608, 5120): ((_INF_M, W4A16ScheduleId.INDEXED_SLIDER_NW4, 3),),
    (16, 5120, 2304): ((_INF_M, W4A16ScheduleId.INDEXED_SLIDER_NW4, 3),),
    (32, 4096, 6144): ((_INF_M, W4A16ScheduleId.INDEXED_SLIDER_NW4, 3),),
    (32, 6144, 2048): ((_INF_M, W4A16ScheduleId.INDEXED_SLIDER_NW4, 3),),
}

# 64-CU W4A16 calibrated strategy tables for gfx938 (64 CUs, 32 MB L2).
GFX938_W4A16_CONTIGUOUS_TABLE: dict[tuple[int, int, int], W4A16PolicyBuckets] = {
    (48, 4608, 5120): (
        (16, W4A16ScheduleId.SLIDER_BM16_BK128, 8),
        (32, W4A16ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W4A16ScheduleId.SLIDER_BM64_8KB, 3),
        (128, W4A16ScheduleId.SLIDER_BM128_NW4_GN2, 2),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (48, 5120, 2304): (
        (16, W4A16ScheduleId.SLIDER_BM16_BK128, 8),
        (32, W4A16ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W4A16ScheduleId.SLIDER_BM64_8KB, 3),
        (128, W4A16ScheduleId.SLIDER_BM128_NW4_GN2, 2),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (16, 4608, 5120): (
        (16, W4A16ScheduleId.SLIDER_BM16_BK128, 8),
        (32, W4A16ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W4A16ScheduleId.SLIDER_BM64_8KB, 3),
        (128, W4A16ScheduleId.SLIDER_BM128_NW4_GN2, 2),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (16, 5120, 2304): (
        (16, W4A16ScheduleId.SLIDER_BM16_BK128, 8),
        (32, W4A16ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W4A16ScheduleId.SLIDER_BM64_8KB, 3),
        (128, W4A16ScheduleId.SLIDER_BM128_NW4_GN2, 2),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (32, 4096, 6144): (
        (16, W4A16ScheduleId.SLIDER_BM64_8KB, 3),
        (32, W4A16ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W4A16ScheduleId.SLIDER_BM64_8KB, 3),
        (128, W4A16ScheduleId.SLIDER_BM128_NW4_GN2, 2),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (32, 6144, 2048): (
        (16, W4A16ScheduleId.SLIDER_BM16_BK128, 8),
        (32, W4A16ScheduleId.SLIDER_BM32_BK128, 3),
        (64, W4A16ScheduleId.SLIDER_BM64_8KB, 3),
        (128, W4A16ScheduleId.SLIDER_BM128_NW4_GN2, 2),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN1, 0),
    ),
}

GFX938_W4A16_MASKED_TABLE: dict[tuple[int, int, int], W4A16PolicyBuckets] = {
    (48, 4608, 5120): (
        (1, W4A16ScheduleId.SLIDER_BM16_BK128, 4),
        (2, W4A16ScheduleId.MASKED_SPLITK4_N32, 0),
        (4, W4A16ScheduleId.SLIDER_BM16_BK128, 8),
        (10, W4A16ScheduleId.SLIDER_BM16_BK128, 12),
        (64, W4A16ScheduleId.SLIDER_ADAPT, 4),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (48, 5120, 2304): (
        (1, W4A16ScheduleId.SLIDER_BM16_BN128_BK128, 8),
        (4, W4A16ScheduleId.SLIDER_BM16_BK128, 12),
        (7, W4A16ScheduleId.SLIDER_BM16_BK128, 8),
        (64, W4A16ScheduleId.SLIDER_ADAPT, 4),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (16, 4608, 5120): (
        (2, W4A16ScheduleId.SLIDER_BM16_BK128, 12),
        (9, W4A16ScheduleId.MASKED_SPLITK4_N32, 0),
        (18, W4A16ScheduleId.SLIDER_BM32_BN128_BK128, 4),
        (36, W4A16ScheduleId.SLIDER_BM64_8KB, 3),
        (64, W4A16ScheduleId.SLIDER_ADAPT, 4),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (16, 5120, 2304): (
        (2, W4A16ScheduleId.SLIDER_BM16_BN128_BK128, 6),
        (5, W4A16ScheduleId.SLIDER_BM16_BK128, 3),
        (9, W4A16ScheduleId.SLIDER_BM16_BK128, 8),
        (18, W4A16ScheduleId.SLIDER_BM32_BK128, 3),
        (36, W4A16ScheduleId.SLIDER_BM64_8KB, 3),
        (64, W4A16ScheduleId.SLIDER_BM128_NW4_GN2, 2),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (32, 4096, 6144): (
        (2, W4A16ScheduleId.MASKED_SPLITK4_N32, 0),
        (9, W4A16ScheduleId.SLIDER_BM16_BK128, 5),
        (18, W4A16ScheduleId.SLIDER_BM32_BK128, 3),
        (36, W4A16ScheduleId.SLIDER_BM64_8KB, 3),
        (64, W4A16ScheduleId.SLIDER_ADAPT, 4),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN4, 0),
    ),
    (32, 6144, 2048): (
        (1, W4A16ScheduleId.SLIDER_BM16_BK128, 4),
        (2, W4A16ScheduleId.SLIDER_BM16_BK128, 12),
        (9, W4A16ScheduleId.SLIDER_BM16_BK128, 8),
        (64, W4A16ScheduleId.SLIDER_ADAPT, 4),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN1, 0),
    ),
}

GFX938_W4A16_DENSE_TABLE: dict[tuple[int, int], W4A16PolicyBuckets] = {
    (4608, 5120): (
        (12, W4A16ScheduleId.DENSE_SPLITK4_N32, 0),
        (32, W4A16ScheduleId.SLIDER_BM32_BN128_BK128, 2),
        (64, W4A16ScheduleId.SLIDER_BM16_BK128, 2),
        (2048, W4A16ScheduleId.SLIDER_BM128_NW4_GN2, 2),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN2, 0),
    ),
    (5120, 2304): (
        (12, W4A16ScheduleId.DENSE_SPLITK4_N32, 0),
        (64, W4A16ScheduleId.SLIDER_BM32_BN128_BK128, 3),
        (2048, W4A16ScheduleId.SLIDER_BM128_NW4_GN2, 2),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (4096, 6144): (
        (24, W4A16ScheduleId.DENSE_SPLITK4_N32, 0),
        (64, W4A16ScheduleId.SLIDER_BM32_BN128_BK128, 3),
        (2048, W4A16ScheduleId.STATIC_BM128_NW4_GN2, 0),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (6144, 2048): (
        (12, W4A16ScheduleId.DENSE_SPLITK4_N32, 0),
        (32, W4A16ScheduleId.SLIDER_BM32_BN128_BK128, 3),
        (64, W4A16ScheduleId.SLIDER_BM32_BN128_BK128, 2),
        (2048, W4A16ScheduleId.STATIC_BM128_NW4_GN1, 0),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (24576, 6144): (
        (2, W4A16ScheduleId.SLIDER_BM16_BN128_BK128, 2),
        (32, W4A16ScheduleId.SLIDER_BM32_BN128_BK128, 3),
        (64, W4A16ScheduleId.SLIDER_BM64_8KB, 2),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN0, 0),
    ),
    (6144, 12288): (
        (12, W4A16ScheduleId.DENSE_SPLITK4_N32, 0),
        (32, W4A16ScheduleId.SLIDER_BM32_BN128_BK128, 3),
        (64, W4A16ScheduleId.SLIDER_BM32_BN128_BK128, 2),
        (_INF_M, W4A16ScheduleId.STATIC_BM128_NW4_GN1, 0),
    ),
}

GFX938_W4A16_INDEXED_TABLE: dict[tuple[int, int, int], W4A16PolicyBuckets] = {
    (48, 4608, 5120): ((_INF_M, W4A16ScheduleId.INDEXED_SLIDER_NW4, 3),),
    (48, 5120, 2304): ((_INF_M, W4A16ScheduleId.INDEXED_SLIDER_NW4, 3),),
    (16, 4608, 5120): ((_INF_M, W4A16ScheduleId.INDEXED_SLIDER_NW4, 3),),
    (16, 5120, 2304): ((_INF_M, W4A16ScheduleId.INDEXED_SLIDER_NW4, 3),),
    (32, 4096, 6144): ((_INF_M, W4A16ScheduleId.INDEXED_SLIDER_NW4, 3),),
    (32, 6144, 2048): ((_INF_M, W4A16ScheduleId.INDEXED_SLIDER_NW4, 3),),
}


def _lookup_bucket(buckets: W4A8PolicyBuckets, m_per_expert: int) -> tuple[W4A8ScheduleId, int]:
    for max_m, sched_id, ctas_per_cu in buckets:
        if m_per_expert <= max_m:
            return sched_id, ctas_per_cu
    return buckets[-1][1], buckets[-1][2]


def _clamp_persistent_ctas(
    sched_id: W4A8ScheduleId,
    ctas_per_cu: int,
    cu_count: int,
    experts: int,
    n: int,
    m_per_expert: int,
) -> int:
    if ctas_per_cu <= 0 or cu_count <= 0:
        return 0
    spec = W4A8_SCHEDULE_SPECS[sched_id]
    n_blocks = max(1, (n + spec.block_n - 1) // spec.block_n)
    m_tiles_est = max(1, (m_per_expert + spec.block_m - 1) // spec.block_m)
    max_useful_tasks = max(cu_count, experts * m_tiles_est * n_blocks)
    return max(1, min(65535, ctas_per_cu * cu_count, max_useful_tasks))


def _clamp_w4a16_persistent_ctas(
    sched_id: W4A16ScheduleId,
    ctas_per_cu: int,
    cu_count: int,
    experts: int,
    n: int,
    m_per_expert: int,
) -> int:
    if ctas_per_cu <= 0 or cu_count <= 0:
        return 0
    spec = W4A16_SCHEDULE_SPECS[sched_id]
    eff_bm = (
        (16 if m_per_expert <= 16 else (32 if m_per_expert <= 32 else 64))
        if sched_id == W4A16ScheduleId.SLIDER_ADAPT
        else spec.block_m
    )
    n_blocks = max(1, (n + spec.block_n - 1) // spec.block_n)
    skew_pad = 1 if experts > 1 else 0
    m_tiles_est = max(1, (m_per_expert + eff_bm - 1) // eff_bm + skew_pad)
    max_useful_tasks = max(cu_count, experts * m_tiles_est * n_blocks)
    return max(1, min(65535, ctas_per_cu * cu_count, max_useful_tasks))


def _normalize_gemm_type(gemm_type: str | GemmType | None, num_experts: int) -> GemmType:
    if isinstance(gemm_type, GemmType):
        return gemm_type
    if gemm_type is not None:
        return GemmType(gemm_type)
    return GemmType.GROUPED_MASKED if num_experts else GemmType.DENSE


def _hcu_schedule_cache(maxsize: int = 4096):
    """Environment-, bypass-, and generation-aware schedule LRU cache."""

    def decorator(fn):
        @functools.lru_cache(maxsize=maxsize)
        def _cached(
            env_cfg: str,
            env_mod: str,
            env_strict: str,
            env_wp: str,
            gen: int,
            byp_ext: bool,
            byp_mod: bool,
            byp_all: bool,
            sup_obs: bool,
            cls,
            *args,
            **kwargs,
        ):
            del env_cfg, env_mod, env_strict, env_wp, gen, byp_ext, byp_mod, byp_all, sup_obs
            from humming.tune.hcu_config import get_last_decision_source, set_last_decision_source

            set_last_decision_source("")
            out = fn(cls, *args, **kwargs)
            return out, get_last_decision_source()

        @functools.wraps(fn)
        def wrapper(cls, *args, **kwargs):
            from humming.tune.hcu_config import (
                get_config_generation,
                is_all_config_bypassed,
                is_external_config_bypassed,
                is_model_config_bypassed,
                is_observation_recording_suppressed,
                set_last_decision_source,
            )

            out, src = _cached(
                os.environ.get("HUMMING_TUNE_CONFIG", "").strip(),
                os.environ.get("HUMMING_TUNE_MODEL", "").strip(),
                os.environ.get("HUMMING_TUNE_STRICT", "").strip(),
                os.environ.get("HUMMING_WORKLOAD_POLICY", "").strip(),
                get_config_generation(),
                is_external_config_bypassed(),
                is_model_config_bypassed(),
                is_all_config_bypassed(),
                is_observation_recording_suppressed(),
                cls,
                *args,
                **kwargs,
            )
            if src:
                set_last_decision_source(src)
            return out

        wrapper.cache_clear = _cached.cache_clear  # type: ignore[attr-defined]
        wrapper.cache_info = _cached.cache_info  # type: ignore[attr-defined]
        return wrapper

    return decorator


def _has_explicit_tune_selector() -> bool:
    from humming.tune.hcu_config import (
        is_all_config_bypassed,
        is_external_config_bypassed,
        is_model_config_bypassed,
    )

    if is_all_config_bypassed():
        return False
    has_ext = bool(os.environ.get("HUMMING_TUNE_CONFIG", "").strip()) and not is_external_config_bypassed()
    has_mod = bool(os.environ.get("HUMMING_TUNE_MODEL", "").strip()) and not is_model_config_bypassed()
    return has_ext or has_mod


def _has_legacy_workload_policy() -> bool:
    from humming.tune.hcu_config import is_all_config_bypassed

    # Strictly isolate legacy HUMMING_WORKLOAD_POLICY when modern HUMMING_TUNE_* selectors or bypass are active.
    return not is_all_config_bypassed() and not _has_explicit_tune_selector()


def _lookup_hcu_config_schedule(
    *,
    family: str,
    arch: str,
    num_cu: int,
    gemm_type: str,
    experts: int,
    n: int,
    k: int,
    rows: int,
    valid_shape_m: int,
    group_size: int = 0,
    block_size: int = 1,
    out_dtype: str = "bfloat16",
    is_compact_fp8: bool = False,
    include_builtin_layers: bool = True,
) -> tuple[int, int] | None:
    if arch not in ("gfx936", "gfx938"):
        return None
    from humming.tune.hcu_config import (
        effective_m_for_policy,
        get_config_manager,
        is_all_config_bypassed,
        is_observation_recording_suppressed,
        resolve_ctas_for_lookup,
        set_last_decision_source,
    )

    if is_all_config_bypassed():
        return None

    eff_e = 1 if gemm_type == "dense" else max(1, experts)
    m_eval = effective_m_for_policy(gemm_type, eff_e, rows, valid_shape_m)
    mgr = get_config_manager()
    res = mgr.lookup(
        family=family,
        arch=arch,
        num_cu=num_cu,
        mode=gemm_type,
        experts=eff_e,
        n=n,
        k=k,
        m=m_eval,
        group_size=group_size if family == "w4a16_bf16" else 0,
        block_size=block_size if gemm_type == "indexed" else 0,
        out_dtype=out_dtype,
        is_compact_fp8=is_compact_fp8,
        record_observation=not is_observation_recording_suppressed(),
        include_builtin_layers=include_builtin_layers,
    )
    if res is None:
        return None
    set_last_decision_source("external" if res.source.startswith("external") else res.source)
    ctas = resolve_ctas_for_lookup(
        family=family,
        res=res,
        cu_count=num_cu,
        mode=gemm_type,
        experts=eff_e,
        n=n,
        m_per_expert=m_eval,
        arch=arch,
    )
    return int(res.schedule_id), int(ctas)


def _record_analytical_fallback(
    *,
    family: str,
    arch: str,
    gemm_type: str,
    experts: int,
    n: int,
    k: int,
    group_size: int = 0,
    block_size: int = 1,
) -> None:
    if arch not in ("gfx936", "gfx938"):
        return
    from humming.tune.hcu_config import (
        get_config_manager,
        is_observation_recording_suppressed,
        make_shape_key,
        set_last_decision_source,
    )

    set_last_decision_source("analytical")
    if not is_observation_recording_suppressed():
        eff_e = 1 if gemm_type == "dense" else max(1, experts)
        sk = make_shape_key(
            family,
            gemm_type,
            eff_e,
            n,
            k,
            group_size=group_size if family == "w4a16_bf16" else 0,
            block_size=block_size if gemm_type == "indexed" else 0,
        )
        get_config_manager().record_applied(arch, family, gemm_type, sk, eff_e, n, k, "analytical")


def _is_w4a8_n32_candidate(layer_config: LayerConfig) -> bool:
    return (
        layer_config.a_dtype == dtypes.int8
        and layer_config.b_dtype in (dtypes.uint4, dtypes.float4e0m3)
        and layer_config.is_token_input_scale
        and layer_config.is_channel_weight_scale
        and layer_config.as_dtype == dtypes.float32
        and not layer_config.has_zero_point
        and not layer_config.has_bias
        and not (layer_config.is_tensor_weight_scale_2 or layer_config.is_channel_weight_scale_2)
    )


def _is_w8a8_n32_candidate(layer_config: LayerConfig) -> tuple[bool, bool]:
    """Return ``(is_candidate, is_fp8)`` for HCU N32 W8A8 fast-path layers."""
    is_i8 = layer_config.a_dtype == dtypes.int8 and layer_config.b_dtype == dtypes.uint8
    is_fp8 = layer_config.a_dtype in (dtypes.float8e4m3, dtypes.float8e5m2) and layer_config.b_dtype in (
        dtypes.float8e4m3,
        dtypes.float8e5m2,
    )
    if not (is_i8 or is_fp8):
        return False, False
    ok = (
        layer_config.is_token_input_scale
        and layer_config.is_channel_weight_scale
        and not layer_config.weight_scale_group_size
        and layer_config.as_dtype == dtypes.float32
        and not layer_config.has_zero_point
        and not layer_config.has_bias
        and not layer_config.has_input_scale_2
        and not (layer_config.is_tensor_weight_scale_2 or layer_config.is_channel_weight_scale_2)
        and not layer_config.use_int_weight_scale
        and not layer_config.use_fused_e8m0_scale
        and (layer_config.weight_scale_group_size_n or 1) == 1
    )
    return ok, is_fp8


def _is_w4a16_n32_candidate(layer_config: LayerConfig) -> bool:
    """Return whether a LayerConfig qualifies for HCU N32 W4A16 fast-path kernels."""
    return (
        layer_config.a_dtype == layer_config.c_dtype
        and layer_config.a_dtype in (dtypes.bfloat16, dtypes.float16)
        and layer_config.b_dtype in (dtypes.uint4, dtypes.float4e0m3)
        and not layer_config.has_input_scale
        and not layer_config.has_input_scale_2
        and (layer_config.is_group_weight_scale or layer_config.is_channel_weight_scale)
        and layer_config.bs_dtype in (dtypes.float32, dtypes.bfloat16, dtypes.float16)
        and not layer_config.has_zero_point
        and not layer_config.has_bias
        and not (layer_config.is_tensor_weight_scale_2 or layer_config.is_channel_weight_scale_2)
        and not layer_config.use_int_weight_scale
        and not layer_config.use_fused_e8m0_scale
        and (layer_config.weight_scale_group_size_n or 1) == 1
    )


class HCUHeuristics(DeviceHeuristics):
    """Base heuristics and tuning policy interface for Hygon HCU architectures."""

    hip_arch: str = ""
    max_smem_size: int = 64 * 1024
    wave_size: int = 64
    default_cu_count: int = 80
    l2_cache_size_mb: float = 8.0
    hbm_bandwidth_gbps: float = 1843.2
    mmac_tops: dict[str, float] = {
        "int8": 884.7,
        "int4": 1769.4,
        "float16": 442.4,
        "bfloat16": 442.4,
    }
    b16_allowed_dtypes = [dtypes.float16, dtypes.bfloat16]
    b8_allowed_dtypes = [dtypes.int8]
    b4_allowed_dtypes: list[dtypes.DataType] = []
    supports_scale_mmac: bool = False
    masked_w4a8_shapes: frozenset[tuple[int, int]] = frozenset()

    @classmethod
    def get_device_profile(cls, *, include_grid_size: bool = True) -> DeviceProfile:
        num_cus = cls.default_cu_count
        max_smem = cls.max_smem_size
        max_threads = 2560
        max_regs = 196608
        name = cls.hip_arch or "hcu"
        if current_device is not None and getattr(current_device, "hip_arch", None):
            name = current_device.hip_arch
            if current_device.sm_count > 0:
                num_cus = current_device.sm_count
            if current_device.max_smem_size_kb > 0:
                max_smem = int(current_device.max_smem_size_kb * 1024)
            if current_device.max_threads_per_sm > 0:
                max_threads = current_device.max_threads_per_sm
            if current_device.max_registers_per_sm > 0:
                max_regs = current_device.max_registers_per_sm
        return DeviceProfile(
            name=name,
            sm_version=0,
            num_sms=num_cus if include_grid_size else None,
            max_smem_size=max_smem,
            max_threads_per_sm=max_threads,
            max_registers_per_sm=max_regs,
        )

    @classmethod
    def supports_masked_w4a8_split_k(cls, experts: int, n: int, k: int) -> bool:
        return 1 <= experts <= 64 and (n, k) in cls.masked_w4a8_shapes

    @classmethod
    def supports_w4a8_n32(cls, experts: int, n: int, k: int, *, is_dense: bool = False) -> bool:
        if not (1 <= experts <= 65535 and n > 0 and k >= 64 and k % 64 == 0 and k < 131072):
            return False
        if n % (8 if is_dense else 32) != 0:
            return False
        return ((n + 31) // 32) * 32 * k // 2 <= 2**31

    @classmethod
    def supports_w8a8_n32(
        cls, experts: int, n: int, k: int, *, is_fp8: bool = False, is_dense: bool = True,
    ) -> bool:
        if is_fp8 and dtypes.float8e4m3 not in cls.b8_allowed_dtypes:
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

    @classmethod
    def supports_w16a16_n32(cls, experts: int, n: int, k: int) -> bool:
        if cls.hip_arch not in ("gfx936", "gfx938"):
            return False
        return (
            1 <= experts <= 65535
            and n > 0
            and n % 8 == 0
            and k >= 32
            and k % 32 == 0
            and k <= 65535 * 32
            and ((n + 31) // 32) * 2048 <= 0x60000000
        )

    @classmethod
    def supports_w4a16_n32(cls, experts: int, n: int, k: int, *, group_size: int = 0) -> bool:
        if cls.hip_arch not in ("gfx936", "gfx938"):
            return False
        if not (1 <= experts <= 65535 and n >= 256 and n % 256 == 0 and k >= 64 and k % 64 == 0):
            return False
        if group_size in (0, 32, k):
            return k % (group_size or k) == 0
        return group_size > 0 and group_size % 64 == 0 and k % group_size == 0

    @staticmethod
    def supports_mxfp8_panel(layer_config: LayerConfig) -> bool:
        has_fp8_operands = (
            layer_config.a_dtype == dtypes.float8e4m3
            and layer_config.b_dtype == dtypes.float8e4m3
        )
        has_mx_scales = (
            layer_config.as_dtype == dtypes.float8e8m0
            and layer_config.bs_dtype == dtypes.float8e8m0
            and layer_config.input_scale_group_size == 32
            and layer_config.weight_scale_group_size == 32
            and layer_config.weight_scale_type == WeightScaleType.GROUP
            and (layer_config.weight_scale_group_size_n or 1) == 1
        )
        return has_fp8_operands and has_mx_scales and not layer_config.has_zero_point

    @staticmethod
    def use_integer_mmac(layer_config: LayerConfig) -> bool:
        a_dtype, b_dtype = layer_config.a_dtype, layer_config.b_dtype
        k = layer_config.shape_k - layer_config.pad_shape_k
        group_k = math.gcd(
            layer_config.weight_scale_group_size or k, layer_config.input_scale_group_size or k
        )
        if group_k > (2**31 - 1) // 16384:
            return False
        if a_dtype.is_integer_type and b_dtype in (dtypes.float4e2m1, dtypes.float4e0m3):
            return not layer_config.has_zero_point
        return (
            a_dtype.is_integer_type
            and b_dtype.is_integer_type
            and not layer_config.is_fp_zero_point
            and (not layer_config.has_zero_point or b_dtype.num_bits < 8)
        )

    @classmethod
    def use_fp8_mmac(
        cls,
        a: dtypes.DataType,
        b: dtypes.DataType,
        has_zero_point: bool = False,
        use_f16_accum: bool = False,
    ) -> bool:
        if has_zero_point or use_f16_accum or a not in (dtypes.float8e4m3, dtypes.float8e5m2):
            return False
        if a not in cls.b8_allowed_dtypes:
            return False
        return b in (
            dtypes.float8e4m3,
            dtypes.float8e5m2,
            dtypes.float4e2m1,
            dtypes.float4e0m3,
            dtypes.uint4,
        )

    @staticmethod
    def grouped_row_blocks(total_rows: int, experts: int) -> int:
        return max(1, min(1024, (total_rows + 16 * experts - 1) // (16 * experts)))

    @staticmethod
    def mixed_block_n(block_shape: tuple[int, int, int]) -> int:
        width = block_shape[1]
        return width if width in (16, 32) else 64

    @staticmethod
    def integer_panel_config(
        mode: int,
        n: int,
        experts: int,
        activation_bits: int,
        group_k: int,
        rows_hint: int,
        fp16: bool,
        half_accum: bool,
        compact_scale: bool,
        cus: int,
    ) -> tuple[int, int, int]:
        """Return waves per block, persistent blocks and 16-column tiles per wave."""
        if mode != 1 or experts > 64 or n % 32 or half_accum or (activation_bits == 16 and group_k != 32):
            return 4, 4 * cus, 1
        if 0 < rows_hint <= 2:
            return 4, 4 * cus, 1
        if activation_bits in (4, 8):
            if 0 < rows_hint <= 8:
                return 2, 8 * cus, 2
            return 4, 2 * cus, 2
        if n % 64 == 0 and rows_hint >= 8 * experts:
            return 4, 4 * cus, 4
        if compact_scale and not fp16:
            if 0 < rows_hint <= 8:
                return 2, 16 * cus, 1
            if n % 64 == 0:
                return 4, 8 * cus, 4
        if fp16:
            return 4, 16 * cus, 2
        return 2, (8 if 0 < rows_hint <= 8 else 16) * cus, 2

    @classmethod
    def mxfp8_panel_config(cls, rows_hint: int, n: int, experts: int, cus: int) -> tuple[int, int, int]:
        """Return waves per block, persistent blocks, and N tiles for MXFP8 panels."""
        n_tiles = max(1, n // 64)
        if 0 < rows_hint <= 16 * max(1, experts):
            return 4, min(4 * cus, n_tiles * max(1, experts)), 2
        return 4, 2 * cus, 4

    @classmethod
    def resolve_w4a8_persistent_ctas(
        cls,
        schedule_id: int,
        *,
        gemm_type: str,
        experts: int,
        n: int,
        rows: int,
        valid_shape_m: int = 0,
        cu_count: int | None = None,
    ) -> int:
        try:
            sched = W4A8ScheduleId(int(schedule_id))
        except ValueError:
            return 0
        spec = W4A8_SCHEDULE_SPECS.get(sched)
        if spec is None or not spec.is_persistent or spec.ctas_per_cu <= 0:
            return 0
        cus = cu_count if (cu_count and cu_count > 0) else cls.default_cu_count
        if gemm_type == "indexed":
            return max(1, min(65535, spec.ctas_per_cu * cus))
        eff_experts = max(1, experts) if gemm_type != "dense" else 1
        eff_rows = valid_shape_m if (gemm_type != "dense" and valid_shape_m > 0) else rows
        m_per_expert = max(1, (eff_rows + eff_experts - 1) // eff_experts)
        return _clamp_persistent_ctas(sched, spec.ctas_per_cu, cus, eff_experts, n, m_per_expert)

    @classmethod
    def _select_analytical_w4a8_schedule(
        cls,
        *,
        gemm_type: str,
        experts: int,
        n: int,
        k: int,
        m_per_expert: int,
        block_size: int,
        cu_count: int,
    ) -> tuple[W4A8ScheduleId, int]:
        """Return ``(schedule_id, ctas_per_cu)``; caller clamps persistent CTAs once."""
        if gemm_type == "indexed":
            if block_size in (16, 32, 64, 128) and k % 64 == 0:
                return W4A8ScheduleId.INDEXED_SLIDER_NW4, 3
            return W4A8ScheduleId.AUTO, 0

        macro_panel = n % 512 == 0 and k % 256 == 0
        if gemm_type == "dense":
            return _w4a8_dense_schedule(cls.hip_arch, m_per_expert, n, k, cu_count, macro_panel), 0

        if not macro_panel:
            return W4A8ScheduleId.AUTO, 3

        is_gfx938 = cls.hip_arch == "gfx938"
        if gemm_type == "grouped_masked":
            if is_gfx938:
                if m_per_expert <= 16:
                    if m_per_expert == 1 and experts * (n // 256) < 4 * cu_count:
                        return W4A8ScheduleId.SLIDER_BM16_BN128_BK128, 4
                    return W4A8ScheduleId.SLIDER_BM16_BK128, 4
                if m_per_expert <= 32:
                    return W4A8ScheduleId.SLIDER_BM32_BK128, 3
                if m_per_expert <= 64:
                    return W4A8ScheduleId.SLIDER_BM64_8KB, 3
                return W4A8ScheduleId.SLIDER_BM128_NW4_GN2, 3
            if m_per_expert <= 32 and experts <= 256 and (n % 256 == 0) and (k % 128 == 0):
                return W4A8ScheduleId.MASKED_SPLITK4_N32, 2
            if m_per_expert <= 16:
                return W4A8ScheduleId.SLIDER_BM16_BK128, 2
            if m_per_expert <= 32:
                return W4A8ScheduleId.SLIDER_BM32_BK128, 2
            if m_per_expert <= 64:
                return W4A8ScheduleId.SLIDER_BM64_8KB, 2
            return W4A8ScheduleId.SLIDER_BM128_NW4_GN2, 3

        if m_per_expert <= 16:
            return W4A8ScheduleId.SLIDER_BM16_BK128, 4 if is_gfx938 else 2
        if m_per_expert <= 32:
            return W4A8ScheduleId.SLIDER_BM32_BK128, 3 if is_gfx938 else 2
        if m_per_expert <= 64:
            return W4A8ScheduleId.SLIDER_BM64_8KB, 2
        if m_per_expert <= 128:
            if gemm_type == "grouped_contiguous" and experts * (n // 256) <= 12 * cu_count:
                return W4A8ScheduleId.SLIDER_BM128_NW4_GN2, 3
            if not is_gfx938 and k > 4096:
                return W4A8ScheduleId.STATIC_BM128_NW8_GN1_STREAM, 0
            return W4A8ScheduleId.SLIDER_BM64_8KB, 3

        if is_gfx938:
            return W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0

        if k > 4096:
            return W4A8ScheduleId.STATIC_BM128_NW8_GN1, 0
        # Fit active B-panels inside the shared L2 budget (60% of L2).
        l2_budget_bytes = int(cls.l2_cache_size_mb * 1024 * 1024 * 0.6)
        panel_bytes = 256 * k // 2
        if panel_bytes * 4 <= l2_budget_bytes and m_per_expert >= 384:
            return W4A8ScheduleId.STATIC_BM128_NW4_GN2, 0
        if experts <= 32:
            return W4A8ScheduleId.STATIC_BM128_NW4_GN1, 0
        return W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0

    @classmethod
    @_hcu_schedule_cache(maxsize=4096)
    def select_w4a8_lut_n32_schedule(
        cls,
        *,
        gemm_type: str,
        experts: int,
        n: int,
        k: int,
        rows: int,
        valid_shape_m: int = 0,
        cu_count: int = 80,
    ) -> tuple[int, int]:
        """Select ``(schedule_id, persistent_ctas)`` for HCU N32 4-codebook LUT W4A8 kernels."""
        cu_count = max(1, cu_count or cls.default_cu_count)
        macro_panel = n % 512 == 0 and k % 256 == 0
        if not macro_panel:
            return int(W4A8ScheduleId.AUTO), 0

        if gemm_type == "grouped_masked":
            capacity = max(1, rows // max(1, experts))
            tasks_256 = max(1, experts * (n // 256))
            if valid_shape_m <= 0:
                if capacity <= 16:
                    if experts <= 24 or (experts > 48 and k <= 4096):
                        return int(W4A8ScheduleId.SLIDER_BM16_BN128_BK128), 4 * cu_count
                    return int(W4A8ScheduleId.SLIDER_BM16_BK128), 2 * cu_count
                if experts <= 256:
                    return int(W4A8ScheduleId.MASKED_SPLITK4_N32), 3 * cu_count
                return int(W4A8ScheduleId.SLIDER_BM64_8KB), min(tasks_256, 16 * cu_count)
            m_per_expert = max(1, (valid_shape_m + max(1, experts) - 1) // max(1, experts))
            if m_per_expert <= 16:
                if experts <= 24 or (experts > 48 and k <= 4096):
                    return int(W4A8ScheduleId.SLIDER_BM16_BN128_BK128), 4 * cu_count
                return int(W4A8ScheduleId.SLIDER_BM16_BK128), 2 * cu_count
            if m_per_expert <= 32:
                if experts <= 24 or (experts > 48 and k <= 4096):
                    return int(W4A8ScheduleId.SLIDER_BM32_BN128_BK128), 4 * cu_count
                return int(W4A8ScheduleId.SLIDER_BM32_BK128), 2 * cu_count
            if m_per_expert <= 64:
                if tasks_256 <= 6 * cu_count or experts > 48:
                    return int(W4A8ScheduleId.LUT_SLIDER_BM64_BN512_BK128), 2 * cu_count
                if tasks_256 <= 7 * cu_count:
                    return int(W4A8ScheduleId.SLIDER_BM64_8KB), tasks_256
                if k >= 4096:
                    if m_per_expert <= 48:
                        return int(W4A8ScheduleId.SLIDER_BM64_8KB), 3 * cu_count
                    return int(W4A8ScheduleId.LUT_SLIDER_BM64_NW8_BK128), 6 * cu_count
                return int(W4A8ScheduleId.SLIDER_BM64_8KB), min(tasks_256, 16 * cu_count)
            if m_per_expert >= 192:
                return int(W4A8ScheduleId.STATIC_BM256_2X4_GN0), 0
            return int(W4A8ScheduleId.STATIC_BM128_NW4_GN2_STREAM), 0

        if gemm_type == "grouped_contiguous":
            eff_m = valid_shape_m if valid_shape_m > 0 else rows
            m_per_expert = max(1, (eff_m + max(1, experts) - 1) // max(1, experts))
            if m_per_expert <= 16:
                if experts <= 24 or (experts > 48 and k <= 4096):
                    return int(W4A8ScheduleId.SLIDER_BM16_BN128_BK128), 4 * cu_count
                return int(W4A8ScheduleId.SLIDER_BM16_BK128), 2 * cu_count
            if m_per_expert <= 32:
                if experts <= 24 or (experts > 48 and k <= 4096):
                    return int(W4A8ScheduleId.SLIDER_BM32_BN128_BK128), 4 * cu_count
                return int(W4A8ScheduleId.SLIDER_BM32_BK128), 2 * cu_count
            if m_per_expert <= 64:
                if experts > 48:
                    return int(W4A8ScheduleId.LUT_SLIDER_BM64_BN512_BK128), 2 * cu_count
                return int(W4A8ScheduleId.SLIDER_BM64_8KB), min(max(1, experts * (n // 256)), 16 * cu_count)
            if m_per_expert >= 192:
                return int(W4A8ScheduleId.STATIC_BM256_2X4_GN0), 0
            return int(W4A8ScheduleId.STATIC_BM128_NW4_GN4), 0

        if gemm_type == "dense":
            if rows <= 16:
                return int(W4A8ScheduleId.SLIDER_BM16_BN128_BK128), 4 * cu_count
            if rows <= 32:
                return int(W4A8ScheduleId.SLIDER_BM32_BN128_BK128), 4 * cu_count
            if rows <= 64:
                return int(W4A8ScheduleId.SLIDER_BM64_8KB), 3 * cu_count
            if rows >= 192:
                return int(W4A8ScheduleId.STATIC_BM256_2X4_GN0), 0
            return int(W4A8ScheduleId.STATIC_BM128_NW4_GN4), 0

        return int(W4A8ScheduleId.AUTO), 0

    @classmethod
    @_hcu_schedule_cache(maxsize=4096)
    def select_w4a8_n32_schedule(
        cls,
        *,
        gemm_type: str,
        experts: int,
        n: int,
        k: int,
        rows: int,
        valid_shape_m: int = 0,
        block_size: int = 1,
        cu_count: int = 80,
        out_dtype: str = "bfloat16",
    ) -> tuple[int, int]:
        """Select ``(schedule_id, persistent_ctas)`` for HCU N32 W4A8 kernels."""
        is_dense = gemm_type == "dense"
        if not cls.supports_w4a8_n32(experts, n, k, is_dense=is_dense):
            return int(W4A8ScheduleId.AUTO), 0

        cu_count = max(1, cu_count or cls.default_cu_count)
        macro_panel = n % 512 == 0 and k % 256 == 0
        unknown_masked_m = gemm_type == "grouped_masked" and valid_shape_m <= 0
        if _has_explicit_tune_selector():
            cfg_hit = _lookup_hcu_config_schedule(
                family="w4a8_int8",
                arch=cls.hip_arch,
                num_cu=cu_count,
                gemm_type=gemm_type,
                experts=experts,
                n=n,
                k=k,
                rows=rows,
                valid_shape_m=valid_shape_m,
                block_size=block_size,
                out_dtype=out_dtype,
                include_builtin_layers=not unknown_masked_m,
            )
            if cfg_hit is not None:
                return cfg_hit
        if not is_dense and _has_legacy_workload_policy():
            tuned = workload_schedule(
                "moe", cls.hip_arch, gemm_type, experts, n, k, rows, valid_shape_m, cu_count,
            )
            if tuned is not None:
                from humming.tune.hcu_config import set_last_decision_source

                set_last_decision_source("legacy_workload_policy")
                return tuned
        if not unknown_masked_m:
            pool_hit = _lookup_hcu_config_schedule(
                family="w4a8_int8",
                arch=cls.hip_arch,
                num_cu=cu_count,
                gemm_type=gemm_type,
                experts=experts,
                n=n,
                k=k,
                rows=rows,
                valid_shape_m=valid_shape_m,
                block_size=block_size,
                out_dtype=out_dtype,
                include_builtin_layers=True,
            )
            if pool_hit is not None:
                return pool_hit
        _record_analytical_fallback(
            family="w4a8_int8",
            arch=cls.hip_arch,
            gemm_type=gemm_type,
            experts=experts,
            n=n,
            k=k,
            block_size=block_size,
        )
        if is_dense:
            if 0 < rows <= 64 or not macro_panel:
                return int(_w4a8_dense_schedule(cls.hip_arch, rows, n, k, cu_count, macro_panel)), 0
            # Dense legality uses physical rows so Decode (40..56) is never dispatched for physical M > 64.
            sched_id, persistent_ctas = cls._lookup_policy(
                gemm_type=gemm_type,
                experts=1,
                n=n,
                k=k,
                m_per_expert=max(1, rows),
                block_size=block_size,
                cu_count=cu_count,
            )
            if sched_id == W4A8ScheduleId.DENSE_SPLITK4_N32:
                sched_id = _w4a8_dense_schedule(cls.hip_arch, rows, n, k, cu_count, macro_panel)
                persistent_ctas = 0
            return int(sched_id), persistent_ctas
        if gemm_type == "indexed":
            if not macro_panel:
                if block_size in (16, 32, 64, 128) and rows * k < (1 << 31):
                    return int(W4A8ScheduleId.INDEXED_SLIDER_NW4), 3 * cu_count
                return int(W4A8ScheduleId.AUTO), 0
            sched_id, ctas_per_cu = cls._lookup_indexed_policy(experts, n, k, rows, block_size, cu_count)
            return int(sched_id), ctas_per_cu
        if not macro_panel:
            return int(W4A8ScheduleId.AUTO), 3 * cu_count

        if gemm_type == "grouped_masked" and valid_shape_m <= 0:
            capacity = max(1, rows // max(1, experts))
            if cls.hip_arch != "gfx938" and capacity <= 32 and experts <= 256 and (n % 256 == 0) and (k % 128 == 0):
                return int(W4A8ScheduleId.MASKED_SPLITK4_N32), _clamp_persistent_ctas(
                    W4A8ScheduleId.MASKED_SPLITK4_N32, 2, cu_count, experts, n, capacity
                )
            if capacity <= 16:
                mult = 4 if cls.hip_arch == "gfx938" else 2
                return int(W4A8ScheduleId.SLIDER_BM16_BK128), _clamp_persistent_ctas(
                    W4A8ScheduleId.SLIDER_BM16_BK128, mult, cu_count, experts, n, capacity
                )
            if capacity <= 32:
                return int(W4A8ScheduleId.SLIDER_BM32_BK128), _clamp_persistent_ctas(
                    W4A8ScheduleId.SLIDER_BM32_BK128, 2, cu_count, experts, n, capacity
                )
            return int(W4A8ScheduleId.SLIDER_ADAPT), _clamp_persistent_ctas(
                W4A8ScheduleId.SLIDER_ADAPT, 3, cu_count, experts, n, capacity
            )

        effective_rows = valid_shape_m if valid_shape_m > 0 else rows
        m_per_expert = max(1, math.ceil(max(1, effective_rows) / max(1, experts)))
        sched_id, persistent_ctas = cls._lookup_policy(
            gemm_type=gemm_type,
            experts=experts,
            n=n,
            k=k,
            m_per_expert=m_per_expert,
            block_size=block_size,
            cu_count=cu_count,
        )
        return int(sched_id), persistent_ctas

    @classmethod
    def _lookup_indexed_policy(
        cls,
        experts: int,
        n: int,
        k: int,
        rows: int,
        block_size: int,
        cu_count: int,
    ) -> tuple[W4A8ScheduleId, int]:
        if block_size in (16, 32, 64, 128) and k % 256 == 0:
            return W4A8ScheduleId.INDEXED_SLIDER_NW4, 3 * cu_count
        return W4A8ScheduleId.AUTO, 0

    @classmethod
    def _lookup_policy(
        cls,
        *,
        gemm_type: str,
        experts: int,
        n: int,
        k: int,
        m_per_expert: int,
        block_size: int,
        cu_count: int,
    ) -> tuple[W4A8ScheduleId, int]:
        sched_id, ctas_per_cu = cls._select_analytical_w4a8_schedule(
            gemm_type=gemm_type,
            experts=experts,
            n=n,
            k=k,
            m_per_expert=m_per_expert,
            block_size=block_size,
            cu_count=cu_count,
        )
        ctas = _clamp_persistent_ctas(sched_id, ctas_per_cu, cu_count, experts, n, m_per_expert)
        return sched_id, ctas

    @classmethod
    def resolve_w8a8_persistent_ctas(
        cls,
        schedule_id: int,
        *,
        gemm_type: str,
        experts: int,
        n: int,
        rows: int,
        valid_shape_m: int = 0,
        cu_count: int | None = None,
    ) -> int:
        return cls.resolve_w4a8_persistent_ctas(
            schedule_id,
            gemm_type=gemm_type,
            experts=experts,
            n=n,
            rows=rows,
            valid_shape_m=valid_shape_m,
            cu_count=cu_count,
        )

    @classmethod
    def _select_analytical_w8a8_schedule(
        cls,
        *,
        gemm_type: str,
        experts: int,
        n: int,
        k: int,
        m_per_expert: int,
        block_size: int,
        cu_count: int,
        is_fp8: bool = False,
    ) -> tuple[W8A8ScheduleId, int]:
        """Return ``(schedule_id, ctas_per_cu)`` for W8A8; caller clamps persistent CTAs once."""
        if gemm_type == "indexed":
            if block_size in (16, 32, 64, 128) and k % 64 == 0 and n % 256 == 0:
                return W8A8ScheduleId.INDEXED_SLIDER_NW4, 3
            return W8A8ScheduleId.AUTO, 0

        if gemm_type == "dense" and m_per_expert <= 64:
            return W8A8ScheduleId.DENSE_SPLITK4_N32, 0

        is_gfx938 = cls.hip_arch == "gfx938"
        can_nw8 = (n % 512) == 0

        if gemm_type == "grouped_masked":
            if not is_gfx938 and m_per_expert <= 32 and experts <= 256 and (n % 32 == 0) and (k % 64 == 0):
                return W8A8ScheduleId.MASKED_SPLITK4_N32, 2
            if m_per_expert <= 16:
                return W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 6 if is_gfx938 else 2
            if m_per_expert <= 32:
                return W8A8ScheduleId.SLIDER_BM32_BN128_BK128, 3 if is_gfx938 else 2
            if m_per_expert <= 64:
                return W8A8ScheduleId.SLIDER_BM64_8KB, 2
            return W8A8ScheduleId.SLIDER_BM128_NW4_GN2, 3

        if m_per_expert <= 16:
            return W8A8ScheduleId.SLIDER_BM16_BN128_BK128, 4 if is_gfx938 else 2
        if m_per_expert <= 32:
            return W8A8ScheduleId.SLIDER_BM32_BK128, 3 if is_gfx938 else 2
        if m_per_expert <= 64:
            return W8A8ScheduleId.SLIDER_BM64_8KB, 3 if is_gfx938 else 2
        if m_per_expert <= 128:
            if gemm_type == "grouped_contiguous" and experts * (n // 256) <= 12 * cu_count:
                return W8A8ScheduleId.SLIDER_BM128_NW4_GN2, 3 if is_gfx938 else 2
            return W8A8ScheduleId.STATIC_BM128_NW4_GN1, 0

        if gemm_type == "dense":
            if not is_gfx938 and can_nw8 and n >= 16384 and k > 4096 and m_per_expert >= 4096:
                return W8A8ScheduleId.SLIDER_BM128_NW8_GN2, 2
            if not is_gfx938 and can_nw8 and k >= 8192 and m_per_expert >= 2048:
                return W8A8ScheduleId.STATIC_BM128_NW8_GN0, 0
            if is_gfx938 and is_fp8 and can_nw8 and (k % 128 == 0) and m_per_expert >= 2048:
                return W8A8ScheduleId.STATIC_BM128_NW8_BK128_GN0, 0
            if n >= 8192 or m_per_expert >= 2048:
                return W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0
            return W8A8ScheduleId.STATIC_BM128_NW4_GN1, 0

        if is_gfx938:
            if is_fp8 and can_nw8 and (k % 128 == 0):
                schedule_id = (
                    W8A8ScheduleId.STATIC_BM128_NW8_BK128_GN2
                    if experts >= 48
                    else W8A8ScheduleId.STATIC_BM128_NW8_BK128_GN0
                )
                return schedule_id, 0
            if m_per_expert >= 1536 and experts <= 32 and n >= 4096:
                return W8A8ScheduleId.STATIC_BM128_NW4_GN4, 0
            return W8A8ScheduleId.STATIC_BM128_NW4_GN1, 0

        if can_nw8 and k > 4096:
            return W8A8ScheduleId.STATIC_BM128_NW8_GN1, 0
        l2_budget_bytes = int(cls.l2_cache_size_mb * 1024 * 1024 * 0.6)
        panel_bytes = 256 * k
        if panel_bytes * 4 <= l2_budget_bytes and m_per_expert >= 384:
            return W8A8ScheduleId.STATIC_BM128_NW4_GN2, 0
        if experts <= 32:
            return W8A8ScheduleId.STATIC_BM128_NW4_GN1, 0
        return W8A8ScheduleId.STATIC_BM128_NW4_GN0, 0

    @classmethod
    def _lookup_w8a8_indexed_policy(
        cls,
        experts: int,
        n: int,
        k: int,
        rows: int,
        block_size: int,
        cu_count: int,
    ) -> tuple[W8A8ScheduleId, int]:
        del experts, rows
        if block_size in (16, 32, 64, 128) and k % 64 == 0 and n % 256 == 0:
            return W8A8ScheduleId.INDEXED_SLIDER_NW4, 3 * cu_count
        return W8A8ScheduleId.AUTO, 0

    @classmethod
    def _lookup_w8a8_policy(
        cls,
        *,
        gemm_type: str,
        experts: int,
        n: int,
        k: int,
        m_per_expert: int,
        block_size: int,
        cu_count: int,
        is_fp8: bool = False,
    ) -> tuple[W8A8ScheduleId, int]:
        sched_id, ctas_per_cu = cls._select_analytical_w8a8_schedule(
            gemm_type=gemm_type,
            experts=experts,
            n=n,
            k=k,
            m_per_expert=m_per_expert,
            block_size=block_size,
            cu_count=cu_count,
            is_fp8=is_fp8,
        )
        eff_e = 1 if gemm_type == "dense" else experts
        return sched_id, _clamp_persistent_ctas(sched_id, ctas_per_cu, cu_count, eff_e, n, m_per_expert)

    @classmethod
    @_hcu_schedule_cache(maxsize=4096)
    def select_w8a8_n32_schedule(
        cls,
        *,
        gemm_type: str,
        experts: int,
        n: int,
        k: int,
        rows: int,
        valid_shape_m: int = 0,
        block_size: int = 1,
        cu_count: int = 80,
        is_fp8: bool = False,
        bf16_output: bool = True,
        is_compact_fp8: bool = False,
    ) -> tuple[int, int]:
        """Select ``(schedule_id, persistent_ctas)`` for HCU N32 W8A8 kernels."""
        dense = gemm_type == "dense"
        if not cls.supports_w8a8_n32(experts, n, k, is_fp8=is_fp8, is_dense=dense):
            return int(W8A8ScheduleId.AUTO), 0

        cu_count = max(1, cu_count or cls.default_cu_count)
        if is_compact_fp8:
            # FMT 2..4 (mixed/E5M2 FP8) use a compact instantiation tier; keep AUTO (0) plus CTA hint.
            if gemm_type == "indexed" and block_size in (16, 32, 64, 128) and n % 256 == 0:
                return int(W8A8ScheduleId.AUTO), 3 * cu_count
            if gemm_type in ("grouped_masked", "grouped_contiguous"):
                return int(W8A8ScheduleId.AUTO), 3 * cu_count
            return int(W8A8ScheduleId.AUTO), 0

        w8_family = "w8a8_fp8" if is_fp8 else "w8a8_int8"
        w8_out_dtype = "bfloat16" if bf16_output else "float16"
        unknown_masked_m = gemm_type == "grouped_masked" and valid_shape_m <= 0
        if _has_explicit_tune_selector():
            cfg_hit = _lookup_hcu_config_schedule(
                family=w8_family,
                arch=cls.hip_arch,
                num_cu=cu_count,
                gemm_type=gemm_type,
                experts=experts,
                n=n,
                k=k,
                rows=rows,
                valid_shape_m=valid_shape_m,
                block_size=block_size,
                out_dtype=w8_out_dtype,
                is_compact_fp8=is_compact_fp8,
                include_builtin_layers=not unknown_masked_m,
            )
            if cfg_hit is not None:
                return cfg_hit
        if _has_legacy_workload_policy():
            if dense and bf16_output and not is_fp8 and experts in (0, 1):
                tuned = workload_schedule("dense", cls.hip_arch, gemm_type, experts, n, k, rows, 0, cu_count)
                if tuned is not None:
                    norm = _w8a8_dense_override_legal(
                        cls.hip_arch, is_fp8, bf16_output, rows, n, k, tuned[0], tuned[1],
                    )
                    if norm is not None:
                        from humming.tune.hcu_config import set_last_decision_source

                        set_last_decision_source("legacy_workload_policy")
                        return norm
            elif not dense:
                tuned = workload_schedule(
                    "moe", cls.hip_arch, gemm_type, experts, n, k, rows, valid_shape_m, cu_count,
                )
                if tuned is not None:
                    from humming.tune.hcu_config import set_last_decision_source

                    set_last_decision_source("legacy_workload_policy")
                    return tuned
        if not unknown_masked_m:
            pool_hit = _lookup_hcu_config_schedule(
                family=w8_family,
                arch=cls.hip_arch,
                num_cu=cu_count,
                gemm_type=gemm_type,
                experts=experts,
                n=n,
                k=k,
                rows=rows,
                valid_shape_m=valid_shape_m,
                block_size=block_size,
                out_dtype=w8_out_dtype,
                is_compact_fp8=is_compact_fp8,
                include_builtin_layers=True,
            )
            if pool_hit is not None:
                return pool_hit
        _record_analytical_fallback(
            family=w8_family,
            arch=cls.hip_arch,
            gemm_type=gemm_type,
            experts=experts,
            n=n,
            k=k,
            block_size=block_size,
        )
        strided = gemm_type == "grouped_strided"
        projection = cls.hip_arch == "gfx936" and bf16_output and not is_fp8
        if dense:
            if cls.hip_arch == "gfx938" and experts in (0, 1):
                if bf16_output and not is_fp8:
                    decode = 0 < rows <= 48
                    if decode:
                        buckets = GFX938_W8A8_INT8_DENSE_TABLE.get((n, k))
                        if buckets is None:
                            return int(_gfx938_w8_dense_schedule(rows, n, k)), 0
                        schedule, ctas_per_cu = _lookup_bucket(buckets, rows)
                        return int(schedule), _clamp_persistent_ctas(schedule, ctas_per_cu, cu_count, 1, n, rows)
                    if cu_count == 64 and rows > 48:
                        for upper, schedule, ctas_per_cu in GFX938_W8A8_INT8_PREFILL_TABLE.get((n, k), ()):
                            if rows <= upper:
                                # Keep the persistent grid identical for point and cached queries.
                                grid = _clamp_persistent_ctas(schedule, ctas_per_cu, cu_count, 1, n, upper)
                                return int(schedule), grid
                if 0 < rows <= 64:
                    return int(_gfx938_w8_dense_schedule(rows, n, k, is_fp8=is_fp8, bf16_output=bf16_output)), 0
                if n % 256 != 0:
                    return int(
                        W8A8ScheduleId.W8_DENSE_PREFILL_BM64_BN128
                        if rows <= 128
                        else W8A8ScheduleId.W8_DENSE_PREFILL_BM128_BN128
                    ), 0
            elif cls.hip_arch == "gfx936" and not is_fp8 and experts in (0, 1):
                in_legacy_proj = bf16_output and (n, k) in _GFX936_W8_DENSE
                in_short_k_proj = (
                    bf16_output
                    and n % 256 == 0
                    and k % 256 == 0
                    and k <= 2048
                    and n * k < (1 << 31)
                    and 32 < rows <= 64
                    and (n // 32) <= 2 * cu_count
                )
                if not in_legacy_proj and not in_short_k_proj:
                    if 0 < rows <= 64:
                        return int(_gfx936_w8_dense_schedule(rows, n, k, bf16_output=bf16_output)), 0
                    if n % 256 != 0:
                        return int(
                            W8A8ScheduleId.W8_DENSE_PREFILL_BM64_BN128
                            if rows <= 128
                            else W8A8ScheduleId.W8_DENSE_PREFILL_BM128_BN128
                        ), 0
        if strided:
            m_strided = rows // max(1, experts)
            tile_rows = min(max(1, m_strided), 128)
            if ((tile_rows - 1) * max(1, experts) + 1) * k >= 2**31:
                return int(W8A8ScheduleId.AUTO), 0
        if projection and (dense or strided):
            m = rows if dense else rows // experts
            if dense and cu_count == 80 and 1 <= m <= 2 and (n, k) == (32768, 1280):
                return int(W8A8ScheduleId.W8_PROJECT_GEMV), 0
            # Limit new dense candidates to the aligned projection ABI. A wide
            # CTA covers 512 columns and needs several waves of CTAs per CU.
            aligned = n % 256 == 0 and k % 256 == 0 and n * k < (1 << 31)
            if dense and aligned and 0 < m <= 64 and n % 512 == 0 and n // 512 >= 3 * cu_count:
                return int(W8A8ScheduleId.W8_PROJECT_WIDE), 0
            # Count the independent N32 panels across groups. Interleaved rows
            # with irregular K keep the existing ROWS crossover at M=48.
            panels = (n // 32) * (experts if strided else 1)
            use_buffer = dense or (k & (k - 1)) == 0
            if aligned and use_buffer and 32 < m <= 64 and panels <= 2 * cu_count:
                return int(W8A8ScheduleId.W8_PROJECT_SPLITK), 0
        if projection and (strided or (dense and (n, k) in _GFX936_W8_DENSE)):
            if dense and (n, k) in _GFX936_W8_PARTIAL_N:
                if k == 5120 or (k == 256 and m > 96):
                    return int(W8A8ScheduleId.W8_PROJECT_VOCAB), 0
                if k == 256 and 32 < m <= 96:
                    return int(W8A8ScheduleId.W8_PROJECT_ROWS), 0
                return int(W8A8ScheduleId.W8_PROJECT_SHORT_K), 0
            # Narrow Flash Q/KV projections need multiple CTA rows even at M=96.
            split_limit = 96 if dense and k == 5120 and n <= 1792 else 48
            if m <= split_limit and n < 16384:
                return int(W8A8ScheduleId.W8_PROJECT_SPLITK), 0
            if m <= 96:
                if dense and m > 64 and n >= 16384:
                    return int(W8A8ScheduleId.W8_PROJECT_WIDE), 0
                return int(W8A8ScheduleId.W8_PROJECT_ROWS), 0
            if dense and (n, k) == (4608, 5120):
                return int(W8A8ScheduleId.W8_PROJECT_WIDE), 0
            if dense and n in (20480, 25600) and k == 6144:
                sched = W8A8ScheduleId.W8_PROJECT_PERSISTENT
                return int(sched), _clamp_persistent_ctas(sched, 2, cu_count, 1, n, m)
            if dense and n <= 512:
                return int(W8A8ScheduleId.W8_PROJECT_NARROW), 0
            return int(W8A8ScheduleId.W8_PROJECT), 0

        if gemm_type == "indexed":
            sched_id, ctas = cls._lookup_w8a8_indexed_policy(experts, n, k, rows, block_size, cu_count)
            return int(sched_id), ctas

        if gemm_type == "grouped_masked" and valid_shape_m <= 0:
            capacity = max(1, rows // max(1, experts))
            if cls.hip_arch != "gfx938" and capacity <= 32 and experts <= 256 and (n % 32 == 0) and (k % 64 == 0):
                return int(W8A8ScheduleId.MASKED_SPLITK4_N32), _clamp_persistent_ctas(
                    W8A8ScheduleId.MASKED_SPLITK4_N32, 2, cu_count, experts, n, capacity
                )
            if capacity <= 16:
                mult = 6 if cls.hip_arch == "gfx938" else 4
                return int(W8A8ScheduleId.SLIDER_BM16_BN128_BK128), _clamp_persistent_ctas(
                    W8A8ScheduleId.SLIDER_BM16_BN128_BK128, mult, cu_count, experts, n, capacity
                )
            if capacity <= 32:
                mult = 4 if cls.hip_arch == "gfx938" else 3
                return int(W8A8ScheduleId.SLIDER_BM32_BN128_BK128), _clamp_persistent_ctas(
                    W8A8ScheduleId.SLIDER_BM32_BN128_BK128, mult, cu_count, experts, n, capacity
                )
            return int(W8A8ScheduleId.SLIDER_ADAPT), _clamp_persistent_ctas(
                W8A8ScheduleId.SLIDER_ADAPT, 3, cu_count, experts, n, capacity
            )

        effective_rows = valid_shape_m if (not dense and valid_shape_m > 0) else rows
        m_per_expert = max(1, math.ceil(max(1, effective_rows) / max(1, experts)))
        sched_id, persistent_ctas = cls._lookup_w8a8_policy(
            gemm_type=gemm_type,
            experts=experts,
            n=n,
            k=k,
            m_per_expert=m_per_expert,
            block_size=block_size,
            cu_count=cu_count,
            is_fp8=is_fp8,
        )
        return int(sched_id), persistent_ctas

    @classmethod
    def resolve_w4a16_persistent_ctas(
        cls,
        schedule_id: int,
        *,
        gemm_type: str,
        experts: int,
        n: int,
        rows: int,
        valid_shape_m: int = 0,
        cu_count: int | None = None,
    ) -> int:
        try:
            sched = W4A16ScheduleId(int(schedule_id))
        except ValueError:
            return 0
        spec = W4A16_SCHEDULE_SPECS.get(sched)
        if spec is None or not spec.is_persistent or spec.ctas_per_cu <= 0:
            return 0
        cus = cu_count if (cu_count and cu_count > 0) else cls.default_cu_count
        ctas_per_cu = min(spec.ctas_per_cu, 2) if spec.block_m >= 128 else spec.ctas_per_cu
        if gemm_type == "indexed":
            return max(1, min(65535, ctas_per_cu * cus))
        eff_experts = max(1, experts) if gemm_type != "dense" else 1
        eff_rows = valid_shape_m if (gemm_type != "dense" and valid_shape_m > 0) else rows
        m_per_expert = max(1, (eff_rows + eff_experts - 1) // eff_experts)
        return _clamp_persistent_ctas(sched, ctas_per_cu, cus, eff_experts, n, m_per_expert)

    @classmethod
    def _select_analytical_w4a16_schedule(
        cls,
        *,
        gemm_type: str,
        experts: int,
        n: int,
        k: int,
        group_size: int,
        m_per_expert: int,
        block_size: int,
        cu_count: int,
    ) -> tuple[W4A16ScheduleId, int]:
        """Return ``(schedule_id, ctas_per_cu)`` for W4A16; caller clamps persistent CTAs once."""
        del group_size
        if gemm_type == "indexed":
            if block_size in (16, 32, 64, 128) and k % 64 == 0 and n % 256 == 0:
                return W4A16ScheduleId.INDEXED_SLIDER_NW4, 3
            return W4A16ScheduleId.AUTO, 0

        if gemm_type == "dense":
            if m_per_expert <= 16 and k % 256 == 0:
                return W4A16ScheduleId.DENSE_SPLITK4_N32, 0
            if m_per_expert <= 64:
                return W4A16ScheduleId.SLIDER_BM32_BN128_BK128, 3

        is_gfx938 = cls.hip_arch == "gfx938"

        if gemm_type == "grouped_masked":
            if not is_gfx938 and m_per_expert <= 4 and experts <= 64 and k >= 4096 and k % 256 == 0:
                return W4A16ScheduleId.MASKED_SPLITK4_N32, 0
            if m_per_expert <= 10:
                return W4A16ScheduleId.SLIDER_BM16_BK128, 8
            if m_per_expert <= 64:
                return W4A16ScheduleId.SLIDER_ADAPT, 4
            return W4A16ScheduleId.STATIC_BM128_NW4_GN0 if is_gfx938 else W4A16ScheduleId.STATIC_BM128_NW4_GN1, 0

        if m_per_expert <= 16:
            return (
                (W4A16ScheduleId.SLIDER_BM16_BK128, 8)
                if is_gfx938
                else (W4A16ScheduleId.SLIDER_BM16_BN128_BK128, 4)
            )
        if m_per_expert <= 32:
            return W4A16ScheduleId.SLIDER_BM32_BK128, 3
        if m_per_expert <= 64:
            return W4A16ScheduleId.SLIDER_BM64_8KB, 3
        if m_per_expert <= 128:
            if gemm_type == "grouped_contiguous" and experts * (n // 256) <= 12 * cu_count:
                return W4A16ScheduleId.SLIDER_BM128_NW4_GN2, 2
            return W4A16ScheduleId.STATIC_BM128_NW4_GN0, 0

        if gemm_type == "dense":
            if not is_gfx938 and n >= 16384:
                return W4A16ScheduleId.STATIC_BM128_NW4_GN4, 0
            return W4A16ScheduleId.STATIC_BM128_NW4_GN0, 0

        if is_gfx938 and k >= 6144:
            return W4A16ScheduleId.STATIC_BM128_NW4_GN4, 0
        return W4A16ScheduleId.STATIC_BM128_NW4_GN0 if n <= 5120 else W4A16ScheduleId.STATIC_BM128_NW4_GN1, 0

    @classmethod
    def _lookup_w4a16_indexed_policy(
        cls,
        experts: int,
        n: int,
        k: int,
        rows: int,
        block_size: int,
        cu_count: int,
    ) -> tuple[W4A16ScheduleId, int]:
        del experts, rows
        if block_size in (16, 32, 64, 128) and k % 64 == 0 and n % 256 == 0:
            return W4A16ScheduleId.INDEXED_SLIDER_NW4, 3 * cu_count
        return W4A16ScheduleId.AUTO, 0

    @classmethod
    def _lookup_w4a16_policy(
        cls,
        *,
        gemm_type: str,
        experts: int,
        n: int,
        k: int,
        group_size: int,
        m_per_expert: int,
        block_size: int,
        cu_count: int,
    ) -> tuple[W4A16ScheduleId, int]:
        sched_id, ctas_per_cu = cls._select_analytical_w4a16_schedule(
            gemm_type=gemm_type,
            experts=experts,
            n=n,
            k=k,
            group_size=group_size,
            m_per_expert=m_per_expert,
            block_size=block_size,
            cu_count=cu_count,
        )
        eff_e = 1 if gemm_type == "dense" else experts
        return sched_id, _clamp_w4a16_persistent_ctas(sched_id, ctas_per_cu, cu_count, eff_e, n, m_per_expert)

    @classmethod
    @_hcu_schedule_cache(maxsize=4096)
    def select_w4a16_n32_schedule(
        cls,
        *,
        gemm_type: str,
        experts: int,
        n: int,
        k: int,
        group_size: int = 0,
        rows: int,
        valid_shape_m: int = 0,
        block_size: int = 1,
        cu_count: int = 80,
        out_dtype: str = "bfloat16",
    ) -> tuple[int, int]:
        """Select ``(schedule_id, persistent_ctas)`` for HCU N32 W4A16 kernels."""
        if not cls.supports_w4a16_n32(experts, n, k, group_size=group_size):
            return int(W4A16ScheduleId.AUTO), 0

        cu_count = max(1, cu_count or cls.default_cu_count)
        unknown_masked_m = gemm_type == "grouped_masked" and valid_shape_m <= 0
        if _has_explicit_tune_selector():
            cfg_hit = _lookup_hcu_config_schedule(
                family="w4a16_bf16",
                arch=cls.hip_arch,
                num_cu=cu_count,
                gemm_type=gemm_type,
                experts=experts,
                n=n,
                k=k,
                rows=rows,
                valid_shape_m=valid_shape_m,
                group_size=group_size,
                block_size=block_size,
                out_dtype=out_dtype,
                include_builtin_layers=not unknown_masked_m,
            )
            if cfg_hit is not None:
                return cfg_hit
        if not unknown_masked_m:
            pool_hit = _lookup_hcu_config_schedule(
                family="w4a16_bf16",
                arch=cls.hip_arch,
                num_cu=cu_count,
                gemm_type=gemm_type,
                experts=experts,
                n=n,
                k=k,
                rows=rows,
                valid_shape_m=valid_shape_m,
                group_size=group_size,
                block_size=block_size,
                out_dtype=out_dtype,
                include_builtin_layers=True,
            )
            if pool_hit is not None:
                return pool_hit
        _record_analytical_fallback(
            family="w4a16_bf16",
            arch=cls.hip_arch,
            gemm_type=gemm_type,
            experts=experts,
            n=n,
            k=k,
            group_size=group_size,
            block_size=block_size,
        )
        if gemm_type == "indexed":
            sched_id, ctas = cls._lookup_w4a16_indexed_policy(experts, n, k, rows, block_size, cu_count)
            return int(sched_id), ctas

        if gemm_type == "grouped_masked" and valid_shape_m <= 0:
            capacity = max(1, rows // max(1, experts))
            if capacity <= 16:
                mult = 4 if cls.hip_arch == "gfx938" else 3
                return int(W4A16ScheduleId.SLIDER_BM16_BN128_BK128), _clamp_persistent_ctas(
                    W4A16ScheduleId.SLIDER_BM16_BN128_BK128, mult, cu_count, experts, n, capacity
                )
            if capacity <= 32:
                mult = 3 if cls.hip_arch == "gfx938" else 2
                return int(W4A16ScheduleId.SLIDER_BM32_BN128_BK128), _clamp_persistent_ctas(
                    W4A16ScheduleId.SLIDER_BM32_BN128_BK128, mult, cu_count, experts, n, capacity
                )
            return int(W4A16ScheduleId.SLIDER_ADAPT), _clamp_persistent_ctas(
                W4A16ScheduleId.SLIDER_ADAPT, 3, cu_count, experts, n, capacity
            )

        effective_rows = valid_shape_m if (gemm_type != "dense" and valid_shape_m > 0) else rows
        m_per_expert = max(1, math.ceil(max(1, effective_rows) / max(1, experts)))
        sched_id, persistent_ctas = cls._lookup_w4a16_policy(
            gemm_type=gemm_type,
            experts=experts,
            n=n,
            k=k,
            group_size=group_size,
            m_per_expert=m_per_expert,
            block_size=block_size,
            cu_count=cu_count,
        )
        return int(sched_id), persistent_ctas

    @classmethod
    @_hcu_schedule_cache(maxsize=4096)
    def select_w16a16_n32_schedule(
        cls,
        *,
        gemm_type: str,
        experts: int,
        n: int,
        k: int,
        rows: int,
        valid_shape_m: int = 0,
        block_size: int = 1,
        cu_count: int = 80,
        ws_bytes: int = 16 * 1024 * 1024,
        out_dtype: str = "bfloat16",
    ) -> tuple[int, int]:
        """Select ``(W16A16ScheduleId, persistent_ctas)`` in W16A16's isolated namespace."""
        from humming.ops.hip_w16a16 import (
            W16A16ScheduleId,
            _select_analytical_w16a16_schedule,
            w16a16_workspace_bytes,
        )

        if not cls.supports_w16a16_n32(max(1, experts), n, k):
            return int(W16A16ScheduleId.AUTO), 0
        cus = max(1, cu_count or cls.default_cu_count)
        unknown_masked_m = gemm_type == "grouped_masked" and valid_shape_m <= 0
        groups_ws = 1 if gemm_type == "dense" else (max(1, experts) if gemm_type in ("batched", "grouped_strided") else 1)
        m_ws = rows if gemm_type == "dense" else (rows // max(1, experts) if gemm_type in ("batched", "grouped_strided") else rows)
        if _has_explicit_tune_selector():
            cfg_hit = _lookup_hcu_config_schedule(
                family="w16a16",
                arch=cls.hip_arch,
                num_cu=cus,
                gemm_type=gemm_type,
                experts=max(1, experts),
                n=n,
                k=k,
                rows=rows,
                valid_shape_m=valid_shape_m,
                block_size=block_size,
                out_dtype=out_dtype,
                include_builtin_layers=not unknown_masked_m,
            )
            if cfg_hit is not None and w16a16_workspace_bytes(m_ws, n, cfg_hit[0], groups_ws) <= ws_bytes:
                return cfg_hit
        if not unknown_masked_m:
            pool_hit = _lookup_hcu_config_schedule(
                family="w16a16",
                arch=cls.hip_arch,
                num_cu=cus,
                gemm_type=gemm_type,
                experts=max(1, experts),
                n=n,
                k=k,
                rows=rows,
                valid_shape_m=valid_shape_m,
                block_size=block_size,
                out_dtype=out_dtype,
                include_builtin_layers=True,
            )
            if pool_hit is not None and w16a16_workspace_bytes(m_ws, n, pool_hit[0], groups_ws) <= ws_bytes:
                return pool_hit
        _record_analytical_fallback(
            family="w16a16",
            arch=cls.hip_arch,
            gemm_type=gemm_type,
            experts=max(1, experts),
            n=n,
            k=k,
            block_size=block_size,
        )
        return _select_analytical_w16a16_schedule(
            arch=cls.hip_arch,
            gemm_type=gemm_type,
            experts=max(1, experts),
            n=n,
            k=k,
            rows=rows,
            valid_shape_m=valid_shape_m,
            block_size=block_size,
            cu_count=cus,
            ws_bytes=ws_bytes,
        )

    @classmethod
    def resolve_w16a16_persistent_ctas(
        cls,
        schedule_id: int,
        *,
        cu_count: int | None = None,
    ) -> int:
        """Resolve persistent CTA grid for an explicit W16A16 schedule."""
        from humming.ops.hip_w16a16 import W16A16_SCHEDULE_SPECS, W16A16ScheduleId

        try:
            sid = W16A16ScheduleId(int(schedule_id))
        except ValueError:
            return 0
        spec = W16A16_SCHEDULE_SPECS.get(sid)
        if spec is None or not spec.is_persistent or spec.ctas_per_cu <= 0:
            return 0
        cus = cu_count if (cu_count and cu_count > 0) else cls.default_cu_count
        return max(1, min(65535, spec.ctas_per_cu * cus))

    @classmethod
    def select_masked_w4a8_mode(cls, layer_config: LayerConfig, shape_m: int) -> bool:
        """Return whether masked Gate+Up should use the shared activation LDS kernel."""
        n = layer_config.shape_n - layer_config.pad_shape_n
        k = layer_config.shape_k - layer_config.pad_shape_k
        experts = layer_config.num_experts or 1
        return (
            cls.supports_masked_w4a8_split_k(experts, n, k)
            and k == 4096
            and shape_m <= 16 * experts
        )

    @classmethod
    def small_m_limit(cls, layer_config: LayerConfig) -> int:
        return 0

    @classmethod
    def _m_bucket_boundaries(cls, layer_config: LayerConfig, gemm_type: GemmType) -> list[int]:
        experts = layer_config.num_experts or 1
        n = layer_config.shape_n - layer_config.pad_shape_n
        k = layer_config.shape_k - layer_config.pad_shape_k
        limit = cls.small_m_limit(layer_config)
        is_w4 = _is_w4a8_n32_candidate(layer_config) and cls.supports_w4a8_n32(
            experts, n, k, is_dense=gemm_type == GemmType.DENSE,
        )
        w8_cand, w8_fp8 = _is_w8a8_n32_candidate(layer_config)
        is_w8 = w8_cand and cls.supports_w8a8_n32(
            experts, n, k, is_fp8=w8_fp8, is_dense=gemm_type == GemmType.DENSE,
        )
        is_w4a16 = _is_w4a16_n32_candidate(layer_config) and cls.supports_w4a16_n32(
            experts, n, k, group_size=layer_config.weight_scale_group_size or 0
        )
        if not (is_w4 or is_w8 or is_w4a16):
            return [limit] if limit > 0 else []

        if gemm_type == GemmType.INDEXED:
            raw_bounds: list[int] = []
        elif gemm_type == GemmType.DENSE:
            raw_bounds = [16, 32, 64, 128, 512, 2048]
            if is_w8 and cls.hip_arch == "gfx938" and not w8_fp8 and layer_config.c_dtype == dtypes.bfloat16:
                raw_bounds.extend((1, 2, 4, 6, 8, 12, 24, 48))
                raw_bounds.extend(m for m, _, _ in GFX938_W8A8_INT8_PREFILL_TABLE.get((n, k), ()) if m < _INF_M)
                # Upper bounds are inclusive. The analytical GN4 policy starts at 2048.
                if n < 8192 and n % 64 == 0:
                    raw_bounds.append(2047)
            if is_w8 and cls.hip_arch == "gfx936" and (n, k) in _GFX936_W8_DENSE:
                raw_bounds.extend((48, 96))
                if (n, k) == (32768, 1280) and layer_config.c_dtype == dtypes.bfloat16 and not w8_fp8:
                    raw_bounds.append(2)
        else:
            raw_bounds = [m * experts for m in (4, 8, 16, 24, 32, 64, 96, 128, 192, 256, 448)]
            if is_w4 and cls.hip_arch == "gfx938":
                table = (
                    GFX938_W4A8_MASKED_TABLE
                    if gemm_type == GemmType.GROUPED_MASKED
                    else GFX938_W4A8_CONTIGUOUS_TABLE
                )
                buckets = table.get((experts, n, k), ())
                raw_bounds.extend(m * experts for m, _, _ in buckets if m < _INF_M)
        if limit > 0:
            raw_bounds.append(limit)
        from humming.tune.hcu_config import get_config_manager, is_all_config_bypassed

        if (
            cls.hip_arch in ("gfx936", "gfx938")
            and gemm_type != GemmType.INDEXED
            and not is_all_config_bypassed()
        ):

            fam = (
                ("w8a8_fp8" if w8_fp8 else "w8a8_int8")
                if is_w8
                else ("w4a16_bf16" if is_w4a16 else "w4a8_int8")
            )
            out_dt = (
                "bfloat16"
                if layer_config.c_dtype == dtypes.bfloat16
                else ("float16" if layer_config.c_dtype == dtypes.float16 else "float32")
            )
            cus = cls.get_device_profile(include_grid_size=True).num_sms or cls.default_cu_count
            mult = 1 if gemm_type == GemmType.DENSE else experts
            pols = get_config_manager().get_active_shape_policies(
                family=fam,
                arch=cls.hip_arch,
                num_cu=cus,
                mode=gemm_type.value,
                experts=1 if gemm_type == GemmType.DENSE else experts,
                n=n,
                k=k,
                group_size=(layer_config.weight_scale_group_size or 0) if is_w4a16 else 0,
            )
            for pol in pols:
                for r in pol.ranges:
                    if r.out_dtype and r.out_dtype != out_dt:
                        continue
                    if r.m_min > 1:
                        raw_bounds.append((r.m_min - 1) * mult)
                    if r.m_max is not None and r.m_max < _INF_M:
                        raw_bounds.append(r.m_max * mult)
        return sorted({b for b in raw_bounds if 0 < b < _INF_M})

    @classmethod
    def get_base_config(
        cls,
        a_dtype: dtypes.DataType,
        b_dtype: dtypes.DataType,
        group_size: int = 0,
        use_f16_accum: bool = False,
        use_fused_e8m0_scale: bool = False,
        gemm_type: GemmType = GemmType.DENSE,
        shape_k: int = 0,
    ) -> dict:
        is_native_fp8 = cls.use_fp8_mmac(a_dtype, b_dtype, False, use_f16_accum)
        is_int_operands = a_dtype.is_integer_type and (
            b_dtype.is_integer_type or b_dtype in (dtypes.float4e2m1, dtypes.float4e0m3)
        )
        tile_k = 32 if (is_int_operands or is_native_fp8) else 16
        return {
            "block_shape": (16, 64, tile_k),
            "warp_shape": (16, 16, tile_k),
            "mma_type": "mmac",
            "num_stages": 2,
            "num_ctas_per_sm": 1,
            "use_f16_accum": use_f16_accum,
            "use_stream_k": False,
            "use_gate_lds": False,
            "hcu_w4a8_schedule": 0,
            "hcu_persistent_ctas": 0,
        }

    @classmethod
    def get_config(
        cls,
        layer_config: LayerConfig,
        shape_m: int,
        use_f16_accum: bool = False,
        use_batch_invariant: bool = False,
        gemm_type: str | GemmType | None = None,
        use_m_major_input_scale: bool = False,
        **options,
    ) -> dict:
        del use_batch_invariant, use_m_major_input_scale, options
        resolved_gemm = _normalize_gemm_type(gemm_type, layer_config.num_experts or 0)
        is_native_fp8 = cls.use_fp8_mmac(
            layer_config.a_dtype, layer_config.b_dtype, layer_config.has_zero_point, use_f16_accum
        )
        is_mxfp8 = not use_f16_accum and cls.supports_mxfp8_panel(layer_config)
        is_int_mmac = cls.use_integer_mmac(layer_config)
        tile_k = 32 if (is_int_mmac or is_native_fp8 or is_mxfp8) else 16

        n = layer_config.shape_n - layer_config.pad_shape_n
        k = layer_config.shape_k - layer_config.pad_shape_k
        experts = layer_config.num_experts or 1
        effective_m = max(1, shape_m)
        profile = cls.get_device_profile(include_grid_size=True)
        cus = profile.num_sms or cls.default_cu_count

        is_w4a8_n32 = _is_w4a8_n32_candidate(layer_config) and cls.supports_w4a8_n32(
            experts, n, k, is_dense=resolved_gemm == GemmType.DENSE,
        )
        w8_cand, w8_fp8 = _is_w8a8_n32_candidate(layer_config)
        is_w8a8_n32 = w8_cand and cls.supports_w8a8_n32(
            experts, n, k, is_fp8=w8_fp8, is_dense=resolved_gemm == GemmType.DENSE,
        )
        is_w4a16_n32 = _is_w4a16_n32_candidate(layer_config) and cls.supports_w4a16_n32(
            experts, n, k, group_size=layer_config.weight_scale_group_size or 0
        )
        if is_w4a8_n32 or is_w8a8_n32 or is_w4a16_n32:
            # When gemm_type is omitted on an MoE layer, keep block_shape[0]=16
            # so indexed callers inferring route_block from block_shape remain safe.
            query_gemm = resolved_gemm.value
            block_size = 16
            if is_w8a8_n32:
                is_compact_fp8 = w8_fp8 and not (
                    layer_config.a_dtype == dtypes.float8e4m3 and layer_config.b_dtype == dtypes.float8e4m3
                )
                sched_id, persistent_ctas = cls.select_w8a8_n32_schedule(
                    gemm_type=query_gemm,
                    experts=experts,
                    n=n,
                    k=k,
                    rows=effective_m,
                    valid_shape_m=effective_m,
                    block_size=block_size,
                    cu_count=cus,
                    is_fp8=w8_fp8,
                    bf16_output=layer_config.c_dtype == dtypes.bfloat16,
                    is_compact_fp8=is_compact_fp8,
                )
            elif is_w4a16_n32:
                sched_id, persistent_ctas = cls.select_w4a16_n32_schedule(
                    gemm_type=query_gemm,
                    experts=experts,
                    n=n,
                    k=k,
                    group_size=layer_config.weight_scale_group_size or 0,
                    rows=effective_m,
                    valid_shape_m=effective_m,
                    block_size=block_size,
                    cu_count=cus,
                    out_dtype="float16" if layer_config.c_dtype == dtypes.float16 else "bfloat16",
                )
            else:
                sched_id, persistent_ctas = cls.select_w4a8_n32_schedule(
                    gemm_type=query_gemm,
                    experts=experts,
                    n=n,
                    k=k,
                    rows=effective_m,
                    valid_shape_m=effective_m,
                    block_size=block_size,
                    cu_count=cus,
                    out_dtype="float16" if layer_config.c_dtype == dtypes.float16 else "bfloat16",
                )
            spec = _n32_schedule_spec(W4A8ScheduleId(sched_id), effective_m, n, k)
            if (
                is_w4a8_n32
                and sched_id == int(W4A8ScheduleId.AUTO)
                and (n % 512 != 0 or k % 256 != 0)
                and resolved_gemm in (GemmType.GROUPED_MASKED, GemmType.GROUPED_CONTIGUOUS)
            ):
                avg = (effective_m - 1) // max(1, experts) + 1
                lin_t = 1 if avg <= 16 else (2 if avg <= 32 else 4)
                spec = W4A8ScheduleSpec(
                    W4A8ScheduleId.AUTO,
                    f"w4a8_linear_slider_bm{lin_t * 16}",
                    lin_t * 16,
                    128,
                    64,
                    n_waves=4,
                    ctas_per_cu=3,
                    smem_bytes=2048 * lin_t,
                    is_persistent=True,
                    use_stream_weights=True,
                )
            is_indexed_unknown = resolved_gemm == GemmType.INDEXED or (gemm_type is None and experts > 1)
            block_m = 16 if is_indexed_unknown else spec.block_m
            block_n = 64 if is_indexed_unknown else spec.block_n
            block_k = spec.block_k if (not is_indexed_unknown and spec.block_k >= tile_k) else tile_k
            ctas = 3 if spec.is_persistent else 4
            if sched_id in GFX938_W8A8_DENSE_SCHEDULES:
                ctas = max(1, min(
                    ctas, profile.max_threads_per_sm // (spec.n_waves * cls.wave_size),
                    profile.max_smem_size // max(1, spec.smem_bytes),
                ))
            return {
                "block_shape": (block_m, block_n, block_k),
                "warp_shape": (16, 16, block_k),
                "mma_type": "mmac",
                "num_stages": 2,
                "num_ctas_per_sm": ctas,
                "use_f16_accum": use_f16_accum,
                "use_stream_k": False,
                "use_gate_lds": False,
                "hcu_w4a8_schedule": sched_id,
                "hcu_persistent_ctas": persistent_ctas,
            }

        block_n = 16 if 0 < effective_m <= cls.small_m_limit(layer_config) else 64
        use_gate_lds = resolved_gemm == GemmType.GROUPED_MASKED and cls.select_masked_w4a8_mode(
            layer_config, effective_m
        )
        return {
            "block_shape": (16, block_n, tile_k),
            "warp_shape": (16, 16, tile_k),
            "mma_type": "mmac",
            "num_stages": 2,
            "num_ctas_per_sm": 1,
            "use_f16_accum": use_f16_accum,
            "use_stream_k": False,
            "use_gate_lds": use_gate_lds,
            "hcu_w4a8_schedule": 0,
            "hcu_persistent_ctas": 0,
        }

    @classmethod
    def get_configs(
        cls,
        layer_config: LayerConfig,
        use_f16_accum: bool = False,
        use_batch_invariant: bool = False,
        gemm_type: str | GemmType | None = None,
        use_m_major_input_scale: bool = False,
        **options,
    ) -> list[tuple[int, int, dict]]:
        from humming.tune.hcu_config import suppress_observation_recording

        resolved_gemm = _normalize_gemm_type(gemm_type, layer_config.num_experts or 0)
        with suppress_observation_recording():
            boundaries = cls._m_bucket_boundaries(layer_config, resolved_gemm)
            points = [0, *boundaries, _INF_M]
            merged: list[tuple[int, int, dict]] = []
            for low, high in zip(points[:-1], points[1:], strict=True):
                probe_m = low + 1 if high == _INF_M else high
                cfg = cls.get_config(
                    layer_config,
                    probe_m,
                    use_f16_accum=use_f16_accum,
                    use_batch_invariant=use_batch_invariant,
                    gemm_type=gemm_type,
                    use_m_major_input_scale=use_m_major_input_scale,
                    **options,
                )
                if merged and merged[-1][2] == cfg:
                    prev_low, _, prev_cfg = merged[-1]
                    merged[-1] = (prev_low, high, prev_cfg)
                else:
                    merged.append((low, high, cfg))
        return merged

    @classmethod
    def get_tuning_decision(
        cls,
        layer_config: LayerConfig,
        shape_m: int,
        use_f16_accum: bool = False,
        use_batch_invariant: bool = False,
        gemm_type: str | GemmType | None = None,
        use_m_major_input_scale: bool = False,
    ) -> TuningDecision:
        resolved_gemm = _normalize_gemm_type(gemm_type, layer_config.num_experts or 0)
        profile = cls.get_device_profile(include_grid_size=True)
        problem = TuningProblem(
            layer_config=layer_config,
            shape_m=max(1, shape_m),
            gemm_type=resolved_gemm,
            device=profile,
            use_f16_accum=use_f16_accum,
            use_batch_invariant=use_batch_invariant,
            use_m_major_input_scale=use_m_major_input_scale,
        )
        cfg = cls.get_config(
            layer_config,
            shape_m,
            use_f16_accum=use_f16_accum,
            use_batch_invariant=use_batch_invariant,
            gemm_type=gemm_type,
            use_m_major_input_scale=use_m_major_input_scale,
        )
        sched_id = W4A8ScheduleId(cfg.get("hcu_w4a8_schedule", 0))
        n_eff = layer_config.shape_n - layer_config.pad_shape_n
        k_eff = layer_config.shape_k - layer_config.pad_shape_k
        experts_eff = layer_config.num_experts or 1
        spec = _n32_schedule_spec(sched_id, shape_m, n_eff, k_eff)
        is_w4_linear_slider = (
            _is_w4a8_n32_candidate(layer_config)
            and cls.supports_w4a8_n32(experts_eff, n_eff, k_eff, is_dense=resolved_gemm == GemmType.DENSE)
            and sched_id == W4A8ScheduleId.AUTO
            and (n_eff % 512 != 0 or k_eff % 256 != 0)
            and resolved_gemm in (GemmType.GROUPED_MASKED, GemmType.GROUPED_CONTIGUOUS)
        )
        if is_w4_linear_slider:
            avg = (max(1, shape_m) - 1) // max(1, experts_eff) + 1
            lin_t = 1 if avg <= 16 else (2 if avg <= 32 else 4)
            spec = W4A8ScheduleSpec(
                W4A8ScheduleId.AUTO,
                f"w4a8_linear_slider_bm{lin_t * 16}",
                lin_t * 16,
                128,
                64,
                n_waves=4,
                ctas_per_cu=3,
                smem_bytes=2048 * lin_t,
                is_persistent=True,
                use_stream_weights=True,
            )
        is_n32_spec = sched_id != W4A8ScheduleId.AUTO or is_w4_linear_slider
        candidate_id = (
            f"{cls.hip_arch}_{resolved_gemm.value}_{spec.name}"
            if is_n32_spec
            else f"{cls.hip_arch}_{resolved_gemm.value}_mmac_b{cfg['block_shape'][1]}k{cfg['block_shape'][2]}"
        )
        candidate = ScheduleCandidate(
            candidate_id=candidate_id,
            block_shape=cfg["block_shape"],
            warp_shape=cfg["warp_shape"],
            use_stream_k=False,
            use_f16_accum=use_f16_accum,
            num_stages=cfg.get("num_stages", 2),
            num_ctas_per_sm=cfg.get("num_ctas_per_sm", 1),
            use_warp_spec=False,
            use_tma=False,
        )
        n_threads = spec.n_waves * cls.wave_size if is_n32_spec else (cfg["block_shape"][1] // 16) * cls.wave_size
        n_tiles = max(1, (n_eff + cfg["block_shape"][1] - 1) // cfg["block_shape"][1])
        m_tiles = problem.estimate_num_blocks_m(cfg["block_shape"][0])
        num_tiles = max(1, m_tiles * n_tiles)
        cus = profile.num_sms or cls.default_cu_count
        smem_bytes = spec.smem_bytes if is_n32_spec else 8192
        cta_limit = max(1, min(profile.max_threads_per_sm // max(1, n_threads), profile.resident_smem_size // max(1, smem_bytes)))
        analysis = CandidateAnalysis(
            candidate=candidate,
            hard_violations=(),
            resource_violations=(),
            num_math_threads=n_threads,
            num_load_threads=0,
            num_threads=n_threads,
            smem_size=smem_bytes,
            num_output_tiles=num_tiles,
            thread_smem_cta_limit=cta_limit,
            waves=max(1, math.ceil(num_tiles * spec.split_count / (cus * cta_limit))),
        )
        family = "hcu_w4a8_n32" if is_n32_spec else "hcu_mmac"
        w8_cand, _ = _is_w8a8_n32_candidate(layer_config)
        if w8_cand and sched_id != W4A8ScheduleId.AUTO:
            family = "hcu_w8a8_n32"
        elif _is_w4a16_n32_candidate(layer_config) and sched_id != W4A8ScheduleId.AUTO:
            family = "hcu_w4a16_n32"
        reason = (
            f"arch={problem.device.name} cus={cus} gemm={resolved_gemm.value} "
            f"m={shape_m} sched={spec.name}(id={int(sched_id)}, ctas={cfg.get('hcu_persistent_ctas', 0)})"
        )
        return TuningDecision(
            problem=problem,
            family=family,
            selected=candidate,
            considered=(analysis,),
            reason=reason,
        )


class Gfx936Heuristics(HCUHeuristics):
    """Calibrated heuristics and W4A8 strategy tables for gfx936."""

    hip_arch = "gfx936"
    default_cu_count = 80
    l2_cache_size_mb = 8.0
    hbm_bandwidth_gbps = 1843.2
    mmac_tops = {"int8": 884.7, "int4": 1769.4, "float16": 442.4, "bfloat16": 442.4}
    masked_w4a8_shapes = frozenset({(4096, 4096), (4096, 2048)})

    @classmethod
    def _lookup_indexed_policy(
        cls,
        experts: int,
        n: int,
        k: int,
        rows: int,
        block_size: int,
        cu_count: int,
    ) -> tuple[W4A8ScheduleId, int]:
        if block_size in (16, 32, 64, 128) and k % 256 == 0:
            buckets = GFX936_W4A8_INDEXED_TABLE.get((experts, n, k))
            if buckets is not None:
                sched_id, ctas_per_cu = _lookup_bucket(buckets, max(1, rows // max(1, experts)))
                return sched_id, max(1, ctas_per_cu * cu_count)
            return W4A8ScheduleId.INDEXED_SLIDER_NW4, 3 * cu_count
        return W4A8ScheduleId.AUTO, 0

    @classmethod
    def _lookup_policy(
        cls,
        *,
        gemm_type: str,
        experts: int,
        n: int,
        k: int,
        m_per_expert: int,
        block_size: int,
        cu_count: int,
    ) -> tuple[W4A8ScheduleId, int]:
        if gemm_type == "grouped_contiguous":
            buckets = GFX936_W4A8_CONTIGUOUS_TABLE.get((experts, n, k))
            if buckets is not None:
                sched_id, ctas_per_cu = _lookup_bucket(buckets, m_per_expert)
                return sched_id, _clamp_persistent_ctas(sched_id, ctas_per_cu, cu_count, experts, n, m_per_expert)
        elif gemm_type == "grouped_masked":
            buckets = GFX936_W4A8_MASKED_TABLE.get((experts, n, k))
            if buckets is not None:
                sched_id, ctas_per_cu = _lookup_bucket(buckets, m_per_expert)
                return sched_id, _clamp_persistent_ctas(sched_id, ctas_per_cu, cu_count, experts, n, m_per_expert)
        elif gemm_type == "dense":
            buckets = GFX936_W4A8_DENSE_TABLE.get((n, k))
            if buckets is not None:
                sched_id, ctas_per_cu = _lookup_bucket(buckets, m_per_expert)
                return sched_id, _clamp_persistent_ctas(sched_id, ctas_per_cu, cu_count, 1, n, m_per_expert)

        return super()._lookup_policy(
            gemm_type=gemm_type,
            experts=experts,
            n=n,
            k=k,
            m_per_expert=m_per_expert,
            block_size=block_size,
            cu_count=cu_count,
        )

    @classmethod
    def _lookup_w8a8_indexed_policy(
        cls,
        experts: int,
        n: int,
        k: int,
        rows: int,
        block_size: int,
        cu_count: int,
    ) -> tuple[W8A8ScheduleId, int]:
        if block_size in (16, 32, 64, 128) and k % 64 == 0 and n % 256 == 0:
            buckets = GFX936_W8A8_INDEXED_TABLE.get((experts, n, k))
            if buckets is not None:
                sched_id, ctas_per_cu = _lookup_bucket(buckets, max(1, rows // max(1, experts)))
                return sched_id, max(1, ctas_per_cu * cu_count)
            return W8A8ScheduleId.INDEXED_SLIDER_NW4, 3 * cu_count
        return W8A8ScheduleId.AUTO, 0

    @classmethod
    def _lookup_w8a8_policy(
        cls,
        *,
        gemm_type: str,
        experts: int,
        n: int,
        k: int,
        m_per_expert: int,
        block_size: int,
        cu_count: int,
        is_fp8: bool = False,
    ) -> tuple[W8A8ScheduleId, int]:
        if gemm_type == "grouped_contiguous":
            buckets = GFX936_W8A8_CONTIGUOUS_TABLE.get((experts, n, k))
            if buckets is not None:
                sched_id, ctas_per_cu = _lookup_bucket(buckets, m_per_expert)
                return sched_id, _clamp_persistent_ctas(sched_id, ctas_per_cu, cu_count, experts, n, m_per_expert)
        elif gemm_type == "grouped_masked":
            buckets = GFX936_W8A8_MASKED_TABLE.get((experts, n, k))
            if buckets is not None:
                sched_id, ctas_per_cu = _lookup_bucket(buckets, m_per_expert)
                return sched_id, _clamp_persistent_ctas(sched_id, ctas_per_cu, cu_count, experts, n, m_per_expert)
        elif gemm_type == "dense":
            buckets = GFX936_W8A8_DENSE_TABLE.get((n, k))
            if buckets is not None:
                sched_id, ctas_per_cu = _lookup_bucket(buckets, m_per_expert)
                return sched_id, _clamp_persistent_ctas(sched_id, ctas_per_cu, cu_count, 1, n, m_per_expert)

        return super()._lookup_w8a8_policy(
            gemm_type=gemm_type,
            experts=experts,
            n=n,
            k=k,
            m_per_expert=m_per_expert,
            block_size=block_size,
            cu_count=cu_count,
            is_fp8=is_fp8,
        )

    @classmethod
    def _lookup_w4a16_indexed_policy(
        cls,
        experts: int,
        n: int,
        k: int,
        rows: int,
        block_size: int,
        cu_count: int,
    ) -> tuple[W4A16ScheduleId, int]:
        if block_size in (16, 32, 64, 128) and k % 64 == 0 and n % 256 == 0:
            buckets = GFX936_W4A16_INDEXED_TABLE.get((experts, n, k))
            if buckets is not None:
                sched_id, ctas_per_cu = _lookup_bucket(buckets, max(1, rows // max(1, experts)))
                return sched_id, max(1, ctas_per_cu * cu_count)
            return W4A16ScheduleId.INDEXED_SLIDER_NW4, 3 * cu_count
        return W4A16ScheduleId.AUTO, 0

    @classmethod
    def _lookup_w4a16_policy(
        cls,
        *,
        gemm_type: str,
        experts: int,
        n: int,
        k: int,
        group_size: int,
        m_per_expert: int,
        block_size: int,
        cu_count: int,
    ) -> tuple[W4A16ScheduleId, int]:
        if gemm_type == "grouped_contiguous":
            buckets = GFX936_W4A16_CONTIGUOUS_TABLE.get((experts, n, k))
            if buckets is not None:
                sched_id, ctas_per_cu = _lookup_bucket(buckets, m_per_expert)
                return sched_id, _clamp_w4a16_persistent_ctas(sched_id, ctas_per_cu, cu_count, experts, n, m_per_expert)
        elif gemm_type == "grouped_masked":
            buckets = GFX936_W4A16_MASKED_TABLE.get((experts, n, k))
            if buckets is not None:
                sched_id, ctas_per_cu = _lookup_bucket(buckets, m_per_expert)
                return sched_id, _clamp_w4a16_persistent_ctas(sched_id, ctas_per_cu, cu_count, experts, n, m_per_expert)
        elif gemm_type == "dense":
            buckets = GFX936_W4A16_DENSE_TABLE.get((n, k))
            if buckets is not None:
                sched_id, ctas_per_cu = _lookup_bucket(buckets, m_per_expert)
                return sched_id, _clamp_w4a16_persistent_ctas(sched_id, ctas_per_cu, cu_count, 1, n, m_per_expert)

        return super()._lookup_w4a16_policy(
            gemm_type=gemm_type,
            experts=experts,
            n=n,
            k=k,
            group_size=group_size,
            m_per_expert=m_per_expert,
            block_size=block_size,
            cu_count=cu_count,
        )

    @classmethod
    def small_m_limit(cls, layer_config: LayerConfig) -> int:
        if layer_config.a_dtype != dtypes.int8 or layer_config.b_dtype.num_bits != 4:
            return 0
        if not layer_config.is_group_weight_scale or layer_config.has_zero_point:
            return 0
        n = layer_config.shape_n - layer_config.pad_shape_n
        experts = layer_config.num_experts or 1
        cus = cls.get_device_profile(include_grid_size=True).num_sms or cls.default_cu_count
        return 16 * experts if (n + 63) // 64 * experts < cus else 0


class Gfx938Heuristics(HCUHeuristics):
    """Heuristics, 64-CU W4A8 strategy tables, and native FP8 policies for gfx938."""

    hip_arch = "gfx938"
    default_cu_count = 64
    l2_cache_size_mb = 32.0
    hbm_bandwidth_gbps = 1354.0
    mmac_tops = {
        "int8": 665.2,
        "int4": 1330.4,
        "float8e4m3": 664.8,
        "float8e5m2": 664.8,
        "float16": 331.4,
        "bfloat16": 331.4,
    }
    b8_allowed_dtypes = [dtypes.int8, dtypes.float8e4m3, dtypes.float8e5m2]
    masked_w4a8_shapes = frozenset({(4096, 4096), (4096, 2048)})

    @classmethod
    def _lookup_indexed_policy(
        cls,
        experts: int,
        n: int,
        k: int,
        rows: int,
        block_size: int,
        cu_count: int,
    ) -> tuple[W4A8ScheduleId, int]:
        if block_size in (16, 32, 64, 128) and k % 256 == 0:
            buckets = GFX938_W4A8_INDEXED_TABLE.get((experts, n, k))
            if buckets is not None:
                sched_id, ctas_per_cu = _lookup_bucket(buckets, max(1, rows // max(1, experts)))
                return sched_id, max(1, ctas_per_cu * cu_count)
            return W4A8ScheduleId.INDEXED_SLIDER_NW4, 3 * cu_count
        return W4A8ScheduleId.AUTO, 0

    @classmethod
    def _lookup_policy(
        cls,
        *,
        gemm_type: str,
        experts: int,
        n: int,
        k: int,
        m_per_expert: int,
        block_size: int,
        cu_count: int,
    ) -> tuple[W4A8ScheduleId, int]:
        if gemm_type == "grouped_contiguous":
            buckets = GFX938_W4A8_CONTIGUOUS_TABLE.get((experts, n, k))
            if buckets is not None:
                sched_id, ctas_per_cu = _lookup_bucket(buckets, m_per_expert)
                return sched_id, _clamp_persistent_ctas(sched_id, ctas_per_cu, cu_count, experts, n, m_per_expert)
        elif gemm_type == "grouped_masked":
            buckets = GFX938_W4A8_MASKED_TABLE.get((experts, n, k))
            if buckets is not None:
                sched_id, ctas_per_cu = _lookup_bucket(buckets, m_per_expert)
                return sched_id, _clamp_persistent_ctas(sched_id, ctas_per_cu, cu_count, experts, n, m_per_expert)
        elif gemm_type == "dense":
            buckets = GFX938_W4A8_DENSE_TABLE.get((n, k))
            if buckets is not None:
                sched_id, ctas_per_cu = _lookup_bucket(buckets, m_per_expert)
                return sched_id, _clamp_persistent_ctas(sched_id, ctas_per_cu, cu_count, 1, n, m_per_expert)

        return super()._lookup_policy(
            gemm_type=gemm_type,
            experts=experts,
            n=n,
            k=k,
            m_per_expert=m_per_expert,
            block_size=block_size,
            cu_count=cu_count,
        )

    @classmethod
    def _lookup_w8a8_indexed_policy(
        cls,
        experts: int,
        n: int,
        k: int,
        rows: int,
        block_size: int,
        cu_count: int,
    ) -> tuple[W8A8ScheduleId, int]:
        if block_size in (16, 32, 64, 128) and k % 64 == 0 and n % 256 == 0:
            buckets = GFX938_W8A8_INDEXED_TABLE.get((experts, n, k))
            if buckets is not None:
                sched_id, ctas_per_cu = _lookup_bucket(buckets, max(1, rows // max(1, experts)))
                return sched_id, max(1, ctas_per_cu * cu_count)
            return W8A8ScheduleId.INDEXED_SLIDER_NW4, 3 * cu_count
        return W8A8ScheduleId.AUTO, 0

    @classmethod
    def _lookup_w8a8_policy(
        cls,
        *,
        gemm_type: str,
        experts: int,
        n: int,
        k: int,
        m_per_expert: int,
        block_size: int,
        cu_count: int,
        is_fp8: bool = False,
    ) -> tuple[W8A8ScheduleId, int]:
        contig_tbl = GFX938_W8A8_FP8_CONTIGUOUS_TABLE if is_fp8 else GFX938_W8A8_INT8_CONTIGUOUS_TABLE
        masked_tbl = GFX938_W8A8_FP8_MASKED_TABLE if is_fp8 else GFX938_W8A8_INT8_MASKED_TABLE
        # This path also handles FP16 output and prefill with a small valid M.
        dense_tbl = GFX938_W8A8_FP8_DENSE_TABLE if is_fp8 else GFX938_W8A8_COMMON_DENSE_TABLE
        if gemm_type == "grouped_contiguous":
            buckets = contig_tbl.get((experts, n, k))
            if buckets is not None:
                sched_id, ctas_per_cu = _lookup_bucket(buckets, m_per_expert)
                return sched_id, _clamp_persistent_ctas(sched_id, ctas_per_cu, cu_count, experts, n, m_per_expert)
        elif gemm_type == "grouped_masked":
            buckets = masked_tbl.get((experts, n, k))
            if buckets is not None:
                sched_id, ctas_per_cu = _lookup_bucket(buckets, m_per_expert)
                return sched_id, _clamp_persistent_ctas(sched_id, ctas_per_cu, cu_count, experts, n, m_per_expert)
        elif gemm_type == "dense":
            buckets = dense_tbl.get((n, k))
            if buckets is not None:
                sched_id, ctas_per_cu = _lookup_bucket(buckets, m_per_expert)
                return sched_id, _clamp_persistent_ctas(sched_id, ctas_per_cu, cu_count, 1, n, m_per_expert)

        return super()._lookup_w8a8_policy(
            gemm_type=gemm_type,
            experts=experts,
            n=n,
            k=k,
            m_per_expert=m_per_expert,
            block_size=block_size,
            cu_count=cu_count,
            is_fp8=is_fp8,
        )

    @classmethod
    def _lookup_w4a16_indexed_policy(
        cls,
        experts: int,
        n: int,
        k: int,
        rows: int,
        block_size: int,
        cu_count: int,
    ) -> tuple[W4A16ScheduleId, int]:
        if block_size in (16, 32, 64, 128) and k % 64 == 0 and n % 256 == 0:
            buckets = GFX938_W4A16_INDEXED_TABLE.get((experts, n, k))
            if buckets is not None:
                sched_id, ctas_per_cu = _lookup_bucket(buckets, max(1, rows // max(1, experts)))
                return sched_id, max(1, ctas_per_cu * cu_count)
            return W4A16ScheduleId.INDEXED_SLIDER_NW4, 3 * cu_count
        return W4A16ScheduleId.AUTO, 0

    @classmethod
    def _lookup_w4a16_policy(
        cls,
        *,
        gemm_type: str,
        experts: int,
        n: int,
        k: int,
        group_size: int,
        m_per_expert: int,
        block_size: int,
        cu_count: int,
    ) -> tuple[W4A16ScheduleId, int]:
        if gemm_type == "grouped_contiguous":
            buckets = GFX938_W4A16_CONTIGUOUS_TABLE.get((experts, n, k))
            if buckets is not None:
                sched_id, ctas_per_cu = _lookup_bucket(buckets, m_per_expert)
                return sched_id, _clamp_w4a16_persistent_ctas(sched_id, ctas_per_cu, cu_count, experts, n, m_per_expert)
        elif gemm_type == "grouped_masked":
            buckets = GFX938_W4A16_MASKED_TABLE.get((experts, n, k))
            if buckets is not None:
                sched_id, ctas_per_cu = _lookup_bucket(buckets, m_per_expert)
                return sched_id, _clamp_w4a16_persistent_ctas(sched_id, ctas_per_cu, cu_count, experts, n, m_per_expert)
        elif gemm_type == "dense":
            buckets = GFX938_W4A16_DENSE_TABLE.get((n, k))
            if buckets is not None:
                sched_id, ctas_per_cu = _lookup_bucket(buckets, m_per_expert)
                return sched_id, _clamp_w4a16_persistent_ctas(sched_id, ctas_per_cu, cu_count, 1, n, m_per_expert)

        return super()._lookup_w4a16_policy(
            gemm_type=gemm_type,
            experts=experts,
            n=n,
            k=k,
            group_size=group_size,
            m_per_expert=m_per_expert,
            block_size=block_size,
            cu_count=cu_count,
        )

    @classmethod
    def small_m_limit(cls, layer_config: LayerConfig) -> int:
        if not cls.use_fp8_mmac(layer_config.a_dtype, layer_config.b_dtype, layer_config.has_zero_point):
            return 0
        n = layer_config.shape_n - layer_config.pad_shape_n
        experts = layer_config.num_experts or 1
        cus = cls.get_device_profile(include_grid_size=True).num_sms or cls.default_cu_count
        return 16 * experts if (n + 63) // 64 < cus else 0


class Gfx946Heuristics(HCUHeuristics):
    """Extensible heuristics entry point for Hygon gfx946."""

    hip_arch = "gfx946"
    default_cu_count = 80
    l2_cache_size_mb = 16.0
    b8_allowed_dtypes = [dtypes.int8, dtypes.float8e4m3, dtypes.float8e5m2]
    b4_allowed_dtypes = [dtypes.float4e2m1, dtypes.float4e0m3, dtypes.uint4]
    supports_scale_mmac = True
    mmac_tops = {
        "int8": 1000.0,
        "int4": 2000.0,
        "float8e4m3": 1000.0,
        "float16": 500.0,
        "bfloat16": 500.0,
    }


hcu_heuristics_map = {
    "gfx936": Gfx936Heuristics,
    "gfx938": Gfx938Heuristics,
    "gfx946": Gfx946Heuristics,
}
