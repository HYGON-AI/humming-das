"""Unit tests for HCU tuning tables, heuristics, and schedule selection."""

import pytest
import torch

from humming import dtypes
from humming.config import ComputeConfig, GemmType, LayerConfig
from humming.ops.hip_w8a8 import _DEFAULT_WORKSPACE_BYTES, w8a8_workspace_bytes
from humming.testing.tuning import generate_heuristics_configs
from humming.tune import workload_policy
from humming.tune.hcu import (
    GFX938_W8A8_DENSE_SCHEDULES,
    GFX938_W8A8_FP8_DENSE_TABLE,
    GFX938_W8A8_INT8_DECODE_TABLE,
    Gfx936Heuristics,
    Gfx938Heuristics,
    Gfx946Heuristics,
    W4A8ScheduleId,
    W8A8ScheduleId,
    _n32_schedule_spec,
    hcu_heuristics_map,
)


def _make_w4a8_layer(*, experts: int = 64, n: int = 4096, k: int = 4096, arch: str = "gfx936") -> LayerConfig:
    return LayerConfig(
        shape_n=n,
        shape_k=k,
        num_experts=experts,
        a_dtype=dtypes.int8,
        b_dtype=dtypes.uint4,
        c_dtype=dtypes.bfloat16,
        input_scale_group_size=0,
        as_dtype=dtypes.float32,
        weight_scale_group_size=0,
        bs_dtype=dtypes.float32,
        hip_arch=arch,
    )


@pytest.mark.parametrize(
    ("kind", "mode", "experts", "shape_key"),
    [
        ("dense", "dense", 1, "32768:1280:1"),
        ("moe", "grouped_masked", 32, "grouped_masked:32:32768:1280:1"),
    ],
)
def test_hcu_workload_policy_partial_config(monkeypatch, kind, mode, experts, shape_key):
    data = {"arch": "gfx936", "cu": 80, "linear": {}}
    monkeypatch.setattr(workload_policy, "policy", lambda: data)
    args = (kind, "gfx936", mode, experts, 32768, 1280, experts, 0, 80)

    assert workload_policy.schedule(*args) is None
    for section in (None, [], {}):
        data[kind] = section
        assert workload_policy.schedule(*args) is None

    data[kind] = {shape_key: [7, 160]}
    assert workload_policy.schedule(*args) == (7, 160)


def test_hcu_heuristics_registry_and_capabilities():
    assert set(hcu_heuristics_map) == {"gfx936", "gfx938", "gfx946"}
    assert Gfx936Heuristics.mmac_tops["bfloat16"] == 442.4
    assert Gfx936Heuristics.mmac_tops["float16"] == 442.4
    assert Gfx936Heuristics.supports_w4a8_n32(64, 4096, 4096)
    # Compact linear W4A8 N32 opens N % 32 == 0 for MoE and N % 8 == 0 for Dense (K % 64 == 0).
    assert Gfx936Heuristics.supports_w4a8_n32(64, 384, 256)
    assert not Gfx936Heuristics.supports_w4a8_n32(64, 376, 256)
    assert Gfx936Heuristics.supports_w4a8_n32(1, 376, 256, is_dense=True)
    assert not Gfx936Heuristics.supports_w4a8_n32(1, 376, 96, is_dense=True)
    assert Gfx936Heuristics.supports_masked_w4a8_split_k(64, 4096, 4096)
    assert Gfx938Heuristics.use_fp8_mmac(dtypes.float8e4m3, dtypes.float8e4m3)
    assert Gfx946Heuristics.supports_scale_mmac
    assert dtypes.float4e2m1 in Gfx946Heuristics.b4_allowed_dtypes


def test_hcu_device_profile_and_base_config():
    profile = Gfx936Heuristics.get_device_profile(include_grid_size=True)
    assert profile.num_sms is not None and profile.num_sms > 0
    assert profile.max_smem_size >= 64 * 1024
    base = Gfx936Heuristics.get_base_config(dtypes.int8, dtypes.uint4)
    assert base["use_stream_k"] is False
    assert base["warp_shape"][2] == base["block_shape"][2]


def test_gfx936_calibrated_schedule_selection():
    # grouped_contiguous E=64, (4096, 4096): small/medium/large M buckets
    sid_small, ctas_small = Gfx936Heuristics.select_w4a8_n32_schedule(
        gemm_type="grouped_contiguous", experts=64, n=4096, k=4096, rows=200640, valid_shape_m=8 * 64, cu_count=80
    )
    assert sid_small == int(W4A8ScheduleId.SLIDER_BM16_BK128)
    assert ctas_small == 160

    sid_tail, ctas_tail = Gfx936Heuristics.select_w4a8_n32_schedule(
        gemm_type="grouped_contiguous", experts=64, n=4096, k=4096, rows=16896, valid_shape_m=33 * 64, cu_count=80
    )
    assert sid_tail == int(W4A8ScheduleId.SLIDER_BM64_8KB)
    assert ctas_tail == 160

    sid_mid, ctas_mid = Gfx936Heuristics.select_w4a8_n32_schedule(
        gemm_type="grouped_contiguous", experts=64, n=4096, k=4096, rows=200640, valid_shape_m=96 * 64, cu_count=80
    )
    assert sid_mid == int(W4A8ScheduleId.SLIDER_BM64_8KB)
    assert ctas_mid == 320

    sid_large, ctas_large = Gfx936Heuristics.select_w4a8_n32_schedule(
        gemm_type="grouped_contiguous", experts=64, n=4096, k=4096, rows=200640, valid_shape_m=384 * 64, cu_count=80
    )
    assert sid_large == int(W4A8ScheduleId.STATIC_BM128_NW4_GN0)
    assert ctas_large == 0

    # grouped_masked without valid_shape_m uses SLIDER_ADAPT for large capacities
    sid_adapt, ctas_adapt = Gfx936Heuristics.select_w4a8_n32_schedule(
        gemm_type="grouped_masked", experts=64, n=4096, k=4096, rows=64 * 256, valid_shape_m=0, cu_count=80
    )
    assert sid_adapt == int(W4A8ScheduleId.SLIDER_ADAPT)
    assert ctas_adapt == 240

    # indexed with aligned block_size selects LDS-pipelined slider, block_size=4 falls back
    sid_idx, _ = Gfx936Heuristics.select_w4a8_n32_schedule(
        gemm_type="indexed", experts=64, n=4096, k=4096, rows=1024, block_size=64, cu_count=80
    )
    assert sid_idx == int(W4A8ScheduleId.INDEXED_SLIDER_NW4)
    sid_idx_small, _ = Gfx936Heuristics.select_w4a8_n32_schedule(
        gemm_type="indexed", experts=64, n=4096, k=4096, rows=1024, block_size=4, cu_count=80
    )
    assert sid_idx_small == int(W4A8ScheduleId.AUTO)


def test_hcu_get_configs_and_tuning_decision():
    lc = _make_w4a8_layer()
    configs = Gfx936Heuristics.get_configs(lc, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    assert len(configs) >= 5
    assert configs[0][0] == 0
    assert configs[-1][1] == 1 << 30
    for (lo, hi, cfg), (next_lo, _, _) in zip(configs[:-1], configs[1:], strict=True):
        assert lo < hi == next_lo
        assert cfg["use_stream_k"] is False
        assert cfg["warp_shape"][2] == cfg["block_shape"][2]

    # When gemm_type is omitted on an MoE layer, block_shape[0] stays 16 for indexed safety.
    cfg_none = Gfx936Heuristics.get_config(lc, 4096, gemm_type=None)
    assert cfg_none["block_shape"][0] == 16

    decision = Gfx936Heuristics.get_tuning_decision(
        lc, shape_m=33 * 64, gemm_type=GemmType.GROUPED_CONTIGUOUS
    )
    assert decision.family == "hcu_w4a8_n32"
    assert decision.selected_analysis.legal
    assert "slider_bm64_8kb" in decision.reason


@pytest.mark.skipif(
    not torch.version.hip
    or not torch.cuda.is_available()
    or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] not in ("gfx936", "gfx938"),
    reason="requires HCU gfx936 or gfx938",
)
@pytest.mark.parametrize("use_batch_invariant", [False, True])
def test_generate_heuristics_configs_on_hcu(use_batch_invariant):
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    for gemm_type, num_experts in (
        (GemmType.DENSE, 0),
        (GemmType.GROUPED_MASKED, 64),
        (GemmType.GROUPED_CONTIGUOUS, 64),
        (GemmType.INDEXED, 64),
    ):
        lc = _make_w4a8_layer(experts=num_experts, arch=arch)
        cc = ComputeConfig(gemm_type=gemm_type, use_batch_invariant=use_batch_invariant)
        configs = generate_heuristics_configs(lc, cc, [16, 512, 4096, 24576])
        assert len(configs) == 4
        for cfg in configs:
            assert cfg["use_stream_k"] is False
            assert cfg["warp_shape"][2] == cfg["block_shape"][2]


def test_gfx936_and_gfx938_dense_and_persistent_ctas():
    for cls, cus in ((Gfx936Heuristics, 80), (Gfx938Heuristics, 64)):
        # Small-M Dense upgrades to pipelined W4A8 decode (40..56)
        sid_small, ctas_small = cls.select_w4a8_n32_schedule(
            gemm_type="dense", experts=1, n=4096, k=14336, rows=16, cu_count=cus
        )
        assert 40 <= sid_small <= 56
        assert ctas_small == 0

        # Wide-N large-M Dense selects STATIC_BM128_NW4_GN4
        sid_wide, _ = cls.select_w4a8_n32_schedule(
            gemm_type="dense", experts=1, n=14336, k=4096, rows=8192, cu_count=cus
        )
        assert sid_wide == int(W4A8ScheduleId.STATIC_BM128_NW4_GN4)

        # Large-K large-M Dense selects STATIC_BM256_2X4_GN0
        sid_bm256, _ = cls.select_w4a8_n32_schedule(
            gemm_type="dense", experts=1, n=4096, k=14336, rows=8192, cu_count=cus
        )
        assert sid_bm256 == int(W4A8ScheduleId.STATIC_BM256_2X4_GN0)

        # Explicit persistent slider resolves non-zero CTAs scaled to CU count
        ctas_s16 = cls.resolve_w4a8_persistent_ctas(
            int(W4A8ScheduleId.SLIDER_BM128_NW4_GN2),
            gemm_type="grouped_contiguous",
            experts=64,
            n=4096,
            rows=64 * 96,
            valid_shape_m=64 * 96,
            cu_count=cus,
        )
        assert ctas_s16 == 3 * cus

        # Indexed resolves 3 * cus persistent CTAs
        sid_idx, ctas_idx = cls.select_w4a8_n32_schedule(
            gemm_type="indexed", experts=64, n=4096, k=4096, rows=2048, block_size=64, cu_count=cus
        )
        assert sid_idx == int(W4A8ScheduleId.INDEXED_SLIDER_NW4)
        assert ctas_idx == 3 * cus


def test_analytical_persistent_ctas_no_double_multiply_and_calibrated_shapes():
    # Untabled shape must NOT double-multiply persistent_ctas by cu_count
    sid_936, ctas_936 = Gfx936Heuristics.select_w4a8_n32_schedule(
        gemm_type="grouped_masked", experts=40, n=5120, k=4096, rows=40 * 256, valid_shape_m=120, cu_count=80
    )
    assert sid_936 == int(W4A8ScheduleId.MASKED_SPLITK4_N32)
    assert ctas_936 == 160

    sid_938, ctas_938 = Gfx938Heuristics.select_w4a8_n32_schedule(
        gemm_type="grouped_masked", experts=40, n=5120, k=4096, rows=40 * 256, valid_shape_m=120, cu_count=64
    )
    assert sid_938 == int(W4A8ScheduleId.SLIDER_BM16_BK128)
    assert ctas_938 == 256

    # Calibrated MoE shapes (48x4608x5120, 48x5120x2304, 32x4096x6144, 32x6144x2048)
    sid, ctas = Gfx936Heuristics.select_w4a8_n32_schedule(
        gemm_type="grouped_masked", experts=48, n=4608, k=5120, rows=48 * 256, valid_shape_m=108, cu_count=80
    )
    assert sid == int(W4A8ScheduleId.MASKED_SPLITK4_N32)
    assert ctas == 160

    sid, ctas = Gfx938Heuristics.select_w4a8_n32_schedule(
        gemm_type="grouped_masked", experts=16, n=4608, k=5120, rows=16 * 256, valid_shape_m=12, cu_count=64
    )
    assert sid == int(W4A8ScheduleId.SLIDER_BM16_BN128_BK128)
    assert ctas == 256

    sid, _ = Gfx936Heuristics.select_w4a8_n32_schedule(
        gemm_type="dense", experts=1, n=24576, k=6144, rows=8192, cu_count=80
    )
    assert sid == int(W4A8ScheduleId.STATIC_BM128_NW8_GN0)

    sid, _ = Gfx938Heuristics.select_w4a8_n32_schedule(
        gemm_type="grouped_contiguous", experts=32, n=4096, k=6144, rows=65536, valid_shape_m=65536, cu_count=64
    )
    assert sid == int(W4A8ScheduleId.STATIC_BM128_NW4_GN0)

    # Calibrated gfx938 grouped_masked buckets for 32x4096x6144 and 32x6144x2048
    gfx938_masked_cases = (
        (4096, 6144, 28, W4A8ScheduleId.MASKED_SPLITK4_N32, 384),
        (4096, 6144, 91, W4A8ScheduleId.MASKED_SPLITK4_N32, 384),
        (4096, 6144, 180, W4A8ScheduleId.MASKED_SPLITK4_N32, 256),
        (4096, 6144, 32 * 24, W4A8ScheduleId.SLIDER_BM32_BK128, 256),
        (4096, 6144, 32 * 64, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (6144, 2048, 28, W4A8ScheduleId.MASKED_SPLITK4_N32, 256),
        (6144, 2048, 91, W4A8ScheduleId.SLIDER_BM16_BN128_BK128, 384),
        (6144, 2048, 180, W4A8ScheduleId.MASKED_SPLITK4_N32, 256),
        (6144, 2048, 32 * 24, W4A8ScheduleId.SLIDER_BM32_BK128, 256),
        (6144, 2048, 32 * 64, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    )
    for n, k, valid_m, expected_sid, expected_ctas in gfx938_masked_cases:
        sid, ctas = Gfx938Heuristics.select_w4a8_n32_schedule(
            gemm_type="grouped_masked",
            experts=32,
            n=n,
            k=k,
            rows=32 * 256,
            valid_shape_m=valid_m,
            cu_count=64,
        )
        assert sid == int(expected_sid)
        assert ctas == expected_ctas

    # Calibrated gfx938 grouped_contiguous buckets for 32x4096x6144 and 32x6144x2048
    gfx938_contiguous_cases = (
        (4096, 6144, 512, W4A8ScheduleId.SLIDER_BM32_BK128, 256),
        (4096, 6144, 768, W4A8ScheduleId.SLIDER_BM32_BK128, 256),
        (4096, 6144, 1024, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (4096, 6144, 2048, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (4096, 6144, 4096, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (6144, 2048, 512, W4A8ScheduleId.SLIDER_BM32_BK128, 256),
        (6144, 2048, 768, W4A8ScheduleId.SLIDER_BM32_BK128, 256),
        (6144, 2048, 1024, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (6144, 2048, 2048, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (6144, 2048, 65536, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    )
    for n, k, valid_m, expected_sid, expected_ctas in gfx938_contiguous_cases:
        sid, ctas = Gfx938Heuristics.select_w4a8_n32_schedule(
            gemm_type="grouped_contiguous",
            experts=32,
            n=n,
            k=k,
            rows=valid_m,
            valid_shape_m=valid_m,
            cu_count=64,
        )
        assert sid == int(expected_sid)
        assert ctas == expected_ctas

    # Calibrated gfx938 masked & contiguous buckets for (E, 6144, 7168) and (E, 7168, 3072)
    gfx938_7168_masked_cases = (
        (36, 6144, 7168, 36 * 2, W4A8ScheduleId.SLIDER_BM16_BN128_BK128, 384),
        (36, 6144, 7168, 36 * 11, W4A8ScheduleId.SLIDER_BM32_BK128, 256),
        (36, 6144, 7168, 36 * 22, W4A8ScheduleId.SLIDER_BM64_8KB, 256),
        (36, 6144, 7168, 36 * 48, W4A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
        (36, 7168, 3072, 36 * 2, W4A8ScheduleId.SLIDER_BM16_BN128_BK128, 384),
        (36, 7168, 3072, 36 * 11, W4A8ScheduleId.SLIDER_BM32_BK128, 256),
        (36, 7168, 3072, 36 * 22, W4A8ScheduleId.SLIDER_BM32_BK128, 192),
        (18, 6144, 7168, 18 * 11, W4A8ScheduleId.MASKED_SPLITK4_N32, 256),
        (18, 6144, 7168, 18 * 22, W4A8ScheduleId.SLIDER_BM32_BK128, 256),
        (18, 6144, 7168, 18 * 48, W4A8ScheduleId.SLIDER_BM64_8KB, 256),
        (18, 7168, 3072, 18 * 2, W4A8ScheduleId.SLIDER_BM16_BN128_BK128, 384),
        (18, 7168, 3072, 18 * 11, W4A8ScheduleId.SLIDER_BM32_BK128, 384),
        (18, 7168, 3072, 18 * 22, W4A8ScheduleId.SLIDER_BM32_BK128, 256),
        (9, 6144, 7168, 9 * 4, W4A8ScheduleId.MASKED_SPLITK4_N32, 256),
        (9, 6144, 7168, 9 * 15, W4A8ScheduleId.MASKED_SPLITK4_N32, 256),
        (9, 6144, 7168, 9 * 22, W4A8ScheduleId.SLIDER_BM32_BK128, 216),
        (9, 6144, 7168, 9 * 43, W4A8ScheduleId.SLIDER_BM64_8KB, 216),
        (9, 7168, 3072, 9 * 22, W4A8ScheduleId.SLIDER_BM32_BK128, 252),
        (9, 7168, 3072, 9 * 43, W4A8ScheduleId.SLIDER_BM64_8KB, 252),
    )
    for experts, n, k, valid_m, expected_sid, expected_ctas in gfx938_7168_masked_cases:
        sid, ctas = Gfx938Heuristics.select_w4a8_n32_schedule(
            gemm_type="grouped_masked",
            experts=experts,
            n=n,
            k=k,
            rows=experts * 128,
            valid_shape_m=valid_m,
            cu_count=64,
        )
        assert sid == int(expected_sid), f"masked ({experts},{n},{k}) valid_m={valid_m}: got {sid}"
        assert ctas == expected_ctas, f"masked ({experts},{n},{k}) valid_m={valid_m}: got ctas={ctas}"

    gfx938_7168_contiguous_cases = (
        (36, 6144, 7168, 36 * 182, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (36, 6144, 7168, 36 * 256, W4A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
        (36, 6144, 7168, 36 * 1456, W4A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
        (36, 6144, 7168, 36 * 2913, W4A8ScheduleId.STATIC_BM128_NW8_GN0, 0),
        (36, 7168, 3072, 36 * 128, W4A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
        (36, 7168, 3072, 36 * 1456, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (36, 7168, 3072, 36 * 2913, W4A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
        (72, 6144, 7168, 72 * 182, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (72, 6144, 7168, 72 * 728, W4A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
        (72, 6144, 7168, 72 * 2913, W4A8ScheduleId.STATIC_BM128_NW8_GN0, 0),
        (72, 7168, 3072, 72 * 728, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
        (72, 7168, 3072, 72 * 2913, W4A8ScheduleId.STATIC_BM128_NW8_GN0, 0),
        (18, 6144, 7168, 18 * 128, W4A8ScheduleId.STATIC_BM128_NW4_GN4, 0),
        (18, 6144, 7168, 18 * 1456, W4A8ScheduleId.STATIC_BM128_NW8_GN1, 0),
        (18, 7168, 3072, 18 * 1456, W4A8ScheduleId.STATIC_BM128_NW4_GN0, 0),
    )
    for experts, n, k, valid_m, expected_sid, expected_ctas in gfx938_7168_contiguous_cases:
        sid, ctas = Gfx938Heuristics.select_w4a8_n32_schedule(
            gemm_type="grouped_contiguous",
            experts=experts,
            n=n,
            k=k,
            rows=valid_m,
            valid_shape_m=valid_m,
            cu_count=64,
        )
        assert sid == int(expected_sid), f"contig ({experts},{n},{k}) valid_m={valid_m}: got {sid}"
        assert ctas == expected_ctas, f"contig ({experts},{n},{k}) valid_m={valid_m}: got ctas={ctas}"


def test_gfx936_w8a8_q_gemv_schedule(monkeypatch):
    args = dict(gemm_type="dense", experts=1, n=32768, k=1280, cu_count=80)
    select = Gfx936Heuristics.select_w8a8_n32_schedule
    for m in (1, 2):
        assert select(rows=m, **args) == (W4A8ScheduleId.W8_PROJECT_GEMV, 0)
    assert select(rows=3, **args) == (W4A8ScheduleId.W8_PROJECT_ROWS, 0)
    assert select(rows=1, bf16_output=False, **args)[0] != W4A8ScheduleId.W8_PROJECT_GEMV
    assert select(rows=1, **{**args, "cu_count": 64})[0] != W4A8ScheduleId.W8_PROJECT_GEMV

    layer = LayerConfig(
        shape_n=32768, shape_k=1280, a_dtype=dtypes.int8, b_dtype=dtypes.uint8,
        c_dtype=dtypes.bfloat16, as_dtype=dtypes.float32, bs_dtype=dtypes.float32, hip_arch="gfx936",
    )
    monkeypatch.setattr("humming.tune.hcu.current_device", None)
    configs = Gfx936Heuristics.get_configs(layer, gemm_type=GemmType.DENSE)
    assert [(low, high) for low, high, cfg in configs
            if cfg["hcu_w4a8_schedule"] == W4A8ScheduleId.W8_PROJECT_GEMV] == [(0, 2)]


@pytest.mark.parametrize("experts,boundary", [(36, 200), (36, 364), (18, 728), (36, 1920)])
def test_gfx938_w4a8_grouped_config_boundaries(experts, boundary):
    layer = _make_w4a8_layer(experts=experts, n=6144, k=7168, arch="gfx938")
    mode = GemmType.GROUPED_CONTIGUOUS
    configs = Gfx938Heuristics.get_configs(layer, gemm_type=mode)
    for rows in (boundary * experts, boundary * experts + 1):
        selected = next(cfg for low, high, cfg in configs if low < rows <= high)
        assert selected == Gfx938Heuristics.get_config(layer, rows, gemm_type=mode)


@pytest.mark.parametrize(
    "n,k,bounds",
    [
        (1536, 7168, (512, 1024, 2047, 2048)),
        (7168, 16384, (48, 96, 256, 1023, 8192)),
        (7168, 21504, (2047, 2048, 8192)),
        (65536, 1536, (48, 512, 767, 2304, 6143, 8192)),
    ],
)
def test_gfx938_w8a8_prefill_config_boundaries(monkeypatch, n, k, bounds):
    monkeypatch.setattr("humming.tune.hcu.current_device", None)
    layer = LayerConfig(
        shape_n=n,
        shape_k=k,
        a_dtype=dtypes.int8,
        b_dtype=dtypes.uint8,
        c_dtype=dtypes.bfloat16,
        as_dtype=dtypes.float32,
        bs_dtype=dtypes.float32,
        hip_arch="gfx938",
    )
    configs = Gfx938Heuristics.get_configs(layer)
    for boundary in bounds:
        for m in (boundary, boundary + 1):
            selected = next(cfg for low, high, cfg in configs if low < m <= high)
            assert selected == Gfx938Heuristics.get_config(layer, m)


@pytest.mark.parametrize("n", [8, 280, 304, 352])
def test_gfx938_w8a8_dense_n32_alignment(n):
    supports_938 = Gfx938Heuristics.supports_w8a8_n32
    supports_936 = Gfx936Heuristics.supports_w8a8_n32
    assert supports_938(1, n, 7168) and supports_938(0, n, 64)
    assert supports_938(1, n, 7168, is_fp8=True)
    assert not supports_938(1, n, 7168, is_dense=False)
    assert not supports_938(2, n, 7168)
    assert not supports_938(1, n + 1, 7168)
    assert not supports_938(1, n, 96)
    assert not supports_938(1, 0, 7168)
    # Dual-arch Stage 1: gfx936 opens dense N % 8 == 0 for INT8 while keeping FP8 gated.
    assert supports_936(1, n, 7168) and supports_936(0, n, 64)
    assert not supports_936(1, n, 7168, is_fp8=True)
    assert not supports_936(1, n, 7168, is_dense=False)


def test_gfx938_w8a8_dense_buckets_and_dispatch(monkeypatch):
    monkeypatch.setattr("humming.tune.hcu.current_device", None)
    policy = Gfx938Heuristics
    layer = LayerConfig(
        shape_n=280, shape_k=7168, a_dtype=dtypes.int8, b_dtype=dtypes.uint8,
        c_dtype=dtypes.bfloat16, as_dtype=dtypes.float32, bs_dtype=dtypes.float32, hip_arch="gfx938",
    )
    assert policy._m_bucket_boundaries(layer, GemmType.DENSE) == [
        1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128, 512, 2048,
    ]
    configs = policy.get_configs(layer, gemm_type=GemmType.DENSE)
    for m in (1, 8, 12, 24, 48):
        cfg = next(cfg for low, high, cfg in configs if low < m <= high)
        assert cfg["hcu_w4a8_schedule"] == W8A8ScheduleId.W8_DENSE_N32_W4_S7
        assert cfg["block_shape"] == (16 * ((m + 15) // 16), 32, 64)
    select = policy.select_w8a8_n32_schedule
    for n, k, m, expected in (
        (352, 7168, 4, 48), (1536, 7168, 16, 43), (1536, 7168, 48, 49),
        (2048, 7168, 24, 50), (2048, 7168, 32, 54), (2048, 7168, 48, 54), (3072, 7168, 32, 54),
        (7168, 8192, 8, 42), (7168, 12288, 32, 53), (9216, 7168, 48, 53),
        (65536, 1536, 24, 52), (36864, 7168, 16, 44), (36864, 7168, 48, 51), (7168, 768, 1, 42),
        (6144, 7168, 1, 6), (65536, 1536, 48, 15), (21504, 7168, 24, 8), (65536, 1536, 16, 1),
        (576, 7168, 24, 48), (2176, 7168, 16, 43), (2176, 7168, 17, 54),
        (7168, 16384, 1024, 14), (7168, 21504, 2049, 14), (65536, 1536, 2048, 10),
        (65536, 1536, 4096, 19), (65536, 1536, 6144, 10), (65536, 1536, 8192, 10),
        (65536, 1536, 8193, 19), (36864, 7168, 64, 10),
        # Untuned shapes exercise the fallback for narrow, medium and wide N.
        (512, 8192, 8, 47), (4096, 7168, 48, 53), (32768, 8192, 48, 51),
    ):
        args = dict(gemm_type="dense", experts=1, n=n, rows=m, cu_count=64)
        ctas = policy.resolve_w8a8_persistent_ctas(expected, **args)
        assert select(k=k, **args) == (expected, ctas)
    args = dict(gemm_type="dense", experts=1, n=4096, k=8192, cu_count=64)
    # Stage 1 extends pipelined dense decode to M <= 64, FP8, FP16, and gfx936; M > 64 exits decode.
    assert 40 <= select(rows=49, valid_shape_m=8, **args)[0] <= 56
    assert select(rows=65, valid_shape_m=8, **args)[0] < 40
    assert select(gemm_type="dense", experts=1, n=7168, k=8192, rows=49, cu_count=64)[0] == 8
    assert select(gemm_type="dense", experts=1, n=280, k=7168, rows=80, cu_count=64)[0] == 57
    assert select(gemm_type="dense", experts=1, n=280, k=7168, rows=256, cu_count=64)[0] == 58
    assert 40 <= select(rows=16, is_fp8=True, **args)[0] <= 56
    assert 40 <= select(rows=16, bf16_output=False, **args)[0] <= 56
    assert 40 <= Gfx936Heuristics.select_w8a8_n32_schedule(rows=16, gemm_type="dense", experts=1, n=7168, k=8192, cu_count=80)[0] <= 56
    assert all(sid < 40 for table in GFX938_W8A8_FP8_DENSE_TABLE.values() for _, sid, _ in table)
    for a, b, c in (
        (dtypes.int8, dtypes.uint8, dtypes.float16),
        (dtypes.float8e4m3, dtypes.float8e4m3, dtypes.bfloat16),
    ):
        other = LayerConfig(
            shape_n=7168, shape_k=8192, a_dtype=a, b_dtype=b, c_dtype=c,
            as_dtype=dtypes.float32, bs_dtype=dtypes.float32, hip_arch="gfx938",
        )
        assert policy._m_bucket_boundaries(other, GemmType.DENSE) == [16, 32, 64, 128, 512, 2048]


def test_gfx938_w8a8_decode_table_isolation():
    assert set(GFX938_W8A8_DENSE_SCHEDULES) == set(range(40, 57))
    assert len(GFX938_W8A8_INT8_DECODE_TABLE) == 49
    assert _DEFAULT_WORKSPACE_BYTES == 16 * 1024 * 1024
    assert w8a8_workspace_bytes(48, 7168, 53) == 5_505_024
    assert w8a8_workspace_bytes(48, 9216, 53) == 7_077_888
    select = Gfx938Heuristics.select_w8a8_n32_schedule
    for (n, k), buckets in GFX938_W8A8_INT8_DECODE_TABLE.items():
        assert buckets[-1][0] == 48
        previous_m, previous_sid = 0, None
        for upper, sid, _ in buckets:
            assert previous_m < upper and sid != previous_sid
            for m in range(previous_m + 1, upper + 1):
                args = dict(gemm_type="dense", experts=1, n=n, k=k, rows=m, cu_count=64)
                assert select(**args)[0] == sid
                fp8_sid = select(**args, is_fp8=True)[0]
                fp16_sid = select(**args, bf16_output=False)[0]
                assert 40 <= fp8_sid <= 56
                assert 40 <= fp16_sid <= 56
                assert w8a8_workspace_bytes(m, n, sid) <= _DEFAULT_WORKSPACE_BYTES
                assert w8a8_workspace_bytes(m, n, fp8_sid) <= _DEFAULT_WORKSPACE_BYTES
                assert w8a8_workspace_bytes(m, n, fp16_sid) <= _DEFAULT_WORKSPACE_BYTES
            previous_m, previous_sid = upper, sid
        assert 40 <= select(gemm_type="dense", experts=1, n=n, k=k, rows=64, valid_shape_m=16)[0] <= 56
        m65 = select(gemm_type="dense", experts=1, n=n, k=k, rows=65, valid_shape_m=16)[0]
        assert m65 < 40 if n % 256 == 0 else m65 == 57


def test_gfx938_w8a8_shared_schedule_family(monkeypatch):
    monkeypatch.setattr("humming.tune.hcu.current_device", None)
    for n, k, m in (
        (65536, 1536, 16),
        (6144, 7168, 1),
        (21504, 7168, 24),
        (65536, 1536, 48),
        (7168, 8192, 64),
    ):
        layer = LayerConfig(
            shape_n=n, shape_k=k, a_dtype=dtypes.int8, b_dtype=dtypes.uint8,
            c_dtype=dtypes.bfloat16, as_dtype=dtypes.float32, bs_dtype=dtypes.float32, hip_arch="gfx938",
        )
        decision = Gfx938Heuristics.get_tuning_decision(layer, shape_m=m, gemm_type=GemmType.DENSE)
        assert decision.family == "hcu_w8a8_n32"


@pytest.mark.parametrize(
    "sid,bn,waves,splits",
    [
        (40, 32, 1, 1), (41, 32, 2, 1), (42, 32, 4, 1), (43, 32, 8, 1),
        (44, 64, 1, 1), (45, 64, 2, 1), (46, 64, 4, 1),
        (47, 32, 2, 4), (48, 32, 4, 7), (49, 32, 2, 7), (50, 32, 2, 8),
        (51, 128, 4, 1), (52, 256, 4, 1), (53, 128, 4, 4), (54, 128, 4, 8),
        (55, 32, 2, 2), (56, 128, 4, 2),
    ],
)
def test_gfx938_w8a8_dense_schedule_resources(sid, bn, waves, splits, monkeypatch):
    schedule = W8A8ScheduleId(sid)
    panels = 2 if bn in (64, 256) else 1
    share_a = bn >= 128
    assert GFX938_W8A8_DENSE_SCHEDULES[schedule] == (panels, waves, splits)
    for m in (1, 8, 16, 24, 32, 48, 64):
        tiles = (m + 15) // 16
        spec = _n32_schedule_spec(schedule, m, 280, 7168)
        assert spec.name == schedule.name.lower()
        assert (spec.block_m, spec.block_n, spec.block_k) == (16 * tiles, bn, 64)
        assert (spec.n_waves, spec.split_count) == (waves, splits)
        assert spec.is_split_k == (splits > 1 or (waves > 1 and not share_a))
        assert spec.smem_bytes == 2048 * tiles * (1 if share_a else panels * (waves - 1)) <= 65536
        assert spec.use_stream_weights and not spec.is_persistent
        for n in (8, 128, 136, 280, 304, 352, 520, 1536, 7168, 65536):
            partials = ((n + 31) // 32) * 32 * m * splits * 4 if splits > 1 else 0
            assert w8a8_workspace_bytes(m, n, sid) == partials

    monkeypatch.setattr("humming.tune.hcu.workload_schedule", lambda *_: (sid, 0))
    # Bypass the shared LRU so a synthetic override never escapes this case.
    select = Gfx938Heuristics.select_w8a8_n32_schedule.__wrapped__
    args = dict(gemm_type="dense", experts=1, n=7168, k=16384, cu_count=64)
    assert select(Gfx938Heuristics, rows=48, **args) == (sid, 0)
    assert select(Gfx938Heuristics, rows=65, **args)[0] != sid
    # Overrides must pass actual instantiation whitelist (gfx936 M=64 compiles only 41,42,51,53,56).
    got_936_m64 = select(Gfx936Heuristics, rows=64, gemm_type="dense", experts=1, n=7168, k=16384, cu_count=80)
    if sid in (41, 42, 51, 53, 56):
        assert got_936_m64 == (sid, 0)
    else:
        assert got_936_m64[0] in (41, 42, 51, 53, 56)


def test_w8a8_dual_arch_heuristics_and_fp8_gating():
    # Pure INT8 on gfx936; INT8 + native FP8 on gfx938
    assert Gfx936Heuristics.supports_w8a8_n32(48, 4608, 5120, is_fp8=False)
    assert not Gfx936Heuristics.supports_w8a8_n32(48, 4608, 5120, is_fp8=True)
    assert Gfx938Heuristics.supports_w8a8_n32(48, 4608, 5120, is_fp8=False)
    assert Gfx938Heuristics.supports_w8a8_n32(48, 4608, 5120, is_fp8=True)
    # Narrow <256 N stays on panel path
    assert not Gfx936Heuristics.supports_w8a8_n32(4, 128, 64, is_fp8=False)

    # Masked unknown valid_m selects SLIDER_ADAPT
    for cls, cus, fp8 in ((Gfx936Heuristics, 80, False), (Gfx938Heuristics, 64, False), (Gfx938Heuristics, 64, True)):
        sid_adapt, ctas_adapt = cls.select_w8a8_n32_schedule(
            gemm_type="grouped_masked", experts=32, n=4096, k=6144, rows=32 * 256, valid_shape_m=0, cu_count=cus, is_fp8=fp8
        )
        assert sid_adapt == int(W8A8ScheduleId.SLIDER_ADAPT)
        assert ctas_adapt > 0

        # Indexed selects INDEXED_SLIDER_NW4 for block_size in {16,32,64,128}
        sid_idx, ctas_idx = cls.select_w8a8_n32_schedule(
            gemm_type="indexed", experts=32, n=4096, k=6144, rows=2048, block_size=64, cu_count=cus, is_fp8=fp8
        )
        assert sid_idx == int(W8A8ScheduleId.INDEXED_SLIDER_NW4)
        assert ctas_idx == 3 * cus

    # W8A8 LayerConfig piecewise get_configs integration
    lc_i8 = LayerConfig(
        shape_n=4096,
        shape_k=6144,
        num_experts=32,
        a_dtype=dtypes.int8,
        b_dtype=dtypes.uint8,
        c_dtype=dtypes.bfloat16,
        input_scale_group_size=0,
        as_dtype=dtypes.float32,
        weight_scale_group_size=0,
        bs_dtype=dtypes.float32,
        hip_arch="gfx936",
    )
    cfgs_936 = Gfx936Heuristics.get_configs(lc_i8, gemm_type=GemmType.GROUPED_MASKED)
    assert len(cfgs_936) >= 3
    assert cfgs_936[0][0] == 0 and cfgs_936[-1][1] == 1 << 30

    lc_fp8 = LayerConfig(
        shape_n=4096,
        shape_k=6144,
        num_experts=32,
        a_dtype=dtypes.float8e4m3,
        b_dtype=dtypes.float8e4m3,
        c_dtype=dtypes.bfloat16,
        input_scale_group_size=0,
        as_dtype=dtypes.float32,
        weight_scale_group_size=0,
        bs_dtype=dtypes.float32,
        hip_arch="gfx938",
    )
    cfgs_938 = Gfx938Heuristics.get_configs(lc_fp8, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    assert len(cfgs_938) >= 3
    assert cfgs_938[0][0] == 0 and cfgs_938[-1][1] == 1 << 30


@pytest.mark.parametrize(
    ("experts", "n", "k", "expected"),
    [
        (48, 4608, 5120, ((7, 256), (7, 384), (7, 384), (3, 256), (8, 256))),
        (48, 5120, 2304, ((5, 384), (5, 384), (5, 256), (5, 384), (2, 192))),
        (16, 4608, 5120, ((5, 256), (5, 256), (5, 256), (7, 384), (8, 384))),
        (16, 5120, 2304, ((7, 512), (5, 384), (5, 256), (7, 384), (1, 192))),
        (32, 4096, 6144, ((5, 384), (2, 384), (2, 256), (8, 384), (5, 384))),
        (32, 6144, 2048, ((7, 512), (7, 512), (7, 384), (5, 384), (3, 192))),
    ],
)
def test_gfx938_fp8_decode_masked_schedules(experts, n, k, expected):
    for m_per_expert, expected_selection in zip((1, 2, 3, 6, 12), expected, strict=True):
        selected = Gfx938Heuristics.select_w8a8_n32_schedule(
            gemm_type="grouped_masked",
            experts=experts,
            n=n,
            k=k,
            rows=experts * m_per_expert,
            valid_shape_m=experts * m_per_expert,
            cu_count=64,
            is_fp8=True,
        )
        assert selected == expected_selection


@pytest.mark.parametrize(
    ("experts", "n", "k", "expected"),
    [
        (48, 4608, 5120, W8A8ScheduleId.STATIC_BM128_NW8_BK128_GN2),
        (48, 5120, 2304, W8A8ScheduleId.STATIC_BM128_NW8_BK128_GN2),
        (16, 4608, 5120, W8A8ScheduleId.STATIC_BM128_NW8_BK128_GN0),
        (16, 5120, 2304, W8A8ScheduleId.STATIC_BM128_NW8_BK128_GN0),
        (32, 4096, 6144, W8A8ScheduleId.STATIC_BM128_NW8_BK128_GN0),
        (32, 6144, 2048, W8A8ScheduleId.STATIC_BM128_NW8_BK128_GN0),
    ],
)
def test_gfx938_fp8_prefill_64k_contiguous_schedules(experts, n, k, expected):
    for m_per_expert in (256, 1024, 2048):
        selected = Gfx938Heuristics.select_w8a8_n32_schedule(
            gemm_type="grouped_contiguous",
            experts=experts,
            n=n,
            k=k,
            rows=experts * m_per_expert,
            valid_shape_m=experts * m_per_expert,
            cu_count=64,
            is_fp8=True,
        )
        assert selected == (int(expected), 0)


def test_gfx938_fp8_dense_bk128_schedules():
    fp8_cases = (
        (4096, 6144, 1024, W8A8ScheduleId.STATIC_BM128_NW4_GN4),
        (4096, 6144, 2048, W8A8ScheduleId.STATIC_BM128_NW8_BK128_GN0),
        (5120, 2304, 1024, W8A8ScheduleId.STATIC_BM128_NW4_GN4),
        (5120, 2304, 2048, W8A8ScheduleId.STATIC_BM128_NW4_GN4),
        (5120, 2304, 4096, W8A8ScheduleId.STATIC_BM128_NW8_BK128_GN0),
        (5120, 2304, 8192, W8A8ScheduleId.STATIC_BM128_NW8_BK128_GN0),
        (6144, 2048, 1024, W8A8ScheduleId.STATIC_BM128_NW4_GN4),
        (6144, 2048, 2048, W8A8ScheduleId.STATIC_BM128_NW8_BK128_GN0),
        (4608, 5120, 4096, W8A8ScheduleId.STATIC_BM128_NW4_GN4),
        (4608, 5120, 8192, W8A8ScheduleId.STATIC_BM128_NW8_BK128_GN0),
    )
    for n, k, m, expected in fp8_cases:
        selected = Gfx938Heuristics.select_w8a8_n32_schedule(
            gemm_type="dense", experts=1, n=n, k=k, rows=m, cu_count=64, is_fp8=True
        )
        assert selected == (int(expected), 0)

    int8_dense_cases = (
        (4608, 5120, 8192, W8A8ScheduleId.STATIC_BM128_NW4_GN2),
        (4096, 6144, 2048, W8A8ScheduleId.STATIC_BM128_NW4_GN4),
        (6144, 2048, 2048, W8A8ScheduleId.STATIC_BM128_NW4_GN1),
    )
    for n, k, m, expected in int8_dense_cases:
        selected = Gfx938Heuristics.select_w8a8_n32_schedule(
            gemm_type="dense", experts=1, n=n, k=k, rows=m, cu_count=64, is_fp8=False
        )
        assert selected == (int(expected), 0)

    int8_contiguous_cases = (
        (48, 4608, 5120, 256, W8A8ScheduleId.STATIC_BM128_NW4_GN1),
        (16, 4608, 5120, 256, W8A8ScheduleId.STATIC_BM128_NW4_GN2),
        (32, 4096, 6144, 1024, W8A8ScheduleId.STATIC_BM128_NW4_GN0),
    )
    for experts, n, k, m_per_expert, expected in int8_contiguous_cases:
        selected = Gfx938Heuristics.select_w8a8_n32_schedule(
            gemm_type="grouped_contiguous",
            experts=experts,
            n=n,
            k=k,
            rows=experts * m_per_expert,
            valid_shape_m=experts * m_per_expert,
            cu_count=64,
            is_fp8=False,
        )
        assert selected == (int(expected), 0)


def test_w4a16_dual_arch_heuristics_and_group_sizes():
    from humming.tune.hcu import W4A16ScheduleId

    for cls, cus in ((Gfx936Heuristics, 80), (Gfx938Heuristics, 64)):
        assert cls.supports_w4a16_n32(48, 4608, 5120, group_size=32)
        assert cls.supports_w4a16_n32(48, 4608, 5120, group_size=64)
        assert cls.supports_w4a16_n32(48, 4608, 5120, group_size=128)
        assert cls.supports_w4a16_n32(48, 4608, 5120, group_size=0)
        assert not cls.supports_w4a16_n32(48, 4608, 5120, group_size=48)
        assert not cls.supports_w4a16_n32(4, 128, 64, group_size=32)

        sid_adapt, ctas_adapt = cls.select_w4a16_n32_schedule(
            gemm_type="grouped_masked",
            experts=32,
            n=4096,
            k=6144,
            group_size=32,
            rows=32 * 256,
            valid_shape_m=0,
            cu_count=cus,
        )
        assert sid_adapt == int(W4A16ScheduleId.SLIDER_ADAPT)
        assert ctas_adapt == 3 * cus

        sid_idx, ctas_idx = cls.select_w4a16_n32_schedule(
            gemm_type="indexed",
            experts=32,
            n=4096,
            k=6144,
            group_size=32,
            rows=2048,
            block_size=64,
            cu_count=cus,
        )
        assert sid_idx == int(W4A16ScheduleId.INDEXED_SLIDER_NW4)
        assert ctas_idx == 3 * cus

        # 32 KB LDS BM=128 persistent slider caps ctas_per_cu at <= 2
        ctas_bm128 = cls.resolve_w4a16_persistent_ctas(
            int(W4A16ScheduleId.SLIDER_BM128_NW4_GN2),
            gemm_type="grouped_contiguous",
            experts=32,
            n=4096,
            rows=32 * 96,
            valid_shape_m=32 * 96,
            cu_count=cus,
        )
        assert ctas_bm128 == 2 * cus

    for arch, cls in (("gfx936", Gfx936Heuristics), ("gfx938", Gfx938Heuristics)):
        lc_w4a16 = LayerConfig(
            shape_n=4096,
            shape_k=6144,
            num_experts=32,
            a_dtype=dtypes.bfloat16,
            b_dtype=dtypes.uint4,
            c_dtype=dtypes.bfloat16,
            input_scale_group_size=0,
            weight_scale_group_size=32,
            bs_dtype=dtypes.bfloat16,
            hip_arch=arch,
        )
        cfgs = cls.get_configs(lc_w4a16, gemm_type=GemmType.GROUPED_CONTIGUOUS)
        assert len(cfgs) >= 3
        assert cfgs[0][0] == 0 and cfgs[-1][1] == 1 << 30


@pytest.mark.parametrize(
    "m, groups, n, k, cus, expected",
    [
        (40, 1, 3328, 1792, 80, W8A8ScheduleId.W8_PROJECT_SPLITK),
        (64, 1, 4096, 2048, 80, W8A8ScheduleId.W8_PROJECT_SPLITK),
        (49, 8, 512, 2048, 80, W8A8ScheduleId.W8_PROJECT_SPLITK),
        (49, 8, 1024, 4096, 80, W8A8ScheduleId.W8_PROJECT_ROWS),
        (49, 8, 512, 1280, 80, W8A8ScheduleId.W8_PROJECT_ROWS),
        (8, 1, 131072, 4096, 80, W8A8ScheduleId.W8_PROJECT_WIDE),
        (40, 1, 131072, 4096, 96, W8A8ScheduleId.W8_PROJECT_ROWS),
        (128, 1, 131072, 4096, 80, W8A8ScheduleId.W8_PROJECT),
    ],
)
def test_gfx936_projection_grid(m, groups, n, k, cus, expected):
    schedule, _ = Gfx936Heuristics.select_w8a8_n32_schedule(
        gemm_type="dense" if groups == 1 else "grouped_strided",
        experts=groups, n=n, k=k, rows=m * groups, cu_count=cus,
    )
    assert schedule == expected


def test_w16a16_dual_arch_heuristics_and_isolated_namespace():
    from humming.ops.hip_w16a16 import W16A16ScheduleId

    for cls, cus in ((Gfx936Heuristics, 80), (Gfx938Heuristics, 64)):
        assert cls.supports_w16a16_n32(1, 280, 96)
        assert cls.supports_w16a16_n32(70, 3072, 7168)
        assert not cls.supports_w16a16_n32(1, 284, 96)
        assert not cls.supports_w16a16_n32(1, 280, 48)

        # Narrow N multi-M Split-K vs large prefill BN=512
        sid_narrow, _ = cls.select_w16a16_n32_schedule(
            gemm_type="dense", experts=1, n=1536, k=7168, rows=256, cu_count=cus,
        )
        assert sid_narrow == int(W16A16ScheduleId.DENSE_N128_S4)
        sid_prefill, _ = cls.select_w16a16_n32_schedule(
            gemm_type="dense", experts=1, n=28672, k=7168, rows=2048, cu_count=cus,
        )
        assert sid_prefill == int(W16A16ScheduleId.PREFILL_BM128_BN512_BK64_NW8_GN2)
        sid_mid, _ = cls.select_w16a16_n32_schedule(
            gemm_type="dense", experts=1, n=28672, k=7168, rows=512, cu_count=cus,
        )
        assert sid_mid == int(W16A16ScheduleId.PREFILL_BM128_BN256_BK64_NW8)
        assert cls.resolve_w16a16_persistent_ctas(int(W16A16ScheduleId.SLIDER_ADAPT), cu_count=cus) == 3 * cus
        assert cls.resolve_w16a16_persistent_ctas(int(W16A16ScheduleId.PREFILL_BM128_BN512_BK64_NW8_GN2), cu_count=cus) == 0


def test_w4a8_stage1_calibrated_dense_and_linear_policies():
    # gfx936 calibrated Dense decode & prefill
    assert Gfx936Heuristics.select_w4a8_n32_schedule(
        gemm_type="dense", experts=1, n=384, k=7168, rows=16, cu_count=80
    ) == (int(W4A8ScheduleId.W8_DENSE_N32_W2_S8), 0)
    assert Gfx936Heuristics.select_w4a8_n32_schedule(
        gemm_type="dense", experts=1, n=7168, k=12288, rows=16, cu_count=80
    ) == (int(W4A8ScheduleId.W8_DENSE_N32_W8), 0)
    assert Gfx936Heuristics.select_w4a8_n32_schedule(
        gemm_type="dense", experts=1, n=28672, k=7168, rows=16, cu_count=80
    ) == (int(W4A8ScheduleId.W8_DENSE_N64_W2), 0)
    assert Gfx936Heuristics.select_w4a8_n32_schedule(
        gemm_type="dense", experts=1, n=6144, k=7168, rows=48, cu_count=80
    ) == (int(W4A8ScheduleId.W8_DENSE_N128_S4), 0)
    assert Gfx936Heuristics.select_w4a8_n32_schedule(
        gemm_type="dense", experts=1, n=28672, k=7168, rows=48, cu_count=80
    ) == (int(W4A8ScheduleId.W8_DENSE_N128), 0)
    assert Gfx936Heuristics.select_w4a8_n32_schedule(
        gemm_type="dense", experts=1, n=28672, k=7168, rows=128, cu_count=80
    ) == (int(W4A8ScheduleId.STATIC_BM128_NW8_GN1), 0)
    assert Gfx936Heuristics.select_w4a8_n32_schedule(
        gemm_type="dense", experts=1, n=28672, k=7168, rows=512, cu_count=80
    ) == (int(W4A8ScheduleId.STATIC_BM128_NW8_GN1_STREAM), 0)
    # Linear MoE non-512 N routes cleanly to AUTO slider (0, 3*cus) and indexed slider (30, 3*cus)
    assert Gfx936Heuristics.select_w4a8_n32_schedule(
        gemm_type="grouped_masked", experts=32, n=768, k=7168, rows=32 * 16, valid_shape_m=32 * 8, cu_count=80
    ) == (0, 240)
    assert Gfx936Heuristics.select_w4a8_n32_schedule(
        gemm_type="indexed", experts=32, n=768, k=7168, rows=256, block_size=64, cu_count=80
    ) == (int(W4A8ScheduleId.INDEXED_SLIDER_NW4), 240)
    # E32 N3072 K7168 contiguous m/e=64 stays on SLIDER_BM64_8KB
    sid_c64, _ = Gfx936Heuristics.select_w4a8_n32_schedule(
        gemm_type="grouped_contiguous", experts=32, n=3072, k=7168, rows=32 * 64, valid_shape_m=32 * 64, cu_count=80
    )
    assert sid_c64 == int(W4A8ScheduleId.SLIDER_BM64_8KB)


def test_n32_dense_and_fp8_routing_invariants(monkeypatch):
    """Verify compact FP8 isolation, dense physical-row invariance, descriptor spans, and bundled JIT lookup."""
    from humming.jit import hip as hip_jit
    from humming.ops.hip_w8a8 import _w8a8_a_span_ok
    from humming.ops.hip_w16a16 import W16A16ScheduleId, _w16a16_a_span_ok

    monkeypatch.setattr("humming.tune.hcu.current_device", None)

    # Compact FP8 combinations (E4M3xE5M2, E5M2xE5M2) must stay on AUTO (0)
    for a_dt, b_dt in ((dtypes.float8e4m3, dtypes.float8e5m2), (dtypes.float8e5m2, dtypes.float8e5m2)):
        lc = LayerConfig(
            shape_n=280, shape_k=7168, a_dtype=a_dt, b_dtype=b_dt, c_dtype=dtypes.bfloat16,
            as_dtype=dtypes.float32, bs_dtype=dtypes.float32, hip_arch="gfx938",
        )
        for m in (16, 49, 128):
            cfg = Gfx938Heuristics.get_config(lc, m, gemm_type=GemmType.DENSE)
            assert cfg["hcu_w4a8_schedule"] == 0

    # Dense scheduling and CTA resolution must depend only on physical rows, never valid_shape_m
    for cls, cus in ((Gfx936Heuristics, 80), (Gfx938Heuristics, 64)):
        base_w4 = cls.select_w4a8_n32_schedule(
            gemm_type="dense", experts=1, n=4096, k=4096, rows=128, valid_shape_m=0, cu_count=cus,
        )
        assert cls.select_w4a8_n32_schedule(
            gemm_type="dense", experts=1, n=4096, k=4096, rows=128, valid_shape_m=16, cu_count=cus,
        ) == base_w4
        assert not (40 <= base_w4[0] <= 56)

        base_w8 = cls.select_w8a8_n32_schedule(
            gemm_type="dense", experts=1, n=4608, k=5120, rows=128, valid_shape_m=0, cu_count=cus,
        )
        assert cls.select_w8a8_n32_schedule(
            gemm_type="dense", experts=1, n=4608, k=5120, rows=128, valid_shape_m=16, cu_count=cus,
        ) == base_w8
        assert cls.resolve_w4a8_persistent_ctas(
            16, gemm_type="dense", experts=1, n=4608, rows=128, valid_shape_m=0, cu_count=cus,
        ) == cls.resolve_w4a8_persistent_ctas(
            16, gemm_type="dense", experts=1, n=4608, rows=128, valid_shape_m=16, cu_count=cus,
        )

        base_w4a16 = cls.select_w4a16_n32_schedule(
            gemm_type="dense", experts=1, n=4096, k=4096, group_size=128, rows=128, valid_shape_m=0, cu_count=cus,
        )
        assert cls.select_w4a16_n32_schedule(
            gemm_type="dense", experts=1, n=4096, k=4096, group_size=128, rows=128, valid_shape_m=16, cu_count=cus,
        ) == base_w4a16

    # Legacy W8 dense workload_policy override must not bleed into W4A8 dense, and invalid IDs are ignored
    monkeypatch.setattr("humming.tune.hcu.workload_schedule", lambda kind, *_: (48, 0) if kind == "dense" else None)
    sid_w4_iso, _ = Gfx936Heuristics.select_w4a8_n32_schedule.__wrapped__(
        Gfx936Heuristics, gemm_type="dense", experts=1, n=4096, k=4096, rows=16, cu_count=80,
    )
    assert sid_w4_iso != 48

    for bad_sid, bad_ctas in ((39, 0), (30, 0), (24, 0), (16, 70000)):
        monkeypatch.setattr(
            "humming.tune.hcu.workload_schedule", lambda kind, *_, s=bad_sid, c=bad_ctas: (s, c) if kind == "dense" else None
        )
        sid_w8_guard, ctas_w8_guard = Gfx938Heuristics.select_w8a8_n32_schedule.__wrapped__(
            Gfx938Heuristics, gemm_type="dense", experts=1, n=4096, k=4096, rows=16, cu_count=64,
        )
        assert (sid_w8_guard, ctas_w8_guard) != (bad_sid, bad_ctas)
    # Historical alias 18 normalizes to enum member 17
    monkeypatch.setattr("humming.tune.hcu.workload_schedule", lambda kind, *_: (18, 0) if kind == "dense" else None)
    sid_alias, _ = Gfx938Heuristics.select_w8a8_n32_schedule.__wrapped__(
        Gfx938Heuristics, gemm_type="dense", experts=1, n=4096, k=4096, rows=16, cu_count=64,
    )
    assert sid_alias == int(W4A8ScheduleId.SLIDER_BM128_NW8_GN2)

    # W4A8 linear MoE reports hcu_w4a8_n32 family and true slider tile (BN=128, 256 threads)
    lc_lin = _make_w4a8_layer(experts=32, n=768, k=7168, arch="gfx936")
    dec = Gfx936Heuristics.get_tuning_decision(lc_lin, shape_m=32 * 24, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    assert dec.family == "hcu_w4a8_n32"
    assert dec.selected.block_shape == (32, 128, 64)
    assert dec.selected_analysis.num_threads == 256
    assert dec.selected_analysis.smem_size == 4096

    # W16A16 AUTO filters BK64 when K32 panel stride > 0x30000000
    for cls, cus in ((Gfx936Heuristics, 80), (Gfx938Heuristics, 64)):
        sid_wide, _ = cls.select_w16a16_n32_schedule(
            gemm_type="dense", experts=1, n=12_582_920, k=256, rows=65, cu_count=cus,
        )
        assert sid_wide not in (
            int(W16A16ScheduleId.PREFILL_BM128_BN128_BK64),
            int(W16A16ScheduleId.PREFILL_BM128_BN256_BK64_NW8),
            int(W16A16ScheduleId.PREFILL_BM128_BN512_BK64_NW8_GN0),
            int(W16A16ScheduleId.PREFILL_BM128_BN512_BK64_NW8_GN2),
        )

    # Pure arithmetic A-descriptor span & packing K boundary checks (no giant allocations needed)
    assert _w16a16_a_span_ok("grouped_strided", 1 * 512, 512, 2048)
    assert not _w16a16_a_span_ok("grouped_strided", 128 * 1024, 1024, 16384)
    assert not _w16a16_a_span_ok("dense", 128, 1, 9_437_184)
    assert not _w16a16_a_span_ok("dense", 128, 1, 8_388_608)  # 128 * 8388608 * 2 == 0x80000000 > 0x7fffffff
    assert _w16a16_a_span_ok("dense", 128, 1, 8_388_576)      # 128 * 8388576 * 2 == 0x7fffe000 <= 0x7fffffff
    assert Gfx938Heuristics.supports_w16a16_n32(1, 256, 65535 * 32)
    assert not Gfx938Heuristics.supports_w16a16_n32(1, 256, 65536 * 32)
    assert not _w8a8_a_span_ok("dense", 128, 1, 33_554_432)
    assert _w8a8_a_span_ok("dense", 128, 1, 4_194_240)
    assert not _w8a8_a_span_ok("grouped_strided", 128 * 1024, 1024, 18432)

    # Bundled HIP artifacts must resolve without invoking _select_compiler when no local compiler exists
    import tempfile
    from pathlib import Path

    monkeypatch.setattr(hip_jit.shutil, "which", lambda _: None)
    monkeypatch.setattr(
        hip_jit, "_select_compiler", lambda *_: (_ for _ in ()).throw(AssertionError("should not invoke compiler")),
    )
    cands = hip_jit._bundled_flag_candidates("w16a16_n32", "gfx938")
    assert ("-mllvm", "-support-768-vgprs=true", "-DHUMMING_TARGET_GFX938=1") in cands
    assert ("-mllvm", "-enable-num-vgprs-768=true", "-DHUMMING_TARGET_GFX938=1") in cands
    with tempfile.TemporaryDirectory() as td:
        src_bytes = b"// dummy w16 source"
        rel = hip_jit._artifact_relpath(
            "w16a16_n32", src_bytes, "gfx938", ("-mllvm", "-support-768-vgprs=true", "-DHUMMING_TARGET_GFX938=1"),
        )
        fake_so = Path(td) / rel
        fake_so.parent.mkdir(parents=True, exist_ok=True)
        fake_so.write_bytes(b"ELF")
        monkeypatch.setenv("HUMMING_HIP_KERNEL_DIR", td)
        assert hip_jit._compile("w16a16_n32", src_bytes, "gfx938") == fake_so


def test_gfx938_step3p5_w8a8_dense_schedules(monkeypatch):
    monkeypatch.setattr("humming.tune.hcu.current_device", None)
    select = Gfx938Heuristics.select_w8a8_n32_schedule
    cases = (
        # TP4 Decode (bs=1..128) including clamped persistent CTAs
        (3456, 4096, 1, 43, 0),
        (3456, 4096, 32, 42, 0),
        (3456, 4096, 128, 57, 0),
        (3584, 4096, 128, 1, 112),
        (3472, 4096, 16, 43, 0),
        (3472, 4096, 64, 42, 0),
        (3472, 4096, 128, 57, 0),
        (16, 4096, 1, 48, 0),
        (16, 4096, 4, 43, 0),
        (16, 4096, 16, 48, 0),
        (16, 4096, 32, 50, 0),
        (16, 4096, 64, 53, 0),
        (16, 4096, 128, 57, 0),
        (16, 4096, 5_000_000, 8, 192),
        (4096, 3072, 32, 42, 0),
        (4096, 3072, 64, 53, 0),
        (4096, 3072, 128, 1, 128),
        (768, 4096, 128, 7, 64),
        (4096, 384, 64, 7, 128),
        (4096, 384, 128, 1, 128),
        (3072, 4096, 128, 1, 96),
        (4096, 1536, 128, 1, 128),
        (6912, 4096, 1, 42, 0),
        (6912, 4096, 32, 46, 0),
        (6912, 4096, 64, 53, 0),
        (6912, 4096, 128, 57, 0),
        (4096, 3456, 64, 53, 0),
        (4096, 3456, 128, 7, 256),
        (32224, 4096, 16, 51, 0),
        (32224, 4096, 64, 57, 0),
        (32224, 4096, 128, 58, 0),
        # TP1 Prefill (M=2048 & M=16384)
        (13824, 4096, 2048, 12, 0),
        (13824, 4096, 16384, 19, 0),
        (14080, 4096, 2048, 19, 0),
        (14080, 4096, 16384, 19, 0),
        (13888, 4096, 16384, 58, 0),
        (64, 4096, 2048, 57, 0),
        (64, 4096, 16384, 58, 0),
        (4096, 12288, 2048, 14, 0),
        (4096, 12288, 16384, 33, 0),
        (27648, 4096, 2048, 19, 0),
        (27648, 4096, 16384, 33, 0),
        (4096, 13824, 16384, 14, 0),
        (128896, 4096, 1, 43, 0),
        (128896, 4096, 32, 51, 0),
        (128896, 4096, 128, 58, 0),
    )
    for n, k, m, exp_sid, exp_ctas in cases:
        sid, ctas = select(gemm_type="dense", experts=1, n=n, k=k, rows=m, cu_count=64)
        assert (sid, ctas) == (exp_sid, exp_ctas), (n, k, m, sid, ctas)

    # Verify P1-1 / P1-2 guards: calibrated ID 8 stays preserved and M=49..64 rejects M<=48-only ID 43
    from humming.ops.hip_w8a8 import _supports_dense_schedule

    assert select(gemm_type="dense", experts=1, n=576, k=7168, rows=128, cu_count=64)[0] == 8
    assert select(gemm_type="dense", experts=1, n=2176, k=7168, rows=128, cu_count=64)[0] == 8
    assert not _supports_dense_schedule("gfx938", 0, True, 64, 43)
    assert _supports_dense_schedule("gfx938", 0, True, 64, 42)

    # Verify point vs cached get_configs() alignment across finite prefill boundaries
    for n, k, bounds in (
        (4096, 3072, (48, 64, 128)),
        (4096, 12288, (48, 64, 2048)),
        (14080, 4096, (48, 64)),
        (768, 4096, (48, 64, 128)),
    ):
        layer = LayerConfig(
            shape_n=n, shape_k=k, a_dtype=dtypes.int8, b_dtype=dtypes.uint8,
            c_dtype=dtypes.bfloat16, as_dtype=dtypes.float32, bs_dtype=dtypes.float32, hip_arch="gfx938",
        )
        configs = Gfx938Heuristics.get_configs(layer)
        for boundary in bounds:
            for m in (boundary, boundary + 1):
                selected = next(cfg for low, high, cfg in configs if low < m <= high)
                assert selected == Gfx938Heuristics.get_config(layer, m)


def test_gfx938_step3p5_w4a8_moe_schedules(monkeypatch):
    monkeypatch.setattr("humming.tune.hcu.current_device", None)
    select = Gfx938Heuristics.select_w4a8_n32_schedule
    masked_cases = (
        (44, 3072, 4096, 44 * 16, 2, 5),
        (44, 3072, 4096, 44 * 16, 256, 5),
        (44, 3072, 4096, 44 * 32, 1024, 2),
        (44, 4096, 1536, 44 * 16, 2, 10),
        (44, 4096, 1536, 44 * 16, 64, 1),
        (44, 4096, 1536, 44 * 16, 256, 5),
        (44, 4096, 1536, 44 * 32, 1024, 2),
        (22, 3072, 4096, 22 * 16, 64, 5),
        (22, 3072, 4096, 22 * 32, 512, 2),
        (22, 3072, 4096, 22 * 48, 1024, 3),
        (22, 4096, 1536, 22 * 16, 2, 7),
        (22, 4096, 1536, 22 * 16, 64, 1),
        (22, 4096, 1536, 22 * 32, 512, 2),
        (22, 4096, 1536, 22 * 48, 1024, 3),
        (11, 3072, 4096, 11 * 16, 2, 5),
        (11, 3072, 4096, 11 * 16, 64, 10),
        (11, 3072, 4096, 11 * 96, 1024, 2),
        (11, 4096, 1536, 11 * 16, 2, 7),
        (11, 4096, 1536, 11 * 16, 64, 10),
        (11, 4096, 1536, 11 * 96, 1024, 16),
    )
    for experts, n, k, rows, valid_m, exp_sid in masked_cases:
        sid, _ = select(
            gemm_type="grouped_masked", experts=experts, n=n, k=k,
            rows=rows, valid_shape_m=valid_m, cu_count=64,
        )
        assert sid == exp_sid, (experts, n, k, valid_m, sid)

    for n, k, rows, exp_sid in (
        (3072, 4096, 16384, 11),
        (3072, 4096, 131072, 10),
        (4096, 1536, 16384, 10),
        (4096, 1536, 131072, 10),
    ):
        sid, ctas = select(
            gemm_type="grouped_contiguous", experts=44, n=n, k=k, rows=rows, cu_count=64,
        )
        assert (sid, ctas) == (exp_sid, 0), (n, k, rows, sid, ctas)


def test_gfx938_step3p5_w16a16_moe_schedules():
    select = Gfx938Heuristics.select_w16a16_n32_schedule
    cases = (
        # (mode, experts, n, k, rows, valid_m, exp_sid, exp_ctas)
        ("grouped_masked", 44, 3072, 4096, 44 * 16, 2, 30, 256),
        ("grouped_masked", 44, 3072, 4096, 44 * 16, 256, 20, 0),
        ("grouped_masked", 44, 4096, 1536, 44 * 16, 2, 30, 256),
        ("grouped_masked", 44, 4096, 1536, 44 * 16, 256, 33, 256),
        ("grouped_masked", 22, 3072, 4096, 22 * 16, 32, 20, 0),
        ("grouped_masked", 22, 4096, 1536, 22 * 16, 128, 33, 192),
        ("grouped_masked", 11, 3072, 4096, 11 * 16, 32, 33, 192),
        ("grouped_masked", 11, 3072, 4096, 11 * 16, 128, 34, 256),
        ("grouped_masked", 11, 3072, 4096, 11 * 32, 256, 20, 0),
        ("grouped_masked", 11, 4096, 1536, 11 * 16, 128, 33, 256),
        ("grouped_masked", 11, 4096, 1536, 11 * 32, 256, 34, 256),
        ("grouped_contiguous", 44, 3072, 4096, 16384, 0, 35, 128),
        ("grouped_contiguous", 44, 3072, 4096, 32768, 0, 29, 0),
        ("grouped_contiguous", 44, 3072, 4096, 131072, 0, 28, 0),
        ("grouped_contiguous", 44, 4096, 1536, 16384, 0, 29, 0),
        ("grouped_contiguous", 44, 4096, 1536, 32768, 0, 28, 0),
        ("grouped_contiguous", 44, 4096, 1536, 131072, 0, 29, 0),
    )
    for mode, experts, n, k, rows, valid_m, exp_sid, exp_ctas in cases:
        sid, ctas = select(
            gemm_type=mode, experts=experts, n=n, k=k,
            rows=rows, valid_shape_m=valid_m, cu_count=64,
        )
        assert (sid, ctas) == (exp_sid, exp_ctas), (mode, experts, n, k, rows, valid_m, sid, ctas)
