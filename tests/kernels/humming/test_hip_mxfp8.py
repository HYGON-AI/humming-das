import json
import pytest
import safetensors.torch
import torch

from humming import dtypes, ops
from humming.config import LayerConfig
from humming.layer import HummingLayer
from humming.ops.hip_gemm import prepare_weights
from humming.testing.data import generate_moe_tensors
from humming.testing.process_input import (
    assert_process_input_close,
    decode_quantized,
    process_input_ref,
    unpack_group_scales,
)

pytestmark = pytest.mark.skipif(
    not torch.version.hip
    or not torch.cuda.is_available()
    or torch.cuda.get_device_properties(0).gcnArchName.partition(":")[0] not in ("gfx936", "gfx938"),
    reason="requires HCU gfx936 or gfx938",
)


def test_public_ops_interface_matches_upstream():
    expected_ops = [
        "register_kernel",
        "register_process_input_kernel",
        "get_kernel_smem_size",
        "launch_kernel",
        "process_input",
        "convert_weight",
        "quant_weight",
        "dequant_weight",
        "repack_weight",
        "pack_weight",
        "unpack_weight",
        "humming_gemm",
        "process_mxfp4_w4a8_weight",
        "tops_bench",
    ]
    assert ops.__all__ == expected_ops


@pytest.mark.parametrize("arch", ["gfx936", "gfx938"])
@pytest.mark.parametrize("experts", [0, 4])
def test_mxfp8_raw_e8m0_weight_prepare(arch, experts):
    n, k = 64, 192
    config = LayerConfig(
        hip_arch=arch,
        sm_version=90,
        num_experts=experts,
        shape_n=n,
        shape_k=k,
        a_dtype="float8e4m3",
        b_dtype="float8e4m3",
        c_dtype="bfloat16",
        bs_dtype="float8e8m0",
        input_scale_group_size=32,
        weight_scale_group_size=32,
    )
    assert config.as_dtype == dtypes.float8e8m0
    assert config.supports_raw_e8m0_weight_scale
    assert not config.use_fused_e8m0_scale

    prefix = (experts,) if experts else ()
    raw_weight = torch.arange((experts or 1) * n * (k // 4), dtype=torch.int32).view(*prefix, n, k // 4)
    raw_scales = torch.randint(110, 140, (*prefix, n, k // 32), dtype=torch.uint8).view(torch.float8_e8m0fnu)
    prepared = prepare_weights(config, {"weight": raw_weight, "weight_scale": raw_scales})
    assert prepared["weight"].shape == (*prefix, n // 16, k // 32, 4, 16, 2)
    assert prepared["weight_scale"].dtype == torch.uint8
    assert prepared["weight_scale"].shape == (*prefix, n // 16, k // 32, 4, 4)
    unpacked_ws = (
        prepared["weight_scale"]
        .view(-1, n // 16, k // 32, 4, 4)
        .permute(0, 1, 4, 3, 2)
        .reshape(*prefix, n, k // 32)
    )
    assert torch.equal(unpacked_ws, raw_scales.view(torch.uint8))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("m_major", [False, True])
@pytest.mark.parametrize("m,k", [(1, 128), (19, 256), (65, 576)])
def test_mxfp8_dynamic_group_quantization(dtype, m_major, m, k):
    torch.manual_seed(2026)
    x = torch.randn(m, k, dtype=dtype, device="cuda") * 3.0
    x[0, :32] = 0
    if m > 1:
        x[1, :32] *= 1e-4

    options = dict(
        quant_mode="dynamic_group",
        quant_dtype="float8e4m3",
        quant_group_size=32,
        group_scale_dtype="float8e8m0",
        use_m_major_input_scale=m_major,
    )
    actual = ops.process_input(x, **options)
    expected = process_input_ref(x.float(), **options)
    assert_process_input_close(
        actual,
        expected,
        quant_mode="dynamic_group",
        quant_dtype="float8e4m3",
        quant_group_size=32,
        group_scale_dtype="float8e8m0",
        use_m_major_input_scale=m_major,
    )


@pytest.mark.parametrize("wide", [False, True])
def test_mxfp8_masked_quantization_and_graph(wide):
    torch.manual_seed(901)
    experts, cap, k = 4, 11, 256
    x = torch.randn(experts * cap, k, dtype=torch.bfloat16, device="cuda")
    ref_q, ref_s, _ = ops.process_input(
        x,
        quant_mode="dynamic_group",
        quant_dtype="float8e4m3",
        quant_group_size=32,
        group_scale_dtype="float8e8m0",
    )
    out_q = torch.empty_like(ref_q)
    out_s = torch.empty_like(ref_s)
    counts = torch.zeros(experts, device="cuda", dtype=torch.int64 if wide else torch.int32)

    def run():
        ops.process_input(
            x,
            outputs=out_q,
            group_scales=out_s,
            quant_mode="dynamic_group",
            quant_dtype="float8e4m3",
            quant_group_size=32,
            group_scale_dtype="float8e8m0",
            layout="grouped_mask",
            expert_tokens=counts,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()

    for live in ([0, 0, 0, 0], [11, 1, 0, 5], [2, 7, 0, 3]):
        mask = (torch.arange(cap).unsqueeze(0) < torch.tensor(live)[:, None]).flatten().cuda()
        counts.copy_(torch.tensor(live))
        out_q.fill_(0x5A)
        out_s.fill_(-123456)
        graph.replay()
        assert torch.equal(out_q[mask], ref_q[mask])
        assert torch.equal(out_s[mask], ref_s[mask])
        assert (out_q[~mask] == 0x5A).all()
        assert (out_s[~mask] == -123456).all()


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("m_major", [False, True])
@pytest.mark.parametrize("m,n,k,has_bias", [
    (1, 128, 256, False),
    (15, 256, 256, True),
    (45, 192, 160, False),
    (113, 256, 128, True),
    (260, 256, 256, False),
    (19, 83, 128, True),  # Unaligned N fallback with raw 1-byte E8M0 weight scale
])
def test_mxfp8_dense_schedules_and_tails(out_dtype, m_major, m, n, k, has_bias):
    torch.manual_seed(512 + m + n)
    layer = HummingLayer(
        n,
        k,
        {"dtype": "float8e4m3", "scale_dtype": "float8e8m0", "group_size": 32},
        {"dtype": "float8e4m3", "scale_dtype": "float8e8m0", "group_size": 32},
        has_bias=has_bias,
        torch_dtype=out_dtype,
    ).cuda()
    layer.load_from_unquantized(torch.randn(n, k, device="cuda", dtype=out_dtype) * 0.5)
    if has_bias:
        layer.bias.data.copy_(torch.randn_like(layer.bias) * 0.2)
    w_deq = layer.weight_schema.dequant_tensors(layer.state_dict()).float().cpu()
    b_cpu = layer.bias.float().cpu() if has_bias else 0.0

    x = torch.randn(m, k, device="cuda", dtype=out_dtype) * 0.5
    q, gs, _ = ops.process_input(
        x,
        quant_mode="dynamic_group",
        quant_dtype="float8e4m3",
        quant_group_size=32,
        group_scale_dtype="float8e8m0",
        use_m_major_input_scale=m_major,
    )
    a_scales = unpack_group_scales(gs, m, k // 32, dtypes.float8e8m0, m_major).float().cpu()
    a_deq = decode_quantized(q, "float8e4m3").float().cpu() * a_scales.repeat_interleave(32, dim=-1)
    expected = a_deq @ w_deq.T + b_cpu

    layer.transform()
    assert layer.weight_scale.dtype == torch.uint8
    actual = layer(x, compute_config={"use_m_major_input_scale": m_major})
    torch.testing.assert_close(actual.float().cpu(), expected, rtol=0.015, atol=0.06)


@pytest.mark.parametrize("route", ["grouped_masked", "grouped_contiguous", "indexed"])
@pytest.mark.parametrize("m_per_expert,k", [(5, 256), (37, 160), (96, 128)])
def test_mxfp8_moe_routes_and_graph(route, m_per_expert, k):
    torch.manual_seed(777 + m_per_expert)
    experts, n = 4, 128
    rows = experts * m_per_expert
    layer = HummingLayer(
        n,
        k,
        {"dtype": "float8e4m3", "scale_dtype": "float8e8m0", "group_size": 32},
        {"dtype": "float8e4m3", "scale_dtype": "float8e8m0", "group_size": 32},
        num_experts=experts,
        torch_dtype=torch.bfloat16,
    ).cuda()
    layer.load_from_unquantized(torch.randn(experts, n, k, device="cuda", dtype=torch.bfloat16) * 0.4)
    w_deq = layer.weight_schema.dequant_tensors(layer.state_dict()).float().cpu()
    layer.transform()
    assert layer.weight_scale.dtype == torch.uint8

    x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16) * 0.4
    q, gs, _ = ops.process_input(
        x,
        quant_mode="dynamic_group",
        quant_dtype="float8e4m3",
        quant_group_size=32,
        group_scale_dtype="float8e8m0",
    )
    a_scales = unpack_group_scales(gs, rows, k // 32, dtypes.float8e8m0, False).float().cpu()
    a_deq = decode_quantized(q, "float8e4m3").float().cpu() * a_scales.repeat_interleave(32, dim=-1)

    if route == "grouped_masked":
        live_list = [0, min(3, m_per_expert), m_per_expert, max(1, m_per_expert // 2)]
        counts = torch.tensor(live_list, device="cuda", dtype=torch.int32)
        out = torch.full((rows, n), -777.0, device="cuda", dtype=torch.bfloat16)
        layer(x, outputs=out, expert_layout=counts, compute_config={"gemm_type": route})
        out_3d = out.view(experts, m_per_expert, n)
        a_3d = a_deq.view(experts, m_per_expert, k)
        for e, lv in enumerate(live_list):
            if lv > 0:
                ref = a_3d[e, :lv] @ w_deq[e].T
                torch.testing.assert_close(out_3d[e, :lv].float().cpu(), ref, rtol=0.015, atol=0.06)
            assert (out_3d[e, lv:] == -777.0).all()

        # Verify CUDA/HIP Graph replay with dynamic counts including empty rank
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            layer(q, input_scale=gs, outputs=out, expert_layout=counts, compute_config={"gemm_type": route})
        for replay_live in ([0, 0, 0, 0], [m_per_expert, 0, 1, 2]):
            counts.copy_(torch.tensor(replay_live))
            out.fill_(-555.0)
            graph.replay()
            for e, lv in enumerate(replay_live):
                if lv > 0:
                    ref = a_3d[e, :lv] @ w_deq[e].T
                    torch.testing.assert_close(out_3d[e, :lv].float().cpu(), ref, rtol=0.015, atol=0.06)
                assert (out_3d[e, lv:] == -555.0).all()
    elif route == "grouped_contiguous":
        c0 = m_per_expert // 2
        c2 = rows - c0
        offsets = torch.tensor([0, c0, c0, rows, rows], device="cuda", dtype=torch.int32)
        actual = layer(x, expert_layout=offsets, compute_config={"gemm_type": route})
        expected = torch.empty((rows, n), dtype=torch.float32)
        expected[:c0] = a_deq[:c0] @ w_deq[0].T
        expected[c0:] = a_deq[c0:] @ w_deq[2].T
        torch.testing.assert_close(actual.float().cpu(), expected, rtol=0.015, atol=0.06)
    else:
        top_k = 2
        ids = torch.rand(rows, experts, device="cuda").topk(top_k, dim=1).indices
        _, _, sorted_ids, expert_ids, padded = generate_moe_tensors(ids, experts, route, 32)
        actual = layer(
            x,
            top_k=top_k,
            sorted_ids=sorted_ids,
            expert_ids=expert_ids,
            num_tokens_padded=padded,
            compute_config={"gemm_type": route},
        )
        owners = ids.cpu()
        expected = torch.empty((rows * top_k, n), dtype=torch.float32)
        for r_idx in range(rows):
            for k_idx in range(top_k):
                e = int(owners[r_idx, k_idx])
                expected[r_idx * top_k + k_idx] = a_deq[r_idx] @ w_deq[e].T
        torch.testing.assert_close(actual.float().cpu(), expected, rtol=0.015, atol=0.06)


def test_mxfp8_subnormals_and_distant_exponents_exact():
    n, k = 32, 64
    layer = HummingLayer(
        n,
        k,
        {"dtype": "float8e4m3", "scale_dtype": "float8e8m0", "group_size": 32},
        {"dtype": "float8e4m3", "scale_dtype": "float8e8m0", "group_size": 32},
        torch_dtype=torch.float16,
    ).cuda()
    # Weight codes: pure subnormal code 2 (2 * 2^-9 = 2^-8) in group 0, normal code 0x38 (1.0) in group 1
    w_bytes = torch.zeros((n, k), dtype=torch.uint8, device="cuda")
    w_bytes[:, :32] = 0x02
    w_bytes[:, 32:] = 0x38
    layer.weight.data.copy_(w_bytes.view(torch.int32))
    # Weight E8M0 scales: 135 (2^8) for group 0 -> 2^-8 * 2^8 = 1.0; 107 (2^-20) for group 1
    ws_codes = torch.tensor([135, 107], dtype=torch.uint8, device="cuda").expand(n, 2).contiguous()
    layer.weight_scale.data.view(torch.uint8).copy_(ws_codes)
    layer.transform()

    # Activation: pure subnormal code 4 (4 * 2^-9 = 2^-7) in group 0 with scale 134 (2^7) -> 1.0;
    # normal code 0x38 (1.0) in group 1 with scale 147 (2^20) -> group 1 product = 1 * 2^-20 * 2^20 = 1.0
    a_bytes = torch.zeros((2, k), dtype=torch.uint8, device="cuda")
    a_bytes[0, :32] = 0x04
    a_bytes[1, 32:] = 0x38
    as_words = torch.zeros((2, 1), dtype=torch.int32, device="cuda")
    as_words[0, 0] = 134 | (127 << 8)
    as_words[1, 0] = 127 | (147 << 8)

    y = layer(a_bytes.view(torch.float8_e4m3fn), input_scale=as_words)
    expected = torch.full((2, n), 32.0, dtype=torch.float32)
    torch.testing.assert_close(y.float().cpu(), expected, rtol=0, atol=0)


def test_modelopt_mxfp8_safetensors_checkpoint(tmp_path):
    n, k = 64, 128
    cfg = {
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MXFP8",
        }
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    w_fp8 = (torch.randn(n, k) * 0.5).to(torch.float8_e4m3fn)
    ws_u8 = torch.full((n, k // 32), 126, dtype=torch.uint8)
    safetensors.torch.save_file(
        {"linear.weight": w_fp8, "linear.weight_scale": ws_u8},
        str(tmp_path / "model.safetensors"),
    )
    layer = HummingLayer.from_safetensors(str(tmp_path), "linear.", torch_dtype=torch.bfloat16).cuda()
    layer.transform()
    assert layer.weight_scale.dtype == torch.uint8

    x = torch.randn(8, k, dtype=torch.bfloat16, device="cuda")
    y = layer(x)
    q, gs, _ = ops.process_input(
        x,
        quant_mode="dynamic_group",
        quant_dtype="float8e4m3",
        quant_group_size=32,
        group_scale_dtype="float8e8m0",
    )
    a_s = unpack_group_scales(gs, 8, k // 32, dtypes.float8e8m0, False).float().cpu()
    a_deq = decode_quantized(q, "float8e4m3").float().cpu() * a_s.repeat_interleave(32, dim=-1)
    w_deq = w_fp8.float() * (2.0 ** (ws_u8.float() - 127.0)).repeat_interleave(32, dim=-1)
    expected = a_deq @ w_deq.T
    torch.testing.assert_close(y.float().cpu(), expected, rtol=0.015, atol=0.06)


def test_mxfp8_real_world_verify_and_large_m_schedules():
    torch.manual_seed(20261207)
    # 1. X3-VERIFY-BS4 style sparse MoE (E=64, cap=16, 40 active experts, total live rows=120 > 64)
    E, cap, N, K = 64, 16, 256, 256
    moe_layer = HummingLayer(
        N,
        K,
        {"dtype": "float8e4m3", "scale_dtype": "float8e8m0", "group_size": 32},
        {"dtype": "float8e4m3", "scale_dtype": "float8e8m0", "group_size": 32},
        num_experts=E,
        torch_dtype=torch.bfloat16,
    ).cuda()
    moe_layer.load_from_unquantized(torch.randn(E, N, K, device="cuda", dtype=torch.bfloat16) * 0.3)
    w_moe_deq = moe_layer.weight_schema.dequant_tensors(moe_layer.state_dict()).float().cpu()
    moe_layer.transform()

    counts_list = [3 if i < 40 else 0 for i in range(E)]
    counts = torch.tensor(counts_list, dtype=torch.int32, device="cuda")
    x_moe = torch.randn(E * cap, K, device="cuda", dtype=torch.bfloat16) * 0.3
    q_moe, gs_moe, _ = ops.process_input(
        x_moe,
        quant_mode="dynamic_group",
        quant_dtype="float8e4m3",
        quant_group_size=32,
        group_scale_dtype="float8e8m0",
    )
    a_moe_scales = unpack_group_scales(gs_moe, E * cap, K // 32, dtypes.float8e8m0, False).float().cpu()
    a_moe_deq = (decode_quantized(q_moe, "float8e4m3").float().cpu() * a_moe_scales.repeat_interleave(32, dim=-1)).view(E, cap, K)
    out_moe = torch.full((E * cap, N), -321.0, device="cuda", dtype=torch.bfloat16)
    moe_layer(x_moe, outputs=out_moe, expert_layout=counts, valid_shape_m=120, compute_config={"gemm_type": "grouped_masked"})
    out_moe_3d = out_moe.view(E, cap, N)
    for e, lv in enumerate(counts_list):
        if lv > 0:
            ref = a_moe_deq[e, :lv] @ w_moe_deq[e].T
            torch.testing.assert_close(out_moe_3d[e, :lv].float().cpu(), ref, rtol=0.015, atol=0.06)
        assert (out_moe_3d[e, lv:] == -321.0).all()

    # 2. Dense shapes exercising Split-K (M=32, M=64), 32x64 (M=256, N=2048), and 512-thread 128x128 (M=1024, N=4096)
    for m_sz, n_sz, k_sz in [(32, 2048, 512), (64, 4096, 256), (256, 2048, 256), (1024, 4096, 256)]:
        dense = HummingLayer(
            n_sz,
            k_sz,
            {"dtype": "float8e4m3", "scale_dtype": "float8e8m0", "group_size": 32},
            {"dtype": "float8e4m3", "scale_dtype": "float8e8m0", "group_size": 32},
            torch_dtype=torch.bfloat16,
        ).cuda()
        dense.load_from_unquantized(torch.randn(n_sz, k_sz, device="cuda", dtype=torch.bfloat16) * 0.25)
        w_deq = dense.weight_schema.dequant_tensors(dense.state_dict()).float().cpu()
        dense.transform()
        xd = torch.randn(m_sz, k_sz, device="cuda", dtype=torch.bfloat16) * 0.25
        qd, gsd, _ = ops.process_input(
            xd,
            quant_mode="dynamic_group",
            quant_dtype="float8e4m3",
            quant_group_size=32,
            group_scale_dtype="float8e8m0",
        )
        asd = unpack_group_scales(gsd, m_sz, k_sz // 32, dtypes.float8e8m0, False).float().cpu()
        adeq = decode_quantized(qd, "float8e4m3").float().cpu() * asd.repeat_interleave(32, dim=-1)
        actual = dense(xd)
        torch.testing.assert_close(actual.float().cpu(), adeq @ w_deq.T, rtol=0.015, atol=0.06)
