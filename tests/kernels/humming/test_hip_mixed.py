from types import SimpleNamespace

import pytest
import torch

from humming import dtypes, ops
from humming.jit.hip import TARGETS
from humming.layer import HummingLayer
from humming.testing.process_input import decode_quantized

pytestmark = pytest.mark.skipif(
    not torch.version.hip
    or not torch.cuda.is_available()
    or torch.cuda.get_device_properties(0).gcnArchName.partition(":")[0] not in TARGETS,
    reason="requires HCU",
)


@pytest.mark.parametrize(
    "a,b",
    [
        ("float16", "uint4"),
        ("bfloat16", "float6e3m2"),
        ("float8e4m3", "float4e2m1"),
        ("float8e5m2", "float8e5m2"),
        ("float8e4m3", "float8e5m2"),
        ("float8e5m2", "float8e4m3"),
        ("float8e5m2", "float4e0m3"),
        ("int8", "uint8"),
        ("int8", "float4e2m1"),
        ("int8", "float4e0m3"),
        ("float8e3m4", "uint2"),
        ("float4e2m1", "float4e2m1"),
        ("float4e0m3", "uint3"),
        ("int4", "uint3"),
        ("int8", "uint7"),
    ],
)
def test_checkpoint_to_mixed_mmac(a, b):
    torch.manual_seed(2026)
    n, k = 83, 128
    layer = HummingLayer(
        n, k, {"dtype": b, "group_size": 32}, {"dtype": a}, has_bias=True, torch_dtype=torch.bfloat16
    ).cuda()
    layer.load_from_unquantized(torch.randn(n, k, device="cuda", dtype=torch.bfloat16))
    layer.bias.data.copy_(torch.randn_like(layer.bias))
    weight = layer.weight_schema.dequant_tensors(layer.state_dict()).float().cpu()
    x = torch.randn(23, k, device="cuda").to(torch.float16 if a == "float16" else torch.bfloat16)
    xx = x.float().cpu()
    if a not in ("float16", "bfloat16"):
        codes, _, scales = ops.process_input(x, quant_mode="dynamic_token", quant_dtype=a)
        xx = decode_quantized(codes, a).cpu() * scales.cpu()
    expected = xx @ weight.T + layer.bias.float().cpu()
    layer.transform()
    y = layer(x)
    torch.testing.assert_close(y.cpu().float(), expected, rtol=0.01, atol=0.05)


@pytest.mark.parametrize("layout", ["grouped_masked", "grouped_contiguous", "indexed"])
@pytest.mark.parametrize("a,b,zp", [
    ("bfloat16", "uint4", True),
    ("int8", "uint8", False),
    ("int8", "float4e2m1", False),
    ("float8e4m3", "float8e5m2", False),
    ("float4e2m1", "float4e2m1", False),
])
def test_mixed_expert_routing(layout, a, b, zp):
    from humming.testing.data import generate_moe_tensors

    torch.manual_seed(441)
    n, k, e, m = 64, 128, 3, 18
    layer = HummingLayer(
        n,
        k,
        {"dtype": b, "group_size": 32, "has_zero_point": zp},
        {"dtype": a},
        num_experts=e,
        torch_dtype=torch.bfloat16,
    ).cuda()
    layer.load_from_unquantized(torch.randn(e, n, k, device="cuda", dtype=torch.bfloat16))
    w = layer.weight_schema.dequant_tensors(layer.state_dict()).float().cpu()
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    xx = x.float().cpu()
    if a != "bfloat16":
        codes, _, scales = ops.process_input(x, quant_mode="dynamic_token", quant_dtype=a)
        xx = decode_quantized(codes, a).cpu() * scales.cpu()
    layer.transform()
    if layout == "indexed":
        top_k = 2
        ids = torch.rand(m, e).topk(top_k, dim=1).indices
        _, _, s, ex, p = generate_moe_tensors(ids.cuda(), e, layout, 16)
        args = dict(
            top_k=2,
            sorted_ids=s,
            expert_ids=ex,
            num_tokens_padded=p,
            tuning_config={"block_shape": [16, 64, 16]},
        )
        expected = torch.stack([xx[i // top_k] @ w[expert].T for i, expert in enumerate(ids.flatten())])
    else:
        spans = [(0, 0), (6, 10), (12, 18)] if layout == "grouped_masked" else [(0, 0), (0, 4), (4, 18)]
        offsets = [0, 4, 6] if layout == "grouped_masked" else [0, 0, 4, 18]
        out = torch.full((m, n), -777, dtype=torch.bfloat16, device="cuda")
        args = dict(expert_layout=torch.tensor(offsets, device="cuda"), outputs=out)
        expected = out.float().cpu()
        for expert, (start, end) in enumerate(spans):
            expected[start:end] = xx[start:end] @ w[expert].T
    y = layer(x, compute_config={"gemm_type": layout}, **args)
    torch.testing.assert_close(y.cpu().float(), expected, rtol=0.01, atol=0.05)


@pytest.mark.parametrize("m_major", [True, False])
@pytest.mark.parametrize("m,k", [(7, 256), (1, 64)])
def test_mixed_group_scales(m_major, m, k):
    torch.manual_seed(250)
    n = 64
    layer = HummingLayer(
        n,
        k,
        {"dtype": "float4e2m1", "group_size": 32},
        {"dtype": "float8e4m3", "group_size": 64, "scale_dtype": "float8e8m0"},
        torch_dtype=torch.bfloat16,
    ).cuda()
    layer.load_from_unquantized(torch.randn(n, k, device="cuda", dtype=torch.bfloat16))
    w = layer.weight_schema.dequant_tensors(layer.state_dict()).cpu()
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    from humming.testing.process_input import unpack_group_scales

    q, scales, _ = ops.process_input(
        x,
        quant_mode="dynamic_group",
        quant_dtype="float8e4m3",
        quant_group_size=64,
        group_scale_dtype="float8e8m0",
        use_m_major_input_scale=m_major,
    )
    scale = unpack_group_scales(scales, m, k // 64, dtypes.float8e8m0, m_major)
    expected = (q.float() * scale.float().repeat_interleave(64, dim=-1)).cpu() @ w.T
    layer.transform()
    actual = layer(x, compute_config={"use_m_major_input_scale": m_major})
    torch.testing.assert_close(actual.cpu().float(), expected, atol=0.05, rtol=0.01)


def test_token_scale_spanning_multiple_blocks():
    torch.manual_seed(434)
    x = torch.randn((3, 8202), device="cuda")
    # The two-element input alignment forces several blocks per token.
    x[:, 7192] *= 20
    q, _, s = ops.process_input(x, quant_mode="dynamic_token", quant_dtype="int8")
    expected = x.abs().amax(1, keepdim=True) / 127
    torch.testing.assert_close(s, expected, rtol=1e-6, atol=0)
    torch.testing.assert_close(q, (x / expected).round().clamp(-127, 127).to(torch.int8), rtol=0, atol=1)


@pytest.mark.parametrize("group_size", [32, 64])
def test_fused_int8_mxfp4_scale(group_size):
    from humming.config import ComputeConfig, LayerConfig
    from humming.testing import KernelTestCase, KernelTestRunner

    config = LayerConfig(
        shape_n=256,
        shape_k=256,
        a_dtype=dtypes.int8,
        b_dtype=dtypes.float4e2m1,
        bs_dtype=dtypes.float8e8m0,
        c_dtype=dtypes.bfloat16,
        weight_scale_group_size=group_size,
    )
    assert config.use_fused_e8m0_scale
    case = KernelTestCase(
        name="fused-int8-mxfp4", layer_config=config, compute_config=ComputeConfig(gemm_type="dense"), seed=73
    )
    assert KernelTestRunner(case).run(shape_ms=[1, 17, 63])


@pytest.mark.parametrize("arch, uses_split_k", [("gfx936", True), ("gfx938", False)])
def test_hcu_masked_w4a8_policy(monkeypatch, arch, uses_split_k):
    from humming import tune

    device = SimpleNamespace(sm_version=0, hip_arch=arch, is_ppu=False)
    monkeypatch.setattr(tune, "DeviceInfo", lambda index: device)
    policy = tune.get_heuristics_class(0)
    for k in (2048, 4096):
        assert policy.supports_masked_w4a8_split_k(64, 4096, k) == uses_split_k
    assert not policy.supports_masked_w4a8_split_k(65, 4096, 4096)
    assert not policy.supports_masked_w4a8_split_k(64, 2048, 4096)
    assert not policy.supports_masked_w4a8_split_k(64, 4096, 1024)


@pytest.mark.parametrize("arch", ["gfx936", "gfx938"])
@pytest.mark.parametrize("a", [dtypes.float8e4m3, dtypes.float8e5m2])
@pytest.mark.parametrize("b", [dtypes.float8e4m3, dtypes.float8e5m2, dtypes.float4e2m1, dtypes.float4e0m3])
def test_hcu_fp8_instruction_policy(arch, a, b):
    from humming.tune.hcu import hcu_heuristics_map

    policy = hcu_heuristics_map[arch]
    assert policy.use_fp8_mmac(a, b) == (arch == "gfx938")
    assert not policy.use_fp8_mmac(a, b, has_zero_point=True)
    assert not policy.use_fp8_mmac(a, b, use_f16_accum=True)


@pytest.mark.parametrize("weight_dtype", ["uint8", "float4e2m1", "float4e0m3"])
def test_registered_gemm_with_partial_k_tile(weight_dtype):
    from humming.kernel.humming import HummingKernel

    torch.manual_seed(395)
    n, k, rows = 83, 192, 19
    layer = HummingLayer(
        n, k, {"dtype": weight_dtype, "group_size": 48}, {"dtype": "int8"}, torch_dtype=torch.bfloat16
    ).cuda()
    layer.load_from_unquantized(torch.randn(n, k, dtype=torch.bfloat16, device="cuda"))
    ref_weight = layer.weight_schema.dequant_tensors(layer.state_dict()).cpu().float()
    x = torch.randint(-128, 128, (rows, k), device="cuda", dtype=torch.int8)
    scale = torch.rand(rows, 1, device="cuda") * 0.025
    expected = (x.float().cpu() * scale.cpu()) @ ref_weight.T
    layer.transform()
    config = layer.humming_config.to_str()
    args = dict(weight=layer.weight, weight_scale=layer.weight_scale, input_scale=scale)
    configs = HummingKernel.prepare_kernels(config, device=x.device)
    y = ops.launch_kernel(configs=configs.tolist(), inputs=x, **args)
    torch.testing.assert_close(y.float().cpu(), expected, rtol=0.01, atol=0.05)

    def forward(inputs):
        return ops.humming_gemm(layer_config=config, inputs=inputs, **args)

    captured = torch.compile(forward, fullgraph=True, backend="eager")(x)
    torch.testing.assert_close(captured, y, rtol=0, atol=0)
