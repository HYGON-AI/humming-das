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
        ("float8e4m3", "uint4"),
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
    ("float8e4m3", "uint4", False),
    ("float8e4m3", "float4e2m1", False),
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
@pytest.mark.parametrize("b", [dtypes.float8e4m3, dtypes.float8e5m2, dtypes.float4e2m1, dtypes.float4e0m3, dtypes.uint4])
def test_hcu_fp8_instruction_policy(arch, a, b):
    from humming.tune.hcu import hcu_heuristics_map

    policy = hcu_heuristics_map[arch]
    assert policy.use_fp8_mmac(a, b) == (arch == "gfx938")
    assert not policy.use_fp8_mmac(a, b, has_zero_point=True)
    assert not policy.use_fp8_mmac(a, b, use_f16_accum=True)


@pytest.mark.parametrize("weight_dtype", ["uint4", "uint8", "float4e2m1", "float4e0m3"])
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


@pytest.mark.parametrize("fmt", ["uint4", "float4e2m1"])
def test_hcu_load_range_dispatch(fmt):
    from humming.jit.hip import device_arch, registered_config
    from humming.kernel.humming import HummingKernel

    layer = HummingLayer(128, 384, {"dtype": fmt, "group_size": 48}, {"dtype": "int8"},
                         torch_dtype=torch.bfloat16).cuda()
    layer.load_from_unquantized(torch.randn(128, 384, device="cuda", dtype=torch.bfloat16))
    reference = layer.weight_schema.dequant_tensors(layer.state_dict()).float()
    layer.transform()
    weight_ptr = layer.weight.data_ptr()
    configs = HummingKernel.prepare_kernels(layer.humming_config.to_str(), device=layer.weight.device)
    if device_arch(layer.weight.device) == "gfx936":
        assert registered_config(configs, 16)["path"] != registered_config(configs, 17)["path"]
        override = HummingKernel.prepare_kernels(
            layer.humming_config.to_str(), tuning_config={"use_gate_lds": False}, device=layer.weight.device
        )
        for rows in (16, 17):
            assert registered_config(override, rows)["path"] == registered_config(configs, rows)["path"]
    for rows in (1, 16, 17, 128):
        x = torch.randint(-127, 128, (rows, 384), device="cuda", dtype=torch.int8)
        scale = torch.rand(rows, 1, device="cuda") / 127
        result = layer(x, input_scale=scale)
        torch.testing.assert_close(result.float(), (x.float() * scale) @ reference.T, atol=.08, rtol=.012)
    assert layer.weight.data_ptr() == weight_ptr


@pytest.mark.parametrize(
    "checkpoint,lower,n", [("compressed-tensors", -8, 96), ("compressed-tensors", -7, 128), ("gptq", -8, 96)]
)
def test_hcu_checkpoint_to_ragged_grouped_moe(checkpoint, lower, n):
    from humming.layer import HummingMethod
    from humming.schema.compressed_tensors import CompressedTensorsWeightSchema
    from humming.schema.gptq import GPTQWeightSchema
    from humming.schema.humming import HummingInputSchema

    torch.manual_seed(472)
    experts, capacity, k = 3, 79, 192
    signed = torch.randint(lower, 8, (experts, n, k), dtype=torch.int32)
    shifts = torch.arange(8, dtype=torch.int32) * 4
    packed = ((signed + 8).view(experts, n, -1, 8) << shifts).sum(-1).int().cuda()
    if checkpoint == "compressed-tensors":
        schema = CompressedTensorsWeightSchema(format="pack-quantized", type="int", num_bits=4, strategy="channel")
        scales = torch.rand(experts, n, 1) * .01
        group_k = k
        weights = {"weight_packed": packed, "weight_scale": scales.cuda()}
    else:
        group_k = 48
        schema = GPTQWeightSchema(bits=4, group_size=group_k)
        scales = torch.randn(experts, n, k // group_k).bfloat16()
        weights = {"qweight": packed.transpose(1, 2), "scales": scales.cuda().transpose(1, 2)}

    canonical, tensors = schema.convert_humming(
        weights, [n // 2, n // 2], [k], torch.bfloat16, num_experts=experts,
        device=packed.device,
    )
    if checkpoint == "compressed-tensors":
        assert canonical.bs_dtype == dtypes.float32
        assert canonical.b_dtype == (dtypes.float4e0m3 if lower == -7 else dtypes.uint4)
    torch.testing.assert_close(tensors["weight_scale"].cpu(), scales, rtol=0, atol=0)
    layer = torch.nn.Module()
    for key, tensor in tensors.items():
        HummingMethod.may_set_param(layer, "w13_" + key, tensor)
    input_schema = HummingInputSchema(a_dtype="int8", input_scale_dtype="float32", input_quant_mode="dynamic_token")
    HummingMethod.prepare_layer_meta(
        layer, n, k, canonical, input_schema, num_experts=experts, torch_dtype=torch.bfloat16, sublayer_name="w13",
    )
    HummingMethod.transform_humming_layer(layer, sublayer_name="w13")
    weight_ptr = layer.w13_weight.data_ptr()
    x = torch.randint(-127, 128, (experts, capacity, k), dtype=torch.int8)
    token_scales = torch.rand(experts, capacity, 1)
    dequant = signed * scales.float().repeat_interleave(group_k, -1)
    reference = ((x.float() @ dequant.transpose(1, 2)) * token_scales).bfloat16()
    for live in ([0, 1, 13], [77, 0, 48]):
        counts = torch.tensor(live, device=packed.device, dtype=torch.int64)
        outputs = torch.full((experts, capacity, n), -777, dtype=torch.bfloat16, device=packed.device)
        HummingMethod.forward_layer(
            layer, inputs=x.cuda().flatten(0, 1), input_scale=token_scales.cuda().flatten(0, 1),
            outputs=outputs.flatten(0, 1), expert_layout=counts, valid_shape_m=sum(live),
            compute_config={"gemm_type": "grouped_masked"}, sublayer_name="w13",
        )
        for expert, rows in enumerate(live):
            torch.testing.assert_close(outputs[expert, :rows].cpu(), reference[expert, :rows], rtol=.012, atol=.08)
            assert (outputs[expert, rows:] == -777).all()
    assert layer.w13_weight.data_ptr() == weight_ptr


@pytest.mark.parametrize("weight_dtype", ["float8e4m3", "uint4", "float4e2m1"])
@pytest.mark.parametrize("experts", [0, 3])
def test_fp8_panel_weight_layout(weight_dtype, experts):
    from humming.config import LayerConfig
    from humming.ops.hip_gemm import prepare_weights

    bits = dtypes.DataType.from_str(weight_dtype).num_bits
    is_mx = weight_dtype == "float4e2m1"
    n, k = 48, 192
    config = LayerConfig(
        hip_arch="gfx938", sm_version=90, num_experts=experts, shape_n=n, shape_k=k,
        a_dtype="float8e4m3", b_dtype=weight_dtype, c_dtype="bfloat16",
        bs_dtype="float8e8m0" if is_mx else "float32", weight_scale_group_size=32,
    )
    prefix = (experts,) if experts else ()
    source = torch.arange((experts or 1) * n * k * bits // 32, dtype=torch.int32).view(*prefix, n, -1)
    scales = torch.arange((experts or 1) * n * (k // 32)).view(*prefix, n, -1)
    scales = scales.to(torch.uint8).view(torch.float8_e8m0fnu) if is_mx else scales.float()
    result = prepare_weights(config, {"weight": source, "weight_scale": scales})
    words_per_lane = bits // 4
    assert result["weight"].shape == (*prefix, n // 16, k // 32, 4, 16, words_per_lane)
    words = result["weight"].reshape(experts or 1, n // 16, k // 32, 64, words_per_lane)
    rows = source.view(experts or 1, n, -1)
    # For each wave lane, verify the checkpoint word that hardware operand B should receive.
    for lane in range(64):
        src = rows[:, lane % 16::16].reshape(experts or 1, n // 16, k // 32, 4, words_per_lane)
        torch.testing.assert_close(words[:, :, :, lane], src[:, :, :, lane // 16])
    if is_mx:
        assert not config.use_fused_e8m0_scale
        assert "weight_scale_2" not in result
        assert torch.equal(result["weight_scale"], scales.view(torch.uint8))


@pytest.mark.parametrize("group_size,n", [(48, 64), (32, 65)])
def test_fp8_panel_canonical_tail(group_size, n):
    from humming.config import LayerConfig
    from humming.ops.hip_gemm import prepare_weights

    c = LayerConfig(
        hip_arch="gfx938", sm_version=90, shape_n=n, shape_k=192, a_dtype="float8e4m3",
        b_dtype="uint4", c_dtype="bfloat16", weight_scale_group_size=group_size,
    )
    words = torch.arange(n * 24, dtype=torch.int32).view(n, 24)
    assert prepare_weights(c, {"weight": words})["weight"].data_ptr() == words.data_ptr()


def test_mxfp4_preserves_distant_group_exponents():
    from humming.jit.hip import device_arch

    if device_arch(torch.device("cuda", 0)) != "gfx938":
        pytest.skip("requires native gfx938 FP8")
    n, k = 32, 64
    layer = HummingLayer(
        n, k, {"dtype": "float4e2m1", "scale_dtype": "float8e8m0", "group_size": 32},
        {"dtype": "float8e4m3"}, torch_dtype=torch.bfloat16,
    ).cuda()
    layer.weight.data.fill_(0x22222222)  # E2M1 code 2 denotes 1.
    scale_codes = torch.tensor([107, 127], dtype=torch.uint8, device="cuda")
    layer.weight_scale.data.view(torch.uint8).view(n, 2).copy_(scale_codes)
    layer.transform()
    x = torch.eye(2, device="cuda").repeat_interleave(32, dim=1).to(torch.float8_e4m3fn)
    y = layer(x, input_scale=torch.ones(2, 1, device="cuda"))
    expected = torch.tensor([32 * 2.0**-20, 32.0]).view(2, 1).expand(2, n)
    torch.testing.assert_close(y.float().cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["dynamic_token", "dynamic_group"])
def test_masked_swiglu_fp8(mode):
    from humming.jit.hip import device_arch
    from humming.testing.process_input import assert_process_input_close, process_input_ref

    if device_arch(torch.device("cuda", 0)) != "gfx938":
        pytest.skip("requires native gfx938 FP8")
    torch.manual_seed(37)
    x = torch.randn(6, 4096, dtype=torch.bfloat16, device="cuda")
    counts = torch.tensor([2, 0, 1], dtype=torch.int32, device="cuda")
    options = dict(quant_mode=mode, quant_dtype="float8e4m3", quant_group_size=128,
                   group_scale_dtype="float32", layout="grouped_mask", expert_tokens=counts)
    actual = ops.process_input(x, activation_type="binary_split", activation_impl="(a / (1.0f + expf(-a))) * b", **options)
    gate, up = x.float().chunk(2, dim=1)
    expected = process_input_ref(torch.nn.functional.silu(gate) * up, **options)
    valid = torch.tensor([0, 1, 4], device="cuda")
    assert_process_input_close(actual, expected, quant_mode=mode, quant_dtype="float8e4m3",
                               quant_group_size=128, valid_rows=valid)
