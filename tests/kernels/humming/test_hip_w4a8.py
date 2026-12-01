import pytest
import torch

from humming.layer import HummingLayer

pytestmark = pytest.mark.skipif(
    not torch.version.hip
    or not torch.cuda.is_available()
    or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx936",
    reason="requires gfx936 HIP",
)


def pack_weight(signed_weight, fmt):
    weights = signed_weight.to(torch.int32)
    if fmt == "spark":
        pairs = (weights & 15).unflatten(-1, (-1, 2))
        return ((pairs[..., 0] << 4) | pairs[..., 1]).to(torch.uint8)
    digits = (weights + 8).unflatten(-1, (-1, 8))
    return (digits << (torch.arange(8) * 4)).sum(-1).to(torch.int32)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rows", [0, 1, 19])
def test_hip_dense_layer(rows, dtype):
    generator = torch.Generator().manual_seed(317)
    n, k = 69, 136
    weights = torch.randint(-8, 8, (n, k), dtype=torch.int8, generator=generator)
    inputs = torch.randint(-128, 128, (rows, k), dtype=torch.int8, generator=generator)
    channel = torch.rand(n, 1, generator=generator) * 0.1
    tokens = torch.rand(rows, 1, generator=generator) * 0.1
    layer = HummingLayer(
        n, k, {"dtype": "int4", "scale_dtype": "float32"}, {"dtype": "int8"}, torch_dtype=dtype
    ).cuda()
    layer.load_from_tensors({"weight": pack_weight(weights, "humming"), "weight_scale": channel})
    layer.transform()
    assert layer.weight_scale.dtype == torch.float32
    expected = ((inputs.int() @ weights.int().T).float() * tokens * channel.T).to(dtype)
    result = layer(inputs.cuda(), input_scale=tokens.cuda())
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("fmt", ["spark", "humming"])
@pytest.mark.parametrize("flatten", [False, True])
def test_hip_grouped_graph(fmt, flatten):
    from humming.ops import hip_w4a8_gemm

    generator = torch.Generator().manual_seed(251)
    experts, capacity, n = 4, 149, 35
    k = 130 if fmt == "spark" else 136
    weights = torch.randint(-8, 8, (experts, n, k), dtype=torch.int8, generator=generator)
    activation = torch.randint(-128, 128, (experts, capacity, k), dtype=torch.int8, generator=generator)
    tokens = torch.rand(experts, capacity, 1, generator=generator)
    channel = torch.rand(experts, n, 1, generator=generator)
    expected = (
        torch.bmm(activation.int(), weights.int().transpose(1, 2)).float() * tokens * channel.transpose(1, 2)
    ).bfloat16()
    weight = pack_weight(weights, fmt).cuda()
    x = activation.cuda()
    s = tokens.cuda()
    w_scale = channel.cuda()
    counts = torch.zeros(experts, device="cuda", dtype=torch.int64 if flatten else torch.int32)
    output = torch.empty(experts, capacity, n, device="cuda", dtype=torch.bfloat16)
    if flatten:
        x, s, output = (tensor.flatten(0, 1) for tensor in (x, s, output))

    def launch():
        return hip_w4a8_gemm(x, weight, s, w_scale, outputs=output, expert_layout=counts, weight_format=fmt)

    assert launch() is output
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    for live in ([0, 0, 0, 0], [0, 3, 149, 1], [19, 0, 2, 33]):
        counts.copy_(torch.tensor(live))
        output.fill_(-1234)
        graph.replay()
        actual = output.reshape(experts, capacity, n).cpu()
        for expert, count in enumerate(live):
            torch.testing.assert_close(actual[expert, :count], expected[expert, :count], rtol=0, atol=0)
            assert (actual[expert, count:] == -1234).all()


def test_hip_rejects_wrong_scale_layout():
    from humming.ops import hip_w4a8_gemm

    x = torch.zeros(2, 3, 16, dtype=torch.int8, device="cuda")
    w = torch.zeros(2, 3, 2, dtype=torch.int32, device="cuda")
    counts = torch.tensor([3, 1], device="cuda")
    with pytest.raises(ValueError, match="one scale per"):
        hip_w4a8_gemm(
            x, w, torch.ones(3, 2, device="cuda"), torch.ones(2, 3, device="cuda"), expert_layout=counts
        )


def test_hip_mixed_checkpoint(tmp_path):
    import json

    from safetensors.torch import save_file

    prefix = "layers.1.ffn.experts.0.w2"
    weights = torch.arange(-8, 8, dtype=torch.int8).repeat(3, 1)
    scales = torch.tensor([[0.1313], [0.0712], [0.0023]])
    save_file(
        {
            f"{prefix}.weight_packed": pack_weight(weights, "humming"),
            f"{prefix}.weight_scale": scales,
            f"{prefix}.weight_shape": torch.tensor(weights.shape),
        },
        tmp_path / "model.safetensors",
    )
    other = {"format": "int-quantized", "targets": ["Linear"], "weights": {"num_bits": 8}}
    expert = {
        "format": "pack-quantized",
        "targets": [r"re:layers\.1\.ffn\.experts\.\d+\.w2$"],
        "weights": {"type": "int", "num_bits": 4, "strategy": "channel"},
        "input_activations": {"type": "int", "num_bits": 8, "group_size": None, "dynamic": True},
    }
    quant = {"quant_method": "compressed-tensors", "config_groups": {"other": other, "expert": expert}}
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": quant}))
    layer = HummingLayer.from_safetensors(str(tmp_path), prefix).cuda()
    layer.transform()
    torch.testing.assert_close(layer.weight_scale.cpu(), scales, atol=0, rtol=0)
    x = torch.arange(16, dtype=torch.int8)[None, :]
    result = layer(x.cuda(), input_scale=torch.ones(1, device="cuda"))
    expected = ((x.int() @ weights.int().T) * scales.T).bfloat16()
    torch.testing.assert_close(result.cpu(), expected, atol=0, rtol=0)


def test_hip_masked_layer():
    weights = torch.tensor([-8, 7, -2, 5, -4, 3, -6, 1], dtype=torch.int8)
    weights = torch.stack([weights, weights.flip(-1)]).view(2, 1, 8)
    layer = HummingLayer(1, 8, {"dtype": "int4"}, {"dtype": "int8"}, num_experts=2).cuda()
    layer.load_from_tensors({"weight": pack_weight(weights, "humming"), "weight_scale": torch.ones(2, 1, 1)})
    layer.transform()
    x = torch.arange(32, dtype=torch.int8).reshape(4, 8)
    out = torch.full((4, 1), -123, device="cuda", dtype=torch.bfloat16)
    counts = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    actual = layer(
        x.cuda(),
        outputs=out,
        expert_layout=counts,
        input_scale=torch.ones(4, device="cuda"),
        compute_config={"gemm_type": "grouped_masked"},
        valid_shape_m=1,
    )
    expected = torch.full((4, 1), -123, dtype=torch.bfloat16)
    expected[2] = (x[2].int() @ weights[1].int().T).bfloat16()
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
