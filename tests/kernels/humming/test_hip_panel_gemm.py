import pytest
import torch

from humming import ops
from humming.kernel.humming import HummingKernel
from humming.layer import HummingLayer
from humming.ops.hip_gemm import prepare_weights

pytestmark = pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available()
    or torch.cuda.get_device_properties(0).gcnArchName.partition(":")[0] not in ("gfx936", "gfx938"),
    reason="requires HCU gfx936 or gfx938",
)


@pytest.mark.parametrize(
    "bits,dtype,group,half_accum,compact",
    [(8, dtype, 0, False, False) for dtype in (torch.bfloat16, torch.float16)]
    + [
        (4, dtype, group, half_accum, compact)
        for dtype, group, half_accum in [
            (torch.bfloat16, 32, False), (torch.bfloat16, 0, False), (torch.float16, 64, False),
            (torch.float16, 128, True), (torch.bfloat16, 96, False), (torch.float16, 32, True),
        ]
        for compact in (False, True)
    ],
)
@pytest.mark.parametrize("route", ["dense", "grouped_contiguous", "grouped_masked", "indexed"])
def test_panel_weight_routes(bits, dtype, group, half_accum, compact, route):
    torch.manual_seed(139)
    n, k = (128 if route == "grouped_masked" else 80), (384 if group == 96 else 256)
    e, capacity = 3, 21
    grouped = route != "dense"
    prefix = (e,) if grouped else ()
    rows = capacity * e if grouped else capacity
    layer = HummingLayer(
        n, k, {"dtype": f"uint{bits}", "scale_dtype": str(dtype).split(".")[-1] if compact else "float32", **({"group_size": group} if group else {})},
        {"dtype": "int8"} if bits == 8 else {}, num_experts=e if grouped else 0, torch_dtype=dtype,
    ).cuda()
    for param in layer.parameters():
        param.zero_()
    layer.transform()
    config = layer.humming_config
    raw = torch.randint(-(2**31), 2**31 - 1, (*prefix, n, k * bits // 32), device="cuda", dtype=torch.int32)
    scale = torch.rand((*prefix, n, k // (group or k)), device="cuda") * .1
    if compact:
        scale = scale.to(dtype)
    canonical = {"weight": raw, "weight_scale": scale.float()}
    packed = prepare_weights(config, {"weight": raw, "weight_scale": scale})
    assert packed["weight_scale"].dtype == scale.dtype
    assert packed["weight"].shape != raw.shape
    assert packed["weight"].nbytes == raw.nbytes
    x = (torch.randint(-128, 128, (rows, k), device="cuda", dtype=torch.int8) if bits == 8
         else torch.randn(rows, k, device="cuda", dtype=dtype))
    sx = torch.rand(rows, 1, device="cuda") * .02 if bits == 8 else None
    args = {}
    if route == "grouped_masked":
        args["expert_layout"] = torch.tensor([0, 3, 21], device="cuda", dtype=torch.int64)
    elif route == "grouped_contiguous":
        args["expert_layout"] = torch.tensor([0, 0, 17, rows], device="cuda", dtype=torch.int32)
    elif route == "indexed":
        from humming.testing.data import generate_moe_tensors

        ids = torch.rand(rows, e, device="cuda").topk(2, dim=1).indices
        _, _, sorted_ids, expert_ids, padded = generate_moe_tensors(ids, e, route, 16)
        args.update(top_k=2, sorted_ids=sorted_ids, expert_ids=expert_ids, num_tokens_padded=padded)
    configs = HummingKernel.prepare_kernels(
        config.to_str(), {"gemm_type": route, "use_f16_accum": half_accum},
        {"block_shape": (16, 64, 32 if bits == 8 else 16), "warp_shape": (16, 16, 32 if bits == 8 else 16)},
        0,
    )
    output_rows = rows * args.get("top_k", 1)
    observed = torch.full((output_rows, n), -777, device="cuda", dtype=dtype)
    expected = observed.clone()

    def call(weights, out):
        ops.launch_kernel(configs=configs, inputs=x, outputs=out, input_scale=sx, **weights, **args)

    call(canonical, expected)
    call(packed, observed)
    torch.testing.assert_close(observed, expected, rtol=.001, atol=.001)
    if route == "grouped_masked":
        if not half_accum:
            # Compare every column against decoded checkpoint values on the CPU.
            shifts = torch.arange(32 // bits, dtype=torch.int32) * bits
            values = ((raw.cpu().unsqueeze(-1) >> shifts) & ((1 << bits) - 1)) - (1 << (bits - 1))
            decoded = values.reshape(e, n, k)
            if bits == 8:
                acc = torch.bmm(x.cpu().view(e, capacity, k).int(), decoded.transpose(1, 2))
                reference = acc.float() * sx.cpu().view(e, capacity, 1) * scale.cpu().transpose(1, 2)
            else:
                weights = decoded.float() * scale.cpu().repeat_interleave(group or k, dim=-1)
                reference = torch.bmm(x.cpu().view(e, capacity, k).float(), weights.transpose(1, 2))
            for expert, live in enumerate([0, 3, 21]):
                torch.testing.assert_close(observed.view(e, capacity, n)[expert, :live].cpu().float(),
                                           reference[expert, :live].to(dtype).float(), rtol=.009, atol=.012)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call(packed, observed)
        for counts in ([0, 0, 0], [21, 1, 0]):
            args["expert_layout"].copy_(torch.tensor(counts))
            expected.fill_(-777)
            observed.fill_(-777)
            call(canonical, expected)
            graph.replay()
            torch.testing.assert_close(observed, expected, rtol=.001, atol=.001)
            for expert, live in enumerate(counts):
                assert torch.all(observed.view(e, capacity, n)[expert, live:] == -777)


@pytest.mark.parametrize("bits,dtype", [(8, torch.bfloat16), (4, torch.bfloat16), (4, torch.float16)])
def test_public_integer_layer(bits, dtype):
    from humming.testing.process_input import decode_quantized

    torch.manual_seed(857)
    n, k = 128, 256
    weight_schema = {"dtype": f"uint{bits}", "scale_dtype": "float32" if bits == 8 else str(dtype).split(".")[-1]}
    if bits == 4:
        weight_schema["group_size"] = 32
    layer = HummingLayer(n, k, weight_schema, {"dtype": "int8"} if bits == 8 else {}, torch_dtype=dtype).cuda()
    layer.load_from_unquantized(torch.randn(n, k, device="cuda", dtype=dtype))
    weight = layer.weight_schema.dequant_tensors(layer.state_dict()).float().cpu()
    x = torch.randn(7, k, dtype=dtype, device="cuda")
    if bits == 8:
        q, _, sx = ops.process_input(x, quant_mode="dynamic_token", quant_dtype="int8")
        activations = decode_quantized(q, "int8").float().cpu() * sx.cpu()
    else:
        activations = x.float().cpu()
    expected = activations @ weight.T
    layer.transform()
    assert layer.weight.shape == (k // (64 if bits == 8 else 128), n // 16, 4, 16, 4)
    torch.testing.assert_close(layer(x).float().cpu(), expected, rtol=.012, atol=.12)
