import pytest
import torch

from humming import ops
from humming.kernel.humming import HummingKernel
from humming.layer import HummingLayer
from humming.ops.hip_gemm import prepare_weights
from humming.testing.data import generate_moe_tensors

pytestmark = pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available()
    or torch.cuda.get_device_properties(0).gcnArchName.partition(":")[0] != "gfx936",
    reason="requires gfx936 integer MMAC",
)


@pytest.mark.parametrize("route", ["dense", "grouped_masked", "grouped_contiguous", "indexed"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("n,k", [(112, 384), (512, 1024)])
def test_w4a4_routes(route, dtype, n, k):
    torch.manual_seed(824)
    experts, capacity = 3, 23
    grouped = route != "dense"
    rows = experts * capacity if grouped else capacity
    prefix = (experts,) if grouped else ()
    layer = HummingLayer(
        n, k, {"dtype": "uint4", "scale_dtype": "float32"}, {"dtype": "int4"},
        num_experts=experts if grouped else 0, torch_dtype=dtype,
    ).cuda()
    for p in layer.parameters():
        p.zero_()
    layer.transform()
    c = layer.humming_config
    codes = torch.randint(0, 16, (*prefix, n, k), dtype=torch.int32)
    raw = ((codes.view(*prefix, n, k // 8, 8) << (4 * torch.arange(8))).sum(-1)).int().cuda()
    sw = torch.rand(*prefix, n, 1, device="cuda") * .03
    packed = prepare_weights(c, {"weight": raw, "weight_scale": sw})
    expected_shape = ((experts, k // 256, n // 512, 4, 16, 64, 4) if grouped and n == 512
                      else (*prefix, k // 128, n // 16, 4, 16, 4))
    assert packed["weight"].shape == expected_shape
    assert packed["weight"].nbytes == raw.nbytes
    a = torch.randint(-8, 8, (rows, k), dtype=torch.int32)
    a[0].fill_(-8)
    x = ((a[:, ::2] & 15) | ((a[:, 1::2] & 15) << 4)).byte().cuda()
    sx = torch.rand(rows, 1, device="cuda") * .1
    args = {}
    if route == "indexed":
        ids = torch.rand(rows, experts, device="cuda").topk(2, dim=1).indices
        _, _, sorted_ids, expert_ids, padded = generate_moe_tensors(ids, experts, route, 16)
        args.update(top_k=2, sorted_ids=sorted_ids, expert_ids=expert_ids, num_tokens_padded=padded)
        owner = ids.cpu().flatten().tolist()
    elif route == "grouped_contiguous":
        args["expert_layout"] = torch.tensor([0, 0, 17, rows], device="cuda", dtype=torch.int64)
        owner = [1] * 17 + [2] * (rows - 17)
    elif route == "grouped_masked":
        args["expert_layout"] = torch.tensor([0, 5, capacity], device="cuda", dtype=torch.int32)
        owner = [-1]*capacity + [1]*5 + [-1]*(capacity-5) + [2]*capacity
    else:
        owner = [0]*rows
    configs = HummingKernel.prepare_kernels(c.to_str(), {"gemm_type": route},
        {"block_shape": (16, 64, 32), "warp_shape": (16, 16, 32)}, 0)
    out = torch.full((len(owner), n), -777, device="cuda", dtype=dtype)
    weights = (codes - 8).reshape(-1, n, k)
    scales = sw.cpu().reshape(-1, n)
    token_scales = sx.cpu()

    def check(owners):
        expected = torch.full(out.shape, -777, dtype=dtype)
        for d, e in enumerate(owners):
            if e >= 0:
                row = d // args.get("top_k", 1)
                expected[d] = ((weights[e] @ a[row]).float() * token_scales[row] * scales[e]).to(dtype)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)

    def run():
        ops.launch_kernel(configs=configs, inputs=x, outputs=out, input_scale=sx, **packed, **args)

    run()
    check(owner)
    if route == "grouped_masked":
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run()
        for counts in ([0, 0, 0], [1, 0, 3], [23, 0, 1]):
            args["expert_layout"].copy_(torch.tensor(counts))
            out.fill_(-777)
            g.replay()
            check([e if r < counts[e] else -1 for e in range(experts) for r in range(capacity)])


@pytest.mark.parametrize("k,fast", [(192, False), (256, True)])
def test_w4a4_public_layer(k, fast):
    torch.manual_seed(651)
    layer = HummingLayer(128, k, {"dtype": "uint4", "scale_dtype": "float32"},
                         {"dtype": "int4"}, torch_dtype=torch.bfloat16).cuda()
    layer.load_from_unquantized(torch.randn(128, k, dtype=torch.bfloat16, device="cuda"))
    w = layer.weight_schema.dequant_tensors(layer.state_dict()).float().cpu()
    x = torch.randn(19, k, dtype=torch.bfloat16, device="cuda")
    x[0].zero_()
    x_cpu = x.cpu().float()
    sx = x_cpu.abs().amax(-1, keepdim=True) / 7
    qx = torch.round(x_cpu * sx.clamp_min(1e-30).reciprocal()).clamp(-7, 7)
    expected = (qx * sx) @ w.T
    layer.transform()
    assert (layer.weight.ndim == 5) == fast
    torch.testing.assert_close(layer(x).cpu().float(), expected, rtol=.011, atol=.08)


@pytest.mark.parametrize("k,dtype", [(2048, torch.float16), (4096, torch.bfloat16)])
@pytest.mark.parametrize("wide", [True, False])
def test_w4a4_masked_quantization(k, dtype, wide):
    torch.manual_seed(718)
    e, cap = 4, 17
    x = torch.randn(e * cap, k, device="cuda", dtype=dtype)
    x[0].zero_()
    x[1, :8] = torch.tensor([-7, -3.5, -2.5, -.5, .5, 2.5, 3.5, 7], dtype=dtype)
    expected, _, scales = ops.process_input(x, quant_mode="dynamic_token", quant_dtype="int4")
    out = torch.empty_like(expected)
    sx = torch.empty_like(scales)
    counts = torch.zeros(e, device="cuda", dtype=torch.int64 if wide else torch.int32)

    def run():
        ops.process_input(x, outputs=out, token_scales=sx, quant_mode="dynamic_token", quant_dtype="int4",
                          layout="grouped_mask", expert_tokens=counts)
    run()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run()
    for live in ([0, 0, 0, 0], [17, 1, 0, 5], [2, 0, 9, 1]):
        mask = (torch.arange(cap).unsqueeze(0) < torch.tensor(live)[:, None]).flatten().cuda()
        counts.copy_(torch.tensor(live))
        out.fill_(0xab)
        sx.fill_(-777)
        g.replay()
        assert torch.equal(out[mask], expected[mask])
        assert torch.equal(sx[mask], scales[mask])
        assert (out[~mask] == 0xab).all() and (sx[~mask] == -777).all()


def test_w4a4_public_masked_layer():
    torch.manual_seed(382)
    e, cap, n, k = 3, 17, 512, 2048
    layer = HummingLayer(n, k, {"dtype": "uint4", "scale_dtype": "float32"}, {"dtype": "int4"},
                         num_experts=e, torch_dtype=torch.bfloat16).cuda()
    layer.load_from_unquantized(torch.randn(e, n, k, dtype=torch.bfloat16, device="cuda"))
    layer.transform()
    x = torch.randn(e * cap, k, dtype=torch.bfloat16, device="cuda")
    counts = torch.tensor([0, cap, 2], dtype=torch.int32, device="cuda")
    q, _, sx = ops.process_input(x, quant_mode="dynamic_token", quant_dtype="int4")
    expected = torch.full((e*cap, n), -777, dtype=torch.bfloat16, device="cuda")
    actual = expected.clone()
    args = dict(expert_layout=counts, compute_config={"gemm_type": "grouped_masked"})
    layer(q, input_scale=sx, outputs=expected, **args)
    layer(x, outputs=actual, **args)
    assert torch.equal(actual, expected)
    assert (actual[:cap] == -777).all()
