import pytest
import torch

from humming.layer import HummingLayer

pytestmark = pytest.mark.skipif(
    not torch.version.hip
    or not torch.cuda.is_available()
    or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] not in ("gfx936", "gfx938"),
    reason="requires HCU gfx936 or gfx938",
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
@pytest.mark.parametrize("n,k", [(69, 136), (128, 96)])
def test_hip_dense_layer(rows, dtype, n, k):
    generator = torch.Generator().manual_seed(317)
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


@pytest.mark.parametrize("fmt", ["spark", "humming", "mmac"])
@pytest.mark.parametrize("flatten", [False, True])
def test_hip_grouped_graph(fmt, flatten):
    from humming.ops import hip_w4a8_gemm

    generator = torch.Generator().manual_seed(251)
    experts, capacity, n = 4, 149, 35
    k = 130 if fmt == "spark" else 136
    if fmt == "mmac":
        n, k = 128, 96
    weights = torch.randint(-8, 8, (experts, n, k), dtype=torch.int8, generator=generator)
    activation = torch.randint(-128, 128, (experts, capacity, k), dtype=torch.int8, generator=generator)
    tokens = torch.rand(experts, capacity, 1, generator=generator)
    channel = torch.rand(experts, n, 1, generator=generator)
    expected = (
        torch.bmm(activation.int(), weights.int().transpose(1, 2)).float() * tokens * channel.transpose(1, 2)
    ).bfloat16()
    weight = pack_weight(weights, fmt).cuda()
    if fmt == "mmac":
        from humming.ops.hip_w4a8 import pack_mmac_w4a8

        weight = pack_mmac_w4a8(weight)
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


@pytest.mark.parametrize("mode", ["grouped_contiguous", "indexed"])
@pytest.mark.parametrize("n,k", [(128, 64), (73, 24)])
def test_native_routing(mode, n, k):
    from humming.testing.data import generate_moe_tensors

    rng = torch.Generator().manual_seed(2048)
    experts, rows, top_k, block = 4, 21, 2, 16
    w = torch.randint(-8, 8, (experts, n, k), dtype=torch.int8, generator=rng)
    x = torch.randint(-128, 128, (rows, k), dtype=torch.int8, generator=rng)
    layer = HummingLayer(n, k, {"dtype": "int4"}, {"dtype": "int8"}, num_experts=experts).cuda()
    layer.load_from_tensors({"weight": pack_weight(w, "humming"), "weight_scale": torch.ones(experts, n, 1)})
    layer.transform()
    scale = torch.ones(rows, device="cuda")

    if mode == "grouped_contiguous":
        offsets = [0, 0, 3, 21, 21]
        args = {"expert_layout": torch.tensor(offsets, device="cuda")}
        expected = torch.cat(
            [
                x[a:b].int() @ w[e].int().T
                for e, (a, b) in enumerate(zip(offsets[:-1], offsets[1:], strict=True))
            ]
        )
    else:
        assignments = torch.rand(rows, experts, generator=rng).topk(top_k, dim=1).indices
        _, _, sorted_ids, expert_ids, padded = generate_moe_tensors(assignments.cuda(), experts, mode, block)
        args = {
            "sorted_ids": sorted_ids,
            "expert_ids": expert_ids,
            "num_tokens_padded": padded,
            "top_k": top_k,
            "tuning_config": {"block_shape": [block, 64, 32]},
        }
        expected = torch.stack(
            [x[i // top_k].int() @ w[e].int().T for i, e in enumerate(assignments.flatten())]
        )

    result = layer(x.cuda(), input_scale=scale, compute_config={"gemm_type": mode}, **args)
    torch.testing.assert_close(result.cpu(), expected.bfloat16(), atol=0, rtol=0)


def test_mmac_refresh_after_state_and_dtype_changes():
    rng = torch.Generator().manual_seed(431)
    n, k = 64, 32
    layer = HummingLayer(n, k, {"dtype": "int4", "scale_dtype": "float32"}, {"dtype": "int8"})
    w = torch.randint(-8, 8, (n, k), dtype=torch.int8, generator=rng)
    scales = torch.rand(n, 1, generator=rng)
    layer.load_from_tensors({"weight": pack_weight(w, "humming"), "weight_scale": scales})
    layer.transform()
    layer.cuda().bfloat16()
    assert layer._hip_mmac_scale.dtype == torch.float32
    assert set(layer.state_dict()) == {"weight", "weight_scale"}
    w = -w.clamp_min(-7)
    layer.load_state_dict({"weight": pack_weight(w, "humming"), "weight_scale": scales})
    x = torch.randint(-100, 100, (3, k), dtype=torch.int8, generator=rng)
    y = layer(x.cuda(), input_scale=torch.ones(3, device="cuda"))
    expected = ((x.int() @ w.int().T).float() * scales.bfloat16().float().T).bfloat16()
    torch.testing.assert_close(y.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("k,use_gate_lds", [(2048, False), (4096, False), (4096, True)])
@pytest.mark.parametrize(
    "count_dtype, out_dtype", [(torch.int32, torch.bfloat16), (torch.int64, torch.float16)]
)
def test_x3_masked_k_partition(k, use_gate_lds, count_dtype, out_dtype):
    from humming.ops import hip_w4a8_gemm
    from humming.ops.hip_w4a8 import pack_mmac_w4a8

    # Cover empty experts, a partial tile, and shared-memory reuse across three tiles.
    torch.manual_seed(2027)
    capacity, n = 34, 4096
    counts = [0, 1, 16, 17, 33] * 3 + [2, 32]
    if use_gate_lds:
        counts = [1, 7, 8, 9, 16, 17, 33, 0] * 5
    e = len(counts)
    raw = torch.randint(-(2**31), 2**31 - 1, (e, n, k // 8), dtype=torch.int32, device="cuda")
    w = pack_mmac_w4a8(raw)
    x = torch.randint(-128, 128, (e, capacity, k), device="cuda", dtype=torch.int8)
    token = torch.rand(e, capacity, device="cuda") * 0.01
    channel = torch.rand(e, n, device="cuda") * 0.03
    live = torch.tensor(counts, device="cuda", dtype=count_dtype)
    output = torch.full((e, capacity, n), -777, device="cuda", dtype=out_dtype)
    cols = [0, 1, 15, 16, 63, 64, 255, 256, 2047, 4095]
    words = raw[:, cols, :].cpu().unsqueeze(-1)
    shifts = torch.arange(8, dtype=torch.int32) * 4
    unpacked = (((words >> shifts) & 15) - 8).reshape(e, len(cols), k)

    def launch():
        hip_w4a8_gemm(
            x,
            w,
            token,
            channel,
            expert_layout=live,
            outputs=output,
            output_dtype=out_dtype,
            weight_format="mmac",
            use_gate_lds=use_gate_lds,
        )

    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    layouts = [counts, [0] * e, list(reversed(counts))]
    if use_gate_lds:
        layouts.extend([[1] + [0] * (e - 1), [1] * 8 + [0] * (e - 8), [1] * e])
    for layout in layouts:
        live.copy_(torch.tensor(layout, dtype=count_dtype))
        output.fill_(-777)
        graph.replay()
        for expert, count in enumerate(layout):
            assert (output[expert, count:] == -777).all()
            dots = x[expert, :count].int().cpu() @ unpacked[expert].T
            want = dots.float() * token[expert, :count, None].cpu() * channel[expert, cols].cpu()
            torch.testing.assert_close(output[expert, :count, cols].cpu(), want.to(out_dtype), atol=0, rtol=0)

@pytest.mark.parametrize("k,dtype", [(4096, torch.bfloat16), (2048, torch.float16)])
def test_panel_weight_routes_and_graph(k, dtype):
    from humming.ops.hip_w4a8 import _pack_layer_w4a8, hip_w4a8_gemm

    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx936":
        pytest.skip("gfx936 packed W4A8 path")
    e, n, capacity = 6, 4096, 35
    torch.manual_seed(951)
    raw = torch.randint(-(2**31), 2**31 - 1, (e, n, k // 8), device="cuda", dtype=torch.int32)
    packed = _pack_layer_w4a8(raw)
    assert packed.shape == (e, k // 256, n // 512, 4, 16, 64, 4)
    assert packed.nbytes == raw.nbytes
    # Use valid contiguous views whose first elements are not vector aligned.
    x = torch.randint(-128, 128, (e * capacity * k + 8,), dtype=torch.int8, device="cuda")[8:].view(e, capacity, k)
    sx = torch.rand(e, capacity, device="cuda") * 0.01
    sw = torch.rand(e, n, device="cuda") * 0.01
    out = torch.empty(e * capacity * n + 1, device="cuda", dtype=dtype)[1:].view(e, capacity, n)
    # CPU INT32 and FP32 scaling give an independent round-to-nearest oracle.
    # Include all columns and all routing rows, including FP16 halfway cases.
    reference_rows, reference_indexed = [], []
    shifts = torch.arange(8, dtype=torch.int32) * 4
    cpu_x = x.cpu().int()
    for expert in range(e):
        w = (((raw[expert].cpu().unsqueeze(-1) >> shifts) & 15) - 8).reshape(n, k)
        activation = torch.cat((cpu_x[expert], cpu_x[0, :7]))
        scale = torch.cat((sx[expert].cpu(), sx[0, :7].cpu()))[:, None]
        reference = ((activation @ w.T).float() * scale * sw[expert].cpu()).to(dtype)
        reference_rows.append(reference[:capacity])
        reference_indexed.append(reference[capacity:])
    expected = torch.empty(e, capacity, n, dtype=dtype)
    counts = torch.zeros(e, dtype=torch.int64 if dtype == torch.float16 else torch.int32, device="cuda")

    def gemm(a, w, scales, result, **route):
        return hip_w4a8_gemm(a, w, scales, sw, outputs=result, weight_format="mmac", output_dtype=dtype, **route)

    gemm(x, packed, sx, out, expert_layout=counts)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gemm(x, packed, sx, out, expert_layout=counts)
    for mask in ([0] * e, [1, 0, 2, 0, 4, 1], [0, 7, 0, 4, 1, 0], [1, 17, 0, 5, 35, 4]):
        counts.copy_(torch.tensor(mask))
        expected.fill_(-777)
        out.fill_(-777)
        for expert, count in enumerate(mask):
            expected[expert, :count] = reference_rows[expert][:count]
        graph.replay()
        assert torch.equal(out.cpu(), expected)

    # The same transformed weight must remain usable when the routing mode changes.
    a, scales = x.flatten(0, 1)[:7].contiguous(), sx.flatten()[:7].contiguous()
    offsets = torch.tensor([0, 0, 2, 2, 3, 4, 7], device="cuda", dtype=torch.int64)
    indexed = dict(
        gemm_type="indexed", top_k=2, block_size=4,
        sorted_ids=torch.tensor([7, 3, 0, 9, 11, 15, 13, 14, 4, 1, 12, 2], device="cuda", dtype=torch.int32),
        expert_ids=torch.tensor([2, 0, 5], device="cuda", dtype=torch.int32),
        num_tokens_padded=torch.tensor([11], device="cuda", dtype=torch.int32),
    )
    for num_rows, route in ((7, dict(gemm_type="grouped_contiguous", expert_layout=offsets)), (14, indexed)):
        observed = out.view(-1, n)[:num_rows]
        reference = expected.view(-1, n)[:num_rows]
        reference.fill_(-777)
        observed.fill_(-777)
        if route["gemm_type"] == "grouped_contiguous":
            boundaries = offsets.tolist()
            for expert, (first, last) in enumerate(zip(boundaries, boundaries[1:])):
                reference[first:last] = reference_indexed[expert][first:last]
        else:
            indices = indexed["sorted_ids"].tolist()[:11]
            assignments = indexed["expert_ids"].tolist()
            for position, dest in enumerate(indices):
                if 0 <= dest < num_rows:
                    reference[dest] = reference_indexed[assignments[position // 4]][dest // 2]
        gemm(a, packed, scales, observed, **route)
        assert torch.equal(reference, observed.cpu())


@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_hip_w4a8_general_prefill_n32_and_k32(output_dtype, index_dtype):
    from humming.ops.hip_w4a8 import _pack_layer_w4a8, hip_w4a8_gemm

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(1234)

    def unpack(w):
        shifts = torch.arange(8, device=w.device, dtype=torch.int32) * 4
        return (((w.unsqueeze(-1) >> shifts) & 0xF) - 8).reshape(*w.shape[:-1], -1).float()

    # 1. General N%512==0, K%256==0 (mmac_n32) with E>64, zero-token experts, unaligned M
    for E, N, K in [(8, 512, 256), (96, 512, 256), (4, 1024, 512)]:
        w_raw = torch.randint(-2**31, 2**31 - 1, (E, N, K // 8), device=device, dtype=torch.int32, generator=gen)
        w_pack = _pack_layer_w4a8(w_raw)
        assert w_pack.ndim == 7
        sb = torch.randn((E, N), device=device, dtype=torch.float32, generator=gen) * 0.05
        cnts = [0 if i % 5 == 0 else ((i * 29 + 17) % 193) for i in range(E)]
        offs = torch.tensor([0] + list(torch.cumsum(torch.tensor(cnts), 0).tolist()), device=device, dtype=index_dtype)
        M = int(offs[-1].item())
        a = torch.randint(-127, 128, (M, K), device=device, dtype=torch.int8, generator=gen)
        sa = torch.rand((M,), device=device, dtype=torch.float32, generator=gen) * 0.1 + 0.01
        out = hip_w4a8_gemm(
            a, w_pack, sa, sb, expert_layout=offs, gemm_type="grouped_contiguous",
            output_dtype=output_dtype, weight_format="mmac",
        )
        w_f = unpack(w_raw)
        ref = torch.empty_like(out)
        for e, (s, t) in enumerate(zip(offs[:-1].tolist(), offs[1:].tolist())):
            if t > s:
                ref[s:t] = ((a[s:t].float() @ w_f[e].T) * sa[s:t, None] * sb[e][None, :]).to(output_dtype)
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)

    # 2. General non-512-aligned N%64==0, K%32==0 (w4a8_tiled_k32)
    E, N, K = 6, 192, 96
    w_raw = torch.randint(-2**31, 2**31 - 1, (E, N, K // 8), device=device, dtype=torch.int32, generator=gen)
    w_pack = _pack_layer_w4a8(w_raw)
    assert w_pack.ndim == 3
    sb = torch.randn((E, N), device=device, dtype=torch.float32, generator=gen) * 0.05
    cnts = [0, 17, 65, 131, 3, 160]
    offs = torch.tensor([0] + list(torch.cumsum(torch.tensor(cnts), 0).tolist()), device=device, dtype=index_dtype)
    M = int(offs[-1].item())
    a = torch.randint(-127, 128, (M, K), device=device, dtype=torch.int8, generator=gen)
    sa = torch.rand((M,), device=device, dtype=torch.float32, generator=gen) * 0.1 + 0.01
    out = hip_w4a8_gemm(
        a, w_pack, sa, sb, expert_layout=offs, gemm_type="grouped_contiguous",
        output_dtype=output_dtype, weight_format="mmac",
    )
    w_f = unpack(w_raw)
    ref = torch.empty_like(out)
    for e, (s, t) in enumerate(zip(offs[:-1].tolist(), offs[1:].tolist())):
        if t > s:
            ref[s:t] = ((a[s:t].float() @ w_f[e].T) * sa[s:t, None] * sb[e][None, :]).to(output_dtype)
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_hip_w4a8_general_decode_masked_n32(output_dtype, index_dtype):
    from humming.ops.hip_w4a8 import _pack_layer_w4a8, hip_w4a8_gemm

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(5678)

    def unpack(w):
        shifts = torch.arange(8, device=w.device, dtype=torch.int32) * 4
        return (((w.unsqueeze(-1) >> shifts) & 0xF) - 8).reshape(*w.shape[:-1], -1).float()

    for E, cap, N, K, cnt_pat in [
        (8,  16,  512,  256, [0, 1, 5, 16, 0, 11, 16, 3]),
        (8,  64,  1024, 512, [0, 1, 16, 17, 32, 33, 64, 45]),
        (8,  128, 1024, 256, [0, 1, 17, 32, 33, 64, 96, 128]),
        (96, 64,  512,  256, None),
    ]:
        w_raw = torch.randint(-2**31, 2**31 - 1, (E, N, K // 8), device=device, dtype=torch.int32, generator=gen)
        w_pack = _pack_layer_w4a8(w_raw)
        assert w_pack.ndim == 7
        sb = torch.randn((E, N), device=device, dtype=torch.float32, generator=gen) * 0.05
        a = torch.randint(-127, 128, (E, cap, K), device=device, dtype=torch.int8, generator=gen)
        sa = torch.rand((E, cap), device=device, dtype=torch.float32, generator=gen) * 0.1 + 0.01
        if cnt_pat is None:
            cnts = [0 if i % 4 == 0 else ((i * 19 + 7) % (cap + 1)) for i in range(E)]
        else:
            cnts = cnt_pat
        counts = torch.tensor(cnts, device=device, dtype=index_dtype)
        out = torch.zeros((E, cap, N), device=device, dtype=output_dtype)
        hip_w4a8_gemm(
            a, w_pack, sa, sb, outputs=out, expert_layout=counts, gemm_type="grouped_masked",
            output_dtype=output_dtype, weight_format="mmac",
        )
        w_f = unpack(w_raw)
        ref = torch.zeros_like(out)
        for e, c in enumerate(cnts):
            if c > 0:
                ref[e, :c] = ((a[e, :c].float() @ w_f[e].T) * sa[e, :c, None] * sb[e][None, :]).to(output_dtype)
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
