import pytest
import torch

from humming.ops.hip_w4a8_lut import (
    V2_LUT_TABLES,
    encode_w4a8_lut_v2,
    hip_w4a8_lut_gemm,
    pack_w4a8_lut_n32,
)

pytestmark = pytest.mark.skipif(
    not torch.version.hip
    or not torch.cuda.is_available()
    or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] not in ("gfx936", "gfx938"),
    reason="requires HCU gfx936 or gfx938",
)


def make_lut_valid_weights(shape: tuple[int, ...], seed: int, device: str = "cpu") -> torch.Tensor:
    k = shape[-1]
    assert k % 32 == 0
    gen = torch.Generator(device=device).manual_seed(seed)
    lut_t = torch.tensor(V2_LUT_TABLES, dtype=torch.int8, device=device)
    sel_grp = torch.randint(0, 4, (*shape[:-1], k // 32), dtype=torch.int64, device=device, generator=gen)
    codes = torch.randint(0, 16, (*shape[:-1], k // 32, 32), dtype=torch.int64, device=device, generator=gen)
    return lut_t[sel_grp.unsqueeze(-1), codes].reshape(shape).contiguous()


@pytest.mark.parametrize("shape", [(512, 256), (4, 512, 512), (4, 64, 128), (104, 128)])
def test_encode_and_pack_cpu_gpu_parity(shape):
    w_cpu = make_lut_valid_weights(shape, seed=101, device="cpu")
    q_cpu, sel_cpu = encode_w4a8_lut_v2(w_cpu)
    q_gpu, sel_gpu = encode_w4a8_lut_v2(w_cpu.cuda())
    assert torch.equal(q_cpu, q_gpu.cpu())
    assert torch.equal(sel_cpu, sel_gpu.cpu())

    pw_cpu, ps_cpu = pack_w4a8_lut_n32(q_cpu, sel_cpu)
    pw_gpu, ps_gpu = pack_w4a8_lut_n32(q_gpu, sel_gpu)
    assert pw_cpu.shape == pw_gpu.shape
    assert ps_cpu.shape == ps_gpu.shape
    assert torch.equal(pw_cpu, pw_gpu.cpu())
    assert torch.equal(ps_cpu, ps_gpu.cpu())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rows", [1, 13, 37, 135])
@pytest.mark.parametrize("n,k", [(512, 256), (104, 128)])
def test_hip_lut_dense_bit_exact(rows, dtype, n, k):
    gen = torch.Generator().manual_seed(317)
    w_i8 = make_lut_valid_weights((n, k), seed=318, device="cpu")
    x = torch.randint(-127, 128, (rows, k), dtype=torch.int8, generator=gen)
    channel = (torch.rand(n, 1, generator=gen) * 0.05 + 0.002).contiguous()
    tokens = (torch.rand(rows, 1, generator=gen) * 0.05 + 0.002).contiguous()

    q, sel = encode_w4a8_lut_v2(w_i8.cuda())
    pw, ps = pack_w4a8_lut_n32(q, sel)

    expected = ((x.int() @ w_i8.int().T).float() * tokens * channel.T).to(dtype)
    actual = hip_w4a8_lut_gemm(
        x.cuda(), pw, ps, tokens.cuda(), channel.cuda(), output_dtype=dtype,
    )
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("sched", [0, 1, 2, 3, 7, 8, 10, 13, 15, 16, 17, 20, 22, 23, 60, 61, 62, 63, 64, 65])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_hip_lut_macro_schedules_contiguous(sched, dtype):
    gen = torch.Generator().manual_seed(701)
    experts, n, k = 4, 512, 512
    counts = [0, 19, 135, 263]
    total_m = sum(counts)
    offsets = [0]
    for c in counts:
        offsets.append(offsets[-1] + c)

    w_i8 = make_lut_valid_weights((experts, n, k), seed=702, device="cpu")
    x = torch.randint(-127, 128, (total_m, k), dtype=torch.int8, generator=gen)
    tokens = (torch.rand(total_m, generator=gen) * 0.04 + 0.003).contiguous()
    channel = (torch.rand(experts, n, generator=gen) * 0.02 + 0.001).contiguous()

    q, sel = encode_w4a8_lut_v2(w_i8.cuda())
    pw, ps = pack_w4a8_lut_n32(q, sel)

    expected_parts = []
    for e, (s0, s1) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        if s1 > s0:
            mm = (x[s0:s1].int() @ w_i8[e].int().T).float()
            part = (mm * tokens[s0:s1, None] * channel[e, None, :]).to(dtype)
            expected_parts.append(part)
    expected = torch.cat(expected_parts, dim=0)

    actual = hip_w4a8_lut_gemm(
        x.cuda(),
        pw,
        ps,
        tokens.cuda(),
        channel.cuda(),
        expert_layout=torch.tensor(offsets, dtype=torch.int32, device="cuda"),
        gemm_type="grouped_contiguous",
        output_dtype=dtype,
        valid_shape_m=total_m,
        schedule_id=sched,
    )
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("sched", [0, 1, 2, 3, 5, 7, 10, 15, 16, 20, 60, 61, 62, 63, 64, 65])
@pytest.mark.parametrize("flatten", [False, True])
def test_hip_lut_masked_graph_replay(sched, flatten):
    gen = torch.Generator().manual_seed(251)
    experts, capacity, n, k = 4, 96, 512, 2048
    w_i8 = make_lut_valid_weights((experts, n, k), seed=252, device="cpu")
    activation = torch.randint(-127, 128, (experts, capacity, k), dtype=torch.int8, generator=gen)
    tokens = (torch.rand(experts, capacity, 1, generator=gen) * 0.04 + 0.002).contiguous()
    channel = (torch.rand(experts, n, 1, generator=gen) * 0.02 + 0.001).contiguous()

    expected = (
        torch.bmm(activation.int(), w_i8.int().transpose(1, 2)).float() * tokens * channel.transpose(1, 2)
    ).bfloat16()

    q, sel = encode_w4a8_lut_v2(w_i8.cuda())
    pw, ps = pack_w4a8_lut_n32(q, sel)
    x = activation.cuda()
    s = tokens.cuda()
    w_scale = channel.cuda()
    counts = torch.zeros(experts, device="cuda", dtype=torch.int64 if flatten else torch.int32)
    output = torch.empty(experts, capacity, n, device="cuda", dtype=torch.bfloat16)
    if flatten:
        x, s, output = (t.flatten(0, 1) for t in (x, s, output))

    def run_once():
        return hip_w4a8_lut_gemm(
            x,
            pw,
            ps,
            s,
            w_scale,
            outputs=output,
            expert_layout=counts,
            gemm_type="grouped_masked",
            schedule_id=sched,
        )

    assert run_once() is output
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_once()

    live_cases = (
        [0, 0, 0, 0],
        [1, 5, 16, 3],
        [0, 21, 7, 32],
        [0, 3, 96, 1],
        [19, 0, 37, 73],
        [64, 48, 25, 12],
    )
    for live in live_cases:
        counts.copy_(torch.tensor(live))
        output.fill_(-1234)
        graph.replay()
        actual = output.reshape(experts, capacity, n).cpu()
        for e, cnt in enumerate(live):
            torch.testing.assert_close(actual[e, :cnt], expected[e, :cnt], rtol=0, atol=0)
            assert (actual[e, cnt:] == -1234).all()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_hip_lut_bm256_dynamic_tail_tiers(dtype):
    gen = torch.Generator().manual_seed(4201)
    # Cover every dynamic tail tier:
    # 0, 1..16, 17..32, 33..64, 65..96, 97..128, 129..160, 161..192, 193..224, 225..256, >256
    counts = [0, 7, 23, 45, 79, 113, 142, 177, 209, 241, 256, 399]
    experts, n, k = len(counts), 512, 512
    total_m = sum(counts)
    offsets = [0]
    for c in counts:
        offsets.append(offsets[-1] + c)

    w_i8 = make_lut_valid_weights((experts, n, k), seed=4202, device="cpu")
    x = torch.randint(-127, 128, (total_m, k), dtype=torch.int8, generator=gen)
    tokens = (torch.rand(total_m, generator=gen) * 0.04 + 0.003).contiguous()
    channel = (torch.rand(experts, n, generator=gen) * 0.02 + 0.001).contiguous()
    q, sel = encode_w4a8_lut_v2(w_i8.cuda())
    pw, ps = pack_w4a8_lut_n32(q, sel)

    expected = torch.cat(
        [
            ((x[s0:s1].int() @ w_i8[e].int().T).float() * tokens[s0:s1, None] * channel[e, None, :]).to(dtype)
            for e, (s0, s1) in enumerate(zip(offsets[:-1], offsets[1:], strict=True))
            if s1 > s0
        ],
        dim=0,
    )
    actual = hip_w4a8_lut_gemm(
        x.cuda(),
        pw,
        ps,
        tokens.cuda(),
        channel.cuda(),
        expert_layout=torch.tensor(offsets, dtype=torch.int32, device="cuda"),
        gemm_type="grouped_contiguous",
        output_dtype=dtype,
        valid_shape_m=total_m,
        schedule_id=22,
    )
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("n,k", [(512, 256), (128, 128)])
def test_hip_lut_indexed_routing(n, k):
    from humming.testing.data import generate_moe_tensors

    rng = torch.Generator().manual_seed(2048)
    experts, rows, top_k, block = 4, 21, 2, 16
    w_i8 = make_lut_valid_weights((experts, n, k), seed=2049, device="cpu")
    x = torch.randint(-127, 128, (rows, k), dtype=torch.int8, generator=rng)
    sa = (torch.rand(rows, generator=rng) * 0.05 + 0.002).contiguous()
    sb = (torch.rand(experts, n, generator=rng) * 0.02 + 0.001).contiguous()

    q, sel = encode_w4a8_lut_v2(w_i8.cuda())
    pw, ps = pack_w4a8_lut_n32(q, sel)

    assignments = torch.rand(rows, experts, generator=rng).topk(top_k, dim=1).indices
    _, _, sorted_ids, expert_ids, padded = generate_moe_tensors(assignments.cuda(), experts, "indexed", block)
    expected = torch.stack(
        [
            ((x[i // top_k].int() @ w_i8[e].int().T).float() * sa[i // top_k] * sb[e]).bfloat16()
            for i, e in enumerate(assignments.flatten())
        ]
    )

    actual = hip_w4a8_lut_gemm(
        x.cuda(),
        pw,
        ps,
        sa.cuda(),
        sb.cuda(),
        gemm_type="indexed",
        sorted_ids=sorted_ids,
        expert_ids=expert_ids,
        num_tokens_padded=padded,
        top_k=top_k,
        block_size=block,
    )
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("experts", [72, 136])
@pytest.mark.parametrize("sched", [0, 1, 2, 7, 8, 22, 61])
def test_hip_lut_multi_wave64_experts_bit_exact(experts, sched):
    gen = torch.Generator().manual_seed(900 + experts)
    n, k = 512, 512
    w_i8 = make_lut_valid_weights((experts, n, k), seed=901 + experts, device="cpu")
    q, sel = encode_w4a8_lut_v2(w_i8.cuda())
    pw, ps = pack_w4a8_lut_n32(q, sel)
    channel = (torch.rand(experts, n, generator=gen) * 0.02 + 0.001).contiguous()

    # Contiguous with empty experts across 64-expert boundaries (0, 63, 64, experts-1)
    counts = [0 if (e in (0, 63, 64, experts - 1)) else (1 + (e * 17) % 73) for e in range(experts)]
    total_m = sum(counts)
    offsets = [0]
    for c in counts:
        offsets.append(offsets[-1] + c)
    x_c = torch.randint(-127, 128, (total_m, k), dtype=torch.int8, generator=gen)
    tok_c = (torch.rand(total_m, generator=gen) * 0.04 + 0.003).contiguous()
    exp_parts = [
        ((x_c[s0:s1].int() @ w_i8[e].int().T).float() * tok_c[s0:s1, None] * channel[e, None, :]).bfloat16()
        for e, (s0, s1) in enumerate(zip(offsets[:-1], offsets[1:], strict=True))
        if s1 > s0
    ]
    expected_c = torch.cat(exp_parts, dim=0)
    actual_c = hip_w4a8_lut_gemm(
        x_c.cuda(),
        pw,
        ps,
        tok_c.cuda(),
        channel.cuda(),
        expert_layout=torch.tensor(offsets, dtype=torch.int32, device="cuda"),
        gemm_type="grouped_contiguous",
        valid_shape_m=total_m,
        schedule_id=sched,
    )
    torch.testing.assert_close(actual_c.cpu(), expected_c, rtol=0, atol=0)

    # Masked across 64-expert boundaries
    cap = 72
    m_counts = [0 if (e in (0, 64)) else (1 + (e * 13) % cap) for e in range(experts)]
    x_m = torch.randint(-127, 128, (experts, cap, k), dtype=torch.int8, generator=gen)
    tok_m = (torch.rand(experts, cap, 1, generator=gen) * 0.04 + 0.003).contiguous()
    expected_m = (
        torch.bmm(x_m.int(), w_i8.int().transpose(1, 2)).float() * tok_m * channel[:, None, :]
    ).bfloat16()
    out_m = torch.full((experts, cap, n), -1234, dtype=torch.bfloat16, device="cuda")
    hip_w4a8_lut_gemm(
        x_m.cuda(),
        pw,
        ps,
        tok_m.cuda(),
        channel.cuda(),
        outputs=out_m,
        expert_layout=torch.tensor(m_counts, dtype=torch.int32, device="cuda"),
        gemm_type="grouped_masked",
        valid_shape_m=sum(m_counts),
        schedule_id=sched,
    )
    actual_m = out_m.cpu()
    for e, cnt in enumerate(m_counts):
        if cnt:
            torch.testing.assert_close(actual_m[e, :cnt], expected_m[e, :cnt], rtol=0, atol=0)
        assert (actual_m[e, cnt:] == -1234).all()
