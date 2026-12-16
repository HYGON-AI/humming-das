import pytest
import torch
import torch.nn.functional as F

from humming.layer import HummingLayer
from humming.ops.hip_w8a8 import hip_w8a8_gemm, pack_w8a8_n32

pytestmark = pytest.mark.skipif(
    not torch.version.hip
    or not torch.cuda.is_available()
    or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] not in ("gfx936", "gfx938"),
    reason="requires HCU gfx936 or gfx938",
)


def _arch() -> str:
    return torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]


def _pack_canonical_u8(signed_i8: torch.Tensor) -> torch.Tensor:
    u8 = (signed_i8.to(torch.int16) + 128).to(torch.uint8).contiguous()
    return u8.view(torch.int32)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    if af.norm().item() == 0 and bf.norm().item() == 0:
        return 1.0
    return F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item()


def _make_quant_tensors(shape_a, shape_b, dtype_a, dtype_b, seed=17):
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(seed)
    fa = torch.randn(shape_a, device=device, dtype=torch.float32, generator=gen) * 0.5
    fb = torch.randn(shape_b, device=device, dtype=torch.float32, generator=gen) * 0.5

    amax_a = fa.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    if dtype_a == torch.int8:
        sa = (amax_a / 127.0).squeeze(-1).contiguous()
        qa = torch.clamp(torch.round(fa / sa.unsqueeze(-1)), -127, 127).to(torch.int8).contiguous()
    else:
        lim_a = 224.0 if dtype_a == torch.float8_e4m3fn else 16384.0
        sa = (amax_a / lim_a).squeeze(-1).contiguous()
        qa = (fa / sa.unsqueeze(-1)).to(dtype_a).contiguous()

    amax_b = fb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    if dtype_b == torch.int8:
        sb = (amax_b / 127.0).squeeze(-1).contiguous()
        qb = torch.clamp(torch.round(fb / sb.unsqueeze(-1)), -127, 127).to(torch.int8).contiguous()
    else:
        lim_b = 224.0 if dtype_b == torch.float8_e4m3fn else 16384.0
        sb = (amax_b / lim_b).squeeze(-1).contiguous()
        qb = (fb / sb.unsqueeze(-1)).to(dtype_b).contiguous()

    return qa, sa, qb, sb


@pytest.mark.parametrize("shape", [(128, 256), (3, 128, 256)])
@pytest.mark.parametrize("canonical", [False, True])
def test_cpu_n32_pack_matches_gpu(shape, canonical):
    signed = torch.randint(-128, 128, shape, device="cuda", dtype=torch.int8)
    weight = _pack_canonical_u8(signed) if canonical else signed
    expected = pack_w8a8_n32(weight, canonical_offset_binary=canonical)
    actual = pack_w8a8_n32(weight.cpu(), canonical_offset_binary=canonical)
    torch.testing.assert_close(actual, expected.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("m", [0, 1, 7, 33, 140, 280])
def test_hip_w8a8_dense_schedules_and_formats(m, out_dtype):
    n, k = 512, 256
    qa, sa, qb, sb = _make_quant_tensors((max(1, m), k), (n, k), torch.int8, torch.int8, seed=101 + m)
    if m == 0:
        qa = qa[:0]
        sa = sa[:0]
        out = hip_w8a8_gemm(qa, qb, sa, sb, gemm_type="dense", output_dtype=out_dtype)
        assert out.shape == (0, n) and out.dtype == out_dtype
        return

    ref = ((qa.float() @ qb.float().t()) * sa.unsqueeze(-1) * sb.unsqueeze(0)).to(out_dtype)
    qw_n32 = pack_w8a8_n32(qb)
    assert qw_n32.ndim == 5

    # Raw, canonical humming offset-binary, and pre-packed N32
    for fmt_name, w_arg in [
        ("raw", qb),
        ("humming", _pack_canonical_u8(qb)),
        ("mmac", qw_n32),
    ]:
        out = hip_w8a8_gemm(qa, w_arg, sa, sb, gemm_type="dense", output_dtype=out_dtype, weight_format=fmt_name)
        assert _cosine(out, ref) > 0.9998

    # All dense schedules
    for sid in (1, 2, 3, 4, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23, 33, 34, 35):
        out_s = hip_w8a8_gemm(
            qa, qw_n32, sa, sb, gemm_type="dense", output_dtype=out_dtype, schedule_id=sid
        )
        assert _cosine(out_s, ref) > 0.9998, f"dense m={m} sid={sid} failed"


def test_hip_w8a8_unaligned_fallback():
    m, n, k = 13, 73, 48
    qa, sa, qb, sb = _make_quant_tensors((m, k), (n, k), torch.int8, torch.int8, seed=77)
    ref = ((qa.float() @ qb.float().t()) * sa.unsqueeze(-1) * sb.unsqueeze(0)).bfloat16()
    out = hip_w8a8_gemm(qa, qb, sa, sb, gemm_type="dense")
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "experts,n,k,cap,counts_list",
    [
        (1, 256, 256, 64, [19]),
        (7, 512, 2304, 128, [3, 0, 17, 65, 0, 91, 8]),
        (8, 512, 256, 256, [0, 1, 5, 17, 33, 64, 95, 140]),
        (37, 256, 128, 64, [(i * 5) % 23 for i in range(37)]),
        (65, 256, 128, 32, [(i * 3) % 19 for i in range(65)]),
    ],
)
def test_hip_w8a8_grouped_masked_arbitrary_experts_and_schedules(experts, n, k, cap, counts_list):
    qa, sa, qb, sb = _make_quant_tensors((experts, cap, k), (experts, n, k), torch.int8, torch.int8, seed=200 + experts)
    qw = pack_w8a8_n32(qb)
    assert qw.ndim == 6
    counts = torch.tensor(counts_list, dtype=torch.int32, device="cuda")

    scheds = (
        [0, 1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 14, 15, 16, 17, 19, 23, 33, 34, 35]
        if experts == 8
        else [0, 4, 7, 8, 16]
    )
    for sid in scheds:
        out = hip_w8a8_gemm(
            qa, qw, sa, sb,
            expert_layout=counts,
            gemm_type="grouped_masked",
            valid_shape_m=sum(counts_list),
            schedule_id=sid,
        )
        for e, cnt in enumerate(counts_list):
            if cnt > 0:
                ref_e = ((qa[e, :cnt].float() @ qb[e].float().t()) * sa[e, :cnt].unsqueeze(-1) * sb[e].unsqueeze(0)).bfloat16()
                assert _cosine(out[e, :cnt], ref_e) > 0.9998, f"masked E={experts} sid={sid} e={e}"


@pytest.mark.parametrize("offset_dtype", [torch.int32, torch.int64])
def test_hip_w8a8_grouped_contiguous_schedules(offset_dtype):
    experts, n, k = 8, 512, 256
    lens = [0, 5, 19, 64, 0, 131, 265, 37]
    offs = [0]
    for l in lens:
        offs.append(offs[-1] + l)
    total_valid = offs[-1]
    phys_rows = total_valid + 24
    qa, sa, qb, sb = _make_quant_tensors((phys_rows, k), (experts, n, k), torch.int8, torch.int8, seed=303)
    qw = pack_w8a8_n32(qb)
    offsets = torch.tensor(offs, dtype=offset_dtype, device="cuda")

    ref = torch.zeros((total_valid, n), dtype=torch.bfloat16, device="cuda")
    for e in range(experts):
        s, ed = offs[e], offs[e + 1]
        if ed > s:
            ref[s:ed] = ((qa[s:ed].float() @ qb[e].float().t()) * sa[s:ed].unsqueeze(-1) * sb[e].unsqueeze(0)).bfloat16()

    for sid in (0, 1, 2, 3, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23, 33, 34, 35):
        out = hip_w8a8_gemm(
            qa, qw, sa, sb,
            expert_layout=offsets,
            gemm_type="grouped_contiguous",
            valid_shape_m=total_valid,
            schedule_id=sid,
        )
        assert _cosine(out[:total_valid], ref) > 0.9998, f"contiguous sid={sid} failed"


@pytest.mark.parametrize("block_size", [16, 32, 64, 128])
def test_hip_w8a8_indexed_and_cudagraph(block_size):
    experts, n, k = 8, 512, 256
    m_tok, top_k = 39, 2
    qa, sa, qb, sb = _make_quant_tensors((m_tok, k), (experts, n, k), torch.int8, torch.int8, seed=400 + block_size)
    qw = pack_w8a8_n32(qb)

    gen = torch.Generator().manual_seed(500 + block_size)
    topk_ids = torch.randint(0, experts, (m_tok, top_k), generator=gen)
    buckets = {e: [] for e in range(experts)}
    for t in range(m_tok):
        for tk in range(top_k):
            buckets[int(topk_ids[t, tk])].append(t * top_k + tk)

    sentinel = m_tok * top_k + 77
    s_ids, e_ids = [], []
    for e in range(experts):
        items = buckets[e]
        for i in range(0, len(items), block_size):
            chunk = items[i : i + block_size]
            e_ids.append(e)
            s_ids.extend(chunk + [sentinel] * (block_size - len(chunk)))
    padded_count = len(s_ids)
    sorted_t = torch.tensor(s_ids, dtype=torch.int32, device="cuda")
    expert_t = torch.tensor(e_ids, dtype=torch.int32, device="cuda")
    padded_t = torch.tensor([padded_count], dtype=torch.int32, device="cuda")

    ref = torch.zeros((m_tok * top_k, n), dtype=torch.bfloat16, device="cuda")
    for t in range(m_tok):
        for tk in range(top_k):
            e = int(topk_ids[t, tk])
            dst = t * top_k + tk
            ref[dst] = ((qa[t : t + 1].float() @ qb[e].float().t()) * sa[t] * sb[e].unsqueeze(0)).bfloat16().squeeze(0)

    out_buf = torch.zeros_like(ref)
    # Warmup + CUDAGraph capture & replay
    hip_w8a8_gemm(
        qa, qw, sa, sb,
        gemm_type="indexed",
        sorted_ids=sorted_t,
        expert_ids=expert_t,
        num_tokens_padded=padded_t,
        top_k=top_k,
        block_size=block_size,
        outputs=out_buf,
    )
    out_buf.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        hip_w8a8_gemm(
            qa, qw, sa, sb,
            gemm_type="indexed",
            sorted_ids=sorted_t,
            expert_ids=expert_t,
            num_tokens_padded=padded_t,
            top_k=top_k,
            block_size=block_size,
            outputs=out_buf,
        )
    g.replay()
    torch.cuda.synchronize()
    assert _cosine(out_buf, ref) > 0.9998


def test_hip_w8a8_humming_layer_end_to_end():
    n, k, m = 512, 256, 48
    qa, sa, qb, sb = _make_quant_tensors((m, k), (n, k), torch.int8, torch.int8, seed=606)
    layer = HummingLayer(
        n, k,
        {"dtype": "int8", "scale_dtype": "float32"},
        {"dtype": "int8"},
        torch_dtype=torch.bfloat16,
    ).cuda()
    layer.load_from_tensors({"weight": _pack_canonical_u8(qb), "weight_scale": sb.unsqueeze(-1)})
    layer.transform()
    out = layer(qa, input_scale=sa.unsqueeze(-1))
    ref = ((qa.float() @ qb.float().t()) * sa.unsqueeze(-1) * sb.unsqueeze(0)).bfloat16()
    assert _cosine(out, ref) > 0.9998


@pytest.mark.parametrize("m,k", [(9, 256), (73, 256), (99, 256), (131, 5120)])
def test_gfx936_w8a8_odd_panel(m, k):
    if _arch() != "gfx936":
        pytest.skip("gfx936 projection schedule")
    # TP8 vocab has 505 N32 panels. Distinguish the last two panels even
    # when a clamped two-panel read would otherwise yield plausible logits.
    n = 505 * 32
    gen = torch.Generator(device="cuda").manual_seed(41)
    a = torch.randint(-128, 128, (m, k), device="cuda", dtype=torch.int8, generator=gen)
    w = torch.randint(-128, 128, (n, k), device="cuda", dtype=torch.int8, generator=gen)
    w[-64:-32].zero_()
    sa = torch.rand((m, 1), device="cuda", generator=gen) * 0.01
    sb = torch.rand(n, device="cuda", generator=gen) * 0.01
    acc = torch._int_mm(F.pad(a, (0, 0, 0, -m % 32)), w.t())[:m]
    ref = (acc.float() * (sa * sb)).bfloat16()
    guard = -1000
    buf = torch.full((m * n + 2,), guard, device="cuda", dtype=torch.bfloat16)
    out = buf[1:-1].view(m, n)
    for weight in (w, pack_w8a8_n32(w)):
        out.fill_(float("nan"))
        hip_w8a8_gemm(a, weight, sa, sb, outputs=out)
        assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
        assert buf[0].item() == buf[-1].item() == guard

    if m == 73:
        # An explicit legacy schedule must also preserve the odd N32 panel.
        half_scales = torch.full_like(sa, 1 / 128)
        channels = torch.full_like(sb, 1 / 128)
        for dtype in (torch.float16, torch.bfloat16):
            legacy = hip_w8a8_gemm(a, pack_w8a8_n32(w), half_scales, channels, output_dtype=dtype, schedule_id=10)
            assert torch.equal(legacy, (acc.float() / 16384).to(dtype))

    layer = HummingLayer(
        n, k, {"dtype": "int8", "scale_dtype": "float32"}, {"dtype": "int8"}, torch_dtype=torch.bfloat16,
    ).cuda()
    layer.load_from_tensors({"weight": _pack_canonical_u8(w), "weight_scale": sb.unsqueeze(-1)})
    layer.transform()
    result = layer(a, input_scale=sa)
    assert torch.equal(result.view(torch.int16), ref.view(torch.int16))


def test_gfx936_w8a8_q_gemv():
    if _arch() != "gfx936" or torch.cuda.get_device_properties(0).multi_processor_count != 80:
        pytest.skip("requires gfx936 with 80 CUs")
    n, k = 32768, 1280
    gen = torch.Generator(device="cuda").manual_seed(42)
    a = torch.randint(-128, 128, (3, k), device="cuda", dtype=torch.int8, generator=gen)
    w = torch.randint(-128, 128, (n, k), device="cuda", dtype=torch.int8, generator=gen)
    sa = torch.rand((3, 1), device="cuda", generator=gen) * 0.01
    sb = torch.rand(n, device="cuda", generator=gen) * 0.01
    acc = torch._int_mm(F.pad(a, (0, 0, 0, 29)), w.t())[:3]
    ref = (acc.float() * (sa * sb)).bfloat16()
    packed = pack_w8a8_n32(w)
    for m in (1, 2, 3):
        guard = -1000
        storage = torch.full((m * n + 2,), guard, device="cuda", dtype=torch.bfloat16)
        out = storage[1:-1].view(m, n)
        out.fill_(float("nan"))
        hip_w8a8_gemm(a[:m], packed, sa[:m], sb, outputs=out)
        assert torch.equal(out, ref[:m])
        assert storage[0].item() == storage[-1].item() == guard

    layer = HummingLayer(
        n, k, {"dtype": "int8", "scale_dtype": "float32"}, {"dtype": "int8"}, torch_dtype=torch.bfloat16,
    ).cuda()
    layer.load_from_tensors({"weight": _pack_canonical_u8(w), "weight_scale": sb.unsqueeze(-1)})
    layer.transform()
    for m in (1, 2, 3):
        assert torch.equal(layer(a[:m], input_scale=sa[:m]), ref[:m])


def test_hip_w8a8_fp8_arch_behavior():
    arch = _arch()
    if arch == "gfx936":
        x = torch.zeros((16, 64), dtype=torch.float8_e4m3fn, device="cuda")
        with pytest.raises(ValueError, match="gfx938"):
            pack_w8a8_n32(x)
        return

    # On gfx938: test E4M3xE4M3 across all 4 modes + HummingLayer + mixed E5M2 formats
    for dt_a, dt_b in [
        (torch.float8_e4m3fn, torch.float8_e4m3fn),
        (torch.float8_e5m2, torch.float8_e4m3fn),
        (torch.float8_e4m3fn, torch.float8_e5m2),
        (torch.float8_e5m2, torch.float8_e5m2),
    ]:
        qa, sa, qb, sb = _make_quant_tensors((37, 256), (512, 256), dt_a, dt_b, seed=707)
        qw = pack_w8a8_n32(qb)
        out = hip_w8a8_gemm(qa, qw, sa, sb, gemm_type="dense", weight_dtype=dt_b)
        ref = ((qa.float() @ qb.float().t()) * sa.unsqueeze(-1) * sb.unsqueeze(0)).bfloat16()
        assert _cosine(out, ref) > 0.9995

        # Grouped masked & contiguous
        qa_m, sa_m, qb_m, sb_m = _make_quant_tensors((4, 64, 256), (4, 512, 256), dt_a, dt_b, seed=708)
        qw_m = pack_w8a8_n32(qb_m)
        counts = torch.tensor([0, 7, 19, 41], dtype=torch.int32, device="cuda")
        out_m = hip_w8a8_gemm(
            qa_m, qw_m, sa_m, sb_m, expert_layout=counts, gemm_type="grouped_masked", weight_dtype=dt_b, valid_shape_m=67
        )
        for e, c in enumerate([0, 7, 19, 41]):
            if c > 0:
                ref_e = ((qa_m[e, :c].float() @ qb_m[e].float().t()) * sa_m[e, :c].unsqueeze(-1) * sb_m[e].unsqueeze(0)).bfloat16()
                assert _cosine(out_m[e, :c], ref_e) > 0.9995

    for m, n, k in ((140, 512, 256), (37, 512, 192), (37, 256, 192)):
        qa, sa, qb, sb = _make_quant_tensors(
            (m, k), (n, k), torch.float8_e4m3fn, torch.float8_e4m3fn, seed=710 + m + n + k
        )
        qw = pack_w8a8_n32(qb)
        ref = ((qa.float() @ qb.float().t()) * sa.unsqueeze(-1) * sb.unsqueeze(0)).bfloat16()
        for schedule_id in (23, 33, 34, 35):
            out = hip_w8a8_gemm(
                qa, qw, sa, sb, gemm_type="dense", weight_dtype=torch.float8_e4m3fn, schedule_id=schedule_id
            )
            assert _cosine(out, ref) > 0.9995, f"fp8 m={m} n={n} k={k} sid={schedule_id} failed"

    m, n, k = 140, 512, 128
    qa, sa, qb, sb = _make_quant_tensors(
        (m, k), (n, k), torch.float8_e4m3fn, torch.float8_e4m3fn, seed=710 + m + n + k
    )
    qw = pack_w8a8_n32(qb)
    ref = (qa.float() @ qb.float().t()) * sa.unsqueeze(-1) * sb.unsqueeze(0)
    for output_dtype in (torch.bfloat16, torch.float16):
        expected = ref.to(output_dtype)
        for schedule_id in (34, 35):
            out = hip_w8a8_gemm(
                qa, qw, sa, sb, gemm_type="dense", weight_dtype=torch.float8_e4m3fn,
                output_dtype=output_dtype, schedule_id=schedule_id,
            )
            assert _cosine(out, expected) > 0.9995, f"fp8 k=128 dtype={output_dtype} sid={schedule_id} failed"

    # HummingLayer FP8 E4M3 end-to-end on gfx938
    qa_l, sa_l, qb_l, sb_l = _make_quant_tensors((48, 256), (512, 256), torch.float8_e4m3fn, torch.float8_e4m3fn, seed=709)
    layer_f = HummingLayer(
        512, 256,
        {"dtype": "float8e4m3", "scale_dtype": "float32"},
        {"dtype": "float8e4m3"},
        torch_dtype=torch.bfloat16,
    ).cuda()
    layer_f.load_from_tensors({"weight": qb_l.view(torch.int32), "weight_scale": sb_l.unsqueeze(-1)})
    layer_f.transform()
    out_l = layer_f(qa_l, input_scale=sa_l.unsqueeze(-1))
    ref_l = ((qa_l.float() @ qb_l.float().t()) * sa_l.unsqueeze(-1) * sb_l.unsqueeze(0)).bfloat16()
    assert _cosine(out_l, ref_l) > 0.9995


@pytest.mark.parametrize(
    "m, groups, n, k",
    [
        (8, 1, 512, 4096),
        (20, 1, 1280, 4096),
        (20, 8, 256, 1024),
        (33, 1, 3328, 1792),
        (40, 8, 1024, 4096),
        (48, 1, 1792, 4096),
        (49, 8, 512, 1280),
        (64, 1, 5120, 2048),
    ],
)
def test_gfx936_projection_splitk_exact(m, groups, n, k):
    if _arch() != "gfx936":
        pytest.skip("gfx936 INT8 projection")
    gen = torch.Generator(device="cuda").manual_seed(701)
    a = torch.randint(-128, 128, (m, groups, k), device="cuda", dtype=torch.int8, generator=gen)
    w = torch.randint(-128, 128, (groups, n, k), device="cuda", dtype=torch.int8, generator=gen)
    sa = torch.rand((m, groups), device="cuda", generator=gen)
    sb = torch.rand((groups, n), device="cuda", generator=gen)
    padded = F.pad(a, (0, 0, 0, 0, 0, -m % 32))
    acc = torch.stack([torch._int_mm(padded[:, i].contiguous(), w[i].t())[:m] for i in range(groups)], dim=1)
    ref = (acc.float() * (sa.unsqueeze(-1) * sb)).bfloat16()
    if groups == 1:
        result = hip_w8a8_gemm(a[:, 0], pack_w8a8_n32(w[0]), sa, sb[0], gemm_type="dense")
    else:
        result = hip_w8a8_gemm(a, pack_w8a8_n32(w), sa, sb, gemm_type="grouped_strided")
    assert torch.equal(result.view(torch.int16).reshape_as(ref), ref.view(torch.int16))
