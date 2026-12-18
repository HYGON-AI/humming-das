import pytest
import torch
import torch.nn.functional as F

from humming.layer import HummingLayer
from humming.ops.hip_w8a8 import (
    can_pack_w8a8_n32,
    ensure_w8a8_workspace,
    hip_w8a8_gemm,
    pack_w8a8_n32,
    w8a8_workspace_bytes,
)
from humming.tune.hcu import GFX938_W8A8_DENSE_SCHEDULES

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
    raw = hip_w8a8_gemm(qa, qb.view(torch.uint8), sa, sb, weight_dtype=torch.int8)
    assert torch.equal(raw, out)


@pytest.mark.parametrize("n", [524288, 524320])
def test_gfx938_single_expert_weight_offset_fallback(monkeypatch, n):
    if _arch() != "gfx938":
        pytest.skip("requires gfx938 INT8")
    from unittest.mock import Mock

    from torch._subclasses.fake_tensor import FakeTensorMode

    from humming.ops import hip_w8a8 as w8

    fallback = Mock()
    monkeypatch.setattr(w8, "_reference_w8a8_fallback", fallback)
    monkeypatch.setattr(w8, "pack_w8a8_n32", Mock(side_effect=AssertionError("unexpected N32 packing")))
    # Keep the activation real for eager dispatch without allocating a 4 GiB weight.
    with FakeTensorMode():
        w = torch.empty((1, n, 8192), device="cuda", dtype=torch.int8)
    a = torch.empty((1, 8192), device="cuda", dtype=torch.int8)
    sa = torch.empty(1, device="cuda", dtype=torch.float32)
    sw = torch.empty((1, n), device="cuda", dtype=torch.float32)
    layout = torch.ones(1, device="cuda", dtype=torch.int32)
    out = hip_w8a8_gemm(a, w, sa, sw, expert_layout=layout)
    assert out is fallback.return_value


@pytest.mark.parametrize("mode", ["grouped_masked", "grouped_contiguous", "indexed"])
def test_gfx938_single_expert_narrow_replay(mode):
    if _arch() != "gfx938":
        pytest.skip("requires gfx938 INT8")
    m, n, k = 16, 352, 7168
    a, sa, w, sw = _make_quant_tensors((m, k), (1, n, k), torch.int8, torch.int8)
    if mode == "indexed":
        routing = dict(
            sorted_ids=torch.arange(m, device="cuda", dtype=torch.int32),
            expert_ids=torch.zeros(1, device="cuda", dtype=torch.int32),
            num_tokens_padded=torch.tensor([m], device="cuda", dtype=torch.int32),
            block_size=m,
        )
    else:
        layout = [m] if mode == "grouped_masked" else [0, m]
        routing = dict(expert_layout=torch.tensor(layout, device="cuda", dtype=torch.int32))

    raw = w.view(torch.uint8)
    options = dict(gemm_type=mode, weight_dtype=torch.int8, **routing)
    out = hip_w8a8_gemm(a, raw, sa, sw, **options)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        hip_w8a8_gemm(a, raw, sa, sw, outputs=out, **options)

    for _ in range(2):
        a.random_(-127, 128)
        w.random_(-127, 128)
        graph.replay()
        ref = ((a.double() @ w[0].double().t()).float() * sa[:, None] * sw).bfloat16()
        _assert_bf16_ulp(out, ref)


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


@pytest.mark.parametrize("n", [280, 304, 352])
@pytest.mark.parametrize("canonical", [False, True])
def test_dense_n32_tail_pack(n, canonical):
    signed = torch.randint(-128, 128, (n, 768), device="cuda", dtype=torch.int8)
    expected = pack_w8a8_n32(F.pad(signed, (0, 0, 0, -n % 32)))
    weight = _pack_canonical_u8(signed) if canonical else signed
    for source in (weight, weight.cpu()):
        assert can_pack_w8a8_n32(source, canonical_offset_binary=canonical)
        packed = pack_w8a8_n32(source, canonical_offset_binary=canonical)
        assert torch.equal(packed.cuda(), expected)


@pytest.mark.parametrize("m,n", [(1, 280), (24, 384), (25, 384), (48, 384), (128, 384)])
def test_gfx938_dense_int8_bf16_rounding(m, n):
    if _arch() != "gfx938":
        pytest.skip("requires gfx938 dense INT8")
    # With this dot product (127**2), changing the order of the FP32
    # multiplications crosses a BF16 rounding boundary.
    a = torch.zeros((m, 7168), dtype=torch.int8, device="cuda")
    w = torch.zeros((n, 7168), dtype=torch.int8, device="cuda")
    a[:, 0] = 127
    w[:, 0] = 127
    sa = torch.full((m,), 0.0022336270194500685, dtype=torch.float32, device="cuda")
    sb = torch.full((n,), 0.00038034553290344775, dtype=torch.float32, device="cuda")
    expected = ((127**2) * (sa[:, None] * sb)).bfloat16()
    legacy = (((127**2) * sa[:, None]) * sb).bfloat16()
    assert (expected != legacy).all().item()
    packed = pack_w8a8_n32(w)
    out = hip_w8a8_gemm(a, packed, sa, sb, output_dtype=torch.bfloat16, weight_format="mmac")
    _assert_dense_bits(out, expected)


def _dense_accumulator(a, w):
    # HIP need not implement INT64 GEMM. Each INT8 product is exact in INT32.
    rows = a.int().unsqueeze(1)
    sums = [(rows * block.int()).sum(-1, dtype=torch.int64) for block in w.split(32)]
    return torch.cat(sums, dim=1)


def _dense_reference(a, w, sa, sb):
    acc = _dense_accumulator(a, w)
    # Dense INT8 -> BF16 uses the same scale product as NT hipBLASLt.
    return acc, (acc.float() * (sa * sb)).bfloat16()


def _assert_dense_bits(actual, expected):
    assert torch.isfinite(actual).all().item()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def _assert_bf16_ulp(actual, expected):
    def ordered(tensor):
        bits = tensor.view(torch.int16).int()
        return torch.where(bits < 0, -32768 - bits, bits)

    assert torch.isfinite(actual).all().item()
    assert (ordered(actual) - ordered(expected)).abs().max().item() <= 1


def _assert_dense_partials(partials, splits, acc):
    # [N32, S, parity, group, row, 4] -> [row, N32, group, 4, parity].
    m, n = acc.shape
    panels = partials.view(-1, splits, 2, 4, m, 4)
    total = panels.sum(1, dtype=torch.int64).permute(3, 0, 2, 4, 1).reshape(m, -1)
    assert torch.equal(total[:, :n], acc)


def _check_dense_graph(run, a, sources, refs, storage, out, workspace=None, splits=1):
    m, n = out.shape
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    guard_size = (storage.numel() - m * n) // 2
    for source, (acc, ref) in zip(sources, refs, strict=True):
        a.copy_(source)
        storage.fill_(-1000)
        out.fill_(float("nan"))
        if splits > 1:
            workspace.fill_(123456789)
        graph.replay()
        assert (storage[:guard_size] == -1000).all().item()
        assert (storage[-guard_size:] == -1000).all().item()
        _assert_dense_bits(out, ref)
        if splits > 1:
            _assert_dense_partials(workspace, splits, acc)


@pytest.mark.parametrize(
    "m,n,k",
    [(1, 280, 7168), (8, 304, 768), (16, 352, 1536), (24, 280, 5376),
     (32, 304, 16384), (48, 352, 7168), (48, 280, 832), (6, 304, 320)],
)
def test_gfx938_dense_schedules_graph(m, n, k):
    if _arch() != "gfx938":
        pytest.skip("requires gfx938 dense INT8")
    a, sa, w, sb = _make_quant_tensors((m, k), (n, k), torch.int8, torch.int8)
    sa = sa.view(m, 1)
    # Include an accumulation above 2**24 and a signed INT8 boundary.
    a[0].fill_(-128)
    w[-1].fill_(-128)
    w[-1, -1] = 127
    packed = pack_w8a8_n32(w)
    sources = (a.clone(), torch.randint_like(a, -128, 128))
    refs = [_dense_reference(source, w, sa, sb) for source in sources]
    storage = torch.empty(m * n + 64, device="cuda", dtype=torch.bfloat16)
    out = storage[32:-32].view(m, n)
    for sid in (6, *range(40, 57)):
        words = w8a8_workspace_bytes(m, n, sid) // 4
        splits = words // (((n + 31) // 32) * 32 * m) if words else 1
        scratch_storage = torch.full((words + 8,), -17, device="cuda", dtype=torch.int32)
        workspace = scratch_storage[4:-4] if words else None

        def run(schedule=sid, scratch=workspace):
            return hip_w8a8_gemm(a, packed, sa, sb, outputs=out, schedule_id=schedule, workspace=scratch)

        _check_dense_graph(run, a, sources, refs, storage, out, workspace, splits)
        assert (scratch_storage[:4] == -17).all().item()
        assert (scratch_storage[-4:] == -17).all().item()
        if splits > 1:
            # Check each final replay slot independently. A sum alone cannot
            # detect swapped partitions, especially with empty K64 ranges.
            panels = workspace.view(-1, splits, 2, 4, m, 4)
            partials = panels.permute(1, 4, 0, 3, 5, 2).reshape(splits, m, -1)
            chunks = k // 64
            for split in range(splits):
                begin = (split * chunks // splits) * 64
                end = ((split + 1) * chunks // splits) * 64
                expected = _dense_accumulator(a[:, begin:end], w[:, begin:end])
                assert torch.equal(partials[split, :, :n].long(), expected)
            assert (partials[:, :, n:] == 123456789).all().item()


_DENSE_REPLAYS = 50


def _dense_replay_inputs(n, k):
    # Every row changes on every replay, including M=1. Sliding windows over
    # these rows let all six M buckets reuse one exact INT64 reference GEMM.
    a, sa, w, sb = _make_quant_tensors((_DENSE_REPLAYS, k), (n, k), torch.int8, torch.int8)
    a[0].fill_(-128)
    w[-1].fill_(-128)
    w[-1, -1] = 127
    sa = sa[:, None]
    sums, _ = _dense_reference(a, w, sa, sb)
    return a, sums, pack_w8a8_n32(w), sa, sb


def _capture_dense_replays(schedules, m, sources, sums, packed, sa, sb):
    n = sb.numel()
    a = torch.zeros_like(sources[:m])
    sources = torch.cat((sources, sources[:m - 1]))
    sums = torch.cat((sums, sums[:m - 1]))
    sa = sa[:m]
    stream = torch.cuda.Stream()
    blank = torch.full((len(schedules), m * n + 64), -1000, device="cuda", dtype=torch.bfloat16)
    blank[:, 32:-32].fill_(float("nan"))
    storage = blank.clone()
    history = torch.empty((_DENSE_REPLAYS, *storage.shape), dtype=storage.dtype, device="cuda")
    jobs = []
    allocations = []
    for sid, slot in zip(schedules, storage, strict=True):
        words = w8a8_workspace_bytes(m, n, sid) // 4
        workspace = None
        if words:
            allocation = torch.full((words + 128,), -17, device="cuda", dtype=torch.int32)
            allocations.append(allocation)
            workspace = allocation[64:-64]
        jobs.append((sid, slot[32:-32].view(m, n), workspace))

    def run():
        for sid, out, scratch in jobs:
            hip_w8a8_gemm(a, packed, sa, sb, outputs=out, schedule_id=sid, workspace=scratch)

    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run()

    def replay(step):
        with torch.cuda.stream(stream):
            a.copy_(sources[step:step + m])
            storage.copy_(blank)
            graph.replay()
            history[step].copy_(storage)

    def verify():
        torch.cuda.current_stream().wait_stream(stream)
        assert (history[:, :, :32] == -1000).all().item()
        assert (history[:, :, -32:] == -1000).all().item()
        for allocation in allocations:
            assert (allocation[:64] == -17).all().item()
            assert (allocation[-64:] == -17).all().item()
        # All 50 snapshots are checked, without a host sync between replays.
        expected = (sums.unfold(0, m, 1).transpose(1, 2).float() * (sa * sb)).bfloat16()
        for index, (sid, _, scratch) in enumerate(jobs):
            actual = history[:, index, 32:-32].view(_DENSE_REPLAYS, m, n)
            try:
                _assert_dense_bits(actual, expected)
                if scratch is not None:
                    splits = GFX938_W8A8_DENSE_SCHEDULES[sid][2]
                    _assert_dense_partials(scratch, splits, sums[-m:])
            except AssertionError as exc:
                raise AssertionError(f"M={m}, N={n}, schedule={sid}") from exc

    return replay, verify


@pytest.mark.parametrize("n", [280, 304, 352, 1536, 7168])
@pytest.mark.parametrize("k", [768, 1536, 7168])
def test_gfx938_dense_graph_replays(n, k):
    if _arch() != "gfx938":
        pytest.skip("requires gfx938 dense INT8")
    inputs = _dense_replay_inputs(n, k)
    for m in (1, 8, 16, 24, 32, 48):
        replay, verify = _capture_dense_replays(range(40, 55), m, *inputs)
        for step in range(_DENSE_REPLAYS):
            replay(step)
        verify()


@pytest.mark.parametrize("n", [304, 7168])
def test_gfx938_dense_split_concurrent_graphs(n):
    if _arch() != "gfx938":
        pytest.skip("requires gfx938 dense INT8")
    a, sums, packed, sa, sb = _dense_replay_inputs(n, 7168)
    schedules = [sid for sid, (_, _, splits) in GFX938_W8A8_DENSE_SCHEDULES.items() if splits > 1]
    first, check_first = _capture_dense_replays(schedules, 48, a, sums, packed, sa, sb)
    second, check_second = _capture_dense_replays(
        schedules, 48, a.roll(17, 0), sums.roll(17, 0), packed, sa, sb,
    )
    for step in range(_DENSE_REPLAYS):
        first(step)
        second(step)
    check_first()
    check_second()


@pytest.mark.parametrize(
    "m,n,k,splits",
    [
        (m, n, 7168 if m <= 80 else 768, 7 if m <= 48 else 1)
        for n in (280, 304, 352) for m in (4, 48, 64, 80, 128, 256)
    ] + [
        (32, 2048, 7168, 8), (48, 2048, 7168, 8), (32, 3072, 7168, 8),
        (48, 7168, 16384, 4), (48, 36864, 7168, 1),
    ],
)
def test_gfx938_dense_auto_layer_graph(m, n, k, splits):
    if _arch() != "gfx938":
        pytest.skip("requires gfx938 dense INT8")
    # Generate INT8 directly to bound peak memory for the largest GLM weights.
    gen = torch.Generator(device="cuda").manual_seed(938)
    a = torch.randint(-128, 128, (m, k), device="cuda", dtype=torch.int8, generator=gen)
    w = torch.randint(-128, 128, (n, k), device="cuda", dtype=torch.int8, generator=gen)
    sa = torch.rand((m, 1), device="cuda", generator=gen) * 0.01
    sb = torch.rand(n, device="cuda", generator=gen) * 0.01
    sources = (a.clone(), a.flip(0))
    acc, ref = _dense_reference(a, w, sa, sb)
    flipped = acc.flip(0)
    refs = [(acc, ref), (flipped, (flipped.float() * (sa * sb)).bfloat16())]
    layer = HummingLayer(
        n, k, {"dtype": "int8", "scale_dtype": "float32"}, {"dtype": "int8"}, torch_dtype=torch.bfloat16,
    ).cuda()
    layer.load_from_tensors({"weight": _pack_canonical_u8(w), "weight_scale": sb.view(n, 1)})
    layer.transform()
    assert layer.weight.shape == (k // 64, (n + 31) // 32, 2, 64, 4)
    storage = torch.empty(m * n + 64, device="cuda", dtype=torch.bfloat16)
    out = storage[32:-32].view(m, n)
    words = ((n + 31) // 32) * 32 * m * splits
    workspace = torch.empty(words, device="cuda", dtype=torch.int32) if splits > 1 else None
    flat = layer.weight.view(-1, k // 4)

    def run_auto():
        return hip_w8a8_gemm(
            a, flat, sa, sb.view(1, n), outputs=out, weight_format="mmac_n32", schedule_id=0,
            workspace=workspace,
        )

    def run_layer():
        return layer(a, input_scale=sa, outputs=out, workspace=workspace)

    for run in (run_auto, run_layer):
        _check_dense_graph(run, a, sources, refs, storage, out, workspace, splits)
    with pytest.raises(ValueError, match="logical N"):
        hip_w8a8_gemm(a, layer.weight, sa, sb[:-32])


def test_dense_compiled_tail_and_workspace():
    schedule = 54 if _arch() == "gfx938" else 55
    m, n, k = 6, 280, 768
    a, sa, w, sb = _make_quant_tensors((m, k), (n, k), torch.int8, torch.int8)
    packed = pack_w8a8_n32(w)
    workspace = ensure_w8a8_workspace(a.device)
    assert workspace is not None
    assert ensure_w8a8_workspace(a.device).data_ptr() == workspace.data_ptr()
    with torch.cuda.stream(torch.cuda.Stream()):
        other = ensure_w8a8_workspace(a.device)
        assert other is not None and other.data_ptr() != workspace.data_ptr()

    def run(x, packed_weight, sx, sw, scratch):
        return hip_w8a8_gemm(x, packed_weight, sx, sw, workspace=scratch, schedule_id=schedule)

    compiled = torch.compile(run, backend="eager", fullgraph=True)
    result = compiled(a, packed, sa, sb.view(n, 1), workspace)
    assert result.shape == (m, n)
    _assert_dense_bits(result, _dense_reference(a, w, sa[:, None], sb)[1])


def test_gfx938_dense_graph_mixed_workspace_layouts():
    if _arch() != "gfx938":
        pytest.skip("requires gfx938 dense INT8")
    m, k = 24, 832  # Unequal partitions, including odd K64 drains.
    a, sa, w, sb = _make_quant_tensors((m, k), (1536, k), torch.int8, torch.int8)
    sa = sa[:, None]
    weights = {n: pack_w8a8_n32(w[:n]) for n in (280, 1536)}
    jobs = [
        (sid, n, torch.empty((m, n), device="cuda", dtype=torch.bfloat16))
        for sid, n in ((48, 280), (53, 280), (50, 1536), (49, 1536), (47, 280), (54, 1536))
    ]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def run():
        for sid, n, out in jobs:
            hip_w8a8_gemm(a, weights[n], sa, sb[:n], outputs=out, schedule_id=sid)

    with torch.cuda.stream(stream):
        run()
        workspace = ensure_w8a8_workspace(a.device)
        assert workspace is not None
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
        for _ in range(3):
            a.random_(-128, 128)
            workspace.fill_(123456789)
            graph.replay()
            _, ref = _dense_reference(a, w, sa, sb)
            for _, n, out in jobs:
                _assert_dense_bits(out, ref[:, :n])


@pytest.mark.parametrize(
    "sid,splits,m,n,capacity_mib", [(53, 4, 64, 9216, 16), (53, 4, 64, 16384, 16), (50, 8, 48, 12288, 32)],
)
def test_dense_graph_private_stream_reserve(monkeypatch, sid, splits, m, n, capacity_mib):
    from humming.ops import hip_w8a8 as w8

    monkeypatch.setattr(w8, "_stream_workspaces", {})
    monkeypatch.setattr(w8, "_device_reserves", {})
    monkeypatch.setattr(w8, "_retired_workspaces", [])
    k = 512
    a, sa, w, sb = _make_quant_tensors((m, k), (n, k), torch.int8, torch.int8)
    packed = pack_w8a8_n32(w)
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    sa = sa[:, None]
    index = torch.cuda.current_device()
    warm_stream = torch.cuda.current_stream().cuda_stream
    initial = w8._device_reserves[index]
    initial_stream_ws = w8._stream_workspaces[index, warm_stream]
    assert initial.nbytes == 16 * 1024**2
    required = w8a8_workspace_bytes(m, n, sid)
    hip_w8a8_gemm(a, packed, sa, sb, outputs=out, schedule_id=sid)
    reserve = w8._device_reserves[index]
    assert reserve.nbytes == capacity_mib * 1024**2 >= required > 4 * 1024**2
    if capacity_mib > 16:
        # Replaced stream workspace stays alive for any already-captured graphs;
        # unclaimed device reserve does not need permanent retention.
        assert any(buf is initial_stream_ws for buf in w8._retired_workspaces)
        assert all(buf is not initial for buf in w8._retired_workspaces)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        capture_stream = torch.cuda.current_stream().cuda_stream
        hip_w8a8_gemm(a, packed, sa, sb, outputs=out, schedule_id=sid, workspace=None)
    assert capture_stream != warm_stream
    assert w8._stream_workspaces[index, capture_stream] is reserve
    assert index not in w8._device_reserves
    # Another warmup must replenish the spare even on a stream cache hit.
    assert ensure_w8a8_workspace(a.device, required) is w8._stream_workspaces[index, warm_stream]
    assert w8._device_reserves[index].nbytes >= required
    assert w8._device_reserves[index].data_ptr() != reserve.data_ptr()
    for _ in range(2):
        a.random_(-128, 128)
        out.fill_(float("nan"))
        reserve.fill_(123456789)
        graph.replay()
        acc, ref = _dense_reference(a, w, sa, sb)
        _assert_dense_bits(out, ref)
        # Schedule 42 gives the same BF16 output but leaves all partials untouched.
        _assert_dense_partials(reserve[:required // 4], splits, acc)
        assert (reserve[required // 4:] == 123456789).all().item()


@pytest.mark.parametrize("sid", [47, 48, 53, 54, 55, 56])
def test_dense_graph_workspace_fallback(monkeypatch, sid):
    if _arch() != "gfx938" and sid in (48, 54):
        pytest.skip("requires gfx938 dense INT8")
    from humming.ops import hip_w8a8 as w8

    a, sa, w, sb = _make_quant_tensors((6, 768), (280, 768), torch.int8, torch.int8)
    packed = pack_w8a8_n32(w)
    out = torch.empty((6, 280), device="cuda", dtype=torch.bfloat16)
    scratch = torch.full((4,), -13, device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="workspace bytes"):
        hip_w8a8_gemm(a, packed, sa, sb, outputs=out, workspace=scratch, schedule_id=sid)
    hip_w8a8_gemm(a, packed, sa, sb, outputs=out, schedule_id=42)
    monkeypatch.setattr(w8, "_stream_workspaces", {})
    monkeypatch.setattr(w8, "_device_reserves", {})
    for workspace in (None, scratch):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            assert ensure_w8a8_workspace(a.device) is None
            hip_w8a8_gemm(a, packed, sa, sb, outputs=out, workspace=workspace, schedule_id=sid)
        out.fill_(float("nan"))
        graph.replay()
        _assert_dense_bits(out, _dense_reference(a, w, sa[:, None], sb)[1])
        assert (scratch == -13).all().item()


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
        # Exercise non-integral FP8 inputs and nonuniform scales in both
        # pipelines, including a two-stage FP32 reduction.
        for sid in (42, 47, 51, 55):
            out = hip_w8a8_gemm(qa, qw, sa, sb, weight_dtype=dt_b, schedule_id=sid)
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


_W8_FORMATS = (
    (torch.int8, torch.int8),
    (torch.float8_e4m3fn, torch.float8_e4m3fn),
    (torch.float8_e5m2, torch.float8_e4m3fn),
    (torch.float8_e4m3fn, torch.float8_e5m2),
    (torch.float8_e5m2, torch.float8_e5m2),
)
_W8_SPLITS = {47: 4, 48: 7, 49: 7, 50: 8, 53: 4, 54: 8, 55: 2, 56: 2}


def _exact_operands(fmt, shape_a, shape_b, seed=123):
    if fmt and _arch() != "gfx938":
        pytest.skip("native FP8 requires gfx938")
    gen = torch.Generator(device="cuda").manual_seed(seed)
    # These signed integers are exactly representable even in E5M2. Bound
    # all partial sums so a float GEMM is an exact reference in any K order.
    limit = 3 if fmt else (15 if shape_a[-1] > 1024 else 31)
    assert shape_a[-1] * limit**2 * 9 < 2**24

    def operand(shape, dtype):
        values = torch.randint(-limit, limit + 1, shape, device="cuda", generator=gen)
        scale = torch.randint(1, 4, shape[:-1], device="cuda", generator=gen).float() / 64
        return values.float().to(dtype), scale

    dtype_a, dtype_b = _W8_FORMATS[fmt]
    a, sa = operand(shape_a, dtype_a)
    w, sb = operand(shape_b, dtype_b)
    return a, sa, w, sb


def _guarded_output(shape, dtype, guard=32):
    rows, n = shape
    storage = torch.full((rows * n + 2 * guard,), -1000, dtype=dtype, device="cuda")
    return storage, storage[guard:-guard].view(rows, n)


def _assert_output(storage, out, expected):
    guard = (storage.numel() - out.numel()) // 2
    assert (storage[:guard] == -1000).all().item()
    assert (storage[-guard:] == -1000).all().item()
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


def _decode_ids(fmt, dtype, m):
    if m > 48:
        if fmt >= 2:
            return (42, 51)
        return (41, 42, 51, 53, 56) if dtype == torch.bfloat16 else (42, 51, 53)
    if fmt >= 2:
        return (42, 44, 47, 51, 55)
    if dtype == torch.float16:
        return (41, 42, 44, 46, 47, 51, 53, 55, 56)
    if fmt == 1:
        return (41, 42, 43, 44, 46, 47, 48, 50, 51, 52, 53, 55, 56)
    if _arch() == "gfx936":
        return (41, 42, 43, 44, 46, 47, 50, 51, 52, 53, 55, 56)
    return range(40, 57)


def _check_split_slots(workspace, splits, a, w, sentinel):
    m, k = a.shape
    n = w.size(0)
    panels = workspace.view(-1, splits, 2, 4, m, 4)
    partials = panels.permute(1, 4, 0, 3, 5, 2).reshape(splits, m, -1)
    for split in range(splits):
        start = (split * (k // 64) // splits) * 64
        end = ((split + 1) * (k // 64) // splits) * 64
        if start == end:
            assert (partials[split, :, :n] == 0).all().item()
        else:
            expected = a[:, start:end].float() @ w[:, start:end].float().t()
            assert torch.equal(partials[split, :, :n].float(), expected)
    if sentinel is not None:
        assert (partials[:, :, n:] == sentinel).all().item()


@pytest.mark.parametrize("fmt", range(5))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "m,n,k",
    [
        (1, 8, 192), (9, 280, 64), (31, 304, 320), (48, 352, 832),
        (48, 384, 7168), (49, 280, 192), (64, 384, 704),
    ],
)
def test_dense_decode_tiers(fmt, dtype, m, n, k):
    a, sa, w, sb = _exact_operands(fmt, (m, k), (n, k))
    assert can_pack_w8a8_n32(w)
    packed = pack_w8a8_n32(w)
    assert torch.equal(packed.cpu(), pack_w8a8_n32(w.cpu()))
    expected = ((a.float() @ w.float().t()) * sa[:, None] * sb).to(dtype)
    storage, out = _guarded_output((m, n), dtype, guard=33 if m == 49 else 32)
    hip_w8a8_gemm(a, w, sa, sb, outputs=out, output_dtype=dtype)
    _assert_output(storage, out, expected)

    supported = _decode_ids(fmt, dtype, m)
    for sid in range(40, 57):
        kwargs = dict(outputs=out, output_dtype=dtype, weight_dtype=w.dtype, schedule_id=sid)
        if sid not in supported:
            with pytest.raises(ValueError, match=f"schedule {sid}"):
                hip_w8a8_gemm(a, packed, sa, sb, **kwargs)
            continue
        splits = _W8_SPLITS.get(sid, 1)
        words = m * ((n + 31) // 32) * 32 * splits if splits > 1 else 0
        assert w8a8_workspace_bytes(m, n, sid) == 4 * words
        acc_dtype = torch.float32 if fmt else torch.int32
        scratch = torch.full((words + 8,), -12345, device="cuda", dtype=acc_dtype)
        workspace = scratch[4:-4] if words else None
        out.fill_(float("nan"))
        hip_w8a8_gemm(a, packed, sa, sb, workspace=workspace, **kwargs)
        _assert_output(storage, out, expected)
        if words:
            _check_split_slots(workspace, splits, a, w, -12345)
            assert (scratch[:4] == -12345).all().item()
            assert (scratch[-4:] == -12345).all().item()


@pytest.mark.parametrize("fmt", range(5))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "m,n,k",
    [(49, 96, 64), (64, 160, 192), (65, 384, 320), (128, 1536, 256), (256, 6144, 192), (129, 280, 832)],
)
def test_dense_single_panel_prefill(fmt, dtype, m, n, k):
    a, sa, w, sb = _exact_operands(fmt, (m, k), (n, k))
    packed = pack_w8a8_n32(w)
    expected = ((a.float() @ w.float().t()) * sa[:, None] * sb).to(dtype)
    storage, out = _guarded_output((m, n), dtype, guard=33 if n == 160 else 32)
    for sid in (0, 57, 58):
        assert w8a8_workspace_bytes(m, n, sid) == 0
        out.fill_(float("nan"))
        hip_w8a8_gemm(
            a, packed, sa, sb, weight_dtype=w.dtype, outputs=out, output_dtype=dtype, schedule_id=sid,
        )
        _assert_output(storage, out, expected)
    if m > 64:
        with pytest.raises(ValueError, match="schedule 42"):
            hip_w8a8_gemm(a, packed, sa, sb, weight_dtype=w.dtype, output_dtype=dtype, schedule_id=42)


@pytest.mark.parametrize("fmt", range(5))
@pytest.mark.parametrize("n,count_dtype", [(96, torch.int32), (160, torch.int64)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_masked_odd_panels_graph(fmt, n, count_dtype, dtype):
    experts, cap, k = 4, 19, 192
    a, sa, w, sb = _exact_operands(fmt, (experts, cap, k), (experts, n, k))
    packed = pack_w8a8_n32(w)
    storage, out = _guarded_output((experts * cap, n), dtype)
    out = out.view(experts, cap, n)
    counts = torch.zeros(experts, device="cuda", dtype=count_dtype)

    def run(schedule=0):
        hip_w8a8_gemm(
            a, packed, sa, sb, expert_layout=counts, gemm_type="grouped_masked",
            outputs=out, output_dtype=dtype, weight_dtype=w.dtype, schedule_id=schedule,
        )

    if fmt >= 2:
        with pytest.raises(ValueError, match="schedule 4"):
            run(4)
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    # Keep both addresses fixed. A counts array has no E+1 sentinel.
    for step, lengths in enumerate(([3, 0, 17, 19], [0, 0, 0, 0], [20, 9, -1, 1], [1, 18, 0, 14])):
        counts.copy_(torch.tensor(lengths, dtype=count_dtype, device="cuda"))
        a.copy_(_exact_operands(fmt, a.shape, w.shape, seed=step)[0])
        storage.fill_(-1000)
        graph.replay()
        expected = torch.full_like(out, -1000)
        for expert, length in enumerate(lengths):
            live = min(cap, max(0, length))
            if live:
                acc = a[expert, :live].float() @ w[expert].float().t()
                expected[expert, :live] = (acc * sa[expert, :live, None] * sb[expert]).to(dtype)
        _assert_output(storage, out, expected)


@pytest.mark.parametrize("fmt", range(5))
@pytest.mark.parametrize("n,dtype", [(96, torch.bfloat16), (160, torch.float16)])
def test_contiguous_indexed_odd_panels(fmt, n, dtype):
    experts, m, k = 3, 23, 320
    a, sa, w, sb = _exact_operands(fmt, (m, k), (experts, n, k))
    packed = pack_w8a8_n32(w)
    refs = [
        ((a.float() @ b.float().t()) * sa[:, None] * scale).to(dtype)
        for b, scale in zip(w, sb, strict=True)
    ]
    storage, out = _guarded_output((m, n), dtype)
    offsets = torch.tensor([0, 3, 3, 21], device="cuda", dtype=torch.int64)
    args = dict(
        expert_layout=offsets, gemm_type="grouped_contiguous", outputs=out, weight_dtype=w.dtype,
        output_dtype=dtype,
    )
    hip_w8a8_gemm(a, packed, sa, sb, **args)
    expected = torch.full_like(out, -1000)
    expected[:3], expected[3:21] = refs[0][:3], refs[2][3:21]
    _assert_output(storage, out, expected)
    if fmt >= 2:
        with pytest.raises(ValueError, match="schedule 16"):
            hip_w8a8_gemm(a, packed, sa, sb, schedule_id=16, **args)

    # Nonstandard block size, partial last block, invalid expert, padding and
    # extra metadata after the logical length. Each valid destination is unique.
    storage, out = _guarded_output((m * 2, n), dtype)
    sorted_ids = [6, 0, 45, -1, 1, 3, 42, 99, 18, 21, 8, 22, 11, 12, 13, 15]
    args = dict(
        sorted_ids=torch.tensor(sorted_ids, dtype=torch.int32, device="cuda"),
        expert_ids=torch.tensor([2, 0, -1, 1], dtype=torch.int32, device="cuda"),
        num_tokens_padded=torch.tensor([12], dtype=torch.int32, device="cuda"),
        gemm_type="indexed", top_k=2, block_size=5, outputs=out, weight_dtype=w.dtype, output_dtype=dtype,
    )
    hip_w8a8_gemm(a, packed, sa, sb, **args)
    expected = torch.full_like(out, -1000)
    for expert, valid_ids in ((2, (6, 0, 45, 1)), (0, (3, 42, 18, 21))):
        for dest in valid_ids:
            expected[dest] = refs[expert][dest // 2]
    _assert_output(storage, out, expected)
    if fmt >= 2:
        with pytest.raises(ValueError, match="schedule 30"):
            hip_w8a8_gemm(a, packed, sa, sb, schedule_id=30, **args)


@pytest.mark.parametrize("fmt", [2, 3, 4])
def test_compact_schedule_identity(fmt):
    a, sa, w, sb = _exact_operands(fmt, (65, 192), (160, 192))
    packed = pack_w8a8_n32(w)
    for m, sid in ((16, 6), (16, 8), (65, 10), (65, 7), (16, 59), (16, 256 + 42)):
        with pytest.raises(ValueError, match=f"schedule {sid}"):
            hip_w8a8_gemm(a[:m], packed, sa[:m], sb, weight_dtype=w.dtype, schedule_id=sid)
    out = hip_w8a8_gemm(a[:16], packed, sa[:16], sb, weight_dtype=w.dtype, schedule_id=7)
    assert torch.equal(out, ((a[:16].float() @ w.float().t()) * sa[:16, None] * sb).bfloat16())


@pytest.mark.parametrize("fmt", [2, 3, 4])
def test_compact_aligned_schedules(fmt):
    m, n, k = 65, 256, 256
    a, sa, w, sb = _exact_operands(fmt, (m, k), (n, k))
    packed = pack_w8a8_n32(w)
    expected = ((a.float() @ w.float().t()) * sa[:, None] * sb).bfloat16()
    for rows, sid in ((32, 6), (65, 10)):
        out = hip_w8a8_gemm(a[:rows], packed, sa[:rows], sb, weight_dtype=w.dtype, schedule_id=sid)
        assert torch.equal(out, expected[:rows])

    counts = torch.tensor([m], dtype=torch.int32, device="cuda")
    offsets = torch.tensor([0, m], dtype=torch.int64, device="cuda")
    indexed = dict(
        sorted_ids=torch.arange(m, dtype=torch.int32, device="cuda"),
        expert_ids=torch.zeros(5, dtype=torch.int32, device="cuda"),
        num_tokens_padded=counts, block_size=16,
    )
    for mode, sid, metadata in (
        ("grouped_masked", 4, dict(expert_layout=counts)),
        ("grouped_contiguous", 16, dict(expert_layout=offsets)),
        ("indexed", 30, indexed),
    ):
        out = hip_w8a8_gemm(
            a, packed[None], sa, sb[None], weight_dtype=w.dtype, gemm_type=mode, schedule_id=sid, **metadata,
        )
        assert torch.equal(out, expected)


@pytest.mark.parametrize("fmt", range(5))
def test_dense_capture_contract(fmt, monkeypatch):
    a, sa, w, sb = _exact_operands(fmt, (48, 192), (280, 192))
    packed = pack_w8a8_n32(w)
    out = torch.empty((48, 280), dtype=torch.float16, device="cuda")
    words = w8a8_workspace_bytes(48, 280, 55) // 4
    scratch = torch.empty(words + 4, dtype=torch.int32, device="cuda")
    kwargs = dict(weight_dtype=w.dtype, output_dtype=out.dtype, schedule_id=55)
    with pytest.raises(ValueError, match="16-byte aligned"):
        hip_w8a8_gemm(a, packed, sa, sb, outputs=out, workspace=scratch[1:], **kwargs)
    # Check failure paths outside a real capture so an unexpected allocation
    # cannot invalidate the stream used by subsequent tests.
    half_scale = sb.half()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(ValueError, match="before graph capture"):
        pack_w8a8_n32(w)
    with pytest.raises(ValueError, match="prepacked"):
        hip_w8a8_gemm(a, w, sa, sb, outputs=out, **kwargs)
    with pytest.raises(ValueError, match="preallocated"):
        hip_w8a8_gemm(a, packed, sa, sb, **kwargs)
    with pytest.raises(ValueError, match="FP32 scales"):
        hip_w8a8_gemm(a, packed, sa, half_scale, outputs=out, **kwargs)
    if fmt >= 2:
        with pytest.raises(ValueError, match="workspace bytes"):
            hip_w8a8_gemm(a, packed, sa, sb, outputs=out, workspace=scratch[:4], **kwargs)


def test_dense_splitk_workspace_reuse_graph():
    # A -> B -> A -> Empty -> C. Snapshot the same storage after each call
    # so a later producer cannot conceal an incorrect or missing write.
    fp8 = _arch() == "gfx938"
    shapes = [(48, 280, 832, 0, 55), (64, 384, 320, int(fp8), 53), (31, 304, 192, 3 if fp8 else 0, 47)]
    operands = []
    for m, n, k, fmt, sid in shapes:
        a, sa, w, sb = _exact_operands(fmt, (m, k), (n, k), seed=sid)
        operands.append((a, sa, w, sb, pack_w8a8_n32(w)))
    words = max(w8a8_workspace_bytes(m, n, sid) for m, n, _, _, sid in shapes) // 4
    scratch = torch.full((words + 8,), -17, dtype=torch.int32, device="cuda")
    workspace = scratch[4:-4]
    jobs = []
    for index, empty, dtype in (
        (0, False, torch.bfloat16), (1, False, torch.float16), (0, False, torch.float16),
        (0, True, torch.bfloat16), (2, False, torch.bfloat16),
    ):
        a, sa, w, sb, packed = operands[index]
        m, n, _, _, sid = shapes[index]
        if empty:
            m = 0
        storage, out = _guarded_output((m, n), dtype)
        jobs.append((a[:m], sa[:m], w, sb, packed, sid, storage, out, torch.empty_like(workspace)))

    def run():
        for a, sa, w, sb, packed, sid, _, out, snapshot in jobs:
            hip_w8a8_gemm(
                a, packed, sa, sb, outputs=out, output_dtype=out.dtype, weight_dtype=w.dtype,
                schedule_id=sid, workspace=workspace,
            )
            snapshot.copy_(workspace)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for step in range(3):
        for (a, _, w, _, _), (_, _, _, fmt, sid) in zip(operands, shapes, strict=True):
            a.copy_(_exact_operands(fmt, a.shape, w.shape, seed=100 * step + sid + 1)[0])
        for *_, storage, _out, _snapshot in jobs:
            storage.fill_(-1000)
        scratch.fill_(-17)
        graph.replay()
        assert (scratch[:4] == -17).all().item() and (scratch[-4:] == -17).all().item()
        previous = torch.full_like(workspace, -17)
        for a, sa, w, sb, _, sid, storage, out, snapshot in jobs:
            used = w8a8_workspace_bytes(*out.shape, sid) // 4
            assert torch.equal(snapshot[used:], previous[used:])
            previous = snapshot
            if not used:
                assert out.numel() == 0 and (storage == -1000).all().item()
                continue
            expected = ((a.float() @ w.float().t()) * sa[:, None] * sb).to(out.dtype)
            _assert_output(storage, out, expected)
            partials = snapshot[:used]
            if a.dtype != torch.int8:
                partials = partials.view(torch.float32)
            _check_split_slots(partials, _W8_SPLITS[sid], a, w, sentinel=None)


def test_w8a8_safety_guards_raw_uint8_alignment_alias_and_legacy_ids():
    """Verify raw uint8 rejection, misaligned packing, implicit workspace/output aliasing, and legacy ID checks."""
    from humming.ops.hip_w8a8 import can_pack_w8a8_n32, ensure_w8a8_workspace, hip_w8a8_gemm, pack_w8a8_n32

    dev = torch.device("cuda")
    m, n, k = 16, 256, 512
    a = torch.randint(-32, 33, (m, k), dtype=torch.int8, device=dev)
    w_i8 = torch.randint(-32, 33, (n, k), dtype=torch.int8, device=dev)
    sa = torch.full((m,), 0.02, dtype=torch.float32, device=dev)
    sb = torch.full((n,), 0.02, dtype=torch.float32, device=dev)

    # Raw uint8 must be rejected (canonical offset-binary uses weight_format="humming" with int32)
    w_u8 = torch.full((n, k), 255, dtype=torch.uint8, device=dev)
    assert not can_pack_w8a8_n32(w_u8)
    with pytest.raises(ValueError, match="unsupported raw W8A8 weight dtype"):
        pack_w8a8_n32(w_u8)
    with pytest.raises(ValueError, match="unsupported raw W8A8 weight dtype"):
        hip_w8a8_gemm(a, w_u8, sa, sb, weight_format="raw")
    # Explicit weight_dtype contradicting raw weight.dtype must be rejected
    with pytest.raises(ValueError, match="weight_dtype .* must match"):
        hip_w8a8_gemm(a, w_i8, sa, sb, weight_format="raw", weight_dtype="uint8")

    # Misaligned 1-byte offset raw weight packs cleanly on both CPU and GPU
    for target_dev in (torch.device("cpu"), dev):
        buf = torch.empty(n * k + 1, dtype=torch.int8, device=target_dev)
        w_mis = buf[1:].view(n, k)
        w_mis.copy_(w_i8.to(target_dev))
        assert not can_pack_w8a8_n32(w_mis)
        wp_mis = pack_w8a8_n32(w_mis).to(dev)
        out_mis = hip_w8a8_gemm(a, wp_mis, sa, sb, schedule_id=42)
        ref = ((a.float() @ w_i8.float().t()) * sa[:, None] * sb).to(torch.bfloat16)
        torch.testing.assert_close(out_mis, ref, rtol=1e-2, atol=1e-2)

    wp = pack_w8a8_n32(w_i8)
    # Invalid legacy schedule ID (39) and out-of-range persistent_ctas must be rejected
    with pytest.raises(ValueError, match="unsupported W8A8 schedule 39"):
        hip_w8a8_gemm(a, wp, sa, sb, schedule_id=39)
    with pytest.raises(ValueError, match="persistent_ctas"):
        hip_w8a8_gemm(a, wp, sa, sb, persistent_ctas=70000)

    # Outputs aliasing inputs must raise ValueError
    out_alias_a = a.view(torch.bfloat16)
    with pytest.raises(ValueError, match="must not overlap"):
        hip_w8a8_gemm(a, wp, sa, sb, outputs=out_alias_a, schedule_id=42)

    # Implicit cached workspace aliasing outputs must raise ValueError for Split-K schedules
    ws_buf = ensure_w8a8_workspace(dev)
    out_alias_ws = ws_buf.view(torch.bfloat16)[: m * n].view(m, n)
    with pytest.raises(ValueError, match="workspace overlaps"):
        hip_w8a8_gemm(a, wp, sa, sb, outputs=out_alias_ws, schedule_id=47)

    # Grouped raw weight during HIP Graph capture must raise ValueError
    xm = torch.randint(-32, 33, (2, 16, 128), dtype=torch.int8, device=dev)
    wm_raw = torch.randint(-32, 33, (2, 40, 128), dtype=torch.int8, device=dev)
    sam = torch.full((2, 16), 0.02, dtype=torch.float32, device=dev)
    sbm = torch.full((2, 40), 0.02, dtype=torch.float32, device=dev)
    cnts = torch.tensor([8, 4], dtype=torch.int32, device=dev)
    out_m = torch.empty((2, 16, 40), dtype=torch.bfloat16, device=dev)
    g = torch.cuda.CUDAGraph()
    with pytest.raises(ValueError, match="grouped capture requires prepacked"):
        with torch.cuda.graph(g):
            hip_w8a8_gemm(xm, wm_raw, sam, sbm, expert_layout=cnts, gemm_type="grouped_masked", outputs=out_m)
