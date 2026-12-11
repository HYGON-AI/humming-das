import pytest
import torch
import torch.nn.functional as F

from humming.layer import HummingLayer
from humming.ops.hip_w4a16 import hip_w4a16_gemm, pack_w4a16_n32, pack_w4a16_scale

pytestmark = pytest.mark.skipif(
    not torch.version.hip
    or not torch.cuda.is_available()
    or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] not in ("gfx936", "gfx938"),
    reason="requires HCU gfx936 or gfx938",
)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    if af.numel() == 0 or (af.norm().item() == 0 and bf.norm().item() == 0):
        return 1.0
    return F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item()


def _make_w4a16_tensors(
    shape_a: tuple[int, ...],
    shape_b: tuple[int, ...],
    act_dtype: torch.dtype = torch.bfloat16,
    scale_dtype: torch.dtype | None = None,
    group_size: int = 32,
    seed: int = 17,
):
    device = torch.device("cuda")
    if scale_dtype is None:
        scale_dtype = act_dtype
    gen = torch.Generator(device=device).manual_seed(seed)
    xa = (torch.randn(shape_a, device=device, dtype=torch.float32, generator=gen) * 0.5).to(act_dtype).contiguous()

    *prefix, n, k = shape_b
    signed_i8 = torch.randint(-8, 8, (*prefix, n, k), device=device, dtype=torch.int16, generator=gen).to(torch.int8)
    u8_vals = (signed_i8.to(torch.int16) + 8).to(torch.uint8)
    packed_u8 = (u8_vals[..., 0::2] | (u8_vals[..., 1::2] << 4)).contiguous()
    packed_i32 = packed_u8.view(torch.int32)

    eff_gs = group_size if (0 < group_size < k) else k
    groups = k // eff_gs
    sb = (torch.rand((*prefix, n, groups), device=device, dtype=torch.float32, generator=gen) * 0.08 + 0.01).to(
        scale_dtype
    ).contiguous()
    w_deq = (signed_i8.float().unflatten(-1, (groups, eff_gs)) * sb.float().unsqueeze(-1)).reshape(*prefix, n, k)
    return xa, signed_i8, packed_u8, packed_i32, sb, w_deq


@pytest.mark.parametrize("act_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("group_size", [32, 64, 128, 0])
@pytest.mark.parametrize("m", [0, 1, 7, 33, 145])
def test_hip_w4a16_dense_schedules_formats_and_groups(m, group_size, act_dtype):
    n, k = 512, 256
    xa, signed_i8, packed_u8, packed_i32, sb, w_deq = _make_w4a16_tensors(
        (max(1, m), k), (n, k), act_dtype=act_dtype, group_size=group_size, seed=101 + m + group_size
    )
    if m == 0:
        xa0 = xa[:0]
        out = hip_w4a16_gemm(xa0, packed_i32, sb, group_size=group_size, gemm_type="dense")
        assert out.shape == (0, n) and out.dtype == act_dtype
        return

    ref = (xa.float() @ w_deq.t()).to(act_dtype)
    qw_n32 = pack_w4a16_n32(packed_i32)
    qsb = pack_w4a16_scale(sb, n=n, k=k, group_size=group_size, act_dtype=act_dtype)
    assert qw_n32.ndim == 4 and qw_n32.shape[-2:] == (64, 4)

    # Signed int8 [-8..7], packed uint8, canonical int32, and pre-packed N32 + FP32 scale
    for fmt_name, w_arg, s_arg in [
        ("raw", signed_i8, sb),
        ("raw", packed_u8, sb),
        ("humming", packed_i32, sb.float().contiguous()),
        ("mmac", qw_n32, qsb),
    ]:
        out = hip_w4a16_gemm(xa, w_arg, s_arg, group_size=group_size, gemm_type="dense", weight_format=fmt_name)
        assert _cosine(out, ref) > 0.9998

    if m in (7, 145) and group_size in (32, 0):
        for sid in (1, 2, 3, 4, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 19, 23):
            out_s = hip_w4a16_gemm(
                xa, qw_n32, qsb, group_size=group_size, gemm_type="dense", schedule_id=sid
            )
            assert _cosine(out_s, ref) > 0.9998, f"dense m={m} gs={group_size} sid={sid} failed"


def test_hip_w4a16_unaligned_fallback():
    m, n, k = 11, 72, 48
    xa, _, _, packed_i32, sb, w_deq = _make_w4a16_tensors((m, k), (n, k), group_size=16, seed=77)
    ref = (xa.float() @ w_deq.t()).to(xa.dtype)
    out = hip_w4a16_gemm(xa, packed_i32, sb, group_size=16, gemm_type="dense", weight_format="raw")
    torch.testing.assert_close(out, ref, rtol=1.5e-2, atol=1.5e-2)


@pytest.mark.parametrize(
    "experts,n,k,cap,group_size,counts_list",
    [
        (1, 256, 256, 64, 32, [19]),
        (7, 384, 2304, 128, 32, [3, 0, 17, 65, 0, 91, 8]),
        (8, 512, 256, 256, 32, [0, 1, 5, 17, 33, 64, 95, 140]),
        (37, 256, 128, 64, 64, [(i * 5) % 23 for i in range(37)]),
        (65, 256, 256, 32, 0, [(i * 3) % 19 for i in range(65)]),
    ],
)
def test_hip_w4a16_grouped_masked_arbitrary_experts_and_schedules(experts, n, k, cap, group_size, counts_list):
    xa, _, _, packed_i32, sb, w_deq = _make_w4a16_tensors(
        (experts, cap, k), (experts, n, k), group_size=group_size, seed=200 + experts
    )
    qw = pack_w4a16_n32(packed_i32)
    qsb = pack_w4a16_scale(sb, n=n, k=k, group_size=group_size, act_dtype=xa.dtype)
    assert qw.ndim == 5
    counts = torch.tensor(counts_list, dtype=torch.int32, device="cuda")

    scheds = (
        [0, 1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 19, 23]
        if experts == 8
        else [0, 4, 7, 8, 16]
    )
    for sid in scheds:
        out = hip_w4a16_gemm(
            xa, qw, qsb,
            group_size=group_size,
            expert_layout=counts,
            gemm_type="grouped_masked",
            valid_shape_m=sum(counts_list),
            schedule_id=sid,
        )
        for e, cnt in enumerate(counts_list):
            if cnt > 0:
                ref_e = (xa[e, :cnt].float() @ w_deq[e].t()).to(xa.dtype)
                assert _cosine(out[e, :cnt], ref_e) > 0.9998, f"masked E={experts} sid={sid} e={e}"


@pytest.mark.parametrize("offset_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("group_size", [32, 128, 0])
def test_hip_w4a16_grouped_contiguous_schedules(offset_dtype, group_size):
    experts, n, k = 8, 512, 256
    lens = [0, 5, 19, 64, 0, 131, 265, 37]
    offs = [0]
    for ln in lens:
        offs.append(offs[-1] + ln)
    total_valid = offs[-1]
    phys_rows = total_valid + 24
    xa, _, _, packed_i32, sb, w_deq = _make_w4a16_tensors(
        (phys_rows, k), (experts, n, k), group_size=group_size, seed=303 + group_size
    )
    qw = pack_w4a16_n32(packed_i32)
    qsb = pack_w4a16_scale(sb, n=n, k=k, group_size=group_size, act_dtype=xa.dtype)
    offsets = torch.tensor(offs, dtype=offset_dtype, device="cuda")

    ref = torch.zeros((total_valid, n), dtype=torch.bfloat16, device="cuda")
    for e in range(experts):
        s, ed = offs[e], offs[e + 1]
        if ed > s:
            ref[s:ed] = (xa[s:ed].float() @ w_deq[e].t()).bfloat16()

    for sid in (0, 1, 2, 3, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 19, 23):
        out = hip_w4a16_gemm(
            xa, qw, qsb,
            group_size=group_size,
            expert_layout=offsets,
            gemm_type="grouped_contiguous",
            valid_shape_m=total_valid,
            schedule_id=sid,
        )
        assert _cosine(out[:total_valid], ref) > 0.9998, f"contiguous gs={group_size} sid={sid} failed"


@pytest.mark.parametrize("block_size", [16, 32, 64, 128])
def test_hip_w4a16_indexed_and_cudagraph(block_size):
    experts, n, k = 8, 512, 256
    m_tok, top_k = 39, 2
    xa, _, _, packed_i32, sb, w_deq = _make_w4a16_tensors(
        (m_tok, k), (experts, n, k), group_size=32, seed=400 + block_size
    )
    qw = pack_w4a16_n32(packed_i32)
    qsb = pack_w4a16_scale(sb, n=n, k=k, group_size=32, act_dtype=xa.dtype)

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
            ref[dst] = (xa[t : t + 1].float() @ w_deq[e].t()).bfloat16().squeeze(0)

    out_buf = torch.zeros_like(ref)
    hip_w4a16_gemm(
        xa, qw, qsb,
        group_size=32,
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
        hip_w4a16_gemm(
            xa, qw, qsb,
            group_size=32,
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


@pytest.mark.parametrize("act_dtype,dt_name", [(torch.bfloat16, "bfloat16"), (torch.float16, "float16")])
@pytest.mark.parametrize("group_size", [32, 128, 0])
def test_hip_w4a16_humming_layer_end_to_end(act_dtype, dt_name, group_size):
    n, k, m = 512, 256, 48
    xa, _, _, packed_i32, sb, w_deq = _make_w4a16_tensors(
        (m, k), (n, k), act_dtype=act_dtype, group_size=group_size, seed=606 + group_size
    )
    w_cfg = {"dtype": "uint4", "scale_dtype": dt_name}
    if group_size > 0:
        w_cfg["group_size"] = group_size
    layer = HummingLayer(
        n, k,
        w_cfg,
        {"dtype": dt_name},
        torch_dtype=act_dtype,
    ).cuda()
    layer.load_from_tensors({"weight": packed_i32, "weight_scale": sb})
    layer.transform()
    assert layer.weight.ndim == 4 and layer.weight.shape[-2:] == (64, 4)
    out = layer(xa)
    ref = (xa.float() @ w_deq.t()).to(act_dtype)
    assert _cosine(out, ref) > 0.9998
