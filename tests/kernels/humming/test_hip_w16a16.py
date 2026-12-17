# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Comprehensive correctness, determinism, and HIP Graph tests for pure W16A16 (BF16/FP16)."""

from __future__ import annotations

import pytest
import torch

from humming.jit.hip import TARGETS
from humming.ops.hip_w16a16 import (
    W16A16ScheduleId,
    can_pack_w16a16_n32,
    ensure_w16a16_workspace,
    hip_w16a16_gemm,
    pack_w16a16_n32,
    w16a16_workspace_bytes,
)


def _has_supported_hcu() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is None:
        return False
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.partition(":")[0]
    return arch in TARGETS


pytestmark = pytest.mark.skipif(not _has_supported_hcu(), reason="requires a supported HCU HIP device")


def _assert_close(actual: torch.Tensor, ref_f64: torch.Tensor, out_dtype: torch.dtype, k: int) -> None:
    assert actual.dtype == out_dtype
    ref = ref_f64.to(out_dtype).float() if out_dtype != torch.float32 else ref_f64.float()
    act = actual.float()
    if out_dtype == torch.float32:
        atol = 1e-3 * max(1.0, (k / 128.0) ** 0.5)
        rtol = 1e-3
    elif out_dtype == torch.float16:
        atol = 5e-2 * max(1.0, (k / 256.0) ** 0.5)
        rtol = 2e-2
    else:
        atol = 1e-1 * max(1.0, (k / 256.0) ** 0.5)
        rtol = 2.5e-2
    torch.testing.assert_close(act, ref, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(8, 32), (24, 64), (40, 96), (280, 128), (4, 40, 64)])
def test_pack_cpu_matches_gpu(dtype: torch.dtype, shape: tuple[int, ...]) -> None:
    torch.manual_seed(17)
    w_cpu = torch.randn(shape, dtype=dtype)
    assert can_pack_w16a16_n32(w_cpu)
    p_cpu = pack_w16a16_n32(w_cpu)
    p_gpu = pack_w16a16_n32(w_cpu.cuda())
    assert torch.equal(p_cpu, p_gpu.cpu())


@pytest.mark.parametrize("in_dtype", [torch.bfloat16, torch.float16])
def test_k32_basis_and_even_odd_columns(in_dtype: torch.dtype) -> None:
    """Verify every one of the 32 K positions and even/odd columns maps with zero error."""
    dev = torch.device("cuda")
    m, n, k = 16, 40, 64
    # Basis vectors along K: row i has a single 1.0 at K=i (and K=i+32)
    x = torch.zeros((m, k), dtype=in_dtype, device=dev)
    w = torch.zeros((n, k), dtype=in_dtype, device=dev)
    for ki in range(32):
        w[ki % n, ki] = float(ki + 1)
        w[(ki + 1) % n, ki + 32] = float(-(ki + 1))
    for mi in range(m):
        x[mi, mi] = 1.0
        x[mi, mi + 16] = 0.5
        x[mi, mi + 32] = 0.25
        x[mi, mi + 48] = -0.125
    wp = pack_w16a16_n32(w)
    ref = x.double() @ w.double().t()

    for sched in (
        W16A16ScheduleId.DENSE_N32_W1,
        W16A16ScheduleId.DENSE_N32_W4,
        W16A16ScheduleId.DENSE_N128,
        W16A16ScheduleId.DENSE_N32_W2_S2,
        W16A16ScheduleId.PREFILL_BM64_BN128_BK32,
        W16A16ScheduleId.PREFILL_BM128_BN128_BK64,
    ):
        out = hip_w16a16_gemm(
            x, wp, gemm_type="dense", logical_n=n, output_dtype=torch.float32, schedule_id=int(sched)
        )
        torch.testing.assert_close(out, ref.float(), atol=0.0, rtol=0.0)


@pytest.mark.parametrize("in_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "m,n,k,sched",
    [
        (1, 280, 256, W16A16ScheduleId.DENSE_N32_W1),
        (4, 304, 512, W16A16ScheduleId.DENSE_N32_W2),
        (16, 352, 512, W16A16ScheduleId.DENSE_N32_W4),
        (8, 384, 512, W16A16ScheduleId.DENSE_N32_W8),
        (12, 512, 256, W16A16ScheduleId.DENSE_N64_W1),
        (24, 520, 512, W16A16ScheduleId.DENSE_N64_W2),
        (33, 520, 512, W16A16ScheduleId.DENSE_N64_W4),
        (16, 280, 512, W16A16ScheduleId.DENSE_N32_W2_S2),
        (32, 304, 512, W16A16ScheduleId.DENSE_N32_W2_S4),
        (16, 280, 768, W16A16ScheduleId.DENSE_N32_W2_S7),
        (48, 352, 1024, W16A16ScheduleId.DENSE_N32_W2_S8),
        (48, 520, 512, W16A16ScheduleId.DENSE_N128),
        (32, 776, 512, W16A16ScheduleId.DENSE_N256),
        (64, 520, 512, W16A16ScheduleId.DENSE_N128_S2),
        (49, 520, 512, W16A16ScheduleId.DENSE_N128_S4),
        (48, 520, 1024, W16A16ScheduleId.DENSE_N128_S8),
    ],
)
def test_dense_decode_schedules_and_outputs(
    in_dtype: torch.dtype, out_dtype: torch.dtype, m: int, n: int, k: int, sched: W16A16ScheduleId
) -> None:
    torch.manual_seed(42 + int(sched))
    dev = torch.device("cuda")
    x = (torch.randn((m, k), device=dev, dtype=torch.float32) * 0.5).to(in_dtype)
    w = (torch.randn((n, k), device=dev, dtype=torch.float32) * 0.5).to(in_dtype)
    wp = pack_w16a16_n32(w)
    ref = x.double() @ w.double().t()

    # Surround output with Canary guard values to verify zero out-of-bounds writes
    buf = torch.full((m + 2, n), 123.5, dtype=out_dtype, device=dev)
    out_view = buf[1:-1]
    assert out_view.is_contiguous()
    out = hip_w16a16_gemm(
        x, wp, gemm_type="dense", logical_n=n, outputs=out_view, output_dtype=out_dtype, schedule_id=int(sched)
    )
    _assert_close(out, ref, out_dtype, k)
    assert torch.all(buf[0] == 123.5), "leading canary overwritten"
    assert torch.all(buf[-1] == 123.5), "trailing canary overwritten"

    # Bitwise determinism on repeated execution
    out2 = hip_w16a16_gemm(
        x, wp, gemm_type="dense", logical_n=n, output_dtype=out_dtype, schedule_id=int(sched)
    )
    assert torch.equal(out, out2)


@pytest.mark.parametrize("in_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "m,n,k,sched",
    [
        (65, 280, 96, W16A16ScheduleId.PREFILL_BM64_BN128_BK32),
        (129, 280, 96, W16A16ScheduleId.PREFILL_BM128_BN128_BK32),
        (135, 392, 128, W16A16ScheduleId.PREFILL_BM128_BN128_BK64),
        (140, 520, 96, W16A16ScheduleId.PREFILL_BM128_BN256_BK32_GN0),
        (140, 520, 96, W16A16ScheduleId.PREFILL_BM128_BN256_BK32_GN2),
        (140, 1032, 96, W16A16ScheduleId.PREFILL_BM128_BN256_BK32_GN4),
        (140, 520, 96, W16A16ScheduleId.PREFILL_BM128_BN256_BK32_NW8),
        (140, 520, 192, W16A16ScheduleId.PREFILL_BM128_BN256_BK64_NW8),
        (140, 520, 192, W16A16ScheduleId.PREFILL_BM128_BN512_BK64_NW8_GN0),
        (140, 1032, 192, W16A16ScheduleId.PREFILL_BM128_BN512_BK64_NW8_GN2),
        (129, 280, 128, W16A16ScheduleId.DENSE_N32_W2_S8),
        (129, 280, 128, W16A16ScheduleId.DENSE_N128_S4),
        (129, 392, 128, W16A16ScheduleId.DENSE_N128_S8),
    ],
)
def test_dense_prefill_schedules(
    in_dtype: torch.dtype, out_dtype: torch.dtype, m: int, n: int, k: int, sched: W16A16ScheduleId
) -> None:
    torch.manual_seed(101 + int(sched))
    dev = torch.device("cuda")
    x = (torch.randn((m, k), device=dev, dtype=torch.float32) * 0.4).to(in_dtype)
    w = (torch.randn((n, k), device=dev, dtype=torch.float32) * 0.4).to(in_dtype)
    wp = pack_w16a16_n32(w)
    ref = x.double() @ w.double().t()
    out = hip_w16a16_gemm(
        x, wp, gemm_type="dense", logical_n=n, output_dtype=out_dtype, schedule_id=int(sched)
    )
    _assert_close(out, ref, out_dtype, k)


@pytest.mark.parametrize("in_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("mode", ["batched", "grouped_strided"])
@pytest.mark.parametrize("m,sched", [(8, W16A16ScheduleId.DENSE_N32_W4), (24, W16A16ScheduleId.DENSE_N128_S2), (130, W16A16ScheduleId.PREFILL_BM128_BN128_BK64)])
def test_batched_and_grouped_strided(
    in_dtype: torch.dtype, mode: str, m: int, sched: W16A16ScheduleId
) -> None:
    torch.manual_seed(202 + m)
    dev = torch.device("cuda")
    groups, n, k = 6, 280, 128
    w = (torch.randn((groups, n, k), device=dev) * 0.4).to(in_dtype)
    wp = pack_w16a16_n32(w)
    if mode == "batched":
        x = (torch.randn((groups, m, k), device=dev) * 0.4).to(in_dtype)
        ref = torch.bmm(x.double(), w.double().transpose(-2, -1))
    else:
        x = (torch.randn((m, groups, k), device=dev) * 0.4).to(in_dtype)
        ref = torch.einsum("mgk,gnk->mgn", x.double(), w.double())

    out = hip_w16a16_gemm(
        x, wp, gemm_type=mode, logical_n=n, output_dtype=in_dtype, schedule_id=int(sched)
    )
    _assert_close(out, ref, in_dtype, k)


@pytest.mark.parametrize("in_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("layout_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "sched",
    [
        W16A16ScheduleId.SLIDER_BM16_BN128_BK32,
        W16A16ScheduleId.SLIDER_BM32_BN128_BK32,
        W16A16ScheduleId.SLIDER_BM64_BN128_BK32,
        W16A16ScheduleId.SLIDER_BM16_BN256_BK32,
        W16A16ScheduleId.SLIDER_BM32_BN256_BK32,
        W16A16ScheduleId.SLIDER_BM128_BN256_BK32,
        W16A16ScheduleId.SLIDER_ADAPT,
        W16A16ScheduleId.PREFILL_BM128_BN128_BK64,
    ],
)
def test_grouped_masked_and_contiguous_skew_and_canary(
    in_dtype: torch.dtype, layout_dtype: torch.dtype, sched: W16A16ScheduleId
) -> None:
    torch.manual_seed(303 + int(sched))
    dev = torch.device("cuda")
    # Include >64 experts path as well on adapt/prefill
    experts = 70 if sched == W16A16ScheduleId.SLIDER_ADAPT else 12
    cap, n, k = 40, 280, 128
    counts_list = [0] * experts
    counts_list[0] = 35  # hot first expert
    counts_list[experts // 2] = 1
    counts_list[-1] = 17  # hot last expert
    counts = torch.tensor(counts_list, dtype=layout_dtype, device=dev)

    w = (torch.randn((experts, n, k), device=dev) * 0.35).to(in_dtype)
    wp = pack_w16a16_n32(w)
    x_m = (torch.randn((experts, cap, k), device=dev) * 0.35).to(in_dtype)
    canary = 77.25
    out_m = torch.full((experts, cap, n), canary, dtype=in_dtype, device=dev)
    hip_w16a16_gemm(
        x_m, wp, gemm_type="grouped_masked", expert_layout=counts, logical_n=n,
        outputs=out_m, output_dtype=in_dtype, schedule_id=int(sched),
    )
    for e, lv in enumerate(counts_list):
        if lv > 0:
            ref = x_m[e, :lv].double() @ w[e].double().t()
            _assert_close(out_m[e, :lv], ref, in_dtype, k)
        if lv < cap:
            assert torch.all(out_m[e, lv:] == canary), f"canary overwritten for expert {e}"

    # Contiguous with empty experts and non-aligned offsets
    offs_list = [0]
    for lv in counts_list:
        offs_list.append(offs_list[-1] + lv)
    total = offs_list[-1]
    offs = torch.tensor(offs_list, dtype=layout_dtype, device=dev)
    x_c = (torch.randn((total, k), device=dev) * 0.35).to(in_dtype)
    out_c = hip_w16a16_gemm(
        x_c, wp, gemm_type="grouped_contiguous", expert_layout=offs, logical_n=n,
        output_dtype=in_dtype, schedule_id=int(sched),
    )
    for e in range(experts):
        s, ed = offs_list[e], offs_list[e + 1]
        if ed > s:
            ref = x_c[s:ed].double() @ w[e].double().t()
            _assert_close(out_c[s:ed], ref, in_dtype, k)


@pytest.mark.parametrize("in_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("block_size", [16, 32, 64, 128, 24])
def test_indexed_moe_all_blocks_and_padding(in_dtype: torch.dtype, block_size: int) -> None:
    torch.manual_seed(404 + block_size)
    dev = torch.device("cuda")
    num_tokens, top_k, experts, n, k = 37, 2, 8, 280, 96
    x = (torch.randn((num_tokens, k), device=dev) * 0.4).to(in_dtype)
    w = (torch.randn((experts, n, k), device=dev) * 0.4).to(in_dtype)
    wp = pack_w16a16_n32(w)

    # Build padded MoE routing blocks including invalid expert (-1) and sentinel dst
    assign = torch.randint(0, experts, (num_tokens * top_k,))
    sorted_chunks, expert_list = [], []
    for e in range(experts):
        idxs = torch.nonzero(assign == e, as_tuple=False).flatten().tolist()
        for off in range(0, len(idxs), block_size):
            chunk = idxs[off : off + block_size]
            chunk += [num_tokens * top_k] * (block_size - len(chunk))
            sorted_chunks.extend(chunk)
            expert_list.append(e)
    # Add an extra padded block with invalid expert id
    sorted_chunks.extend([num_tokens * top_k] * block_size)
    expert_list.append(-1)

    sorted_ids = torch.tensor(sorted_chunks, dtype=torch.int32, device=dev)
    expert_ids = torch.tensor(expert_list, dtype=torch.int32, device=dev)
    num_padded = torch.tensor([len(sorted_chunks)], dtype=torch.int32, device=dev)
    sched = int(W16A16ScheduleId.INDEXED_SLIDER_BN128) if block_size in (16, 32, 64, 128) else 0
    out = hip_w16a16_gemm(
        x, wp, gemm_type="indexed", sorted_ids=sorted_ids, expert_ids=expert_ids,
        num_tokens_padded=num_padded, top_k=top_k, block_size=block_size,
        logical_n=n, output_dtype=in_dtype, schedule_id=sched,
    )
    for dst in range(num_tokens * top_k):
        e = int(assign[dst].item())
        src = dst // top_k
        ref = x[src : src + 1].double() @ w[e].double().t()
        _assert_close(out[dst : dst + 1], ref, in_dtype, k)


def test_hip_graph_same_address_replay_and_splitk_reuse() -> None:
    """Verify Graph multi-replay (different data & counts), and Split-K A->B->A->Empty->C reuse."""
    torch.manual_seed(505)
    dev = torch.device("cuda")
    m, n, k = 16, 280, 512
    ws = ensure_w16a16_workspace(dev, 16 * 1024 * 1024)
    assert ws is not None

    w1 = (torch.randn((n, k), device=dev) * 0.4).to(torch.bfloat16)
    w2 = (torch.randn((n, k), device=dev) * 0.4).to(torch.bfloat16)
    wp1, wp2 = pack_w16a16_n32(w1), pack_w16a16_n32(w2)
    x = (torch.randn((m, k), device=dev) * 0.4).to(torch.bfloat16)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)

    # Heterogeneous Split-K reuse sequence: A -> B -> A -> Empty -> C
    r_a1 = hip_w16a16_gemm(x, wp1, logical_n=n, schedule_id=int(W16A16ScheduleId.DENSE_N32_W2_S4), workspace=ws)
    r_b = hip_w16a16_gemm(x, wp2, logical_n=n, schedule_id=int(W16A16ScheduleId.DENSE_N128_S4), workspace=ws)
    r_a2 = hip_w16a16_gemm(x, wp1, logical_n=n, schedule_id=int(W16A16ScheduleId.DENSE_N32_W2_S4), workspace=ws)
    assert torch.equal(r_a1, r_a2)
    _assert_close(r_b, x.double() @ w2.double().t(), torch.bfloat16, k)
    empty_x = x[:0]
    r_empty = hip_w16a16_gemm(empty_x, wp1, logical_n=n, schedule_id=int(W16A16ScheduleId.DENSE_N32_W2_S4), workspace=ws)
    assert r_empty.shape == (0, n)
    r_c = hip_w16a16_gemm(x, wp2, logical_n=n, schedule_id=int(W16A16ScheduleId.DENSE_N32_W2_S2), workspace=ws)
    _assert_close(r_c, x.double() @ w2.double().t(), torch.bfloat16, k)

    # HIP Graph capture & multi-replay with changing activation data at same address
    for _ in range(3):
        hip_w16a16_gemm(x, wp1, logical_n=n, outputs=out, schedule_id=int(W16A16ScheduleId.DENSE_N32_W2_S4))
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        hip_w16a16_gemm(x, wp1, logical_n=n, outputs=out, schedule_id=int(W16A16ScheduleId.DENSE_N32_W2_S4))
    for step in range(3):
        x.copy_((torch.randn((m, k), device=dev) * (0.2 * (step + 1))).to(torch.bfloat16))
        g.replay()
        torch.cuda.synchronize()
        _assert_close(out, x.double() @ w1.double().t(), torch.bfloat16, k)

    # Masked MoE Graph capture & multi-replay with dynamic counts (including all-empty!)
    experts, cap = 8, 32
    wm = (torch.randn((experts, n, k), device=dev) * 0.3).to(torch.bfloat16)
    wmp = pack_w16a16_n32(wm)
    xm = (torch.randn((experts, cap, k), device=dev) * 0.3).to(torch.bfloat16)
    cnt = torch.tensor([4, 0, 12, 0, 1, 20, 0, 8], dtype=torch.int32, device=dev)
    outm = torch.zeros((experts, cap, n), dtype=torch.bfloat16, device=dev)
    hip_w16a16_gemm(xm, wmp, gemm_type="grouped_masked", expert_layout=cnt, logical_n=n, outputs=outm, schedule_id=int(W16A16ScheduleId.SLIDER_ADAPT))
    torch.cuda.synchronize()
    gm = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gm):
        hip_w16a16_gemm(xm, wmp, gemm_type="grouped_masked", expert_layout=cnt, logical_n=n, outputs=outm, schedule_id=int(W16A16ScheduleId.SLIDER_ADAPT))
    for new_counts in ([0, 0, 0, 0, 0, 0, 0, 0], [32, 1, 0, 17, 0, 0, 5, 2]):
        outm.fill_(99.5)
        cnt.copy_(torch.tensor(new_counts, dtype=torch.int32, device=dev))
        gm.replay()
        torch.cuda.synchronize()
        for e, lv in enumerate(new_counts):
            if lv > 0:
                _assert_close(outm[e, :lv], xm[e, :lv].double() @ wm[e].double().t(), torch.bfloat16, k)
            if lv < cap:
                assert torch.all(outm[e, lv:] == 99.5)


def test_raw_fallback_and_illegal_arguments() -> None:
    dev = torch.device("cuda")
    # Unaligned raw dense & batched hit clean reference fallback
    x = torch.randn((5, 34), dtype=torch.bfloat16, device=dev)
    w = torch.randn((11, 34), dtype=torch.bfloat16, device=dev)
    out = hip_w16a16_gemm(x, w, gemm_type="dense", weight_format="raw")
    _assert_close(out, x.double() @ w.double().t(), torch.bfloat16, 34)

    # Explicit illegal schedule must raise ValueError, never silently mis-execute
    x_ok = torch.randn((8, 96), dtype=torch.bfloat16, device=dev)
    w_ok = pack_w16a16_n32(torch.randn((64, 96), dtype=torch.bfloat16, device=dev))
    with pytest.raises(ValueError, match="K divisible by 64"):
        hip_w16a16_gemm(x_ok, w_ok, logical_n=64, schedule_id=int(W16A16ScheduleId.PREFILL_BM128_BN128_BK64))
    with pytest.raises(ValueError, match="unknown W16A16 schedule_id"):
        hip_w16a16_gemm(x_ok, w_ok, logical_n=64, schedule_id=99)
    # Insufficient explicit workspace must raise ValueError
    tiny_ws = torch.empty(16, dtype=torch.float32, device=dev)
    with pytest.raises(ValueError, match="workspace bytes"):
        hip_w16a16_gemm(x_ok, w_ok, logical_n=64, schedule_id=int(W16A16ScheduleId.DENSE_N32_W2_S4), workspace=tiny_ws)
    assert w16a16_workspace_bytes(16, 280, int(W16A16ScheduleId.DENSE_N32_W2_S4)) == 9 * 32 * 16 * 4 * 4
    with pytest.raises(ValueError, match="unknown W16A16 schedule_id"):
        w16a16_workspace_bytes(16, 280, 99)

    # M=0 with invalid schedule_id must still raise ValueError (no silent success)
    with pytest.raises(ValueError, match="unknown W16A16 schedule_id"):
        hip_w16a16_gemm(x_ok[:0], w_ok, logical_n=64, schedule_id=99)

    # Outputs aliasing inputs must raise ValueError
    x_sq = torch.randn((64, 64), dtype=torch.bfloat16, device=dev)
    w_sq = pack_w16a16_n32(torch.randn((64, 64), dtype=torch.bfloat16, device=dev))
    with pytest.raises(ValueError, match="must not overlap"):
        hip_w16a16_gemm(x_sq, w_sq, outputs=x_sq, schedule_id=int(W16A16ScheduleId.DENSE_N32_W4))

    # Indexed mode must reject prefill schedule IDs upfront
    w_idx = pack_w16a16_n32(torch.randn((2, 64, 64), dtype=torch.bfloat16, device=dev))
    s_ids = torch.arange(16, dtype=torch.int32, device=dev)
    e_ids = torch.zeros(1, dtype=torch.int32, device=dev)
    n_pad = torch.tensor([16], dtype=torch.int32, device=dev)
    with pytest.raises(ValueError, match="does not support routing mode 'indexed'"):
        hip_w16a16_gemm(
            x_sq[:16], w_idx, sorted_ids=s_ids, expert_ids=e_ids, num_tokens_padded=n_pad,
            schedule_id=int(W16A16ScheduleId.PREFILL_BM64_BN128_BK32),
        )


def test_w16a16_multig_workspace_growth_concurrent_graphs_and_faketensor() -> None:
    """Cover >16 MiB eager workspace growth, concurrent HIP graphs, FakeTensor, and multi-G Split-K."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    torch.manual_seed(606)
    dev = torch.device("cuda")

    # Multi-G x Multi-M-tile x VGPR Split-K (S=8) + LDS-A Split-K (S=8) with non-32 N and multi-stage K
    for mode in ("batched", "grouped_strided"):
        g, m, n, k = 3, 129, 280, 1056
        w = (torch.randn((g, n, k), device=dev) * 0.25).to(torch.bfloat16)
        wp = pack_w16a16_n32(w)
        if mode == "batched":
            x = (torch.randn((g, m, k), device=dev) * 0.25).to(torch.bfloat16)
            ref = torch.bmm(x.double(), w.double().transpose(-2, -1))
        else:
            x = (torch.randn((m, g, k), device=dev) * 0.25).to(torch.bfloat16)
            ref = torch.einsum("mgk,gnk->mgn", x.double(), w.double())
        for sched in (W16A16ScheduleId.DENSE_N32_W2_S8, W16A16ScheduleId.DENSE_N128_S8):
            out = hip_w16a16_gemm(x, wp, gemm_type=mode, logical_n=n, schedule_id=int(sched))
            _assert_close(out, ref, torch.bfloat16, k)

    # Explicit Split-K requiring > 16 MiB (32 MiB) grows automatically in eager mode
    m_big, n_big, k_big = 512, 2048, 256
    assert w16a16_workspace_bytes(m_big, n_big, int(W16A16ScheduleId.DENSE_N128_S8)) == 32 * 1024 * 1024
    x_big = (torch.randn((m_big, k_big), device=dev) * 0.25).to(torch.bfloat16)
    w_big = (torch.randn((n_big, k_big), device=dev) * 0.25).to(torch.bfloat16)
    wp_big = pack_w16a16_n32(w_big)
    out_big = hip_w16a16_gemm(x_big, wp_big, schedule_id=int(W16A16ScheduleId.DENSE_N128_S8))
    _assert_close(out_big, x_big.double() @ w_big.double().t(), torch.bfloat16, k_big)

    # grouped_strided with large G and small M=1 must succeed
    g_many, k_many, n_many = 512, 2048, 32
    x_st = (torch.randn((1, g_many, k_many), device=dev) * 0.2).to(torch.bfloat16)
    w_st = (torch.randn((g_many, n_many, k_many), device=dev) * 0.2).to(torch.bfloat16)
    out_st = hip_w16a16_gemm(x_st, pack_w16a16_n32(w_st), gemm_type="grouped_strided", schedule_id=int(W16A16ScheduleId.DENSE_N32_W4))
    _assert_close(out_st, torch.einsum("mgk,gnk->mgn", x_st.double(), w_st.double()), torch.bfloat16, k_many)

    # Two concurrent HIP graphs with distinct private workspaces replayed on separate streams
    m_g, n_g, k_g = 32, 384, 512
    ws_req = w16a16_workspace_bytes(m_g, n_g, int(W16A16ScheduleId.DENSE_N32_W2_S8))
    ws_a = torch.empty(ws_req // 4, dtype=torch.float32, device=dev)
    ws_b = torch.empty(ws_req // 4, dtype=torch.float32, device=dev)
    xa = (torch.randn((m_g, k_g), device=dev) * 0.3).to(torch.bfloat16)
    xb = (torch.randn((m_g, k_g), device=dev) * 0.3).to(torch.bfloat16)
    wa = (torch.randn((n_g, k_g), device=dev) * 0.3).to(torch.bfloat16)
    wb = (torch.randn((n_g, k_g), device=dev) * 0.3).to(torch.bfloat16)
    wpa, wpb = pack_w16a16_n32(wa), pack_w16a16_n32(wb)
    oa = torch.empty((m_g, n_g), dtype=torch.bfloat16, device=dev)
    ob = torch.empty((m_g, n_g), dtype=torch.bfloat16, device=dev)
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    g1, g2 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1, stream=s1):
        hip_w16a16_gemm(xa, wpa, outputs=oa, schedule_id=int(W16A16ScheduleId.DENSE_N32_W2_S8), workspace=ws_a)
    with torch.cuda.graph(g2, stream=s2):
        hip_w16a16_gemm(xb, wpb, outputs=ob, schedule_id=int(W16A16ScheduleId.DENSE_N32_W2_S8), workspace=ws_b)
    for _ in range(4):
        with torch.cuda.stream(s1):
            g1.replay()
        with torch.cuda.stream(s2):
            g2.replay()
    torch.cuda.synchronize()
    _assert_close(oa, xa.double() @ wa.double().t(), torch.bfloat16, k_g)
    _assert_close(ob, xb.double() @ wb.double().t(), torch.bfloat16, k_g)

    # P0-3: FakeTensor with omitted gemm_type infers indexed shape (M * top_k, N) identically to eager
    with FakeTensorMode():
        fx = torch.empty((16, 64), dtype=torch.bfloat16, device="cuda")
        fw = torch.empty((2, 2, 1, 2, 64, 4), dtype=torch.int32, device="cuda")
        fs = torch.empty((32,), dtype=torch.int32, device="cuda")
        fe = torch.empty((2,), dtype=torch.int32, device="cuda")
        fp = torch.empty((1,), dtype=torch.int32, device="cuda")
        fy = hip_w16a16_gemm(fx, fw, sorted_ids=fs, expert_ids=fe, num_tokens_padded=fp, top_k=2)
        assert tuple(fy.shape) == (32, 32)
