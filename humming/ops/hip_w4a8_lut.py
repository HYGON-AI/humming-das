"""HCU per-channel 4-codebook LUT W4A8 GEMM with wave64 N32 macro-panel layout."""

import torch
from torch._subclasses.fake_tensor import FakeTensor

from humming.jit.hip import device_arch, device_cu_count, launch
from humming.ops.utils import register_op
from humming.tune.hcu import hcu_heuristics_map
from humming.utils.math import ceil_div

V2_LUT_TABLES: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 6, 8, 12, -128, -1, -2, -3, -4, -6, -8, -12),
    (0, 2, 4, 6, 8, 12, 16, 24, -128, -2, -4, -6, -8, -12, -16, -24),
    (0, 4, 8, 12, 16, 24, 32, 48, -128, -4, -8, -12, -16, -24, -32, -48),
    (0, 8, 16, 24, 32, 48, 64, 96, 127, -8, -16, -24, -32, -48, -64, -96),
)

_LUT_MACRO_SCHEDULES = frozenset(
    {0, 1, 2, 3, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 22, 23, 60, 61, 62, 63, 64, 65}
)
_LUT_FORMATS = ("mmac_lut_n32", "mmac_lut_n32_linear")


def _validate_lut_n32_shape(experts: int, n: int, k: int, grouped: bool) -> None:
    if not 1 <= experts <= 65535 or n <= 0 or n % (32 if grouped else 8) or k <= 0 or k % 128:
        raise ValueError("W4A8 LUT requires N % 8 == 0 (N % 32 for MoE), K % 128 == 0 and 1..65535 experts")
    if k >= 131072:
        raise ValueError("W4A8 LUT K exceeds the safe INT32 accumulation range")
    if ceil_div(n, 32) * 32 * k // 2 > 2**31:
        raise ValueError("W4A8 LUT weights exceed the 2 GiB buffer range per expert")


def encode_w4a8_lut_v2(weight_int8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode per-channel INT8 weights into 4-codebook 4-bit LUT representation (qweight, lut_sel).

    Input shape: [E?, N, K] int8 with K % 128 == 0.
    Returns:
      qweight: uint8 [E?, N, K // 2] (low nibble = even K, high nibble = odd K)
      lut_sel: uint8 [E?, N, K // 128] (4 x 2-bit table IDs per byte)
    """
    if weight_int8.ndim not in (2, 3) or weight_int8.dtype != torch.int8 or not weight_int8.is_contiguous():
        raise ValueError("expected contiguous INT8 weights in [E?, N, K] order")
    prefix = weight_int8.shape[:-2]
    n, k = weight_int8.shape[-2:]
    if n <= 0 or k <= 0 or k % 128 != 0:
        raise ValueError("encode_w4a8_lut_v2 requires positive N and K % 128 == 0")

    if weight_int8.is_cuda and torch.version.hip is not None:
        qweight = torch.empty((*prefix, n, k // 2), dtype=torch.uint8, device=weight_int8.device)
        lut_sel = torch.empty((*prefix, n, k // 128), dtype=torch.uint8, device=weight_int8.device)
        bad = torch.zeros((1,), dtype=torch.int64, device=weight_int8.device)
        launch(
            "w4a8_lut_n32",
            "humming_encode_lut4_v2",
            "ppppq",
            weight_int8.device,
            weight_int8,
            qweight,
            lut_sel,
            bad,
            lut_sel.numel(),
        )
        bad_idx = int(bad.item())
        if bad_idx != 0:
            raise ValueError(
                f"weight group {bad_idx - 1} cannot be represented by the 4-codebook INT8 LUT"
            )
        return qweight, lut_sel

    # CPU reference encoder (exact same inverse LUT priority as device kernel)
    lut_t = torch.tensor(V2_LUT_TABLES, dtype=torch.int16)
    vals = weight_int8.to(torch.int16).reshape(-1, k // 32, 32)
    matches = vals[None, :, :, :, None] == lut_t[:, None, None, None, :]
    valid_elem = matches.any(dim=-1)
    valid_group = valid_elem.all(dim=-1)
    if not bool(valid_group.any(dim=0).all()):
        raise ValueError("weight contains a 32-element group unrepresentable by the 4-codebook INT8 LUT")
    table_ids = valid_group.to(torch.int64).argmax(dim=0)
    code_all = matches.to(torch.int64).argmax(dim=-1)
    gather_idx = table_ids[None, :, :, None].expand(1, -1, -1, 32)
    codes = code_all.gather(0, gather_idx).squeeze(0).reshape(*prefix, n, k // 2, 2).to(torch.uint8)
    qweight = (codes[..., 0] | (codes[..., 1] << 4)).contiguous()
    t4 = table_ids.reshape(*prefix, n, k // 128, 4).to(torch.uint8)
    lut_sel = (t4[..., 0] | (t4[..., 1] << 2) | (t4[..., 2] << 4) | (t4[..., 3] << 6)).contiguous()
    return qweight, lut_sel


def pack_w4a8_lut_n32(
    qweight: torch.Tensor,
    lut_sel: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack 4-codebook LUT (qweight, lut_sel) into unified wave64 N32 macro-panel or linear layout.

    Inputs:
      qweight: uint8 [E?, N, K // 2]
      lut_sel: uint8 [E?, N, K // 128]
    Returns:
      packed_weight: int32 [E?, K/256, N/512, 4, 16, 64, 4] (macro-panel)
                  or int32 [E?, K/64, ceil(N/32), 64, 4] (linear)
      packed_sel:    int32 [E?, K/256, N/512, 16, 16] (macro-panel)
                  or int32 [E?, ceil(K/256), ceil(N/32), 16] (linear)
    """
    if qweight.ndim not in (2, 3) or qweight.dtype != torch.uint8 or not qweight.is_contiguous():
        raise ValueError("expected contiguous uint8 qweight in [E?, N, K/2] order")
    if lut_sel.ndim != qweight.ndim or lut_sel.dtype != torch.uint8 or not lut_sel.is_contiguous():
        raise ValueError("expected contiguous uint8 lut_sel in [E?, N, K/128] order")
    if qweight.device != lut_sel.device:
        raise ValueError("qweight and lut_sel must be on the same device")

    prefix = qweight.shape[:-2]
    experts = qweight.size(0) if prefix else 1
    n, half_k = qweight.shape[-2:]
    k = half_k * 2
    _validate_lut_n32_shape(experts, n, k, bool(prefix))
    if lut_sel.shape != (*prefix, n, k // 128):
        raise ValueError("lut_sel shape must match [E?, N, K/128]")

    macro_panel = n % 512 == 0 and k % 256 == 0
    tiles = ceil_div(n, 32)
    k_panels = ceil_div(k, 256)

    if qweight.device.type == "cpu":
        # Pack codes into [E?, N, K/8] uint32 with low nibble = c[0..3], high nibble = c[4..7]
        q_pad = qweight
        s_pad = lut_sel
        if n % 32:
            pad_n = tiles * 32 - n
            q_pad = torch.nn.functional.pad(q_pad, (0, 0, 0, pad_n))
            s_pad = torch.nn.functional.pad(s_pad, (0, 0, 0, pad_n))
        # Reshape q_pad -> [..., tiles*32, K/8, 4] bytes; each 4 bytes -> 8 nibbles -> 1 uint32
        b = q_pad.to(torch.int64).view(*prefix, tiles * 32, k // 8, 4)
        c0 = b[..., 0] & 0xF
        c1 = (b[..., 0] >> 4) & 0xF
        c2 = b[..., 1] & 0xF
        c3 = (b[..., 1] >> 4) & 0xF
        c4 = b[..., 2] & 0xF
        c5 = (b[..., 2] >> 4) & 0xF
        c6 = b[..., 3] & 0xF
        c7 = (b[..., 3] >> 4) & 0xF
        words = (
            ((c4 << 4) | c0)
            | (((c5 << 4) | c1) << 8)
            | (((c6 << 4) | c2) << 16)
            | (((c7 << 4) | c3) << 24)
        ).to(torch.int32)
        p = len(prefix)
        # lane = g * 16 + r, col = nt * 32 + (r%4)*8 + (r//4)*2 + parity
        packed_w = (
            words.view(*prefix, tiles, 4, 4, 2, k // 64, 4, 2)
            .permute(*range(p), p + 4, p, p + 5, p + 2, p + 1, p + 3, p + 6)
            .contiguous()
            .view(*prefix, k // 64, tiles, 64, 4)
        )
        if macro_panel:
            packed_w = packed_w.view(*prefix, k // 256, 4, n // 512, 16, 64, 4)
            packed_w = packed_w.transpose(p + 1, p + 2).contiguous()

        # Pack selectors: pad K/128 to even count (k_panels * 2)
        if s_pad.size(-1) < k_panels * 2:
            s_pad = torch.nn.functional.pad(s_pad, (0, k_panels * 2 - s_pad.size(-1)))
        sb = s_pad.to(torch.int64).view(*prefix, tiles, 4, 4, 2, k_panels, 2)
        s16 = sb[..., 0] | (sb[..., 1] << 8)
        # Merge parity 0 (low 16b) and parity 1 (high 16b)
        s32 = (s16[..., 0, :] | (s16[..., 1, :] << 16)).to(torch.int32)
        # s32 shape: [*prefix, tiles, kg_c=4, j_id=4, k_panels] -> r = j_id * 4 + kg_c
        packed_s = (
            s32.permute(*range(p), p + 3, p, p + 2, p + 1)
            .contiguous()
            .view(*prefix, k_panels, tiles, 16)
        )
        if macro_panel:
            packed_s = packed_s.view(*prefix, k // 256, n // 512, 16, 16).contiguous()
        return packed_w, packed_s

    if not qweight.is_cuda or torch.version.hip is None:
        raise ValueError("pack_w4a8_lut_n32 requires CPU or HIP tensors")
    with torch.cuda.device(qweight.device):
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("pack W4A8 LUT weights before graph capture")

    if macro_panel:
        packed_w = torch.empty(
            (*prefix, k // 256, n // 512, 4, 16, 64, 4),
            dtype=torch.int32,
            device=qweight.device,
        )
        packed_s = torch.empty(
            (*prefix, k // 256, n // 512, 16, 16),
            dtype=torch.int32,
            device=qweight.device,
        )
        symbol = "humming_pack_w4a8_lut_n32"
    else:
        packed_w = torch.empty((*prefix, k // 64, tiles, 64, 4), dtype=torch.int32, device=qweight.device)
        packed_s = torch.empty((*prefix, k_panels, tiles, 16), dtype=torch.int32, device=qweight.device)
        symbol = "humming_pack_w4a8_lut_linear_n32"

    launch(
        "w4a8_lut_n32",
        symbol,
        "ppppiii",
        qweight.device,
        qweight,
        lut_sel,
        packed_w,
        packed_s,
        experts,
        n,
        k,
    )
    return packed_w, packed_s


def hip_w4a8_lut_gemm(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    lut_sel: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    expert_layout: torch.Tensor | None = None,
    gemm_type: str | None = None,
    sorted_ids: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
    num_tokens_padded: torch.Tensor | None = None,
    top_k: int = 1,
    block_size: int | None = None,
    outputs: torch.Tensor | None = None,
    output_dtype: torch.dtype = torch.bfloat16,
    weight_format: str = "mmac_lut_n32",
    valid_shape_m: int = 0,
    schedule_id: int = 0,
    persistent_ctas: int = 0,
) -> torch.Tensor:
    """Per-channel 4-codebook LUT W4A8 GEMM (Dense, Masked, Contiguous, Indexed).

    Expects packed `(weight, lut_sel)` from `pack_w4a8_lut_n32`, signed INT8 activations,
    FP32 per-token input scales, and FP32 per-output-channel weight scales.
    Outputs are bit-exact against exact INT32->FP32->BF16/FP16 INT8 reference.
    """
    if weight.ndim not in (4, 5, 6, 7):
        raise ValueError("expected packed N32 W4A8 LUT weight from pack_w4a8_lut_n32")
    if not weight.is_contiguous() or not lut_sel.is_contiguous():
        raise ValueError("expected contiguous packed W4A8 LUT weight and lut_sel")

    is_grouped_w = weight.ndim in (5, 7)
    prefix = (weight.size(0),) if is_grouped_w else ()
    macro_panel = weight.ndim in (6, 7)
    k = inputs.size(-1)
    if macro_panel:
        k_panels, n_panels, *tile = weight.shape[-6:]
        if tuple(tile) != (4, 16, 64, 4) or k_panels * 256 != k:
            raise ValueError("invalid W4A8 LUT macro-panel weight shape")
        if lut_sel.shape != (*prefix, k_panels, n_panels, 16, 16):
            raise ValueError("invalid W4A8 LUT macro-panel selector shape")
        logical_n = n_panels * 512
        weight_format = "mmac_lut_n32"
    else:
        chunks, tiles, lanes, words = weight.shape[-4:]
        if (lanes, words) != (64, 4) or chunks * 64 != k:
            raise ValueError("invalid W4A8 LUT linear N32 weight shape")
        if lut_sel.shape != (*prefix, ceil_div(k, 256), tiles, 16):
            raise ValueError("invalid W4A8 LUT linear N32 selector shape")
        logical_n = tiles * 32
        if not is_grouped_w:
            logical_n = weight_scale.numel()
            if logical_n <= 0 or logical_n % 8 or tiles * 32 != ceil_div(logical_n, 32) * 32:
                raise ValueError("invalid logical N for dense linear W4A8 LUT weights")
        weight_format = "mmac_lut_n32_linear"

    if weight_format not in _LUT_FORMATS:
        raise ValueError(f"unsupported W4A8 LUT weight format {weight_format!r}")
    if not isinstance(schedule_id, int) or schedule_id not in _LUT_MACRO_SCHEDULES:
        raise ValueError(f"unsupported W4A8 LUT schedule {schedule_id}")
    if not 0 <= persistent_ctas <= 65535:
        raise ValueError("persistent_ctas must fit an unsigned 16-bit integer")

    if torch.compiler.is_compiling() or isinstance(inputs, FakeTensor):
        if outputs is None:
            shape = (
                (inputs.size(0) * top_k, logical_n)
                if gemm_type == "indexed"
                else (*inputs.shape[:-1], logical_n)
            )
            outputs = inputs.new_empty(shape, dtype=output_dtype)
        torch.ops.humming.hip_w4a8_lut_out(
            inputs,
            weight,
            lut_sel,
            input_scale,
            weight_scale,
            outputs,
            expert_layout,
            gemm_type,
            sorted_ids,
            expert_ids,
            num_tokens_padded,
            top_k,
            block_size,
            weight_format,
            valid_shape_m,
            schedule_id,
            persistent_ctas,
        )
        return outputs

    if not inputs.is_cuda or torch.version.hip is None:
        raise ValueError("hip_w4a8_lut_gemm requires a HIP device")

    arch = device_arch(inputs.device)
    modes = ("dense", "grouped_masked", "grouped_contiguous", "indexed")
    if gemm_type is None:
        gemm_type = "grouped_masked" if expert_layout is not None else "dense"
    if gemm_type not in modes:
        raise ValueError(f"unknown routing mode {gemm_type!r}")

    masked = gemm_type == "grouped_masked"
    contiguous = gemm_type == "grouped_contiguous"
    indexed = gemm_type == "indexed"
    grouped = gemm_type != "dense"
    if grouped != is_grouped_w:
        raise ValueError("routing mode and weight expert dimension disagree")
    if top_k < 1 or (not indexed and top_k != 1):
        raise ValueError("top_k applies only to indexed routing")
    if inputs.dtype != torch.int8 or inputs.ndim not in (2, 3) or (inputs.ndim == 3 and not masked):
        raise ValueError("expected signed int8 inputs [M, K] or [E, capacity, K]")
    if weight.dtype != torch.int32 or lut_sel.dtype not in (torch.int32, torch.uint32):
        raise ValueError("expected int32 packed weight and int32/uint32 packed lut_sel")

    experts = prefix[0] if grouped else 1
    n = logical_n
    _validate_lut_n32_shape(experts, n, k, grouped)

    rows = inputs.numel() // k
    if masked and (rows % experts or (inputs.ndim == 3 and inputs.shape[0] != experts)):
        raise ValueError("masked inputs must have equal physical capacity per expert")
    if (masked or contiguous) != (expert_layout is not None):
        raise ValueError("unexpected presence of expert_layout")
    if expert_layout is not None:
        layout_size = experts + int(contiguous)
        if expert_layout.shape != (layout_size,) or expert_layout.dtype not in (torch.int32, torch.int64):
            raise ValueError("expected integer expert counts or contiguous CSR row offsets")

    routing = (sorted_ids, expert_ids, num_tokens_padded)
    if indexed:
        if any(t is None or t.dtype != torch.int32 for t in routing):
            raise ValueError("indexed routing requires three int32 metadata tensors")
        if sorted_ids.ndim != 1 or expert_ids.ndim != 1 or num_tokens_padded.numel() != 1:
            raise ValueError("invalid indexed metadata shape")
        if block_size is None:
            if expert_ids.numel() == 0 and sorted_ids.numel() == 0:
                block_size = 1
            elif expert_ids.numel() and sorted_ids.numel() % expert_ids.numel() == 0:
                block_size = sorted_ids.numel() // expert_ids.numel()
        if not block_size or block_size < 1 or block_size * expert_ids.numel() < sorted_ids.numel():
            raise ValueError("pass the routing block_size for overallocated metadata")
    elif any(t is not None for t in routing) or block_size is not None:
        raise ValueError("indexed metadata requires indexed routing")

    if input_scale is None or input_scale.dtype != torch.float32:
        raise ValueError("expected FP32 per-token input scales")
    if weight_scale is None or weight_scale.dtype != torch.float32:
        raise ValueError("expected FP32 per-channel weight scales")

    capacity = rows // experts if masked else rows
    row_shapes = {(rows,), (rows, 1)}
    if masked:
        row_shapes.update({(experts, capacity), (experts, capacity, 1)})
    channel_shape = (experts, n) if grouped else (n,)
    channel_shapes = {channel_shape, (*channel_shape, 1)}
    if not grouped:
        channel_shapes.add((1, n))
    if input_scale.shape not in row_shapes or weight_scale.shape not in channel_shapes:
        raise ValueError("expected one scale per physical input row and per expert output channel")
    if output_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("expected BF16 or FP16 output")

    shape = (rows * top_k, n) if indexed else (*inputs.shape[:-1], n)
    if outputs is None:
        outputs = torch.empty(shape, device=inputs.device, dtype=output_dtype)
    elif outputs.shape != shape or outputs.dtype != output_dtype:
        raise ValueError("invalid output shape or dtype")

    readonly = [inputs, weight, lut_sel, input_scale, weight_scale]
    if expert_layout is not None:
        readonly.append(expert_layout)
    readonly.extend(t for t in routing if t is not None)
    if any(t.device != inputs.device or not t.is_contiguous() for t in (*readonly, outputs)):
        raise ValueError("all tensors must be contiguous and on the same HIP device")

    if indexed:
        blocks = expert_ids.numel() if sorted_ids.numel() else 0
    else:
        blocks = 1
    sorted_capacity = sorted_ids.numel() if indexed else 0

    if capacity and blocks:
        if inputs.data_ptr() % 16:
            inputs = inputs.clone()
        if weight.data_ptr() % 16:
            weight = weight.clone()

        cus = device_cu_count(inputs.device)
        resolved_schedule = schedule_id
        resolved_ctas = persistent_ctas
        if macro_panel and not indexed and not resolved_schedule:
            policy = hcu_heuristics_map[arch]
            resolved_schedule, auto_ctas = policy.select_w4a8_lut_n32_schedule(
                gemm_type=gemm_type,
                experts=experts,
                n=n,
                k=k,
                rows=rows,
                valid_shape_m=valid_shape_m,
                cu_count=cus,
            )
            resolved_ctas = resolved_ctas or auto_ctas

        packed_mode = modes.index(gemm_type) | (int(resolved_schedule) << 4)
        if not indexed and resolved_ctas > 0:
            blocks = resolved_ctas

        launch(
            "w4a8_lut_n32",
            "humming_gemm_w4a8_lut_n32",
            "p" * 10 + "i" * 12,
            inputs.device,
            inputs,
            weight,
            lut_sel,
            input_scale,
            weight_scale,
            outputs,
            expert_layout,
            *routing,
            rows,
            experts,
            n,
            k,
            packed_mode,
            blocks,
            top_k,
            block_size or 1,
            sorted_capacity,
            int(output_dtype == torch.float16),
            int(expert_layout is not None and expert_layout.dtype == torch.int64),
            int(macro_panel),
        )
    return outputs


@register_op("humming::hip_w4a8_lut_out", mutates_args=["outputs"])
def _w4a8_lut_out(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    lut_sel: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    outputs: torch.Tensor,
    expert_layout: torch.Tensor | None,
    gemm_type: str | None,
    sorted_ids: torch.Tensor | None,
    expert_ids: torch.Tensor | None,
    num_tokens_padded: torch.Tensor | None,
    top_k: int,
    block_size: int | None,
    weight_format: str,
    valid_shape_m: int,
    schedule_id: int,
    persistent_ctas: int,
) -> None:
    hip_w4a8_lut_gemm(
        inputs,
        weight,
        lut_sel,
        input_scale,
        weight_scale,
        expert_layout=expert_layout,
        gemm_type=gemm_type,
        sorted_ids=sorted_ids,
        expert_ids=expert_ids,
        num_tokens_padded=num_tokens_padded,
        top_k=top_k,
        block_size=block_size,
        outputs=outputs,
        output_dtype=outputs.dtype,
        weight_format=weight_format,
        valid_shape_m=valid_shape_m,
        schedule_id=schedule_id,
        persistent_ctas=persistent_ctas,
    )
