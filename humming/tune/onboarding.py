# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Model Onboarding, Parallelism & Shape Inference, Activation Audit, Consolidation, and Reporting.

Implements the unified 3-step Model-Oriented Auto-Tune workflow:
1. ``build_model_plan`` (``humming-tune plan``): parses HuggingFace ``config.json`` + P/D parallelism
   expressions, generates 3-tier M-grids & synthetic/trace-reconciled ``workloads.jsonl``, runs
   Gate 1 capability checks, Gate 2 Roofline share estimation, and 6-Dim Intermediate Activation Audit.
2. ``consolidate_config`` (``humming-tune consolidate`` / ``run --plan``): safely consolidates tuned
   exact points into clean M-intervals, folds optional ``--skew-config`` into inline ``variants.skew``,
   supports ``--kind model|patch``, and emits ``run_manifest.json`` + Deployment Guide Card.
3. ``render_integration_report`` (``humming-tune report``): generates the 8-section Markdown
   Integration Report with the Dual-Column ``Integration Action x Policy Action`` decision matrix.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import datetime
import json
import math
import os
from pathlib import Path
import re
from typing import Any
import uuid

from humming.tune.hcu_config import (
    SCHEMA_VERSION,
    SCHEDULE_VERSION,
    ConfigValidationError,
    _compile_config_dict,
    assess_operator_capability,
    compute_config_id,
    compute_kernel_fingerprints,
    format_env_instructions,
    load_config_file,
    load_manifest,
    make_shape_key,
    parse_model_selector,
    parse_shape_key,
    resolve_model_selector,
    resolve_schedule_id,
    target_key,
    validate_alias_pattern,
    validate_config,
    validate_schedule_entry,
)
from humming.tune.hcu_registry import (
    ADAPTER_REGISTRY,
    FAMILY_REGISTRY,
    TARGET_REGISTRY,
)
from humming.tune.recorder import merge_trace_dir, parse_point_key

PLAN_SCHEMA_VERSION = 1

ACTIVATION_CLASSIFICATIONS = frozenset({
    "FAST_PATH_HIT",
    "FALLBACK_RISK",
    "FUSION_OPPORTUNITY",
    "ACTIVATION_GAP",
    "FUSED_ELSEWHERE",
})
ACTIVATION_CHAIN_ESCALATE_SHARE_PCT = 12.0
ACTIVATION_BW_ESCALATE_MAX_PCT = 55.0
ACTIVATION_BW_ROOFLINE_STOP_PCT = 75.0

_POWERS_OF_TWO_DECODE = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
_GENERAL_DECODE_EXTRAS = (12, 24, 48, 96, 192)
_PREFILL_ANCHORS = (128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536)


@dataclass(slots=True)
class PhaseParallelSpec:
    """Parsed P (prefill) or D (decode) parallelism and token-volume specification."""

    phase: str  # "prefill" | "decode"
    raw: str
    dp: int = 1
    tp: int = 1
    ep: int = 1
    pp: int = 1
    cp: int = 1
    moe_tp: int = 1
    tokens: list[int] = field(default_factory=list)
    scope: str = "per-dp"  # "per-dp" | "global"
    scope_explicit: bool = False
    label: str = ""


def _parse_int_list_or_range(val: str) -> list[int]:
    """Parse ``16384``, ``1,2,4,8``, or ``1..128`` (power-of-two + endpoint ladder)."""
    out: set[int] = set()
    for part in val.split(","):
        p = part.strip()
        if not p:
            continue
        if ".." in p:
            lo_s, hi_s = p.split("..", 1)
            lo = max(1, int(lo_s))
            hi = max(lo, int(hi_s))
            out.add(lo)
            out.add(hi)
            cur = 1 << (lo - 1).bit_length() if lo > 1 else 1
            if cur < lo:
                cur <<= 1
            while cur <= hi:
                out.add(cur)
                cur <<= 1
        else:
            out.add(max(1, int(p)))
    return sorted(out)


def parse_phase_specs(raw: str | None, phase: str) -> list[PhaseParallelSpec]:
    """Parse one or more ``;``-separated parallelism expressions for ``prefill`` or ``decode``.

    Examples:
    - ``"dp8 ep8 chunk=16384 scope=per-dp"``
    - ``"dp4 tp4 ep16 bs=1..128 scope=global; dp8 tp4 ep32 bs=1..128"``
    """
    if not raw or not raw.strip():
        default_toks = [2048, 8192, 16384] if phase == "prefill" else [1, 2, 4, 8, 16, 32, 64, 128]
        return [
            PhaseParallelSpec(
                phase=phase,
                raw="default",
                dp=1,
                tp=1,
                ep=1,
                tokens=default_toks,
                scope="per-dp",
                scope_explicit=True,
                label=f"{phase}_tp1_ep1",
            )
        ]

    specs: list[PhaseParallelSpec] = []
    for idx, clause in enumerate(raw.split(";")):
        text = clause.strip()
        if not text:
            continue
        dp = 1
        tp = 1
        ep = 1
        pp = 1
        cp = 1
        moe_tp = 1
        moe_tp_set = False
        tokens: list[int] = []
        scope = "per-dp"
        scope_explicit = False
        saw_bs = False
        saw_chunk = False

        for tok in re.split(r"[\s]+", text):
            if not tok:
                continue
            low = tok.lower()
            m_kv = re.match(r"^([a-z_]+)=(.+)$", low)
            if m_kv:
                k_name, v_str = m_kv.group(1), m_kv.group(2)
                if k_name == "dp":
                    dp = max(1, int(v_str))
                elif k_name == "tp":
                    tp = max(1, int(v_str))
                elif k_name == "ep":
                    ep = max(1, int(v_str))
                elif k_name == "pp":
                    pp = max(1, int(v_str))
                elif k_name == "cp":
                    cp = max(1, int(v_str))
                elif k_name in ("moe_tp", "etp"):
                    moe_tp = max(1, int(v_str))
                    moe_tp_set = True
                elif k_name in ("chunk", "tokens", "seq", "m"):
                    tokens.extend(_parse_int_list_or_range(v_str))
                    saw_chunk = True
                elif k_name in ("bs", "batch", "batch_size"):
                    tokens.extend(_parse_int_list_or_range(v_str))
                    saw_bs = True
                elif k_name == "scope":
                    if v_str not in ("per-dp", "global", "per_dp"):
                        raise ConfigValidationError(f"invalid scope={v_str!r} in {text!r} (expected per-dp or global)")
                    scope = "per-dp" if v_str in ("per-dp", "per_dp") else "global"
                    scope_explicit = True
                else:
                    raise ConfigValidationError(f"unrecognized key {k_name!r} in {phase} parallelism spec {text!r}")
                continue

            m_short = re.match(r"^(dp|tp|ep|pp|cp|etp|moe_tp|chunk|bs)(\d+(?:\.\.\d+)?)$", low)
            if m_short:
                prefix_k, val_s = m_short.group(1), m_short.group(2)
                if prefix_k == "dp":
                    dp = max(1, int(val_s))
                elif prefix_k == "tp":
                    tp = max(1, int(val_s))
                elif prefix_k == "ep":
                    ep = max(1, int(val_s))
                elif prefix_k == "pp":
                    pp = max(1, int(val_s))
                elif prefix_k == "cp":
                    cp = max(1, int(val_s))
                elif prefix_k in ("etp", "moe_tp"):
                    moe_tp = max(1, int(val_s))
                    moe_tp_set = True
                elif prefix_k == "chunk":
                    tokens.extend(_parse_int_list_or_range(val_s))
                    saw_chunk = True
                elif prefix_k == "bs":
                    tokens.extend(_parse_int_list_or_range(val_s))
                    saw_bs = True
                continue
            raise ConfigValidationError(f"unrecognized token {tok!r} in {phase} parallelism spec {text!r}")

        if not tokens:
            tokens = [16384] if phase == "prefill" else [1, 2, 4, 8, 16, 32, 64, 128]
        elif saw_chunk and not saw_bs and not scope_explicit:
            # Prefill chunk size defaults provisionally to per-dp, while keeping scope_explicit=False
            # so dp > 1 surfaces an explicit scope ambiguity until confirmed.
            scope = "per-dp"

        if not moe_tp_set:
            moe_tp = 1 if ep > 1 else tp

        label = f"{phase}_{idx}_dp{dp}_tp{tp}_ep{ep}"
        specs.append(
            PhaseParallelSpec(
                phase=phase,
                raw=text,
                dp=dp,
                tp=tp,
                ep=ep,
                pp=pp,
                cp=cp,
                moe_tp=moe_tp,
                tokens=sorted(set(tokens)),
                scope=scope,
                scope_explicit=scope_explicit,
                label=label,
            )
        )
    return specs


def expand_dense_m_grid(user_per_dp_tokens: list[int], phase: str, tier: str = "standard") -> list[int]:
    """Expand user token anchors into a 3-tier M-grid (compact/core, standard/general, exhaustive/extended)."""
    norm_tier = {
        "core": "compact",
        "compact": "compact",
        "general": "standard",
        "standard": "standard",
        "extended": "exhaustive",
        "exhaustive": "exhaustive",
    }.get(str(tier).strip().lower(), "standard")

    pts: set[int] = {max(1, int(t)) for t in user_per_dp_tokens}
    max_u = max(pts) if pts else (16384 if phase == "prefill" else 128)
    if norm_tier == "compact":
        if phase == "decode":
            for p in _POWERS_OF_TWO_DECODE:
                if p <= max_u:
                    pts.add(p)
        else:
            for a in _PREFILL_ANCHORS:
                if 128 <= a <= max_u:
                    pts.add(a)
        return sorted(pts)

    if phase == "decode":
        upper = max(max_u, 128) if norm_tier == "standard" else max(max_u * 2, 256)
        for p in _POWERS_OF_TWO_DECODE:
            if p <= upper:
                pts.add(p)
        for e in _GENERAL_DECODE_EXTRAS:
            if e <= upper:
                pts.add(e)
        if norm_tier == "exhaustive":
            for b in (3, 6, 17, 33, 49, 65, 129):
                if b <= upper:
                    pts.add(b)
    else:
        upper = max(max_u, min(max_u * 2, 16384)) if norm_tier == "standard" else max(max_u * 2, 32768)
        lower = 128 if norm_tier == "standard" else 64
        for a in _PREFILL_ANCHORS:
            if lower <= a <= upper:
                pts.add(a)
        if norm_tier == "exhaustive":
            for b in (64, 96, 384, 768, 1536, 3072, 6144, 12288, 24576):
                if b <= upper:
                    pts.add(b)
    return sorted(pts)


def _compile_regex_list(patterns: list[Any]) -> list[re.Pattern[str]]:
    compiled: list[re.Pattern[str]] = []
    for raw in patterns:
        if not isinstance(raw, str) or not raw.strip():
            continue
        s = raw.strip()
        if s.startswith("re:"):
            compiled.append(re.compile(s[3:]))
        else:
            compiled.append(re.compile(rf"(?:^|\.){re.escape(s)}$"))
    return compiled


def _resolve_module_family(
    sample_names: list[str],
    *,
    quant_cfg: dict[str, Any] | None,
    torch_dtype: str,
    arch: str,
    override_family: str = "",
    override_group_size: int | None = None,
    override_evidence: str = "USER_CONFIRMED",
) -> tuple[str, int, bool, str]:
    """Resolve ``(family, group_size, is_ignored_or_bf16, evidence)`` for a projection's HF module path(s).

    Preserves declared quantization semantics faithfully (never silently rewriting FP8 to INT8 on gfx936
    so capability gates accurately report UNSUPPORTED / required conversion).
    """
    del arch
    if override_family:
        gs = int(override_group_size) if override_group_size is not None else 0
        return override_family, gs, override_family == "w16a16", override_evidence
    if not quant_cfg or not isinstance(quant_cfg, dict):
        return "w16a16", 0, True, "DECLARED"

    ignore_pats = _compile_regex_list(list(quant_cfg.get("ignore") or quant_cfg.get("modules_to_not_convert") or []))
    for sname in sample_names:
        if any(p.search(sname) for p in ignore_pats):
            return "w16a16", 0, True, "DECLARED"

    q_method = str(quant_cfg.get("quant_method") or "").strip().lower()
    if q_method == "compressed-tensors":
        cgroups = quant_cfg.get("config_groups") or {}
        for _, gobj in cgroups.items():
            if not isinstance(gobj, dict):
                continue
            t_pats = _compile_regex_list(list(gobj.get("targets") or []))
            matched = any(p.search(sname) for sname in sample_names for p in t_pats)
            if not matched and list(gobj.get("targets") or []) == ["Linear"]:
                matched = True
            if matched:
                w_obj = gobj.get("weights") or {}
                a_obj = gobj.get("input_activations") or {}
                w_bits = int(w_obj.get("num_bits") or 16)
                w_type = str(w_obj.get("type") or "int").lower()
                w_gs = int(w_obj.get("group_size") or 0)
                a_bits = int(a_obj.get("num_bits") or 16) if isinstance(a_obj, dict) and a_obj else 16
                a_type = str(a_obj.get("type") or "").lower() if isinstance(a_obj, dict) and a_obj else ""
                if w_bits == 4 and a_bits == 8:
                    return "w4a8_int8", w_gs, False, "DECLARED"
                if w_bits == 8 and a_bits == 8:
                    if "float" in w_type or "fp8" in w_type or "float" in a_type:
                        return "w8a8_fp8", w_gs, False, "DECLARED"
                    return "w8a8_int8", w_gs, False, "DECLARED"
                if w_bits == 4 and a_bits >= 16:
                    return "w4a16_bf16", w_gs, False, "DECLARED"
        return "w16a16", 0, True, "DECLARED"

    if q_method in ("fp8", "fbgemm_fp8"):
        return "w8a8_fp8", 0, False, "DECLARED"
    if q_method in ("gptq", "awq", "autoround"):
        bits = int(quant_cfg.get("bits") or quant_cfg.get("w_bit") or 4)
        gs = int(quant_cfg.get("group_size") or quant_cfg.get("q_group_size") or 128)
        if bits == 4:
            return "w4a16_bf16", max(0, gs), False, "DECLARED"
        if bits == 8:
            return "w8a8_int8", 0, False, "DECLARED"
    if q_method in ("w8a8", "int8", "smoothquant"):
        return "w8a8_int8", 0, False, "DECLARED"
    if q_method in ("w4a8",):
        return "w4a8_int8", 0, False, "DECLARED"

    del torch_dtype
    return "w16a16", 0, True, "ASSUMED"


def audit_intermediate_activation(
    *,
    role: str,
    act_fn: str,
    clamp_limit: float | None,
    downstream_family: str,
    inter_dim: int,
    experts_local: int,
    is_moe: bool,
    routing_mode: str,
    out_dtype: str,
    sample_r_valid: int,
    sample_capacity: int,
) -> dict[str, Any]:
    """6-Dimension Static Intermediate Activation Audit aligned with ``hip_input.py`` & ``silu_quant.cu``."""
    act_norm = act_fn.strip().lower()
    is_silu_family = act_norm in ("silu", "swiglu", "swish")
    has_clamp = clamp_limit is not None and clamp_limit > 0
    density = 1.0
    if is_moe and routing_mode == "grouped_masked" and experts_local > 0 and sample_capacity > 0:
        density = min(1.0, float(sample_r_valid) / float(experts_local * sample_capacity))

    notes: list[str] = []
    if downstream_family in ("w4a8_int8", "w8a8_int8"):
        if is_silu_family and out_dtype in ("bfloat16", "float16"):
            classification = "FAST_PATH_HIT"
            kernel = "silu_quant.cu::humming_silu_mul_token_i8"
            notes.append("Presumed dynamic per-token quant without Hadamard/scatter fusion (verify runtime launcher)")
            if has_clamp:
                notes.append(f"Symmetric clamp L={clamp_limit:g} supported natively by _parse_fast_silu_mul")
            if inter_dim % 16 != 0:
                notes.append(f"intermediate_size={inter_dim} not 16-aligned; scalar tail active in silu_quant.cu")
            if is_moe and routing_mode == "grouped_masked" and density < 0.15:
                notes.append(
                    f"Low masked token density ({density * 100:.1f}%); monitor padded buffer allocation vs R_valid={sample_r_valid}"
                )
        else:
            classification = "ACTIVATION_GAP"
            kernel = "process_input_jit_fallback"
            notes.append(
                f"act={act_norm} -> {downstream_family} lacks dedicated hand-tuned silu_quant fast path"
            )
    elif downstream_family == "w8a8_fp8":
        if is_silu_family:
            classification = "FALLBACK_RISK"
            kernel = "ProcessInputKernel(float8e4m3, dynamic_token)"
            notes.append(
                "FP8 dynamic_token SwiGLU uses JIT ProcessInputKernel rather than silu_quant.cu; "
                "benchmark useful bandwidth share if MoE chain latency is critical"
            )
            if inter_dim > 8192:
                notes.append(f"intermediate_size={inter_dim} > 8192 triggers 2-pass CollectAbsmax+Quantize")
        else:
            classification = "ACTIVATION_GAP"
            kernel = "ProcessInputKernel_generic"
            notes.append(f"act={act_norm} + FP8 quant uses generic JIT template")
    else:
        # w16a16 or w4a16_bf16: downstream takes BF16/FP16 directly without activation quantization!
        if is_silu_family and not has_clamp:
            classification = "FUSED_ELSEWHERE"
            kernel = "framework::silu_and_mul (BF16/FP16)"
            notes.append("No post-activation quantization required; executed by framework silu_and_mul")
        elif is_silu_family and has_clamp:
            classification = "FUSION_OPPORTUNITY"
            kernel = "framework::clamped_swiglu (BF16/FP16)"
            notes.append(
                f"Clamped BF16/FP16 SwiGLU (limit={clamp_limit:g}); verify framework fuses clamp+silu+mul into 1 kernel"
            )
        else:
            classification = "FUSED_ELSEWHERE"
            kernel = f"framework::{act_norm}"
            notes.append(f"Pure {out_dtype} activation ({act_norm}) handled in framework")

    # Useful bandwidth formula (bytes) at sample_r_valid:
    # Read gate+up [R_valid, 2*I] BF16 (4*R_valid*I B) + write out [R_valid, I] (1B for A8, 2B for A16) + scale (4*R_valid for A8)
    out_elem_b = 1 if downstream_family in ("w4a8_int8", "w8a8_int8", "w8a8_fp8") else 2
    scale_b = 4 * sample_r_valid if out_elem_b == 1 else 0
    useful_bytes = int(sample_r_valid * (4 * inter_dim + out_elem_b * inter_dim) + scale_b)

    return {
        "role": role,
        "activation": act_norm,
        "clamp_limit": clamp_limit,
        "downstream_family": downstream_family,
        "intermediate_dim": inter_dim,
        "experts_local": experts_local,
        "routing_mode": routing_mode,
        "classification": classification,
        "kernel_path": kernel,
        "sample_r_valid": sample_r_valid,
        "masked_density": round(density, 4),
        "useful_bytes_at_sample": useful_bytes,
        "notes": notes,
    }


def _synthesize_expert_counts(
    experts: int,
    total_valid: int,
    dist: str,
    *,
    capacity: int | None = None,
) -> list[int]:
    e = max(1, int(experts))
    tot = max(0, int(total_valid))
    if capacity is not None:
        cap = max(0, int(capacity))
        tot = min(tot, e * cap)
    else:
        cap = tot
    if e == 1:
        return [tot]
    if dist == "balanced":
        base, rem = divmod(tot, e)
        return [base + (1 if i < rem else 0) for i in range(e)]
    # Skewed Zipf(s=1.15) + hotspot concentration, strictly honoring 0 <= count_i <= cap and sum == tot.
    weights = [1.0 / ((i + 1) ** 1.15) for i in range(e)]
    weights[0] *= 2.5
    w_sum = sum(weights)
    counts = [min(cap, int(tot * w / w_sum)) for w in weights]
    rem = tot - sum(counts)
    idx = 0
    while rem > 0:
        progressed = False
        for offset in range(e):
            j = (idx + offset) % e
            if counts[j] < cap:
                counts[j] += 1
                rem -= 1
                progressed = True
                if rem == 0:
                    break
        if not progressed:
            break
        idx = (idx + 1) % e
    return counts


def build_model_plan(
    *,
    hf_config_path: str | Path,
    model_id: str | None = None,
    arch: str | None = None,
    num_cu: int | None = None,
    p_spec_raw: str | None = None,
    d_spec_raw: str | None = None,
    grid_tier: str = "standard",
    overrides: dict[str, Any] | None = None,
    trace_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Static + optional trace-reconciled Model Onboarding Planner (``humming-tune plan``)."""
    eff_arch = (arch or "").strip().lower()
    eff_cu_hint = num_cu
    assumed_offline_target = False
    if not eff_arch:
        try:
            import torch

            if torch.cuda.is_available() and getattr(torch.version, "hip", None) is not None:
                from humming.jit.hip import device_arch, device_cu_count

                dev0 = torch.device("cuda", 0)
                eff_arch = device_arch(dev0)
                if not eff_cu_hint:
                    eff_cu_hint = device_cu_count(dev0)
        except Exception:
            pass
    if not eff_arch:
        eff_arch = "gfx938"
        assumed_offline_target = True
    arch = eff_arch
    t_spec = TARGET_REGISTRY.require(arch)
    eff_cu = int(eff_cu_hint) if (eff_cu_hint and eff_cu_hint > 0) else t_spec.default_num_cu
    tkey = target_key(arch, eff_cu)
    ovr = dict(overrides or {})

    cfg_path = Path(hf_config_path)
    raw_hf = load_config_file(cfg_path)
    quant_cfg = raw_hf.get("quantization_config")
    text_cfg = raw_hf.get("text_config") if isinstance(raw_hf.get("text_config"), dict) else raw_hf
    if not quant_cfg and isinstance(text_cfg.get("quantization_config"), dict):
        quant_cfg = text_cfg.get("quantization_config")
    vision_cfg = raw_hf.get("vision_config") if isinstance(raw_hf.get("vision_config"), dict) else None

    inferred_model_type = str(text_cfg.get("model_type") or raw_hf.get("model_type") or "custom").strip().lower()
    eff_model_id = (model_id or inferred_model_type).strip().lower().replace("_", "-")
    parse_model_selector(eff_model_id)

    torch_dt = str(text_cfg.get("torch_dtype") or raw_hf.get("torch_dtype") or "bfloat16").lower()
    out_dtype = "float16" if "float16" in torch_dt and "bfloat16" not in torch_dt else "bfloat16"

    p_specs = parse_phase_specs(p_spec_raw, "prefill")
    d_specs = parse_phase_specs(d_spec_raw, "decode")

    ambiguities: list[dict[str, Any]] = []
    unparsed_fields: list[str] = []
    evidence_ledger: dict[str, dict[str, Any]] = {}

    def record_field(name: str, val: Any, ev: str, detail: str = "") -> None:
        evidence_ledger[name] = {"value": val, "evidence": ev, "detail": detail}

    if assumed_offline_target:
        record_field("target.arch", arch, "ASSUMED", "No HIP GPU detected and --arch omitted; defaulted to gfx938")
        ambiguities.append({
            "id": "AMBIG_OFFLINE_TARGET",
            "field": "target.arch",
            "question": "No HIP GPU detected during offline planning; confirm target architecture and CU count.",
            "provisional_default": f"{arch} ({eff_cu} CUs)",
            "override_hint": "--arch gfx938 --num-cu 64 (or --arch gfx936 --num-cu 80)",
        })

    for sp in [*p_specs, *d_specs]:
        if sp.dp > 1 and not sp.scope_explicit:
            if "bs_scope" in ovr:
                raw_scope = str(ovr["bs_scope"]).strip().lower()
                if raw_scope not in ("per-dp", "per_dp", "global"):
                    raise ConfigValidationError(
                        f"invalid bs_scope override {ovr['bs_scope']!r} (expected 'per-dp' or 'global')"
                    )
                sp.scope = "per-dp" if raw_scope in ("per-dp", "per_dp") else "global"
                sp.scope_explicit = True
                record_field(f"{sp.label}.scope", sp.scope, "USER_CONFIRMED")
            else:
                ambiguities.append({
                    "id": f"AMBIG_BS_SCOPE_{sp.label}",
                    "field": f"{sp.label}.scope",
                    "question": (
                        f"In '{sp.raw}' (dp={sp.dp}), is token volume {sp.tokens[0]}..{sp.tokens[-1]} per-DP-rank or global cluster batch?"
                    ),
                    "provisional_default": "per-dp",
                    "override_hint": "--override bs_scope=per-dp (or --override bs_scope=global)",
                })

    # Core transformer dimensions
    hidden_size = int(text_cfg.get("hidden_size") or 0)
    if hidden_size <= 0:
        raise ConfigValidationError(f"HF config {cfg_path} missing valid hidden_size")
    num_layers = int(text_cfg.get("num_hidden_layers") or 1)
    mtp_layers = int(text_cfg.get("num_nextn_predict_layers") or 0)
    total_layers = num_layers + mtp_layers
    vocab_size = int(text_cfg.get("vocab_size") or 0)
    dense_inter = int(text_cfg.get("intermediate_size") or 0)
    act_fn = str(text_cfg.get("hidden_act") or "silu")

    record_field("hidden_size", hidden_size, "DECLARED")
    record_field("num_hidden_layers", num_layers, "DECLARED")
    if mtp_layers > 0:
        record_field("num_nextn_predict_layers", mtp_layers, "DECLARED", f"total_layers={total_layers}")

    # Attention parameters (GQA / MQA / MLA / Head-wise Gate / Sparse Indexer)
    num_heads = int(text_cfg.get("num_attention_heads") or 0)
    num_kv_heads = int(
        text_cfg.get("num_key_value_heads")
        or text_cfg.get("num_attention_groups")
        or num_heads
    )
    head_dim = int(text_cfg.get("head_dim") or (hidden_size // max(1, num_heads) if num_heads else 0))
    q_lora_rank = int(text_cfg.get("q_lora_rank") or 0)
    kv_lora_rank = int(text_cfg.get("kv_lora_rank") or 0)
    qk_nope_dim = int(text_cfg.get("qk_nope_head_dim") or 0)
    qk_rope_dim = int(text_cfg.get("qk_rope_head_dim") or 0)
    v_head_dim = int(text_cfg.get("v_head_dim") or 0)
    use_attn_gate = bool(text_cfg.get("use_head_wise_attn_gate", False))
    sparse_cfg = text_cfg.get("sparse_config") if isinstance(text_cfg.get("sparse_config"), dict) else {}
    sparse_enabled = bool(sparse_cfg.get("enabled", False))
    sparse_proxy_dim = int(sparse_cfg.get("proxy_dim") or 0) if sparse_enabled else 0
    layer_types = list(text_cfg.get("layer_types") or [])
    full_attn_layers = (
        sum(1 for lt in layer_types if lt == "full_attention")
        if layer_types
        else total_layers
    )

    # MoE parameters
    num_experts = int(
        text_cfg.get("moe_num_experts")
        or text_cfg.get("n_routed_experts")
        or text_cfg.get("num_local_experts")
        or text_cfg.get("num_experts")
        or 0
    )
    top_k = int(
        text_cfg.get("moe_top_k")
        or text_cfg.get("num_experts_per_tok")
        or (2 if num_experts > 0 else 1)
    )
    moe_inter = int(text_cfg.get("moe_intermediate_size") or dense_inter)
    shared_inter = int(
        text_cfg.get("share_expert_dim")
        or (int(text_cfg.get("n_shared_experts") or 0) * moe_inter)
        or int(text_cfg.get("shared_expert_intermediate_size") or 0)
    )
    if "moe_layer_list" in text_cfg and isinstance(text_cfg["moe_layer_list"], list):
        moe_layer_indices = sorted(int(x) for x in text_cfg["moe_layer_list"])
    elif num_experts > 0:
        first_k_dense = int(text_cfg.get("first_k_dense_replace") or 0)
        moe_layer_indices = list(range(first_k_dense, num_layers))
    else:
        moe_layer_indices = []
    dense_mlp_layer_indices = [i for i in range(total_layers) if i not in set(moe_layer_indices)]

    # Per-layer SwiGLU clamp limits (e.g. Step5 swiglu_limits = [0, 0, 0, 7.0, ..., 5.0])
    raw_limits = text_cfg.get("swiglu_limits")
    raw_shared_limits = text_cfg.get("swiglu_limits_shared")

    def _resolve_layer_clamp(raw_val: Any, layer_idx: int, fallback: float | None = None) -> float | None:
        if isinstance(raw_val, (int, float)):
            return float(raw_val) if raw_val > 0 else None
        if isinstance(raw_val, list):
            if 0 <= layer_idx < len(raw_val):
                v = raw_val[layer_idx]
                return float(v) if isinstance(v, (int, float)) and v > 0 else None
            return None
        return fallback

    def _layer_clamp(layer_idx: int) -> float | None:
        return _resolve_layer_clamp(raw_limits, layer_idx, None)

    def _shared_layer_clamp(layer_idx: int) -> float | None:
        if raw_shared_limits is not None:
            return _resolve_layer_clamp(raw_shared_limits, layer_idx, None)
        return _layer_clamp(layer_idx)

    distinct_clamps = sorted({
        c for idx in range(total_layers) for c in (_layer_clamp(idx),) if c is not None
    })
    clamp_limit: float | None = distinct_clamps[0] if distinct_clamps else None

    need_fp32_gate = bool(text_cfg.get("need_fp32_gate", False))
    fused_qkv = str(ovr.get("qkv_fusion", "both"))  # "fused" | "unfused" | "both"
    fused_mlp = str(ovr.get("mlp_fusion", "fused"))  # "fused" | "unfused" | "both"
    moe_routing_pref = str(ovr.get("moe_decode_routing", "grouped_masked"))

    if "qkv_fusion" not in ovr and not kv_lora_rank:
        ambiguities.append({
            "id": "AMBIG_QKV_FUSION",
            "field": "qkv_fusion",
            "question": "Does the serving framework fuse Q/K/V(/G) into qkv_proj or dispatch separate projections?",
            "provisional_default": "both (emit fused + key unfused projections)",
            "override_hint": "--override qkv_fusion=fused (or unfused)",
        })

    # Track any unusual HF keys for complete transparency
    known_keys = {
        "architectures", "model_type", "att_impl_type", "torch_dtype", "norm_dtype",
        "bos_token_id", "eos_token_id", "hidden_size", "intermediate_size", "num_hidden_layers",
        "vocab_size", "rms_norm_eps", "fp32_residual_connection", "num_attention_heads",
        "num_key_value_heads", "num_attention_groups", "num_sliding_attention_heads",
        "head_dim", "head_dim_full_attention", "head_dim_sliding_attention",
        "num_attention_groups_full_attention", "num_attention_groups_sliding_attention",
        "rope_theta", "layer_types", "partial_rotary_factors", "sliding_window",
        "attention_other_setting", "use_head_wise_attn_gate", "num_nextn_predict_layers",
        "use_moe", "moe_intermediate_size", "share_expert_dim", "moe_num_experts",
        "moe_top_k", "num_experts_per_tok", "moe_layer_list", "moe_layers_enum",
        "use_moe_router_bias", "need_fp32_gate", "swiglu_limits", "swiglu_limits_shared",
        "max_seq_len", "max_position_embeddings", "norm_expert_weight", "moe_router_scaling_factor",
        "rope_scaling", "yarn_only_types", "sparse_config", "quantization_config",
        "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim",
        "n_routed_experts", "n_shared_experts", "first_k_dense_replace", "hidden_act",
        "tie_word_embeddings", "attention_bias", "mlp_bias",
    }
    for k_raw in sorted(text_cfg.keys()):
        if k_raw not in known_keys and not k_raw.startswith("_"):
            unparsed_fields.append(k_raw)

    # Collect distinct TP and EP degrees across all P and D specs
    all_specs = [*p_specs, *d_specs]
    operators: dict[tuple[str, str, int, int, int, int, str], dict[str, Any]] = {}
    activation_audits: list[dict[str, Any]] = []
    seen_act_keys: set[tuple[str, str, int, int, str, float | None]] = set()
    # Track per-(spec_label, option_group) operator membership for accurate non-double-counted Roofline shares
    spec_op_records: list[dict[str, Any]] = []

    def register_op(
        *,
        role: str,
        layer_count: int,
        sample_modules: list[str],
        mode: str,
        experts: int,
        n: int,
        k: int,
        spec: PhaseParallelSpec,
        m_points: list[int],
        evidence: str = "DERIVED",
        has_bias: bool = False,
        requires_fp32_out: bool = False,
        override_fam: str = "",
        override_gs: int | None = None,
        override_ev: str = "USER_CONFIRMED",
        option_group: str = "common",
    ) -> tuple[str, int]:
        if n <= 0 or k <= 0 or layer_count <= 0:
            return "w16a16", 0
        fam, gs, _, fam_ev = _resolve_module_family(
            sample_modules,
            quant_cfg=quant_cfg,
            torch_dtype=torch_dt,
            arch=arch,
            override_family=override_fam,
            override_group_size=override_gs,
            override_evidence=override_ev,
        )
        eff_ev = (
            "ASSUMED"
            if "ASSUMED" in (evidence, fam_ev)
            else ("USER_CONFIRMED" if "USER_CONFIRMED" in (evidence, fam_ev) else "DERIVED")
        )
        eff_e = 1 if mode == "dense" else max(1, experts)
        cap = assess_operator_capability(
            family=fam, arch=arch, mode=mode, experts=eff_e, n=n, k=k,
            group_size=gs, out_dtype=out_dtype, has_bias=has_bias, requires_fp32_out=requires_fp32_out,
        )
        okey = (fam, mode, eff_e, n, k, gs, role)
        entry = operators.get(okey)
        if entry is None:
            sk = make_shape_key(fam, mode, eff_e, n, k, group_size=gs if fam == "w4a16_bf16" else 0)
            readiness = (
                "EXCLUDED"
                if not cap["native_supported"]
                else ("PROVISIONAL" if (eff_ev == "ASSUMED" or not spec.scope_explicit) else "READY")
            )
            entry = {
                "role": role,
                "family": fam,
                "mode": mode,
                "experts": eff_e,
                "n": n,
                "k": k,
                "group_size": gs,
                "shape_key": sk,
                "layer_count": layer_count,
                "sample_modules": sample_modules[:2],
                "evidence": eff_ev,
                "readiness": readiness,
                "capability": cap,
                "phases": set(),
                "m_points": set(),
                "parallel_tags": set(),
                "option_group": option_group,
                "trace_status": "UNVERIFIED",
            }
            operators[okey] = entry
        entry["phases"].add(spec.phase)
        entry["parallel_tags"].add(f"dp{spec.dp}_tp{spec.tp}_ep{spec.ep}")
        entry["m_points"].update(m_points)
        spec_op_records.append({
            "okey": okey,
            "spec_label": spec.label,
            "phase": spec.phase,
            "option_group": option_group,
            "m_points": list(m_points),
        })
        return fam, gs

    for sp in all_specs:
        tp = max(1, sp.tp)
        ep = max(1, sp.ep)
        moe_tp = max(1, sp.moe_tp)
        if num_heads > 0 and num_heads % tp != 0:
            ambiguities.append({
                "id": f"AMBIG_UNEVEN_TP_{sp.label}",
                "field": f"{sp.label}.tp",
                "question": f"num_attention_heads={num_heads} is not divisible by tp={tp}; confirm head padding or TP degree.",
                "provisional_default": f"floor_div ({num_heads // tp} heads/rank)",
                "override_hint": "adjust tp in --p/--d so num_attention_heads % tp == 0",
            })
        if num_experts > 0 and num_experts % ep != 0:
            ambiguities.append({
                "id": f"AMBIG_UNEVEN_EP_{sp.label}",
                "field": f"{sp.label}.ep",
                "question": f"num_experts={num_experts} is not divisible by ep={ep}; confirm uneven EP placement or expert padding.",
                "provisional_default": f"ceil({num_experts}/{ep})={math.ceil(num_experts / ep)} experts on heaviest rank",
                "override_hint": "adjust ep in --p/--d or supply --trace for exact per-rank expert counts",
            })
        if num_experts > 0 and moe_inter > 0 and moe_inter % moe_tp != 0:
            ambiguities.append({
                "id": f"AMBIG_UNEVEN_MOE_TP_{sp.label}",
                "field": f"{sp.label}.moe_tp",
                "question": f"moe_intermediate_size={moe_inter} is not divisible by moe_tp={moe_tp}.",
                "provisional_default": f"floor_div ({moe_inter // moe_tp})",
                "override_hint": "adjust moe_tp in --p/--d so moe_intermediate_size % moe_tp == 0",
            })

        per_dp_anchors = [
            max(1, math.ceil(t / sp.dp)) if sp.scope == "global" else max(1, t)
            for t in sp.tokens
        ]
        dense_ms = expand_dense_m_grid(per_dp_anchors, sp.phase, tier=grid_tier)

        # 1) Attention projections
        attn_bias = bool(text_cfg.get("attention_bias", False))
        sample_l = moe_layer_indices[0] if moe_layer_indices else 0
        if kv_lora_rank > 0:
            # DeepSeek MLA projections
            if q_lora_rank > 0:
                register_op(
                    role="attn.q_a_proj", layer_count=total_layers,
                    sample_modules=[f"model.layers.{sample_l}.self_attn.q_a_proj"],
                    mode="dense", experts=1, n=q_lora_rank, k=hidden_size, spec=sp, m_points=dense_ms,
                )
                q_b_out = num_heads * (qk_nope_dim + qk_rope_dim)
                if q_b_out > 0 and q_b_out % tp == 0:
                    register_op(
                        role="attn.q_b_proj", layer_count=total_layers,
                        sample_modules=[f"model.layers.{sample_l}.self_attn.q_b_proj"],
                        mode="dense", experts=1, n=q_b_out // tp, k=q_lora_rank, spec=sp, m_points=dense_ms,
                    )
            kv_a_out = kv_lora_rank + qk_rope_dim
            register_op(
                role="attn.kv_a_proj", layer_count=total_layers,
                sample_modules=[f"model.layers.{sample_l}.self_attn.kv_a_proj_with_mqa"],
                mode="dense", experts=1, n=kv_a_out, k=hidden_size, spec=sp, m_points=dense_ms,
            )
            o_in = num_heads * (v_head_dim or head_dim)
            if o_in > 0 and o_in % tp == 0:
                register_op(
                    role="attn.o_proj", layer_count=total_layers,
                    sample_modules=[f"model.layers.{sample_l}.self_attn.o_proj"],
                    mode="dense", experts=1, n=hidden_size, k=o_in // tp, spec=sp, m_points=dense_ms,
                )
        elif num_heads > 0 and head_dim > 0:
            q_dim = num_heads * head_dim
            kv_eff_heads = max(1, num_kv_heads // tp) if num_kv_heads >= tp else 1
            q_local = q_dim // tp
            k_local = kv_eff_heads * head_dim
            v_local = kv_eff_heads * head_dim
            kv_local = k_local + v_local
            g_local = (num_heads // tp) if (use_attn_gate and num_heads >= tp) else 0
            qkv_local = q_local + kv_local

            if fused_qkv in ("fused", "both"):
                ev_qkv = "USER_CONFIRMED" if "qkv_fusion" in ovr else "ASSUMED"
                sliding_layers = total_layers - full_attn_layers if sparse_enabled else total_layers
                if sliding_layers > 0:
                    register_op(
                        role="attn.qkv_proj", layer_count=sliding_layers,
                        sample_modules=[f"model.layers.{sample_l}.self_attn.qkv_proj", f"model.layers.{sample_l}.self_attn.q_proj"],
                        mode="dense", experts=1, n=qkv_local, k=hidden_size, spec=sp, m_points=dense_ms,
                        evidence=ev_qkv, has_bias=attn_bias, option_group="qkv_fused",
                    )
                if g_local > 0:
                    register_op(
                        role="attn.qkvg_proj", layer_count=max(1, sliding_layers),
                        sample_modules=[f"model.layers.{sample_l}.self_attn.qkvg_proj", f"model.layers.{sample_l}.self_attn.q_proj"],
                        mode="dense", experts=1, n=qkv_local + g_local, k=hidden_size, spec=sp, m_points=dense_ms,
                        evidence=ev_qkv, has_bias=attn_bias, option_group="qkv_fused_alt",
                    )
                    register_op(
                        role="attn.g_proj", layer_count=total_layers,
                        sample_modules=[f"model.layers.{sample_l}.self_attn.g_proj"],
                        mode="dense", experts=1, n=g_local, k=hidden_size, spec=sp, m_points=dense_ms,
                        has_bias=attn_bias, option_group="qkv_fused",
                    )
                if sparse_enabled and sparse_proxy_dim > 0 and full_attn_layers > 0:
                    sp_add = (sparse_proxy_dim // tp) if tp == 1 else (sparse_proxy_dim // 2)
                    register_op(
                        role="attn.qkv_sparse_proj", layer_count=full_attn_layers,
                        sample_modules=["model.layers.3.self_attn.qkv_proj", "model.layers.3.self_attn.q_proj"],
                        mode="dense", experts=1, n=qkv_local + sp_add, k=hidden_size, spec=sp, m_points=dense_ms,
                        evidence=ev_qkv, option_group="qkv_fused",
                    )
            if fused_qkv in ("unfused", "both"):
                ev_unf = "USER_CONFIRMED" if "qkv_fusion" in ovr else "ASSUMED"
                register_op(
                    role="attn.q_proj", layer_count=total_layers,
                    sample_modules=[f"model.layers.{sample_l}.self_attn.q_proj"],
                    mode="dense", experts=1, n=q_local, k=hidden_size, spec=sp, m_points=dense_ms,
                    evidence=ev_unf, has_bias=attn_bias, option_group="qkv_unfused",
                )
                register_op(
                    role="attn.k_proj", layer_count=total_layers,
                    sample_modules=[f"model.layers.{sample_l}.self_attn.k_proj"],
                    mode="dense", experts=1, n=k_local, k=hidden_size, spec=sp, m_points=dense_ms,
                    evidence=ev_unf, has_bias=attn_bias, option_group="qkv_unfused",
                )
                register_op(
                    role="attn.v_proj", layer_count=total_layers,
                    sample_modules=[f"model.layers.{sample_l}.self_attn.v_proj"],
                    mode="dense", experts=1, n=v_local, k=hidden_size, spec=sp, m_points=dense_ms,
                    evidence=ev_unf, has_bias=attn_bias, option_group="qkv_unfused",
                )

            register_op(
                role="attn.o_proj", layer_count=total_layers,
                sample_modules=[f"model.layers.{sample_l}.self_attn.o_proj"],
                mode="dense", experts=1, n=hidden_size, k=q_local, spec=sp, m_points=dense_ms,
                has_bias=attn_bias,
            )

        # 2) Dense MLP layers (non-MoE + MTP layers)
        if dense_inter > 0 and dense_mlp_layer_indices:
            dl0 = dense_mlp_layer_indices[0]
            dense_local = max(1, dense_inter // tp)
            fam_d_down, _ = register_op(
                role="mlp.down_proj", layer_count=len(dense_mlp_layer_indices),
                sample_modules=[f"model.layers.{dl0}.mlp.down_proj"],
                mode="dense", experts=1, n=hidden_size, k=dense_local, spec=sp, m_points=dense_ms,
            )
            if fused_mlp in ("fused", "both"):
                register_op(
                    role="mlp.gate_up_proj", layer_count=len(dense_mlp_layer_indices),
                    sample_modules=[f"model.layers.{dl0}.mlp.gate_up_proj", f"model.layers.{dl0}.mlp.gate_proj"],
                    mode="dense", experts=1, n=2 * dense_local, k=hidden_size, spec=sp, m_points=dense_ms,
                    option_group="mlp_fused",
                )
            if fused_mlp in ("unfused", "both"):
                register_op(
                    role="mlp.gate_proj", layer_count=len(dense_mlp_layer_indices),
                    sample_modules=[f"model.layers.{dl0}.mlp.gate_proj"],
                    mode="dense", experts=1, n=dense_local, k=hidden_size, spec=sp, m_points=dense_ms,
                    option_group="mlp_unfused",
                )
                register_op(
                    role="mlp.up_proj", layer_count=len(dense_mlp_layer_indices),
                    sample_modules=[f"model.layers.{dl0}.mlp.up_proj"],
                    mode="dense", experts=1, n=dense_local, k=hidden_size, spec=sp, m_points=dense_ms,
                    option_group="mlp_unfused",
                )
            dense_clamp_groups: dict[float | None, list[int]] = {}
            for dli in dense_mlp_layer_indices:
                dense_clamp_groups.setdefault(_layer_clamp(dli), []).append(dli)
            for c_lim, grp_layers in sorted(dense_clamp_groups.items(), key=lambda kv: (-1.0 if kv[0] is None else kv[0])):
                akey = ("mlp.swiglu", fam_d_down, dense_local, 1, "dense", c_lim)
                if akey not in seen_act_keys:
                    seen_act_keys.add(akey)
                    c_tag = f" (clamp={c_lim:g})" if (len(dense_clamp_groups) > 1 and c_lim is not None) else (" (unclamped)" if len(dense_clamp_groups) > 1 else "")
                    aud_d = audit_intermediate_activation(
                        role=f"mlp.activation{c_tag}", act_fn=act_fn, clamp_limit=c_lim,
                        downstream_family=fam_d_down, inter_dim=dense_local,
                        experts_local=1, is_moe=False, routing_mode="dense", out_dtype=out_dtype,
                        sample_r_valid=max(dense_ms), sample_capacity=max(dense_ms),
                    )
                    aud_d["layer_count"] = len(grp_layers)
                    activation_audits.append(aud_d)

        # 3) Shared Expert on MoE layers
        if shared_inter > 0 and moe_layer_indices:
            ml0 = moe_layer_indices[0]
            sh_inter_local = max(1, shared_inter // tp)
            register_op(
                role="shared_expert.gate_up_proj", layer_count=len(moe_layer_indices),
                sample_modules=[
                    f"model.layers.{ml0}.share_expert.gate_up_proj",
                    f"model.layers.{ml0}.share_expert.gate_proj",
                ],
                mode="dense", experts=1, n=2 * sh_inter_local, k=hidden_size, spec=sp, m_points=dense_ms,
            )
            fam_sh_down, _ = register_op(
                role="shared_expert.down_proj", layer_count=len(moe_layer_indices),
                sample_modules=[f"model.layers.{ml0}.share_expert.down_proj"],
                mode="dense", experts=1, n=hidden_size, k=sh_inter_local, spec=sp, m_points=dense_ms,
            )
            sh_clamp_groups: dict[float | None, list[int]] = {}
            for mli in moe_layer_indices:
                sh_clamp_groups.setdefault(_shared_layer_clamp(mli), []).append(mli)
            for c_lim, grp_layers in sorted(sh_clamp_groups.items(), key=lambda kv: (-1.0 if kv[0] is None else kv[0])):
                akey_sh = ("shared_expert.swiglu", fam_sh_down, sh_inter_local, 1, "dense", c_lim)
                if akey_sh not in seen_act_keys:
                    seen_act_keys.add(akey_sh)
                    c_tag = f" (clamp={c_lim:g})" if (len(sh_clamp_groups) > 1 and c_lim is not None) else (" (unclamped)" if len(sh_clamp_groups) > 1 else "")
                    aud_sh = audit_intermediate_activation(
                        role=f"shared_expert.activation{c_tag}", act_fn=act_fn, clamp_limit=c_lim,
                        downstream_family=fam_sh_down, inter_dim=sh_inter_local,
                        experts_local=1, is_moe=False, routing_mode="dense", out_dtype=out_dtype,
                        sample_r_valid=max(dense_ms), sample_capacity=max(dense_ms),
                    )
                    aud_sh["layer_count"] = len(grp_layers)
                    activation_audits.append(aud_sh)

        # 4) Routed MoE Experts (resolve gate, up, and down quantization & group_size independently per layer!)
        if num_experts > 0 and moe_inter > 0 and moe_layer_indices:
            e_local = max(1, math.ceil(num_experts / ep))
            inter_local = max(1, moe_inter // moe_tp)
            gu_groups: dict[tuple[str, int, str, int, str], list[int]] = {}
            down_groups: dict[tuple[str, int, str], list[int]] = {}
            moe_act_groups: dict[tuple[str, float | None], list[int]] = {}
            for li in moe_layer_indices:
                g_fam, g_gs, _, g_ev = _resolve_module_family(
                    [f"model.layers.{li}.moe.experts.0.gate_proj", f"model.layers.{li}.mlp.experts.0.gate_proj"],
                    quant_cfg=quant_cfg, torch_dtype=torch_dt, arch=arch,
                )
                u_fam, u_gs, _, u_ev = _resolve_module_family(
                    [f"model.layers.{li}.moe.experts.0.up_proj", f"model.layers.{li}.mlp.experts.0.up_proj"],
                    quant_cfg=quant_cfg, torch_dtype=torch_dt, arch=arch,
                )
                d_fam, d_gs, _, d_ev = _resolve_module_family(
                    [f"model.layers.{li}.moe.experts.0.down_proj", f"model.layers.{li}.mlp.experts.0.down_proj"],
                    quant_cfg=quant_cfg, torch_dtype=torch_dt, arch=arch,
                )
                gu_ev = "ASSUMED" if "ASSUMED" in (g_ev, u_ev) else g_ev
                gu_groups.setdefault((g_fam, g_gs, u_fam, u_gs, gu_ev), []).append(li)
                down_groups.setdefault((d_fam, d_gs, d_ev), []).append(li)
                moe_act_groups.setdefault((d_fam, _layer_clamp(li)), []).append(li)

            # Router gate GEMM (N=num_experts, K=hidden_size)
            ml_first = moe_layer_indices[0]
            register_op(
                role="moe.router_gate", layer_count=len(moe_layer_indices),
                sample_modules=[f"model.layers.{ml_first}.moe.gate", f"model.layers.{ml_first}.mlp.gate"],
                mode="dense", experts=1, n=num_experts, k=hidden_size, spec=sp, m_points=dense_ms,
                requires_fp32_out=need_fp32_gate,
            )

            # Compute routed token points arriving at ONE local EP rank directly without double-rounding:
            # Distinct DP groups in one EP domain = min(dp, (ep * moe_tp) // tp).
            world_in_ep = max(1, ep * max(1, moe_tp))
            dp_groups_in_ep = max(1, min(sp.dp, max(1, world_in_ep // max(1, tp))))
            if sp.scope == "global":
                global_pts = expand_dense_m_grid(sp.tokens, sp.phase, tier=grid_tier)
                r_valid_pts = sorted({
                    max(1, math.ceil((g_t * dp_groups_in_ep * top_k) / max(1, sp.dp * ep)))
                    for g_t in global_pts
                })
            else:
                r_valid_pts = sorted({
                    max(1, math.ceil((m_d * dp_groups_in_ep * top_k) / max(1, ep)))
                    for m_d in dense_ms
                })
            moe_mode = "grouped_contiguous" if sp.phase == "prefill" else moe_routing_pref

            for (g_fam, g_gs, u_fam, u_gs, gu_ev), l_indices in sorted(gu_groups.items()):
                l0 = l_indices[0]
                if (g_fam, g_gs) == (u_fam, u_gs):
                    role_suffix = f" ({g_fam})" if len(gu_groups) > 1 else ""
                    register_op(
                        role=f"moe.experts.gate_up_proj{role_suffix}",
                        layer_count=len(l_indices),
                        sample_modules=[f"model.layers.{l0}.moe.experts.0.gate_proj", f"model.layers.{l0}.moe.experts.0.up_proj"],
                        mode=moe_mode, experts=e_local, n=2 * inter_local, k=hidden_size,
                        spec=sp, m_points=r_valid_pts,
                        override_fam=g_fam, override_gs=g_gs, override_ev=gu_ev,
                    )
                else:
                    ambiguities.append({
                        "id": f"AMBIG_MOE_MIXED_GATE_UP_{sp.label}_{l0}",
                        "field": f"model.layers.{l0}.moe.experts.gate_up",
                        "question": f"gate_proj ({g_fam}, gs={g_gs}) differs from up_proj ({u_fam}, gs={u_gs}); emitting unfused projections.",
                        "provisional_default": "separate gate_proj and up_proj",
                        "override_hint": "verify quantization_config targets for moe experts",
                    })
                    register_op(
                        role=f"moe.experts.gate_proj ({g_fam})",
                        layer_count=len(l_indices),
                        sample_modules=[f"model.layers.{l0}.moe.experts.0.gate_proj"],
                        mode=moe_mode, experts=e_local, n=inter_local, k=hidden_size,
                        spec=sp, m_points=r_valid_pts,
                        override_fam=g_fam, override_gs=g_gs, override_ev=gu_ev,
                    )
                    register_op(
                        role=f"moe.experts.up_proj ({u_fam})",
                        layer_count=len(l_indices),
                        sample_modules=[f"model.layers.{l0}.moe.experts.0.up_proj"],
                        mode=moe_mode, experts=e_local, n=inter_local, k=hidden_size,
                        spec=sp, m_points=r_valid_pts,
                        override_fam=u_fam, override_gs=u_gs, override_ev=gu_ev,
                    )

            for (d_fam, d_gs, d_ev), l_indices in sorted(down_groups.items()):
                l0 = l_indices[0]
                role_suffix = f" ({d_fam})" if len(down_groups) > 1 else ""
                register_op(
                    role=f"moe.experts.down_proj{role_suffix}",
                    layer_count=len(l_indices),
                    sample_modules=[f"model.layers.{l0}.moe.experts.0.down_proj"],
                    mode=moe_mode, experts=e_local, n=hidden_size, k=inter_local,
                    spec=sp, m_points=r_valid_pts,
                    override_fam=d_fam, override_gs=d_gs, override_ev=d_ev,
                )

            sample_rv = r_valid_pts[len(r_valid_pts) // 2]
            sample_cap = max(16, math.ceil(sample_rv / max(1, e_local)) * 2)
            for (d_fam, c_lim), l_indices in sorted(
                moe_act_groups.items(), key=lambda kv: (kv[0][0], -1.0 if kv[0][1] is None else kv[0][1])
            ):
                akey_moe = (f"moe.swiglu.{d_fam}", d_fam, inter_local, e_local, moe_mode, c_lim)
                if akey_moe not in seen_act_keys:
                    seen_act_keys.add(akey_moe)
                    parts = []
                    if len({k[0] for k in moe_act_groups}) > 1:
                        parts.append(d_fam)
                    if len({k[1] for k in moe_act_groups}) > 1:
                        parts.append(f"clamp={c_lim:g}" if c_lim is not None else "unclamped")
                    role_suffix = f" ({', '.join(parts)})" if parts else ""
                    aud_m = audit_intermediate_activation(
                        role=f"moe.experts.activation{role_suffix}",
                        act_fn=act_fn,
                        clamp_limit=c_lim,
                        downstream_family=d_fam,
                        inter_dim=inter_local,
                        experts_local=e_local,
                        is_moe=True,
                        routing_mode=moe_mode,
                        out_dtype=out_dtype,
                        sample_r_valid=sample_rv,
                        sample_capacity=sample_cap,
                    )
                    aud_m["layer_count"] = len(l_indices)
                    activation_audits.append(aud_m)

        # 5) LM Head (Vocab projection)
        if vocab_size > 0 and vocab_size % tp == 0:
            lm_ms = [1, 2, 4, 8, 16, 32, 64, 128] if sp.phase == "decode" else [1, 16, 64, 128]
            register_op(
                role="lm_head", layer_count=1 + mtp_layers,
                sample_modules=["lm_head", "model.layers.92.shared_head.head"],
                mode="dense", experts=1, n=vocab_size // tp, k=hidden_size, spec=sp, m_points=lm_ms,
            )

    # 6) Optional Vision Tower (multimodal prefill only)
    if vision_cfg is not None:
        v_width = int(vision_cfg.get("width") or vision_cfg.get("hidden_size") or 0)
        v_layers = int(vision_cfg.get("layers") or vision_cfg.get("num_hidden_layers") or 0)
        v_inter = int(vision_cfg.get("intermediate_size") or (v_width * 4))
        if v_width > 0 and v_layers > 0:
            v_ms = [256, 1024, 2704]
            register_op(
                role="vision.qkv_proj", layer_count=v_layers,
                sample_modules=["vision_model.layers.0.attn.qkv"],
                mode="dense", experts=1, n=3 * v_width, k=v_width, spec=p_specs[0], m_points=v_ms,
            )
            register_op(
                role="vision.mlp_fc1", layer_count=v_layers,
                sample_modules=["vision_model.layers.0.mlp.fc1"],
                mode="dense", experts=1, n=v_inter, k=v_width, spec=p_specs[0], m_points=v_ms,
            )

    # --- Optional Trace Reconciliation (full workload identity + histogram/sample merge) ---
    trace_summary: dict[str, Any] | None = None
    matched_trace_by_okey: dict[tuple[str, str, int, int, int, int, str], Any] = {}
    trace_only_workloads: list[Any] = []
    if trace_path is not None:
        trace_wls = merge_trace_dir(trace_path)
        full_trace_map: dict[tuple[Any, ...], Any] = {}
        shape_trace_map: dict[tuple[Any, ...], Any] = {}
        for w in trace_wls:
            eff_we = 1 if w.gemm_type == "dense" else max(1, w.experts)
            eff_wgs = w.group_size if w.family == "w4a16_bf16" else 0
            eff_wbs = w.block_size if w.gemm_type == "indexed" else 0
            full_k = (
                w.arch.lower(),
                int(w.num_cu),
                w.family,
                w.gemm_type,
                eff_we,
                int(w.n),
                int(w.k),
                int(eff_wgs),
                int(eff_wbs),
                str(w.out_dtype or "bfloat16").lower(),
            )
            full_trace_map[full_k] = w
            shape_k = (w.arch.lower(), int(w.num_cu), w.family, w.gemm_type, eff_we, int(w.n), int(w.k))
            shape_trace_map.setdefault(shape_k, w)

        matched_cnt = 0
        shape_only_cnt = 0
        static_only_cnt = 0
        matched_full_keys: set[tuple[Any, ...]] = set()
        for okey, entry in operators.items():
            eff_gs = entry["group_size"] if entry["family"] == "w4a16_bf16" else 0
            eff_bs = 64 if entry["mode"] == "indexed" else 0
            fk = (
                arch.lower(),
                int(eff_cu),
                entry["family"],
                entry["mode"],
                int(entry["experts"]),
                int(entry["n"]),
                int(entry["k"]),
                int(eff_gs),
                int(eff_bs),
                str(out_dtype).lower(),
            )
            tw = full_trace_map.get(fk)
            if tw is not None:
                entry["trace_status"] = "MATCHED"
                entry["evidence"] = "TRACE_VERIFIED"
                if entry["capability"]["native_supported"]:
                    entry["readiness"] = "READY"
                matched_cnt += 1
                matched_full_keys.add(fk)
                matched_trace_by_okey[okey] = tw
            else:
                sk_t = (
                    arch.lower(),
                    int(eff_cu),
                    entry["family"],
                    entry["mode"],
                    int(entry["experts"]),
                    int(entry["n"]),
                    int(entry["k"]),
                )
                tw_partial = shape_trace_map.get(sk_t)
                if tw_partial is not None:
                    entry["trace_status"] = "SHAPE_ONLY_MATCH"
                    shape_only_cnt += 1
                else:
                    entry["trace_status"] = "STATIC_ONLY"
                    static_only_cnt += 1

        trace_only_strs: list[str] = []
        for fk, tw in sorted(full_trace_map.items()):
            if fk in matched_full_keys:
                continue
            w_arch, w_cu, fam, mode, e, n, k, gs, bs, w_dt = fk
            sk_label = make_shape_key(fam, mode, e, n, k, group_size=gs, block_size=bs)
            trace_only_strs.append(f"{fam}/{mode}/{sk_label} ({w_arch}_{w_cu}cu/{w_dt})")
            if w_arch == arch.lower() and w_cu == int(eff_cu):
                trace_only_workloads.append(tw)

        trace_summary = {
            "trace_path": str(trace_path),
            "total_trace_shapes": len(full_trace_map),
            "matched": matched_cnt,
            "shape_only_match": shape_only_cnt,
            "static_only": static_only_cnt,
            "trace_only": trace_only_strs,
            "trace_only_included": len(trace_only_workloads),
        }

    # --- Gate 2 Roofline Cost Estimation & Priority Tiering (P0..P3) ---
    # Compute shares per (spec_label, mutually-exclusive fusion variant) so `both` mode or multi-topology
    # specs never inflate each other's denominator.
    def _est_op_us(entry: dict[str, Any], m_toks: int) -> float:
        fam = entry["family"]
        f_spec = FAMILY_REGISTRY.get(fam)
        w_bytes_elem = f_spec.elem_weight_bytes if f_spec else 1.0
        a_bytes_elem = f_spec.elem_act_bytes if f_spec else 1.0
        tops_key = f_spec.peak_tops_key if f_spec else "bfloat16"
        peak_tops = t_spec.mmac_tops.get(tops_key, 400.0)
        peak_bw = t_spec.hbm_bandwidth_gbps
        is_moe_op = entry["mode"] != "dense"
        active_e = min(entry["experts"], max(1, m_toks)) if is_moe_op else 1
        flops = 2.0 * m_toks * entry["n"] * entry["k"]
        mem_b = active_e * entry["n"] * entry["k"] * w_bytes_elem + m_toks * entry["k"] * a_bytes_elem + m_toks * entry["n"] * 2.0
        t_comp_us = flops / (peak_tops * 1e6)
        t_mem_us = mem_b / (peak_bw * 1e3)
        return max(t_comp_us, t_mem_us) * entry["layer_count"]

    spec_phase_option_us: dict[tuple[str, str, str], float] = {}
    op_spec_us: dict[tuple[Any, ...], list[tuple[str, str, str, float]]] = {}
    for rec in spec_op_records:
        okey = rec["okey"]
        entry = operators[okey]
        pts = sorted(set(rec["m_points"]))
        if not pts:
            continue
        is_moe_op = entry["mode"] != "dense"
        rep_m = (
            min((m for m in pts if m >= (16 * top_k if is_moe_op else 16)), default=pts[0])
            if rec["phase"] == "decode"
            else max(pts)
        )
        est_us = _est_op_us(entry, rep_m)
        og = rec["option_group"]
        sk_opt = (rec["spec_label"], rec["phase"], og)
        spec_phase_option_us[sk_opt] = spec_phase_option_us.get(sk_opt, 0.0) + est_us
        op_spec_us.setdefault(okey, []).append((rec["spec_label"], rec["phase"], og, est_us))

    def _denom_for(spec_label: str, phase: str, option_group: str) -> float:
        common = spec_phase_option_us.get((spec_label, phase, "common"), 0.0)
        if option_group == "qkv_unfused":
            qkv_us = spec_phase_option_us.get((spec_label, phase, "qkv_unfused"), 0.0)
        elif option_group == "qkv_fused_alt":
            qkv_us = spec_phase_option_us.get((spec_label, phase, "qkv_fused_alt"), 0.0)
        else:
            qkv_us = spec_phase_option_us.get((spec_label, phase, "qkv_fused"), 0.0) or spec_phase_option_us.get(
                (spec_label, phase, "qkv_unfused"), 0.0
            )
        if option_group == "mlp_unfused":
            mlp_us = spec_phase_option_us.get((spec_label, phase, "mlp_unfused"), 0.0)
        else:
            mlp_us = spec_phase_option_us.get((spec_label, phase, "mlp_fused"), 0.0) or spec_phase_option_us.get(
                (spec_label, phase, "mlp_unfused"), 0.0
            )
        return common + qkv_us + mlp_us

    op_list: list[dict[str, Any]] = []
    for okey, entry in operators.items():
        m_sorted = sorted(entry["m_points"])
        entry["m_points"] = m_sorted
        entry["phases"] = sorted(entry["phases"])
        entry["parallel_tags"] = sorted(entry["parallel_tags"])
        dec_us_vals = [u for _, ph, _, u in op_spec_us.get(okey, []) if ph == "decode"]
        pre_us_vals = [u for _, ph, _, u in op_spec_us.get(okey, []) if ph == "prefill"]
        entry["est_decode_us"] = round(max(dec_us_vals) if dec_us_vals else 0.0, 2)
        entry["est_prefill_us"] = round(max(pre_us_vals) if pre_us_vals else 0.0, 2)
        dec_shares = [
            100.0 * u / denom
            for sl, ph, og, u in op_spec_us.get(okey, [])
            if ph == "decode" and (denom := _denom_for(sl, ph, og)) > 0
        ]
        pre_shares = [
            100.0 * u / denom
            for sl, ph, og, u in op_spec_us.get(okey, [])
            if ph == "prefill" and (denom := _denom_for(sl, ph, og)) > 0
        ]
        dec_share = max(dec_shares) if dec_shares else 0.0
        pre_share = max(pre_shares) if pre_shares else 0.0
        max_share = max(dec_share, pre_share)
        entry["decode_share_pct"] = round(dec_share, 2)
        entry["prefill_share_pct"] = round(pre_share, 2)

        cap_status = entry["capability"]["status"]
        if not entry["capability"]["native_supported"]:
            priority = "P3"
            int_action = "UNSUPPORTED"
        elif cap_status == "AUTO_ONLY":
            priority = "P2"
            int_action = "CONDITIONAL"
        elif max_share < 0.5 and entry["role"] in ("moe.router_gate", "vision.qkv_proj", "vision.mlp_fc1"):
            priority = "P3"
            int_action = "SKIP"
        elif max_share >= 10.0:
            priority = "P0"
            int_action = "ADOPT" if cap_status == "TUNABLE_FAST" else "CONDITIONAL"
        elif max_share >= 2.0:
            priority = "P1"
            int_action = "ADOPT" if cap_status == "TUNABLE_FAST" else "CONDITIONAL"
        else:
            priority = "P2"
            int_action = "ADOPT" if cap_status == "TUNABLE_FAST" else "CONDITIONAL"
        entry["priority"] = priority
        entry["integration_action"] = int_action
        entry["_okey"] = okey
        op_list.append(entry)

    op_list.sort(key=lambda x: (x["priority"], -max(x["decode_share_pct"], x["prefill_share_pct"]), x["role"]))

    # --- Emit Standard TraceWorkload JSONL (balanced + optional skew, with real trace histograms when matched) ---
    balanced_records: list[dict[str, Any]] = []
    skew_records: list[dict[str, Any]] = []

    for entry in op_list:
        okey = entry.pop("_okey", None)
        if not entry["capability"]["external_tunable"] or entry["integration_action"] in ("SKIP", "UNSUPPORTED"):
            continue
        fam = entry["family"]
        mode = entry["mode"]
        e = entry["experts"]
        n = entry["n"]
        k = entry["k"]
        gs = entry["group_size"]
        a_dt = "int8" if fam in ("w4a8_int8", "w8a8_int8") else ("float8_e4m3fn" if fam == "w8a8_fp8" else out_dtype)
        b_dt = "uint4" if fam in ("w4a8_int8", "w4a16_bf16") else ("int8" if fam == "w8a8_int8" else ("float8_e4m3fn" if fam == "w8a8_fp8" else out_dtype))

        point_counts: dict[str, int] = {}
        m_counts: dict[str, int] = {}
        point_samples_bal: dict[str, list[list[int]]] = {}
        point_samples_skew: dict[str, list[list[int]]] = {}
        freq = max(1, int(entry["layer_count"]))
        tw_match = matched_trace_by_okey.get(okey) if okey is not None else None

        if tw_match is not None and tw_match.point_counts:
            # Merge real observed trace histograms and expert count samples first
            for pk_obs, obs_freq in sorted(tw_match.point_counts.items()):
                r_obs, vm_obs = parse_point_key(pk_obs)
                point_counts[pk_obs] = point_counts.get(pk_obs, 0) + max(1, int(obs_freq))
                m_counts[str(r_obs)] = m_counts.get(str(r_obs), 0) + max(1, int(obs_freq))
                real_samps: list[list[int]] = []
                for _, rk_map in sorted(tw_match.rank_point_counts.items()):
                    real_samps.extend(list(s) for s in rk_map.get(pk_obs, []) if s)
                if real_samps:
                    point_samples_bal[pk_obs] = real_samps
                    point_samples_skew[pk_obs] = real_samps
                elif mode != "dense":
                    cap_obs = (r_obs // max(1, e)) if mode == "grouped_masked" else vm_obs
                    eff_tot = vm_obs if vm_obs > 0 else r_obs
                    point_samples_bal[pk_obs] = [_synthesize_expert_counts(e, eff_tot, "balanced", capacity=cap_obs if mode == "grouped_masked" else None)]
                    point_samples_skew[pk_obs] = [_synthesize_expert_counts(e, eff_tot, "skew", capacity=cap_obs if mode == "grouped_masked" else None)]

        for m_val in entry["m_points"]:
            if mode == "dense":
                rows, vm = m_val, 0
                pk = f"{rows}:{vm}"
                if pk not in point_counts:
                    point_counts[pk] = freq
                    m_counts[str(rows)] = m_counts.get(str(rows), 0) + freq
            elif mode == "grouped_masked":
                m_eff = max(1, math.ceil(m_val / max(1, e)))
                cap_rows = max(16, 1 << (max(16, m_eff * 2) - 1).bit_length())
                rows, vm = e * cap_rows, m_val
                pk = f"{rows}:{vm}"
                if pk not in point_counts:
                    point_counts[pk] = freq
                    m_counts[str(rows)] = m_counts.get(str(rows), 0) + freq
                    point_samples_bal[pk] = [_synthesize_expert_counts(e, vm, "balanced", capacity=cap_rows)]
                    point_samples_skew[pk] = [_synthesize_expert_counts(e, vm, "skew", capacity=cap_rows)]
            else:
                rows, vm = m_val, m_val
                pk = f"{rows}:{vm}"
                if pk not in point_counts:
                    point_counts[pk] = freq
                    m_counts[str(rows)] = m_counts.get(str(rows), 0) + freq
                    point_samples_bal[pk] = [_synthesize_expert_counts(e, vm, "balanced")]
                    point_samples_skew[pk] = [_synthesize_expert_counts(e, vm, "skew")]

        base_rec = {
            "schema_version": 2,
            "family": fam,
            "arch": arch,
            "num_cu": eff_cu,
            "gemm_type": mode,
            "experts": e,
            "n": n,
            "k": k,
            "group_size": gs if fam == "w4a16_bf16" else 0,
            "block_size": 64 if mode == "indexed" else 0,
            "top_k": top_k if mode == "indexed" else 1,
            "a_dtype": a_dt,
            "b_dtype": b_dt,
            "out_dtype": out_dtype,
            "count": sum(point_counts.values()),
            "m_counts": m_counts,
            "point_counts": point_counts,
            "counts_samples": next(iter(point_samples_bal.values()), []),
            "point_samples": point_samples_bal,
            "graph_captured": bool(tw_match.graph_captured) if tw_match is not None else False,
            "role": entry["role"],
            "priority": entry["priority"],
        }
        balanced_records.append(base_rec)
        if mode != "dense" and e > 1:
            sk_rec = copy.deepcopy(base_rec)
            sk_rec["counts_samples"] = next(iter(point_samples_skew.values()), [])
            sk_rec["point_samples"] = point_samples_skew
            skew_records.append(sk_rec)

    # Also append trace-only workloads for this target if natively supported and externally tunable
    for tw in trace_only_workloads:
        eff_te = 1 if tw.gemm_type == "dense" else max(1, tw.experts)
        tcap = assess_operator_capability(
            family=tw.family, arch=arch, mode=tw.gemm_type, experts=eff_te,
            n=tw.n, k=tw.k, group_size=tw.group_size, out_dtype=tw.out_dtype or out_dtype,
        )
        if not tcap["external_tunable"]:
            continue
        ps_merged: dict[str, list[list[int]]] = {}
        for _, rk_map in sorted(tw.rank_point_counts.items()):
            for pk_s, slist in rk_map.items():
                ps_merged.setdefault(pk_s, []).extend(list(s) for s in slist if s)
        cs_merged = [list(s) for slist in tw.rank_counts.values() for s in slist if s]
        balanced_records.append({
            "schema_version": 2,
            "family": tw.family,
            "arch": tw.arch,
            "num_cu": tw.num_cu,
            "gemm_type": tw.gemm_type,
            "experts": eff_te,
            "n": tw.n,
            "k": tw.k,
            "group_size": tw.group_size if tw.family == "w4a16_bf16" else 0,
            "block_size": tw.block_size if tw.gemm_type == "indexed" else 0,
            "top_k": tw.top_k,
            "a_dtype": tw.a_dtype,
            "b_dtype": tw.b_dtype,
            "out_dtype": tw.out_dtype or out_dtype,
            "count": max(1, tw.count),
            "m_counts": {str(m): c for m, c in sorted(tw.m_counts.items())},
            "point_counts": dict(sorted(tw.point_counts.items())),
            "counts_samples": cs_merged,
            "point_samples": ps_merged,
            "graph_captured": bool(tw.graph_captured),
            "role": "trace_only",
            "priority": "P1",
        })

    is_official = False
    try:
        manifest = load_manifest()
        is_official = eff_model_id in (manifest.get("models") or {})
    except Exception:
        pass

    plan_status = "NEEDS_INPUT" if any(op["readiness"] == "BLOCKED" for op in op_list) else "PLANNED"
    env_card = format_env_instructions(
        model=eff_model_id,
        is_official_model=is_official,
        status=plan_status,
        arch=arch,
        num_cu=eff_cu,
    )

    plan_payload: dict[str, Any] = {
        "schema_version": PLAN_SCHEMA_VERSION,
        "status": plan_status,
        "created_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": eff_model_id,
        "hf_config_path": str(cfg_path),
        "target": {
            "arch": arch,
            "num_cu": eff_cu,
            "target_key": tkey,
            "assumed_offline_target": assumed_offline_target,
        },
        "grid_tier": grid_tier,
        "out_dtype": out_dtype,
        "parallelism": {
            "prefill": [
                {
                    "raw": s.raw, "dp": s.dp, "tp": s.tp, "ep": s.ep, "moe_tp": s.moe_tp,
                    "tokens": s.tokens, "scope": s.scope, "scope_explicit": s.scope_explicit,
                }
                for s in p_specs
            ],
            "decode": [
                {
                    "raw": s.raw, "dp": s.dp, "tp": s.tp, "ep": s.ep, "moe_tp": s.moe_tp,
                    "tokens": s.tokens, "scope": s.scope, "scope_explicit": s.scope_explicit,
                }
                for s in d_specs
            ],
        },
        "architecture_summary": {
            "model_type": inferred_model_type,
            "hidden_size": hidden_size,
            "num_hidden_layers": num_layers,
            "num_nextn_predict_layers": mtp_layers,
            "total_layers": total_layers,
            "num_attention_heads": num_heads,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "dense_intermediate_size": dense_inter,
            "num_experts": num_experts,
            "top_k": top_k,
            "moe_intermediate_size": moe_inter,
            "shared_expert_intermediate_size": shared_inter,
            "moe_layers_count": len(moe_layer_indices),
            "dense_mlp_layers_count": len(dense_mlp_layer_indices),
            "has_vision_tower": vision_cfg is not None,
            "swiglu_clamp_limit": clamp_limit,
        },
        "adapters_available": {
            "model_adapters": sorted(ADAPTER_REGISTRY.model_adapters.keys()),
            "framework_adapters": sorted(ADAPTER_REGISTRY.framework_adapters.keys()),
            "quant_adapters": sorted(ADAPTER_REGISTRY.quant_adapters.keys()),
        },
        "evidence": evidence_ledger,
        "ambiguities": ambiguities,
        "unparsed_fields": unparsed_fields,
        "operators": op_list,
        "activation_audit": activation_audits,
        "trace_reconciliation": trace_summary,
        "workloads_count": len(balanced_records),
        "skew_workloads_count": len(skew_records),
        "deployment_card": env_card,
    }

    if output_dir is not None:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "model_plan.json").write_text(
            json.dumps(plan_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
        )
        wl_lines = "\n".join(json.dumps(r, separators=(",", ":")) for r in balanced_records)
        (out_p / "workloads.jsonl").write_text((wl_lines + "\n") if wl_lines else "", encoding="utf-8")
        if skew_records:
            sk_lines = "\n".join(json.dumps(r, separators=(",", ":")) for r in skew_records)
            (out_p / "workloads_skew.jsonl").write_text(sk_lines + "\n", encoding="utf-8")
        static_md = _render_static_plan_markdown(plan_payload)
        (out_p / "static_report.md").write_text(static_md, encoding="utf-8")

    return plan_payload


def _render_static_plan_markdown(plan: dict[str, Any]) -> str:
    tgt = plan["target"]
    asum = plan["architecture_summary"]
    lines = [
        f"# Humming Static Onboarding Plan: `{plan['model']}` (`{tgt['target_key']}`)",
        "",
        f"- **Architecture**: `{asum['model_type']}` | `hidden={asum['hidden_size']}` | "
        f"`layers={asum['num_hidden_layers']}+{asum['num_nextn_predict_layers']} MTP` | "
        f"`experts={asum['num_experts']} (top-{asum['top_k']})` | `grid={plan['grid_tier']}`",
        f"- **Tunable Workloads**: `{plan['workloads_count']}` balanced + `{plan['skew_workloads_count']}` skew",
        "",
    ]
    if plan["ambiguities"]:
        lines.append("## Pending Ambiguities (Provisional Defaults Active)")
        lines.append("")
        for amb in plan["ambiguities"]:
            lines.append(f"- **`{amb['field']}`**: {amb['question']} -> Default: `{amb['provisional_default']}` (`{amb['override_hint']}`)")
        lines.append("")

    lines.extend([
        "## Inferred Operator Matrix (Gate 1 Capability & Gate 2 Roofline Share)",
        "",
        "| Priority | Role | Family | Mode | Shape Key | Layers | Decode % | Prefill % | Gate 1 Status | Integration | Readiness |",
        "|---|---|---|---|---|---:|---:|---:|---|---|---|",
    ])
    for op in plan["operators"]:
        lines.append(
            f"| `{op['priority']}` | `{op['role']}` | `{op['family']}` | `{op['mode']}` | `{op['shape_key']}` | "
            f"{op['layer_count']} | {op['decode_share_pct']:.1f}% | {op['prefill_share_pct']:.1f}% | "
            f"`{op['capability']['status']}` | **`{op['integration_action']}`** | `{op['readiness']}` |"
        )
    lines.append("")

    if plan["activation_audit"]:
        lines.extend([
            "## 6-Dim Intermediate Activation Audit",
            "",
            "| Role | Activation | Clamp | Downstream | Inter Dim | Classification | Kernel Path | Notes |",
            "|---|---|---|---|---:|---|---|---|",
        ])
        for aud in plan["activation_audit"]:
            c_str = f"{aud['clamp_limit']:g}" if aud["clamp_limit"] else "none"
            note_s = "; ".join(aud["notes"]) or "-"
            lines.append(
                f"| `{aud['role']}` | `{aud['activation']}` | `{c_str}` | `{aud['downstream_family']}` | "
                f"{aud['intermediate_dim']} | **`{aud['classification']}`** | `{aud['kernel_path']}` | {note_s} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def _derive_config_verification_status(tuning_status: str, verified_workloads: int) -> str:
    """Shared verification-status contract across consolidate_config() and render_integration_report()."""
    st = (tuning_status or "").strip().lower()
    if st == "failed":
        return "FAILED"
    if st == "partial_with_errors":
        return "PARTIAL_WITH_ERRORS"
    if st in ("interrupted", "budget_reached", "partial", "in_progress"):
        return "PARTIAL"
    if st in ("complete", "already_verified") and int(verified_workloads or 0) > 0:
        return "VERIFIED"
    return "UNVERIFIED"


def consolidate_config(
    source_config_path: str | Path,
    *,
    output_path: str | Path,
    model: str | None = None,
    aliases: list[str] | None = None,
    extends: str | None = None,
    kind: str = "model",
    variant: str = "",
    skew_config_path: str | Path | None = None,
    deployments: list[str] | None = None,
    rejected_points: dict[tuple[str, str, str, str], set[int]] | None = None,
    allow_interpolation: bool = False,
) -> dict[str, Any]:
    """Safely consolidate verified exact-point / bucketed tuned JSON into a clean model or patch config.

    Safety invariants:
    - Never merges across M=48 or M=64 regime boundaries on ANY branch (including adjacent intervals).
    - Never bridges unverified M gaps by default (``allow_interpolation=False`` merges strictly adjacent
      verified intervals only; even with ``allow_interpolation=True``, never bridges across rejected M points).
    - Preserves governance metadata (``ctas_mode`` default ``per_cu``, ``default_pool``, ``extends``,
      ``meta.variant``, ``family_abi``, historical ``source_sha`` / ``kernel_fingerprint``, ``base_policy_digest``).
    - Verifies ``--skew-config`` target/model identity before folding.
    - Compiles & strictly validates in memory and atomically replaces ``output_path`` via temp file + ``os.replace``.
    """
    if kind not in ("model", "patch"):
        raise ConfigValidationError(f"invalid kind={kind!r} (expected 'model' or 'patch')")
    raw = load_config_file(source_config_path)
    tgt = raw.get("target") or (raw.get("meta") or {}).get("target")
    if not isinstance(tgt, dict):
        raise ConfigValidationError(f"missing target in {source_config_path}")
    arch = str(tgt["arch"]).strip().lower()
    num_cu = int(tgt["num_cu"])
    tkey = target_key(arch, num_cu)

    raw_meta = raw.get("meta") if isinstance(raw.get("meta"), dict) else {}
    eff_model = (model if (model is not None and str(model).strip()) else str(raw_meta.get("model") or "custom")).strip().lower()
    parse_model_selector(eff_model)
    eff_extends = (
        extends.strip().lower()
        if (extends is not None and str(extends).strip())
        else (str(raw.get("extends")).strip().lower() if raw.get("extends") else None)
    )
    eff_variant = (
        variant.strip().lower()
        if variant
        else str(raw_meta.get("variant") or "").strip().lower()
    )

    norm_aliases: list[str] = []
    for a in (aliases if aliases is not None else list(raw_meta.get("aliases") or [])):
        na, _ = validate_alias_pattern(str(a))
        if na != eff_model and na not in norm_aliases:
            norm_aliases.append(na)

    rej_map = rejected_points or {}

    def _merge_policy_tree(pol_tree: dict[str, Any]) -> tuple[dict[str, Any], set[str], int, int]:
        out_tree: dict[str, Any] = {}
        fams_used: set[str] = set()
        s_cnt = 0
        b_cnt = 0
        for fam, mode_map in sorted((pol_tree or {}).items()):
            if not isinstance(mode_map, dict):
                continue
            for mode, shape_map in sorted(mode_map.items()):
                if not isinstance(shape_map, dict):
                    continue
                for sk, entry in sorted(shape_map.items()):
                    if not isinstance(entry, dict):
                        continue
                    e, n, k, gs, bs = parse_shape_key(fam, mode, sk)
                    # Extract normalized range dicts — default ctas_mode matches compiler default ("per_cu")!
                    raw_rs: list[dict[str, Any]] = []
                    def_cm = str(entry.get("ctas_mode", "per_cu"))
                    def_dt = str(entry.get("out_dtype", ""))
                    shape_dp_present = "default_pool" in entry
                    shape_dp_val = bool(entry.get("default_pool", True))
                    if "ranges" in entry:
                        for r in entry["ranges"]:
                            r_dp = r.get("default_pool", None)
                            raw_rs.append({
                                "m_min": int(r["m_min"]),
                                "m_max": r.get("m_max"),
                                "schedule": r["schedule"],
                                "ctas": int(r.get("ctas", 0)),
                                "ctas_mode": str(r.get("ctas_mode", def_cm)),
                                "out_dtype": str(r.get("out_dtype", def_dt)),
                                "default_pool": (bool(r_dp) if r_dp is not None else None),
                            })
                    elif "buckets" in entry:
                        cur_lo = int(entry.get("m_min", 1))
                        for b in entry["buckets"]:
                            raw_rs.append({
                                "m_min": cur_lo,
                                "m_max": b[0],
                                "schedule": b[1],
                                "ctas": int(b[2]),
                                "ctas_mode": str(b[3]) if len(b) >= 4 else def_cm,
                                "out_dtype": def_dt,
                                "default_pool": None,
                            })
                            if b[0] is None:
                                break
                            cur_lo = int(b[0]) + 1

                    # Safe interval consolidation within same regime & default_pool flag
                    by_dt: dict[str, list[dict[str, Any]]] = {}
                    for r in raw_rs:
                        by_dt.setdefault(r["out_dtype"], []).append(r)

                    consolidated_rs: list[dict[str, Any]] = []
                    for dt, seq in sorted(by_dt.items()):
                        seq.sort(key=lambda x: x["m_min"])
                        rej_set = set(rej_map.get((fam, mode, sk, dt), set())) | set(
                            rej_map.get((fam, mode, sk, ""), set())
                        )
                        merged: list[dict[str, Any]] = []
                        for item in seq:
                            if merged and merged[-1]["m_max"] is not None:
                                prev = merged[-1]
                                same_dec = (
                                    prev["schedule"] == item["schedule"]
                                    and prev["ctas"] == item["ctas"]
                                    and prev["ctas_mode"] == item["ctas_mode"]
                                    and prev["default_pool"] == item["default_pool"]
                                )
                                prev_hi = int(prev["m_max"])
                                next_lo = int(item["m_min"])
                                # Regime boundaries M=48 and M=64 MUST NEVER be crossed on ANY merge branch
                                crosses_regime = (prev_hi <= 48 < next_lo) or (prev_hi <= 64 < next_lo)
                                strictly_adjacent = next_lo == prev_hi + 1
                                safe_interp = (
                                    allow_interpolation
                                    and next_lo > prev_hi + 1
                                    and next_lo <= max(prev_hi * 2, prev_hi + 16)
                                    and not any(prev_hi < rm < next_lo for rm in rej_set)
                                )
                                can_merge = (
                                    same_dec
                                    and not crosses_regime
                                    and (strictly_adjacent or safe_interp)
                                )
                                if can_merge:
                                    sid, _ = resolve_schedule_id(fam, prev["schedule"])
                                    errs = validate_schedule_entry(
                                        family=fam, arch=arch, mode=mode, experts=e, n=n, k=k,
                                        m_min=int(prev["m_min"]), m_max=item["m_max"], schedule_id=sid,
                                        ctas=int(prev["ctas"]), ctas_mode=prev["ctas_mode"],
                                        group_size=gs, block_size=bs, out_dtype=dt or "bfloat16",
                                    )
                                    if not errs:
                                        prev["m_max"] = item["m_max"]
                                        continue
                            merged.append(dict(item))
                        for m_it in merged:
                            clean_r: dict[str, Any] = {
                                "m_min": m_it["m_min"],
                                "m_max": m_it["m_max"],
                                "schedule": m_it["schedule"],
                                "ctas": m_it["ctas"],
                                "ctas_mode": m_it["ctas_mode"],
                            }
                            if dt:
                                clean_r["out_dtype"] = dt
                            if m_it["default_pool"] is not None:
                                clean_r["default_pool"] = bool(m_it["default_pool"])
                            consolidated_rs.append(clean_r)

                    if consolidated_rs:
                        fams_used.add(fam)
                        s_cnt += 1
                        b_cnt += len(consolidated_rs)
                        shape_out: dict[str, Any] = {"ranges": consolidated_rs}
                        if shape_dp_present:
                            shape_out["default_pool"] = shape_dp_val
                        out_tree.setdefault(fam, {}).setdefault(mode, {})[sk] = shape_out
        return out_tree, fams_used, s_cnt, b_cnt

    merged_policies, fams_used, shape_cnt, bucket_cnt = _merge_policy_tree(raw.get("policies") or {})

    variants_block: dict[str, Any] = {}
    if kind == "model" and isinstance(raw.get("variants"), dict):
        for v_name, v_body in raw["variants"].items():
            if isinstance(v_body, dict):
                v_copy = copy.deepcopy(v_body)
                if isinstance(v_copy.get("policies"), dict):
                    vp, vf, _, _ = _merge_policy_tree(v_copy["policies"])
                    v_copy["policies"] = vp
                    fams_used.update(vf)
                variants_block[v_name] = v_copy

    merged_skew_ver: str | None = None
    sk_abi: dict[str, Any] = {}
    sk_kf: dict[str, Any] = {}
    sk_sha: dict[str, Any] = {}
    main_fams = set(fams_used)
    skew_only_fams: set[str] = set()
    if skew_config_path is not None:
        if kind == "patch":
            raise ConfigValidationError("--skew-config cannot be combined with --kind patch (use --variant skew instead)")
        skew_raw = load_config_file(skew_config_path)
        skew_tgt = skew_raw.get("target") or (skew_raw.get("meta") or {}).get("target") or {}
        sk_arch = str(skew_tgt.get("arch", "")).strip().lower()
        sk_cu = int(skew_tgt.get("num_cu", 0) or 0)
        if sk_arch != arch or sk_cu != num_cu:
            raise ConfigValidationError(
                f"--skew-config target ({sk_arch}_{sk_cu}cu) does not match main target ({tkey})"
            )
        sk_meta = skew_raw.get("meta") if isinstance(skew_raw.get("meta"), dict) else {}
        sk_model = str(sk_meta.get("model") or "").strip().lower()
        if sk_model and sk_model not in ("custom", "default", "auto") and eff_model not in ("custom", "default", "auto") and sk_model != eff_model:
            raise ConfigValidationError(
                f"--skew-config model {sk_model!r} does not match main model {eff_model!r}"
            )
        # Strictly validate skew source config independently BEFORE merging (catches quarantined ABI / invalid entries!)
        sk_snap, sk_rep = _compile_config_dict(
            skew_raw, source="external", path=str(skew_config_path),
            expected_arch=arch, expected_num_cu=num_cu, strict=True,
        )
        if sk_snap is None or not sk_rep.ok:
            raise ConfigValidationError(
                f"--skew-config {skew_config_path} failed independent strict validation: {'; '.join(sk_rep.errors)}"
            )
        sk_pols, sk_fams, _, _ = _merge_policy_tree(skew_raw.get("policies") or {})
        if sk_pols:
            skew_only_fams = set(sk_fams) - main_fams
            fams_used.update(sk_fams)
            variants_block["skew"] = {
                "description": "Auto-Tuned skewed/hotspot MoE expert routing overrides",
                "policies": sk_pols,
            }
            sk_tuning = sk_meta.get("tuning") if isinstance(sk_meta.get("tuning"), dict) else {}
            sk_st = str(sk_tuning.get("status") or "").strip().lower() or "unverified"
            sk_ver_cnt = int(sk_tuning.get("verified_workloads") or 0)
            merged_skew_ver = _derive_config_verification_status(sk_st, sk_ver_cnt)
            sk_abi = sk_meta.get("family_abi") if isinstance(sk_meta.get("family_abi"), dict) else {}
            sk_kf = sk_meta.get("kernel_fingerprint") if isinstance(sk_meta.get("kernel_fingerprint"), dict) else {}
            sk_sha = sk_tuning.get("source_sha") if isinstance(sk_tuning.get("source_sha"), dict) else {}

    fams_sorted = sorted(fams_used)
    # Preserve historical ABI versions and verification fingerprints; never fabricate fresh SHAs over stale evidence!
    raw_abi = raw_meta.get("family_abi") if isinstance(raw_meta.get("family_abi"), dict) else {}
    raw_kf = raw_meta.get("kernel_fingerprint") if isinstance(raw_meta.get("kernel_fingerprint"), dict) else {}
    raw_tuning = raw_meta.get("tuning") if isinstance(raw_meta.get("tuning"), dict) else {}
    raw_sha = raw_tuning.get("source_sha") if isinstance(raw_tuning.get("source_sha"), dict) else {}

    family_abi_out: dict[str, int] = {}
    kf_out: dict[str, str] = {}
    sha_out: dict[str, str] = {}
    for f in fams_sorted:
        if f in skew_only_fams:
            # Skew-exclusive family MUST inherit ABI & SHA strictly from skew source (never masked by unused main metadata!)
            if f in sk_abi:
                family_abi_out[f] = int(sk_abi[f])
            else:
                fspec = FAMILY_REGISTRY.get(f)
                family_abi_out[f] = int(fspec.current_abi) if fspec is not None else 1
            existing_sha = sk_sha.get(f) or sk_kf.get(f)
            if isinstance(existing_sha, str) and existing_sha.strip():
                kf_out[f] = str(sk_kf.get(f) or existing_sha).strip()
                sha_out[f] = str(sk_sha.get(f) or existing_sha).strip()
            continue

        # Family present in main (and possibly also in skew): reject any cross-source ABI conflict!
        if f in raw_abi and f in sk_abi and int(raw_abi[f]) != int(sk_abi[f]):
            raise ConfigValidationError(
                f"family_abi conflict for {f!r} between main ({raw_abi[f]}) and --skew-config ({sk_abi[f]})"
            )
        if f in raw_abi:
            family_abi_out[f] = int(raw_abi[f])
        elif f in sk_abi:
            family_abi_out[f] = int(sk_abi[f])
        else:
            fspec = FAMILY_REGISTRY.get(f)
            family_abi_out[f] = int(fspec.current_abi) if fspec is not None else 1
        existing_sha = raw_sha.get(f) or raw_kf.get(f) or sk_sha.get(f) or sk_kf.get(f)
        if isinstance(existing_sha, str) and existing_sha.strip():
            kf_out[f] = str(raw_kf.get(f) or sk_kf.get(f) or existing_sha).strip()
            sha_out[f] = str(raw_sha.get(f) or sk_sha.get(f) or existing_sha).strip()
        # Do NOT fabricate fresh current-source fingerprints for unverified historical policies!

    inherited_status = str(raw_tuning.get("status") or "").strip().lower() or "unverified"
    inherited_verified = int(raw_tuning.get("verified_workloads") or 0)
    main_ver = _derive_config_verification_status(inherited_status, inherited_verified)
    _ver_sev = {"VERIFIED": 0, "UNVERIFIED": 1, "PARTIAL": 2, "PARTIAL_WITH_ERRORS": 3, "FAILED": 4}
    eff_ver = main_ver
    if merged_skew_ver is not None and _ver_sev[merged_skew_ver] > _ver_sev[eff_ver]:
        eff_ver = merged_skew_ver
        inherited_status = eff_ver.lower()
        if eff_ver == "UNVERIFIED":
            inherited_verified = 0
    meta_out: dict[str, Any] = {
        "kind": kind,
        "model": eff_model,
        "precisions": fams_sorted,
        "family_abi": family_abi_out,
        "kernel_fingerprint": kf_out,
        "tuning": {
            "status": inherited_status,
            "preset": str(raw_tuning.get("preset") or "balanced"),
            "verified_workloads": inherited_verified,
            "source_sha": sha_out,
        },
    }
    if kind == "model":
        if norm_aliases:
            meta_out["aliases"] = norm_aliases
        if deployments or raw_meta.get("deployments"):
            meta_out["deployments"] = list(deployments or raw_meta.get("deployments") or [])
    else:
        if eff_variant:
            meta_out["variant"] = eff_variant
        # Preserve existing base_policy_digest or bind from official manifest
        existing_bpd = str(raw_meta.get("base_policy_digest") or "").strip()
        if existing_bpd:
            meta_out["base_policy_digest"] = existing_bpd
        else:
            try:
                canon, _, _ = resolve_model_selector(eff_model)
                manifest = load_manifest()
                t_info = (((manifest.get("models") or {}).get(canon) or {}).get("targets") or {}).get(tkey)
                if isinstance(t_info, dict) and t_info.get("config_id"):
                    meta_out["base_policy_digest"] = t_info["config_id"]
            except Exception:
                pass

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "schedule_version": SCHEDULE_VERSION,
        "name": f"{eff_model}_{kind}_{tkey}" if kind == "patch" else f"{eff_model}_{tkey}",
        "target": {"arch": arch, "num_cu": num_cu},
        "meta": meta_out,
        "policies": merged_policies,
    }
    if eff_extends and kind == "model":
        payload["extends"] = eff_extends
    if variants_block and kind == "model":
        payload["variants"] = variants_block

    # Validate candidate payload IN MEMORY first so corrupt or invalid consolidations NEVER touch disk
    snap_mem, rep_mem = _compile_config_dict(
        payload,
        source="external",
        path=str(output_path),
        expected_arch=arch,
        expected_num_cu=num_cu,
        strict=True,
    )
    if snap_mem is None or not rep_mem.ok:
        raise ConfigValidationError(
            f"consolidated config failed in-memory strict validation: {'; '.join(rep_mem.errors)}"
        )

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.parent / f".{out_p.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        rep = validate_config(tmp_p, arch=arch, num_cu=num_cu, strict=True)
        if not rep.ok:
            raise ConfigValidationError(f"consolidated config failed strict validation: {'; '.join(rep.errors)}")
        os.replace(tmp_p, out_p)
    except Exception:
        try:
            tmp_p.unlink(missing_ok=True)
        except Exception:
            pass
        raise

    is_official = False
    try:
        is_official = eff_model in (load_manifest().get("models") or {})
    except Exception:
        pass

    card_status = eff_ver

    card = format_env_instructions(
        output_path=out_p,
        model=eff_model,
        variant=eff_variant,
        kind=kind,
        available_variants=sorted(variants_block.keys()),
        is_official_model=is_official,
        status=card_status,
        arch=arch,
        num_cu=num_cu,
        shape_count=shape_cnt,
        bucket_count=bucket_cnt,
    )
    return {
        "ok": True,
        "output_path": str(out_p),
        "config_id": compute_config_id(payload),
        "kind": kind,
        "model": eff_model,
        "target": tkey,
        "shape_count": shape_cnt,
        "bucket_count": bucket_cnt,
        "variants": sorted(variants_block.keys()),
        "deployment_card": card,
    }


def render_integration_report(
    run_dir: str | Path,
    *,
    plan_path: str | Path | None = None,
    config_path: str | Path | None = None,
    bench_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate the 8-Section Markdown Integration Report with Dual-Column Onboarding x Policy Matrix.

    Indexes artifacts from ``run_manifest.json`` when present, verifies target/model/config_id
    consistency across plan, tuned config, and 1-GPU/8-GPU benchmark files, and renders ALL
    available benchmark modes side-by-side without silently overwriting earlier runs.
    """
    rdir = Path(run_dir)
    manifest_fp = rdir / "run_manifest.json"
    run_manifest = load_config_file(manifest_fp) if manifest_fp.is_file() else {}

    p_fp = Path(plan_path) if plan_path else (rdir / "model_plan.json")
    plan = load_config_file(p_fp) if p_fp.is_file() else None

    c_fp = Path(config_path) if config_path else None
    if c_fp is None and isinstance(run_manifest.get("output_path"), str) and run_manifest["output_path"]:
        cand_m = Path(run_manifest["output_path"])
        if cand_m.is_file():
            c_fp = cand_m
    if c_fp is None:
        reserved = {
            "model_plan.json",
            "bench_results.json",
            "bench_1gpu.json",
            "bench_8gpu_concurrent.json",
            "bench_8gpu_sharded.json",
            "run_manifest.json",
            "autotune_checkpoint.json",
        }
        for cand in sorted(c for c in rdir.glob("*.json") if not c.name.startswith(".")):
            if cand.name not in reserved and not cand.name.startswith("bench_"):
                c_fp = cand
                break
    cfg = load_config_file(c_fp) if (c_fp and c_fp.is_file()) else None

    # Discover ALL benchmark artifacts (1-GPU + 8-GPU concurrent + 8-GPU sharded + explicit bench_path)
    bench_artifacts: list[tuple[str, Path, dict[str, Any]]] = []
    seen_bench_paths: set[Path] = set()

    def _try_add_bench(label: str, fp: Path) -> None:
        res_p = fp.resolve()
        if res_p in seen_bench_paths or not fp.is_file():
            return
        try:
            data = load_config_file(fp)
            if isinstance(data, dict) and ("results" in data or "mode" in data):
                seen_bench_paths.add(res_p)
                bench_artifacts.append((label, fp, data))
        except Exception:
            pass

    if bench_path is not None:
        _try_add_bench("explicit", Path(bench_path))
    else:
        mf_benches = run_manifest.get("benchmarks") if isinstance(run_manifest.get("benchmarks"), dict) else {}
        for bkey, binfo in sorted(mf_benches.items()):
            bp = binfo.get("path") if isinstance(binfo, dict) else binfo
            if isinstance(bp, str) and bp:
                _try_add_bench(str(bkey), Path(bp))
        for fname, label in (
            ("bench_1gpu.json", "1gpu_single"),
            ("bench_8gpu_concurrent.json", "8gpu_concurrent"),
            ("bench_8gpu_sharded.json", "8gpu_sharded"),
            ("bench_results.json", "latest"),
        ):
            _try_add_bench(label, rdir / fname)

    if plan is None and cfg is None:
        raise ConfigValidationError(f"no model_plan.json or tuned config JSON found in {rdir}")

    model_name = (
        (plan or {}).get("model")
        or ((cfg or {}).get("meta") or {}).get("model")
        or (run_manifest.get("job_identity") or {}).get("model")
        or rdir.name
    )
    tgt = (plan or {}).get("target") or (cfg or {}).get("target") or {"arch": "gfx938", "num_cu": 64}
    arch = str(tgt.get("arch", "gfx938"))
    num_cu = int(tgt.get("num_cu", 64))
    tkey = target_key(arch, num_cu)

    # Verify cross-artifact consistency (target, model, config_id)
    consistency_warnings: list[str] = []
    cfg_id = compute_config_id(cfg) if cfg is not None else ""
    if plan is not None and cfg is not None:
        c_tgt = cfg.get("target") or {}
        if c_tgt.get("arch") and (str(c_tgt.get("arch")) != arch or int(c_tgt.get("num_cu", num_cu)) != num_cu):
            consistency_warnings.append(
                f"Target mismatch between plan ({tkey}) and config ({c_tgt.get('arch')}_{c_tgt.get('num_cu')}cu)"
            )
        c_mod = str((cfg.get("meta") or {}).get("model") or "").strip().lower()
        p_mod = str(plan.get("model") or "").strip().lower()
        if c_mod and p_mod and c_mod not in ("custom", "default", "auto") and c_mod != p_mod:
            consistency_warnings.append(f"Model mismatch between plan ({p_mod!r}) and config ({c_mod!r})")

    valid_benches: list[tuple[str, Path, dict[str, Any]]] = []
    rep_mod_norm = str(model_name or "").strip().lower()
    _placeholders = {"custom", "default", "auto", "none", ""}
    for blabel, bfp, bdata in bench_artifacts:
        b_arch = str(bdata.get("arch") or "").strip().lower()
        b_cu = int(bdata.get("num_cu") or 0)
        if b_arch and (b_arch != arch or (b_cu > 0 and b_cu != num_cu)):
            consistency_warnings.append(
                f"Skipped benchmark {bfp.name}: target ({b_arch}_{b_cu}cu) != report target ({tkey})"
            )
            continue
        b_mod = str(bdata.get("model") or "").strip().lower()
        if b_mod not in _placeholders and rep_mod_norm not in _placeholders and b_mod != rep_mod_norm:
            consistency_warnings.append(
                f"Skipped benchmark {bfp.name}: model ({b_mod!r}) != report model ({rep_mod_norm!r})"
            )
            continue
        b_cid = str(bdata.get("config_id") or "").strip()
        if cfg_id and (not b_cid or b_cid != cfg_id):
            consistency_warnings.append(
                f"Skipped benchmark {bfp.name}: config_id ({b_cid[:12] if b_cid else 'missing'}) != active tuned config ({cfg_id[:12]})"
            )
            continue
        valid_benches.append((blabel, bfp, bdata))

    mf_cid = str(run_manifest.get("config_id") or "").strip()
    if cfg_id and mf_cid and mf_cid != cfg_id:
        consistency_warnings.append(
            f"Run manifest config_id ({mf_cid[:12]}) != active tuned config ({cfg_id[:12]})"
        )

    tuned_pols = (cfg or {}).get("policies") or {}
    tuned_vars = (cfg or {}).get("variants") or {}
    cfg_meta = (cfg or {}).get("meta") or {}
    cfg_kind = str(cfg_meta.get("kind") or "model")
    cfg_variant = str(cfg_meta.get("variant") or "")
    shape_cnt = sum(len(sm) for fm in tuned_pols.values() for sm in fm.values() if isinstance(sm, dict))
    bucket_cnt = sum(
        len(ent.get("ranges") or ent.get("buckets") or [])
        for fm in tuned_pols.values() if isinstance(fm, dict)
        for sm in fm.values() if isinstance(sm, dict)
        for ent in sm.values() if isinstance(ent, dict)
    )

    is_official = False
    try:
        is_official = model_name in (load_manifest().get("models") or {})
    except Exception:
        pass

    # Derive honest verification status from explicit matching evidence (never assume VERIFIED from file existence!)
    mf_status = str(run_manifest.get("status") or "").lower()
    cfg_t_status = str((cfg_meta.get("tuning") or {}).get("status") or "").lower()
    any_bench_failed = any(not bool(bd.get("ok", True)) for _, _, bd in valid_benches)
    if mf_status == "failed" or cfg_t_status == "failed" or any_bench_failed:
        status_tag = "FAILED"
    elif mf_status == "partial_with_errors" or cfg_t_status == "partial_with_errors":
        status_tag = "PARTIAL_WITH_ERRORS"
    elif mf_status in ("interrupted", "budget_reached", "partial") or cfg_t_status in ("interrupted", "partial", "in_progress"):
        status_tag = "PARTIAL"
    elif mf_status in ("no_matching_workloads", "unverified") or cfg_t_status in ("no_matching_workloads", "unverified"):
        status_tag = "UNVERIFIED"
    elif consistency_warnings:
        status_tag = "UNVERIFIED_MISMATCH"
    elif cfg is not None:
        mf_verified = (
            bool(run_manifest)
            and mf_status in ("complete", "already_verified")
            and (int(run_manifest.get("total_verified") or 0) > 0 or len(run_manifest.get("verified_points") or []) > 0)
        )
        cfg_verified = (
            _derive_config_verification_status(
                cfg_t_status,
                int((cfg_meta.get("tuning") or {}).get("verified_workloads") or 0),
            ) == "VERIFIED"
        )
        bench_verified = len(valid_benches) > 0 and all(bool(bd.get("ok")) for _, _, bd in valid_benches)
        if run_manifest:
            status_tag = "VERIFIED" if mf_verified else "UNVERIFIED"
        else:
            status_tag = "VERIFIED" if (cfg_verified or bench_verified) else "UNVERIFIED"
    else:
        status_tag = "PLANNED"

    card = format_env_instructions(
        output_path=c_fp,
        model=model_name,
        variant=cfg_variant,
        kind=cfg_kind,
        available_variants=sorted(tuned_vars.keys()),
        is_official_model=is_official,
        status=status_tag,
        arch=arch,
        num_cu=num_cu,
        shape_count=shape_cnt,
        bucket_count=bucket_cnt,
    )

    md: list[str] = [
        f"# Humming Model Onboarding & Auto-Tune Report: `{model_name}` (`{tkey}`)",
        "",
        "## 1. Model & Parallelism Overview",
        "",
        f"- **Model ID**: `{model_name}` | **Target**: `{arch}` (`{num_cu}` CUs) | **Status**: **`{status_tag}`**",
    ]
    if consistency_warnings:
        for cw in consistency_warnings:
            md.append(f"- **WARNING (Artifact Consistency)**: {cw}")
    if plan:
        asum = plan.get("architecture_summary") or {}
        md.append(
            f"- **Backbone**: `{asum.get('model_type')}` | `hidden={asum.get('hidden_size')}` | "
            f"`layers={asum.get('total_layers')}` | `experts={asum.get('num_experts')} (top-{asum.get('top_k')})`"
        )
        par = plan.get("parallelism") or {}
        for ph in ("prefill", "decode"):
            for sp in par.get(ph) or []:
                md.append(
                    f"- **{ph.capitalize()}**: `{sp['raw']}` (`dp={sp['dp']}, tp={sp['tp']}, ep={sp['ep']}, scope={sp['scope']}`)"
                )
    if cfg is not None and c_fp is not None:
        md.append(
            f"- **Tuned Artifact**: `{c_fp}` (`kind={cfg_kind}`, `config_id={cfg_id[:16]}`, `{shape_cnt}` shapes, "
            f"`{bucket_cnt}` ranges, variants: `{sorted(tuned_vars.keys()) or ['none']}`)"
        )
    md.append("")

    # 2. Dual-Column Onboarding & Policy Decision Matrix
    md.extend([
        "## 2. Dual-Column Operator Onboarding & Policy Matrix",
        "",
        "| Priority | Operator Role | Family | Mode | Shape Key | Decode % | Prefill % | Integration Action | Policy Action | Readiness |",
        "|---|---|---|---|---|---:|---:|---|---|---|",
    ])
    uncovered_gaps: list[dict[str, Any]] = []
    if plan:
        skew_pols = ((tuned_vars.get("skew") or {}).get("policies") or {}) if isinstance(tuned_vars, dict) else {}
        for op in plan.get("operators") or []:
            fam, mode, sk = op["family"], op["mode"], op["shape_key"]
            int_act = op["integration_action"]
            top_ent = ((tuned_pols.get(fam) or {}).get(mode) or {}).get(sk)
            in_top = bool(top_ent)
            in_skew = bool(((skew_pols.get(fam) or {}).get(mode) or {}).get(sk))
            if int_act in ("SKIP", "UNSUPPORTED"):
                pol_act = "NO_POLICY"
                if int_act == "UNSUPPORTED":
                    uncovered_gaps.append(op)
            elif status_tag in ("FAILED", "PARTIAL_WITH_ERRORS"):
                pol_act = "HOLD"
            elif in_skew:
                pol_act = "PUBLISH_VARIANT"
            elif in_top:
                pol_act = "PUBLISH"
            elif cfg is not None:
                pol_act = "USE_DEFAULT"
            else:
                pol_act = "HOLD"
            md.append(
                f"| `{op['priority']}` | `{op['role']}` | `{fam}` | `{mode}` | `{sk}` | "
                f"{op['decode_share_pct']:.1f}% | {op['prefill_share_pct']:.1f}% | "
                f"**`{int_act}`** | **`{pol_act}`** | `{op['readiness']}` |"
            )
    else:
        for fam, mm in sorted(tuned_pols.items()):
            for mode, sm in sorted((mm or {}).items()):
                for sk in sorted((sm or {}).keys()):
                    md.append(f"| `P0` | `recorded_workload` | `{fam}` | `{mode}` | `{sk}` | - | - | **`ADOPT`** | **`PUBLISH`** | `READY` |")
    md.append("")

    # 3. Intermediate Activation Audit & Roofline Ledger
    md.extend([
        "## 3. Intermediate Activation Audit & Roofline Ledger",
        "",
    ])
    act_audits = (plan or {}).get("activation_audit") or []
    act_bench_rows: list[dict[str, Any]] = []
    for _, _, bdata in valid_benches:
        for item in (bdata.get("activation_chain") or []):
            if isinstance(item, dict):
                act_bench_rows.append(item)
    if act_audits or act_bench_rows:
        md.extend([
            "| Role | Activation | Downstream | Classification | Kernel Path | Useful BW % | MoE Chain % | Action |",
            "|---|---|---|---|---|---:|---:|---|",
        ])
        bench_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
        for item in act_bench_rows:
            bk = (
                item.get("family"),
                item.get("gemm_type") or item.get("mode") or "",
                int(item.get("experts") or 0),
                int(item.get("inter_dim") or 0),
            )
            bench_by_key.setdefault(bk, item)
        for aud in act_audits:
            bk_exact = (
                aud["downstream_family"],
                aud.get("routing_mode", ""),
                int(aud.get("experts_local", 0)),
                int(aud.get("intermediate_dim", 0)),
            )
            bm = bench_by_key.get(bk_exact) or {}
            bw_pct = bm.get("useful_bw_pct")
            chain_pct = bm.get("moe_chain_share_pct")
            bw_s = f"{bw_pct:.1f}%" if isinstance(bw_pct, (int, float)) else "N/A"
            ch_s = f"{chain_pct:.1f}%" if isinstance(chain_pct, (int, float)) else "N/A"
            if (
                isinstance(bw_pct, (int, float))
                and bw_pct >= ACTIVATION_BW_ROOFLINE_STOP_PCT
                and aud["classification"] == "FAST_PATH_HIT"
            ):
                esc = "ROOFLINE_SATURATED"
            elif (
                isinstance(chain_pct, (int, float))
                and chain_pct >= ACTIVATION_CHAIN_ESCALATE_SHARE_PCT
                and isinstance(bw_pct, (int, float))
                and bw_pct < ACTIVATION_BW_ESCALATE_MAX_PCT
            ):
                esc = "RECOMMEND_OPTIMIZATION"
            elif aud["classification"] in ("FALLBACK_RISK", "ACTIVATION_GAP", "FUSION_OPPORTUNITY"):
                esc = "INVESTIGATE"
            else:
                esc = "OBSERVE"
            md.append(
                f"| `{aud['role']}` | `{aud['activation']}` | `{aud['downstream_family']}` | "
                f"**`{aud['classification']}`** | `{aud['kernel_path']}` | {bw_s} | {ch_s} | **`{esc}`** |"
            )
        if not act_audits and act_bench_rows:
            for bm in act_bench_rows:
                bw_pct = bm.get("useful_bw_pct")
                ch_pct = bm.get("moe_chain_share_pct")
                bw_s = f"{bw_pct:.1f}%" if isinstance(bw_pct, (int, float)) else "N/A"
                ch_s = f"{ch_pct:.1f}%" if isinstance(ch_pct, (int, float)) else "N/A"
                if isinstance(ch_pct, (int, float)) and ch_pct >= ACTIVATION_CHAIN_ESCALATE_SHARE_PCT and isinstance(bw_pct, (int, float)) and bw_pct < ACTIVATION_BW_ESCALATE_MAX_PCT:
                    esc = "RECOMMEND_OPTIMIZATION"
                else:
                    esc = "OBSERVE"
                md.append(
                    f"| `moe.activation` | `swiglu` | `{bm.get('family')}` | **`{bm.get('status', 'MEASURED')}`** | "
                    f"`{bm.get('kernel', 'silu_quant')}` | {bw_s} | {ch_s} | **`{esc}`** |"
                )
    else:
        md.append("No intermediate quantized activation stages detected in plan.")
    md.append("")

    # 4. Tuning Gain Ledger
    md.extend([
        "## 4. Auto-Tune Policy Gain Summary",
        "",
    ])
    t_meta = cfg_meta.get("tuning") or {}
    if cfg is not None:
        md.append(
            f"- **Verified Override Shapes**: `{shape_cnt}` shapes (`{bucket_cnt}` M-intervals) | "
            f"**Preset**: `{t_meta.get('preset', 'balanced')}` | **Run Status**: `{run_manifest.get('status') or t_meta.get('status', 'complete')}`"
        )
        md.append(
            "- Shapes with `< 2%` gain over Humming Default Pool automatically keep `USE_DEFAULT` "
            "(zero redundant entries)."
        )
    else:
        md.append("- Auto-Tune measurement pending (`humming-tune run --plan <run_dir>`).")
    md.append("")

    # 5. 1-GPU & 8-GPU Benchmark Summary (render ALL discovered benchmark artifacts simultaneously)
    md.extend([
        "## 5. Benchmark Verification (1-GPU / 8-GPU)",
        "",
    ])
    if valid_benches:
        for blabel, bfp, bdata in valid_benches:
            g_def = bdata.get("geomean_vs_default")
            g_ref = bdata.get("geomean_vs_reference")
            ref_cov = bdata.get("reference_coverage_count")
            tot_w = len(bdata.get("results") or [])
            g_def_s = f"{g_def:.3f}x" if isinstance(g_def, (int, float)) else "N/A"
            g_ref_s = f"{g_ref:.3f}x" if isinstance(g_ref, (int, float)) else "N/A"
            cov_s = f" ({ref_cov}/{tot_w} ref measured)" if ref_cov is not None else ""
            md.append(f"### 5.{valid_benches.index((blabel, bfp, bdata)) + 1} `{bfp.name}` (`mode={bdata.get('mode')}`, `gpus={bdata.get('gpus')}`)")
            md.append("")
            md.append(
                f"- **OK**: `{bdata.get('ok', True)}` | **Cross-Rank Config Consistent**: `{bdata.get('cross_rank_consistent', True)}` | "
                f"**GeoMean vs Default**: **`{g_def_s}`** | **GeoMean vs Reference**: **`{g_ref_s}`**{cov_s}"
            )
            md.append("")
            md.extend([
                "| Workload | M / R_valid | Ref (us) | Default (us) | Tuned Median (us) | Tuned P95 (us) | Slowest Rank (us) | vs Default | vs Ref |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ])
            for row in (bdata.get("results") or [])[:40]:
                ref_u = row.get("ref_us")
                slow_u = row.get("slowest_rank_us")
                sp_ref = row.get("speedup_vs_ref")
                ref_s = f"{ref_u:.2f}" if isinstance(ref_u, (int, float)) else f"N/A ({row.get('ref_error') or 'unavailable'})"
                slow_s = f"{slow_u:.2f}" if isinstance(slow_u, (int, float)) else "N/A"
                sp_ref_s = f"**{sp_ref:.3f}x**" if isinstance(sp_ref, (int, float)) else "N/A"
                md.append(
                    f"| `{row['family']}/{row['gemm_type']}/{row['shape_key']}` | {row['m_display']} | "
                    f"{ref_s} | {row.get('default_us', 0.0):.2f} | "
                    f"{row.get('tuned_median_us', 0.0):.2f} | {row.get('tuned_p95_us', 0.0):.2f} | "
                    f"{slow_s} | **{row.get('speedup_vs_default', 1.0):.3f}x** | {sp_ref_s} |"
                )
            md.append("")
    else:
        md.append("- Run `humming-tune bench --plan <run_dir> --gpus 1` (or `--gpus 8`) to populate hardware timings.")
        md.append("")

    # 6. Production Deployment Guide Card
    md.extend([
        "## 6. Production Deployment & Rollback Guide",
        "",
        "```bash",
        *card["exports"],
        "",
        "# Pre-flight verification:",
        card["verify_cmd"],
        "",
        "# 1-line instant rollback:",
        *card["rollback"],
        "```",
        "",
    ])

    # 7. Trace Reconciliation & Ambiguity Ledger
    md.extend([
        "## 7. Trace Reconciliation & Evidence Status",
        "",
    ])
    tr_rec = (plan or {}).get("trace_reconciliation")
    if tr_rec:
        md.append(
            f"- **Trace**: `{tr_rec['trace_path']}` -> `{tr_rec['matched']}` matched (`TRACE_VERIFIED`), "
            f"`{tr_rec.get('shape_only_match', 0)}` shape-only, "
            f"`{tr_rec['static_only']}` static-only, `{len(tr_rec['trace_only'])}` trace-only."
        )
    else:
        md.append("- Static plan mode (re-run `humming-tune plan --trace <trace_dir>` after a 20-step canary to promote to `TRACE_VERIFIED`).")
    for amb in ((plan or {}).get("ambiguities") or []):
        md.append(f"- **Provisional Assumption (`{amb['field']}`)**: `{amb['provisional_default']}` — {amb['override_hint']}")
    md.append("")

    # 8. Uncovered / Kernel-Gap Recommendations
    md.extend([
        "## 8. Uncovered Operators & Follow-Up Recommendations",
        "",
    ])
    if uncovered_gaps:
        for gap in uncovered_gaps:
            reasons = ", ".join(gap["capability"]["reason_codes"])
            md.append(f"- **`{gap['role']}` (`{gap['family']}/{gap['mode']}/{gap['shape_key']}`)**: Keep on framework path (`{reasons}`).")
    else:
        md.append("- All high-share (`P0`/`P1`) GEMM and MoE operators are natively supported by Humming HCU kernels.")

    report_text = "\n".join(md) + "\n"
    out_fp = Path(output_path) if output_path else (rdir / "integration_report.md")
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    out_fp.write_text(report_text, encoding="utf-8")

    return {
        "ok": True,
        "report_path": str(out_fp),
        "model": model_name,
        "target": tkey,
        "status": status_tag,
        "benchmarks_included": [bfp.name for _, bfp, _ in valid_benches],
        "consistency_warnings": consistency_warnings,
        "deployment_card": card,
    }
