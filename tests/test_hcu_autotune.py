# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Unit, anti-rot contract, and real-silicon HCU E2E tests for Humming Model Onboarding,
Auto-Tuning, 1-GPU / 8-GPU Benchmarking, and Config Governance."""

from __future__ import annotations

import copy
import json
import logging
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
from types import MappingProxyType

import pytest
import torch

from humming.tune import hcu
from humming.tune.autotuner import (
    AutoTuneOptions,
    BenchOptions,
    TaskOutcome,
    _in_torch_dtype,
    _merge_committed_outcome,
    _outputs_close,
    build_priority_queue,
    revalidate_performance,
    run_autotune,
    run_benchmark,
    run_hcu_correctness_suite_v1,
)
from humming.tune.cli import build_parser, main as cli_main
from humming.tune.hcu import (
    Gfx936Heuristics,
    Gfx938Heuristics,
    W4A8ScheduleId,
    W4A16ScheduleId,
    W8A8ScheduleId,
)
from humming.tune.hcu_config import (
    _BUILTIN_CONFIG_DIR,
    SCHEDULE_VERSION,
    SCHEMA_VERSION,
    ConfigValidationError,
    HcuConfigManager,
    _compile_config_dict,
    build_defaults_and_manifest,
    bypass_all_configs,
    bypass_external_config,
    check_default_pool_regression,
    clear_compiled_bundle_cache,
    compute_config_id,
    compute_kernel_fingerprints,
    diff_configs,
    explain_decision,
    explain_environment,
    get_config_manager,
    get_last_decision_source,
    get_model_info,
    list_models,
    load_config_file,
    load_manifest,
    make_shape_key,
    migrate_configs,
    parse_shape_key,
    resolve_model_selector,
    run_doctor,
    validate_alias_pattern,
    validate_config,
    validate_schedule_entry,
)
from humming.tune.hcu_registry import (
    ENV_VAR_SPECS,
    FAMILY_REGISTRY,
    TARGET_REGISTRY,
    FamilySpec,
    ScheduleLifecycle,
    TargetSpec,
    introspect_capabilities,
)
from humming.tune.onboarding import (
    ACTIVATION_BW_ESCALATE_MAX_PCT,
    ACTIVATION_BW_ROOFLINE_STOP_PCT,
    ACTIVATION_CHAIN_ESCALATE_SHARE_PCT,
    ACTIVATION_CLASSIFICATIONS,
    _synthesize_expert_counts,
    build_model_plan,
    consolidate_config,
    parse_phase_specs,
    render_integration_report,
)
from humming.tune.recorder import (
    HcuWorkloadRecorder,
    TraceWorkload,
    is_recording_enabled,
    merge_trace_dir,
    refresh_recorder_from_env,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _is_hcu() -> bool:
    return bool(torch.cuda.is_available() and getattr(torch.version, "hip", None) is not None)


@pytest.fixture(autouse=True)
def _clean_tune_env(monkeypatch):
    """Isolate HUMMING_TUNE_* and HUMMING_RECORD_SHAPES across every test."""
    for var in ("HUMMING_TUNE_MODEL", "HUMMING_TUNE_CONFIG", "HUMMING_TUNE_STRICT", "HUMMING_RECORD_SHAPES", "HUMMING_WORKLOAD_POLICY"):
        monkeypatch.delenv(var, raising=False)
    clear_compiled_bundle_cache()
    get_config_manager().reset()
    refresh_recorder_from_env()
    yield
    for var in ("HUMMING_TUNE_MODEL", "HUMMING_TUNE_CONFIG", "HUMMING_TUNE_STRICT", "HUMMING_RECORD_SHAPES", "HUMMING_WORKLOAD_POLICY"):
        monkeypatch.delenv(var, raising=False)
    clear_compiled_bundle_cache()
    get_config_manager().reset()
    refresh_recorder_from_env()


def _base_config(
    arch: str = "gfx936",
    num_cu: int = 80,
    policies: dict | None = None,
    fps: dict | None = None,
    *,
    kind: str = "model",
    model: str = "test_model",
    aliases: list[str] | None = None,
    extends: str = "",
    variants: dict | None = None,
    family_abi: dict[str, int] | None = None,
) -> dict:
    eff_fps = fps if fps is not None else compute_kernel_fingerprints()
    meta: dict = {
        "kind": kind,
        "model": model,
        "tp": 1,
        "ep": 1,
        "execution_profile": "test",
        "precisions": ["w4a8_int8", "w8a8_int8", "w4a16_bf16", "w16a16"],
        "family_abi": family_abi if family_abi is not None else {
            "w4a8_int8": 1,
            "w8a8_int8": 1,
            "w4a16_bf16": 1,
            "w16a16": 1,
        },
        "kernel_fingerprint": eff_fps,
        "tuning": {
            "status": "complete",
            "preset": "fast",
            "verified_workloads": 1,
            "source_sha": eff_fps,
        },
    }
    if aliases is not None:
        meta["aliases"] = aliases
    cfg: dict = {
        "schema_version": SCHEMA_VERSION,
        "schedule_version": SCHEDULE_VERSION,
        "name": f"test_{arch}",
        "target": {"arch": arch, "num_cu": num_cu},
        "meta": meta,
        "policies": policies if policies is not None else {},
    }
    if extends:
        cfg["extends"] = extends
    if variants:
        cfg["variants"] = variants
    return cfg


def _write_json(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def _synthetic_step5_hf_config(tmp_path: Path) -> Path:
    """Self-contained synthetic hybrid MoE + VLM + SwiGLU clamp HF config for portable testing."""
    hf_cfg = {
        "architectures": ["Step3v5ForCausalLM"],
        "model_type": "step3v5",
        "torch_dtype": "bfloat16",
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_hidden_layers": 12,
        "num_nextn_predict_layers": 1,
        "vocab_size": 128815,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "use_head_wise_attn_gate": True,
        "use_moe": True,
        "moe_num_experts": 352,
        "moe_top_k": 8,
        "moe_intermediate_size": 1536,
        "share_expert_dim": 1536,
        "moe_layer_list": [3, 4, 5, 6, 7, 8, 9, 10, 11],
        "swiglu_limits": [0, 0, 0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0],
        "swiglu_limits_shared": [0, 0, 0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0],
        "need_fp32_gate": True,
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "config_groups": {
                "group_w4": {"weights": {"num_bits": 4, "type": "int"}, "input_activations": {"num_bits": 8, "type": "int"}, "targets": ["re:.*\\.moe\\.experts.*"]},
                "group_w8": {"weights": {"num_bits": 8, "type": "int"}, "input_activations": {"num_bits": 8, "type": "int"}, "targets": ["Linear"]},
            },
            "ignore": ["lm_head", "re:.*layers\\.10\\.moe\\.experts.*", "re:.*layers\\.11\\.moe\\.experts.*"],
        },
        "vision_config": {
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "num_hidden_layers": 27,
            "num_attention_heads": 16,
        },
    }
    return _write_json(tmp_path / "hf_step5_config.json", hf_cfg)


# ---------------------------------------------------------------------------
# 1. Official Models, Base Configs, Default Pool & Wheel Packaging Hygiene
# ---------------------------------------------------------------------------


def test_official_models_default_pool_and_packaging_hygiene(tmp_path: Path):
    # Derived artifacts MUST NOT be checked into the Git working tree
    assert not (_BUILTIN_CONFIG_DIR / "manifest.json").exists()
    assert not (_BUILTIN_CONFIG_DIR / "defaults").exists()

    # Repository doctor check across all 10 official JSON files (base + 4 models)
    doc = run_doctor(_BUILTIN_CONFIG_DIR)
    assert doc["ok"], f"run_doctor found errors: {doc['issues']}"
    assert doc["checked_files"] == 10
    assert doc["issues"] == []

    # Exact 4 required official models (strictly 'x3', 'deepseek-v4.1-flash', 'glm-5', 'step5')
    models = {m["model"]: m for m in list_models()}
    assert set(models.keys()) == {"x3", "deepseek-v4.1-flash", "glm-5", "step5"}
    assert "skew" in models["step5"]["targets"]["gfx938_64cu"]["variants"]
    assert "skew" in models["step5"]["targets"]["gfx936_80cu"]["variants"]

    # Wheel packaging hook materializes manifest.json and defaults/*.json ONLY into output_root
    wheel_dir = tmp_path / "wheel_configs"
    bundle = build_defaults_and_manifest(_BUILTIN_CONFIG_DIR, write=True, output_root=wheel_dir)
    assert bundle["errors"] == []
    assert bundle["conflicts"] == []
    assert (wheel_dir / "manifest.json").is_file()
    assert (wheel_dir / "defaults" / "gfx936_80cu.json").is_file()
    assert (wheel_dir / "defaults" / "gfx938_64cu.json").is_file()
    assert not (_BUILTIN_CONFIG_DIR / "manifest.json").exists()
    assert not (_BUILTIN_CONFIG_DIR / "defaults").exists()

    # Zero-regression gate against itself must report 0 regressions
    d938 = load_config_file(wheel_dir / "defaults" / "gfx938_64cu.json")
    assert check_default_pool_regression(d938, d938) == []


@pytest.mark.parametrize("arch,num_cu", [("gfx936", 80), ("gfx938", 64)])
def test_default_pool_lossless_equivalence_with_heuristics_tables(arch: str, num_cu: int, tmp_path: Path):
    from humming.ops.hip_w16a16 import GFX938_W16A16_CONTIGUOUS_TABLE, GFX938_W16A16_MASKED_TABLE

    mgr = get_config_manager()
    snap = mgr.get_default_pool(arch, num_cu)
    assert snap is not None
    assert snap.shape_count >= 180

    if arch == "gfx936":
        table_specs = [
            ("w4a8_int8", "grouped_contiguous", hcu.GFX936_W4A8_CONTIGUOUS_TABLE),
            ("w4a8_int8", "grouped_masked", hcu.GFX936_W4A8_MASKED_TABLE),
            ("w4a8_int8", "dense", hcu.GFX936_W4A8_DENSE_TABLE),
            ("w8a8_int8", "grouped_contiguous", hcu.GFX936_W8A8_CONTIGUOUS_TABLE),
            ("w8a8_int8", "grouped_masked", hcu.GFX936_W8A8_MASKED_TABLE),
            ("w8a8_int8", "dense", hcu.GFX936_W8A8_DENSE_TABLE),
            ("w4a16_bf16", "grouped_contiguous", hcu.GFX936_W4A16_CONTIGUOUS_TABLE),
            ("w4a16_bf16", "grouped_masked", hcu.GFX936_W4A16_MASKED_TABLE),
            ("w4a16_bf16", "dense", hcu.GFX936_W4A16_DENSE_TABLE),
        ]
    else:
        table_specs = [
            ("w4a8_int8", "grouped_contiguous", hcu.GFX938_W4A8_CONTIGUOUS_TABLE),
            ("w4a8_int8", "grouped_masked", hcu.GFX938_W4A8_MASKED_TABLE),
            ("w4a8_int8", "dense", hcu.GFX938_W4A8_DENSE_TABLE),
            ("w8a8_int8", "grouped_contiguous", hcu.GFX938_W8A8_INT8_CONTIGUOUS_TABLE),
            ("w8a8_int8", "grouped_masked", hcu.GFX938_W8A8_INT8_MASKED_TABLE),
            ("w8a8_fp8", "grouped_contiguous", hcu.GFX938_W8A8_FP8_CONTIGUOUS_TABLE),
            ("w8a8_fp8", "grouped_masked", hcu.GFX938_W8A8_FP8_MASKED_TABLE),
            ("w8a8_fp8", "dense", hcu.GFX938_W8A8_FP8_DENSE_TABLE),
            ("w4a16_bf16", "grouped_contiguous", hcu.GFX938_W4A16_CONTIGUOUS_TABLE),
            ("w4a16_bf16", "grouped_masked", hcu.GFX938_W4A16_MASKED_TABLE),
            ("w4a16_bf16", "dense", hcu.GFX938_W4A16_DENSE_TABLE),
            ("w16a16", "grouped_masked", GFX938_W16A16_MASKED_TABLE),
            ("w16a16", "grouped_contiguous", GFX938_W16A16_CONTIGUOUS_TABLE),
        ]

    h_cls = Gfx936Heuristics if arch == "gfx936" else Gfx938Heuristics
    default_pool_hits = 0
    for fam, mode, tbl in table_specs:
        for raw_key, buckets in tbl.items():
            e, n, k = (1, raw_key[0], raw_key[1]) if mode == "dense" else raw_key
            group_size = 128 if fam == "w4a16_bf16" else 0
            sk_g = make_shape_key(fam, mode, e, n, k, group_size=group_size)
            sk_0 = make_shape_key(fam, mode, e, n, k)
            pol = snap.policies.get((fam, mode, sk_g)) or snap.policies.get((fam, mode, sk_0))
            assert pol is not None, f"missing {fam}/{mode}/{sk_0} in Default Pool for {arch}"
            probe_ms = [1, 8, 16, 32, 48, 64, 128, 512, 2048]
            for max_m, _, _ in buckets:
                probe_ms.append(8192 if max_m >= (1 << 30) else int(max_m))
            for m_eff in sorted(set(probe_ms)):
                rows = m_eff if mode == "dense" else m_eff * e
                valid_m = rows if mode == "grouped_masked" else 0

                def _call_select() -> tuple[int, int]:
                    if fam == "w4a8_int8":
                        return h_cls.select_w4a8_n32_schedule(
                            gemm_type=mode, experts=e, n=n, k=k, rows=rows, valid_shape_m=valid_m, cu_count=num_cu,
                        )
                    if fam in ("w8a8_int8", "w8a8_fp8"):
                        return h_cls.select_w8a8_n32_schedule(
                            gemm_type=mode, experts=e, n=n, k=k, rows=rows, valid_shape_m=valid_m,
                            cu_count=num_cu, is_fp8=(fam == "w8a8_fp8"),
                        )
                    if fam == "w16a16":
                        return h_cls.select_w16a16_n32_schedule(
                            gemm_type=mode, experts=e, n=n, k=k, rows=rows, valid_shape_m=valid_m, cu_count=num_cu,
                        )
                    return h_cls.select_w4a16_n32_schedule(
                        gemm_type=mode, experts=e, n=n, k=k, group_size=group_size,
                        rows=rows, valid_shape_m=valid_m, cu_count=num_cu,
                    )

                with_pool = _call_select()
                pool_src = get_last_decision_source()
                # Compare against TRUE bypass_all_configs() pure L0 legacy tables (never self-comparing Default Pool!)
                with bypass_all_configs():
                    pure_code = _call_select()
                    code_src = get_last_decision_source()
                assert code_src == "analytical"
                if pol.match(m_eff, "bfloat16") is not None:
                    assert pool_src == "default_pool", (
                        f"{arch} {fam}/{mode}/{sk_0} m_eff={m_eff}: expected default_pool, got {pool_src}"
                    )
                    default_pool_hits += 1
                assert with_pool == pure_code, (
                    f"{arch} {fam}/{mode}/{sk_0} m_eff={m_eff}: pool={with_pool} != code={pure_code}"
                )
    assert default_pool_hits >= 500, f"expected >=500 verified default_pool hits on {arch}, got {default_pool_hits}"

    # Negative single-bucket mutation control: mutating ONE legal bucket in a temporary Default Pool MUST be detected!
    bundle_dir = tmp_path / f"mut_{arch}"
    build_defaults_and_manifest(_BUILTIN_CONFIG_DIR, write=True, output_root=bundle_dir)
    tkey = f"{arch}_{num_cu}cu"
    dp_file = bundle_dir / "defaults" / f"{tkey}.json"
    dp_json = load_config_file(dp_file)
    w4_contig = dp_json["policies"]["w4a8_int8"]["grouped_contiguous"]
    sample_sk = next(iter(sorted(w4_contig.keys())))
    entry = w4_contig[sample_sk]
    if "ranges" in entry:
        first_r = entry["ranges"][0]
        orig_sched = first_r["schedule"]
        first_r["schedule"] = "slider_bm32_bk128" if orig_sched != "slider_bm32_bk128" else "slider_bm16_bk128"
        probe_m = int(first_r["m_min"])
    else:
        first_b = entry["buckets"][0]
        orig_sched = first_b[1]
        first_b[1] = "slider_bm32_bk128" if orig_sched != "slider_bm32_bk128" else "slider_bm16_bk128"
        probe_m = int(entry.get("m_min", 1))
    dp_file.write_text(json.dumps(dp_json, indent=2), encoding="utf-8")
    clear_compiled_bundle_cache()
    mut_mgr = HcuConfigManager(config_root=bundle_dir)
    mut_snap = mut_mgr.get_default_pool(arch, num_cu)
    assert mut_snap is not None
    e_s, n_s, k_s, _, _ = parse_shape_key("w4a8_int8", "grouped_contiguous", sample_sk)
    mut_res = mut_mgr.lookup(
        family="w4a8_int8", arch=arch, num_cu=num_cu, mode="grouped_contiguous",
        experts=e_s, n=n_s, k=k_s, m=probe_m, record_observation=False,
    )
    assert mut_res is not None
    with bypass_all_configs():
        oracle_sid, _ = h_cls.select_w4a8_n32_schedule(
            gemm_type="grouped_contiguous", experts=e_s, n=n_s, k=k_s,
            rows=probe_m * e_s, cu_count=num_cu,
        )
    assert mut_res.schedule_id != oracle_sid, "Negative single-bucket mutation control failed to detect Default Pool diff"


# ---------------------------------------------------------------------------
# 2. Model Governance: Wildcards, Global-Before-Arch, Extends, Variants & Patch
# ---------------------------------------------------------------------------


def test_model_wildcards_extends_variants_and_patch_truth_table(tmp_path: Path, monkeypatch):
    # 1) Strict <prefix>.* decimal version wildcard rules
    assert validate_alias_pattern("glm-5.*") == ("glm-5.*", True)
    for bad_alias in ("glm*", "glm-5*beta", "glm-5.*.*", ".*"):
        with pytest.raises(ConfigValidationError):
            validate_alias_pattern(bad_alias)

    assert resolve_model_selector("glm-5") == ("glm-5", "", "EXACT")
    assert resolve_model_selector("glm-5.3") == ("glm-5", "", "ALIAS")
    assert resolve_model_selector("glm-5.12") == ("glm-5", "", "VERSION_WILDCARD:glm-5.*")
    assert get_model_info("glm-5.12")["validation"] == "NOT_MODEL_SPECIFIC"
    assert resolve_model_selector("x-3") == ("x3", "", "ALIAS")
    assert resolve_model_selector("x3.2") == ("x3", "", "VERSION_WILDCARD:x3.*")
    assert resolve_model_selector("deepseek-v4.1-flash-1017") == ("deepseek-v4.1-flash", "", "ALIAS")
    assert resolve_model_selector("deepseek-v4.9") == ("deepseek-v4.1-flash", "", "VERSION_WILDCARD:deepseek-v4.*")
    assert resolve_model_selector("step5@skew") == ("step5", "skew", "EXACT")
    assert resolve_model_selector("step3.5@skew") == ("step5", "skew", "ALIAS")

    # Non-decimal suffixes MUST NOT match glm-5.*
    for rejected in ("glm-5.3-instruct", "glm-5.x", "glm-5.", "unknown-model"):
        with pytest.raises(ConfigValidationError):
            resolve_model_selector(rejected)

    # 2) Custom config_root testing global-before-arch fail-fast + single-level extends + variant non-inheritance
    croot = tmp_path / "custom_configs"
    _write_json(croot / "base" / "gfx938_64cu.json", _base_config("gfx938", 64, model="base"))
    _write_json(croot / "base" / "gfx936_80cu.json", _base_config("gfx936", 80, model="base"))

    parent_pol = {
        "w16a16": {
            "dense": {
                "4096:4096": {"ranges": [{"m_min": 1, "m_max": 32, "schedule": "dense_n32_w4", "ctas": 0}]},
                "2048:4096": {"ranges": [{"m_min": 1, "m_max": 32, "schedule": "dense_n64_w4", "ctas": 0}]},
            }
        }
    }
    parent_var = {
        "skew": {
            "description": "parent-only skew",
            "policies": {
                "w16a16": {
                    "dense": {
                        "4096:4096": {"ranges": [{"m_min": 8, "m_max": 16, "schedule": "dense_n128", "ctas": 0}]}
                    }
                }
            },
        }
    }
    parent_cfg = _base_config(
        "gfx938", 64, policies=parent_pol, model="parent-m", aliases=["parent-m.*"], variants=parent_var,
    )
    _write_json(croot / "models" / "parent-m" / "gfx938_64cu.json", parent_cfg)

    # Child overrides 4096:4096 M=[1,8] only and inherits 2048:4096 from parent-m
    child_pol = {
        "w16a16": {
            "dense": {
                "4096:4096": {
                    "default_pool": False,
                    "ranges": [{"m_min": 1, "m_max": 8, "schedule": "dense_n64_w2", "ctas": 0}],
                }
            }
        }
    }
    _write_json(
        croot / "models" / "child-m" / "gfx938_64cu.json",
        _base_config("gfx938", 64, policies=child_pol, model="child-m", extends="parent-m"),
    )

    mgr = HcuConfigManager(config_root=croot)
    # Global-before-arch: parent-m exists globally, NOT on gfx936_80cu -> fails fast under strict=True!
    with pytest.raises(ConfigValidationError, match="gfx936_80cu"):
        mgr.lookup(
            family="w16a16", arch="gfx936", num_cu=80, mode="dense", experts=1,
            n=4096, k=4096, m=8, model="parent-m", strict=True,
        )
    # Under strict=False, logs warning and falls back safely
    assert mgr.lookup(
        family="w16a16", arch="gfx936", num_cu=80, mode="dense", experts=1,
        n=4096, k=4096, m=8, model="parent-m", strict=False,
    ) is None

    # Child inherits parent top-level policies (2048:4096 and unoverridden M=16 on 4096:4096!)
    hit_child = mgr.lookup(
        family="w16a16", arch="gfx938", num_cu=64, mode="dense", experts=1,
        n=4096, k=4096, m=8, model="child-m", strict=True,
    )
    assert hit_child is not None and hit_child.source == "model" and hit_child.schedule_name == "dense_n64_w2"
    hit_inherited = mgr.lookup(
        family="w16a16", arch="gfx938", num_cu=64, mode="dense", experts=1,
        n=4096, k=4096, m=16, model="child-m", strict=True,
    )
    assert hit_inherited is not None and hit_inherited.source == "model_parent" and hit_inherited.schedule_name == "dense_n32_w4"

    # Child MUST NOT inherit parent variants (`child-m@skew` fails with explicit message naming parent-m)
    with pytest.raises(ConfigValidationError, match="Parent 'parent-m'"):
        get_model_info("child-m@skew", config_root=croot)

    # Inline variant sparse M-interval override on parent-m@skew: M=12 hits skew (`dense_n128`), M=4 falls through to top-level (`dense_n32_w4`)!
    hit_var = mgr.lookup(
        family="w16a16", arch="gfx938", num_cu=64, mode="dense", experts=1,
        n=4096, k=4096, m=12, model="parent-m@skew", strict=True,
    )
    assert hit_var is not None and hit_var.source == "model_variant" and hit_var.schedule_name == "dense_n128"
    hit_fall = mgr.lookup(
        family="w16a16", arch="gfx938", num_cu=64, mode="dense", experts=1,
        n=4096, k=4096, m=4, model="parent-m@skew", strict=True,
    )
    assert hit_fall is not None and hit_fall.source == "model" and hit_fall.schedule_name == "dense_n32_w4"

    # 3) meta.kind = "patch" vs "model" truth table
    patch_cfg = _base_config(
        "gfx938", 64, kind="patch", model="parent-m",
        policies={
            "w16a16": {
                "dense": {
                    "4096:4096": {"ranges": [{"m_min": 4, "m_max": 4, "schedule": "dense_n64_w4", "ctas": 0}]}
                }
            }
        },
    )
    patch_cfg["meta"]["base_policy_digest"] = compute_config_id(parent_cfg)
    patch_fp = _write_json(tmp_path / "hotfix_patch.json", patch_cfg)

    # Patch without HUMMING_TUNE_MODEL -> hard error even when strict=False
    with pytest.raises(ConfigValidationError, match="requires HUMMING_TUNE_MODEL"):
        mgr.lookup(
            family="w16a16", arch="gfx938", num_cu=64, mode="dense", experts=1,
            n=4096, k=4096, m=4, config_path=patch_fp, model="", strict=False,
        )
    # Patch with wrong model -> hard error
    with pytest.raises(ConfigValidationError, match="does not match"):
        mgr.lookup(
            family="w16a16", arch="gfx938", num_cu=64, mode="dense", experts=1,
            n=4096, k=4096, m=4, config_path=patch_fp, model="child-m", strict=False,
        )
    # Patch with matching model overlays M=4 and preserves official model on M=16
    hit_p4 = mgr.lookup(
        family="w16a16", arch="gfx938", num_cu=64, mode="dense", experts=1,
        n=4096, k=4096, m=4, config_path=patch_fp, model="parent-m", strict=True,
    )
    assert hit_p4 is not None and hit_p4.source == "external_patch" and hit_p4.schedule_name == "dense_n64_w4"
    hit_p16 = mgr.lookup(
        family="w16a16", arch="gfx938", num_cu=64, mode="dense", experts=1,
        n=4096, k=4096, m=16, config_path=patch_fp, model="parent-m", strict=True,
    )
    assert hit_p16 is not None and hit_p16.source == "model" and hit_p16.schedule_name == "dense_n32_w4"

    # External meta.kind="model" with @skew activates external file's own variants.skew!
    ext_model_fp = _write_json(tmp_path / "ext_parent.json", parent_cfg)
    hit_ext_var = mgr.lookup(
        family="w16a16", arch="gfx938", num_cu=64, mode="dense", experts=1,
        n=4096, k=4096, m=12, config_path=ext_model_fp, model="parent-m@skew", strict=True,
    )
    assert hit_ext_var is not None and hit_ext_var.source == "external_variant" and hit_ext_var.schedule_name == "dense_n128"


def test_family_abi_isolation_and_registry_extensibility(tmp_path: Path):
    # 1) family_abi mismatch isolates ONLY the mismatched family in STRICT=0, fails in STRICT=1
    abi_cfg = _base_config(
        "gfx938",
        64,
        family_abi={"w16a16": 99, "w8a8_int8": 1},
        policies={
            "w16a16": {"dense": {"4096:4096": {"ranges": [{"m_min": 8, "m_max": 8, "schedule": "dense_n64_w4", "ctas": 0}]}}},
            "w8a8_int8": {"dense": {"4096:4096": {"ranges": [{"m_min": 8, "m_max": 8, "schedule": "w8_dense_n64_w4", "ctas": 0}]}}},
        },
    )
    abi_fp = _write_json(tmp_path / "abi_mismatch.json", abi_cfg)
    rep0 = validate_config(abi_fp, arch="gfx938", num_cu=64, strict=False)
    assert rep0.ok and rep0.isolated_families == ["w16a16"] and rep0.shape_count == 1
    rep1 = validate_config(abi_fp, arch="gfx938", num_cu=64, strict=True)
    assert not rep1.ok and any("family_abi" in e for e in rep1.errors)

    # 2) Registry Extensibility: register virtual target 'gfx950' + virtual family 'mxfp4_test' with tombstone
    def _resolve_mxfp4(raw):
        table = {0: "auto", 1: "mxfp4_n32_fast", 2: "mxfp4_legacy_dep"}
        if isinstance(raw, int) and raw in table:
            return raw, table[raw]
        for k, v in table.items():
            if str(raw).strip().lower() == v:
                return k, v
        raise ConfigValidationError(f"unknown mxfp4 schedule {raw!r}")

    def _validate_mxfp4(**kwargs):
        if kwargs["n"] % 32 != 0 or kwargs["k"] % 64 != 0:
            return ["mxfp4_test requires N%32==0 and K%64==0"]
        return []

    try:
        TARGET_REGISTRY.register(
            TargetSpec(
                arch="gfx950",
                supported_num_cu=(128,),
                default_num_cu=128,
                wave_size=64,
                max_smem_bytes=64 * 1024,
                l2_cache_mb=32.0,
                hbm_bandwidth_gbps=4800.0,
                sustained_hbm_gbps=3800.0,
                mmac_tops=MappingProxyType({"mxfp4": 6000.0, "bfloat16": 1500.0}),
                features=frozenset({"mxfp4_mmac", "bf16_mmac"}),
                description="Virtual next-gen HCU target",
            )
        )
        FAMILY_REGISTRY.register(
            FamilySpec(
                name="mxfp4_test",
                current_abi=1,
                supported_modes=("dense", "grouped_masked"),
                required_features=frozenset({"mxfp4_mmac"}),
                allowed_out_dtypes=("bfloat16",),
                source_files=(),
                elem_weight_bytes=0.5,
                elem_act_bytes=0.5,
                peak_tops_key="mxfp4",
                resolve_schedule_fn=_resolve_mxfp4,
                validate_entry_fn=_validate_mxfp4,
                lifecycle_overrides=MappingProxyType({
                    1: ScheduleLifecycle(1, "mxfp4_n32_fast", status="ACTIVE"),
                    2: ScheduleLifecycle(2, "mxfp4_legacy_dep", status="DEPRECATED", replacement="mxfp4_n32_fast"),
                }),
                tombstones=MappingProxyType({
                    9: ScheduleLifecycle(9, "mxfp4_removed_v0", status="REMOVED", removed_in="1.1", replacement="mxfp4_n32_fast"),
                }),
            )
        )

        caps = introspect_capabilities(target_filter="gfx950")
        assert [t["arch"] for t in caps["targets"]] == ["gfx950"]
        assert "mxfp4_test" in [f["family"] for f in caps["families"]]

        v_cfg = {
            "schema_version": SCHEMA_VERSION,
            "schedule_version": SCHEDULE_VERSION,
            "name": "virtual_gfx950",
            "target": {"arch": "gfx950", "num_cu": 128},
            "meta": {
                "kind": "model",
                "model": "nextgen-llm",
                "precisions": ["mxfp4_test"],
                "family_abi": {"mxfp4_test": 1},
            },
            "policies": {
                "mxfp4_test": {
                    "dense": {
                        "4096:4096": {
                            "ranges": [{"m_min": 1, "m_max": 64, "schedule": "mxfp4_n32_fast", "ctas": 0}]
                        }
                    }
                }
            },
        }
        v_fp = _write_json(tmp_path / "gfx950_128cu.json", v_cfg)
        rep_v = validate_config(v_fp, arch="gfx950", num_cu=128)
        assert rep_v.ok, rep_v.errors

        # Deprecated schedule fails when forbid_deprecated=True
        v_cfg["policies"]["mxfp4_test"]["dense"]["4096:4096"]["ranges"][0]["schedule"] = "mxfp4_legacy_dep"
        v_dep_fp = _write_json(tmp_path / "gfx950_dep.json", v_cfg)
        assert validate_config(v_dep_fp, arch="gfx950", num_cu=128, forbid_deprecated=False).ok
        assert not validate_config(v_dep_fp, arch="gfx950", num_cu=128, forbid_deprecated=True).ok

        # Tombstoned schedule ID 9 fails immediately with replacement hint
        v_cfg["policies"]["mxfp4_test"]["dense"]["4096:4096"]["ranges"][0]["schedule"] = 9
        v_tomb_fp = _write_json(tmp_path / "gfx950_tomb.json", v_cfg)
        rep_tomb = validate_config(v_tomb_fp, arch="gfx950", num_cu=128)
        assert not rep_tomb.ok and any("REMOVED" in e and "mxfp4_n32_fast" in e for e in rep_tomb.errors)
    finally:
        FAMILY_REGISTRY.unregister("mxfp4_test")
        TARGET_REGISTRY.unregister("gfx950")


# ---------------------------------------------------------------------------
# 3. Error vs Warning Matrix & Runtime Overrides (Preserved & Extended)
# ---------------------------------------------------------------------------


def test_error_vs_warning_matrix_strict_0_vs_1(tmp_path: Path):
    assert not validate_config(tmp_path / "missing.json").ok

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    assert not validate_config(bad_json).ok

    bad_ver = _base_config()
    bad_ver["schema_version"] = 99
    bad_ver["schedule_version"] = 2
    rep = validate_config(_write_json(tmp_path / "bad_ver.json", bad_ver))
    assert not rep.ok
    assert any("schema_version" in e for e in rep.errors)
    assert any("schedule_version" in e for e in rep.errors)

    cfg_938 = _write_json(tmp_path / "c938.json", _base_config(arch="gfx938", num_cu=64))
    assert not validate_config(cfg_938, arch="gfx936", num_cu=80).ok
    assert not validate_config(cfg_938, arch="gfx938", num_cu=80).ok
    assert validate_config(cfg_938, arch="gfx938", num_cu=64).ok

    overlap = _base_config(
        policies={
            "w16a16": {
                "dense": {
                    "4096:4096": {
                        "ranges": [
                            {"m_min": 1, "m_max": 16, "schedule": "dense_n32_w4", "ctas": 0},
                            {"m_min": 16, "m_max": 32, "schedule": "dense_n64_w4", "ctas": 0},
                        ]
                    }
                }
            }
        }
    )
    rep_ov = validate_config(_write_json(tmp_path / "overlap.json", overlap))
    assert not rep_ov.ok and any("overlapping" in e for e in rep_ov.errors)

    # Cross-family namespace isolation & strict .cu legality checks
    assert validate_schedule_entry(
        family="w4a8_int8", arch="gfx936", mode="dense", experts=1, n=4096, k=4096,
        m_min=128, m_max=128, schedule_id=29, ctas=0,
    )
    assert validate_schedule_entry(
        family="w16a16", arch="gfx936", mode="dense", experts=1, n=4096, k=4096,
        m_min=16, m_max=16, schedule_id=50, ctas=0,
    )
    assert validate_schedule_entry(
        family="w4a16_bf16", arch="gfx936", mode="dense", experts=1, n=4096, k=4096,
        m_min=16, m_max=16, schedule_id=42, ctas=0,
    )
    assert validate_schedule_entry(
        family="w8a8_fp8", arch="gfx936", mode="dense", experts=1, n=4096, k=4096,
        m_min=128, m_max=128, schedule_id=10, ctas=0,
    )

    # L3 source_sha drift: non-fatal warning under strict=False and strict=True (harmless .cu edits safe);
    # hard error when check_source_drift=True (--check-source-drift CI gate)
    drifted = _base_config(
        policies={
            "w16a16": {"dense": {"4096:4096": {"ranges": [{"m_min": 16, "m_max": 16, "schedule": "dense_n32_w4", "ctas": 0}]}}}
        },
        fps={"w16a16": "000000000000"},
    )
    drifted_p = _write_json(tmp_path / "drift.json", drifted)
    rep_soft = validate_config(drifted_p, arch="gfx936", num_cu=80, strict=False)
    assert rep_soft.ok and rep_soft.fingerprint_mismatches == ["w16a16"]
    rep_strict_l12 = validate_config(drifted_p, arch="gfx936", num_cu=80, strict=True)
    assert rep_strict_l12.ok and rep_strict_l12.fingerprint_mismatches == ["w16a16"]
    rep_drift_gate = validate_config(drifted_p, arch="gfx936", num_cu=80, check_source_drift=True)
    assert not rep_drift_gate.ok and any("drift" in e for e in rep_drift_gate.errors)


def test_exact_point_no_extrapolation_and_runtime_overrides(tmp_path: Path, monkeypatch, caplog):
    from humming.ops.hip_w16a16 import W16A16ScheduleId

    cfg_dir = tmp_path / "configs"
    _write_json(
        cfg_dir / "gfx936_80cu.json",
        _base_config(
            arch="gfx936",
            num_cu=80,
            policies={
                "w4a8_int8": {"dense": {"4096:4096": {"ranges": [{"m_min": 8, "m_max": 8, "schedule": "w8_dense_n64_w2", "ctas": 0, "ctas_mode": "abs"}]}}},
                "w8a8_int8": {"dense": {"4096:4096": {"ranges": [{"m_min": 16, "m_max": 16, "schedule": "w8_dense_n128", "ctas": 0, "ctas_mode": "abs"}]}}},
                "w4a16_bf16": {"dense": {"4096:4096:g128": {"ranges": [{"m_min": 16, "m_max": 16, "schedule": "slider_bm64_8kb", "ctas": 160, "ctas_mode": "abs"}]}}},
                "w16a16": {"dense": {"4096:4096": {"ranges": [{"m_min": 8, "m_max": 8, "schedule": "dense_n128", "ctas": 0, "ctas_mode": "abs"}]}}},
            },
        ),
    )
    _write_json(
        cfg_dir / "gfx938_64cu.json",
        _base_config(
            arch="gfx938",
            num_cu=64,
            policies={
                "w8a8_fp8": {"dense": {"4096:4096": {"ranges": [{"m_min": 512, "m_max": 512, "schedule": "static_bm128_nw8_bk128_gn0", "ctas": 0, "ctas_mode": "abs"}]}}}
            },
        ),
    )

    base_w4_m8 = Gfx936Heuristics.select_w4a8_n32_schedule(gemm_type="dense", experts=1, n=4096, k=4096, rows=8, cu_count=80)
    base_w4_m7 = Gfx936Heuristics.select_w4a8_n32_schedule(gemm_type="dense", experts=1, n=4096, k=4096, rows=7, cu_count=80)
    base_w4_m9 = Gfx936Heuristics.select_w4a8_n32_schedule(gemm_type="dense", experts=1, n=4096, k=4096, rows=9, cu_count=80)

    monkeypatch.setenv("HUMMING_TUNE_CONFIG", str(cfg_dir))
    with caplog.at_level(logging.INFO, logger="humming.tune.hcu_config"):
        assert Gfx936Heuristics.select_w4a8_n32_schedule(gemm_type="dense", experts=1, n=4096, k=4096, rows=8, cu_count=80) == (int(W4A8ScheduleId.W8_DENSE_N64_W2), 0)
        assert Gfx936Heuristics.select_w4a8_n32_schedule(gemm_type="dense", experts=1, n=4096, k=4096, rows=7, cu_count=80) == base_w4_m7
        assert Gfx936Heuristics.select_w4a8_n32_schedule(gemm_type="dense", experts=1, n=4096, k=4096, rows=9, cu_count=80) == base_w4_m9
        assert Gfx936Heuristics.select_w8a8_n32_schedule(gemm_type="dense", experts=1, n=4096, k=4096, rows=16, cu_count=80) == (int(W8A8ScheduleId.W8_DENSE_N128), 0)
        assert Gfx936Heuristics.select_w4a16_n32_schedule(gemm_type="dense", experts=1, n=4096, k=4096, group_size=128, rows=16, cu_count=80) == (int(W4A16ScheduleId.SLIDER_BM64_8KB), 160)
        assert Gfx936Heuristics.select_w16a16_n32_schedule(gemm_type="dense", experts=1, n=4096, k=4096, rows=8, cu_count=80) == (int(W16A16ScheduleId.DENSE_N128), 0)
        assert Gfx938Heuristics.select_w8a8_n32_schedule(gemm_type="dense", experts=1, n=4096, k=4096, rows=512, cu_count=64, is_fp8=True, is_compact_fp8=False) == (int(W8A8ScheduleId.STATIC_BM128_NW8_BK128_GN0), 0)
        assert Gfx938Heuristics.select_w8a8_n32_schedule(gemm_type="dense", experts=1, n=4096, k=4096, rows=512, cu_count=64, is_fp8=True, is_compact_fp8=True) == (0, 0)

        with bypass_external_config():
            assert Gfx936Heuristics.select_w4a8_n32_schedule(gemm_type="dense", experts=1, n=4096, k=4096, rows=8, cu_count=80) == base_w4_m8

    # Official HUMMING_TUNE_MODEL=step5@skew runtime override test
    monkeypatch.delenv("HUMMING_TUNE_CONFIG", raising=False)
    monkeypatch.setenv("HUMMING_TUNE_MODEL", "step5@skew")
    get_config_manager().reset()
    sched_skew, ctas_skew = Gfx938Heuristics.select_w4a8_n32_schedule(
        gemm_type="grouped_masked", experts=11, n=3072, k=4096, rows=11 * 16, valid_shape_m=176, cu_count=64,
    )
    assert sched_skew == int(W4A8ScheduleId.SLIDER_BM32_BK128)
    assert ctas_skew > 0
    # When valid_shape_m == 0 on grouped_masked (rows=E*cap=11*64), built-in model layer yields to dynamic SLIDER_ADAPT!
    sched_dyn, _ = Gfx938Heuristics.select_w4a8_n32_schedule(
        gemm_type="grouped_masked", experts=11, n=3072, k=4096, rows=11 * 64, valid_shape_m=0, cu_count=64,
    )
    assert sched_dyn == int(W4A8ScheduleId.SLIDER_ADAPT)


# ---------------------------------------------------------------------------
# 4. Model Onboarding (plan), 6-Dim Activation Audit, Consolidate & Report
# ---------------------------------------------------------------------------


def test_model_onboarding_plan_activation_audit_consolidate_report_and_migrate(tmp_path: Path):
    hf_fp = _synthetic_step5_hf_config(tmp_path)
    plan_dir = tmp_path / "step5_onboard"

    # 1) Missing scope= when dp > 1 records an explicit ambiguity
    plan_amb = build_model_plan(
        hf_config_path=hf_fp,
        model_id="step5",
        arch="gfx938",
        num_cu=64,
        p_spec_raw="dp8 ep8 chunk=16384",
        d_spec_raw="dp4 tp4 ep16 bs=1..128",
        output_dir=plan_dir,
    )
    amb_fields = {a["field"] for a in plan_amb["ambiguities"]}
    assert any("scope" in f for f in amb_fields)

    # 2) Explicit scope= + qkv_fusion override -> zero ambiguities + 6-dim activation audit
    trace_fp = tmp_path / "canary_trace" / "rank0.jsonl"
    trace_fp.parent.mkdir(parents=True, exist_ok=True)
    trace_fp.write_text(
        json.dumps({
            "version": 1, "family": "w8a8_int8", "arch": "gfx938", "num_cu": 64,
            "gemm_type": "dense", "experts": 1, "n": 4096, "k": 8192,
            "a_dtype": "int8", "b_dtype": "int8", "out_dtype": "bfloat16",
            "group_size": 0, "block_size": 0, "rank": 0, "count": 20,
            "m_counts": {"16": 20}, "valid_m_counts": {}, "counts_samples": [],
            "graph_captured": False, "observed_schedules": {}, "observed_sources": {"model": 20},
        }) + "\n",
        encoding="utf-8",
    )
    plan = build_model_plan(
        hf_config_path=hf_fp,
        model_id="step5",
        arch="gfx938",
        num_cu=64,
        p_spec_raw="dp8 ep8 chunk=16384 scope=per-dp",
        d_spec_raw="dp4 tp4 ep16 bs=1..128 scope=global; dp8 tp4 ep32 bs=1..128 scope=per-dp",
        overrides={"qkv_fusion": "fused"},
        trace_path=trace_fp,
        output_dir=plan_dir,
    )
    assert plan["ambiguities"] == []
    assert plan["workloads_count"] >= 20
    assert plan["skew_workloads_count"] >= 4
    assert plan["trace_reconciliation"] is not None
    assert (plan_dir / "model_plan.json").is_file()
    assert (plan_dir / "workloads.jsonl").is_file()
    assert (plan_dir / "workloads_skew.jsonl").is_file()

    # Check 6-dim activation audit classifications:
    # - w4a8_int8 / w8a8_int8 with swiglu_limits=7.0 -> FAST_PATH_HIT (silu_quant.cu::humming_silu_mul_token_i8)
    # - w16a16 with swiglu_limits=7.0 -> FALLBACK_RISK / FUSION_OPPORTUNITY
    act_by_fam = {a["downstream_family"]: a["classification"] for a in plan["activation_audit"]}
    assert act_by_fam["w4a8_int8"] == "FAST_PATH_HIT"
    assert act_by_fam["w16a16"] in ("FALLBACK_RISK", "FUSION_OPPORTUNITY")
    # Router gate with need_fp32_gate=True must not be scheduled for HCU quantization/tuning
    router_ops = [op for op in plan["operators"] if op["role"] == "moe.router_gate"]
    assert router_ops and router_ops[0]["integration_action"] in ("UNSUPPORTED", "SKIP")

    # 3) Consolidate main + skew into single model JSON with inline variants.skew
    raw_main = _write_json(
        tmp_path / "raw_main.json",
        _base_config(
            "gfx938", 64, model="step5",
            policies={
                "w4a8_int8": {
                    "grouped_masked": {
                        "11:3072:4096": {
                            "ranges": [
                                {"m_min": 1, "m_max": 1, "schedule": "masked_splitk4_n32", "ctas": 4, "ctas_mode": "per_cu"},
                                {"m_min": 2, "m_max": 2, "schedule": "masked_splitk4_n32", "ctas": 4, "ctas_mode": "per_cu"},
                            ]
                        }
                    }
                }
            },
        ),
    )
    raw_skew = _write_json(
        tmp_path / "raw_skew.json",
        _base_config(
            "gfx938", 64, model="step5",
            policies={
                "w4a8_int8": {
                    "grouped_masked": {
                        "11:3072:4096": {
                            "ranges": [
                                {"m_min": 8, "m_max": 16, "schedule": "slider_bm32_bk128", "ctas": 3, "ctas_mode": "per_cu"},
                            ]
                        }
                    }
                }
            },
        ),
    )
    cons_fp = plan_dir / "gfx938_64cu.json"
    cons_res = consolidate_config(
        raw_main, output_path=cons_fp, model="step5", aliases=["step-5", "step5.*"], skew_config_path=raw_skew,
    )
    assert cons_res["ok"] and cons_res["variants"] == ["skew"] and cons_res["bucket_count"] == 1

    # 4) Render 8-section Integration Report + Deployment Guide Card
    rep_res = render_integration_report(plan_dir, config_path=cons_fp)
    assert rep_res["ok"] and rep_res["status"] == "VERIFIED"
    rep_md = Path(rep_res["report_path"]).read_text(encoding="utf-8")
    for sec in ("## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6.", "## 7.", "## 8."):
        assert sec in rep_md, f"missing section {sec} in integration_report.md"
    assert "HUMMING_TUNE_CONFIG" in rep_md and "explain --env --check" in rep_md

    # 5) Migrate dry-run & apply
    mig_preview = migrate_configs(cons_fp, dry_run=True)
    assert mig_preview["dry_run"] is True
    mig_dir = tmp_path / "migrated_out"
    mig_apply = migrate_configs(cons_fp, output_dir=mig_dir, family="w4a8_int8", to_abi=1, dry_run=False)
    assert mig_apply["dry_run"] is False and (mig_dir / "gfx938_64cu.json").is_file()


# ---------------------------------------------------------------------------
# 5. Recorder, Priority Queue, CLI & Skill Anti-Rot Contract Tests
# ---------------------------------------------------------------------------


class _NoSyncLayoutStub:
    def detach(self):
        raise AssertionError("FORBIDDEN .detach() during HIP Graph capture!")

    def cpu(self):
        raise AssertionError("FORBIDDEN .cpu() during HIP Graph capture!")

    def tolist(self):
        raise AssertionError("FORBIDDEN .tolist() during HIP Graph capture!")

    def item(self):
        raise AssertionError("FORBIDDEN .item() during HIP Graph capture!")


def test_recorder_sharding_reservoir_and_graph_no_sync(tmp_path: Path, monkeypatch, caplog):
    assert not is_recording_enabled()
    trace_dir = tmp_path / "traces"
    monkeypatch.setenv("RANK", "0")
    rec0 = HcuWorkloadRecorder(trace_dir, max_counts_samples=32, initial_keep=8, seed=123)
    for step in range(40):
        cnts = torch.tensor([step % 16, (step + 1) % 16, 4, 2], dtype=torch.int32)
        rec0.record(
            family="w4a8_int8", arch="gfx936", num_cu=80, gemm_type="grouped_masked",
            experts=4, n=4096, k=4096, rows=64, valid_shape_m=32,
            expert_layout=cnts, capturing=False, selected_schedule=5, selected_ctas=160, source="model",
        )
    p0 = rec0.flush()
    assert p0 is not None and p0.is_file() and "-rank0-" in p0.name

    monkeypatch.setenv("RANK", "1")
    rec1 = HcuWorkloadRecorder(trace_dir, max_counts_samples=32, initial_keep=8, seed=456)
    rec1.record(
        family="w4a8_int8", arch="gfx936", num_cu=80, gemm_type="grouped_masked",
        experts=4, n=4096, k=4096, rows=64, valid_shape_m=32,
        expert_layout=torch.tensor([16, 0, 0, 1], dtype=torch.int32),
        capturing=False, selected_schedule=5, selected_ctas=160, source="model",
    )
    p1 = rec1.flush()
    assert p1 is not None and p1 != p0 and "-rank1-" in p1.name

    merged = merge_trace_dir(trace_dir)
    assert len(merged) == 1 and merged[0].count == 41 and len(merged[0].rank_counts[0]) == 32

    g_dir = tmp_path / "graph_trace"
    rec_g = HcuWorkloadRecorder(g_dir)
    with caplog.at_level(logging.WARNING, logger="humming.tune.recorder"):
        rec_g.record(
            family="w16a16", arch="gfx936", num_cu=80, gemm_type="grouped_masked",
            experts=4, n=4096, k=4096, rows=64, valid_shape_m=16,
            expert_layout=_NoSyncLayoutStub(),  # type: ignore[arg-type]
            capturing=True, selected_schedule=30, selected_ctas=240, source="analytical",
        )
        rec_g.flush()
    assert any("HIP Graph capture" in r.message for r in caplog.records)
    assert merge_trace_dir(g_dir)[0].graph_captured is True


def test_priority_queue_and_cli_contract(tmp_path: Path, capsys):
    assert _in_torch_dtype("bfloat16", torch.float32) == torch.bfloat16
    assert _in_torch_dtype("float16", torch.float32) == torch.float16
    ref_fp8 = torch.ones((16, 128), dtype=torch.bfloat16) * 1.5
    assert not _outputs_close(torch.zeros_like(ref_fp8), ref_fp8, "w8a8_fp8", torch.bfloat16, 4096)

    cfg_split = _base_config(
        policies={
            "w16a16": {
                "dense": {
                    "4096:4096": {
                        "m_min": 1, "ctas_mode": "per_cu",
                        "buckets": [[32, "dense_n32_w4", 0], [None, "prefill_bm128_bn256_bk32_gn0", 0]],
                    }
                }
            }
        }
    )
    _merge_committed_outcome(
        cfg_split,
        TaskOutcome(
            family="w16a16", mode="dense", shape_key="4096:4096", target_m=8, m_bucket_val=8,
            state="COMMITTED", winner_schedule=6, winner_name="dense_n64_w2", winner_ctas=0,
        ),
    )
    ranges = cfg_split["policies"]["w16a16"]["dense"]["4096:4096"]["ranges"]
    assert [(r["m_min"], r["m_max"], r["schedule"]) for r in ranges] == [
        (1, 7, "dense_n32_w4"),
        (8, 8, "dense_n64_w2"),
        (9, 32, "dense_n32_w4"),
        (33, None, "prefill_bm128_bn256_bk32_gn0"),
    ]

    # Test capabilities --json, list --json, info --json, explain --env --check --json, doctor --json
    assert cli_main(["capabilities", "--json"]) == 0
    caps = json.loads(capsys.readouterr().out)
    assert caps["capabilities_api_version"] == 1
    assert {"plan", "run", "bench", "report", "consolidate", "doctor", "migrate"} <= set(caps["subcommands"])

    assert cli_main(["list", "--json"]) == 0
    lst = json.loads(capsys.readouterr().out)
    assert {m["model"] for m in lst["models"]} == {"x3", "deepseek-v4.1-flash", "glm-5", "step5"}

    assert cli_main(["info", "step5@skew", "--json"]) == 0
    inf = json.loads(capsys.readouterr().out)
    assert inf["model"] == "step5" and inf["variant"] == "skew"

    assert cli_main(["explain", "--env", "--check", "--arch", "gfx938", "--model", "glm-5.3", "--json"]) == 0
    env_exp = json.loads(capsys.readouterr().out)
    assert env_exp["ok"] and env_exp["active_layers"][0]["model_id"] == "glm-5"

    assert cli_main(["doctor", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True


def test_skill_anti_rot_contract_and_banned_codenames():
    """Verify every CLI example, env var, JSON snippet, link, and codename across .agent/ and configs."""
    skill_root = REPO_ROOT / ".agent"
    assert (skill_root / "skills" / "humming-autotune" / "SKILL.md").is_file()

    parser = build_parser()
    allowed_envs = {e["name"] for e in ENV_VAR_SPECS}
    # Build banned tokens dynamically so this test file itself stays 100% free of literal banned strings!
    banned_parts = [
        "GLM-" + "XT",
        "spark-" + "x3",
        "nmz" + "26",
        r"\b" + "nmz" + r"\b",
        "Shao" + "Bo",
    ]
    banned_re = re.compile("(" + "|".join(banned_parts) + ")", re.IGNORECASE)

    # Scan .agent/ markdown files
    parsed_cmds = 0
    for md in sorted(skill_root.rglob("*.md")):
        txt = md.read_text(encoding="utf-8")
        m_ban = banned_re.search(txt)
        assert m_ban is None, f"banned codename {m_ban.group(0)!r} in {md}"

        for env_name in re.findall(r"\bHUMMING_[A-Z0-9_]+\b", txt):
            assert env_name in allowed_envs, f"undocumented env var {env_name} in {md}"

        for link_m in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", txt):
            href = link_m.group(1).split("#", 1)[0]
            if href and not href.startswith(("http://", "https://", "file://")):
                assert (md.parent / href).resolve().exists(), f"broken relative link {href} in {md}"

        for block_m in re.finditer(r"```(json|bash)\n(.*?)```", txt, re.DOTALL):
            lang, body = block_m.group(1), block_m.group(2)
            if lang == "json":
                doc_json = json.loads(body)
                if isinstance(doc_json, dict) and "schema_version" in doc_json and "policies" in doc_json:
                    snap_j, rep_j = _compile_config_dict(
                        doc_json, source="external", path=f"<skill:{md.name}>", strict=True,
                    )
                    assert snap_j is not None and rep_j.ok, f"Skill JSON snippet failed schema compile: {rep_j.errors}"
            elif lang == "bash":
                joined = re.sub(r"\\\n\s*", " ", body)
                for raw_line in joined.splitlines():
                    line = raw_line.strip()
                    if line.startswith("humming-tune "):
                        parsed_ns = parser.parse_args(shlex.split(line)[1:])
                        parsed_cmds += 1
                        if getattr(parsed_ns, "command", None) == "plan":
                            if getattr(parsed_ns, "p", None):
                                assert parse_phase_specs(parsed_ns.p, "prefill")
                            if getattr(parsed_ns, "d", None):
                                assert parse_phase_specs(parsed_ns.d, "decode")
                        if getattr(parsed_ns, "command", None) == "info" and getattr(parsed_ns, "selector", None):
                            canon, _, match_type = resolve_model_selector(parsed_ns.selector)
                            if parsed_ns.selector == "glm-5.12":
                                assert canon == "glm-5" and match_type.startswith("VERSION_WILDCARD")

    assert parsed_cmds >= 20

    # Verify Skill activation manual stays strictly aligned with onboarding.py classifications & thresholds
    act_md = (skill_root / "skills" / "humming-autotune" / "references" / "activation-optimization.md").read_text(encoding="utf-8")
    for cls_name in ACTIVATION_CLASSIFICATIONS:
        assert cls_name in act_md, f"activation-optimization.md missing classification {cls_name}"
    assert f"{int(ACTIVATION_CHAIN_ESCALATE_SHARE_PCT)}%" in act_md
    assert f"{int(ACTIVATION_BW_ESCALATE_MAX_PCT)}%" in act_md
    assert f"{int(ACTIVATION_BW_ROOFLINE_STOP_PCT)}%" in act_md
    assert "humming_silu_mul_token_fp8" not in act_md

    # Also verify zero banned codenames across all official JSON configs and humming/tune/*.py
    for scan_dir in (_BUILTIN_CONFIG_DIR, REPO_ROOT / "humming" / "tune"):
        for fp in sorted(scan_dir.rglob("*")):
            if fp.is_file() and not fp.name.startswith(".") and fp.suffix in (".json", ".py", ".md"):
                txt = fp.read_text(encoding="utf-8")
                m_ban = banned_re.search(txt)
                assert m_ban is None, f"banned codename {m_ban.group(0)!r} in {fp}"


# ---------------------------------------------------------------------------
# 6. Real-Silicon HCU E2E Tests (Record -> Tune -> Bench 1-GPU & Multi-GPU -> Deploy)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _is_hcu(), reason="Requires live Hygon HCU device")
def test_e2e_hcu_record_correctness_suite_tune_validate_and_deploy(tmp_path: Path, monkeypatch):
    from humming.jit.hip import device_arch, device_cu_count
    from humming.ops.hip_w4a8 import hip_w4a8_gemm, pack_w4a8_n32
    from humming.ops.hip_w4a16 import hip_w4a16_gemm, pack_w4a16_n32, pack_w4a16_scale
    from humming.ops.hip_w8a8 import hip_w8a8_gemm, pack_w8a8_n32
    from humming.ops.hip_w16a16 import ensure_w16a16_workspace, hip_w16a16_gemm, pack_w16a16_n32

    dev = torch.device("cuda", 0)
    arch = device_arch(dev)
    num_cu = device_cu_count(dev)
    trace_dir = tmp_path / "live_trace"
    monkeypatch.setenv("HUMMING_RECORD_SHAPES", str(trace_dir))
    rec = refresh_recorder_from_env()
    assert rec is not None and is_recording_enabled()

    torch.manual_seed(0)
    n, k = 1024, 1024

    x16 = torch.randn((16, k), dtype=torch.bfloat16, device=dev) * 0.2
    w16 = torch.randn((n, k), dtype=torch.bfloat16, device=dev) * 0.2
    wp16 = pack_w16a16_n32(w16)
    ensure_w16a16_workspace(dev, 16 * 1024 * 1024)
    y16_base = hip_w16a16_gemm(x16, wp16, gemm_type="dense", logical_n=n)

    xm16 = torch.randn((4, 16, k), dtype=torch.bfloat16, device=dev) * 0.2
    wm16 = pack_w16a16_n32(torch.randn((4, n, k), dtype=torch.bfloat16, device=dev) * 0.2)
    counts16 = torch.tensor([8, 4, 0, 12], dtype=torch.int32, device=dev)
    out_m16 = torch.zeros((4, 16, n), dtype=torch.bfloat16, device=dev)
    hip_w16a16_gemm(xm16, wm16, gemm_type="grouped_masked", logical_n=n, expert_layout=counts16, outputs=out_m16, valid_shape_m=24)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        hip_w16a16_gemm(xm16, wm16, gemm_type="grouped_masked", logical_n=n, expert_layout=counts16, outputs=out_m16, valid_shape_m=24)
    g.replay()

    x8 = torch.randint(-32, 33, (16, k), dtype=torch.int8, device=dev)
    q4 = torch.randint(1, 16, (n, k), dtype=int)
    words = torch.zeros((n, k // 8), dtype=torch.int32)
    for j in range(8):
        words |= (q4[:, j::8].to(torch.int32) & 15) << (4 * j)
    wp4 = pack_w4a8_n32(words.to(dev))
    sa = torch.full((16,), 0.02, dtype=torch.float32, device=dev)
    sb = torch.full((n,), 0.03, dtype=torch.float32, device=dev)
    y4_base = hip_w4a8_gemm(x8, wp4, sa, sb, gemm_type="dense")

    xm4 = torch.randint(-32, 33, (4, 16, k), dtype=torch.int8, device=dev)
    wm4 = pack_w4a8_n32(words.unsqueeze(0).expand(4, -1, -1).contiguous().to(dev))
    sam4 = torch.full((4, 16), 0.02, dtype=torch.float32, device=dev)
    sbm4 = torch.full((4, n), 0.03, dtype=torch.float32, device=dev)
    out_m4 = torch.zeros((4, 16, n), dtype=torch.bfloat16, device=dev)
    hip_w4a8_gemm(xm4, wm4, sam4, sbm4, gemm_type="grouped_masked", expert_layout=counts16, outputs=out_m4)
    g4 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g4):
        hip_w4a8_gemm(xm4, wm4, sam4, sbm4, gemm_type="grouped_masked", expert_layout=counts16, outputs=out_m4)
    g4.replay()

    wp8 = pack_w8a8_n32(torch.randint(-32, 33, (n, k), dtype=torch.int8, device=dev))
    y8_base = hip_w8a8_gemm(x8, wp8, sa, sb, gemm_type="dense")

    wm8 = pack_w8a8_n32(torch.randint(-32, 33, (4, n, k), dtype=torch.int8, device=dev))
    out_m8 = torch.zeros((4, 16, n), dtype=torch.bfloat16, device=dev)
    hip_w8a8_gemm(xm4, wm8, sam4, sbm4, gemm_type="grouped_masked", expert_layout=counts16, outputs=out_m8)
    g8 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g8):
        hip_w8a8_gemm(xm4, wm8, sam4, sbm4, gemm_type="grouped_masked", expert_layout=counts16, outputs=out_m8)
    g8.replay()

    wp416 = pack_w4a16_n32(words.to(dev))
    sb416 = pack_w4a16_scale(torch.full((n, k // 128), 0.03, dtype=torch.bfloat16, device=dev), n=n, k=k, group_size=128, act_dtype=torch.bfloat16, experts=0)
    y416_base = hip_w4a16_gemm(x16, wp416, sb416, group_size=128, gemm_type="dense")
    torch.cuda.synchronize()

    rec.flush()
    monkeypatch.delenv("HUMMING_RECORD_SHAPES", raising=False)
    refresh_recorder_from_env()

    workloads = merge_trace_dir(trace_dir)
    assert {"w4a8_int8", "w8a8_int8", "w4a16_bf16", "w16a16"} <= {w.family for w in workloads}

    ok_d, msg_d = run_hcu_correctness_suite_v1(
        family="w16a16", arch=arch, mode="dense", experts=1, n=n, k=k, rows=16,
        out_dtype=torch.bfloat16, group_size=0, block_size=1,
        baseline_schedule=3, baseline_ctas=0, winner_schedule=6, winner_ctas=0, dev=dev,
    )
    assert ok_d, msg_d
    ok_m, msg_m = run_hcu_correctness_suite_v1(
        family="w16a16", arch=arch, mode="grouped_masked", experts=4, n=n, k=k, rows=64,
        out_dtype=torch.bfloat16, group_size=0, block_size=1,
        baseline_schedule=30, baseline_ctas=3 * num_cu, winner_schedule=31, winner_ctas=3 * num_cu, dev=dev,
    )
    assert ok_m, msg_m

    out_json = tmp_path / "tuned_live.json"
    res = run_autotune(
        AutoTuneOptions(
            trace_path=trace_dir,
            output_path=out_json,
            preset="fast",
            budget_seconds=120,
            devices=[0],
            model_name="e2e_test",
        )
    )
    assert res["status"] in ("complete", "partial")
    assert res["failed"] == 0, f"unexpected autotune failures: {res['outcomes']}"
    assert out_json.is_file()
    assert validate_config(out_json, arch=arch, num_cu=num_cu, strict=False).ok

    # Default auto-resume preserves valid JSON (must match model_name identity)
    res_resume = run_autotune(
        AutoTuneOptions(
            trace_path=trace_dir,
            output_path=out_json,
            preset="fast",
            budget_seconds=30,
            devices=[0],
            model_name="e2e_test",
        )
    )
    assert res_resume["status"] in ("complete", "already_verified")

    # Deploy via HUMMING_TUNE_CONFIG and verify numerical accuracy
    from humming.tune.hcu import hcu_heuristics_map
    from humming.tune.hcu_config import resolve_schedule_id

    base_w16_sid, base_w16_ctas = hcu_heuristics_map[arch].select_w16a16_n32_schedule(
        gemm_type="dense", experts=1, n=n, k=k, rows=16, cu_count=num_cu,
    )
    _, base_w16_name = resolve_schedule_id("w16a16", base_w16_sid)
    reval_cfg = _write_json(
        tmp_path / "reval_baseline.json",
        _base_config(
            arch=arch,
            num_cu=num_cu,
            policies={
                "w16a16": {"dense": {f"{n}:{k}": {"ranges": [{"m_min": 16, "m_max": 16, "schedule": base_w16_name, "ctas": base_w16_ctas, "ctas_mode": "abs"}]}}}
            },
        ),
    )
    w16_only = [w for w in workloads if w.family == "w16a16" and w.gemm_type == "dense"]
    perf_rep = revalidate_performance(reval_cfg, w16_only, devices=[0], max_regression_pct=25.0)
    assert perf_rep["checked"] == 1 and perf_rep["ok"], perf_rep["errors"]

    monkeypatch.setenv("HUMMING_TUNE_CONFIG", str(reval_cfg))
    get_config_manager().reset()
    y16_ext = hip_w16a16_gemm(x16, wp16, gemm_type="dense", logical_n=n)
    y4_ext = hip_w4a8_gemm(x8, wp4, sa, sb, gemm_type="dense")
    y8_ext = hip_w8a8_gemm(x8, wp8, sa, sb, gemm_type="dense")
    y416_ext = hip_w4a16_gemm(x16, wp416, sb416, group_size=128, gemm_type="dense")
    torch.cuda.synchronize()
    assert torch.allclose(y16_ext.float(), y16_base.float(), atol=5e-2, rtol=2e-2)
    assert torch.allclose(y4_ext.float(), y4_base.float(), atol=5e-2, rtol=2e-2)
    assert torch.allclose(y8_ext.float(), y8_base.float(), atol=5e-2, rtol=2e-2)
    assert torch.allclose(y416_ext.float(), y416_base.float(), atol=5e-2, rtol=2e-2)


@pytest.mark.skipif(not _is_hcu(), reason="Requires live Hygon HCU device")
def test_e2e_hcu_plan_run_bench_1gpu_and_multigpu(tmp_path: Path):
    """End-to-end onboarding plan -> run --plan -> bench (1-GPU & multi-GPU concurrent/sharded) -> report."""
    from humming.jit.hip import device_arch, device_cu_count

    dev = torch.device("cuda", 0)
    arch = device_arch(dev)
    num_cu = device_cu_count(dev)

    # Compact synthetic MoE HF config so full plan -> run -> bench -> report finishes fast on live HCU
    mini_hf = _write_json(
        tmp_path / "mini_moe_config.json",
        {
            "architectures": ["Step3v5ForCausalLM"],
            "model_type": "step3v5",
            "torch_dtype": "bfloat16",
            "hidden_size": 1024,
            "intermediate_size": 2048,
            "num_hidden_layers": 4,
            "vocab_size": 32000,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 64,
            "use_moe": True,
            "moe_num_experts": 8,
            "moe_top_k": 2,
            "moe_intermediate_size": 1024,
            "moe_layer_list": [1, 2, 3],
            "swiglu_limits": [0, 7.0, 7.0, 7.0],
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "config_groups": {
                    "g0": {"weights": {"num_bits": 4, "type": "int"}, "input_activations": {"num_bits": 8, "type": "int"}, "targets": ["re:.*\\.moe\\.experts.*"]},
                    "g1": {"weights": {"num_bits": 8, "type": "int"}, "input_activations": {"num_bits": 8, "type": "int"}, "targets": ["Linear"]},
                },
                "ignore": ["lm_head"],
            },
        },
    )
    pdir = tmp_path / "mini_plan"
    plan = build_model_plan(
        hf_config_path=mini_hf,
        model_id="step5",
        arch=arch,
        num_cu=num_cu,
        p_spec_raw="tp1 ep2 chunk=512 scope=per-dp",
        d_spec_raw="tp1 ep2 bs=1..16 scope=per-dp",
        grid_tier="compact",
        overrides={"qkv_fusion": "fused"},
        output_dir=pdir,
    )
    assert plan["workloads_count"] >= 4

    # Run Auto-Tune from --plan
    run_res = run_autotune(
        AutoTuneOptions(
            plan_dir=pdir,
            preset="fast",
            budget_seconds=60,
            devices=[0],
            model_name="step5",
        )
    )
    assert run_res["status"] in ("complete", "partial")
    assert run_res["failed"] == 0
    assert (pdir / "run_manifest.json").is_file()

    # 1-GPU Benchmark (verifies geomean + MoE gate_up -> silu_quant -> down activation chain!)
    b1 = run_benchmark(BenchOptions(plan_dir=pdir, gpus=1, max_workloads=6, iters=5))
    assert b1["ok"] and b1["gpus"] == 1 and b1["workloads_benchmarked"] >= 4
    assert b1["cross_rank_consistent"] is True
    assert len(b1["activation_chain"]) >= 1
    assert b1["activation_chain"][0]["act_useful_gbps"] > 0

    # Multi-GPU Benchmark (concurrent barrier-synced & sharded) when >=2 GPUs exist
    avail_gpus = torch.cuda.device_count()
    if avail_gpus >= 2:
        n_gpus = min(8, avail_gpus)
        b_conc = run_benchmark(
            BenchOptions(plan_dir=pdir, gpus=n_gpus, mode="concurrent", max_workloads=4, iters=5)
        )
        assert b_conc["ok"] and b_conc["gpus"] == n_gpus and b_conc["mode"] == "concurrent"
        assert b_conc["cross_rank_consistent"] is True
        assert all(r["slowest_rank_us"] >= r["tuned_median_us"] for r in b_conc["results"])

        b_shard = run_benchmark(
            BenchOptions(plan_dir=pdir, gpus=n_gpus, mode="sharded", max_workloads=6, iters=5)
        )
        assert b_shard["ok"] and b_shard["gpus"] == n_gpus and b_shard["mode"] == "sharded"
        assert b_shard["workloads_benchmarked"] >= 4

    rep = render_integration_report(pdir)
    assert rep["ok"] and Path(rep["report_path"]).is_file()


@pytest.mark.skipif(
    not (_is_hcu() and torch.cuda.device_count() >= 2),
    reason="Requires >=2 live Hygon HCU devices",
)
def test_e2e_hcu_multigpu_coordinator_and_sigint_resume(tmp_path: Path, monkeypatch, capsys):
    from humming.jit.hip import device_arch, device_cu_count
    import humming.tune.autotuner as at_mod

    dev = torch.device("cuda", 0)
    arch = device_arch(dev)
    num_cu = device_cu_count(dev)

    trace_file = tmp_path / "mgpu_trace.jsonl"
    recs = [
        {
            "version": 1, "family": "w16a16", "arch": arch, "num_cu": num_cu,
            "gemm_type": "dense", "experts": 1, "n": n_dim, "k": 1024,
            "a_dtype": "bfloat16", "b_dtype": "bfloat16", "out_dtype": "bfloat16",
            "group_size": 0, "block_size": 0, "rank": 0, "count": 20,
            "m_counts": {str(m_dim): 20}, "valid_m_counts": {}, "counts_samples": [],
            "graph_captured": False, "observed_schedules": {}, "observed_sources": {"analytical": 20},
        }
        for n_dim, m_dim in ((1024, 16), (2048, 32), (1024, 256), (2048, 512))
    ]
    trace_file.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    out_mgpu = tmp_path / "mgpu_tuned.json"
    env = dict(os.environ)
    env.pop("ROCBLAS_TENSILE_LIBPATH", None)
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [
            sys.executable, "-m", "humming.tune.cli", "run",
            "--trace", str(trace_file), "-o", str(out_mgpu),
            "--preset", "fast", "--budget-seconds", "120",
            "--devices", "0,1", "--json",
        ],
        env=env, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"multi-GPU CLI failed:\nSTDOUT={proc.stdout}\nSTDERR={proc.stderr}"
    assert validate_config(out_mgpu, arch=arch, num_cu=num_cu, strict=False).ok

    out_int = tmp_path / "sigint_tuned.json"
    orig_eval = at_mod._evaluate_task_on_device
    calls = {"n": 0}

    def _eval_and_sigint(task, **kwargs):
        calls["n"] += 1
        res = orig_eval(task, **kwargs)
        if calls["n"] == 1:
            os.kill(os.getpid(), signal.SIGINT)
        return res

    monkeypatch.setattr(at_mod, "_evaluate_task_on_device", _eval_and_sigint)
    int_res = run_autotune(
        AutoTuneOptions(
            trace_path=trace_file, output_path=out_int, preset="fast", budget_seconds=120, devices=[0],
        )
    )
    monkeypatch.setattr(at_mod, "_evaluate_task_on_device", orig_eval)
    assert int_res["status"] == "interrupted" and out_int.is_file()

    # Default auto-resume completes without needing --resume explicitly (while still accepting --resume)
    rc = cli_main([
        "run", "--trace", str(trace_file), "-o", str(out_int),
        "--preset", "fast", "--budget-seconds", "120",
        "--devices", "0", "--json",
    ])
    assert rc == 0
    res_json = json.loads(capsys.readouterr().out)
    assert res_json["status"] == "complete" and res_json["failed"] == 0


@pytest.mark.skipif(not _is_hcu(), reason="Requires live Hygon HCU device")
def test_e2e_gfx938_native_fp8_compact_fallback_and_w4a16_id3(tmp_path: Path, monkeypatch):
    from humming.jit.hip import device_arch, device_cu_count
    from humming.ops.hip_w4a16 import hip_w4a16_gemm, pack_w4a16_n32, pack_w4a16_scale
    from humming.ops.hip_w8a8 import hip_w8a8_gemm, pack_w8a8_n32

    dev = torch.device("cuda", 0)
    arch = device_arch(dev)
    if arch != "gfx938":
        pytest.skip("Native FP8 E2E test runs on gfx938 only")
    num_cu = device_cu_count(dev)

    trace_dir = tmp_path / "fp8_trace"
    monkeypatch.setenv("HUMMING_RECORD_SHAPES", str(trace_dir))
    rec = refresh_recorder_from_env()
    assert rec is not None

    torch.manual_seed(7)
    n, k = 1024, 1024
    x_fp8 = (torch.randn((16, k), device=dev) * 0.5).clamp(-3.5, 3.5).to(torch.float8_e4m3fn)
    w_fp8_raw = (torch.randn((n, k), device=dev) * 0.5).clamp(-3.5, 3.5).to(torch.float8_e4m3fn)
    wp_fp8 = pack_w8a8_n32(w_fp8_raw)
    sa = torch.full((16,), 1.0, dtype=torch.float32, device=dev)
    sb = torch.full((n,), 1.0, dtype=torch.float32, device=dev)
    y_fp8_bf16 = hip_w8a8_gemm(x_fp8, wp_fp8, sa, sb, gemm_type="dense", weight_dtype=torch.float8_e4m3fn, output_dtype=torch.bfloat16)
    y_fp8_fp16 = hip_w8a8_gemm(x_fp8, wp_fp8, sa, sb, gemm_type="dense", weight_dtype=torch.float8_e4m3fn, output_dtype=torch.float16)

    x_e5m2 = (torch.randn((16, k), device=dev) * 0.5).clamp(-3.5, 3.5).to(torch.float8_e5m2)
    y_compact = hip_w8a8_gemm(x_e5m2, wp_fp8, sa, sb, gemm_type="dense", weight_dtype=torch.float8_e4m3fn, output_dtype=torch.bfloat16)
    torch.cuda.synchronize()

    rec.flush()
    monkeypatch.delenv("HUMMING_RECORD_SHAPES", raising=False)
    refresh_recorder_from_env()

    workloads = merge_trace_dir(trace_dir)
    queue = build_priority_queue(workloads, arch=arch)
    assert all("e5m2" not in t.workload.a_dtype.lower() for t in queue)

    ok_d, msg_d = run_hcu_correctness_suite_v1(
        family="w8a8_fp8", arch=arch, mode="dense", experts=1, n=n, k=k, rows=16,
        out_dtype=torch.bfloat16, baseline_schedule=42, baseline_ctas=0,
        winner_schedule=44, winner_ctas=0, dev=dev,
    )
    assert ok_d, msg_d

    out_json = tmp_path / "tuned_fp8_gfx938.json"
    res = run_autotune(
        AutoTuneOptions(
            trace_path=trace_dir, output_path=out_json, preset="fast",
            budget_seconds=90, devices=[0], model_name="fp8_e2e",
        )
    )
    assert res["status"] in ("complete", "partial") and res["failed"] == 0

    iso_cfg = _write_json(
        tmp_path / "fp8_iso.json",
        _base_config(
            arch="gfx938",
            num_cu=num_cu,
            policies={
                "w8a8_fp8": {
                    "dense": {
                        f"{n}:{k}": {
                            "ranges": [
                                {"m_min": 16, "m_max": 16, "schedule": "w8_dense_n64_w4", "ctas": 0, "ctas_mode": "abs", "out_dtype": "bfloat16"},
                                {"m_min": 16, "m_max": 16, "schedule": "w8_dense_n32_w4", "ctas": 0, "ctas_mode": "abs", "out_dtype": "float16"},
                            ]
                        }
                    }
                }
            },
        ),
    )
    monkeypatch.setenv("HUMMING_TUNE_CONFIG", str(iso_cfg))
    get_config_manager().reset()
    y_fp8_bf16_ext = hip_w8a8_gemm(x_fp8, wp_fp8, sa, sb, gemm_type="dense", weight_dtype=torch.float8_e4m3fn, output_dtype=torch.bfloat16)
    y_fp8_fp16_ext = hip_w8a8_gemm(x_fp8, wp_fp8, sa, sb, gemm_type="dense", weight_dtype=torch.float8_e4m3fn, output_dtype=torch.float16)
    y_compact_ext = hip_w8a8_gemm(x_e5m2, wp_fp8, sa, sb, gemm_type="dense", weight_dtype=torch.float8_e4m3fn, output_dtype=torch.bfloat16)
    torch.cuda.synchronize()
    assert torch.allclose(y_fp8_bf16_ext.float(), y_fp8_bf16.float(), atol=1e-1, rtol=5e-2)
    assert torch.allclose(y_fp8_fp16_ext.float(), y_fp8_fp16.float(), atol=1e-1, rtol=5e-2)
    assert torch.allclose(y_compact_ext.float(), y_compact.float(), atol=1e-1, rtol=5e-2)

    monkeypatch.delenv("HUMMING_TUNE_CONFIG", raising=False)
    get_config_manager().reset()
    e_c, n_c, k_c = 32, 4096, 6144
    m_c = 32 * 8
    x_c = (torch.randn((m_c, k_c), device=dev) * 0.05).to(torch.bfloat16)
    q4_c = torch.randint(1, 16, (e_c, n_c, k_c), dtype=torch.int32)
    w_c = torch.zeros((e_c, n_c, k_c // 8), dtype=torch.int32)
    for j in range(8):
        w_c |= (q4_c[..., j::8] & 15) << (4 * j)
    wp_c = pack_w4a16_n32(w_c.to(dev))
    sb_c = pack_w4a16_scale(torch.full((e_c, n_c, k_c // 128), 0.05, dtype=torch.bfloat16, device=dev), n=n_c, k=k_c, group_size=128, act_dtype=torch.bfloat16, experts=e_c)
    offs_c = torch.arange(0, m_c + 1, 8, dtype=torch.int32, device=dev)
    y_c_auto = hip_w4a16_gemm(x_c, wp_c, sb_c, group_size=128, gemm_type="grouped_contiguous", expert_layout=offs_c)
    y_c_id3 = hip_w4a16_gemm(x_c, wp_c, sb_c, group_size=128, gemm_type="grouped_contiguous", expert_layout=offs_c, schedule_id=3, persistent_ctas=3 * num_cu)
    torch.cuda.synchronize()
    assert torch.allclose(y_c_auto.float(), y_c_id3.float(), atol=1e-1, rtol=3e-2)


# ---------------------------------------------------------------------------
# 7. Negative Governance, Safety & Fault-Injection Regression Matrix
# ---------------------------------------------------------------------------


def test_negative_default_pool_conflict_official_drift_and_source_tree_guard(tmp_path: Path):
    # 1) build-defaults --write without output_root MUST refuse to dirty official source tree
    with pytest.raises(ConfigValidationError):
        build_defaults_and_manifest(_BUILTIN_CONFIG_DIR, write=True)
    assert cli_main(["build-defaults", "--write"]) != 0

    # 2) Two models with conflicting buckets on same (family, mode, shape_key, M) -> build-defaults --check fails non-zero
    root = tmp_path / "conf_root"
    (root / "base").mkdir(parents=True)
    (root / "models" / "m_alpha").mkdir(parents=True)
    (root / "models" / "m_beta").mkdir(parents=True)
    base_cfg = _base_config(arch="gfx938", num_cu=64, policies={})
    base_cfg["meta"]["kind"] = "model"
    base_cfg["meta"]["model"] = "base"
    _write_json(root / "base" / "gfx938_64cu.json", base_cfg)

    ma = _base_config(
        arch="gfx938", num_cu=64,
        policies={
            "w4a8_int8": {
                "grouped_contiguous": {
                    "8:4096:4096": {"ranges": [{"m_min": 1, "m_max": 16, "schedule": "slider_bm16_bk128", "ctas": 2, "ctas_mode": "per_cu"}]}
                }
            }
        },
    )
    ma["meta"]["model"] = "m_alpha"
    mb = _base_config(
        arch="gfx938", num_cu=64,
        policies={
            "w4a8_int8": {
                "grouped_contiguous": {
                    "8:4096:4096": {"ranges": [{"m_min": 1, "m_max": 16, "schedule": "slider_bm32_bk128", "ctas": 2, "ctas_mode": "per_cu"}]}
                }
            }
        },
    )
    mb["meta"]["model"] = "m_beta"
    _write_json(root / "models" / "m_alpha" / "gfx938_64cu.json", ma)
    _write_json(root / "models" / "m_beta" / "gfx938_64cu.json", mb)

    bundle = build_defaults_and_manifest(root, write=False)
    assert bundle["ok"] is False
    assert len(bundle["conflicts"]) >= 1
    assert cli_main(["build-defaults", "--config-root", str(root), "--check"]) != 0

    # 3) Official root validate --check-source-drift fails on SHA drift / missing SHA, and doctor flags missing SHA
    mb["policies"]["w4a8_int8"]["grouped_contiguous"]["8:4096:4096"]["ranges"][0]["schedule"] = "slider_bm16_bk128"
    mb["meta"]["tuning"]["source_sha"] = {"w4a8_int8": "0000deadbeef"}
    _write_json(root / "models" / "m_beta" / "gfx938_64cu.json", mb)
    rep_drift = validate_config(root, check_source_drift=True)
    assert rep_drift.ok is False and any("source_sha" in e or "drift" in e.lower() for e in rep_drift.errors)

    mb["meta"]["tuning"].pop("source_sha", None)
    mb["meta"].pop("kernel_fingerprint", None)
    _write_json(root / "models" / "m_beta" / "gfx938_64cu.json", mb)
    doc_rep = run_doctor(config_root=root)
    assert doc_rep["ok"] is False
    assert any(iss["severity"] == "ERROR" for iss in doc_rep["issues"])

    # 4) Mixed wildcard "" + explicit "bfloat16" Default Pool synthesis compiles strictly with zero overlap (P1-02)
    root_dt = tmp_path / "dt_root"
    (root_dt / "base").mkdir(parents=True)
    (root_dt / "models" / "m_dt").mkdir(parents=True)
    b_dt = _base_config(
        arch="gfx938", num_cu=64,
        policies={
            "w4a8_int8": {
                "grouped_contiguous": {
                    "8:4096:4096": {"ranges": [{"m_min": 1, "m_max": 8, "schedule": "slider_bm16_bk128", "ctas": 2, "ctas_mode": "per_cu"}]}
                }
            }
        },
    )
    b_dt["meta"]["kind"] = "model"
    b_dt["meta"]["model"] = "base"
    _write_json(root_dt / "base" / "gfx938_64cu.json", b_dt)
    m_dt = _base_config(
        arch="gfx938", num_cu=64,
        policies={
            "w4a8_int8": {
                "grouped_contiguous": {
                    "8:4096:4096": {"ranges": [{"m_min": 9, "m_max": 16, "schedule": "slider_bm32_bk128", "ctas": 2, "ctas_mode": "per_cu", "out_dtype": "bfloat16"}]}
                }
            }
        },
    )
    m_dt["meta"]["model"] = "m_dt"
    _write_json(root_dt / "models" / "m_dt" / "gfx938_64cu.json", m_dt)
    dt_bundle = build_defaults_and_manifest(root_dt, write=False)
    assert dt_bundle["ok"] is True, f"mixed wildcard/explicit Default Pool compile failed: {dt_bundle['errors']}"


def test_official_model_miss_hits_default_pool_patch_isolation_and_cache_source(tmp_path: Path, monkeypatch):
    from humming import dtypes
    from humming.config import GemmType, LayerConfig
    from humming.ops.hip_w16a16 import W16A16ScheduleId

    # 0) Zero-config Default Pool boundaries are surfaced in _m_bucket_boundaries WITHOUT HUMMING_TUNE_MODEL/CONFIG (P0-05)
    zero_cfg_layer = LayerConfig(
        shape_n=3072, shape_k=4096, num_experts=11,
        a_dtype=dtypes.bfloat16, b_dtype=dtypes.bfloat16, c_dtype=dtypes.bfloat16,
        hip_arch="gfx938",
    )
    bnds_dp = Gfx938Heuristics._m_bucket_boundaries(zero_cfg_layer, GemmType.GROUPED_MASKED)
    with bypass_all_configs():
        bnds_raw = Gfx938Heuristics._m_bucket_boundaries(zero_cfg_layer, GemmType.GROUPED_MASKED)
    assert 8 * 11 in bnds_dp or 16 * 11 in bnds_dp or set(bnds_dp) >= set(bnds_raw)

    # 1) Official model miss (x3) MUST fall back to Default Pool bucket contributed by step5!
    monkeypatch.setenv("HUMMING_TUNE_MODEL", "x3")
    get_config_manager().reset()
    sid_x3, _ = Gfx938Heuristics.select_w16a16_n32_schedule(
        gemm_type="grouped_masked", experts=11, n=3072, k=4096, rows=11 * 16, valid_shape_m=11 * 16, cu_count=64,
    )
    src_x3 = get_last_decision_source()
    assert src_x3 == "default_pool"
    assert sid_x3 == int(W16A16ScheduleId.SLIDER_BM32_BN256_BK32)  # step5's SLIDER_BM32_BN256_BK32 (34)

    # 2) _hcu_schedule_cache MUST restore exact decision source on cache HIT after an intervening different source (P1-12)
    Gfx938Heuristics.select_w16a16_n32_schedule(
        gemm_type="dense", experts=1, n=1280, k=1280, rows=8, cu_count=64,
    )
    assert get_last_decision_source() == "analytical"
    sid_x3_hit, _ = Gfx938Heuristics.select_w16a16_n32_schedule(
        gemm_type="grouped_masked", experts=11, n=3072, k=4096, rows=11 * 16, valid_shape_m=11 * 16, cu_count=64,
    )
    assert sid_x3_hit == sid_x3
    assert get_last_decision_source() == "default_pool"

    # 3) Placeholder meta.model="custom" on kind="patch" MUST be rejected (P0-03)
    bad_patch = _base_config(
        arch="gfx938", num_cu=64,
        policies={
            "w4a8_int8": {
                "grouped_masked": {
                    "11:3072:4096": {"ranges": [{"m_min": 1, "m_max": 16, "schedule": "slider_bm16_bk128", "ctas": 2, "ctas_mode": "per_cu"}]}
                }
            }
        },
    )
    bad_patch["meta"]["kind"] = "patch"
    bad_patch["meta"]["model"] = "custom"
    snap_bad, rep_bad = _compile_config_dict(
        bad_patch, source="external", path="<bad_patch>", expected_arch="gfx938", expected_num_cu=64, strict=False,
    )
    assert snap_bad is None and not rep_bad.ok

    # 4) Patch bound to step5 MUST NOT apply when HUMMING_TUNE_MODEL=glm-5, and checks base_policy_digest even when valid_m=0
    good_patch = copy.deepcopy(bad_patch)
    good_patch["meta"]["model"] = "step5"
    good_patch["meta"]["base_policy_digest"] = "deadbeef_wrong_digest"
    patch_fp = _write_json(tmp_path / "step5_bad_digest_patch.json", good_patch)
    monkeypatch.setenv("HUMMING_TUNE_CONFIG", str(patch_fp))
    monkeypatch.setenv("HUMMING_TUNE_MODEL", "step5")
    monkeypatch.setenv("HUMMING_TUNE_STRICT", "1")
    get_config_manager().reset()
    with pytest.raises(ConfigValidationError):
        explain_decision(
            family="w4a8_int8", arch="gfx938", cu_count=64, gemm_type="grouped_masked",
            experts=11, n=3072, k=4096, rows=11 * 16, valid_shape_m=0,
        )

    # 5) Recorder preserves selected_ctas in observed_ctas (P1-12)
    tdir = tmp_path / "ctas_rec"
    rec = HcuWorkloadRecorder(tdir)
    rec.record(
        family="w4a8_int8", arch="gfx938", num_cu=64, gemm_type="grouped_masked",
        experts=11, n=3072, k=4096, rows=176, valid_shape_m=176,
        selected_schedule=2, selected_ctas=192, source="default_pool",
    )
    rec.flush()
    wls = merge_trace_dir(tdir)
    assert len(wls) == 1 and wls[0].observed_ctas.get(192) == 1

    # 6) Registry replacement inherits tombstones & forbids resurrection (P1-13) + migrate ABI marks NEEDS_REVALIDATION
    tmp_fam = "test_tomb_fam"
    spec1 = FamilySpec(
        name=tmp_fam,
        current_abi=1,
        supported_modes=("dense",),
        required_features=frozenset(),
        allowed_out_dtypes=("bfloat16",),
        source_files=(),
        elem_weight_bytes=1.0,
        elem_act_bytes=1.0,
        peak_tops_key="int8",
        resolve_schedule_fn=lambda v: (int(v), f"s{v}"),
        validate_entry_fn=lambda **kw: [],
        lifecycle_overrides=MappingProxyType({0: ScheduleLifecycle(0, "auto", status="ACTIVE")}),
        tombstones=MappingProxyType({1: ScheduleLifecycle(1, "s1", status="REMOVED", removed_in="1.1")}),
    )
    FAMILY_REGISTRY.register(spec1, replace=True)
    try:
        spec_resurrect = FamilySpec(
            name=tmp_fam,
            current_abi=1,
            supported_modes=("dense",),
            required_features=frozenset(),
            allowed_out_dtypes=("bfloat16",),
            source_files=(),
            elem_weight_bytes=1.0,
            elem_act_bytes=1.0,
            peak_tops_key="int8",
            resolve_schedule_fn=lambda v: (int(v), f"s{v}"),
            validate_entry_fn=lambda **kw: [],
            lifecycle_overrides=MappingProxyType({1: ScheduleLifecycle(1, "s1", status="ACTIVE")}),
            tombstones=MappingProxyType({}),
        )
        with pytest.raises(ValueError, match="tombstoned"):
            FAMILY_REGISTRY.register(spec_resurrect, replace=True)
    finally:
        FAMILY_REGISTRY.unregister(tmp_fam)

    mig_cfg = _base_config(arch="gfx938", num_cu=64, policies={})
    mig_cfg["meta"]["family_abi"] = {"w4a8_int8": 0}
    mig_fp = _write_json(tmp_path / "abi_old.json", mig_cfg)
    mig_res = migrate_configs(mig_fp, dry_run=True)
    assert mig_res["results"][0]["status"] == "NEEDS_REVALIDATION"
    mig_res_bump = migrate_configs(mig_fp, family="w4a8_int8", to_abi=1, dry_run=True)
    assert mig_res_bump["results"][0]["status"] == "NEEDS_REVALIDATION" and mig_res_bump["results"][0]["changed"] is True


def test_negative_validator_w4a8_id8_w8a8_strided_auto_and_explain():
    # W4A8 schedule ID 8 is NOT natively implemented -> MUST be rejected (P0-07)
    errs_id8 = validate_schedule_entry(
        family="w4a8_int8", arch="gfx938", mode="grouped_masked", experts=11, n=3072, k=4096,
        m_min=1, m_max=16, schedule_id=8, ctas=2, ctas_mode="per_cu", out_dtype="bfloat16",
    )
    assert errs_id8, "W4A8 schedule ID 8 must be rejected by validator"

    # W8A8 grouped_strided AUTO (sid=0) MUST NOT bypass bf16/alignment checks (P0-07)
    errs_strided_fp16 = validate_schedule_entry(
        family="w8a8_int8", arch="gfx936", mode="grouped_strided", experts=8, n=512, k=512,
        m_min=1, m_max=16, schedule_id=0, ctas=0, ctas_mode="abs", out_dtype="float16",
    )
    assert errs_strided_fp16
    errs_strided_unaligned = validate_schedule_entry(
        family="w8a8_int8", arch="gfx936", mode="grouped_strided", experts=8, n=384, k=512,
        m_min=1, m_max=16, schedule_id=0, ctas=0, ctas_mode="abs", out_dtype="bfloat16",
    )
    assert errs_strided_unaligned

    # Non-integer m_min with integer m_max must return validation error, NOT TypeError (P2)
    errs_type = validate_schedule_entry(
        family="w4a8_int8", arch="gfx938", mode="dense", experts=1, n=4096, k=4096,
        m_min="bad", m_max=16, schedule_id=42, ctas=0, ctas_mode="abs", out_dtype="bfloat16",  # type: ignore[arg-type]
    )
    assert errs_type

    # Non-canonical shape key rejected by round-trip check (P2)
    with pytest.raises(ConfigValidationError):
        parse_shape_key("w4a8_int8", "dense", "04096:4096")

    # explain_decision normalizes valid_shape_m=None and computes pure L0 analytical fallback via bypass_all_configs (P0-06)
    exp = explain_decision(
        family="w16a16", arch="gfx938", cu_count=64, gemm_type="grouped_masked",
        experts=11, n=3072, k=4096, rows=11 * 16, valid_shape_m=None,  # type: ignore[arg-type]
    )
    assert exp["m_evaluated"] == 16
    assert exp["source"] == "analytical"


def test_negative_consolidate_regime_boundaries_rejected_holes_and_metadata(tmp_path: Path):
    src_cfg = _base_config(
        arch="gfx938",
        num_cu=64,
        policies={
            "w8a8_int8": {
                "dense": {
                    "4096:4096": {
                        "default_pool": False,
                        "ranges": [
                            {"m_min": 8, "m_max": 8, "schedule": "w8_dense_n128_s4", "ctas": 0, "ctas_mode": "abs", "out_dtype": "bfloat16"},
                            {"m_min": 16, "m_max": 16, "schedule": "w8_dense_n128_s4", "ctas": 0, "ctas_mode": "abs", "out_dtype": "bfloat16"},
                            {"m_min": 48, "m_max": 48, "schedule": "w8_dense_n128_s4", "ctas": 0, "ctas_mode": "abs", "out_dtype": "bfloat16"},
                            {"m_min": 49, "m_max": 49, "schedule": "w8_dense_n128_s4", "ctas": 0, "ctas_mode": "abs", "out_dtype": "bfloat16"},
                            {"m_min": 64, "m_max": 64, "schedule": "static_bm128_nw4_gn1", "ctas": 0, "ctas_mode": "abs", "out_dtype": "bfloat16"},
                            {"m_min": 65, "m_max": 65, "schedule": "static_bm128_nw4_gn1", "ctas": 0, "ctas_mode": "abs", "out_dtype": "bfloat16"},
                        ],
                    }
                }
            }
        },
    )
    src_cfg["extends"] = "glm-5"
    src_cfg["meta"]["model"] = "my_custom_m"
    src_cfg["meta"]["family_abi"] = {"w8a8_int8": 1}
    src_cfg["meta"]["kernel_fingerprint"] = {"w8a8_int8": "historical_sha_abc"}
    src_cfg["meta"]["tuning"]["source_sha"] = {"w8a8_int8": "historical_sha_abc"}
    src_fp = _write_json(tmp_path / "raw_src.json", src_cfg)
    out_fp = tmp_path / "cons_out.json"

    consolidate_config(src_fp, output_path=out_fp, kind="model")
    out_data = load_config_file(out_fp)
    pol_ent = out_data["policies"]["w8a8_int8"]["dense"]["4096:4096"]
    rs = [(r["m_min"], r["m_max"]) for r in pol_ent["ranges"]]
    # Neither [8,8]+[16,16], nor [48,48]+[49,49], nor [64,64]+[65,65] may merge!
    assert (8, 8) in rs and (16, 16) in rs
    assert (48, 48) in rs and (49, 49) in rs
    assert (64, 64) in rs and (65, 65) in rs
    # Governance metadata preserved!
    assert pol_ent.get("default_pool") is False
    assert out_data.get("extends") == "glm-5"
    assert out_data["meta"]["family_abi"]["w8a8_int8"] == 1
    assert out_data["meta"]["tuning"]["source_sha"]["w8a8_int8"] == "historical_sha_abc"

    # Quarantined ABI version (e.g. family_abi=2) MUST be preserved & rejected by strict validation, NEVER laundered to 1!
    src_abi2 = copy.deepcopy(src_cfg)
    src_abi2["meta"]["family_abi"] = {"w8a8_int8": 2}
    src_abi2_fp = _write_json(tmp_path / "raw_src_abi2.json", src_abi2)
    out_abi2 = tmp_path / "cons_out_abi2.json"
    with pytest.raises(ConfigValidationError, match="family_abi mismatch"):
        consolidate_config(src_abi2_fp, output_path=out_abi2, kind="model")
    assert not out_abi2.exists()

    # Even with allow_interpolation=True, a rejected midpoint M=12 MUST block [8, 16] merge!
    out_fp2 = tmp_path / "cons_out2.json"
    consolidate_config(
        src_fp,
        output_path=out_fp2,
        kind="model",
        rejected_points={("w8a8_int8", "dense", "4096:4096", "bfloat16"): {12}},
        allow_interpolation=True,
    )
    rs2 = [(r["m_min"], r["m_max"]) for r in load_config_file(out_fp2)["policies"]["w8a8_int8"]["dense"]["4096:4096"]["ranges"]]
    assert (8, 8) in rs2 and (16, 16) in rs2

    # Mismatched --skew-config target MUST fail BEFORE touching existing output file!
    wrong_skew = _base_config(arch="gfx936", num_cu=80, policies={})
    wrong_skew_fp = _write_json(tmp_path / "wrong_skew.json", wrong_skew)
    orig_bytes = out_fp.read_bytes()
    with pytest.raises(ConfigValidationError):
        consolidate_config(src_fp, output_path=out_fp, kind="model", skew_config_path=wrong_skew_fp)
    assert out_fp.read_bytes() == orig_bytes


def test_negative_planner_quant_global_batch_clamp_skew_and_trace_reconciliation(tmp_path: Path):
    # 1) parse_phase_specs: unknown kv rejected, moe_tp4 accepted, dp>1 chunk= keeps scope_explicit=False (P1-05)
    with pytest.raises(ConfigValidationError):
        parse_phase_specs("dp4 tp4 foo=bar bs=1..8", "decode")
    sp_etp = parse_phase_specs("dp4 tp4 ep16 moe_tp4 bs=1..8 scope=global", "decode")
    assert sp_etp[0].moe_tp == 4 and sp_etp[0].scope == "global" and sp_etp[0].scope_explicit is True
    sp_chunk = parse_phase_specs("dp8 ep8 chunk=16384", "prefill")
    assert sp_chunk[0].scope_explicit is False

    # 2) Skew counts strictly obey 0 <= count_i <= capacity and sum == R_valid (P1-09)
    sk_cnts = _synthesize_expert_counts(11, 256, "skew", capacity=64)
    assert len(sk_cnts) == 11 and sum(sk_cnts) == 256 and max(sk_cnts) <= 64 and min(sk_cnts) >= 0

    # 3) FP8 model on gfx936 stays w8a8_fp8 -> UNSUPPORTED (never silently rewritten to w8a8_int8!) (P0-15)
    fp8_hf = _write_json(
        tmp_path / "fp8_hf.json",
        {
            "model_type": "custom_fp8",
            "torch_dtype": "bfloat16",
            "hidden_size": 4096,
            "intermediate_size": 8192,
            "num_hidden_layers": 4,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "quantization_config": {"quant_method": "fp8"},
        },
    )
    p936 = build_model_plan(hf_config_path=fp8_hf, model_id="fp8_936", arch="gfx936", num_cu=80, p_spec_raw="tp4 chunk=2048", d_spec_raw="tp4 bs=1..16")
    assert all(op["family"] == "w8a8_fp8" for op in p936["operators"])
    assert all(op["integration_action"] == "UNSUPPORTED" for op in p936["operators"])

    # 4) Global small batch R_valid=1 (no double-rounding to 2), uneven EP ambiguity, per-layer clamp, unfused Q/K/V & MLP, mixed MoE quant
    mix_hf = _write_json(
        tmp_path / "mix_moe_hf.json",
        {
            "model_type": "mix_moe",
            "torch_dtype": "bfloat16",
            "hidden_size": 4096,
            "intermediate_size": 4096,
            "num_hidden_layers": 4,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "moe_num_experts": 30,  # not divisible by ep=16 -> flags AMBIG_UNEVEN_EP
            "moe_top_k": 8,
            "moe_intermediate_size": 2048,
            "moe_layer_list": [1, 2, 3],
            "swiglu_limits": [0, 0, 7.0, 5.0],
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "config_groups": {
                    "g_w4a16_gate": {
                        "targets": ["re:.*experts\\.\\d+\\.(gate_proj|up_proj)$"],
                        "weights": {"num_bits": 4, "type": "int", "group_size": 128},
                        "input_activations": {"num_bits": 16, "type": "float"},
                    },
                    "g_w4a8_down": {
                        "targets": ["re:.*experts\\.\\d+\\.down_proj$"],
                        "weights": {"num_bits": 4, "type": "int", "group_size": 0},
                        "input_activations": {"num_bits": 8, "type": "int"},
                    },
                },
            },
        },
    )
    # Also create a trace with a matched shape (observed M=17) and a trace-only shape
    tr_dir = tmp_path / "plan_tr"
    rec = HcuWorkloadRecorder(tr_dir)
    rec.record(
        family="w16a16", arch="gfx938", num_cu=64, gemm_type="dense",
        experts=1, n=4096, k=1024, rows=17, valid_shape_m=0, out_dtype="bfloat16",
    )
    rec.record(
        family="w8a8_int8", arch="gfx938", num_cu=64, gemm_type="dense",
        experts=1, n=1024, k=4096, rows=33, valid_shape_m=0, out_dtype="bfloat16",
    )
    rec.flush()

    out_plan_dir = tmp_path / "mix_plan"
    pmix = build_model_plan(
        hf_config_path=mix_hf,
        model_id="mix_moe",
        arch="gfx938",
        num_cu=64,
        p_spec_raw="dp4 tp4 ep16 chunk=1024 scope=per-dp",
        d_spec_raw="dp4 tp4 ep16 bs=1 scope=global",
        grid_tier="compact",
        overrides={"qkv_fusion": "unfused", "mlp_fusion": "unfused"},
        trace_path=tr_dir,
        output_dir=out_plan_dir,
    )
    roles = {op["role"]: op for op in pmix["operators"]}
    # Unfused Q/K/V and unfused dense MLP gate/up/down all present (P1-06)
    for r_need in ("attn.q_proj", "attn.k_proj", "attn.v_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
        assert r_need in roles, f"missing unfused projection {r_need}"
    # Independent MoE gate_up (w4a16_bf16, gs=128) vs down (w4a8_int8, gs=0) (P0-15)
    gu_op = next(op for op in pmix["operators"] if op["role"].startswith("moe.experts.gate_up_proj") and op["mode"] == "grouped_masked")
    dn_op = next(op for op in pmix["operators"] if op["role"].startswith("moe.experts.down_proj") and op["mode"] == "grouped_masked")
    assert gu_op["family"] == "w4a16_bf16" and gu_op["group_size"] == 128
    assert dn_op["family"] == "w4a8_int8" and dn_op["group_size"] == 0
    # Global bs=1 with dp4, tp4, ep16, top_k=8 -> R_valid=1 (no double-rounding to 2!) (P1-04)
    assert min(gu_op["m_points"]) == 1
    assert any(a["id"].startswith("AMBIG_UNEVEN_EP") for a in pmix["ambiguities"])
    # Per-layer swiglu_limits [0, 0, 7.0, 5.0] produces distinct clamp groups (None, 7.0, 5.0) (P1-10)
    moe_clamps = {a["clamp_limit"] for a in pmix["activation_audit"] if a["role"].startswith("moe.experts.activation")}
    assert moe_clamps == {None, 7.0, 5.0}
    # Trace reconciliation matched attn.o_proj (4096:1024) AND merged M=17 AND added trace-only 1024:4096! (P1-07)
    assert roles["attn.o_proj"]["trace_status"] == "MATCHED"
    wl_lines = [json.loads(line) for line in (out_plan_dir / "workloads.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    o_wl = next(r for r in wl_lines if r["role"] == "attn.o_proj")
    assert "17:0" in o_wl["point_counts"]
    assert any(r["role"] == "trace_only" and r["n"] == 1024 and r["k"] == 4096 for r in wl_lines)


def test_negative_autotune_status_machine_resume_identity_force_and_stage_queue(tmp_path: Path, monkeypatch):
    import humming.tune.autotuner as at_mod

    # 1) build_priority_queue preserves Prefill chunks (16384) alongside Decode points & filters done BEFORE max_pts (P1-08)
    mixed_w = TraceWorkload(
        family="w8a8_int8", arch="gfx938", num_cu=64, gemm_type="dense", experts=1, n=4096, k=4096,
        a_dtype="int8", b_dtype="int8", out_dtype="bfloat16", count=20,
        point_counts={f"{m}:0": 10 for m in (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 128, 1024, 4096, 16384)},
    )
    q_init = build_priority_queue([mixed_w], arch="gfx938", preset="balanced")
    ms_init = {t.target_m for t in q_init}
    assert 16384 in ms_init and 1 in ms_init and 48 in ms_init and 64 in ms_init
    # After committing those 8 points, resume queue MUST pull in the remaining 6 points!
    done_init = {("w8a8_int8", "dense", "4096:4096", t.m_bucket, "bfloat16") for t in q_init}
    q_next = build_priority_queue([mixed_w], arch="gfx938", already_committed=done_init, preset="balanced")
    assert len(q_next) == 6

    # 2) Partial failure -> status="partial_with_errors" & CLI exit code 1 (NEVER "complete" / "VERIFIED"!) (P0-10)
    trace_fp = tmp_path / "stat_trace.jsonl"
    trace_fp.write_text(
        json.dumps({
            "version": 1, "family": "w8a8_int8", "arch": "gfx938", "num_cu": 64,
            "gemm_type": "dense", "experts": 1, "n": 4096, "k": 4096,
            "a_dtype": "int8", "b_dtype": "int8", "out_dtype": "bfloat16",
            "group_size": 0, "block_size": 0, "rank": 0, "count": 20,
            "point_counts": {"16:0": 10, "32:0": 10}, "m_counts": {"16": 10, "32": 10},
        }) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(at_mod, "_dedupe_and_validate_devices", lambda devs, a, c: [0])
    call_idx = {"i": 0}

    def _mock_partial_fail(task, **kwargs):
        call_idx["i"] += 1
        if call_idx["i"] == 1:
            return TaskOutcome(
                family=task.workload.family, mode=task.workload.gemm_type, shape_key=task.shape_key,
                target_m=task.target_m, m_bucket_val=task.m_bucket, state="COMMITTED",
                winner_schedule=42, winner_name="w8_dense_n32_w4", winner_ctas=0,
                baseline_us=20.0, winner_us=15.0, gain_pct=25.0, out_dtype=task.workload.out_dtype,
            )
        return TaskOutcome(
            family=task.workload.family, mode=task.workload.gemm_type, shape_key=task.shape_key,
            target_m=task.target_m, m_bucket_val=task.m_bucket, state="FAILED",
            reason="injected hardware fault", out_dtype=task.workload.out_dtype,
        )

    monkeypatch.setattr(at_mod, "_evaluate_task_on_device", _mock_partial_fail)
    out_cfg = tmp_path / "partial_err.json"
    rc_part = cli_main([
        "run", "--trace", str(trace_fp), "-o", str(out_cfg),
        "--arch", "gfx938", "--num-cu", "64", "--model", "model_a", "--devices", "0", "--json",
    ])
    assert rc_part == 1
    assert out_cfg.is_file()

    # 3) Cross-model & cross-kind resume MUST raise ConfigValidationError (P0-11)
    with pytest.raises(ConfigValidationError):
        run_autotune(AutoTuneOptions(
            trace_path=trace_fp, output_path=out_cfg, arch="gfx938", num_cu=64,
            model_name="model_b", devices=[0], resume=True,
        ))
    with pytest.raises(ConfigValidationError):
        run_autotune(AutoTuneOptions(
            trace_path=trace_fp, output_path=out_cfg, arch="gfx938", num_cu=64,
            model_name="step5", kind="patch", devices=[0], resume=True,
        ))

    # 4) --force with all-SKIPPED MUST overwrite stale previous policies cleanly (never retain old winners!) (P0-10)
    monkeypatch.setattr(
        at_mod, "_evaluate_task_on_device",
        lambda task, **kw: TaskOutcome(
            family=task.workload.family, mode=task.workload.gemm_type, shape_key=task.shape_key,
            target_m=task.target_m, m_bucket_val=task.m_bucket, state="SKIPPED",
            reason="baseline fastest", out_dtype=task.workload.out_dtype,
        ),
    )
    force_res = run_autotune(AutoTuneOptions(
        trace_path=trace_fp, output_path=out_cfg, arch="gfx938", num_cu=64,
        model_name="model_a", devices=[0], force=True,
    ))
    assert force_res["status"] == "complete" and force_res["committed"] == 0
    assert load_config_file(out_cfg)["policies"] == {}

    # 5) Empty queue distinguishes already_verified vs no_matching_workloads (P0-10)
    empty_res = run_autotune(AutoTuneOptions(
        trace_path=trace_fp, output_path=tmp_path / "nomatch.json", arch="gfx938", num_cu=64,
        families=["w4a16_bf16"], model_name="model_a", devices=[0],
    ))
    assert empty_res["status"] == "no_matching_workloads"


def test_fault_injection_multiprocess_bounded_exit_and_bench_integrity(tmp_path: Path, monkeypatch):
    import multiprocessing
    import time as _time
    import humming.tune.autotuner as at_mod

    # 1) Hard crash (os._exit) AND pre-barrier exception exit parent in < 10s with zero orphan workers (P0-12)
    #    Use a lightweight zero-torch helper module so spawn workers start in <0.2s without HIP init overhead.
    helper_mod_name = f"_humming_mp_fault_{os.getpid()}"
    helper_py = tmp_path / f"{helper_mod_name}.py"
    helper_py.write_text(
        "import os\n"
        "def child_crash_before_barrier(rank_idx, barrier, res_q):\n"
        "    if rank_idx == 1:\n"
        "        os._exit(9)\n"
        "    try:\n"
        "        barrier.wait(timeout=30)\n"
        "        res_q.put({'ok': True, 'rank': rank_idx})\n"
        "    except Exception as exc:\n"
        "        res_q.put({'ok': False, 'rank': rank_idx, 'error': str(exc)})\n"
        "def child_raise_before_barrier(rank_idx, barrier, res_q):\n"
        "    try:\n"
        "        if rank_idx == 1:\n"
        "            raise RuntimeError('injected pre-barrier worker error')\n"
        "        barrier.wait(timeout=30)\n"
        "        res_q.put({'ok': True, 'rank': rank_idx})\n"
        "    except Exception as exc:\n"
        "        try:\n"
        "            barrier.abort()\n"
        "        except Exception:\n"
        "            pass\n"
        "        res_q.put({'ok': False, 'rank': rank_idx, 'error': str(exc)})\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    prev_pypath = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv("PYTHONPATH", f"{tmp_path}:{prev_pypath}" if prev_pypath else str(tmp_path))
    import importlib
    helper_mod = importlib.import_module(helper_mod_name)
    try:
        ctx = multiprocessing.get_context("spawn")
        for target_fn in (helper_mod.child_crash_before_barrier, helper_mod.child_raise_before_barrier):
            bar = ctx.Barrier(2)
            q = ctx.Queue()
            procs = [ctx.Process(target=target_fn, args=(r, bar, q)) for r in (0, 1)]
            for p in procs:
                p.start()
            t0 = _time.monotonic()
            with pytest.raises(RuntimeError, match="Benchmark worker failure"):
                at_mod._collect_bench_packets_bounded(procs, q, bar, timeout_seconds=15.0)
            elapsed = _time.monotonic() - t0
            assert elapsed < 10.0, f"bounded worker cleanup took too long: {elapsed:.1f}s"
            assert all(not p.is_alive() for p in procs)
    finally:
        sys.modules.pop(helper_mod_name, None)

    # 2) Mocked 2-rank benchmark with identical layer_sig but divergent schedule/CTA -> cross_rank_consistent=False, ok=False, CLI rc=1 (P0-13)
    #    PLUS Reference OOM sets ref_us=None (never default_us!) and missing down sets down_us=None (no 0.55 estimate!) (P0-14)
    pdir = tmp_path / "bench_int"
    pdir.mkdir()
    tr_fp = pdir / "workloads.jsonl"
    tr_fp.write_text(
        json.dumps({
            "version": 1, "family": "w8a8_int8", "arch": "gfx938", "num_cu": 64,
            "gemm_type": "dense", "experts": 1, "n": 4096, "k": 4096,
            "a_dtype": "int8", "b_dtype": "int8", "out_dtype": "bfloat16",
            "group_size": 0, "block_size": 0, "rank": 0, "count": 10,
            "point_counts": {"16:0": 10}, "m_counts": {"16": 10},
        }) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(at_mod, "_dedupe_and_validate_devices", lambda devs, a, c: list(devs))

    class _FakeProc:
        exitcode = 0
        def start(self): pass
        def is_alive(self): return False
        def terminate(self): pass
        def join(self, timeout=None): pass
        def kill(self): pass

    class _FakeCtx:
        def Barrier(self, n): return None
        def Queue(self): return None
        def Process(self, target=None, args=()): return _FakeProc()

    monkeypatch.setattr(multiprocessing, "get_context", lambda method="spawn": _FakeCtx())
    monkeypatch.setattr(
        at_mod,
        "_collect_bench_packets_bounded",
        lambda procs, res_q, bar, timeout_seconds: [
            {
                "ok": True, "rank": 0, "device": 0, "layer_sig": "same_sig",
                "rows": [{
                    "item_idx": 0, "rank": 0, "device": 0, "family": "w8a8_int8", "gemm_type": "dense",
                    "shape_key": "4096:4096", "target_m": 16, "valid_shape_m": 0, "m_bucket": 16, "m_display": "16",
                    "default_schedule": "a(42)", "tuned_schedule": "b(53)", "tuned_schedule_id": 53,
                    "tuned_ctas": 0, "tuned_source": "external",
                    "ref_us": None, "ref_error": "oom", "default_us": 20.0, "tuned_median_us": 15.0, "tuned_p95_us": 16.0,
                }],
                "act_chain": [{
                    "family": "w4a8_int8", "mode": "grouped_masked", "gemm_type": "grouped_masked",
                    "experts": 11, "rows": 176, "gate_up_n": 3072, "intermediate_dim": 1536, "inter_dim": 1536,
                    "r_valid": 176, "status": "INCOMPLETE_NO_MATCHING_DOWN", "kernel": "silu_quant.cu::humming_silu_mul_token_i8",
                    "gate_up_us": 30.0, "activation_us": 4.0, "act_quant_us": 4.0,
                    "down_us": None, "chain_total_us": None, "moe_chain_share_pct": None, "act_share_pct": None,
                    "useful_bw_gbps": 500.0, "act_useful_gbps": 500.0, "useful_bw_pct": 50.0, "act_roofline_pct": 50.0,
                }],
            },
            {
                "ok": True, "rank": 1, "device": 1, "layer_sig": "same_sig",
                "rows": [{
                    "item_idx": 0, "rank": 1, "device": 1, "family": "w8a8_int8", "gemm_type": "dense",
                    "shape_key": "4096:4096", "target_m": 16, "valid_shape_m": 0, "m_bucket": 16, "m_display": "16",
                    "default_schedule": "a(42)", "tuned_schedule": "c(54)", "tuned_schedule_id": 54,
                    "tuned_ctas": 0, "tuned_source": "external",
                    "ref_us": None, "ref_error": "oom", "default_us": 20.0, "tuned_median_us": 16.0, "tuned_p95_us": 17.0,
                }],
                "act_chain": [],
            },
        ],
    )
    rc_div = cli_main([
        "bench", "--plan", str(pdir), "--gpus", "2", "--mode", "concurrent",
        "--arch", "gfx938", "--num-cu", "64", "--json",
    ])
    assert rc_div == 1
    b_conc = load_config_file(pdir / "bench_2gpu_concurrent.json")
    assert b_conc["ok"] is False and b_conc["cross_rank_consistent"] is False
    assert b_conc["results"][0]["ref_us"] is None and b_conc["results"][0]["ref_error"] == "oom"
    assert b_conc["geomean_vs_reference"] is None and b_conc["reference_coverage_count"] == 0
    assert b_conc["activation_chain"][0]["down_us"] is None

    # 3) Multi-mode benchmark retention: 1-GPU + 8-GPU concurrent + 8-GPU sharded ALL appear in report (P1-11)
    rep_dir = tmp_path / "multi_bench_rep"
    rep_dir.mkdir()
    rep_cfg_obj = _base_config(arch="gfx938", num_cu=64, policies={})
    rep_cfg_id = compute_config_id(rep_cfg_obj)
    _write_json(rep_dir / "gfx938_64cu.json", rep_cfg_obj)
    for fname, mode_s, gpus_n, slow_v in (
        ("bench_1gpu.json", "single", 1, 15.0),
        ("bench_8gpu_concurrent.json", "concurrent", 8, 16.5),
        ("bench_8gpu_sharded.json", "sharded", 8, None),
    ):
        _write_json(rep_dir / fname, {
            "ok": True, "model": "test_model", "target": "gfx938_64cu", "arch": "gfx938", "num_cu": 64,
            "config_id": rep_cfg_id,
            "gpus": gpus_n, "mode": mode_s, "cross_rank_consistent": True,
            "geomean_vs_default": 1.15, "geomean_vs_reference": 1.80, "reference_coverage_count": 1,
            "results": [{
                "family": "w8a8_int8", "gemm_type": "dense", "shape_key": "4096:4096", "m_display": "16",
                "ref_us": 27.0, "default_us": 17.25, "tuned_median_us": 15.0, "tuned_p95_us": 15.5,
                "slowest_rank_us": slow_v, "speedup_vs_default": 1.15, "speedup_vs_ref": 1.80,
            }],
        })
    rep_multi = render_integration_report(rep_dir)
    assert set(rep_multi["benchmarks_included"]) >= {"bench_1gpu.json", "bench_8gpu_concurrent.json", "bench_8gpu_sharded.json"}
    rep_md = Path(rep_multi["report_path"]).read_text(encoding="utf-8")
    assert "bench_1gpu.json" in rep_md and "bench_8gpu_concurrent.json" in rep_md and "bench_8gpu_sharded.json" in rep_md


def test_codex_residual_p0_p1_closure_matrix(tmp_path: Path, monkeypatch):
    """Targeted regression suite closing Codex P0-R01..P0-R05 and P1-R01..P1-R04."""
    from concurrent.futures import ProcessPoolExecutor
    import importlib
    import multiprocessing
    import time as _time
    import humming.tune.autotuner as at_mod
    from humming.tune import workload_policy as wp_mod

    # ------------------------------------------------------------------
    # P0-R01: _force_shutdown_executor captures handles BEFORE shutdown() and kills hung spawn workers!
    # ------------------------------------------------------------------
    hang_mod_name = f"_humming_exec_hang_{os.getpid()}"
    (tmp_path / f"{hang_mod_name}.py").write_text(
        "import os, time\n"
        "def hang_worker(pid_file):\n"
        "    open(pid_file, 'w').write(str(os.getpid()))\n"
        "    time.sleep(60)\n"
        "    return 1\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    prev_pp = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv("PYTHONPATH", f"{tmp_path}:{prev_pp}" if prev_pp else str(tmp_path))
    hang_mod = importlib.import_module(hang_mod_name)
    try:
        pid_file = tmp_path / "hung_worker.pid"
        ctx = multiprocessing.get_context("spawn")
        ex = ProcessPoolExecutor(max_workers=1, mp_context=ctx)
        fut = ex.submit(hang_mod.hang_worker, str(pid_file))
        deadline = _time.monotonic() + 10.0
        while not pid_file.is_file() and _time.monotonic() < deadline:
            _time.sleep(0.05)
        assert pid_file.is_file(), "spawned executor worker did not start within 10s"
        worker_pid = int(pid_file.read_text().strip())
        t0 = _time.monotonic()
        at_mod._force_shutdown_executor(ex, wait_s=3.0)
        elapsed = _time.monotonic() - t0
        assert elapsed < 5.0, f"_force_shutdown_executor took too long: {elapsed:.2f}s"
        with pytest.raises(ProcessLookupError):
            os.kill(worker_pid, 0)
        fut.cancel()
    finally:
        sys.modules.pop(hang_mod_name, None)

    # ------------------------------------------------------------------
    # P0-R02: build-defaults compiles in memory & checks --prev-defaults BEFORE writing, rejecting overlap!
    # ------------------------------------------------------------------
    out_bd = tmp_path / "bd_out"
    rc_ok = cli_main(["build-defaults", "--write", "-o", str(out_bd), "--json"])
    assert rc_ok == 0 and (out_bd / "defaults" / "gfx938_64cu.json").is_file()
    # Mutate baseline in out_bd/defaults to simulate historical extra shape that would be overwritten if write ran first
    prev_938_fp = out_bd / "defaults" / "gfx938_64cu.json"
    orig_prev_bytes = prev_938_fp.read_bytes()
    # Overlapping --output-dir and --prev-defaults MUST fail non-zero and NOT overwrite destination
    rc_ov = cli_main([
        "build-defaults", "--check", "--write", "-o", str(out_bd),
        "--prev-defaults", str(out_bd / "defaults"), "--json",
    ])
    assert rc_ov != 0
    assert prev_938_fp.read_bytes() == orig_prev_bytes
    # Separate regression baseline with an extra historical shape MUST fail non-zero AND write ZERO files to new -o!
    prev_sep = tmp_path / "prev_sep_defaults"
    prev_sep.mkdir()
    prev_extra = load_config_file(prev_938_fp)
    prev_extra["policies"].setdefault("w16a16", {}).setdefault("dense", {})["9984:9984"] = {
        "ranges": [{"m_min": 1, "m_max": 16, "schedule": "dense_n32_w4", "ctas": 0}]
    }
    _write_json(prev_sep / "gfx938_64cu.json", prev_extra)
    out_reg = tmp_path / "bd_reg_out"
    rc_reg = cli_main([
        "build-defaults", "--write", "-o", str(out_reg), "--prev-defaults", str(prev_sep), "--json",
    ])
    assert rc_reg != 0
    assert not out_reg.exists(), "regression failure must not write any files into --output-dir"

    # ------------------------------------------------------------------
    # P0-R03: Patch baseline strictly validates official model, target, variant, digest & complete blacklist!
    # ------------------------------------------------------------------
    tr_fp = tmp_path / "p0r_trace.jsonl"
    tr_fp.write_text(
        json.dumps({
            "version": 1, "family": "w8a8_int8", "arch": "gfx938", "num_cu": 64,
            "gemm_type": "dense", "experts": 1, "n": 4096, "k": 4096,
            "a_dtype": "int8", "b_dtype": "int8", "out_dtype": "bfloat16",
            "group_size": 0, "block_size": 0, "rank": 0, "count": 5,
            "point_counts": {"16:0": 5}, "m_counts": {"16": 5},
        }) + "\n",
        encoding="utf-8",
    )
    for bad_mod, bad_var in (
        ("default", ""),
        ("none", ""),
        ("unknown-nonexistent-model", ""),
        ("step5", "missing_variant"),
    ):
        with pytest.raises(ConfigValidationError):
            run_autotune(AutoTuneOptions(
                trace_path=tr_fp, output_path=tmp_path / "bad_patch.json",
                arch="gfx938", num_cu=64, kind="patch", model_name=bad_mod, variant=bad_var, dry_run=True,
            ))
    for bad_nm in ("default", "none"):
        bp = _base_config(arch="gfx938", num_cu=64, kind="patch", model=bad_nm)
        snap_bp, rep_bp = _compile_config_dict(bp, source="external", path="<bp>", expected_arch="gfx938", expected_num_cu=64)
        assert snap_bp is None and not rep_bp.ok
    ok_patch_dry = run_autotune(AutoTuneOptions(
        trace_path=tr_fp, output_path=tmp_path / "ok_patch.json",
        arch="gfx938", num_cu=64, kind="patch", model_name="step5", variant="skew", dry_run=True,
    ))
    assert ok_patch_dry["status"] == "dry_run" and ok_patch_dry["baseline_model"] == "step5@skew"
    # --model step5@skew --kind patch MUST NOT duplicate @skew@skew in deployment card!
    monkeypatch.setattr(at_mod, "_dedupe_and_validate_devices", lambda devs, a, c: [0])
    monkeypatch.setattr(
        at_mod, "_evaluate_task_on_device",
        lambda task, **kw: TaskOutcome(
            family=task.workload.family, mode=task.workload.gemm_type, shape_key=task.shape_key,
            target_m=task.target_m, m_bucket_val=task.m_bucket, state="COMMITTED",
            winner_schedule=53, winner_name="w8_dense_n128_s4", winner_ctas=0,
            gain_pct=10.0, gain_us=1.0, out_dtype=task.workload.out_dtype,
        ),
    )
    ok_patch_run = run_autotune(AutoTuneOptions(
        trace_path=tr_fp, output_path=tmp_path / "ok_patch_run.json",
        arch="gfx938", num_cu=64, kind="patch", model_name="step5@skew", devices=[0],
    ))
    assert ok_patch_run["status"] == "complete"
    card_txt = ok_patch_run["deployment_card"]["card"]
    assert "step5@skew" in card_txt and "step5@skew@skew" not in card_txt

    # ------------------------------------------------------------------
    # P0-R04 & P0-R05: Resume verifies baseline_digest, config_id, workloads_digest, quarantined ABI;
    #                  unverified/unstable SKIPPED not marked verified; skew partial/interrupted propagates!
    # ------------------------------------------------------------------
    monkeypatch.setattr(at_mod, "_dedupe_and_validate_devices", lambda devs, a, c: [0])
    # (a) Unstable ABBA SKIPPED (verified=False, retryable=True) -> status="partial", NOT in verified_points, card != VERIFIED
    monkeypatch.setattr(
        at_mod, "_evaluate_task_on_device",
        lambda task, **kw: TaskOutcome(
            family=task.workload.family, mode=task.workload.gemm_type, shape_key=task.shape_key,
            target_m=task.target_m, m_bucket_val=task.m_bucket, state="SKIPPED",
            reason="unstable ABBA measurement (drift=20.0% > 12%)", out_dtype=task.workload.out_dtype,
            verified=False, retryable=True,
        ),
    )
    out_unst = tmp_path / "unstable.json"
    res_unst = run_autotune(AutoTuneOptions(
        trace_path=tr_fp, output_path=out_unst, arch="gfx938", num_cu=64, model_name="m_unst", devices=[0],
    ))
    assert res_unst["status"] == "partial" and res_unst["deployment_card"]["status"] != "VERIFIED"
    mf_unst = load_config_file(out_unst.with_name(f".{out_unst.stem}.manifest.json"))
    assert mf_unst["verified_points"] == []

    # (b) No legal candidates SKIPPED (verified=False, retryable=False) -> status="unverified", card="UNVERIFIED"
    monkeypatch.setattr(
        at_mod, "_evaluate_task_on_device",
        lambda task, **kw: TaskOutcome(
            family=task.workload.family, mode=task.workload.gemm_type, shape_key=task.shape_key,
            target_m=task.target_m, m_bucket_val=task.m_bucket, state="SKIPPED",
            reason="no legal candidates", out_dtype=task.workload.out_dtype,
            verified=False, retryable=False,
        ),
    )
    out_nocand = tmp_path / "nocand.json"
    res_nocand = run_autotune(AutoTuneOptions(
        trace_path=tr_fp, output_path=out_nocand, arch="gfx938", num_cu=64, model_name="m_nocand", devices=[0],
    ))
    assert res_nocand["status"] == "unverified" and res_nocand["deployment_card"]["status"] == "UNVERIFIED"

    # (c) Commit one point cleanly, then test resume guards on baseline_digest, config_id, workloads_digest, quarantined ABI
    monkeypatch.setattr(
        at_mod, "_evaluate_task_on_device",
        lambda task, **kw: TaskOutcome(
            family=task.workload.family, mode=task.workload.gemm_type, shape_key=task.shape_key,
            target_m=task.target_m, m_bucket_val=task.m_bucket, state="COMMITTED",
            winner_schedule=53, winner_name="w8_dense_n128_s4", winner_ctas=0,
            gain_pct=10.0, gain_us=1.0, out_dtype=task.workload.out_dtype,
        ),
    )
    out_res = tmp_path / "res_guard.json"
    r1 = run_autotune(AutoTuneOptions(
        trace_path=tr_fp, output_path=out_res, arch="gfx938", num_cu=64, model_name="m_res", devices=[0],
    ))
    assert r1["status"] == "complete"
    # 3x consecutive auto-resume on identical trace MUST succeed cleanly without self-induced config_id mismatch!
    r2 = run_autotune(AutoTuneOptions(
        trace_path=tr_fp, output_path=out_res, arch="gfx938", num_cu=64, model_name="m_res", devices=[0],
    ))
    r3 = run_autotune(AutoTuneOptions(
        trace_path=tr_fp, output_path=out_res, arch="gfx938", num_cu=64, model_name="m_res", devices=[0],
    ))
    assert r2["status"] == "already_verified" and r3["status"] == "already_verified"
    mf_path = out_res.with_name(f".{out_res.stem}.manifest.json")
    mf_orig = load_config_file(mf_path)

    # Missing required identity key in manifest MUST reject resume (never silently skip check!)
    mf_missing_key = copy.deepcopy(mf_orig)
    mf_missing_key["job_identity"].pop("baseline_digest", None)
    _write_json(mf_path, mf_missing_key)
    with pytest.raises(ConfigValidationError, match="missing required identity field"):
        run_autotune(AutoTuneOptions(
            trace_path=tr_fp, output_path=out_res, arch="gfx938", num_cu=64, model_name="m_res", devices=[0],
        ))

    # MoE routing distribution change (balanced vs skew rank_counts) MUST change workloads_digest!
    w_bal = TraceWorkload(
        family="w4a8_int8", arch="gfx938", num_cu=64, gemm_type="grouped_masked", experts=4,
        n=2048, k=1024, a_dtype="int8", b_dtype="int8", out_dtype="bfloat16",
        top_k=2, m_counts={16: 4}, point_counts={"16:16": 4}, rank_counts={0: [[4, 4, 4, 4]]},
    )
    w_skw = TraceWorkload(
        family="w4a8_int8", arch="gfx938", num_cu=64, gemm_type="grouped_masked", experts=4,
        n=2048, k=1024, a_dtype="int8", b_dtype="int8", out_dtype="bfloat16",
        top_k=2, m_counts={16: 4}, point_counts={"16:16": 4}, rank_counts={0: [[16, 0, 0, 0]]},
    )
    assert at_mod._compute_workloads_digest([w_bal]) != at_mod._compute_workloads_digest([w_skw])

    # Tamper baseline_digest -> resume MUST reject
    mf_bad_bd = copy.deepcopy(mf_orig)
    mf_bad_bd["job_identity"]["baseline_digest"] = "0000stale_digest"
    _write_json(mf_path, mf_bad_bd)
    with pytest.raises(ConfigValidationError, match="baseline_digest"):
        run_autotune(AutoTuneOptions(
            trace_path=tr_fp, output_path=out_res, arch="gfx938", num_cu=64, model_name="m_res", devices=[0],
        ))

    # Tamper manifest config_id -> resume MUST reject
    mf_bad_cid = copy.deepcopy(mf_orig)
    mf_bad_cid["config_id"] = "deadbeef_tampered"
    _write_json(mf_path, mf_bad_cid)
    with pytest.raises(ConfigValidationError, match="config_id"):
        run_autotune(AutoTuneOptions(
            trace_path=tr_fp, output_path=out_res, arch="gfx938", num_cu=64, model_name="m_res", devices=[0],
        ))

    # Restore valid manifest, but change trace workload M point -> workloads_digest mismatch MUST reject
    _write_json(mf_path, mf_orig)
    tr_fp2 = tmp_path / "p0r_trace_changed.jsonl"
    tr_fp2.write_text(
        json.dumps({
            "version": 1, "family": "w8a8_int8", "arch": "gfx938", "num_cu": 64,
            "gemm_type": "dense", "experts": 1, "n": 4096, "k": 4096,
            "a_dtype": "int8", "b_dtype": "int8", "out_dtype": "bfloat16",
            "group_size": 0, "block_size": 0, "rank": 0, "count": 5,
            "point_counts": {"32:0": 5}, "m_counts": {"32": 5},
        }) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigValidationError, match="workloads_digest"):
        run_autotune(AutoTuneOptions(
            trace_path=tr_fp2, output_path=out_res, arch="gfx938", num_cu=64, model_name="m_res", devices=[0],
        ))

    # Quarantined family_abi=2 on disk -> resume MUST refuse & _merge_and_validate_config MUST refuse overwrite
    q_cfg = load_config_file(out_res)
    q_cfg["meta"]["family_abi"]["w8a8_int8"] = 2
    _write_json(out_res, q_cfg)
    with pytest.raises(ConfigValidationError, match="quarantined family_abi"):
        run_autotune(AutoTuneOptions(
            trace_path=tr_fp, output_path=out_res, arch="gfx938", num_cu=64, model_name="m_res", devices=[0],
        ))
    with pytest.raises(ConfigValidationError, match="quarantined family_abi"):
        at_mod._merge_and_validate_config(
            q_cfg,
            TaskOutcome(
                family="w8a8_int8", mode="dense", shape_key="4096:4096", target_m=32, m_bucket_val=32,
                state="COMMITTED", winner_schedule=53, winner_name="w8_dense_n128_s4", winner_ctas=0,
            ),
            arch="gfx938", num_cu=64, output_path=out_res,
        )

    # (d) Skew sub-task interrupted / partial propagates worst status to parent (NEVER complete / VERIFIED!)
    sk_plan_dir = tmp_path / "skew_prop_plan"
    sk_plan_dir.mkdir()
    _write_json(sk_plan_dir / "model_plan.json", {
        "model": "m_skew", "target": {"arch": "gfx938", "num_cu": 64},
        "architecture_summary": {"swiglu_clamp_limit": 0.0},
    })
    (sk_plan_dir / "workloads.jsonl").write_text(tr_fp.read_text(encoding="utf-8"), encoding="utf-8")
    (sk_plan_dir / "workloads_skew.jsonl").write_text(tr_fp.read_text(encoding="utf-8"), encoding="utf-8")
    real_run_at = at_mod.run_autotune
    call_seq = {"n": 0}

    def _skew_interrupted_wrapper(opts: AutoTuneOptions):
        call_seq["n"] += 1
        if call_seq["n"] == 2:
            return {"status": "interrupted", "failed": 0, "total_verified": 0}
        return real_run_at(opts)

    monkeypatch.setattr(at_mod, "run_autotune", _skew_interrupted_wrapper)
    sk_res = at_mod.run_autotune(AutoTuneOptions(
        plan_dir=sk_plan_dir, arch="gfx938", num_cu=64, model_name="m_skew",
        devices=[0], tune_skew=True, consolidate=False,
    ))
    monkeypatch.setattr(at_mod, "run_autotune", real_run_at)
    assert sk_res["status"] == "interrupted" and sk_res["deployment_card"]["status"] != "VERIFIED"

    # ------------------------------------------------------------------
    # P1-R01: consolidate_config uses fspec.current_abi (no AttributeError) & does NOT fabricate fresh source_sha!
    # ------------------------------------------------------------------
    no_abi_cfg = _base_config(
        arch="gfx938", num_cu=64,
        policies={
            "w8a8_int8": {
                "dense": {
                    "4096:4096": {"ranges": [{"m_min": 16, "m_max": 16, "schedule": "w8_dense_n128_s4", "ctas": 0}]}
                }
            }
        },
    )
    no_abi_cfg["meta"].pop("family_abi", None)
    no_abi_cfg["meta"].pop("kernel_fingerprint", None)
    no_abi_cfg["meta"]["tuning"].pop("source_sha", None)
    no_abi_cfg["meta"]["tuning"]["status"] = ""
    no_abi_cfg["meta"]["tuning"]["verified_workloads"] = 0
    no_abi_fp = _write_json(tmp_path / "no_abi_no_sha.json", no_abi_cfg)
    no_abi_dir = tmp_path / "no_abi_rep_dir"
    no_abi_dir.mkdir()
    no_abi_out = no_abi_dir / "gfx938_64cu.json"
    cons_res_unv = consolidate_config(no_abi_fp, output_path=no_abi_out, kind="model")
    cons_data = load_config_file(no_abi_out)
    assert cons_data["meta"]["family_abi"]["w8a8_int8"] == 1
    assert cons_data["meta"]["tuning"]["source_sha"] == {} and cons_data["meta"]["kernel_fingerprint"] == {}
    # Hand-written config with zero verification credentials MUST NOT become VERIFIED after consolidate!
    assert cons_data["meta"]["tuning"]["status"] == "unverified"
    assert cons_data["meta"]["tuning"]["verified_workloads"] == 0
    assert cons_res_unv["deployment_card"]["status"] == "UNVERIFIED"
    assert render_integration_report(no_abi_dir)["status"] == "UNVERIFIED"

    # Verified main + UNVERIFIED or FAILED --skew-config MUST degrade to worst status (NEVER VERIFIED!)
    ver_main_cfg = _base_config(
        arch="gfx938", num_cu=64, model="m_skv",
        policies={"w8a8_int8": {"dense": {"4096:4096": {"ranges": [{"m_min": 16, "m_max": 16, "schedule": "w8_dense_n128_s4", "ctas": 0}]}}}},
    )
    unv_skew_cfg = _base_config(
        arch="gfx938", num_cu=64, model="m_skv",
        policies={"w4a8_int8": {"grouped_masked": {"11:3072:4096": {"ranges": [{"m_min": 8, "m_max": 16, "schedule": "slider_bm32_bk128", "ctas": 3, "ctas_mode": "per_cu"}]}}}},
    )
    unv_skew_cfg["meta"]["tuning"]["status"] = ""
    unv_skew_cfg["meta"]["tuning"]["verified_workloads"] = 0
    sk_dir_chk = tmp_path / "skew_unv_cons"
    sk_dir_chk.mkdir()
    sk_out_fp = sk_dir_chk / "gfx938_64cu.json"
    sk_cons = consolidate_config(
        _write_json(tmp_path / "ver_main.json", ver_main_cfg),
        output_path=sk_out_fp,
        skew_config_path=_write_json(tmp_path / "unv_skew.json", unv_skew_cfg),
    )
    assert sk_cons["deployment_card"]["status"] == "UNVERIFIED"
    assert load_config_file(sk_out_fp)["meta"]["tuning"]["status"] == "unverified"
    assert render_integration_report(sk_dir_chk)["status"] == "UNVERIFIED"

    # Skew-exclusive family with quarantined ABI=2 MUST be rejected even when main declares unused ABI=1!
    abi2_skew_cfg = copy.deepcopy(unv_skew_cfg)
    abi2_skew_cfg["meta"]["tuning"]["status"] = "complete"
    abi2_skew_cfg["meta"]["tuning"]["verified_workloads"] = 1
    abi2_skew_cfg["meta"]["family_abi"]["w4a8_int8"] = 2
    with pytest.raises(ConfigValidationError, match="family_abi mismatch"):
        consolidate_config(
            _write_json(tmp_path / "ver_main_abi1.json", ver_main_cfg),
            output_path=tmp_path / "should_not_exist.json",
            skew_config_path=_write_json(tmp_path / "abi2_skew.json", abi2_skew_cfg),
        )
    assert not (tmp_path / "should_not_exist.json").exists()

    # Skew-exclusive family with missing source_sha MUST NOT inherit main's unrelated SHA!
    nosha_skew_cfg = copy.deepcopy(unv_skew_cfg)
    nosha_skew_cfg["meta"]["tuning"]["status"] = "complete"
    nosha_skew_cfg["meta"]["tuning"]["verified_workloads"] = 1
    nosha_skew_cfg["meta"]["kernel_fingerprint"].pop("w4a8_int8", None)
    nosha_skew_cfg["meta"]["tuning"]["source_sha"].pop("w4a8_int8", None)
    nosha_out_fp = tmp_path / "skew_nosha_out.json"
    consolidate_config(
        _write_json(tmp_path / "ver_main_with_w4_sha.json", ver_main_cfg),
        output_path=nosha_out_fp,
        skew_config_path=_write_json(tmp_path / "nosha_skew.json", nosha_skew_cfg),
    )
    nosha_out_data = load_config_file(nosha_out_fp)
    assert "w4a8_int8" not in nosha_out_data["meta"]["tuning"]["source_sha"]

    # Partial config resuming remaining task with 0 new commits (SKIPPED) MUST upgrade on-disk status to complete!
    tr_2pt = tmp_path / "p1_partial_2pt.jsonl"
    tr_2pt.write_text(
        json.dumps({
            "version": 1, "family": "w8a8_int8", "arch": "gfx938", "num_cu": 64,
            "gemm_type": "dense", "experts": 1, "n": 4096, "k": 4096,
            "a_dtype": "int8", "b_dtype": "int8", "out_dtype": "bfloat16",
            "group_size": 0, "block_size": 0, "rank": 0, "count": 5,
            "point_counts": {"16:0": 5, "32:0": 5}, "m_counts": {"16": 5, "32": 5},
        }) + "\n",
        encoding="utf-8",
    )
    out_p2c = tmp_path / "partial_to_complete.json"
    eval_calls = {"n": 0}
    def _eval_first_commit_second_unstable(task, **kw):
        eval_calls["n"] += 1
        if eval_calls["n"] == 1:
            return TaskOutcome(
                family=task.workload.family, mode=task.workload.gemm_type, shape_key=task.shape_key,
                target_m=task.target_m, m_bucket_val=task.m_bucket, state="COMMITTED",
                winner_schedule=53, winner_name="w8_dense_n128_s4", winner_ctas=0,
                gain_pct=10.0, gain_us=1.0, out_dtype=task.workload.out_dtype,
            )
        return TaskOutcome(
            family=task.workload.family, mode=task.workload.gemm_type, shape_key=task.shape_key,
            target_m=task.target_m, m_bucket_val=task.m_bucket, state="SKIPPED",
            reason="unstable ABBA", out_dtype=task.workload.out_dtype, verified=False, retryable=True,
        )
    monkeypatch.setattr(at_mod, "_evaluate_task_on_device", _eval_first_commit_second_unstable)
    p2c_r1 = run_autotune(AutoTuneOptions(
        trace_path=tr_2pt, output_path=out_p2c, arch="gfx938", num_cu=64, model_name="m_p2c", devices=[0],
    ))
    assert p2c_r1["status"] == "partial" and load_config_file(out_p2c)["meta"]["tuning"]["status"] == "partial"
    # Resume finishes remaining task as verified SKIPPED (0 new commits) -> disk MUST upgrade to complete & match manifest!
    monkeypatch.setattr(
        at_mod, "_evaluate_task_on_device",
        lambda task, **kw: TaskOutcome(
            family=task.workload.family, mode=task.workload.gemm_type, shape_key=task.shape_key,
            target_m=task.target_m, m_bucket_val=task.m_bucket, state="SKIPPED",
            reason="baseline fastest", out_dtype=task.workload.out_dtype, verified=True,
        ),
    )
    p2c_r2 = run_autotune(AutoTuneOptions(
        trace_path=tr_2pt, output_path=out_p2c, arch="gfx938", num_cu=64, model_name="m_p2c", devices=[0],
    ))
    assert p2c_r2["status"] == "complete"
    assert load_config_file(out_p2c)["meta"]["tuning"]["status"] == "complete"
    # Subsequent 3rd run resumes cleanly with already_verified
    p2c_r3 = run_autotune(AutoTuneOptions(
        trace_path=tr_2pt, output_path=out_p2c, arch="gfx938", num_cu=64, model_name="m_p2c", devices=[0],
    ))
    assert p2c_r3["status"] == "already_verified"

    # Directory HUMMING_TUNE_CONFIG resolution in run_benchmark() AND --model step5@skew dedup in bench card!
    dir_cfg_root = tmp_path / "dir_cfg_bench"
    dir_cfg_root.mkdir()
    dir_cfg_obj = _base_config(arch="gfx938", num_cu=64, kind="patch", model="step5", policies={
        "w8a8_int8": {"dense": {"4096:4096": {"ranges": [{"m_min": 16, "m_max": 16, "schedule": "w8_dense_n128_s4", "ctas": 0}]}}}
    })
    dir_cfg_obj["meta"]["variant"] = "skew"
    _write_json(dir_cfg_root / "gfx938_64cu.json", dir_cfg_obj)
    monkeypatch.setenv("HUMMING_TUNE_CONFIG", str(dir_cfg_root))
    monkeypatch.setattr(
        at_mod, "_bench_worker_process",
        lambda r_idx, d_id, bar, q, *a, **kw: q.put({
            "ok": True, "rank": 0, "device": 0, "layer_sig": "dir_sig", "act_chain": [],
            "rows": [{
                "item_idx": 0, "rank": 0, "device": 0, "family": "w8a8_int8", "gemm_type": "dense",
                "shape_key": "4096:4096", "target_m": 16, "valid_shape_m": 0, "m_bucket": 16, "m_display": "16",
                "default_schedule": "a(42)", "tuned_schedule": "b(53)", "tuned_schedule_id": 53,
                "tuned_ctas": 0, "tuned_source": "external",
                "ref_us": 20.0, "ref_error": None, "default_us": 18.0, "tuned_median_us": 15.0, "tuned_p95_us": 16.0,
            }],
        }),
    )
    dir_b_res = run_benchmark(BenchOptions(trace_path=tr_fp, gpus=1, arch="gfx938", num_cu=64, model="step5@skew"))
    assert dir_b_res["config_id"] == compute_config_id(dir_cfg_obj)
    b_card_txt = dir_b_res["deployment_card"]["card"]
    assert str(dir_cfg_root / "gfx938_64cu.json") in b_card_txt
    assert "step5@skew" in b_card_txt and "step5@skew@skew" not in b_card_txt
    monkeypatch.delenv("HUMMING_TUNE_CONFIG", raising=False)

    # ------------------------------------------------------------------
    # P0-R05 & P1-R02: Report refuses VERIFIED on unverified/no_matching_workloads AND excludes mismatched/empty-ID benches!
    # ------------------------------------------------------------------
    rep_unv_dir = tmp_path / "rep_unv"
    rep_unv_dir.mkdir()
    hand_cfg = _base_config(arch="gfx938", num_cu=64, model="model_x", policies={})
    hand_cfg["meta"]["tuning"]["status"] = ""
    hand_cfg["meta"]["tuning"]["verified_workloads"] = 0
    _write_json(rep_unv_dir / "gfx938_64cu.json", hand_cfg)
    rep_unv = render_integration_report(rep_unv_dir)
    assert rep_unv["status"] == "UNVERIFIED"

    _write_json(rep_unv_dir / "run_manifest.json", {"status": "no_matching_workloads", "model": "model_x"})
    rep_nmw = render_integration_report(rep_unv_dir)
    assert rep_nmw["status"] == "UNVERIFIED"

    # Bench mismatch filtering: wrong model, wrong config_id, and missing config_id MUST ALL be excluded!
    rep_mis_dir = tmp_path / "rep_mis"
    rep_mis_dir.mkdir()
    mc_cfg = _base_config(arch="gfx938", num_cu=64, model="model_x", policies={})
    _write_json(rep_mis_dir / "gfx938_64cu.json", mc_cfg)
    _write_json(rep_mis_dir / "bench_1gpu.json", {
        "ok": True, "model": "other_model", "arch": "gfx938", "num_cu": 64, "config_id": compute_config_id(mc_cfg),
        "gpus": 1, "mode": "single", "results": [],
    })
    _write_json(rep_mis_dir / "bench_8gpu_concurrent.json", {
        "ok": True, "model": "model_x", "arch": "gfx938", "num_cu": 64, "config_id": "wrong_cid_9999",
        "gpus": 8, "mode": "concurrent", "results": [],
    })
    _write_json(rep_mis_dir / "bench_8gpu_sharded.json", {
        "ok": True, "model": "model_x", "arch": "gfx938", "num_cu": 64, "config_id": "",
        "gpus": 8, "mode": "sharded", "results": [],
    })
    rep_mis = render_integration_report(rep_mis_dir)
    assert rep_mis["benchmarks_included"] == []
    assert len(rep_mis["consistency_warnings"]) == 3
    assert rep_mis["status"] == "UNVERIFIED_MISMATCH"

    # ------------------------------------------------------------------
    # P1-R04: workload_policy.use_linear cache keyed by filename & isolated when HUMMING_TUNE_MODEL is set!
    # ------------------------------------------------------------------
    wp_a = _write_json(tmp_path / "wp_a.json", {"linear": {"4096:4096": {"16": True}}})
    wp_b = _write_json(tmp_path / "wp_b.json", {"linear": {"4096:4096": {"16": False}}})
    monkeypatch.setenv("HUMMING_WORKLOAD_POLICY", str(wp_a))
    assert wp_mod.use_linear(16, 4096, 4096) is True
    monkeypatch.setenv("HUMMING_WORKLOAD_POLICY", str(wp_b))
    assert wp_mod.use_linear(16, 4096, 4096) is False
    monkeypatch.setenv("HUMMING_WORKLOAD_POLICY", str(wp_a))
    monkeypatch.setenv("HUMMING_TUNE_MODEL", "glm-5")
    assert wp_mod.policy() == {} and wp_mod.use_linear(16, 4096, 4096) is False


def test_standalone_setup_compiler_without_torch(tmp_path: Path):
    # Isolated PEP-517 wheel build MUST materialize manifest.json + defaults/*.json with ZERO torch import! (P0-16)
    out_dir = tmp_path / "isolated_wheel_configs"
    code = (
        "import importlib.util, sys\n"
        "from pathlib import Path\n"
        "sys.modules['torch'] = None\n"
        f"spec = importlib.util.spec_from_file_location('humming_setup_mod', {str(REPO_ROOT / 'setup.py')!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        f"build_fn = mod._load_standalone_config_compiler(Path({str(REPO_ROOT)!r}))\n"
        f"bundle = build_fn(Path({str(_BUILTIN_CONFIG_DIR)!r}), write=True, output_root=Path({str(out_dir)!r}))\n"
        "assert bundle['ok'] and not bundle['errors'] and not bundle['conflicts'], bundle\n"
        "assert 'torch' not in sys.modules or sys.modules['torch'] is None\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"standalone compiler failed without torch:\nSTDOUT={proc.stdout}\nSTDERR={proc.stderr}"
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "defaults" / "gfx936_80cu.json").is_file()
    assert (out_dir / "defaults" / "gfx938_64cu.json").is_file()
    assert not (_BUILTIN_CONFIG_DIR / "manifest.json").exists()


@pytest.mark.skipif(not _is_hcu(), reason="Requires live Hygon HCU device")
def test_e2e_public_humming_gemm_cache_invalidation_and_unknown_masked_dispatch(tmp_path: Path, monkeypatch):
    from humming import dtypes
    from humming.config import LayerConfig
    from humming.jit.hip import device_arch, device_cu_count, registered_config
    from humming.kernel.humming import HummingKernel
    from humming.ops.gemm import humming_gemm
    from humming.ops.hip_w8a8 import pack_w8a8_n32
    from humming.tune import get_heuristics_config

    dev = torch.device("cuda", 0)
    arch = device_arch(dev)
    num_cu = device_cu_count(dev)

    # 1) Public prepare_kernels + get_heuristics_config MUST invalidate immediately on HUMMING_TUNE_CONFIG switch (P0-02)
    lc = LayerConfig(
        shape_n=4096, shape_k=4096, a_dtype=dtypes.int8, b_dtype=dtypes.uint8,
        c_dtype=dtypes.bfloat16, as_dtype=dtypes.float32, bs_dtype=dtypes.float32, hip_arch=arch,
    )
    cfg_a = _write_json(
        tmp_path / "pub_a.json",
        _base_config(
            arch=arch, num_cu=num_cu,
            policies={
                "w8a8_int8": {
                    "dense": {
                        "4096:4096": {"ranges": [{"m_min": 1, "m_max": 32, "schedule": "w8_dense_n32_w4", "ctas": 0, "ctas_mode": "abs", "out_dtype": "bfloat16"}]}
                    }
                }
            },
        ),
    )
    cfg_b = _write_json(
        tmp_path / "pub_b.json",
        _base_config(
            arch=arch, num_cu=num_cu,
            policies={
                "w8a8_int8": {
                    "dense": {
                        "4096:4096": {"ranges": [{"m_min": 1, "m_max": 32, "schedule": "w8_dense_n128_s4", "ctas": 0, "ctas_mode": "abs", "out_dtype": "bfloat16"}]}
                    }
                }
            },
        ),
    )
    monkeypatch.setenv("HUMMING_TUNE_CONFIG", str(cfg_a))
    get_config_manager().reset()
    h_a = get_heuristics_config(lc, shape_m=16, gemm_type="dense", device=dev)
    k_a = HummingKernel.prepare_kernels(lc.to_str(), {"gemm_type": "dense"}, device=dev)
    t_a = json.loads(registered_config(k_a, 16)["tuning"])
    assert h_a["hcu_w4a8_schedule"] == 42 and t_a["hcu_w4a8_schedule"] == 42

    monkeypatch.setenv("HUMMING_TUNE_CONFIG", str(cfg_b))
    get_config_manager().reset()
    h_b = get_heuristics_config(lc, shape_m=16, gemm_type="dense", device=dev)
    k_b = HummingKernel.prepare_kernels(lc.to_str(), {"gemm_type": "dense"}, device=dev)
    t_b = json.loads(registered_config(k_b, 16)["tuning"])
    assert h_b["hcu_w4a8_schedule"] == 53 and t_b["hcu_w4a8_schedule"] == 53

    # 2) Public humming_gemm on grouped_masked with valid_shape_m=0 MUST NOT freeze static rows schedule;
    #    must hit runtime unknown-valid_m dispatch (SLIDER_ADAPT / analytical) and record true source! (P0-06)
    monkeypatch.delenv("HUMMING_TUNE_CONFIG", raising=False)
    monkeypatch.delenv("HUMMING_TUNE_MODEL", raising=False)
    get_config_manager().reset()
    rec_dir = tmp_path / "pub_masked_rec"
    monkeypatch.setenv("HUMMING_RECORD_SHAPES", str(rec_dir))
    rec = refresh_recorder_from_env()
    assert rec is not None

    experts, cap, n_m, k_m = 16, 128, 4096, 4096
    lc_m = LayerConfig(
        shape_n=n_m, shape_k=k_m, num_experts=experts, a_dtype=dtypes.int8, b_dtype=dtypes.uint8,
        c_dtype=dtypes.bfloat16, as_dtype=dtypes.float32, bs_dtype=dtypes.float32, hip_arch=arch,
    )
    x_m = torch.randint(-32, 33, (experts * cap, k_m), dtype=torch.int8, device=dev)
    w_raw = torch.randint(-32, 33, (experts, n_m, k_m), dtype=torch.int8, device=dev)
    wp = pack_w8a8_n32(w_raw)
    sa = torch.full((experts * cap,), 0.05, dtype=torch.float32, device=dev)
    sb = torch.full((experts, n_m), 0.05, dtype=torch.float32, device=dev)
    counts = torch.full((experts,), 8, dtype=torch.int32, device=dev)
    out = humming_gemm(
        layer_config=lc_m.to_str(),
        compute_config=json.dumps({"gemm_type": "grouped_masked"}),
        inputs=x_m, weight=wp, weight_scale=sb, input_scale=sa, expert_layout=counts, valid_shape_m=0,
    )
    torch.cuda.synchronize()
    assert out.shape == (experts * cap, n_m)
    rec.flush()
    monkeypatch.delenv("HUMMING_RECORD_SHAPES", raising=False)
    refresh_recorder_from_env()

    wls = merge_trace_dir(rec_dir)
    assert len(wls) == 1
    # Must record analytical (NOT falsely "explicit"!) and select SLIDER_ADAPT (4) for large cap with valid_shape_m=0!
    assert "explicit" not in wls[0].observed_sources
    assert 4 in wls[0].observed_schedules
