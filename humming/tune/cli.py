# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Unified command-line interface for Humming HCU Model Onboarding, Auto-Tuning & Config Governance.

Grouped subcommands:
- Daily workflow: ``plan``, ``run``, ``bench``, ``report``
- Consolidation:  ``consolidate``
- Operations:     ``list``, ``info``, ``explain``, ``validate``, ``diff``, ``build-defaults``, ``impact``
- Maintenance:    ``capabilities``, ``doctor``, ``migrate``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any


def _parse_devices(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    seen: set[int] = set()
    out: list[int] = []
    for part in raw.split(","):
        p = part.strip()
        if not p:
            continue
        if not p.isdigit():
            raise argparse.ArgumentTypeError(f"invalid device id {p!r}")
        d = int(p)
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out or None


def _parse_csv(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    return [p.strip() for p in raw.split(",") if p.strip()] or None


def _parse_overrides(raw_list: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in raw_list or []:
        if "=" not in item:
            raise argparse.ArgumentTypeError(f"--override expects KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        k = k.strip()
        if not k:
            raise argparse.ArgumentTypeError(f"empty override key in {item!r}")
        out[k] = v.strip()
    return out


def _normalize_plan_dir(raw: str | None) -> Path | None:
    if not raw:
        return None
    p = Path(raw)
    if p.is_file() and p.name == "model_plan.json":
        return p.parent
    return p


def _cmd_plan(args: argparse.Namespace) -> int:
    from humming.tune.onboarding import build_model_plan

    hf_p = Path(args.hf_config)
    default_model = args.model or hf_p.parent.name or "custom-model"
    out_dir = Path(args.output_dir) if args.output_dir else (Path.cwd() / "tune_runs" / default_model)

    plan = build_model_plan(
        hf_config_path=hf_p,
        model_id=args.model or "",
        arch=args.arch,
        num_cu=args.num_cu,
        p_spec_raw=args.p,
        d_spec_raw=args.d,
        grid_tier=args.grid_tier,
        overrides=_parse_overrides(args.override),
        trace_path=args.trace,
        output_dir=out_dir,
    )
    if args.json:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
    else:
        tgt = plan["target"]
        acts = plan.get("activation_audit") or []
        fallback_acts = sum(1 for a in acts if a.get("classification") != "FAST_PATH_HIT")
        print(
            f"[humming-tune plan] status={plan['status']} | model={plan['model']} | "
            f"{tgt['arch']}/{tgt['num_cu']}CU | balanced_workloads={plan['workloads_count']} "
            f"skew_workloads={plan['skew_workloads_count']} | out={out_dir}"
        )
        print(
            f"  activation audit: {len(acts)} stage(s) checked "
            f"({len(acts) - fallback_acts} FAST_PATH_HIT, {fallback_acts} risk/opportunity)"
        )
        ambs = plan.get("ambiguities") or []
        if ambs:
            print("  provisional ambiguities (pass --override KEY=VALUE to lock):")
            for amb in ambs:
                print(
                    f"    - {amb['field']}: {amb['question']} "
                    f"(default: {amb['provisional_default']}; {amb['override_hint']})"
                )
        else:
            print(f"  next: humming-tune run --plan {out_dir} --preset fast")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from humming.tune.autotuner import AutoTuneOptions, run_autotune

    plan_dir = _normalize_plan_dir(args.plan)
    trace_path = Path(args.trace) if args.trace else None
    if plan_dir is None and trace_path is None:
        print("ERROR: humming-tune run requires either --plan <dir> or --trace <path>", file=sys.stderr)
        return 2
    if plan_dir is None and not args.output:
        print("ERROR: -o/--output is required when running with --trace without --plan", file=sys.stderr)
        return 2

    opts = AutoTuneOptions(
        trace_path=trace_path,
        output_path=Path(args.output) if args.output else None,
        plan_dir=plan_dir,
        preset=args.preset,
        budget_seconds=args.budget_seconds,
        devices=_parse_devices(args.devices),
        resume=bool(args.resume),
        force=bool(args.force),
        families=_parse_csv(args.families),
        arch=args.arch,
        num_cu=args.num_cu,
        model_name=args.model or "",
        kind=args.kind,
        variant=args.variant or "",
        tune_skew=bool(args.tune_skew),
        consolidate=bool(args.consolidate),
        tp=args.tp,
        ep=args.ep,
        min_gain_pct=args.min_gain_pct,
        min_decode_gain_us=args.min_decode_gain_us,
        max_regression_pct=args.max_regression_pct,
        dry_run=bool(args.dry_run),
    )
    result = run_autotune(opts)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(
            f"[humming-tune run] status={result['status']} | committed={result['committed']} "
            f"skipped={result['skipped']} failed={result['failed']} | elapsed={result['elapsed_s']:.1f}s"
        )
        print(f"[humming-tune run] output={result['output_path']}")
        if result.get("resume_cmd"):
            print(f"[humming-tune run] resume with: {result['resume_cmd']}")
        card_obj = result.get("deployment_card") or {}
        if card_obj.get("card"):
            print(card_obj["card"])
    ok_statuses = ("complete", "already_verified", "interrupted", "partial", "dry_run")
    return 0 if (result["status"] in ok_statuses and int(result.get("failed", 0) or 0) == 0) else 1


def _cmd_bench(args: argparse.Namespace) -> int:
    from humming.tune.autotuner import BenchOptions, run_benchmark

    plan_dir = _normalize_plan_dir(args.plan)
    trace_path = Path(args.trace) if args.trace else None
    if plan_dir is None and trace_path is None:
        print("ERROR: humming-tune bench requires --plan <dir> or --trace <path>", file=sys.stderr)
        return 2

    opts = BenchOptions(
        plan_dir=plan_dir,
        trace_path=trace_path,
        config_path=Path(args.config) if args.config else None,
        model=args.model or "",
        output_path=Path(args.output) if args.output else None,
        gpus=int(args.gpus),
        devices=_parse_devices(args.devices),
        mode=args.mode,
        arch=args.arch,
        num_cu=args.num_cu,
        families=_parse_csv(args.families),
        max_workloads=int(args.max_workloads),
        iters=int(args.iters),
    )
    res = run_benchmark(opts)
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        g_def = res.get("geomean_vs_default")
        g_ref = res.get("geomean_vs_reference")
        g_def_s = f"{g_def:.4f}x" if isinstance(g_def, (int, float)) else "N/A"
        g_ref_s = f"{g_ref:.4f}x" if isinstance(g_ref, (int, float)) else "N/A"
        print(
            f"[humming-tune bench] ok={res.get('ok', True)} | {res['target']} | gpus={res['gpus']} ({res['mode']}) | "
            f"workloads={res['workloads_benchmarked']} | geomean_vs_default={g_def_s} | "
            f"geomean_vs_ref={g_ref_s} | rank_consistent={res['cross_rank_consistent']} | "
            f"elapsed={res['elapsed_s']:.1f}s"
        )
        for row in (res.get("results") or [])[:15]:
            slow_u = row.get("slowest_rank_us")
            slow_s = f"{slow_u:.2f}us" if isinstance(slow_u, (int, float)) else "N/A"
            print(
                f"  {row['family']}/{row['gemm_type']}/{row['shape_key']} ({row['m_display']}): "
                f"def={row['default_us']:.2f}us -> tuned={row['tuned_median_us']:.2f}us "
                f"(slowest_rank={slow_s}, {row['speedup_vs_default']:.3f}x)"
            )
        for ac in res.get("activation_chain") or []:
            dn_u = ac.get("down_us")
            sh_p = ac.get("act_share_pct")
            gu_u = ac.get("gate_up_us")
            aq_u = ac.get("act_quant_us")
            gbps = ac.get("act_useful_gbps")
            rf_p = ac.get("act_roofline_pct")
            dn_s = f"{dn_u:.2f}us" if isinstance(dn_u, (int, float)) else "N/A"
            sh_s = f"{sh_p:.1f}%" if isinstance(sh_p, (int, float)) else "N/A"
            gu_s = f"{gu_u:.2f}us" if isinstance(gu_u, (int, float)) else "N/A"
            aq_s = f"{aq_u:.2f}us" if isinstance(aq_u, (int, float)) else "N/A"
            gb_s = f"{gbps:.1f} GB/s" if isinstance(gbps, (int, float)) else "N/A"
            rf_s = f"{rf_p:.1f}% HBM" if isinstance(rf_p, (int, float)) else "N/A"
            print(
                f"  [MoE chain:{ac.get('status', 'OK')}] {ac['family']} E={ac['experts']} M={ac['rows']} 2I={ac['gate_up_n']}: "
                f"gate_up={gu_s} + act_quant={aq_s} ({sh_s}, {gb_s}, {rf_s}) + down={dn_s}"
            )
        if res.get("output_path"):
            print(f"[humming-tune bench] saved={res['output_path']}")
        card_obj = res.get("deployment_card") or {}
        if card_obj.get("card"):
            print(card_obj["card"])
    return 0 if res.get("ok", False) else 1


def _cmd_report(args: argparse.Namespace) -> int:
    from humming.tune.onboarding import render_integration_report

    plan_arg = args.plan
    run_dir_raw = args.run_dir or plan_arg
    if not run_dir_raw:
        print("ERROR: humming-tune report requires <run_dir> or --plan <dir>", file=sys.stderr)
        return 2
    rdir = _normalize_plan_dir(run_dir_raw)
    assert rdir is not None
    plan_fp = Path(plan_arg) if (plan_arg and Path(plan_arg).is_file()) else None

    res = render_integration_report(
        rdir,
        plan_path=plan_fp,
        config_path=args.config,
        bench_path=args.bench,
        output_path=args.output,
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(
            f"[humming-tune report] status={res['status']} | model={res['model']} | "
            f"target={res['target']} | report={res['report_path']}"
        )
        card_obj = res.get("deployment_card") or {}
        if card_obj.get("card"):
            print(card_obj["card"])
    return 0


def _cmd_consolidate(args: argparse.Namespace) -> int:
    from humming.tune.onboarding import consolidate_config

    res = consolidate_config(
        args.source_config,
        output_path=args.output,
        model=args.model,
        aliases=_parse_csv(args.aliases),
        extends=args.extends,
        kind=args.kind,
        variant=args.variant or "",
        skew_config_path=args.skew_config,
        deployments=_parse_csv(args.deployments),
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(
            f"[humming-tune consolidate] model={res['model']} ({res['kind']}) | target={res['target']} | "
            f"shapes={res['shape_count']} buckets={res['bucket_count']} variants={res['variants']} | "
            f"id={res['config_id']} -> {res['output_path']}"
        )
        card_obj = res.get("deployment_card") or {}
        if card_obj.get("card"):
            print(card_obj["card"])
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    from humming.tune.hcu_config import _BUILTIN_CONFIG_DIR, list_models

    root = Path(args.config_root) if args.config_root else _BUILTIN_CONFIG_DIR
    models = list_models(arch=args.arch, config_root=root)
    if args.json:
        print(json.dumps({"models": models}, indent=2, ensure_ascii=False))
        return 0
    print(f"[humming-tune list] {len(models)} registered model(s):")
    for m in models:
        t_parts = []
        for tk, tv in sorted((m.get("targets") or {}).items()):
            v_str = f" variants={tv['variants']}" if tv.get("variants") else ""
            t_parts.append(f"{tk}({tv.get('shape_count', 0)} shapes{v_str})")
        alias_all = list(m.get("aliases") or []) + list(m.get("wildcard_aliases") or [])
        ext_str = f" extends={m['extends']}" if m.get("extends") else ""
        print(f"  - {m['model']}{ext_str}: {', '.join(t_parts)} | aliases={alias_all}")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    from humming.tune.hcu_config import _BUILTIN_CONFIG_DIR, get_model_info

    root = Path(args.config_root) if args.config_root else _BUILTIN_CONFIG_DIR
    info = get_model_info(args.selector, arch=args.arch, config_root=root)
    if args.json:
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0
    print(
        f"[humming-tune info] selector={info['selector']} -> model={info['model']} "
        f"(variant={info['variant'] or 'none'}, match={info['match_kind']}, validation={info['validation']})"
    )
    print(f"  aliases={info['aliases']} | wildcards={info['wildcard_aliases']} | extends={info['extends'] or 'none'}")
    for tk, tv in sorted((info.get("targets") or {}).items()):
        print(
            f"  target {tk}: {tv.get('shape_count', 0)} shapes / {tv.get('bucket_count', 0)} buckets | "
            f"id={tv.get('config_id')} | variants={tv.get('variants') or []}"
        )
    return 0


def _cmd_explain(args: argparse.Namespace) -> int:
    from humming.tune.hcu_config import _BUILTIN_CONFIG_DIR, explain_decision, explain_environment

    root = Path(args.config_root) if args.config_root else _BUILTIN_CONFIG_DIR
    if args.env or args.check:
        res = explain_environment(
            arch=args.arch,
            num_cu=args.num_cu,
            config_path=args.config,
            model=args.model,
            check=bool(args.check),
            config_root=root,
        )
        if args.json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return 0 if res.get("ok", True) else 1
        print(
            f"[humming-tune explain --env] OK | target={res['target']} | "
            f"HUMMING_TUNE_MODEL={res['env']['HUMMING_TUNE_MODEL']!r} | "
            f"HUMMING_TUNE_CONFIG={res['env']['HUMMING_TUNE_CONFIG']!r} | "
            f"STRICT={res['env']['HUMMING_TUNE_STRICT']}"
        )
        for idx, layer in enumerate(res.get("active_layers") or [], 1):
            print(
                f"  [{idx}] {layer['layer']}: {layer['config_name']} (id={layer['config_id']}, "
                f"kind={layer['kind']}, shapes={layer['shape_count']}, match={layer['match_kind'] or 'default'})"
            )
        return 0

    missing = [flag for flag, val in (("--family", args.family), ("--arch", args.arch), ("--mode", args.mode), ("--n", args.n), ("--k", args.k), ("--m", args.m)) if val is None]
    if missing:
        print(f"ERROR: workload explain requires {', '.join(missing)} (or pass --env)", file=sys.stderr)
        return 2

    res = explain_decision(
        family=args.family,
        arch=args.arch,
        gemm_type=args.mode,
        experts=args.experts,
        n=int(args.n),
        k=int(args.k),
        rows=int(args.m),
        valid_shape_m=int(args.valid_m or 0),
        cu_count=args.num_cu,
        group_size=args.group_size,
        block_size=args.block_size,
        a_dtype=args.a_dtype or "",
        b_dtype=args.b_dtype or "",
        out_dtype=args.out_dtype,
        config_path=args.config,
        model=args.model,
        config_root=root,
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    print(
        f"[humming-tune explain] source={res['source']} | {res['arch']}/{res['num_cu']}CU | "
        f"{res['family']}/{res['gemm_type']}/{res['shape_key']} (M={res['m_evaluated']})"
    )
    print(
        f"  selected: {res['schedule_name']} (id={res['schedule_id']}) | "
        f"persistent_ctas={res['persistent_ctas']} | config={res['config_name']}"
    )
    if res.get("bucket"):
        print(f"  bucket: {res['bucket']}")
    print(f"  reason: {res['reason']}")
    for w in res.get("warnings") or []:
        print(f"  WARNING: {w}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    from humming.tune.hcu_config import validate_config
    from humming.tune.recorder import merge_trace_dir

    workloads = merge_trace_dir(args.trace) if args.trace else None
    report = validate_config(
        args.config,
        arch=args.arch,
        num_cu=args.num_cu,
        strict=bool(args.strict),
        check_source_drift=bool(args.check_source_drift),
        forbid_deprecated=bool(args.forbid_deprecated),
        trace_workloads=workloads,
        is_official=bool(args.official),
    )
    perf_summary: dict[str, Any] | None = None
    if report.ok and args.check_performance:
        if workloads is None:
            report.errors.append("--check-performance requires --trace <path>")
        else:
            resolved_cfg = Path(report.path)
            if resolved_cfg.is_dir():
                report.errors.append("--check-performance on a config directory requires --arch <target>")
            else:
                from humming.tune.autotuner import revalidate_performance

                perf_summary = revalidate_performance(
                    resolved_cfg,
                    workloads,
                    devices=_parse_devices(args.devices),
                )
                if not perf_summary.get("ok", True):
                    report.errors.extend(perf_summary.get("errors", ["performance revalidation failed"]))

    payload = {
        "ok": report.ok,
        "path": report.path,
        "name": report.name,
        "config_id": report.config_id,
        "kind": report.kind,
        "arch": report.arch,
        "num_cu": report.num_cu,
        "shape_count": report.shape_count,
        "bucket_count": report.bucket_count,
        "variant_count": report.variant_count,
        "fingerprint_mismatches": report.fingerprint_mismatches,
        "isolated_families": report.isolated_families,
        "deprecated_schedules": report.deprecated_schedules,
        "trace_coverage": report.trace_coverage,
        "performance_revalidation": perf_summary,
        "warnings": report.warnings,
        "errors": report.errors,
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        status = "OK" if report.ok else "FAILED"
        print(
            f"[humming-tune validate] {status} | {report.name or report.path} ({report.kind}) | "
            f"{report.arch}/{report.num_cu}CU | {report.shape_count} shapes | "
            f"{report.bucket_count} buckets | id={report.config_id}"
        )
        if report.trace_coverage is not None:
            tc = report.trace_coverage
            print(
                f"  trace coverage: {tc['hit_workloads']}/{tc['total_workloads']} workloads "
                f"({tc['weighted_coverage_pct']:.1f}% weighted)"
            )
        for w in report.warnings:
            print(f"  WARNING: {w}")
        for e in report.errors:
            print(f"  ERROR: {e}", file=sys.stderr)
    return 0 if report.ok else 1


def _cmd_diff(args: argparse.Namespace) -> int:
    from humming.tune.hcu_config import diff_configs

    res = diff_configs(args.old_config, args.new_config)
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    s = res["summary"]
    print(
        f"[humming-tune diff] {res['old']['name']} ({res['old']['id']}) -> "
        f"{res['new']['name']} ({res['new']['id']})"
    )
    print(
        f"  summary: +{s['added']} added, -{s['removed']} removed, "
        f"~{s['changed']} changed, ={s['unchanged']} unchanged"
    )
    for k, v in (res.get("meta_changes") or {}).items():
        print(f"  meta.{k}: {v['old']} -> {v['new']}")
    for item in res["added"]:
        print(f"  + {item['family']}/{item['mode']}/{item['shape_key']}: {item['new']}")
    for item in res["removed"]:
        print(f"  - {item['family']}/{item['mode']}/{item['shape_key']}: {item['old']}")
    for item in res["changed"]:
        print(f"  ~ {item['family']}/{item['mode']}/{item['shape_key']}:")
        print(f"      old: {item['old']}")
        print(f"      new: {item['new']}")
    return 0


def _cmd_build_defaults(args: argparse.Namespace) -> int:
    from humming.tune.hcu_config import (
        _BUILTIN_CONFIG_DIR,
        ConfigValidationError,
        build_defaults_and_manifest,
        check_default_pool_regression,
        load_config_file,
        write_compiled_defaults_bundle,
    )

    root = Path(args.config_root) if args.config_root else _BUILTIN_CONFIG_DIR
    out_dir = Path(args.output_dir) if args.output_dir else None

    # Guard official source tree before any work if --write is requested
    if args.write:
        target_out = out_dir.resolve() if out_dir is not None else root.resolve()
        builtin_resolved = _BUILTIN_CONFIG_DIR.resolve()
        if target_out == builtin_resolved or builtin_resolved in target_out.parents:
            raise ConfigValidationError(
                "refusing to write derived manifest.json / defaults/*.json into the official source tree "
                f"({target_out}); pass an external -o/--output-dir (e.g. /tmp/out)"
            )

    # Always compile purely in memory FIRST so --prev-defaults regression checks run BEFORE any disk write!
    bundle = build_defaults_and_manifest(root, write=False)

    errors: list[str] = list(bundle.get("errors") or [])
    conflicts: list[Any] = list(bundle.get("conflicts") or [])
    regressions: list[Any] = []
    regression_checked = False
    if args.prev_defaults:
        regression_checked = True
        prev_p = Path(args.prev_defaults)
        if args.write:
            dest_root = (out_dir if out_dir is not None else root).resolve()
            dest_defaults = (dest_root / "defaults").resolve()
            prev_res = prev_p.resolve()
            if (
                prev_res == dest_root
                or prev_res == dest_defaults
                or dest_defaults in prev_res.parents
                or prev_res in dest_defaults.parents
            ):
                errors.append(
                    f"--prev-defaults ({prev_p}) overlaps --output-dir ({dest_root}); "
                    "refusing to compare against destination directory"
                )
        if not prev_p.exists():
            errors.append(f"--prev-defaults path does not exist: {prev_p}")
        elif prev_p.is_dir():
            prev_files = sorted(f for f in prev_p.glob("*.json") if not f.name.startswith(".") and f.name != "manifest.json")
            if not prev_files:
                errors.append(f"no previous Default Pool .json files found in {prev_p}")
            for pfp in prev_files:
                tk = pfp.stem
                prev_data = load_config_file(pfp)
                cand_def = (bundle.get("defaults") or {}).get(tk)
                if cand_def is None:
                    regressions.append({
                        "kind": "target_removed",
                        "target": tk,
                        "detail": f"previously supported target {tk} disappeared from compiled Default Pool",
                    })
                else:
                    regressions.extend(check_default_pool_regression(prev_data, cand_def))
        else:
            prev_data = load_config_file(prev_p)
            matched_any = False
            for tk, cand_def in sorted((bundle.get("defaults") or {}).items()):
                if prev_data.get("target") == cand_def.get("target"):
                    matched_any = True
                    regressions.extend(check_default_pool_regression(prev_data, cand_def))
            if not matched_any:
                regressions.append({
                    "kind": "target_removed",
                    "target": str(prev_data.get("target")),
                    "detail": f"previous Default Pool target {prev_data.get('target')} disappeared from compiled Default Pool",
                })

    ok = bool(bundle.get("ok")) and len(errors) == 0 and len(conflicts) == 0 and len(regressions) == 0
    wrote_files = False
    if args.write and ok:
        write_compiled_defaults_bundle(
            out_dir if out_dir is not None else root,
            bundle["manifest"],
            bundle["defaults"],
            src_root=root,
        )
        wrote_files = True
    summary = {
        "ok": ok,
        "check_mode": bool(args.check),
        "regression_checked": regression_checked,
        "wrote_files": wrote_files,
        "targets": sorted((bundle.get("defaults") or {}).keys()),
        "models": sorted(((bundle.get("manifest") or {}).get("models") or {}).keys()),
        "default_shape_counts": {
            tk: sum(len(sm) for fm in d["policies"].values() for sm in fm.values())
            for tk, d in sorted((bundle.get("defaults") or {}).items())
        },
        "errors": errors,
        "conflicts": conflicts,
        "regressions": regressions,
    }
    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        st = "OK" if ok else "FAILED"
        reg_note = "checked" if regression_checked else "not_requested"
        print(
            f"[humming-tune build-defaults] {st} | models={summary['models']} | "
            f"defaults={summary['default_shape_counts']} | regressions={reg_note} | wrote={wrote_files}"
        )
        for e in errors:
            print(f"  ERROR: {e}", file=sys.stderr)
        for c in conflicts:
            print(f"  CONFLICT: {c}", file=sys.stderr)
        for r in regressions:
            print(f"  REGRESSION: {r}", file=sys.stderr)
    return 0 if ok else 1


def _cmd_impact(args: argparse.Namespace) -> int:
    from humming.tune.hcu_config import _BUILTIN_CONFIG_DIR, query_schedule_impact

    root = Path(args.config_root) if args.config_root else _BUILTIN_CONFIG_DIR
    sched_arg: int | str = int(args.schedule) if str(args.schedule).isdigit() else args.schedule
    res = query_schedule_impact(args.family, sched_arg, config_root=root)
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    print(
        f"[humming-tune impact] {res['family']} schedule={res['schedule_name']} (id={res['schedule_id']}): "
        f"{res['affected_count']} reference(s)"
    )
    for ref in res.get("affected") or []:
        print(f"  - {ref}")
    return 0


def _extract_subcommands(parser: argparse.ArgumentParser) -> list[str]:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return sorted(action.choices.keys())
    return []


def _cmd_capabilities(args: argparse.Namespace) -> int:
    from humming.tune.hcu_registry import introspect_capabilities

    subcmds = _extract_subcommands(build_parser())
    caps = introspect_capabilities(
        target_filter=args.target,
        family_filter=args.family,
        subcommands=subcmds,
    )
    if args.json:
        print(json.dumps(caps, indent=2, ensure_ascii=False))
        return 0
    t_names = [f"{t['arch']}({t['default_num_cu']}CU)" for t in caps["targets"]]
    f_names = [f"{f['family']}(abi={f['current_abi']}, {len(f['schedules'])} scheds)" for f in caps["families"]]
    print(
        f"[humming-tune capabilities] api=v{caps['capabilities_api_version']} "
        f"schema=v{caps['schema_version']} schedule=v{caps['schedule_version']}"
    )
    print(f"  targets    : {', '.join(t_names)}")
    print(f"  families   : {', '.join(f_names)}")
    print(f"  subcommands: {', '.join(caps['subcommands'])}")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    from humming.tune.hcu_config import _BUILTIN_CONFIG_DIR, run_doctor

    root = Path(args.config_root) if args.config_root else _BUILTIN_CONFIG_DIR
    res = run_doctor(root)
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        st = "HEALTHY" if res["ok"] else "ISSUES_FOUND"
        print(
            f"[humming-tune doctor] {st} | files_checked={res.get('checked_files', 0)} | "
            f"models={res.get('models_count', 0)} | targets={res.get('targets', [])}"
        )
        for iss in res.get("issues") or []:
            sev = str(iss.get("severity", "INFO")).upper()
            print(f"  [{sev}] ({iss.get('category', '')}) {iss.get('detail', iss)}")
    return 0 if res["ok"] else 1


def _cmd_migrate(args: argparse.Namespace) -> int:
    from humming.tune.hcu_config import migrate_configs

    if not args.dry_run and not args.output_dir:
        print("ERROR: humming-tune migrate --apply requires -o/--output-dir <dir>", file=sys.stderr)
        return 2
    res = migrate_configs(
        args.source_path,
        output_dir=args.output_dir,
        to_schema=int(args.to_schema),
        family=args.family,
        to_abi=args.to_abi,
        dry_run=bool(args.dry_run),
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    mode_tag = "DRY-RUN" if res.get("dry_run", True) else "APPLIED"
    files = res.get("files") or res.get("results") or []
    print(f"[humming-tune migrate] {mode_tag} | schema->v{args.to_schema} | files={len(files)}")
    for item in files:
        print(
            f"  - {item['file']}: status={item['status']} changed={item['changed']} "
            f"out={item.get('written_to') or '(preview)'}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="humming-tune",
        description="Humming HCU Model Onboarding, Auto-Tuning & Config Governance CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- Daily Workflow: plan -> run -> bench -> report ---
    p_plan = sub.add_parser("plan", help="Infer full-network GEMM/MoE workloads and audit intermediate activations")
    p_plan.add_argument("--hf-config", required=True, help="Path to HuggingFace config.json")
    p_plan.add_argument("--model", default="", help="Canonical model ID (e.g. step5, glm-5, x3)")
    p_plan.add_argument("--p", default="tp8 chunk=8192 scope=per-dp", help="Prefill parallelism & chunk spec")
    p_plan.add_argument("--d", default="tp8 bs=1..128 scope=per-dp", help="Decode parallelism & batch-size spec")
    p_plan.add_argument("--grid-tier", choices=("compact", "standard", "exhaustive"), default="standard")
    p_plan.add_argument("--override", action="append", default=[], help="Explicit KEY=VALUE override for ambiguities")
    p_plan.add_argument("--trace", default=None, help="Optional recorded trace path for hybrid reconciliation")
    p_plan.add_argument("--arch", default=None, help="Target GPU arch (e.g. gfx938, gfx936; auto-detected if omitted)")
    p_plan.add_argument("--num-cu", type=int, default=None, help="Target CU count")
    p_plan.add_argument("-o", "--output-dir", default=None, help="Output plan directory")
    p_plan.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p_plan.set_defaults(func=_cmd_plan)

    p_run = sub.add_parser("run", help="Run Anytime HCU auto-tuning from a model plan or recorded trace")
    p_run.add_argument("--plan", default=None, help="Model plan directory produced by humming-tune plan")
    p_run.add_argument("--trace", default=None, help="Recorded trace JSONL file or directory")
    p_run.add_argument("-o", "--output", default=None, help="Output tuned config JSON path")
    p_run.add_argument("--preset", choices=("fast", "balanced", "full"), default="fast")
    p_run.add_argument("--budget-seconds", type=int, default=None, help="Override time budget in seconds")
    p_run.add_argument("--devices", default=None, help="Comma-separated GPU device indices, e.g. 0,1,2,3")
    p_run.add_argument("--resume", dest="resume", action="store_true", default=True, help="Auto-resume (default)")
    p_run.add_argument("--no-resume", dest="resume", action="store_false", help="Disable auto-resume")
    p_run.add_argument("--force", action="store_true", help="Discard existing output config and restart tuning")
    p_run.add_argument("--families", default=None, help="Comma-separated subset of operator families")
    p_run.add_argument("--arch", default=None, help="Target GPU arch")
    p_run.add_argument("--num-cu", type=int, default=None)
    p_run.add_argument("--model", default="", help="Model ID written to config metadata")
    p_run.add_argument("--kind", choices=("model", "patch"), default="model", help="Config kind: model or patch")
    p_run.add_argument("--variant", default="", help="Optional variant tag (for patch or deployment card)")
    p_run.add_argument("--tune-skew", action="store_true", help="Also tune MoE hot-expert skew variant inline")
    p_run.add_argument("--no-consolidate", dest="consolidate", action="store_false", default=True)
    p_run.add_argument("--tp", type=int, default=1)
    p_run.add_argument("--ep", type=int, default=1)
    p_run.add_argument("--min-gain-pct", type=float, default=3.0)
    p_run.add_argument("--min-decode-gain-us", type=float, default=0.2)
    p_run.add_argument("--max-regression-pct", type=float, default=2.0)
    p_run.add_argument("--dry-run", action="store_true", help="Plan and prioritize tasks without GPU execution")
    p_run.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p_run.set_defaults(func=_cmd_run)

    p_bench = sub.add_parser("bench", help="Run 1-GPU or 8-GPU HCU performance & activation chain benchmark")
    p_bench.add_argument("--plan", default=None, help="Model plan directory produced by humming-tune plan")
    p_bench.add_argument("--trace", default=None, help="Recorded trace JSONL file or directory")
    p_bench.add_argument("--config", default=None, help="Explicit tuned config JSON path")
    p_bench.add_argument("--model", default="", help="Model selector (e.g. step5, step5@skew, glm-5)")
    p_bench.add_argument("--gpus", type=int, default=1, help="Number of GPUs to benchmark (e.g. 1 or 8)")
    p_bench.add_argument("--devices", default=None, help="Explicit comma-separated GPU IDs")
    p_bench.add_argument("--mode", choices=("auto", "concurrent", "sharded"), default="auto")
    p_bench.add_argument("--arch", default=None)
    p_bench.add_argument("--num-cu", type=int, default=None)
    p_bench.add_argument("--families", default=None, help="Comma-separated subset of operator families")
    p_bench.add_argument("--max-workloads", type=int, default=24)
    p_bench.add_argument("--iters", type=int, default=7)
    p_bench.add_argument("-o", "--output", default=None, help="Output benchmark JSON path")
    p_bench.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p_bench.set_defaults(func=_cmd_bench)

    p_rep = sub.add_parser("report", help="Render 8-section Markdown integration report & deployment guide")
    p_rep.add_argument("run_dir", nargs="?", default=None, help="Plan/run directory")
    p_rep.add_argument("--plan", default=None, help="Plan directory or model_plan.json path")
    p_rep.add_argument("--config", default=None, help="Tuned config JSON path")
    p_rep.add_argument("--bench", default=None, help="Benchmark results JSON path")
    p_rep.add_argument("-o", "--output", default=None, help="Output Markdown report path")
    p_rep.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p_rep.set_defaults(func=_cmd_report)

    # --- Advanced Consolidation ---
    p_cons = sub.add_parser("consolidate", help="Smooth M-intervals and package a model or patch config")
    p_cons.add_argument("source_config", help="Raw tuned config JSON path")
    p_cons.add_argument("-o", "--output", required=True, help="Output consolidated JSON path")
    p_cons.add_argument("--model", default="", help="Canonical model ID")
    p_cons.add_argument("--aliases", default="", help="Comma-separated model aliases and <prefix>.* wildcards")
    p_cons.add_argument("--extends", default="", help="Optional parent model ID (single-level)")
    p_cons.add_argument("--kind", choices=("model", "patch"), default="model")
    p_cons.add_argument("--variant", default="", help="Optional target variant for patch configs")
    p_cons.add_argument("--skew-config", default=None, help="Optional skew-tuned JSON to merge into variants.skew")
    p_cons.add_argument("--deployments", default="", help="Comma-separated deployment tags")
    p_cons.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p_cons.set_defaults(func=_cmd_consolidate)

    # --- Operations & Governance ---
    p_list = sub.add_parser("list", help="List all registered official HCU model policies")
    p_list.add_argument("--arch", default=None, help="Filter by target arch")
    p_list.add_argument("--config-root", default=None)
    p_list.add_argument("--json", action="store_true")
    p_list.set_defaults(func=_cmd_list)

    p_info = sub.add_parser("info", help="Inspect resolution, targets, aliases, and variants for a model selector")
    p_info.add_argument("selector", help="Model ID, alias, wildcard candidate, or <model>@<variant>")
    p_info.add_argument("--arch", default=None)
    p_info.add_argument("--config-root", default=None)
    p_info.add_argument("--json", action="store_true")
    p_info.set_defaults(func=_cmd_info)

    p_exp = sub.add_parser("explain", help="Explain active environment layers (--env) or a specific workload decision")
    p_exp.add_argument("--env", action="store_true", help="Inspect active environment variable resolution stack")
    p_exp.add_argument("--check", action="store_true", help="Verify environment configuration and exit non-zero on error")
    p_exp.add_argument("--family", default=None)
    p_exp.add_argument("--arch", default=None)
    p_exp.add_argument("--mode", default=None, choices=("dense", "grouped_masked", "grouped_contiguous", "indexed", "grouped_strided", "batched"))
    p_exp.add_argument("--experts", type=int, default=1)
    p_exp.add_argument("--n", type=int, default=None)
    p_exp.add_argument("--k", type=int, default=None)
    p_exp.add_argument("--m", type=int, default=None, help="Physical row dimension (or rows_per_expert for grouped_masked)")
    p_exp.add_argument("--valid-m", type=int, default=None, help="Optional valid_shape_m for grouped_masked")
    p_exp.add_argument("--num-cu", type=int, default=None)
    p_exp.add_argument("--group-size", type=int, default=0)
    p_exp.add_argument("--block-size", type=int, default=0)
    p_exp.add_argument("--a-dtype", default="")
    p_exp.add_argument("--b-dtype", default="")
    p_exp.add_argument("--out-dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    p_exp.add_argument("--config", default=None, help="Override HUMMING_TUNE_CONFIG path")
    p_exp.add_argument("--model", default=None, help="Override HUMMING_TUNE_MODEL selector")
    p_exp.add_argument("--config-root", default=None)
    p_exp.add_argument("--json", action="store_true")
    p_exp.set_defaults(func=_cmd_explain)

    p_val = sub.add_parser("validate", help="Validate an HCU tuning config JSON or directory")
    p_val.add_argument("config", help="Path to a config JSON file or directory")
    p_val.add_argument("--trace", default=None, help="Optional trace path for coverage diagnostics")
    p_val.add_argument("--strict", action="store_true", help="Treat drift, experimental schedules, and gaps as errors")
    p_val.add_argument("--check-source-drift", action="store_true", help="Fail if kernel source_sha drifted (CI gate)")
    p_val.add_argument("--forbid-deprecated", action="store_true", help="Fail if any deprecated schedule is referenced")
    p_val.add_argument("--official", action="store_true", help="Enforce official repo model rules")
    p_val.add_argument("--check-performance", action="store_true", help="Re-benchmark covered workloads on real HCU")
    p_val.add_argument("--devices", default=None, help="Device IDs for --check-performance")
    p_val.add_argument("--arch", default=None)
    p_val.add_argument("--num-cu", type=int, default=None)
    p_val.add_argument("--json", action="store_true")
    p_val.set_defaults(func=_cmd_validate)

    p_diff = sub.add_parser("diff", help="Compute a structured diff between two HCU tuning config JSON files")
    p_diff.add_argument("old_config")
    p_diff.add_argument("new_config")
    p_diff.add_argument("--json", action="store_true")
    p_diff.set_defaults(func=_cmd_diff)

    p_bdef = sub.add_parser("build-defaults", help="Compile manifest & Default Pool and check zero-conflict/regression")
    p_bdef.add_argument("--config-root", default=None)
    p_bdef.add_argument("-o", "--output-dir", default=None, help="Optional wheel output directory when --write is set")
    p_bdef.add_argument("--write", action="store_true", help="Materialize manifest.json and defaults/*.json to disk")
    p_bdef.add_argument("--check", action="store_true", help="Verify zero conflicts and optional zero-regression")
    p_bdef.add_argument("--prev-defaults", default=None, help="Previous defaults file or directory for regression gate")
    p_bdef.add_argument("--json", action="store_true")
    p_bdef.set_defaults(func=_cmd_build_defaults)

    p_imp = sub.add_parser("impact", help="Query reverse schedule impact across all official model configs")
    p_imp.add_argument("--family", required=True)
    p_imp.add_argument("--schedule", required=True, help="Schedule ID or schedule name")
    p_imp.add_argument("--config-root", default=None)
    p_imp.add_argument("--json", action="store_true")
    p_imp.set_defaults(func=_cmd_impact)

    # --- Maintenance & Introspection ---
    p_cap = sub.add_parser("capabilities", help="Introspect registered targets, families, schedules, and CLI contract")
    p_cap.add_argument("--target", default=None, help="Filter by target arch (e.g. gfx938 or gfx938_64cu)")
    p_cap.add_argument("--family", default=None, help="Filter by operator family")
    p_cap.add_argument("--json", action="store_true")
    p_cap.set_defaults(func=_cmd_capabilities)

    p_doc = sub.add_parser("doctor", help="Run repository-wide config & schema health audit")
    p_doc.add_argument("--config-root", default=None)
    p_doc.add_argument("--json", action="store_true")
    p_doc.set_defaults(func=_cmd_doctor)

    p_mig = sub.add_parser("migrate", help="Preview or apply idempotent schema/ABI normalization to config files")
    p_mig.add_argument("source_path", help="Config file or directory to inspect/migrate")
    p_mig.add_argument("-o", "--output-dir", default=None, help="Output directory when --apply is set")
    p_mig.add_argument("--to-schema", type=int, default=1)
    p_mig.add_argument("--family", default=None, help="Optional family for targeted ABI bump")
    p_mig.add_argument("--to-abi", type=int, default=None, help="Target ABI version for --family")
    p_mig.add_argument("--dry-run", dest="dry_run", action="store_true", default=True, help="Preview only (default)")
    p_mig.add_argument("--apply", dest="dry_run", action="store_false", help="Write migrated files to --output-dir")
    p_mig.add_argument("--json", action="store_true")
    p_mig.set_defaults(func=_cmd_migrate)

    return parser


def main(argv: list[str] | None = None) -> int:
    from humming.tune.hcu_config import ConfigValidationError

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ConfigValidationError, ValueError, KeyError, FileNotFoundError) as exc:
        if getattr(args, "json", False):
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2, ensure_ascii=False))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
