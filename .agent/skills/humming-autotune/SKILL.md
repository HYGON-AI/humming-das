---
name: humming-autotune
description: Unified workflow for Humming model onboarding, full-network GEMM/MoE shape inference, Anytime HCU auto-tuning, 1-GPU and 8-GPU benchmarking, intermediate activation audit/optimization, integration reporting, and HUMMING_TUNE_MODEL / HUMMING_TUNE_CONFIG deployment. Use whenever onboarding a model from HuggingFace config.json, tuning or benchmarking HCU kernels, inspecting or migrating tuning configs, or diagnosing activation bottlenecks.
---

# Humming Model Onboarding & HCU Auto-Tuning (`humming-autotune`)

Single unified entry point for taking any model (`config.json` + Prefill/Decode parallelism, or live `HUMMING_RECORD_SHAPES` traces) to a verified HCU tuning policy, 1-GPU/8-GPU benchmark report, and copy-pasteable deployment environment setup.

## 0. Dynamic Capability Handshake (Run First)

Never assume hardcoded target architectures, operator families, or schedule IDs. Always query the live codebase registry first:

```bash
humming-tune capabilities --json
humming-tune list
```

## 1. Intent Router

| User Goal | Primary Command Flow | Reference Manual |
| --- | --- | --- |
| Onboard a new model from `config.json` + P/D parallelism & judge which GEMMs/MoEs to integrate | `plan` -> `report` | [`references/model-onboarding.md`](references/model-onboarding.md) |
| Full end-to-end onboarding + HCU auto-tuning + 1-GPU / 8-GPU benchmark + integration report | `plan` -> `run` -> `bench` -> `report` | [`references/model-onboarding.md`](references/model-onboarding.md), [`references/tuning-and-config.md`](references/tuning-and-config.md) |
| Tune or hotfix-patch from recorded runtime traces (`HUMMING_RECORD_SHAPES`) | `run --trace` -> `bench --trace` | [`references/tuning-and-config.md`](references/tuning-and-config.md) |
| Audit or optimize intermediate activations (`SwiGLU`, clamp, MoE activation + quant fusion) | `plan` + `bench` -> escalate with user approval | [`references/activation-optimization.md`](references/activation-optimization.md) |
| Inspect, validate, diff, check impact, audit health, or migrate official/custom configs | `info`, `explain`, `validate`, `diff`, `doctor`, `migrate` | [`references/tuning-and-config.md`](references/tuning-and-config.md) |

## 2. Standard End-to-End Workflow (`plan -> run -> bench -> report`)

### Step 1: Infer Full-Network Workloads & Audit Activations (`plan`)

```bash
humming-tune plan \
  --hf-config ./config.json \
  --model step5 \
  --p "dp8 ep8 chunk=16384 scope=per-dp" \
  --d "dp4 tp4 ep16 bs=1..128 scope=global; dp8 tp4 ep32 bs=1..128 scope=per-dp" \
  -o ./tune_runs/step5
```

- **Single-Batch Ambiguity Resolution**: Inspect `ambiguities` in `model_plan.json`. If high-share (`P0`/`P1`) ambiguities exist (e.g., `qkv_fusion` or implicit `bs` scope when `dp > 1`), ask the user **at most once** in a single batched question, then re-run `plan` with `--override key=value` (e.g. `--override qkv_fusion=fused`). If the user says "use defaults", proceed immediately with provisional defaults recorded in the report.
- **Hybrid Trace Reconciliation**: When a 20-step canary trace is available (`HUMMING_RECORD_SHAPES=./trace_dir`), pass `--trace ./trace_dir` to `humming-tune plan` to promote shapes from `DERIVED` to `TRACE_VERIFIED`.

### Step 2: Anytime Multi-GPU Safety-Gated Auto-Tuning (`run`)

```bash
humming-tune run \
  --plan ./tune_runs/step5 \
  --preset balanced \
  --tune-skew \
  --devices 0,1,2,3
```

- Auto-resumes from existing verified checkpoints by default (validating model/kind/variant/baseline job identity; pass `--force` to start a clean run).
- Every candidate must pass `validate_schedule_entry`, `HCU Correctness Suite v1` (Canary OOB, determinism, Split-K workspace reuse, MoE routing extremes, HIP Graph replay), and same-GPU paired `ABBA` regression gates before atomic commit, followed by strict regime-safe adjacent-only consolidation (never crossing `M=48`/`64` or bridging rejected/unverified M holes).
- For sparse hotfixes on top of an official model without touching untouched layers, pass `--kind patch --model step5` (locks ABBA baseline explicitly to the official `step5` policy).

### Step 3: 1-GPU & 8-GPU Performance + Activation Chain Benchmark (`bench`)

Always check idle GPUs first (`rocm-smi`), then run 1-GPU isolated kernel verification and, on multi-GPU nodes, 8-GPU full-load benchmarking:

```bash
# Single-GPU isolated latency & Roofline verification
humming-tune bench --plan ./tune_runs/step5 --gpus 1 --iters 10

# 8-GPU barrier-synchronized full-load contention & slowest_rank_us tail-latency check
humming-tune bench --plan ./tune_runs/step5 --gpus 8 --mode concurrent --iters 10

# 8-GPU sharded sweep for rapid full-matrix coverage (~8x faster)
humming-tune bench --plan ./tune_runs/step5 --gpus 8 --mode sharded --max-workloads 64
```

### Step 4: Integration Report & Mandatory Deployment Guide (`report`)

```bash
humming-tune report --plan ./tune_runs/step5
```

- Produces `integration_report.md` with the 8-section **Dual-Column Onboarding × Policy Matrix**, simultaneous 1-GPU (`bench_1gpu.json`) and 8-GPU (`bench_8gpu_concurrent.json` / `bench_8gpu_sharded.json`) summaries indexed via `run_manifest.json`, real chained MoE `gate_up -> activation(+quant) -> down` timings (`N/A` if no matching `down` workload), and uncovered gap guidance.
- **Mandatory Rule**: At the end of every tuning or onboarding session, you MUST present the **Deployment Guide Card** (`export HUMMING_TUNE_MODEL=...` / `export HUMMING_TUNE_CONFIG=...`, `humming-tune explain --env --check`, and 1-line `unset` rollback) to the user.

## 3. Intermediate Activation Escalation Protocol

1. Check `activation_audit` in `model_plan.json` and `activation_chain` in `bench_1gpu.json` / `bench_8gpu_concurrent.json`.
2. If all stages are `FAST_PATH_HIT` and MoE activation takes `< 12%` of chain time (or `>= 75%` sustained HBM Roofline), stop — do NOT over-optimize (`优化算子先算账`).
3. If `FALLBACK_RISK` / `FUSION_OPPORTUNITY` / `ACTIVATION_GAP` appears with `act_share_pct >= 12%` and `act_roofline_pct < 55%`, explain the Roofline headroom and **ask for user authorization** before writing any `.cu` / Python changes (`humming-tune` never auto-mutates C++/HIP source). Follow [`references/activation-optimization.md`](references/activation-optimization.md) to deliver a standalone reviewable patch + 1-page PR Review Card.

## 4. Safety Redlines

- **4 Environment Variables Only**: `HUMMING_TUNE_MODEL`, `HUMMING_TUNE_CONFIG`, `HUMMING_RECORD_SHAPES`, `HUMMING_TUNE_STRICT`. Never invent extra runtime env vars.
- **No Checked-In Derived Artifacts**: `manifest.json` and `defaults/*.json` are compiled lazily in memory in editable checkouts and materialized only into wheel builds (`setup.py`). Never commit them to Git.
- **Strict Version Wildcards**: Only `<prefix>.*` matching decimal suffixes (`^\d+$`, e.g., `glm-5.12` -> `glm-5.*`) is valid; arbitrary globs like `glm*` are forbidden.
- **Zero-Conflict Official Promotion**: Before promoting any new official model into `humming/tune/configs/models/<model>/`, run `humming-tune build-defaults --check` (optionally with `--prev-defaults <dir>` for historical diff gating) and `humming-tune doctor` to guarantee zero Default Pool conflicts and zero regressions.
