# Model Onboarding, Workload Inference & Integration Reporting

Reference manual for `humming-tune plan` and `humming-tune report` (see [`../SKILL.md`](../SKILL.md)).

## 1. Parallelism & Token-Grid Grammar (`--p` and `--d`)

`humming-tune plan` infers full-network Dense, MLA/GQA Attention, Shared-Expert, Routed-MoE, Vision-Tower, and MTP (`NextN`) shapes directly from HuggingFace `config.json` plus semicolon-separated Prefill (`--p`) and Decode (`--d`) deployment topologies.

### Grammar

Each semicolon-separated topology clause accepts:
- `dp<N>` / `dp=<N>` (default `1`): Data-parallel rank count.
- `tp<N>` / `tp=<N>` (default `1`): Tensor-parallel degree for Attention/Dense projections (with automatic GQA KV-head replication clamping when `tp > num_key_value_heads`).
- `ep<N>` / `ep=<N>` (default `1`): Expert-parallel degree for routed MoE (`E_local = num_experts // ep`).
- `moe_tp<N>` / `moe_tp=<N>` (default `1`): Optional intra-expert TP degree when experts are sharded across both EP and TP.
- `chunk=<tokens>` (Prefill) or `bs=<min..max>` / `bs=<b1,b2,...>` (Decode).
- `scope=per-dp` or `scope=global`:
  - `per-dp`: `chunk` / `bs` is already the token count entering a single DP rank (`M_dense = tokens`).
  - `global`: `chunk` / `bs` is cluster-wide across all `dp` ranks (`M_dense = ceil(tokens / dp)` for Dense, while EP all-to-all routes `tokens * dp_per_ep_group * top_k` across `num_experts`).
  - **Explicit Scope Rule**: Whenever `dp > 1` and `scope=` is omitted, `plan` records an ambiguity in `model_plan.json` so the agent confirms `per-dp` vs `global` before tuning.

### Real Multi-Topology Example

```bash
humming-tune plan \
  --hf-config ./config.json \
  --model step5 \
  --arch gfx938 \
  --p "dp8 ep8 chunk=16384 scope=per-dp" \
  --d "dp4 tp4 ep16 bs=1..128 scope=global; dp8 tp4 ep32 bs=1..128 scope=per-dp" \
  --grid-tier standard \
  --override qkv_fusion=both \
  -o ./tune_runs/step5
```

## 2. Adaptive M-Grid Expansion (`--grid-tier`)

Instead of tuning only the single customer `chunk` or `bs` endpoints, `plan` expands a hardware-aligned M-grid covering warmup, dynamic batching, tail chunks, and MoE load imbalance:

| Tier | Dense Decode Grid | Dense Prefill Grid | MoE Routed Distribution (`workloads*.jsonl`) |
| --- | --- | --- | --- |
| `compact` | Powers of 2 up to `max_bs` | `{128,256,512,1024,2048,4096,8192,16384,...}` up to `chunk` | Balanced `workloads.jsonl` + capacity-safe Zipf+hotspot `workloads_skew.jsonl` |
| `standard` (default) | `{1,2,4,8,12,16,24,32,48,64,96,128,...}` up to `max(max_bs, 128)` | `{128,256,512,1024,2048,4096,8192,16384,...}` up to `max(chunk, min(2*chunk, 16384))` | Balanced `workloads.jsonl` + capacity-safe Zipf+hotspot `workloads_skew.jsonl` |
| `exhaustive` | Adds regime boundary probes `{3,6,17,33,49,65,129}` up to `max(2*max_bs, 256)` | Adds `{64,96,384,768,1536,3072,6144,12288,24576}` up to `max(2*chunk, 32768)` | Balanced `workloads.jsonl` + capacity-safe Zipf+hotspot `workloads_skew.jsonl` |

## 3. Two-Gate Operator Integration Judgement

Every inferred operator is evaluated through two objective gates in `model_plan.json` and `static_report.md`:

1. **Gate 1 — Exact Kernel Capability (`assess_operator_capability`)**:
   - Checks `(family, arch, mode, experts, N, K, group_size, block_size, out_dtype, has_bias, has_zero_point, requires_fp32_out)` against live HCU kernel constraints (`N32` packing, `K` divisibility, hardware feature flags such as `fp8_mmac` on `gfx938`, bias/zero-point support, and FP32 output requirements such as router gates).
   - Emits `capability.status` as `TUNABLE_FAST`, `AUTO_ONLY` (native kernel supported via `schedule_id=0`, e.g. compact FP8), or `UNSUPPORTED` (with exact `reason_codes`, e.g. `FP32_OUTPUT_UNSUPPORTED_NATIVE`).
2. **Gate 2 — Roofline Latency Share (`P0` / `P1` / `P2` / `P3`) & `integration_action`**:
   - Computes analytical Decode HBM-bandwidth share and Prefill MMAC-compute share using `TARGET_REGISTRY` specs (`hbm_bandwidth_gbps` and `mmac_tops`).
   - `P0` (`>= 10%` phase share), `P1` (`2%..10%`), `P2` (`< 2%`, `TUNABLE_FAST`): **`ADOPT`** (included in `workloads.jsonl` and prioritized by Roofline share).
   - `AUTO_ONLY` or conditional kernel constraints: **`CONDITIONAL`**.
   - `< 0.5%` utility layers (`moe.router_gate`, vision projections when negligible): **`SKIP`**.
   - Unsupported kernel contract (e.g. quantized FP32-output router gate or unaligned vocab): **`UNSUPPORTED`** (keep on framework path).

## 4. Hybrid Canary Trace Reconciliation (`--trace`)

Static `config.json` analysis marks fused projections or framework routing choices as `DERIVED` or `PROVISIONAL`. When a short 20-step runtime trace is recorded:

```bash
HUMMING_RECORD_SHAPES=./canary_trace python3 -m pytest -q tests/test_hcu_heuristics.py
humming-tune plan \
  --hf-config ./config.json \
  --model step5 \
  --trace ./canary_trace \
  -o ./tune_runs/step5
```

`plan` reconciles static predictions against observed kernels on full workload identity `(arch, num_cu, family, mode, experts, N, K, group_size, block_size, out_dtype)`:
- Full matches promote to **`TRACE_VERIFIED`** and merge real observed M histograms & per-rank expert count samples into `workloads.jsonl` (shape-only matches without matching dtype/group_size/block_size are marked `SHAPE_ONLY_MATCH`).
- Supported trace-only workloads for the active target (e.g., custom vision projector or framework-specific split projection) are automatically appended into `workloads.jsonl`.

## 5. Eight-Section Integration Report (`humming-tune report`)

```bash
humming-tune report \
  --plan ./tune_runs/step5 \
  --config ./tune_runs/step5/gfx938_64cu.json \
  -o ./tune_runs/step5/integration_report.md
```

The generated `integration_report.md` indexes `run_manifest.json` + all mode-specific benchmark files (`bench_1gpu.json`, `bench_8gpu_concurrent.json`, `bench_8gpu_sharded.json`) simultaneously and contains:
1. **Model & Parallelism Overview** (backbone dimensions, P/D topologies, target HCU specs, cross-artifact consistency check).
2. **Dual-Column Onboarding × Policy Matrix** (separating **Integration Action**: `ADOPT` / `CONDITIONAL` / `SKIP` / `UNSUPPORTED` from **Policy Action**: `PUBLISH` / `PUBLISH_VARIANT` / `USE_DEFAULT` / `HOLD` / `NO_POLICY`).
3. **Intermediate Activation Audit & Roofline Ledger** (`gate_up -> activation(+quant) -> down` share & useful HBM bandwidth, `N/A` if no matching `down`).
4. **Auto-Tune Policy Gain Summary** (verified shape/interval counts & run status).
5. **1-GPU & 8-GPU Benchmark Summary** (separate tables for each benchmark mode: geomean speedup vs Default Pool & valid reference coverage, 8-GPU `slowest_rank_us` tail latency for concurrent runs, `N/A` for sharded tail / OOM reference, cross-rank schedule/CTA consistency).
6. **Copy-Paste Deployment Guide Card** (exact `export` commands, `explain --env --check`, and 1-line `unset` rollback).
7. **Trace Reconciliation & Evidence Ledger** (`TRACE_VERIFIED` vs `SHAPE_ONLY_MATCH` vs `STATIC_ONLY`).
8. **Uncovered Operators & Kernel-Gap Follow-Ups**.
