# HCU Auto-Tuning, 1-GPU / 8-GPU Benchmarking & Config Governance

Reference manual for `run`, `bench`, `consolidate`, `list`, `info`, `explain`, `validate`, `diff`, `build-defaults`, `impact`, `doctor`, and `migrate` (see [`../SKILL.md`](../SKILL.md)).

## 1. Config Directory Layout & 5-Layer Runtime Precedence

Official configs live under `humming/tune/configs/` using **single-file-per-model-per-target** layout:

- `humming/tune/configs/base/<arch>_<cu>cu.json`: Architecture-wide calibrated foundation policies.
- `humming/tune/configs/models/<model>/<arch>_<cu>cu.json`: Official calibrated model policies (`x3`, `deepseek-v4.1-flash`, `glm-5`, `step5`) with optional inline `variants` (e.g., `step5@skew`).
- Derived `manifest.json` and `defaults/<arch>_<cu>cu.json` (the zero-config **Default Pool**) are compiled lazily once in memory in source/editable checkouts and materialized into wheel packages during `setup.py` `build_py` — never committed to Git.

### Runtime Lookup Precedence (`O(1)` Cached After First Hit)

1. **Layer 1 (`HUMMING_TUNE_CONFIG`)**: External JSON file or per-target directory.
   - `meta.kind = "model"`: Full standalone model policy (falls back to Default Pool -> Analytical on unmatched shapes). If `HUMMING_TUNE_MODEL=<model>@<variant>` is also set, verifies model identity and activates inline `variants.<variant>`.
   - `meta.kind = "patch"`: Sparse hotfix overlay (requires `HUMMING_TUNE_MODEL`; overlays only patched `(shape, M)` buckets on top of the official model; `unset HUMMING_TUNE_CONFIG` rolls back cleanly to the official model).
2. **Layer 2 (`HUMMING_TUNE_MODEL=<selector>@<variant>`)**: Sparse inline `variants.<variant>` `(shape, M-interval)` overrides inside the resolved official model file.
3. **Layer 3 (`HUMMING_TUNE_MODEL=<selector>`)**: Official model top-level `policies` -> optional single-level `extends` parent top-level `policies` (parent `variants` are never inherited) -> `base/<arch>_<cu>cu.json`.
4. **Layer 4 (Zero-Config Default Pool)**: Conflict-free union of `base/` + all official `models/*` top-level `policies` (`default_pool: false` shapes excluded).
5. **Layer 5 (Analytical Fallback)**: Built-in hardware Roofline heuristics (`Gfx936Heuristics` / `Gfx938Heuristics`).

> **Note on `grouped_masked` with `valid_shape_m == 0`**: When a masked MoE launch does not pass host `valid_shape_m`, built-in `valid_shape_m`-indexed layers (`model` / `default_pool`) yield to dynamic `SLIDER_ADAPT`, whereas an explicit external `HUMMING_TUNE_CONFIG` tuned on `valid_shape_m=0` traces still applies.

## 2. Environment Variables (Complete Surface: 4 Variables)

| Variable | Default | Purpose |
| --- | --- | --- |
| `HUMMING_TUNE_MODEL` | unset | Official model ID, alias, `<prefix>.*` decimal version wildcard (e.g. `glm-5.12` -> `glm-5`), or `<model>@<variant>` (e.g. `step5@skew`). Resolves globally before target-file lookup (`EXACT > ALIAS > VERSION_WILDCARD`). |
| `HUMMING_TUNE_CONFIG` | unset | Path to an external `meta.kind="model"` or `meta.kind="patch"` JSON file (or directory of `<arch>_<cu>cu.json` files). |
| `HUMMING_RECORD_SHAPES` | unset | Directory for zero-intrusion, lock-free rank-sharded JSONL workload recording (HIP Graph safe: zero device-to-host sync during capture). |
| `HUMMING_TUNE_STRICT` | `0` | `1`: Fail fast at runtime on unknown `HUMMING_TUNE_MODEL`, missing target coverage, or `patch` `base_policy_digest` drift. `0`: Log clear warning and fall back safely (structural/legality errors always fail fast; kernel `source_sha` drift is explicitly gated via `humming-tune validate --check-source-drift`). |

## 3. Canonical JSON Schema (`schema_version = 1`)

```json
{
  "schema_version": 1,
  "schedule_version": 1,
  "name": "step5_gfx938_64cu",
  "target": {
    "arch": "gfx938",
    "num_cu": 64
  },
  "meta": {
    "kind": "model",
    "model": "step5",
    "aliases": [
      "step-5",
      "step5-vl",
      "step3.5",
      "step-3.5",
      "step5.*"
    ],
    "precisions": [
      "w16a16",
      "w4a8_int8",
      "w8a8_int8"
    ],
    "family_abi": {
      "w16a16": 1,
      "w4a8_int8": 1,
      "w8a8_int8": 1
    }
  },
  "policies": {
    "w4a8_int8": {
      "grouped_masked": {
        "11:3072:4096": {
          "m_min": 1,
          "ctas_mode": "per_cu",
          "buckets": [
            [1, "masked_splitk4_n32", 4],
            [32, "static_bm128_nw4_gn0", 0],
            [null, "slider_bm32_bk128", 4]
          ]
        }
      }
    }
  },
  "variants": {
    "skew": {
      "description": "Hot-expert skewed MoE routing override",
      "policies": {
        "w4a8_int8": {
          "grouped_masked": {
            "11:3072:4096": {
              "ranges": [
                {
                  "m_min": 2,
                  "m_max": 32,
                  "schedule": "slider_bm32_bk128",
                  "ctas": 3,
                  "ctas_mode": "per_cu"
                }
              ]
            }
          }
        }
      }
    }
  }
}
```

## 4. 1-GPU & 8-GPU Benchmark Engine (`humming-tune bench`)

`bench` validates real end-to-end kernel speedups against both the built-in Default Pool / Analytical baseline and independent reference timing, and automatically benchmarks MoE `gate_up -> silu_quant -> down` chains when paired `gate_up` (`2I, H`) and `down` (`H, I`) workloads exist in the plan/trace:

| Mode | Command Flag | Purpose & Metrics |
| --- | --- | --- |
| **1-GPU Isolated** | `--gpus 1` | Pure single-card kernel latency (`default_us`, `tuned_median_us`, `tuned_p95_us`, `speedup_vs_default`, MoE activation useful GB/s & Roofline %). |
| **8-GPU Full-Load Concurrent** | `--gpus 8 --mode concurrent` (default when `--gpus > 1`) | Spawns 8 pinned rank workers synchronized via `multiprocessing.Barrier` before every paired `ABBA` timing window to measure real 8-card power/thermal/HBM full-load behavior, `slowest_rank_us` EP/TP straggler tail latency, `rank_spread_pct`, and `cross_rank_consistent` schedule verification. |
| **8-GPU Sharded Sweep** | `--gpus 8 --mode sharded` | Shards the workload matrix across 8 GPUs in parallel for ~8x faster full-model regression sweeps. |

```bash
# Benchmark an official model selector on 1 GPU
humming-tune bench --plan ./tune_runs/step5 --model step5 --gpus 1

# Benchmark 8-GPU concurrent full-load with @skew variant active
humming-tune bench --plan ./tune_runs/step5 --model step5@skew --gpus 8 --mode concurrent

# Benchmark from a recorded trace with an external tuned config
humming-tune bench --trace ./humming_trace --config ./tuned_gfx938.json --gpus 1 -o ./bench_1gpu.json
```

## 5. Operations, Inspection & Long-Term Maintenance Commands

```bash
# List official models and inspect selector / wildcard / variant resolution
humming-tune list --arch gfx938
humming-tune info glm-5.12
humming-tune info step5@skew

# Verify current environment variable resolution stack (deployment pre-flight check)
humming-tune explain --env --check --arch gfx938

# Explain exact layer, schedule ID/name, persistent CTAs, and M-bucket for a single workload
humming-tune explain \
  --family w4a8_int8 --arch gfx938 --mode grouped_masked \
  --experts 11 --n 3072 --k 4096 --m 16 --valid-m 176 \
  --model step5@skew

# Consolidate raw exact-point tuned output (+ optional skew pass) into a clean model or patch JSON
humming-tune consolidate ./raw_tuned.json \
  -o ./gfx938_64cu.json \
  --model step5 \
  --aliases "step-5,step5-vl,step5.*" \
  --skew-config ./raw_skew.json

# Create a sparse hotfix patch on top of an official model
humming-tune consolidate ./hotfix_raw.json \
  -o ./step5_hotfix_patch.json \
  --model step5 \
  --kind patch

# Validate config integrity, deprecated-schedule policy, and Default Pool conflict/regression gates
humming-tune validate ./gfx938_64cu.json --strict --forbid-deprecated
humming-tune diff ./old_gfx938_64cu.json ./gfx938_64cu.json
humming-tune build-defaults --check
humming-tune impact --family w4a8_int8 --schedule slider_adapt

# Repository-wide health audit & non-destructive schema/ABI migration preview
humming-tune doctor
humming-tune migrate humming/tune/configs/models --dry-run
```
