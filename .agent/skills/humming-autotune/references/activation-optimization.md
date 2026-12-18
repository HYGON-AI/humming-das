# Intermediate Activation Audit & User-Authorized Optimization Loop

Reference manual for diagnosing and optimizing intermediate activations between `gate_up_proj` and `down_proj` across Dense MLP, Shared-Expert MLP, and Routed-MoE chains (see [`../SKILL.md`](../SKILL.md)).

## 1. Why Intermediate Activations Matter

Auto-tuning `config.json` optimizes GEMM and Grouped-GEMM kernel schedules, but end-to-end MLP/MoE latency follows the full chain:

```text
gate_up_proj (GEMM) -> [Activation + Optional Clamp + Dynamic Quantization] -> down_proj (GEMM)
```

An unfused PyTorch fallback (for example, materializing `[E * M_pad, 2 * I]` BF16 tensors, applying `SwiGLU` + `clamp(limit)` in separate elementwise kernels, and running a separate dynamic per-token INT8/FP8 quantization pass — or worse, computing across zero-padded masked MoE slots instead of `valid_rows`) can consume **20%–45%** of total MoE block time during Decode and chunked Prefill.

## 2. Six-Dimensional Audit in `humming-tune plan`

`humming-tune plan` automatically audits all 6 dimensions of every MLP / MoE intermediate stage:

1. **Activation Function**: `silu` (`SwiGLU`), `gelu` (`GeGLU`), `relu2`, or custom non-gated activation.
2. **Clamping / Clipping Semantics**: Presence of `swiglu_limits` / `swiglu_limits_shared` (e.g., Step5 `limit = 7.0`, where `gate` clamps to `(-inf, +limit]` and `up` clamps to `[-limit, +limit]`).
3. **Downstream Precision Contract**:
   - `w4a8_int8` / `w8a8_int8` -> requires fused activation + per-token dynamic INT8 quantization (`csrc/hip/silu_quant.cu::humming_silu_mul_token_i8`, which natively supports symmetric `limit > 0` clamping!).
   - `w8a8_fp8` (`gfx938`) -> `HummingLayer.process_input` uses `ProcessInputKernel(float8e4m3, dynamic_token)` without fused SwiGLU, while `humming-tune bench` measures the unfused PyTorch SwiGLU + FP8 dynamic-token quantization sequence (`torch::swiglu_fp8_quant` / `torch::clamped_swiglu_fp8_quant`, matching `silu_quant.cu`'s `gate=min(gate, L), up=clamp(up, -L, L)` clamp semantics) as `FALLBACK_RISK`.
   - `w4a16_bf16` / `w16a16` -> requires fused BF16/FP16 `SwiGLU` (+ optional clamp) without quantization.
4. **Vector Alignment & Tile Granularity**: `intermediate_size_local % 8 == 0` / `% 16 == 0` vectorized load/store legality under TP/EP sharding.
5. **MoE Padding Waste Ratio**: For `grouped_masked`, whether the activation kernel skips padded slots via `counts` / `valid_rows` or wastes HBM traffic across `E_local * max_m`.
6. **Workspace / Allocation Overhead**: Extra intermediate buffer allocations or graph-incompatible dynamic shapes.

### Classifications Emitted in `model_plan.json`

- **`FAST_PATH_HIT`**: Native Humming fused kernel (`silu_quant.cu::humming_silu_mul_token_i8`) covers the `(act_fn, clamp_limit, downstream_family, out_dtype)` tuple (assuming dynamic per-token quant without Hadamard/scatter fusion).
- **`FUSION_OPPORTUNITY`**: Clamped BF16/FP16 SwiGLU (`w16a16` / `w4a16_bf16`) where verifying or adding single-kernel clamp+silu+mul fusion avoids extra HBM passes.
- **`FALLBACK_RISK`**: `w8a8_fp8` dynamic-token SwiGLU routed through JIT `ProcessInputKernel`, where useful HBM bandwidth should be verified on target shapes.
- **`ACTIVATION_GAP`**: Non-SiLU gated activation (e.g., `gelu`, `relu2`) targeting quantized downstream weights without a dedicated fused kernel.
- **`FUSED_ELSEWHERE`**: Standard unclamped BF16/FP16 activation handled natively by the serving framework without quantization.

## 3. Roofline Accounting in `humming-tune bench` (`优化算子先算账`)

Before proposing any code change, run `humming-tune bench` to measure actual `activation_chain` numbers:

```bash
humming-tune bench --plan ./tune_runs/step5 --gpus 1 --iters 10
humming-tune bench --plan ./tune_runs/step5 --gpus 8 --mode concurrent --iters 10
```

`bench` strictly matches `(gate_up, down)` pairs on `(family, mode, experts, N_gu == 2 * K_dn, K_gu == N_dn, target_m, valid_shape_m)`, feeds the actual quantized/activated output tensor directly into `down`, and passes the model's `swiglu_clamp_limit` into `humming_silu_mul_token_i8`. When no matching `down` workload exists, `down_us` and `act_share_pct` are reported honestly as `N/A` (`status = "INCOMPLETE_NO_MATCHING_DOWN"` — never estimated):
- `gate_up_us`, `act_quant_us`, `down_us`, and `act_share_pct = act_quant_us / (gate_up_us + act_quant_us + down_us)`.
- **Useful Bandwidth (`act_useful_gbps`)**: Counted strictly over **valid routed tokens** (`valid_rows * (2 * I * in_bytes + I * out_bytes + scale_bytes)`), never inflated by padded masked slots!
- **Sustained HBM Roofline Utilization (`act_roofline_pct`)**: Raw unclamped ratio vs `TARGET_REGISTRY[arch].sustained_hbm_gbps`.

### Stop / Escalate Decision Gate

- **STOP (Do Not Modify Code)** when:
  - `act_roofline_pct >= 75%` of sustained HBM bandwidth on valid bytes, OR
  - `act_share_pct < 12%` of the `gate_up -> act -> down` chain across target P/D shapes.
- **ESCALATE (Propose User-Authorized Optimization)** when:
  - `act_share_pct >= 12%` AND `act_roofline_pct < 55%` (e.g., unfused multi-pass fallback or masked padding waste).

## 4. User-Authorized Optimization & 5-Minute PR Review Card

**Strict Redline**: `humming-tune` never modifies `.cu` or Python operator files automatically. When the Escalation Gate triggers:

1. Present the measured Roofline gap (`act_quant_us`, `act_share_pct`, `act_useful_gbps` vs peak GB/s, and estimated end-to-end microsecond savings) and **ask the user for explicit approval** to implement a standalone fused activation fast path.
2. Once authorized:
   - Keep the change **minimal and isolated** inside `csrc/hip/silu_quant.cu` (and thin launcher binding in `humming/ops/`), guarded by exact alignment/dtype predicates with clean fallback.
   - Verify on real HCU hardware across:
     - FP32 reference accuracy (`max_abs_err`, `cos_sim`, scale finite check, NaN/Inf/clamp boundary values `±limit`, `0`, `±1e4`),
     - Leading/trailing Canary OOB guards and zeroed/uninitialized masked padding slots,
     - Bitwise determinism and HIP Graph multi-replay capture (`torch.cuda.CUDAGraph`),
     - Before/after 1-GPU and 8-GPU `humming-tune bench` speedup.
3. Deliver a **1-Page PR Review Card** alongside the uncommitted diff so the user can review and submit the PR in under 5 minutes:
   - **Touched Files & Entry Symbol** (`<file>:<symbol>`)
   - **Trigger Predicate & Fallback Condition**
   - **Correctness Matrix** (Clamp boundaries, Canary OOB, Masked padding, HIP Graph replay)
   - **Before -> After Latency & Useful HBM Bandwidth Table** (`gfx938` / `gfx936`)
   - **Suggested Conventional Commit Title** (`perf(hip): ...`, strictly without any AI co-author trailer).
