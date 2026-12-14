# Humming on HCU gfx936 and gfx938

Use HIP PyTorch with DTK hipcc and the matching HCU Triton package. On node 10 the tested environment is PyTorch 2.11, Triton 3.6 and DTK 26.04. The checkout works directly with `PYTHONPATH`.

## Build

```shell
python tools/build_native.py --hip-target gfx936 --hip-target gfx938
```

Compilation requires the DTK toolchain and HIP PyTorch. Both targets can be built on a host without visible GPUs. The command places the native W4A8 and MMAC throughput libraries plus representative mixed-GEMM, weight and input specializations in `humming/_native/<arch>/`. The dispatcher looks up the source fingerprint there and JIT compiles additional specializations on demand. With a custom `--output-dir`, point `HUMMING_HIP_KERNEL_DIR` at the same directory.

The PPU and HCU device policies both implement `DeviceHeuristics`. HCU selects its
policy by the HIP architecture name in `humming/tune/hcu.py`. Mixed-precision
layers use the shared `HummingKernel.prepare_kernels` and `ops.launch_kernel`
entry points, including under `torch.compile`. The HCU launcher invokes a HIP
specialization on the current PyTorch stream. The packed per-channel W4A8 layer keeps
its specialized wave64 entry point (`w4a8_n32` / `w4a8`).

## Kernel implementation

| Operation | HCU implementation |
| --- | --- |
| Symmetric per-channel W4A8 | Native INT8 MMAC, signed INT32 accumulator, FP32 scales. The checkpoint is packed once for wave64. Native packing requires N divisible by 64 and K divisible by 32, with K below 131072. |
| Mixed GEMM | HIP templates read canonical low-bit weight words, including codes spanning two words. The kernel decodes operands in registers, applies group or block scales in FP32, then applies secondary scales and bias. The integer group-scale path uses INT16 scales with a secondary factor. Fused MXFP4 scaling uses relative E8M0 exponents. Explicit FP16 accumulation rounds each MMAC partial to FP16. The HIP kernel accepts non-power-of-two group sizes directly and preserves their scale storage. |
| Matrix instructions | gfx936 uses INT8, FP16 and BF16 MMAC. gfx938 additionally uses K32 FP8 MMAC for the four E4M3/E5M2 activation and weight combinations with FP32 accumulation and no zero point. DTK names E5M2 `bf8`. |
| Routing | Dense, indexed, grouped-contiguous and grouped-masked. Indexed routing takes device-resident sorted token IDs, per-block expert IDs and the padded count. For overallocated metadata, pass the same block height used by the router. |
| Input and weight processing | Shared Humming templates compiled by hipcc. These cover packing, unpacking, conversion, quantization, dequantization, MXFP4 weight processing, activation, Hadamard transforms, grouped masking and scattering. |
| Peak instruction throughput | `humming.ops.tops_bench` times the native instruction for INT8, FP16 and BF16 on both targets and E4M3 or E5M2 on gfx938. |

FP4 stays packed in the checkpoint. With INT8 activations and symmetric FP4 weights,
both targets expand the weights to signed bytes in registers. Every E2M1 value
is an integer multiple of 0.5, so the kernel doubles each weight before INT8 MMAC
and halves the dot product before applying scales. E0M3 values already have integer
magnitudes. With FP8 activations, gfx938 expands FP4 weights to exact E4M3 codes
and uses native FP8 MMAC. gfx936 converts FP8 or FP4 operands to half precision
for floating-point MMAC. Packed FP4 activations use this software path on both targets.

The native implementations live in `humming/csrc/hip/` and `humming/include/humming/mma/hip/`. Mixed GEMM is a port with its own wave64 schedule. CUDA-specific WGMMA, UMMA, TMA, PDL, cubin patching and NVIDIA tuning parameters describe different hardware. FP8/FP4 numerical acceptance on gfx936 uses the upstream GEMM tolerances.

## gfx938 FP8 GEMM

Dense, indexed, grouped-contiguous and grouped-masked GEMM accept E4M3 or E5M2
activations with FP8, symmetric INT4, E2M1 or E0M3 weights. With FP32 accumulation,
the kernel reads each low-bit weight once per fragment and decodes its eight packed
nibbles to E4M3 in registers. The INT4 conversion covers all values from -8 to 7.
For an aligned layer, `transform()` arranges each 16-column by 32-K tile as 64
consecutive lane fragments. Unaligned N, K or K-scale groups use checkpoint row order.
The small-M policy can select a 16-column output tile when a single expert's
64-column grid would underfill the device. Both tile widths use the same weight layout.

For MXFP4 with one E8M0 scale per 32 weights, gfx938 keeps the original scale byte
and applies it to the group's FP32 partial sum. Explicit fused-scale configurations
retain their relative exponent encoding. For a fused MoE SwiGLU and FP8 quantization,
the public `process_input` API accepts `activation_type="binary_split"`,
`activation_impl="(a / (1.0f + expf(-a))) * b"` and `quant_dtype="float8e4m3"`.
Pass `layout="grouped_mask"` and the per-expert live row counts for masked output.

## Dense inference from a checkpoint

```python
from humming.layer import HummingLayer

layer = HummingLayer.from_safetensors(model_dir, "layers.1.ffn.experts.0.w2").cuda()
layer.transform()
output = layer(x_int8, input_scale=token_scales_fp32)
```

The native W4A8 path supports symmetric, per-output-channel INT4 weights, prequantized
signed INT8 activations with per-token FP32 scales, and BF16 or FP16 outputs.
It supports Humming and channel-wise INT4 pack-quantized compressed-tensors
checkpoints. The original FP32 channel scales from checkpoints are preserved on load.

## Masked expert inference

```python
from humming.ops import hip_w4a8_gemm
from humming.ops.hip_w4a8 import pack_mmac_w4a8

native_weight = pack_mmac_w4a8(checkpoint_words)

output = hip_w4a8_gemm(
    x_int8, native_weight, token_scales_fp32, channel_scales.float(),
    expert_layout=live_rows, outputs=output_buffer, weight_format="mmac",
)
```

Pass contiguous tensors on one device. The activations and outputs have shapes
`[E, capacity, K]` and `[E, capacity, N]`, or use flattened leading dimensions
for both. Scales have one entry per physical input row and per expert output
channel. `live_rows` is an INT32 or INT64 device tensor of length E, with each
entry in `[0, capacity]`. The native split-K and LDS schedules skip empty experts.
For a partial row tile, the MMAC instruction still executes a full fragment.
Unused lanes reuse the first live input row, and only valid output rows are stored.
When reusing an output buffer, padding retains its previous contents. When allocating an
output, padding is unspecified. Warm the kernel before graph capture.

For gfx936 masked Gate + Up with N=4096 and K=4096, pass `use_gate_lds=True`
to `hip_w4a8_gemm` or `tuning_config={"use_gate_lds": True}` to the layer.
This schedule copies up to eight live activation rows per workgroup into LDS.
It targets decode batches with many active experts and few rows per expert.
The default split-K schedule performs better on small active sets. Both schedules
read the device counts on every graph replay and accept arbitrary valid counts.

| Weight format | Packing along K | Scale |
| --- | --- | --- |
| `mmac` | Native wave64 weight layout returned by `pack_mmac_w4a8` | FP32 original scale |
| `humming` | `int32[E,N,K/8]`, 8 offset-binary nibbles per word, even K in the low nibble | Original scale |
| `spark` | `int8/uint8[E,N,K/2]`, two signed two's-complement nibbles per byte, even K in the high nibble | Original scale before HIPC divides by 16 |

For dense weights, omit E and the expert counts. Standard compressed-tensors
checkpoints use the `humming` layout. The `spark` layout is the framework input
to the HIPC repacker. An already-tiled HIPC weight buffer has a different
physical layout. FP16 output requires `output_dtype=torch.float16`.

Run the correctness tests from the checkout:

```shell
HIP_VISIBLE_DEVICES=0 python -m pytest -q tests/kernels/humming/test_hip_w4a8.py tests/kernels/humming/test_hip_mixed.py
HIP_VISIBLE_DEVICES=0 python -m pytest -q tests/kernels/test_weight.py tests/kernels/test_dequant_weight.py tests/kernels/process_input
```

## Workload selection for low-bit mixed GEMM

The gfx936 device policy selects one wave per 16 output columns for
small INT8 × group-scaled 4-bit workloads whose default 64-column grid would
underfill the compute units. Larger inputs keep four waves per workgroup.
Both specializations consume the same packed weights. gfx938 defaults
to the 64-column policy until measured on hardware. A tuning override can
select 16, 32 or 64 columns. The row bounds in a tuning interval are exclusive
on the left and inclusive on the right.

The INT8 path loads eight aligned 4-bit values in one 32-bit word and expands
them in registers. An unfinished group or an unaligned group start still uses
the elementwise decoder. Grouped GEMM can run independent row tiles of one
expert concurrently. For masked inputs, pass an available host estimate of
the total valid rows as valid_shape_m. The device counts determine the exact
work and padding is preserved, including when the estimate changes or is absent.

Frameworks use the upstream `convert_humming`, `prepare_layer_meta`,
`transform_humming_layer` and `forward_layer` calls. With the default symmetric
conversion, INT4 codes that all lie in [-7, 7] can be canonicalized as E0M3.
For compatible per-channel W4A8 shapes, the HCU transform converts the packed
sign-magnitude words to offset-binary once before wave64 packing. Both
canonical encodings then run the same native INT8 MMAC kernel.

## MXFP8 GEMM

Both `gfx936` and `gfx938` support OCP MXFP8 (`float8e4m3` activations and weights, `group_size=32`, 1-byte `float8e8m0` scales on both operands, `bfloat16` or `float16` outputs) across dense, grouped-masked, grouped-contiguous, and indexed routing, as well as `ModelOpt` `mxfp8` checkpoints. Architecture-specific instructions (`V_MMAC_F32_16X16X32_FP8_FP8` and `V_CVT_PK_FP8_F32` on `gfx938`, bitwise `FP8 -> FP16` unpack with `V_MMAC_F32_16X16X16_F16` on `gfx936`) are selected inside unified HIP kernels via `#if defined(__gfx938__)` / `#elif defined(__gfx936__)`.

## W4A8 schedules and tuning tables

Both `gfx936` (80 CUs) and `gfx938` (64 CUs) compile `w4a8` and `w4a8_n32` with `aicc -mllvm -support-768-vgprs=true` (`0` VGPR spills) and select runtime schedules via `humming/tune/hcu.py`:

- **Small-M Split-K**: `DENSE_SPLITK4_N32` (`schedule_id=6`, `BM=16/32/64, BN=32`, 4-wave in-CTA exact INT32 reduction) for `dense` (`M <= 64`), `MASKED_SPLITK4_N32` (`schedule_id=5`) for low-latency `grouped_masked`, and `w4a8_dense_splitk4_k32` for non-512 `N % 64 == 0, K % 32 == 0` shapes.
- **Persistent sliders**: `SLIDER_BM16_BK128` (`1`), `SLIDER_BM32_BK128` (`2`), `SLIDER_BM64_8KB` (`3`), `SLIDER_ADAPT` (`4`, dynamic per-expert `BM` selection for arbitrary `capacity > 128`), `SLIDER_BM128_NW4_GN2` (`16`), `SLIDER_BM128_NW8_GN2` (`17`), `SLIDER_BM256_2X4_GN4` (`21`), and `INDEXED_SLIDER_NW4` (`30`, direct Global-to-LDS DMA, 2D L2 swizzling, and dynamic padding trim).
- **Large-M static tiles**: `STATIC_BM128_NW4_GN0/GN1/GN2/GN4` (`10/11/12/19`), `STATIC_BM128_NW8_GN1` (`15`, L2-cached `128x512`), and `STATIC_BM256_2X4_GN4/GN0` (`20/22`, `2x4` 2D-wave `256x256`, 32 KB double-buffered A LDS).
