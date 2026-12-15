# humming-das

humming-das adapts the [Humming](https://github.com/vllm-project/humming) quantized GEMM library to Hygon HCU. The DTK/HIP backend supports dense and Mixture-of-Experts (MoE) inference on `gfx936` and `gfx938` through the Humming Python interfaces.

## HCU support

| Operation | HCU coverage |
| --- | --- |
| W4A8 GEMM | Packed symmetric INT4 weights, signed INT8 activations, per-output-channel weight scales, and per-token activation scales. Optimized grouped-contiguous prefill and grouped-masked decode paths are available on both targets. |
| MXFP8 GEMM | E4M3 operands with one E8M0 scale per 32 values. Supports dense, indexed, grouped-contiguous, and grouped-masked GEMM, including ModelOpt MXFP8 checkpoints. The `gfx938` path uses native FP8 MMAC and applies the group scales in the HIP kernel. The `gfx936` path unpacks FP8 to FP16 for MMAC. |
| Mixed low-bit GEMM | HIP kernels support low-bit weights with group or block scaling and route dense or MoE workloads through the shared Humming interface. Supported combinations and packing constraints depend on the target. |
| Input and weight processing | Includes activation quantization, weight packing, and fused SiLU, multiplication, and per-token INT8 quantization for supported workloads. |

See the [HCU backend guide](docs/hcu.md) for dispatch, checkpoint formats, routing metadata, and architecture-specific constraints.

## Build on HCU

Use Linux with Python 3.10 or later, a DTK environment with `hipcc`, HIP-enabled PyTorch, and the matching HCU Triton package. The configuration documented in the [HCU backend guide](docs/hcu.md) uses DTK 26.04, PyTorch 2.11, and Triton 3.6.

```bash
git clone https://github.com/HYGON-AI/humming-das.git
cd humming-das
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

Humming can compile HIP kernels on demand. To build native artifacts for both targets in advance, run the following from the checkout.

```bash
python tools/build_native.py --hip-target gfx936 --hip-target gfx938
```

## Quick start

Run a dense W4A8 GEMM with one FP32 scale per input row and one FP32 scale per output channel. HIP-enabled PyTorch uses `device="cuda"` for HCU tensors.

```python
import torch

from humming.ops import hip_w4a8_gemm

rows, n, k = 4, 128, 128
inputs = torch.ones((rows, k), dtype=torch.int8, device="cuda")

# Each offset-binary INT4 nibble is 7, which represents -1.
packed_weights = torch.full((n, k // 8), 0x77777777, dtype=torch.int32, device="cuda")
token_scales = torch.ones(rows, dtype=torch.float32, device="cuda")
channel_scales = torch.ones(n, dtype=torch.float32, device="cuda")

output = hip_w4a8_gemm(
    inputs, packed_weights, token_scales, channel_scales, weight_format="humming"
)
torch.testing.assert_close(output, torch.full_like(output, -k))
```

For checkpoint loading and masked expert inference, see the [HCU backend guide](docs/hcu.md). For the layer, compute, and tuning options, see the [configuration reference](docs/config.md).

## Validate on HCU

Run the HCU kernel correctness tests from the checkout.

```bash
python -m pytest -q tests/kernels/humming/test_hip_w4a8.py tests/kernels/humming/test_hip_mixed.py tests/kernels/humming/test_hip_mxfp8.py
```

For pull requests targeting `main`, a collaborator reviews the current commit and adds `ready-hcu` to start the HCU wheel build. After a new push, review the new commit, remove the existing label, and add it again.

For reproducible FP8 W8A8, INT8 W8A8, and W4A16 accuracy, kernel, MoE, and serving measurements, see the [quantized GEMM evaluation strategy](docs/quantized_gemm_evaluation_strategy.md).

## Upstream Attribution

| Item | Upstream baseline |
| --- | --- |
| Project | [Humming](https://github.com/vllm-project/humming), developed by Ant Group and the vLLM community |
| Branch | `main` |
| Commit | [`600acf156a41c3fae3b576b59f376bec692eb29d`](https://github.com/vllm-project/humming/commit/600acf156a41c3fae3b576b59f376bec692eb29d) |
| License | [Apache-2.0](LICENSE) |

Modified by Hygon Information Technology Co., Ltd. The HCU adaptation adds the HIP backend, device dispatch, and HCU build and test support. See the repository [LICENSE](LICENSE) and the notices in individual source files.

Upstream CUDA coverage and benchmarks are documented in the [Humming README](https://github.com/vllm-project/humming/blob/600acf156a41c3fae3b576b59f376bec692eb29d/README.md) and the [vLLM launch article](https://vllm.ai/blog/2026-10-21-humming). The upstream README also credits DeepGEMM, Marlin, lmdeploy, FlashInfer, and CUTLASS.

## Third-Party Notices

Python dependencies are listed in [`pyproject.toml`](pyproject.toml). Install the HCU builds of PyTorch and Triton that match your DTK environment. External packages and toolchains are distributed under their respective terms.
