#include <algorithm>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <humming/kernel/hip/gate_lds.cuh>
#include <humming/mma/hip/mmac.cuh>

namespace {
using namespace humming::hip;
using U32x4 = unsigned __attribute__((ext_vector_type(4)));

// Each wave owns four adjacent 16x16 MMAC output tiles. Group the four
// packed weights of each lane in one aligned 128-bit load per K step.
enum class Routing { Dense,
  Masked,
  Contiguous,
  Indexed };
struct Routes {
  const void *layout;
  const int *sorted, *experts, *padded;
  int input_rows, expert_count, block_size, top_k, sorted_capacity;
};

template <Routing mode, typename Out, typename Count>
__global__ void w4a8(const int8_t *__restrict__ a, const U32x4 *__restrict__ b,
    const float *__restrict__ sa, const float *__restrict__ sb,
    Out *__restrict__ c, Routes routes, int n, int k) {
  const int tile_n = blockIdx.x * 4 + threadIdx.x / 64;
  const int row_lane = threadIdx.x % 16;
  const int group = (threadIdx.x % 64) / 16;
  const int tile_count = n / 64;
  if (tile_n >= tile_count) return;

  int expert = blockIdx.z;
  int64_t first = 0, live = routes.input_rows;
  const auto *layout = static_cast<const Count *>(routes.layout);
  if constexpr (mode == Routing::Masked) {
    const int capacity = routes.input_rows / routes.expert_count;
    first = static_cast<int64_t>(expert) * capacity;
    live = min(static_cast<int64_t>(capacity), static_cast<int64_t>(layout[expert]));
  } else if constexpr (mode == Routing::Contiguous) {
    first = max(int64_t{0}, static_cast<int64_t>(layout[expert]));
    live = min(live, static_cast<int64_t>(layout[expert + 1])) - first;
  } else if constexpr (mode == Routing::Indexed) {
    first = static_cast<int64_t>(blockIdx.y) * routes.block_size;
    live = min(static_cast<int64_t>(routes.block_size),
        min(*routes.padded, routes.sorted_capacity) - first);
    if (live <= 0) return;
    expert = routes.experts[blockIdx.y];
    if (expert < 0 || expert >= routes.expert_count) return;
  }
  const int64_t start = mode == Routing::Indexed ? 0 : blockIdx.y * 16;
  const int64_t stride = mode == Routing::Indexed ? 16 : gridDim.y * 16;
  for (int64_t m = start; m < live; m += stride) {
    bool active = m + row_lane < live;
    int64_t output_row = first + m + row_lane;
    int64_t input_row = output_row;
    if constexpr (mode == Routing::Indexed) {
      output_row = active ? routes.sorted[output_row] : -1;
      active = output_row >= 0 && output_row < static_cast<int64_t>(routes.input_rows) * routes.top_k;
      input_row = active ? output_row / routes.top_k : 0;
    }
    const auto *ap = reinterpret_cast<const I32x2 *>(a) + (active ? input_row * (k / 8) : 0) + group;
    const auto *bp = b + ((static_cast<int64_t>(expert) * tile_count + tile_n) * (k / 32) * 64) + group * 16 + row_lane;
    I32x4 acc[4] = {};
    for (int step = 0; step < k / 32; ++step) {
      U32x4 p = bp[step * 64];
      I32x2 av = active ? ap[step * 4] : I32x2{};
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        I32x2 bv = {static_cast<int>(p[t] & 0xf0f0f0f0u), static_cast<int>((p[t] << 4) & 0xf0f0f0f0u)};
        acc[t] = mmac_i8(av, bv, acc[t]);
      }
    }
    if (active) {
#pragma unroll
      for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int col = tile_n * 64 + t * 16 + group + 4 * r;
          float value = static_cast<float>(acc[t][r] / 16) * sa[input_row] * sb[static_cast<int64_t>(expert) * n + col];
          c[output_row * n + col] = static_cast<Out>(value);
        }
      }
    }
  }
}

template <typename Out, typename Count>
hipError_t launch_masked_split_k(const int8_t *a, const U32x4 *b, const float *sa, const float *sb, Out *c,
    const void *counts, int capacity, int experts, int n, int k, hipStream_t stream, bool use_gate_lds) {
  auto kernel = gfx936::masked_split_k<4096, 8, Out, Count>;
  if (k == 2048) kernel = gfx936::masked_split_k<2048, 0, Out, Count>;
  else if (k != 4096) return hipErrorInvalidValue;
  else if (use_gate_lds) kernel = gfx936::gate_lds<Out, Count>;
  const int waves = k == 4096 ? gfx936::kSplitWaves<4096> : gfx936::kSplitWaves<2048>;
  const int blocks = std::min(gfx936::kMaskedWorkgroups, experts * (n / 64));
  hipLaunchKernelGGL(kernel, dim3(blocks), dim3(64 * waves), 0, stream, a, b, sa, sb, c, static_cast<const Count *>(counts), capacity, experts, n);
  return hipGetLastError();
}

template <typename Out, typename Count>
hipError_t launch(const int8_t *a, const U32x4 *b, const float *sa, const float *sb, Out *c,
    Routes routes, Routing mode, int blocks, int n, int k, hipStream_t stream) {
  const dim3 grid((n + 255) / 256, blocks, mode == Routing::Indexed ? 1 : routes.expert_count);
  auto kernel = w4a8<Routing::Dense, Out, Count>;
  switch (mode) {
    case Routing::Masked: kernel = w4a8<Routing::Masked, Out, Count>; break;
    case Routing::Contiguous: kernel = w4a8<Routing::Contiguous, Out, Count>; break;
    case Routing::Indexed: kernel = w4a8<Routing::Indexed, Out, Count>; break;
    case Routing::Dense: break;
  }
  hipLaunchKernelGGL(kernel, grid, dim3(256), 0, stream, a, b, sa, sb, c, routes, n, k);
  return hipGetLastError();
}

int dispatch_masked_w4a8(const int8_t *a, const U32x4 *b, const float *sa, const float *sb, void *c,
    const void *counts, int capacity, int experts, int n, int k, int fp16, int count64, hipStream_t stream, bool use_gate_lds) {
  if (experts < 1 || experts > 64 || n != 4096) return hipErrorInvalidValue;
  if (fp16) {
    auto fn = count64 ? launch_masked_split_k<half, int64_t> : launch_masked_split_k<half, int32_t>;
    return fn(a, b, sa, sb, static_cast<half *>(c), counts, capacity, experts, n, k, stream, use_gate_lds);
  }
  auto fn = count64 ? launch_masked_split_k<hip_bfloat16, int64_t> : launch_masked_split_k<hip_bfloat16, int32_t>;
  return fn(a, b, sa, sb, static_cast<hip_bfloat16 *>(c), counts, capacity, experts, n, k, stream, use_gate_lds);
}

} // namespace

extern "C" int humming_masked_w4a8_split_k(const int8_t *a, const U32x4 *b, const float *sa, const float *sb, void *c,
    const void *counts, int capacity, int experts, int n, int k, int fp16, int count64, hipStream_t stream) {
  return dispatch_masked_w4a8(a, b, sa, sb, c, counts, capacity, experts, n, k, fp16, count64, stream, false);
}

extern "C" int humming_masked_w4a8_gate_lds(const int8_t *a, const U32x4 *b, const float *sa, const float *sb, void *c,
    const void *counts, int capacity, int experts, int n, int k, int fp16, int count64, hipStream_t stream) {
  return dispatch_masked_w4a8(a, b, sa, sb, c, counts, capacity, experts, n, k, fp16, count64, stream, true);
}

extern "C" int humming_w4a8(const int8_t *a, const U32x4 *b, const float *sa, const float *sb, void *c,
    const void *layout, const int *sorted, const int *experts, const int *padded,
    int rows, int e, int n, int k, int routing, int blocks, int block_size,
    int top_k, int sorted_capacity, int fp16, int count64, hipStream_t stream) {
  Routes routes{layout, sorted, experts, padded, rows, e, block_size, top_k, sorted_capacity};
  auto mode = static_cast<Routing>(routing);
  if (fp16) {
    auto fn = count64 ? launch<half, int64_t> : launch<half, int32_t>;
    return fn(a, b, sa, sb, static_cast<half *>(c), routes, mode, blocks, n, k, stream);
  }
  auto fn = count64 ? launch<hip_bfloat16, int64_t> : launch<hip_bfloat16, int32_t>;
  return fn(a, b, sa, sb, static_cast<hip_bfloat16 *>(c), routes, mode, blocks, n, k, stream);
}

namespace {
__global__ void pack_w4a8(const uint32_t *src, uint32_t *dst, int n, int k) {
  const int lane = threadIdx.x / 4;
  const int tile = threadIdx.x % 4;
  const int col = blockIdx.x * 64 + tile * 16 + lane % 16;
  const int word = blockIdx.y * 4 + lane / 16;
  const auto index = (static_cast<int64_t>(blockIdx.z) * n + col) * (k / 8) + word;
  const uint32_t v = src[index] ^ 0x88888888u;
  uint32_t packed = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const auto byte = (((v >> (i * 4)) & 15) << 4) | ((v >> (16 + i * 4)) & 15);
    packed |= byte << (8 * i);
  }
  const auto target = ((static_cast<int64_t>(blockIdx.z) * (n / 64) + blockIdx.x) * (k / 32) + blockIdx.y);
  dst[target * 256 + threadIdx.x] = packed;
  return;
}
} // namespace

extern "C" int humming_pack_w4a8(const uint32_t *src, uint32_t *dst, int e, int n, int k, hipStream_t stream) {
  hipLaunchKernelGGL(pack_w4a8, dim3(n / 64, k / 32, e), dim3(256), 0, stream, src, dst, n, k);
  return hipGetLastError();
}
