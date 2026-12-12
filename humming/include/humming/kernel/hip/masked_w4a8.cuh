#pragma once

#include <humming/mma/hip/mmac.cuh>

namespace humming::hip {
using U32x4 = unsigned __attribute__((ext_vector_type(4)));

// Raw, byte-addressed, 128-bit buffer load on the HCU backend.
extern "C" __device__ U32x4 load_packed_w4(U32x4 resource, int offset, int scalar_offset, int cache_policy)
    __asm("llvm.amdgcn.raw.buffer.load.v4i32");

#if defined(__gfx938__)
constexpr int kMaskedWorkgroups = 640; // 10 workgroups/CU on 64-CU gfx938.
#else
constexpr int kMaskedWorkgroups = 800; // 10 workgroups/CU on 80-CU gfx936.
#endif

// Gate + Up has twice the K depth of Down. Partition it across eight wave64s
// with a smaller prefetch batch; keep four waves for the shorter projection.
template <int K>
constexpr int kSplitWaves = K == 4096 ? 8 : 4;

// Each wave accumulates distinct K32 fragments of the same 16x64 output tile.
template <int K, int Rotate, typename Out, typename Count>
__global__ __launch_bounds__(64 * kSplitWaves<K>) void masked_split_k(const int8_t *__restrict__ inputs,
    const U32x4 *__restrict__ weights, const float *__restrict__ token_scales,
    const float *__restrict__ channel_scales, Out *__restrict__ output,
    const Count *__restrict__ counts, int capacity, int experts, int n) {
  constexpr int splits = kSplitWaves<K>, prefetch = K == 4096 ? 2 : 4, steps = K / 32;
  static_assert((steps & (steps - 1)) == 0 && steps % (2 * splits * prefetch) == 0);
  __shared__ int partials[4][splits - 1][4][64];
  __shared__ unsigned char live_ids[64];
  const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
  const int row_lane = lane % 16, group = lane / 16;
  constexpr int n_tiles = 4096 / 64; // Enforced by the launch wrapper.
  // Each block builds its own active list from device counts on every replay.
  // All waves observe the same mask, including for an entirely empty rank.
  const bool has_rows = lane < experts && counts[lane] > 0;
  const uint64_t mask = __ballot(has_rows);
  const int tasks = __popcll(mask) * n_tiles;
  if (blockIdx.x >= tasks) return;
  if (wave == 0 && has_rows) live_ids[__popcll(mask & ((uint64_t{1} << lane) - 1))] = lane;
  __syncthreads();
  for (int task = blockIdx.x; task < tasks; task += kMaskedWorkgroups) {
    const int tile = task % n_tiles, expert = live_ids[task / n_tiles];
    const int live = static_cast<int>(min(static_cast<int64_t>(counts[expert]), static_cast<int64_t>(capacity)));
    const auto *w = weights + (static_cast<int64_t>(expert) * (n / 64) + tile) * steps * 64 + lane;
    U32x4 weight_resource{};
    if constexpr (K == 2048) {
      const auto base = reinterpret_cast<uintptr_t>(w - lane);
      weight_resource = {static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<unsigned>(base))),
                         static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<unsigned>(base >> 32))) | 0x00800000u,
                         steps * 64 * sizeof(U32x4), 0x00020000u};
    }
    for (int64_t m = 0; m < live; m += 16) {
      const bool active = m + row_lane < live;
      // Inactive lanes reuse the first live row; all lanes issue the same loads.
      const auto row = static_cast<int64_t>(expert) * capacity + m + (active ? row_lane : 0);
      const auto *a = reinterpret_cast<const I32x2 *>(inputs) + row * (K / 8) + group;
      I32x4 acc[4] = {};
      struct Fragment {
        U32x4 packed[prefetch];
        I32x2 activations[prefetch];
      };
      // Gate + Up looks ahead on activations. Down looks ahead on packed
      // weights, alternating the two halves of the K tile for successive reads.
      auto load = [&](int base, Fragment &fragment, bool ahead) {
#pragma unroll
        for (int j = 0; j < prefetch; ++j) {
          constexpr int stride = K == 2048 ? 9 : 1;
          const int step = (((base + j) * stride * splits + wave) ^ (tile * Rotate)) & (steps - 1);
          if (ahead == (K == 2048)) {
            if constexpr (K == 2048)
              fragment.packed[j] = load_packed_w4(weight_resource, (step * 64 + lane) * sizeof(U32x4), 0, 0);
            else
              fragment.packed[j] = w[step * 64];
          } else {
            fragment.activations[j] = a[step * 4];
          }
        }
      };
      auto accumulate = [&](const Fragment &fragment) {
        if constexpr (K == 2048) __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int j = 0; j < prefetch; ++j) {
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            const unsigned v = fragment.packed[j][t];
            I32x2 expanded = {static_cast<int>(v & 0xf0f0f0f0u), static_cast<int>((v << 4) & 0xf0f0f0f0u)};
            // W first makes lane % 16 the output column.
            acc[t] = mmac_i8(expanded, fragment.activations[j], acc[t]);
          }
        }
      };
      Fragment current, next;
      load(0, current, true);
#pragma clang loop unroll(disable)
      for (int base = 0; base < steps / splits - 2 * prefetch; base += 2 * prefetch) {
        load(base + prefetch, next, true);
        load(base, current, false);
        accumulate(current);
        load(base + 2 * prefetch, current, true);
        load(base + prefetch, next, false);
        accumulate(next);
      }
      load(steps / splits - prefetch, next, true);
      load(steps / splits - 2 * prefetch, current, false);
      accumulate(current);
      load(steps / splits - prefetch, next, false);
      accumulate(next);

      // Wave t owns output columns 16*t .. 16*t+15. Each other wave sends
      // its K partial to a distinct LDS slot for that owner.
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (wave == t) continue;
        const int peer = (wave - t + splits - 1) & (splits - 1);
#pragma unroll
        for (int j = 0; j < 4; ++j)
          if (m + group + 4 * j < live) partials[t][peer][j][lane] = acc[t][j];
      }
      __syncthreads();
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (wave != t) continue;
        const int col = tile * 64 + 16 * t + row_lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int64_t out_m = m + group + 4 * j;
          if (out_m >= live) continue;
          int sum = acc[t][j];
#pragma unroll
          for (int peer = 0; peer < splits - 1; ++peer)
            sum += partials[t][peer][j][lane];
          const auto out_row = static_cast<int64_t>(expert) * capacity + out_m;
          const float value = static_cast<float>(sum / 16) * token_scales[out_row] * channel_scales[static_cast<int64_t>(expert) * n + col];
          output[out_row * n + col] = static_cast<Out>(value);
        }
      }
      if (m + 16 < live || task + kMaskedWorkgroups < tasks) __syncthreads();
    }
  }
}
} // namespace humming::hip
