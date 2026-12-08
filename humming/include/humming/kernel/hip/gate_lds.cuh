#pragma once

#include <hip/hip_fp16.h>
#include <humming/kernel/hip/masked_w4a8.cuh>
#include <type_traits>

namespace humming::hip {
template <typename Out, typename Count>
__global__ __launch_bounds__(512) void gate_lds(const int8_t *__restrict__ inputs,
    const U32x4 *__restrict__ weights, const float *__restrict__ token_scales,
    const float *__restrict__ channel_scales, Out *__restrict__ output, const Count *__restrict__ counts,
    int capacity, int experts, int n) {
#if defined(__gfx936__) || defined(__gfx938__)
  constexpr int k = 4096, steps = k / 32, waves = 8, tile_rows = 8, batch = 4;
  constexpr int threads = 64 * waves, n_tiles = 4096 / 64;
  // The block shares each live INT8 row across four adjacent 16-column MMAC fragments.
  // Offset successive rows across LDS banks while retaining contiguous 16-byte wave loads.
  constexpr int row_padding = 16;
  __shared__ I32x2 staged_a[tile_rows * ((k + row_padding) / 8)];
  __shared__ int partials[waves - 1][4][2][64];
  __shared__ unsigned char live_ids[64];
  const int id = threadIdx.x, lane = id % 64, wave = __builtin_amdgcn_readfirstlane(id / 64);
  const int row = lane % 16, row_group = lane / 16;
  const bool has_rows = lane < experts && counts[lane] > 0;
  const uint64_t mask = __ballot(has_rows);
  const int tasks = __popcll(mask) * n_tiles;
  if (blockIdx.x >= tasks) return;
  if (!wave && has_rows) live_ids[__popcll(mask & ((uint64_t(1) << lane) - 1))] = lane;
  __syncthreads();
  for (int task = blockIdx.x; task < tasks; task += kMaskedWorkgroups) {
    int expert = __builtin_amdgcn_readfirstlane(live_ids[task / n_tiles]);
    int tile = task % n_tiles;
    const int live = int(min(int64_t(counts[expert]), int64_t(capacity)));
    for (unsigned m = 0; m < static_cast<unsigned>(live); m += tile_rows) {
      const int rows = min(live - static_cast<int>(m), tile_rows), input_row = row < rows ? row : 0;
      const int64_t first_row = int64_t(expert) * capacity + m;
      const auto *tile_weights = weights + (int64_t(expert) * 64 + tile) * steps * 64;
      uintptr_t base = reinterpret_cast<uintptr_t>(tile_weights);
      U32x4 weight_resource = {unsigned(__builtin_amdgcn_readfirstlane(unsigned(base))),
          unsigned(__builtin_amdgcn_readfirstlane(unsigned(base >> 32))) | 0x00800000u,
          steps * 64 * sizeof(U32x4), 0x00020000u};
      I32x4 acc[4] = {};
      // Preserve the K-stage loop. Flattening the single stage changes DTK instruction
      // scheduling on gfx936 and increases latency on the X3 Gate + Up shape.
#pragma clang loop unroll(disable)
      for (int block_k = 0; block_k < steps; block_k += steps) {
        uintptr_t input_base = reinterpret_cast<uintptr_t>(inputs + first_row * k);
        U32x4 input_resource = {unsigned(__builtin_amdgcn_readfirstlane(unsigned(input_base))),
            unsigned(__builtin_amdgcn_readfirstlane(unsigned(input_base >> 32))) | 0x00800000u,
            unsigned(rows) * k, 0x00020000u};
        for (int base = wave * 64; base < rows * (k / 16); base += threads) {
          const int byte_offset = (base + lane) * 16;
          const int lds_offset = __builtin_amdgcn_readfirstlane(
              unsigned(reinterpret_cast<uintptr_t>(staged_a)) + base * 16 + (base / (k / 16)) * row_padding);
          // m0 supplies the wave LDS destination for this direct 16-byte-per-lane copy.
          unsigned saved_m0;
          asm volatile(
              "s_mov_b32 %0,m0\n\ts_mov_b32 m0,%2\n\tbuffer_load_dwordx4 %1,%3,%4 offen lds\n\ts_mov_b32 m0,%0"
              : "=&s"(saved_m0)
              : "v"(byte_offset), "s"(lds_offset), "s"(input_resource), "s"(block_k * 32)
              : "memory");
        }
        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
        __syncthreads();
        struct Fragment {
          I32x2 activations[batch];
          U32x4 weights[batch];
        };
        auto load = [&](int first_step, Fragment &fragment, bool load_weights) {
#pragma unroll
          for (int j = 0; j < batch; ++j) {
            const int step = (((first_step + j) * waves + wave) ^ (tile * 8)) & (steps - 1);
            if (!load_weights)
              fragment.activations[j] = staged_a[input_row * ((k + row_padding) / 8) + step * 4 + row_group];
            else
              fragment.weights[j] = load_packed_w4(weight_resource, ((block_k + step) * 64 + lane) * 16, 0, 0);
          }
        };
        auto accumulate = [&](const Fragment &fragment) {
#pragma unroll
          for (int j = 0; j < batch; ++j) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
              unsigned v = fragment.weights[j][t];
              I32x2 expanded = {int(v & 0xf0f0f0f0u), int((v << 4) & 0xf0f0f0f0u)};
              acc[t] = mmac_i8(expanded, fragment.activations[j], acc[t]);
            }
          }
        };
        Fragment current, next_fragment;
        load(0, current, false);
#pragma clang loop unroll(disable)
        for (int base = 0; base < steps / waves - 2 * batch; base += 2 * batch) {
          load(base + batch, next_fragment, false);
          load(base, current, true);
          accumulate(current);
          load(base + 2 * batch, current, false);
          load(base + batch, next_fragment, true);
          accumulate(next_fragment);
        }
        load(steps / waves - batch, next_fragment, false);
        load(steps / waves - 2 * batch, current, true);
        accumulate(current);
        load(steps / waves - batch, next_fragment, true);
        accumulate(next_fragment);
      }
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int owner = t;
        if (wave != owner) {
          int peer = (wave - owner + waves - 1) & (waves - 1);
#pragma unroll
          for (int j = 0; j < 2; ++j)
            if (row_group + 4 * j < rows) partials[peer][t][j][lane] = acc[t][j];
        }
      }
      __syncthreads();
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (wave != t) continue;
        int col = tile * 64 + t * 16 + row;
#pragma unroll
        for (int j = 0; j < 2; ++j)
          if (row_group + 4 * j < rows) {
            int sum = acc[t][j];
#pragma unroll
            for (int peer = 0; peer < waves - 1; ++peer)
              sum += partials[peer][t][j][lane];
            auto output_row = first_row + row_group + 4 * j;
            float scaled =
                float(sum / 16) * token_scales[output_row] * channel_scales[int64_t(expert) * n + col];
            // DTK can combine the last multiply and FP16 narrowing. The reference
            // rounds the scale product to FP32 before the FP16 ties-to-even conversion.
            if constexpr (std::is_same_v<Out, __half>) asm("" : "+v"(scaled));
            output[output_row * n + col] = static_cast<Out>(scaled);
          }
      }
      if (m + tile_rows < static_cast<unsigned>(live) || task + kMaskedWorkgroups < tasks) __syncthreads();
    }
  }
#elif defined(__HIP_DEVICE_COMPILE__)
  __builtin_trap();
#endif
  return;
}
} // namespace humming::hip
