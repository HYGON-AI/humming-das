// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <humming/mma/hip/mmac.cuh>

namespace humming::hip {

// Read one activation E8M0 scale byte from packed int32 storage (row-major or m-major).
__device__ __forceinline__ uint8_t load_e8m0_input_scale_code(
    const uint8_t* scale_bytes, int64_t row, int rows, int group, int groups, bool m_major) {
  if (!scale_bytes) return 127u;
  if (m_major) {
    const int64_t stride = (int64_t(rows) + 3) / 4 * 4;
    return scale_bytes[(int64_t(group / 4) * stride + row) * 4 + (group & 3)];
  }
  const int64_t row_stride = (int64_t(groups) + 3) / 4 * 4;
  return scale_bytes[row * row_stride + group];
}

// Read 4 packed column E8M0 scale bytes for (nt_idx, kg, g) -> cols nt_idx*16 + g + 4*{0,1,2,3}.
__device__ __forceinline__ uint32_t load_weight_scale_pack4(
    const uint8_t* ws_expert, int nt_idx, int kg, int kt, int g, bool packed_ws) {
  if (packed_ws) {
    return reinterpret_cast<const uint32_t*>(ws_expert)[(int64_t(nt_idx) * kt + kg) * 4 + g];
  }
  const int col0 = nt_idx * 16 + g;
  const uint8_t s0 = ws_expert[int64_t(col0 + 0) * kt + kg];
  const uint8_t s1 = ws_expert[int64_t(col0 + 4) * kt + kg];
  const uint8_t s2 = ws_expert[int64_t(col0 + 8) * kt + kg];
  const uint8_t s3 = ws_expert[int64_t(col0 + 12) * kt + kg];
  return uint32_t(s0) | (uint32_t(s1) << 8) | (uint32_t(s2) << 16) | (uint32_t(s3) << 24);
}

// Architecture-matched MXFP8 E8M0 scale decoder:
// gfx938 uses native FP8 MMAC (true scale 2^(code-127));
// gfx936 absorbs the 2^-8 E4M3->FP16 unpack shift symmetrically (+8 exponent = *256.0f on A and B).
__device__ __forceinline__ float decode_mxfp8_scale(uint32_t code) {
#if defined(__gfx938__)
  return decode_e8m0(code);
#else
  return decode_e8m0_x256(code);
#endif
}

// Write output element with explicit FP32 rounding barrier before FP16 narrowing on DTK.
template <class Out>
__device__ __forceinline__ void store_output_elem(Out* ptr, float val) {
  if constexpr (std::is_same_v<Out, half>) {
    asm("" : "+v"(val));
  }
  *ptr = static_cast<Out>(val);
}

__device__ __forceinline__ int64_t read_layout_elem(const void* layout, int index, bool wide) {
  return wide ? static_cast<const int64_t*>(layout)[index] : int64_t(static_cast<const int32_t*>(layout)[index]);
}

// ============================================================================
// 1. High-throughput Dynamic Per-32-Group MXFP8 Activation Quantization
//    4 lanes cooperatively quantize one 32-element group (8 elements = 16B/lane).
//    1 wave64 processes 16 groups = 512 elements with zero LDS synchronization.
// ============================================================================
template <class InType>
__device__ __forceinline__ float to_float_elem(uint16_t raw_bits) {
  if constexpr (std::is_same_v<InType, hip_bfloat16>) {
    return __builtin_bit_cast(float, uint32_t(raw_bits) << 16);
  } else {
    return static_cast<float>(__builtin_bit_cast(half, raw_bits));
  }
}

__device__ __forceinline__ uint8_t encode_e8m0_from_absmax(float maximum) {
  float raw_scale = fmaxf(maximum * (1.0f / 448.0f), 1.0e-30f);
  uint32_t bits = __builtin_bit_cast(uint32_t, raw_scale);
  bits = (bits + 0x007fffffu) & 0x7f800000u;
  return static_cast<uint8_t>(bits >> 23);
}

template <class InType, class Count, bool kMasked>
__global__ __launch_bounds__(256) void quantize_mxfp8_group32_kernel(
    const InType* __restrict__ input,
    uint8_t* __restrict__ output,
    uint8_t* __restrict__ scale_out,
    const Count* __restrict__ expert_counts,
    int rows,
    int k,
    int capacity,
    bool m_major,
    bool zero_invalid) {
  const int row = blockIdx.y * 4 + (threadIdx.x / 64);
  if (row >= rows) return;

  if constexpr (kMasked) {
    const int expert = row / capacity;
    const int local_row = row - expert * capacity;
    const int64_t live = expert_counts[expert];
    if (local_row >= live) {
      if (!zero_invalid) return;
      const int lane = threadIdx.x % 64;
      const int groups = k / 32;
      const int k_base = blockIdx.x * 512 + lane * 8;
      if (k_base < k) {
        *reinterpret_cast<uint64_t*>(output + int64_t(row) * k + k_base) = 0ULL;
      }
      if ((lane & 3) == 0) {
        const int grp = blockIdx.x * 16 + (lane >> 2);
        if (grp < groups) {
          if (m_major) {
            const int64_t stride = (int64_t(rows) + 3) / 4 * 4;
            for (int z = 0; z < 4 && grp + z < groups; ++z) {
              if ((grp & 3) == 0) {
                scale_out[(int64_t((grp + z) / 4) * stride + row) * 4 + ((grp + z) & 3)] = 0u;
              }
            }
          } else if ((grp & 3) == 0) {
            const int64_t row_stride = (int64_t(groups) + 3) / 4 * 4;
            *reinterpret_cast<uint32_t*>(scale_out + int64_t(row) * row_stride + grp) = 0u;
          }
        }
      }
      return;
    }
  }

  const int lane = threadIdx.x % 64;
  const int grp_in_wave = lane >> 2;          // 0..15
  const int sub_lane = lane & 3;              // 0..3
  const int k_offset = blockIdx.x * 512 + lane * 8;
  const int groups = k / 32;
  const int grp = blockIdx.x * 16 + grp_in_wave;

  float vals[8] = {};
  float local_max = 0.0f;
  if (k_offset < k) {
    using U16x8 = uint16_t __attribute__((ext_vector_type(8)));
    U16x8 raw;
    __builtin_memcpy(&raw, input + int64_t(row) * k + k_offset, sizeof(raw));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      vals[i] = to_float_elem<InType>(raw[i]);
      local_max = fmaxf(local_max, fabsf(vals[i]));
    }
  }

  // 4-lane butterfly reduction across the 32-element MX group (zero LDS!).
  local_max = fmaxf(local_max, __shfl_xor(local_max, 1, 64));
  local_max = fmaxf(local_max, __shfl_xor(local_max, 2, 64));

  const uint8_t code = grp < groups ? encode_e8m0_from_absmax(local_max) : 0u;
  const float inv_scale = code > 0u ? __builtin_bit_cast(float, (254u - uint32_t(code)) << 23) : 0.0f;

  if (k_offset < k) {
    uint16_t packed16[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      packed16[p] = pack_e4m3x2(vals[2 * p] * inv_scale, vals[2 * p + 1] * inv_scale);
    }
    uint64_t out64;
    __builtin_memcpy(&out64, packed16, sizeof(out64));
    *reinterpret_cast<uint64_t*>(output + int64_t(row) * k + k_offset) = out64;
  }

  // Pack 4 group E8M0 scale bytes per int32 cleanly without atomics.
  const uint8_t c1 = static_cast<uint8_t>(__shfl_down(int(code), 4, 64));
  const uint8_t c2 = static_cast<uint8_t>(__shfl_down(int(code), 8, 64));
  const uint8_t c3 = static_cast<uint8_t>(__shfl_down(int(code), 12, 64));
  if (sub_lane == 0 && (grp_in_wave & 3) == 0 && grp < groups) {
    const uint32_t word = uint32_t(code) | (uint32_t(c1) << 8) | (uint32_t(c2) << 16) | (uint32_t(c3) << 24);
    if (m_major) {
      const int64_t stride = (int64_t(rows) + 3) / 4 * 4;
      *reinterpret_cast<uint32_t*>(scale_out + (int64_t(grp / 4) * stride + row) * 4) = word;
      if (row == rows - 1) {
        for (int pad_r = rows; pad_r < stride; ++pad_r) {
          *reinterpret_cast<uint32_t*>(scale_out + (int64_t(grp / 4) * stride + pad_r) * 4) = 0u;
        }
      }
    } else {
      const int64_t row_stride = (int64_t(groups) + 3) / 4 * 4;
      *reinterpret_cast<uint32_t*>(scale_out + int64_t(row) * row_stride + grp) = word;
    }
  }
}

// ============================================================================
// 2. Schedule A: Small-M / Sparse-MoE Intra-CTA 4/8-Wave Split-K MXFP8 GEMM
//    2-stage software-pipelined VMEM prefetch + coalesced 32-bit weight scales.
// ============================================================================
template <class Out, int kMode, int kTileN, int kSplits = 4>
__global__ __launch_bounds__(kSplits * 64) void mxfp8_splitk_gemm_kernel(
    const uint8_t* __restrict__ input,
    const I32x2* __restrict__ weight_panel,
    const uint8_t* __restrict__ weight_scale,
    const float* __restrict__ weight_scale_2,
    const float* __restrict__ bias,
    const uint8_t* __restrict__ input_scale,
    const float* __restrict__ input_scale_2,
    Out* __restrict__ output,
    const void* __restrict__ layout,
    const int* __restrict__ sorted_ids,
    const int* __restrict__ expert_ids,
    const int* __restrict__ num_padded,
    int rows,
    int n,
    int k,
    int experts,
    int top_k,
    int route_block,
    int sorted_capacity,
    int ws2_width,
    int as_rows,
    int as2_rows,
    bool m_major,
    bool wide_layout,
    bool packed_ws) {
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
  const int lane = threadIdx.x % 64;
  const int r = lane % 16;
  const int g = lane / 16;
  const int nt = n / 16;
  const int kt = k / 32;

  __shared__ F32x4 lds_partials[kSplits - 1][kTileN][64];

  auto accumulate_step = [&](F32x4 (&acc)[kTileN], I32x2 a_frag, uint8_t sa_code, bool valid,
                             const I32x2 (&b_frag)[kTileN], const uint32_t (&sb4)[kTileN], int n_tile_base) {
    const float sa = valid ? decode_mxfp8_scale(sa_code) : 0.0f;
#if !defined(__gfx938__)
    const F16x4 a0 = unpack_fp8x4_f16<false>(static_cast<uint32_t>(a_frag[0]));
    const F16x4 a1 = unpack_fp8x4_f16<false>(static_cast<uint32_t>(a_frag[1]));
#endif
#pragma unroll
    for (int v = 0; v < kTileN; ++v) {
      if (n_tile_base + v < nt) {
        F32x4 partial{};
#if defined(__gfx938__)
        partial = mmac_fp8<false, false>(a_frag, b_frag[v], partial);
#else
        const F16x4 b0 = unpack_fp8x4_f16<false>(static_cast<uint32_t>(b_frag[v][0]));
        const F16x4 b1 = unpack_fp8x4_f16<false>(static_cast<uint32_t>(b_frag[v][1]));
        partial = mmac_f16<false>(a0, b0, partial);
        partial = mmac_f16<false>(a1, b1, partial);
#endif
        acc[v][0] += (partial[0] * sa) * decode_mxfp8_scale(sb4[v] & 0xffu);
        acc[v][1] += (partial[1] * sa) * decode_mxfp8_scale((sb4[v] >> 8) & 0xffu);
        acc[v][2] += (partial[2] * sa) * decode_mxfp8_scale((sb4[v] >> 16) & 0xffu);
        acc[v][3] += (partial[3] * sa) * decode_mxfp8_scale(sb4[v] >> 24);
      }
    }
  };

  auto run_tile = [&](int expert, int64_t first, int live_tile, int n_tile_base) {
    int64_t out_row = first + r;
    bool valid = r < live_tile;
    if constexpr (kMode == 3) {
      out_row = valid ? sorted_ids[out_row] : -1;
      valid = out_row >= 0 && out_row < int64_t(rows) * top_k;
    }
    int64_t in_row = 0;
    if (valid) {
      in_row = (kMode == 3) ? (out_row / top_k) : out_row;
    } else if constexpr (kMode != 3) {
      in_row = first;
    }

    F32x4 acc[kTileN] = {};
    const uint8_t* a_row = input + in_row * k + g * 8;
    const I32x2* w_expert = weight_panel + int64_t(expert) * nt * kt * 64;
    const uint8_t* ws_expert = weight_scale + int64_t(expert) * n * kt;
    const int64_t as_row = (as_rows == 1) ? 0 : in_row;

    // 2-stage software-pipelined VMEM prefetch: issue kg0 & kg1 loads together before MMAC.
    int kg = wave;
    for (; kg + kSplits < kt; kg += 2 * kSplits) {
      const int kg1 = kg + kSplits;
      I32x2 a_frag0{}, a_frag1{};
      uint8_t sa0 = 119u, sa1 = 119u;
      if (valid) {
        __builtin_memcpy(&a_frag0, a_row + kg * 32, sizeof(a_frag0));
        __builtin_memcpy(&a_frag1, a_row + kg1 * 32, sizeof(a_frag1));
        sa0 = load_e8m0_input_scale_code(input_scale, as_row, rows, kg, kt, m_major);
        sa1 = load_e8m0_input_scale_code(input_scale, as_row, rows, kg1, kt, m_major);
      }
      I32x2 b_frag0[kTileN], b_frag1[kTileN];
      uint32_t sb4_0[kTileN], sb4_1[kTileN];
#pragma unroll
      for (int v = 0; v < kTileN; ++v) {
        const int nt_idx = n_tile_base + v;
        if (nt_idx < nt) {
          const int64_t base_off = int64_t(nt_idx) * kt;
          b_frag0[v] = w_expert[(base_off + kg) * 64 + lane];
          sb4_0[v] = load_weight_scale_pack4(ws_expert, nt_idx, kg, kt, g, packed_ws);
          b_frag1[v] = w_expert[(base_off + kg1) * 64 + lane];
          sb4_1[v] = load_weight_scale_pack4(ws_expert, nt_idx, kg1, kt, g, packed_ws);
        }
      }
      sched_barrier();
      accumulate_step(acc, a_frag0, sa0, valid, b_frag0, sb4_0, n_tile_base);
      accumulate_step(acc, a_frag1, sa1, valid, b_frag1, sb4_1, n_tile_base);
    }

    if (kg < kt) {
      I32x2 a_frag0{};
      uint8_t sa0 = 119u;
      if (valid) {
        __builtin_memcpy(&a_frag0, a_row + kg * 32, sizeof(a_frag0));
        sa0 = load_e8m0_input_scale_code(input_scale, as_row, rows, kg, kt, m_major);
      }
      I32x2 b_frag0[kTileN];
      uint32_t sb4_0[kTileN];
#pragma unroll
      for (int v = 0; v < kTileN; ++v) {
        const int nt_idx = n_tile_base + v;
        if (nt_idx < nt) {
          b_frag0[v] = w_expert[(int64_t(nt_idx) * kt + kg) * 64 + lane];
          sb4_0[v] = load_weight_scale_pack4(ws_expert, nt_idx, kg, kt, g, packed_ws);
        }
      }
      accumulate_step(acc, a_frag0, sa0, valid, b_frag0, sb4_0, n_tile_base);
    }

    if (wave > 0) {
#pragma unroll
      for (int v = 0; v < kTileN; ++v) {
        lds_partials[wave - 1][v][lane] = acc[v];
      }
    }
    __syncthreads();

    if constexpr (kSplits == 8) {
      if (wave < 4 && wave > 0) {
#pragma unroll
        for (int v = 0; v < kTileN; ++v) {
          lds_partials[wave - 1][v][lane] += lds_partials[wave + 3][v][lane];
        }
      }
      __syncthreads();
    }

    if (wave == 0 && valid) {
      const float s_in2 = input_scale_2 ? input_scale_2[as2_rows == 1 ? 0 : in_row] : 1.0f;
#pragma unroll
      for (int v = 0; v < kTileN; ++v) {
        const int nt_idx = n_tile_base + v;
        if (nt_idx < nt) {
          F32x4 sum = acc[v] + lds_partials[0][v][lane] + lds_partials[1][v][lane] + lds_partials[2][v][lane];
          if constexpr (kSplits == 8) {
            sum += lds_partials[3][v][lane];
          }
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            const int col = nt_idx * 16 + g + 4 * t;
            float val = sum[t];
            if (input_scale_2) val *= s_in2;
            if (weight_scale_2) val *= weight_scale_2[int64_t(expert) * ws2_width + (ws2_width == 1 ? 0 : col)];
            if (bias) val += bias[int64_t(expert) * n + col];
            store_output_elem(output + out_row * n + col, val);
          }
        }
      }
    }
  };

  if constexpr (kMode == 1) {
    if (experts <= 64) {
      const int capacity = rows / experts;
      const int lane_live = lane < experts ? int(min(int64_t(capacity), max(int64_t(0), read_layout_elem(layout, lane, wide_layout)))) : 0;
      const uint64_t mask = __ballot(lane_live > 0);
      if (!mask) return;
      const uint64_t before = (uint64_t(1) << lane) - 1;
      int end = __popcll(mask & before) + int(lane_live > 0);
      int total_row_tiles = __popcll(mask);
      if (__ballot(lane_live > 16)) {
        end = (lane_live + 15) / 16;
#pragma unroll
        for (int shift = 1; shift < 64; shift <<= 1) {
          int v = __shfl_up(end, shift, 64);
          if (lane >= shift) end += v;
        }
        total_row_tiles = __shfl(end, 63, 64);
      }
      const int n_blocks = (nt + kTileN - 1) / kTileN;
      const int total_tasks = total_row_tiles * n_blocks;
      for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        const int row_tile = task / n_blocks;
        const int n_blk = task % n_blocks;
        const uint64_t owners = __ballot(row_tile < end);
        const int e = __ffsll(static_cast<unsigned long long>(owners)) - 1;
        const int live = __shfl(lane_live, e, 64);
        const int first_tile = __shfl(end, e, 64) - (live + 15) / 16;
        const int m_off = (row_tile - first_tile) * 16;
        run_tile(e, int64_t(e) * capacity + m_off, live - m_off, n_blk * kTileN);
        if (task + gridDim.x < total_tasks) __syncthreads();
      }
      return;
    }
  }

  const int n_tile_base = blockIdx.x * kTileN;
  if (n_tile_base >= nt) return;
  int expert = blockIdx.z;
  int64_t first = 0, live = rows;
  if constexpr (kMode == 1) {
    const int capacity = rows / experts;
    first = int64_t(expert) * capacity;
    live = min(int64_t(capacity), max(int64_t(0), read_layout_elem(layout, expert, wide_layout)));
  } else if constexpr (kMode == 2) {
    first = max(int64_t(0), min(int64_t(rows), read_layout_elem(layout, expert, wide_layout)));
    live = min(int64_t(rows), max(first, read_layout_elem(layout, expert + 1, wide_layout))) - first;
  } else if constexpr (kMode == 3) {
    first = int64_t(blockIdx.y) * route_block;
    live = min(int64_t(route_block), min(int64_t(sorted_capacity), int64_t(*num_padded)) - first);
    if (live <= 0) return;
    expert = expert_ids[blockIdx.y];
    if (expert < 0 || expert >= experts) return;
  }
  for (int64_t m = (kMode == 3 ? 0 : int64_t(blockIdx.y) * 16); m < live; m += (kMode == 3 ? 16 : int64_t(gridDim.y) * 16)) {
    run_tile(expert, first + m, int(live - m), n_tile_base);
    if (m + (kMode == 3 ? 16 : int64_t(gridDim.y) * 16) < live) __syncthreads();
  }
}

// ============================================================================
// 3. Schedule B: 100% Zero-Spill LDS + 2x2 Wave Register-Tiled MXFP8 GEMM
//    Tiles: (32x64, <=139 VGPRs, 6.4KB LDS) & (64x128, <=231 VGPRs, 12.9KB LDS)
//    Full compile-time unroll keeps all accumulators strictly in VGPRs (0 B spill).
// ============================================================================
template <
    class Out,
    int kMode,
    int kTilesM,
    int kTilesN,
    int kGroupsK>
__global__ __launch_bounds__(256) void mxfp8_tiled_gemm_kernel(
    const uint8_t* __restrict__ input,
    const I32x2* __restrict__ weight_panel,
    const uint8_t* __restrict__ weight_scale,
    const float* __restrict__ weight_scale_2,
    const float* __restrict__ bias,
    const uint8_t* __restrict__ input_scale,
    const float* __restrict__ input_scale_2,
    Out* __restrict__ output,
    const void* __restrict__ layout,
    const int* __restrict__ sorted_ids,
    const int* __restrict__ expert_ids,
    const int* __restrict__ num_padded,
    int rows,
    int n,
    int k,
    int experts,
    int top_k,
    int route_block,
    int sorted_capacity,
    int ws2_width,
    int as_rows,
    int as2_rows,
    bool m_major,
    bool wide_layout,
    bool packed_ws) {
  constexpr int kWarpsM = 2;
  constexpr int kWarpsN = 2;
  constexpr int kThreads = 256;
  constexpr int kBlockTilesM = kWarpsM * kTilesM;  // 2 or 4 (BLOCK_M = 32 or 64)
  constexpr int kBlockTilesN = kWarpsN * kTilesN;  // 4 or 8 (BLOCK_N = 64 or 128)
  constexpr int kBlockM = kBlockTilesM * 16;

  __shared__ I32x2 a_lds[kGroupsK][kBlockTilesM][64];
  __shared__ I32x2 b_lds[kGroupsK][kBlockTilesN][64];
  __shared__ uint8_t as_lds[kGroupsK][kBlockM];
  __shared__ uint32_t bs_lds[kGroupsK][kBlockTilesN][4];
  __shared__ int in_row_lds[kBlockM];

  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid / 64);
  const int lane = tid % 64;
  const int r = lane % 16;
  const int g = lane / 16;
  const int wave_m = wave / kWarpsN;
  const int wave_n = wave % kWarpsN;
  const int nt = n / 16;
  const int kt = k / 32;

  int cta_n_idx = blockIdx.x;
  int cta_m_idx = blockIdx.y;
  int expert = blockIdx.z;

  if constexpr (kMode == 0) {
    const int grid_n = (nt + kBlockTilesN - 1) / kBlockTilesN;
    const int grid_m = (rows + kBlockM - 1) / kBlockM;
    constexpr int kGroupM = 8;
    if (grid_m > 1 && grid_n > 1) {
      const int pid = int(blockIdx.y) * grid_n + int(blockIdx.x);
      const int num_pid_in_group = kGroupM * grid_n;
      const int group_id = pid / num_pid_in_group;
      const int first_pid_m = group_id * kGroupM;
      const int group_size_m = min(grid_m - first_pid_m, kGroupM);
      cta_m_idx = first_pid_m + (pid % group_size_m);
      cta_n_idx = (pid % num_pid_in_group) / group_size_m;
    }
  }

  const int n_tile_cta = cta_n_idx * kBlockTilesN;
  if (n_tile_cta >= nt) return;

  int64_t first = 0, live = rows;
  if constexpr (kMode == 1) {
    const int capacity = rows / experts;
    first = int64_t(expert) * capacity;
    live = min(int64_t(capacity), max(int64_t(0), read_layout_elem(layout, expert, wide_layout)));
  } else if constexpr (kMode == 2) {
    first = max(int64_t(0), min(int64_t(rows), read_layout_elem(layout, expert, wide_layout)));
    live = min(int64_t(rows), max(first, read_layout_elem(layout, expert + 1, wide_layout))) - first;
  } else if constexpr (kMode == 3) {
    first = int64_t(cta_m_idx) * route_block;
    live = min(int64_t(route_block), min(int64_t(sorted_capacity), int64_t(*num_padded)) - first);
    if (live <= 0) return;
    expert = expert_ids[cta_m_idx];
    if (expert < 0 || expert >= experts) return;
  }
  if (live <= 0) return;

  const I32x2* w_expert = weight_panel + int64_t(expert) * nt * kt * 64;
  const uint8_t* ws_expert = weight_scale + int64_t(expert) * n * kt;

  const int64_t m_start = (kMode == 3) ? 0 : int64_t(cta_m_idx) * kBlockM;
  const int64_t m_stride = (kMode == 3) ? kBlockM : int64_t(gridDim.y) * kBlockM;

  constexpr int kTotalAFrags = kGroupsK * kBlockTilesM * 64;
  constexpr int kTotalBFrags = kGroupsK * kBlockTilesN * 64;
  constexpr int kTotalAScales = kGroupsK * kBlockM;
  constexpr int kTotalBScaleWords = kGroupsK * kBlockTilesN * 4;

  constexpr int kAIters = (kTotalAFrags + kThreads - 1) / kThreads;
  constexpr int kBIters = (kTotalBFrags + kThreads - 1) / kThreads;
  constexpr int kASIters = (kTotalAScales + kThreads - 1) / kThreads;
  constexpr int kBSIters = (kTotalBScaleWords + kThreads - 1) / kThreads;

  for (int64_t m_base = m_start; m_base < live; m_base += m_stride) {
    const int live_in_cta = int(min(int64_t(kBlockM), live - m_base));

    if (tid < kBlockM) {
      int resolved = -1;
      if (tid < live_in_cta) {
        int64_t out_r = first + m_base + tid;
        if constexpr (kMode == 3) {
          out_r = sorted_ids[out_r];
          if (out_r >= 0 && out_r < int64_t(rows) * top_k) {
            resolved = int(out_r / top_k);
          }
        } else {
          resolved = int(out_r);
        }
      }
      in_row_lds[tid] = resolved;
    }
    __syncthreads();

    I32x2 pre_a[kAIters];
    I32x2 pre_b[kBIters];
    uint8_t pre_as[kASIters];
    uint32_t pre_bs[kBSIters];

    auto prefetch_global = [&](int kg_base) {
#pragma unroll
      for (int it = 0; it < kAIters; ++it) {
        const int idx = tid + it * kThreads;
        I32x2 val{};
        if (idx < kTotalAFrags) {
          const int a_lane = idx & 63;
          const int tmp = idx >> 6;
          const int mt = tmp % kBlockTilesM;
          const int kg = kg_base + (tmp / kBlockTilesM);
          const int in_r = in_row_lds[mt * 16 + (a_lane & 15)];
          if (in_r >= 0 && kg < kt) {
            __builtin_memcpy(&val, input + int64_t(in_r) * k + kg * 32 + (a_lane >> 4) * 8, sizeof(val));
          }
        }
        pre_a[it] = val;
      }

#pragma unroll
      for (int it = 0; it < kBIters; ++it) {
        const int idx = tid + it * kThreads;
        I32x2 val{};
        if (idx < kTotalBFrags) {
          const int b_lane = idx & 63;
          const int tmp = idx >> 6;
          const int nt_global = n_tile_cta + (tmp % kBlockTilesN);
          const int kg = kg_base + (tmp / kBlockTilesN);
          if (nt_global < nt && kg < kt) {
            val = w_expert[(int64_t(nt_global) * kt + kg) * 64 + b_lane];
          }
        }
        pre_b[it] = val;
      }

#pragma unroll
      for (int it = 0; it < kASIters; ++it) {
        const int idx = tid + it * kThreads;
        uint8_t code = 119u;
        if (idx < kTotalAScales) {
          const int in_r = in_row_lds[idx % kBlockM];
          const int kg = kg_base + (idx / kBlockM);
          if (in_r >= 0 && kg < kt) {
            const int64_t as_r = (as_rows == 1) ? 0 : in_r;
            code = load_e8m0_input_scale_code(input_scale, as_r, rows, kg, kt, m_major);
          }
        }
        pre_as[it] = code;
      }

#pragma unroll
      for (int it = 0; it < kBSIters; ++it) {
        const int idx = tid + it * kThreads;
        uint32_t packed = 0x77777777u;
        if (idx < kTotalBScaleWords) {
          const int g_sub = idx & 3;
          const int tmp = idx >> 2;
          const int nt_global = n_tile_cta + (tmp % kBlockTilesN);
          const int kg = kg_base + (tmp / kBlockTilesN);
          if (nt_global < nt && kg < kt) {
            packed = load_weight_scale_pack4(ws_expert, nt_global, kg, kt, g_sub, packed_ws);
          }
        }
        pre_bs[it] = packed;
      }
    };

    auto commit_lds = [&]() {
#pragma unroll
      for (int it = 0; it < kAIters; ++it) {
        const int idx = tid + it * kThreads;
        if (idx < kTotalAFrags) {
          const int tmp = idx >> 6;
          a_lds[tmp / kBlockTilesM][tmp % kBlockTilesM][idx & 63] = pre_a[it];
        }
      }
#pragma unroll
      for (int it = 0; it < kBIters; ++it) {
        const int idx = tid + it * kThreads;
        if (idx < kTotalBFrags) {
          const int tmp = idx >> 6;
          b_lds[tmp / kBlockTilesN][tmp % kBlockTilesN][idx & 63] = pre_b[it];
        }
      }
#pragma unroll
      for (int it = 0; it < kASIters; ++it) {
        const int idx = tid + it * kThreads;
        if (idx < kTotalAScales) {
          as_lds[idx / kBlockM][idx % kBlockM] = pre_as[it];
        }
      }
#pragma unroll
      for (int it = 0; it < kBSIters; ++it) {
        const int idx = tid + it * kThreads;
        if (idx < kTotalBScaleWords) {
          const int tmp = idx >> 2;
          bs_lds[tmp / kBlockTilesN][tmp % kBlockTilesN][idx & 3] = pre_bs[it];
        }
      }
    };

    F32x4 sum[kTilesM][kTilesN] = {};
    const int num_stages = (kt + kGroupsK - 1) / kGroupsK;

    prefetch_global(0);
    commit_lds();
    __syncthreads();

    for (int st = 0; st < num_stages; ++st) {
      if (st + 1 < num_stages) {
        prefetch_global((st + 1) * kGroupsK);
      }
      sched_barrier();

#pragma unroll
      for (int kg_sub = 0; kg_sub < kGroupsK; ++kg_sub) {
        if (st * kGroupsK + kg_sub < kt) {
          float sa_arr[kTilesM];
#pragma unroll
          for (int mi = 0; mi < kTilesM; ++mi) {
            const int mt = wave_m * kTilesM + mi;
            sa_arr[mi] = decode_mxfp8_scale(as_lds[kg_sub][mt * 16 + r]);
          }

#if defined(__gfx938__)
          I32x2 a_reg[kTilesM];
#pragma unroll
          for (int mi = 0; mi < kTilesM; ++mi) {
            a_reg[mi] = a_lds[kg_sub][wave_m * kTilesM + mi][lane];
          }
#pragma unroll
          for (int ni = 0; ni < kTilesN; ++ni) {
            const int nt_local = wave_n * kTilesN + ni;
            const I32x2 b_reg = b_lds[kg_sub][nt_local][lane];
            const uint32_t sb4 = bs_lds[kg_sub][nt_local][g];
            const float sb0 = decode_mxfp8_scale(sb4 & 0xffu);
            const float sb1 = decode_mxfp8_scale((sb4 >> 8) & 0xffu);
            const float sb2 = decode_mxfp8_scale((sb4 >> 16) & 0xffu);
            const float sb3 = decode_mxfp8_scale(sb4 >> 24);
#pragma unroll
            for (int mi = 0; mi < kTilesM; ++mi) {
              F32x4 partial = mmac_fp8<false, false>(a_reg[mi], b_reg, F32x4{});
              sum[mi][ni][0] += (partial[0] * sa_arr[mi]) * sb0;
              sum[mi][ni][1] += (partial[1] * sa_arr[mi]) * sb1;
              sum[mi][ni][2] += (partial[2] * sa_arr[mi]) * sb2;
              sum[mi][ni][3] += (partial[3] * sa_arr[mi]) * sb3;
            }
          }
#else
          F16x4 a0[kTilesM], a1[kTilesM];
#pragma unroll
          for (int mi = 0; mi < kTilesM; ++mi) {
            const I32x2 raw = a_lds[kg_sub][wave_m * kTilesM + mi][lane];
            a0[mi] = unpack_fp8x4_f16<false>(static_cast<uint32_t>(raw[0]));
            a1[mi] = unpack_fp8x4_f16<false>(static_cast<uint32_t>(raw[1]));
          }
#pragma unroll
          for (int ni = 0; ni < kTilesN; ++ni) {
            const int nt_local = wave_n * kTilesN + ni;
            const I32x2 raw_b = b_lds[kg_sub][nt_local][lane];
            const F16x4 b0 = unpack_fp8x4_f16<false>(static_cast<uint32_t>(raw_b[0]));
            const F16x4 b1 = unpack_fp8x4_f16<false>(static_cast<uint32_t>(raw_b[1]));
            const uint32_t sb4 = bs_lds[kg_sub][nt_local][g];
            const float sb0 = decode_mxfp8_scale(sb4 & 0xffu);
            const float sb1 = decode_mxfp8_scale((sb4 >> 8) & 0xffu);
            const float sb2 = decode_mxfp8_scale((sb4 >> 16) & 0xffu);
            const float sb3 = decode_mxfp8_scale(sb4 >> 24);
#pragma unroll
            for (int mi = 0; mi < kTilesM; ++mi) {
              F32x4 partial = mmac_f16<false>(a0[mi], b0, F32x4{});
              partial = mmac_f16<false>(a1[mi], b1, partial);
              sum[mi][ni][0] += (partial[0] * sa_arr[mi]) * sb0;
              sum[mi][ni][1] += (partial[1] * sa_arr[mi]) * sb1;
              sum[mi][ni][2] += (partial[2] * sa_arr[mi]) * sb2;
              sum[mi][ni][3] += (partial[3] * sa_arr[mi]) * sb3;
            }
          }
#endif
        }
        sched_barrier();
      }
      if (st + 1 < num_stages) {
        __syncthreads();
        commit_lds();
        __syncthreads();
      }
    }

    // Epilogue: apply optional secondary scales & bias and store valid rows/columns.
#pragma unroll
    for (int mi = 0; mi < kTilesM; ++mi) {
      const int row_local = (wave_m * kTilesM + mi) * 16 + r;
      if (row_local < live_in_cta) {
        int64_t out_row = first + m_base + row_local;
        bool valid = true;
        int64_t in_row = out_row;
        if constexpr (kMode == 3) {
          out_row = sorted_ids[out_row];
          valid = out_row >= 0 && out_row < int64_t(rows) * top_k;
          in_row = valid ? (out_row / top_k) : 0;
        }
        if (valid) {
          const float s_in2 = input_scale_2 ? input_scale_2[as2_rows == 1 ? 0 : in_row] : 1.0f;
#pragma unroll
          for (int ni = 0; ni < kTilesN; ++ni) {
            const int nt_global = n_tile_cta + wave_n * kTilesN + ni;
            if (nt_global < nt) {
#pragma unroll
              for (int t = 0; t < 4; ++t) {
                const int col = nt_global * 16 + g + 4 * t;
                float val = sum[mi][ni][t];
                if (input_scale_2) val *= s_in2;
                if (weight_scale_2) val *= weight_scale_2[int64_t(expert) * ws2_width + (ws2_width == 1 ? 0 : col)];
                if (bias) val += bias[int64_t(expert) * n + col];
                store_output_elem(output + out_row * n + col, val);
              }
            }
          }
        }
      }
    }
    if (m_base + m_stride < live) __syncthreads();
  }
}

// ============================================================================
// Host C ABI Dispatchers for JIT / Precompiled HCU Library ("mxfp8")
// ============================================================================
template <class InType, class Count>
int launch_quant_mxfp8(
    const void* input, void* output, void* scale_out, const void* counts,
    int rows, int k, int capacity, int masked, int m_major, int zero_invalid, hipStream_t stream) {
  dim3 grid((k + 511) / 512, (rows + 3) / 4);
  auto kernel = masked
      ? quantize_mxfp8_group32_kernel<InType, Count, true>
      : quantize_mxfp8_group32_kernel<InType, Count, false>;
  kernel<<<grid, 256, 0, stream>>>(
      static_cast<const InType*>(input),
      static_cast<uint8_t*>(output),
      static_cast<uint8_t*>(scale_out),
      static_cast<const Count*>(counts),
      rows, k, capacity, bool(m_major), bool(zero_invalid));
  return hipGetLastError();
}

template <class Out, int kMode>
int dispatch_mxfp8_mode(
    const uint8_t* a, const I32x2* w, const uint8_t* ws, const float* ws2, const float* bias,
    const uint8_t* as, const float* as2, Out* out, const void* layout,
    const int* sorted, const int* ids, const int* padded,
    int rows, int n, int k, int experts, int top_k, int route_block, int sorted_capacity,
    int ws2_width, int as_rows, int as2_rows, bool m_major, bool wide, bool packed_ws,
    int valid_m, int cus, hipStream_t stream) {
  const int nt = n / 16;
  const int kt = k / 32;
  const int eff_m = valid_m > 0 ? valid_m : rows;

  const int m_tiles16 = (rows + 15) / 16;
  const int tiled32x64_ctas = ((nt + 3) / 4) * ((rows + 31) / 32);
  const bool use_splitk_dense =
      (kMode == 0 && kt >= 4 && (eff_m <= 32 || (eff_m <= 64 && tiled32x64_ctas < 2 * cus)));
  const int capacity = (kMode == 1 && experts > 0) ? (rows / experts) : rows;
  const bool use_splitk_masked =
      (kMode == 1 && experts <= 64 && kt >= 4 && (capacity <= 16 || (valid_m > 0 && valid_m <= experts * 16)));

  if (use_splitk_dense || use_splitk_masked) {
    auto launch_splitk = [&](auto tile_n_tag, auto splits_tag) {
      constexpr int kTN = decltype(tile_n_tag)::value;
      constexpr int kSP = decltype(splits_tag)::value;
      dim3 grid = (kMode == 1)
          ? dim3(min((kTN == 1 ? 12 : 8) * cus, max(1, experts) * ((nt + kTN - 1) / kTN)))
          : dim3((nt + kTN - 1) / kTN, m_tiles16, 1);
      mxfp8_splitk_gemm_kernel<Out, kMode, kTN, kSP><<<grid, kSP * 64, 0, stream>>>(
          a, w, ws, ws2, bias, as, as2, out, layout, sorted, ids, padded,
          rows, n, k, experts, top_k, route_block, sorted_capacity,
          ws2_width, as_rows, as2_rows, m_major, wide, packed_ws);
    };

    using S4 = std::integral_constant<int, 4>;
    using S8 = std::integral_constant<int, 8>;

    if constexpr (kMode == 1) {
      if (nt >= cus && (nt % 2 == 0)) {
        launch_splitk(std::integral_constant<int, 2>{}, S4{});
      } else {
        launch_splitk(std::integral_constant<int, 1>{}, S4{});
      }
    } else {
      if (m_tiles16 == 1 && kt >= 16 && nt <= 4 * cus) {
        launch_splitk(std::integral_constant<int, 1>{}, S8{});
      } else if ((nt % 2 == 0) && m_tiles16 * (nt / 2) >= 2 * cus) {
        launch_splitk(std::integral_constant<int, 2>{}, S4{});
      } else {
        launch_splitk(std::integral_constant<int, 1>{}, S4{});
      }
    }
    return hipGetLastError();
  }

  const bool even_kt = (kt % 2 == 0);
  auto launch_tiled = [&](auto tm_tag, auto tn_tag, auto gk_tag) {
    constexpr int TM = decltype(tm_tag)::value;
    constexpr int TN = decltype(tn_tag)::value;
    constexpr int GK = decltype(gk_tag)::value;
    constexpr int BM = 2 * TM * 16;
    constexpr int BN_TILES = 2 * TN;
    const int grid_x = (nt + BN_TILES - 1) / BN_TILES;
    int grid_y = 1;
    int grid_z = 1;
    if constexpr (kMode == 0) {
      grid_y = (rows + BM - 1) / BM;
    } else if constexpr (kMode == 1 || kMode == 2) {
      const int avg_m = max(1, eff_m / max(1, experts));
      grid_y = min(1024, max(1, (avg_m + BM - 1) / BM));
      grid_z = experts;
    }
    mxfp8_tiled_gemm_kernel<Out, kMode, TM, TN, GK><<<dim3(grid_x, grid_y, grid_z), 256, 0, stream>>>(
        a, w, ws, ws2, bias, as, as2, out, layout, sorted, ids, padded,
        rows, n, k, experts, top_k, route_block, sorted_capacity,
        ws2_width, as_rows, as2_rows, m_major, wide, packed_ws);
  };

  using T1 = std::integral_constant<int, 1>;
  using T2 = std::integral_constant<int, 2>;
  using T4 = std::integral_constant<int, 4>;

  const int per_expert_m = (kMode == 0) ? eff_m : max(1, eff_m / max(1, experts));
  const int mult_z = (kMode == 0) ? 1 : max(1, experts);
  const int ctas_64x128 = ((nt + 7) / 8) * ((per_expert_m + 63) / 64) * mult_z;

  if (per_expert_m >= 64 && ctas_64x128 >= 2 * cus) {
    if (even_kt) launch_tiled(T2{}, T4{}, T2{});
    else launch_tiled(T2{}, T4{}, T1{});
  } else {
    if (even_kt) launch_tiled(T1{}, T2{}, T2{});
    else launch_tiled(T1{}, T2{}, T1{});
  }
  return hipGetLastError();
}

template <class Out>
int dispatch_mxfp8_routes(
    const uint8_t* a, const I32x2* w, const uint8_t* ws, const float* ws2, const float* bias,
    const uint8_t* as, const float* as2, Out* out, const void* layout,
    const int* sorted, const int* ids, const int* padded,
    int mode, int rows, int n, int k, int experts, int top_k, int route_block, int sorted_capacity,
    int ws2_width, int as_rows, int as2_rows, bool m_major, bool wide, bool packed_ws,
    int valid_m, int cus, int indexed_blocks, hipStream_t stream) {
  switch (mode) {
    case 0:
      return dispatch_mxfp8_mode<Out, 0>(
          a, w, ws, ws2, bias, as, as2, out, layout, sorted, ids, padded,
          rows, n, k, experts, top_k, route_block, sorted_capacity,
          ws2_width, as_rows, as2_rows, m_major, wide, packed_ws, valid_m, cus, stream);
    case 1:
      return dispatch_mxfp8_mode<Out, 1>(
          a, w, ws, ws2, bias, as, as2, out, layout, sorted, ids, padded,
          rows, n, k, experts, top_k, route_block, sorted_capacity,
          ws2_width, as_rows, as2_rows, m_major, wide, packed_ws, valid_m, cus, stream);
    case 2:
      return dispatch_mxfp8_mode<Out, 2>(
          a, w, ws, ws2, bias, as, as2, out, layout, sorted, ids, padded,
          rows, n, k, experts, top_k, route_block, sorted_capacity,
          ws2_width, as_rows, as2_rows, m_major, wide, packed_ws, valid_m, cus, stream);
    case 3: {
      const int nt = n / 16;
      const int kt = k / 32;
      const bool even_kt = (kt % 2 == 0);
      if (route_block <= 32 || (((nt + 7) / 8) * indexed_blocks < 2 * cus)) {
        dim3 grid((nt + 3) / 4, indexed_blocks, 1);
        if (even_kt)
          mxfp8_tiled_gemm_kernel<Out, 3, 1, 2, 2><<<grid, 256, 0, stream>>>(
              a, w, ws, ws2, bias, as, as2, out, layout, sorted, ids, padded,
              rows, n, k, experts, top_k, route_block, sorted_capacity,
              ws2_width, as_rows, as2_rows, m_major, wide, packed_ws);
        else
          mxfp8_tiled_gemm_kernel<Out, 3, 1, 2, 1><<<grid, 256, 0, stream>>>(
              a, w, ws, ws2, bias, as, as2, out, layout, sorted, ids, padded,
              rows, n, k, experts, top_k, route_block, sorted_capacity,
              ws2_width, as_rows, as2_rows, m_major, wide, packed_ws);
      } else {
        dim3 grid((nt + 7) / 8, indexed_blocks, 1);
        if (even_kt)
          mxfp8_tiled_gemm_kernel<Out, 3, 2, 4, 2><<<grid, 256, 0, stream>>>(
              a, w, ws, ws2, bias, as, as2, out, layout, sorted, ids, padded,
              rows, n, k, experts, top_k, route_block, sorted_capacity,
              ws2_width, as_rows, as2_rows, m_major, wide, packed_ws);
        else
          mxfp8_tiled_gemm_kernel<Out, 3, 2, 4, 1><<<grid, 256, 0, stream>>>(
              a, w, ws, ws2, bias, as, as2, out, layout, sorted, ids, padded,
              rows, n, k, experts, top_k, route_block, sorted_capacity,
              ws2_width, as_rows, as2_rows, m_major, wide, packed_ws);
      }
      return hipGetLastError();
    }
    default:
      return hipErrorInvalidValue;
  }
}

} // namespace humming::hip

extern "C" int humming_quant_mxfp8(
    const void* input, void* output, void* scale_out, const void* counts,
    int rows, int k, int capacity, int fp16, int wide, int masked, int m_major, int zero_invalid,
    hipStream_t stream) {
  using namespace humming::hip;
  if (fp16) {
    auto fn = wide ? launch_quant_mxfp8<half, int64_t> : launch_quant_mxfp8<half, int32_t>;
    return fn(input, output, scale_out, counts, rows, k, capacity, masked, m_major, zero_invalid, stream);
  }
  auto fn = wide ? launch_quant_mxfp8<hip_bfloat16, int64_t> : launch_quant_mxfp8<hip_bfloat16, int32_t>;
  return fn(input, output, scale_out, counts, rows, k, capacity, masked, m_major, zero_invalid, stream);
}

extern "C" int humming_mxfp8_gemm(
    const void* a, const void* w, const void* ws, const void* ws2, const void* bias,
    const void* as, const void* as2, void* out, const void* layout,
    const void* sorted, const void* ids, const void* padded,
    int mode, int rows, int n, int k, int experts, int top_k, int route_block, int sorted_capacity,
    int ws2_width, int as_rows, int as2_rows, int m_major, int valid_m, int cus, int indexed_blocks,
    int fp16, int wide, int packed_ws, hipStream_t stream) {
  using namespace humming::hip;
  if (fp16) {
    return dispatch_mxfp8_routes<half>(
        static_cast<const uint8_t*>(a), static_cast<const I32x2*>(w), static_cast<const uint8_t*>(ws),
        static_cast<const float*>(ws2), static_cast<const float*>(bias), static_cast<const uint8_t*>(as),
        static_cast<const float*>(as2), static_cast<half*>(out), layout, static_cast<const int*>(sorted),
        static_cast<const int*>(ids), static_cast<const int*>(padded),
        mode, rows, n, k, experts, top_k, route_block, sorted_capacity,
        ws2_width, as_rows, as2_rows, bool(m_major), bool(wide), bool(packed_ws),
        valid_m, cus, indexed_blocks, stream);
  }
  return dispatch_mxfp8_routes<hip_bfloat16>(
      static_cast<const uint8_t*>(a), static_cast<const I32x2*>(w), static_cast<const uint8_t*>(ws),
      static_cast<const float*>(ws2), static_cast<const float*>(bias), static_cast<const uint8_t*>(as),
      static_cast<const float*>(as2), static_cast<hip_bfloat16*>(out), layout, static_cast<const int*>(sorted),
      static_cast<const int*>(ids), static_cast<const int*>(padded),
      mode, rows, n, k, experts, top_k, route_block, sorted_capacity,
      ws2_width, as_rows, as2_rows, bool(m_major), bool(wide), bool(packed_ws),
      valid_m, cus, indexed_blocks, stream);
}

extern "C" int humming_static_smem(int* bytes) {
  if (bytes) *bytes = 12928;
  return 0;
}
