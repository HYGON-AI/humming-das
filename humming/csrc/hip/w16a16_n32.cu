// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include <humming/mma/hip/mmac.cuh>
#include <type_traits>

namespace humming::hip {

using N32Word = unsigned __attribute__((ext_vector_type(4)));
using U16x8 = unsigned short __attribute__((ext_vector_type(8)));

union W16Reg16 {
  N32Word u4;
  F16x4 half[2];
};

// ============================================================================
// Pure 16-bit MMAC Trait (BF16 x BF16 / FP16 x FP16 -> FP32)
//   Both gfx936 and gfx938 execute native 16x16x16 FP32-accumulating MMAC.
// ============================================================================
template <bool IS_BF16>
struct W16Fmt {
  using Acc = F32x4;
  static __device__ __forceinline__ Acc zero() { return {0.0f, 0.0f, 0.0f, 0.0f}; }
  static __device__ __forceinline__ Acc mma(F16x4 a, F16x4 b, Acc c) {
    return mmac_f16<IS_BF16>(a, b, c);
  }
};

// ============================================================================
// Buffer Resource Descriptors, Sync Helpers & Unified BF16/FP16/FP32 Epilogue
// ============================================================================
__device__ __forceinline__ N32Word w16_rsrc_a(const void* ptr, uint32_t size_bytes) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  return {
      uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(addr))),
      uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(addr >> 32))),
      uint32_t(__builtin_amdgcn_readfirstlane(size_bytes)),
      0x00020000u};
}

template <uint32_t B_FLAGS>
__device__ __forceinline__ N32Word w16_rsrc_b(const void* ptr) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  return {
      uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(addr))),
      uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(addr >> 32))) | B_FLAGS,
      0x80000000u,
      0x00020000u};
}

__device__ __forceinline__ void w16_sync_cta() {
  __builtin_amdgcn_sched_barrier(0);
  asm volatile("s_barrier" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
}

template <int REMAINING, bool BARRIER = false>
__device__ __forceinline__ void wait_w16_loads() {
  __builtin_amdgcn_sched_barrier(0);
  if constexpr (BARRIER) {
    asm volatile("s_waitcnt vmcnt(%0)\n\ts_barrier" ::"i"(REMAINING) : "memory");
  } else {
    asm volatile("s_waitcnt vmcnt(%0)" ::"i"(REMAINING) : "memory");
  }
  __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ uint32_t pack_bf16_pair_w16(float v0, float v1) {
#if defined(__gfx938__) && defined(__HIP_DEVICE_COMPILE__)
  return __builtin_bit_cast(uint32_t, __builtin_hcu_cvt_pk_bf16_f32(0, v0, 0, v1, false));
#else
  uint32_t u0 = __builtin_bit_cast(uint32_t, v0);
  uint32_t u1 = __builtin_bit_cast(uint32_t, v1);
  u0 += 0x7fffu + ((u0 >> 16) & 1u);
  u1 += 0x7fffu + ((u1 >> 16) & 1u);
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_amdgcn_perm(u1, u0, 0x07060302u);
#else
  return (u0 >> 16) | (u1 & 0xffff0000u);
#endif
#endif
}

__device__ __forceinline__ uint32_t pack_fp16_pair_w16(float v0, float v1) {
  __half h0 = __float2half(v0);
  __half h1 = __float2half(v1);
  uint16_t r0 = __builtin_bit_cast(uint16_t, h0);
  uint16_t r1 = __builtin_bit_cast(uint16_t, h1);
  return uint32_t(r0) | (uint32_t(r1) << 16);
}

// Unified wave-uniform epilogue store:
//   out_mode == 0 -> BF16 (16B store for 8 contiguous columns)
//   out_mode == 1 -> FP16 (16B store for 8 contiguous columns)
//   out_mode == 2 -> FP32 (two 16B stores = 32B for 8 contiguous columns, full FP32 precision)
__device__ __forceinline__ void store_w16_out8(
    F32x4 even, F32x4 odd, void* __restrict__ out_base, int64_t elem_offset, int out_mode) {
  const int mode = __builtin_amdgcn_readfirstlane(out_mode);
  if (mode == 2) {
    float* dst = static_cast<float*>(out_base) + elem_offset;
    F32x4 v0 = {even[0], odd[0], even[1], odd[1]};
    F32x4 v1 = {even[2], odd[2], even[3], odd[3]};
    if ((reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
      *reinterpret_cast<F32x4*>(dst) = v0;
      *reinterpret_cast<F32x4*>(dst + 4) = v1;
    } else {
      __builtin_memcpy(dst, &v0, 16);
      __builtin_memcpy(dst + 4, &v1, 16);
    }
    return;
  }
  N32Word packed;
  if (mode == 0) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      packed[j] = pack_bf16_pair_w16(even[j], odd[j]);
    }
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      packed[j] = pack_fp16_pair_w16(even[j], odd[j]);
    }
  }
  uint16_t* dst = static_cast<uint16_t*>(out_base) + elem_offset;
  if ((reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
    *reinterpret_cast<U16x8*>(dst) = __builtin_bit_cast(U16x8, packed);
  } else {
    __builtin_memcpy(dst, &packed, sizeof(packed));
  }
}

// ============================================================================
// 1. Lockstep K32-Interleaved N32 Weight Packing
//    Physical layout: [E, K/32, ceil(N/32), 2 (half_k=0,1), 64 (lane)] of N32Word (16B)
//    Each (K=32, N=32) tile is 2048 bytes (byte-isomorphic to W8A8 K=64 x N=32):
//      lane = 16*g + r (g in 0..3, r in 0..15)
//      col_even = t*32 + (r & 3)*8 + (r >> 2)*2, col_odd = col_even + 1
//      half_k=0 (+0..1023):    {col_even[8*g + 0..3], col_odd[8*g + 0..3]} (8B + 8B = 16B)
//      half_k=1 (+1024..2047): {col_even[8*g + 4..7], col_odd[8*g + 4..7]} (8B + 8B = 16B)
//    Pairs lockstep with 16B contiguous A loads at row*2*K + h*64 + g*16:
//      A.half[0] = K[8*g + 0..3], A.half[1] = K[8*g + 4..7]
//    Zero unpack ALU, zero scales, exact support for any N % 8 == 0 and K % 32 == 0.
// ============================================================================
__global__ __launch_bounds__(64)
void pack_w16a16_n32_kernel(
    const uint32_t* __restrict__ src,
    N32Word* __restrict__ dst,
    int n,
    int k,
    int e_offset) {
  const int t = int(blockIdx.x);
  const int h = int(blockIdx.y);
  const int e = e_offset + int(blockIdx.z);
  const int lane = int(threadIdx.x);
  const int r = lane & 15;
  const int g = lane >> 4;
  const int col = t * 32 + (r & 3) * 8 + (r >> 2) * 2;
  const int64_t wstride = k >> 1;  // 2 16-bit elements per uint32_t
  const int64_t idx0 = (int64_t(e) * n + col) * wstride + int64_t(h) * 16 + g * 4;
  const int64_t idx1 = idx0 + wstride;

  N32Word v0 = {}, v1 = {};
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    v0[j]     = col < n ? src[idx0 + j] : 0u;
    v1[j]     = col < n ? src[idx0 + 2 + j] : 0u;
    v0[j + 2] = col + 1 < n ? src[idx1 + j] : 0u;
    v1[j + 2] = col + 1 < n ? src[idx1 + 2 + j] : 0u;
  }

  const int64_t dst_base = ((int64_t(e) * (k >> 5) + h) * ((n + 31) >> 5) + t) * 128;
  dst[dst_base + lane] = v0;
  dst[dst_base + 64 + lane] = v1;
}

// ============================================================================
// 2. Layout, Swizzling & Tile Resolution Helpers (Arbitrary 1 <= E <= 65535)
//    LAY_MODE:
//      0: dense (E=1)
//      1: grouped_masked (counts[E], physical rows = E * capacity)
//      2: grouped_contiguous (offsets[E+1], total_rows)
//      4: grouped_strided (A[M, G, K], C[M, G, N], row_stride=G, group_stride=1)
//      5: batched BMM (A[B, M, K], C[B, M, N], row_stride=1, group_stride=M)
// ============================================================================
__device__ __forceinline__ int64_t read_layout_w16(const void* __restrict__ layout, int idx, int wide) {
  return wide ? static_cast<const int64_t*>(layout)[idx]
              : static_cast<int64_t>(static_cast<const int32_t*>(layout)[idx]);
}

__device__ __forceinline__ void swizzle_expert_tile_w16(
    int local_id, int e_tiles, int n_blocks, int group_n, int& m_tile, int& bx) {
  if (group_n <= 0) {
    m_tile = local_id / n_blocks;
    bx = local_id - m_tile * n_blocks;
  } else if (group_n == 1) {
    bx = local_id / e_tiles;
    m_tile = local_id - bx * e_tiles;
  } else {
    const int gspan = group_n * e_tiles;
    const int gid = local_id / gspan;
    const int in_g = local_id - gid * gspan;
    const int gcols = min(group_n, n_blocks - gid * group_n);
    m_tile = in_g / gcols;
    bx = gid * group_n + (in_g - m_tile * gcols);
  }
}

template <int BM, int SHIFT, int LAY_MODE>
__device__ __forceinline__ int slider_expert_span_w16(
    const void* __restrict__ layout, int wide, int rows_or_cap, int e, int& first_row, int& live_rows) {
  if constexpr (LAY_MODE == 0) {
    first_row = 0;
    live_rows = e == 0 ? rows_or_cap : 0;
  } else if constexpr (LAY_MODE == 1) {
    first_row = e * rows_or_cap;
    live_rows = int(max(int64_t{0}, min(int64_t(rows_or_cap), read_layout_w16(layout, e, wide))));
  } else {
    int64_t s64 = max(int64_t{0}, min(int64_t(rows_or_cap), read_layout_w16(layout, e, wide)));
    int64_t e64 = max(s64, min(int64_t(rows_or_cap), read_layout_w16(layout, e + 1, wide)));
    first_row = int(s64);
    live_rows = int(e64 - s64);
  }
  return live_rows > 0 ? ((live_rows + (BM - 1)) >> SHIFT) : 0;
}

template <int LAY_MODE>
__device__ __forceinline__ int slider_max_live_w16(
    const void* __restrict__ layout, int wide, int rows_or_cap, int experts) {
  if constexpr (LAY_MODE == 0) {
    return rows_or_cap;
  } else {
    const int lane = threadIdx.x & 63;
    int mx = 0;
    for (int e_base = 0; e_base < experts; e_base += 64) {
      const int e = e_base + lane;
      int dummy_first = 0, lv = 0;
      if (e < experts) {
        slider_expert_span_w16<16, 4, LAY_MODE>(layout, wide, rows_or_cap, e, dummy_first, lv);
      }
      mx = max(mx, lv);
    }
#pragma unroll
    for (int sh = 32; sh >= 1; sh >>= 1) mx = max(mx, __shfl_xor(mx, sh, 64));
    return __builtin_amdgcn_readfirstlane(mx);
  }
}

template <int BM, int SHIFT, int LAY_MODE>
__device__ __forceinline__ void resolve_task_swizzled_w16(
    const void* __restrict__ layout, int wide, int rows_or_cap, int experts, int n_blocks, int group_n,
    int task, int& expert, int& m_start, int& m_valid, int& bx, int& total_tasks) {
  if constexpr (LAY_MODE == 0) {
    const int e_tiles = (rows_or_cap + (BM - 1)) >> SHIFT;
    total_tasks = e_tiles * n_blocks;
    if (task >= total_tasks || rows_or_cap <= 0) {
      expert = -1;
      return;
    }
    int m_tile, hbx;
    swizzle_expert_tile_w16(task, e_tiles, n_blocks, group_n, m_tile, hbx);
    expert = 0;
    m_start = __builtin_amdgcn_readfirstlane(m_tile * BM);
    m_valid = __builtin_amdgcn_readfirstlane(min(BM, rows_or_cap - m_start));
    bx = __builtin_amdgcn_readfirstlane(hbx);
  } else if (experts <= 64) {
    const int lane = threadIdx.x & 63;
    int e_first = 0, e_live = 0, e_tiles = 0;
    if (lane < experts) {
      e_tiles = slider_expert_span_w16<BM, SHIFT, LAY_MODE>(layout, wide, rows_or_cap, lane, e_first, e_live);
    }
    const int ctas_e = e_tiles * n_blocks;
    int prefix = ctas_e;
#pragma unroll
    for (int sh = 1; sh < 64; sh <<= 1) {
      int up = __shfl_up(prefix, sh, 64);
      if (lane >= sh) prefix += up;
    }
    const int e_cta_start = prefix - ctas_e;
    const uint64_t mask = __ballot((lane < experts) && (ctas_e > 0) && (task >= e_cta_start) && (task < prefix));
    total_tasks = __builtin_amdgcn_readfirstlane(__shfl(prefix, 63, 64));
    if (mask != 0ULL) {
      const int src = __ffsll(static_cast<unsigned long long>(mask)) - 1;
      const int hit_first = __shfl(e_first, src, 64);
      const int hit_live = __shfl(e_live, src, 64);
      const int hit_tiles = __shfl(e_tiles, src, 64);
      const int local_id = task - __shfl(e_cta_start, src, 64);
      int m_tile, hbx;
      swizzle_expert_tile_w16(local_id, hit_tiles, n_blocks, group_n, m_tile, hbx);
      expert = __builtin_amdgcn_readfirstlane(src);
      m_start = __builtin_amdgcn_readfirstlane(
          LAY_MODE == 1 ? (src * rows_or_cap + m_tile * BM) : (hit_first + m_tile * BM));
      m_valid = __builtin_amdgcn_readfirstlane(min(BM, hit_live - m_tile * BM));
      bx = __builtin_amdgcn_readfirstlane(hbx);
    } else {
      expert = -1;
    }
  } else {
    const int lane = threadIdx.x & 63;
    int cum_prev = 0;
    int found_e = -1, found_start = 0, found_valid = 0, found_bx = 0;
    for (int e_base = 0; e_base < experts; e_base += 64) {
      const int e = e_base + lane;
      int e_first = 0, e_live = 0, e_tiles = 0;
      if (e < experts) {
        e_tiles = slider_expert_span_w16<BM, SHIFT, LAY_MODE>(layout, wide, rows_or_cap, e, e_first, e_live);
      }
      const int ctas_e = e_tiles * n_blocks;
      int prefix = ctas_e;
#pragma unroll
      for (int sh = 1; sh < 64; sh <<= 1) {
        int up = __shfl_up(prefix, sh, 64);
        if (lane >= sh) prefix += up;
      }
      const int e_cta_start = cum_prev + prefix - ctas_e;
      const int e_cta_end = cum_prev + prefix;
      const bool hit = (e < experts) && (ctas_e > 0) && (task >= e_cta_start) && (task < e_cta_end);
      const uint64_t mask = __ballot(hit);
      if (mask != 0ULL && found_e < 0) {
        const int src = __ffsll(static_cast<unsigned long long>(mask)) - 1;
        const int hit_e = e_base + src;
        const int hit_first = __shfl(e_first, src, 64);
        const int hit_live = __shfl(e_live, src, 64);
        const int hit_tiles = __shfl(e_tiles, src, 64);
        const int local_id = task - __shfl(e_cta_start, src, 64);
        int m_tile, hbx;
        swizzle_expert_tile_w16(local_id, hit_tiles, n_blocks, group_n, m_tile, hbx);
        found_e = hit_e;
        found_start = LAY_MODE == 1 ? (hit_e * rows_or_cap + m_tile * BM) : (hit_first + m_tile * BM);
        found_valid = min(BM, hit_live - m_tile * BM);
        found_bx = hbx;
      }
      cum_prev += __shfl(prefix, 63, 64);
    }
    total_tasks = __builtin_amdgcn_readfirstlane(cum_prev);
    expert = __builtin_amdgcn_readfirstlane(found_e);
    m_start = __builtin_amdgcn_readfirstlane(found_start);
    m_valid = __builtin_amdgcn_readfirstlane(found_valid);
    bx = __builtin_amdgcn_readfirstlane(found_bx);
  }
}

// ============================================================================
// 3. Shared LDS-A Readers (ds_read_b128, 64B/row K32 sub-panel) & B Loaders
// ============================================================================
template <int M_TILES, int BUF, int BUF_BYTES = M_TILES * 1024>
__device__ __forceinline__ void w16_read_a_lds(
    W16Reg16 (&a_reg)[M_TILES], uint32_t lds_base, int row, int cg) {
  const uint32_t off = lds_base + uint32_t(BUF * BUF_BYTES + row * 64 + ((cg ^ ((row >> 1) & 3)) * 16));
  if constexpr (M_TILES == 8) {
    asm volatile(
        "ds_read_b128 %0, %8 offset:0\n\t"
        "ds_read_b128 %1, %8 offset:1024\n\t"
        "ds_read_b128 %2, %8 offset:2048\n\t"
        "ds_read_b128 %3, %8 offset:3072\n\t"
        "ds_read_b128 %4, %8 offset:4096\n\t"
        "ds_read_b128 %5, %8 offset:5120\n\t"
        "ds_read_b128 %6, %8 offset:6144\n\t"
        "ds_read_b128 %7, %8 offset:7168\n"
        : "=&v"(a_reg[0].u4), "=&v"(a_reg[1].u4), "=&v"(a_reg[2].u4), "=&v"(a_reg[3].u4),
          "=&v"(a_reg[4].u4), "=&v"(a_reg[5].u4), "=&v"(a_reg[6].u4), "=&v"(a_reg[7].u4)
        : "v"(off) : "memory");
  } else if constexpr (M_TILES == 4) {
    asm volatile(
        "ds_read_b128 %0, %4 offset:0\n\t"
        "ds_read_b128 %1, %4 offset:1024\n\t"
        "ds_read_b128 %2, %4 offset:2048\n\t"
        "ds_read_b128 %3, %4 offset:3072\n"
        : "=&v"(a_reg[0].u4), "=&v"(a_reg[1].u4), "=&v"(a_reg[2].u4), "=&v"(a_reg[3].u4)
        : "v"(off) : "memory");
  } else if constexpr (M_TILES == 3) {
    asm volatile(
        "ds_read_b128 %0, %3 offset:0\n\t"
        "ds_read_b128 %1, %3 offset:1024\n\t"
        "ds_read_b128 %2, %3 offset:2048\n"
        : "=&v"(a_reg[0].u4), "=&v"(a_reg[1].u4), "=&v"(a_reg[2].u4)
        : "v"(off) : "memory");
  } else if constexpr (M_TILES == 2) {
    asm volatile(
        "ds_read_b128 %0, %2 offset:0\n\t"
        "ds_read_b128 %1, %2 offset:1024\n"
        : "=&v"(a_reg[0].u4), "=&v"(a_reg[1].u4)
        : "v"(off) : "memory");
  } else {
    asm volatile("ds_read_b128 %0, %1 offset:0\n" : "=&v"(a_reg[0].u4) : "v"(off) : "memory");
  }
  __builtin_amdgcn_sched_barrier(0);
}

template <int MI_PAIR, int SUB_HALF>
__device__ __forceinline__ void w16_read_a_lds_pair_off(
    W16Reg16 (&dst)[2], uint32_t cur_a_off) {
  static_assert(SUB_HALF == 0 || SUB_HALF == 1);
  if constexpr (SUB_HALF == 0) {
    if constexpr (MI_PAIR == 0) {
      asm volatile("ds_read_b128 %0, %2 offset:0\n\t"
                   "ds_read_b128 %1, %2 offset:1024\n"
                   : "=&v"(dst[0].u4), "=&v"(dst[1].u4) : "v"(cur_a_off) : "memory");
    } else if constexpr (MI_PAIR == 1) {
      asm volatile("ds_read_b128 %0, %2 offset:2048\n\t"
                   "ds_read_b128 %1, %2 offset:3072\n"
                   : "=&v"(dst[0].u4), "=&v"(dst[1].u4) : "v"(cur_a_off) : "memory");
    } else if constexpr (MI_PAIR == 2) {
      asm volatile("ds_read_b128 %0, %2 offset:4096\n\t"
                   "ds_read_b128 %1, %2 offset:5120\n"
                   : "=&v"(dst[0].u4), "=&v"(dst[1].u4) : "v"(cur_a_off) : "memory");
    } else {
      static_assert(MI_PAIR == 3);
      asm volatile("ds_read_b128 %0, %2 offset:6144\n\t"
                   "ds_read_b128 %1, %2 offset:7168\n"
                   : "=&v"(dst[0].u4), "=&v"(dst[1].u4) : "v"(cur_a_off) : "memory");
    }
  } else {
    if constexpr (MI_PAIR == 0) {
      asm volatile("ds_read_b128 %0, %2 offset:8192\n\t"
                   "ds_read_b128 %1, %2 offset:9216\n"
                   : "=&v"(dst[0].u4), "=&v"(dst[1].u4) : "v"(cur_a_off) : "memory");
    } else if constexpr (MI_PAIR == 1) {
      asm volatile("ds_read_b128 %0, %2 offset:10240\n\t"
                   "ds_read_b128 %1, %2 offset:11264\n"
                   : "=&v"(dst[0].u4), "=&v"(dst[1].u4) : "v"(cur_a_off) : "memory");
    } else if constexpr (MI_PAIR == 2) {
      asm volatile("ds_read_b128 %0, %2 offset:12288\n\t"
                   "ds_read_b128 %1, %2 offset:13312\n"
                   : "=&v"(dst[0].u4), "=&v"(dst[1].u4) : "v"(cur_a_off) : "memory");
    } else {
      static_assert(MI_PAIR == 3);
      asm volatile("ds_read_b128 %0, %2 offset:14336\n\t"
                   "ds_read_b128 %1, %2 offset:15360\n"
                   : "=&v"(dst[0].u4), "=&v"(dst[1].u4) : "v"(cur_a_off) : "memory");
    }
  }
  __builtin_amdgcn_sched_barrier(0);
}

template <int N_PER_WAVE>
__device__ __forceinline__ void w16_load_b(
    W16Reg16* dst, uint32_t b_lane, N32Word br, uint32_t soff) {
  if constexpr (N_PER_WAVE == 1) {
    asm volatile(
        "buffer_load_dwordx4 %0, %2, %3, %4 offen offset:0\n\t"
        "buffer_load_dwordx4 %1, %2, %3, %4 offen offset:1024\n"
        : "=&v"(dst[0].u4), "=&v"(dst[1].u4)
        : "v"(b_lane), "s"(br), "s"(soff)
        : "memory");
  } else {
    asm volatile(
        "buffer_load_dwordx4 %0, %4, %5, %6 offen offset:0\n\t"
        "buffer_load_dwordx4 %1, %4, %5, %6 offen offset:1024\n\t"
        "buffer_load_dwordx4 %2, %4, %5, %6 offen offset:2048\n\t"
        "buffer_load_dwordx4 %3, %4, %5, %6 offen offset:3072\n"
        : "=&v"(dst[0].u4), "=&v"(dst[1].u4), "=&v"(dst[2].u4), "=&v"(dst[3].u4)
        : "v"(b_lane), "s"(br), "s"(soff)
        : "memory");
  }
  __builtin_amdgcn_sched_barrier(0);
}

template <bool IS_BF16, int M_TILES, int N_PER_WAVE, int NG, int GRP, bool FIRST>
__device__ __forceinline__ void w16_mma_half(
    const W16Reg16 (&a_reg)[M_TILES],
    const W16Reg16& b_k0,
    const W16Reg16& b_k1,
    F32x4 (&acc)[M_TILES][2 * N_PER_WAVE]) {
  using Trait = W16Fmt<IS_BF16>;
  constexpr int HALF_M = (M_TILES + 1) / 2;
  constexpr int MI_START = GRP * HALF_M;
  constexpr int MI_END = (GRP + 1) * HALF_M < M_TILES ? (GRP + 1) * HALF_M : M_TILES;
  if constexpr (MI_START < MI_END) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
#pragma unroll
      for (int mi = MI_START; mi < MI_END; ++mi) {
        if constexpr (FIRST) {
          acc[mi][NG * 2 + p] = Trait::mma(a_reg[mi].half[0], b_k0.half[p], Trait::zero());
        } else {
          acc[mi][NG * 2 + p] = Trait::mma(a_reg[mi].half[0], b_k0.half[p], acc[mi][NG * 2 + p]);
        }
      }
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {
#pragma unroll
      for (int mi = MI_START; mi < MI_END; ++mi) {
        acc[mi][NG * 2 + p] = Trait::mma(a_reg[mi].half[1], b_k1.half[p], acc[mi][NG * 2 + p]);
      }
    }
  }
}

template <bool IS_BF16, int N_PER_WAVE, int MI_BASE, bool FIRST>
__device__ __forceinline__ void w16_mma_pair(
    const W16Reg16 (&a_pair)[2], const W16Reg16* r,
    F32x4 (&acc)[8][2 * N_PER_WAVE]) {
  using Trait = W16Fmt<IS_BF16>;
#pragma unroll
  for (int ng = 0; ng < N_PER_WAVE; ++ng) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
#pragma unroll
      for (int mi = MI_BASE; mi < MI_BASE + 2; ++mi) {
        if constexpr (FIRST) {
          acc[mi][ng * 2 + p] = Trait::mma(a_pair[mi - MI_BASE].half[0], r[ng * 2].half[p], Trait::zero());
        } else {
          acc[mi][ng * 2 + p] = Trait::mma(a_pair[mi - MI_BASE].half[0], r[ng * 2].half[p], acc[mi][ng * 2 + p]);
        }
      }
    }
  }
#pragma unroll
  for (int ng = 0; ng < N_PER_WAVE; ++ng) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
#pragma unroll
      for (int mi = MI_BASE; mi < MI_BASE + 2; ++mi) {
        acc[mi][ng * 2 + p] = Trait::mma(a_pair[mi - MI_BASE].half[1], r[ng * 2 + 1].half[p], acc[mi][ng * 2 + p]);
      }
    }
  }
}

// ============================================================================
// 4. Pipelined Decode / Small-M Engine (Dense, Batched 3D BMM, Grouped Strided)
//    - VGPR double-buffered BN=32/64 (W=1/2/4/8, single-barrier owner-wave reduction)
//    - LDS-A double-buffered BN=128/256 (W=4, 2-8 KiB LDS)
//    - Two-Stage deterministic FP32 Cross-CTA Split-K (S=2/4/7/8, zero atomics)
//    - Supports N % 8 == 0, K % 32 == 0, M >= 1 (multi-M-tile for T=4), BF16/FP16/FP32 output
//    - Safe for >2 GiB single-matrix weights (segmented buffer descriptor per 1.5 GiB)
// ============================================================================
template <int S>
__device__ __forceinline__ int64_t dense_partial_offset_w16(
    int group, int n32, int nt, int split, int col_group, int rows, int row) {
  return (((int64_t(group) * n32 + nt) * S + split) * 8 + col_group) * rows + row;
}

template <bool IS_BF16, int P, int W, int T, int C>
__device__ __forceinline__ void accumulate_dense_w16(
    const uint32_t (&a_offsets)[T], N32Word ar, const N32Word* __restrict__ b_base_ptr,
    int64_t n32, int nt, int lane, int h, int end, F32x4 (&acc)[T][C]) {
  static_assert(C >= 2 * P);
  if (h >= end) return;

  // Segment B buffer descriptor if total B stride exceeds 1.5 GiB (e.g. giant lm_head >2 GiB)
  const int64_t b_stride_words = n32 * 128;
  const int64_t b_stride_bytes = n32 * 2048;
  const int max_h_per_seg = max(1, int(0x60000000LL / max(int64_t(1), b_stride_bytes)));
  const uint32_t b_lane = uint32_t(lane * 16);

  int seg_start = h;
  while (seg_start < end) {
    const int seg_end = min(end, seg_start + max_h_per_seg);
    const N32Word br = w16_rsrc_b<0x00800000u>(b_base_ptr + int64_t(seg_start) * b_stride_words + int64_t(nt) * 128);
    const uint32_t b_stride_u32 = uint32_t(b_stride_bytes);

    auto load = [&](W16Reg16 (&av)[T], W16Reg16 (&bv)[2 * P], int hh) __attribute__((always_inline)) {
      const uint32_t soff = uint32_t(hh - seg_start) * b_stride_u32;
      w16_load_b<P>(bv, b_lane, br, soff);
#pragma unroll
      for (int mi = 0; mi < T; ++mi) {
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen"
                     : "=v"(av[mi].u4) : "v"(a_offsets[mi]), "s"(ar), "s"(uint32_t(hh * 64)) : "memory");
      }
      __builtin_amdgcn_sched_barrier(0);
    };

    auto mma = [&](W16Reg16 (&av)[T], W16Reg16 (&bv)[2 * P]) __attribute__((always_inline)) {
#pragma unroll
      for (int mi = 0; mi < T; ++mi) asm volatile("" : "+v"(av[mi].u4) :: "memory");
#pragma unroll
      for (int i = 0; i < 2 * P; ++i) asm volatile("" : "+v"(bv[i].u4) :: "memory");
#pragma unroll
      for (int half = 0; half < 2; ++half) {
#pragma unroll
        for (int panel = 0; panel < P; ++panel) {
#pragma unroll
          for (int parity = 0; parity < 2; ++parity) {
            const int index = 2 * panel + parity;
            const F16x4 weight = bv[2 * panel + half].half[parity];
#pragma unroll
            for (int mi = 0; mi < T; ++mi) {
              acc[mi][index] = W16Fmt<IS_BF16>::mma(av[mi].half[half], weight, acc[mi][index]);
            }
          }
        }
      }
#pragma unroll
      for (int mi = 0; mi < T; ++mi) {
#pragma unroll
        for (int i = 0; i < 2 * P; ++i) asm volatile("" :: "v"(acc[mi][i]));
      }
    };

    W16Reg16 a0[T], a1[T], b0[2 * P], b1[2 * P];
    int hh = seg_start;
    load(a0, b0, hh);
    wait_w16_loads<0>();
#pragma clang loop unroll(disable)
    for (; hh + 2 * W < seg_end; hh += 2 * W) {
      load(a1, b1, hh + W);
      mma(a0, b0);
      wait_w16_loads<0>();
      load(a0, b0, hh + 2 * W);
      mma(a1, b1);
      wait_w16_loads<0>();
    }
    if (hh + W < seg_end) {
      load(a1, b1, hh + W);
      mma(a0, b0);
      wait_w16_loads<0>();
      mma(a1, b1);
      hh += 2 * W;
    } else {
      mma(a0, b0);
      hh += W;
    }
    seg_start = hh;
  }
}

template <bool IS_BF16, int T, int P, int W, int S>
__global__ __launch_bounds__(64 * W)
void dense_w16_kernel(
    const uint16_t* __restrict__ a, const N32Word* __restrict__ b,
    void* __restrict__ output, F32x4* __restrict__ partials,
    int rows, int n, int k, int out_mode,
    int a_row_step, int64_t a_group_elems,
    int c_row_step, int64_t c_group_elems) {
  static_assert(T >= 1 && T <= 4 && (P == 1 || P == 2));
  static_assert(W == 1 || W == 2 || W == 4 || W == 8);
  static_assert(S == 1 || P == 1);
  const int nt = int(blockIdx.x) * P;
  const int m_tile = int(blockIdx.y) / S;
  const int split = int(blockIdx.y) - m_tile * S;
  const int group = int(blockIdx.z);
  const int m_base = m_tile * (T * 16);
  const int local_rows = min(T * 16, rows - m_base);
  if (local_rows <= 0) return;
  const int n32 = (n + 31) >> 5;
  const int chunks = k >> 5;
  const int begin = split * chunks / S;
  const int end = (split + 1) * chunks / S;
  const int wave = __builtin_amdgcn_readfirstlane(int(threadIdx.x) >> 6);
  const int lane = int(threadIdx.x) & 63;
  const int r = lane & 15;
  const int g = lane >> 4;

  const int k_bytes = k * 2;
  const int64_t row_stride_bytes = int64_t(a_row_step) * k_bytes;
  const uint8_t* a_grp = reinterpret_cast<const uint8_t*>(a + int64_t(group) * a_group_elems) +
                         int64_t(m_base) * row_stride_bytes;
  const N32Word* b_grp = b + int64_t(group) * chunks * n32 * 128;
  const uint32_t a_span_bytes = uint32_t(min(int64_t(0x7fffffffLL), int64_t(local_rows) * row_stride_bytes));
  const N32Word ar = w16_rsrc_a(a_grp, a_span_bytes);

  uint32_t a_offsets[T];
#pragma unroll
  for (int mi = 0; mi < T; ++mi) {
    a_offsets[mi] = uint32_t(int64_t(min(mi * 16 + r, local_rows - 1)) * row_stride_bytes + g * 16);
  }

  F32x4 acc[T][2 * P] = {};
  if (P == 2 && nt + 1 < n32) {
    accumulate_dense_w16<IS_BF16, P, W>(a_offsets, ar, b_grp, n32, nt, lane, begin + wave, end, acc);
  } else {
    accumulate_dense_w16<IS_BF16, 1, W>(a_offsets, ar, b_grp, n32, nt, lane, begin + wave, end, acc);
  }

  extern __shared__ F32x4 dense_partials_w16[];
  if constexpr (W > 1) {
#pragma unroll
    for (int mi = 0; mi < T; ++mi) {
      const int peer = (wave - mi) & (W - 1);
      if (peer != 0) {
        const int slot = mi * (W - 1) + peer - 1;
#pragma unroll
        for (int i = 0; i < 2 * P; ++i) {
          dense_partials_w16[(slot * 2 * P + i) * 64 + lane] = acc[mi][i];
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int mi = 0; mi < T; ++mi) {
    const int row = m_base + mi * 16 + r;
    if (wave != mi % W || row >= rows) continue;
#pragma unroll
    for (int panel = 0; panel < P; ++panel) {
      const int col = (nt + panel) * 32 + g * 8;
      if (col >= n) continue;
      F32x4 even = acc[mi][2 * panel];
      F32x4 odd = acc[mi][2 * panel + 1];
      if constexpr (W > 1) {
#pragma unroll
        for (int q = 0; q < W - 1; ++q) {
          const int slot = mi * (W - 1) + q;
          const int base = (slot * 2 * P + 2 * panel) * 64 + lane;
          even += dense_partials_w16[base];
          odd += dense_partials_w16[base + 64];
        }
      }
      if constexpr (S > 1) {
        const int64_t offset = dense_partial_offset_w16<S>(group, n32, nt, split, g, rows, row);
        partials[offset] = even;
        partials[offset + 4 * rows] = odd;
      } else {
        const int64_t elem_off = int64_t(group) * c_group_elems + int64_t(row) * c_row_step * n + col;
        store_w16_out8(even, odd, output, elem_off, out_mode);
      }
    }
  }
}

// Double-buffered LDS-A decode kernel: 4 waves share A in LDS (2..8 KiB),
// each wave owns P in {1, 2} N32 panels -> BN = 128 or BN = 256.
template <bool IS_BF16, int T, int P, int S>
__global__ __launch_bounds__(256)
void dense_bn_lds_w16_kernel(
    const uint16_t* __restrict__ a, const N32Word* __restrict__ b,
    void* __restrict__ output, F32x4* __restrict__ partials,
    int rows, int n, int k, int out_mode,
    int a_row_step, int64_t a_group_elems,
    int c_row_step, int64_t c_group_elems) {
  static_assert(T >= 1 && T <= 4 && (P == 1 || P == 2));
  static_assert(S == 1 || P == 1);
  extern __shared__ N32Word lds_a_w16[];
  const uint32_t lds0 = uint32_t(reinterpret_cast<uintptr_t>(lds_a_w16));
  const uint32_t lds1 = lds0 + T * 1024u;
  const int tid = int(threadIdx.x);
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int lane = tid & 63;
  const int r = lane & 15;
  const int g = lane >> 4;
  const int nt = (int(blockIdx.x) * 4 + wave) * P;
  const int m_tile = int(blockIdx.y) / S;
  const int split = int(blockIdx.y) - m_tile * S;
  const int group = int(blockIdx.z);
  const int m_base = m_tile * (T * 16);
  const int local_rows = min(T * 16, rows - m_base);
  if (local_rows <= 0) return;
  const int n32 = (n + 31) >> 5;
  const int chunks = k >> 5;
  const int begin = split * chunks / S;
  const int end = (split + 1) * chunks / S;

  const int k_bytes = k * 2;
  const int64_t row_stride_bytes = int64_t(a_row_step) * k_bytes;
  const uint8_t* a_grp = reinterpret_cast<const uint8_t*>(a + int64_t(group) * a_group_elems) +
                         int64_t(m_base) * row_stride_bytes;
  const N32Word* b_grp = b + int64_t(group) * chunks * n32 * 128;
  const uint32_t a_span_bytes = uint32_t(min(int64_t(0x7fffffffLL), int64_t(local_rows) * row_stride_bytes));
  const N32Word ar = w16_rsrc_a(a_grp, a_span_bytes);

  const int producer_row = tid >> 2;
  const int producer_group = (tid & 3) ^ ((producer_row >> 1) & 3);
  const uint32_t a_offset = uint32_t(int64_t(min(producer_row, local_rows - 1)) * row_stride_bytes + producer_group * 16);
  const int64_t b_stride_words = int64_t(n32) * 128;
  const int64_t b_stride_bytes = int64_t(n32) * 2048;
  const int max_h_per_seg = max(1, int(0x60000000LL / max(int64_t(1), b_stride_bytes)));
  F32x4 acc[T][2 * P] = {};

  auto mma = [&](uint32_t base, W16Reg16 (&bv)[2 * P]) __attribute__((always_inline)) {
    W16Reg16 av[T];
    w16_read_a_lds<T, 0>(av, base, r, g);
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int mi = 0; mi < T; ++mi) asm volatile("" : "+v"(av[mi].u4) :: "memory");
    w16_mma_half<IS_BF16, T, P, 0, 0, false>(av, bv[0], bv[1], acc);
    if constexpr (T > 1) {
      w16_mma_half<IS_BF16, T, P, 0, 1, false>(av, bv[0], bv[1], acc);
    }
    if constexpr (P == 2) {
      if (nt + 1 < n32) {
        w16_mma_half<IS_BF16, T, P, 1, 0, false>(av, bv[2], bv[3], acc);
        if constexpr (T > 1) {
          w16_mma_half<IS_BF16, T, P, 1, 1, false>(av, bv[2], bv[3], acc);
        }
      }
    }
#pragma unroll
    for (int mi = 0; mi < T; ++mi) {
#pragma unroll
      for (int i = 0; i < 2 * P; ++i) asm volatile("" :: "v"(acc[mi][i]));
    }
  };

  const int safe_nt = min(nt, n32 - 1);
  for (int seg_start = begin; seg_start < end; seg_start += max_h_per_seg) {
    const int seg_end = min(end, seg_start + max_h_per_seg);
    const N32Word br = w16_rsrc_b<0x00800000u>(
        b_grp + int64_t(seg_start) * b_stride_words + int64_t(safe_nt) * 128);
    const uint32_t b_stride_u32 = uint32_t(b_stride_bytes);

    auto stage = [&](int h, uint32_t next, W16Reg16 (&dst)[2 * P], uint32_t cur,
                     W16Reg16 (&src)[2 * P], bool first = false) __attribute__((always_inline)) {
      if (wave < T) {
        const uint32_t m0 = next + uint32_t(wave) * 1024u;
        asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                     : : "v"(a_offset), "s"(m0), "s"(ar), "s"(uint32_t(h * 64)) : "memory");
      }
      const uint32_t soff = uint32_t(h - seg_start) * b_stride_u32;
      if (nt + P <= n32) {
        w16_load_b<P>(dst, lane * 16, br, soff);
        if (!first) mma(cur, src);
        if constexpr (P == 2) {
          asm volatile("s_waitcnt vmcnt(0)" : "+v"(dst[0].u4), "+v"(dst[1].u4),
                       "+v"(dst[2].u4), "+v"(dst[3].u4) :: "memory");
        } else {
          asm volatile("s_waitcnt vmcnt(0)" : "+v"(dst[0].u4), "+v"(dst[1].u4) :: "memory");
        }
      } else if (P == 2 && nt < n32) {
        w16_load_b<1>(dst, lane * 16, br, soff);
        if (!first) mma(cur, src);
        asm volatile("s_waitcnt vmcnt(0)" : "+v"(dst[0].u4), "+v"(dst[1].u4) :: "memory");
      } else {
        wait_w16_loads<0>();
      }
      __syncthreads();
    };

    W16Reg16 b0[2 * P] = {}, b1[2 * P] = {};
    int h = seg_start;
    stage(h, lds0, b0, lds1, b1, true);
#pragma clang loop unroll(disable)
    for (; h + 2 < seg_end; h += 2) {
      stage(h + 1, lds1, b1, lds0, b0);
      stage(h + 2, lds0, b0, lds1, b1);
    }
    if (h + 1 < seg_end) {
      stage(h + 1, lds1, b1, lds0, b0);
      if (nt < n32) mma(lds1, b1);
    } else if (nt < n32) {
      mma(lds0, b0);
    }
    if (seg_end < end) __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < T; ++mi) {
    const int row = m_base + mi * 16 + r;
    if (row >= rows) continue;
#pragma unroll
    for (int panel = 0; panel < P; ++panel) {
      const int col = (nt + panel) * 32 + g * 8;
      if (col >= n) continue;
      if constexpr (S > 1) {
        const int64_t offset = dense_partial_offset_w16<S>(group, n32, nt, split, g, rows, row);
        partials[offset] = acc[mi][0];
        partials[offset + 4 * rows] = acc[mi][1];
      } else {
        const int64_t elem_off = int64_t(group) * c_group_elems + int64_t(row) * c_row_step * n + col;
        store_w16_out8(acc[mi][2 * panel], acc[mi][2 * panel + 1], output, elem_off, out_mode);
      }
    }
  }
}

template <int S>
__global__ __launch_bounds__(64)
void reduce_dense_w16_kernel(
    const F32x4* __restrict__ partials, void* __restrict__ output,
    int rows, int n, int out_mode, int c_row_step, int64_t c_group_elems) {
  const int nt = int(blockIdx.x);
  const int lane = int(threadIdx.x);
  const int row = int(blockIdx.y) * 16 + (lane & 15);
  const int group = int(blockIdx.z);
  const int g = lane >> 4;
  const int col = nt * 32 + g * 8;
  if (row >= rows || col >= n) return;
  const int n32 = (n + 31) >> 5;
  F32x4 even = {0.0f, 0.0f, 0.0f, 0.0f}, odd = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int split = 0; split < S; ++split) {
    const int64_t offset = dense_partial_offset_w16<S>(group, n32, nt, split, g, rows, row);
    even += partials[offset];
    odd += partials[offset + 4 * rows];
  }
  const int64_t elem_off = int64_t(group) * c_group_elems + int64_t(row) * c_row_step * n + col;
  store_w16_out8(even, odd, output, elem_off, out_mode);
}

// ============================================================================
// 5. Unified Prefill & MoE Tile Engines (BK=32 and BK=64)
//    - Supports M_TILES in {1, 2, 4, 8}, N_WAVES in {4, 8}, N_PER_WAVE in {1, 2}
//    - Tail-safe for ANY N % 8 == 0 (single-panel and two-panel tail clamping)
//    - Zero scales, zero unpack, ds_read_b128 double-buffered LDS-A
// ============================================================================
template <int N_PER_WAVE>
__device__ __forceinline__ void w16_load_b_pair(
    W16Reg16* dst, uint32_t b_lane, N32Word br, uint32_t soff0, uint32_t soff1) {
  if constexpr (N_PER_WAVE == 1) {
    (void)soff1;
    asm volatile(
        "buffer_load_dwordx4 %0, %2, %3, %4 offen offset:0\n\t"
        "buffer_load_dwordx4 %1, %2, %3, %4 offen offset:1024\n"
        : "=&v"(dst[0].u4), "=&v"(dst[1].u4)
        : "v"(b_lane), "s"(br), "s"(soff0)
        : "memory");
  } else {
    asm volatile(
        "buffer_load_dwordx4 %0, %4, %5, %6 offen offset:0\n\t"
        "buffer_load_dwordx4 %1, %4, %5, %6 offen offset:1024\n\t"
        "buffer_load_dwordx4 %2, %4, %5, %7 offen offset:0\n\t"
        "buffer_load_dwordx4 %3, %4, %5, %7 offen offset:1024\n"
        : "=&v"(dst[0].u4), "=&v"(dst[1].u4), "=&v"(dst[2].u4), "=&v"(dst[3].u4)
        : "v"(b_lane), "s"(br), "s"(soff0), "s"(soff1)
        : "memory");
  }
  __builtin_amdgcn_sched_barrier(0);
}

template <bool IS_BF16, int N_WAVES, int M_TILES, int N_PER_WAVE, int CUR, bool FIRST>
__device__ __forceinline__ void w16_k_step_bk32(
    int s, int stages, uint32_t next_b_soff0, uint32_t next_b_soff1,
    uint32_t lds_base, int wave, int row, int cg,
    uint32_t av0, uint32_t av1, N32Word ar,
    uint32_t b_lane, N32Word br,
    W16Reg16 (&a_reg)[M_TILES],
    W16Reg16 (&packed)[2][2 * N_PER_WAVE],
    F32x4 (&acc)[M_TILES][2 * N_PER_WAVE]) {
  constexpr int NXT = CUR ^ 1;
  constexpr int BUF_BYTES = M_TILES * 1024;
  constexpr int HALF_M = (M_TILES + 1) / 2;

  w16_read_a_lds<M_TILES, CUR, BUF_BYTES>(a_reg, lds_base, row, cg);
  W16Reg16* r = packed[CUR];
  W16Reg16* nxt = packed[NXT];
  if constexpr (N_PER_WAVE == 1) {
    asm volatile("" : "+v"(r[0].u4), "+v"(r[1].u4) :: "memory");
  } else {
    asm volatile("" : "+v"(r[0].u4), "+v"(r[1].u4), "+v"(r[2].u4), "+v"(r[3].u4) :: "memory");
  }
  __builtin_amdgcn_sched_barrier(0);

  if (s + 1 < stages) {
    const uint32_t soff_a = uint32_t((s + 1) * 64);
    const uint32_t buf_base = lds_base + uint32_t(NXT * BUF_BYTES);
    if constexpr (N_WAVES == 8) {
      if (wave < M_TILES) {
        const uint32_t m0 = buf_base + uint32_t(wave * 1024);
        asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                     : : "v"(av0), "s"(m0), "s"(ar), "s"(soff_a) : "memory");
      }
    } else {
      if (wave < M_TILES) {
        const uint32_t m0 = buf_base + uint32_t(wave * 1024);
        asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                     : : "v"(av0), "s"(m0), "s"(ar), "s"(soff_a) : "memory");
      }
      if constexpr (M_TILES > 4) {
        if (wave + 4 < M_TILES) {
          const uint32_t m0 = buf_base + uint32_t((wave + 4) * 1024);
          asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                       : : "v"(av1), "s"(m0), "s"(ar), "s"(soff_a) : "memory");
        }
      }
    }
    __builtin_amdgcn_sched_barrier(0);
    w16_load_b_pair<N_PER_WAVE>(nxt, b_lane, br, next_b_soff0, next_b_soff1);
  }

  asm volatile("s_waitcnt lgkmcnt(%0)\n" : : "n"(M_TILES - HALF_M) : "memory");
  __builtin_amdgcn_sched_barrier(0);
#pragma unroll
  for (int mi = 0; mi < HALF_M; ++mi) asm volatile("" : "+v"(a_reg[mi].u4) :: "memory");
  w16_mma_half<IS_BF16, M_TILES, N_PER_WAVE, 0, 0, FIRST>(a_reg, r[0], r[1], acc);
  if constexpr (M_TILES > 1) {
    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int mi = HALF_M; mi < M_TILES; ++mi) asm volatile("" : "+v"(a_reg[mi].u4) :: "memory");
    w16_mma_half<IS_BF16, M_TILES, N_PER_WAVE, 0, 1, FIRST>(a_reg, r[0], r[1], acc);
  }
  if constexpr (N_PER_WAVE == 2) {
    w16_mma_half<IS_BF16, M_TILES, N_PER_WAVE, 1, 0, FIRST>(a_reg, r[2], r[3], acc);
    if constexpr (M_TILES > 1) {
      w16_mma_half<IS_BF16, M_TILES, N_PER_WAVE, 1, 1, FIRST>(a_reg, r[2], r[3], acc);
    }
  }
#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
#pragma unroll
    for (int i = 0; i < 2 * N_PER_WAVE; ++i) asm volatile("" :: "v"(acc[mi][i]));
  }

  if (s + 1 < stages) {
    if constexpr (N_PER_WAVE == 1) {
      asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(nxt[0].u4), "+v"(nxt[1].u4) :: "memory");
    } else {
      asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(nxt[0].u4), "+v"(nxt[1].u4), "+v"(nxt[2].u4), "+v"(nxt[3].u4) :: "memory");
    }
    w16_sync_cta();
  }
}

template <bool IS_BF16, int N_WAVES, int M_TILES, int N_PER_WAVE, uint32_t B_FLAGS>
__device__ __forceinline__ void compute_w16_tile_bk32(
    const uint16_t* __restrict__ a_ptr, const N32Word* __restrict__ b_ptr,
    void* __restrict__ c_ptr, int expert, int m_start, int m_valid,
    int bx, int n, int k, int out_mode, uint8_t* smem,
    int a_row_step = 1, int64_t a_group_elems = 0,
    int c_row_step = 1, int64_t c_group_elems = 0) {
  constexpr int BUF_BYTES = M_TILES * 1024;
  constexpr int BN = N_WAVES * N_PER_WAVE * 32;
  const int tid = int(threadIdx.x);
  const int lane = tid & 63;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int row = lane & 15;
  const int cg = lane >> 4;
  const uint32_t lds_base = uint32_t(reinterpret_cast<uintptr_t>(smem));
  const int stages = k >> 5;
  const int n32 = (n + 31) >> 5;
  const int k_bytes = k * 2;
  const int64_t row_stride_bytes = int64_t(a_row_step) * k_bytes;

  const uint8_t* a_tile_base =
      reinterpret_cast<const uint8_t*>(a_ptr + int64_t(expert) * a_group_elems) +
      int64_t(m_start) * row_stride_bytes;
  const uint32_t a_span_bytes = uint32_t(min(int64_t(0x7fffffffLL), int64_t(max(1, m_valid)) * row_stride_bytes));
  const N32Word ar = w16_rsrc_a(a_tile_base, a_span_bytes);

  const int lr = lane >> 2;
  const int r0 = wave * 16 + lr;
  const int r1 = (wave + 4) * 16 + lr;
  const int cg_swiz = (lane & 3) ^ ((lr >> 1) & 3);
  const uint32_t av0 = uint32_t(int64_t(min(r0, max(0, m_valid - 1))) * row_stride_bytes + cg_swiz * 16);
  const uint32_t av1 = uint32_t(int64_t(min(r1, max(0, m_valid - 1))) * row_stride_bytes + cg_swiz * 16);

  const int nt0 = bx * (BN >> 5) + wave * N_PER_WAVE;
  const int safe_nt0 = min(nt0, n32 - 1);
  const int safe_nt1 = min(nt0 + 1, n32 - 1);
  const uint32_t b_lane = uint32_t(lane * 16);
  const int64_t b_stride_words = int64_t(n32) * 128;
  const int64_t b_stride_bytes = int64_t(n32) * 2048;
  const int max_h_per_seg = max(1, int(0x60000000LL / max(int64_t(1), b_stride_bytes)));
  const N32Word* b_expert = b_ptr + int64_t(expert) * stages * b_stride_words;

  F32x4 acc[M_TILES][2 * N_PER_WAVE];
#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
#pragma unroll
    for (int j = 0; j < 2 * N_PER_WAVE; ++j) acc[mi][j] = {0.0f, 0.0f, 0.0f, 0.0f};
  }

  for (int seg_start = 0; seg_start < stages; seg_start += max_h_per_seg) {
    const int seg_end = min(stages, seg_start + max_h_per_seg);
    const int seg_stages = seg_end - seg_start;
    const N32Word br = w16_rsrc_b<B_FLAGS>(
        b_expert + int64_t(seg_start) * b_stride_words + int64_t(safe_nt0) * 128);
    const uint32_t b_nt0_off = 0u;
    const uint32_t b_nt1_off = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(int64_t(safe_nt1 - safe_nt0) * 2048)));
    const uint32_t b_k_stride = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(b_stride_bytes)));

    // Prologue: load first K32 stage of this segment
    {
      const uint32_t soff_a0 = uint32_t(seg_start * 64);
      if constexpr (N_WAVES == 8) {
        if (wave < M_TILES) {
          const uint32_t m0 = lds_base + uint32_t(wave * 1024);
          asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                       : : "v"(av0), "s"(m0), "s"(ar), "s"(soff_a0) : "memory");
        }
      } else {
        if (wave < M_TILES) {
          const uint32_t m0 = lds_base + uint32_t(wave * 1024);
          asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                       : : "v"(av0), "s"(m0), "s"(ar), "s"(soff_a0) : "memory");
        }
        if constexpr (M_TILES > 4) {
          if (wave + 4 < M_TILES) {
            const uint32_t m0 = lds_base + uint32_t((wave + 4) * 1024);
            asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                         : : "v"(av1), "s"(m0), "s"(ar), "s"(soff_a0) : "memory");
          }
        }
      }
    }
    __builtin_amdgcn_sched_barrier(0);
    W16Reg16 packed[2][2 * N_PER_WAVE] = {};
    w16_load_b_pair<N_PER_WAVE>(packed[0], b_lane, br, b_nt0_off, b_nt1_off);
    if constexpr (N_PER_WAVE == 1) {
      asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(packed[0][0].u4), "+v"(packed[0][1].u4) :: "memory");
    } else {
      asm volatile("s_waitcnt vmcnt(0)\n"
                   : "+v"(packed[0][0].u4), "+v"(packed[0][1].u4),
                     "+v"(packed[0][2].u4), "+v"(packed[0][3].u4) :: "memory");
    }
    w16_sync_cta();

    W16Reg16 a_reg[M_TILES];
    w16_k_step_bk32<IS_BF16, N_WAVES, M_TILES, N_PER_WAVE, 0, false>(
        seg_start, seg_end, b_nt0_off + b_k_stride, b_nt1_off + b_k_stride, lds_base, wave, row, cg,
        av0, av1, ar, b_lane, br, a_reg, packed, acc);
    int ls = 1;
#pragma clang loop unroll(disable)
    for (; ls + 1 < seg_stages; ls += 2) {
      const int gs = seg_start + ls;
      const uint32_t k1 = uint32_t(ls + 1) * b_k_stride;
      const uint32_t k2 = uint32_t(ls + 2) * b_k_stride;
      w16_k_step_bk32<IS_BF16, N_WAVES, M_TILES, N_PER_WAVE, 1, false>(
          gs, seg_end, b_nt0_off + k1, b_nt1_off + k1, lds_base, wave, row, cg,
          av0, av1, ar, b_lane, br, a_reg, packed, acc);
      w16_k_step_bk32<IS_BF16, N_WAVES, M_TILES, N_PER_WAVE, 0, false>(
          gs + 1, seg_end, b_nt0_off + k2, b_nt1_off + k2, lds_base, wave, row, cg,
          av0, av1, ar, b_lane, br, a_reg, packed, acc);
    }
    if (ls < seg_stages) {
      w16_k_step_bk32<IS_BF16, N_WAVES, M_TILES, N_PER_WAVE, 1, false>(
          seg_start + ls, seg_end, 0u, 0u, lds_base, wave, row, cg,
          av0, av1, ar, b_lane, br, a_reg, packed, acc);
    }
    if (seg_end < stages) w16_sync_cta();
  }

  // Epilogue: 16B/32B coalesced direct stores with N % 8 == 0 tail guard
#pragma unroll
  for (int ng = 0; ng < N_PER_WAVE; ++ng) {
    const int col = (nt0 + ng) * 32 + cg * 8;
    if (col >= n) continue;
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      const int local_r = mi * 16 + row;
      if (local_r < m_valid) {
        const int64_t elem_off =
            int64_t(expert) * c_group_elems + int64_t(m_start + local_r) * c_row_step * n + col;
        store_w16_out8(acc[mi][ng * 2], acc[mi][ng * 2 + 1], c_ptr, elem_off, out_mode);
      }
    }
  }
}

// ============================================================================
// 5b. High-Compute Double-K (BK=64, 32 KiB LDS) Engine for BM=128
//     Two K32 sub-panels per stage (8 KiB + 8 KiB = 16 KiB/stage, 32 KiB double-buf).
//     Supports N_WAVES=4 (BN=128, 64 Acc/lane) and N_WAVES=8 (BN=256/512, 64/128 Acc/lane).
//     Requires K % 64 == 0; supports any N % 8 == 0.
// ============================================================================
template <bool IS_BF16, int N_WAVES, int N_PER_WAVE, bool FIRST>
__device__ __forceinline__ void w16_k_step_bm128_bk64(
    int s, int stages64,
    uint32_t b_sub1_0, uint32_t b_sub1_1,
    uint32_t b_nxt0_0, uint32_t b_nxt0_1,
    uint32_t lds_base, uint32_t cur_lds_off, int wave, int row, int cg,
    uint32_t av0, uint32_t av1, N32Word ar,
    uint32_t b_lane, N32Word br,
    W16Reg16 (&a_buf)[2][2], W16Reg16 (&packed)[2][2 * N_PER_WAVE],
    F32x4 (&acc)[8][2 * N_PER_WAVE]) {
  static_assert((N_WAVES == 4 || N_WAVES == 8) && (N_PER_WAVE == 1 || N_PER_WAVE == 2));
  const uint32_t cur_a_off = lds_base + cur_lds_off + uint32_t(row * 64 + ((cg ^ ((row >> 1) & 3)) * 16));

  // Sub-half 0 (K=0..31): packed[0] is already completed before loop entry/backedge
  w16_read_a_lds_pair_off<0, 0>(a_buf[0], cur_a_off);
  w16_read_a_lds_pair_off<1, 0>(a_buf[1], cur_a_off);
  if constexpr (N_PER_WAVE == 1) {
    asm volatile("" : "+v"(packed[0][0].u4), "+v"(packed[0][1].u4) :: "memory");
  } else {
    asm volatile("" : "+v"(packed[0][0].u4), "+v"(packed[0][1].u4),
                      "+v"(packed[0][2].u4), "+v"(packed[0][3].u4) :: "memory");
  }
  w16_load_b_pair<N_PER_WAVE>(packed[1], b_lane, br, b_sub1_0, b_sub1_1);
  __builtin_amdgcn_sched_barrier(0);

  asm volatile("s_waitcnt lgkmcnt(2)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  w16_mma_pair<IS_BF16, N_PER_WAVE, 0, FIRST>(a_buf[0], packed[0], acc);
  w16_read_a_lds_pair_off<2, 0>(a_buf[0], cur_a_off);
  asm volatile("s_waitcnt lgkmcnt(2)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  w16_mma_pair<IS_BF16, N_PER_WAVE, 2, FIRST>(a_buf[1], packed[0], acc);
  w16_read_a_lds_pair_off<3, 0>(a_buf[1], cur_a_off);
  asm volatile("s_waitcnt lgkmcnt(2)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  w16_mma_pair<IS_BF16, N_PER_WAVE, 4, FIRST>(a_buf[0], packed[0], acc);
  asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  w16_mma_pair<IS_BF16, N_PER_WAVE, 6, FIRST>(a_buf[1], packed[0], acc);

  // Sub-half 1 (K=32..63) + async prefetch of next BK=64 stage
  w16_read_a_lds_pair_off<0, 1>(a_buf[0], cur_a_off);
  w16_read_a_lds_pair_off<1, 1>(a_buf[1], cur_a_off);
  if (s + 1 < stages64) {
    const uint32_t nxt_base = lds_base + (cur_lds_off ^ 16384u);
    const uint32_t soff_a0 = uint32_t((s + 1) * 128);
    const uint32_t soff_a1 = soff_a0 + 64u;
    if constexpr (N_WAVES == 8) {
      const uint32_t m0_0 = nxt_base + uint32_t(wave * 1024);
      const uint32_t m0_1 = nxt_base + 8192u + uint32_t(wave * 1024);
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                   : : "v"(av0), "s"(m0_0), "s"(ar), "s"(soff_a0) : "memory");
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                   : : "v"(av0), "s"(m0_1), "s"(ar), "s"(soff_a1) : "memory");
    } else {
      const uint32_t m0_0 = nxt_base + uint32_t(wave * 1024);
      const uint32_t m0_1 = nxt_base + uint32_t((wave + 4) * 1024);
      const uint32_t m0_2 = nxt_base + 8192u + uint32_t(wave * 1024);
      const uint32_t m0_3 = nxt_base + 8192u + uint32_t((wave + 4) * 1024);
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                   : : "v"(av0), "s"(m0_0), "s"(ar), "s"(soff_a0) : "memory");
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                   : : "v"(av1), "s"(m0_1), "s"(ar), "s"(soff_a0) : "memory");
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                   : : "v"(av0), "s"(m0_2), "s"(ar), "s"(soff_a1) : "memory");
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                   : : "v"(av1), "s"(m0_3), "s"(ar), "s"(soff_a1) : "memory");
    }
    __builtin_amdgcn_sched_barrier(0);
    w16_load_b_pair<N_PER_WAVE>(packed[0], b_lane, br, b_nxt0_0, b_nxt0_1);
    constexpr int kRem = (N_WAVES == 8 ? 2 : 4) + 2 * N_PER_WAVE;
    asm volatile("s_waitcnt vmcnt(%0)\n" : : "n"(kRem) : "memory");
  } else {
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
  }
  if constexpr (N_PER_WAVE == 1) {
    asm volatile("" : "+v"(packed[1][0].u4), "+v"(packed[1][1].u4) :: "memory");
  } else {
    asm volatile("" : "+v"(packed[1][0].u4), "+v"(packed[1][1].u4),
                      "+v"(packed[1][2].u4), "+v"(packed[1][3].u4) :: "memory");
  }
  __builtin_amdgcn_sched_barrier(0);

  asm volatile("s_waitcnt lgkmcnt(2)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  w16_mma_pair<IS_BF16, N_PER_WAVE, 0, false>(a_buf[0], packed[1], acc);
  w16_read_a_lds_pair_off<2, 1>(a_buf[0], cur_a_off);
  asm volatile("s_waitcnt lgkmcnt(2)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  w16_mma_pair<IS_BF16, N_PER_WAVE, 2, false>(a_buf[1], packed[1], acc);
  w16_read_a_lds_pair_off<3, 1>(a_buf[1], cur_a_off);
  asm volatile("s_waitcnt lgkmcnt(2)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  w16_mma_pair<IS_BF16, N_PER_WAVE, 4, false>(a_buf[0], packed[1], acc);
  asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  w16_mma_pair<IS_BF16, N_PER_WAVE, 6, false>(a_buf[1], packed[1], acc);

  if (s + 1 < stages64) {
    if constexpr (N_PER_WAVE == 1) {
      asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(packed[0][0].u4), "+v"(packed[0][1].u4) :: "memory");
    } else {
      asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(packed[0][0].u4), "+v"(packed[0][1].u4),
                                            "+v"(packed[0][2].u4), "+v"(packed[0][3].u4) :: "memory");
    }
    w16_sync_cta();
  }
}

template <bool IS_BF16, int N_WAVES, int N_PER_WAVE, uint32_t B_FLAGS>
__device__ __forceinline__ void compute_w16_tile_bm128_bk64(
    const uint16_t* __restrict__ a_ptr, const N32Word* __restrict__ b_ptr,
    void* __restrict__ c_ptr, int expert, int m_start, int m_valid,
    int bx, int n, int k, int out_mode, uint8_t* smem,
    int a_row_step = 1, int64_t a_group_elems = 0,
    int c_row_step = 1, int64_t c_group_elems = 0) {
  static_assert((N_WAVES == 4 || N_WAVES == 8) && (N_PER_WAVE == 1 || N_PER_WAVE == 2));
  constexpr int BN = N_WAVES * N_PER_WAVE * 32;
  const int tid = int(threadIdx.x);
  const int lane = tid & 63;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int row = lane & 15;
  const int cg = lane >> 4;
  const uint32_t lds_base = uint32_t(reinterpret_cast<uintptr_t>(smem));
  const int stages64 = k >> 6;
  const int chunks32 = k >> 5;
  const int n32 = (n + 31) >> 5;
  const int k_bytes = k * 2;
  const int64_t row_stride_bytes = int64_t(a_row_step) * k_bytes;

  const uint8_t* a_tile_base =
      reinterpret_cast<const uint8_t*>(a_ptr + int64_t(expert) * a_group_elems) +
      int64_t(m_start) * row_stride_bytes;
  const uint32_t a_span_bytes = uint32_t(min(int64_t(0x7fffffffLL), int64_t(max(1, m_valid)) * row_stride_bytes));
  const N32Word ar = w16_rsrc_a(a_tile_base, a_span_bytes);

  const int lr = lane >> 2;
  const int r0 = wave * 16 + lr;
  const int r1 = (wave + 4) * 16 + lr;
  const int cg_swiz = (lane & 3) ^ ((lr >> 1) & 3);
  const uint32_t av0 = uint32_t(int64_t(min(r0, max(0, m_valid - 1))) * row_stride_bytes + cg_swiz * 16);
  const uint32_t av1 = uint32_t(int64_t(min(r1, max(0, m_valid - 1))) * row_stride_bytes + cg_swiz * 16);

  const int nt0 = bx * (BN >> 5) + wave * N_PER_WAVE;
  const int safe_nt0 = min(nt0, n32 - 1);
  const int safe_nt1 = min(nt0 + 1, n32 - 1);
  const uint32_t b_lane = uint32_t(lane * 16);
  const int64_t b_stride_words = int64_t(n32) * 128;
  const int64_t b_stride_bytes = int64_t(n32) * 2048;
  const int max_s64_per_seg = max(1, int(0x60000000LL / max(int64_t(1), 2 * b_stride_bytes)));
  const N32Word* b_expert = b_ptr + int64_t(expert) * chunks32 * b_stride_words;

  F32x4 acc[8][2 * N_PER_WAVE];
#pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
#pragma unroll
    for (int j = 0; j < 2 * N_PER_WAVE; ++j) acc[mi][j] = {0.0f, 0.0f, 0.0f, 0.0f};
  }

  for (int seg_s = 0; seg_s < stages64; seg_s += max_s64_per_seg) {
    const int seg_end = min(stages64, seg_s + max_s64_per_seg);
    const N32Word br = w16_rsrc_b<B_FLAGS>(
        b_expert + int64_t(seg_s * 2) * b_stride_words + int64_t(safe_nt0) * 128);
    const uint32_t b_nt0_off = 0u;
    const uint32_t b_nt1_off = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(int64_t(safe_nt1 - safe_nt0) * 2048)));
    const uint32_t b_k_stride = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(b_stride_bytes)));

    // Prologue: load first BK=64 stage (two K32 sub-panels) into lds_base + 0
    {
      const uint32_t soff_a0 = uint32_t(seg_s * 128);
      const uint32_t soff_a1 = soff_a0 + 64u;
      if constexpr (N_WAVES == 8) {
        const uint32_t m0_0 = lds_base + uint32_t(wave * 1024);
        const uint32_t m0_1 = lds_base + 8192u + uint32_t(wave * 1024);
        asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                     : : "v"(av0), "s"(m0_0), "s"(ar), "s"(soff_a0) : "memory");
        asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                     : : "v"(av0), "s"(m0_1), "s"(ar), "s"(soff_a1) : "memory");
      } else {
        const uint32_t m0_0 = lds_base + uint32_t(wave * 1024);
        const uint32_t m0_1 = lds_base + uint32_t((wave + 4) * 1024);
        const uint32_t m0_2 = lds_base + 8192u + uint32_t(wave * 1024);
        const uint32_t m0_3 = lds_base + 8192u + uint32_t((wave + 4) * 1024);
        asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                     : : "v"(av0), "s"(m0_0), "s"(ar), "s"(soff_a0) : "memory");
        asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                     : : "v"(av1), "s"(m0_1), "s"(ar), "s"(soff_a0) : "memory");
        asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                     : : "v"(av0), "s"(m0_2), "s"(ar), "s"(soff_a1) : "memory");
        asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                     : : "v"(av1), "s"(m0_3), "s"(ar), "s"(soff_a1) : "memory");
      }
    }
    W16Reg16 packed[2][2 * N_PER_WAVE] = {};
    w16_load_b_pair<N_PER_WAVE>(packed[0], b_lane, br, b_nt0_off, b_nt1_off);
    if constexpr (N_PER_WAVE == 1) {
      asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(packed[0][0].u4), "+v"(packed[0][1].u4) :: "memory");
    } else {
      asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(packed[0][0].u4), "+v"(packed[0][1].u4),
                                            "+v"(packed[0][2].u4), "+v"(packed[0][3].u4) :: "memory");
    }
    w16_sync_cta();

    W16Reg16 a_buf[2][2];
    uint32_t cur_lds_off = 0u;
#pragma clang loop unroll(disable)
    for (int s = seg_s; s < seg_end; ++s) {
      const int ls = s - seg_s;
      const uint32_t k_sub1 = uint32_t(ls * 2 + 1) * b_k_stride;
      const uint32_t k_nxt0 = uint32_t(ls * 2 + 2) * b_k_stride;
      w16_k_step_bm128_bk64<IS_BF16, N_WAVES, N_PER_WAVE, false>(
          s, seg_end,
          b_nt0_off + k_sub1, b_nt1_off + k_sub1,
          b_nt0_off + k_nxt0, b_nt1_off + k_nxt0,
          lds_base, cur_lds_off, wave, row, cg,
          av0, av1, ar, b_lane, br, a_buf, packed, acc);
      cur_lds_off ^= 16384u;
    }
    if (seg_end < stages64) w16_sync_cta();
  }

#pragma unroll
  for (int ng = 0; ng < N_PER_WAVE; ++ng) {
    const int col = (nt0 + ng) * 32 + cg * 8;
    if (col >= n) continue;
#pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
      const int local_r = mi * 16 + row;
      if (local_r < m_valid) {
        const int64_t elem_off =
            int64_t(expert) * c_group_elems + int64_t(m_start + local_r) * c_row_step * n + col;
        store_w16_out8(acc[mi][ng * 2], acc[mi][ng * 2 + 1], c_ptr, elem_off, out_mode);
      }
    }
  }
}

// ============================================================================
// 6. Prefill Static & MoE Persistent Slider Kernels
// ============================================================================
template <bool IS_BF16, int N_WAVES, int M_TILES, int N_PER_WAVE, int GROUP_N, uint32_t B_FLAGS, int LAY_MODE>
__global__ __launch_bounds__(N_WAVES * 64, (M_TILES == 8 && N_PER_WAVE == 2 && N_WAVES == 4) ? 2 : 3)
void kernel_static_bk32_w16(
    const uint16_t* __restrict__ a, const N32Word* __restrict__ b,
    void* __restrict__ c, const void* __restrict__ layout, int wide,
    int rows_or_cap, int experts, int n, int k, int out_mode,
    int a_row_step, int64_t a_group_elems,
    int c_row_step, int64_t c_group_elems) {
  extern __shared__ uint8_t smem[];
  constexpr int BM = M_TILES * 16;
  constexpr int SHIFT = (BM == 16) ? 4 : (BM == 32 ? 5 : (BM == 64 ? 6 : 7));
  constexpr int BN = N_WAVES * N_PER_WAVE * 32;
  const int n_blocks = (n + BN - 1) / BN;

  int expert, m_start, m_valid, bx, total_tasks;
  if constexpr (LAY_MODE == 4 || LAY_MODE == 5) {
    expert = int(blockIdx.y);
    const int e_tiles = (rows_or_cap + BM - 1) >> SHIFT;
    int m_tile;
    swizzle_expert_tile_w16(int(blockIdx.x), e_tiles, n_blocks, GROUP_N, m_tile, bx);
    m_start = m_tile * BM;
    m_valid = min(BM, rows_or_cap - m_start);
    if (m_valid <= 0) return;
  } else {
    resolve_task_swizzled_w16<BM, SHIFT, LAY_MODE>(
        layout, wide, rows_or_cap, experts, n_blocks, GROUP_N, int(blockIdx.x),
        expert, m_start, m_valid, bx, total_tasks);
    if (expert < 0) return;
  }
  compute_w16_tile_bk32<IS_BF16, N_WAVES, M_TILES, N_PER_WAVE, B_FLAGS>(
      a, b, c, expert, m_start, m_valid, bx, n, k, out_mode, smem,
      a_row_step, a_group_elems, c_row_step, c_group_elems);
}

template <bool IS_BF16, int N_WAVES, int N_PER_WAVE, int GROUP_N, uint32_t B_FLAGS, int LAY_MODE>
__global__ __launch_bounds__(N_WAVES * 64, N_PER_WAVE == 2 ? 1 : 2)
void kernel_static_bm128_bk64_w16(
    const uint16_t* __restrict__ a, const N32Word* __restrict__ b,
    void* __restrict__ c, const void* __restrict__ layout, int wide,
    int rows_or_cap, int experts, int n, int k, int out_mode,
    int a_row_step, int64_t a_group_elems,
    int c_row_step, int64_t c_group_elems) {
  extern __shared__ uint8_t smem[];
  constexpr int BN = N_WAVES * N_PER_WAVE * 32;
  const int n_blocks = (n + BN - 1) / BN;
  int expert, m_start, m_valid, bx, total_tasks;
  if constexpr (LAY_MODE == 4 || LAY_MODE == 5) {
    expert = int(blockIdx.y);
    const int e_tiles = (rows_or_cap + 127) >> 7;
    int m_tile;
    swizzle_expert_tile_w16(int(blockIdx.x), e_tiles, n_blocks, GROUP_N, m_tile, bx);
    m_start = m_tile * 128;
    m_valid = min(128, rows_or_cap - m_start);
    if (m_valid <= 0) return;
  } else {
    resolve_task_swizzled_w16<128, 7, LAY_MODE>(
        layout, wide, rows_or_cap, experts, n_blocks, GROUP_N, int(blockIdx.x),
        expert, m_start, m_valid, bx, total_tasks);
    if (expert < 0) return;
  }
  compute_w16_tile_bm128_bk64<IS_BF16, N_WAVES, N_PER_WAVE, B_FLAGS>(
      a, b, c, expert, m_start, m_valid, bx, n, k, out_mode, smem,
      a_row_step, a_group_elems, c_row_step, c_group_elems);
}

template <bool IS_BF16, int M_TILES, int N_PER_WAVE, int GROUP_N, uint32_t B_FLAGS, int LAY_MODE>
__global__ __launch_bounds__(256, M_TILES <= 2 ? 4 : 3)
void kernel_slider_w16(
    const uint16_t* __restrict__ a, const N32Word* __restrict__ b,
    void* __restrict__ c, const void* __restrict__ layout, int wide,
    int rows_or_cap, int experts, int n, int k, int out_mode) {
  extern __shared__ uint8_t smem[];
  constexpr int BM = M_TILES * 16;
  constexpr int SHIFT = (BM == 16) ? 4 : (BM == 32 ? 5 : (BM == 64 ? 6 : 7));
  constexpr int BN = 4 * N_PER_WAVE * 32;
  const int n_blocks = (n + BN - 1) / BN;
  for (int task = int(blockIdx.x); ; task += int(gridDim.x)) {
    int expert, m_start, m_valid, bx, total_tasks;
    resolve_task_swizzled_w16<BM, SHIFT, LAY_MODE>(
        layout, wide, rows_or_cap, experts, n_blocks, GROUP_N, task,
        expert, m_start, m_valid, bx, total_tasks);
    if (expert < 0) break;
    compute_w16_tile_bk32<IS_BF16, 4, M_TILES, N_PER_WAVE, B_FLAGS>(
        a, b, c, expert, m_start, m_valid, bx, n, k, out_mode, smem);
    w16_sync_cta();
  }
}

template <bool IS_BF16, int LAY_MODE>
__global__ __launch_bounds__(256, 3)
void kernel_slider_adapt_w16(
    const uint16_t* __restrict__ a, const N32Word* __restrict__ b,
    void* __restrict__ c, const void* __restrict__ layout, int wide,
    int rows_or_cap, int experts, int n, int k, int out_mode) {
  extern __shared__ uint8_t smem[];
  const int mx = slider_max_live_w16<LAY_MODE>(layout, wide, rows_or_cap, experts);
  if (mx <= 0) return;
  const int n_blocks = (n + 127) >> 7;
  if (mx <= 16) {
    for (int task = int(blockIdx.x); ; task += int(gridDim.x)) {
      int e, ms, mv, bx, tt;
      resolve_task_swizzled_w16<16, 4, LAY_MODE>(layout, wide, rows_or_cap, experts, n_blocks, 0, task, e, ms, mv, bx, tt);
      if (e < 0) break;
      compute_w16_tile_bk32<IS_BF16, 4, 1, 1, 0x00800000u>(a, b, c, e, ms, mv, bx, n, k, out_mode, smem);
      w16_sync_cta();
    }
  } else if (mx <= 32) {
    for (int task = int(blockIdx.x); ; task += int(gridDim.x)) {
      int e, ms, mv, bx, tt;
      resolve_task_swizzled_w16<32, 5, LAY_MODE>(layout, wide, rows_or_cap, experts, n_blocks, 0, task, e, ms, mv, bx, tt);
      if (e < 0) break;
      compute_w16_tile_bk32<IS_BF16, 4, 2, 1, 0x00800000u>(a, b, c, e, ms, mv, bx, n, k, out_mode, smem);
      w16_sync_cta();
    }
  } else if (mx <= 64) {
    for (int task = int(blockIdx.x); ; task += int(gridDim.x)) {
      int e, ms, mv, bx, tt;
      resolve_task_swizzled_w16<64, 6, LAY_MODE>(layout, wide, rows_or_cap, experts, n_blocks, 2, task, e, ms, mv, bx, tt);
      if (e < 0) break;
      compute_w16_tile_bk32<IS_BF16, 4, 4, 1, 0x00800000u>(a, b, c, e, ms, mv, bx, n, k, out_mode, smem);
      w16_sync_cta();
    }
  } else {
    for (int task = int(blockIdx.x); ; task += int(gridDim.x)) {
      int e, ms, mv, bx, tt;
      resolve_task_swizzled_w16<128, 7, LAY_MODE>(layout, wide, rows_or_cap, experts, n_blocks, 2, task, e, ms, mv, bx, tt);
      if (e < 0) break;
      compute_w16_tile_bk32<IS_BF16, 4, 8, 1, 0x0u>(a, b, c, e, ms, mv, bx, n, k, out_mode, smem);
      w16_sync_cta();
    }
  }
}

// ============================================================================
// 7. Indexed Mode (mode == 3) LDS Double-Buffered Persistent Slider (BN=128)
//    1 panel per wave -> exact safe tail handling for ANY N % 8 == 0!
//    Supports block_rows in {16, 32, 64, 128} and K % 32 == 0.
// ============================================================================
template <bool IS_BF16, int M_TILES, uint32_t B_FLAGS>
__device__ __forceinline__ void compute_indexed_tile_w16(
    const uint16_t* __restrict__ a_ptr, const N32Word* __restrict__ b_ptr,
    void* __restrict__ c_ptr, const int* __restrict__ sorted,
    int rows, int experts, int n, int k, int top_k, int out_mode,
    int expert, int first, int live, int bx, uint8_t* smem) {
  constexpr int BM = M_TILES * 16;
  constexpr int BUF_BYTES = M_TILES * 1024;
  const int tid = int(threadIdx.x);
  const int lane = tid & 63;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int row = lane & 15;
  const int cg = lane >> 4;
  const uint32_t lds_base = uint32_t(reinterpret_cast<uintptr_t>(smem));
  const int stages = k >> 5;
  const int n32 = (n + 31) >> 5;
  const int64_t row_limit = int64_t(rows) * top_k;

  const int r0 = tid >> 2;
  const int r1 = r0 + 64;
  const int cg_swiz0 = (tid & 3) ^ ((r0 >> 1) & 3);
  const int cg_swiz1 = (tid & 3) ^ ((r1 >> 1) & 3);
  int dst0 = (r0 < live) ? sorted[first + r0] : -1;
  bool valid0 = (r0 < live) && (dst0 >= 0) && (int64_t(dst0) < row_limit);
  int src0 = valid0 ? (dst0 / top_k) : 0;
  const N32Word* a0_vec = reinterpret_cast<const N32Word*>(a_ptr + int64_t(src0) * k) + cg_swiz0;

  int dst1 = -1;
  bool valid1 = false;
  int src1 = 0;
  const N32Word* a1_vec = reinterpret_cast<const N32Word*>(a_ptr) + cg_swiz1;
  if constexpr (M_TILES > 4) {
    dst1 = (r1 < live) ? sorted[first + r1] : -1;
    valid1 = (r1 < live) && (dst1 >= 0) && (int64_t(dst1) < row_limit);
    src1 = valid1 ? (dst1 / top_k) : 0;
    a1_vec = reinterpret_cast<const N32Word*>(a_ptr + int64_t(src1) * k) + cg_swiz1;
  }

  const int nt0 = bx * 4 + wave;
  const int safe_nt0 = min(nt0, n32 - 1);
  const uint32_t b_lane = uint32_t(lane * 16);
  const int64_t b_stride_words = int64_t(n32) * 128;
  const int64_t b_stride_bytes = int64_t(n32) * 2048;
  const int max_h_per_seg = max(1, int(0x60000000LL / max(int64_t(1), b_stride_bytes)));
  const N32Word* b_expert = b_ptr + int64_t(expert) * stages * b_stride_words;

  F32x4 acc[M_TILES][2];
#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
    acc[mi][0] = {0.0f, 0.0f, 0.0f, 0.0f};
    acc[mi][1] = {0.0f, 0.0f, 0.0f, 0.0f};
  }

  for (int seg_s = 0; seg_s < stages; seg_s += max_h_per_seg) {
    const int seg_end = min(stages, seg_s + max_h_per_seg);
    const int seg_stages = seg_end - seg_s;
    const N32Word br = w16_rsrc_b<B_FLAGS>(
        b_expert + int64_t(seg_s) * b_stride_words + int64_t(safe_nt0) * 128);
    const uint32_t b_nt_off = 0u;
    const uint32_t b_k_stride = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(b_stride_bytes)));

    if (r0 < BM) {
      *reinterpret_cast<N32Word*>(smem + tid * 16) = valid0 ? a0_vec[seg_s * 4] : N32Word{0, 0, 0, 0};
    }
    if constexpr (M_TILES > 4) {
      if (r1 < BM) {
        *reinterpret_cast<N32Word*>(smem + (tid + 256) * 16) = valid1 ? a1_vec[seg_s * 4] : N32Word{0, 0, 0, 0};
      }
    }
    W16Reg16 packed[2][2] = {};
    w16_load_b<1>(packed[0], b_lane, br, b_nt_off);
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n"
                 : "+v"(packed[0][0].u4), "+v"(packed[0][1].u4) :: "memory");
    w16_sync_cta();

    W16Reg16 a_reg[M_TILES];
    auto step_idx = [&](int s, int ls, auto cur_tag) __attribute__((always_inline)) {
      constexpr int CUR = decltype(cur_tag)::value;
      constexpr int NXT = CUR ^ 1;
      w16_read_a_lds<M_TILES, CUR, BUF_BYTES>(a_reg, lds_base, row, cg);
      asm volatile("" : "+v"(packed[CUR][0].u4), "+v"(packed[CUR][1].u4) :: "memory");
      __builtin_amdgcn_sched_barrier(0);

      N32Word a_ldg0{0, 0, 0, 0}, a_ldg1{0, 0, 0, 0};
      if (s + 1 < seg_end) {
        const int kv = (s + 1) * 4;
        if (r0 < BM && valid0) a_ldg0 = a0_vec[kv];
        if constexpr (M_TILES > 4) {
          if (r1 < BM && valid1) a_ldg1 = a1_vec[kv];
        }
        w16_load_b<1>(packed[NXT], b_lane, br, b_nt_off + uint32_t(ls + 1) * b_k_stride);
      }

      asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int mi = 0; mi < M_TILES; ++mi) asm volatile("" : "+v"(a_reg[mi].u4) :: "memory");
      w16_mma_half<IS_BF16, M_TILES, 1, 0, 0, false>(a_reg, packed[CUR][0], packed[CUR][1], acc);
      if constexpr (M_TILES > 1) {
        w16_mma_half<IS_BF16, M_TILES, 1, 0, 1, false>(a_reg, packed[CUR][0], packed[CUR][1], acc);
      }
#pragma unroll
      for (int mi = 0; mi < M_TILES; ++mi) {
        asm volatile("" :: "v"(acc[mi][0]), "v"(acc[mi][1]));
      }

      if (s + 1 < seg_end) {
        asm volatile("s_waitcnt vmcnt(0)\n"
                     : "+v"(packed[NXT][0].u4), "+v"(packed[NXT][1].u4) :: "memory");
        uint8_t* stage_smem = smem + NXT * BUF_BYTES;
        if (r0 < BM) *reinterpret_cast<N32Word*>(stage_smem + tid * 16) = a_ldg0;
        if constexpr (M_TILES > 4) {
          if (r1 < BM) *reinterpret_cast<N32Word*>(stage_smem + (tid + 256) * 16) = a_ldg1;
        }
        asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
        w16_sync_cta();
      }
    };

    step_idx(seg_s, 0, std::integral_constant<int, 0>{});
    int ls = 1;
#pragma clang loop unroll(disable)
    for (; ls + 1 < seg_stages; ls += 2) {
      step_idx(seg_s + ls, ls, std::integral_constant<int, 1>{});
      step_idx(seg_s + ls + 1, ls + 1, std::integral_constant<int, 0>{});
    }
    if (ls < seg_stages) {
      step_idx(seg_s + ls, ls, std::integral_constant<int, 1>{});
    }
    if (seg_end < stages) w16_sync_cta();
  }

  const int col = nt0 * 32 + cg * 8;
  if (col < n) {
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      const int local_r = mi * 16 + row;
      if (local_r < live) {
        const int dst = sorted[first + local_r];
        if (dst >= 0 && int64_t(dst) < row_limit) {
          store_w16_out8(acc[mi][0], acc[mi][1], c_ptr, int64_t(dst) * n + col, out_mode);
        }
      }
    }
  }
}

template <bool IS_BF16, int MAX_M_TILES, uint32_t B_FLAGS>
__global__ __launch_bounds__(256, 3)
void kernel_indexed_slider_w16(
    const uint16_t* __restrict__ a, const N32Word* __restrict__ b,
    void* __restrict__ c, const int* __restrict__ sorted, const int* __restrict__ ids,
    const int* __restrict__ padded, int rows, int experts, int n, int k, int top_k,
    int block_rows, int sorted_capacity, int max_blocks, int out_mode) {
  extern __shared__ uint8_t smem[];
  const int64_t num_padded = max(int64_t{0}, min(int64_t(*padded), int64_t(sorted_capacity)));
  const int64_t total_m_blocks = min(int64_t(max_blocks), (num_padded + block_rows - 1) / block_rows);
  const int64_t n_blocks = (n + 127) >> 7;
  const int64_t total_tasks = total_m_blocks * n_blocks;
  if (total_tasks <= 0) return;

  for (int64_t task = int64_t(blockIdx.x); task < total_tasks; task += int64_t(gridDim.x)) {
    const int64_t blk = task / n_blocks;
    const int bx = int(task - blk * n_blocks);
    const int64_t first64 = blk * int64_t(block_rows);
    const int live = int(min(int64_t(block_rows), num_padded - first64));
    const int first = int(first64);
    if (live > 0) {
      const int e = ids[blk];
      if (e >= 0 && e < experts) {
        if constexpr (MAX_M_TILES == 8) {
          if (live <= 16) compute_indexed_tile_w16<IS_BF16, 1, B_FLAGS>(a, b, c, sorted, rows, experts, n, k, top_k, out_mode, e, first, live, bx, smem);
          else if (live <= 32) compute_indexed_tile_w16<IS_BF16, 2, B_FLAGS>(a, b, c, sorted, rows, experts, n, k, top_k, out_mode, e, first, live, bx, smem);
          else if (live <= 64) compute_indexed_tile_w16<IS_BF16, 4, B_FLAGS>(a, b, c, sorted, rows, experts, n, k, top_k, out_mode, e, first, live, bx, smem);
          else compute_indexed_tile_w16<IS_BF16, 8, B_FLAGS>(a, b, c, sorted, rows, experts, n, k, top_k, out_mode, e, first, live, bx, smem);
        } else if constexpr (MAX_M_TILES == 4) {
          if (live <= 16) compute_indexed_tile_w16<IS_BF16, 1, B_FLAGS>(a, b, c, sorted, rows, experts, n, k, top_k, out_mode, e, first, live, bx, smem);
          else if (live <= 32) compute_indexed_tile_w16<IS_BF16, 2, B_FLAGS>(a, b, c, sorted, rows, experts, n, k, top_k, out_mode, e, first, live, bx, smem);
          else compute_indexed_tile_w16<IS_BF16, 4, B_FLAGS>(a, b, c, sorted, rows, experts, n, k, top_k, out_mode, e, first, live, bx, smem);
        } else if constexpr (MAX_M_TILES == 2) {
          if (live <= 16) compute_indexed_tile_w16<IS_BF16, 1, B_FLAGS>(a, b, c, sorted, rows, experts, n, k, top_k, out_mode, e, first, live, bx, smem);
          else compute_indexed_tile_w16<IS_BF16, 2, B_FLAGS>(a, b, c, sorted, rows, experts, n, k, top_k, out_mode, e, first, live, bx, smem);
        } else {
          compute_indexed_tile_w16<IS_BF16, 1, B_FLAGS>(a, b, c, sorted, rows, experts, n, k, top_k, out_mode, e, first, live, bx, smem);
        }
      }
    }
    w16_sync_cta();
  }
}

// ============================================================================
// 8. General Arbitrary-Block / Fallback Kernel (explicit LAY_MODE)
// ============================================================================
template <bool IS_BF16, int LAY_MODE>
__global__ __launch_bounds__(256)
void w16_routed_fallback(
    const uint16_t* __restrict__ a, const N32Word* __restrict__ w,
    void* __restrict__ out, const void* __restrict__ layout, int wide,
    const int* __restrict__ sorted, const int* __restrict__ ids, const int* __restrict__ padded,
    int rows_or_cap, int experts, int n, int k, int top_k, int block_rows, int sorted_capacity,
    int out_mode, int a_row_step, int64_t a_group_elems, int c_row_step, int64_t c_group_elems) {
  using Trait = W16Fmt<IS_BF16>;
  const int tile = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 6);
  const int lane = int(threadIdx.x) & 63;
  const int r = lane & 15, g = lane >> 4;
  const int n32 = (n + 31) >> 5;
  if (tile >= n32) return;

  int e = int(blockIdx.z), live = rows_or_cap;
  int64_t first = 0;
  if constexpr (LAY_MODE == 3) {
    first = int64_t(blockIdx.y) * int64_t(block_rows);
    const int64_t eff_padded = max(int64_t{0}, min(int64_t(*padded), int64_t(sorted_capacity)));
    if (first >= eff_padded) return;
    live = int(min(int64_t(block_rows), eff_padded - first));
    if (live <= 0) return;
    e = ids[blockIdx.y];
    if (e < 0 || e >= experts) return;
  } else if constexpr (LAY_MODE == 1) {
    first = int64_t(e) * rows_or_cap;
    live = int(max(int64_t{0}, min(int64_t(rows_or_cap), read_layout_w16(layout, e, wide))));
  } else if constexpr (LAY_MODE == 2) {
    int64_t s64 = max(int64_t{0}, min(int64_t(rows_or_cap), read_layout_w16(layout, e, wide)));
    int64_t e64 = max(s64, min(int64_t(rows_or_cap), read_layout_w16(layout, e + 1, wide)));
    first = s64;
    live = int(e64 - s64);
  }

  const int chunks = k >> 5;
  const N32Word* be = w + int64_t(e) * chunks * n32 * 128;
  const int col = tile * 32 + g * 8;
  const int64_t row_limit = int64_t(rows_or_cap) * top_k;

  for (int64_t m = (LAY_MODE == 3 ? 0 : int64_t(blockIdx.y) * 16); m < int64_t(live); m += (LAY_MODE == 3 ? 16 : int64_t(gridDim.y) * 16)) {
    const int64_t idx = first + m + r;
    bool valid = (m + r) < int64_t(live);
    int dst = int(idx);
    if constexpr (LAY_MODE == 3) {
      dst = valid ? sorted[idx] : -1;
      valid = dst >= 0 && int64_t(dst) < row_limit;
    }
    int src = valid ? (LAY_MODE == 3 ? (dst / top_k) : dst) : 0;
    const uint16_t* a_row_ptr =
        (LAY_MODE == 4 || LAY_MODE == 5)
            ? (a + int64_t(e) * a_group_elems + int64_t(src) * a_row_step * k)
            : (a + int64_t(src) * k);
    F32x4 sum[2] = {Trait::zero(), Trait::zero()};
    for (int h = 0; h < chunks; ++h) {
      W16Reg16 av, bv0, bv1;
      __builtin_memcpy(&av, a_row_ptr + h * 32 + g * 8, 16);
      const int64_t wbase = (int64_t(h) * n32 + tile) * 128;
      bv0.u4 = be[wbase + lane];
      bv1.u4 = be[wbase + 64 + lane];
      sum[0] = Trait::mma(av.half[0], bv0.half[0], sum[0]);
      sum[1] = Trait::mma(av.half[0], bv0.half[1], sum[1]);
      sum[0] = Trait::mma(av.half[1], bv1.half[0], sum[0]);
      sum[1] = Trait::mma(av.half[1], bv1.half[1], sum[1]);
    }
    if (valid && col < n) {
      const int64_t elem_off =
          (LAY_MODE == 4 || LAY_MODE == 5)
              ? (int64_t(e) * c_group_elems + int64_t(dst) * c_row_step * n + col)
              : (int64_t(dst) * n + col);
      store_w16_out8(sum[0], sum[1], out, elem_off, out_mode);
    }
  }
}

// ============================================================================
// 9. Host Launchers & Dispatchers
// ============================================================================
template <bool IS_BF16, int T, int P, int W, int S = 1, bool LDS_A = false>
int launch_dense_w16(
    const uint16_t* a, const N32Word* b, void* out, F32x4* partials, int64_t workspace_bytes,
    int rows, int groups, int n, int k, int out_mode,
    int a_row_step, int64_t a_group_elems, int c_row_step, int64_t c_group_elems,
    hipStream_t stream) {
  static_assert(!LDS_A || W == 4);
  constexpr int panels = LDS_A ? 4 * P : P;
  constexpr int lds_bytes = LDS_A ? 2048 * T : 2048 * T * P * (W - 1);
  static_assert(lds_bytes <= 64 * 1024);
  const int n32 = (n + 31) / 32;
  const int tiles = (n32 + panels - 1) / panels;
  const int m_blocks = (rows + T * 16 - 1) / (T * 16);
  if (int64_t(m_blocks) * S > 65535) return hipErrorInvalidValue;
  if constexpr (S > 1) {
    const int red_y = (rows + 15) / 16;
    if (red_y > 65535) return hipErrorInvalidValue;
    const int64_t required = int64_t(groups) * n32 * S * rows * 32 * 4;
    if (!partials || (reinterpret_cast<uintptr_t>(partials) & 15) || workspace_bytes < required) {
      return hipErrorInvalidValue;
    }
  }
  const dim3 grid(tiles, m_blocks * S, groups);
  if constexpr (LDS_A) {
    dense_bn_lds_w16_kernel<IS_BF16, T, P, S><<<grid, 256, lds_bytes, stream>>>(
        a, b, out, partials, rows, n, k, out_mode, a_row_step, a_group_elems, c_row_step, c_group_elems);
  } else {
    dense_w16_kernel<IS_BF16, T, P, W, S><<<grid, W * 64, lds_bytes, stream>>>(
        a, b, out, partials, rows, n, k, out_mode, a_row_step, a_group_elems, c_row_step, c_group_elems);
  }
  if constexpr (S > 1) {
    const hipError_t status = hipGetLastError();
    if (status != hipSuccess) return status;
    const int red_y = (rows + 15) / 16;
    reduce_dense_w16_kernel<S><<<dim3(n32, red_y, groups), 64, 0, stream>>>(
        partials, out, rows, n, out_mode, c_row_step, c_group_elems);
  }
  return hipGetLastError();
}

template <bool IS_BF16, int T>
int dispatch_decode_w16(
    const uint16_t* a, const N32Word* b, void* out, F32x4* ws, int64_t bytes,
    int rows, int groups, int n, int k, int schedule, int out_mode,
    int a_row_step, int64_t a_group_elems, int c_row_step, int64_t c_group_elems,
    hipStream_t stream) {
  constexpr bool lds_a = true;
  switch (schedule) {
    case 1: return launch_dense_w16<IS_BF16, T, 1, 1>(a, b, out, ws, bytes, rows, groups, n, k, out_mode, a_row_step, a_group_elems, c_row_step, c_group_elems, stream);
    case 2: return launch_dense_w16<IS_BF16, T, 1, 2>(a, b, out, ws, bytes, rows, groups, n, k, out_mode, a_row_step, a_group_elems, c_row_step, c_group_elems, stream);
    case 3: return launch_dense_w16<IS_BF16, T, 1, 4>(a, b, out, ws, bytes, rows, groups, n, k, out_mode, a_row_step, a_group_elems, c_row_step, c_group_elems, stream);
    case 8: return launch_dense_w16<IS_BF16, T, 1, 2, 2>(a, b, out, ws, bytes, rows, groups, n, k, out_mode, a_row_step, a_group_elems, c_row_step, c_group_elems, stream);
    case 9: return launch_dense_w16<IS_BF16, T, 1, 2, 4>(a, b, out, ws, bytes, rows, groups, n, k, out_mode, a_row_step, a_group_elems, c_row_step, c_group_elems, stream);
    case 11: return launch_dense_w16<IS_BF16, T, 1, 2, 8>(a, b, out, ws, bytes, rows, groups, n, k, out_mode, a_row_step, a_group_elems, c_row_step, c_group_elems, stream);
    case 12: return launch_dense_w16<IS_BF16, T, 1, 4, 1, lds_a>(a, b, out, ws, bytes, rows, groups, n, k, out_mode, a_row_step, a_group_elems, c_row_step, c_group_elems, stream);
    case 14: return launch_dense_w16<IS_BF16, T, 1, 4, 2, lds_a>(a, b, out, ws, bytes, rows, groups, n, k, out_mode, a_row_step, a_group_elems, c_row_step, c_group_elems, stream);
    case 15: return launch_dense_w16<IS_BF16, T, 1, 4, 4, lds_a>(a, b, out, ws, bytes, rows, groups, n, k, out_mode, a_row_step, a_group_elems, c_row_step, c_group_elems, stream);
    case 16: return launch_dense_w16<IS_BF16, T, 1, 4, 8, lds_a>(a, b, out, ws, bytes, rows, groups, n, k, out_mode, a_row_step, a_group_elems, c_row_step, c_group_elems, stream);
    default: break;
  }
  if constexpr (T <= 3) {
    switch (schedule) {
      case 4: return launch_dense_w16<IS_BF16, T, 1, 8>(a, b, out, ws, bytes, rows, groups, n, k, out_mode, a_row_step, a_group_elems, c_row_step, c_group_elems, stream);
      case 5: return launch_dense_w16<IS_BF16, T, 2, 1>(a, b, out, ws, bytes, rows, groups, n, k, out_mode, a_row_step, a_group_elems, c_row_step, c_group_elems, stream);
      case 6: return launch_dense_w16<IS_BF16, T, 2, 2>(a, b, out, ws, bytes, rows, groups, n, k, out_mode, a_row_step, a_group_elems, c_row_step, c_group_elems, stream);
      case 7: return launch_dense_w16<IS_BF16, T, 2, 4>(a, b, out, ws, bytes, rows, groups, n, k, out_mode, a_row_step, a_group_elems, c_row_step, c_group_elems, stream);
      case 10: return launch_dense_w16<IS_BF16, T, 1, 2, 7>(a, b, out, ws, bytes, rows, groups, n, k, out_mode, a_row_step, a_group_elems, c_row_step, c_group_elems, stream);
      case 13: return launch_dense_w16<IS_BF16, T, 2, 4, 1, lds_a>(a, b, out, ws, bytes, rows, groups, n, k, out_mode, a_row_step, a_group_elems, c_row_step, c_group_elems, stream);
      default: break;
    }
  }
  return hipErrorInvalidValue;
}

template <bool IS_BF16, int LAY_MODE>
int launch_prefill_or_slider_w16(
    const uint16_t* a, const N32Word* b, void* c, const void* layout, int wide,
    int rows_or_cap, int experts, int n, int k, int sched_id, int blocks, int out_mode,
    int a_row_step, int64_t a_group_elems, int c_row_step, int64_t c_group_elems,
    hipStream_t stream) {
  if (rows_or_cap <= 0 || experts <= 0) return hipSuccess;
  const int n_b128 = (n + 127) >> 7;
  const int n_b256 = (n + 255) >> 8;
  const int n_b512 = (n + 511) >> 9;
  const int m64 = (LAY_MODE == 2) ? ((rows_or_cap >> 6) + experts) : ((rows_or_cap + 63) >> 6);
  const int m128 = (LAY_MODE == 2) ? ((rows_or_cap >> 7) + experts) : ((rows_or_cap + 127) >> 7);
  const int m64_total = (LAY_MODE == 0 || LAY_MODE == 2) ? m64 : (LAY_MODE == 1 ? experts * m64 : m64);
  const int m128_total = (LAY_MODE == 0 || LAY_MODE == 2) ? m128 : (LAY_MODE == 1 ? experts * m128 : m128);
  const int grid_y = (LAY_MODE == 4 || LAY_MODE == 5) ? experts : 1;
  const int slider_grid = (blocks > 0) ? blocks : 192;

  int eff = sched_id;
  if ((eff == 22 || eff == 27 || eff == 28 || eff == 29) &&
      ((k & 63) != 0 || int64_t((n + 31) >> 5) * 2048 > 0x30000000LL)) {
    return hipErrorInvalidValue;
  }

  switch (eff) {
    case 20:  // 64x128x32, 4w, GN=2
      kernel_static_bk32_w16<IS_BF16, 4, 4, 1, 2, 0x0u, LAY_MODE>
          <<<dim3(max(1, m64_total * n_b128), grid_y), dim3(256), 8192, stream>>>(
              a, b, c, layout, wide, rows_or_cap, experts, n, k, out_mode,
              a_row_step, a_group_elems, c_row_step, c_group_elems);
      return hipGetLastError();
    case 21:  // 128x128x32, 4w, GN=2
      kernel_static_bk32_w16<IS_BF16, 4, 8, 1, 2, 0x0u, LAY_MODE>
          <<<dim3(max(1, m128_total * n_b128), grid_y), dim3(256), 16384, stream>>>(
              a, b, c, layout, wide, rows_or_cap, experts, n, k, out_mode,
              a_row_step, a_group_elems, c_row_step, c_group_elems);
      return hipGetLastError();
    case 22:  // 128x128x64, 4w, 32KiB LDS, GN=2
      kernel_static_bm128_bk64_w16<IS_BF16, 4, 1, 2, 0x0u, LAY_MODE>
          <<<dim3(max(1, m128_total * n_b128), grid_y), dim3(256), 32768, stream>>>(
              a, b, c, layout, wide, rows_or_cap, experts, n, k, out_mode,
              a_row_step, a_group_elems, c_row_step, c_group_elems);
      return hipGetLastError();
    case 23:  // 128x256x32, 4w, GN=0
      kernel_static_bk32_w16<IS_BF16, 4, 8, 2, 0, 0x0u, LAY_MODE>
          <<<dim3(max(1, m128_total * n_b256), grid_y), dim3(256), 16384, stream>>>(
              a, b, c, layout, wide, rows_or_cap, experts, n, k, out_mode,
              a_row_step, a_group_elems, c_row_step, c_group_elems);
      return hipGetLastError();
    case 24:  // 128x256x32, 4w, GN=2
      kernel_static_bk32_w16<IS_BF16, 4, 8, 2, 2, 0x0u, LAY_MODE>
          <<<dim3(max(1, m128_total * n_b256), grid_y), dim3(256), 16384, stream>>>(
              a, b, c, layout, wide, rows_or_cap, experts, n, k, out_mode,
              a_row_step, a_group_elems, c_row_step, c_group_elems);
      return hipGetLastError();
    case 25:  // 128x256x32, 4w, GN=4
      kernel_static_bk32_w16<IS_BF16, 4, 8, 2, 4, 0x0u, LAY_MODE>
          <<<dim3(max(1, m128_total * n_b256), grid_y), dim3(256), 16384, stream>>>(
              a, b, c, layout, wide, rows_or_cap, experts, n, k, out_mode,
              a_row_step, a_group_elems, c_row_step, c_group_elems);
      return hipGetLastError();
    case 26:  // 128x256x32, 8w (1x8 panels, 64 Acc/lane), GN=2
      kernel_static_bk32_w16<IS_BF16, 8, 8, 1, 2, 0x0u, LAY_MODE>
          <<<dim3(max(1, m128_total * n_b256), grid_y), dim3(512), 16384, stream>>>(
              a, b, c, layout, wide, rows_or_cap, experts, n, k, out_mode,
              a_row_step, a_group_elems, c_row_step, c_group_elems);
      return hipGetLastError();
    case 27:  // 128x256x64, 8w (1x8 panels, 32KiB LDS), GN=2
      kernel_static_bm128_bk64_w16<IS_BF16, 8, 1, 2, 0x0u, LAY_MODE>
          <<<dim3(max(1, m128_total * n_b256), grid_y), dim3(512), 32768, stream>>>(
              a, b, c, layout, wide, rows_or_cap, experts, n, k, out_mode,
              a_row_step, a_group_elems, c_row_step, c_group_elems);
      return hipGetLastError();
    case 28:  // 128x512x64, 8w (2x8 panels, 128 Acc/lane, 32KiB LDS), GN=0
      kernel_static_bm128_bk64_w16<IS_BF16, 8, 2, 0, 0x0u, LAY_MODE>
          <<<dim3(max(1, m128_total * n_b512), grid_y), dim3(512), 32768, stream>>>(
              a, b, c, layout, wide, rows_or_cap, experts, n, k, out_mode,
              a_row_step, a_group_elems, c_row_step, c_group_elems);
      return hipGetLastError();
    case 29:  // 128x512x64, 8w (2x8 panels, 128 Acc/lane, 32KiB LDS), GN=2
      kernel_static_bm128_bk64_w16<IS_BF16, 8, 2, 2, 0x0u, LAY_MODE>
          <<<dim3(max(1, m128_total * n_b512), grid_y), dim3(512), 32768, stream>>>(
              a, b, c, layout, wide, rows_or_cap, experts, n, k, out_mode,
              a_row_step, a_group_elems, c_row_step, c_group_elems);
      return hipGetLastError();
    default:
      break;
  }
  if constexpr (LAY_MODE == 0 || LAY_MODE == 1 || LAY_MODE == 2) {
    switch (eff) {
      case 30:  // SLIDER_BM16_BN128_BK32
        kernel_slider_w16<IS_BF16, 1, 1, 0, 0x00800000u, LAY_MODE>
            <<<dim3(slider_grid), dim3(256), 2048, stream>>>(
                a, b, c, layout, wide, rows_or_cap, experts, n, k, out_mode);
        return hipGetLastError();
      case 31:  // SLIDER_BM32_BN128_BK32
        kernel_slider_w16<IS_BF16, 2, 1, 0, 0x00800000u, LAY_MODE>
            <<<dim3(slider_grid), dim3(256), 4096, stream>>>(
                a, b, c, layout, wide, rows_or_cap, experts, n, k, out_mode);
        return hipGetLastError();
      case 32:  // SLIDER_BM64_BN128_BK32
        kernel_slider_w16<IS_BF16, 4, 1, 2, 0x00800000u, LAY_MODE>
            <<<dim3(slider_grid), dim3(256), 8192, stream>>>(
                a, b, c, layout, wide, rows_or_cap, experts, n, k, out_mode);
        return hipGetLastError();
      case 33:  // SLIDER_BM16_BN256_BK32
        kernel_slider_w16<IS_BF16, 1, 2, 0, 0x00800000u, LAY_MODE>
            <<<dim3(slider_grid), dim3(256), 2048, stream>>>(
                a, b, c, layout, wide, rows_or_cap, experts, n, k, out_mode);
        return hipGetLastError();
      case 34:  // SLIDER_BM32_BN256_BK32
        kernel_slider_w16<IS_BF16, 2, 2, 0, 0x00800000u, LAY_MODE>
            <<<dim3(slider_grid), dim3(256), 4096, stream>>>(
                a, b, c, layout, wide, rows_or_cap, experts, n, k, out_mode);
        return hipGetLastError();
      case 35:  // SLIDER_BM128_BN256_BK32
        kernel_slider_w16<IS_BF16, 8, 2, 2, 0x0u, LAY_MODE>
            <<<dim3(slider_grid), dim3(256), 16384, stream>>>(
                a, b, c, layout, wide, rows_or_cap, experts, n, k, out_mode);
        return hipGetLastError();
      case 36:  // SLIDER_ADAPT (16 KiB LDS covers all mx branches)
        kernel_slider_adapt_w16<IS_BF16, LAY_MODE>
            <<<dim3(slider_grid), dim3(256), 16384, stream>>>(
                a, b, c, layout, wide, rows_or_cap, experts, n, k, out_mode);
        return hipGetLastError();
      default:
        break;
    }
  }
  return hipErrorInvalidValue;
}

template <bool IS_BF16>
int dispatch_w16_impl(
    const uint16_t* a, const N32Word* b, void* out,
    const void* layout, const int* sorted, const int* ids, const int* padded,
    int rows, int experts, int n, int k, int mode, int blocks, int top_k, int block_rows,
    int sorted_capacity, int out_mode, int wide, void* workspace, int64_t ws_bytes,
    hipStream_t stream) {
  const int routing = mode & 0xF;
  const int sched_id = (mode >> 4) & 0xFF;
  if (rows <= 0 || experts <= 0 || n <= 0 || k <= 0) return hipSuccess;
  if ((n & 7) != 0 || (k & 31) != 0 || (k / 32) > 65535) return hipErrorInvalidValue;
  if (int64_t((n + 31) >> 5) * 2048 > 0x60000000LL) return hipErrorInvalidValue;

  // Dense (0), Grouped Strided (4: [M, G, K]), Batched 3D BMM (5: [B, M, K])
  if (routing == 0 || routing == 4 || routing == 5) {
    const int groups = (routing == 0) ? 1 : experts;
    const int m = (routing == 0) ? rows : (rows / groups);
    if (m <= 0) return hipSuccess;
    const int a_row_step = (routing == 4) ? groups : 1;
    const int tile_rows = min(m, 128);
    if ((int64_t(tile_rows - 1) * a_row_step + 1) * int64_t(k) * 2 > 0x7fffffffLL) {
      return hipErrorInvalidValue;
    }
    const int64_t a_group_elems = (routing == 4) ? int64_t(k) : (routing == 5 ? int64_t(m) * k : 0);
    const int c_row_step = (routing == 4) ? groups : 1;
    const int64_t c_group_elems = (routing == 4) ? int64_t(n) : (routing == 5 ? int64_t(m) * n : 0);

    int eff_sched = sched_id;
    if (eff_sched == 0) {
      if (m <= 48) {
        const int n32 = (n + 31) >> 5;
        const int n_tiles_total = n32 * groups;
        if (m >= 24 && n >= 256) eff_sched = 12;
        else if (n_tiles_total <= 32 && k >= 1024 && ws_bytes >= int64_t(groups) * n32 * 4 * m * 32 * 4) eff_sched = 9;
        else eff_sched = 3;
      } else if (m <= 64) {
        eff_sched = 20;
      } else if (m <= 256) {
        eff_sched = (k % 64 == 0 && n >= 2048) ? 22 : 21;
      } else {
        eff_sched = (k % 64 == 0 && n >= 4096) ? 27 : (k % 64 == 0 ? 22 : 24);
      }
    }

    if (eff_sched >= 1 && eff_sched <= 16) {
      auto* ws = static_cast<F32x4*>(workspace);
      if (m <= 16) {
        return dispatch_decode_w16<IS_BF16, 1>(a, b, out, ws, ws_bytes, m, groups, n, k, eff_sched, out_mode, a_row_step, a_group_elems, c_row_step, c_group_elems, stream);
      } else if (m <= 32) {
        return dispatch_decode_w16<IS_BF16, 2>(a, b, out, ws, ws_bytes, m, groups, n, k, eff_sched, out_mode, a_row_step, a_group_elems, c_row_step, c_group_elems, stream);
      } else if (m <= 48) {
        return dispatch_decode_w16<IS_BF16, 3>(a, b, out, ws, ws_bytes, m, groups, n, k, eff_sched, out_mode, a_row_step, a_group_elems, c_row_step, c_group_elems, stream);
      } else {
        return dispatch_decode_w16<IS_BF16, 4>(a, b, out, ws, ws_bytes, m, groups, n, k, eff_sched, out_mode, a_row_step, a_group_elems, c_row_step, c_group_elems, stream);
      }
    }

    if (routing == 0) {
      return launch_prefill_or_slider_w16<IS_BF16, 0>(
          a, b, out, nullptr, 0, m, 1, n, k, eff_sched, blocks, out_mode,
          a_row_step, a_group_elems, c_row_step, c_group_elems, stream);
    } else if (routing == 4) {
      return launch_prefill_or_slider_w16<IS_BF16, 4>(
          a, b, out, nullptr, 0, m, groups, n, k, eff_sched, blocks, out_mode,
          a_row_step, a_group_elems, c_row_step, c_group_elems, stream);
    } else {
      return launch_prefill_or_slider_w16<IS_BF16, 5>(
          a, b, out, nullptr, 0, m, groups, n, k, eff_sched, blocks, out_mode,
          a_row_step, a_group_elems, c_row_step, c_group_elems, stream);
    }
  }

  // Grouped Masked (1)
  if (routing == 1) {
    const int cap = rows / experts;
    if (cap <= 0) return hipSuccess;
    if (int64_t(min(cap, 128)) * int64_t(k) * 2 > 0x7fffffffLL) return hipErrorInvalidValue;
    int eff_sched = sched_id != 0 ? sched_id : (cap <= 16 ? 30 : (cap <= 32 ? 31 : 36));
    return launch_prefill_or_slider_w16<IS_BF16, 1>(
        a, b, out, layout, wide, cap, experts, n, k, eff_sched, blocks, out_mode, 1, 0, 1, 0, stream);
  }

  // Grouped Contiguous (2)
  if (routing == 2) {
    if (int64_t(min(rows, 128)) * int64_t(k) * 2 > 0x7fffffffLL) return hipErrorInvalidValue;
    int eff_sched = sched_id != 0 ? sched_id : 36;
    return launch_prefill_or_slider_w16<IS_BF16, 2>(
        a, b, out, layout, wide, rows, experts, n, k, eff_sched, blocks, out_mode, 1, 0, 1, 0, stream);
  }

  // Indexed MoE (3)
  if (routing == 3) {
    if ((sched_id == 0 || sched_id == 40) &&
        (block_rows == 16 || block_rows == 32 || block_rows == 64 || block_rows == 128)) {
      const int persistent_hint = (mode >> 12) & 0xFFFF;
      const int64_t max_tasks = int64_t(blocks) * ((n + 127) >> 7);
      const int grid_x = int(max(int64_t{1}, min(max_tasks, int64_t(persistent_hint > 0 ? persistent_hint : 240))));
      if (block_rows == 16) {
        kernel_indexed_slider_w16<IS_BF16, 1, 0x0u><<<dim3(grid_x), dim3(256), 2048, stream>>>(
            a, b, out, sorted, ids, padded, rows, experts, n, k, top_k, 16, sorted_capacity, blocks, out_mode);
      } else if (block_rows == 32) {
        kernel_indexed_slider_w16<IS_BF16, 2, 0x0u><<<dim3(grid_x), dim3(256), 4096, stream>>>(
            a, b, out, sorted, ids, padded, rows, experts, n, k, top_k, 32, sorted_capacity, blocks, out_mode);
      } else if (block_rows == 64) {
        kernel_indexed_slider_w16<IS_BF16, 4, 0x0u><<<dim3(grid_x), dim3(256), 8192, stream>>>(
            a, b, out, sorted, ids, padded, rows, experts, n, k, top_k, 64, sorted_capacity, blocks, out_mode);
      } else {
        kernel_indexed_slider_w16<IS_BF16, 8, 0x0u><<<dim3(grid_x), dim3(256), 16384, stream>>>(
            a, b, out, sorted, ids, padded, rows, experts, n, k, top_k, 128, sorted_capacity, blocks, out_mode);
      }
      return hipGetLastError();
    }
    if (sched_id != 0 || blocks > 65535) return hipErrorInvalidValue;
    w16_routed_fallback<IS_BF16, 3><<<dim3((n + 127) / 128, max(1, blocks), 1), dim3(256), 0, stream>>>(
        a, b, out, nullptr, 0, sorted, ids, padded, rows, experts, n, k, top_k, block_rows, sorted_capacity,
        out_mode, 1, 0, 1, 0);
    return hipGetLastError();
  }

  return hipErrorInvalidValue;
}

}  // namespace humming::hip

extern "C" int humming_pack_w16a16_n32(
    const void* src, void* dst, int e, int n, int k, hipStream_t stream) {
  using namespace humming::hip;
  if (e <= 0 || n <= 0 || k <= 0) return hipSuccess;
  if ((n & 7) != 0 || (k & 31) != 0 || (k / 32) > 65535) return hipErrorInvalidValue;
  auto s_ptr = static_cast<const uint32_t*>(src);
  auto d_ptr = static_cast<N32Word*>(dst);
  const int n_tiles = (n + 31) / 32;
  for (int e_off = 0; e_off < e; e_off += 32768) {
    const int chunk_e = min(32768, e - e_off);
    pack_w16a16_n32_kernel<<<dim3(n_tiles, k / 32, chunk_e), dim3(64), 0, stream>>>(
        s_ptr, d_ptr, n, k, e_off);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;
  }
  return hipSuccess;
}

extern "C" int humming_gemm_w16a16_n32(
    const void* a, const void* w, void* o,
    const void* layout, const int* sorted, const int* ids, const int* padded,
    int rows, int e, int n, int k, int mode, int blocks, int top_k, int block_rows,
    int sorted_capacity, int is_bf16, int out_mode, int wide,
    void* workspace, int64_t bytes, hipStream_t stream) {
  using namespace humming::hip;
  auto ai = static_cast<const uint16_t*>(a);
  auto wi = static_cast<const N32Word*>(w);
  if (is_bf16) {
    return dispatch_w16_impl<true>(
        ai, wi, o, layout, sorted, ids, padded, rows, e, n, k, mode, blocks, top_k,
        block_rows, sorted_capacity, out_mode, wide, workspace, bytes, stream);
  }
  return dispatch_w16_impl<false>(
      ai, wi, o, layout, sorted, ids, padded, rows, e, n, k, mode, blocks, top_k,
      block_rows, sorted_capacity, out_mode, wide, workspace, bytes, stream);
}
