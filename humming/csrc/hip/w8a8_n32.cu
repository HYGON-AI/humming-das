// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include <humming/mma/hip/mmac.cuh>
#include <type_traits>

namespace humming::hip {

using N32Word = unsigned __attribute__((ext_vector_type(4)));
using U16x8 = unsigned short __attribute__((ext_vector_type(8)));

union W8Reg16 {
  N32Word u4;
  I32x2 half[2];
};

#if defined(HUMMING_TARGET_GFX938) || defined(__gfx938__)
constexpr int kDefaultW8CUs = 64;
#else
constexpr int kDefaultW8CUs = 80;
#endif

// ============================================================================
// Multi-format MMAC Trait:
//   FMT 0: INT8 x INT8   (gfx936 & gfx938)
//   FMT 1: E4M3 x E4M3   (gfx938 native FP8)
//   FMT 2: E5M2 x E4M3   (gfx938 native FP8)
//   FMT 3: E4M3 x E5M2   (gfx938 native FP8)
//   FMT 4: E5M2 x E5M2   (gfx938 native FP8)
// ============================================================================
template <int FMT>
struct W8Fmt;

template <>
struct W8Fmt<0> {
  using Acc = I32x4;
  static __device__ __forceinline__ Acc zero() { return {0, 0, 0, 0}; }
  static __device__ __forceinline__ Acc mma(I32x2 a, I32x2 b, Acc c) {
    return mmac_i8(a, b, c);
  }
};

#if !defined(HUMMING_TARGET_GFX936)
template <bool A_BF8, bool B_BF8>
struct W8Fp8Base {
  using Acc = F32x4;
  static __device__ __forceinline__ Acc zero() { return {0.0f, 0.0f, 0.0f, 0.0f}; }
  static __device__ __forceinline__ Acc mma(I32x2 a, I32x2 b, Acc c) {
#if defined(__gfx938__) && defined(__HIP_DEVICE_COMPILE__)
    return mmac_fp8<A_BF8, B_BF8>(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
  }
};

template <> struct W8Fmt<1> : W8Fp8Base<false, false> {};
template <> struct W8Fmt<2> : W8Fp8Base<true,  false> {};
template <> struct W8Fmt<3> : W8Fp8Base<false, true>  {};
template <> struct W8Fmt<4> : W8Fp8Base<true,  true>  {};
#endif

// ============================================================================
// Buffer Resource Descriptors & Synchronization Helpers
// ============================================================================
__device__ __forceinline__ N32Word w8_rsrc_a(const void* ptr, int stride, uint32_t size_bytes) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  uint32_t hi = uint32_t(addr >> 32);
  if (((stride ^ (stride - 1)) == 0) || ((stride & 128) == 0)) {
    hi |= (1u << 30) | ((uint32_t(stride) & 0x3fffu) << 16);
  }
  return {
      uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(addr))),
      uint32_t(__builtin_amdgcn_readfirstlane(hi)),
      size_bytes,
      0x00020000u};
}

template <uint32_t B_FLAGS>
__device__ __forceinline__ N32Word w8_rsrc_b(const void* ptr) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  return {
      uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(addr))),
      uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(addr >> 32))) | B_FLAGS,
      0x80000000u,
      0x00020000u};
}

__device__ __forceinline__ N32Word w8_rsrc_c(const void* ptr, uint32_t size_bytes) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  return {
      uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(addr))),
      uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(addr >> 32))),
      size_bytes,
      0x00020000u};
}

__device__ __forceinline__ void w8_sync_cta() {
  __builtin_amdgcn_sched_barrier(0);
  asm volatile("s_barrier" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
}

template <int REMAINING, bool BARRIER = false>
__device__ __forceinline__ void wait_w8_loads() {
  __builtin_amdgcn_sched_barrier(0);
  if constexpr (BARRIER) {
    asm volatile("s_waitcnt vmcnt(%0)\n\ts_barrier" ::"i"(REMAINING) : "memory");
  } else {
    asm volatile("s_waitcnt vmcnt(%0)" ::"i"(REMAINING) : "memory");
  }
  __builtin_amdgcn_sched_barrier(0);
}

template <typename Out>
__device__ __forceinline__ uint32_t pack_out_pair_w8(float v0, float v1) {
  if constexpr (std::is_same_v<Out, hip_bfloat16>) {
#if defined(__gfx938__) && defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(uint32_t, __builtin_hcu_cvt_pk_bf16_f32(0, v0, 0, v1, false));
#else
    uint32_t u0 = __builtin_bit_cast(uint32_t, v0);
    uint32_t u1 = __builtin_bit_cast(uint32_t, v1);
    u0 += 0x7fffu + ((u0 >> 16) & 1u);
    u1 += 0x7fffu + ((u1 >> 16) & 1u);
    return (u0 >> 16) | (u1 & 0xffff0000u);
#endif
  } else {
    __half h0 = __float2half(v0);
    __half h1 = __float2half(v1);
    uint16_t r0 = __builtin_bit_cast(uint16_t, h0);
    uint16_t r1 = __builtin_bit_cast(uint16_t, h1);
    return uint32_t(r0) | (uint32_t(r1) << 16);
  }
}

// ============================================================================
// 1. Custom W8A8 N32 Even/Odd Column-Interleaved Weight Packing
//    Physical layout: [E, K/64, ceil(N/32), 2 (half_k=0,1), 64 (lane)] of N32Word (16B)
//    Each (k64, n32) tile is 2048 bytes:
//      +0..1023    : half_k=0 (K=0..31),  {col_even[8B], col_odd[8B]}
//      +1024..2047 : half_k=1 (K=32..63), {col_even[8B], col_odd[8B]}
//    Gives 0 unpack ALU instructions and 8 contiguous output columns per lane!
// ============================================================================
template <bool XOR_SIGN>
__global__ __launch_bounds__(64) void pack_w8a8_n32_kernel(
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
  const int64_t wstride = k >> 2;
  const int64_t idx0 = (int64_t(e) * n + col) * wstride + int64_t(h) * 16 + g * 4;
  const int64_t idx1 = idx0 + wstride;
  constexpr uint32_t kFlip = XOR_SIGN ? 0x80808080u : 0u;
  // Padding is signed zero even for offset-binary checkpoints.
  N32Word v0 = {}, v1 = {};
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    v0[j] = col < n ? (src[idx0 + j] ^ kFlip) : 0u;
    v1[j] = col < n ? (src[idx0 + 2 + j] ^ kFlip) : 0u;
    v0[j + 2] = col + 1 < n ? (src[idx1 + j] ^ kFlip) : 0u;
    v1[j + 2] = col + 1 < n ? (src[idx1 + 2 + j] ^ kFlip) : 0u;
  }

  const int64_t dst_base = ((int64_t(e) * (k >> 6) + h) * ((n + 31) >> 5) + t) * 128;
  dst[dst_base + lane] = v0;
  dst[dst_base + 64 + lane] = v1;
}

// ============================================================================
// 2. Tile Lookup & Swizzling (Arbitrary 1 <= E <= 65535, LAY_MODE 0/1/2)
// ============================================================================
template <typename Count, bool ML_INNER>
__device__ __forceinline__ void lookup_csr_w8(
    const Count* __restrict__ offsets,
    int total_rows,
    int experts,
    int n_blocks,
    int cta_id,
    int& expert,
    int& m_start,
    int& m_valid,
    int& bx) {
  const int lane = threadIdx.x & 63;
  int cum_prev = 0;
  int found_e = -1, found_start = 0, found_valid = 0, found_bx = 0;

  for (int e_base = 0; e_base < experts; e_base += 64) {
    const int e = e_base + lane;
    int e_start = 0, e_live = 0, e_tiles = 0;
    if (e < experts) {
      int64_t s64 = max(int64_t{0}, min(int64_t(total_rows), static_cast<int64_t>(offsets[e])));
      int64_t e64 = max(s64, min(int64_t(total_rows), static_cast<int64_t>(offsets[e + 1])));
      e_start = int(s64);
      e_live = int(e64 - s64);
      e_tiles = (e_live + 127) >> 7;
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
    const bool hit = (e < experts) && (ctas_e > 0) && (cta_id >= e_cta_start) && (cta_id < e_cta_end);
    const uint64_t mask = __ballot(hit);
    if (mask != 0ULL) {
      const int src = __ffsll(static_cast<unsigned long long>(mask)) - 1;
      const int hit_e = e_base + src;
      const int hit_start = __shfl(e_start, src, 64);
      const int hit_live = __shfl(e_live, src, 64);
      const int hit_tiles = __shfl(e_tiles, src, 64);
      const int hit_local = cta_id - __shfl(e_cta_start, src, 64);
      int hit_m_tile, hit_bx;
      if constexpr (ML_INNER) {
        hit_bx = hit_local / hit_tiles;
        hit_m_tile = hit_local - hit_bx * hit_tiles;
      } else {
        hit_m_tile = hit_local / n_blocks;
        hit_bx = hit_local - hit_m_tile * n_blocks;
      }
      found_e = hit_e;
      found_start = hit_start + hit_m_tile * 128;
      found_valid = min(128, hit_live - hit_m_tile * 128);
      found_bx = hit_bx;
      break;
    }
    cum_prev += __shfl(prefix, 63, 64);
    if (cta_id < cum_prev) break;
  }
  expert = __builtin_amdgcn_readfirstlane(found_e);
  m_start = __builtin_amdgcn_readfirstlane(found_start);
  m_valid = __builtin_amdgcn_readfirstlane(found_valid);
  bx = __builtin_amdgcn_readfirstlane(found_bx);
}

template <typename Count, bool ML_INNER>
__device__ __forceinline__ void lookup_masked_w8(
    const Count* __restrict__ counts,
    int capacity,
    int experts,
    int n_blocks,
    int cta_id,
    int& expert,
    int& m_start,
    int& m_valid,
    int& bx) {
  const int lane = threadIdx.x & 63;
  int cum_prev = 0;
  int found_e = -1, found_start = 0, found_valid = 0, found_bx = 0;

  for (int e_base = 0; e_base < experts; e_base += 64) {
    const int e = e_base + lane;
    int e_live = 0, e_tiles = 0;
    if (e < experts) {
      e_live = int(max(int64_t{0}, min(int64_t(capacity), static_cast<int64_t>(counts[e]))));
      e_tiles = (e_live + 127) >> 7;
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
    const bool hit = (e < experts) && (ctas_e > 0) && (cta_id >= e_cta_start) && (cta_id < e_cta_end);
    const uint64_t mask = __ballot(hit);
    if (mask != 0ULL) {
      const int src = __ffsll(static_cast<unsigned long long>(mask)) - 1;
      const int hit_e = e_base + src;
      const int hit_live = __shfl(e_live, src, 64);
      const int hit_tiles = __shfl(e_tiles, src, 64);
      const int hit_local = cta_id - __shfl(e_cta_start, src, 64);
      int hit_m_tile, hit_bx;
      if constexpr (ML_INNER) {
        hit_bx = hit_local / hit_tiles;
        hit_m_tile = hit_local - hit_bx * hit_tiles;
      } else {
        hit_m_tile = hit_local / n_blocks;
        hit_bx = hit_local - hit_m_tile * n_blocks;
      }
      found_e = hit_e;
      found_start = hit_e * capacity + hit_m_tile * 128;
      found_valid = min(128, hit_live - hit_m_tile * 128);
      found_bx = hit_bx;
      break;
    }
    cum_prev += __shfl(prefix, 63, 64);
    if (cta_id < cum_prev) break;
  }
  expert = __builtin_amdgcn_readfirstlane(found_e);
  m_start = __builtin_amdgcn_readfirstlane(found_start);
  m_valid = __builtin_amdgcn_readfirstlane(found_valid);
  bx = __builtin_amdgcn_readfirstlane(found_bx);
}

template <typename Count, int BM, int SHIFT, int LAY_MODE>
__device__ __forceinline__ int slider_expert_span_w8(
    const Count* __restrict__ layout, int rows_or_cap, int e, int& first_row, int& live_rows) {
  if constexpr (LAY_MODE == 0) {
    first_row = 0;
    live_rows = e == 0 ? rows_or_cap : 0;
  } else if constexpr (LAY_MODE == 1) {
    first_row = e * rows_or_cap;
    live_rows = int(max(int64_t{0}, min(int64_t(rows_or_cap), static_cast<int64_t>(layout[e]))));
  } else {
    int64_t s64 = max(int64_t{0}, min(int64_t(rows_or_cap), static_cast<int64_t>(layout[e])));
    int64_t e64 = max(s64, min(int64_t(rows_or_cap), static_cast<int64_t>(layout[e + 1])));
    first_row = int(s64);
    live_rows = int(e64 - s64);
  }
  return (live_rows + (BM - 1)) >> SHIFT;
}

template <typename Count, int LAY_MODE>
__device__ __forceinline__ int slider_max_live_w8(
    const Count* __restrict__ layout, int rows_or_cap, int experts) {
  if constexpr (LAY_MODE == 0) {
    return rows_or_cap;
  } else {
    const int lane = threadIdx.x & 63;
    int mx = 0;
    for (int e_base = 0; e_base < experts; e_base += 64) {
      const int e = e_base + lane;
      int dummy_first = 0, lv = 0;
      if (e < experts) {
        slider_expert_span_w8<Count, 16, 4, LAY_MODE>(layout, rows_or_cap, e, dummy_first, lv);
      }
      mx = max(mx, lv);
    }
#pragma unroll
    for (int sh = 32; sh >= 1; sh >>= 1) mx = max(mx, __shfl_xor(mx, sh, 64));
    return __builtin_amdgcn_readfirstlane(mx);
  }
}

__device__ __forceinline__ void swizzle_expert_tile_w8(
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

template <typename Count, int BM, int SHIFT, int LAY_MODE>
__device__ __forceinline__ void resolve_task_swizzled_w8(
    const Count* __restrict__ layout, int rows_or_cap, int experts, int n_blocks, int group_n,
    int task, int& expert, int& m_start, int& m_valid, int& bx, int& total_tasks) {
  if constexpr (LAY_MODE == 0) {
    const int e_tiles = (rows_or_cap + (BM - 1)) >> SHIFT;
    total_tasks = e_tiles * n_blocks;
    if (task >= total_tasks || rows_or_cap <= 0) {
      expert = -1;
      return;
    }
    int m_tile, hbx;
    swizzle_expert_tile_w8(task, e_tiles, n_blocks, group_n, m_tile, hbx);
    expert = 0;
    m_start = __builtin_amdgcn_readfirstlane(m_tile * BM);
    m_valid = __builtin_amdgcn_readfirstlane(min(BM, rows_or_cap - m_start));
    bx = __builtin_amdgcn_readfirstlane(hbx);
  } else if (experts <= 64) {
    const int lane = threadIdx.x & 63;
    int e_first = 0, e_live = 0, e_tiles = 0;
    if (lane < experts) {
      e_tiles = slider_expert_span_w8<Count, BM, SHIFT, LAY_MODE>(layout, rows_or_cap, lane, e_first, e_live);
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
      swizzle_expert_tile_w8(local_id, hit_tiles, n_blocks, group_n, m_tile, hbx);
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
        e_tiles = slider_expert_span_w8<Count, BM, SHIFT, LAY_MODE>(layout, rows_or_cap, e, e_first, e_live);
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
        swizzle_expert_tile_w8(local_id, hit_tiles, n_blocks, group_n, m_tile, hbx);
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

template <typename Count, int BM, int SHIFT, int LAY_MODE>
__device__ __forceinline__ int decode_count_tiles_w8(
    const Count* __restrict__ layout, int rows_or_cap, int experts, int lane,
    int& lane_first_64, int& lane_live_64, int& cum_64) {
  if constexpr (LAY_MODE == 0) {
    lane_first_64 = 0;
    lane_live_64 = rows_or_cap;
    cum_64 = (rows_or_cap + (BM - 1)) >> SHIFT;
    return cum_64;
  } else if (experts <= 64) {
    int t = 0;
    lane_first_64 = 0;
    lane_live_64 = 0;
    if (lane < experts) {
      t = slider_expert_span_w8<Count, BM, SHIFT, LAY_MODE>(
          layout, rows_or_cap, lane, lane_first_64, lane_live_64);
    }
    int p = t;
#pragma unroll
    for (int sh = 1; sh < 64; sh <<= 1) {
      int up = __shfl_up(p, sh, 64);
      if (lane >= sh) p += up;
    }
    cum_64 = p;
    return __builtin_amdgcn_readfirstlane(__shfl(p, 63, 64));
  } else {
    int total = 0;
    for (int e_base = 0; e_base < experts; e_base += 64) {
      int e = e_base + lane, f = 0, lv = 0, t = 0;
      if (e < experts) {
        t = slider_expert_span_w8<Count, BM, SHIFT, LAY_MODE>(layout, rows_or_cap, e, f, lv);
      }
      int p = t;
#pragma unroll
      for (int sh = 1; sh < 64; sh <<= 1) {
        int up = __shfl_up(p, sh, 64);
        if (lane >= sh) p += up;
      }
      total += __shfl(p, 63, 64);
    }
    return __builtin_amdgcn_readfirstlane(total);
  }
}

template <typename Count, int BM, int SHIFT, int LAY_MODE>
__device__ __forceinline__ void decode_resolve_tile_w8(
    const Count* __restrict__ layout, int rows_or_cap, int experts, int lane,
    int lane_first_64, int lane_live_64, int cum_64,
    int tile, int& expert, int& first_row, int& live, int& m_off) {
  if constexpr (LAY_MODE == 0) {
    expert = 0;
    first_row = 0;
    live = rows_or_cap;
    m_off = tile * BM;
  } else if (experts <= 64) {
    uint64_t mask = __ballot(lane < experts && cum_64 > tile);
    int src = __ffsll(static_cast<unsigned long long>(mask)) - 1;
    expert = __builtin_amdgcn_readfirstlane(src);
    first_row = __builtin_amdgcn_readfirstlane(__shfl(lane_first_64, expert, 64));
    live = __builtin_amdgcn_readfirstlane(__shfl(lane_live_64, expert, 64));
    int end_t = __builtin_amdgcn_readfirstlane(__shfl(cum_64, expert, 64));
    int start_t = end_t - ((live + (BM - 1)) >> SHIFT);
    m_off = (tile - start_t) * BM;
  } else {
    int cum_prev = 0;
    for (int e_base = 0; e_base < experts; e_base += 64) {
      int e = e_base + lane, f = 0, lv = 0, t = 0;
      if (e < experts) {
        t = slider_expert_span_w8<Count, BM, SHIFT, LAY_MODE>(layout, rows_or_cap, e, f, lv);
      }
      int p = t;
#pragma unroll
      for (int sh = 1; sh < 64; sh <<= 1) {
        int up = __shfl_up(p, sh, 64);
        if (lane >= sh) p += up;
      }
      uint64_t mask = __ballot(e < experts && (cum_prev + p) > tile);
      if (mask != 0ULL) {
        int src = __ffsll(static_cast<unsigned long long>(mask)) - 1;
        expert = __builtin_amdgcn_readfirstlane(e_base + src);
        first_row = __builtin_amdgcn_readfirstlane(__shfl(f, src, 64));
        live = __builtin_amdgcn_readfirstlane(__shfl(lv, src, 64));
        int end_t = cum_prev + __builtin_amdgcn_readfirstlane(__shfl(p, src, 64));
        int start_t = end_t - ((live + (BM - 1)) >> SHIFT);
        m_off = (tile - start_t) * BM;
        return;
      }
      cum_prev += __shfl(p, 63, 64);
    }
  }
}

// ============================================================================
// 3. Unified Double-Buffered BK=64 Tile Engine
//    Supports M_TILES in {1, 2, 4, 8}, N_WAVES in {4, 8}, N_PER_WAVE in {1, 2}.
//    BUF_BYTES = M_TILES * 1024 (2KB total LDS for BM=16 up to 16KB for BM=128).
// ============================================================================
template <int M_TILES, int BUF, int BUF_BYTES = M_TILES * 1024>
__device__ __forceinline__ void w8_read_a_lds(
    W8Reg16 (&a_reg)[M_TILES], uint32_t lds_base, int row, int cg) {
  const uint32_t off = lds_base + uint32_t(BUF * BUF_BYTES + row * 64 + ((cg ^ ((row >> 1) & 3)) * 16));
  static_assert((M_TILES >= 1 && M_TILES <= 4) || M_TILES == 8);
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

template <int N_PER_WAVE>
__device__ __forceinline__ void w8_load_b(
    W8Reg16* dst, uint32_t b_lane, N32Word br, uint32_t soff) {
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

template <int FMT, int M_TILES, int N_PER_WAVE, int NG, int GRP, bool FIRST>
__device__ __forceinline__ void w8_mma_half(
    const W8Reg16 (&a_reg)[M_TILES],
    const W8Reg16& b_k0,
    const W8Reg16& b_k1,
    typename W8Fmt<FMT>::Acc (&acc)[M_TILES][2 * N_PER_WAVE]) {
  using Trait = W8Fmt<FMT>;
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

template <int MI_PAIR, int BUF, int BUF_BYTES>
__device__ __forceinline__ void w8_read_a_lds_pair(
    W8Reg16 (&dst)[2], uint32_t lds_base, int row, int cg) {
  const uint32_t off = lds_base + uint32_t(BUF * BUF_BYTES + row * 64 + ((cg ^ ((row >> 1) & 3)) * 16));
  if constexpr (MI_PAIR == 0) {
    asm volatile("ds_read_b128 %0, %2 offset:0\n\t"
                 "ds_read_b128 %1, %2 offset:1024\n"
                 : "=&v"(dst[0].u4), "=&v"(dst[1].u4) : "v"(off) : "memory");
  } else if constexpr (MI_PAIR == 1) {
    asm volatile("ds_read_b128 %0, %2 offset:2048\n\t"
                 "ds_read_b128 %1, %2 offset:3072\n"
                 : "=&v"(dst[0].u4), "=&v"(dst[1].u4) : "v"(off) : "memory");
  } else if constexpr (MI_PAIR == 2) {
    asm volatile("ds_read_b128 %0, %2 offset:4096\n\t"
                 "ds_read_b128 %1, %2 offset:5120\n"
                 : "=&v"(dst[0].u4), "=&v"(dst[1].u4) : "v"(off) : "memory");
  } else {
    static_assert(MI_PAIR == 3);
    asm volatile("ds_read_b128 %0, %2 offset:6144\n\t"
                 "ds_read_b128 %1, %2 offset:7168\n"
                 : "=&v"(dst[0].u4), "=&v"(dst[1].u4) : "v"(off) : "memory");
  }
  __builtin_amdgcn_sched_barrier(0);
}

template <int MI_PAIR, int SUB_HALF>
__device__ __forceinline__ void w8_read_a_lds_pair_off(
    W8Reg16 (&dst)[2], uint32_t cur_a_off) {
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

template <int FMT, int MI_BASE, bool FIRST>
__device__ __forceinline__ void w8_mma_pair(
    const W8Reg16 (&a_pair)[2], const W8Reg16* r,
    typename W8Fmt<FMT>::Acc (&acc)[8][4]) {
  using Trait = W8Fmt<FMT>;
#pragma unroll
  for (int ng = 0; ng < 2; ++ng) {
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
  for (int ng = 0; ng < 2; ++ng) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
#pragma unroll
      for (int mi = MI_BASE; mi < MI_BASE + 2; ++mi) {
        acc[mi][ng * 2 + p] = Trait::mma(a_pair[mi - MI_BASE].half[1], r[ng * 2 + 1].half[p], acc[mi][ng * 2 + p]);
      }
    }
  }
}

template <int FMT, int N_WAVES, int M_TILES, int N_PER_WAVE, int CUR, bool FIRST>
__device__ __forceinline__ void w8_k_step(
    int s, int stages, uint32_t next_b_soff,
    uint32_t lds_base, int wave, int row, int cg,
    uint32_t av0, uint32_t av1, N32Word ar,
    uint32_t b_lane, N32Word br,
    W8Reg16 (&a_reg)[M_TILES],
    W8Reg16 (&packed)[2][2 * N_PER_WAVE],
    typename W8Fmt<FMT>::Acc (&acc)[M_TILES][2 * N_PER_WAVE]) {
  constexpr int NXT = CUR ^ 1;
  constexpr int BUF_BYTES = M_TILES * 1024;
  constexpr int HALF_M = (M_TILES + 1) / 2;

  w8_read_a_lds<M_TILES, CUR, BUF_BYTES>(a_reg, lds_base, row, cg);
  W8Reg16* r = packed[CUR];
  if constexpr (N_PER_WAVE == 1) {
    asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(r[0].u4), "+v"(r[1].u4) :: "memory");
  } else {
    asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(r[0].u4), "+v"(r[1].u4), "+v"(r[2].u4), "+v"(r[3].u4) :: "memory");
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
    w8_load_b<N_PER_WAVE>(packed[NXT], b_lane, br, next_b_soff);
  }

  asm volatile("s_waitcnt lgkmcnt(%0)\n" : : "n"(M_TILES - HALF_M) : "memory");
  __builtin_amdgcn_sched_barrier(0);
  w8_mma_half<FMT, M_TILES, N_PER_WAVE, 0, 0, FIRST>(a_reg, r[0], r[1], acc);
  if constexpr (M_TILES > 1) {
    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    w8_mma_half<FMT, M_TILES, N_PER_WAVE, 0, 1, FIRST>(a_reg, r[0], r[1], acc);
  }
  if constexpr (N_PER_WAVE == 2) {
    w8_mma_half<FMT, M_TILES, N_PER_WAVE, 1, 0, FIRST>(a_reg, r[2], r[3], acc);
    if constexpr (M_TILES > 1) {
      w8_mma_half<FMT, M_TILES, N_PER_WAVE, 1, 1, FIRST>(a_reg, r[2], r[3], acc);
    }
  }

  if (s + 1 < stages) {
    if constexpr (N_PER_WAVE == 1) {
      asm volatile("s_waitcnt vmcnt(2)\n" ::: "memory");
    } else {
      asm volatile("s_waitcnt vmcnt(4)\n" ::: "memory");
    }
    w8_sync_cta();
  }
}

// The scaled INT8 GEMM epilogue rounds the FP32 scale product first.
// NT hipBLASLt rounds the product of token and channel scales first.
template <int FMT, typename Out, int Layout = 0>
constexpr bool kDenseScaleFirst =
    FMT == 0 && Layout == 0 && std::is_same_v<Out, hip_bfloat16>;

template <bool SCALE_FIRST>
__device__ __forceinline__ float w8_rescale(float acc, float sx, float sw) {
  if constexpr (SCALE_FIRST) return acc * (sx * sw);
  return acc * sx * sw;
}

template <int FMT, int N_WAVES, int CUR, bool FIRST>
__device__ __forceinline__ void w8_k_step_m8_fast(
    int s, int stages, uint32_t next_b_soff, uint32_t lds_base, int wave, int row, int cg,
    uint32_t av0, uint32_t av1, N32Word ar, uint32_t b_lane, N32Word br,
    W8Reg16 (&a_buf)[2][2], W8Reg16 (&packed)[2][4],
    typename W8Fmt<FMT>::Acc (&acc)[8][4]) {
  constexpr int NXT = CUR ^ 1;
  constexpr int A_LDS_LOADS = N_WAVES == 8 ? 1 : 2;
  static_assert(N_WAVES == 4 || N_WAVES == 8);

  w8_read_a_lds_pair<0, CUR, 8192>(a_buf[0], lds_base, row, cg);
  w8_read_a_lds_pair<1, CUR, 8192>(a_buf[1], lds_base, row, cg);
  W8Reg16* r = packed[CUR];
  if (s + 1 < stages) {
    const uint32_t soff_a = uint32_t((s + 1) * 64);
    const uint32_t buf_base = lds_base + uint32_t(NXT * 8192);
    const uint32_t m0_0 = buf_base + uint32_t(wave * 1024);
    asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                 : : "v"(av0), "s"(m0_0), "s"(ar), "s"(soff_a) : "memory");
    if constexpr (N_WAVES == 4) {
      const uint32_t m0_1 = buf_base + uint32_t((wave + 4) * 1024);
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                   : : "v"(av1), "s"(m0_1), "s"(ar), "s"(soff_a) : "memory");
    }
    __builtin_amdgcn_sched_barrier(0);
    w8_load_b<2>(packed[NXT], b_lane, br, next_b_soff);
    if constexpr (A_LDS_LOADS + 4 == 6) {
      asm volatile("s_waitcnt vmcnt(6)\n" ::: "memory");
    } else {
      asm volatile("s_waitcnt vmcnt(5)\n" ::: "memory");
    }
  } else {
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
  }
  asm volatile("" : "+v"(r[0].u4), "+v"(r[1].u4), "+v"(r[2].u4), "+v"(r[3].u4) :: "memory");
  __builtin_amdgcn_sched_barrier(0);

  asm volatile("s_waitcnt lgkmcnt(2)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  w8_mma_pair<FMT, 0, FIRST>(a_buf[0], r, acc);
  w8_read_a_lds_pair<2, CUR, 8192>(a_buf[0], lds_base, row, cg);
  asm volatile("s_waitcnt lgkmcnt(2)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  w8_mma_pair<FMT, 2, FIRST>(a_buf[1], r, acc);
  w8_read_a_lds_pair<3, CUR, 8192>(a_buf[1], lds_base, row, cg);
  asm volatile("s_waitcnt lgkmcnt(2)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  w8_mma_pair<FMT, 4, FIRST>(a_buf[0], r, acc);
  asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  w8_mma_pair<FMT, 6, FIRST>(a_buf[1], r, acc);

  if (s + 1 < stages) {
    asm volatile("s_waitcnt vmcnt(4)\n" ::: "memory");
    w8_sync_cta();
  }
}

template <int FMT, bool FIRST>
__device__ __forceinline__ void w8_k_step_nw8_bk128(
    int s, int stages128, uint32_t b_soff_sub1, uint32_t b_soff_next0,
    uint32_t lds_base, uint32_t cur_lds_off, int wave, int row, int cg, uint32_t av0, N32Word ar,
    uint32_t b_lane, N32Word br, W8Reg16 (&a_buf)[2][2],
    W8Reg16 (&packed)[2][4], typename W8Fmt<FMT>::Acc (&acc)[8][4]) {
  const uint32_t cur_a_off = lds_base + cur_lds_off + uint32_t(row * 64 + ((cg ^ ((row >> 1) & 3)) * 16));

  w8_read_a_lds_pair_off<0, 0>(a_buf[0], cur_a_off);
  w8_read_a_lds_pair_off<1, 0>(a_buf[1], cur_a_off);
  w8_load_b<2>(packed[1], b_lane, br, b_soff_sub1);
  asm volatile("s_waitcnt vmcnt(4)\n"
               : "+v"(packed[0][0].u4), "+v"(packed[0][1].u4),
                 "+v"(packed[0][2].u4), "+v"(packed[0][3].u4) :: "memory");
  __builtin_amdgcn_sched_barrier(0);

  asm volatile("s_waitcnt lgkmcnt(2)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  w8_mma_pair<FMT, 0, FIRST>(a_buf[0], packed[0], acc);
  w8_read_a_lds_pair_off<2, 0>(a_buf[0], cur_a_off);
  asm volatile("s_waitcnt lgkmcnt(2)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  w8_mma_pair<FMT, 2, FIRST>(a_buf[1], packed[0], acc);
  w8_read_a_lds_pair_off<3, 0>(a_buf[1], cur_a_off);
  asm volatile("s_waitcnt lgkmcnt(2)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  w8_mma_pair<FMT, 4, FIRST>(a_buf[0], packed[0], acc);
  asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  w8_mma_pair<FMT, 6, FIRST>(a_buf[1], packed[0], acc);

  w8_read_a_lds_pair_off<0, 1>(a_buf[0], cur_a_off);
  w8_read_a_lds_pair_off<1, 1>(a_buf[1], cur_a_off);
  if (s + 1 < stages128) {
    const uint32_t nxt_base = lds_base + (cur_lds_off ^ 16384u);
    const uint32_t soff_a0 = uint32_t((s + 1) * 128);
    const uint32_t soff_a1 = soff_a0 + 64u;
    const uint32_t m0_0 = nxt_base + uint32_t(wave * 1024);
    const uint32_t m0_1 = nxt_base + 8192u + uint32_t(wave * 1024);
    asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                 : : "v"(av0), "s"(m0_0), "s"(ar), "s"(soff_a0) : "memory");
    asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                 : : "v"(av0), "s"(m0_1), "s"(ar), "s"(soff_a1) : "memory");
    __builtin_amdgcn_sched_barrier(0);
    w8_load_b<2>(packed[0], b_lane, br, b_soff_next0);
    asm volatile("s_waitcnt vmcnt(6)\n" ::: "memory");
  } else {
    asm volatile("s_waitcnt vmcnt(0)\n"
                 : "=v"(packed[0][0].u4), "=v"(packed[0][1].u4),
                   "=v"(packed[0][2].u4), "=v"(packed[0][3].u4)
                 :: "memory");
  }
  asm volatile("" : "+v"(packed[1][0].u4), "+v"(packed[1][1].u4),
               "+v"(packed[1][2].u4), "+v"(packed[1][3].u4) :: "memory");
  __builtin_amdgcn_sched_barrier(0);

  asm volatile("s_waitcnt lgkmcnt(2)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  w8_mma_pair<FMT, 0, false>(a_buf[0], packed[1], acc);
  w8_read_a_lds_pair_off<2, 1>(a_buf[0], cur_a_off);
  asm volatile("s_waitcnt lgkmcnt(2)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  w8_mma_pair<FMT, 2, false>(a_buf[1], packed[1], acc);
  w8_read_a_lds_pair_off<3, 1>(a_buf[1], cur_a_off);
  asm volatile("s_waitcnt lgkmcnt(2)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  w8_mma_pair<FMT, 4, false>(a_buf[0], packed[1], acc);
  asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  w8_mma_pair<FMT, 6, false>(a_buf[1], packed[1], acc);

  if (s + 1 < stages128) {
    asm volatile("s_waitcnt vmcnt(4)\n" ::: "memory");
    w8_sync_cta();
  }
}

template <int FMT, typename Out, uint32_t B_FLAGS, bool SCALE_FIRST>
__device__ __forceinline__ void compute_w8a8_nw8_bk128(
    const uint8_t* __restrict__ a_ptr,
    const N32Word* __restrict__ b_ptr,
    const float* __restrict__ sa_ptr,
    const float* __restrict__ sb_ptr,
    Out* __restrict__ c_ptr,
    int expert, int m_start, int m_valid, int bx, int n, int k, uint8_t* smem) {
  if (m_valid <= 0) return;
  const int stages = k >> 6;
  const int stages128 = k >> 7;
  if (stages128 <= 0) return;
  constexpr int BN = 512;
  const int tid = int(threadIdx.x);
  const int lane = tid & 63;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int row = lane & 15;
  const int cg = lane >> 4;
  const uint32_t lds_base = uint32_t(reinterpret_cast<uintptr_t>(smem));

  N32Word ar = w8_rsrc_a(a_ptr + int64_t(m_start) * k, k, uint32_t(m_valid) * uint32_t(k));
  const int r0 = tid >> 2;
  const int cr0 = r0 < m_valid ? r0 : (m_valid - 1);
  const uint32_t av0 = uint32_t(cr0) * uint32_t(k) + uint32_t(((tid & 3) ^ ((r0 >> 1) & 3)) * 16);

  const int n32 = (n + 31) >> 5;
  const N32Word* be = b_ptr + int64_t(expert) * stages * n32 * 128;
  N32Word br = w8_rsrc_b<B_FLAGS>(be);
  const uint32_t b_lane = uint32_t(lane * 16);
  const int raw_nt = bx * 16 + wave * 2;
  const int safe_nt = min(raw_nt, max(0, n32 - 2));
  const uint32_t b_n_base_bytes = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(safe_nt * 2048)));
  const uint32_t b_k_stride_bytes = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(n32 * 2048)));

  typename W8Fmt<FMT>::Acc acc[8][4];
  W8Reg16 packed[2][4];
  W8Reg16 a_buf[2][2];

  const uint32_t m0_0 = lds_base + uint32_t(wave * 1024);
  const uint32_t m0_1 = lds_base + 8192u + uint32_t(wave * 1024);
  asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, 0 offen lds\n"
               : : "v"(av0), "s"(m0_0), "s"(ar) : "memory");
  asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
               : : "v"(av0), "s"(m0_1), "s"(ar), "s"(uint32_t(64)) : "memory");
  __builtin_amdgcn_sched_barrier(0);
  w8_load_b<2>(packed[0], b_lane, br, b_n_base_bytes);
  asm volatile("s_waitcnt vmcnt(4)\n" ::: "memory");
  w8_sync_cta();

  const uint32_t b_k128_stride = b_k_stride_bytes * 2u;
  w8_k_step_nw8_bk128<FMT, true>(
      0, stages128, b_n_base_bytes + b_k_stride_bytes, b_n_base_bytes + b_k128_stride,
      lds_base, 0u, wave, row, cg, av0, ar, b_lane, br, a_buf, packed, acc);
  uint32_t cur_lds_off = 16384u;
  uint32_t b_soff_sub1 = b_n_base_bytes + b_k_stride_bytes * 3u;
#pragma unroll 1
  for (int s = 1; s < stages128; ++s) {
    const uint32_t b_soff_next0 = b_soff_sub1 + b_k_stride_bytes;
    w8_k_step_nw8_bk128<FMT, false>(
        s, stages128, b_soff_sub1, b_soff_next0,
        lds_base, cur_lds_off, wave, row, cg, av0, ar, b_lane, br, a_buf, packed, acc);
    cur_lds_off ^= 16384u;
    b_soff_sub1 += b_k128_stride;
  }

  const int col_base = bx * BN + wave * 64;
  if (col_base >= n) return;
  const float* sb_e = sb_ptr + int64_t(expert) * n + col_base;
  float bs[2][8];
  const bool is_sb_aligned = (reinterpret_cast<uintptr_t>(sb_e) & 15) == 0;
#pragma unroll
  for (int nh = 0; nh < 2; ++nh) {
    const int c = nh * 32 + cg * 8;
    if (col_base + c < n) {
      if (is_sb_aligned) {
        const float4* sb_vec = reinterpret_cast<const float4*>(sb_e + c);
        const float4 lo = sb_vec[0];
        const float4 hi = sb_vec[1];
        bs[nh][0] = lo.x;
        bs[nh][1] = lo.y;
        bs[nh][2] = lo.z;
        bs[nh][3] = lo.w;
        bs[nh][4] = hi.x;
        bs[nh][5] = hi.y;
        bs[nh][6] = hi.z;
        bs[nh][7] = hi.w;
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) bs[nh][i] = sb_e[c + i];
      }
    }
  }

  const uint64_t c_span = uint64_t(m_valid) * uint64_t(n) * sizeof(Out);
  const bool use_buf = (c_span <= 0xffffffffull) && ((reinterpret_cast<uintptr_t>(c_ptr) & 15) == 0);
  N32Word cr = w8_rsrc_c(c_ptr + int64_t(m_start) * n, uint32_t(c_span));
  float as_reg[8];
#pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
    const int r_local = mi * 16 + row;
    as_reg[mi] = (r_local < m_valid) ? sa_ptr[int64_t(m_start) + r_local] : 0.0f;
  }

#pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
    const int r_local = mi * 16 + row;
    if (r_local < m_valid) {
      const float as = as_reg[mi];
#pragma unroll
      for (int nh = 0; nh < 2; ++nh) {
        const int c = col_base + nh * 32 + cg * 8;
        if (c < n) {
          union OutVec { U16x8 v16; uint32_t u32[4]; } out_v;
#pragma unroll
          for (int rr = 0; rr < 4; ++rr) {
            float v0 = w8_rescale<SCALE_FIRST>(float(acc[mi][nh * 2 + 0][rr]), as, bs[nh][2 * rr + 0]);
            float v1 = w8_rescale<SCALE_FIRST>(float(acc[mi][nh * 2 + 1][rr]), as, bs[nh][2 * rr + 1]);
            out_v.u32[rr] = pack_out_pair_w8<Out>(v0, v1);
          }
          if (use_buf) {
            const uint32_t c_off = (uint32_t(r_local) * uint32_t(n) + uint32_t(c)) * uint32_t(sizeof(Out));
            asm volatile("buffer_store_dwordx4 %0, %1, %2, 0 offen slc\n"
                         : : "v"(out_v.v16), "v"(c_off), "s"(cr) : "memory");
          } else {
            Out* dst = c_ptr + (int64_t(m_start) + r_local) * n + c;
            const Out* elems = reinterpret_cast<const Out*>(&out_v);
#pragma unroll
            for (int i = 0; i < 8; ++i) dst[i] = elems[i];
          }
        }
      }
    }
  }
}

template <int FMT, typename Out, int N_WAVES, int M_TILES, int N_PER_WAVE, uint32_t B_FLAGS,
          bool SCALE_FIRST = false, bool VOCAB = false>
__device__ __forceinline__ void compute_w8a8_tile(
    const uint8_t* __restrict__ a_ptr,
    const N32Word* __restrict__ b_ptr,
    const float* __restrict__ sa_ptr,
    const float* __restrict__ sb_ptr,
    Out* __restrict__ c_ptr,
    int expert,
    int m_start,
    int m_valid,
    int bx,
    int n,
    int k,
    uint8_t* smem, int row_step = 1) {
  if (m_valid <= 0) return;
  constexpr int BN = N_WAVES * N_PER_WAVE * 32;
  const int tid = int(threadIdx.x);
  const int lane = tid & 63;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int row = lane & 15;
  const int cg = lane >> 4;
  const uint32_t lds_base = uint32_t(reinterpret_cast<uintptr_t>(smem));

  // Token-major grouped projections interleave row_step independent matrices.
  const int lda = row_step * k;
  const int ldc = row_step * n;
  N32Word ar = w8_rsrc_a(a_ptr + int64_t(m_start) * lda, lda, uint32_t(m_valid - 1) * lda + k);
  uint32_t av0 = 0, av1 = 0;
  if constexpr (N_WAVES == 8) {
    const int r0 = tid >> 2;
    const int cr0 = r0 < m_valid ? r0 : (m_valid - 1);
    av0 = uint32_t(cr0) * uint32_t(lda) + uint32_t(((tid & 3) ^ ((r0 >> 1) & 3)) * 16);
  } else {
    const int r0 = tid >> 2;
    const int r1 = r0 + 64;
    const int cr0 = r0 < m_valid ? r0 : (m_valid - 1);
    const int cr1 = r1 < m_valid ? r1 : (m_valid - 1);
    av0 = uint32_t(cr0) * uint32_t(lda) + uint32_t(((tid & 3) ^ ((r0 >> 1) & 3)) * 16);
    av1 = uint32_t(cr1) * uint32_t(lda) + uint32_t(((tid & 3) ^ ((r1 >> 1) & 3)) * 16);
  }

  const int n32 = (n + 31) >> 5;
  const int stages = k >> 6;
  const N32Word* be = b_ptr + int64_t(expert) * stages * n32 * 128;
  N32Word br = w8_rsrc_b<B_FLAGS>(be);
  const uint32_t b_lane = uint32_t(lane * 16);

  const int raw_nt = bx * (N_WAVES * N_PER_WAVE) + wave * N_PER_WAVE;
  const int safe_nt = min(raw_nt, max(0, n32 - N_PER_WAVE));
  const uint32_t b_n_base_bytes = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(safe_nt * 2048)));
  const uint32_t b_k_stride_bytes = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(n32 * 2048)));

  typename W8Fmt<FMT>::Acc acc[M_TILES][2 * N_PER_WAVE];
  W8Reg16 packed[2][2 * N_PER_WAVE];

  // Stage 0 preload
  if constexpr (N_WAVES == 8) {
    if constexpr (M_TILES == 8) {
      const uint32_t m0 = lds_base + uint32_t(wave * 1024);
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, 0 offen lds\n"
                   : : "v"(av0), "s"(m0), "s"(ar) : "memory");
    } else if (wave < M_TILES) {
      const uint32_t m0 = lds_base + uint32_t(wave * 1024);
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, 0 offen lds\n"
                   : : "v"(av0), "s"(m0), "s"(ar) : "memory");
    }
  } else {
    if constexpr (M_TILES == 8) {
      const uint32_t m0 = lds_base + uint32_t(wave * 1024);
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, 0 offen lds\n"
                   : : "v"(av0), "s"(m0), "s"(ar) : "memory");
      const uint32_t m0_1 = lds_base + uint32_t((wave + 4) * 1024);
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, 0 offen lds\n"
                   : : "v"(av1), "s"(m0_1), "s"(ar) : "memory");
    } else {
      if (wave < M_TILES) {
        const uint32_t m0 = lds_base + uint32_t(wave * 1024);
        asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, 0 offen lds\n"
                     : : "v"(av0), "s"(m0), "s"(ar) : "memory");
      }
    }
  }
  __builtin_amdgcn_sched_barrier(0);
  w8_load_b<N_PER_WAVE>(packed[0], b_lane, br, b_n_base_bytes);
  if constexpr (M_TILES == 8 && N_PER_WAVE == 2) {
    asm volatile("s_waitcnt vmcnt(4)\n" ::: "memory");
  } else {
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
  }
  w8_sync_cta();

  if constexpr (M_TILES == 8 && N_PER_WAVE == 2) {
    W8Reg16 a_buf[2][2];
    uint32_t k_soff = b_n_base_bytes + b_k_stride_bytes;
    w8_k_step_m8_fast<FMT, N_WAVES, 0, true>(
        0, stages, k_soff, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, a_buf, packed, acc);
    int s = 1;
#pragma unroll 1
    for (; s + 1 < stages; s += 2) {
      k_soff += b_k_stride_bytes;
      w8_k_step_m8_fast<FMT, N_WAVES, 1, false>(
          s, stages, k_soff, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, a_buf, packed, acc);
      k_soff += b_k_stride_bytes;
      w8_k_step_m8_fast<FMT, N_WAVES, 0, false>(
          s + 1, stages, k_soff, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, a_buf, packed, acc);
    }
    if (s < stages) {
      w8_k_step_m8_fast<FMT, N_WAVES, 1, false>(
          s, stages, 0u, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, a_buf, packed, acc);
    }
  } else {
    W8Reg16 a_reg[M_TILES];
    uint32_t k_soff = b_n_base_bytes + b_k_stride_bytes;
    w8_k_step<FMT, N_WAVES, M_TILES, N_PER_WAVE, 0, true>(
        0, stages, k_soff, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, a_reg, packed, acc);
    int s = 1;
#pragma unroll 1
    for (; s + 1 < stages; s += 2) {
      k_soff += b_k_stride_bytes;
      w8_k_step<FMT, N_WAVES, M_TILES, N_PER_WAVE, 1, false>(
          s, stages, k_soff, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, a_reg, packed, acc);
      k_soff += b_k_stride_bytes;
      w8_k_step<FMT, N_WAVES, M_TILES, N_PER_WAVE, 0, false>(
          s + 1, stages, k_soff, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, a_reg, packed, acc);
    }
    if (s < stages) {
      w8_k_step<FMT, N_WAVES, M_TILES, N_PER_WAVE, 1, false>(
          s, stages, 0u, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, a_reg, packed, acc);
    }
  }

  const int raw_col = bx * BN + wave * (N_PER_WAVE * 32);
  if (raw_col >= n) return;
  // Odd N32 count: the last active wave loaded [n32-2, n32-1].
  // Write just the second panel, leaving the first to the preceding wave.
  const int col_base = VOCAB ? safe_nt * 32 : raw_col;
  const float* sb_e = sb_ptr + int64_t(expert) * n + col_base;
  float bs[N_PER_WAVE][8];
  if constexpr (M_TILES == 8 && N_PER_WAVE == 2) {
    const bool is_sb_aligned = (reinterpret_cast<uintptr_t>(sb_e) & 15) == 0;
#pragma unroll
    for (int nh = 0; nh < N_PER_WAVE; ++nh) {
      const int c = nh * 32 + cg * 8;
      if (col_base + c < n) {
        if (is_sb_aligned) {
          const float4* sb_vec = reinterpret_cast<const float4*>(sb_e + c);
          const float4 lo = sb_vec[0];
          const float4 hi = sb_vec[1];
          bs[nh][0] = lo.x;
          bs[nh][1] = lo.y;
          bs[nh][2] = lo.z;
          bs[nh][3] = lo.w;
          bs[nh][4] = hi.x;
          bs[nh][5] = hi.y;
          bs[nh][6] = hi.z;
          bs[nh][7] = hi.w;
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) bs[nh][i] = sb_e[c + i];
        }
      }
    }
  } else {
#pragma unroll
    for (int nh = 0; nh < N_PER_WAVE; ++nh) {
      const int c = nh * 32 + cg * 8;
      if (col_base + c < n) {
#pragma unroll
        for (int i = 0; i < 8; ++i) bs[nh][i] = sb_e[c + i];
      }
    }
  }

  const uint64_t c_span = (uint64_t(m_valid - 1) * ldc + n) * sizeof(Out);
  const bool use_buf = (c_span <= 0xffffffffull) && ((reinterpret_cast<uintptr_t>(c_ptr) & 15) == 0);
  N32Word cr = w8_rsrc_c(c_ptr + int64_t(m_start) * ldc, uint32_t(c_span));
  if constexpr (M_TILES == 8 && N_PER_WAVE == 2) {
    float as_reg[M_TILES];
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      const int r_local = mi * 16 + row;
      as_reg[mi] = (r_local < m_valid) ? sa_ptr[(int64_t(m_start) + r_local) * row_step] : 0.0f;
    }

#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      const int r_local = mi * 16 + row;
      if (r_local < m_valid) {
        const float as = as_reg[mi];
#pragma unroll
        for (int nh = 0; nh < N_PER_WAVE; ++nh) {
          const int c = col_base + nh * 32 + cg * 8;
          if (c < n && (!VOCAB || nh != 0 || raw_nt == safe_nt)) {
            union OutVec { U16x8 v16; uint32_t u32[4]; } out_v;
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
              float v0 = w8_rescale<SCALE_FIRST>(float(acc[mi][nh * 2 + 0][rr]), as, bs[nh][2 * rr + 0]);
              float v1 = w8_rescale<SCALE_FIRST>(float(acc[mi][nh * 2 + 1][rr]), as, bs[nh][2 * rr + 1]);
              out_v.u32[rr] = pack_out_pair_w8<Out>(v0, v1);
            }
            if (use_buf) {
              const uint32_t c_off = (uint32_t(r_local) * uint32_t(ldc) + uint32_t(c)) * uint32_t(sizeof(Out));
              asm volatile("buffer_store_dwordx4 %0, %1, %2, 0 offen slc\n"
                           : : "v"(out_v.v16), "v"(c_off), "s"(cr) : "memory");
            } else {
              Out* dst = c_ptr + (int64_t(m_start) + r_local) * ldc + c;
              const Out* elems = reinterpret_cast<const Out*>(&out_v);
#pragma unroll
              for (int i = 0; i < 8; ++i) dst[i] = elems[i];
            }
          }
        }
      }
    }
  } else {
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      const int r_local = mi * 16 + row;
      if (r_local < m_valid) {
        const float as = sa_ptr[(int64_t(m_start) + r_local) * row_step];
#pragma unroll
        for (int nh = 0; nh < N_PER_WAVE; ++nh) {
          const int c = col_base + nh * 32 + cg * 8;
          if (c < n && (!VOCAB || nh != 0 || raw_nt == safe_nt)) {
            union OutVec { U16x8 v16; uint32_t u32[4]; } out_v;
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
              float v0 = w8_rescale<SCALE_FIRST>(float(acc[mi][nh * 2 + 0][rr]), as, bs[nh][2 * rr + 0]);
              float v1 = w8_rescale<SCALE_FIRST>(float(acc[mi][nh * 2 + 1][rr]), as, bs[nh][2 * rr + 1]);
              out_v.u32[rr] = pack_out_pair_w8<Out>(v0, v1);
            }
            if (use_buf) {
              const uint32_t c_off = (uint32_t(r_local) * uint32_t(ldc) + uint32_t(c)) * uint32_t(sizeof(Out));
              asm volatile("buffer_store_dwordx4 %0, %1, %2, 0 offen slc\n"
                           : : "v"(out_v.v16), "v"(c_off), "s"(cr) : "memory");
            } else {
              Out* dst = c_ptr + (int64_t(m_start) + r_local) * ldc + c;
              const Out* elems = reinterpret_cast<const Out*>(&out_v);
#pragma unroll
              for (int i = 0; i < 8; ++i) dst[i] = elems[i];
            }
          }
        }
      }
    }
  }
}

// ============================================================================
// 4. BM=256 (2x4 = 8 Waves, BN=256, 32 KB Double-Buffered LDS) Engine
//    Raises CTA arithmetic intensity to 256 OPS/Byte for large W8A8 GEMM/MoE.
// ============================================================================
template <int FMT, int CUR, bool FIRST>
__device__ __forceinline__ void w8_bm256_k_step_fast(
    int s, int stages, uint32_t next_b_soff, uint32_t lds_base, uint32_t wave_lds_off,
    int wave, int row, int cg, uint32_t av0, uint32_t av1, N32Word ar,
    uint32_t b_lane, N32Word br, W8Reg16 (&a_buf)[2][2],
    W8Reg16 (&packed)[2][4], typename W8Fmt<FMT>::Acc (&acc)[8][4]) {
  constexpr int NXT = CUR ^ 1;
  const uint32_t cur_lds = lds_base + uint32_t(CUR * 16384) + wave_lds_off;
  w8_read_a_lds_pair<0, 0, 8192>(a_buf[0], cur_lds, row, cg);
  w8_read_a_lds_pair<1, 0, 8192>(a_buf[1], cur_lds, row, cg);
  W8Reg16* r = packed[CUR];
  if (s + 1 < stages) {
    const uint32_t soff_a = uint32_t((s + 1) * 64);
    const uint32_t buf_base = lds_base + uint32_t(NXT * 16384);
    const uint32_t m0_0 = buf_base + uint32_t(wave * 1024);
    const uint32_t m0_1 = buf_base + uint32_t((wave + 8) * 1024);
    asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                 : : "v"(av0), "s"(m0_0), "s"(ar), "s"(soff_a) : "memory");
    asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                 : : "v"(av1), "s"(m0_1), "s"(ar), "s"(soff_a) : "memory");
    __builtin_amdgcn_sched_barrier(0);
    w8_load_b<2>(packed[NXT], b_lane, br, next_b_soff);
    asm volatile("s_waitcnt vmcnt(6)\n" ::: "memory");
  } else {
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
  }
  asm volatile("" : "+v"(r[0].u4), "+v"(r[1].u4), "+v"(r[2].u4), "+v"(r[3].u4) :: "memory");
  __builtin_amdgcn_sched_barrier(0);

  asm volatile("s_waitcnt lgkmcnt(2)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  w8_mma_pair<FMT, 0, FIRST>(a_buf[0], r, acc);
  w8_read_a_lds_pair<2, 0, 8192>(a_buf[0], cur_lds, row, cg);
  asm volatile("s_waitcnt lgkmcnt(2)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  w8_mma_pair<FMT, 2, FIRST>(a_buf[1], r, acc);
  w8_read_a_lds_pair<3, 0, 8192>(a_buf[1], cur_lds, row, cg);
  asm volatile("s_waitcnt lgkmcnt(2)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  w8_mma_pair<FMT, 4, FIRST>(a_buf[0], r, acc);
  asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  w8_mma_pair<FMT, 6, FIRST>(a_buf[1], r, acc);

  if (s + 1 < stages) {
    asm volatile("s_waitcnt vmcnt(4)\n" ::: "memory");
    w8_sync_cta();
  }
}

template <int FMT, typename Out, uint32_t B_FLAGS, bool SCALE_FIRST>
__device__ __forceinline__ void compute_bm256_2x4_w8(
    const uint8_t* __restrict__ a_ptr,
    const N32Word* __restrict__ b_ptr,
    const float* __restrict__ sa_ptr,
    const float* __restrict__ sb_ptr,
    Out* __restrict__ c_ptr,
    int expert,
    int m_start,
    int m_valid,
    int bx,
    int n,
    int k,
    uint8_t* smem) {
  if (m_valid <= 0) return;
  const int tid = int(threadIdx.x);
  const int lane = tid & 63;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int wave_m = __builtin_amdgcn_readfirstlane(wave >> 2);
  const int wave_n = __builtin_amdgcn_readfirstlane(wave & 3);
  const int row = lane & 15;
  const int cg = lane >> 4;
  const uint32_t lds_base = uint32_t(reinterpret_cast<uintptr_t>(smem));
  const uint32_t wave_lds_off = uint32_t(wave_m * 8192);

  const int safe_max_row = m_valid - 1;
  N32Word ar = w8_rsrc_a(a_ptr + int64_t(m_start) * k, k, uint32_t(m_valid) * uint32_t(k));
  const int r0 = tid >> 2;
  const int r1 = r0 + 128;
  const int cr0 = r0 < m_valid ? r0 : safe_max_row;
  const int cr1 = r1 < m_valid ? r1 : safe_max_row;
  const uint32_t av0 = uint32_t(cr0) * uint32_t(k) + uint32_t(((tid & 3) ^ ((r0 >> 1) & 3)) * 16);
  const uint32_t av1 = uint32_t(cr1) * uint32_t(k) + uint32_t(((tid & 3) ^ ((r1 >> 1) & 3)) * 16);

  const int n32 = (n + 31) >> 5;
  const int stages = k >> 6;
  const N32Word* be = b_ptr + int64_t(expert) * stages * n32 * 128;
  N32Word br = w8_rsrc_b<B_FLAGS>(be);
  const uint32_t b_lane = uint32_t(lane * 16);

  const int raw_nt = bx * 8 + wave_n * 2;
  const int safe_nt = min(raw_nt, max(0, n32 - 2));
  const uint32_t b_n_base_bytes = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(safe_nt * 2048)));
  const uint32_t b_k_stride_bytes = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(n32 * 2048)));

  typename W8Fmt<FMT>::Acc acc[8][4];
  W8Reg16 packed[2][4];
  W8Reg16 a_buf[2][2];

  {
    const uint32_t m0_0 = lds_base + uint32_t(wave * 1024);
    const uint32_t m0_1 = lds_base + uint32_t((wave + 8) * 1024);
    asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, 0 offen lds\n"
                 : : "v"(av0), "s"(m0_0), "s"(ar) : "memory");
    asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, 0 offen lds\n"
                 : : "v"(av1), "s"(m0_1), "s"(ar) : "memory");
  }
  __builtin_amdgcn_sched_barrier(0);
  w8_load_b<2>(packed[0], b_lane, br, b_n_base_bytes);
  asm volatile("s_waitcnt vmcnt(4)\n" ::: "memory");
  w8_sync_cta();

  uint32_t k_soff = b_n_base_bytes + b_k_stride_bytes;
  w8_bm256_k_step_fast<FMT, 0, true>(
      0, stages, k_soff, lds_base, wave_lds_off, wave, row, cg, av0, av1, ar, b_lane, br, a_buf, packed, acc);
  int s = 1;
#pragma unroll 1
  for (; s + 1 < stages; s += 2) {
    k_soff += b_k_stride_bytes;
    w8_bm256_k_step_fast<FMT, 1, false>(
        s, stages, k_soff, lds_base, wave_lds_off, wave, row, cg, av0, av1, ar, b_lane, br, a_buf, packed, acc);
    k_soff += b_k_stride_bytes;
    w8_bm256_k_step_fast<FMT, 0, false>(
        s + 1, stages, k_soff, lds_base, wave_lds_off, wave, row, cg, av0, av1, ar, b_lane, br, a_buf, packed, acc);
  }
  if (s < stages) {
    w8_bm256_k_step_fast<FMT, 1, false>(
        s, stages, 0u, lds_base, wave_lds_off, wave, row, cg, av0, av1, ar, b_lane, br, a_buf, packed, acc);
  }

  const int m_wave_start = m_start + wave_m * 128;
  const int m_wave_valid = min(128, m_valid - wave_m * 128);
  const int col_base = bx * 256 + wave_n * 64;
  if (m_wave_valid <= 0 || col_base >= n) return;

  const float* sb_e = sb_ptr + int64_t(expert) * n + col_base;
  float bs[2][8];
  const bool is_sb_aligned = (reinterpret_cast<uintptr_t>(sb_e) & 15) == 0;
#pragma unroll
  for (int nh = 0; nh < 2; ++nh) {
    const int c = nh * 32 + cg * 8;
    if (col_base + c < n) {
      if (is_sb_aligned) {
        const float4* sb_vec = reinterpret_cast<const float4*>(sb_e + c);
        const float4 lo = sb_vec[0];
        const float4 hi = sb_vec[1];
        bs[nh][0] = lo.x;
        bs[nh][1] = lo.y;
        bs[nh][2] = lo.z;
        bs[nh][3] = lo.w;
        bs[nh][4] = hi.x;
        bs[nh][5] = hi.y;
        bs[nh][6] = hi.z;
        bs[nh][7] = hi.w;
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) bs[nh][i] = sb_e[c + i];
      }
    }
  }

  const uint64_t c_span = uint64_t(m_wave_valid) * uint64_t(n) * sizeof(Out);
  const bool use_buf = (c_span <= 0xffffffffull) && ((reinterpret_cast<uintptr_t>(c_ptr) & 15) == 0);
  N32Word cr = w8_rsrc_c(c_ptr + int64_t(m_wave_start) * n, uint32_t(c_span));
  float as_reg[8];
#pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
    const int r_local = mi * 16 + row;
    as_reg[mi] = (r_local < m_wave_valid) ? sa_ptr[int64_t(m_wave_start) + r_local] : 0.0f;
  }

#pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
    const int r_local = mi * 16 + row;
    if (r_local < m_wave_valid) {
      const float as = as_reg[mi];
#pragma unroll
      for (int nh = 0; nh < 2; ++nh) {
        const int c = col_base + nh * 32 + cg * 8;
        if (c < n) {
          union OutVec { U16x8 v16; uint32_t u32[4]; } out_v;
#pragma unroll
          for (int rr = 0; rr < 4; ++rr) {
            float v0 = w8_rescale<SCALE_FIRST>(float(acc[mi][nh * 2 + 0][rr]), as, bs[nh][2 * rr + 0]);
            float v1 = w8_rescale<SCALE_FIRST>(float(acc[mi][nh * 2 + 1][rr]), as, bs[nh][2 * rr + 1]);
            out_v.u32[rr] = pack_out_pair_w8<Out>(v0, v1);
          }
          if (use_buf) {
            const uint32_t voff = uint32_t((int64_t(r_local) * n + c) * sizeof(Out));
            asm volatile("buffer_store_dwordx4 %0, %1, %2, 0 offen slc\n"
                         : : "v"(out_v.v16), "v"(voff), "s"(cr) : "memory");
          } else {
            Out* dst = c_ptr + (int64_t(m_wave_start) + r_local) * n + c;
            const Out* elems = reinterpret_cast<const Out*>(&out_v);
#pragma unroll
            for (int i = 0; i < 8; ++i) dst[i] = elems[i];
          }
        }
      }
    }
  }
}

// ============================================================================
// 5. Persistent Sliders & Static Kernel Entrypoints (LAY_MODE 0, 1, 2)
// ============================================================================
template <int FMT, typename Out, typename Count, int M_TILES, int N_PER_WAVE, uint32_t B_FLAGS, int LAY_MODE>
__device__ __forceinline__ void run_decode_slider_w8(
    const uint8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k, uint8_t* smem) {
  constexpr int BM = M_TILES * 16;
  constexpr int SHIFT = (M_TILES == 4) ? 6 : ((M_TILES == 2) ? 5 : 4);
  constexpr int BN = 4 * N_PER_WAVE * 32;
  const int lane = int(threadIdx.x) & 63;
  const int nblocks = (n + BN - 1) / BN;

  int lane_first_64 = 0, lane_live_64 = 0, cum_64 = 0;
  const int num_tiles = decode_count_tiles_w8<Count, BM, SHIFT, LAY_MODE>(
      layout, rows_or_cap, experts, lane, lane_first_64, lane_live_64, cum_64);
  if (num_tiles == 0) return;

  const int total_tasks = num_tiles * nblocks;
  const int active_grid = int(gridDim.x);

  for (int task = int(blockIdx.x); task < total_tasks; task += active_grid) {
    const int tile = task / nblocks;
    const int bx = task - tile * nblocks;
    int expert = 0, first_row = 0, live = 0, m_off = 0;
    decode_resolve_tile_w8<Count, BM, SHIFT, LAY_MODE>(
        layout, rows_or_cap, experts, lane, lane_first_64, lane_live_64, cum_64,
        tile, expert, first_row, live, m_off);
    const int m_valid = min(BM, live - m_off);
    compute_w8a8_tile<FMT, Out, 4, M_TILES, N_PER_WAVE, B_FLAGS, kDenseScaleFirst<FMT, Out, LAY_MODE>>(
        a, b, sa, sb, c, expert, first_row + m_off, m_valid, bx, n, k, smem);
    w8_sync_cta();
  }
}

template <int FMT, typename Out, typename Count, int LAY_MODE>
__global__ __launch_bounds__(256, 6)
void kernel_slider_bm16_w8(
    const uint8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  run_decode_slider_w8<FMT, Out, Count, 1, 2, 0x00800000u, LAY_MODE>(
      a, b, sa, sb, c, layout, rows_or_cap, experts, n, k, smem);
}

template <int FMT, typename Out, typename Count, int LAY_MODE>
__global__ __launch_bounds__(256, 8)
void kernel_slider_bm16_bn128_w8(
    const uint8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  run_decode_slider_w8<FMT, Out, Count, 1, 1, 0x00800000u, LAY_MODE>(
      a, b, sa, sb, c, layout, rows_or_cap, experts, n, k, smem);
}

template <int FMT, typename Out, typename Count, int LAY_MODE>
__global__ __launch_bounds__(256, 6)
void kernel_slider_bm32_w8(
    const uint8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  run_decode_slider_w8<FMT, Out, Count, 2, 2, 0x00800000u, LAY_MODE>(
      a, b, sa, sb, c, layout, rows_or_cap, experts, n, k, smem);
}

template <int FMT, typename Out, typename Count, int LAY_MODE>
__global__ __launch_bounds__(256, 6)
void kernel_slider_bm32_bn128_w8(
    const uint8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  run_decode_slider_w8<FMT, Out, Count, 2, 1, 0x00800000u, LAY_MODE>(
      a, b, sa, sb, c, layout, rows_or_cap, experts, n, k, smem);
}

template <int FMT, typename Out, typename Count, uint32_t B_FLAGS, int LAY_MODE>
__global__ __launch_bounds__(256, 4)
void kernel_slider_bm64_w8(
    const uint8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  run_decode_slider_w8<FMT, Out, Count, 4, 2, B_FLAGS, LAY_MODE>(
      a, b, sa, sb, c, layout, rows_or_cap, experts, n, k, smem);
}

template <int FMT, typename Out, typename Count, int LAY_MODE>
__global__ __launch_bounds__(256, 2)
void kernel_slider_adapt_w8(
    const uint8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  const int mx = slider_max_live_w8<Count, LAY_MODE>(layout, rows_or_cap, experts);
  if (mx <= 0) return;
  if (mx <= 16) {
    run_decode_slider_w8<FMT, Out, Count, 1, 2, 0x00800000u, LAY_MODE>(
        a, b, sa, sb, c, layout, rows_or_cap, experts, n, k, smem);
  } else if (mx <= 32) {
    run_decode_slider_w8<FMT, Out, Count, 2, 2, 0x00800000u, LAY_MODE>(
        a, b, sa, sb, c, layout, rows_or_cap, experts, n, k, smem);
  } else if (mx <= 64) {
    run_decode_slider_w8<FMT, Out, Count, 4, 2, 0x00800000u, LAY_MODE>(
        a, b, sa, sb, c, layout, rows_or_cap, experts, n, k, smem);
  } else {
    const int n_blocks = (n + 255) >> 8;
    for (int task = int(blockIdx.x); ; task += int(gridDim.x)) {
      int expert, m_start, m_valid, bx, total_tasks;
      resolve_task_swizzled_w8<Count, 128, 7, LAY_MODE>(
          layout, rows_or_cap, experts, n_blocks, 0, task,
          expert, m_start, m_valid, bx, total_tasks);
      if (expert < 0) break;
      compute_w8a8_tile<FMT, Out, 4, 8, 2, 0x0u, kDenseScaleFirst<FMT, Out, LAY_MODE>>(
          a, b, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem);
      w8_sync_cta();
    }
  }
}

template <int FMT, typename Out, typename Count, int N_WAVES, bool ML_INNER, uint32_t B_FLAGS, int LAY_MODE,
          bool SCALE_FIRST = false>
__global__ __launch_bounds__(N_WAVES * 64, N_WAVES == 4 ? 4 : 2)
void kernel_bm128_w8(
    const uint8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  constexpr int BN = N_WAVES * 64;
  const int n_blocks = (n + BN - 1) / BN;
  int expert, m_start, m_valid, bx;
  if constexpr (LAY_MODE == 0) {
    int total_tasks;
    resolve_task_swizzled_w8<Count, 128, 7, 0>(
        layout, rows_or_cap, 1, n_blocks, ML_INNER ? 1 : 0, int(blockIdx.x),
        expert, m_start, m_valid, bx, total_tasks);
  } else if constexpr (LAY_MODE == 1) {
    lookup_masked_w8<Count, ML_INNER>(
        layout, rows_or_cap, experts, n_blocks, int(blockIdx.x), expert, m_start, m_valid, bx);
  } else {
    const int live_rows = int(min(int64_t(rows_or_cap), static_cast<int64_t>(layout[experts])));
    if (int(blockIdx.x) >= (((live_rows >> 7) + experts) * n_blocks)) return;
    lookup_csr_w8<Count, ML_INNER>(
        layout, rows_or_cap, experts, n_blocks, int(blockIdx.x), expert, m_start, m_valid, bx);
  }
  if (expert < 0) return;
  compute_w8a8_tile<FMT, Out, N_WAVES, 8, 2, B_FLAGS, SCALE_FIRST || kDenseScaleFirst<FMT, Out, LAY_MODE>>(
      a, b, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem);
}

template <int FMT, typename Out, typename Count, int N_WAVES, int GROUP_N, uint32_t B_FLAGS, int LAY_MODE>
__global__ __launch_bounds__(N_WAVES * 64, N_WAVES == 4 ? 4 : 2)
void kernel_bm128_swizzled_w8(
    const uint8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  constexpr int BN = N_WAVES * 64;
  const int n_blocks = (n + BN - 1) / BN;
  if constexpr (LAY_MODE == 2) {
    const int live_rows = int(min(int64_t(rows_or_cap), static_cast<int64_t>(layout[experts])));
    if (int(blockIdx.x) >= (((live_rows >> 7) + experts) * n_blocks)) return;
  }
  int expert, m_start, m_valid, bx, total_tasks;
  resolve_task_swizzled_w8<Count, 128, 7, LAY_MODE>(
      layout, rows_or_cap, experts, n_blocks, GROUP_N, int(blockIdx.x),
      expert, m_start, m_valid, bx, total_tasks);
  if (expert < 0) return;
  compute_w8a8_tile<FMT, Out, N_WAVES, 8, 2, B_FLAGS, kDenseScaleFirst<FMT, Out, LAY_MODE>>(
      a, b, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem);
}

template <int FMT, typename Out, typename Count, int GROUP_N, uint32_t B_FLAGS, int LAY_MODE>
__global__ __launch_bounds__(512, 2)
void kernel_bm128_nw8_bk128_w8(
    const uint8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  constexpr int BN = 512;
  const int n_blocks = (n + BN - 1) / BN;
  if constexpr (LAY_MODE == 2) {
    const int live_rows = int(min(int64_t(rows_or_cap), static_cast<int64_t>(layout[experts])));
    if (int(blockIdx.x) >= (((live_rows >> 7) + experts) * n_blocks)) return;
  }
  int expert, m_start, m_valid, bx, total_tasks;
  resolve_task_swizzled_w8<Count, 128, 7, LAY_MODE>(
      layout, rows_or_cap, experts, n_blocks, GROUP_N, int(blockIdx.x),
      expert, m_start, m_valid, bx, total_tasks);
  if (expert < 0) return;
  compute_w8a8_nw8_bk128<FMT, Out, B_FLAGS, kDenseScaleFirst<FMT, Out, LAY_MODE>>(
      a, b, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem);
}

template <int FMT, typename Out, typename Count, int N_WAVES, int GROUP_N, uint32_t B_FLAGS, int LAY_MODE,
          bool SCALE_FIRST = false>
__global__ __launch_bounds__(N_WAVES * 64, 2)
void kernel_slider_bm128_w8(
    const uint8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  constexpr int BN = N_WAVES * 64;
  const int n_blocks = (n + BN - 1) / BN;
  for (int task = int(blockIdx.x); ; task += int(gridDim.x)) {
    int expert, m_start, m_valid, bx, total_tasks;
    resolve_task_swizzled_w8<Count, 128, 7, LAY_MODE>(
        layout, rows_or_cap, experts, n_blocks, GROUP_N, task,
        expert, m_start, m_valid, bx, total_tasks);
    if (expert < 0) break;
    compute_w8a8_tile<FMT, Out, N_WAVES, 8, 2, B_FLAGS, SCALE_FIRST || kDenseScaleFirst<FMT, Out, LAY_MODE>>(
        a, b, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem);
    w8_sync_cta();
  }
}

template <int FMT, typename Out, typename Count, int GROUP_N, uint32_t B_FLAGS, int LAY_MODE>
__global__ __launch_bounds__(512, 2)
void kernel_bm256_2x4_w8(
    const uint8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  const int n_blocks = (n + 255) >> 8;
  int expert, m_start, m_valid, bx, total_tasks;
  resolve_task_swizzled_w8<Count, 256, 8, LAY_MODE>(
      layout, rows_or_cap, experts, n_blocks, GROUP_N, int(blockIdx.x),
      expert, m_start, m_valid, bx, total_tasks);
  if (expert < 0) return;
  compute_bm256_2x4_w8<FMT, Out, B_FLAGS, kDenseScaleFirst<FMT, Out, LAY_MODE>>(
      a, b, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem);
}

template <int FMT, typename Out, typename Count, int GROUP_N, uint32_t B_FLAGS, int LAY_MODE>
__global__ __launch_bounds__(512, 2)
void kernel_slider_bm256_2x4_w8(
    const uint8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  const int n_blocks = (n + 255) >> 8;
  for (int task = int(blockIdx.x); ; task += int(gridDim.x)) {
    int expert, m_start, m_valid, bx, total_tasks;
    resolve_task_swizzled_w8<Count, 256, 8, LAY_MODE>(
        layout, rows_or_cap, experts, n_blocks, GROUP_N, task,
        expert, m_start, m_valid, bx, total_tasks);
    if (expert < 0) break;
    compute_bm256_2x4_w8<FMT, Out, B_FLAGS, kDenseScaleFirst<FMT, Out, LAY_MODE>>(
        a, b, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem);
    w8_sync_cta();
  }
}

// ============================================================================
// 6. Small-M In-CTA Split-K Kernels (Dense, Masked and Strided Projections)
// ============================================================================
template <int FMT, typename Out, int M_TILES, bool PROJECT = false, int Batch = 2, int Splits = 4,
          bool BufferA = false>
__global__ __launch_bounds__(64 * Splits, 4)
void dense_splitk_w8_kernel(
    const uint8_t* __restrict__ input,
    const N32Word* __restrict__ weight,
    const float* __restrict__ token_scale,
    const float* __restrict__ channel_scale,
    Out* __restrict__ output,
    int rows, int n, int k) {
  using Trait = W8Fmt<FMT>;
  using Acc = typename Trait::Acc;
  static_assert(Splits == 4 || Splits == 8 || (PROJECT && Splits == 2));
  constexpr int BM = M_TILES * 16;
  const int group = PROJECT ? int(blockIdx.y) : 0;
  const int step = PROJECT ? int(gridDim.y) : 1;
  const int64_t channel_base = int64_t(group) * n;
  weight += channel_base * (k / 16);
  channel_scale += channel_base;
  const int n32 = (n + 31) >> 5;
  const int nt = int(blockIdx.x) % n32;
  const int m_base = (int(blockIdx.x) / n32) * BM;
  if (m_base >= rows) return;
  const int m_valid = min(BM, rows - m_base);

  const int wave = __builtin_amdgcn_readfirstlane(int(threadIdx.x) >> 6);
  const int lane = int(threadIdx.x) & 63;
  const int r = lane & 15;
  const int g = lane >> 4;
  const int chunks = k >> 6;
  const uint32_t b_lane = uint32_t(lane * 16);
  const uint32_t b_nt_bytes = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(nt * 2048)));
  const uint32_t b_k_stride = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(n32 * 2048)));

  extern __shared__ N32Word red_lds[];
  N32Word br = w8_rsrc_b<0x00800000u>(weight);

  // Projection CTAs use one bounded A resource. Keep the physical row pitch
  // in the byte offsets, including for interleaved groups. The descriptor
  // uses power-of-two records dividing K (its stride field is 14 bits).
  static_assert(!BufferA || PROJECT);
  N32Word ar;
  uint32_t a_offsets[M_TILES];
  const W8Reg16* act_ptrs[M_TILES];
  if constexpr (BufferA) {
    const auto* a_base = input + (int64_t(m_base) * step + group) * k;
    const int record = min(k & -k, 8192);
    ar = w8_rsrc_a(a_base, record, uint32_t(m_valid - 1) * step * k + k);
  }
#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
    const int rr = min(mi * 16 + r, m_valid - 1);
    if constexpr (BufferA) {
      a_offsets[mi] = uint32_t(rr) * step * k + g * 16;
    } else {
      act_ptrs[mi] = reinterpret_cast<const W8Reg16*>(input + (int64_t(m_base + rr) * step + group) * k) + g;
    }
  }
  auto load_a = [&](W8Reg16& dst, int mi, int h) {
    if constexpr (BufferA) {
      asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen"
                   : "=v"(dst.u4) : "v"(a_offsets[mi]), "s"(ar), "s"(uint32_t(h * 64)) : "memory");
    } else {
      dst = act_ptrs[mi][h * 4];
    }
  };

  Acc acc[M_TILES][2];
#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
    acc[mi][0] = Trait::zero();
    acc[mi][1] = Trait::zero();
  }

  int base = 0;
#pragma clang loop unroll(disable)
  for (; base + Splits * Batch <= chunks; base += Splits * Batch) {
    W8Reg16 wv[Batch][2];
    W8Reg16 xv[Batch][M_TILES];
#pragma unroll
    for (int j = 0; j < Batch; ++j) {
      int h = base + j * Splits + wave;
      // Two-wave CTAs are selected only for power-of-two K with no tail.
      // Rotate both operands together to spread concurrent reads across K.
      if constexpr (PROJECT && Splits == 2) h = (h + 2 * nt) & (chunks - 1);
      const uint32_t soff = b_nt_bytes + uint32_t(h) * b_k_stride;
      w8_load_b<1>(wv[j], b_lane, br, soff);
#pragma unroll
      for (int mi = 0; mi < M_TILES; ++mi) {
        load_a(xv[j][mi], mi, h);
      }
    }
    wait_w8_loads<0>();
#pragma unroll
    for (int j = 0; j < Batch; ++j) {
#pragma unroll
      for (int mi = 0; mi < M_TILES; ++mi) {
        acc[mi][0] = Trait::mma(xv[j][mi].half[0], wv[j][0].half[0], acc[mi][0]);
        acc[mi][1] = Trait::mma(xv[j][mi].half[0], wv[j][0].half[1], acc[mi][1]);
        acc[mi][0] = Trait::mma(xv[j][mi].half[1], wv[j][1].half[0], acc[mi][0]);
        acc[mi][1] = Trait::mma(xv[j][mi].half[1], wv[j][1].half[1], acc[mi][1]);
      }
    }
  }
#pragma clang loop unroll(disable)
  for (; base < chunks; base += Splits) {
    const int h = base + wave;
    if (h < chunks) {
      W8Reg16 wv[2];
      W8Reg16 xv[M_TILES];
      const uint32_t soff = b_nt_bytes + uint32_t(h) * b_k_stride;
      w8_load_b<1>(wv, b_lane, br, soff);
#pragma unroll
      for (int mi = 0; mi < M_TILES; ++mi) {
        load_a(xv[mi], mi, h);
      }
      wait_w8_loads<0>();
#pragma unroll
      for (int mi = 0; mi < M_TILES; ++mi) {
        acc[mi][0] = Trait::mma(xv[mi].half[0], wv[0].half[0], acc[mi][0]);
        acc[mi][1] = Trait::mma(xv[mi].half[0], wv[0].half[1], acc[mi][1]);
        acc[mi][0] = Trait::mma(xv[mi].half[1], wv[1].half[0], acc[mi][0]);
        acc[mi][1] = Trait::mma(xv[mi].half[1], wv[1].half[1], acc[mi][1]);
      }
    }
  }

  const int col = nt * 32 + g * 8;
  float bs[8];
  if ((PROJECT || wave == 0) && col < n) {
#pragma unroll
    for (int j = 0; j < 8; ++j) bs[j] = channel_scale[col + j];
  }
  const bool aligned_out = (reinterpret_cast<uintptr_t>(output) & 15) == 0;

  // The projection schedule reduces independent row tiles on different waves.
  // Publish their partials together for one CTA barrier per projection tile.
  if constexpr (PROJECT) {
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      const int peer = (wave - mi) & (Splits - 1);
      if (peer != 0) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int slot = mi * (Splits - 1) + peer - 1;
          red_lds[(slot * 2 + p) * 64 + lane] = __builtin_bit_cast(N32Word, acc[mi][p]);
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
    if constexpr (!PROJECT) {
      if (wave > 0) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          red_lds[((wave - 1) * 2 + p) * 64 + lane] = __builtin_bit_cast(N32Word, acc[mi][p]);
        }
      }
      __syncthreads();
    }
    const int owner = PROJECT ? mi % Splits : 0;
    if (wave == owner && (mi * 16 + r) < m_valid && col < n) {
#pragma unroll
      for (int q = 0; q < Splits - 1; ++q) {
        const int slot = (PROJECT ? mi * (Splits - 1) : 0) + q;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          acc[mi][p] += __builtin_bit_cast(Acc, red_lds[(slot * 2 + p) * 64 + lane]);
        }
      }
      const int64_t dst_row = (int64_t(m_base) + mi * 16 + r) * step + group;
      const float sx = token_scale[dst_row];
      union OutVec { U16x8 v16; uint32_t u32[4]; } out_v;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float v0 = w8_rescale<PROJECT || kDenseScaleFirst<FMT, Out>>(float(acc[mi][0][j]), sx, bs[2 * j + 0]);
        float v1 = w8_rescale<PROJECT || kDenseScaleFirst<FMT, Out>>(float(acc[mi][1][j]), sx, bs[2 * j + 1]);
        out_v.u32[j] = pack_out_pair_w8<Out>(v0, v1);
      }
      Out* dst = output + dst_row * n + col;
      if (aligned_out) {
        *reinterpret_cast<U16x8*>(dst) = out_v.v16;
      } else {
        const Out* elems = reinterpret_cast<const Out*>(&out_v);
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = elems[j];
      }
    }
    if constexpr (!PROJECT && M_TILES > 1) {
      if (mi + 1 < M_TILES) __syncthreads();
    }
  }
}

// Dense decode. Each lane owns four even and four odd accumulators.
template <int Layout = 0, typename Acc, typename Out>
__device__ __forceinline__ void store_dense_w8(
    Acc even, Acc odd, float sx, const float* sb, Out* dst) {
  constexpr bool scale_first = Layout == 0 && std::is_same_v<Acc, I32x4> &&
                                std::is_same_v<Out, hip_bfloat16>;
  N32Word packed;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float lo = w8_rescale<scale_first>(float(even[j]), sx, sb[2 * j]);
    const float hi = w8_rescale<scale_first>(float(odd[j]), sx, sb[2 * j + 1]);
    packed[j] = pack_out_pair_w8<Out>(lo, hi);
  }
  if ((reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
    *reinterpret_cast<U16x8*>(dst) = __builtin_bit_cast(U16x8, packed);
  } else {
    __builtin_memcpy(dst, &packed, sizeof(packed));
  }
}

// [N32][split][even/odd][column group][row] of INT32x4 or FP32x4. Adjacent lanes in
// each group access consecutive vectors, with no padding along M.
template <int S>
__device__ __forceinline__ int64_t dense_partial_offset_w8(
    int nt, int split, int group, int rows, int row) {
  return ((int64_t(nt) * S + split) * 8 + group) * rows + row;
}

// Specialize the final odd panel outside the loop. Every stage then issues
// exactly 2*P B vectors and T A vectors without a branch on outstanding loads.
template <int FMT, int P, int W, int T, int C>
__device__ __forceinline__ void accumulate_dense_w8(
    const uint32_t (&a_offsets)[T], N32Word ar, N32Word br,
    uint32_t b_base, uint32_t b_stride, int lane, int h, int end, typename W8Fmt<FMT>::Acc (&acc)[T][C]) {
  static_assert(C >= 2 * P);
  if (h >= end) return;
  auto load = [&](W8Reg16 (&av)[T], W8Reg16 (&bv)[2 * P], int h) __attribute__((always_inline)) {
    const uint32_t soff = b_base + uint32_t(h) * b_stride;
    w8_load_b<P>(bv, lane * 16, br, soff);
#pragma unroll
    for (int mi = 0; mi < T; ++mi) {
      asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen"
                   : "=v"(av[mi].u4) : "v"(a_offsets[mi]), "s"(ar), "s"(uint32_t(h * 64)) : "memory");
    }
    __builtin_amdgcn_sched_barrier(0);
  };

  auto mma = [&](W8Reg16 (&av)[T], W8Reg16 (&bv)[2 * P]) __attribute__((always_inline)) {
    // Only pin fragments already covered by a wait. This keeps their MMACs
    // after the next VMEM issue.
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
          const I32x2 weight = bv[2 * panel + half].half[parity];
#pragma unroll
          for (int mi = 0; mi < T; ++mi) {
            acc[mi][index] = W8Fmt<FMT>::mma(av[mi].half[half], weight, acc[mi][index]);
          }
        }
      }
    }
    // Anchor the computed results before the next wait even if the compiler
    // treats MMAC as a pure expression that could otherwise sink past it.
#pragma unroll
    for (int mi = 0; mi < T; ++mi) {
#pragma unroll
      for (int i = 0; i < 2 * P; ++i) asm volatile("" :: "v"(acc[mi][i]));
    }
  };

  // Complete outstanding loads before each loop back edge. Overlap the
  // next stage with the current MMACs and drain one or two chunks.
  W8Reg16 a0[T], a1[T], b0[2 * P], b1[2 * P];
  load(a0, b0, h);
  wait_w8_loads<0>();
#pragma clang loop unroll(disable)
  for (; h + 2 * W < end; h += 2 * W) {
    load(a1, b1, h + W);
    mma(a0, b0);
    wait_w8_loads<0>();
    load(a0, b0, h + 2 * W);
    mma(a1, b1);
    wait_w8_loads<0>();
  }
  if (h + W < end) {
    load(a1, b1, h + W);
    mma(a0, b0);
    wait_w8_loads<0>();
    mma(a1, b1);
  } else {
    mma(a0, b0);
  }
}

template <int FMT, typename Out, int T, int P, int W, int S>
__global__ __launch_bounds__(64 * W)
void dense_decode_w8_kernel(
    const uint8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ output, typename W8Fmt<FMT>::Acc* __restrict__ partials,
    int rows, int n, int k) {
  using Acc = typename W8Fmt<FMT>::Acc;
  static_assert(T >= 1 && T <= 4 && (P == 1 || P == 2));
  static_assert(W == 1 || W == 2 || W == 4 || W == 8);
  static_assert(S == 1 || P == 1);
  const int nt = int(blockIdx.x) * P;
  const int split = int(blockIdx.y);
  const int n32 = (n + 31) >> 5;
  const int chunks = k >> 6;
  const int begin = split * chunks / S;
  const int end = (split + 1) * chunks / S;
  const int wave = __builtin_amdgcn_readfirstlane(int(threadIdx.x) >> 6);
  const int lane = int(threadIdx.x) & 63;
  const int r = lane & 15;
  const int g = lane >> 4;
  const uint32_t b_stride = uint32_t(n32) * 2048u;
  const uint32_t b_base = uint32_t(nt) * 2048u;
  const N32Word br = w8_rsrc_b<0x00800000u>(b);
  const N32Word ar = w8_rsrc_a(a, min(k & -k, 8192), uint32_t(rows) * k);
  uint32_t a_offsets[T];
#pragma unroll
  for (int mi = 0; mi < T; ++mi) {
    a_offsets[mi] = uint32_t(min(mi * 16 + r, rows - 1)) * k + g * 16;
  }

  Acc acc[T][2 * P] = {};
  if (P == 2 && nt + 1 < n32) {
    accumulate_dense_w8<FMT, P, W>(
        a_offsets, ar, br, b_base, b_stride, lane, begin + wave, end, acc);
  } else {
    accumulate_dense_w8<FMT, 1, W>(
        a_offsets, ar, br, b_base, b_stride, lane, begin + wave, end, acc);
  }

  extern __shared__ N32Word dense_storage[];
  auto* dense_partials = reinterpret_cast<Acc*>(dense_storage);
  if constexpr (W > 1) {
#pragma unroll
    for (int mi = 0; mi < T; ++mi) {
      const int peer = (wave - mi) & (W - 1);
      if (peer != 0) {
        const int slot = mi * (W - 1) + peer - 1;
#pragma unroll
        for (int i = 0; i < 2 * P; ++i) {
          dense_partials[(slot * 2 * P + i) * 64 + lane] = acc[mi][i];
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int mi = 0; mi < T; ++mi) {
    const int row = mi * 16 + r;
    if (wave != mi % W || row >= rows) continue;
#pragma unroll
    for (int panel = 0; panel < P; ++panel) {
      const int col = (nt + panel) * 32 + g * 8;
      if (col >= n) continue;
      Acc even = acc[mi][2 * panel];
      Acc odd = acc[mi][2 * panel + 1];
      if constexpr (W > 1) {
#pragma unroll
        for (int q = 0; q < W - 1; ++q) {
          const int slot = mi * (W - 1) + q;
          const int base = (slot * 2 * P + 2 * panel) * 64 + lane;
          even += dense_partials[base];
          odd += dense_partials[base + 64];
        }
      }
      if constexpr (S > 1) {
        const int64_t offset = dense_partial_offset_w8<S>(nt, split, g, rows, row);
        partials[offset] = even;
        partials[offset + 4 * rows] = odd;
      } else {
        store_dense_w8(even, odd, sa[row], sb + col, output + int64_t(row) * n + col);
      }
    }
  }
}

// Four waves consume the same A tile. Each of the first T waves transfers
// 16 rows directly to LDS, using the inverse of w8_read_a_lds's XOR swizzle.
template <int FMT, typename Out, int T, int P, int S>
__global__ __launch_bounds__(256)
void dense_lds_w8_kernel(
    const uint8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ output, typename W8Fmt<FMT>::Acc* __restrict__ partials,
    int rows, int n, int k) {
  using Acc = typename W8Fmt<FMT>::Acc;
  static_assert(T >= 1 && T <= 4 && (P == 1 || P == 2));
  static_assert(S == 1 || P == 1);
  extern __shared__ N32Word lds_a[];
  const uint32_t lds0 = uint32_t(reinterpret_cast<uintptr_t>(lds_a));
  const uint32_t lds1 = lds0 + T * 1024u;
  const int tid = int(threadIdx.x);
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int lane = tid & 63;
  const int r = lane & 15;
  const int g = lane >> 4;
  const int nt = (int(blockIdx.x) * 4 + wave) * P;
  const int n32 = (n + 31) >> 5;
  const int split = int(blockIdx.y);
  const int chunks = k >> 6;
  const int begin = split * chunks / S;
  const int end = (split + 1) * chunks / S;
  const N32Word ar = w8_rsrc_a(a, min(k & -k, 8192), uint32_t(rows) * k);
  const N32Word br = w8_rsrc_b<0x00800000u>(b);
  const int producer_row = tid >> 2;
  const int producer_group = (tid & 3) ^ ((producer_row >> 1) & 3);
  const uint32_t a_offset = uint32_t(min(producer_row, rows - 1)) * k + producer_group * 16;
  Acc acc[T][2 * P] = {};

  auto mma = [&](uint32_t base, W8Reg16 (&bv)[2 * P]) __attribute__((always_inline)) {
    W8Reg16 av[T];
    w8_read_a_lds<T, 0>(av, base, r, g);
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int mi = 0; mi < T; ++mi) asm volatile("" : "+v"(av[mi].u4) :: "memory");
    w8_mma_half<FMT, T, P, 0, 0, false>(av, bv[0], bv[1], acc);
    w8_mma_half<FMT, T, P, 0, 1, false>(av, bv[0], bv[1], acc);
    if constexpr (P == 2) {
      if (nt + 1 < n32) {
        w8_mma_half<FMT, T, P, 1, 0, false>(av, bv[2], bv[3], acc);
        w8_mma_half<FMT, T, P, 1, 1, false>(av, bv[2], bv[3], acc);
      }
    }
#pragma unroll
    for (int mi = 0; mi < T; ++mi) {
#pragma unroll
      for (int i = 0; i < 2 * P; ++i) asm volatile("" :: "v"(acc[mi][i]));
    }
  };

  // Bind the next B registers to their wait *before* merging the tail paths.
  // An intermediate register copy from an unfinished inline VMEM load would
  // race the transfer. The same wait covers A, including on B-inactive waves.
  auto stage = [&](int h, uint32_t next, W8Reg16 (&dst)[2 * P], uint32_t cur,
                   W8Reg16 (&src)[2 * P], bool first = false) __attribute__((always_inline)) {
    if (wave < T) {
      const uint32_t m0 = next + uint32_t(wave) * 1024u;
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                   : : "v"(a_offset), "s"(m0), "s"(ar), "s"(uint32_t(h * 64)) : "memory");
    }
    const uint32_t soff = (uint32_t(h) * n32 + nt) * 2048u;
    if (nt + P <= n32) {
      w8_load_b<P>(dst, lane * 16, br, soff);
      if (!first) mma(cur, src);
      if constexpr (P == 2) {
        asm volatile("s_waitcnt vmcnt(0)" : "+v"(dst[0].u4), "+v"(dst[1].u4),
                     "+v"(dst[2].u4), "+v"(dst[3].u4) :: "memory");
      } else {
        asm volatile("s_waitcnt vmcnt(0)" : "+v"(dst[0].u4), "+v"(dst[1].u4) :: "memory");
      }
    } else if (P == 2 && nt < n32) {
      w8_load_b<1>(dst, lane * 16, br, soff);
      if (!first) mma(cur, src);
      asm volatile("s_waitcnt vmcnt(0)" : "+v"(dst[0].u4), "+v"(dst[1].u4) :: "memory");
    } else {
      wait_w8_loads<0>();
    }
    // All waves have finished reading cur before it becomes next again.
    __syncthreads();
  };

  if (begin < end) {
    W8Reg16 b0[2 * P] = {}, b1[2 * P] = {};
    int h = begin;
    stage(h, lds0, b0, lds1, b1, true);
#pragma clang loop unroll(disable)
    for (; h + 2 < end; h += 2) {
      stage(h + 1, lds1, b1, lds0, b0);
      stage(h + 2, lds0, b0, lds1, b1);
    }
    if (h + 1 < end) {
      stage(h + 1, lds1, b1, lds0, b0);
      if (nt < n32) mma(lds1, b1);
    } else if (nt < n32) {
      mma(lds0, b0);
    }
  }

#pragma unroll
  for (int mi = 0; mi < T; ++mi) {
    const int row = mi * 16 + r;
    if (row >= rows) continue;
#pragma unroll
    for (int panel = 0; panel < P; ++panel) {
      const int col = (nt + panel) * 32 + g * 8;
      if (col >= n) continue;
      if constexpr (S > 1) {
        const int64_t offset = dense_partial_offset_w8<S>(nt, split, g, rows, row);
        partials[offset] = acc[mi][0];
        partials[offset + 4 * rows] = acc[mi][1];
      } else {
        store_dense_w8(acc[mi][2 * panel], acc[mi][2 * panel + 1], sa[row], sb + col,
                       output + int64_t(row) * n + col);
      }
    }
  }
}

template <typename Acc, typename Out, int S>
__global__ __launch_bounds__(64)
void reduce_dense_decode_w8_kernel(
    const Acc* __restrict__ partials, const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ output, int rows, int n) {
  const int nt = int(blockIdx.x);
  const int lane = int(threadIdx.x);
  const int row = int(blockIdx.y) * 16 + (lane & 15);
  const int g = lane >> 4;
  const int col = nt * 32 + g * 8;
  if (row >= rows || col >= n) return;
  Acc even = {}, odd = {};
#pragma unroll
  for (int split = 0; split < S; ++split) {
    const int64_t offset = dense_partial_offset_w8<S>(nt, split, g, rows, row);
    even += partials[offset];
    odd += partials[offset + 4 * rows];
  }
  store_dense_w8(even, odd, sa[row], sb + col, output + int64_t(row) * n + col);
}

template <int FMT, typename Out, int T, int P, int W, int S = 1, bool LDS_A = false>
int launch_dense_w8(
    const uint8_t* a, const N32Word* b, const float* sa, const float* sb, Out* out,
    void* workspace, int64_t workspace_bytes, int rows, int n, int k, hipStream_t stream) {
  using Acc = typename W8Fmt<FMT>::Acc;
  // Split producers have no output conversion. Both output dtypes share the
  // same kernel, and all FP8 formats share the FP32 reduction for each S.
  using KernelOut = std::conditional_t<(S > 1), void, Out>;
  auto* partials = static_cast<Acc*>(workspace);
  static_assert(!LDS_A || W == 4);
  constexpr int panels = LDS_A ? 4 * P : P;
  constexpr int lds_bytes = LDS_A ? 2048 * T : 2048 * T * P * (W - 1);
  static_assert(lds_bytes <= 64 * 1024);
  const int n32 = (n + 31) / 32;
  const int tiles = (n32 + panels - 1) / panels;
  if constexpr (S > 1) {
    const int64_t required = int64_t(n32) * S * rows * 32 * 4;
    if (!partials || (reinterpret_cast<uintptr_t>(partials) & 15) || workspace_bytes < required) {
      return hipErrorInvalidValue;
    }
  }
  const dim3 grid(tiles, S);
  if constexpr (LDS_A) {
    dense_lds_w8_kernel<FMT, KernelOut, T, P, S>
        <<<grid, 256, lds_bytes, stream>>>(a, b, sa, sb, out, partials, rows, n, k);
  } else {
    dense_decode_w8_kernel<FMT, KernelOut, T, P, W, S>
        <<<grid, W * 64, lds_bytes, stream>>>(a, b, sa, sb, out, partials, rows, n, k);
  }
  if constexpr (S > 1) {
    const hipError_t status = hipGetLastError();
    if (status != hipSuccess) return status;
    reduce_dense_decode_w8_kernel<Acc, Out, S>
        <<<dim3(n32, T), 64, 0, stream>>>(partials, sa, sb, out, rows, n);
  }
  return hipGetLastError();
}

template <int FMT, typename Out, int T>
int dispatch_decode_w8(
    const uint8_t* a, const N32Word* b, const float* sa, const float* sb, Out* c,
    void* ws, int64_t bytes, int m, int n, int k, int schedule, hipStream_t stream) {
  constexpr bool bf16 = std::is_same_v<Out, hip_bfloat16>;
#if defined(HUMMING_TARGET_GFX936)
  constexpr bool full = false;
#else
  constexpr bool full = FMT == 0 && bf16;
#endif
  // Only instantiate the enabled (architecture, format, output, BM) tiers.
  // P counts N32 panels per wave. With LDS-A, four waves cover 4*P panels.
  if (schedule == 42) return launch_dense_w8<FMT, Out, T, 1, 4>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
  if (schedule == 51) return launch_dense_w8<FMT, Out, T, 1, 4, 1, true>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
  if constexpr (T <= 3) {
    if (schedule == 44) return launch_dense_w8<FMT, Out, T, 2, 1>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
    if (schedule == 47) return launch_dense_w8<FMT, Out, T, 1, 2, 4>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
    if (schedule == 55) return launch_dense_w8<FMT, Out, T, 1, 2, 2>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
  }
  if constexpr (FMT <= 1) {
    if (schedule == 53) return launch_dense_w8<FMT, Out, T, 1, 4, 4, true>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
  }
  if constexpr (FMT <= 1 && (T <= 3 || bf16)) {
    if (schedule == 41) return launch_dense_w8<FMT, Out, T, 1, 2>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
    if (schedule == 56) return launch_dense_w8<FMT, Out, T, 1, 4, 2, true>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
  }
  if constexpr (FMT <= 1 && T <= 3) {
    if (schedule == 46) return launch_dense_w8<FMT, Out, T, 2, 4>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
  }
  if constexpr (FMT <= 1 && bf16 && T <= 3) {
    if (schedule == 43) return launch_dense_w8<FMT, Out, T, 1, 8>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
    if (schedule == 50) return launch_dense_w8<FMT, Out, T, 1, 2, 8>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
    if (schedule == 52) return launch_dense_w8<FMT, Out, T, 2, 4, 1, true>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
  }
  if constexpr ((full || (FMT == 1 && bf16)) && T <= 3) {
    if (schedule == 48) return launch_dense_w8<FMT, Out, T, 1, 4, 7>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
  }
  if constexpr (full && T <= 3) {
    if (schedule == 40) return launch_dense_w8<FMT, Out, T, 1, 1>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
    if (schedule == 45) return launch_dense_w8<FMT, Out, T, 2, 2>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
    if (schedule == 49) return launch_dense_w8<FMT, Out, T, 1, 2, 7>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
    if (schedule == 54) return launch_dense_w8<FMT, Out, T, 1, 4, 8, true>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
  }
  return hipErrorInvalidValue;
}

// One N32 panel per wave. Unlike a two-panel load, the last active wave
// never has to slide its B window back onto the preceding panel.
template <int FMT, typename Out, int T>
__global__ __launch_bounds__(256)
void dense_prefill_w8_kernel(
    const uint8_t* a, const N32Word* b, const float* sa, const float* sb, Out* c,
    int m, int n, int k) {
  static_assert(T == 4 || T == 8);
  extern __shared__ uint8_t smem[];
  constexpr int BM = T * 16;
  const int row = int(blockIdx.y) * BM;
  compute_w8a8_tile<FMT, Out, 4, T, 1, 0x0u, kDenseScaleFirst<FMT, Out>>(
      a, b, sa, sb, c, 0, row, min(BM, m - row), int(blockIdx.x), n, k, smem);
}

template <int FMT, typename Out>
int dispatch_dense_w8(
    const void* input, const void* weight, const float* sa, const float* sb, void* output,
    void* ws, int64_t bytes, int m, int n, int k, int schedule, hipStream_t stream) {
  const auto* a = static_cast<const uint8_t*>(input);
  const auto* b = static_cast<const N32Word*>(weight);
  auto* c = static_cast<Out*>(output);
  if (schedule == 57 || schedule == 58) {
    const int bm = schedule == 57 ? 64 : 128;
    const dim3 grid((n + 127) / 128, (m - 1) / bm + 1);
    if (grid.y > 65535) return hipErrorInvalidValue;
    if (schedule == 57) {
      dense_prefill_w8_kernel<FMT, Out, 4><<<grid, 256, 8192, stream>>>(a, b, sa, sb, c, m, n, k);
    } else {
      dense_prefill_w8_kernel<FMT, Out, 8><<<grid, 256, 16384, stream>>>(a, b, sa, sb, c, m, n, k);
    }
    return hipGetLastError();
  }
  if (m > 64) return hipErrorInvalidValue;
  auto launch = m <= 16 ? dispatch_decode_w8<FMT, Out, 1>
              : m <= 32 ? dispatch_decode_w8<FMT, Out, 2>
              : m <= 48 ? dispatch_decode_w8<FMT, Out, 3>
                        : dispatch_decode_w8<FMT, Out, 4>;
  return launch(a, b, sa, sb, c, ws, bytes, m, n, k, schedule, stream);
}

template <int FMT, typename Out, typename Count>
__global__ __launch_bounds__(256, 4)
void masked_splitk4_w8_kernel(
    const uint8_t* __restrict__ input,
    const N32Word* __restrict__ weight,
    const float* __restrict__ token_scale,
    const float* __restrict__ channel_scale,
    Out* __restrict__ output,
    const Count* __restrict__ counts,
    int capacity, int experts, int n, int k) {
  using Trait = W8Fmt<FMT>;
  using Acc = typename Trait::Acc;
  const int wave = __builtin_amdgcn_readfirstlane(int(threadIdx.x) >> 6);
  const int lane = int(threadIdx.x) & 63;
  const int r = lane & 15;
  const int g = lane >> 4;
  extern __shared__ uint8_t smem[];

  const int lane_live = lane < experts ? int(min(int64_t(capacity), max(int64_t{0}, int64_t(counts[lane])))) : 0;
  const uint64_t live_mask = __ballot(lane_live > 0);
  const int num_live = __popcll(live_mask);
  if (num_live == 0) return;

  if (experts <= 64 && num_live <= 4 && __ballot(lane_live > 4) == 0) {
    constexpr int Splits = 4, Batch = 2;
    const int n32 = n >> 5;
    const int nt = int(blockIdx.x) % n32;
    const int ordinal = int(blockIdx.x) / n32;
    if (ordinal >= num_live) return;
    uint64_t bits = live_mask;
    for (int i = 0; i < ordinal; ++i) bits &= bits - 1;
    const int e = __ffsll(static_cast<unsigned long long>(bits)) - 1;
    const int live = __shfl(lane_live, e);
    const int chunks = k >> 6;
    const uint32_t b_lane = uint32_t(lane * 16);
    const uint32_t b_nt_bytes = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(nt * 2048)));
    const uint32_t b_k_stride = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(n32 * 2048)));

    N32Word br = w8_rsrc_b<0x00800000u>(weight + int64_t(e) * chunks * n32 * 128);
    const int64_t first = int64_t(e) * capacity;
    const auto* act = reinterpret_cast<const W8Reg16*>(input + (first + min(r, live - 1)) * k) + g;
    Acc acc[2] = {Trait::zero(), Trait::zero()};

    int base = 0;
#pragma clang loop unroll(disable)
    for (; base + Splits * Batch <= chunks; base += Splits * Batch) {
      W8Reg16 wv[Batch][2];
      W8Reg16 xv[Batch];
#pragma unroll
      for (int j = 0; j < Batch; ++j) {
        const int h = base + j * Splits + wave;
        w8_load_b<1>(wv[j], b_lane, br, b_nt_bytes + uint32_t(h) * b_k_stride);
        xv[j] = act[h * 4];
      }
      wait_w8_loads<0>();
#pragma unroll
      for (int j = 0; j < Batch; ++j) {
        acc[0] = Trait::mma(xv[j].half[0], wv[j][0].half[0], acc[0]);
        acc[1] = Trait::mma(xv[j].half[0], wv[j][0].half[1], acc[1]);
        acc[0] = Trait::mma(xv[j].half[1], wv[j][1].half[0], acc[0]);
        acc[1] = Trait::mma(xv[j].half[1], wv[j][1].half[1], acc[1]);
      }
    }
#pragma clang loop unroll(disable)
    for (; base < chunks; base += Splits) {
      const int h = base + wave;
      if (h < chunks) {
        W8Reg16 wv[2];
        w8_load_b<1>(wv, b_lane, br, b_nt_bytes + uint32_t(h) * b_k_stride);
        W8Reg16 xv = act[h * 4];
        wait_w8_loads<0>();
        acc[0] = Trait::mma(xv.half[0], wv[0].half[0], acc[0]);
        acc[1] = Trait::mma(xv.half[0], wv[0].half[1], acc[1]);
        acc[0] = Trait::mma(xv.half[1], wv[1].half[0], acc[0]);
        acc[1] = Trait::mma(xv.half[1], wv[1].half[1], acc[1]);
      }
    }

    auto* a_lds = reinterpret_cast<N32Word*>(smem);
    if (wave && r < live) {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        a_lds[(wave * 2 + p) * 16 + g * 4 + r] = __builtin_bit_cast(N32Word, acc[p]);
      }
    }
    __syncthreads();
    if (!wave && r < live) {
#pragma unroll
      for (int q = 1; q < Splits; ++q) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          acc[p] += __builtin_bit_cast(Acc, a_lds[(q * 2 + p) * 16 + g * 4 + r]);
        }
      }
      const int col = nt * 32 + g * 8;
      const float sx = token_scale[first + r];
      const float* sb_e = channel_scale + int64_t(e) * n + col;
      union OutVec { U16x8 v16; uint32_t u32[4]; } out_v;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float v0 = float(acc[0][j]) * sx * sb_e[2 * j + 0];
        float v1 = float(acc[1][j]) * sx * sb_e[2 * j + 1];
        out_v.u32[j] = pack_out_pair_w8<Out>(v0, v1);
      }
      Out* dst = output + (first + r) * n + col;
      if ((reinterpret_cast<uintptr_t>(output) & 15) == 0) {
        *reinterpret_cast<U16x8*>(dst) = out_v.v16;
      } else {
        const Out* elems = reinterpret_cast<const Out*>(&out_v);
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = elems[j];
      }
    }
    return;
  }

  run_decode_slider_w8<FMT, Out, Count, 1, 1, 0x00800000u, 1>(
      input, weight, token_scale, channel_scale, output, counts, capacity, experts, n, k, smem);
}

template <int FMT, typename Out, typename Count>
__global__ __launch_bounds__(256, 4)
void kernel_masked_hybrid_w8(
    const uint8_t* __restrict__ input,
    const N32Word* __restrict__ weight,
    const float* __restrict__ token_scale,
    const float* __restrict__ channel_scale,
    Out* __restrict__ output,
    const Count* __restrict__ counts,
    int capacity, int experts, int n, int k) {
  using Trait = W8Fmt<FMT>;
  using Acc = typename Trait::Acc;
  extern __shared__ uint8_t smem[];
  const int tid = int(threadIdx.x);
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int lane = tid & 63;
  const int r = lane & 15;
  const int g = lane >> 4;
  const int n32 = n >> 5;
  const int chunks = k >> 6;
  const int nblocks = (n + 127) >> 7;

  // 8KB dynamic LDS partition:
  //   [0..4095]   : compute_w8a8_tile (M_TILES in {1, 2}, N_PER_WAVE=1 => BN=128)
  //   [0..6143]   : Split-K4 red_lds (live <= 16)
  //   [6144..7167]: live_lds[256]
  //   [7168..8191]: hot_prefix_lds[256]
  int32_t* __restrict__ live_lds = reinterpret_cast<int32_t*>(smem + 6144);
  int32_t* __restrict__ hot_prefix_lds = reinterpret_cast<int32_t*>(smem + 7168);
  if (tid < 256) {
    const int lv = (tid < experts)
        ? int(min(int64_t(capacity), max(int64_t{0}, int64_t(counts[tid]))))
        : 0;
    live_lds[tid] = lv;
  }
  __syncthreads();

  uint64_t hot_masks[4];
  uint64_t cold_masks[4];
  int total_cold_experts = 0;
  bool any_hot = false;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const int lv = live_lds[w * 64 + lane];
    hot_masks[w] = __ballot(lv > 16);
    cold_masks[w] = __ballot(lv > 0 && lv <= 16);
    any_hot |= (hot_masks[w] != 0ULL);
    total_cold_experts += __popcll(cold_masks[w]);
  }
  if (!any_hot && total_cold_experts == 0) return;

  const int active_grid = int(gridDim.x);
  const int bx_cta = int(blockIdx.x);
  const uint64_t lower = (uint64_t(1) << lane) - 1;

  // Pure-cold regime (!any_hot): run full BN=128 waves, and decompose any small
  // wave tail (1..40 BN=128 tasks, including bs=1) 1-to-4 into BN=32 Split-K4.
  if (!any_hot) {
    int cold_cum_w[4];
    int acc_c = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      acc_c += __popcll(cold_masks[w]);
      cold_cum_w[w] = acc_c;
    }
    const int total_cold_tasks = total_cold_experts * nblocks;
    const int rem_tasks = total_cold_tasks % active_grid;
    const bool split_tail = (k >= 2048) && (rem_tasks > 0) && (rem_tasks <= 40);
    const int bulk_cold_tasks = split_tail ? (total_cold_tasks - rem_tasks) : total_cold_tasks;

    for (int ctask = bx_cta; ctask < bulk_cold_tasks; ctask += active_grid) {
      const int tile = ctask / nblocks;
      const int bx = ctask - tile * nblocks;
      int w_idx = 0;
      int prev_c = 0;
      if (tile >= cold_cum_w[0]) {
        if (tile < cold_cum_w[1]) { w_idx = 1; prev_c = cold_cum_w[0]; }
        else if (tile < cold_cum_w[2]) { w_idx = 2; prev_c = cold_cum_w[1]; }
        else { w_idx = 3; prev_c = cold_cum_w[2]; }
      }
      const uint64_t cm = cold_masks[w_idx];
      const int rem = tile - prev_c;
      const int pos = __popcll(cm & lower);
      const uint64_t hit = __ballot(pos == rem && ((cm >> lane) & 1ULL));
      const int expert = w_idx * 64 + (__ffsll(static_cast<unsigned long long>(hit)) - 1);
      const int m_valid = __builtin_amdgcn_readfirstlane(live_lds[expert]);

      compute_w8a8_tile<FMT, Out, 4, 1, 1, 0x00800000u>(
          input, weight, token_scale, channel_scale, output,
          expert, expert * capacity, m_valid, bx, n, k, smem);
      w8_sync_cta();
    }

    if (split_tail) {
      const int rem_sk_tasks = rem_tasks * 4;
      const uint32_t b_lane = uint32_t(lane * 16);
      const uint32_t b_k_stride = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(n32 * 2048)));
      N32Word* __restrict__ red_lds = reinterpret_cast<N32Word*>(smem);

      for (int stask = bx_cta; stask < rem_sk_tasks; stask += active_grid) {
        const int ctask = bulk_cold_tasks + (stask >> 2);
        const int tile = ctask / nblocks;
        const int nt = (ctask - tile * nblocks) * 4 + (stask & 3);
        if (nt >= n32) continue;

        int w_idx = 0;
        int prev_c = 0;
        if (tile >= cold_cum_w[0]) {
          if (tile < cold_cum_w[1]) { w_idx = 1; prev_c = cold_cum_w[0]; }
          else if (tile < cold_cum_w[2]) { w_idx = 2; prev_c = cold_cum_w[1]; }
          else { w_idx = 3; prev_c = cold_cum_w[2]; }
        }
        const uint64_t cm = cold_masks[w_idx];
        const int rem = tile - prev_c;
        const int pos = __popcll(cm & lower);
        const uint64_t hit = __ballot(pos == rem && ((cm >> lane) & 1ULL));
        const int expert = w_idx * 64 + (__ffsll(static_cast<unsigned long long>(hit)) - 1);
        const int live = __builtin_amdgcn_readfirstlane(live_lds[expert]);

        const uint32_t b_nt_bytes = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(nt * 2048)));
        N32Word br = w8_rsrc_b<0x00800000u>(weight + int64_t(expert) * chunks * n32 * 128);
        const int64_t first = int64_t(expert) * capacity;
        const auto* act = reinterpret_cast<const W8Reg16*>(input + (first + min(r, live - 1)) * int64_t(k)) + g;
        Acc acc[2] = {Trait::zero(), Trait::zero()};

        constexpr int Splits = 4, Batch = 2;
        int base = 0;
#pragma clang loop unroll(disable)
        for (; base + Splits * Batch <= chunks; base += Splits * Batch) {
          W8Reg16 wv[Batch][2];
          W8Reg16 xv[Batch];
#pragma unroll
          for (int j = 0; j < Batch; ++j) {
            const int h = base + j * Splits + wave;
            w8_load_b<1>(wv[j], b_lane, br, b_nt_bytes + uint32_t(h) * b_k_stride);
            xv[j] = act[h * 4];
          }
          wait_w8_loads<0>();
#pragma unroll
          for (int j = 0; j < Batch; ++j) {
            acc[0] = Trait::mma(xv[j].half[0], wv[j][0].half[0], acc[0]);
            acc[1] = Trait::mma(xv[j].half[0], wv[j][0].half[1], acc[1]);
            acc[0] = Trait::mma(xv[j].half[1], wv[j][1].half[0], acc[0]);
            acc[1] = Trait::mma(xv[j].half[1], wv[j][1].half[1], acc[1]);
          }
        }
#pragma clang loop unroll(disable)
        for (; base < chunks; base += Splits) {
          const int h = base + wave;
          if (h < chunks) {
            W8Reg16 wv[2];
            w8_load_b<1>(wv, b_lane, br, b_nt_bytes + uint32_t(h) * b_k_stride);
            W8Reg16 xv = act[h * 4];
            wait_w8_loads<0>();
            acc[0] = Trait::mma(xv.half[0], wv[0].half[0], acc[0]);
            acc[1] = Trait::mma(xv.half[0], wv[0].half[1], acc[1]);
            acc[0] = Trait::mma(xv.half[1], wv[1].half[0], acc[0]);
            acc[1] = Trait::mma(xv.half[1], wv[1].half[1], acc[1]);
          }
        }

        if (wave && r < live) {
#pragma unroll
          for (int p = 0; p < 2; ++p) {
            red_lds[((wave - 1) * 2 + p) * 64 + g * 16 + r] = __builtin_bit_cast(N32Word, acc[p]);
          }
        }
        __syncthreads();
        if (!wave && r < live) {
#pragma unroll
          for (int q = 1; q < Splits; ++q) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
              acc[p] += __builtin_bit_cast(Acc, red_lds[((q - 1) * 2 + p) * 64 + g * 16 + r]);
            }
          }
          const int col = nt * 32 + g * 8;
          const float sx = token_scale[first + r];
          const float* sb_e = channel_scale + int64_t(expert) * n + col;
          union OutVec { U16x8 v16; uint32_t u32[4]; } out_v;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            float v0 = float(acc[0][j]) * sx * sb_e[2 * j + 0];
            float v1 = float(acc[1][j]) * sx * sb_e[2 * j + 1];
            out_v.u32[j] = pack_out_pair_w8<Out>(v0, v1);
          }
          Out* dst = output + (first + r) * n + col;
          if ((reinterpret_cast<uintptr_t>(output) & 15) == 0) {
            *reinterpret_cast<U16x8*>(dst) = out_v.v16;
          } else {
            const Out* elems = reinterpret_cast<const Out*>(&out_v);
#pragma unroll
            for (int j = 0; j < 8; ++j) dst[j] = elems[j];
          }
        }
        if (stask + active_grid < rem_sk_tasks) {
          __syncthreads();
        }
      }
    }
    return;
  }

  int total_hot_tasks = 0;

  // Phase 1: Hot experts (live > 16) run 100% branch-free BM=32 BN=128.
  {
    int hot_cum_w[4];
    int base_tiles = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int lv = live_lds[w * 64 + lane];
      int t_cnt = (lv > 16) ? ((lv + 31) >> 5) : 0;
#pragma unroll
      for (int shift = 1; shift < 64; shift <<= 1) {
        const int other = __shfl_up(t_cnt, shift, 64);
        if (lane >= shift) t_cnt += other;
      }
      if (wave == 0) {
        hot_prefix_lds[w * 64 + lane] = base_tiles + t_cnt;
      }
      base_tiles += __builtin_amdgcn_readfirstlane(__shfl(t_cnt, 63, 64));
      hot_cum_w[w] = base_tiles;
    }
    __syncthreads();
    total_hot_tasks = base_tiles * nblocks;

    for (int task = bx_cta; task < total_hot_tasks; task += active_grid) {
      const int tile = task / nblocks;
      const int bx = task - tile * nblocks;
      int w_idx = 0;
      if (tile >= hot_cum_w[0]) {
        if (tile < hot_cum_w[1]) w_idx = 1;
        else if (tile < hot_cum_w[2]) w_idx = 2;
        else w_idx = 3;
      }
      const int pfx = hot_prefix_lds[w_idx * 64 + lane];
      const uint64_t mask = __ballot(pfx > tile);
      const int idx = __ffsll(static_cast<unsigned long long>(mask)) - 1;
      const int expert = w_idx * 64 + idx;
      const int live = __builtin_amdgcn_readfirstlane(live_lds[expert]);
      const int first_tile = __builtin_amdgcn_readfirstlane(hot_prefix_lds[expert]) - ((live + 31) >> 5);
      const int m = __builtin_amdgcn_readfirstlane((tile - first_tile) * 32);
      const int m_valid = __builtin_amdgcn_readfirstlane(min(32, live - m));

      compute_w8a8_tile<FMT, Out, 4, 2, 1, 0x00800000u>(
          input, weight, token_scale, channel_scale, output,
          expert, expert * capacity + m, m_valid, bx, n, k, smem);
      w8_sync_cta();
    }
  }

  // Phase 2: Cold experts (1 <= live <= 16) run 100% branch-free BM=16 BN=128
  // via zero-bubble persistent work-continuation across all CTAs.
  if (total_cold_experts > 0) {
    int cold_cum_w[4];
    int acc_c = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      acc_c += __popcll(cold_masks[w]);
      cold_cum_w[w] = acc_c;
    }
    const int total_cold_tasks = total_cold_experts * nblocks;
    const int first_cold = (bx_cta >= total_hot_tasks)
        ? (bx_cta - total_hot_tasks)
        : (bx_cta + ((total_hot_tasks - bx_cta + active_grid - 1) / active_grid) * active_grid - total_hot_tasks);

    for (int ctask = first_cold; ctask < total_cold_tasks; ctask += active_grid) {
      const int tile = ctask / nblocks;
      const int bx = ctask - tile * nblocks;
      int w_idx = 0;
      int prev_c = 0;
      if (tile >= cold_cum_w[0]) {
        if (tile < cold_cum_w[1]) { w_idx = 1; prev_c = cold_cum_w[0]; }
        else if (tile < cold_cum_w[2]) { w_idx = 2; prev_c = cold_cum_w[1]; }
        else { w_idx = 3; prev_c = cold_cum_w[2]; }
      }
      const uint64_t cm = cold_masks[w_idx];
      const int rem = tile - prev_c;
      const int pos = __popcll(cm & lower);
      const uint64_t hit = __ballot(pos == rem && ((cm >> lane) & 1ULL));
      const int expert = w_idx * 64 + (__ffsll(static_cast<unsigned long long>(hit)) - 1);
      const int m_valid = __builtin_amdgcn_readfirstlane(live_lds[expert]);

      compute_w8a8_tile<FMT, Out, 4, 1, 1, 0x00800000u>(
          input, weight, token_scale, channel_scale, output,
          expert, expert * capacity, m_valid, bx, n, k, smem);
      w8_sync_cta();
    }
  }
}

// ============================================================================
// 7. Indexed Top-K MoE Persistent Double-Buffered Slider (sched=30) + Fallback
// ============================================================================
template <int FMT, int M_TILES, int CUR, bool FIRST>
__device__ __forceinline__ void w8_indexed_k_step_vec(
    int s, int stages, uint32_t next_b_off,
    uint32_t lds_base, uint8_t* smem, int row, int cg, int tid, int r0, int r1,
    const N32Word* a0_vec, const N32Word* a1_vec,
    uint32_t b_lane, N32Word br,
    W8Reg16 (&a_reg)[M_TILES], W8Reg16 (&cur_b)[4], W8Reg16 (&nxt_b)[4],
    typename W8Fmt<FMT>::Acc (&acc)[M_TILES][4]) {
  constexpr int NXT = CUR ^ 1;
  constexpr int BM = M_TILES * 16;
  constexpr int BUF_BYTES = M_TILES * 1024;

  w8_read_a_lds<M_TILES, CUR, BUF_BYTES>(a_reg, lds_base, row, cg);
  asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(cur_b[0].u4), "+v"(cur_b[1].u4), "+v"(cur_b[2].u4), "+v"(cur_b[3].u4) :: "memory");
  __builtin_amdgcn_sched_barrier(0);

  N32Word a_ldg0{0, 0, 0, 0};
  N32Word a_ldg1{0, 0, 0, 0};
  if (s + 1 < stages) {
    const int k_vec_off = (s + 1) * 4;
    if (r0 < BM) a_ldg0 = a0_vec[k_vec_off];
    if constexpr (M_TILES > 4) {
      if (r1 < BM) a_ldg1 = a1_vec[k_vec_off];
    }
    w8_load_b<2>(nxt_b, b_lane, br, next_b_off);
  }

  asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);

  w8_mma_half<FMT, M_TILES, 2, 0, 0, FIRST>(a_reg, cur_b[0], cur_b[1], acc);
  if constexpr (M_TILES > 1) {
    w8_mma_half<FMT, M_TILES, 2, 0, 1, FIRST>(a_reg, cur_b[0], cur_b[1], acc);
  }
  w8_mma_half<FMT, M_TILES, 2, 1, 0, FIRST>(a_reg, cur_b[2], cur_b[3], acc);
  if constexpr (M_TILES > 1) {
    w8_mma_half<FMT, M_TILES, 2, 1, 1, FIRST>(a_reg, cur_b[2], cur_b[3], acc);
  }

  if (s + 1 < stages) {
    asm volatile("s_waitcnt vmcnt(4)\n" ::: "memory");
    uint8_t* stage_smem = smem + NXT * BUF_BYTES;
    if (r0 < BM) *reinterpret_cast<N32Word*>(stage_smem + tid * 16) = a_ldg0;
    if constexpr (M_TILES > 4) {
      if (r1 < BM) *reinterpret_cast<N32Word*>(stage_smem + (tid + 256) * 16) = a_ldg1;
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
    w8_sync_cta();
  }
}

template <int FMT, typename Out, int M_TILES, uint32_t B_FLAGS>
__device__ __forceinline__ void compute_indexed_tile_w8(
    const uint8_t* __restrict__ a_ptr, const N32Word* __restrict__ b_ptr,
    const float* __restrict__ sa_ptr, const float* __restrict__ sb_ptr,
    Out* __restrict__ c_ptr, const int* __restrict__ sorted,
    int rows, int experts, int n, int k, int top_k,
    int expert, int first, int live, int bx, uint8_t* smem) {
  constexpr int BM = M_TILES * 16;
  constexpr int BUF_BYTES = M_TILES * 1024;
  const int tid = int(threadIdx.x);
  const int lane = tid & 63;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int row = lane & 15;
  const int cg = lane >> 4;
  const uint32_t lds_base = uint32_t(reinterpret_cast<uintptr_t>(smem));
  const int stages = k >> 6;
  const int n32 = n >> 5;
  const int64_t row_limit = int64_t(rows) * top_k;

  const int r0 = tid >> 2;
  const int r1 = r0 + 64;
  const int cg_swiz0 = (tid & 3) ^ ((r0 >> 1) & 3);
  const int cg_swiz1 = (tid & 3) ^ ((r1 >> 1) & 3);

  auto resolve_in_row = [&](int rr) -> int64_t {
    if (rr >= live) return 0;
    int dst = sorted[first + rr];
    if (dst < 0 || int64_t(dst) >= row_limit) return 0;
    return int64_t(dst / top_k);
  };
  const int64_t safe_r0 = (r0 < BM) ? resolve_in_row(r0) : 0;
  const int64_t safe_r1 = (M_TILES > 4 && r1 < BM) ? resolve_in_row(r1) : 0;

  N32Word br = w8_rsrc_b<B_FLAGS>(b_ptr + int64_t(expert) * stages * n32 * 128);
  const uint32_t b_lane = uint32_t(lane * 16);
  const int raw_nt = bx * 8 + wave * 2;
  const int safe_nt = min(raw_nt, max(0, n32 - 2));
  const uint32_t b_n_base = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(safe_nt * 2048)));
  const uint32_t b_k_stride = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(n32 * 2048)));

  typename W8Fmt<FMT>::Acc acc[M_TILES][4];
  W8Reg16 a_reg[M_TILES];
  W8Reg16 packed[2][4];

  const int64_t a_bytes = int64_t(rows) * int64_t(k);
  if (a_bytes > 0 && a_bytes < (1LL << 31)) {
    N32Word ar = w8_rsrc_c(a_ptr, uint32_t(a_bytes));
    const uint32_t av0 = uint32_t(safe_r0 * k + cg_swiz0 * 16);
    const uint32_t av1 = uint32_t(safe_r1 * k + cg_swiz1 * 16);

    if (wave < M_TILES) {
      const uint32_t m0 = lds_base + uint32_t(wave * 1024);
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, 0 offen lds\n"
                   : : "v"(av0), "s"(m0), "s"(ar) : "memory");
    }
    if constexpr (M_TILES > 4) {
      if (wave + 4 < M_TILES) {
        const uint32_t m0 = lds_base + uint32_t((wave + 4) * 1024);
        asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, 0 offen lds\n"
                     : : "v"(av1), "s"(m0), "s"(ar) : "memory");
      }
    }
    w8_load_b<2>(packed[0], b_lane, br, b_n_base);
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    w8_sync_cta();

    uint32_t k_soff = b_n_base + b_k_stride;
    w8_k_step<FMT, 4, M_TILES, 2, 0, true>(
        0, stages, k_soff, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, a_reg, packed, acc);
    int s = 1;
#pragma unroll 1
    for (; s + 1 < stages; s += 2) {
      k_soff += b_k_stride;
      w8_k_step<FMT, 4, M_TILES, 2, 1, false>(
          s, stages, k_soff, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, a_reg, packed, acc);
      k_soff += b_k_stride;
      w8_k_step<FMT, 4, M_TILES, 2, 0, false>(
          s + 1, stages, k_soff, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, a_reg, packed, acc);
    }
    if (s < stages) {
      w8_k_step<FMT, 4, M_TILES, 2, 1, false>(
          s, stages, 0u, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, a_reg, packed, acc);
    }
  } else {
    const N32Word* a0_vec = reinterpret_cast<const N32Word*>(a_ptr + safe_r0 * k + cg_swiz0 * 16);
    const N32Word* a1_vec = reinterpret_cast<const N32Word*>(a_ptr + safe_r1 * k + cg_swiz1 * 16);
    if (r0 < BM) *reinterpret_cast<N32Word*>(smem + tid * 16) = a0_vec[0];
    if constexpr (M_TILES > 4) {
      if (r1 < BM) *reinterpret_cast<N32Word*>(smem + (tid + 256) * 16) = a1_vec[0];
    }
    w8_load_b<2>(packed[0], b_lane, br, b_n_base);
    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
    w8_sync_cta();

    uint32_t k_soff = b_n_base + b_k_stride;
    w8_indexed_k_step_vec<FMT, M_TILES, 0, true>(
        0, stages, k_soff, lds_base, smem, row, cg, tid, r0, r1,
        a0_vec, a1_vec, b_lane, br, a_reg, packed[0], packed[1], acc);
    int s = 1;
#pragma unroll 1
    for (; s + 1 < stages; s += 2) {
      k_soff += b_k_stride;
      w8_indexed_k_step_vec<FMT, M_TILES, 1, false>(
          s, stages, k_soff, lds_base, smem, row, cg, tid, r0, r1,
          a0_vec, a1_vec, b_lane, br, a_reg, packed[1], packed[0], acc);
      k_soff += b_k_stride;
      w8_indexed_k_step_vec<FMT, M_TILES, 0, false>(
          s + 1, stages, k_soff, lds_base, smem, row, cg, tid, r0, r1,
          a0_vec, a1_vec, b_lane, br, a_reg, packed[0], packed[1], acc);
    }
    if (s < stages) {
      w8_indexed_k_step_vec<FMT, M_TILES, 1, false>(
          s, stages, 0u, lds_base, smem, row, cg, tid, r0, r1,
          a0_vec, a1_vec, b_lane, br, a_reg, packed[1], packed[0], acc);
    }
  }

  const int col_base = bx * 256 + wave * 64;
  if (col_base >= n) return;
  const float* sb_e = sb_ptr + int64_t(expert) * n + col_base;
  float bs[2][8];
#pragma unroll
  for (int nh = 0; nh < 2; ++nh) {
    const int c = nh * 32 + cg * 8;
    if (col_base + nh * 32 < n) {
#pragma unroll
      for (int i = 0; i < 8; ++i) bs[nh][i] = sb_e[c + i];
    }
  }
  const bool aligned_out = (reinterpret_cast<uintptr_t>(c_ptr) & 15) == 0;

#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
    const int r_local = mi * 16 + row;
    if (r_local < live) {
      const int dst_row = sorted[first + r_local];
      if (dst_row >= 0 && int64_t(dst_row) < row_limit) {
        const float as = sa_ptr[dst_row / top_k];
#pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
          const int c = col_base + nh * 32 + cg * 8;
          if (c < n) {
            union OutVec { U16x8 v16; uint32_t u32[4]; } out_v;
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
              float v0 = float(acc[mi][nh * 2 + 0][rr]) * as * bs[nh][2 * rr + 0];
              float v1 = float(acc[mi][nh * 2 + 1][rr]) * as * bs[nh][2 * rr + 1];
              out_v.u32[rr] = pack_out_pair_w8<Out>(v0, v1);
            }
            Out* dst = c_ptr + int64_t(dst_row) * n + c;
            if (aligned_out) {
              *reinterpret_cast<U16x8*>(dst) = out_v.v16;
            } else {
              const Out* elems = reinterpret_cast<const Out*>(&out_v);
#pragma unroll
              for (int i = 0; i < 8; ++i) dst[i] = elems[i];
            }
          }
        }
      }
    }
  }
}

template <int FMT, typename Out, int MAX_M_TILES, uint32_t B_FLAGS>
__global__ __launch_bounds__(256, 2)
void kernel_indexed_slider_w8(
    const uint8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const int* __restrict__ sorted,
    const int* __restrict__ ids, const int* __restrict__ padded,
    int rows, int experts, int n, int k, int top_k, int block_rows, int sorted_capacity,
    int num_blocks) {
  extern __shared__ uint8_t smem[];
  const int n_blocks = (n + 255) >> 8;
  const int64_t valid_padded = max(int64_t{0}, min(int64_t(*padded), int64_t(sorted_capacity)));
  const int64_t active_m_blocks = min(int64_t(num_blocks), (valid_padded + block_rows - 1) / block_rows);
  const int64_t total_tasks = active_m_blocks * n_blocks;
  if (total_tasks <= 0 || rows <= 0) return;

  const int lane = int(threadIdx.x) & 63;
  const int64_t row_limit = int64_t(rows) * top_k;

  for (int64_t task = int64_t(blockIdx.x); task < total_tasks; task += int64_t(gridDim.x)) {
    const int m_blk = int(task / n_blocks);
    const int bx = int(task - int64_t(m_blk) * n_blocks);
    const int first = m_blk * block_rows;
    const int live = int(min(int64_t(block_rows), valid_padded - int64_t(first)));
    if (live > 0) {
      const int e = __builtin_amdgcn_readfirstlane(ids[m_blk]);
      if (e >= 0 && e < experts) {
        int last_valid = -1;
        for (int off = lane; off < live; off += 64) {
          int s = sorted[first + off];
          if (s >= 0 && int64_t(s) < row_limit) last_valid = off;
        }
#pragma unroll
        for (int sh = 32; sh >= 1; sh >>= 1) last_valid = max(last_valid, __shfl_xor(last_valid, sh, 64));
        const int eff_live = __builtin_amdgcn_readfirstlane(last_valid + 1);
        if (eff_live > 0) {
          if constexpr (MAX_M_TILES == 8) {
            if (eff_live <= 16) {
              compute_indexed_tile_w8<FMT, Out, 1, B_FLAGS>(a, b, sa, sb, c, sorted, rows, experts, n, k, top_k, e, first, eff_live, bx, smem);
            } else if (eff_live <= 32) {
              compute_indexed_tile_w8<FMT, Out, 2, B_FLAGS>(a, b, sa, sb, c, sorted, rows, experts, n, k, top_k, e, first, eff_live, bx, smem);
            } else if (eff_live <= 64) {
              compute_indexed_tile_w8<FMT, Out, 4, B_FLAGS>(a, b, sa, sb, c, sorted, rows, experts, n, k, top_k, e, first, eff_live, bx, smem);
            } else {
              compute_indexed_tile_w8<FMT, Out, 8, B_FLAGS>(a, b, sa, sb, c, sorted, rows, experts, n, k, top_k, e, first, eff_live, bx, smem);
            }
          } else if constexpr (MAX_M_TILES == 4) {
            if (eff_live <= 16) {
              compute_indexed_tile_w8<FMT, Out, 1, B_FLAGS>(a, b, sa, sb, c, sorted, rows, experts, n, k, top_k, e, first, eff_live, bx, smem);
            } else if (eff_live <= 32) {
              compute_indexed_tile_w8<FMT, Out, 2, B_FLAGS>(a, b, sa, sb, c, sorted, rows, experts, n, k, top_k, e, first, eff_live, bx, smem);
            } else {
              compute_indexed_tile_w8<FMT, Out, 4, B_FLAGS>(a, b, sa, sb, c, sorted, rows, experts, n, k, top_k, e, first, eff_live, bx, smem);
            }
          } else if constexpr (MAX_M_TILES == 2) {
            if (eff_live <= 16) {
              compute_indexed_tile_w8<FMT, Out, 1, B_FLAGS>(a, b, sa, sb, c, sorted, rows, experts, n, k, top_k, e, first, eff_live, bx, smem);
            } else {
              compute_indexed_tile_w8<FMT, Out, 2, B_FLAGS>(a, b, sa, sb, c, sorted, rows, experts, n, k, top_k, e, first, eff_live, bx, smem);
            }
          } else {
            compute_indexed_tile_w8<FMT, Out, 1, B_FLAGS>(a, b, sa, sb, c, sorted, rows, experts, n, k, top_k, e, first, eff_live, bx, smem);
          }
        }
      }
    }
    w8_sync_cta();
  }
}

// General arbitrary-block_rows fallback for indexed / non-standard routing
template <int FMT, typename Out, typename Count, int LAY_MODE>
__global__ __launch_bounds__(256)
void w8_routed_fallback(
    const uint8_t* __restrict__ a, const N32Word* __restrict__ w,
    const float* __restrict__ sa, const float* __restrict__ sw,
    Out* __restrict__ out, const Count* __restrict__ layout,
    const int* __restrict__ sorted, const int* __restrict__ ids, const int* __restrict__ padded,
    int rows, int experts, int n, int k, int top_k, int block_rows, int sorted_capacity) {
  using Trait = W8Fmt<FMT>;
  using Acc = typename Trait::Acc;
  const int tile = int(blockIdx.x) * 4 + int(threadIdx.x) / 64;
  const int lane = int(threadIdx.x) & 63;
  const int r = lane & 15, g = lane >> 4;
  constexpr bool INDEXED = LAY_MODE == 3;
  const int n32 = (n + 31) >> 5;
  if (tile >= n32) return;

  int e = int(blockIdx.z), first = 0, live = rows;
  if constexpr (INDEXED) {
    // The last Z slice can contain extra blocks. Check the sorted capacity
    // before looking up an expert or reading any sorted token IDs.
    const int64_t block = int64_t(blockIdx.z) * gridDim.y + blockIdx.y;
    const int limit = min(*padded, sorted_capacity);
    if (block * block_rows >= limit) return;
    first = int(block * block_rows);
    live = min(block_rows, limit - first);
    e = ids[block];
    if (e < 0 || e >= experts) return;
  } else if constexpr (LAY_MODE == 1) {
    // E counts, each bounded by the physical capacity of one expert.
    slider_expert_span_w8<Count, 16, 4, 1>(layout, rows / experts, e, first, live);
  } else if constexpr (LAY_MODE == 2) {
    // E+1 offsets into the shared rows buffer.
    slider_expert_span_w8<Count, 16, 4, 2>(layout, rows, e, first, live);
  } else {
    static_assert(LAY_MODE == 0);  // Dense has no routing metadata.
  }

  const int chunks = k >> 6;
  const N32Word* be = w + int64_t(e) * chunks * n32 * 128;
  for (int m = INDEXED ? 0 : int(blockIdx.y) * 16; m < live; m += INDEXED ? 16 : int(gridDim.y) * 16) {
    int dst = first + m + r;
    bool valid = m + r < live;
    if constexpr (INDEXED) {
      dst = valid ? sorted[dst] : -1;
      valid = dst >= 0 && int64_t(dst) < int64_t(rows) * top_k;
    }
    int src = valid ? (INDEXED ? dst / top_k : dst) : 0;
    Acc sum[2] = {Trait::zero(), Trait::zero()};
    for (int h = 0; h < chunks; ++h) {
      W8Reg16 av, bv0, bv1;
      __builtin_memcpy(&av, a + int64_t(src) * k + h * 64 + g * 16, 16);
      const int64_t wbase = (int64_t(h) * n32 + tile) * 128;
      bv0.u4 = be[wbase + lane];
      bv1.u4 = be[wbase + 64 + lane];
      sum[0] = Trait::mma(av.half[0], bv0.half[0], sum[0]);
      sum[1] = Trait::mma(av.half[0], bv0.half[1], sum[1]);
      sum[0] = Trait::mma(av.half[1], bv1.half[0], sum[0]);
      sum[1] = Trait::mma(av.half[1], bv1.half[1], sum[1]);
    }
    const int col = tile * 32 + g * 8;
    if (valid && col < n) {
      store_dense_w8<LAY_MODE>(sum[0], sum[1], sa[src], sw + int64_t(e) * n + col, out + int64_t(dst) * n + col);
    }
  }
}

// ============================================================================
// 8. Host Dispatchers
// ============================================================================
#if defined(HUMMING_TARGET_GFX936)
// Keep in sync with the W8 projection entries in tune/hcu.py.
enum W8ProjectionSchedule {
  kProject = 24,
  kProjectSplitK = 25,
  kProjectNarrow = 26,
  kProjectRows = 27,
  kProjectWide = 28,
  kProjectPersistent = 29,
  kProjectVocab = 31,
  kProjectShortK = 32,
  kProjectGemv = 36,
};

// Traverse M inside a stripe of B panels. The 10-panel Q stripe covers
// 80 CTAs in eight rows on gfx936. The last stripe can be shorter.
template <bool TAIL, int N = 0, int K = 0, int N_PER_WAVE = 2, bool GROUPED = false>
__global__ __launch_bounds__(256, 2)
void w8_project_kernel(const uint8_t* a, const N32Word* b, const float* sa, const float* sb,
                       hip_bfloat16* out, int m, int n, int k, int stripe_width) {
  extern __shared__ uint8_t lds[];
  if constexpr (N) n = N;
  if constexpr (K) k = K;
  const int group = GROUPED ? int(blockIdx.y) : 0;
  const int stride = GROUPED ? int(gridDim.y) : 1;
  const int m_tiles = (m + 127) >> 7;
  int tile, col;
  const int width = N == 32768 ? 10 : stripe_width;
  constexpr bool vocab = (N % 64) == 32;
  const int n_tiles = vocab ? (n + 255) / 256 : n / (128 * N_PER_WAVE);
  swizzle_expert_tile_w8(int(blockIdx.x), m_tiles, n_tiles, width, tile, col);
  const int row = tile * 128;
  const int live = TAIL ? min(128, m - row) : 128;
  constexpr uint32_t weight_flags = K == 256 ? 0u : 0x00800000u;
  compute_w8a8_tile<0, hip_bfloat16, 4, 8, N_PER_WAVE, weight_flags, true, vocab>(
      a + group * k, b, sa + group, sb, out + group * n, group, row, live, col, n, k, lds, stride);
}

__global__ __launch_bounds__(512, 2)
void w8_project_wide(const uint8_t* a, const N32Word* b, const float* sa, const float* sb,
                     hip_bfloat16* out, int m, int n, int k) {
  extern __shared__ uint8_t lds[];
  compute_w8a8_tile<0, hip_bfloat16, 8, 8, 2, 0, true>(
      a, b, sa, sb, out, 0, 0, m, int(blockIdx.x), n, k, lds);
}

// Narrow tiles expose more independent CTAs without splitting the reduction.
// Issue all row tiles of the same B panel together for cache reuse.
template <int MT>
__global__ __launch_bounds__(256, 4)
void w8_project_rows(const uint8_t* a, const N32Word* b, const float* sa, const float* sb,
                     hip_bfloat16* out, int m, int n, int k) {
  extern __shared__ uint8_t lds[];
  constexpr int BM = MT * 16;
  const int group = int(blockIdx.y);
  const int m_tiles = (m + BM - 1) / BM;
  const int row = (int(blockIdx.x) % m_tiles) * BM;
  const int col = int(blockIdx.x) / m_tiles;
  compute_w8a8_tile<0, hip_bfloat16, 4, MT, 1, 0x00800000u, true>(
      a + group * k, b, sa + group, sb, out + group * n, group, row, min(BM, m - row),
      col, n, k, lds, int(gridDim.y));
}

// One wave owns a 16x32 tile. Short reductions fit in registers, so all
// A and B reads can be issued before the first MMAC without staging in LDS.
template <int K>
__global__ __launch_bounds__(64)
void w8_project_short_k(const uint8_t* __restrict__ a, const N32Word* __restrict__ b,
                        const float* __restrict__ sa, const float* __restrict__ sb,
                        hip_bfloat16* __restrict__ out, int m, int n) {
  constexpr int stages = K / 64;
  const int lane = int(threadIdx.x);
  const int nt = int(blockIdx.x) % (n / 32);
  const int row = int(blockIdx.x) / (n / 32) * 16 + (lane & 15);
  const int g = lane >> 4;
  const auto* ar = reinterpret_cast<const W8Reg16*>(a + int64_t(min(row, m - 1)) * K);
  W8Reg16 av[stages], bv[stages][2];
#pragma unroll
  for (int j = 0; j < stages; ++j) {
    av[j] = ar[j * 4 + g];
    const int offset = (j * (n / 32) + nt) * 128 + lane;
    bv[j][0].u4 = b[offset];
    bv[j][1].u4 = b[offset + 64];
  }

  I32x4 sum[2] = {};
#pragma unroll
  for (int j = 0; j < stages; ++j) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      sum[0] = W8Fmt<0>::mma(av[j].half[h], bv[j][h].half[0], sum[0]);
      sum[1] = W8Fmt<0>::mma(av[j].half[h], bv[j][h].half[1], sum[1]);
    }
  }

  if (row >= m) return;
  const int col = nt * 32 + g * 8;
  const float sx = sa[row];
  N32Word packed;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float x = w8_rescale<true>(float(sum[0][j]), sx, sb[col + j * 2]);
    const float y = w8_rescale<true>(float(sum[1][j]), sx, sb[col + j * 2 + 1]);
    packed[j] = pack_out_pair_w8<hip_bfloat16>(x, y);
  }
  __builtin_memcpy(out + int64_t(row) * n + col, &packed, sizeof(packed));
}

template <int M_TILES, int BATCH, int SPLITS = 4, bool BUFFER_A = false>
int launch_project_splitk(const uint8_t* a, const N32Word* b, const float* sa, const float* sb,
                          hip_bfloat16* out, int m, int groups, int n, int k, hipStream_t stream) {
  constexpr int BM = M_TILES * 16;
  const dim3 grid((n / 32) * ((m + BM - 1) / BM), groups);
  dense_splitk_w8_kernel<0, hip_bfloat16, M_TILES, true, BATCH, SPLITS, BUFFER_A>
      <<<grid, 64 * SPLITS, 2048 * (SPLITS - 1) * M_TILES, stream>>>(a, b, sa, sb, out, m, n, k);
  return hipGetLastError();
}

// Narrow grids need two batches in flight. With enough independent N tiles,
// trade fewer concurrent loads for lower register and reduction pressure.
template <int MT>
int launch_project_buffered(const uint8_t* a, const N32Word* b, const float* sa, const float* sb,
                            hip_bfloat16* out, int m, int groups, int n, int k, bool narrow, bool stagger,
                            hipStream_t stream) {
  if (narrow) return launch_project_splitk<MT, 2, 4, true>(a, b, sa, sb, out, m, groups, n, k, stream);
  if (stagger) return launch_project_splitk<MT, 1, 2, true>(a, b, sa, sb, out, m, groups, n, k, stream);
  return launch_project_splitk<MT, 1, 4, true>(a, b, sa, sb, out, m, groups, n, k, stream);
}

constexpr int kGemvN = 32768;
constexpr int kGemvK = 1280;
constexpr int kGemvWaves = 8;

template <int M>
__global__ __launch_bounds__(kGemvWaves * 64)
void w8_project_gemv(const uint8_t* __restrict__ a, const N32Word* __restrict__ b,
                     const float* __restrict__ sa, const float* __restrict__ sb,
                     hip_bfloat16* __restrict__ out) {
  constexpr int n32 = kGemvN / 32;
  const int panel = int(blockIdx.x) * kGemvWaves + (int(threadIdx.x) >> 6);
  const int lane = int(threadIdx.x) & 63;
  const int k_group = lane >> 4;
  const int col_pair = lane & 15;
  const int col = panel * 32 + (col_pair & 3) * 8 + (col_pair >> 2) * 2;
  const auto* b_panel = b + panel * 128 + lane;
  int even[M] = {};
  int odd[M] = {};
  int even_hi[M] = {};
  int odd_hi[M] = {};

  // Each wave covers one N32 panel. Four lanes split the K fragments of
  // each column pair so both rows can reuse the same packed weight load.
#pragma unroll 4
  for (int tile = 0; tile < kGemvK / 64; ++tile) {
    const auto* weights = b_panel + int64_t(tile) * n32 * 128;
    const N32Word w0 = __builtin_nontemporal_load(weights);
    const N32Word w1 = __builtin_nontemporal_load(weights + 64);
#pragma unroll
    for (int row = 0; row < M; ++row) {
      const auto* input = reinterpret_cast<const N32Word*>(a + row * kGemvK + tile * 64 + k_group * 16);
      const N32Word x = *input;
      even[row] = __builtin_amdgcn_sdot4(x[0], w0[0], even[row], false);
      even[row] = __builtin_amdgcn_sdot4(x[1], w0[1], even[row], false);
      even_hi[row] = __builtin_amdgcn_sdot4(x[2], w1[0], even_hi[row], false);
      even_hi[row] = __builtin_amdgcn_sdot4(x[3], w1[1], even_hi[row], false);
      odd[row] = __builtin_amdgcn_sdot4(x[0], w0[2], odd[row], false);
      odd[row] = __builtin_amdgcn_sdot4(x[1], w0[3], odd[row], false);
      odd_hi[row] = __builtin_amdgcn_sdot4(x[2], w1[2], odd_hi[row], false);
      odd_hi[row] = __builtin_amdgcn_sdot4(x[3], w1[3], odd_hi[row], false);
    }
  }
#pragma unroll
  for (int row = 0; row < M; ++row) {
    even[row] += even_hi[row];
    odd[row] += odd_hi[row];
    even[row] += __shfl_xor(even[row], 16, 64);
    even[row] += __shfl_xor(even[row], 32, 64);
    odd[row] += __shfl_xor(odd[row], 16, 64);
    odd[row] += __shfl_xor(odd[row], 32, 64);
    if (k_group == 0) {
      const float x = w8_rescale<true>(float(even[row]), sa[row], sb[col]);
      const float y = w8_rescale<true>(float(odd[row]), sa[row], sb[col + 1]);
      const uint32_t value = pack_out_pair_w8<hip_bfloat16>(x, y);
      __builtin_memcpy(out + row * kGemvN + col, &value, sizeof(value));
    }
  }
}

int launch_project_w8(const uint8_t* a, const N32Word* b, const float* sa, const float* sb,
                      hip_bfloat16* out, int m, int groups, int n, int k, int schedule, int blocks,
                      hipStream_t stream) {
  if (m <= 0) return hipSuccess;
  if (schedule == kProjectGemv) {
    if (groups != 1 || m > 2 || n != kGemvN || k != kGemvK) return hipErrorInvalidValue;
    constexpr int grid = kGemvN / (32 * kGemvWaves);
    if (m == 1) {
      w8_project_gemv<1><<<grid, 64 * kGemvWaves, 0, stream>>>(a, b, sa, sb, out);
    } else {
      w8_project_gemv<2><<<grid, 64 * kGemvWaves, 0, stream>>>(a, b, sa, sb, out);
    }
    return hipGetLastError();
  }
  if (schedule == kProjectShortK) {
    const int grid = ((m + 15) / 16) * (n / 32);
    if (k == 256) {
      w8_project_short_k<256><<<grid, 64, 0, stream>>>(a, b, sa, sb, out, m, n);
    } else if (k == 512) {
      w8_project_short_k<512><<<grid, 64, 0, stream>>>(a, b, sa, sb, out, m, n);
    } else {
      return hipErrorInvalidValue;
    }
    return hipGetLastError();
  }
  if (schedule == kProjectVocab) {
    if (n != 16160) return hipErrorInvalidValue;
    const int panels = (n + 255) / 256;
    const int grid = ((m + 127) / 128) * panels;
    if (k == 256) {
      // Markov weights fit in L2. Traverse the full N stripe for output locality.
      w8_project_kernel<true, 16160, 256><<<grid, 256, 16384, stream>>>(a, b, sa, sb, out, m, n, k, panels);
    } else if (k == 5120) {
      w8_project_kernel<true, 16160, 5120><<<grid, 256, 16384, stream>>>(a, b, sa, sb, out, m, n, k, 4);
    } else {
      return hipErrorInvalidValue;
    }
    return hipGetLastError();
  }
  if (schedule == kProjectSplitK) {
    const int tiles = (n / 32) * groups;
    const bool narrow = tiles < kDefaultW8CUs;
    const bool power_of_two_k = (k & (k - 1)) == 0;
    if (groups == 1 && narrow && k >= 2048 && power_of_two_k) {
      if (m <= 16) return launch_project_splitk<1, 2, 8, true>(a, b, sa, sb, out, m, groups, n, k, stream);
      if (m <= 32) return launch_project_splitk<2, 2, 8, true>(a, b, sa, sb, out, m, groups, n, k, stream);
    }
    if (m <= 16 && tiles <= 64) {
      return launch_project_splitk<1, 4, 8>(a, b, sa, sb, out, m, groups, n, k, stream);
    }
    // Keep two panels in flight on the five-panel indexer Q reduction.
    if (m <= 16 && (k >= 8192 || (groups == 1 && n == 4096 && k == 1280))) {
      return launch_project_splitk<1, 2>(a, b, sa, sb, out, m, groups, n, k, stream);
    }
    if (m <= 16) return launch_project_splitk<1, 4>(a, b, sa, sb, out, m, groups, n, k, stream);
    if (m <= 32) return launch_project_splitk<2, 2>(a, b, sa, sb, out, m, groups, n, k, stream);
    // Interleaved rows with irregular K favor the original flat loads.
    if (m <= 64 && (groups == 1 || power_of_two_k)) {
      const bool stagger = power_of_two_k && tiles >= 2 * kDefaultW8CUs;
      if (m <= 48) return launch_project_buffered<3>(a, b, sa, sb, out, m, groups, n, k, narrow, stagger, stream);
      return launch_project_buffered<4>(a, b, sa, sb, out, m, groups, n, k, narrow, stagger, stream);
    }
    return launch_project_splitk<3, 2>(a, b, sa, sb, out, m, groups, n, k, stream);
  }
  if (schedule == kProjectRows) {
    if (n >= 16160) {
      const dim3 grid(((m + 63) / 64) * ((n + 127) / 128), groups);
      w8_project_rows<4><<<grid, 256, 8192, stream>>>(a, b, sa, sb, out, m, n, k);
    } else {
      const dim3 grid(((m + 15) / 16) * (n / 128), groups);
      w8_project_rows<1><<<grid, 256, 2048, stream>>>(a, b, sa, sb, out, m, n, k);
    }
    return hipGetLastError();
  }
  if (schedule == kProjectPersistent) {
    if (groups != 1 || n % 512 != 0 || blocks <= 0) return hipErrorInvalidValue;
    kernel_slider_bm128_w8<0, hip_bfloat16, int32_t, 8, 2, 0, 0, true>
        <<<blocks, 512, 16384, stream>>>(a, b, sa, sb, out, nullptr, m, 1, n, k);
    return hipGetLastError();
  }
  if (schedule == kProjectWide) {
    if (groups != 1 || n % 512 != 0) return hipErrorInvalidValue;
    if (m <= 128) {
      w8_project_wide<<<n / 512, 512, 16384, stream>>>(a, b, sa, sb, out, m, n, k);
    } else {
      const int grid = ((m + 127) / 128) * (n / 512);
      kernel_bm128_w8<0, hip_bfloat16, int32_t, 8, false, 0, 0, true>
          <<<grid, 512, 16384, stream>>>(a, b, sa, sb, out, nullptr, m, 1, n, k);
    }
    return hipGetLastError();
  }

  // Large K increases the footprint of each panel. Limit concurrent panels
  // for FFN down and the wide vocabulary/Engram projections.
  const int n_tiles = n / (schedule == kProjectNarrow ? 128 : 256);
  int stripe_width = 8;
  if (k == 5120 && groups == 1) stripe_width = n_tiles;
  else if (k >= 12288) stripe_width = 1;
  else if (n >= 16384 && k >= 4096) stripe_width = 4;
  const dim3 grid(((m + 127) >> 7) * n_tiles, groups);
  if (groups > 1) {
    w8_project_kernel<true, 0, 0, 2, true><<<grid, 256, 16384, stream>>>(a, b, sa, sb, out, m, n, k, stripe_width);
  } else if (schedule == kProjectNarrow) {
    w8_project_kernel<true, 0, 0, 1><<<grid, 256, 16384, stream>>>(a, b, sa, sb, out, m, n, k, stripe_width);
  } else if (n == 5120 && k == 2304) {
    w8_project_kernel<true, 5120, 2304><<<grid, 256, 16384, stream>>>(a, b, sa, sb, out, m, n, k, 10);
  } else if (k == 5120) {
    w8_project_kernel<true, 0, 5120><<<grid, 256, 16384, stream>>>(a, b, sa, sb, out, m, n, k, stripe_width);
  } else if (n == 4096 && k == 1280) {
    w8_project_kernel<true, 4096, 1280><<<grid, 256, 16384, stream>>>(a, b, sa, sb, out, m, n, k, 16);
  } else if (n == 32768 && k == 1280) {
    if (m % 128 == 0) {
      w8_project_kernel<false, 32768, 1280><<<grid, 256, 16384, stream>>>(a, b, sa, sb, out, m, n, k, stripe_width);
    } else {
      w8_project_kernel<true, 32768, 1280><<<grid, 256, 16384, stream>>>(a, b, sa, sb, out, m, n, k, stripe_width);
    }
  } else {
    w8_project_kernel<true><<<grid, 256, 16384, stream>>>(a, b, sa, sb, out, m, n, k, stripe_width);
  }
  return hipGetLastError();
}
#endif

template <int FMT, class Out, class Count, int LAY_MODE>
int launch_mode_w8(
    const uint8_t* input, const N32Word* weight, const float* sa, const float* sw, Out* output,
    const void* layout, int rows_or_cap, int experts, int n, int k, int sched_id, int blocks,
    hipStream_t stream) {
  auto counts = static_cast<const Count*>(layout);
  if (rows_or_cap <= 0 || experts <= 0) return hipSuccess;

  const int n_blocks4 = (n + 255) >> 8;
  const int n_blocks8 = (n + 511) >> 9;
  const int default_grid = (blocks > 1) ? blocks : (2 * kDefaultW8CUs);
  const int bm64_grid = (blocks > 1) ? blocks : (3 * kDefaultW8CUs);
  const int bm128_grid = (blocks > 1) ? blocks : (3 * kDefaultW8CUs);
  const int bm256_grid = (blocks > 1) ? blocks : kDefaultW8CUs;
  const int m_tile_shift = (LAY_MODE == 2) ? ((rows_or_cap >> 7) + experts)
                                           : (experts * ((rows_or_cap + 127) >> 7));
  const int m_tile_256 = (LAY_MODE == 2) ? ((rows_or_cap >> 8) + experts)
                                         : (experts * ((rows_or_cap + 255) >> 8));

  int eff_sched = sched_id;
  if (eff_sched == 18) eff_sched = 17;
  if ((k & 127) != 0) {
    if (eff_sched == 34) eff_sched = 23;
    else if (eff_sched == 35) eff_sched = 33;
  }
  // Fall back 8-wave BN=512 schedules to 4-wave BN=256 when N % 512 != 0
  if ((n & 511) != 0) {
    if (eff_sched == 14) eff_sched = 13;
    else if (eff_sched == 15) eff_sched = 11;
    else if (eff_sched == 17) eff_sched = 16;
    else if (eff_sched == 23 || eff_sched == 34) eff_sched = 10;
    else if (eff_sched == 33 || eff_sched == 35) eff_sched = 12;
  }
  if constexpr (LAY_MODE == 0) {
    if (eff_sched == 4 || eff_sched == 5) eff_sched = (rows_or_cap <= 64 && (k % 256 == 0)) ? 6 : 16;
    if (eff_sched == 6 && (rows_or_cap > 64 || (k % 256 != 0))) eff_sched = 7;
  } else {
    if (eff_sched == 5 || eff_sched == 6) eff_sched = 3;
    if constexpr (LAY_MODE == 1) {
      if (eff_sched == 20 || eff_sched == 22) eff_sched = 10;
      else if (eff_sched == 21) eff_sched = 16;
    }
  }

  // One-panel waves handle odd N32 counts and partially populated N32 tails
  // for recognized legacy schedules, FP16 output, and prefill.
  const bool known_legacy =
      (eff_sched >= 1 && eff_sched <= 8) || (eff_sched >= 10 && eff_sched <= 17) ||
      (eff_sched >= 19 && eff_sched <= 23) || (eff_sched >= 33 && eff_sched <= 35);
  if ((n & 63) && eff_sched != 6 && known_legacy) eff_sched = 8;
  switch (eff_sched) {
    case 1:
      kernel_slider_bm16_w8<FMT, Out, Count, LAY_MODE>
          <<<dim3(default_grid), dim3(256), 2048, stream>>>(
              input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 2:
      kernel_slider_bm32_w8<FMT, Out, Count, LAY_MODE>
          <<<dim3(default_grid), dim3(256), 4096, stream>>>(
              input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 3:
      kernel_slider_bm64_w8<FMT, Out, Count, 0x00800000u, LAY_MODE>
          <<<dim3(bm64_grid), dim3(256), 8192, stream>>>(
              input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 4:
      kernel_slider_adapt_w8<FMT, Out, Count, LAY_MODE>
          <<<dim3(bm128_grid), dim3(256), 16384, stream>>>(
              input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 6:
      if constexpr (LAY_MODE == 0) {
        const int n32 = (n + 31) >> 5;
        if (rows_or_cap <= 16) {
          dense_splitk_w8_kernel<FMT, Out, 1>
              <<<dim3(n32 * ((rows_or_cap + 15) >> 4)), dim3(256), 6144, stream>>>(
                  input, weight, sa, sw, output, rows_or_cap, n, k);
        } else if (rows_or_cap <= 32) {
          dense_splitk_w8_kernel<FMT, Out, 2>
              <<<dim3(n32 * ((rows_or_cap + 31) >> 5)), dim3(256), 6144, stream>>>(
                  input, weight, sa, sw, output, rows_or_cap, n, k);
        } else {
          dense_splitk_w8_kernel<FMT, Out, 4>
              <<<dim3(n32 * ((rows_or_cap + 63) >> 6)), dim3(256), 6144, stream>>>(
                  input, weight, sa, sw, output, rows_or_cap, n, k);
        }
        return hipGetLastError();
      }
      break;
    case 7:
      kernel_slider_bm16_bn128_w8<FMT, Out, Count, LAY_MODE>
          <<<dim3(default_grid), dim3(256), 2048, stream>>>(
              input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 8:
      kernel_slider_bm32_bn128_w8<FMT, Out, Count, LAY_MODE>
          <<<dim3(default_grid), dim3(256), 4096, stream>>>(
              input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 10:
      if (m_tile_shift > 0 && n_blocks4 > 0) {
        kernel_bm128_w8<FMT, Out, Count, 4, false, 0x0u, LAY_MODE>
            <<<dim3(m_tile_shift * n_blocks4), dim3(256), 16384, stream>>>(
                input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
      }
      return hipGetLastError();
    case 11:
      if (m_tile_shift > 0 && n_blocks4 > 0) {
        kernel_bm128_w8<FMT, Out, Count, 4, true, 0x0u, LAY_MODE>
            <<<dim3(m_tile_shift * n_blocks4), dim3(256), 16384, stream>>>(
                input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
      }
      return hipGetLastError();
    case 12:
      if (m_tile_shift > 0 && n_blocks4 > 0) {
        kernel_bm128_swizzled_w8<FMT, Out, Count, 4, 2, 0x0u, LAY_MODE>
            <<<dim3(m_tile_shift * n_blocks4), dim3(256), 16384, stream>>>(
                input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
      }
      return hipGetLastError();
    case 13:
      if (m_tile_shift > 0 && n_blocks4 > 0) {
        kernel_bm128_swizzled_w8<FMT, Out, Count, 4, 2, 0x00800000u, LAY_MODE>
            <<<dim3(m_tile_shift * n_blocks4), dim3(256), 16384, stream>>>(
                input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
      }
      return hipGetLastError();
    case 14:
      if (m_tile_shift > 0 && n_blocks8 > 0) {
        kernel_bm128_w8<FMT, Out, Count, 8, true, 0x00800000u, LAY_MODE>
            <<<dim3(m_tile_shift * n_blocks8), dim3(512), 16384, stream>>>(
                input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
      }
      return hipGetLastError();
    case 15:
      if (m_tile_shift > 0 && n_blocks8 > 0) {
        kernel_bm128_w8<FMT, Out, Count, 8, true, 0x0u, LAY_MODE>
            <<<dim3(m_tile_shift * n_blocks8), dim3(512), 16384, stream>>>(
                input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
      }
      return hipGetLastError();
    case 16:
      kernel_slider_bm128_w8<FMT, Out, Count, 4, 2, 0x0u, LAY_MODE>
          <<<dim3(bm128_grid), dim3(256), 16384, stream>>>(
              input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 17:
      kernel_slider_bm128_w8<FMT, Out, Count, 8, 2, 0x0u, LAY_MODE>
          <<<dim3(bm128_grid), dim3(512), 16384, stream>>>(
              input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 19:
      if (m_tile_shift > 0 && n_blocks4 > 0) {
        kernel_bm128_swizzled_w8<FMT, Out, Count, 4, 4, 0x0u, LAY_MODE>
            <<<dim3(m_tile_shift * n_blocks4), dim3(256), 16384, stream>>>(
                input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
      }
      return hipGetLastError();
    case 20:
      if (m_tile_256 > 0 && n_blocks4 > 0) {
        kernel_bm256_2x4_w8<FMT, Out, Count, 4, 0x0u, LAY_MODE>
            <<<dim3(m_tile_256 * n_blocks4), dim3(512), 32768, stream>>>(
                input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
      }
      return hipGetLastError();
    case 21:
      kernel_slider_bm256_2x4_w8<FMT, Out, Count, 4, 0x0u, LAY_MODE>
          <<<dim3(bm256_grid), dim3(512), 32768, stream>>>(
              input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 22:
      if (m_tile_256 > 0 && n_blocks4 > 0) {
        kernel_bm256_2x4_w8<FMT, Out, Count, 0, 0x0u, LAY_MODE>
            <<<dim3(m_tile_256 * n_blocks4), dim3(512), 32768, stream>>>(
                input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
      }
      return hipGetLastError();
    case 23:
      if (m_tile_shift > 0 && n_blocks8 > 0) {
        kernel_bm128_w8<FMT, Out, Count, 8, false, 0x0u, LAY_MODE>
            <<<dim3(m_tile_shift * n_blocks8), dim3(512), 16384, stream>>>(
                input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
      }
      return hipGetLastError();
    case 33:
      if (m_tile_shift > 0 && n_blocks8 > 0) {
        kernel_bm128_swizzled_w8<FMT, Out, Count, 8, 2, 0x0u, LAY_MODE>
            <<<dim3(m_tile_shift * n_blocks8), dim3(512), 16384, stream>>>(
                input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
      }
      return hipGetLastError();
    case 34:
      if (m_tile_shift > 0 && n_blocks8 > 0) {
        kernel_bm128_nw8_bk128_w8<FMT, Out, Count, 0, 0x0u, LAY_MODE>
            <<<dim3(m_tile_shift * n_blocks8), dim3(512), 32768, stream>>>(
                input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
      }
      return hipGetLastError();
    case 35:
      if (m_tile_shift > 0 && n_blocks8 > 0) {
        kernel_bm128_nw8_bk128_w8<FMT, Out, Count, 2, 0x0u, LAY_MODE>
            <<<dim3(m_tile_shift * n_blocks8), dim3(512), 32768, stream>>>(
                input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
      }
      return hipGetLastError();
    default:
      break;
  }
  return hipErrorInvalidValue;
}

template <int FMT, class Out>
int launch_indexed_w8(
    const uint8_t* input, const N32Word* weight, const float* sa, const float* sw, Out* output,
    const int* sorted, const int* ids, const int* padded, int rows, int experts, int n, int k,
    int mode, int blocks, int top_k, int block_rows, int sorted_capacity, hipStream_t stream) {
  const int sched_id = (mode >> 4) & 0xff;
  if ((sched_id == 30 || sched_id == 0) && (k % 64 == 0) && (n % 256 == 0) &&
      (block_rows == 16 || block_rows == 32 || block_rows == 64 || block_rows == 128)) {
    const int persistent_hint = (mode >> 12) & 0xFFFF;
    const int64_t max_tasks = int64_t(blocks) * ((n + 255) >> 8);
    const int grid_x = int(max(int64_t{1}, min(max_tasks, int64_t(persistent_hint > 0 ? persistent_hint : (3 * kDefaultW8CUs)))));
    if (block_rows == 16) {
      kernel_indexed_slider_w8<FMT, Out, 1, 0x0u><<<dim3(grid_x), dim3(256), 2048, stream>>>(
          input, weight, sa, sw, output, sorted, ids, padded, rows, experts, n, k, top_k, 16, sorted_capacity, blocks);
    } else if (block_rows == 32) {
      kernel_indexed_slider_w8<FMT, Out, 2, 0x0u><<<dim3(grid_x), dim3(256), 4096, stream>>>(
          input, weight, sa, sw, output, sorted, ids, padded, rows, experts, n, k, top_k, 32, sorted_capacity, blocks);
    } else if (block_rows == 64) {
      kernel_indexed_slider_w8<FMT, Out, 4, 0x0u><<<dim3(grid_x), dim3(256), 8192, stream>>>(
          input, weight, sa, sw, output, sorted, ids, padded, rows, experts, n, k, top_k, 64, sorted_capacity, blocks);
    } else {
      kernel_indexed_slider_w8<FMT, Out, 8, 0x0u><<<dim3(grid_x), dim3(256), 16384, stream>>>(
          input, weight, sa, sw, output, sorted, ids, padded, rows, experts, n, k, top_k, 128, sorted_capacity, blocks);
    }
    return hipGetLastError();
  }

  if (FMT >= 2 && sched_id != 0) return hipErrorInvalidValue;
  const dim3 grid((n + 127) / 128, min(blocks, 65535), (blocks - 1) / 65535 + 1);
  w8_routed_fallback<FMT, Out, int32_t, 3><<<grid, 256, 0, stream>>>(
      input, weight, sa, sw, output, nullptr, sorted, ids, padded, rows, experts, n, k,
      top_k, block_rows, sorted_capacity);
  return hipGetLastError();
}

template <int FMT, class Out, class Count>
int dispatch_w8(
    const uint8_t* input, const N32Word* weight, const float* sa, const float* sw, Out* output,
    const void* layout, const int* sorted, const int* ids, const int* padded,
    int rows, int experts, int n, int k, int mode, int blocks, int top_k, int block_rows,
    int sorted_capacity, hipStream_t stream) {
  auto counts = static_cast<const Count*>(layout);
  const int routing_mode = mode & 0xF;
  const int sched_id = (mode >> 4) & 0xFF;

  if (routing_mode == 1) {
    const int capacity = rows / experts;
    if (capacity <= 0) return hipSuccess;
    if (sched_id == 5 && experts <= 256 && (n % 32 == 0) && (k % 64 == 0)) {
      const int grid_x = (blocks > 1) ? blocks : (2 * kDefaultW8CUs);
      kernel_masked_hybrid_w8<FMT, Out, Count>
          <<<dim3(grid_x), dim3(256), 8192, stream>>>(
              input, weight, sa, sw, output, counts, capacity, experts, n, k);
      return hipGetLastError();
    }
    const int eff = (sched_id == 5) ? 7 : sched_id;
    if (eff != 0) {
      return launch_mode_w8<FMT, Out, Count, 1>(
          input, weight, sa, sw, output, layout, capacity, experts, n, k, eff, blocks, stream);
    }
    const int auto_sched = (capacity <= 16) ? 7 : (capacity <= 32 ? 2 : 4);
    const int target_grid = (auto_sched == 4) ? (3 * kDefaultW8CUs) : (4 * kDefaultW8CUs);
    const int max_tasks = experts * ((n + 127) >> 7) * ((capacity + 15) >> 4);
    const int grid_x = max(1, min(target_grid, max_tasks));
    return launch_mode_w8<FMT, Out, Count, 1>(
        input, weight, sa, sw, output, layout, capacity, experts, n, k, auto_sched, grid_x, stream);
  }

  if (routing_mode == 2) {
    if (rows <= 0) return hipSuccess;
    if (sched_id != 0) {
      return launch_mode_w8<FMT, Out, Count, 2>(
          input, weight, sa, sw, output, layout, rows, experts, n, k, sched_id, blocks, stream);
    }
    const int auto_sched = (k > 4096 && (n & 511) == 0) ? 15 : 10;
    return launch_mode_w8<FMT, Out, Count, 2>(
        input, weight, sa, sw, output, layout, rows, experts, n, k, auto_sched, 0, stream);
  }

  if (routing_mode == 0) {
    if (rows <= 0) return hipSuccess;
    if (sched_id != 0) {
      return launch_mode_w8<FMT, Out, int32_t, 0>(
          input, weight, sa, sw, output, nullptr, rows, 1, n, k, sched_id, blocks, stream);
    }
    const int auto_sched = (rows <= 64) ? 6 : 10;
    return launch_mode_w8<FMT, Out, int32_t, 0>(
        input, weight, sa, sw, output, nullptr, rows, 1, n, k, auto_sched, 2 * kDefaultW8CUs, stream);
  }

  if (routing_mode == 3) {
    return launch_indexed_w8<FMT, Out>(
        input, weight, sa, sw, output, sorted, ids, padded, rows, experts, n, k,
        mode, blocks, top_k, block_rows, sorted_capacity, stream);
  }
  return hipErrorInvalidValue;
}

template <int FMT>
int launch_w8_fmt(
    const void* a, const void* w, const float* sa, const float* sw, void* o,
    const void* counts, const int* sorted, const int* ids, const int* padded,
    int rows, int e, int n, int k, int mode, int blocks, int top_k, int block_rows,
    int sorted_capacity, int fp16, int wide, hipStream_t stream) {
  auto ai = static_cast<const uint8_t*>(a);
  auto wi = static_cast<const N32Word*>(w);
  if (fp16) {
    auto f = wide ? dispatch_w8<FMT, half, int64_t> : dispatch_w8<FMT, half, int32_t>;
    return f(ai, wi, sa, sw, static_cast<half*>(o), counts, sorted, ids, padded,
             rows, e, n, k, mode, blocks, top_k, block_rows, sorted_capacity, stream);
  }
  auto f = wide ? dispatch_w8<FMT, hip_bfloat16, int64_t> : dispatch_w8<FMT, hip_bfloat16, int32_t>;
  return f(ai, wi, sa, sw, static_cast<hip_bfloat16*>(o), counts, sorted, ids, padded,
           rows, e, n, k, mode, blocks, top_k, block_rows, sorted_capacity, stream);
}

template <int FMT, class Out, class Count>
int dispatch_w8_compact(
    const uint8_t* input, const N32Word* weight, const float* sa, const float* sw, Out* output,
    const void* layout, const int* sorted, const int* ids, const int* padded,
    int rows, int experts, int n, int k, int mode, int blocks, int top_k, int block_rows,
    int sorted_capacity, hipStream_t stream) {
  auto counts = static_cast<const Count*>(layout);
  const int routing_mode = mode & 0xF;
  const int sched_id = (mode >> 4) & 0xFF;

  // Only AUTO may choose a different kernel; explicit schedule IDs must match the actual launch.
  if (routing_mode == 0) {
    const int n_blocks4 = (n + 255) >> 8;
    const int m_tile_shift = (rows + 127) >> 7;
    if ((sched_id == 6 || sched_id == 0) && rows <= 64 && k % 256 == 0) {
      const int n32 = (n + 31) >> 5;
      if (rows <= 16) {
        dense_splitk_w8_kernel<FMT, Out, 1><<<dim3(n32 * ((rows + 15) >> 4)), dim3(256), 6144, stream>>>(
            input, weight, sa, sw, output, rows, n, k);
      } else if (rows <= 32) {
        dense_splitk_w8_kernel<FMT, Out, 2><<<dim3(n32 * ((rows + 31) >> 5)), dim3(256), 6144, stream>>>(
            input, weight, sa, sw, output, rows, n, k);
      } else {
        dense_splitk_w8_kernel<FMT, Out, 4><<<dim3(n32 * ((rows + 63) >> 6)), dim3(256), 6144, stream>>>(
            input, weight, sa, sw, output, rows, n, k);
      }
      return hipGetLastError();
    }
    if ((sched_id == 7 || sched_id == 0) && rows <= 64) {
      const int grid_x = max(1, min(blocks > 0 ? blocks : (3 * kDefaultW8CUs), ((n + 127) >> 7) * ((rows + 15) >> 4)));
      kernel_slider_bm16_bn128_w8<FMT, Out, int32_t, 0><<<dim3(grid_x), dim3(256), 2048, stream>>>(
          input, weight, sa, sw, output, nullptr, rows, 1, n, k);
      return hipGetLastError();
    }
    if ((sched_id == 10 || sched_id == 0) && rows > 64 && n % 256 == 0) {
      kernel_bm128_w8<FMT, Out, int32_t, 4, false, 0x0u, 0><<<dim3(m_tile_shift * n_blocks4), dim3(256), 16384, stream>>>(
          input, weight, sa, sw, output, nullptr, rows, 1, n, k);
      return hipGetLastError();
    }
  }

  if (routing_mode == 1 && (sched_id == 4 || sched_id == 0) && n % 256 == 0) {
    const int cap = rows / experts;
    if (cap <= 0) return hipSuccess;
    const int grid_x = max(1, min(blocks > 0 ? blocks : (3 * kDefaultW8CUs), experts * ((n + 255) >> 8) * ((cap + 15) >> 4)));
    kernel_slider_adapt_w8<FMT, Out, Count, 1><<<dim3(grid_x), dim3(256), 16384, stream>>>(
        input, weight, sa, sw, output, counts, cap, experts, n, k);
    return hipGetLastError();
  }

  if (routing_mode == 2 && (sched_id == 16 || sched_id == 0) && n % 256 == 0) {
    const int grid_x = max(1, min(blocks > 0 ? blocks : (2 * kDefaultW8CUs), (experts + ((rows + 127) >> 7)) * ((n + 255) >> 8)));
    kernel_slider_bm128_w8<FMT, Out, Count, 4, 2, 0x0u, 2><<<dim3(grid_x), dim3(256), 16384, stream>>>(
        input, weight, sa, sw, output, counts, rows, experts, n, k);
    return hipGetLastError();
  }

  if (routing_mode == 3) {
    return launch_indexed_w8<FMT, Out>(
        input, weight, sa, sw, output, sorted, ids, padded, rows, experts, n, k,
        mode, blocks, top_k, block_rows, sorted_capacity, stream);
  }
  if (sched_id != 0) return hipErrorInvalidValue;
  const dim3 grid((n + 127) / 128, max(1, min(65535, blocks)), experts);
  if (routing_mode == 0) {
    w8_routed_fallback<FMT, Out, int32_t, 0><<<grid, 256, 0, stream>>>(
        input, weight, sa, sw, output, nullptr, sorted, ids, padded, rows, experts, n, k,
        top_k, block_rows, sorted_capacity);
  } else {
    auto fallback = routing_mode == 1 ? w8_routed_fallback<FMT, Out, Count, 1>
                                      : w8_routed_fallback<FMT, Out, Count, 2>;
    fallback<<<grid, 256, 0, stream>>>(
        input, weight, sa, sw, output, counts, sorted, ids, padded, rows, experts, n, k,
        top_k, block_rows, sorted_capacity);
  }
  return hipGetLastError();
}

template <int FMT>
int launch_w8_fmt_compact(
    const void* a, const void* w, const float* sa, const float* sw, void* o,
    const void* counts, const int* sorted, const int* ids, const int* padded,
    int rows, int e, int n, int k, int mode, int blocks, int top_k, int block_rows,
    int sorted_capacity, int fp16, int wide, hipStream_t stream) {
  auto ai = static_cast<const uint8_t*>(a);
  auto wi = static_cast<const N32Word*>(w);
  if (fp16) {
    auto f = wide ? dispatch_w8_compact<FMT, half, int64_t> : dispatch_w8_compact<FMT, half, int32_t>;
    return f(ai, wi, sa, sw, static_cast<half*>(o), counts, sorted, ids, padded,
             rows, e, n, k, mode, blocks, top_k, block_rows, sorted_capacity, stream);
  }
  auto f = wide ? dispatch_w8_compact<FMT, hip_bfloat16, int64_t> : dispatch_w8_compact<FMT, hip_bfloat16, int32_t>;
  return f(ai, wi, sa, sw, static_cast<hip_bfloat16*>(o), counts, sorted, ids, padded,
           rows, e, n, k, mode, blocks, top_k, block_rows, sorted_capacity, stream);
}

}  // namespace humming::hip

extern "C" int humming_pack_w8a8_n32(
    const void* src, void* dst, int e, int n, int k, int xor_sign, hipStream_t stream) {
  using namespace humming::hip;
  if (e <= 0 || n <= 0 || k <= 0) return hipSuccess;
  if ((n & 7) != 0 || (k & 63) != 0 || (k / 64) > 65535) return hipErrorInvalidValue;
  auto s_ptr = static_cast<const uint32_t*>(src);
  auto d_ptr = static_cast<N32Word*>(dst);
  const int n_tiles = (n + 31) / 32;
  for (int e_off = 0; e_off < e; e_off += 32768) {
    const int chunk_e = min(32768, e - e_off);
    if (xor_sign) {
      pack_w8a8_n32_kernel<true><<<dim3(n_tiles, k / 64, chunk_e), dim3(64), 0, stream>>>(
          s_ptr, d_ptr, n, k, e_off);
    } else {
      pack_w8a8_n32_kernel<false><<<dim3(n_tiles, k / 64, chunk_e), dim3(64), 0, stream>>>(
          s_ptr, d_ptr, n, k, e_off);
    }
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;
  }
  return hipSuccess;
}

extern "C" int humming_gemm_w8a8_n32(
    const void* a, const void* w, const float* sa, const float* sw, void* o,
    const void* counts, const int* sorted, const int* ids, const int* padded,
    int rows, int e, int n, int k, int mode, int blocks, int top_k, int block_rows,
    int sorted_capacity, int fp16, int wide, int fmt, void* workspace, int64_t bytes, hipStream_t stream) {
  using namespace humming::hip;
  const int routing = mode & 0xf;
  const int schedule = (mode >> 4) & 0xff;
  if (routing > 4 || e <= 0 || e > 65535 || n <= 0 || n % (routing == 0 ? 8 : 32) || k <= 0 || k % 64 ||
      (k / 64) > 65535 || (int64_t(n) + 31) / 32 * 32 * k > (1ll << 31)) return hipErrorInvalidValue;
  if (rows <= 0) return hipSuccess;
  if (routing == 0 && e != 1) return hipErrorInvalidValue;
  if ((routing == 1 || routing == 2) && !counts) return hipErrorInvalidValue;
  if (routing == 1 && rows % e) return hipErrorInvalidValue;
  {
    const int tile_rows = (routing == 1) ? min(rows / e, 128) : (routing == 4 ? min(rows / e, 128) : min(rows, 256));
    const int row_step = (routing == 4) ? e : 1;
    if ((int64_t(max(1, tile_rows) - 1) * row_step + 1) * int64_t(k) >= (1ll << 31)) {
      return hipErrorInvalidValue;
    }
  }
  if (routing == 3 && (blocks <= 0 || block_rows <= 0 || top_k <= 0 ||
                       sorted_capacity < 0 || int64_t(blocks) * block_rows < sorted_capacity)) {
    return hipErrorInvalidValue;
  }
  if (schedule >= 40) {
    if (routing != 0 || schedule > 58) return hipErrorInvalidValue;
    auto launch = fp16 ? dispatch_dense_w8<0, half> : dispatch_dense_w8<0, hip_bfloat16>;
    switch (fmt) {
      case 0: break;
#if !defined(HUMMING_TARGET_GFX936)
      case 1: launch = fp16 ? dispatch_dense_w8<1, half> : dispatch_dense_w8<1, hip_bfloat16>; break;
      case 2: launch = fp16 ? dispatch_dense_w8<2, half> : dispatch_dense_w8<2, hip_bfloat16>; break;
      case 3: launch = fp16 ? dispatch_dense_w8<3, half> : dispatch_dense_w8<3, hip_bfloat16>; break;
      case 4: launch = fp16 ? dispatch_dense_w8<4, half> : dispatch_dense_w8<4, hip_bfloat16>; break;
#endif
      default: return hipErrorInvalidDeviceFunction;
    }
    return launch(a, w, sa, sw, o, workspace, bytes, rows, n, k, schedule, stream);
  }
#if defined(HUMMING_TARGET_GFX936)
  const bool dense_only = schedule == kProjectVocab || schedule == kProjectShortK || schedule == kProjectGemv;
  const bool projection = schedule >= kProject && schedule <= kProjectPersistent;
  if (dense_only && routing != 0) return hipErrorInvalidValue;
  if (dense_only || (projection && (routing == 0 || routing == 4))) {
    const bool partial_n = dense_only || (routing == 0 && schedule == kProjectRows && n == 16160);
    const int groups = routing == 4 ? e : 1;
    if (fp16 || fmt != 0 || groups <= 0 || groups > 65535 || rows % groups ||
        n <= 0 || n % (partial_n ? 32 : 256) || k <= 0 || k % 256 || int64_t(n) * k >= (1ll << 31) ||
        int64_t(groups) * k >= (1ll << 25) || int64_t(groups) * n >= (1ll << 31) ||
        (schedule == kProjectNarrow && groups > 1)) return hipErrorInvalidValue;
    return launch_project_w8(static_cast<const uint8_t*>(a), static_cast<const N32Word*>(w), sa, sw,
                             static_cast<hip_bfloat16*>(o), rows / groups, groups, n, k, schedule, blocks, stream);
  }
#endif
  if (routing == 4) return hipErrorInvalidValue;
  switch (fmt) {
    case 0:
      return launch_w8_fmt<0>(a, w, sa, sw, o, counts, sorted, ids, padded,
                              rows, e, n, k, mode, blocks, top_k, block_rows, sorted_capacity, fp16, wide, stream);
#if !defined(HUMMING_TARGET_GFX936)
    case 1:
      return launch_w8_fmt<1>(a, w, sa, sw, o, counts, sorted, ids, padded,
                              rows, e, n, k, mode, blocks, top_k, block_rows, sorted_capacity, fp16, wide, stream);
    case 2:
      return launch_w8_fmt_compact<2>(a, w, sa, sw, o, counts, sorted, ids, padded,
                                      rows, e, n, k, mode, blocks, top_k, block_rows, sorted_capacity, fp16, wide, stream);
    case 3:
      return launch_w8_fmt_compact<3>(a, w, sa, sw, o, counts, sorted, ids, padded,
                                      rows, e, n, k, mode, blocks, top_k, block_rows, sorted_capacity, fp16, wide, stream);
    case 4:
      return launch_w8_fmt_compact<4>(a, w, sa, sw, o, counts, sorted, ids, padded,
                                      rows, e, n, k, mode, blocks, top_k, block_rows, sorted_capacity, fp16, wide, stream);
#endif
    default:
      return hipErrorInvalidDeviceFunction;
  }
}

