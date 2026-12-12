// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include <humming/mma/hip/mmac.cuh>
#include <type_traits>

namespace humming::hip {

using N32Word = unsigned __attribute__((ext_vector_type(4)));
using U32x2 = unsigned __attribute__((ext_vector_type(2)));
using F16x2 = _Float16 __attribute__((ext_vector_type(2)));
using U16x8 = unsigned short __attribute__((ext_vector_type(8)));

union W16Act16 {
  N32Word u4;
  F16x4 half[2];
};

#if defined(HUMMING_TARGET_GFX938) || defined(__gfx938__)
constexpr int kDefaultW4A16CUs = 64;
#else
constexpr int kDefaultW4A16CUs = 80;
#endif

// ============================================================================
// Buffer Resource Descriptors & Synchronization Helpers
// ============================================================================
__device__ __forceinline__ N32Word w416_rsrc_a(const void* ptr, int stride_bytes, uint32_t size_bytes) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  uint32_t hi = uint32_t(addr >> 32);
  if (((stride_bytes ^ (stride_bytes - 1)) == 0) || ((stride_bytes & 128) == 0)) {
    hi |= (1u << 30) | ((uint32_t(stride_bytes) & 0x3fffu) << 16);
  }
  return {
      uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(addr))),
      uint32_t(__builtin_amdgcn_readfirstlane(hi)),
      size_bytes,
      0x00020000u};
}

__device__ __forceinline__ N32Word w416_rsrc_b(const void* ptr, uint32_t b_flags) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  return {
      uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(addr))),
      uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(addr >> 32))) | uint32_t(__builtin_amdgcn_readfirstlane(b_flags)),
      0x80000000u,
      0x00020000u};
}

__device__ __forceinline__ N32Word w416_rsrc_c(const void* ptr, uint32_t size_bytes) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  return {
      uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(addr))),
      uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(addr >> 32))),
      size_bytes,
      0x00020000u};
}

__device__ __forceinline__ void w416_sync_cta() {
  __builtin_amdgcn_sched_barrier(0);
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
}

template <typename Out>
__device__ __forceinline__ uint32_t pack_out_pair_w416(float v0, float v1) {
  if constexpr (std::is_same_v<Out, hip_bfloat16>) {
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
  } else {
    __half h0 = __float2half(v0);
    __half h1 = __float2half(v1);
    uint16_t r0 = __builtin_bit_cast(uint16_t, h0);
    uint16_t r1 = __builtin_bit_cast(uint16_t, h1);
    return uint32_t(r0) | (uint32_t(r1) << 16);
  }
}

// ============================================================================
// 1. Custom W4A16 N32 Even/Odd Column-Interleaved Weight Packing & Fast Unpack
//    Physical weight layout: [E, K/64, N/32, 64] of N32Word (16B = 1024B/tile)
//    Each uint32_t word s in {0,1,2,3} corresponds to K-substep s*16 (16x16x16 MMAC)
//    and interleaves 4 nibbles of col_even and 4 nibbles of col_odd so that
//    packed vector arithmetic decodes all 8 weights in 5-10 single-cycle VALU ops.
// ============================================================================
__global__ __launch_bounds__(64) void pack_w4a16_n32_kernel(
    const uint16_t* __restrict__ src16,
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
  const int col0 = t * 32 + (r & 3) * 8 + (r >> 2) * 2;
  const int col1 = col0 + 1;
  const int64_t wstride16 = k >> 2;
  const int64_t base0 = (int64_t(e) * n + col0) * wstride16 + int64_t(h) * 16 + g;
  const int64_t base1 = base0 + wstride16;

  uint32_t words[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const uint32_t c0 = uint32_t(src16[base0 + s * 4]);
    const uint32_t c1 = uint32_t(src16[base1 + s * 4]);
    words[s] =
        ((c0 & 0x000fu) << 0)  | (((c0 >> 4)  & 0x000fu) << 16) |
        (((c0 >> 8)  & 0x000fu) << 4)  | (((c0 >> 12) & 0x000fu) << 20) |
        ((c1 & 0x000fu) << 8)  | (((c1 >> 4)  & 0x000fu) << 24) |
        (((c1 >> 8)  & 0x000fu) << 12) | (((c1 >> 12) & 0x000fu) << 28);
  }
  const int64_t dst_idx = ((int64_t(e) * (k >> 6) + h) * (n >> 5) + t) * 64 + lane;
  dst[dst_idx] = {words[0], words[1], words[2], words[3]};
}

__device__ __forceinline__ uint32_t decode_bf16_pair(uint32_t lo_at_16, uint32_t hi_at_16) {
  const F32x2 neg136 = {-136.0f, -136.0f};
  const uint32_t f_lo_u = (lo_at_16 & 0x000f0000u) | 0x43000000u;
  const uint32_t f_hi_u = (hi_at_16 & 0x000f0000u) | 0x43000000u;
  const F32x2 pair = __builtin_bit_cast(F32x2, U32x2{f_lo_u, f_hi_u}) + neg136;
  const U32x2 bits = __builtin_bit_cast(U32x2, pair);
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_amdgcn_perm(bits.y, bits.x, 0x07060302u);
#else
  return (bits.x >> 16) | (bits.y & 0xffff0000u);
#endif
}

template <bool IS_BF16>
__device__ __forceinline__ void unpack_w4_substep(uint32_t u, F16x4& b_even, F16x4& b_odd) {
  if constexpr (IS_BF16) {
    const uint32_t e01 = decode_bf16_pair(u << 16, u);
    const uint32_t e23 = decode_bf16_pair(u << 12, u >> 4);
    const uint32_t o01 = decode_bf16_pair(u << 8,  u >> 8);
    const uint32_t o23 = decode_bf16_pair(u << 4,  u >> 12);
    b_even = __builtin_bit_cast(F16x4, U32x2{e01, e23});
    b_odd  = __builtin_bit_cast(F16x4, U32x2{o01, o23});
  } else {
    const F16x2 neg1032 = __builtin_bit_cast(F16x2, 0xe408e408u);
    F16x2 e01 = __builtin_bit_cast(F16x2, (u & 0x000f000fu) | 0x64006400u) + neg1032;
    F16x2 e23 = __builtin_bit_cast(F16x2, ((u >> 4) & 0x000f000fu) | 0x64006400u) + neg1032;
    F16x2 o01 = __builtin_bit_cast(F16x2, ((u >> 8) & 0x000f000fu) | 0x64006400u) + neg1032;
    F16x2 o23 = __builtin_bit_cast(F16x2, ((u >> 12) & 0x000f000fu) | 0x64006400u) + neg1032;
    b_even = __builtin_bit_cast(F16x4, U32x2{__builtin_bit_cast(uint32_t, e01), __builtin_bit_cast(uint32_t, e23)});
    b_odd  = __builtin_bit_cast(F16x4, U32x2{__builtin_bit_cast(uint32_t, o01), __builtin_bit_cast(uint32_t, o23)});
  }
}

__device__ __forceinline__ float f16_bits_to_f32_w416(uint32_t bits16) {
  const uint16_t raw = static_cast<uint16_t>(bits16 & 0xffffu);
  return __half2float(__builtin_bit_cast(__half, raw));
}

__device__ __forceinline__ uint32_t make_nib_mask_vgpr_w416() {
  uint32_t v_mask = 0x000f0000u;
#if defined(__HIP_DEVICE_COMPILE__)
  asm volatile("" : "+v"(v_mask));
#endif
  return v_mask;
}

__device__ __forceinline__ uint32_t and_or_nib_exp_w416(uint32_t x, uint32_t v_mask) {
#if defined(__HIP_DEVICE_COMPILE__)
  uint32_t out;
  asm("v_and_or_b32 %0, %1, %2, %3" : "=v"(out) : "v"(x), "v"(v_mask), "s"(0x43000000u));
  return out;
#else
  (void)v_mask;
  return (x & 0x000f0000u) | 0x43000000u;
#endif
}

template <bool IS_BF16>
__device__ __forceinline__ uint32_t decode_scaled_pair_w416(
    uint32_t lo_at_16, uint32_t hi_at_16, uint32_t v_mask, F32x2 s2, F32x2 b2) {
  const uint32_t f_lo_u = and_or_nib_exp_w416(lo_at_16, v_mask);
  const uint32_t f_hi_u = and_or_nib_exp_w416(hi_at_16, v_mask);
  const F32x2 p = __builtin_bit_cast(F32x2, U32x2{f_lo_u, f_hi_u}) * s2 + b2;
  if constexpr (IS_BF16) {
#if defined(__gfx938__) && defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(uint32_t, __builtin_hcu_cvt_pk_bf16_f32(0, p.x, 0, p.y, false));
#elif defined(__HIP_DEVICE_COMPILE__)
    const U32x2 u = __builtin_bit_cast(U32x2, p);
    const uint32_t r0 = u.x + 0x00008000u;
    const uint32_t r1 = u.y + 0x00008000u;
    return __builtin_amdgcn_perm(r1, r0, 0x07060302u);
#else
    return pack_out_pair_w416<hip_bfloat16>(p.x, p.y);
#endif
  } else {
    return pack_out_pair_w416<__half>(p.x, p.y);
  }
}

template <bool IS_BF16>
__device__ __forceinline__ void unpack_w4_scaled_substep(
    uint32_t u,
    uint32_t v_mask,
    F32x2 se2,
    F32x2 be2,
    F32x2 so2,
    F32x2 bo2,
    F16x4& b_even,
    F16x4& b_odd) {
  const uint32_t e01 = decode_scaled_pair_w416<IS_BF16>(u << 16, u,       v_mask, se2, be2);
  const uint32_t e23 = decode_scaled_pair_w416<IS_BF16>(u << 12, u >> 4,  v_mask, se2, be2);
  const uint32_t o01 = decode_scaled_pair_w416<IS_BF16>(u << 8,  u >> 8,  v_mask, so2, bo2);
  const uint32_t o23 = decode_scaled_pair_w416<IS_BF16>(u << 4,  u >> 12, v_mask, so2, bo2);
  b_even = __builtin_bit_cast(F16x4, U32x2{e01, e23});
  b_odd  = __builtin_bit_cast(F16x4, U32x2{o01, o23});
}

__device__ __forceinline__ void async_global_load_8b_w416(
    F16x4& dst, const void* __restrict__ ptr) {
  asm volatile("global_load_dwordx2 %0, %1, off\n"
               : "=&v"(dst)
               : "v"(ptr)
               : "memory");
}

template <typename ScaleT>
using W416BScaleWord = std::conditional_t<std::is_same_v<ScaleT, float>, F32x2, uint32_t>;

template <typename ScaleT, int GROUP_MODE>
struct W416BScaleStageBuf {
  using Word = W416BScaleWord<ScaleT>;
  Word g0_0;
  Word g0_1;
  __device__ __forceinline__ Word hi0() const { return g0_0; }
  __device__ __forceinline__ Word hi1() const { return g0_1; }
};

template <typename ScaleT>
struct W416BScaleStageBuf<ScaleT, 1> {
  using Word = W416BScaleWord<ScaleT>;
  Word g0_0;
  Word g0_1;
  Word g1_0;
  Word g1_1;
  __device__ __forceinline__ Word hi0() const { return g1_0; }
  __device__ __forceinline__ Word hi1() const { return g1_1; }
};

template <typename ScaleT>
__device__ __forceinline__ W416BScaleWord<ScaleT> zero_b_scale_word_w416() {
  if constexpr (std::is_same_v<ScaleT, float>) {
    return {0.0f, 0.0f};
  } else {
    return 0u;
  }
}

template <typename ScaleT, int GROUP_MODE>
__device__ __forceinline__ W416BScaleStageBuf<ScaleT, GROUP_MODE> zero_b_scale_stage_buf_w416() {
  const auto z = zero_b_scale_word_w416<ScaleT>();
  if constexpr (GROUP_MODE == 1) {
    return {z, z, z, z};
  } else {
    return {z, z};
  }
}

template <typename ScaleT>
__device__ __forceinline__ void async_load_b_scale_pair_w416(
    W416BScaleWord<ScaleT>& dst,
    const void* __restrict__ sb_raw,
    int64_t col_offset) {
  if constexpr (std::is_same_v<ScaleT, float>) {
    const float* p = static_cast<const float*>(sb_raw) + col_offset;
    asm volatile("global_load_dwordx2 %0, %1, off\n"
                 : "=&v"(dst)
                 : "v"(p)
                 : "memory");
  } else {
    const uint16_t* p = static_cast<const uint16_t*>(sb_raw) + col_offset;
    asm volatile("global_load_dword %0, %1, off\n"
                 : "=&v"(dst)
                 : "v"(p)
                 : "memory");
  }
}

template <typename ScaleT>
__device__ __forceinline__ void decode_b_scale_pair_w416(
    W416BScaleWord<ScaleT> raw,
    F32x2& se2,
    F32x2& be2,
    F32x2& so2,
    F32x2& bo2) {
  float se = 1.0f, so = 1.0f;
  if constexpr (std::is_same_v<ScaleT, float>) {
    se = raw.x;
    so = raw.y;
  } else if constexpr (std::is_same_v<ScaleT, hip_bfloat16>) {
    se = __builtin_bit_cast(float, raw << 16);
    so = __builtin_bit_cast(float, raw & 0xffff0000u);
  } else {
    se = f16_bits_to_f32_w416(raw);
    so = f16_bits_to_f32_w416(raw >> 16);
  }
  se2 = {se, se};
  be2 = {se * -136.0f, se * -136.0f};
  so2 = {so, so};
  bo2 = {so * -136.0f, so * -136.0f};
}

template <typename ScaleT, int GROUP_MODE, int N_PER_WAVE>
__device__ __forceinline__ void prefetch_stage_b_scales_w416(
    W416BScaleStageBuf<ScaleT, GROUP_MODE>& dst,
    const void* __restrict__ sb_raw,
    int64_t e_scale_base,
    int stages_per_group,
    int s,
    int n,
    int sb_col0) {
  if constexpr (GROUP_MODE != 0) {
    const uint32_t us = uint32_t(__builtin_amdgcn_readfirstlane(s));
    const uint32_t uspg = uint32_t(__builtin_amdgcn_readfirstlane(stages_per_group));
    const int grp0 = __builtin_amdgcn_readfirstlane(int((GROUP_MODE == 1) ? (2u * us) : (us / uspg)));
    const int scalar_n = __builtin_amdgcn_readfirstlane(n);
    const int64_t row0 = e_scale_base + int64_t(grp0) * scalar_n;
    async_load_b_scale_pair_w416<ScaleT>(dst.g0_0, sb_raw, row0 + sb_col0);
    if constexpr (N_PER_WAVE == 2) {
      async_load_b_scale_pair_w416<ScaleT>(dst.g0_1, sb_raw, row0 + sb_col0 + 32);
    }
    if constexpr (GROUP_MODE == 1) {
      const int64_t row1 = row0 + scalar_n;
      async_load_b_scale_pair_w416<ScaleT>(dst.g1_0, sb_raw, row1 + sb_col0);
      if constexpr (N_PER_WAVE == 2) {
        async_load_b_scale_pair_w416<ScaleT>(dst.g1_1, sb_raw, row1 + sb_col0 + 32);
      }
    }
    __builtin_amdgcn_sched_barrier(0);
  }
}

template <bool IS_BF16, typename ScaleT, int GROUP_MODE>
__device__ __forceinline__ void unpack_w4_pair_for_subhalf_w416(
    uint32_t w_lo,
    uint32_t w_hi,
    uint32_t v_mask,
    W416BScaleWord<ScaleT> raw_s,
    F16x4& be0,
    F16x4& bo0,
    F16x4& be1,
    F16x4& bo1) {
  if constexpr (GROUP_MODE == 0) {
    (void)v_mask;
    (void)raw_s;
    unpack_w4_substep<IS_BF16>(w_lo, be0, bo0);
    unpack_w4_substep<IS_BF16>(w_hi, be1, bo1);
  } else {
    F32x2 se2, be2, so2, bo2;
    decode_b_scale_pair_w416<ScaleT>(raw_s, se2, be2, so2, bo2);
    unpack_w4_scaled_substep<IS_BF16>(w_lo, v_mask, se2, be2, so2, bo2, be0, bo0);
    unpack_w4_scaled_substep<IS_BF16>(w_hi, v_mask, se2, be2, so2, bo2, be1, bo1);
  }
}

// Load 8 contiguous float32 scales for output lane's 8 columns [col_base .. col_base+7],
// split into F32x4 s_even = {s0, s2, s4, s6} and F32x4 s_odd = {s1, s3, s5, s7}.
template <typename ScaleT>
__device__ __forceinline__ void load_scale8_w416(
    const void* __restrict__ sb_raw, int64_t offset, F32x4& s_even, F32x4& s_odd) {
  if constexpr (std::is_same_v<ScaleT, float>) {
    const float* __restrict__ p = static_cast<const float*>(sb_raw) + offset;
    s_even = {p[0], p[2], p[4], p[6]};
    s_odd  = {p[1], p[3], p[5], p[7]};
  } else if constexpr (std::is_same_v<ScaleT, hip_bfloat16>) {
    const uint32_t* __restrict__ p = reinterpret_cast<const uint32_t*>(
        static_cast<const uint16_t*>(sb_raw) + offset);
    const uint32_t w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3];
    const uint32_t e0 = (w0 & 0xffffu) << 16, o0 = w0 & 0xffff0000u;
    const uint32_t e1 = (w1 & 0xffffu) << 16, o1 = w1 & 0xffff0000u;
    const uint32_t e2 = (w2 & 0xffffu) << 16, o2 = w2 & 0xffff0000u;
    const uint32_t e3 = (w3 & 0xffffu) << 16, o3 = w3 & 0xffff0000u;
    s_even = {__builtin_bit_cast(float, e0), __builtin_bit_cast(float, e1),
              __builtin_bit_cast(float, e2), __builtin_bit_cast(float, e3)};
    s_odd  = {__builtin_bit_cast(float, o0), __builtin_bit_cast(float, o1),
              __builtin_bit_cast(float, o2), __builtin_bit_cast(float, o3)};
  } else {
    const uint32_t* __restrict__ p = reinterpret_cast<const uint32_t*>(
        static_cast<const uint16_t*>(sb_raw) + offset);
    const uint32_t w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3];
    s_even = {f16_bits_to_f32_w416(w0), f16_bits_to_f32_w416(w1),
              f16_bits_to_f32_w416(w2), f16_bits_to_f32_w416(w3)};
    s_odd  = {f16_bits_to_f32_w416(w0 >> 16), f16_bits_to_f32_w416(w1 >> 16),
              f16_bits_to_f32_w416(w2 >> 16), f16_bits_to_f32_w416(w3 >> 16)};
  }
}

// ============================================================================
// 2. Tile Lookup & Swizzling (Arbitrary 1 <= E <= 65535, LAY_MODE 0/1/2)
// ============================================================================
__device__ __forceinline__ int64_t read_layout_w416(const void* __restrict__ layout, int idx, int wide) {
  return wide ? static_cast<const int64_t*>(layout)[idx]
              : static_cast<int64_t>(static_cast<const int32_t*>(layout)[idx]);
}

template <bool ML_INNER>
__device__ __forceinline__ void lookup_csr_w416(
    const void* __restrict__ offsets,
    int wide,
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
      int64_t s64 = max(int64_t{0}, min(int64_t(total_rows), read_layout_w416(offsets, e, wide)));
      int64_t e64 = max(s64, min(int64_t(total_rows), read_layout_w416(offsets, e + 1, wide)));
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
      const int local_id = cta_id - __shfl(e_cta_start, src, 64);
      int m_tile, hbx;
      if constexpr (ML_INNER) {
        hbx = local_id / hit_tiles;
        m_tile = local_id - hbx * hit_tiles;
      } else {
        m_tile = local_id / n_blocks;
        hbx = local_id - m_tile * n_blocks;
      }
      found_e = hit_e;
      found_start = hit_start + m_tile * 128;
      found_valid = min(128, hit_live - m_tile * 128);
      found_bx = hbx;
      break;
    }
    cum_prev += __shfl(prefix, 63, 64);
  }
  expert = __builtin_amdgcn_readfirstlane(found_e);
  m_start = __builtin_amdgcn_readfirstlane(found_start);
  m_valid = __builtin_amdgcn_readfirstlane(found_valid);
  bx = __builtin_amdgcn_readfirstlane(found_bx);
}

__device__ __forceinline__ void swizzle_expert_tile_w416(
    int local_id, int hit_tiles, int n_blocks, int group_n, int& m_tile, int& bx) {
  if (group_n <= 0) {
    m_tile = local_id / n_blocks;
    bx = local_id - m_tile * n_blocks;
  } else if (group_n == 1) {
    bx = local_id / hit_tiles;
    m_tile = local_id - bx * hit_tiles;
  } else {
    const int group_span = hit_tiles * group_n;
    const int g_idx = local_id / group_span;
    const int rem = local_id - g_idx * group_span;
    const int g_base = g_idx * group_n;
    const int cur_gn = min(group_n, n_blocks - g_base);
    m_tile = rem / cur_gn;
    bx = g_base + (rem - m_tile * cur_gn);
  }
}

template <int BM, int SHIFT, int LAY_MODE>
__device__ __forceinline__ int slider_expert_span_w416(
    const void* __restrict__ layout, int wide, int rows_or_cap, int e, int& first_row, int& live_rows) {
  if constexpr (LAY_MODE == 1) {
    first_row = e * rows_or_cap;
    int64_t c = read_layout_w416(layout, e, wide);
    live_rows = int(max(int64_t{0}, min(int64_t(rows_or_cap), c)));
  } else if constexpr (LAY_MODE == 2) {
    int64_t s64 = max(int64_t{0}, min(int64_t(rows_or_cap), read_layout_w416(layout, e, wide)));
    int64_t e64 = max(s64, min(int64_t(rows_or_cap), read_layout_w416(layout, e + 1, wide)));
    first_row = int(s64);
    live_rows = int(e64 - s64);
  } else {
    first_row = 0;
    live_rows = rows_or_cap;
  }
  return live_rows > 0 ? ((live_rows + (BM - 1)) >> SHIFT) : 0;
}

template <int BM, int SHIFT, int LAY_MODE>
__device__ __forceinline__ void resolve_task_swizzled_w416(
    const void* __restrict__ layout,
    int wide,
    int rows_or_cap,
    int experts,
    int n_blocks,
    int group_n,
    int task,
    int& total_tasks,
    int& expert,
    int& m_start,
    int& m_valid,
    int& bx) {
  if constexpr (LAY_MODE == 0) {
    const int m_tiles = (rows_or_cap + (BM - 1)) >> SHIFT;
    total_tasks = m_tiles * n_blocks;
    if (task >= total_tasks) {
      expert = -1;
      return;
    }
    int m_tile, hbx;
    swizzle_expert_tile_w416(task, m_tiles, n_blocks, group_n, m_tile, hbx);
    expert = 0;
    m_start = m_tile * BM;
    m_valid = min(BM, rows_or_cap - m_start);
    bx = hbx;
  } else {
    const int lane = threadIdx.x & 63;
    int cum_prev = 0;
    int found_e = -1, found_start = 0, found_valid = 0, found_bx = 0;
    for (int e_base = 0; e_base < experts; e_base += 64) {
      const int e = e_base + lane;
      int e_first = 0, e_live = 0, e_tiles = 0;
      if (e < experts) {
        e_tiles = slider_expert_span_w416<BM, SHIFT, LAY_MODE>(layout, wide, rows_or_cap, e, e_first, e_live);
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
        swizzle_expert_tile_w416(local_id, hit_tiles, n_blocks, group_n, m_tile, hbx);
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

template <int BM, int SHIFT, int LAY_MODE>
__device__ __forceinline__ int decode_count_tiles_w416(
    const void* __restrict__ layout, int wide, int rows_or_cap, int experts, int lane,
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
      t = slider_expert_span_w416<BM, SHIFT, LAY_MODE>(
          layout, wide, rows_or_cap, lane, lane_first_64, lane_live_64);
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
        t = slider_expert_span_w416<BM, SHIFT, LAY_MODE>(layout, wide, rows_or_cap, e, f, lv);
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

template <int BM, int SHIFT, int LAY_MODE>
__device__ __forceinline__ void decode_resolve_tile_w416(
    const void* __restrict__ layout, int wide, int rows_or_cap, int experts, int lane,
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
        t = slider_expert_span_w416<BM, SHIFT, LAY_MODE>(layout, wide, rows_or_cap, e, f, lv);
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
// 3. Double-Buffered BK=64 Tile Engine for W4A16 (BF16 / FP16)
//    Each row of BK=64 activations is 128 bytes (2048 B per 16-row M_TILE).
//    Double-buffered LDS:
//      BM=16  (M_TILES=1):  4 KB LDS
//      BM=32  (M_TILES=2):  8 KB LDS
//      BM=64  (M_TILES=4): 16 KB LDS
//      BM=128 (M_TILES=8): 32 KB LDS
//    GROUP_MODE:
//      0: Per-channel (G=1, 0 scale ops in K-loop; scale applied once in epilogue)
//      1: Group-32 (2 groups per BK=64 stage, matches DeepGEMM W4A16)
//      2: Group-64*P (e.g. g64, g128; 1 scale application per BK=64 stage)
// ============================================================================
template <int CHUNK, int M_BASE, int SUB_S>
__device__ __forceinline__ void w416_read_a_chunk(
    F16x4 (&a_sub)[CHUNK], uint32_t buf_lds_base, int row, int cg) {
  constexpr int c8_base = SUB_S * 4;
  const int c8_logical = c8_base + cg;
  const int c16_phys = (c8_logical >> 1) ^ (row & 7);
  const int half8 = c8_logical & 1;
  const uint32_t off = buf_lds_base + uint32_t(row * 128 + c16_phys * 16 + half8 * 8);
#pragma unroll
  for (int ci = 0; ci < CHUNK; ++ci) {
    asm volatile("ds_read_b64 %0, %1 offset:%2\n"
                 : "=&v"(a_sub[ci])
                 : "v"(off), "i"((M_BASE + ci) * 2048)
                 : "memory");
  }
}

template <int N_PER_WAVE>
__device__ __forceinline__ void w416_load_b(
    N32Word& dst0, N32Word& dst1, uint32_t b_lane, N32Word br, uint32_t soff) {
  if constexpr (N_PER_WAVE == 1) {
    (void)dst1;
    asm volatile(
        "buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0\n"
        : "=&v"(dst0)
        : "v"(b_lane), "s"(br), "s"(soff)
        : "memory");
  } else {
    asm volatile(
        "buffer_load_dwordx4 %0, %2, %3, %4 offen offset:0\n\t"
        "buffer_load_dwordx4 %1, %2, %3, %4 offen offset:1024\n"
        : "=&v"(dst0), "=&v"(dst1)
        : "v"(b_lane), "s"(br), "s"(soff)
        : "memory");
  }
  __builtin_amdgcn_sched_barrier(0);
}

template <int N_WAVES, int M_TILES>
__device__ __forceinline__ void w416_dma_a_to_lds(
    uint32_t buf_base, int wave,
    uint32_t av0, uint32_t av1, uint32_t av2, uint32_t av3,
    N32Word ar, uint32_t soff_a) {
  // Each 256-thread group (4 waves) loads 256 * 16B = 4096B = 2 M_TILES (32 rows x 128B).
  if constexpr (N_WAVES == 8) {
    (void)av2;
    (void)av3;
    if constexpr (M_TILES == 8) {
      const uint32_t m0_0 = buf_base + uint32_t(wave * 1024);
      const uint32_t m0_1 = buf_base + uint32_t(8192 + wave * 1024);
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                   : : "v"(av0), "s"(m0_0), "s"(ar), "s"(soff_a) : "memory");
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                   : : "v"(av1), "s"(m0_1), "s"(ar), "s"(soff_a) : "memory");
    } else if constexpr (M_TILES == 4) {
      (void)av1;
      const uint32_t m0_0 = buf_base + uint32_t(wave * 1024);
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                   : : "v"(av0), "s"(m0_0), "s"(ar), "s"(soff_a) : "memory");
    }
  } else {
    if constexpr (M_TILES == 1) {
      (void)av1;
      (void)av2;
      (void)av3;
      if (wave < 2) {
        const uint32_t m0_0 = buf_base + uint32_t(wave * 1024);
        asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                     : : "v"(av0), "s"(m0_0), "s"(ar), "s"(soff_a) : "memory");
      }
    } else if constexpr (M_TILES == 2) {
      (void)av1;
      (void)av2;
      (void)av3;
      const uint32_t m0_0 = buf_base + uint32_t(wave * 1024);
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                   : : "v"(av0), "s"(m0_0), "s"(ar), "s"(soff_a) : "memory");
    } else if constexpr (M_TILES == 4) {
      (void)av2;
      (void)av3;
      const uint32_t m0_0 = buf_base + uint32_t(wave * 1024);
      const uint32_t m0_1 = buf_base + uint32_t(4096 + wave * 1024);
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                   : : "v"(av0), "s"(m0_0), "s"(ar), "s"(soff_a) : "memory");
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                   : : "v"(av1), "s"(m0_1), "s"(ar), "s"(soff_a) : "memory");
    } else if constexpr (M_TILES == 8) {
      const uint32_t m0_0 = buf_base + uint32_t(0 + wave * 1024);
      const uint32_t m0_1 = buf_base + uint32_t(4096 + wave * 1024);
      const uint32_t m0_2 = buf_base + uint32_t(8192 + wave * 1024);
      const uint32_t m0_3 = buf_base + uint32_t(12288 + wave * 1024);
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                   : : "v"(av0), "s"(m0_0), "s"(ar), "s"(soff_a) : "memory");
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                   : : "v"(av1), "s"(m0_1), "s"(ar), "s"(soff_a) : "memory");
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                   : : "v"(av2), "s"(m0_2), "s"(ar), "s"(soff_a) : "memory");
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                   : : "v"(av3), "s"(m0_3), "s"(ar), "s"(soff_a) : "memory");
    }
  }
  __builtin_amdgcn_sched_barrier(0);
}

template <
    bool IS_BF16,
    int M_TILES,
    int CHUNK,
    int M_BASE,
    int N_PER_WAVE>
__device__ __forceinline__ void w416_accum_unpacked_chunk(
    const F16x4 (&a_lo)[CHUNK],
    const F16x4 (&a_hi)[CHUNK],
    F16x4 be0_0,
    F16x4 bo0_0,
    F16x4 be0_1,
    F16x4 bo0_1,
    F16x4 be1_0,
    F16x4 bo1_0,
    F16x4 be1_1,
    F16x4 bo1_1,
    F32x4 (&acc)[M_TILES][2 * N_PER_WAVE]) {
#pragma unroll
  for (int ci = 0; ci < CHUNK; ++ci) {
    acc[M_BASE + ci][0] = mmac_f16<IS_BF16>(
        a_hi[ci], be0_1, mmac_f16<IS_BF16>(a_lo[ci], be0_0, acc[M_BASE + ci][0]));
    acc[M_BASE + ci][1] = mmac_f16<IS_BF16>(
        a_hi[ci], bo0_1, mmac_f16<IS_BF16>(a_lo[ci], bo0_0, acc[M_BASE + ci][1]));
    if constexpr (N_PER_WAVE == 2) {
      acc[M_BASE + ci][2] = mmac_f16<IS_BF16>(
          a_hi[ci], be1_1, mmac_f16<IS_BF16>(a_lo[ci], be1_0, acc[M_BASE + ci][2]));
      acc[M_BASE + ci][3] = mmac_f16<IS_BF16>(
          a_hi[ci], bo1_1, mmac_f16<IS_BF16>(a_lo[ci], bo1_0, acc[M_BASE + ci][3]));
    }
  }
}

template <
    typename Out,
    typename ScaleT,
    int GROUP_MODE,
    int M_TILES,
    int N_PER_WAVE,
    int SUB_HALF>
__device__ __forceinline__ void w416_run_subhalf_chunks(
    uint32_t cur_lds,
    int row,
    int cg,
    uint32_t v_mask,
    uint32_t w0_lo,
    uint32_t w0_hi,
    uint32_t w1_lo,
    uint32_t w1_hi,
    W416BScaleWord<ScaleT> raw_s0,
    W416BScaleWord<ScaleT> raw_s1,
    F16x4 (&a0_lo)[M_TILES <= 2 ? M_TILES : 2],
    F16x4 (&a0_hi)[M_TILES <= 2 ? M_TILES : 2],
    F32x4 (&acc)[M_TILES][2 * N_PER_WAVE]) {
  constexpr bool IS_BF16 = std::is_same_v<Out, hip_bfloat16>;
  constexpr int CHUNK = (M_TILES <= 2) ? M_TILES : 2;
  constexpr int NUM_CHUNKS = M_TILES / CHUNK;
  constexpr int S_LO = SUB_HALF * 2;
  constexpr int S_HI = SUB_HALF * 2 + 1;

  if constexpr (SUB_HALF > 0 && NUM_CHUNKS == 4) {
    w416_read_a_chunk<CHUNK, 0, S_LO>(a0_lo, cur_lds, row, cg);
    w416_read_a_chunk<CHUNK, 0, S_HI>(a0_hi, cur_lds, row, cg);
  }

  F16x4 be0_0, bo0_0, be0_1, bo0_1;
  F16x4 be1_0 = {0, 0, 0, 0}, bo1_0 = {0, 0, 0, 0}, be1_1 = {0, 0, 0, 0}, bo1_1 = {0, 0, 0, 0};
  unpack_w4_pair_for_subhalf_w416<IS_BF16, ScaleT, GROUP_MODE>(
      w0_lo, w0_hi, v_mask, raw_s0, be0_0, bo0_0, be0_1, bo0_1);
  if constexpr (N_PER_WAVE == 2) {
    unpack_w4_pair_for_subhalf_w416<IS_BF16, ScaleT, GROUP_MODE>(
        w1_lo, w1_hi, v_mask, raw_s1, be1_0, bo1_0, be1_1, bo1_1);
  }

  asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);

  if constexpr (NUM_CHUNKS == 1) {
    w416_accum_unpacked_chunk<IS_BF16, M_TILES, CHUNK, 0, N_PER_WAVE>(
        a0_lo, a0_hi, be0_0, bo0_0, be0_1, bo0_1, be1_0, bo1_0, be1_1, bo1_1, acc);
    if constexpr (SUB_HALF == 0) {
      __builtin_amdgcn_sched_barrier(0);
      w416_read_a_chunk<CHUNK, 0, 2>(a0_lo, cur_lds, row, cg);
      w416_read_a_chunk<CHUNK, 0, 3>(a0_hi, cur_lds, row, cg);
    }
  } else if constexpr (NUM_CHUNKS == 2) {
    F16x4 a1_lo[CHUNK], a1_hi[CHUNK];
    w416_read_a_chunk<CHUNK, CHUNK, S_LO>(a1_lo, cur_lds, row, cg);
    w416_read_a_chunk<CHUNK, CHUNK, S_HI>(a1_hi, cur_lds, row, cg);
    w416_accum_unpacked_chunk<IS_BF16, M_TILES, CHUNK, 0, N_PER_WAVE>(
        a0_lo, a0_hi, be0_0, bo0_0, be0_1, bo0_1, be1_0, bo1_0, be1_1, bo1_1, acc);

    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (SUB_HALF == 0) {
      w416_read_a_chunk<CHUNK, 0, 2>(a0_lo, cur_lds, row, cg);
      w416_read_a_chunk<CHUNK, 0, 3>(a0_hi, cur_lds, row, cg);
    }
    w416_accum_unpacked_chunk<IS_BF16, M_TILES, CHUNK, CHUNK, N_PER_WAVE>(
        a1_lo, a1_hi, be0_0, bo0_0, be0_1, bo0_1, be1_0, bo1_0, be1_1, bo1_1, acc);
  } else {
    w416_accum_unpacked_chunk<IS_BF16, M_TILES, CHUNK, 0, N_PER_WAVE>(
        a0_lo, a0_hi, be0_0, bo0_0, be0_1, bo0_1, be1_0, bo1_0, be1_1, bo1_1, acc);

    __builtin_amdgcn_sched_barrier(0);
    w416_read_a_chunk<CHUNK, CHUNK, S_LO>(a0_lo, cur_lds, row, cg);
    w416_read_a_chunk<CHUNK, CHUNK, S_HI>(a0_hi, cur_lds, row, cg);
    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    w416_accum_unpacked_chunk<IS_BF16, M_TILES, CHUNK, CHUNK, N_PER_WAVE>(
        a0_lo, a0_hi, be0_0, bo0_0, be0_1, bo0_1, be1_0, bo1_0, be1_1, bo1_1, acc);

    __builtin_amdgcn_sched_barrier(0);
    w416_read_a_chunk<CHUNK, 2 * CHUNK, S_LO>(a0_lo, cur_lds, row, cg);
    w416_read_a_chunk<CHUNK, 2 * CHUNK, S_HI>(a0_hi, cur_lds, row, cg);
    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    w416_accum_unpacked_chunk<IS_BF16, M_TILES, CHUNK, 2 * CHUNK, N_PER_WAVE>(
        a0_lo, a0_hi, be0_0, bo0_0, be0_1, bo0_1, be1_0, bo1_0, be1_1, bo1_1, acc);

    __builtin_amdgcn_sched_barrier(0);
    w416_read_a_chunk<CHUNK, 3 * CHUNK, S_LO>(a0_lo, cur_lds, row, cg);
    w416_read_a_chunk<CHUNK, 3 * CHUNK, S_HI>(a0_hi, cur_lds, row, cg);
    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    w416_accum_unpacked_chunk<IS_BF16, M_TILES, CHUNK, 3 * CHUNK, N_PER_WAVE>(
        a0_lo, a0_hi, be0_0, bo0_0, be0_1, bo0_1, be1_0, bo1_0, be1_1, bo1_1, acc);
  }
}

template <typename ScaleT, int GROUP_MODE, int N_PER_WAVE>
__device__ __forceinline__ void w416_wait_stage_prefetch_cta(
    N32Word& b0,
    N32Word& b1,
    W416BScaleStageBuf<ScaleT, GROUP_MODE>& sbuf) {
  if constexpr (GROUP_MODE == 0) {
    (void)sbuf;
    if constexpr (N_PER_WAVE == 1) {
      (void)b1;
      asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt lgkmcnt(0)\n\ts_barrier"
                   : "+v"(b0) :: "memory");
    } else {
      asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt lgkmcnt(0)\n\ts_barrier"
                   : "+v"(b0), "+v"(b1) :: "memory");
    }
  } else if constexpr (GROUP_MODE == 2) {
    if constexpr (N_PER_WAVE == 1) {
      (void)b1;
      asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt lgkmcnt(0)\n\ts_barrier"
                   : "+v"(b0), "+v"(sbuf.g0_0) :: "memory");
    } else {
      asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt lgkmcnt(0)\n\ts_barrier"
                   : "+v"(b0), "+v"(b1), "+v"(sbuf.g0_0), "+v"(sbuf.g0_1) :: "memory");
    }
  } else {
    if constexpr (N_PER_WAVE == 1) {
      (void)b1;
      asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt lgkmcnt(0)\n\ts_barrier"
                   : "+v"(b0), "+v"(sbuf.g0_0), "+v"(sbuf.g1_0) :: "memory");
    } else {
      asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt lgkmcnt(0)\n\ts_barrier"
                   : "+v"(b0), "+v"(b1),
                     "+v"(sbuf.g0_0), "+v"(sbuf.g0_1),
                     "+v"(sbuf.g1_0), "+v"(sbuf.g1_1) :: "memory");
    }
  }
}

template <
    typename Out,
    typename ScaleT,
    int GROUP_MODE,
    int N_WAVES,
    int M_TILES,
    int N_PER_WAVE>
__device__ __forceinline__ void w416_one_stage(
    int s,
    int stages,
    int stages_per_group,
    int n,
    int sb_col0,
    int64_t e_scale_base,
    const void* __restrict__ sb_ptr,
    uint32_t cur_lds,
    uint32_t nxt_lds,
    int wave,
    int row,
    int cg,
    uint32_t v_mask,
    uint32_t av0,
    uint32_t av1,
    uint32_t av2,
    uint32_t av3,
    N32Word ar,
    uint32_t b_lane,
    N32Word br,
    uint32_t b_n_base_bytes,
    uint32_t b_k_stride_bytes,
    const N32Word& b_cur0,
    const N32Word& b_cur1,
    N32Word& b_nxt0,
    N32Word& b_nxt1,
    const W416BScaleStageBuf<ScaleT, GROUP_MODE>& s_cur,
    W416BScaleStageBuf<ScaleT, GROUP_MODE>& s_nxt,
    F32x4 (&acc)[M_TILES][2 * N_PER_WAVE]) {
  constexpr int CHUNK = (M_TILES <= 2) ? M_TILES : 2;
  F16x4 a0_lo[CHUNK], a0_hi[CHUNK];
  w416_read_a_chunk<CHUNK, 0, 0>(a0_lo, cur_lds, row, cg);
  w416_read_a_chunk<CHUNK, 0, 1>(a0_hi, cur_lds, row, cg);

  if (s + 1 < stages) {
    const uint32_t soff_a = uint32_t((s + 1) * 128);
    const uint32_t next_b_soff = b_n_base_bytes + uint32_t(s + 1) * b_k_stride_bytes;
    w416_dma_a_to_lds<N_WAVES, M_TILES>(nxt_lds, wave, av0, av1, av2, av3, ar, soff_a);
    w416_load_b<N_PER_WAVE>(b_nxt0, b_nxt1, b_lane, br, next_b_soff);
    prefetch_stage_b_scales_w416<ScaleT, GROUP_MODE, N_PER_WAVE>(
        s_nxt, sb_ptr, e_scale_base, stages_per_group, s + 1, n, sb_col0);
  }

  const uint32_t w1_0 = (N_PER_WAVE == 2) ? b_cur1[0] : 0u;
  const uint32_t w1_1 = (N_PER_WAVE == 2) ? b_cur1[1] : 0u;
  const uint32_t w1_2 = (N_PER_WAVE == 2) ? b_cur1[2] : 0u;
  const uint32_t w1_3 = (N_PER_WAVE == 2) ? b_cur1[3] : 0u;

  const auto rg0_0 = s_cur.g0_0;
  const auto rg0_1 = s_cur.g0_1;
  const auto rg1_0 = s_cur.hi0();
  const auto rg1_1 = s_cur.hi1();

  w416_run_subhalf_chunks<Out, ScaleT, GROUP_MODE, M_TILES, N_PER_WAVE, 0>(
      cur_lds, row, cg, v_mask, b_cur0[0], b_cur0[1], w1_0, w1_1,
      rg0_0, rg0_1, a0_lo, a0_hi, acc);
  __builtin_amdgcn_sched_barrier(0);
  w416_run_subhalf_chunks<Out, ScaleT, GROUP_MODE, M_TILES, N_PER_WAVE, 1>(
      cur_lds, row, cg, v_mask, b_cur0[2], b_cur0[3], w1_2, w1_3,
      rg1_0, rg1_1, a0_lo, a0_hi, acc);

  if (s + 1 < stages) {
    w416_wait_stage_prefetch_cta<ScaleT, GROUP_MODE, N_PER_WAVE>(b_nxt0, b_nxt1, s_nxt);
    __builtin_amdgcn_sched_barrier(0);
  }
}

template <
    typename Out,
    typename ScaleT,
    int GROUP_MODE,
    int N_WAVES,
    int M_TILES,
    int N_PER_WAVE>
__device__ __forceinline__ void w416_run_k_loop(
    int stages,
    int stages_per_group,
    int n,
    int safe_nt,
    int64_t e_scale_base,
    const void* __restrict__ sb_ptr,
    uint32_t lds_base,
    int wave,
    int row,
    int cg,
    uint32_t av0,
    uint32_t av1,
    uint32_t av2,
    uint32_t av3,
    N32Word ar,
    uint32_t b_lane,
    N32Word br,
    uint32_t b_n_base_bytes,
    uint32_t b_k_stride_bytes,
    F32x4 (&acc)[M_TILES][2 * N_PER_WAVE]) {
  constexpr int BUF_BYTES = M_TILES * 2048;
  const int b_col_in_32 = (row & 3) * 8 + (row >> 2) * 2;
  const int sb_col0 = safe_nt * 32 + b_col_in_32;
  const uint32_t v_mask = make_nib_mask_vgpr_w416();

  N32Word b0_0 = {0, 0, 0, 0}, b0_1 = {0, 0, 0, 0};
  N32Word b1_0 = {0, 0, 0, 0}, b1_1 = {0, 0, 0, 0};
  auto sbuf0 = zero_b_scale_stage_buf_w416<ScaleT, GROUP_MODE>();
  auto sbuf1 = zero_b_scale_stage_buf_w416<ScaleT, GROUP_MODE>();

  // Stage 0 preload: A + B + B-layout Scales issued together in one parallel HBM burst
  w416_dma_a_to_lds<N_WAVES, M_TILES>(lds_base, wave, av0, av1, av2, av3, ar, 0u);
  w416_load_b<N_PER_WAVE>(b0_0, b0_1, b_lane, br, b_n_base_bytes);
  prefetch_stage_b_scales_w416<ScaleT, GROUP_MODE, N_PER_WAVE>(
      sbuf0, sb_ptr, e_scale_base, stages_per_group, 0, n, sb_col0);
  w416_wait_stage_prefetch_cta<ScaleT, GROUP_MODE, N_PER_WAVE>(b0_0, b0_1, sbuf0);
  __builtin_amdgcn_sched_barrier(0);

#pragma unroll 1
  for (int s = 0; s < stages; s += 2) {
    w416_one_stage<Out, ScaleT, GROUP_MODE, N_WAVES, M_TILES, N_PER_WAVE>(
        s, stages, stages_per_group, n, sb_col0, e_scale_base, sb_ptr,
        lds_base, lds_base + uint32_t(BUF_BYTES), wave, row, cg, v_mask,
        av0, av1, av2, av3, ar, b_lane, br, b_n_base_bytes, b_k_stride_bytes,
        b0_0, b0_1, b1_0, b1_1, sbuf0, sbuf1, acc);
    if (s + 1 < stages) {
      w416_one_stage<Out, ScaleT, GROUP_MODE, N_WAVES, M_TILES, N_PER_WAVE>(
          s + 1, stages, stages_per_group, n, sb_col0, e_scale_base, sb_ptr,
          lds_base + uint32_t(BUF_BYTES), lds_base, wave, row, cg, v_mask,
          av0, av1, av2, av3, ar, b_lane, br, b_n_base_bytes, b_k_stride_bytes,
          b1_0, b1_1, b0_0, b0_1, sbuf1, sbuf0, acc);
    }
  }
}

template <
    typename Out,
    typename ScaleT,
    int GROUP_MODE,
    int N_WAVES,
    int M_TILES,
    int N_PER_WAVE>
__device__ __forceinline__ void compute_w4a16_tile(
    const Out* __restrict__ a_ptr,
    const N32Word* __restrict__ b_ptr,
    const void* __restrict__ sb_ptr,
    Out* __restrict__ c_ptr,
    int expert,
    int m_start,
    int m_valid,
    int bx,
    int n,
    int k,
    int group_k,
    uint32_t b_flags,
    uint8_t* smem) {
  if (m_valid <= 0) return;

  const int tid = int(threadIdx.x);
  const int lane = tid & 63;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int row = lane & 15;
  const int cg = lane >> 4;
  const uint32_t lds_base = uint32_t(reinterpret_cast<uintptr_t>(smem));

  const int k_bytes = k * 2;
  N32Word ar = w416_rsrc_a(a_ptr + int64_t(m_start) * k, k_bytes, uint32_t(m_valid) * uint32_t(k_bytes));
  uint32_t av0 = 0, av1 = 0, av2 = 0, av3 = 0;
  if constexpr (N_WAVES == 8) {
    const int r0 = tid >> 3;
    const int r1 = r0 + 64;
    const int cr0 = r0 < m_valid ? r0 : (m_valid - 1);
    const int cr1 = r1 < m_valid ? r1 : (m_valid - 1);
    av0 = uint32_t(cr0) * uint32_t(k_bytes) + uint32_t(((tid & 7) ^ (r0 & 7)) * 16);
    av1 = uint32_t(cr1) * uint32_t(k_bytes) + uint32_t(((tid & 7) ^ (r1 & 7)) * 16);
  } else {
    const int r0 = tid >> 3;
    const int cr0 = r0 < m_valid ? r0 : (m_valid - 1);
    av0 = uint32_t(cr0) * uint32_t(k_bytes) + uint32_t(((tid & 7) ^ (r0 & 7)) * 16);
    if constexpr (M_TILES >= 4) {
      const int r1 = r0 + 32;
      const int cr1 = r1 < m_valid ? r1 : (m_valid - 1);
      av1 = uint32_t(cr1) * uint32_t(k_bytes) + uint32_t(((tid & 7) ^ (r1 & 7)) * 16);
    }
    if constexpr (M_TILES >= 8) {
      const int r2 = r0 + 64;
      const int r3 = r0 + 96;
      const int cr2 = r2 < m_valid ? r2 : (m_valid - 1);
      const int cr3 = r3 < m_valid ? r3 : (m_valid - 1);
      av2 = uint32_t(cr2) * uint32_t(k_bytes) + uint32_t(((tid & 7) ^ (r2 & 7)) * 16);
      av3 = uint32_t(cr3) * uint32_t(k_bytes) + uint32_t(((tid & 7) ^ (r3 & 7)) * 16);
    }
  }

  const int n32 = n >> 5;
  const int stages = k >> 6;
  const N32Word* be = b_ptr + int64_t(expert) * stages * n32 * 64;
  N32Word br = w416_rsrc_b(be, b_flags);
  const uint32_t b_lane = uint32_t(lane * 16);

  const int raw_nt = bx * (N_WAVES * N_PER_WAVE) + wave * N_PER_WAVE;
  const int safe_nt = min(raw_nt, max(0, n32 - N_PER_WAVE));
  const uint32_t b_n_base_bytes = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(safe_nt * 1024)));
  const uint32_t b_k_stride_bytes = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(n32 * 1024)));

  const int num_groups = (GROUP_MODE == 0) ? 1 : (k / group_k);
  const int stages_per_group = (GROUP_MODE == 2) ? max(1, group_k >> 6) : 1;
  const int64_t e_scale_base = int64_t(expert) * num_groups * n;

  F32x4 acc[M_TILES][2 * N_PER_WAVE];
#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 2 * N_PER_WAVE; ++ni) {
      acc[mi][ni] = {0.0f, 0.0f, 0.0f, 0.0f};
    }
  }

  w416_run_k_loop<Out, ScaleT, GROUP_MODE, N_WAVES, M_TILES, N_PER_WAVE>(
      stages, stages_per_group, n, safe_nt, e_scale_base, sb_ptr,
      lds_base, wave, row, cg, av0, av1, av2, av3, ar, b_lane, br,
      b_n_base_bytes, b_k_stride_bytes, acc);

  // Epilogue: 16B coalesced streaming stores (8 contiguous BF16/FP16 columns per lane)
  N32Word cr = w416_rsrc_c(c_ptr + int64_t(m_start) * n, uint32_t(m_valid) * uint32_t(n) * 2u);
#pragma unroll
  for (int ng = 0; ng < N_PER_WAVE; ++ng) {
    const int nt = raw_nt + ng;
    if (nt < n32) {
      const int col_base = nt * 32 + cg * 8;
      F32x4 ch_se = {1.0f, 1.0f, 1.0f, 1.0f};
      F32x4 ch_so = {1.0f, 1.0f, 1.0f, 1.0f};
      if constexpr (GROUP_MODE == 0) {
        load_scale8_w416<ScaleT>(sb_ptr, int64_t(expert) * n + col_base, ch_se, ch_so);
      }
#pragma unroll
      for (int mi = 0; mi < M_TILES; ++mi) {
        const int r_out = mi * 16 + row;
        if (r_out < m_valid) {
          F32x4 ve = acc[mi][ng * 2 + 0];
          F32x4 vo = acc[mi][ng * 2 + 1];
          if constexpr (GROUP_MODE == 0) {
            ve *= ch_se;
            vo *= ch_so;
          }
          N32Word out_vec = {
              pack_out_pair_w416<Out>(ve[0], vo[0]),
              pack_out_pair_w416<Out>(ve[1], vo[1]),
              pack_out_pair_w416<Out>(ve[2], vo[2]),
              pack_out_pair_w416<Out>(ve[3], vo[3])};
          const uint32_t c_voff = (uint32_t(r_out) * uint32_t(n) + uint32_t(col_base)) * 2u;
          asm volatile("buffer_store_dwordx4 %0, %1, %2, 0 offen slc\n"
                       : : "v"(out_vec), "v"(c_voff), "s"(cr) : "memory");
        }
      }
    }
  }
}

// ============================================================================
// 4. Static & Persistent Multi-Slider Kernel Suite
// ============================================================================
template <typename Out, typename ScaleT, int GROUP_MODE, int N_WAVES, bool ML_INNER, int LAY_MODE>
__global__ __launch_bounds__(N_WAVES * 64, N_WAVES == 8 ? 1 : 2)
void kernel_bm128_w416(
    const Out* __restrict__ a_ptr,
    const N32Word* __restrict__ b_ptr,
    const void* __restrict__ sb_ptr,
    Out* __restrict__ c_ptr,
    const void* __restrict__ layout,
    int wide,
    int rows_or_cap,
    int experts,
    int n,
    int k,
    int group_k,
    uint32_t b_flags) {
  extern __shared__ uint8_t smem[];
  constexpr int BN = N_WAVES * 64;
  const int n_blocks = (n + BN - 1) / BN;
  int expert = -1, m_start = 0, m_valid = 0, bx = 0;

  if constexpr (LAY_MODE == 2) {
    lookup_csr_w416<ML_INNER>(layout, wide, rows_or_cap, experts, n_blocks, int(blockIdx.x),
                              expert, m_start, m_valid, bx);
  } else {
    int total_tasks = 0;
    resolve_task_swizzled_w416<128, 7, LAY_MODE>(
        layout, wide, rows_or_cap, experts, n_blocks, ML_INNER ? 1 : 0, int(blockIdx.x),
        total_tasks, expert, m_start, m_valid, bx);
  }
  if (expert < 0 || m_valid <= 0) return;

  compute_w4a16_tile<Out, ScaleT, GROUP_MODE, N_WAVES, 8, 2>(
      a_ptr, b_ptr, sb_ptr, c_ptr, expert, m_start, m_valid, bx, n, k, group_k, b_flags, smem);
}

template <typename Out, typename ScaleT, int GROUP_MODE, int N_WAVES, int LAY_MODE>
__global__ __launch_bounds__(N_WAVES * 64, N_WAVES == 8 ? 1 : 2)
void kernel_bm128_swizzled_w416(
    const Out* __restrict__ a_ptr,
    const N32Word* __restrict__ b_ptr,
    const void* __restrict__ sb_ptr,
    Out* __restrict__ c_ptr,
    const void* __restrict__ layout,
    int wide,
    int rows_or_cap,
    int experts,
    int n,
    int k,
    int group_k,
    int group_n,
    uint32_t b_flags) {
  extern __shared__ uint8_t smem[];
  constexpr int BN = N_WAVES * 64;
  const int n_blocks = (n + BN - 1) / BN;
  int total_tasks = 0, expert = -1, m_start = 0, m_valid = 0, bx = 0;
  resolve_task_swizzled_w416<128, 7, LAY_MODE>(
      layout, wide, rows_or_cap, experts, n_blocks, group_n, int(blockIdx.x),
      total_tasks, expert, m_start, m_valid, bx);
  if (expert < 0 || m_valid <= 0) return;
  compute_w4a16_tile<Out, ScaleT, GROUP_MODE, N_WAVES, 8, 2>(
      a_ptr, b_ptr, sb_ptr, c_ptr, expert, m_start, m_valid, bx, n, k, group_k, b_flags, smem);
}

template <typename Out, typename ScaleT, int GROUP_MODE, int N_WAVES, int LAY_MODE>
__global__ __launch_bounds__(N_WAVES * 64, N_WAVES == 8 ? 1 : 2)
void kernel_slider_bm128_w416(
    const Out* __restrict__ a_ptr,
    const N32Word* __restrict__ b_ptr,
    const void* __restrict__ sb_ptr,
    Out* __restrict__ c_ptr,
    const void* __restrict__ layout,
    int wide,
    int rows_or_cap,
    int experts,
    int n,
    int k,
    int group_k,
    int group_n,
    uint32_t b_flags) {
  extern __shared__ uint8_t smem[];
  constexpr int BN = N_WAVES * 64;
  const int n_blocks = (n + BN - 1) / BN;
  int iter = 0;
  for (int task = int(blockIdx.x);; task += int(gridDim.x), ++iter) {
    int total_tasks = 0, expert = -1, m_start = 0, m_valid = 0, bx = 0;
    resolve_task_swizzled_w416<128, 7, LAY_MODE>(
        layout, wide, rows_or_cap, experts, n_blocks, group_n, task,
        total_tasks, expert, m_start, m_valid, bx);
    if (task >= total_tasks) break;
    if (iter > 0) w416_sync_cta();
    if (expert >= 0 && m_valid > 0) {
      compute_w4a16_tile<Out, ScaleT, GROUP_MODE, N_WAVES, 8, 2>(
          a_ptr, b_ptr, sb_ptr, c_ptr, expert, m_start, m_valid, bx, n, k, group_k, b_flags, smem);
    }
  }
}

template <int CNT>
__device__ __forceinline__ void w416_wait_vmcnt() {
  asm volatile("s_waitcnt vmcnt(%0)" : : "i"(CNT) : "memory");
  __builtin_amdgcn_sched_barrier(0);
}

template <typename Out, typename ScaleT, int GROUP_MODE, int N_PER_WAVE>
__device__ __forceinline__ void w416_run_3stage_wave_k_loop(
    int s_begin,
    int s_end,
    int n32,
    int nt,
    int n,
    int stages_per_group,
    int64_t e_sb,
    const void* __restrict__ sb_ptr,
    int sb_col0,
    const Out* __restrict__ ar_base,
    int cg,
    uint32_t b_lane,
    N32Word br,
    uint32_t v_mask,
    F32x4& ve0,
    F32x4& vo0,
    F32x4& ve1,
    F32x4& vo1) {
  constexpr bool IS_BF16 = std::is_same_v<Out, hip_bfloat16>;
  constexpr int VMEM_PER_STAGE =
      N_PER_WAVE + (GROUP_MODE == 0 ? 0 : (GROUP_MODE == 1 ? 2 * N_PER_WAVE : N_PER_WAVE)) + 4;
  constexpr int VMEM_1 = VMEM_PER_STAGE;
  constexpr int VMEM_2 = 2 * VMEM_PER_STAGE;

  const int s_len = s_end - s_begin;
  if (s_len <= 0) return;

  struct WaveStageBuf {
    N32Word b0;
    N32Word b1;
    W416BScaleStageBuf<ScaleT, GROUP_MODE> sc;
    F16x4 a0, a1, a2, a3;
  };

  const auto zsc = zero_b_scale_stage_buf_w416<ScaleT, GROUP_MODE>();
  WaveStageBuf st0 = {{0, 0, 0, 0}, {0, 0, 0, 0}, zsc, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
  WaveStageBuf st1 = st0;
  WaveStageBuf st2 = st0;
  const uint32_t b_base_bytes = uint32_t(nt * 1024);
  const uint32_t b_stride_bytes = uint32_t(n32 * 1024);

  auto issue = [&](int s, WaveStageBuf& d) __attribute__((always_inline)) {
    const uint32_t soff = b_base_bytes + uint32_t(s) * b_stride_bytes;
    w416_load_b<N_PER_WAVE>(d.b0, d.b1, b_lane, br, soff);
    prefetch_stage_b_scales_w416<ScaleT, GROUP_MODE, N_PER_WAVE>(
        d.sc, sb_ptr, e_sb, stages_per_group, s, n, sb_col0);
    const Out* ap = ar_base + s * 64 + cg * 4;
    asm volatile(
        "global_load_dwordx2 %0, %4, off offset:0\n\t"
        "global_load_dwordx2 %1, %4, off offset:32\n\t"
        "global_load_dwordx2 %2, %4, off offset:64\n\t"
        "global_load_dwordx2 %3, %4, off offset:96\n"
        : "=&v"(d.a0), "=&v"(d.a1), "=&v"(d.a2), "=&v"(d.a3)
        : "v"(ap)
        : "memory");
    __builtin_amdgcn_sched_barrier(0);
  };

  auto compute = [&](WaveStageBuf& d) __attribute__((always_inline)) {
    if constexpr (GROUP_MODE == 0) {
      if constexpr (N_PER_WAVE == 1) {
        asm volatile("" : "+v"(d.b0), "+v"(d.a0), "+v"(d.a1), "+v"(d.a2), "+v"(d.a3));
      } else {
        asm volatile("" : "+v"(d.b0), "+v"(d.b1), "+v"(d.a0), "+v"(d.a1), "+v"(d.a2), "+v"(d.a3));
      }
    } else if constexpr (GROUP_MODE == 2) {
      if constexpr (N_PER_WAVE == 1) {
        asm volatile("" : "+v"(d.b0), "+v"(d.sc.g0_0), "+v"(d.a0), "+v"(d.a1), "+v"(d.a2), "+v"(d.a3));
      } else {
        asm volatile("" : "+v"(d.b0), "+v"(d.b1), "+v"(d.sc.g0_0), "+v"(d.sc.g0_1),
                          "+v"(d.a0), "+v"(d.a1), "+v"(d.a2), "+v"(d.a3));
      }
    } else {
      if constexpr (N_PER_WAVE == 1) {
        asm volatile("" : "+v"(d.b0), "+v"(d.sc.g0_0), "+v"(d.sc.g1_0),
                          "+v"(d.a0), "+v"(d.a1), "+v"(d.a2), "+v"(d.a3));
      } else {
        asm volatile("" : "+v"(d.b0), "+v"(d.b1),
                          "+v"(d.sc.g0_0), "+v"(d.sc.g0_1), "+v"(d.sc.g1_0), "+v"(d.sc.g1_1),
                          "+v"(d.a0), "+v"(d.a1), "+v"(d.a2), "+v"(d.a3));
      }
    }

    auto one_n = [&](const N32Word& bw,
                     W416BScaleWord<ScaleT> g0,
                     W416BScaleWord<ScaleT> g_hi,
                     F32x4& ve, F32x4& vo) __attribute__((always_inline)) {
      F16x4 be0, bo0, be1, bo1;
      unpack_w4_pair_for_subhalf_w416<IS_BF16, ScaleT, GROUP_MODE>(
          bw[0], bw[1], v_mask, g0, be0, bo0, be1, bo1);
      ve = mmac_f16<IS_BF16>(d.a1, be1, mmac_f16<IS_BF16>(d.a0, be0, ve));
      vo = mmac_f16<IS_BF16>(d.a1, bo1, mmac_f16<IS_BF16>(d.a0, bo0, vo));

      unpack_w4_pair_for_subhalf_w416<IS_BF16, ScaleT, GROUP_MODE>(
          bw[2], bw[3], v_mask, g_hi, be0, bo0, be1, bo1);
      ve = mmac_f16<IS_BF16>(d.a3, be1, mmac_f16<IS_BF16>(d.a2, be0, ve));
      vo = mmac_f16<IS_BF16>(d.a3, bo1, mmac_f16<IS_BF16>(d.a2, bo0, vo));
    };

    one_n(d.b0, d.sc.g0_0, d.sc.hi0(), ve0, vo0);
    if constexpr (N_PER_WAVE == 2) {
      one_n(d.b1, d.sc.g0_1, d.sc.hi1(), ve1, vo1);
    }
  };

  issue(s_begin, st0);
  if (s_len > 1) {
    issue(s_begin + 1, st1);
  }

#pragma unroll 1
  for (int i = 0; i < s_len; i += 3) {
    if (i + 2 < s_len) {
      issue(s_begin + i + 2, st2);
      w416_wait_vmcnt<VMEM_2>();
    } else if (i + 1 < s_len) {
      w416_wait_vmcnt<VMEM_1>();
    } else {
      w416_wait_vmcnt<0>();
    }
    compute(st0);

    if (i + 1 < s_len) {
      if (i + 3 < s_len) {
        issue(s_begin + i + 3, st0);
        w416_wait_vmcnt<VMEM_2>();
      } else if (i + 2 < s_len) {
        w416_wait_vmcnt<VMEM_1>();
      } else {
        w416_wait_vmcnt<0>();
      }
      compute(st1);
    }

    if (i + 2 < s_len) {
      if (i + 4 < s_len) {
        issue(s_begin + i + 4, st1);
        w416_wait_vmcnt<VMEM_2>();
      } else if (i + 3 < s_len) {
        w416_wait_vmcnt<VMEM_1>();
      } else {
        w416_wait_vmcnt<0>();
      }
      compute(st2);
    }
  }
}

template <typename Out, typename ScaleT, int GROUP_MODE, int N_PER_WAVE, int LAY_MODE>
__device__ __forceinline__ void run_wave_bm16_loop_w416(
    const Out* __restrict__ a_ptr,
    const N32Word* __restrict__ b_ptr,
    const void* __restrict__ sb_ptr,
    Out* __restrict__ c_ptr,
    const void* __restrict__ layout,
    int wide,
    int rows_or_cap,
    int experts,
    int n,
    int k,
    int group_k) {
  constexpr int WN = 32 * N_PER_WAVE;
  const int tid = int(threadIdx.x);
  const int lane = tid & 63;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int row = lane & 15;
  const int cg = lane >> 4;
  const int b_col_in_32 = (row & 3) * 8 + (row >> 2) * 2;
  const int n32 = n >> 5;
  const int wn_blocks = n / WN;
  const int stages = k >> 6;

  int lane_first = 0, lane_live = 0, cum = 0;
  const int total_m_tiles = decode_count_tiles_w416<16, 4, LAY_MODE>(
      layout, wide, rows_or_cap, experts, lane, lane_first, lane_live, cum);
  const int total_wave_tasks = total_m_tiles * wn_blocks;
  if (total_wave_tasks <= 0) return;

  const int num_groups = (GROUP_MODE == 0) ? 1 : (k / group_k);
  const int stages_per_group = (GROUP_MODE == 2) ? max(1, group_k >> 6) : 1;
  const int total_waves = int(gridDim.x) * 4;
  const int global_wave_id = int(blockIdx.x) * 4 + wave;
  const uint32_t b_lane = uint32_t(lane * 16);
  const uint32_t v_mask = make_nib_mask_vgpr_w416();

  for (int wtask = global_wave_id; wtask < total_wave_tasks; wtask += total_waves) {
    const int tile = wtask / wn_blocks;
    const int wn = wtask - tile * wn_blocks;
    const int nt = wn * N_PER_WAVE;
    int expert = 0, first_row = 0, live = 0, m_off = 0;
    decode_resolve_tile_w416<16, 4, LAY_MODE>(
        layout, wide, rows_or_cap, experts, lane, lane_first, lane_live, cum,
        tile, expert, first_row, live, m_off);
    const int m_valid = min(16, live - m_off);
    if (m_valid <= 0) continue;

    const int m_start = first_row + m_off;
    const int64_t e_sb = int64_t(expert) * num_groups * n;
    const N32Word* be = b_ptr + int64_t(expert) * stages * n32 * 64;
    N32Word br = w416_rsrc_b(be, 0x00800000u);
    const Out* ar_base = a_ptr + int64_t(m_start + min(m_valid - 1, row)) * k;
    const int sb_col0 = nt * 32 + b_col_in_32;

    F32x4 ve0 = {0, 0, 0, 0}, vo0 = {0, 0, 0, 0};
    F32x4 ve1 = {0, 0, 0, 0}, vo1 = {0, 0, 0, 0};
    w416_run_3stage_wave_k_loop<Out, ScaleT, GROUP_MODE, N_PER_WAVE>(
        0, stages, n32, nt, n, stages_per_group, e_sb, sb_ptr, sb_col0,
        ar_base, cg, b_lane, br, v_mask, ve0, vo0, ve1, vo1);

    if (row < m_valid) {
      const int col_base0 = nt * 32 + cg * 8;
      if constexpr (GROUP_MODE == 0) {
        F32x4 ch_se0, ch_so0;
        load_scale8_w416<ScaleT>(sb_ptr, int64_t(expert) * n + col_base0, ch_se0, ch_so0);
        ve0 *= ch_se0;
        vo0 *= ch_so0;
        if constexpr (N_PER_WAVE == 2) {
          F32x4 ch_se1, ch_so1;
          load_scale8_w416<ScaleT>(sb_ptr, int64_t(expert) * n + col_base0 + 32, ch_se1, ch_so1);
          ve1 *= ch_se1;
          vo1 *= ch_so1;
        }
      }
      N32Word o0 = {
          pack_out_pair_w416<Out>(ve0[0], vo0[0]),
          pack_out_pair_w416<Out>(ve0[1], vo0[1]),
          pack_out_pair_w416<Out>(ve0[2], vo0[2]),
          pack_out_pair_w416<Out>(ve0[3], vo0[3])};
      N32Word cr = w416_rsrc_c(c_ptr + int64_t(m_start) * n, uint32_t(m_valid) * uint32_t(n) * 2u);
      const uint32_t v0 = (uint32_t(row) * uint32_t(n) + uint32_t(col_base0)) * 2u;
      if constexpr (N_PER_WAVE == 1) {
        asm volatile("buffer_store_dwordx4 %0, %1, %2, 0 offen slc"
                     : : "v"(o0), "v"(v0), "s"(cr) : "memory");
      } else {
        N32Word o1 = {
            pack_out_pair_w416<Out>(ve1[0], vo1[0]),
            pack_out_pair_w416<Out>(ve1[1], vo1[1]),
            pack_out_pair_w416<Out>(ve1[2], vo1[2]),
            pack_out_pair_w416<Out>(ve1[3], vo1[3])};
        asm volatile("buffer_store_dwordx4 %0, %1, %2, 0 offen slc\n\t"
                     "buffer_store_dwordx4 %3, %4, %2, 0 offen slc"
                     : : "v"(o0), "v"(v0), "s"(cr), "v"(o1), "v"(v0 + 64u) : "memory");
      }
    }
  }
}

template <typename Out, typename ScaleT, int GROUP_MODE, int N_PER_WAVE, int LAY_MODE>
__global__ __launch_bounds__(256, (std::is_same_v<ScaleT, float> ? 4 : 5))
void kernel_wave_bm16_w416(
    const Out* __restrict__ a_ptr,
    const N32Word* __restrict__ b_ptr,
    const void* __restrict__ sb_ptr,
    Out* __restrict__ c_ptr,
    const void* __restrict__ layout,
    int wide,
    int rows_or_cap,
    int experts,
    int n,
    int k,
    int group_k) {
  run_wave_bm16_loop_w416<Out, ScaleT, GROUP_MODE, N_PER_WAVE, LAY_MODE>(
      a_ptr, b_ptr, sb_ptr, c_ptr, layout, wide, rows_or_cap, experts, n, k, group_k);
}

template <typename Out, typename ScaleT, int GROUP_MODE, int M_TILES, int SHIFT, int N_PER_WAVE, int LAY_MODE>
__global__ __launch_bounds__(256, M_TILES == 1 ? 4 : 3)
void kernel_slider_small_w416(
    const Out* __restrict__ a_ptr,
    const N32Word* __restrict__ b_ptr,
    const void* __restrict__ sb_ptr,
    Out* __restrict__ c_ptr,
    const void* __restrict__ layout,
    int wide,
    int rows_or_cap,
    int experts,
    int n,
    int k,
    int group_k,
    uint32_t b_flags) {
  extern __shared__ uint8_t smem[];
  constexpr int BM = M_TILES * 16;
  constexpr int BN = 4 * N_PER_WAVE * 32;
  const int lane = int(threadIdx.x) & 63;
  const int n_blocks = (n + BN - 1) / BN;

  int lane_first = 0, lane_live = 0, cum = 0;
  const int total_m_tiles = decode_count_tiles_w416<BM, SHIFT, LAY_MODE>(
      layout, wide, rows_or_cap, experts, lane, lane_first, lane_live, cum);
  const int total_tasks = total_m_tiles * n_blocks;
  if (total_tasks <= 0) return;

  int iter = 0;
  for (int task = int(blockIdx.x); task < total_tasks; task += int(gridDim.x), ++iter) {
    if (iter > 0) w416_sync_cta();
    const int tile = task / n_blocks;
    const int bx = task - tile * n_blocks;
    int expert = 0, first_row = 0, live = 0, m_off = 0;
    decode_resolve_tile_w416<BM, SHIFT, LAY_MODE>(
        layout, wide, rows_or_cap, experts, lane, lane_first, lane_live, cum,
        tile, expert, first_row, live, m_off);
    const int m_valid = min(BM, live - m_off);
    if (m_valid > 0) {
      compute_w4a16_tile<Out, ScaleT, GROUP_MODE, 4, M_TILES, N_PER_WAVE>(
          a_ptr, b_ptr, sb_ptr, c_ptr, expert, first_row + m_off, m_valid, bx, n, k, group_k, b_flags, smem);
    }
  }
}

template <typename Out, typename ScaleT, int GROUP_MODE, int LAY_MODE>
__global__ __launch_bounds__(256, 3)
void kernel_slider_adapt_w416(
    const Out* __restrict__ a_ptr,
    const N32Word* __restrict__ b_ptr,
    const void* __restrict__ sb_ptr,
    Out* __restrict__ c_ptr,
    const void* __restrict__ layout,
    int wide,
    int rows_or_cap,
    int experts,
    int n,
    int k,
    int group_k) {
  extern __shared__ uint8_t smem[];
  const int lane = int(threadIdx.x) & 63;

  int max_live = 0;
  if constexpr (LAY_MODE == 0) {
    max_live = rows_or_cap;
  } else {
    for (int e_base = 0; e_base < experts; e_base += 64) {
      int e = e_base + lane, f = 0, lv = 0;
      if (e < experts) {
        slider_expert_span_w416<16, 4, LAY_MODE>(layout, wide, rows_or_cap, e, f, lv);
      }
      max_live = max(max_live, lv);
    }
#pragma unroll
    for (int sh = 32; sh >= 1; sh >>= 1) {
      max_live = max(max_live, __shfl_xor(max_live, sh, 64));
    }
    max_live = __builtin_amdgcn_readfirstlane(max_live);
  }
  if (max_live <= 0) return;

  if (max_live <= 16) {
    run_wave_bm16_loop_w416<Out, ScaleT, GROUP_MODE, 2, LAY_MODE>(
        a_ptr, b_ptr, sb_ptr, c_ptr, layout, wide, rows_or_cap, experts, n, k, group_k);
  } else if (max_live <= 32) {
    const int n_blocks = (n + 255) >> 8;
    int lf = 0, ll = 0, cum = 0;
    const int tm = decode_count_tiles_w416<32, 5, LAY_MODE>(layout, wide, rows_or_cap, experts, lane, lf, ll, cum);
    const int tot = tm * n_blocks;
    int iter = 0;
    for (int task = int(blockIdx.x); task < tot; task += int(gridDim.x), ++iter) {
      if (iter > 0) w416_sync_cta();
      int tile = task / n_blocks, bx = task - tile * n_blocks;
      int e = 0, fr = 0, lv = 0, mo = 0;
      decode_resolve_tile_w416<32, 5, LAY_MODE>(layout, wide, rows_or_cap, experts, lane, lf, ll, cum, tile, e, fr, lv, mo);
      compute_w4a16_tile<Out, ScaleT, GROUP_MODE, 4, 2, 2>(
          a_ptr, b_ptr, sb_ptr, c_ptr, e, fr + mo, min(32, lv - mo), bx, n, k, group_k, 0x00800000u, smem);
    }
  } else {
    const int n_blocks = (n + 255) >> 8;
    int lf = 0, ll = 0, cum = 0;
    const int tm = decode_count_tiles_w416<64, 6, LAY_MODE>(layout, wide, rows_or_cap, experts, lane, lf, ll, cum);
    const int tot = tm * n_blocks;
    int iter = 0;
    for (int task = int(blockIdx.x); task < tot; task += int(gridDim.x), ++iter) {
      if (iter > 0) w416_sync_cta();
      int tile = task / n_blocks, bx = task - tile * n_blocks;
      int e = 0, fr = 0, lv = 0, mo = 0;
      decode_resolve_tile_w416<64, 6, LAY_MODE>(layout, wide, rows_or_cap, experts, lane, lf, ll, cum, tile, e, fr, lv, mo);
      compute_w4a16_tile<Out, ScaleT, GROUP_MODE, 4, 4, 2>(
          a_ptr, b_ptr, sb_ptr, c_ptr, e, fr + mo, min(64, lv - mo), bx, n, k, group_k,
          max_live <= 64 ? 0x00800000u : 0x0u, smem);
    }
  }
}

// ============================================================================
// 5. Split-K=4 Small-M Kernels (Dense & Grouped Masked)
//    4 waves split K into 4 partitions per N=32 tile and reduce in 6 KB LDS.
// ============================================================================
template <typename Out, typename ScaleT, int GROUP_MODE, int M_TILES>
__global__ __launch_bounds__(256, 4)
void dense_splitk4_w416_kernel(
    const Out* __restrict__ a_ptr,
    const N32Word* __restrict__ b_ptr,
    const void* __restrict__ sb_ptr,
    Out* __restrict__ c_ptr,
    int rows,
    int n,
    int k,
    int group_k) {
  extern __shared__ float sk_lds[];  // 3 * 16 * 32 = 1536 floats = 6144 bytes
  constexpr bool IS_BF16 = std::is_same_v<Out, hip_bfloat16>;
  constexpr int BM = M_TILES * 16;

  const int n32 = n >> 5;
  const int m_tile = int(blockIdx.x) / n32;
  const int nt = int(blockIdx.x) - m_tile * n32;
  const int m_start = m_tile * BM;
  const int m_valid = min(BM, rows - m_start);
  if (m_valid <= 0) return;

  const int tid = int(threadIdx.x);
  const int lane = tid & 63;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int row = lane & 15;
  const int cg = lane >> 4;
  const int stages = k >> 6;
  const int s_per_wave = stages >> 2;
  const int s_begin = wave * s_per_wave;
  const int s_end = (wave == 3) ? stages : (s_begin + s_per_wave);

  F32x4 acc[M_TILES][2];
#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
    acc[mi][0] = {0.0f, 0.0f, 0.0f, 0.0f};
    acc[mi][1] = {0.0f, 0.0f, 0.0f, 0.0f};
  }

  const int col_base = nt * 32 + cg * 8;
  const int b_col_in_32 = (row & 3) * 8 + (row >> 2) * 2;
  const int sb_col0 = nt * 32 + b_col_in_32;
  const int stages_per_group = (GROUP_MODE == 2) ? max(1, group_k >> 6) : 1;

  if (s_begin < s_end) {
    N32Word br = w416_rsrc_b(b_ptr, 0x00800000u);
    const uint32_t b_lane = uint32_t(lane * 16);
    const uint32_t v_mask = make_nib_mask_vgpr_w416();
    N32Word bw0 = {0, 0, 0, 0}, bw1 = {0, 0, 0, 0}, dummy = {0, 0, 0, 0};
    auto sc0 = zero_b_scale_stage_buf_w416<ScaleT, GROUP_MODE>();
    auto sc1 = zero_b_scale_stage_buf_w416<ScaleT, GROUP_MODE>();

    w416_load_b<1>(bw0, dummy, b_lane, br, uint32_t(s_begin * n32 + nt) * 1024u);
    prefetch_stage_b_scales_w416<ScaleT, GROUP_MODE, 1>(
        sc0, sb_ptr, 0, stages_per_group, s_begin, n, sb_col0);

    auto wait_b_sc = [&](N32Word& b, W416BScaleStageBuf<ScaleT, GROUP_MODE>& sc) __attribute__((always_inline)) {
      if constexpr (GROUP_MODE == 0) {
        (void)sc;
        asm volatile("s_waitcnt vmcnt(0)" : "+v"(b) :: "memory");
      } else if constexpr (GROUP_MODE == 2) {
        asm volatile("s_waitcnt vmcnt(0)" : "+v"(b), "+v"(sc.g0_0) :: "memory");
      } else {
        asm volatile("s_waitcnt vmcnt(0)" : "+v"(b), "+v"(sc.g0_0), "+v"(sc.g1_0) :: "memory");
      }
    };
    wait_b_sc(bw0, sc0);

    auto step = [&](int s,
                    const N32Word& b_cur, N32Word& b_nxt,
                    const W416BScaleStageBuf<ScaleT, GROUP_MODE>& sc_cur,
                    W416BScaleStageBuf<ScaleT, GROUP_MODE>& sc_nxt) __attribute__((always_inline)) {
      F16x4 a0[M_TILES], a1[M_TILES], a2[M_TILES], a3[M_TILES];
#pragma unroll
      for (int mi = 0; mi < M_TILES; ++mi) {
        const int r_clamped = min(m_valid - 1, mi * 16 + row);
        const Out* ar_ptr = a_ptr + int64_t(m_start + r_clamped) * k + s * 64;
        async_global_load_8b_w416(a0[mi], ar_ptr + 0  + cg * 4);
        async_global_load_8b_w416(a1[mi], ar_ptr + 16 + cg * 4);
        async_global_load_8b_w416(a2[mi], ar_ptr + 32 + cg * 4);
        async_global_load_8b_w416(a3[mi], ar_ptr + 48 + cg * 4);
      }
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#pragma unroll
      for (int mi = 0; mi < M_TILES; ++mi) {
        asm volatile("" : "+v"(a0[mi]), "+v"(a1[mi]), "+v"(a2[mi]), "+v"(a3[mi]));
      }
      __builtin_amdgcn_sched_barrier(0);
      if (s + 1 < s_end) {
        w416_load_b<1>(b_nxt, dummy, b_lane, br, uint32_t((s + 1) * n32 + nt) * 1024u);
        prefetch_stage_b_scales_w416<ScaleT, GROUP_MODE, 1>(
            sc_nxt, sb_ptr, 0, stages_per_group, s + 1, n, sb_col0);
      }

      F16x4 be0, bo0, be1, bo1, be2, bo2, be3, bo3;
      unpack_w4_pair_for_subhalf_w416<IS_BF16, ScaleT, GROUP_MODE>(
          b_cur[0], b_cur[1], v_mask, sc_cur.g0_0, be0, bo0, be1, bo1);
      unpack_w4_pair_for_subhalf_w416<IS_BF16, ScaleT, GROUP_MODE>(
          b_cur[2], b_cur[3], v_mask, sc_cur.hi0(), be2, bo2, be3, bo3);

#pragma unroll
      for (int mi = 0; mi < M_TILES; ++mi) {
        acc[mi][0] = mmac_f16<IS_BF16>(a3[mi], be3, mmac_f16<IS_BF16>(a2[mi], be2, mmac_f16<IS_BF16>(a1[mi], be1, mmac_f16<IS_BF16>(a0[mi], be0, acc[mi][0]))));
        acc[mi][1] = mmac_f16<IS_BF16>(a3[mi], bo3, mmac_f16<IS_BF16>(a2[mi], bo2, mmac_f16<IS_BF16>(a1[mi], bo1, mmac_f16<IS_BF16>(a0[mi], bo0, acc[mi][1]))));
      }

      if (s + 1 < s_end) {
        wait_b_sc(b_nxt, sc_nxt);
        __builtin_amdgcn_sched_barrier(0);
      }
    };

#pragma unroll 1
    for (int s = s_begin; s < s_end; s += 2) {
      step(s, bw0, bw1, sc0, sc1);
      if (s + 1 < s_end) {
        step(s + 1, bw1, bw0, sc1, sc0);
      }
    }
  }

  F32x4 ch_se = {1.0f, 1.0f, 1.0f, 1.0f};
  F32x4 ch_so = {1.0f, 1.0f, 1.0f, 1.0f};
  if constexpr (GROUP_MODE == 0) {
    load_scale8_w416<ScaleT>(sb_ptr, col_base, ch_se, ch_so);
  }
  N32Word cr = w416_rsrc_c(c_ptr + int64_t(m_start) * n, uint32_t(m_valid) * uint32_t(n) * 2u);

#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
    if (mi > 0) w416_sync_cta();
    if (wave > 0) {
      float* dst = sk_lds + ((wave - 1) * 16 + row) * 32 + cg * 8;
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        dst[2 * z + 0] = acc[mi][0][z];
        dst[2 * z + 1] = acc[mi][1][z];
      }
    }
    w416_sync_cta();
    if (wave == 0) {
      const int r_out = mi * 16 + row;
      if (r_out < m_valid) {
        F32x4 ve = acc[mi][0];
        F32x4 vo = acc[mi][1];
#pragma unroll
        for (int w = 0; w < 3; ++w) {
          const float* src = sk_lds + (w * 16 + row) * 32 + cg * 8;
#pragma unroll
          for (int z = 0; z < 4; ++z) {
            ve[z] += src[2 * z + 0];
            vo[z] += src[2 * z + 1];
          }
        }
        if constexpr (GROUP_MODE == 0) {
          ve *= ch_se;
          vo *= ch_so;
        }
        N32Word out_vec = {
            pack_out_pair_w416<Out>(ve[0], vo[0]),
            pack_out_pair_w416<Out>(ve[1], vo[1]),
            pack_out_pair_w416<Out>(ve[2], vo[2]),
            pack_out_pair_w416<Out>(ve[3], vo[3])};
        const uint32_t c_voff = (uint32_t(r_out) * uint32_t(n) + uint32_t(col_base)) * 2u;
        asm volatile("buffer_store_dwordx4 %0, %1, %2, 0 offen slc\n"
                     : : "v"(out_vec), "v"(c_voff), "s"(cr) : "memory");
      }
    }
  }
}

template <typename Out, typename ScaleT, int GROUP_MODE>
__global__ __launch_bounds__(256, (std::is_same_v<ScaleT, float> ? 4 : 5))
void masked_splitk4_w416_kernel(
    const Out* __restrict__ a_ptr,
    const N32Word* __restrict__ b_ptr,
    const void* __restrict__ sb_ptr,
    Out* __restrict__ c_ptr,
    const void* __restrict__ counts,
    int wide,
    int capacity,
    int experts,
    int n,
    int k,
    int group_k) {
  extern __shared__ float sk_lds[];  // 3 * 16 * 64 * 4 = 12288 bytes (5 CTAs/CU = 60 KB LDS)
  const int tid = int(threadIdx.x);
  const int lane = tid & 63;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int row = lane & 15;
  const int cg = lane >> 4;
  const int b_col_in_32 = (row & 3) * 8 + (row >> 2) * 2;
  const int n32 = n >> 5;
  const int n64 = n >> 6;
  const int stages = k >> 6;
  const int s_per_wave = stages >> 2;
  const int s_begin = wave * s_per_wave;
  const int s_end = (wave == 3) ? stages : (s_begin + s_per_wave);

  int lf = 0, ll = 0, cum = 0;
  const int total_m_tiles = decode_count_tiles_w416<16, 4, 1>(
      counts, wide, capacity, experts, lane, lf, ll, cum);
  const int total_tasks = total_m_tiles * n64;
  if (total_tasks <= 0) return;

  const int num_groups = (GROUP_MODE == 0) ? 1 : (k / group_k);
  const int stages_per_group = (GROUP_MODE == 2) ? max(1, group_k >> 6) : 1;
  const uint32_t v_mask = make_nib_mask_vgpr_w416();

  int iter = 0;
  for (int task = int(blockIdx.x); task < total_tasks; task += int(gridDim.x), ++iter) {
    if (iter > 0) w416_sync_cta();
    const int tile = task / n64;
    const int nb64 = task - tile * n64;
    const int nt = nb64 * 2;
    int expert = 0, first_row = 0, live = 0, m_off = 0;
    decode_resolve_tile_w416<16, 4, 1>(
        counts, wide, capacity, experts, lane, lf, ll, cum, tile, expert, first_row, live, m_off);
    const int m_valid = min(16, live - m_off);
    if (m_valid <= 0) continue;

    const int m_start = first_row + m_off;
    const int col_base0 = nt * 32 + cg * 8;
    const int col_base1 = col_base0 + 32;
    const int sb_col0 = nt * 32 + b_col_in_32;
    const int64_t e_scale_base = int64_t(expert) * num_groups * n;
    const N32Word* be = b_ptr + int64_t(expert) * stages * n32 * 64;

    F32x4 ve0 = {0, 0, 0, 0}, vo0 = {0, 0, 0, 0};
    F32x4 ve1 = {0, 0, 0, 0}, vo1 = {0, 0, 0, 0};
    const int r_clamped = min(m_valid - 1, row);
    const Out* ar_base = a_ptr + int64_t(m_start + r_clamped) * k;

    if (s_begin < s_end) {
      N32Word br = w416_rsrc_b(be, 0x00800000u);
      const uint32_t b_lane = uint32_t(lane * 16);
      w416_run_3stage_wave_k_loop<Out, ScaleT, GROUP_MODE, 2>(
          s_begin, s_end, n32, nt, n, stages_per_group, e_scale_base, sb_ptr, sb_col0,
          ar_base, cg, b_lane, br, v_mask, ve0, vo0, ve1, vo1);
    }

    if (wave > 0) {
      float* dst0 = sk_lds + ((wave - 1) * 16 + row) * 64 + cg * 8;
      float* dst1 = dst0 + 32;
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        dst0[2 * z + 0] = ve0[z];
        dst0[2 * z + 1] = vo0[z];
        dst1[2 * z + 0] = ve1[z];
        dst1[2 * z + 1] = vo1[z];
      }
    }
    w416_sync_cta();
    if (wave == 0 && row < m_valid) {
#pragma unroll
      for (int w = 0; w < 3; ++w) {
        const float* src0 = sk_lds + (w * 16 + row) * 64 + cg * 8;
        const float* src1 = src0 + 32;
#pragma unroll
        for (int z = 0; z < 4; ++z) {
          ve0[z] += src0[2 * z + 0];
          vo0[z] += src0[2 * z + 1];
          ve1[z] += src1[2 * z + 0];
          vo1[z] += src1[2 * z + 1];
        }
      }
      if constexpr (GROUP_MODE == 0) {
        F32x4 ch_se0, ch_so0, ch_se1, ch_so1;
        load_scale8_w416<ScaleT>(sb_ptr, int64_t(expert) * n + col_base0, ch_se0, ch_so0);
        load_scale8_w416<ScaleT>(sb_ptr, int64_t(expert) * n + col_base1, ch_se1, ch_so1);
        ve0 *= ch_se0; vo0 *= ch_so0;
        ve1 *= ch_se1; vo1 *= ch_so1;
      }
      N32Word out_vec0 = {
          pack_out_pair_w416<Out>(ve0[0], vo0[0]),
          pack_out_pair_w416<Out>(ve0[1], vo0[1]),
          pack_out_pair_w416<Out>(ve0[2], vo0[2]),
          pack_out_pair_w416<Out>(ve0[3], vo0[3])};
      N32Word out_vec1 = {
          pack_out_pair_w416<Out>(ve1[0], vo1[0]),
          pack_out_pair_w416<Out>(ve1[1], vo1[1]),
          pack_out_pair_w416<Out>(ve1[2], vo1[2]),
          pack_out_pair_w416<Out>(ve1[3], vo1[3])};
      N32Word cr = w416_rsrc_c(c_ptr + int64_t(m_start) * n, uint32_t(m_valid) * uint32_t(n) * 2u);
      const uint32_t c_voff0 = (uint32_t(row) * uint32_t(n) + uint32_t(col_base0)) * 2u;
      const uint32_t c_voff1 = c_voff0 + 64u;
      asm volatile("buffer_store_dwordx4 %0, %1, %2, 0 offen slc\n\t"
                   "buffer_store_dwordx4 %3, %4, %2, 0 offen slc\n"
                   : : "v"(out_vec0), "v"(c_voff0), "s"(cr),
                       "v"(out_vec1), "v"(c_voff1)
                   : "memory");
    }
  }
}

// ============================================================================
// 6. Indexed MoE Double-Buffered Global-to-LDS DMA Slider (block_size=16..128)
// ============================================================================
template <typename Out, typename ScaleT, int GROUP_MODE, int M_TILES>
__global__ __launch_bounds__(256, M_TILES == 8 ? 2 : (M_TILES == 1 ? 4 : 3))
void kernel_indexed_slider_w416(
    const Out* __restrict__ a_ptr,
    const N32Word* __restrict__ b_ptr,
    const void* __restrict__ sb_ptr,
    Out* __restrict__ c_ptr,
    const int* __restrict__ sorted,
    const int* __restrict__ expert_ids,
    const int* __restrict__ num_padded_ptr,
    int rows,
    int experts,
    int n,
    int k,
    int group_k,
    int top_k,
    int block_rows,
    int sorted_capacity,
    int total_blocks) {
  extern __shared__ uint8_t smem[];
  constexpr bool IS_BF16 = std::is_same_v<Out, hip_bfloat16>;
  constexpr int BM = M_TILES * 16;
  constexpr int BUF_BYTES = M_TILES * 2048;

  const int padded = min(sorted_capacity, *num_padded_ptr);
  const int active_blocks = min(total_blocks, (padded + block_rows - 1) / block_rows);
  if (active_blocks <= 0) return;

  const int n_blocks = (n + 255) >> 8;
  const int total_tasks = active_blocks * n_blocks;
  const int tid = int(threadIdx.x);
  const int lane = tid & 63;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int row = lane & 15;
  const int cg = lane >> 4;
  const uint32_t lds_base = uint32_t(reinterpret_cast<uintptr_t>(smem));

  const int k_bytes = k * 2;
  const int limit = rows * top_k;
  N32Word ar = w416_rsrc_a(a_ptr, k_bytes, uint32_t(rows) * uint32_t(k_bytes));

  const int n32 = n >> 5;
  const int stages = k >> 6;
  const uint32_t b_lane = uint32_t(lane * 16);
  const int num_groups = (GROUP_MODE == 0) ? 1 : (k / group_k);
  const int stages_per_group = (GROUP_MODE == 2) ? max(1, group_k >> 6) : 1;

  int iter = 0;
  for (int task = int(blockIdx.x); task < total_tasks; task += int(gridDim.x), ++iter) {
    if (iter > 0) w416_sync_cta();
    const int blk = task / n_blocks;
    const int bx = task - blk * n_blocks;
    const int expert = expert_ids[blk];
    if (expert < 0 || expert >= experts) continue;

    const int first = blk * block_rows;
    const int live = min(BM, max(0, padded - first));
    if (live <= 0) continue;

    uint32_t av0 = 0, av1 = 0, av2 = 0, av3 = 0;
    {
      const int rq0 = tid >> 3;
      int src0 = 0;
      if (rq0 < live) {
        int d0 = sorted[first + rq0];
        if (d0 >= 0 && d0 < limit) src0 = d0 / top_k;
      }
      av0 = uint32_t(src0) * uint32_t(k_bytes) + uint32_t(((tid & 7) ^ (rq0 & 7)) * 16);
      if constexpr (M_TILES >= 4) {
        const int rq1 = rq0 + 32;
        int src1 = 0;
        if (rq1 < live) {
          int d1 = sorted[first + rq1];
          if (d1 >= 0 && d1 < limit) src1 = d1 / top_k;
        }
        av1 = uint32_t(src1) * uint32_t(k_bytes) + uint32_t(((tid & 7) ^ (rq1 & 7)) * 16);
      }
      if constexpr (M_TILES >= 8) {
        const int rq2 = rq0 + 64;
        const int rq3 = rq0 + 96;
        int src2 = 0, src3 = 0;
        if (rq2 < live) {
          int d2 = sorted[first + rq2];
          if (d2 >= 0 && d2 < limit) src2 = d2 / top_k;
        }
        if (rq3 < live) {
          int d3 = sorted[first + rq3];
          if (d3 >= 0 && d3 < limit) src3 = d3 / top_k;
        }
        av2 = uint32_t(src2) * uint32_t(k_bytes) + uint32_t(((tid & 7) ^ (rq2 & 7)) * 16);
        av3 = uint32_t(src3) * uint32_t(k_bytes) + uint32_t(((tid & 7) ^ (rq3 & 7)) * 16);
      }
    }

    const N32Word* be = b_ptr + int64_t(expert) * stages * n32 * 64;
    N32Word br = w416_rsrc_b(be, 0u);
    const int raw_nt = bx * 8 + wave * 2;
    const int safe_nt = min(raw_nt, max(0, n32 - 2));
    const uint32_t b_n_base = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(safe_nt * 1024)));
    const uint32_t b_k_stride = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(n32 * 1024)));
    const int64_t e_scale_base = int64_t(expert) * num_groups * n;

    F32x4 acc[M_TILES][4];
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = {0, 0, 0, 0};
    }
    w416_run_k_loop<Out, ScaleT, GROUP_MODE, 4, M_TILES, 2>(
        stages, stages_per_group, n, safe_nt, e_scale_base, sb_ptr,
        lds_base, wave, row, cg, av0, av1, av2, av3, ar, b_lane, br,
        b_n_base, b_k_stride, acc);

#pragma unroll
    for (int ng = 0; ng < 2; ++ng) {
      const int nt = raw_nt + ng;
      if (nt < n32) {
        const int col_base = nt * 32 + cg * 8;
        F32x4 ch_se = {1, 1, 1, 1}, ch_so = {1, 1, 1, 1};
        if constexpr (GROUP_MODE == 0) {
          load_scale8_w416<ScaleT>(sb_ptr, int64_t(expert) * n + col_base, ch_se, ch_so);
        }
#pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
          const int r_out = mi * 16 + row;
          if (r_out < live) {
            const int dst_tok = sorted[first + r_out];
            if (dst_tok >= 0 && dst_tok < limit) {
              F32x4 ve = acc[mi][ng * 2 + 0];
              F32x4 vo = acc[mi][ng * 2 + 1];
              if constexpr (GROUP_MODE == 0) {
                ve *= ch_se;
                vo *= ch_so;
              }
              N32Word out_vec = {
                  pack_out_pair_w416<Out>(ve[0], vo[0]),
                  pack_out_pair_w416<Out>(ve[1], vo[1]),
                  pack_out_pair_w416<Out>(ve[2], vo[2]),
                  pack_out_pair_w416<Out>(ve[3], vo[3])};
              *reinterpret_cast<N32Word*>(c_ptr + int64_t(dst_tok) * n + col_base) = out_vec;
            }
          }
        }
      }
    }
  }
}

// ============================================================================
// 7. General Routed Fallback Kernel (handles arbitrary block_rows & N%32==0)
// ============================================================================
template <typename Out, typename ScaleT, int GROUP_MODE, bool INDEXED>
__global__ __launch_bounds__(256)
void w416_routed_fallback(
    const Out* __restrict__ a_ptr,
    const N32Word* __restrict__ b_ptr,
    const void* __restrict__ sb_ptr,
    Out* __restrict__ c_ptr,
    const void* __restrict__ layout,
    int wide,
    const int* __restrict__ sorted,
    const int* __restrict__ expert_ids,
    const int* __restrict__ num_padded_ptr,
    int rows,
    int experts,
    int n,
    int k,
    int group_k,
    int top_k,
    int block_rows,
    int sorted_capacity,
    int routing_mode) {
  constexpr bool IS_BF16 = std::is_same_v<Out, hip_bfloat16>;
  const int tid = int(threadIdx.x);
  const int lane = tid & 63;
  const int wave = tid >> 6;
  const int row = lane & 15;
  const int cg = lane >> 4;
  const int n32 = n >> 5;
  const int nt = int(blockIdx.x) * 4 + wave;
  if (nt >= n32) return;

  int expert = int(blockIdx.z);
  int64_t first = 0, live = rows;
  if constexpr (INDEXED) {
    const int padded = min(sorted_capacity, *num_padded_ptr);
    first = int64_t(blockIdx.y) * block_rows;
    live = min(int64_t(block_rows), int64_t(padded) - first);
    if (live <= 0) return;
    expert = expert_ids[blockIdx.y];
    if (expert < 0 || expert >= experts) return;
  } else {
    if (routing_mode == 1) {
      const int cap = rows / experts;
      first = int64_t(expert) * cap;
      live = max(int64_t{0}, min(int64_t(cap), read_layout_w416(layout, expert, wide)));
    } else if (routing_mode == 2) {
      int64_t s64 = max(int64_t{0}, min(int64_t(rows), read_layout_w416(layout, expert, wide)));
      int64_t e64 = max(s64, min(int64_t(rows), read_layout_w416(layout, expert + 1, wide)));
      first = s64;
      live = e64 - s64;
    }
  }
  if (live <= 0) return;

  const int stages = k >> 6;
  const int col_base = nt * 32 + cg * 8;
  const int num_groups = (GROUP_MODE == 0) ? 1 : (k / group_k);
  const int stages_per_group = (GROUP_MODE == 2) ? max(1, group_k >> 6) : 1;
  const int64_t e_scale_base = int64_t(expert) * num_groups * n;
  const N32Word* be = b_ptr + int64_t(expert) * stages * n32 * 64;
  const int64_t step_m = INDEXED ? 16 : int64_t(gridDim.y) * 16;

  for (int64_t m0 = INDEXED ? 0 : int64_t(blockIdx.y) * 16; m0 < live; m0 += step_m) {
    int64_t out_row = first + m0 + row;
    bool valid = (m0 + row) < live;
    if constexpr (INDEXED) {
      out_row = valid ? sorted[out_row] : -1;
      valid = (out_row >= 0 && out_row < int64_t(rows) * top_k);
    }
    const int64_t in_row = valid ? (INDEXED ? (out_row / top_k) : out_row) : 0;
    const Out* ar_base = a_ptr + in_row * k;

    F32x4 ve = {0, 0, 0, 0}, vo = {0, 0, 0, 0};
    for (int s = 0; s < stages; ++s) {
      const N32Word bw = be[(int64_t(s) * n32 + nt) * 64 + lane];
      F16x4 be0, bo0, be1, bo1, be2, bo2, be3, bo3;
      unpack_w4_substep<IS_BF16>(bw[0], be0, bo0);
      unpack_w4_substep<IS_BF16>(bw[1], be1, bo1);
      unpack_w4_substep<IS_BF16>(bw[2], be2, bo2);
      unpack_w4_substep<IS_BF16>(bw[3], be3, bo3);

      F16x4 a0 = {0, 0, 0, 0}, a1 = {0, 0, 0, 0}, a2 = {0, 0, 0, 0}, a3 = {0, 0, 0, 0};
      if (valid) {
        __builtin_memcpy(&a0, ar_base + s * 64 + 0  + cg * 4, 8);
        __builtin_memcpy(&a1, ar_base + s * 64 + 16 + cg * 4, 8);
        __builtin_memcpy(&a2, ar_base + s * 64 + 32 + cg * 4, 8);
        __builtin_memcpy(&a3, ar_base + s * 64 + 48 + cg * 4, 8);
      }

      if constexpr (GROUP_MODE == 0) {
        ve = mmac_f16<IS_BF16>(a3, be3, mmac_f16<IS_BF16>(a2, be2, mmac_f16<IS_BF16>(a1, be1, mmac_f16<IS_BF16>(a0, be0, ve))));
        vo = mmac_f16<IS_BF16>(a3, bo3, mmac_f16<IS_BF16>(a2, bo2, mmac_f16<IS_BF16>(a1, bo1, mmac_f16<IS_BF16>(a0, bo0, vo))));
      } else if constexpr (GROUP_MODE == 1) {
        F32x4 se0, so0, se1, so1;
        load_scale8_w416<ScaleT>(sb_ptr, e_scale_base + int64_t(2 * s) * n + col_base, se0, so0);
        load_scale8_w416<ScaleT>(sb_ptr, e_scale_base + int64_t(2 * s + 1) * n + col_base, se1, so1);
        F32x4 pe0 = mmac_f16<IS_BF16>(a1, be1, mmac_f16<IS_BF16>(a0, be0, F32x4{}));
        F32x4 po0 = mmac_f16<IS_BF16>(a1, bo1, mmac_f16<IS_BF16>(a0, bo0, F32x4{}));
        F32x4 pe1 = mmac_f16<IS_BF16>(a3, be3, mmac_f16<IS_BF16>(a2, be2, F32x4{}));
        F32x4 po1 = mmac_f16<IS_BF16>(a3, bo3, mmac_f16<IS_BF16>(a2, bo2, F32x4{}));
        ve += pe0 * se0 + pe1 * se1;
        vo += po0 * so0 + po1 * so1;
      } else {
        F32x4 se0, so0;
        load_scale8_w416<ScaleT>(sb_ptr, e_scale_base + int64_t(s / stages_per_group) * n + col_base, se0, so0);
        F32x4 pe = mmac_f16<IS_BF16>(a3, be3, mmac_f16<IS_BF16>(a2, be2, mmac_f16<IS_BF16>(a1, be1, mmac_f16<IS_BF16>(a0, be0, F32x4{}))));
        F32x4 po = mmac_f16<IS_BF16>(a3, bo3, mmac_f16<IS_BF16>(a2, bo2, mmac_f16<IS_BF16>(a1, bo1, mmac_f16<IS_BF16>(a0, bo0, F32x4{}))));
        ve += pe * se0;
        vo += po * so0;
      }
    }

    if (valid) {
      if constexpr (GROUP_MODE == 0) {
        F32x4 ch_se, ch_so;
        load_scale8_w416<ScaleT>(sb_ptr, int64_t(expert) * n + col_base, ch_se, ch_so);
        ve *= ch_se;
        vo *= ch_so;
      }
      N32Word out_vec = {
          pack_out_pair_w416<Out>(ve[0], vo[0]),
          pack_out_pair_w416<Out>(ve[1], vo[1]),
          pack_out_pair_w416<Out>(ve[2], vo[2]),
          pack_out_pair_w416<Out>(ve[3], vo[3])};
      *reinterpret_cast<N32Word*>(c_ptr + out_row * n + col_base) = out_vec;
    }
  }
}

// ============================================================================
// 8. Unified Schedule & Mode Dispatcher
// ============================================================================
template <typename Out, typename ScaleT, int GROUP_MODE, int LAY_MODE>
int launch_mode_w416(
    const Out* input, const N32Word* weight, const void* sw, Out* output,
    const void* layout, int wide, int rows_or_cap, int experts, int n, int k, int group_k,
    int sched_id, int blocks_hint, hipStream_t stream) {
  const bool can_bn128 = (n % 128 == 0) && (k % 64 == 0);
  const bool can_bn256 = (n % 256 == 0) && (k % 64 == 0);
  const bool can_bn512 = (n % 512 == 0) && (k % 64 == 0);

  if (!can_bn128) return hipErrorInvalidValue;

  const int n_blocks2 = n >> 7;
  const int n_blocks4 = n >> 8;
  const int n_blocks8 = n >> 9;
  const int m_tile_128 = (LAY_MODE == 2)
      ? (experts + ((rows_or_cap + 127) >> 7))
      : (experts * ((rows_or_cap + 127) >> 7));

  const int default_grid2 = blocks_hint > 0 ? blocks_hint : min(m_tile_128 * max(1, n_blocks2) * 8, 4 * kDefaultW4A16CUs);
  const int default_grid1 = blocks_hint > 0 ? blocks_hint : min(m_tile_128 * max(1, n_blocks4) * 8, 4 * kDefaultW4A16CUs);
  const int default_grid4 = blocks_hint > 0 ? blocks_hint : min(m_tile_128 * max(1, n_blocks4) * 8, 3 * kDefaultW4A16CUs);
  const int bm64_grid     = blocks_hint > 0 ? blocks_hint : min(m_tile_128 * max(1, n_blocks4) * 2, 3 * kDefaultW4A16CUs);
  const int bm128_grid    = blocks_hint > 0 ? blocks_hint : min(m_tile_128 * max(1, n_blocks4),     2 * kDefaultW4A16CUs);

  int eff = sched_id;
  if (!can_bn512 && (eff == 14 || eff == 15 || eff == 17 || eff == 23)) eff = 12;
  if (!can_bn256 && eff != 6 && eff != 7 && eff != 8) eff = 7;
  if (eff == 20 || eff == 22) eff = 19;
  if (eff == 21) eff = 16;

  if constexpr (LAY_MODE == 0) {
    if (eff == 4 || eff == 5) eff = (rows_or_cap <= 64 && (k % 256 == 0)) ? 6 : 16;
    if (eff == 6 && (rows_or_cap > 64 || (k % 256 != 0))) eff = 7;
  } else {
    if (eff == 5 || eff == 6) eff = 3;
  }

  switch (eff) {
    case 1:
      kernel_wave_bm16_w416<Out, ScaleT, GROUP_MODE, 2, LAY_MODE>
          <<<dim3(default_grid1), dim3(256), 0, stream>>>(
              input, weight, sw, output, layout, wide, rows_or_cap, experts, n, k, group_k);
      return hipGetLastError();
    case 2:
      kernel_slider_small_w416<Out, ScaleT, GROUP_MODE, 2, 5, 2, LAY_MODE>
          <<<dim3(default_grid4), dim3(256), 8192, stream>>>(
              input, weight, sw, output, layout, wide, rows_or_cap, experts, n, k, group_k, 0x00800000u);
      return hipGetLastError();
    case 3:
      kernel_slider_small_w416<Out, ScaleT, GROUP_MODE, 4, 6, 2, LAY_MODE>
          <<<dim3(bm64_grid), dim3(256), 16384, stream>>>(
              input, weight, sw, output, layout, wide, rows_or_cap, experts, n, k, group_k, 0x00800000u);
      return hipGetLastError();
    case 4:
      kernel_slider_adapt_w416<Out, ScaleT, GROUP_MODE, LAY_MODE>
          <<<dim3(bm64_grid), dim3(256), 16384, stream>>>(
              input, weight, sw, output, layout, wide, rows_or_cap, experts, n, k, group_k);
      return hipGetLastError();
    case 6:
      if constexpr (LAY_MODE == 0) {
        const int n32 = n >> 5;
        if (rows_or_cap <= 16) {
          dense_splitk4_w416_kernel<Out, ScaleT, GROUP_MODE, 1>
              <<<dim3(n32 * ((rows_or_cap + 15) >> 4)), dim3(256), 6144, stream>>>(
                  input, weight, sw, output, rows_or_cap, n, k, group_k);
        } else if (rows_or_cap <= 32) {
          dense_splitk4_w416_kernel<Out, ScaleT, GROUP_MODE, 2>
              <<<dim3(n32 * ((rows_or_cap + 31) >> 5)), dim3(256), 6144, stream>>>(
                  input, weight, sw, output, rows_or_cap, n, k, group_k);
        } else {
          dense_splitk4_w416_kernel<Out, ScaleT, GROUP_MODE, 4>
              <<<dim3(n32 * ((rows_or_cap + 63) >> 6)), dim3(256), 6144, stream>>>(
                  input, weight, sw, output, rows_or_cap, n, k, group_k);
        }
        return hipGetLastError();
      }
      break;
    case 7:
      kernel_wave_bm16_w416<Out, ScaleT, GROUP_MODE, 1, LAY_MODE>
          <<<dim3(default_grid2), dim3(256), 0, stream>>>(
              input, weight, sw, output, layout, wide, rows_or_cap, experts, n, k, group_k);
      return hipGetLastError();
    case 8:
      kernel_slider_small_w416<Out, ScaleT, GROUP_MODE, 2, 5, 1, LAY_MODE>
          <<<dim3(default_grid2), dim3(256), 8192, stream>>>(
              input, weight, sw, output, layout, wide, rows_or_cap, experts, n, k, group_k, 0x00800000u);
      return hipGetLastError();
    case 10:
      if (m_tile_128 > 0 && n_blocks4 > 0) {
        kernel_bm128_w416<Out, ScaleT, GROUP_MODE, 4, false, LAY_MODE>
            <<<dim3(m_tile_128 * n_blocks4), dim3(256), 32768, stream>>>(
                input, weight, sw, output, layout, wide, rows_or_cap, experts, n, k, group_k, 0x0u);
      }
      return hipGetLastError();
    case 11:
      if (m_tile_128 > 0 && n_blocks4 > 0) {
        kernel_bm128_w416<Out, ScaleT, GROUP_MODE, 4, true, LAY_MODE>
            <<<dim3(m_tile_128 * n_blocks4), dim3(256), 32768, stream>>>(
                input, weight, sw, output, layout, wide, rows_or_cap, experts, n, k, group_k, 0x0u);
      }
      return hipGetLastError();
    case 12:
    case 13:
    case 19:
      if (m_tile_128 > 0 && n_blocks4 > 0) {
        const int gn = (eff == 19) ? 4 : 2;
        const uint32_t bf = (eff == 13) ? 0x00800000u : 0x0u;
        kernel_bm128_swizzled_w416<Out, ScaleT, GROUP_MODE, 4, LAY_MODE>
            <<<dim3(m_tile_128 * n_blocks4), dim3(256), 32768, stream>>>(
                input, weight, sw, output, layout, wide, rows_or_cap, experts, n, k, group_k, gn, bf);
      }
      return hipGetLastError();
    case 14:
    case 15:
      if (m_tile_128 > 0 && n_blocks8 > 0) {
        const uint32_t bf = (eff == 14) ? 0x00800000u : 0x0u;
        kernel_bm128_w416<Out, ScaleT, GROUP_MODE, 8, true, LAY_MODE>
            <<<dim3(m_tile_128 * n_blocks8), dim3(512), 32768, stream>>>(
                input, weight, sw, output, layout, wide, rows_or_cap, experts, n, k, group_k, bf);
      }
      return hipGetLastError();
    case 16:
      kernel_slider_bm128_w416<Out, ScaleT, GROUP_MODE, 4, LAY_MODE>
          <<<dim3(bm128_grid), dim3(256), 32768, stream>>>(
              input, weight, sw, output, layout, wide, rows_or_cap, experts, n, k, group_k, 2, 0x0u);
      return hipGetLastError();
    case 17:
      kernel_slider_bm128_w416<Out, ScaleT, GROUP_MODE, 8, LAY_MODE>
          <<<dim3(bm128_grid), dim3(512), 32768, stream>>>(
              input, weight, sw, output, layout, wide, rows_or_cap, experts, n, k, group_k, 2, 0x0u);
      return hipGetLastError();
    case 23:
      if (m_tile_128 > 0 && n_blocks8 > 0) {
        kernel_bm128_w416<Out, ScaleT, GROUP_MODE, 8, false, LAY_MODE>
            <<<dim3(m_tile_128 * n_blocks8), dim3(512), 32768, stream>>>(
                input, weight, sw, output, layout, wide, rows_or_cap, experts, n, k, group_k, 0x0u);
      }
      return hipGetLastError();
    default:
      break;
  }
  return hipErrorInvalidValue;
}

template <typename Out, typename ScaleT, int GROUP_MODE>
int dispatch_w416_group(
    const Out* input, const N32Word* weight, const void* sw, Out* output,
    const void* layout, int wide, const int* sorted, const int* ids, const int* padded,
    int rows, int experts, int n, int k, int group_k, int mode, int blocks,
    int top_k, int block_rows, int sorted_capacity, hipStream_t stream) {
  const int routing_mode = mode & 0xF;
  const int sched_id = (mode >> 4) & 0xFF;

  if (routing_mode == 1 && (n % 128 == 0) && (k % 64 == 0)) {
    const int capacity = rows / experts;
    if (capacity <= 0) return hipSuccess;
    if (sched_id == 5 && (k % 256 == 0)) {
      const int max_sk4_tasks = experts * (n >> 6) * ((capacity + 15) >> 4);
      const int grid_x = blocks > 1 ? blocks : min(max_sk4_tasks, 16 * kDefaultW4A16CUs);
      masked_splitk4_w416_kernel<Out, ScaleT, GROUP_MODE>
          <<<dim3(max(1, grid_x)), dim3(256), 12288, stream>>>(
              input, weight, sw, output, layout, wide, capacity, experts, n, k, group_k);
      return hipGetLastError();
    }
    const int eff = (sched_id == 5) ? 7 : sched_id;
    if (eff != 0) {
      return launch_mode_w416<Out, ScaleT, GROUP_MODE, 1>(
          input, weight, sw, output, layout, wide, capacity, experts, n, k, group_k, eff, blocks, stream);
    }
    const int auto_sched = (capacity <= 16) ? 7 : (capacity <= 32 ? 2 : 4);
    const int target_grid = (auto_sched == 4) ? (3 * kDefaultW4A16CUs) : (4 * kDefaultW4A16CUs);
    const int max_tasks = experts * ((n + 127) >> 7) * ((capacity + 15) >> 4);
    return launch_mode_w416<Out, ScaleT, GROUP_MODE, 1>(
        input, weight, sw, output, layout, wide, capacity, experts, n, k, group_k, auto_sched, max(1, min(target_grid, max_tasks)), stream);
  }

  if (routing_mode == 2 && (n % 128 == 0) && (k % 64 == 0)) {
    if (rows <= 0) return hipSuccess;
    if (sched_id != 0) {
      return launch_mode_w416<Out, ScaleT, GROUP_MODE, 2>(
          input, weight, sw, output, layout, wide, rows, experts, n, k, group_k, sched_id, blocks, stream);
    }
    const int auto_sched = (n % 256 == 0) ? 11 : 7;
    return launch_mode_w416<Out, ScaleT, GROUP_MODE, 2>(
        input, weight, sw, output, layout, wide, rows, experts, n, k, group_k, auto_sched, 0, stream);
  }

  if (routing_mode == 0 && (n % 128 == 0) && (k % 64 == 0)) {
    if (rows <= 0) return hipSuccess;
    if (sched_id != 0) {
      return launch_mode_w416<Out, ScaleT, GROUP_MODE, 0>(
          input, weight, sw, output, nullptr, 0, rows, 1, n, k, group_k, sched_id, blocks, stream);
    }
    const int auto_sched = (rows <= 64 && (k % 256 == 0)) ? 6 : ((n % 256 == 0) ? 11 : 7);
    return launch_mode_w416<Out, ScaleT, GROUP_MODE, 0>(
        input, weight, sw, output, nullptr, 0, rows, 1, n, k, group_k, auto_sched, 3 * kDefaultW4A16CUs, stream);
  }

  if (routing_mode == 3 && (sched_id == 30 || sched_id == 0) && (k % 64 == 0) && (n % 256 == 0) &&
      (block_rows == 16 || block_rows == 32 || block_rows == 64 || block_rows == 128)) {
    const int persistent_hint = (mode >> 12) & 0xFFFF;
    const int grid_x = max(1, min(blocks * (n >> 8),
                                  persistent_hint > 0 ? persistent_hint : (3 * kDefaultW4A16CUs)));
    if (block_rows == 16) {
      kernel_indexed_slider_w416<Out, ScaleT, GROUP_MODE, 1><<<dim3(grid_x), dim3(256), 4096, stream>>>(
          input, weight, sw, output, sorted, ids, padded, rows, experts, n, k, group_k, top_k, 16, sorted_capacity, blocks);
    } else if (block_rows == 32) {
      kernel_indexed_slider_w416<Out, ScaleT, GROUP_MODE, 2><<<dim3(grid_x), dim3(256), 8192, stream>>>(
          input, weight, sw, output, sorted, ids, padded, rows, experts, n, k, group_k, top_k, 32, sorted_capacity, blocks);
    } else if (block_rows == 64) {
      kernel_indexed_slider_w416<Out, ScaleT, GROUP_MODE, 4><<<dim3(grid_x), dim3(256), 16384, stream>>>(
          input, weight, sw, output, sorted, ids, padded, rows, experts, n, k, group_k, top_k, 64, sorted_capacity, blocks);
    } else {
      kernel_indexed_slider_w416<Out, ScaleT, GROUP_MODE, 8><<<dim3(grid_x), dim3(256), 32768, stream>>>(
          input, weight, sw, output, sorted, ids, padded, rows, experts, n, k, group_k, top_k, 128, sorted_capacity, blocks);
    }
    return hipGetLastError();
  }

  auto fallback = (routing_mode == 3)
      ? w416_routed_fallback<Out, ScaleT, GROUP_MODE, true>
      : w416_routed_fallback<Out, ScaleT, GROUP_MODE, false>;
  fallback<<<dim3((n + 127) / 128, max(1, blocks), routing_mode == 3 ? 1 : experts), dim3(256), 0, stream>>>(
      input, weight, sw, output, layout, wide, sorted, ids, padded, rows, experts, n, k, group_k,
      top_k, block_rows, sorted_capacity, routing_mode);
  return hipGetLastError();
}

template <typename Out, typename ScaleT>
int dispatch_w416_scale(
    const Out* input, const N32Word* weight, const void* sw, Out* output,
    const void* layout, int wide, const int* sorted, const int* ids, const int* padded,
    int rows, int experts, int n, int k, int group_k, int mode, int blocks,
    int top_k, int block_rows, int sorted_capacity, hipStream_t stream) {
  if (group_k <= 0 || group_k >= k) {
    return dispatch_w416_group<Out, ScaleT, 0>(
        input, weight, sw, output, layout, wide, sorted, ids, padded,
        rows, experts, n, k, k, mode, blocks, top_k, block_rows, sorted_capacity, stream);
  }
  if (group_k == 32) {
    return dispatch_w416_group<Out, ScaleT, 1>(
        input, weight, sw, output, layout, wide, sorted, ids, padded,
        rows, experts, n, k, 32, mode, blocks, top_k, block_rows, sorted_capacity, stream);
  }
  if (group_k % 64 == 0) {
    return dispatch_w416_group<Out, ScaleT, 2>(
        input, weight, sw, output, layout, wide, sorted, ids, padded,
        rows, experts, n, k, group_k, mode, blocks, top_k, block_rows, sorted_capacity, stream);
  }
  return hipErrorInvalidValue;
}

template <typename Out>
int dispatch_w416_out(
    const Out* input, const N32Word* weight, const void* sw, Out* output,
    const void* layout, int wide, const int* sorted, const int* ids, const int* padded,
    int rows, int experts, int n, int k, int group_k, int scale_code, int mode, int blocks,
    int top_k, int block_rows, int sorted_capacity, hipStream_t stream) {
  if (scale_code == 0) {
    return dispatch_w416_scale<Out, float>(
        input, weight, sw, output, layout, wide, sorted, ids, padded,
        rows, experts, n, k, group_k, mode, blocks, top_k, block_rows, sorted_capacity, stream);
  }
  return dispatch_w416_scale<Out, Out>(
      input, weight, sw, output, layout, wide, sorted, ids, padded,
      rows, experts, n, k, group_k, mode, blocks, top_k, block_rows, sorted_capacity, stream);
}

}  // namespace humming::hip

extern "C" int humming_pack_w4a16_n32(
    const void* src, void* dst, int e, int n, int k, hipStream_t stream) {
  using namespace humming::hip;
  if (e <= 0 || n <= 0 || k <= 0) return hipSuccess;
  auto s16 = static_cast<const uint16_t*>(src);
  auto d_ptr = static_cast<N32Word*>(dst);
  for (int e_off = 0; e_off < e; e_off += 32768) {
    const int chunk_e = min(32768, e - e_off);
    pack_w4a16_n32_kernel<<<dim3(n / 32, k / 64, chunk_e), dim3(64), 0, stream>>>(
        s16, d_ptr, n, k, e_off);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;
  }
  return hipSuccess;
}

extern "C" int humming_gemm_w4a16_n32(
    const void* a, const void* w, const void* sw, void* o,
    const void* counts, const int* sorted, const int* ids, const int* padded,
    int rows, int e, int n, int k, int group_k, int scale_code, int mode, int blocks,
    int top_k, int block_rows, int sorted_capacity, int fp16, int wide, hipStream_t stream) {
  using namespace humming::hip;
  auto wi = static_cast<const N32Word*>(w);
  if (fp16) {
    auto ai = static_cast<const __half*>(a);
    auto oi = static_cast<__half*>(o);
    return dispatch_w416_out<__half>(ai, wi, sw, oi, counts, wide, sorted, ids, padded,
                                     rows, e, n, k, group_k, scale_code, mode, blocks, top_k, block_rows, sorted_capacity, stream);
  }
  auto ai = static_cast<const hip_bfloat16*>(a);
  auto oi = static_cast<hip_bfloat16*>(o);
  return dispatch_w416_out<hip_bfloat16>(ai, wi, sw, oi, counts, wide, sorted, ids, padded,
                                         rows, e, n, k, group_k, scale_code, mode, blocks, top_k, block_rows, sorted_capacity, stream);
}
