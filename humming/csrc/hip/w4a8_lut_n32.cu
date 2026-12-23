// Per-channel 4-codebook LUT W4A8 N32 GEMM kernels for HCU (gfx936 / gfx938).
//
// Weight & Selector Unified Layout (shared identically by Dense, Grouped Masked,
// Grouped Contiguous, and Indexed routing — zero redundant bytes):
//   - Macro-panel (N % 512 == 0 && K % 256 == 0):
//       weight : int32  [E?, K/256, N/512, 4, 16, 64, 4]  (exact E*N*K/2 bytes)
//       lut_sel: uint32 [E?, K/256, N/512, 16, 16]        (exact E*N*K/128 bytes)
//   - Linear fallback (N % (32 if grouped else 8) == 0 && K % 64 == 0):
//       weight : int32  [E?, K/64, ceil(N/32), 64, 4]
//       lut_sel: uint32 [E?, ceil(K/256), ceil(N/32), 16]
//
// Inside each lane's N32Word (4 x uint32_t, lane = g * 16 + r, g in 0..3, r in 0..15):
//   col = nt * 32 + (r % 4) * 8 + (r / 4) * 2 + parity
//   k_base = h * 64 + g * 16   (all 16 contiguous K elements share one 32-element codebook group)
//   v[0] = even_col k_base+[0..7],  v[1] = even_col k_base+[8..15]
//   v[2] = odd_col  k_base+[0..7],  v[3] = odd_col  k_base+[8..15]
//   In each uint32_t word: low nibbles = codes[0..3], high nibbles = codes[4..7].
//
// In lut_sel (1 uint32_t per (k_panel_256, nt, r)):
//   low  16 bits = even_col's 8 x 2-bit table IDs for K = kp256*256 + [0..255]
//   high 16 bits = odd_col's  8 x 2-bit table IDs for K = kp256*256 + [0..255]
//   Pre-shifting once per K=256 by sel_kbit = (g >> 1) << 1 selects each K=64 stage `kh in 0..3`
//   with constant bit offsets: even = (sel >> (4*kh)) & 3, odd = (sel >> (16 + 4*kh)) & 3.
//
// Built with `aicc -mllvm -support-768-vgprs=true` (0 VGPR spills, 0 scratch).

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include <humming/mma/hip/mmac.cuh>
#include <type_traits>

using HummingLutRawV4 = unsigned __attribute__((ext_vector_type(4)));
extern "C" __device__ HummingLutRawV4 humming_lut_raw_buf_load_v4(
    HummingLutRawV4 rsrc, int voff, int soff, int aux)
    __asm("llvm.amdgcn.raw.buffer.load.v4i32");
extern "C" __device__ uint32_t humming_lut_raw_buf_load_u32(
    HummingLutRawV4 rsrc, int voff, int soff, int aux)
    __asm("llvm.amdgcn.raw.buffer.load.i32");

namespace humming::hip::lut {

using N32Word = unsigned __attribute__((ext_vector_type(4)));
using U16x8 = unsigned short __attribute__((ext_vector_type(8)));

union PrefillReg16 {
  N32Word u4;
  I32x2 half[2];
};

#if defined(__gfx938__)
constexpr int kDefaultCUs = 64;
#else
constexpr int kDefaultCUs = 80;
#endif

// ============================================================================
// Four 16-Entry INT8 Codebooks & Bit-Exact gfx936/gfx938 Unpack
//   LUT_0 = (0,1,2,3,4,6,8,12,  -128,-1,-2,-3,-4,-6,-8,-12)
//   LUT_1 = (0,2,4,6,8,12,16,24, -128,-2,-4,-6,-8,-12,-16,-24)
//   LUT_2 = (0,4,8,12,16,24,32,48, -128,-4,-8,-12,-16,-24,-32,-48)
//   LUT_3 = (0,8,16,24,32,48,64,96, +127,-8,-16,-24,-32,-48,-64,-96)
// ============================================================================

struct InverseLutV2 {
  uint32_t row[256];
  constexpr InverseLutV2() : row{} {
    constexpr int mag[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    for (int t = 0; t < 4; ++t) {
      for (int c = 0; c < 16; ++c) {
        int v = mag[c & 7] << t;
        if (c >= 8) v = -v;
        if (c == 8) v = (t == 3 ? 127 : -128);
        row[v & 255] |= (1u << (16 + t)) | (uint32_t(c) << (4 * t));
      }
    }
  }
};
__device__ const InverseLutV2 g_inv_lut_v2{};

// 5-instruction 16-entry byte-LUT tables for gfx9 v_perm_b32 (64 bytes = 4 x uint4):
//   c = p & 0x0F0F0F0Fu; d = c ^ 0x08080808u;
//   w = v_perm_b32(tab.y, tab.x, c) ^ v_perm_b32(tab.w, tab.z, d);
__device__ __forceinline__ void init_lut_lds(uint4* lut_lds, int tid) {
  if (tid == 0) lut_lds[0] = make_uint4(0x030201ffu, 0xf3f7f904u, 0x0201ff80u, 0x0b0705fcu);
  if (tid == 1) lut_lds[1] = make_uint4(0x060402ffu, 0xe7eff308u, 0x0503fe80u, 0x170f0bf8u);
  if (tid == 2) lut_lds[2] = make_uint4(0x0c0804ffu, 0xcfdfe710u, 0x0b07fc80u, 0x2f1f17f0u);
  if (tid == 3) lut_lds[3] = make_uint4(0x181008ffu, 0x9fbfcf20u, 0x170ff87fu, 0x5f3f2fe0u);
}

// 5-VALU branchless, vcc-free LUT table builder (used by register-B BM=256 when 32KB A-staging leaves no spare LDS).
// Encodes both t0_lo (with bit-29 carry into hi for tv==3) and negated t1_lo inside one 64-bit shift:
//   tv=0 -> {0x030201ff, 0xf3f7f904, 0x0201ff80, 0x0b0705fc}
//   tv=1 -> {0x060402ff, 0xe7eff308, 0x0503fe80, 0x170f0bf8}
//   tv=2 -> {0x0c0804ff, 0xcfdfe710, 0x0b07fc80, 0x2f1f17f0}
//   tv=3 -> {0x181008ff, 0x9fbfcf20, 0x170ff87f, 0x5f3f2fe0}
__device__ __forceinline__ uint4 fetch_lut_tab5_5op(
    uint32_t tv, uint64_t s_pair,
    uint32_t v_ff, uint32_t v_ffff00, uint32_t v_feff0000,
    uint32_t s_1fff, uint32_t s_ff000080, uint32_t s_t0hi, uint32_t s_t1hi) {
  union U64 { uint64_t q; uint32_t d[2]; } sh;
  asm("v_lshlrev_b64 %0, %1, %2" : "=v"(sh.q) : "v"(tv), "s"(s_pair));
  uint32_t t0_lo, t0_hi, t1_lo, t1_hi;
  asm("v_and_or_b32 %0, %1, %2, %3" : "=v"(t0_lo) : "s"(s_1fff), "v"(sh.d[0]), "v"(v_ff));
  asm("v_sub_u32 %0, %1, %2" : "=v"(t1_lo) : "s"(s_ff000080), "v"(sh.d[1]));
  asm("v_lshl_add_u32 %0, %1, %2, %3" : "=v"(t0_hi) : "s"(s_t0hi), "v"(tv), "v"(v_ffff00));
  asm("v_lshl_add_u32 %0, %1, %2, %3" : "=v"(t1_hi) : "s"(s_t1hi), "v"(tv), "v"(v_feff0000));
  return make_uint4(t0_lo, t0_hi, t1_lo, t1_hi);
}

template <bool USE_LDS>
__device__ __forceinline__ uint4 fetch_lut_tab(uint32_t tv, const uint4* __restrict__ lut_lds) {
  if constexpr (USE_LDS) {
    return lut_lds[tv];
  } else {
    const uint32_t t0_lo = (0x03020100u << tv) | 0x000000ffu;
    const uint32_t t0_hi = (0x0c080604u << tv) ^ 0xffffff00u;
    const uint32_t t1_lo = (0x0301ff00u << tv) - 0x00ffff80u - (tv == 3u ? 1u : 0u);
    const uint32_t t1_hi = (0x0c0805fcu << tv) + 0xfeff0000u;
    return make_uint4(t0_lo, t0_hi, t1_lo, t1_hi);
  }
}

__device__ __forceinline__ uint32_t unpack4_lut_sgpr(uint32_t p, uint4 tab, uint32_t s_0f, uint32_t s_08) {
  uint32_t c, d;
  asm("v_and_b32 %0, %2, %3\n\tv_xor_b32 %1, %4, %0\n"
      : "=&v"(c), "=&v"(d) : "s"(s_0f), "v"(p), "s"(s_08));
  return __builtin_amdgcn_perm(tab.y, tab.x, c) ^ __builtin_amdgcn_perm(tab.w, tab.z, d);
}

__device__ __forceinline__ void unpack16_lut_pair(
    uint32_t p0, uint32_t p1, uint4 tab, I32x2& o0, I32x2& o1) {
  const uint32_t s_0f = uint32_t(__builtin_amdgcn_readfirstlane(0x0f0f0f0fu));
  const uint32_t s_08 = uint32_t(__builtin_amdgcn_readfirstlane(0x08080808u));
  union P64 { uint64_t q; uint32_t d[2]; } src, shr;
  src.d[0] = p0;
  src.d[1] = p1;
  asm("v_lshrrev_b64 %0, 4, %1" : "=v"(shr.q) : "v"(src.q));
  o0 = I32x2{static_cast<int>(unpack4_lut_sgpr(p0, tab, s_0f, s_08)),
             static_cast<int>(unpack4_lut_sgpr(shr.d[0], tab, s_0f, s_08))};
  o1 = I32x2{static_cast<int>(unpack4_lut_sgpr(p1, tab, s_0f, s_08)),
             static_cast<int>(unpack4_lut_sgpr(shr.d[1], tab, s_0f, s_08))};
}

__device__ __forceinline__ I32x2 unpack8_lut(uint32_t p, uint4 tab) {
  const uint32_t c0 = p & 0x0f0f0f0fu;
  const uint32_t d0 = c0 ^ 0x08080808u;
  const uint32_t w0 = __builtin_amdgcn_perm(tab.y, tab.x, c0) ^ __builtin_amdgcn_perm(tab.w, tab.z, d0);

  const uint32_t q = p >> 4;
  const uint32_t c1 = q & 0x0f0f0f0fu;
  const uint32_t d1 = c1 ^ 0x08080808u;
  const uint32_t w1 = __builtin_amdgcn_perm(tab.y, tab.x, c1) ^ __builtin_amdgcn_perm(tab.w, tab.z, d1);

  return I32x2{static_cast<int>(w0), static_cast<int>(w1)};
}

template <bool USE_LDS, int KH>
__device__ __forceinline__ void decode_lut_b_pair(
    const N32Word& src_vec, uint32_t sel_shifted, const uint4* __restrict__ lut_lds, I32x2 (&bd)[4]) {
  const uint4 tab0 = fetch_lut_tab<USE_LDS>((sel_shifted >> (4 * KH)) & 3u, lut_lds);
  const uint4 tab1 = fetch_lut_tab<USE_LDS>((sel_shifted >> (16 + 4 * KH)) & 3u, lut_lds);
  unpack16_lut_pair(src_vec[0], src_vec[1], tab0, bd[0], bd[1]);
  unpack16_lut_pair(src_vec[2], src_vec[3], tab1, bd[2], bd[3]);
}

template <bool USE_LDS>
__device__ __forceinline__ void decode_lut_b_pair_dyn(
    const N32Word& src_vec, uint32_t sel_shifted, int kh, const uint4* __restrict__ lut_lds, I32x2 (&bd)[4]) {
  const uint4 tab0 = fetch_lut_tab<USE_LDS>((sel_shifted >> (4 * kh)) & 3u, lut_lds);
  const uint4 tab1 = fetch_lut_tab<USE_LDS>((sel_shifted >> (16 + 4 * kh)) & 3u, lut_lds);
  unpack16_lut_pair(src_vec[0], src_vec[1], tab0, bd[0], bd[1]);
  unpack16_lut_pair(src_vec[2], src_vec[3], tab1, bd[2], bd[3]);
}

// ============================================================================
// Address / Descriptor / Sync / Epilogue Helpers (matching w4a8_n32.cu)
// ============================================================================

__device__ __forceinline__ int weight_tile_offset(int k_tile, int n_tile, int n_tiles) {
  return (k_tile / 4) * n_tiles * 4 + (n_tile / 16) * 64 + (k_tile % 4) * 16 + n_tile % 16;
}

template <bool MACRO_PANEL>
__device__ __forceinline__ int w4_tile_offset(int h, int nt, int n32) {
  if constexpr (MACRO_PANEL) return weight_tile_offset(h, nt, n32);
  return h * n32 + nt;
}

template <bool MACRO_PANEL>
__device__ __forceinline__ int sel_tile_offset(int kp256, int nt, int n32) {
  if constexpr (MACRO_PANEL) {
    return (kp256 * n32 + (nt / 16) * 16 + (nt % 16)) * 16;
  }
  return (kp256 * n32 + nt) * 16;
}

__device__ __forceinline__ N32Word make_n32_resource(uintptr_t addr, uint32_t flags, uint32_t bytes) {
  return {
      uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(addr))),
      uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(addr >> 32) | flags)),
      uint32_t(__builtin_amdgcn_readfirstlane(bytes)),
      uint32_t(__builtin_amdgcn_readfirstlane(0x00020000u))};
}

__device__ __forceinline__ N32Word prefill_rsrc_a(const void* ptr, int stride, uint32_t size_bytes) {
  (void)stride;
  // Keep CACHE_SWIZZLE=0 (flags=0) to avoid gfx936 CU L1 tag aliasing when
  // concurrent CTAs access the same activation rows via mixed DMA and raw/global loads.
  return make_n32_resource(reinterpret_cast<uintptr_t>(ptr), 0u, size_bytes);
}

template <uint32_t B_FLAGS>
__device__ __forceinline__ N32Word prefill_rsrc_b(const void* ptr) {
  return make_n32_resource(reinterpret_cast<uintptr_t>(ptr), B_FLAGS, 0x80000000u);
}

__device__ __forceinline__ N32Word prefill_rsrc_c(const void* ptr, uint32_t size_bytes) {
  return make_n32_resource(reinterpret_cast<uintptr_t>(ptr), 0, size_bytes);
}

template <int remaining, bool rendezvous = false>
__device__ __forceinline__ void wait_n32_loads() {
  __builtin_amdgcn_sched_barrier(0);
  if constexpr (rendezvous)
    asm volatile("s_waitcnt vmcnt(%0)\n\ts_barrier" ::"i"(remaining) : "memory");
  else
    asm volatile("s_waitcnt vmcnt(%0)" ::"i"(remaining) : "memory");
  __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ void sync_cta() {
  __builtin_amdgcn_sched_barrier(0);
  asm volatile("s_barrier" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ N32Word load_b_tile(N32Word src, uint32_t lane_offset, uint32_t tile_offset) {
  return humming_lut_raw_buf_load_v4(src, static_cast<int>(lane_offset), static_cast<int>(tile_offset), 0);
}

__device__ __forceinline__ uint32_t load_sel_u32(N32Word src, uint32_t r_offset, uint32_t tile_offset) {
  return humming_lut_raw_buf_load_u32(src, static_cast<int>(r_offset), static_cast<int>(tile_offset), 0);
}

__device__ __forceinline__ void load_b_pair(N32Word* dst, uint32_t b_lane, N32Word br, uint32_t soff) {
  asm volatile(
      "buffer_load_dwordx4 %0, %2, %3, %4 offen offset:0\n\t"
      "buffer_load_dwordx4 %1, %2, %3, %4 offen offset:1024\n"
      : "=&v"(dst[0]), "=&v"(dst[1])
      : "v"(b_lane), "s"(br), "s"(soff)
      : "memory");
  __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ void load_sel_pair(uint32_t* dst, uint32_t s_lane, N32Word sr, uint32_t soff) {
  asm volatile(
      "buffer_load_dword %0, %2, %3, %4 offen offset:0\n\t"
      "buffer_load_dword %1, %2, %3, %4 offen offset:64\n"
      : "=&v"(dst[0]), "=&v"(dst[1])
      : "v"(s_lane), "s"(sr), "s"(soff)
      : "memory");
  __builtin_amdgcn_sched_barrier(0);
}

template <typename Out>
__device__ __forceinline__ uint32_t pack_out_pair(float v0, float v1) {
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
    uint32_t h0, h1, packed;
    asm("v_cvt_f16_f32 %0, %1" : "=v"(h0) : "v"(v0));
    asm("v_cvt_f16_f32 %0, %1" : "=v"(h1) : "v"(v1));
    asm("v_pack_b32_f16 %0, %1, %2" : "=v"(packed) : "v"(h0), "v"(h1));
    return packed;
  }
}

// ============================================================================
// Encoder & Unified N32 Macro-Panel / Linear Packers
// ============================================================================

__global__ void encode_lut4_v2_kernel(
    const uint8_t* __restrict__ w,
    uint8_t* __restrict__ q,
    uint8_t* __restrict__ sel,
    unsigned long long* __restrict__ bad,
    int64_t num_sel_bytes) {
  const int tid = int(threadIdx.x);
  const int lane32 = tid & 31;
  const int64_t b = int64_t(blockIdx.x) * (blockDim.x / 32) + (tid >> 5);
  if (b >= num_sel_bytes) return;

  const int64_t i = 128 * b + 4 * lane32;
  uint32_t v[4];
  uint32_t mask = 0xf0000u;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[j] = g_inv_lut_v2.row[w[i + j]];
    mask &= v[j];
  }
  mask &= __shfl_xor(mask, 4, 8);
  mask &= __shfl_xor(mask, 2, 8);
  mask &= __shfl_xor(mask, 1, 8);
  if (!mask && !(lane32 & 7)) {
    atomicCAS(bad, 0ULL, static_cast<unsigned long long>(4 * b + (lane32 >> 3) + 1));
  }
  const uint32_t t = uint32_t(__ffs(int((mask >> 16) | 16u)) - 1);
  uint32_t packed = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) packed |= ((v[j] >> (4 * t)) & 15u) << (4 * j);
  q[i / 2 + 0] = uint8_t(packed & 0xffu);
  q[i / 2 + 1] = uint8_t((packed >> 8) & 0xffu);

  uint32_t s = t << (2 * (lane32 >> 3));
  s |= __shfl_down(s, 16, 32);
  s |= __shfl_down(s, 8, 32);
  if (lane32 == 0) sel[b] = uint8_t(s);
}

__device__ __forceinline__ uint32_t pack8_lut_codes(const uint8_t* sp) {
  const uint8_t b0 = sp[0], b1 = sp[1], b2 = sp[2], b3 = sp[3];
  const uint8_t c0 = b0 & 0x0Fu, c1 = b0 >> 4;
  const uint8_t c2 = b1 & 0x0Fu, c3 = b1 >> 4;
  const uint8_t c4 = b2 & 0x0Fu, c5 = b2 >> 4;
  const uint8_t c6 = b3 & 0x0Fu, c7 = b3 >> 4;
  return uint32_t((c4 << 4) | c0) |
         (uint32_t((c5 << 4) | c1) << 8) |
         (uint32_t((c6 << 4) | c2) << 16) |
         (uint32_t((c7 << 4) | c3) << 24);
}

template <bool MACRO_PANEL>
__global__ void pack_lut_w_n32_kernel(
    const uint8_t* __restrict__ q, N32Word* __restrict__ dst, int n, int k) {
  const int t = int(blockIdx.x), h = int(blockIdx.y), e = int(blockIdx.z), lane = int(threadIdx.x);
  const int r = lane & 15, g = lane >> 4;
  const int col = t * 32 + (r & 3) * 8 + (r >> 2) * 2;
  const int k_base = h * 64 + g * 16;
  N32Word v{0u, 0u, 0u, 0u};
#pragma unroll
  for (int pair = 0; pair < 2; ++pair) {
    if (MACRO_PANEL || col + pair < n) {
      const uint8_t* sp = q + (int64_t(e) * n + col + pair) * (k / 2) + (k_base / 2);
      v[2 * pair + 0] = pack8_lut_codes(sp + 0);
      v[2 * pair + 1] = pack8_lut_codes(sp + 4);
    }
  }
  const int n32 = (n + 31) / 32;
  dst[(int64_t(e) * (k / 64) * n32 + w4_tile_offset<MACRO_PANEL>(h, t, n32)) * 64 + lane] = v;
}

template <bool MACRO_PANEL>
__global__ void pack_lut_sel_n32_kernel(
    const uint8_t* __restrict__ sel, uint32_t* __restrict__ dst_sel, int n, int k) {
  const int t = int(blockIdx.x), kp256 = int(blockIdx.y), e = int(blockIdx.z), r = int(threadIdx.x);
  const int col = t * 32 + (r & 3) * 8 + (r >> 2) * 2;
  const int k_sel_bytes = k / 128;
  const int b0 = kp256 * 2;
  const int b1 = b0 + 1;
  uint32_t lo16 = 0u, hi16 = 0u;
  if (MACRO_PANEL || col < n) {
    const uint8_t* s0 = sel + (int64_t(e) * n + col) * k_sel_bytes;
    if (b0 < k_sel_bytes) lo16 |= uint32_t(s0[b0]);
    if (b1 < k_sel_bytes) lo16 |= uint32_t(s0[b1]) << 8;
  }
  if (MACRO_PANEL || col + 1 < n) {
    const uint8_t* s1 = sel + (int64_t(e) * n + col + 1) * k_sel_bytes;
    if (b0 < k_sel_bytes) hi16 |= uint32_t(s1[b0]);
    if (b1 < k_sel_bytes) hi16 |= uint32_t(s1[b1]) << 8;
  }
  const int n32 = (n + 31) / 32;
  const int kp256_cnt = (k + 255) / 256;
  dst_sel[int64_t(e) * kp256_cnt * n32 * 16 + sel_tile_offset<MACRO_PANEL>(kp256, t, n32) + r] =
      lo16 | (hi16 << 16);
}

// ============================================================================
// Routing / Tile Mapping Helpers (Dense=0, Masked=1, CSR Contiguous=2)
// ============================================================================

template <typename Count, int BM, int SHIFT, int LAY_MODE>
__device__ __forceinline__ int slider_expert_span(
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

template <typename Count, int BM, int SHIFT, int LAY_MODE>
__device__ __forceinline__ int decode_count_tiles(
    const Count* __restrict__ layout, int rows_or_cap, int experts, int lane,
    int& lane_first_0, int& lane_live_0, int& cum_0,
    int& lane_first_1, int& lane_live_1, int& cum_1) {
  if constexpr (LAY_MODE == 0) {
    return (rows_or_cap + (BM - 1)) >> SHIFT;
  } else if (experts <= 128) {
    int t0 = 0;
    if (lane < experts) {
      t0 = slider_expert_span<Count, BM, SHIFT, LAY_MODE>(layout, rows_or_cap, lane, lane_first_0, lane_live_0);
    }
    cum_0 = t0;
#pragma unroll
    for (int sh = 1; sh < 64; sh <<= 1) {
      int up = __shfl_up(cum_0, sh, 64);
      if (lane >= sh) cum_0 += up;
    }
    const int base0 = __shfl(cum_0, 63, 64);
    if (experts <= 64) {
      return __builtin_amdgcn_readfirstlane(base0);
    }
    int t1 = 0;
    const int e1 = 64 + lane;
    if (e1 < experts) {
      t1 = slider_expert_span<Count, BM, SHIFT, LAY_MODE>(layout, rows_or_cap, e1, lane_first_1, lane_live_1);
    }
    int p1 = t1;
#pragma unroll
    for (int sh = 1; sh < 64; sh <<= 1) {
      int up = __shfl_up(p1, sh, 64);
      if (lane >= sh) p1 += up;
    }
    cum_1 = base0 + p1;
    return __builtin_amdgcn_readfirstlane(__shfl(cum_1, 63, 64));
  } else {
    int num_tiles = 0;
    for (int e_base = 0; e_base < experts; e_base += 64) {
      int e = e_base + lane;
      int fs = 0, lv = 0, t = 0;
      if (e < experts) {
        t = slider_expert_span<Count, BM, SHIFT, LAY_MODE>(layout, rows_or_cap, e, fs, lv);
      }
#pragma unroll
      for (int sh = 1; sh < 64; sh <<= 1) {
        int up = __shfl_up(t, sh, 64);
        if (lane >= sh) t += up;
      }
      num_tiles += __shfl(t, 63, 64);
    }
    return __builtin_amdgcn_readfirstlane(num_tiles);
  }
}

template <typename Count, int BM, int SHIFT, int LAY_MODE>
__device__ __forceinline__ void decode_resolve_tile(
    const Count* __restrict__ layout, int rows_or_cap, int experts, int lane,
    int lane_first_0, int lane_live_0, int cum_0,
    int lane_first_1, int lane_live_1, int cum_1, int tile,
    int& expert, int& first_row, int& live, int& m) {
  if constexpr (LAY_MODE == 0) {
    expert = 0;
    first_row = 0;
    live = rows_or_cap;
    m = __builtin_amdgcn_readfirstlane(tile * BM);
  } else if (experts <= 128) {
    uint64_t mask0 = __ballot(cum_0 > tile);
    if (mask0 != 0ULL) {
      expert = __ffsll(static_cast<unsigned long long>(mask0)) - 1;
      first_row = __builtin_amdgcn_readfirstlane(__shfl(lane_first_0, expert, 64));
      live = __builtin_amdgcn_readfirstlane(__shfl(lane_live_0, expert, 64));
      int first = __shfl(cum_0, expert, 64) - ((live + (BM - 1)) >> SHIFT);
      m = __builtin_amdgcn_readfirstlane((tile - first) * BM);
    } else {
      uint64_t mask1 = __ballot(cum_1 > tile);
      int src = __ffsll(static_cast<unsigned long long>(mask1)) - 1;
      expert = __builtin_amdgcn_readfirstlane(64 + src);
      first_row = __builtin_amdgcn_readfirstlane(__shfl(lane_first_1, src, 64));
      live = __builtin_amdgcn_readfirstlane(__shfl(lane_live_1, src, 64));
      int first = __shfl(cum_1, src, 64) - ((live + (BM - 1)) >> SHIFT);
      m = __builtin_amdgcn_readfirstlane((tile - first) * BM);
    }
  } else {
    int cum_prev = 0;
    for (int e_base = 0; e_base < experts; e_base += 64) {
      int e = e_base + lane;
      int fs = 0, lv = 0, t = 0;
      if (e < experts) {
        t = slider_expert_span<Count, BM, SHIFT, LAY_MODE>(layout, rows_or_cap, e, fs, lv);
      }
      int p = t;
#pragma unroll
      for (int sh = 1; sh < 64; sh <<= 1) {
        int up = __shfl_up(p, sh, 64);
        if (lane >= sh) p += up;
      }
      uint64_t mask = __ballot(e < experts && (cum_prev + p) > tile);
      if (mask) {
        int src = __ffsll(static_cast<unsigned long long>(mask)) - 1;
        expert = __builtin_amdgcn_readfirstlane(__shfl(e, src, 64));
        first_row = __builtin_amdgcn_readfirstlane(__shfl(fs, src, 64));
        live = __builtin_amdgcn_readfirstlane(__shfl(lv, src, 64));
        int first = __shfl(cum_prev + p - t, src, 64);
        m = __builtin_amdgcn_readfirstlane((tile - first) * BM);
        break;
      }
      cum_prev += __shfl(p, 63, 64);
    }
  }
}

__device__ __forceinline__ void swizzle_expert_tile(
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

template <typename Count, int BM, int SHIFT, int LAY_MODE, bool NEED_TOTAL = true>
__device__ __forceinline__ void resolve_task_swizzled(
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
    swizzle_expert_tile(task, e_tiles, n_blocks, group_n, m_tile, hbx);
    expert = 0;
    m_start = __builtin_amdgcn_readfirstlane(m_tile * BM);
    m_valid = __builtin_amdgcn_readfirstlane(min(BM, rows_or_cap - m_start));
    bx = __builtin_amdgcn_readfirstlane(hbx);
  } else if (experts <= 64) {
    const int lane = int(threadIdx.x) & 63;
    int e_first = 0, e_live = 0, e_tiles = 0;
    if (lane < experts) {
      e_tiles = slider_expert_span<Count, BM, SHIFT, LAY_MODE>(layout, rows_or_cap, lane, e_first, e_live);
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
      swizzle_expert_tile(local_id, hit_tiles, n_blocks, group_n, m_tile, hbx);
      expert = __builtin_amdgcn_readfirstlane(src);
      m_start = __builtin_amdgcn_readfirstlane(
          LAY_MODE == 1 ? (src * rows_or_cap + m_tile * BM) : (hit_first + m_tile * BM));
      m_valid = __builtin_amdgcn_readfirstlane(min(BM, hit_live - m_tile * BM));
      bx = __builtin_amdgcn_readfirstlane(hbx);
    } else {
      expert = -1;
      m_start = 0;
      m_valid = 0;
      bx = 0;
    }
  } else {
    const int lane = int(threadIdx.x) & 63;
    int cum_prev = 0;
    int found_e = -1, found_start = 0, found_valid = 0, found_bx = 0;
    for (int e_base = 0; e_base < experts; e_base += 64) {
      const int e = e_base + lane;
      int e_first = 0, e_live = 0, e_tiles = 0;
      if (e < experts) {
        e_tiles = slider_expert_span<Count, BM, SHIFT, LAY_MODE>(layout, rows_or_cap, e, e_first, e_live);
      }
      const int ctas_e = e_tiles * n_blocks;
      int prefix = ctas_e;
#pragma unroll
      for (int sh = 1; sh < 64; sh <<= 1) {
        int up = __shfl_up(prefix, sh, 64);
        if (lane >= sh) prefix += up;
      }
      const int e_cta_end = cum_prev + prefix;
      const int e_cta_start = e_cta_end - ctas_e;
      const bool hit = (e < experts) && (ctas_e > 0) && (task >= e_cta_start) && (task < e_cta_end);
      const uint64_t mask = __ballot(hit);
      if (mask != 0ULL && found_e < 0) {
        const int src = __ffsll(static_cast<unsigned long long>(mask)) - 1;
        const int hit_e = __shfl(e, src, 64);
        const int hit_first = __shfl(e_first, src, 64);
        const int hit_live = __shfl(e_live, src, 64);
        const int hit_tiles = __shfl(e_tiles, src, 64);
        const int local_id = task - __shfl(e_cta_start, src, 64);
        int m_tile, hbx;
        swizzle_expert_tile(local_id, hit_tiles, n_blocks, group_n, m_tile, hbx);
        found_e = hit_e;
        found_start = (LAY_MODE == 1) ? (hit_e * rows_or_cap + m_tile * BM) : (hit_first + m_tile * BM);
        found_valid = min(BM, hit_live - m_tile * BM);
        found_bx = hbx;
        if constexpr (!NEED_TOTAL) break;
      }
      cum_prev += __shfl(prefix, 63, 64);
      if constexpr (!NEED_TOTAL) {
        if (task < cum_prev) break;
      }
    }
    total_tasks = __builtin_amdgcn_readfirstlane(cum_prev);
    expert = __builtin_amdgcn_readfirstlane(found_e);
    m_start = __builtin_amdgcn_readfirstlane(found_start);
    m_valid = __builtin_amdgcn_readfirstlane(found_valid);
    bx = __builtin_amdgcn_readfirstlane(found_bx);
  }
}

// ============================================================================
// 1. DECODE SLIDERS (BM=16, BM=32, BM=64): Direct DMA + XOR LDS + LDS LUT
// ============================================================================

template <int M_TILES, int KH>
__device__ __forceinline__ void decode_lut_dot_m(
    const N32Word (&x)[M_TILES], const N32Word& b, uint32_t sel_shifted,
    const uint4* __restrict__ lut_lds, I32x4 (&sum)[M_TILES][2]) {
  I32x2 bd[4];
  decode_lut_b_pair<true, KH>(b, sel_shifted, lut_lds, bd);
#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
    const I32x2 a0{static_cast<int>(x[mi][0]), static_cast<int>(x[mi][1])};
    const I32x2 a1{static_cast<int>(x[mi][2]), static_cast<int>(x[mi][3])};
    sum[mi][0] = mmac_i8(a0, bd[0], sum[mi][0]);
    sum[mi][1] = mmac_i8(a0, bd[2], sum[mi][1]);
    sum[mi][0] = mmac_i8(a1, bd[1], sum[mi][0]);
    sum[mi][1] = mmac_i8(a1, bd[3], sum[mi][1]);
  }
}

// Persistent BK=128 slider for BM=16 (2KB+64B LDS), BM=32 (4KB+64B LDS),
// and BM=64 (8KB+64B LDS), supporting NW in {4, 8} and N_TILES in {1, 2}.
// Unrolls 4 stages (K=256) so lut_sel is loaded once per 4 K=64 stages.
template <typename Out, typename Count, int M_TILES, int LAY_MODE, int N_TILES = 2, int NW = 4>
__global__ __launch_bounds__(NW * 64, NW == 8 ? 2 : (M_TILES == 4 ? 3 : 4))
void kernel_lut_slider_bk128_n32(
    const int8_t* __restrict__ input,
    const N32Word* __restrict__ weight,
    const uint32_t* __restrict__ lut_sel,
    const float* __restrict__ token_scale,
    const float* __restrict__ channel_scale,
    Out* __restrict__ output,
    const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  constexpr int BM = M_TILES * 16;
  constexpr int BN = N_TILES * NW * 32;
  constexpr int SHIFT = (M_TILES == 4) ? 6 : ((M_TILES == 2) ? 5 : 4);
  constexpr uint32_t LUT_OFF = uint32_t(BM) * 128u;

  const int tid = int(threadIdx.x);
  uint4* lut_lds = reinterpret_cast<uint4*>(smem + LUT_OFF);
  init_lut_lds(lut_lds, tid);
  __syncthreads();

  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int lane = tid & 63;
  const int r = lane & 15;
  const int g = lane >> 4;
  const int sel_kbit = (g >> 1) << 1;
  const int nblocks = n / BN;
  const int n32 = n >> 5;
  const int chunks = k >> 6;
  const int kps256 = k >> 8;
  const uint32_t lds_base = uint32_t(reinterpret_cast<uintptr_t>(smem));
  const uint32_t b_k4_stride = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t((n32 << 2) * 1024)));
  const uint32_t s_k4_stride = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(n32 * 64)));
  const uint32_t rd_off_swiz = lds_base + uint32_t(r * 64 + ((g ^ ((r >> 1) & 3)) * 16));
  const uint32_t rd_off_lin = lds_base + uint32_t((r * 4 + g) * 16);

  int lane_first_0 = 0, lane_live_0 = 0, cum_0 = 0;
  int lane_first_1 = 0, lane_live_1 = 0, cum_1 = 0;
  const int num_tiles = decode_count_tiles<Count, BM, SHIFT, LAY_MODE>(
      layout, rows_or_cap, experts, lane,
      lane_first_0, lane_live_0, cum_0, lane_first_1, lane_live_1, cum_1);
  if (num_tiles == 0) return;

  const int total_tasks = num_tiles * nblocks;
  const int active_grid = int(gridDim.x);

  for (int task = int(blockIdx.x); task < total_tasks; task += active_grid) {
    const int tile = task / nblocks;
    int expert = 0, first_row = 0, live = 0, m = 0;
    decode_resolve_tile<Count, BM, SHIFT, LAY_MODE>(
        layout, rows_or_cap, experts, lane,
        lane_first_0, lane_live_0, cum_0, lane_first_1, lane_live_1, cum_1,
        tile, expert, first_row, live, m);

    const int col = (task - tile * nblocks) * BN;
    const int m_valid = min(BM, live - m);
    const int64_t row_base = int64_t(first_row) + m;
    const N32Word ad = prefill_rsrc_a(input + row_base * k, k, uint32_t(m_valid) * uint32_t(k));
    const N32Word bd = prefill_rsrc_b<0x00800000u>(weight + int64_t(expert) * chunks * n32 * 64);
    const N32Word sd = prefill_rsrc_b<(NW == 4 && N_TILES == 2) ? 0u : 0x00800000u>(lut_sel + int64_t(expert) * kps256 * n32 * 16);

    const int nt0 = (col >> 5) + wave;
    const uint32_t b_base0 = uint32_t(__builtin_amdgcn_readfirstlane(((nt0 >> 4) * 64 + (nt0 & 15)) * 1024));
    const uint32_t s_base0 = uint32_t(__builtin_amdgcn_readfirstlane(nt0 * 64));
    const int nt1 = nt0 + NW;
    const uint32_t b_base1 = (N_TILES == 2) ? uint32_t(__builtin_amdgcn_readfirstlane(((nt1 >> 4) * 64 + (nt1 & 15)) * 1024)) : 0u;
    const uint32_t s_base1 = (N_TILES == 2) ? uint32_t(__builtin_amdgcn_readfirstlane(nt1 * 64)) : 0u;

    uint32_t av0 = 0, a_m0_base = 0, a_soff_wave = 0;
    if constexpr (M_TILES == 4) {
      const int rr = (tid & 255) >> 2;
      const int cr = rr < m_valid ? rr : (m_valid - 1);
      av0 = uint32_t(cr) * uint32_t(k) + uint32_t(((tid & 3) ^ ((rr >> 1) & 3)) * 16);
      a_m0_base = lds_base + uint32_t(wave * 1024);
      a_soff_wave = uint32_t((wave >> 2) * 64);
    } else if constexpr (M_TILES == 2) {
      const int rr = (tid & 127) >> 2;
      const int cr = rr < m_valid ? rr : (m_valid - 1);
      av0 = uint32_t(cr) * uint32_t(k) + uint32_t(((tid & 3) ^ ((rr >> 1) & 3)) * 16);
      a_m0_base = lds_base + uint32_t(wave * 1024);
      a_soff_wave = uint32_t((wave >> 1) * 64);
    } else {
      const int rr = wave * 4 + g;
      const int cr = rr < m_valid ? rr : (m_valid - 1);
      av0 = uint32_t(cr) * uint32_t(k) + uint32_t(r * 4);
      a_m0_base = lds_base + uint32_t(wave * 256);
    }

    auto stage = [&](int h) {
      if constexpr (M_TILES == 4) {
        const uint32_t soff = uint32_t(h * 64) + a_soff_wave;
        asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                     : : "v"(av0), "s"(a_m0_base), "s"(ad), "s"(soff) : "memory");
        if constexpr (NW == 4) {
          asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                       : : "v"(av0), "s"(a_m0_base + 4096u), "s"(ad), "s"(soff + 64u) : "memory");
        }
      } else if constexpr (M_TILES == 2) {
        const uint32_t soff = uint32_t(h * 64) + a_soff_wave;
        asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                     : : "v"(av0), "s"(a_m0_base), "s"(ad), "s"(soff) : "memory");
      } else {
        const uint32_t soff0 = uint32_t(h * 64);
        const uint32_t soff1 = soff0 + 64u;
        const uint32_t m0_1 = a_m0_base + 1024u;
        asm volatile(
            "s_mov_b32 m0, %1\n\t"
            "buffer_load_dword %0, %2, %3 offen lds\n\t"
            "s_mov_b32 m0, %4\n\t"
            "buffer_load_dword %0, %2, %5 offen lds\n"
            : : "v"(av0), "s"(a_m0_base), "s"(ad), "s"(soff0), "s"(m0_1), "s"(soff1) : "memory");
      }
      __builtin_amdgcn_sched_barrier(0);
    };

    I32x4 sum[N_TILES][M_TILES][2] = {};
    uint32_t k4_off = 0u;
    uint32_t s4_off = 0u;
    const uint32_t b_lane = uint32_t(lane * 16);
    const uint32_t s_lane = uint32_t(r * 4);

    auto read_a = [&](N32Word (&x0)[M_TILES], N32Word (&x1)[M_TILES]) __attribute__((always_inline)) {
      if constexpr (M_TILES == 4) {
        asm volatile(
            "ds_read_b128 %0, %8 offset:0\n\t"
            "ds_read_b128 %1, %8 offset:1024\n\t"
            "ds_read_b128 %2, %8 offset:2048\n\t"
            "ds_read_b128 %3, %8 offset:3072\n\t"
            "ds_read_b128 %4, %8 offset:4096\n\t"
            "ds_read_b128 %5, %8 offset:5120\n\t"
            "ds_read_b128 %6, %8 offset:6144\n\t"
            "ds_read_b128 %7, %8 offset:7168\n"
            : "=&v"(x0[0]), "=&v"(x0[1]), "=&v"(x0[2]), "=&v"(x0[3]),
              "=&v"(x1[0]), "=&v"(x1[1]), "=&v"(x1[2]), "=&v"(x1[3]) : "v"(rd_off_swiz) : "memory");
      } else if constexpr (M_TILES == 2) {
        asm volatile(
            "ds_read_b128 %0, %4 offset:0\n\t"
            "ds_read_b128 %1, %4 offset:1024\n\t"
            "ds_read_b128 %2, %4 offset:2048\n\t"
            "ds_read_b128 %3, %4 offset:3072\n"
            : "=&v"(x0[0]), "=&v"(x0[1]), "=&v"(x1[0]), "=&v"(x1[1]) : "v"(rd_off_swiz) : "memory");
      } else {
        asm volatile(
            "ds_read_b128 %0, %2 offset:0\n\t"
            "ds_read_b128 %1, %2 offset:1024\n"
            : "=&v"(x0[0]), "=&v"(x1[0]) : "v"(rd_off_lin) : "memory");
      }
      asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
      __builtin_amdgcn_sched_barrier(0);
    };

    if constexpr (NW == 4 && N_TILES == 2) {
      // Pre-barrier weight load overlap with branchless selector prefetch (hides VMEM latency across A-DMA & s_barrier).
      stage(0);
      uint32_t sel0_nxt = load_sel_u32(sd, s_lane, s_base0);
      uint32_t sel1_nxt = (N_TILES == 2) ? load_sel_u32(sd, s_lane, s_base1) : 0u;
      uint32_t sel0 = 0u, sel1 = 0u;

#pragma unroll 1
      for (int kp = 0; kp < kps256; ++kp) {
        const int h0 = kp * 4;
        const bool has_next = (kp + 1 < kps256);

        // ---- Half 0: kh=0 and kh=1 (K+0..127) ----
        {
          __builtin_amdgcn_sched_barrier(0);
          N32Word b0 = load_b_tile(bd, b_lane, k4_off + b_base0);
          N32Word b1 = load_b_tile(bd, b_lane, k4_off + 16384u + b_base0);
          wait_n32_loads<2, true>();

          N32Word x0[M_TILES], x1[M_TILES];
          read_a(x0, x1);
          sel0 = sel0_nxt >> sel_kbit;
          if constexpr (N_TILES == 2) sel1 = sel1_nxt >> sel_kbit;

          if constexpr (N_TILES == 2) {
            N32Word next0 = load_b_tile(bd, b_lane, k4_off + b_base1);
            N32Word next1 = load_b_tile(bd, b_lane, k4_off + 16384u + b_base1);
            decode_lut_dot_m<M_TILES, 0>(x0, b0, sel0, lut_lds, sum[0]);
            decode_lut_dot_m<M_TILES, 1>(x1, b1, sel0, lut_lds, sum[0]);
            __syncthreads();
            stage(h0 + 2);
            decode_lut_dot_m<M_TILES, 0>(x0, next0, sel1, lut_lds, sum[1]);
            decode_lut_dot_m<M_TILES, 1>(x1, next1, sel1, lut_lds, sum[1]);
          } else {
            __syncthreads();
            stage(h0 + 2);
            decode_lut_dot_m<M_TILES, 0>(x0, b0, sel0, lut_lds, sum[0]);
            decode_lut_dot_m<M_TILES, 1>(x1, b1, sel0, lut_lds, sum[0]);
          }
        }

        // ---- Half 1: kh=2 and kh=3 (K+128..255) ----
        {
          __builtin_amdgcn_sched_barrier(0);
          N32Word b0 = load_b_tile(bd, b_lane, k4_off + 32768u + b_base0);
          N32Word b1 = load_b_tile(bd, b_lane, k4_off + 49152u + b_base0);
          wait_n32_loads<2, true>();

          N32Word x0[M_TILES], x1[M_TILES];
          read_a(x0, x1);

          if constexpr (N_TILES == 2) {
            N32Word next0 = load_b_tile(bd, b_lane, k4_off + 32768u + b_base1);
            N32Word next1 = load_b_tile(bd, b_lane, k4_off + 49152u + b_base1);
            decode_lut_dot_m<M_TILES, 2>(x0, b0, sel0, lut_lds, sum[0]);
            decode_lut_dot_m<M_TILES, 3>(x1, b1, sel0, lut_lds, sum[0]);
            __syncthreads();
            if (has_next) {
              stage(h0 + 4);
              sel0_nxt = load_sel_u32(sd, s_lane, s4_off + s_k4_stride + s_base0);
              sel1_nxt = load_sel_u32(sd, s_lane, s4_off + s_k4_stride + s_base1);
            }
            decode_lut_dot_m<M_TILES, 2>(x0, next0, sel1, lut_lds, sum[1]);
            decode_lut_dot_m<M_TILES, 3>(x1, next1, sel1, lut_lds, sum[1]);
          } else {
            __syncthreads();
            if (has_next) {
              stage(h0 + 4);
              sel0_nxt = load_sel_u32(sd, s_lane, s4_off + s_k4_stride + s_base0);
            }
            decode_lut_dot_m<M_TILES, 2>(x0, b0, sel0, lut_lds, sum[0]);
            decode_lut_dot_m<M_TILES, 3>(x1, b1, sel0, lut_lds, sum[0]);
          }
        }

        k4_off += b_k4_stride;
        s4_off += s_k4_stride;
      }
    } else {
      uint32_t sel0 = load_sel_u32(sd, s_lane, s_base0);
      uint32_t sel1 = 0u;
      if constexpr (N_TILES == 2) {
        sel1 = load_sel_u32(sd, s_lane, s_base1);
      }
      stage(0);
      uint32_t sel0_nxt = 0u, sel1_nxt = 0u;

#pragma unroll 1
      for (int kp = 0; kp < kps256; ++kp) {
        const int h0 = kp * 4;

        // ---- Half 0: kh=0 and kh=1 (K+0..127) ----
        {
          wait_n32_loads<0, true>();
          if (kp == 0) {
            sel0 >>= sel_kbit;
            if constexpr (N_TILES == 2) sel1 >>= sel_kbit;
          } else {
            sel0 = sel0_nxt >> sel_kbit;
            if constexpr (N_TILES == 2) sel1 = sel1_nxt >> sel_kbit;
          }
          N32Word b0 = load_b_tile(bd, b_lane, k4_off + b_base0);
          N32Word b1 = load_b_tile(bd, b_lane, k4_off + 16384u + b_base0);
          N32Word next0, next1;
          if constexpr (N_TILES == 2) {
            next0 = load_b_tile(bd, b_lane, k4_off + b_base1);
            next1 = load_b_tile(bd, b_lane, k4_off + 16384u + b_base1);
          }

          N32Word x0[M_TILES], x1[M_TILES];
          read_a(x0, x1);

          if constexpr (N_TILES == 2) {
            decode_lut_dot_m<M_TILES, 0>(x0, b0, sel0, lut_lds, sum[0]);
            decode_lut_dot_m<M_TILES, 1>(x1, b1, sel0, lut_lds, sum[0]);
            __syncthreads();
            stage(h0 + 2);
            decode_lut_dot_m<M_TILES, 0>(x0, next0, sel1, lut_lds, sum[1]);
            decode_lut_dot_m<M_TILES, 1>(x1, next1, sel1, lut_lds, sum[1]);
          } else {
            __syncthreads();
            stage(h0 + 2);
            decode_lut_dot_m<M_TILES, 0>(x0, b0, sel0, lut_lds, sum[0]);
            decode_lut_dot_m<M_TILES, 1>(x1, b1, sel0, lut_lds, sum[0]);
          }
        }

        // ---- Half 1: kh=2 and kh=3 (K+128..255) ----
        {
          const bool has_next = (kp + 1 < kps256);
          wait_n32_loads<0, true>();
          N32Word b0 = load_b_tile(bd, b_lane, k4_off + 32768u + b_base0);
          N32Word b1 = load_b_tile(bd, b_lane, k4_off + 49152u + b_base0);
          N32Word next0, next1;
          if constexpr (N_TILES == 2) {
            next0 = load_b_tile(bd, b_lane, k4_off + 32768u + b_base1);
            next1 = load_b_tile(bd, b_lane, k4_off + 49152u + b_base1);
          }
          if (has_next) {
            sel0_nxt = load_sel_u32(sd, s_lane, s4_off + s_k4_stride + s_base0);
            if constexpr (N_TILES == 2) {
              sel1_nxt = load_sel_u32(sd, s_lane, s4_off + s_k4_stride + s_base1);
            }
          }

          N32Word x0[M_TILES], x1[M_TILES];
          read_a(x0, x1);

          if constexpr (N_TILES == 2) {
            decode_lut_dot_m<M_TILES, 2>(x0, b0, sel0, lut_lds, sum[0]);
            decode_lut_dot_m<M_TILES, 3>(x1, b1, sel0, lut_lds, sum[0]);
            __syncthreads();
            if (has_next) stage(h0 + 4);
            decode_lut_dot_m<M_TILES, 2>(x0, next0, sel1, lut_lds, sum[1]);
            decode_lut_dot_m<M_TILES, 3>(x1, next1, sel1, lut_lds, sum[1]);
          } else {
            __syncthreads();
            if (has_next) stage(h0 + 4);
            decode_lut_dot_m<M_TILES, 2>(x0, b0, sel0, lut_lds, sum[0]);
            decode_lut_dot_m<M_TILES, 3>(x1, b1, sel0, lut_lds, sum[0]);
          }
        }

        k4_off += b_k4_stride;
        s4_off += s_k4_stride;
      }
    }

    const float* sb_e = channel_scale + int64_t(expert) * n;
    float bs[N_TILES][8];
#pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
      const int c = col + (t * NW + wave) * 32 + g * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) bs[t][i] = sb_e[c + i];
    }

    const uint64_t c_span = uint64_t(m_valid) * uint64_t(n) * sizeof(Out);
    const bool use_buf = (c_span <= 0xffffffffull) && ((reinterpret_cast<uintptr_t>(output) & 15) == 0);
    const N32Word cr = prefill_rsrc_c(output + row_base * n, uint32_t(c_span));

#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      const int r_local = mi * 16 + r;
      if (r_local < m_valid) {
        const float as = token_scale[row_base + r_local];
#pragma unroll
        for (int t = 0; t < N_TILES; ++t) {
          const int c = col + (t * NW + wave) * 32 + g * 8;
          union OutVec { U16x8 v16; uint32_t u32[4]; } out_v;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float v0 = float(sum[t][mi][0][j]) * as * bs[t][2 * j + 0];
            const float v1 = float(sum[t][mi][1][j]) * as * bs[t][2 * j + 1];
            out_v.u32[j] = pack_out_pair<Out>(v0, v1);
          }
          if (use_buf) {
            const uint32_t c_off = (uint32_t(r_local) * uint32_t(n) + uint32_t(c)) * uint32_t(sizeof(Out));
            asm volatile("buffer_store_dwordx4 %0, %1, %2, 0 offen slc\n"
                         : : "v"(out_v.v16), "v"(c_off), "s"(cr) : "memory");
          } else {
            Out* dst = output + (row_base + r_local) * n + c;
            const Out* elems = reinterpret_cast<const Out*>(&out_v);
#pragma unroll
            for (int i = 0; i < 8; ++i) dst[i] = elems[i];
          }
        }
      }
    }
    if constexpr (NW == 4 && N_TILES == 2) {
      asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    }
    sync_cta();
  }
}

// ============================================================================
// 2. Double-Buffered A + Cross-Stage B-Prefetch BK=128 Slider (M_TILES in {1, 2}, NW in {4, 8})
//    Branchless selector double-buffering with compiler-tracked vmcnt (0 scratch).
//    LDS = M_TILES * 4096 + 64 B (4,160 B for BM=16, 8,256 B for BM=32).
// ============================================================================
template <typename Out, typename Count, int M_TILES, int LAY_MODE, int NW>
__global__ __launch_bounds__(NW * 64, NW == 8 ? 2 : 4)
void kernel_lut_slider_bk128_dbuf_n32(
    const int8_t* __restrict__ input,
    const N32Word* __restrict__ weight,
    const uint32_t* __restrict__ lut_sel,
    const float* __restrict__ token_scale,
    const float* __restrict__ channel_scale,
    Out* __restrict__ output,
    const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  constexpr int BM = M_TILES * 16;
  constexpr int BN = NW * 32;
  constexpr int SHIFT = (M_TILES == 2) ? 5 : 4;
  constexpr uint32_t BUF_BYTES = uint32_t(M_TILES) * 2048u;
  constexpr uint32_t LUT_OFF = 2u * BUF_BYTES;

  const int tid = int(threadIdx.x);
  uint4* lut_lds = reinterpret_cast<uint4*>(smem + LUT_OFF);
  init_lut_lds(lut_lds, tid);
  __syncthreads();

  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int lane = tid & 63;
  const int r = lane & 15;
  const int g = lane >> 4;
  const int sel_kbit = (g >> 1) << 1;
  const int nblocks = n / BN;
  const int n32 = n >> 5;
  const int chunks = k >> 6;
  const int kps256 = k >> 8;
  const uint32_t lds_base = uint32_t(reinterpret_cast<uintptr_t>(smem));
  const uint32_t b_k4_stride = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t((n32 << 2) * 1024)));
  const uint32_t s_k4_stride = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(n32 * 64)));
  const uint32_t rd_off_swiz = lds_base + uint32_t(r * 64 + ((g ^ ((r >> 1) & 3)) * 16));
  const uint32_t rd_off_lin = lds_base + uint32_t((r * 4 + g) * 16);

  int lane_first_0 = 0, lane_live_0 = 0, cum_0 = 0;
  int lane_first_1 = 0, lane_live_1 = 0, cum_1 = 0;
  const int num_tiles = decode_count_tiles<Count, BM, SHIFT, LAY_MODE>(
      layout, rows_or_cap, experts, lane,
      lane_first_0, lane_live_0, cum_0, lane_first_1, lane_live_1, cum_1);
  if (num_tiles == 0) return;

  const int total_tasks = num_tiles * nblocks;
  const int active_grid = int(gridDim.x);

  for (int task = int(blockIdx.x); task < total_tasks; task += active_grid) {
    const int tile = task / nblocks;
    int expert = 0, first_row = 0, live = 0, m = 0;
    decode_resolve_tile<Count, BM, SHIFT, LAY_MODE>(
        layout, rows_or_cap, experts, lane,
        lane_first_0, lane_live_0, cum_0, lane_first_1, lane_live_1, cum_1,
        tile, expert, first_row, live, m);

    const int col = (task - tile * nblocks) * BN;
    const int m_valid = min(BM, live - m);
    const int64_t row_base = int64_t(first_row) + m;
    const N32Word ad = prefill_rsrc_a(input + row_base * k, k, uint32_t(m_valid) * uint32_t(k));
    const N32Word bd = prefill_rsrc_b<0x00800000u>(weight + int64_t(expert) * chunks * n32 * 64);
    const N32Word sd = prefill_rsrc_b<0u>(lut_sel + int64_t(expert) * kps256 * n32 * 16);

    const int nt0 = (col >> 5) + wave;
    const uint32_t b_base0 = uint32_t(__builtin_amdgcn_readfirstlane(((nt0 >> 4) * 64 + (nt0 & 15)) * 1024));
    const uint32_t s_base0 = uint32_t(__builtin_amdgcn_readfirstlane(nt0 * 64));
    const uint32_t b_lane = uint32_t(lane * 16);
    const uint32_t s_lane = uint32_t(r * 4);

    uint32_t av0 = 0, m0_b = 0, soff_w = 0;
    if constexpr (M_TILES == 2) {
      const int rr = (tid & 127) >> 2;
      const int cr = rr < m_valid ? rr : (m_valid - 1);
      av0 = uint32_t(cr) * uint32_t(k) + uint32_t(((tid & 3) ^ ((rr >> 1) & 3)) * 16);
      m0_b = lds_base + uint32_t((wave & 3) * 1024);
      soff_w = uint32_t(((wave & 3) >> 1) * 64);
    } else {
      const int rr = (wave & 3) * 4 + g;
      const int cr = rr < m_valid ? rr : (m_valid - 1);
      av0 = uint32_t(cr) * uint32_t(k) + uint32_t(r * 4);
      m0_b = lds_base + uint32_t((wave & 3) * 256 + ((NW == 8 && wave >= 4) ? 1024 : 0));
      soff_w = uint32_t((NW == 8 && wave >= 4) ? 64 : 0);
    }

    auto stage128 = [&](int h, int buf) __attribute__((always_inline)) {
      const uint32_t boff = uint32_t(buf) * BUF_BYTES;
      __builtin_amdgcn_sched_barrier(0);
      if constexpr (M_TILES == 2) {
        if constexpr (NW == 4) {
          const uint32_t soff = uint32_t(h * 64) + soff_w;
          asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                       : : "v"(av0), "s"(m0_b + boff), "s"(ad), "s"(soff) : "memory");
        } else {
          if (wave < 4) {
            const uint32_t soff = uint32_t(h * 64) + soff_w;
            asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                         : : "v"(av0), "s"(m0_b + boff), "s"(ad), "s"(soff) : "memory");
          }
        }
      } else {
        const uint32_t soff0 = uint32_t(h * 64) + soff_w;
        const uint32_t m0 = m0_b + boff;
        asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dword %0, %2, %3 offen lds\n"
                     : : "v"(av0), "s"(m0), "s"(ad), "s"(soff0) : "memory");
        if constexpr (NW == 4) {
          asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dword %0, %2, %3 offen lds\n"
                       : : "v"(av0), "s"(m0 + 1024u), "s"(ad), "s"(soff0 + 64u) : "memory");
        }
      }
      __builtin_amdgcn_sched_barrier(0);
    };

    auto read_a = [&](N32Word (&x0)[M_TILES], N32Word (&x1)[M_TILES], int buf) __attribute__((always_inline)) {
      const uint32_t boff = uint32_t(buf) * BUF_BYTES;
      if constexpr (M_TILES == 2) {
        asm volatile(
            "ds_read_b128 %0, %4 offset:0\n\t"
            "ds_read_b128 %1, %4 offset:1024\n\t"
            "ds_read_b128 %2, %4 offset:2048\n\t"
            "ds_read_b128 %3, %4 offset:3072\n\t"
            "s_waitcnt lgkmcnt(0)\n"
            : "=&v"(x0[0]), "=&v"(x0[1]), "=&v"(x1[0]), "=&v"(x1[1]) : "v"(rd_off_swiz + boff) : "memory");
      } else {
        asm volatile(
            "ds_read_b128 %0, %2 offset:0\n\t"
            "ds_read_b128 %1, %2 offset:1024\n\t"
            "s_waitcnt lgkmcnt(0)\n"
            : "=&v"(x0[0]), "=&v"(x1[0]) : "v"(rd_off_lin + boff) : "memory");
      }
      __builtin_amdgcn_sched_barrier(0);
    };

    I32x4 sum[M_TILES][2] = {};
    N32Word b_cur0, b_cur1, b_nxt0, b_nxt1;
    uint32_t sel_cur = 0u, sel_nxt = 0u;

    // Preload half-0 (kp=0, kh=0..1) into buf 0; selector lands in sel_nxt (branchless loop).
    stage128(0, 0);
    b_cur0 = load_b_tile(bd, b_lane, b_base0);
    b_cur1 = load_b_tile(bd, b_lane, 16384u + b_base0);
    sel_nxt = load_sel_u32(sd, s_lane, s_base0);
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(3)\n\ts_barrier\n" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);

    uint32_t k4 = 0u, s4 = 0u;
#pragma unroll 1
    for (int kp = 0; kp < kps256; ++kp) {
      const bool has_nxt_kp = (kp + 1 < kps256);
      // ---- Half 0 (buf 0 -> prefetch Half 1 into buf 1) ----
      {
        N32Word x0[M_TILES], x1[M_TILES];
        read_a(x0, x1, 0);
        stage128(kp * 4 + 2, 1);
        b_nxt0 = load_b_tile(bd, b_lane, k4 + 32768u + b_base0);
        b_nxt1 = load_b_tile(bd, b_lane, k4 + 49152u + b_base0);
        __builtin_amdgcn_sched_barrier(0);
        sel_cur = sel_nxt >> sel_kbit;
        decode_lut_dot_m<M_TILES, 0>(x0, b_cur0, sel_cur, lut_lds, sum);
        decode_lut_dot_m<M_TILES, 1>(x1, b_cur1, sel_cur, lut_lds, sum);
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(2)\n\ts_barrier\n" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
      }
      // ---- Half 1 (buf 1 -> prefetch next kp Half 0 into buf 0) ----
      {
        N32Word x0[M_TILES], x1[M_TILES];
        read_a(x0, x1, 1);
        k4 += b_k4_stride;
        s4 += s_k4_stride;
        if (has_nxt_kp) {
          stage128(kp * 4 + 4, 0);
          b_cur0 = load_b_tile(bd, b_lane, k4 + b_base0);
          b_cur1 = load_b_tile(bd, b_lane, k4 + 16384u + b_base0);
          sel_nxt = load_sel_u32(sd, s_lane, s4 + s_base0);
          __builtin_amdgcn_sched_barrier(0);
        }
        decode_lut_dot_m<M_TILES, 2>(x0, b_nxt0, sel_cur, lut_lds, sum);
        decode_lut_dot_m<M_TILES, 3>(x1, b_nxt1, sel_cur, lut_lds, sum);
        if (has_nxt_kp) {
          __builtin_amdgcn_sched_barrier(0);
          asm volatile("s_waitcnt vmcnt(3)\n\ts_barrier\n" ::: "memory");
          __builtin_amdgcn_sched_barrier(0);
        }
      }
    }

    const int c = col + wave * 32 + g * 8;
    const float* sb_e = channel_scale + int64_t(expert) * n + c;
    float bs[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) bs[i] = sb_e[i];

    const uint64_t c_span = uint64_t(m_valid) * uint64_t(n) * sizeof(Out);
    const bool use_buf = (c_span <= 0xffffffffull) && ((reinterpret_cast<uintptr_t>(output) & 15) == 0);
    const N32Word cr = prefill_rsrc_c(output + row_base * n, uint32_t(c_span));

#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      const int r_local = mi * 16 + r;
      if (r_local < m_valid) {
        const float as = token_scale[row_base + r_local];
        union OutVec { U16x8 v16; uint32_t u32[4]; } out_v;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          out_v.u32[j] = pack_out_pair<Out>(
              float(sum[mi][0][j]) * as * bs[2 * j + 0],
              float(sum[mi][1][j]) * as * bs[2 * j + 1]);
        }
        if (use_buf) {
          const uint32_t c_off = (uint32_t(r_local) * uint32_t(n) + uint32_t(c)) * uint32_t(sizeof(Out));
          asm volatile("buffer_store_dwordx4 %0, %1, %2, 0 offen slc\n"
                       : : "v"(out_v.v16), "v"(c_off), "s"(cr) : "memory");
        } else {
          Out* dst = output + (row_base + r_local) * n + c;
          const Out* elems = reinterpret_cast<const Out*>(&out_v);
#pragma unroll
          for (int i = 0; i < 8; ++i) dst[i] = elems[i];
        }
      }
    }
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    sync_cta();
  }
}

// ============================================================================
// 3. PREFILL STATIC & SLIDER BM=128 (NW=4/8) + BM=256 (2x4 8-wave)
//    Direct 16B XOR-swizzled A-DMA (`buffer_load_dwordx4 ... offen lds`).
//    Built with `aicc -mllvm -support-768-vgprs=true` (0 VGPR spills).
// ============================================================================

template <int M_TILES, int BUF>
__device__ __forceinline__ void prefill_read_a_lds(PrefillReg16 (&a_reg)[M_TILES], uint32_t lds_base, int row, int cg) {
  const uint32_t off = lds_base + uint32_t(BUF * 8192 + row * 64 + ((cg ^ ((row >> 1) & 3)) * 16));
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

template <int M_TILES, int NG, int GRP, bool FIRST>
__device__ __forceinline__ void prefill_mma_half(
    const PrefillReg16 (&a_reg)[M_TILES], const I32x2 (&bd)[4], I32x4 (&acc)[M_TILES][4]) {
  constexpr int HALF_M = (M_TILES + 1) / 2;
  constexpr int MI_START = GRP * HALF_M;
  constexpr int MI_END = (GRP + 1) * HALF_M < M_TILES ? (GRP + 1) * HALF_M : M_TILES;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
#pragma unroll
    for (int mi = MI_START; mi < MI_END; ++mi) {
      if constexpr (FIRST) {
        acc[mi][NG * 2 + p] = mmac_i8(a_reg[mi].half[0], bd[p * 2 + 0], I32x4{0, 0, 0, 0});
      } else {
        acc[mi][NG * 2 + p] = mmac_i8(a_reg[mi].half[0], bd[p * 2 + 0], acc[mi][NG * 2 + p]);
      }
    }
  }
#pragma unroll
  for (int p = 0; p < 2; ++p) {
#pragma unroll
    for (int mi = MI_START; mi < MI_END; ++mi) {
      acc[mi][NG * 2 + p] = mmac_i8(a_reg[mi].half[1], bd[p * 2 + 1], acc[mi][NG * 2 + p]);
    }
  }
}

template <int N_WAVES, int M_TILES, int CUR, int KH, bool FIRST, bool USE_LDS>
__device__ __forceinline__ void prefill_lut_k_step(
    int s, int stages, uint32_t next_b_soff, uint32_t next_s_soff,
    uint32_t lds_base, int wave, int row, int cg, int sel_kbit,
    uint32_t av0, uint32_t av1, N32Word ar,
    uint32_t b_lane, N32Word br, uint32_t s_lane, N32Word sr,
    const uint4* __restrict__ lut_lds,
    PrefillReg16 (&a_reg)[M_TILES],
    N32Word (&packed)[2][2],
    uint32_t (&sel_cur)[2],
    uint32_t (&sel_nxt)[2],
    I32x4 (&acc)[M_TILES][4]) {
  constexpr int NXT = CUR ^ 1;
  constexpr int HALF_M = (M_TILES + 1) / 2;
  I32x2 bd[4];

  prefill_read_a_lds<M_TILES, CUR>(a_reg, lds_base, row, cg);
  N32Word* r = packed[CUR];
  if constexpr (KH == 0 && !FIRST) {
    asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(r[0]), "+v"(r[1]), "+v"(sel_nxt[0]), "+v"(sel_nxt[1]) :: "memory");
    sel_cur[0] = sel_nxt[0] >> sel_kbit;
    sel_cur[1] = sel_nxt[1] >> sel_kbit;
  } else {
    asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(r[0]), "+v"(r[1]) :: "memory");
  }
  __builtin_amdgcn_sched_barrier(0);

  if (s + 1 < stages) {
    const uint32_t soff_a = uint32_t((s + 1) * 64);
    const uint32_t buf_base = lds_base + uint32_t(((s + 1) & 1) * 8192);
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
    load_b_pair(packed[NXT], b_lane, br, next_b_soff);
    if constexpr (KH == 3) {
      load_sel_pair(sel_nxt, s_lane, sr, next_s_soff);
    }
  }

  if constexpr (USE_LDS) {
    asm volatile("s_waitcnt lgkmcnt(%0)\n" : : "n"(M_TILES - HALF_M) : "memory");
    decode_lut_b_pair<USE_LDS, KH>(packed[CUR][0], sel_cur[0], lut_lds, bd);
  } else {
    decode_lut_b_pair<USE_LDS, KH>(packed[CUR][0], sel_cur[0], lut_lds, bd);
    asm volatile("s_waitcnt lgkmcnt(%0)\n" : : "n"(M_TILES - HALF_M) : "memory");
  }
  __builtin_amdgcn_sched_barrier(0);
  prefill_mma_half<M_TILES, 0, 0, FIRST>(a_reg, bd, acc);
  asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  prefill_mma_half<M_TILES, 0, 1, FIRST>(a_reg, bd, acc);

  decode_lut_b_pair<USE_LDS, KH>(packed[CUR][1], sel_cur[1], lut_lds, bd);
  prefill_mma_half<M_TILES, 1, 0, FIRST>(a_reg, bd, acc);
  prefill_mma_half<M_TILES, 1, 1, FIRST>(a_reg, bd, acc);

  if (s + 1 < stages) {
    if constexpr (KH == 3) {
      asm volatile("s_waitcnt vmcnt(4)\n" ::: "memory");
      sync_cta();
    } else {
      asm volatile("s_waitcnt vmcnt(2)\n" ::: "memory");
      sync_cta();
    }
  }
}

template <typename Out, int N_WAVES, int M_TILES, uint32_t B_FLAGS, bool USE_LDS>
__device__ __forceinline__ void compute_lut_bm128_n32(
    const int8_t* __restrict__ a_ptr,
    const N32Word* __restrict__ b_ptr,
    const uint32_t* __restrict__ sel_ptr,
    const float* __restrict__ sa_ptr,
    const float* __restrict__ sb_ptr,
    Out* __restrict__ c_ptr,
    int expert, int m_start, int m_valid, int bx, int n, int k,
    uint8_t* smem, const uint4* __restrict__ lut_lds) {
  constexpr int BN = N_WAVES * 64;
  const int tid = int(threadIdx.x);
  const int lane = tid & 63;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int row = lane & 15;
  const int cg = lane >> 4;
  const int sel_kbit = (cg >> 1) << 1;
  const uint32_t lds_base = uint32_t(reinterpret_cast<uintptr_t>(smem));

  N32Word ar = prefill_rsrc_a(a_ptr + int64_t(m_start) * k, k, uint32_t(m_valid) * uint32_t(k));
  uint32_t av0 = 0, av1 = 0;
  if constexpr (N_WAVES == 8) {
    const int r0 = tid >> 2;
    const int cr0 = r0 < m_valid ? r0 : (m_valid - 1);
    av0 = uint32_t(cr0) * uint32_t(k) + uint32_t(((tid & 3) ^ ((r0 >> 1) & 3)) * 16);
  } else {
    const int r0 = tid >> 2;
    const int r1 = r0 + 64;
    const int cr0 = r0 < m_valid ? r0 : (m_valid - 1);
    const int cr1 = r1 < m_valid ? r1 : (m_valid - 1);
    av0 = uint32_t(cr0) * uint32_t(k) + uint32_t(((tid & 3) ^ ((r0 >> 1) & 3)) * 16);
    av1 = uint32_t(cr1) * uint32_t(k) + uint32_t(((tid & 3) ^ ((r1 >> 1) & 3)) * 16);
  }

  const int n32 = n >> 5;
  const int stages = k >> 6;
  const int kps256 = k >> 8;
  const N32Word br = prefill_rsrc_b<B_FLAGS>(b_ptr + int64_t(expert) * stages * n32 * 64);
  const N32Word sr = prefill_rsrc_b<B_FLAGS>(sel_ptr + int64_t(expert) * kps256 * n32 * 16);
  const uint32_t b_lane = uint32_t(lane * 16);
  const uint32_t s_lane = uint32_t(row * 4);

  const int n_tile_base = bx * (N_WAVES * 2) + wave * 2;
  const uint32_t b_n_base_bytes = uint32_t(__builtin_amdgcn_readfirstlane(
      uint32_t(((n_tile_base >> 4) * 64 + (n_tile_base & 15)) * 1024)));
  const uint32_t b_k4_stride_bytes = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t((n32 << 2) * 1024)));
  const uint32_t s_n_base_bytes = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(n_tile_base * 64)));
  const uint32_t s_k4_stride_bytes = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(n32 * 64)));

  I32x4 acc[M_TILES][4];
  N32Word packed[2][2];
  PrefillReg16 a_reg[M_TILES];
  uint32_t sel_cur[2], sel_nxt[2];

  // Stage 0 preload
  if constexpr (N_WAVES == 8) {
    if (wave < M_TILES) {
      const uint32_t m0 = lds_base + uint32_t(wave * 1024);
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, 0 offen lds\n"
                   : : "v"(av0), "s"(m0), "s"(ar) : "memory");
    }
  } else {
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
  }
  __builtin_amdgcn_sched_barrier(0);
  load_b_pair(packed[0], b_lane, br, b_n_base_bytes);
  load_sel_pair(sel_cur, s_lane, sr, s_n_base_bytes);
  asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
  sel_cur[0] >>= sel_kbit;
  sel_cur[1] >>= sel_kbit;
  sync_cta();

  uint32_t k4_base = b_n_base_bytes;
  uint32_t s4_base = s_n_base_bytes;
  prefill_lut_k_step<N_WAVES, M_TILES, 0, 0, true, USE_LDS>(
      0, stages, k4_base + 16384u, 0u, lds_base, wave, row, cg, sel_kbit, av0, av1, ar, b_lane, br, s_lane, sr, lut_lds, a_reg, packed, sel_cur, sel_nxt, acc);
  prefill_lut_k_step<N_WAVES, M_TILES, 1, 1, false, USE_LDS>(
      1, stages, k4_base + 32768u, 0u, lds_base, wave, row, cg, sel_kbit, av0, av1, ar, b_lane, br, s_lane, sr, lut_lds, a_reg, packed, sel_cur, sel_nxt, acc);
  prefill_lut_k_step<N_WAVES, M_TILES, 0, 2, false, USE_LDS>(
      2, stages, k4_base + 49152u, 0u, lds_base, wave, row, cg, sel_kbit, av0, av1, ar, b_lane, br, s_lane, sr, lut_lds, a_reg, packed, sel_cur, sel_nxt, acc);
  k4_base += b_k4_stride_bytes;
  s4_base += s_k4_stride_bytes;
  prefill_lut_k_step<N_WAVES, M_TILES, 1, 3, false, USE_LDS>(
      3, stages, k4_base, s4_base, lds_base, wave, row, cg, sel_kbit, av0, av1, ar, b_lane, br, s_lane, sr, lut_lds, a_reg, packed, sel_cur, sel_nxt, acc);

#pragma unroll 1
  for (int s = 4; s < stages; s += 4) {
    prefill_lut_k_step<N_WAVES, M_TILES, 0, 0, false, USE_LDS>(
        s + 0, stages, k4_base + 16384u, 0u, lds_base, wave, row, cg, sel_kbit, av0, av1, ar, b_lane, br, s_lane, sr, lut_lds, a_reg, packed, sel_cur, sel_nxt, acc);
    prefill_lut_k_step<N_WAVES, M_TILES, 1, 1, false, USE_LDS>(
        s + 1, stages, k4_base + 32768u, 0u, lds_base, wave, row, cg, sel_kbit, av0, av1, ar, b_lane, br, s_lane, sr, lut_lds, a_reg, packed, sel_cur, sel_nxt, acc);
    prefill_lut_k_step<N_WAVES, M_TILES, 0, 2, false, USE_LDS>(
        s + 2, stages, k4_base + 49152u, 0u, lds_base, wave, row, cg, sel_kbit, av0, av1, ar, b_lane, br, s_lane, sr, lut_lds, a_reg, packed, sel_cur, sel_nxt, acc);
    k4_base += b_k4_stride_bytes;
    s4_base += s_k4_stride_bytes;
    prefill_lut_k_step<N_WAVES, M_TILES, 1, 3, false, USE_LDS>(
        s + 3, stages, k4_base, s4_base, lds_base, wave, row, cg, sel_kbit, av0, av1, ar, b_lane, br, s_lane, sr, lut_lds, a_reg, packed, sel_cur, sel_nxt, acc);
  }

  const int col_base = bx * BN + wave * 64;
  if (col_base >= n) return;
  const float* sb_e = sb_ptr + int64_t(expert) * n + col_base;

  const uint64_t c_span = uint64_t(m_valid) * uint64_t(n) * sizeof(Out);
  const bool use_buf = (c_span <= 0xffffffffull) && ((reinterpret_cast<uintptr_t>(c_ptr) & 15) == 0);
  const N32Word cr = prefill_rsrc_c(c_ptr + int64_t(m_start) * n, uint32_t(c_span));

#pragma unroll
  for (int nh = 0; nh < 2; ++nh) {
    const int c_local = nh * 32 + cg * 8;
    const int c = col_base + c_local;
    float bs[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) bs[i] = sb_e[c_local + i];
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      const int r_local = mi * 16 + row;
      if (r_local < m_valid) {
        const float as = sa_ptr[int64_t(m_start) + r_local];
        union OutVec { U16x8 v16; uint32_t u32[4]; } out_v;
#pragma unroll
        for (int r_i = 0; r_i < 4; ++r_i) {
          const float v0 = float(acc[mi][nh * 2 + 0][r_i]) * as * bs[2 * r_i + 0];
          const float v1 = float(acc[mi][nh * 2 + 1][r_i]) * as * bs[2 * r_i + 1];
          out_v.u32[r_i] = pack_out_pair<Out>(v0, v1);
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

template <typename Out, typename Count, int N_WAVES, int GROUP_N, uint32_t B_FLAGS, int LAY_MODE, bool USE_LDS>
__global__ __launch_bounds__(N_WAVES * 64, N_WAVES == 8 ? 2 : 3)
void kernel_lut_bm128_n32(
    const int8_t* __restrict__ a, const N32Word* __restrict__ b, const uint32_t* __restrict__ sel,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  const uint4* lut_lds = nullptr;
  if constexpr (USE_LDS) {
    uint4* l = reinterpret_cast<uint4*>(smem + 16384u);
    init_lut_lds(l, int(threadIdx.x));
    __syncthreads();
    lut_lds = l;
  }
  constexpr int BN = N_WAVES * 64;
  const int n_blocks = (n + BN - 1) / BN;
  int expert, m_start, m_valid, bx, total_tasks;
  resolve_task_swizzled<Count, 128, 7, LAY_MODE, false>(
      layout, rows_or_cap, experts, n_blocks, GROUP_N, int(blockIdx.x),
      expert, m_start, m_valid, bx, total_tasks);
  if (expert < 0) return;

  if (m_valid > 64) {
    compute_lut_bm128_n32<Out, N_WAVES, 8, B_FLAGS, USE_LDS>(a, b, sel, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem, lut_lds);
  } else if (m_valid > 32) {
    compute_lut_bm128_n32<Out, N_WAVES, 4, B_FLAGS, USE_LDS>(a, b, sel, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem, lut_lds);
  } else if (m_valid > 16) {
    compute_lut_bm128_n32<Out, N_WAVES, 2, B_FLAGS, USE_LDS>(a, b, sel, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem, lut_lds);
  } else {
    compute_lut_bm128_n32<Out, N_WAVES, 1, B_FLAGS, USE_LDS>(a, b, sel, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem, lut_lds);
  }
}

template <typename Out, typename Count, int N_WAVES, int GROUP_N, uint32_t B_FLAGS, int LAY_MODE, bool USE_LDS>
__global__ __launch_bounds__(N_WAVES * 64, N_WAVES == 8 ? 1 : 3)
void kernel_lut_slider_bm128_n32(
    const int8_t* __restrict__ a, const N32Word* __restrict__ b, const uint32_t* __restrict__ sel,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  const uint4* lut_lds = nullptr;
  if constexpr (USE_LDS) {
    uint4* l = reinterpret_cast<uint4*>(smem + 16384u);
    init_lut_lds(l, int(threadIdx.x));
    __syncthreads();
    lut_lds = l;
  }
  constexpr int BN = N_WAVES * 64;
  const int n_blocks = (n + BN - 1) / BN;
  for (int task = int(blockIdx.x); ; task += int(gridDim.x)) {
    int expert, m_start, m_valid, bx, total_tasks;
    resolve_task_swizzled<Count, 128, 7, LAY_MODE>(
        layout, rows_or_cap, experts, n_blocks, GROUP_N, task,
        expert, m_start, m_valid, bx, total_tasks);
    if (expert < 0) break;
    if constexpr (N_WAVES == 8) {
      compute_lut_bm128_n32<Out, N_WAVES, 8, B_FLAGS, USE_LDS>(a, b, sel, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem, lut_lds);
    } else if (m_valid > 64) {
      compute_lut_bm128_n32<Out, N_WAVES, 8, B_FLAGS, USE_LDS>(a, b, sel, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem, lut_lds);
    } else if (m_valid > 32) {
      compute_lut_bm128_n32<Out, N_WAVES, 4, B_FLAGS, USE_LDS>(a, b, sel, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem, lut_lds);
    } else if (m_valid > 16) {
      compute_lut_bm128_n32<Out, N_WAVES, 2, B_FLAGS, USE_LDS>(a, b, sel, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem, lut_lds);
    } else {
      compute_lut_bm128_n32<Out, N_WAVES, 1, B_FLAGS, USE_LDS>(a, b, sel, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem, lut_lds);
    }
    sync_cta();
  }
}

// ============================================================================
// 4. Register-B 1x8-Wave BM=256 x BN=256 x BK=64 Prefill Kernel
//    Exact 32 KB double-buffered A LDS (`__launch_bounds__(512, 2)`, <=188 VGPRs,
//    2 CTAs/CU = 16 waves/CU, 1 barrier per K=64, 5-VALU table build + 5-VALU unpack).
//    Dynamic M-tail trimming (M_TILES in {16, 14, 12, 10, 8, 6, 4, 2, 1}):
//      - Full tiles (m_valid > 224): exact 32 KB A LDS + 5-VALU register table builder
//      - Tail tiles (m_valid <= 224): skips unused A-DMAs & MMACs and reuses
//        the free 64 B at smem+32704 as `lut_lds[4]` (avoids table-build VALU).
// ============================================================================

template <int OFF>
__device__ __forceinline__ void read_a2_bm256_imm(PrefillReg16 (&ar)[2], uint32_t off) {
  asm volatile(
      "ds_read_b128 %0, %2 offset:%3\n\t"
      "ds_read_b128 %1, %2 offset:%4\n"
      : "=&v"(ar[0].u4), "=&v"(ar[1].u4)
      : "v"(off), "i"(OFF), "i"(OFF + 1024) : "memory");
}

template <int OFF>
__device__ __forceinline__ void read_a1_bm256_imm(PrefillReg16& ar, uint32_t off) {
  asm volatile(
      "ds_read_b128 %0, %1 offset:%2\n"
      : "=&v"(ar.u4)
      : "v"(off), "i"(OFF) : "memory");
}

template <typename Out, uint32_t B_FLAGS, int M_TILES>
__device__ __forceinline__ void compute_lut_bm256_1x8_n32(
    const int8_t* __restrict__ a_ptr, const N32Word* __restrict__ b_ptr, const uint32_t* __restrict__ sel_ptr,
    const float* __restrict__ sa_ptr, const float* __restrict__ sb_ptr,
    Out* __restrict__ c_ptr, uint8_t* smem,
    int expert, int m_start, int m_valid, int bx, int n, int k) {
  constexpr bool USE_LDS_TAB = (M_TILES <= 14);
  constexpr int CHUNKS = (M_TILES + 1) / 2;  // 1..8
  constexpr uint32_t BUF_BYTES = USE_LDS_TAB ? uint32_t(M_TILES * 1024) : 16384u;

  const int tid = int(threadIdx.x);
  const int lane = tid & 63;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int row = lane & 15;
  const int cg = lane >> 4;
  const uint32_t sel_kbit = uint32_t((cg >> 1) << 1);

  const uint4* lut_lds = reinterpret_cast<const uint4*>(smem + 32704u);
  if constexpr (USE_LDS_TAB) {
    init_lut_lds(reinterpret_cast<uint4*>(smem + 32704u), tid);
    __syncthreads();
  }

  uint32_t v_ff = 0, v_ffff00 = 0, v_feff0000 = 0;
  if constexpr (!USE_LDS_TAB) {
    asm volatile(
        "v_mov_b32 %0, 0x000000ff\n\t"
        "v_mov_b32 %1, 0xffffff00\n\t"
        "v_mov_b32 %2, 0xfeff0000\n"
        : "=v"(v_ff), "=v"(v_ffff00), "=v"(v_feff0000));
  }
  const uint64_t s_pair = (uint64_t(0xfcfe0100u) << 32) | uint64_t(0x23020100u);
  const uint32_t s_1fff = uint32_t(__builtin_amdgcn_readfirstlane(0x1fffffffu));
  const uint32_t s_ff000080 = uint32_t(__builtin_amdgcn_readfirstlane(0xff000080u));
  const uint32_t s_t0hi = uint32_t(__builtin_amdgcn_readfirstlane(0xf3f7fa04u));
  const uint32_t s_t1hi = uint32_t(__builtin_amdgcn_readfirstlane(0x0c0805fcu));

  const uint32_t a_base = uint32_t(reinterpret_cast<uintptr_t>(smem));
  const int safe_max = m_valid > 0 ? (m_valid - 1) : 0;
  const N32Word ar = prefill_rsrc_a(a_ptr + int64_t(m_start) * k, k, uint32_t(m_valid) * uint32_t(k));
  const int r0 = tid >> 2;
  const int r1 = r0 + 128;
  const uint32_t av0 = uint32_t(r0 < m_valid ? r0 : safe_max) * uint32_t(k) + uint32_t(((tid & 3) ^ ((r0 >> 1) & 3)) * 16);
  const uint32_t av1 = uint32_t(r1 < m_valid ? r1 : safe_max) * uint32_t(k) + uint32_t(((tid & 3) ^ ((r1 >> 1) & 3)) * 16);
  const uint32_t a_rd_off0 = a_base + uint32_t(row * 64 + ((cg ^ ((row >> 1) & 3)) * 16));

  const int n32 = n >> 5;
  const int stages = k >> 6;
  const int kps256 = k >> 8;
  const N32Word br = prefill_rsrc_b<B_FLAGS>(b_ptr + int64_t(expert) * stages * n32 * 64);
  const N32Word sr = prefill_rsrc_b<B_FLAGS>(sel_ptr + int64_t(expert) * kps256 * n32 * 16);

  const int my_nt = bx * 8 + wave;
  const uint32_t b_lane = uint32_t(lane * 16);
  const uint32_t s_lane = uint32_t(row * 4);
  const uint32_t b_n_base = uint32_t(__builtin_amdgcn_readfirstlane(((my_nt >> 4) * 64 + (my_nt & 15)) * 1024));
  const uint32_t b_k4_stride = uint32_t(__builtin_amdgcn_readfirstlane((n32 << 2) * 1024));
  const uint32_t s_n_base = uint32_t(__builtin_amdgcn_readfirstlane(my_nt * 64));
  const uint32_t s_k4_stride = uint32_t(__builtin_amdgcn_readfirstlane(n32 * 64));

  auto issue_a = [&](uint32_t nb, uint32_t sa) __attribute__((always_inline)) {
    if constexpr (M_TILES >= 8) {
      const uint32_t m0 = nb + uint32_t(wave * 1024);
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n" : : "v"(av0), "s"(m0), "s"(ar), "s"(sa) : "memory");
    } else {
      if (wave < M_TILES) {
        const uint32_t m0 = nb + uint32_t(wave * 1024);
        asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n" : : "v"(av0), "s"(m0), "s"(ar), "s"(sa) : "memory");
      }
    }
    if constexpr (M_TILES == 16) {
      const uint32_t m1 = nb + uint32_t((wave + 8) * 1024);
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n" : : "v"(av1), "s"(m1), "s"(ar), "s"(sa) : "memory");
    } else if constexpr (M_TILES > 8) {
      if (wave < (M_TILES - 8)) {
        const uint32_t m1 = nb + uint32_t((wave + 8) * 1024);
        asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n" : : "v"(av1), "s"(m1), "s"(ar), "s"(sa) : "memory");
      }
    }
  };

  I32x4 acc[M_TILES][2];
  N32Word pk[2];
  uint32_t sel_cur = 0u, sel_nxt = 0u;

  {
    issue_a(a_base, 0u);
    asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen\n" : "=v"(pk[0]) : "v"(b_lane), "s"(br), "s"(b_n_base) : "memory");
    sel_cur = load_sel_u32(sr, s_lane, s_n_base);
    asm volatile("s_waitcnt vmcnt(2)\n" ::: "memory");
    sync_cta();
    asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(pk[0]), "+v"(sel_cur) :: "memory");
    asm volatile("v_lshrrev_b32 %0, %1, %0\n" : "+v"(sel_cur) : "v"(sel_kbit));
  }

  uint32_t k4_base = b_n_base;
  uint32_t s4_base = s_n_base;

  #define STEP_BM256_LUT(s_idx_, cur_buf_, kh_, nxt_b_, nxt_s_, first_flag_) do { \
    const bool _has_nxt = ((s_idx_) + 1 < stages); \
    const uint32_t _ao0 = a_rd_off0 + uint32_t((cur_buf_) * BUF_BYTES); \
    if constexpr ((kh_) == 0 && !(first_flag_)) { \
      asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(pk[(cur_buf_)]), "+v"(sel_nxt) :: "memory"); \
      sel_cur = sel_nxt; \
      asm volatile("v_lshrrev_b32 %0, %1, %0\n" : "+v"(sel_cur) : "v"(sel_kbit)); \
    } else if constexpr (!(first_flag_)) { \
      asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(pk[(cur_buf_)]) :: "memory"); \
    } \
    PrefillReg16 _ar[2][2]; \
    I32x2 _bd[4]; \
    if constexpr (USE_LDS_TAB) { \
      const uint4 _t0 = lut_lds[(sel_cur >> (4 * (kh_))) & 3u]; \
      const uint4 _t1 = lut_lds[(sel_cur >> (16 + 4 * (kh_))) & 3u]; \
      if constexpr (M_TILES == 1) read_a1_bm256_imm<0>(_ar[0][0], _ao0); \
      else read_a2_bm256_imm<0>(_ar[0], _ao0); \
      unpack16_lut_pair(pk[(cur_buf_)][0], pk[(cur_buf_)][1], _t0, _bd[0], _bd[1]); \
      unpack16_lut_pair(pk[(cur_buf_)][2], pk[(cur_buf_)][3], _t1, _bd[2], _bd[3]); \
    } else { \
      { \
        uint32_t _tv0; \
        if constexpr ((kh_) == 0) _tv0 = sel_cur & 3u; \
        else asm volatile("v_bfe_u32 %0, %1, %2, 2\n" : "=v"(_tv0) : "v"(sel_cur), "i"(4 * (kh_))); \
        const uint4 _t0 = fetch_lut_tab5_5op(_tv0, s_pair, v_ff, v_ffff00, v_feff0000, s_1fff, s_ff000080, s_t0hi, s_t1hi); \
        unpack16_lut_pair(pk[(cur_buf_)][0], pk[(cur_buf_)][1], _t0, _bd[0], _bd[1]); \
      } \
      read_a2_bm256_imm<0>(_ar[0], _ao0); \
      { \
        uint32_t _tv1; \
        asm volatile("v_bfe_u32 %0, %1, %2, 2\n" : "=v"(_tv1) : "v"(sel_cur), "i"(16 + 4 * (kh_))); \
        const uint4 _t1 = fetch_lut_tab5_5op(_tv1, s_pair, v_ff, v_ffff00, v_feff0000, s_1fff, s_ff000080, s_t0hi, s_t1hi); \
        unpack16_lut_pair(pk[(cur_buf_)][2], pk[(cur_buf_)][3], _t1, _bd[2], _bd[3]); \
      } \
    } \
    if (_has_nxt) { \
      const uint32_t _sa = uint32_t(((s_idx_) + 1) * 64); \
      const uint32_t _nb = a_base + uint32_t(((cur_buf_) ^ 1) * BUF_BYTES); \
      issue_a(_nb, _sa); \
      const uint32_t _nb_s = (nxt_b_); \
      asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen\n" : "=v"(pk[(cur_buf_) ^ 1]) : "v"(b_lane), "s"(br), "s"(_nb_s) : "memory"); \
      if constexpr ((kh_) == 3) sel_nxt = load_sel_u32(sr, s_lane, (nxt_s_)); \
    } \
    if constexpr (CHUNKS >= 2) { \
      read_a2_bm256_imm<2048>(_ar[1], _ao0); \
    } \
    auto _step_c = [&](auto _idx) __attribute__((always_inline)) { \
      constexpr int _c = decltype(_idx)::value; \
      if constexpr (_c < CHUNKS) { \
        constexpr int _p = _c & 1; \
        if constexpr (_c < CHUNKS - 1) asm volatile("s_waitcnt lgkmcnt(2)\n" ::: "memory"); \
        else asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory"); \
        constexpr int _cnt = (M_TILES == 1) ? 1 : 2; \
        _Pragma("unroll") for (int _i = 0; _i < _cnt; ++_i) { \
          acc[_c * 2 + _i][0] = mmac_i8(_ar[_p][_i].half[0], _bd[0], (first_flag_) ? I32x4{0,0,0,0} : acc[_c * 2 + _i][0]); \
          acc[_c * 2 + _i][1] = mmac_i8(_ar[_p][_i].half[0], _bd[2], (first_flag_) ? I32x4{0,0,0,0} : acc[_c * 2 + _i][1]); \
          acc[_c * 2 + _i][0] = mmac_i8(_ar[_p][_i].half[1], _bd[1], acc[_c * 2 + _i][0]); \
          acc[_c * 2 + _i][1] = mmac_i8(_ar[_p][_i].half[1], _bd[3], acc[_c * 2 + _i][1]); \
        } \
        if constexpr (_c < CHUNKS - 2) read_a2_bm256_imm<(_c + 2) * 2048>(_ar[_p], _ao0); \
      } \
    }; \
    _step_c(std::integral_constant<int, 0>{}); \
    _step_c(std::integral_constant<int, 1>{}); \
    _step_c(std::integral_constant<int, 2>{}); \
    _step_c(std::integral_constant<int, 3>{}); \
    _step_c(std::integral_constant<int, 4>{}); \
    _step_c(std::integral_constant<int, 5>{}); \
    _step_c(std::integral_constant<int, 6>{}); \
    _step_c(std::integral_constant<int, 7>{}); \
    if (_has_nxt) { \
      if constexpr ((kh_) == 3) asm volatile("s_waitcnt vmcnt(2)\n" ::: "memory"); \
      else asm volatile("s_waitcnt vmcnt(1)\n" ::: "memory"); \
      sync_cta(); \
    } \
  } while (0)

  STEP_BM256_LUT(0, 0, 0, k4_base + 16384u, 0u, true);
  STEP_BM256_LUT(1, 1, 1, k4_base + 32768u, 0u, false);
  STEP_BM256_LUT(2, 0, 2, k4_base + 49152u, 0u, false);
  k4_base += b_k4_stride;
  s4_base += s_k4_stride;
  STEP_BM256_LUT(3, 1, 3, k4_base, s4_base, false);

#pragma unroll 1
  for (int s = 4; s < stages; s += 4) {
    STEP_BM256_LUT(s + 0, 0, 0, k4_base + 16384u, 0u, false);
    STEP_BM256_LUT(s + 1, 1, 1, k4_base + 32768u, 0u, false);
    STEP_BM256_LUT(s + 2, 0, 2, k4_base + 49152u, 0u, false);
    k4_base += b_k4_stride;
    s4_base += s_k4_stride;
    STEP_BM256_LUT(s + 3, 1, 3, k4_base, s4_base, false);
  }
  #undef STEP_BM256_LUT

  const int col = my_nt * 32 + cg * 8;
  if (col >= n) return;
  const float* sb_e = sb_ptr + int64_t(expert) * n + col;
  float bs[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) bs[i] = sb_e[i];

  const uint64_t c_span = uint64_t(m_valid) * uint64_t(n) * sizeof(Out);
  const bool use_buf = (c_span <= 0xffffffffull) && ((reinterpret_cast<uintptr_t>(c_ptr) & 15) == 0);
  const N32Word cr = prefill_rsrc_c(c_ptr + int64_t(m_start) * n, uint32_t(c_span));

  if constexpr (M_TILES == 16) {
    if (m_valid == 256 && use_buf) {
#pragma unroll
      for (int mi = 0; mi < 16; ++mi) {
        const int r_loc = mi * 16 + row;
        const float as = sa_ptr[int64_t(m_start) + r_loc];
        union OutVec { U16x8 v16; uint32_t u32[4]; } out_v;
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
          out_v.u32[rr] = pack_out_pair<Out>(
              float(acc[mi][0][rr]) * as * bs[2 * rr + 0],
              float(acc[mi][1][rr]) * as * bs[2 * rr + 1]);
        }
        const uint32_t c_off = (uint32_t(r_loc) * uint32_t(n) + uint32_t(col)) * uint32_t(sizeof(Out));
        asm volatile("buffer_store_dwordx4 %0, %1, %2, 0 offen slc\n"
                     : : "v"(out_v.v16), "v"(c_off), "s"(cr) : "memory");
      }
      return;
    }
  }

#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
    const int r_loc = mi * 16 + row;
    if (r_loc < m_valid) {
      const float as = sa_ptr[int64_t(m_start) + r_loc];
      union OutVec { U16x8 v16; uint32_t u32[4]; } out_v;
#pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        out_v.u32[rr] = pack_out_pair<Out>(
            float(acc[mi][0][rr]) * as * bs[2 * rr + 0],
            float(acc[mi][1][rr]) * as * bs[2 * rr + 1]);
      }
      if (use_buf) {
        const uint32_t c_off = (uint32_t(r_loc) * uint32_t(n) + uint32_t(col)) * uint32_t(sizeof(Out));
        asm volatile("buffer_store_dwordx4 %0, %1, %2, 0 offen slc\n"
                     : : "v"(out_v.v16), "v"(c_off), "s"(cr) : "memory");
      } else {
        Out* dst = c_ptr + (int64_t(m_start) + r_loc) * n + col;
        const Out* elems = reinterpret_cast<const Out*>(&out_v);
#pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = elems[i];
      }
    }
  }
}

template <typename Out, typename Count, int GROUP_N, uint32_t B_FLAGS, int LAY_MODE>
__global__ __launch_bounds__(512, 2)
void kernel_lut_bm256_1x8_n32(
    const int8_t* __restrict__ a_ptr, const N32Word* __restrict__ b_ptr, const uint32_t* __restrict__ sel_ptr,
    const float* __restrict__ sa_ptr, const float* __restrict__ sb_ptr,
    Out* __restrict__ c_ptr, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  const int n_blocks = (n + 255) >> 8;
  int expert, m_start, m_valid, bx, total_tasks;
  resolve_task_swizzled<Count, 256, 8, LAY_MODE, false>(
      layout, rows_or_cap, experts, n_blocks, GROUP_N, int(blockIdx.x),
      expert, m_start, m_valid, bx, total_tasks);
  if (expert < 0) return;

  if (m_valid > 224) {
    compute_lut_bm256_1x8_n32<Out, B_FLAGS, 16>(a_ptr, b_ptr, sel_ptr, sa_ptr, sb_ptr, c_ptr, smem, expert, m_start, m_valid, bx, n, k);
  } else if (m_valid > 192) {
    compute_lut_bm256_1x8_n32<Out, B_FLAGS, 14>(a_ptr, b_ptr, sel_ptr, sa_ptr, sb_ptr, c_ptr, smem, expert, m_start, m_valid, bx, n, k);
  } else if (m_valid > 160) {
    compute_lut_bm256_1x8_n32<Out, B_FLAGS, 12>(a_ptr, b_ptr, sel_ptr, sa_ptr, sb_ptr, c_ptr, smem, expert, m_start, m_valid, bx, n, k);
  } else if (m_valid > 128) {
    compute_lut_bm256_1x8_n32<Out, B_FLAGS, 10>(a_ptr, b_ptr, sel_ptr, sa_ptr, sb_ptr, c_ptr, smem, expert, m_start, m_valid, bx, n, k);
  } else if (m_valid > 96) {
    compute_lut_bm256_1x8_n32<Out, B_FLAGS, 8>(a_ptr, b_ptr, sel_ptr, sa_ptr, sb_ptr, c_ptr, smem, expert, m_start, m_valid, bx, n, k);
  } else if (m_valid > 64) {
    compute_lut_bm256_1x8_n32<Out, B_FLAGS, 6>(a_ptr, b_ptr, sel_ptr, sa_ptr, sb_ptr, c_ptr, smem, expert, m_start, m_valid, bx, n, k);
  } else if (m_valid > 32) {
    compute_lut_bm256_1x8_n32<Out, B_FLAGS, 4>(a_ptr, b_ptr, sel_ptr, sa_ptr, sb_ptr, c_ptr, smem, expert, m_start, m_valid, bx, n, k);
  } else if (m_valid > 16) {
    compute_lut_bm256_1x8_n32<Out, B_FLAGS, 2>(a_ptr, b_ptr, sel_ptr, sa_ptr, sb_ptr, c_ptr, smem, expert, m_start, m_valid, bx, n, k);
  } else {
    compute_lut_bm256_1x8_n32<Out, B_FLAGS, 1>(a_ptr, b_ptr, sel_ptr, sa_ptr, sb_ptr, c_ptr, smem, expert, m_start, m_valid, bx, n, k);
  }
}

// ============================================================================
// 4B. 3-Tier On-Device Adaptive Masked Hybrid Kernel (HIP-Graph safe)
//     - Pure-cold (all live <= 16): BM=16 BK=128 (overlap) + adaptive Split-K4 tail
//     - Mixed / Skewed (arbitrary live in 0..capacity, E <= 256):
//         * Large  (live > 32)  : BM=64 BK=128 (reuses loaded weights across up to 64 rows)
//         * Medium (17..32)     : BM=32 BK=128
//         * Cold   (1..16)      : BM=16 BK=128
//     All tiers overlap pre-barrier weight loads with branchless selector prefetch and 64B LDS LUTs.
// ============================================================================

template <typename Out, int M_TILES>
__device__ __forceinline__ void masked_lut_hybrid_tile_bk128(
    const int8_t* __restrict__ input,
    const N32Word* __restrict__ weight,
    const uint32_t* __restrict__ sel_ptr,
    const float* __restrict__ token_scale,
    const float* __restrict__ channel_scale,
    Out* __restrict__ output,
    int expert, int64_t row_base, int m_valid, int col,
    int n, int k, int n32, int chunks, int kps256,
    int tid, int wave, int lane, int r, int g, int sel_kbit,
    uint32_t lds_base, uint32_t b_k4_stride, uint32_t s_k4_stride,
    uint32_t rd_off_swiz, uint32_t rd_off_lin,
    const uint4* __restrict__ lut_lds) {
  const N32Word ad = prefill_rsrc_a(input + row_base * k, k, uint32_t(m_valid) * uint32_t(k));
  const N32Word bd = prefill_rsrc_b<0x00800000u>(weight + int64_t(expert) * chunks * n32 * 64);
  const N32Word sd = prefill_rsrc_b<0u>(sel_ptr + int64_t(expert) * kps256 * n32 * 16);

  const int nt0 = (col >> 5) + wave;
  const int nt1 = nt0 + 4;
  const uint32_t b_base0 = uint32_t(__builtin_amdgcn_readfirstlane(((nt0 >> 4) * 64 + (nt0 & 15)) * 1024));
  const uint32_t b_base1 = uint32_t(__builtin_amdgcn_readfirstlane(((nt1 >> 4) * 64 + (nt1 & 15)) * 1024));
  const uint32_t s_base0 = uint32_t(__builtin_amdgcn_readfirstlane(nt0 * 64));
  const uint32_t s_base1 = uint32_t(__builtin_amdgcn_readfirstlane(nt1 * 64));
  const uint32_t b_lane = uint32_t(lane * 16);
  const uint32_t s_lane = uint32_t(r * 4);

  uint32_t av0 = 0, a_m0_base = 0, a_soff_wave = 0;
  if constexpr (M_TILES == 4) {
    const int rr = (tid & 255) >> 2;
    const int cr = rr < m_valid ? rr : (m_valid - 1);
    av0 = uint32_t(cr) * uint32_t(k) + uint32_t(((tid & 3) ^ ((rr >> 1) & 3)) * 16);
    a_m0_base = lds_base + uint32_t(wave * 1024);
  } else if constexpr (M_TILES == 2) {
    const int rr = (tid & 127) >> 2;
    const int cr = rr < m_valid ? rr : (m_valid - 1);
    av0 = uint32_t(cr) * uint32_t(k) + uint32_t(((tid & 3) ^ ((rr >> 1) & 3)) * 16);
    a_m0_base = lds_base + uint32_t(wave * 1024);
    a_soff_wave = uint32_t((wave >> 1) * 64);
  } else {
    const int rr = wave * 4 + g;
    const int cr = rr < m_valid ? rr : (m_valid - 1);
    av0 = uint32_t(cr) * uint32_t(k) + uint32_t(r * 4);
    a_m0_base = lds_base + uint32_t(wave * 256);
  }

  auto stage = [&](int h) __attribute__((always_inline)) {
    if constexpr (M_TILES == 4) {
      const uint32_t soff = uint32_t(h * 64);
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                   : : "v"(av0), "s"(a_m0_base), "s"(ad), "s"(soff) : "memory");
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                   : : "v"(av0), "s"(a_m0_base + 4096u), "s"(ad), "s"(soff + 64u) : "memory");
    } else if constexpr (M_TILES == 2) {
      const uint32_t soff = uint32_t(h * 64) + a_soff_wave;
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                   : : "v"(av0), "s"(a_m0_base), "s"(ad), "s"(soff) : "memory");
    } else {
      const uint32_t soff0 = uint32_t(h * 64);
      const uint32_t soff1 = soff0 + 64u;
      const uint32_t m0_1 = a_m0_base + 1024u;
      asm volatile(
          "s_mov_b32 m0, %1\n\t"
          "buffer_load_dword %0, %2, %3 offen lds\n\t"
          "s_mov_b32 m0, %4\n\t"
          "buffer_load_dword %0, %2, %5 offen lds\n"
          : : "v"(av0), "s"(a_m0_base), "s"(ad), "s"(soff0), "s"(m0_1), "s"(soff1) : "memory");
    }
    __builtin_amdgcn_sched_barrier(0);
  };

  auto read_a = [&](N32Word (&x0)[M_TILES], N32Word (&x1)[M_TILES]) __attribute__((always_inline)) {
    if constexpr (M_TILES == 4) {
      asm volatile(
          "ds_read_b128 %0, %8 offset:0\n\t"
          "ds_read_b128 %1, %8 offset:1024\n\t"
          "ds_read_b128 %2, %8 offset:2048\n\t"
          "ds_read_b128 %3, %8 offset:3072\n\t"
          "ds_read_b128 %4, %8 offset:4096\n\t"
          "ds_read_b128 %5, %8 offset:5120\n\t"
          "ds_read_b128 %6, %8 offset:6144\n\t"
          "ds_read_b128 %7, %8 offset:7168\n"
          : "=&v"(x0[0]), "=&v"(x0[1]), "=&v"(x0[2]), "=&v"(x0[3]),
            "=&v"(x1[0]), "=&v"(x1[1]), "=&v"(x1[2]), "=&v"(x1[3]) : "v"(rd_off_swiz) : "memory");
    } else if constexpr (M_TILES == 2) {
      asm volatile(
          "ds_read_b128 %0, %4 offset:0\n\t"
          "ds_read_b128 %1, %4 offset:1024\n\t"
          "ds_read_b128 %2, %4 offset:2048\n\t"
          "ds_read_b128 %3, %4 offset:3072\n"
          : "=&v"(x0[0]), "=&v"(x0[1]), "=&v"(x1[0]), "=&v"(x1[1]) : "v"(rd_off_swiz) : "memory");
    } else {
      asm volatile(
          "ds_read_b128 %0, %2 offset:0\n\t"
          "ds_read_b128 %1, %2 offset:1024\n"
          : "=&v"(x0[0]), "=&v"(x1[0]) : "v"(rd_off_lin) : "memory");
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
  };

  I32x4 sum[2][M_TILES][2] = {};
  stage(0);
  uint32_t sel0_nxt = load_sel_u32(sd, s_lane, s_base0);
  uint32_t sel1_nxt = load_sel_u32(sd, s_lane, s_base1);
  uint32_t sel0 = 0u, sel1 = 0u;

  uint32_t k4_off = 0u, s4_off = 0u;
#pragma unroll 1
  for (int kp = 0; kp < kps256; ++kp) {
    const bool has_next = (kp + 1 < kps256);
    // Half 0: kh = 0, 1 (pre-barrier weight load overlap with branchless selector prefetch)
    {
      __builtin_amdgcn_sched_barrier(0);
      N32Word b0 = load_b_tile(bd, b_lane, k4_off + b_base0);
      N32Word b1 = load_b_tile(bd, b_lane, k4_off + 16384u + b_base0);
      wait_n32_loads<2, true>();

      N32Word x0[M_TILES], x1[M_TILES];
      read_a(x0, x1);
      sel0 = sel0_nxt >> sel_kbit;
      sel1 = sel1_nxt >> sel_kbit;

      N32Word n0 = load_b_tile(bd, b_lane, k4_off + b_base1);
      N32Word n1 = load_b_tile(bd, b_lane, k4_off + 16384u + b_base1);
      decode_lut_dot_m<M_TILES, 0>(x0, b0, sel0, lut_lds, sum[0]);
      decode_lut_dot_m<M_TILES, 1>(x1, b1, sel0, lut_lds, sum[0]);
      __syncthreads();
      stage(kp * 4 + 2);
      decode_lut_dot_m<M_TILES, 0>(x0, n0, sel1, lut_lds, sum[1]);
      decode_lut_dot_m<M_TILES, 1>(x1, n1, sel1, lut_lds, sum[1]);
    }
    // Half 1: kh = 2, 3
    {
      __builtin_amdgcn_sched_barrier(0);
      N32Word b2 = load_b_tile(bd, b_lane, k4_off + 32768u + b_base0);
      N32Word b3 = load_b_tile(bd, b_lane, k4_off + 49152u + b_base0);
      wait_n32_loads<2, true>();

      N32Word x0[M_TILES], x1[M_TILES];
      read_a(x0, x1);

      N32Word n2 = load_b_tile(bd, b_lane, k4_off + 32768u + b_base1);
      N32Word n3 = load_b_tile(bd, b_lane, k4_off + 49152u + b_base1);
      decode_lut_dot_m<M_TILES, 2>(x0, b2, sel0, lut_lds, sum[0]);
      decode_lut_dot_m<M_TILES, 3>(x1, b3, sel0, lut_lds, sum[0]);
      __syncthreads();
      if (has_next) {
        stage(kp * 4 + 4);
        sel0_nxt = load_sel_u32(sd, s_lane, s4_off + s_k4_stride + s_base0);
        sel1_nxt = load_sel_u32(sd, s_lane, s4_off + s_k4_stride + s_base1);
      }
      decode_lut_dot_m<M_TILES, 2>(x0, n2, sel1, lut_lds, sum[1]);
      decode_lut_dot_m<M_TILES, 3>(x1, n3, sel1, lut_lds, sum[1]);
    }
    k4_off += b_k4_stride;
    s4_off += s_k4_stride;
  }

  const float* sb_e = channel_scale + int64_t(expert) * n;
  float bs[2][8];
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    const int c = col + (t * 4 + wave) * 32 + g * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) bs[t][i] = sb_e[c + i];
  }
  const uint64_t c_span = uint64_t(m_valid) * uint64_t(n) * sizeof(Out);
  const bool use_buf = (c_span <= 0xffffffffull) && ((reinterpret_cast<uintptr_t>(output) & 15) == 0);
  const N32Word cr = prefill_rsrc_c(output + row_base * n, uint32_t(c_span));
#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
    const int r_local = mi * 16 + r;
    if (r_local < m_valid) {
      const float as = token_scale[row_base + r_local];
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        const int c = col + (t * 4 + wave) * 32 + g * 8;
        union OutVec { U16x8 v16; uint32_t u32[4]; } out_v;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          out_v.u32[j] = pack_out_pair<Out>(
              float(sum[t][mi][0][j]) * as * bs[t][2 * j + 0],
              float(sum[t][mi][1][j]) * as * bs[t][2 * j + 1]);
        }
        if (use_buf) {
          const uint32_t c_off = (uint32_t(r_local) * uint32_t(n) + uint32_t(c)) * uint32_t(sizeof(Out));
          asm volatile("buffer_store_dwordx4 %0, %1, %2, 0 offen slc\n"
                       : : "v"(out_v.v16), "v"(c_off), "s"(cr) : "memory");
        } else {
          Out* dst = output + (row_base + r_local) * n + c;
          const Out* elems = reinterpret_cast<const Out*>(&out_v);
#pragma unroll
          for (int i = 0; i < 8; ++i) dst[i] = elems[i];
        }
      }
    }
  }
  asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
  sync_cta();
}

template <typename Out, typename Count>
__global__ __launch_bounds__(256, 3)
void kernel_lut_masked_hybrid_bk128_n32(
    const int8_t* __restrict__ input,
    const N32Word* __restrict__ weight,
    const uint32_t* __restrict__ sel_ptr,
    const float* __restrict__ token_scale,
    const float* __restrict__ channel_scale,
    Out* __restrict__ output,
    const Count* __restrict__ counts,
    int capacity, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  const int tid = int(threadIdx.x);
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int lane = tid & 63;
  const int r = lane & 15;
  const int g = lane >> 4;
  const int sel_kbit = (g >> 1) << 1;
  const int n32 = n >> 5;
  const int chunks = k >> 6;
  const int kps256 = k >> 8;
  const int nblocks = n >> 8;
  const uint32_t lds_base = uint32_t(reinterpret_cast<uintptr_t>(smem));
  const uint32_t b_k4_stride = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t((n32 << 2) * 1024)));
  const uint32_t s_k4_stride = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(n32 * 64)));

  // 10,304 B dynamic LDS partition (6 CTAs/CU max occupancy, 3-tier BM=16/32/64 BK=128):
  //   [0..8191]     : BM=16/32/64 A staging (or [0..6143] Split-K4 red_lds)
  //   [8192..9215]  : live_lds[256]
  //   [9216..10239] : large_prefix_lds[256]
  //   [10240..10303]: lut_lds[4] (64 B)
  int32_t* __restrict__ live_lds = reinterpret_cast<int32_t*>(smem + 8192);
  int32_t* __restrict__ large_prefix_lds = reinterpret_cast<int32_t*>(smem + 9216);
  uint4* __restrict__ lut_lds = reinterpret_cast<uint4*>(smem + 10240);
  init_lut_lds(lut_lds, tid);
  if (tid < 256) {
    const int lv = (tid < experts)
        ? int(min(int64_t(capacity), max(int64_t{0}, static_cast<int64_t>(counts[tid]))))
        : 0;
    live_lds[tid] = lv;
  }
  __syncthreads();

  uint64_t large_masks[4], med_masks[4], cold_masks[4];
  int total_med_experts = 0, total_cold_experts = 0;
  bool any_large = false;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const int lv = live_lds[w * 64 + lane];
    large_masks[w] = __ballot(lv > 32);
    med_masks[w] = __ballot(lv > 16 && lv <= 32);
    cold_masks[w] = __ballot(lv > 0 && lv <= 16);
    any_large |= (large_masks[w] != 0ULL);
    total_med_experts += __popcll(med_masks[w]);
    total_cold_experts += __popcll(cold_masks[w]);
  }
  if (!any_large && total_med_experts == 0 && total_cold_experts == 0) return;

  const int active_grid = int(gridDim.x);
  const int bx = int(blockIdx.x);
  const uint64_t lower = (uint64_t(1) << lane) - 1;
  const uint32_t rd_off_swiz = lds_base + uint32_t(r * 64 + ((g ^ ((r >> 1) & 3)) * 16));
  const uint32_t rd_off_lin = lds_base + uint32_t((r * 4 + g) * 16);

  // Tier 1: Pure-cold regime (!any_large && total_med_experts == 0) -> BM=16 BK=128 + adaptive Split-K4 tail.
  if (!any_large && total_med_experts == 0) {
    int cold_cum_w[4];
    int acc_c = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      acc_c += __popcll(cold_masks[w]);
      cold_cum_w[w] = acc_c;
    }
    const int total_cold_tasks = total_cold_experts * nblocks;
    const int rem_tasks = total_cold_tasks % active_grid;
    const bool split_tail = (k >= 2048) && (rem_tasks > 0) && (rem_tasks <= 60);
    const int bulk_cold_tasks = split_tail ? (total_cold_tasks - rem_tasks) : total_cold_tasks;

    for (int ctask = bx; ctask < bulk_cold_tasks; ctask += active_grid) {
      const int tile = ctask / nblocks;
      int w_idx = 0, prev_c = 0;
      if (tile >= cold_cum_w[0]) {
        if (tile < cold_cum_w[1]) { w_idx = 1; prev_c = cold_cum_w[0]; }
        else if (tile < cold_cum_w[2]) { w_idx = 2; prev_c = cold_cum_w[1]; }
        else { w_idx = 3; prev_c = cold_cum_w[2]; }
      }
      const uint64_t cm = cold_masks[w_idx];
      const int pos = __popcll(cm & lower);
      const uint64_t hit = __ballot(pos == (tile - prev_c) && ((cm >> lane) & 1ULL));
      const int expert = w_idx * 64 + (__ffsll(static_cast<unsigned long long>(hit)) - 1);
      const int m_valid = __builtin_amdgcn_readfirstlane(live_lds[expert]);
      const int col = (ctask - tile * nblocks) * 256;
      masked_lut_hybrid_tile_bk128<Out, 1>(
          input, weight, sel_ptr, token_scale, channel_scale, output,
          expert, int64_t(expert) * capacity, m_valid, col, n, k, n32, chunks, kps256,
          tid, wave, lane, r, g, sel_kbit, lds_base, b_k4_stride, s_k4_stride, rd_off_swiz, rd_off_lin, lut_lds);
    }

    if (split_tail) {
      const int rem_sk_tasks = rem_tasks * 8;
      N32Word* __restrict__ red_lds = reinterpret_cast<N32Word*>(smem);
      const int sk_shift = sel_kbit + wave * 4;
      const uint32_t s_lane = uint32_t(r * 4);

      for (int stask = bx; stask < rem_sk_tasks; stask += active_grid) {
        const int ctask = bulk_cold_tasks + (stask >> 3);
        const int tile = ctask / nblocks;
        const int nt = (ctask - tile * nblocks) * 8 + (stask & 7);
        int w_idx = 0, prev_c = 0;
        if (tile >= cold_cum_w[0]) {
          if (tile < cold_cum_w[1]) { w_idx = 1; prev_c = cold_cum_w[0]; }
          else if (tile < cold_cum_w[2]) { w_idx = 2; prev_c = cold_cum_w[1]; }
          else { w_idx = 3; prev_c = cold_cum_w[2]; }
        }
        const uint64_t cm = cold_masks[w_idx];
        const int pos = __popcll(cm & lower);
        const uint64_t hit = __ballot(pos == (tile - prev_c) && ((cm >> lane) & 1ULL));
        const int expert = w_idx * 64 + (__ffsll(static_cast<unsigned long long>(hit)) - 1);
        const int live = __builtin_amdgcn_readfirstlane(live_lds[expert]);

        const N32Word wb = prefill_rsrc_b<0u>(weight + int64_t(expert) * n32 * chunks * 64);
        const N32Word sb = prefill_rsrc_b<0u>(sel_ptr + int64_t(expert) * kps256 * n32 * 16);
        const int64_t first = int64_t(expert) * capacity;
        const N32Word ab = prefill_rsrc_b<0u>(input + first * int64_t(k));
        const uint32_t a_lane = uint32_t(min(r, live - 1) * k + g * 16);
        I32x4 acc[2] = {};
        int base = 0;
        constexpr int Splits = 4, Batch = 4;
#pragma clang loop unroll(disable)
        for (; base + Splits * Batch <= chunks; base += Splits * Batch) {
          N32Word wv[Batch], xv[Batch];
          uint32_t sv[Batch];
#pragma unroll
          for (int j = 0; j < Batch; ++j) {
            const int h = base + j * Splits + wave;
            const int kp256 = h >> 2;
            wv[j] = load_b_tile(wb, uint32_t(lane * 16), uint32_t(weight_tile_offset(h, nt, n32) * 1024));
            sv[j] = load_sel_u32(sb, s_lane, uint32_t((kp256 * n32 + nt) * 64));
            xv[j] = load_b_tile(ab, a_lane, uint32_t(h * 64));
          }
          wait_n32_loads<0>();
#pragma unroll
          for (int j = 0; j < Batch; ++j) {
            const uint32_t sh = sv[j] >> sk_shift;
            const uint4 t0 = lut_lds[sh & 3u];
            const uint4 t1 = lut_lds[(sh >> 16) & 3u];
            I32x2 b0, b1, b2, b3;
            unpack16_lut_pair(wv[j][0], wv[j][1], t0, b0, b1);
            unpack16_lut_pair(wv[j][2], wv[j][3], t1, b2, b3);
            const I32x2 a0{static_cast<int>(xv[j][0]), static_cast<int>(xv[j][1])};
            const I32x2 a1{static_cast<int>(xv[j][2]), static_cast<int>(xv[j][3])};
            acc[0] = mmac_i8(a0, b0, acc[0]);
            acc[1] = mmac_i8(a0, b2, acc[1]);
            acc[0] = mmac_i8(a1, b1, acc[0]);
            acc[1] = mmac_i8(a1, b3, acc[1]);
          }
        }
#pragma clang loop unroll(disable)
        for (; base < chunks; base += Splits) {
          const int h = base + wave;
          if (h < chunks) {
            const int kp256 = h >> 2;
            N32Word w0 = load_b_tile(wb, uint32_t(lane * 16), uint32_t(weight_tile_offset(h, nt, n32) * 1024));
            uint32_t s0 = load_sel_u32(sb, s_lane, uint32_t((kp256 * n32 + nt) * 64));
            N32Word x0 = load_b_tile(ab, a_lane, uint32_t(h * 64));
            wait_n32_loads<0>();
            const uint32_t sh = s0 >> sk_shift;
            const uint4 t0 = lut_lds[sh & 3u];
            const uint4 t1 = lut_lds[(sh >> 16) & 3u];
            I32x2 b0, b1, b2, b3;
            unpack16_lut_pair(w0[0], w0[1], t0, b0, b1);
            unpack16_lut_pair(w0[2], w0[3], t1, b2, b3);
            const I32x2 a0{static_cast<int>(x0[0]), static_cast<int>(x0[1])};
            const I32x2 a1{static_cast<int>(x0[2]), static_cast<int>(x0[3])};
            acc[0] = mmac_i8(a0, b0, acc[0]);
            acc[1] = mmac_i8(a0, b2, acc[1]);
            acc[0] = mmac_i8(a1, b1, acc[0]);
            acc[1] = mmac_i8(a1, b3, acc[1]);
          }
        }

        if (wave && r < live) {
#pragma unroll
          for (int p = 0; p < 2; ++p) red_lds[((wave - 1) * 2 + p) * 64 + g * 16 + r] = __builtin_bit_cast(N32Word, acc[p]);
        }
        __syncthreads();
        if (!wave && r < live) {
#pragma unroll
          for (int q = 1; q < Splits; ++q)
#pragma unroll
            for (int p = 0; p < 2; ++p)
              acc[p] += __builtin_bit_cast(I32x4, red_lds[((q - 1) * 2 + p) * 64 + g * 16 + r]);
          const int col = nt * 32 + g * 8;
          const float sx = token_scale[first + r];
          const float* sb_e = channel_scale + int64_t(expert) * n + col;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
              float y = float(acc[p][j]) * sx * sb_e[2 * j + p];
              if constexpr (std::is_same_v<Out, __half>) asm("" : "+v"(y));
              output[(first + r) * n + col + 2 * j + p] = static_cast<Out>(y);
            }
          }
        }
        if (stask + active_grid < rem_sk_tasks) __syncthreads();
      }
    }
    return;
  }

  // Tier 2/3: Exact-fit work continuation across Large (BM=64) -> Medium (BM=32) -> Cold (BM=16).
  int tasks_done = 0;
  if (any_large) {
    int large_cum_w[4];
    int base_tiles = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int lv = live_lds[w * 64 + lane];
      int t_cnt = (lv > 32) ? ((lv + 63) >> 6) : 0;
#pragma unroll
      for (int shift = 1; shift < 64; shift <<= 1) {
        const int other = __shfl_up(t_cnt, shift, 64);
        if (lane >= shift) t_cnt += other;
      }
      if (wave == 0) large_prefix_lds[w * 64 + lane] = base_tiles + t_cnt;
      base_tiles += __builtin_amdgcn_readfirstlane(__shfl(t_cnt, 63, 64));
      large_cum_w[w] = base_tiles;
    }
    __syncthreads();
    const int total_large_tasks = base_tiles * nblocks;

    for (int task = bx; task < total_large_tasks; task += active_grid) {
      const int tile = task / nblocks;
      int w_idx = 0;
      if (tile >= large_cum_w[0]) {
        if (tile < large_cum_w[1]) w_idx = 1;
        else if (tile < large_cum_w[2]) w_idx = 2;
        else w_idx = 3;
      }
      const int pfx = large_prefix_lds[w_idx * 64 + lane];
      const uint64_t mask = __ballot(pfx > tile);
      const int expert = w_idx * 64 + (__ffsll(static_cast<unsigned long long>(mask)) - 1);
      const int live = __builtin_amdgcn_readfirstlane(live_lds[expert]);
      const int first_tile = __builtin_amdgcn_readfirstlane(large_prefix_lds[expert]) - ((live + 63) >> 6);
      const int m = __builtin_amdgcn_readfirstlane((tile - first_tile) * 64);
      const int m_valid = __builtin_amdgcn_readfirstlane(min(64, live - m));
      const int col = (task - tile * nblocks) * 256;
      masked_lut_hybrid_tile_bk128<Out, 4>(
          input, weight, sel_ptr, token_scale, channel_scale, output,
          expert, int64_t(expert) * capacity + m, m_valid, col, n, k, n32, chunks, kps256,
          tid, wave, lane, r, g, sel_kbit, lds_base, b_k4_stride, s_k4_stride, rd_off_swiz, rd_off_lin, lut_lds);
    }
    tasks_done = total_large_tasks;
  }

  if (total_med_experts > 0) {
    int med_cum_w[4];
    int acc_m = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      acc_m += __popcll(med_masks[w]);
      med_cum_w[w] = acc_m;
    }
    const int total_med_tasks = total_med_experts * nblocks;
    const int first_med = (bx >= tasks_done)
        ? (bx - tasks_done)
        : (bx + ((tasks_done - bx + active_grid - 1) / active_grid) * active_grid - tasks_done);
    for (int mtask = first_med; mtask < total_med_tasks; mtask += active_grid) {
      const int tile = mtask / nblocks;
      int w_idx = 0, prev_m = 0;
      if (tile >= med_cum_w[0]) {
        if (tile < med_cum_w[1]) { w_idx = 1; prev_m = med_cum_w[0]; }
        else if (tile < med_cum_w[2]) { w_idx = 2; prev_m = med_cum_w[1]; }
        else { w_idx = 3; prev_m = med_cum_w[2]; }
      }
      const uint64_t mm = med_masks[w_idx];
      const int pos = __popcll(mm & lower);
      const uint64_t hit = __ballot(pos == (tile - prev_m) && ((mm >> lane) & 1ULL));
      const int expert = w_idx * 64 + (__ffsll(static_cast<unsigned long long>(hit)) - 1);
      const int m_valid = __builtin_amdgcn_readfirstlane(live_lds[expert]);
      const int col = (mtask - tile * nblocks) * 256;
      masked_lut_hybrid_tile_bk128<Out, 2>(
          input, weight, sel_ptr, token_scale, channel_scale, output,
          expert, int64_t(expert) * capacity, m_valid, col, n, k, n32, chunks, kps256,
          tid, wave, lane, r, g, sel_kbit, lds_base, b_k4_stride, s_k4_stride, rd_off_swiz, rd_off_lin, lut_lds);
    }
    tasks_done += total_med_tasks;
  }

  if (total_cold_experts > 0) {
    int cold_cum_w[4];
    int acc_c = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      acc_c += __popcll(cold_masks[w]);
      cold_cum_w[w] = acc_c;
    }
    const int total_cold_tasks = total_cold_experts * nblocks;
    const int first_cold = (bx >= tasks_done)
        ? (bx - tasks_done)
        : (bx + ((tasks_done - bx + active_grid - 1) / active_grid) * active_grid - tasks_done);
    for (int ctask = first_cold; ctask < total_cold_tasks; ctask += active_grid) {
      const int tile = ctask / nblocks;
      int w_idx = 0, prev_c = 0;
      if (tile >= cold_cum_w[0]) {
        if (tile < cold_cum_w[1]) { w_idx = 1; prev_c = cold_cum_w[0]; }
        else if (tile < cold_cum_w[2]) { w_idx = 2; prev_c = cold_cum_w[1]; }
        else { w_idx = 3; prev_c = cold_cum_w[2]; }
      }
      const uint64_t cm = cold_masks[w_idx];
      const int pos = __popcll(cm & lower);
      const uint64_t hit = __ballot(pos == (tile - prev_c) && ((cm >> lane) & 1ULL));
      const int expert = w_idx * 64 + (__ffsll(static_cast<unsigned long long>(hit)) - 1);
      const int m_valid = __builtin_amdgcn_readfirstlane(live_lds[expert]);
      const int col = (ctask - tile * nblocks) * 256;
      masked_lut_hybrid_tile_bk128<Out, 1>(
          input, weight, sel_ptr, token_scale, channel_scale, output,
          expert, int64_t(expert) * capacity, m_valid, col, n, k, n32, chunks, kps256,
          tid, wave, lane, r, g, sel_kbit, lds_base, b_k4_stride, s_k4_stride, rd_off_swiz, rd_off_lin, lut_lds);
    }
  }
}

// ============================================================================
// 5. General Routed Kernel (All 4 Modes: Dense / Masked / Contiguous / Indexed,
//    both Macro-Panel and Linear non-512x256 shapes, arbitrary K % 64 == 0)
// ============================================================================

template <typename Out, typename Count, int ROUTE, bool MACRO_PANEL>
__global__ __launch_bounds__(256, 2)
void kernel_lut_routed_n32(
    const int8_t* __restrict__ a,
    const N32Word* __restrict__ w,
    const uint32_t* __restrict__ sel,
    const float* __restrict__ sa,
    const float* __restrict__ sw,
    Out* __restrict__ out,
    const Count* __restrict__ layout,
    const int* __restrict__ sorted,
    const int* __restrict__ ids,
    const int* __restrict__ padded,
    int rows, int experts, int n, int k, int top_k, int block_rows, int sorted_capacity) {
  __shared__ __align__(16) uint4 lut_lds[4];
  init_lut_lds(lut_lds, int(threadIdx.x));
  __syncthreads();

  const int n32 = (n + 31) / 32;
  const int tile = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 6);
  if (tile >= n32) return;
  const int lane = int(threadIdx.x) & 63;
  const int r = lane & 15;
  const int g = lane >> 4;
  const int sel_kbit = (g >> 1) << 1;

  int e = int(blockIdx.z);
  int first = 0, live = 0;
  if constexpr (ROUTE == 0) {
    e = 0;
    first = 0;
    live = rows;
  } else if constexpr (ROUTE == 1) {
    const int capacity = rows / experts;
    first = e * capacity;
    live = int(max(int64_t{0}, min(int64_t(capacity), static_cast<int64_t>(layout[e]))));
  } else if constexpr (ROUTE == 2) {
    first = int(max(int64_t{0}, min(int64_t(rows), static_cast<int64_t>(layout[e]))));
    live = int(max(int64_t(first), min(int64_t(rows), static_cast<int64_t>(layout[e + 1])))) - first;
  } else {
    const int64_t start = int64_t(blockIdx.y) * block_rows;
    const int limit = min(*padded, sorted_capacity);
    if (start >= limit) return;
    first = int(start);
    live = min(block_rows, limit - first);
    e = ids[blockIdx.y];
    if (e < 0 || e >= experts) return;
  }
  if (live <= 0) return;

  const int chunks = k / 64;
  const int kps256 = (k + 255) / 256;
  const N32Word* w_e = w + int64_t(e) * chunks * n32 * 64 + lane;
  const uint32_t* s_e = sel + int64_t(e) * kps256 * n32 * 16 + r;

  const int m_start = (ROUTE == 3) ? 0 : int(blockIdx.y) * 16;
  const int m_step = (ROUTE == 3) ? 16 : int(gridDim.y) * 16;
  for (int m = m_start; m < live; m += m_step) {
    int dst = first + m + r;
    int src = dst;
    bool valid = (m + r) < live;
    if constexpr (ROUTE == 3) {
      dst = valid ? sorted[dst] : -1;
      valid = dst >= 0 && int64_t(dst) < int64_t(rows) * top_k;
      src = valid ? dst / top_k : 0;
    }
    if (!valid) src = 0;

    I32x4 sum[2] = {};
    const N32Word* act_vec = reinterpret_cast<const N32Word*>(a + int64_t(src) * k);
    for (int h = 0; h < chunks; ++h) {
      const N32Word x = act_vec[4 * h + g];
      const N32Word b = w_e[int64_t(w4_tile_offset<MACRO_PANEL>(h, tile, n32)) * 64];
      const uint32_t sel_shifted = s_e[sel_tile_offset<MACRO_PANEL>(h >> 2, tile, n32)] >> sel_kbit;
      I32x2 bd[4];
      decode_lut_b_pair_dyn<true>(b, sel_shifted, h & 3, lut_lds, bd);
      const I32x2 a0{static_cast<int>(x[0]), static_cast<int>(x[1])};
      const I32x2 a1{static_cast<int>(x[2]), static_cast<int>(x[3])};
      sum[0] = mmac_i8(a0, bd[0], sum[0]);
      sum[1] = mmac_i8(a0, bd[2], sum[1]);
      sum[0] = mmac_i8(a1, bd[1], sum[0]);
      sum[1] = mmac_i8(a1, bd[3], sum[1]);
    }

    if (valid) {
      const int col = tile * 32 + g * 8;
      const float sx = sa[src];
      const float* sb_e = sw + int64_t(e) * n;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int c_col = col + j * 2 + p;
          if (MACRO_PANEL || c_col < n) {
            float y = float(sum[p][j]) * sx * sb_e[c_col];
            if constexpr (std::is_same_v<Out, __half>) asm("" : "+v"(y));
            out[int64_t(dst) * n + c_col] = static_cast<Out>(y);
          }
        }
      }
    }
  }
}

// ============================================================================
// Dispatch Logic (matching w4a8_n32.cu schedule IDs)
// ============================================================================

template <typename Out, typename Count, int LAY_MODE>
int launch_lut_macro_mode(
    const int8_t* a, const N32Word* w, const uint32_t* sel,
    const float* sa, const float* sw, Out* out,
    const void* layout, int rows_or_cap, int experts, int n, int k,
    int sched_id, int blocks, hipStream_t stream) {
  auto counts = static_cast<const Count*>(layout);
  if (rows_or_cap <= 0 || experts <= 0) return hipSuccess;

  const int n_blocks4 = (n + 255) >> 8;
  const int n_blocks8 = (n + 511) >> 9;
  const int default_grid = (blocks > 1) ? blocks : (2 * kDefaultCUs);
  const int bm64_grid = (blocks > 1) ? blocks : (3 * kDefaultCUs);
  const int bm128_grid = (blocks > 1) ? blocks : (3 * kDefaultCUs);
  const int m_tile_128 = (LAY_MODE == 2) ? ((rows_or_cap >> 7) + experts)
                                         : (experts * ((rows_or_cap + 127) >> 7));
  const int m_tile_256 = (LAY_MODE == 2) ? ((rows_or_cap >> 8) + experts)
                                         : (experts * ((rows_or_cap + 255) >> 8));

  switch (sched_id) {
    case 1:
      kernel_lut_slider_bk128_n32<Out, Count, 1, LAY_MODE, 2, 4>
          <<<dim3(default_grid), dim3(256), 2048 + 64, stream>>>(
              a, w, sel, sa, sw, out, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 2:
      kernel_lut_slider_bk128_n32<Out, Count, 2, LAY_MODE, 2, 4>
          <<<dim3(default_grid), dim3(256), 4096 + 64, stream>>>(
              a, w, sel, sa, sw, out, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 3:
      kernel_lut_slider_bk128_n32<Out, Count, 4, LAY_MODE, 2, 4>
          <<<dim3(bm64_grid), dim3(256), 8192 + 64, stream>>>(
              a, w, sel, sa, sw, out, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 5:
      if constexpr (LAY_MODE == 1) {
        if (experts <= 256) {
          kernel_lut_masked_hybrid_bk128_n32<Out, Count>
              <<<dim3(default_grid), dim3(256), 10304, stream>>>(
                  a, w, sel, sa, sw, out, counts, rows_or_cap, experts, n, k);
          return hipGetLastError();
        }
      }
      kernel_lut_slider_bk128_n32<Out, Count, 2, LAY_MODE, 2, 4>
          <<<dim3(default_grid), dim3(256), 4096 + 64, stream>>>(
              a, w, sel, sa, sw, out, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 7:
      kernel_lut_slider_bk128_n32<Out, Count, 1, LAY_MODE, 1, 4>
          <<<dim3(default_grid), dim3(256), 2048 + 64, stream>>>(
              a, w, sel, sa, sw, out, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 8:
      kernel_lut_slider_bk128_n32<Out, Count, 2, LAY_MODE, 1, 4>
          <<<dim3(default_grid), dim3(256), 4096 + 64, stream>>>(
              a, w, sel, sa, sw, out, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 60:
      kernel_lut_slider_bk128_n32<Out, Count, 4, LAY_MODE, 1, 4>
          <<<dim3(bm64_grid), dim3(256), 8192 + 64, stream>>>(
              a, w, sel, sa, sw, out, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 61:
      kernel_lut_slider_bk128_n32<Out, Count, 4, LAY_MODE, 2, 8>
          <<<dim3(default_grid), dim3(512), 8192 + 64, stream>>>(
              a, w, sel, sa, sw, out, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 62:
      kernel_lut_slider_bk128_dbuf_n32<Out, Count, 1, LAY_MODE, 4>
          <<<dim3(default_grid), dim3(256), 4096 + 64, stream>>>(
              a, w, sel, sa, sw, out, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 63:
      kernel_lut_slider_bk128_dbuf_n32<Out, Count, 2, LAY_MODE, 4>
          <<<dim3(default_grid), dim3(256), 8192 + 64, stream>>>(
              a, w, sel, sa, sw, out, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 64:
      kernel_lut_slider_bk128_dbuf_n32<Out, Count, 2, LAY_MODE, 8>
          <<<dim3(default_grid), dim3(512), 8192 + 64, stream>>>(
              a, w, sel, sa, sw, out, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 65:
      kernel_lut_slider_bk128_n32<Out, Count, 4, LAY_MODE, 1, 8>
          <<<dim3(bm64_grid), dim3(512), 8192 + 64, stream>>>(
              a, w, sel, sa, sw, out, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    // BM=128 NW=4 Static (exact 16KB LDS, 4 CTAs/CU, USE_LDS=false)
    case 10:
      kernel_lut_bm128_n32<Out, Count, 4, 0, 0x0u, LAY_MODE, false>
          <<<dim3(max(1, n_blocks4 * m_tile_128)), dim3(256), 16384, stream>>>(
              a, w, sel, sa, sw, out, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 11:
      kernel_lut_bm128_n32<Out, Count, 4, 1, 0x0u, LAY_MODE, false>
          <<<dim3(max(1, n_blocks4 * m_tile_128)), dim3(256), 16384, stream>>>(
              a, w, sel, sa, sw, out, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 12:
      kernel_lut_bm128_n32<Out, Count, 4, 2, 0x0u, LAY_MODE, false>
          <<<dim3(max(1, n_blocks4 * m_tile_128)), dim3(256), 16384, stream>>>(
              a, w, sel, sa, sw, out, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 13:
      // BM=128 NW=4 with 64B LDS LUT (3 CTAs/CU, LDS table lookup)
      kernel_lut_bm128_n32<Out, Count, 4, 2, 0x0u, LAY_MODE, true>
          <<<dim3(max(1, n_blocks4 * m_tile_128)), dim3(256), 16384 + 64, stream>>>(
              a, w, sel, sa, sw, out, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 14:
      kernel_lut_bm128_n32<Out, Count, 8, 1, 0x00800000u, LAY_MODE, true>
          <<<dim3(max(1, n_blocks8 * m_tile_128)), dim3(512), 16384 + 64, stream>>>(
              a, w, sel, sa, sw, out, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 15:
      kernel_lut_bm128_n32<Out, Count, 8, 1, 0x0u, LAY_MODE, true>
          <<<dim3(max(1, n_blocks8 * m_tile_128)), dim3(512), 16384 + 64, stream>>>(
              a, w, sel, sa, sw, out, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 16:
      kernel_lut_slider_bm128_n32<Out, Count, 4, 2, 0x0u, LAY_MODE, true>
          <<<dim3(bm128_grid), dim3(256), 16384 + 64, stream>>>(
              a, w, sel, sa, sw, out, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 17:
      kernel_lut_slider_bm128_n32<Out, Count, 8, 2, 0x0u, LAY_MODE, false>
          <<<dim3(kDefaultCUs), dim3(512), 16384, stream>>>(
              a, w, sel, sa, sw, out, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 19:
      kernel_lut_bm128_n32<Out, Count, 4, 4, 0x0u, LAY_MODE, true>
          <<<dim3(max(1, n_blocks4 * m_tile_128)), dim3(256), 16384 + 64, stream>>>(
              a, w, sel, sa, sw, out, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 20:
      kernel_lut_bm256_1x8_n32<Out, Count, 4, 0x0u, LAY_MODE>
          <<<dim3(max(1, n_blocks4 * m_tile_256)), dim3(512), 32768, stream>>>(
              a, w, sel, sa, sw, out, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 22:
      kernel_lut_bm256_1x8_n32<Out, Count, 0, 0x0u, LAY_MODE>
          <<<dim3(max(1, n_blocks4 * m_tile_256)), dim3(512), 32768, stream>>>(
              a, w, sel, sa, sw, out, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    case 23:
      kernel_lut_bm128_n32<Out, Count, 8, 0, 0x0u, LAY_MODE, false>
          <<<dim3(max(1, n_blocks8 * m_tile_128)), dim3(512), 16384, stream>>>(
              a, w, sel, sa, sw, out, counts, rows_or_cap, experts, n, k);
      return hipGetLastError();
    default:
      return hipErrorInvalidValue;
  }
}

template <typename Out, typename Count>
int dispatch_lut_n32(
    const int8_t* a, const N32Word* w, const uint32_t* sel,
    const float* sa, const float* sw, Out* out,
    const void* layout, const int* sorted, const int* ids, const int* padded,
    int rows, int experts, int n, int k, int mode, int blocks, int top_k,
    int block_rows, int sorted_capacity, int macro_panel, hipStream_t stream) {
  const int route = mode & 0xF;
  const int sched_id = (mode >> 4) & 0xFF;

  if (macro_panel && route != 3) {
    if (route == 1) {
      const int capacity = rows / experts;
      if (capacity <= 0) return hipSuccess;
      int eff = sched_id;
      int grid = blocks;
      if (eff == 0) {
        eff = (capacity <= 16) ? 1 : (capacity <= 32 ? 2 : 3);
        const int target_grid = (eff == 3) ? (3 * kDefaultCUs) : (2 * kDefaultCUs);
        const int max_tasks = experts * ((n + 255) >> 8) * ((capacity + 15) >> 4);
        grid = max(1, min(target_grid, max_tasks));
      }
      return launch_lut_macro_mode<Out, Count, 1>(
          a, w, sel, sa, sw, out, layout, capacity, experts, n, k, eff, grid, stream);
    }
    if (route == 2) {
      const int eff = sched_id ? sched_id : 15;
      return launch_lut_macro_mode<Out, Count, 2>(
          a, w, sel, sa, sw, out, layout, rows, experts, n, k, eff, blocks, stream);
    }
    if (route == 0) {
      const int eff = sched_id ? sched_id : (rows <= 16 ? 7 : (rows <= 32 ? 2 : (rows <= 64 ? 3 : 15)));
      return launch_lut_macro_mode<Out, int32_t, 0>(
          a, w, sel, sa, sw, out, nullptr, rows, 1, n, k, eff, blocks, stream);
    }
  }

  // General linear or indexed fallback (handles any N % (8/32) == 0, K % 64 == 0, and indexed routing)
  const int n32 = (n + 31) / 32;
  const int grid_x = (n32 + 3) / 4;
  const int grid_y = (route == 3) ? blocks : max(1, min(1024, (rows / max(1, route == 1 ? experts : 1) + 15) / 16));
  const int grid_z = (route == 3 || route == 0) ? 1 : experts;
  auto launch_routed = [&](auto route_tag, auto panel_tag) {
    constexpr int R = decltype(route_tag)::value;
    constexpr bool MP = decltype(panel_tag)::value;
    kernel_lut_routed_n32<Out, Count, R, MP><<<dim3(grid_x, grid_y, grid_z), 256, 0, stream>>>(
        a, w, sel, sa, sw, out, static_cast<const Count*>(layout),
        sorted, ids, padded, rows, experts, n, k, top_k, block_rows, sorted_capacity);
    return hipGetLastError();
  };
  if (macro_panel) {
    if (route == 0) return launch_routed(std::integral_constant<int, 0>{}, std::true_type{});
    if (route == 1) return launch_routed(std::integral_constant<int, 1>{}, std::true_type{});
    if (route == 2) return launch_routed(std::integral_constant<int, 2>{}, std::true_type{});
    return launch_routed(std::integral_constant<int, 3>{}, std::true_type{});
  } else {
    if (route == 0) return launch_routed(std::integral_constant<int, 0>{}, std::false_type{});
    if (route == 1) return launch_routed(std::integral_constant<int, 1>{}, std::false_type{});
    if (route == 2) return launch_routed(std::integral_constant<int, 2>{}, std::false_type{});
    return launch_routed(std::integral_constant<int, 3>{}, std::false_type{});
  }
}

}  // namespace humming::hip::lut

using namespace humming::hip::lut;

extern "C" int humming_encode_lut4_v2(
    const uint8_t* w, uint8_t* q, uint8_t* sel, unsigned long long* bad, int64_t num_sel_bytes, hipStream_t s) {
  if (!w || !q || !sel || !bad || num_sel_bytes < 0) return hipErrorInvalidValue;
  if (num_sel_bytes == 0) return hipSuccess;
  const int64_t grid = (num_sel_bytes + 7) / 8;
  encode_lut4_v2_kernel<<<static_cast<unsigned>(grid), 256, 0, s>>>(w, q, sel, bad, num_sel_bytes);
  return hipGetLastError();
}

extern "C" int humming_pack_w4a8_lut_n32(
    const uint8_t* q, const uint8_t* sel, N32Word* dst_w, uint32_t* dst_sel,
    int e, int n, int k, hipStream_t s) {
  if (!q || !sel || !dst_w || !dst_sel || e < 1 || e > 65535 || n <= 0 || n % 512 ||
      k <= 0 || k % 256 || k >= 131072 || int64_t(n) * k > (1LL << 32)) {
    return hipErrorInvalidValue;
  }
  pack_lut_w_n32_kernel<true><<<dim3(n / 32, k / 64, e), 64, 0, s>>>(q, dst_w, n, k);
  pack_lut_sel_n32_kernel<true><<<dim3(n / 32, k / 256, e), 16, 0, s>>>(sel, dst_sel, n, k);
  return hipGetLastError();
}

extern "C" int humming_pack_w4a8_lut_linear_n32(
    const uint8_t* q, const uint8_t* sel, N32Word* dst_w, uint32_t* dst_sel,
    int e, int n, int k, hipStream_t s) {
  if (!q || !sel || !dst_w || !dst_sel || e < 1 || e > 65535 || n <= 0 || n % (e == 1 ? 8 : 32) ||
      k <= 0 || k % 128 || k >= 131072 || int64_t(n) * k > (1LL << 32)) {
    return hipErrorInvalidValue;
  }
  const int n32 = (n + 31) / 32;
  pack_lut_w_n32_kernel<false><<<dim3(n32, k / 64, e), 64, 0, s>>>(q, dst_w, n, k);
  pack_lut_sel_n32_kernel<false><<<dim3(n32, (k + 255) / 256, e), 16, 0, s>>>(sel, dst_sel, n, k);
  return hipGetLastError();
}

extern "C" int humming_gemm_w4a8_lut_n32(
    const int8_t* a, const N32Word* w, const uint32_t* sel, const float* sa, const float* sw, void* o,
    const void* counts, const int* sorted, const int* ids, const int* padded,
    int rows, int e, int n, int k, int mode, int blocks, int top_k, int block_rows, int sorted_capacity,
    int fp16, int wide, int macro_panel, hipStream_t stream) {
  const int route = mode & 15;
  if (route > 3 || rows < 0 || e < 1 || e > 65535 || (route == 0 && e != 1) ||
      n <= 0 || n % (route == 0 ? 8 : 32) || k <= 0 || k % 128 || k >= 131072 ||
      ((int64_t(n) + 31) / 32) * 32 * k > (1LL << 32) || (macro_panel && (n % 512 || k % 256))) {
    return hipErrorInvalidValue;
  }
  if (!rows || (route == 3 && (!blocks || !sorted_capacity))) return hipSuccess;
  if (!a || !w || !sel || !sa || !sw || !o || blocks <= 0) return hipErrorInvalidValue;
  if ((route == 1 || route == 2) && (!counts || (route == 1 && rows % e))) return hipErrorInvalidValue;
  if (route == 3 && (!sorted || !ids || !padded || block_rows <= 0 || top_k <= 0 || sorted_capacity < 0 ||
                     int64_t(rows) * top_k > 0x7fffffff || int64_t(blocks) * block_rows < sorted_capacity)) {
    return hipErrorInvalidValue;
  }
  if (fp16) {
    auto f = wide ? dispatch_lut_n32<half, int64_t> : dispatch_lut_n32<half, int32_t>;
    return f(a, w, sel, sa, sw, static_cast<half*>(o), counts, sorted, ids, padded,
             rows, e, n, k, mode, blocks, top_k, block_rows, sorted_capacity, macro_panel, stream);
  }
  auto f = wide ? dispatch_lut_n32<hip_bfloat16, int64_t> : dispatch_lut_n32<hip_bfloat16, int32_t>;
  return f(a, w, sel, sa, sw, static_cast<hip_bfloat16*>(o), counts, sorted, ids, padded,
           rows, e, n, k, mode, blocks, top_k, block_rows, sorted_capacity, macro_panel, stream);
}
