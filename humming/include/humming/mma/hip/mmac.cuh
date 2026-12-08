#pragma once

#include <cmath>
#include <cstdint>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace humming::hip {
using F16x4 = _Float16 __attribute__((ext_vector_type(4)));
using B16x4 = short __attribute__((ext_vector_type(4)));
using F32x2 = float __attribute__((ext_vector_type(2)));
using F32x4 = float __attribute__((ext_vector_type(4)));
using I32x2 = int __attribute__((ext_vector_type(2)));
using I32x4 = int __attribute__((ext_vector_type(4)));
using U32x4 = unsigned __attribute__((ext_vector_type(4)));
#if defined(__gfx938__)
using BF16x2 = __bf16 __attribute__((ext_vector_type(2)));
#endif

__device__ __forceinline__ void sched_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
  __builtin_amdgcn_sched_barrier(0);
#endif
  return;
}

__device__ __forceinline__ I32x4 mmac_i8(I32x2 a, I32x2 b, I32x4 c) {
#if defined(__gfx938__)
  return __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts(a, b, c, false, false, false);
#elif defined(__gfx936__)
  return __builtin_amdgcn_mmac_i32_16x16x32i8(__builtin_bit_cast(long, a), __builtin_bit_cast(long, b), c);
#elif defined(__HIP_DEVICE_COMPILE__)
#error "Unsupported HCU target"
#else
  __builtin_unreachable();
#endif
}

__device__ __forceinline__ I32x4 mmac_i4(I32x2 a, I32x2 b, I32x4 c) {
#if defined(__gfx938__)
  return __builtin_hcu_mmac_i32_16x16x64_i4_lit_clamp_lts(a, b, c, false, false, false);
#elif defined(__gfx936__)
  return __builtin_amdgcn_mmac_i32_16x16x64i4(__builtin_bit_cast(long, a), __builtin_bit_cast(long, b), c);
#elif defined(__HIP_DEVICE_COMPILE__)
#error "Unsupported HCU target"
#else
  __builtin_unreachable();
#endif
}

template <bool bf16>
__device__ __forceinline__ F32x4 mmac_f16(F16x4 a, F16x4 b, F32x4 c) {
#if defined(__gfx938__)
  if constexpr (bf16) {
    return __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(__builtin_bit_cast(B16x4, a), __builtin_bit_cast(B16x4, b), c, false, false);
  }
  return __builtin_hcu_mmac_f32_16x16x16_f16_lit_lts(a, b, c, false, false);
#elif defined(__gfx936__)
  if constexpr (bf16) {
    return __builtin_amdgcn_mmac_f32_16x16x16bf16(__builtin_bit_cast(B16x4, a), __builtin_bit_cast(B16x4, b), c);
  }
  return __builtin_amdgcn_mmac_f32_16x16x16f16(a, b, c);
#elif defined(__HIP_DEVICE_COMPILE__)
#error "Unsupported HCU target"
#else
  __builtin_unreachable();
#endif
}

// DTK calls E4M3 FP8 and E5M2 BF8. Operand format is independent on each side.
#if defined(__gfx938__)
template <bool a_e5m2, bool b_e5m2>
__device__ __forceinline__ F32x4 mmac_fp8(I32x2 a, I32x2 b, F32x4 c) {
  if constexpr (a_e5m2 && b_e5m2)
    return __builtin_hcu_mmac_f32_16x16x32_bf8_bf8_lit_lts(a, b, c, false, false);
  else if constexpr (a_e5m2)
    return __builtin_hcu_mmac_f32_16x16x32_bf8_fp8_lit_lts(a, b, c, false, false);
  else if constexpr (b_e5m2)
    return __builtin_hcu_mmac_f32_16x16x32_fp8_bf8_lit_lts(a, b, c, false, false);
  else
    return __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(a, b, c, false, false);
}
#endif

// Exact 6-op bitwise unpack of 4 packed FP8 bytes into F16x4.
// For E4M3 (bias 7 -> FP16 bias 15), adding (x & 0x00800080) carries the sign bit from bit 7
// to bit 8 while clearing bit 7, so << 7 places sign at bit 15 and E4M3 magnitude at bits 13..7
// (exact 2^-8 * true_value across all 254 finite normal, subnormal, and +-0 codes).
// For E5M2 (bias 15 == FP16 bias 15), the unpacked FP16 value equals 1.0 * true_value.
template <bool e5m2>
__device__ __forceinline__ F16x4 unpack_fp8x4_f16(uint32_t raw) {
  uint32_t lo, hi;
  if constexpr (e5m2) {
#if defined(__HIP_DEVICE_COMPILE__)
    lo = __builtin_amdgcn_perm(raw, 0u, 0x010c000cu);
    hi = __builtin_amdgcn_perm(raw, 0u, 0x030c020cu);
#else
    lo = ((raw & 0x000000ffu) << 8) | ((raw & 0x0000ff00u) << 16);
    hi = ((raw & 0x00ff0000u) >> 8) | (raw & 0xff000000u);
#endif
  } else {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t b01 = __builtin_amdgcn_perm(raw, raw, 0x0c010c00u);
    uint32_t b23 = __builtin_amdgcn_perm(raw, raw, 0x0c030c02u);
#else
    uint32_t b01 = (raw & 0x000000ffu) | ((raw & 0x0000ff00u) << 8);
    uint32_t b23 = ((raw >> 16) & 0x000000ffu) | ((raw >> 8) & 0x00ff0000u);
#endif
    lo = (b01 + (b01 & 0x00800080u)) << 7;
    hi = (b23 + (b23 & 0x00800080u)) << 7;
  }
  return __builtin_bit_cast(F16x4, I32x2{static_cast<int>(lo), static_cast<int>(hi)});
}

// OCP E8M0 represents 2^(code - 127), with code == 0 -> subnormal FP32 2^-127 and code == 255 -> NaN.
__device__ __forceinline__ float decode_e8m0(uint32_t code) {
#if defined(__gfx938__) && defined(__HIP_DEVICE_COMPILE__)
  float val = __builtin_amdgcn_ldexpf(1.0f, static_cast<int>(code) - 127);
  return code == 255u ? __builtin_nanf("") : val;
#else
  uint32_t bits = code == 0u ? 0x00400000u : (code == 255u ? 0x7fc00000u : (code << 23));
  return __builtin_bit_cast(float, bits);
#endif
}

// Decode E8M0 multiplied by 2^8 (256.0f), absorbing the 2^-8 E4M3->FP16 unpack exponent shift.
__device__ __forceinline__ float decode_e8m0_x256(uint32_t code) {
  uint32_t bits = code <= 246u ? ((code + 8u) << 23) : (code == 255u ? 0x7fc00000u : 0x7f800000u);
  return __builtin_bit_cast(float, bits);
}

// Fast IEEE RTNE saturating float -> E4M3 (fn, max finite 448.0 = 0x7e) encoder.
__device__ __forceinline__ uint8_t encode_e4m3_rtne(float x) {
  uint32_t u = __builtin_bit_cast(uint32_t, x);
  uint32_t sign = (u >> 24) & 0x80u;
  uint32_t abs_u = u & 0x7fffffffu;
  if (abs_u >= 0x7f800000u) return static_cast<uint8_t>(sign | 0x7eu);
  uint32_t mag;
  if (abs_u < 0x3c800000u) {
    // Subnormal/zero range (< 2^-6): 16384.0f (2^14) has 1 ULP = 2^-9, giving exact hardware RTNE.
    float sub = __builtin_bit_cast(float, abs_u) + 16384.0f;
    mag = __builtin_bit_cast(uint32_t, sub) - 0x46800000u;
  } else {
    uint32_t odd = (abs_u >> 20) & 1u;
    uint32_t rounded = abs_u + 0x0007ffffu + odd;
    uint32_t raw_code = (rounded >> 20) - (120u << 3);
    mag = raw_code > 0x7eu ? 0x7eu : raw_code;
  }
  return static_cast<uint8_t>(sign | mag);
}

__device__ __forceinline__ uint16_t pack_e4m3x2(float v0, float v1) {
#if defined(__gfx938__)
  return static_cast<uint16_t>(__builtin_hcu_cvt_pk_fp8_f32(v0, v1, 0, false));
#else
  return uint16_t(encode_e4m3_rtne(v0)) | (uint16_t(encode_e4m3_rtne(v1)) << 8);
#endif
}

} // namespace humming::hip
