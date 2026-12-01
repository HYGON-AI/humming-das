#pragma once

#include <humming/datatype/base_conversion.cuh>
#include <humming/utils/enum.cuh>
using __nv_bfloat16 = __hip_bfloat16;
using __nv_bfloat162 = __hip_bfloat162;

namespace humming::hip {
// Encode the same finite codebook as the CUDA saturating-conversion instructions.
template <class T>
__device__ __forceinline__ unsigned encode(float x) {
  constexpr unsigned m = T::kMantissaBits;
  constexpr unsigned e = T::kExponentBits;
  constexpr unsigned sign_bit = 1u << (T::kBits - 1);
  const unsigned sign = signbit(x) ? sign_bit : 0;
  float v = fabsf(x);
  if constexpr (e == 0) return sign | static_cast<unsigned>(rintf(fminf(v, sign_bit - 1.f)));
  else {
    constexpr int bias = (1 << (e - 1)) - 1;
    constexpr unsigned max_code = std::is_same_v<T, Float8E5M2> ? 0x7b : (std::is_same_v<T, Float8E4M3> || std::is_same_v<T, Float8E3M4>) ? sign_bit - 2
                                                                                                                                          : sign_bit - 1;
    if (!isfinite(v)) return sign | max_code;
    if (v == 0) return sign;
    const int exponent = max(1 - bias, ilogbf(v));
    if (exponent > static_cast<int>((1u << e) - 1) - bias) return sign | max_code;
    unsigned mantissa = static_cast<unsigned>(rintf(ldexpf(v, static_cast<int>(m) - exponent)));
    unsigned magnitude = ((exponent + bias - 1) << m) + mantissa;
    return sign | min(magnitude, max_code);
  }
}

__device__ __forceinline__ float decode_e4m3(uint8_t v) {
  int exponent = (v & 127) >> 3, mantissa = v & 7;
  float f = exponent ? ldexpf(8 + mantissa, exponent - 10) : ldexpf(mantissa, -9);
  return (v & 128) ? -f : f;
}

template <class T, unsigned V>
__device__ __forceinline__ void pack_float(const float *values, uint8_t *packed) {
  static_assert(V % 2 == 0);
#pragma unroll
  for (unsigned i = 0; i < V; i += 2) {
    if constexpr (T::kBits == 4) {
      packed[i / 2] = encode<T>(values[i]) | (encode<T>(values[i + 1]) << 4);
    } else {
#if defined(__gfx938__)
      if constexpr (std::is_same_v<T, Float8E4M3>) {
        reinterpret_cast<uint16_t *>(packed)[i / 2] = __builtin_hcu_cvt_pk_fp8_f32(values[i], values[i + 1], 0, false);
        continue;
      }
      if constexpr (std::is_same_v<T, Float8E5M2>) {
        reinterpret_cast<uint16_t *>(packed)[i / 2] = __builtin_hcu_cvt_pk_bf8_f32(values[i], values[i + 1], 0, false);
        continue;
      }
#endif
      packed[i] = encode<T>(values[i]);
      packed[i + 1] = encode<T>(values[i + 1]);
    }
  }
}
} // namespace humming::hip
