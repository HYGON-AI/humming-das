#pragma once

#include <cstdint>
#include <hip/hip_runtime.h>

namespace humming::hip {
using I32x2 = int __attribute__((ext_vector_type(2)));
using I32x4 = int __attribute__((ext_vector_type(4)));

__device__ __forceinline__ I32x4 mmac_i8(I32x2 a, I32x2 b, I32x4 c) {
#if defined(__gfx938__)
  return __builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts(a, b, c, false, false, false);
#elif defined(__gfx936__)
  return __builtin_amdgcn_mmac_i32_16x16x32i8(__builtin_bit_cast(long, a), __builtin_bit_cast(long, b), c);
#elif defined(__HIP_DEVICE_COMPILE__)
#error "Unsupported gfx target"
#else
  __builtin_unreachable();
#endif
}
} // namespace humming::hip
