#include <humming/mma/hip/gemm.cuh>

namespace {
using namespace humming::hip;

template <int type>
__global__ void bench(float *out, int repeat) {
  int lane = threadIdx.x % 64;
  F16x4 a{}, b{};
  I32x2 ia = {int(lane + 1), 1}, ib = {int(lane + 2), 1};
  for (int j = 0; j < 4; ++j) {
    a[j] = operand<type == 2>(float(lane + j + 1) * 0.001f);
    b[j] = operand<type == 2>(float(lane - j + 1) * 0.001f);
  }
  I32x4 ci{};
  F32x4 cf{};
  for (int index = 0; index < repeat / 16; ++index) {
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      if constexpr (type == 0) ci = mmac_i8(ia, ib, ci);
      else if constexpr (type == 1 || type == 2) cf = mmac_f16<type == 2>(a, b, cf);
#if defined(__gfx938__)
      else cf = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(ia, ib, cf, false, false);
#endif
    }
  }
  if (lane == 0) out[blockIdx.x * 4 + threadIdx.x / 64] = type == 0 ? float(ci[0]) : cf[0];
}
} // namespace

extern "C" int humming_tops(float *out, int type, int blocks, int repeat, hipStream_t stream) {
  switch (type) {
    case 0: hipLaunchKernelGGL(bench<0>, dim3(blocks), dim3(256), 0, stream, out, repeat); break;
    case 1: hipLaunchKernelGGL(bench<1>, dim3(blocks), dim3(256), 0, stream, out, repeat); break;
    case 2: hipLaunchKernelGGL(bench<2>, dim3(blocks), dim3(256), 0, stream, out, repeat); break;
    case 3: hipLaunchKernelGGL(bench<3>, dim3(blocks), dim3(256), 0, stream, out, repeat); break;
    default: return hipErrorInvalidValue;
  }
  return hipGetLastError();
}
