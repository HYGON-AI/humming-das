// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace humming::hip {

template <class T>
__device__ __forceinline__ float to_float(T v);

template <>
__device__ __forceinline__ float to_float<hip_bfloat16>(hip_bfloat16 v) {
  return float(v);
}

template <>
__device__ __forceinline__ float to_float<half>(half v) {
  return __half2float(v);
}

__device__ __forceinline__ float fast_silu_mul(float gate, float up) {
  constexpr float kLog2e = 1.44269504088896340736f;
  const float e = __builtin_amdgcn_exp2f(-gate * kLog2e);
  return gate * __builtin_amdgcn_rcpf(1.0f + e) * up;
}

template <bool HasClamp>
__device__ __forceinline__ float apply_silu_mul(float gate, float up, float limit) {
  if constexpr (HasClamp) {
    gate = fminf(gate, limit);
    up = fmaxf(fminf(up, limit), -limit);
  }
  return fast_silu_mul(gate, up);
}

__device__ __forceinline__ int8_t quant_int8_rn(float v) {
  v = fminf(127.0f, fmaxf(-127.0f, v));
  return static_cast<int8_t>(__float2int_rn(v));
}

template <int BlockSize>
__device__ __forceinline__ float block_reduce_max(float val, float* smem) {
  static_assert(BlockSize % 64 == 0, "BlockSize must be a multiple of wave64");
  constexpr int kWaves = BlockSize / 64;
  val = fmaxf(val, __shfl_xor(val, 32, 64));
  val = fmaxf(val, __shfl_xor(val, 16, 64));
  val = fmaxf(val, __shfl_xor(val, 8, 64));
  val = fmaxf(val, __shfl_xor(val, 4, 64));
  val = fmaxf(val, __shfl_xor(val, 2, 64));
  val = fmaxf(val, __shfl_xor(val, 1, 64));

  if constexpr (kWaves == 1) {
    return val;
  } else {
    const int lane = threadIdx.x & 63;
    const int wave = threadIdx.x >> 6;
    if (lane == 0) smem[wave] = val;
    __syncthreads();
    float m = 0.0f;
    if (threadIdx.x < kWaves) {
      m = smem[threadIdx.x];
    }
    if constexpr (kWaves > 8) m = fmaxf(m, __shfl_xor(m, 8, 64));
    if constexpr (kWaves > 4) m = fmaxf(m, __shfl_xor(m, 4, 64));
    if constexpr (kWaves > 2) m = fmaxf(m, __shfl_xor(m, 2, 64));
    if constexpr (kWaves > 1) m = fmaxf(m, __shfl_xor(m, 1, 64));
    if (threadIdx.x == 0) smem[0] = m;
    __syncthreads();
    return smem[0];
  }
}

// Single-pass register-resident vectorized kernel for d % 8 == 0 && d <= 8192.
// Each thread loads 8x fp16/bf16 gate + 8x fp16/bf16 up via 128-bit uint4 loads,
// keeps activated fp32 values in registers, reduces row absmax via wave64 shuffles,
// quantizes to 8x int8, and writes back via a single 64-bit uint2 store.
template <class T, int BlockSize, bool Masked, bool HasClamp, bool ZeroInvalid, class CountT>
__global__ __launch_bounds__(BlockSize) void silu_mul_token_i8_vec8_kernel(
    const T* __restrict__ x,
    int8_t* __restrict__ q,
    float* __restrict__ scales,
    const CountT* __restrict__ counts,
    int64_t rows,
    int capacity,
    int d,
    float limit) {
  int64_t row_start, row_end, row_stride, valid_end;
  if constexpr (Masked) {
    const int64_t expert = blockIdx.x;
    int64_t valid = static_cast<int64_t>(counts[expert]);
    valid = valid < 0 ? 0 : (valid > capacity ? capacity : valid);
    const int64_t base = expert * capacity;
    const int64_t tok0 = (blockIdx.y + expert) % gridDim.y;
    row_start = base + tok0;
    valid_end = base + valid;
    row_end = ZeroInvalid ? (base + capacity) : valid_end;
    row_stride = gridDim.y;
  } else {
    int64_t valid = rows;
    if (counts != nullptr) {
      valid = static_cast<int64_t>(counts[0]);
      valid = valid < 0 ? 0 : (valid > rows ? rows : valid);
    }
    row_start = blockIdx.x;
    valid_end = valid;
    row_end = ZeroInvalid ? rows : valid_end;
    row_stride = gridDim.x;
  }

  if (row_start >= row_end) return;

  constexpr int kWaves = BlockSize / 64;
  __shared__ float smem[kWaves > 1 ? kWaves : 1];

  const int n_vec = d >> 3;
  const int tid = threadIdx.x;
  const bool active = tid < n_vec;

  for (int64_t row = row_start; row < row_end; row += row_stride) {
    if constexpr (ZeroInvalid) {
      if (row >= valid_end) {
        if (active) {
          reinterpret_cast<uint2*>(q + row * d)[tid] = make_uint2(0u, 0u);
        }
        if (tid == 0) scales[row] = 0.0f;
        continue;
      }
    }

    float act[8];
    float local_max = 0.0f;

    if (active) {
      const T* row_in = x + row * (int64_t(d) * 2);
      const uint4 gate_u4 = reinterpret_cast<const uint4*>(row_in)[tid];
      const uint4 up_u4 = reinterpret_cast<const uint4*>(row_in + d)[tid];
      const T* gate_v = reinterpret_cast<const T*>(&gate_u4);
      const T* up_v = reinterpret_cast<const T*>(&up_u4);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float v = apply_silu_mul<HasClamp>(to_float(gate_v[i]), to_float(up_v[i]), limit);
        act[i] = v;
        local_max = fmaxf(local_max, fabsf(v));
      }
    }

    const float row_max = block_reduce_max<BlockSize>(local_max, smem);
    const float scale = fmaxf(row_max * (1.0f / 127.0f), 1.0e-30f);
    if (tid == 0) {
      scales[row] = scale;
    }

    if (active) {
      const float inv_scale = (row_max > 1.27e-28f) ? (127.0f / row_max) : 0.0f;
      int8_t qv[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        qv[i] = quant_int8_rn(act[i] * inv_scale);
      }
      reinterpret_cast<uint2*>(q + row * d)[tid] = *reinterpret_cast<const uint2*>(qv);
    }

    if (row + row_stride < row_end) {
      __syncthreads();
    }
  }
}

// General 2-pass fallback kernel for arbitrary d > 8192 or d % 8 != 0.
template <class T, bool Masked, bool HasClamp, bool ZeroInvalid, class CountT>
__global__ __launch_bounds__(256) void silu_mul_token_i8_generic_kernel(
    const T* __restrict__ x,
    int8_t* __restrict__ q,
    float* __restrict__ scales,
    const CountT* __restrict__ counts,
    int64_t rows,
    int capacity,
    int d,
    float limit) {
  int64_t row_start, row_end, row_stride, valid_end;
  if constexpr (Masked) {
    const int64_t expert = blockIdx.x;
    int64_t valid = static_cast<int64_t>(counts[expert]);
    valid = valid < 0 ? 0 : (valid > capacity ? capacity : valid);
    const int64_t base = expert * capacity;
    const int64_t tok0 = (blockIdx.y + expert) % gridDim.y;
    row_start = base + tok0;
    valid_end = base + valid;
    row_end = ZeroInvalid ? (base + capacity) : valid_end;
    row_stride = gridDim.y;
  } else {
    int64_t valid = rows;
    if (counts != nullptr) {
      valid = static_cast<int64_t>(counts[0]);
      valid = valid < 0 ? 0 : (valid > rows ? rows : valid);
    }
    row_start = blockIdx.x;
    valid_end = valid;
    row_end = ZeroInvalid ? rows : valid_end;
    row_stride = gridDim.x;
  }

  if (row_start >= row_end) return;

  __shared__ float smem[4];
  const int tid = threadIdx.x;

  for (int64_t row = row_start; row < row_end; row += row_stride) {
    if constexpr (ZeroInvalid) {
      if (row >= valid_end) {
        int8_t* row_out = q + row * d;
        for (int col = tid; col < d; col += 256) {
          row_out[col] = 0;
        }
        if (tid == 0) scales[row] = 0.0f;
        continue;
      }
    }

    const T* row_in = x + row * (int64_t(d) * 2);
    float local_max = 0.0f;
    for (int col = tid; col < d; col += 256) {
      const float v = apply_silu_mul<HasClamp>(to_float(row_in[col]), to_float(row_in[d + col]), limit);
      local_max = fmaxf(local_max, fabsf(v));
    }

    const float row_max = block_reduce_max<256>(local_max, smem);
    const float scale = fmaxf(row_max * (1.0f / 127.0f), 1.0e-30f);
    if (tid == 0) {
      scales[row] = scale;
    }

    const float inv_scale = (row_max > 1.27e-28f) ? (127.0f / row_max) : 0.0f;
    int8_t* row_out = q + row * d;
    for (int col = tid; col < d; col += 256) {
      const float v = apply_silu_mul<HasClamp>(to_float(row_in[col]), to_float(row_in[d + col]), limit);
      row_out[col] = quant_int8_rn(v * inv_scale);
    }

    if (row + row_stride < row_end) {
      __syncthreads();
    }
  }
}

template <class T, bool Masked, bool HasClamp, bool ZeroInvalid, class CountT>
int dispatch_silu_mul_i8(
    const void* x,
    int8_t* q,
    float* scales,
    const void* counts,
    int64_t rows,
    int experts,
    int capacity,
    int d,
    float limit,
    hipStream_t stream) {
  dim3 grid;
  if constexpr (Masked) {
    const int grid_y = std::max(1, std::min(capacity, 16));
    grid = dim3(static_cast<uint32_t>(experts), static_cast<uint32_t>(grid_y));
  } else {
    const uint32_t grid_x = static_cast<uint32_t>(std::min<int64_t>(rows, 65535));
    grid = dim3(grid_x);
  }

  const auto* x_ptr = static_cast<const T*>(x);
  const auto* c_ptr = static_cast<const CountT*>(counts);

  if ((d & 7) == 0 && d <= 8192) {
    const int n_vec = d >> 3;
    auto run = [&](auto block_tag) {
      constexpr int B = decltype(block_tag)::value;
      hipLaunchKernelGGL(
          (silu_mul_token_i8_vec8_kernel<T, B, Masked, HasClamp, ZeroInvalid, CountT>),
          grid, dim3(B), 0, stream, x_ptr, q, scales, c_ptr, rows, capacity, d, limit);
    };
    if (n_vec <= 64) {
      run(std::integral_constant<int, 64>{});
    } else if (n_vec <= 128) {
      run(std::integral_constant<int, 128>{});
    } else if (n_vec <= 192) {
      run(std::integral_constant<int, 192>{});
    } else if (n_vec <= 256) {
      run(std::integral_constant<int, 256>{});
    } else if (n_vec <= 320) {
      run(std::integral_constant<int, 320>{});
    } else if (n_vec <= 384) {
      run(std::integral_constant<int, 384>{});
    } else if (n_vec <= 512) {
      run(std::integral_constant<int, 512>{});
    } else if (n_vec <= 640) {
      run(std::integral_constant<int, 640>{});
    } else if (n_vec <= 768) {
      run(std::integral_constant<int, 768>{});
    } else {
      run(std::integral_constant<int, 1024>{});
    }
  } else {
    hipLaunchKernelGGL(
        (silu_mul_token_i8_generic_kernel<T, Masked, HasClamp, ZeroInvalid, CountT>),
        grid, dim3(256), 0, stream, x_ptr, q, scales, c_ptr, rows, capacity, d, limit);
  }
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

template <class T, bool Masked, bool HasClamp, bool ZeroInvalid>
int dispatch_counts(
    const void* x,
    int8_t* q,
    float* scales,
    const void* counts,
    int64_t rows,
    int experts,
    int capacity,
    int d,
    float limit,
    int wide_counts,
    hipStream_t stream) {
  if (wide_counts) {
    return dispatch_silu_mul_i8<T, Masked, HasClamp, ZeroInvalid, int64_t>(
        x, q, scales, counts, rows, experts, capacity, d, limit, stream);
  }
  return dispatch_silu_mul_i8<T, Masked, HasClamp, ZeroInvalid, int32_t>(
      x, q, scales, counts, rows, experts, capacity, d, limit, stream);
}

template <class T>
int dispatch_flags(
    const void* x,
    int8_t* q,
    float* scales,
    const void* counts,
    int64_t rows,
    int experts,
    int capacity,
    int d,
    float limit,
    int masked,
    int has_clamp,
    int zero_invalid,
    int wide_counts,
    hipStream_t stream) {
  const int key = (masked ? 4 : 0) | (has_clamp ? 2 : 0) | (zero_invalid ? 1 : 0);
  switch (key) {
    case 0: return dispatch_counts<T, false, false, false>(x, q, scales, counts, rows, experts, capacity, d, limit, wide_counts, stream);
    case 1: return dispatch_counts<T, false, false, true>(x, q, scales, counts, rows, experts, capacity, d, limit, wide_counts, stream);
    case 2: return dispatch_counts<T, false, true, false>(x, q, scales, counts, rows, experts, capacity, d, limit, wide_counts, stream);
    case 3: return dispatch_counts<T, false, true, true>(x, q, scales, counts, rows, experts, capacity, d, limit, wide_counts, stream);
    case 4: return dispatch_counts<T, true, false, false>(x, q, scales, counts, rows, experts, capacity, d, limit, wide_counts, stream);
    case 5: return dispatch_counts<T, true, false, true>(x, q, scales, counts, rows, experts, capacity, d, limit, wide_counts, stream);
    case 6: return dispatch_counts<T, true, true, false>(x, q, scales, counts, rows, experts, capacity, d, limit, wide_counts, stream);
    case 7: return dispatch_counts<T, true, true, true>(x, q, scales, counts, rows, experts, capacity, d, limit, wide_counts, stream);
    default: return 1;
  }
}

}  // namespace humming::hip

extern "C" int humming_silu_mul_token_i8(
    const void* x,
    int8_t* q,
    float* scales,
    const void* counts,
    int64_t rows,
    int experts,
    int capacity,
    int d,
    float limit,
    int fp16,
    int masked,
    int has_clamp,
    int zero_invalid,
    int wide_counts,
    hipStream_t stream) {
  if (rows <= 0 || d <= 0) return 0;
  if (fp16) {
    return humming::hip::dispatch_flags<half>(
        x, q, scales, counts, rows, experts, capacity, d, limit, masked, has_clamp, zero_invalid, wide_counts, stream);
  }
  return humming::hip::dispatch_flags<hip_bfloat16>(
      x, q, scales, counts, rows, experts, capacity, d, limit, masked, has_clamp, zero_invalid, wide_counts, stream);
}
