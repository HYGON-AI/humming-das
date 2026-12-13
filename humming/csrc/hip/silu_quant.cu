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
  return __fdividef(gate, 1.0f + e) * up;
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

template <class CountT>
__device__ __forceinline__ void masked_row_offsets(
    const CountT* __restrict__ counts,
    int experts,
    int capacity,
    int* row_offsets) {
  constexpr int kWave = 64;
  if (threadIdx.x < kWave) {
    const int lane = threadIdx.x;
    if (lane == 0) row_offsets[0] = 0;
    int carry = 0;
    for (int base = 0; base < experts; base += kWave) {
      const int e = base + lane;
      int cnt = 0;
      if (e < experts) {
        int64_t raw = static_cast<int64_t>(counts[e]);
        raw = raw < 0 ? 0 : (raw > capacity ? capacity : raw);
        cnt = static_cast<int>(raw);
      }
#pragma unroll
      for (int delta = 1; delta < kWave; delta <<= 1) {
        const int up = __shfl_up(cnt, delta, kWave);
        if (lane >= delta) cnt += up;
      }
      if (e < experts) row_offsets[e + 1] = carry + cnt;
      carry += __shfl(cnt, kWave - 1, kWave);
    }
  }
  __syncthreads();
}

template <class T, int RowsPerBlock, int Segments, bool VectorAligned, bool HasClamp, class CountT>
__global__ __launch_bounds__(RowsPerBlock * 64) void silu_mul_token_i8_ep_compact_kernel(
    const T* __restrict__ x,
    int8_t* __restrict__ q,
    float* __restrict__ scales,
    const CountT* __restrict__ counts,
    int experts,
    int capacity,
    int d,
    float limit) {
  constexpr int kWave = 64;
  constexpr int kVec = 8;
  const int wave_id = threadIdx.x >> 6;
  const int lane = threadIdx.x & 63;

  extern __shared__ int row_offsets[];
  masked_row_offsets<CountT>(counts, experts, capacity, row_offsets);
  const int total_rows = row_offsets[experts];
  if (total_rows <= 0) return;

  for (int task = blockIdx.x * RowsPerBlock + wave_id;
       task < total_rows;
       task += gridDim.x * RowsPerBlock) {
    int expert = -1;
    for (int base = 0; base < experts; base += kWave) {
      const int e = base + lane;
      const uint64_t below = __ballot(e < experts && row_offsets[e] <= task);
      expert += __popcll(below);
      if (~below != 0ULL) break;
    }
    const int64_t row = static_cast<int64_t>(expert) * capacity + (task - row_offsets[expert]);
    const T* row_in = x + row * (static_cast<int64_t>(d) * 2);

    float act[Segments][kVec];
    float local_max = 0.0f;

#pragma unroll
    for (int s = 0; s < Segments; ++s) {
      const int col = (lane + s * kWave) * kVec;
      if (col < d) {
        if constexpr (VectorAligned) {
          const uint4 gate_u4 = *reinterpret_cast<const uint4*>(row_in + col);
          const uint4 up_u4 = *reinterpret_cast<const uint4*>(row_in + d + col);
          const T* gate_v = reinterpret_cast<const T*>(&gate_u4);
          const T* up_v = reinterpret_cast<const T*>(&up_u4);
#pragma unroll
          for (int i = 0; i < kVec; ++i) {
            const float v = apply_silu_mul<HasClamp>(to_float(gate_v[i]), to_float(up_v[i]), limit);
            act[s][i] = v;
            local_max = fmaxf(local_max, fabsf(v));
          }
        } else {
#pragma unroll
          for (int i = 0; i < kVec; ++i) {
            if (col + i < d) {
              const float v = apply_silu_mul<HasClamp>(
                  to_float(row_in[col + i]), to_float(row_in[d + col + i]), limit);
              act[s][i] = v;
              local_max = fmaxf(local_max, fabsf(v));
            } else {
              act[s][i] = 0.0f;
            }
          }
        }
      }
    }

    local_max = fmaxf(local_max, __shfl_xor(local_max, 32, 64));
    local_max = fmaxf(local_max, __shfl_xor(local_max, 16, 64));
    local_max = fmaxf(local_max, __shfl_xor(local_max, 8, 64));
    local_max = fmaxf(local_max, __shfl_xor(local_max, 4, 64));
    local_max = fmaxf(local_max, __shfl_xor(local_max, 2, 64));
    local_max = fmaxf(local_max, __shfl_xor(local_max, 1, 64));

    const float scale = fmaxf(local_max * (1.0f / 127.0f), 1.0e-30f);
    if (lane == 0) {
      scales[row] = scale;
    }
    const float inv_scale = (local_max > 1.27e-28f) ? (127.0f / local_max) : 0.0f;
    int8_t* row_out = q + row * d;

#pragma unroll
    for (int s = 0; s < Segments; ++s) {
      const int col = (lane + s * kWave) * kVec;
      if (col < d) {
        int8_t qv[kVec];
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          qv[i] = quant_int8_rn(act[s][i] * inv_scale);
        }
        if constexpr (VectorAligned) {
          *reinterpret_cast<uint2*>(row_out + col) = *reinterpret_cast<const uint2*>(qv);
        } else {
#pragma unroll
          for (int i = 0; i < kVec; ++i) {
            if (col + i < d) row_out[col + i] = qv[i];
          }
        }
      }
    }
  }
}

template <class T, int RowsPerBlock, int Segments, bool HasClamp, class CountT>
static void launch_ep_compact_vec(
    const T* x_ptr,
    int8_t* q,
    float* scales,
    const CountT* c_ptr,
    int experts,
    int capacity,
    int d,
    float limit,
    hipStream_t stream) {
  constexpr int kPersistentBlocks = 320;
  const int64_t max_blocks = (static_cast<int64_t>(experts) * capacity + RowsPerBlock - 1) / RowsPerBlock;
  const dim3 grid(static_cast<uint32_t>(std::max<int64_t>(1, std::min<int64_t>(max_blocks, kPersistentBlocks))));
  const dim3 block(static_cast<uint32_t>(RowsPerBlock * 64));
  const size_t smem = static_cast<size_t>(experts + 1) * sizeof(int);
  if ((d & 7) == 0) {
    hipLaunchKernelGGL(
        (silu_mul_token_i8_ep_compact_kernel<T, RowsPerBlock, Segments, true, HasClamp, CountT>),
        grid, block, smem, stream, x_ptr, q, scales, c_ptr, experts, capacity, d, limit);
  } else {
    hipLaunchKernelGGL(
        (silu_mul_token_i8_ep_compact_kernel<T, RowsPerBlock, Segments, false, HasClamp, CountT>),
        grid, block, smem, stream, x_ptr, q, scales, c_ptr, experts, capacity, d, limit);
  }
}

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

template <class T, int BlockSize, int NVecPerThread, bool Masked, bool HasClamp, bool ZeroInvalid, class CountT>
__global__ __launch_bounds__(BlockSize) void silu_mul_token_i8_vec8_multi_kernel(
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

  for (int64_t row = row_start; row < row_end; row += row_stride) {
    if constexpr (ZeroInvalid) {
      if (row >= valid_end) {
        uint2* out_vec = reinterpret_cast<uint2*>(q + row * d);
#pragma unroll
        for (int j = 0; j < NVecPerThread; ++j) {
          const int idx = tid + j * BlockSize;
          if (idx < n_vec) {
            out_vec[idx] = make_uint2(0u, 0u);
          }
        }
        if (tid == 0) scales[row] = 0.0f;
        continue;
      }
    }

    float act[NVecPerThread][8];
    float local_max = 0.0f;
    const T* row_in = x + row * (int64_t(d) * 2);
    const uint4* gate_vec = reinterpret_cast<const uint4*>(row_in);
    const uint4* up_vec = reinterpret_cast<const uint4*>(row_in + d);

#pragma unroll
    for (int j = 0; j < NVecPerThread; ++j) {
      const int idx = tid + j * BlockSize;
      if (idx < n_vec) {
        const uint4 gate_u4 = gate_vec[idx];
        const uint4 up_u4 = up_vec[idx];
        const T* gate_v = reinterpret_cast<const T*>(&gate_u4);
        const T* up_v = reinterpret_cast<const T*>(&up_u4);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float v = apply_silu_mul<HasClamp>(to_float(gate_v[i]), to_float(up_v[i]), limit);
          act[j][i] = v;
          local_max = fmaxf(local_max, fabsf(v));
        }
      }
    }

    const float row_max = block_reduce_max<BlockSize>(local_max, smem);
    const float scale = fmaxf(row_max * (1.0f / 127.0f), 1.0e-30f);
    if (tid == 0) {
      scales[row] = scale;
    }

    const float inv_scale = (row_max > 1.27e-28f) ? __fdividef(127.0f, row_max) : 0.0f;
    uint2* out_vec = reinterpret_cast<uint2*>(q + row * d);
#pragma unroll
    for (int j = 0; j < NVecPerThread; ++j) {
      const int idx = tid + j * BlockSize;
      if (idx < n_vec) {
        int8_t qv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          qv[i] = quant_int8_rn(act[j][i] * inv_scale);
        }
        out_vec[idx] = *reinterpret_cast<const uint2*>(qv);
      }
    }

    if (row + row_stride < row_end) {
      __syncthreads();
    }
  }
}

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
  const auto* x_ptr = static_cast<const T*>(x);
  const auto* c_ptr = static_cast<const CountT*>(counts);

  if constexpr (Masked && !ZeroInvalid) {
    if (c_ptr != nullptr && experts >= 1 && experts <= 4096 && capacity > 0 && d >= 1 && d <= 8192) {
      if (d <= 512) {
        launch_ep_compact_vec<T, 4, 1, HasClamp, CountT>(x_ptr, q, scales, c_ptr, experts, capacity, d, limit, stream);
      } else if (d <= 1024) {
        launch_ep_compact_vec<T, 4, 2, HasClamp, CountT>(x_ptr, q, scales, c_ptr, experts, capacity, d, limit, stream);
      } else if (d <= 1536) {
        launch_ep_compact_vec<T, 4, 3, HasClamp, CountT>(x_ptr, q, scales, c_ptr, experts, capacity, d, limit, stream);
      } else if (d <= 2048) {
        launch_ep_compact_vec<T, 4, 4, HasClamp, CountT>(x_ptr, q, scales, c_ptr, experts, capacity, d, limit, stream);
      } else if (d <= 2560) {
        launch_ep_compact_vec<T, 4, 5, HasClamp, CountT>(x_ptr, q, scales, c_ptr, experts, capacity, d, limit, stream);
      } else if (d <= 3072) {
        launch_ep_compact_vec<T, 4, 6, HasClamp, CountT>(x_ptr, q, scales, c_ptr, experts, capacity, d, limit, stream);
      } else if (d <= 3584) {
        launch_ep_compact_vec<T, 4, 7, HasClamp, CountT>(x_ptr, q, scales, c_ptr, experts, capacity, d, limit, stream);
      } else if (d <= 4096) {
        launch_ep_compact_vec<T, 4, 8, HasClamp, CountT>(x_ptr, q, scales, c_ptr, experts, capacity, d, limit, stream);
      } else if (d <= 6144) {
        launch_ep_compact_vec<T, 2, 12, HasClamp, CountT>(x_ptr, q, scales, c_ptr, experts, capacity, d, limit, stream);
      } else {
        launch_ep_compact_vec<T, 2, 16, HasClamp, CountT>(x_ptr, q, scales, c_ptr, experts, capacity, d, limit, stream);
      }
      return hipGetLastError() == hipSuccess ? 0 : 1;
    }
  }

  dim3 grid;
  if constexpr (Masked) {
    const int grid_y = std::max(1, std::min(capacity, 16));
    grid = dim3(static_cast<uint32_t>(experts), static_cast<uint32_t>(grid_y));
  } else {
    const uint32_t grid_x = static_cast<uint32_t>(std::min<int64_t>(rows, 65535));
    grid = dim3(grid_x);
  }

  const bool vec_aligned = ((reinterpret_cast<uintptr_t>(x_ptr) & 15) == 0) && ((reinterpret_cast<uintptr_t>(q) & 7) == 0);
  if (vec_aligned && (d & 7) == 0 && d <= 8192) {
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
  } else if (vec_aligned && (d & 7) == 0 && d <= 16384) {
    hipLaunchKernelGGL(
        (silu_mul_token_i8_vec8_multi_kernel<T, 512, 4, Masked, HasClamp, ZeroInvalid, CountT>),
        grid, dim3(512), 0, stream, x_ptr, q, scales, c_ptr, rows, capacity, d, limit);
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
