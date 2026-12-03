#pragma once

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <humming/datatype/dtypes.cuh>
#include <humming/mma/hip/mmac.cuh>

namespace humming::hip {
using F16x4 = _Float16 __attribute__((ext_vector_type(4)));
using B16x4 = short __attribute__((ext_vector_type(4)));

template <bool bf16>
__device__ __forceinline__ F32x4 mmac_f16(F16x4 a, F16x4 b, F32x4 c) {
#if defined(__gfx936__)
  if constexpr (bf16) return __builtin_amdgcn_mmac_f32_16x16x16bf16(__builtin_bit_cast(B16x4, a), __builtin_bit_cast(B16x4, b), c);
  return __builtin_amdgcn_mmac_f32_16x16x16f16(a, b, c);
#elif defined(__gfx938__)
  if constexpr (bf16) return __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(__builtin_bit_cast(B16x4, a), __builtin_bit_cast(B16x4, b), c, false, false);
  return __builtin_hcu_mmac_f32_16x16x16_f16_lit_lts(a, b, c, false, false);
#else
  __builtin_unreachable();
#endif
}

template <typename T>
__device__ __forceinline__ float decode(unsigned code) {
  if constexpr (T::kIsIntegerType) {
    return static_cast<float>(code);
  } else {
    constexpr unsigned bits = T::kExponentBits + T::kMantissaBits;
    constexpr unsigned mask = (1u << bits) - 1;
    const bool negative = T::kIsSigned && (code & (1u << bits));
    const unsigned magnitude = code & mask;
    if constexpr (std::is_same_v<T, Float4E2M1>) {
      constexpr unsigned twice_magnitude = 0xc8643210;
      float x = float((twice_magnitude >> (4 * magnitude)) & 15) * 0.5f;
      return negative ? -x : x;
    } else if constexpr (T::kExponentBits == 0) return negative ? -float(magnitude) : float(magnitude);
    else {
      constexpr int bias = (1 << (T::kExponentBits - 1)) - 1;
      const int exp = magnitude >> T::kMantissaBits;
      constexpr int unit = 1 << T::kMantissaBits;
      float x = ldexpf((exp ? unit : 0) + (magnitude & (unit - 1)), max(exp, 1) - bias - int(T::kMantissaBits));
      return negative ? -x : x;
    }
  }
}

template <int bits>
__device__ __forceinline__ unsigned unpack(const uint32_t *words, int index) {
  uint64_t bit = uint64_t(index) * bits;
  unsigned shift = bit % 32;
  unsigned value = words[bit / 32] >> shift;
  if constexpr (32 % bits != 0) {
    if (shift + bits > 32) value |= words[bit / 32 + 1] << (32 - shift);
  }
  return value & ((1u << bits) - 1);
}

template <typename A>
__device__ __forceinline__ float load_activation(const void *input, int64_t index) {
  if constexpr (std::is_same_v<A, Float16>) return static_cast<const half *>(input)[index];
  else if constexpr (std::is_same_v<A, BFloat16>) return static_cast<const hip_bfloat16 *>(input)[index];
  else {
    constexpr int per_byte = 8 / A::kBits;
    unsigned value = static_cast<const uint8_t *>(input)[index / per_byte];
    unsigned code = (value >> (index % per_byte * A::kBits)) & ((1u << A::kBits) - 1);
    if constexpr (A::kIsIntegerType) return int(code ^ (1u << (A::kBits - 1))) - int(1u << (A::kBits - 1));
    else return decode<A>(code);
  }
}

template <typename T>
__device__ __forceinline__ float input_scale(const void *scale, int64_t row, int rows, int group, int groups, bool m_major) {
  if (!scale) return 1.f;
  const int64_t stride = (int64_t(rows) + 3) / 4 * 4;
  if constexpr (std::is_same_v<T, Float32>) {
    return static_cast<const float *>(scale)[m_major ? group * stride + row : row * groups + group];
  } else {
    auto index = m_major ? (group / 4 * stride + row) * 4 + group % 4 : row * ((groups + 3) / 4 * 4) + group;
    unsigned code = static_cast<const uint8_t *>(scale)[index];
    if constexpr (std::is_same_v<T, Float8E8M0>) return ldexpf(1.f, int(code) - 127);
    else return decode<T>(code);
  }
}

template <bool bf16>
__device__ __forceinline__ _Float16 operand(float x) {
  if constexpr (bf16) return __builtin_bit_cast(_Float16, hip_bfloat16(x));
  return static_cast<_Float16>(x);
}

template <typename W>
__device__ __forceinline__ float unpack_weight(const uint32_t *row, int index, const float *zp,
    int64_t channel, int groups, int wg) {
  float v = decode<W>(unpack<W::kBits>(row, index));
  if (zp) return v - zp[channel * groups + index / wg];
  if constexpr (W::kIsIntegerType) v -= float(1u << (W::kBits - 1));
  return v;
}

template <int encoding, class A>
__device__ __forceinline__ float weight_scale_value(const void *ws, int64_t index) {
  if constexpr (encoding == 1) return static_cast<const int16_t *>(ws)[index];
  if constexpr (encoding == 2) {
    int exponent = static_cast<const uint8_t *>(ws)[index] + int(std::is_same_v<A, Int8>);
    return ldexpf(1.f, exponent);
  }
  if constexpr (encoding == 3) {
    const uint32_t code = static_cast<const uint8_t *>(ws)[index];
    // OCP E8M0 represents 2^(code-127), including subnormal FP32 at 0 and NaN at 255.
    const uint32_t bits = code == 0 ? 0x00400000u : code == 255 ? 0x7fc00000u : code << 23;
    return __builtin_bit_cast(float, bits);
  }
  return static_cast<const float *>(ws)[index];
}

// Convert one canonical weight nibble to exact E4M3 register bits.
template <typename T>
__host__ __device__ constexpr uint8_t nibble_to_e4m3(uint8_t code) {
  static_assert(std::is_same_v<T, UInt4> || std::is_same_v<T, Float4E2M1> || std::is_same_v<T, Float4E0M3>);
  if constexpr (std::is_same_v<T, UInt4>) {
    // Checkpoint codes 0..15 represent -8..7, including the asymmetric endpoint -8.
    constexpr uint64_t negative = 0xb8c0c4c8caccced0ULL;
    constexpr uint64_t positive = 0x4e4c4a4844403800ULL;
    return uint8_t(((code & 8) ? positive : negative) >> (8 * (code & 7)));
  }
  // Magnitudes are {0,.5,1,1.5,2,3,4,6} or {0,1,2,3,4,5,6,7}.
  constexpr uint64_t magnitudes = std::is_same_v<T, Float4E2M1>
      ? 0x4c4844403c383000ULL : 0x4e4c4a4844403800ULL;
  return uint8_t(magnitudes >> (8 * (code & 7))) | ((code & 8) << 4);
}

// One wave consumes 64 consecutive lane fragments per 16-column x 32-K weight tile.
template <class W>
__device__ __forceinline__ const uint32_t *fp8_panel_fragment(const uint32_t *weight, int64_t channel, int k, int pos) {
  const int64_t tile = (channel / 16) * (k / 32) + pos / 32;
  const int lane = (pos % 32) / 8 * 16 + channel % 16;
  return weight + (tile * 64 + lane) * (W::kBits / 4);
}

template <class T>
__device__ __forceinline__ I32x2 load_aligned_fp8_fragment(const uint8_t *source) {
  uint64_t bytes = 0;
  if constexpr (T::kBits == 8) {
    __builtin_memcpy(&bytes, source, sizeof(bytes));
  } else {
    uint32_t word;
    __builtin_memcpy(&word, source, sizeof(word));
#pragma unroll
    for (int j = 0; j < 8; ++j)
      bytes |= uint64_t(nibble_to_e4m3<T>(word >> (4 * j))) << (8 * j);
  }
  return __builtin_bit_cast(I32x2, bytes);
}

template <typename T>
__device__ __forceinline__ I32x2 load_fp8_fragment(const uint8_t *row, int first, int end) {
  uint64_t data = 0;
  if (first + 8 <= end && (T::kBits == 8 || first % 2 == 0))
    return load_aligned_fp8_fragment<T>(row + int64_t(first) * T::kBits / 8);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int k = first + j;
    if (k < end) {
      uint8_t code;
      if constexpr (T::kBits == 8) code = row[k];
      else code = nibble_to_e4m3<T>(row[k / 2] >> (4 * (k % 2)));
      data |= uint64_t(code) << (8 * j);
    }
  }
  return __builtin_bit_cast(I32x2, data);
}

// Expand eight consecutive checkpoint nibbles to one signed-byte MMAC operand.
template <class W>
__device__ __forceinline__ uint64_t unpack_i8_fragment(uint32_t word) {
  uint64_t bytes = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const unsigned nibble = (word >> (4 * j)) & 15;
    int value;
    if constexpr (W::kIsIntegerType) {
      value = int(nibble) - 8;
    } else {
      const unsigned magnitude = nibble & 7;
      // E2M1 uses twice its exact value; the accumulator rescales after MMAC.
      const int absolute = std::is_same_v<W, Float4E2M1>
          ? int((0xc8643210u >> (4 * magnitude)) & 15) : int(magnitude);
      value = (nibble & 8) ? -absolute : absolute;
    }
    bytes |= uint64_t(uint8_t(value)) << (8 * j);
  }
  return bytes;
}

// Each wave produces 16x16 outputs. Low-bit weights remain packed in global
// memory. Accumulate each quantization group before applying FP32 scales.
template <class A, class W, class AS, class Out, int mode, bool wide_layout, bool use_bf16, bool integer_mmac, bool half_accum = false, int scale_encoding = 0, bool native_fp8 = false, int waves_n = 4, bool fp8_panel = false>
__global__ void mixed_gemm(const void *input, const uint32_t *weight, const void *ws, const float *zp,
    const float *ws2, const float *bias, const void *as, const float *as2, Out *output,
    const void *layout_ptr, const int *sorted, const int *expert_ids, const int *padded,
    int rows, int n, int k, int experts, int top_k, int route_block, int sorted_capacity,
    int ag, int wg, int ng, int step_size, int ws2_width, int as_rows, int as2_rows, bool m_major) {
  const int lane = threadIdx.x % 64, r = lane % 16, g = lane / 16;
  const int col_start = (blockIdx.x * waves_n + threadIdx.x / 64) * 16;
  if (col_start >= n) return;
  const int operand_col = col_start + r;
  int expert = blockIdx.z;
  int64_t first = 0, live = rows;
  using Index = std::conditional_t<wide_layout, int64_t, int>;
  const auto *layout = static_cast<const Index *>(layout_ptr);
  if constexpr (mode == 1) {
    const int capacity = rows / experts;
    first = int64_t(expert) * capacity;
    live = min(int64_t(capacity), int64_t(layout[expert]));
  } else if constexpr (mode == 2) {
    first = max(int64_t(0), int64_t(layout[expert]));
    live = min(live, int64_t(layout[expert + 1])) - first;
  } else if constexpr (mode == 3) {
    first = int64_t(blockIdx.y) * route_block;
    live = min(int64_t(route_block), min(sorted_capacity, *padded) - first);
    if (live <= 0) return;
    expert = expert_ids[blockIdx.y];
    if (expert < 0 || expert >= experts) return;
  }
  int groups = (k + wg - 1) / wg, in_groups = (k + ag - 1) / ag;
  int64_t scale_base = int64_t(expert) * ((n + ng - 1) / ng) * groups;
  const int64_t b_row = int64_t(expert) * n + operand_col;
  for (int64_t m = mode == 3 ? 0 : blockIdx.y * 16; m < live; m += mode == 3 ? 16 : gridDim.y * 16) {
    int64_t out_row = first + m + r;
    bool active = m + r < live;
    if constexpr (mode == 3) {
      out_row = active ? sorted[out_row] : -1;
      active = out_row >= 0 && out_row < int64_t(rows) * top_k;
    }
    int64_t in_row = active ? (mode == 3 ? out_row / top_k : out_row) : 0;
    F32x4 sum{};
    for (int start = 0; start < k; start += step_size) {
      F32x4 partial{};
      int end = min(k, start + step_size);
      const uint32_t *weights = weight + (operand_col < n ? b_row * (int64_t(k) * W::kBits / 32) : 0);
      float i_scale = input_scale<AS>(as, as_rows == 1 ? 0 : in_row, rows, start / ag, in_groups, m_major);
      if constexpr (integer_mmac) {
        I32x4 iacc{};
        for (int pos = start; pos < end; pos += 32) {
          uint64_t av = 0, bv = 0;
          constexpr bool packed4 = W::kBits == 4 && (W::kIsIntegerType ||
              std::is_same_v<W, Float4E2M1> || std::is_same_v<W, Float4E0M3>);
          if constexpr (std::is_same_v<A, Int8> && (packed4 || (W::kIsIntegerType && W::kBits == 8))) {
            const int first_k = pos + g * 8;
            if (!zp && pos + 32 <= end && (!packed4 || first_k % 8 == 0)) {
              if (active) __builtin_memcpy(&av, static_cast<const uint8_t *>(input) + in_row * k + first_k, 8);
              if (operand_col < n) {
                if constexpr (packed4) {
                  bv = unpack_i8_fragment<W>(weights[first_k / 8]);
                } else {
                  __builtin_memcpy(&bv, reinterpret_cast<const uint8_t *>(weights) + first_k, 8);
                  bv ^= 0x8080808080808080ULL;
                }
              }
              iacc = mmac_i8(__builtin_bit_cast(I32x2, av), __builtin_bit_cast(I32x2, bv), iacc);
              continue;
            }
          }
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int ix = pos + g * 8 + j;
            if (ix < end) {
              if (active) av |= uint64_t(uint8_t(int(load_activation<A>(input, in_row * k + ix)))) << (8 * j);
              if (operand_col < n) {
                float v = unpack_weight<W>(weights, ix, zp, b_row, groups, wg);
                if constexpr (std::is_same_v<W, Float4E2M1>) v *= 2.f;
                bv |= uint64_t(uint8_t(int(v))) << (8 * j);
              }
            }
          }
          iacc = mmac_i8(__builtin_bit_cast(I32x2, av), __builtin_bit_cast(I32x2, bv), iacc);
        }
        partial = __builtin_convertvector(iacc, F32x4);
        if constexpr (std::is_same_v<W, Float4E2M1>) partial *= 0.5f;
      }
      else if constexpr (native_fp8) {
#if defined(__gfx938__)
        const auto *a_row = static_cast<const uint8_t *>(input) + in_row * k;
        const auto *w_row = reinterpret_cast<const uint8_t *>(weights);
        for (int pos = start; pos < end; pos += 32) {
          const int first_k = pos + g * 8;
          I32x2 av{}, bv{};
          if (active) av = load_fp8_fragment<A>(a_row, first_k, end);
          if constexpr (fp8_panel) {
            // Panel eligibility guarantees full N and K tiles, including scale-group boundaries.
            const auto *fragment = fp8_panel_fragment<W>(weight, b_row, k, first_k);
            bv = load_aligned_fp8_fragment<W>(reinterpret_cast<const uint8_t *>(fragment));
          } else if (operand_col < n) {
            bv = load_fp8_fragment<W>(w_row, first_k, end);
          }
          partial = mmac_fp8<std::is_same_v<A, Float8E5M2>, std::is_same_v<W, Float8E5M2>>(av, bv, partial);
        }
#elif defined(__HIP_DEVICE_COMPILE__)
        static_assert(!native_fp8, "Native FP8 MMAC requires gfx938");
#endif
      } else {
        for (int pos = start; pos < end; pos += 16) {
          F16x4 av{}, bv{};
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int ix = pos + g * 4 + j;
            if (ix < end) {
              if (active) {
                float v = load_activation<A>(input, in_row * k + ix);
                if constexpr (half_accum) v *= i_scale;
                av[j] = operand<use_bf16>(v);
              }
              if (operand_col < n) {
                float v;
                if constexpr (fp8_panel) {
                  const auto *fragment = fp8_panel_fragment<W>(weight, b_row, k, ix);
                  v = unpack_weight<W>(fragment, ix % 8, nullptr, 0, 1, 8);
                } else {
                  v = unpack_weight<W>(weights, ix, zp, b_row, groups, wg);
                }
                if constexpr (half_accum) v *= weight_scale_value<scale_encoding, A>(ws, scale_base + int64_t(operand_col / ng) * groups + start / wg);
                bv[j] = operand<use_bf16>(v);
              }
            }
          }
          partial = mmac_f16<use_bf16>(av, bv, partial);
          if constexpr (half_accum)
            partial = __builtin_convertvector(__builtin_convertvector(partial, F16x4), F32x4);
        }
      }

#pragma unroll
      for (int t = 0; t < 4; ++t) {
        int col = col_start + g + 4 * t;
        if (col < n) {
          if constexpr (half_accum) sum[t] = static_cast<_Float16>(sum[t] + partial[t]);
          else sum[t] += partial[t] * i_scale * weight_scale_value<scale_encoding, A>(ws, scale_base + int64_t(col / ng) * groups + start / wg);
        }
      }
    }
    if (active) {
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        int col = col_start + g + 4 * t;
        if (col < n) {
          float v = sum[t];
          if (as2) v *= as2[as2_rows == 1 ? 0 : in_row];
          if (ws2) v *= ws2[int64_t(expert) * ws2_width + (ws2_width == 1 ? 0 : col)];
          if (bias) v += bias[int64_t(expert) * n + col];
          output[out_row * n + col] = static_cast<Out>(v);
        }
      }
    }
  }
}
} // namespace humming::hip
