#include <humming/mma/hip/gemm.cuh>
#include <type_traits>

namespace humming::hip::gfx936 {
using Words = unsigned __attribute__((ext_vector_type(4)));

// Float32 2^23 and binary16 2^10 both have a unit in the last place of one.
// Insert a nibble into the mantissa and subtract the base plus the INT4 midpoint.
template <bool bf16>
__device__ __forceinline__ _Float16 decode_nibble(unsigned code) {
  if constexpr (bf16) {
    float v = __builtin_bit_cast(float, 0x4b000000u | code) - 8388616.f;
    return __builtin_bit_cast(_Float16, (uint16_t)(__builtin_bit_cast(unsigned, v) >> 16));
  }
  return __builtin_bit_cast(_Float16, (uint16_t)(0x6400 | code)) - (_Float16)1032;
}

template <class Scale>
__device__ __forceinline__ F32x4 load_scales(const Scale* ptr) {
  F32x4 values{};
  if constexpr (std::is_same_v<Scale, float>)
    __builtin_memcpy(&values, ptr, sizeof(values));
  else {
    F16x4 fragments;
    __builtin_memcpy(&fragments, ptr, sizeof(fragments));
    if constexpr (std::is_same_v<Scale, half>)
      values = __builtin_convertvector(fragments, F32x4);
    else {
      auto bits = __builtin_bit_cast(B16x4, fragments);
#pragma unroll
      for (int i = 0; i < 4; i++) values[i] = __builtin_bit_cast(float, unsigned(uint16_t(bits[i])) << 16);
    }
  }
  return values;
}
// The two integer instructions consume the same eight packed bytes per lane.
template <int bits>
__device__ __forceinline__ I32x4 integer_mmac(I32x2 a, I32x2 b, I32x4 acc) {
  if constexpr (bits == 8) return mmac_i8(a, b, acc);
#if defined(__gfx936__)
  return __builtin_amdgcn_mmac_i32_16x16x64i4(__builtin_bit_cast(long, a), __builtin_bit_cast(long, b), acc);
#else
  __builtin_unreachable();
#endif
}

template <int bits, class Out, bool half_accum, bool group32, class Scale>
__device__ __forceinline__ void compute_tile(const void* input, const unsigned* weight, const Scale* scales,
                                             const float* token_scale, Out* out, const int* sorted, int mode,
                                             int top_k, int rows, int e, int start, int live, int col_tile,
                                             int n, int k, int group_k) {
  constexpr int chunk = bits <= 8 ? 64 : 32;
  constexpr int words = 4;
  int lane = threadIdx.x % 64, r = lane % 16, g = lane / 16;
  int out_row = start + r;
  bool valid = r < live;
  if (mode == 3) {
    out_row = valid ? sorted[out_row] : -1;
    valid = out_row >= 0 && out_row < int64_t(rows) * top_k;
  }
  int in_row = valid ? (mode == 3 ? out_row / top_k : out_row) : 0;
  const int groups = k / group_k;
  const int nt = n / 16;
  const auto* base =
      weight + (int64_t(e) * n * k * (bits <= 8 ? 8 : 4) / 32) + (col_tile * 64 + lane) * words;
  I32x4 i_sum{};
  F32x4 sum{};
  if constexpr (bits <= 8) {
    const auto* a = static_cast<const int8_t*>(input) + int64_t(in_row) * k;
    for (int h = 0; h < k / chunk; h++) {
      Words b;
      __builtin_memcpy(&b, base + int64_t(h) * nt * 64 * words, 16);
#pragma unroll
      for (int j = 0; j < 2; j++) {
        I32x2 av, bv = {int(b[2 * j]), int(b[2 * j + 1])};
        __builtin_memcpy(&av, a + h * 64 + j * 32 + g * 8, 8);
        i_sum = integer_mmac<bits>(av, bv, i_sum);
      }
    }
  } else {
    const auto* a = static_cast<const Out*>(input) + int64_t(in_row) * k;
    constexpr bool bf16 = std::is_same_v<Out, hip_bfloat16>;
    // Each lane loads four K32 slices together, then reuses its 128-bit load
    // across eight matrix instructions. Quantization scales apply per group.
    F32x4 part{};
    const int parts = group_k / 32;
    const auto* sw = scales + int64_t(e) * groups * n + col_tile * 16;
    for (int tile = 0; tile < k / 128; tile++) {
      Words packed;
      __builtin_memcpy(&packed, base + int64_t(tile) * nt * 64 * 4, 16);
      const auto* tile_scales = scales + ((int64_t(e) * (k / 128) + tile) * nt + col_tile) * 64;
#pragma unroll
      for (int bindex = 0; bindex < 4; bindex++) {
        int h = tile * 4 + bindex;
        int group = group32 ? h : h / parts;
        unsigned w = packed[bindex];
        float weight_factor = 1.f;
        if constexpr (half_accum)
          weight_factor =
              group32 ? tile_scales[(r % 4) * 16 + bindex * 4 + r / 4] : sw[int64_t(group) * n + r];
#pragma unroll
        for (int j = 0; j < 2; j++) {
          F16x4 av, bv;
          __builtin_memcpy(&av, a + h * 32 + j * 16 + g * 4, 8);
#pragma unroll
          for (int z = 0; z < 4; z++) {
            unsigned u = (w >> (16 * j + 4 * z)) & 15;
            if constexpr (half_accum)
              bv[z] = operand<false>((float(u) - 8.f) * weight_factor);
            else
              bv[z] = decode_nibble<bf16>(u);
          }
          part = mmac_f16<bf16>(av, bv, part);
          if constexpr (half_accum)
            part = __builtin_convertvector(__builtin_convertvector(part, F16x4), F32x4);
        }
        if (group32 || h + 1 == (group + 1) * parts) {
          F32x4 factors{};
          if constexpr (group32 && !half_accum) factors = load_scales(tile_scales + g * 16 + bindex * 4);
#pragma unroll
          for (int z = 0; z < 4; z++) {
            if constexpr (half_accum)
              sum[z] = (_Float16)(sum[z] + part[z]);
            else if constexpr (group32)
              sum[z] += part[z] * factors[z];
            else
              sum[z] += part[z] * float(sw[int64_t(group) * n + g + 4 * z]);
          }
          part = {};
        }
      }
    }
  }
  if (valid) {
#pragma unroll
    for (int z = 0; z < 4; z++) {
      int col = col_tile * 16 + g + 4 * z;
      float y;
      if constexpr (bits <= 8)
        y = float(i_sum[z]) * token_scale[in_row] * float(scales[int64_t(e) * n + col]);
      else
        y = sum[z];
      if constexpr (std::is_same_v<Out, half>) asm("" : "+v"(y));
      out[int64_t(out_row) * n + col] = static_cast<Out>(y);
    }
  }
  return;
}

template <int bits, class Out, bool half_accum, class Scale>
__device__ __forceinline__ void panel_tile(const void* input, const unsigned* weight, const Scale* scales,
                                           const float* token_scale, Out* out, const int* sorted, int mode,
                                           int top_k, int rows, int e, int start, int live, int col_tile,
                                           int n, int k, int group_k) {
  if (bits == 16 && group_k == 32)
    compute_tile<bits, Out, half_accum, true>(input, weight, scales, token_scale, out, sorted, mode, top_k,
                                              rows, e, start, live, col_tile, n, k, group_k);
  else
    compute_tile<bits, Out, half_accum, false>(input, weight, scales, token_scale, out, sorted, mode, top_k,
                                               rows, e, start, live, col_tile, n, k, group_k);
  return;
}

// Visit neighboring output tiles with the same activation fragments.
template <int bits, class Out, int tiles, class Scale>
__device__ __forceinline__ void masked_column_tiles(const void* input, const unsigned* weights,
                                                    const Scale* scales, const float* sx, Out* out,
                                                    int expert, int first, int live, int tile_n, int n,
                                                    int k) {
  int lane = threadIdx.x % 64, row = lane % 16, g = lane / 16, nt = n / 16;
  int64_t input_row = first + (row < live ? row : 0);
  constexpr int step = bits <= 8 ? 64 : 128;
  constexpr bool bf16 = std::is_same_v<Out, hip_bfloat16>;
  const auto* w = weights + ((int64_t(expert) * k / step * nt + tile_n) * 64 + lane) * 4;
  F32x4 sum[tiles]{};
  I32x4 isum[tiles]{};
  for (int h = 0; h < k / step; h++) {
    Words b[tiles];
#pragma unroll
    for (int v = 0; v < tiles; v++) __builtin_memcpy(&b[v], w + (int64_t(h) * nt + v) * 256, 16);
    if constexpr (bits <= 8) {
      const auto* x = static_cast<const int8_t*>(input) + input_row * k + h * 64 + g * 8;
#pragma unroll
      for (int j = 0; j < 2; j++) {
        I32x2 a;
        __builtin_memcpy(&a, x + 32 * j, 8);
#pragma unroll
        for (int v = 0; v < tiles; v++)
          isum[v] = integer_mmac<bits>(a, I32x2{int(b[v][2 * j]), int(b[v][2 * j + 1])}, isum[v]);
      }
    } else {
      const auto* x = static_cast<const Out*>(input) + input_row * k + h * 128 + g * 4;
      const auto* sw = scales + ((int64_t(expert) * k / 128 + h) * nt + tile_n) * 64 + g * 16;
#pragma unroll
      for (int group = 0; group < 4; group++) {
        F32x4 partial[tiles]{};
#pragma unroll
        for (int j = 0; j < 2; j++) {
          F16x4 a;
          __builtin_memcpy(&a, x + group * 32 + j * 16, 8);
#pragma unroll
          for (int v = 0; v < tiles; v++) {
            F16x4 b4;
#pragma unroll
            for (int z = 0; z < 4; z++) {
              unsigned code = (b[v][group] >> (16 * j + 4 * z)) & 15;
              b4[z] = decode_nibble<bf16>(code);
            }
            partial[v] = mmac_f16<bf16>(a, b4, partial[v]);
          }
        }
#pragma unroll
        for (int v = 0; v < tiles; v++) {
          F32x4 factors;
          factors = load_scales(sw + 64 * v + 4 * group);
          sum[v] += partial[v] * factors;
        }
      }
    }
  }
  if (row < live) {
#pragma unroll
    for (int v = 0; v < tiles; v++) {
#pragma unroll
      for (int z = 0; z < 4; z++) {
        int col = (tile_n + v) * 16 + g + 4 * z;
        float value;
        if constexpr (bits <= 8)
          value = float(isum[v][z]) * sx[input_row] * float(scales[int64_t(expert) * n + col]);
        else
          value = sum[v][z];
        if constexpr (std::is_same_v<Out, half>) asm("" : "+v"(value));
        out[input_row * n + col] = static_cast<Out>(value);
      }
    }
  }
  return;
}
template <int bits, class Out, class Count, int waves, bool half_accum, int width, class Scale>
__global__ __launch_bounds__(waves * 64) void bmz_integer_gemm(
    const void* input, const unsigned* weights, const Scale* scales, const float* sx, Out* out,
    const Count* layout, const int* sorted, const int* ids, const int* padded, int mode, int rows,
    int experts, int n, int k, int group_k, int top_k, int block_rows, int sorted_capacity) {
#if defined(__gfx936__)
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
  const int columns = (n / 16 + waves * width - 1) / (waves * width);
  if (mode == 1 && experts <= 64) {
    const int lane = threadIdx.x % 64, cap = rows / experts;
    const int count = lane < experts ? int(min(int64_t(cap), max(int64_t(0), int64_t(layout[lane])))) : 0;
    const uint64_t mask = __ballot(count > 0), before = (uint64_t(1) << lane) - 1;
    int end = __popcll(mask & before) + int(count > 0), total = __popcll(mask);
    if (__ballot(count > 16)) {
      end = (count + 15) / 16;
#pragma unroll
      for (int shift = 1; shift < 64; shift *= 2) {
        int v = __shfl_up(end, shift);
        if (lane >= shift) end += v;
      }
      total = __shfl(end, 63);
    }
    for (int task = blockIdx.x; task < int64_t(total) * columns; task += gridDim.x) {
      int row_tile = task / columns;
      const uint64_t owners = __ballot(row_tile < end);
      int e = __ffsll(static_cast<unsigned long long>(owners)) - 1;
      int live = __shfl(count, e), first = __shfl(end, e) - (live + 15) / 16;
      int m = (row_tile - first) * 16, col = ((task % columns) * waves + wave) * width;
      if constexpr (width > 1) {
        if (col < n / 16)
          masked_column_tiles<bits, Out, width>(input, weights, scales, sx, out, e, e * cap + m, live - m,
                                                col, n, k);
      } else if (col < n / 16)
        panel_tile<bits, Out, half_accum>(input, weights, scales, sx, out, sorted, mode, top_k, rows, e,
                                          e * cap + m, live - m, col, n, k, group_k);
    }
    return;
  }
  const int col = blockIdx.x * waves + wave;
  if (col >= n / 16) return;
  int e = blockIdx.z, first = 0, live = rows;
  if (mode == 1) {
    int cap = rows / experts;
    first = e * cap;
    live = int(min(int64_t(cap), int64_t(layout[e])));
  }
  if (mode == 2) {
    first = int(min(int64_t(rows), max(int64_t(0), int64_t(layout[e]))));
    live = int(min(int64_t(rows), int64_t(layout[e + 1]))) - first;
  }
  if (mode == 3) {
    first = blockIdx.y * block_rows;
    live = min(block_rows, min(*padded, sorted_capacity) - first);
    if (live <= 0) return;
    e = ids[blockIdx.y];
    if (e < 0 || e >= experts) return;
  }
  for (int m = mode == 3 ? 0 : int(blockIdx.y) * 16; m < live; m += mode == 3 ? 16 : int(gridDim.y) * 16)
    panel_tile<bits, Out, half_accum>(input, weights, scales, sx, out, sorted, mode, top_k, rows, e,
                                      first + m, live - m, col, n, k, group_k);
#endif
  return;
}

template <class Out, class Count, bool half_accum, int waves, int width, class Scale>
auto select_kernel(int bits) {
  if constexpr (!half_accum && std::is_same_v<Scale, float>) {
    if (bits == 4) return bmz_integer_gemm<4, Out, Count, waves, false, width, Scale>;
    if (bits == 8) return bmz_integer_gemm<8, Out, Count, waves, false, width, Scale>;
  }
  return bmz_integer_gemm<16, Out, Count, waves, half_accum, width, Scale>;
}
template <class Out, class Count, bool half_accum = false, class Scale = float>
int dispatch(const void* a, const unsigned* w, const void* sw, const float* sx, Out* out, const void* layout,
             const int* sorted, const int* ids, const int* padded, int mode, int rows, int experts, int n,
             int k, int group_k, int top_k, int block_rows, int sorted_capacity, int blocks, int bits,
             int waves, int grid, int width, hipStream_t stream) {
  auto kernel = select_kernel<Out, Count, half_accum, 4, 1, Scale>(bits);
  if constexpr (!half_accum) {
    if (width == 1 && waves == 2)
      kernel = select_kernel<Out, Count, false, 2, 1, Scale>(bits);
    else if (width == 2 && waves == 2)
      kernel = select_kernel<Out, Count, false, 2, 2, Scale>(bits);
    else if (width == 2)
      kernel = select_kernel<Out, Count, false, 4, 2, Scale>(bits);
    else if (width == 4)
      kernel = select_kernel<Out, Count, false, 4, 4, Scale>(bits);
  }
  // Integer paths index K in packed bytes. One K64 INT4 step consumes 32 bytes.
  if (bits == 4) {
    k /= 2;
    group_k /= 2;
  }
  dim3 dims = mode == 1 && experts <= 64
                  ? dim3(grid)
                  : dim3((n / 16 + waves - 1) / waves, blocks, mode == 3 ? 1 : experts);
  kernel<<<dims, waves * 64, 0, stream>>>(a, w, static_cast<const Scale*>(sw), sx, out,
                                          static_cast<const Count*>(layout), sorted, ids, padded, mode, rows,
                                          experts, n, k, group_k, top_k, block_rows, sorted_capacity);
  return hipGetLastError();
}
}  // namespace humming::hip::gfx936
extern "C" int humming_bmz_integer(const void* a, const unsigned* w, const void* sw, const float* sx,
                                   void* out, const void* layout, const int* sorted, const int* ids,
                                   const int* padded, int mode, int rows, int experts, int n, int k,
                                   int group_k, int top_k, int block_rows, int sorted_capacity, int blocks,
                                   int bits, int waves, int grid, int fp16, int wide, int half_accum,
                                   int width, int compact, hipStream_t stream) {
  using namespace humming::hip::gfx936;
  if (fp16) {
    auto f = wide ? dispatch<half, int64_t> : dispatch<half, int32_t>;
    if (half_accum) f = wide ? dispatch<half, int64_t, true> : dispatch<half, int32_t, true>;
    if (compact) {
      f = wide ? dispatch<half, int64_t, false, half> : dispatch<half, int32_t, false, half>;
      if (half_accum) f = wide ? dispatch<half, int64_t, true, half> : dispatch<half, int32_t, true, half>;
    }
    return f(a, w, sw, sx, static_cast<half*>(out), layout, sorted, ids, padded, mode, rows, experts, n, k,
             group_k, top_k, block_rows, sorted_capacity, blocks, bits, waves, grid, width, stream);
  }
  auto f = wide ? dispatch<hip_bfloat16, int64_t> : dispatch<hip_bfloat16, int32_t>;
  if (compact)
    f = wide ? dispatch<hip_bfloat16, int64_t, false, hip_bfloat16>
             : dispatch<hip_bfloat16, int32_t, false, hip_bfloat16>;
  return f(a, w, sw, sx, static_cast<hip_bfloat16*>(out), layout, sorted, ids, padded, mode, rows, experts, n,
           k, group_k, top_k, block_rows, sorted_capacity, blocks, bits, waves, grid, width, stream);
}

namespace humming::hip::gfx936 {
// Each wave owns one live token. Retain its BF16/FP16 fragments through the
// wave reduction so quantization reads the input once and writes packed nibbles.
template <int K, class Input, class Count>
__global__ __launch_bounds__(256) void quantize_masked_i4(const Input* input, uint8_t* output, float* scales,
                                                          const Count* counts, int capacity) {
  const int lane = threadIdx.x % 64, local = blockIdx.x * 4 + threadIdx.x / 64;
  if (local >= capacity || int64_t(local) >= int64_t(counts[blockIdx.y])) return;
  constexpr int fragments = K / (64 * 8);
  using Eight = unsigned short __attribute__((ext_vector_type(8)));
  const int64_t row = int64_t(blockIdx.y) * capacity + local;
  Eight packed[fragments];
  float maximum = 0.f;
#pragma unroll
  for (int f = 0; f < fragments; f++) {
    __builtin_memcpy(&packed[f], input + row * K + (f * 64 + lane) * 8, 16);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      float x = float(__builtin_bit_cast(Input, static_cast<unsigned short>(packed[f][j])));
      maximum = fmaxf(maximum, fabsf(x));
    }
  }
#pragma unroll
  for (int mask = 32; mask; mask /= 2) maximum = fmaxf(maximum, __shfl_xor(maximum, mask));
  float scale = fmaxf(maximum / 7.f, 1.e-30f), inverse = 1.f / scale;
  if (!lane) scales[row] = scale;
#pragma unroll
  for (int f = 0; f < fragments; f++) {
    unsigned result = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      float x = float(__builtin_bit_cast(Input, static_cast<unsigned short>(packed[f][j]))) * inverse;
      unsigned v = unsigned(__float2int_rn(fminf(fmaxf(x, -8.f), 7.f))) & 15;
      result |= v << (4 * j);
    }
    __builtin_memcpy(output + row * (K / 2) + (f * 64 + lane) * 4, &result, 4);
  }
  return;
}
template <class Input, class Count>
int launch_token_i4(const void* x, uint8_t* q, float* sx, const void* counts, int capacity, int experts,
                    int k, hipStream_t stream) {
  auto kernel = k == 2048 ? quantize_masked_i4<2048, Input, Count> : quantize_masked_i4<4096, Input, Count>;
  kernel<<<dim3((int64_t(capacity) + 3) / 4, experts), 256, 0, stream>>>(static_cast<const Input*>(x), q, sx,
                                                                static_cast<const Count*>(counts), capacity);
  return hipGetLastError();
}
}  // namespace humming::hip::gfx936
extern "C" int humming_bmz_token_i4(const void* x, uint8_t* q, float* sx, const void* counts, int capacity,
                                    int experts, int k, int fp16, int wide, hipStream_t stream) {
  using namespace humming::hip::gfx936;
  auto f = wide ? launch_token_i4<hip_bfloat16, int64_t> : launch_token_i4<hip_bfloat16, int32_t>;
  if (fp16) f = wide ? launch_token_i4<half, int64_t> : launch_token_i4<half, int32_t>;
  return f(x, q, sx, counts, capacity, experts, k, stream);
}
