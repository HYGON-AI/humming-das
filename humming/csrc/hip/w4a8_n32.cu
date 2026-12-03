
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include <humming/mma/hip/mmac.cuh>
#include <type_traits>

namespace humming::hip::gfx936 {
using N32Word = unsigned __attribute__((ext_vector_type(4)));

// A panel spans four K64 fragments and sixteen N32 tiles. Neighboring
// waves fetch contiguous weight vectors while each lane consumes two K32 MMACs.
__device__ __forceinline__ int weight_tile_offset(int k_tile, int n_tile, int n_tiles) {
  return (k_tile / 4) * n_tiles * 4 + (n_tile / 16) * 64 + (k_tile % 4) * 16 + n_tile % 16;
}

__device__ __forceinline__ N32Word n32_resource(const void* ptr, bool activation) {
  const auto addr = reinterpret_cast<uintptr_t>(ptr);
  return {
      unsigned(__builtin_amdgcn_readfirstlane(unsigned(addr))),
      unsigned(__builtin_amdgcn_readfirstlane(unsigned(addr >> 32))) | (activation ? 0x40800000u : 0x00800000u),
      0x80000000u, 0x00020000u};
}

template <int remaining, bool rendezvous = false>
__device__ __forceinline__ void wait_n32_loads() {
  __builtin_amdgcn_sched_barrier(0);
  if constexpr (rendezvous)
    asm volatile("s_waitcnt vmcnt(%0)\n\ts_barrier" ::"i"(remaining) : "memory");
  else
    asm volatile("s_waitcnt vmcnt(%0)" ::"i"(remaining) : "memory");
  __builtin_amdgcn_sched_barrier(0);
  return;
}

// Four waves share the activation panel in LDS. Each 64-byte row load covers
// 64 INT8 or 128 packed INT4 values.
__device__ __forceinline__ void n32_stage_a(N32Word src, int lane_offset, int k_offset, unsigned lds) {
  asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dword %0, %2, %3 offen lds" ::"v"(lane_offset), "s"(lds), "s"(src),
               "s"(k_offset)
               : "memory");
  return;
}
__device__ __forceinline__ N32Word n32_weight(N32Word src, int lane_offset, int tile_offset) {
  N32Word w;
  asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen"
               : "=v"(w)
               : "v"(lane_offset), "s"(src), "s"(tile_offset)
               : "memory");
  return w;
}
__device__ __forceinline__ void n32_dot(N32Word a, N32Word b, I32x4 (&sum)[2]) {
  I32x2 weights[2][2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
#pragma unroll
    for (int j = 0; j < 2; j++) {
      unsigned v = b[2 * p + j];
      weights[p][j] = {int(v & 0xf0f0f0f0u), int((v << 4) & 0xf0f0f0f0u)};
    }
  }
  __builtin_hcu_sched_barrier(0);
#pragma unroll
  for (int p = 0; p < 2; ++p) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      I32x2 av = {int(a[2 * j]), int(a[2 * j + 1])};
      sum[p] = mmac_i8(av, weights[p][j], sum[p]);
    }
  }
  return;
}
// Native INT4 consumes one K64 fragment per lane, with no nibble expansion.
__device__ __forceinline__ void n32_dot(I32x2 a, N32Word b, I32x4 (&sum)[2]) {
#if defined(__gfx936__)
#pragma unroll
  for (int p = 0; p < 2; p++) {
    I32x2 v = {int(b[2 * p]), int(b[2 * p + 1])};
    sum[p] =
        __builtin_amdgcn_mmac_i32_16x16x64i4(__builtin_bit_cast(long, a), __builtin_bit_cast(long, v), sum[p]);
  }
#endif
  return;
}
template <typename Out, typename Count, bool int4>
__global__ __launch_bounds__(256, 1) void masked_w4a8_n32(
    const int8_t* __restrict__ input, const N32Word* __restrict__ weight, const float* __restrict__ token_scale,
    const float* __restrict__ channel_scale, Out* __restrict__ output, const Count* __restrict__ counts,
    int capacity, int experts, int n, int k) {
  constexpr int Tiles = 2;
  using AFragment = std::conditional_t<int4, I32x2, N32Word>;
  const int stride = int4 ? k / 2 : k;
#if defined(__gfx936__)
  constexpr int columns = 128 * Tiles;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64, r = lane % 16,
            g = lane / 16;
  const int nblocks = n / columns;
  extern __shared__ N32Word a_lds[];

  const int lane_live = lane < experts ? int(min(int64_t(capacity), max(int64_t{0}, int64_t(counts[lane])))) : 0;
  const uint64_t live_mask = __ballot(lane_live > 0);
  const int num_live = __popcll(live_mask);
  if (num_live == 0) return;
  // For up to four short experts, spread each N32 tile over four K partitions.
  // The remaining loads share A across waves using the same packed weight.
  if (num_live <= 4 && __ballot(lane_live > 4) == 0) {
    constexpr int Splits = 4, Batch = 4;
    const int nt = blockIdx.x % (n / 32);
    const int ordinal = blockIdx.x / (n / 32);
    if (ordinal >= num_live) return;
    uint64_t bits = live_mask;
    for (int i = 0; i < ordinal; i++) bits &= bits - 1;
    const int e = __ffsll(static_cast<unsigned long long>(bits)) - 1;
    int live = __shfl(lane_live, e), chunks = k / 64;
    auto wb = n32_resource(weight + long(e) * (n / 32) * chunks * 64, false);
    {
      long first = long(e) * capacity;
      auto* act = reinterpret_cast<const AFragment*>(input + (first + min(r, live - 1)) * stride);
      I32x4 acc[2] = {};
#pragma clang loop unroll(disable)
      for (int base = 0; base < chunks; base += Splits * Batch) {
        N32Word w[Batch];
        AFragment x[Batch];
#pragma unroll
        for (int j = 0; j < Batch; j++) {
          int h = base + j * Splits + wave;
          w[j] = n32_weight(wb, lane * 16, weight_tile_offset(h, nt, n / 32) * 1024);
          x[j] = act[h * 4 + g];
        }
        // Inline-buffer operands require an explicit VMEM wait before first use.
        wait_n32_loads<0>();
#pragma unroll
        for (int j = 0; j < Batch; j++) {
          n32_dot(x[j], w[j], acc);
        }
      }

      if (wave && r < live) {
#pragma unroll
        for (int p = 0; p < 2; p++) a_lds[(wave * 2 + p) * 16 + g * 4 + r] = __builtin_bit_cast(N32Word, acc[p]);
      }
      __syncthreads();
      if (!wave && r < live) {
#pragma unroll
        for (int q = 1; q < Splits; q++) {
#pragma unroll
          for (int p = 0; p < 2; p++) acc[p] += __builtin_bit_cast(I32x4, a_lds[(q * 2 + p) * 16 + g * 4 + r]);
        }
        const int col = nt * 32 + g * 8;
        float sx = token_scale[first + r];
#pragma unroll
        for (int j = 0; j < 4; j++) {
#pragma unroll
          for (int p = 0; p < 2; p++) {
            float y = float(acc[p][j] >> (int4 ? 0 : 4)) * sx * channel_scale[long(e) * n + col + 2 * j + p];
            if constexpr (std::is_same_v<Out, __half>) asm("" : "+v"(y));
            output[(first + r) * n + col + 2 * j + p] = static_cast<Out>(y);
          }
        }
      }
    }
    return;
  }
  const int active_grid = n / 32;
  if (blockIdx.x >= active_grid) return;
  // Build the tile-to-expert mapping from this replay's GPU counts.
  // A second mask handles the common single-row-tile case without a prefix scan.
  const uint64_t lower = (uint64_t(1) << lane) - 1;
  int cum = __popcll(live_mask & lower) + int(lane_live > 0);
  int num_tiles = num_live;
  if (__ballot(lane_live > 16)) {
    cum = (lane_live + 15) / 16;
#pragma unroll
    for (int shift = 1; shift < 64; shift *= 2) {
      const int other = __shfl_up(cum, shift);
      if (lane >= shift) cum += other;
    }
    num_tiles = __shfl(cum, 63);
  }
  for (int task = blockIdx.x; task < num_tiles * nblocks; task += active_grid) {
    const int tile = task / nblocks;
    uint64_t mask = __ballot(cum > tile);
    int expert = __ffsll(static_cast<unsigned long long>(mask)) - 1;
    int live = __builtin_amdgcn_readfirstlane(__shfl(lane_live, expert)),
        first = __shfl(cum, expert) - (live + 15) / 16;
    int m = __builtin_amdgcn_readfirstlane((tile - first) * 16), col = (task % nblocks) * columns;
    long row = long(expert) * capacity + m;
    auto ad = n32_resource(input + row * stride, true);
    const int wt = col / 32 + wave, chunks = k / 64;
    auto bd = n32_resource(weight + long(expert) * n * k / 32, false);
    auto stage = [&](int h) {
      const int aoff = min(wave * 4 + g, live - m - 1) * stride + r * 4;
#pragma unroll
      for (int j = 0; j < (int4 ? 1 : 2); j++) {
        unsigned dest = unsigned(reinterpret_cast<uintptr_t>(a_lds)) + wave * 256 + j * 1024;
        n32_stage_a(ad, aoff, (h + j) * (int4 ? 32 : 64), dest);
      }
    };
    auto read_b = [&](int h, int t) {
      const int idx = weight_tile_offset(h, wt + t * 4, n / 32);
      return n32_weight(bd, lane * 16, idx * 1024);
    };
    float bs[Tiles][8];
    {
#pragma unroll
      for (int t = 0; t < Tiles; t++) {
        int c = col + (t * 4 + wave) * 32 + g * 8;
#pragma unroll
        for (int j = 0; j < 8; j++) bs[t][j] = channel_scale[long(expert) * n + c + j];
      }
    }
    I32x4 sum[Tiles][2] = {};
    stage(0);
    // Overlap two K64 activation copies with register loads of the next N32 weight tile.
    auto iter = [&](int h, auto more) {
      __builtin_amdgcn_sched_barrier(0);
      N32Word b0 = read_b(h, 0), b1 = read_b(h + 1, 0);
      wait_n32_loads<2, true>();
      auto* fragments = reinterpret_cast<AFragment*>(a_lds);
      const int idx = r * (int4 ? 8 : 4) + g;
      AFragment x0 = fragments[idx], x1 = fragments[idx + (int4 ? 4 : 64)];
#pragma unroll
      for (int t = 1; t < Tiles; t++) {
        auto next0 = read_b(h, t), next1 = read_b(h + 1, t);
        wait_n32_loads<3>();
        n32_dot(x0, b0, sum[t - 1]);
        wait_n32_loads<2>();
        n32_dot(x1, b1, sum[t - 1]);
        b0 = next0;
        b1 = next1;
      }
      __syncthreads();
      if constexpr (decltype(more)::value) {
        stage(h + 2);
        wait_n32_loads<int4 ? 2 : 3>();
        n32_dot(x0, b0, sum[Tiles - 1]);
        wait_n32_loads<int4 ? 1 : 2>();
        n32_dot(x1, b1, sum[Tiles - 1]);
      } else {
        wait_n32_loads<1, true>();
        n32_dot(x0, b0, sum[Tiles - 1]);
        wait_n32_loads<0, true>();
        n32_dot(x1, b1, sum[Tiles - 1]);
      }
    };
#pragma clang loop unroll(disable)
    for (int h = 0; h < chunks - 2; h += 2) iter(h, std::true_type{});
    iter(chunks - 2, std::false_type{});
    if (r < live - m) {
      long dst_row = row + r;
      float scale = token_scale[dst_row];
#pragma unroll
      for (int t = 0; t < Tiles; t++) {
        int c = col + (t * 4 + wave) * 32 + g * 8;
        Out v[8] __attribute__((aligned(16)));
#pragma unroll
        for (int j = 0; j < 4; j++) {
#pragma unroll
          for (int p = 0; p < 2; p++) {
            float y = float(sum[t][p][j] >> (int4 ? 0 : 4)) * scale * bs[t][2 * j + p];
            if constexpr (std::is_same_v<Out, __half>) asm("" : "+v"(y));
            v[2 * j + p] = static_cast<Out>(y);
          }
        }
        Out* dst = output + dst_row * n + c;
        if ((reinterpret_cast<uintptr_t>(output) & 15) == 0)
          *reinterpret_cast<N32Word*>(dst) = *reinterpret_cast<const N32Word*>(v);
        else {
#pragma unroll
          for (int j = 0; j < 8; j++) dst[j] = v[j];
        }
      }
    }
  }
#elif defined(__HIP_DEVICE_COMPILE__)
  __builtin_trap();
#endif
  return;
}
template <typename Out, typename Count, bool indexed, bool int4>
__global__ void n32_routed(const int8_t* a, const N32Word* w, const float* sa, const float* sw, Out* out,
                           const Count* offsets, const int* sorted, const int* ids, const int* padded, int rows,
                           int experts, int n, int k, int top_k, int block_rows, int sorted_capacity) {
  const int tile = blockIdx.x * 4 + threadIdx.x / 64, lane = threadIdx.x % 64;
  const int r = lane % 16, g = lane / 16;
  if (tile >= n / 32) return;
  int e = blockIdx.z, first, live;
  if constexpr (indexed) {
    first = blockIdx.y * block_rows;
    live = min(block_rows, min(*padded, sorted_capacity) - first);
    if (live <= 0) return;
    e = ids[blockIdx.y];
    if (e < 0 || e >= experts) return;
  } else {
    first = int(max(int64_t{0}, min(int64_t(rows), int64_t(offsets[e]))));
    live = int(min(int64_t(rows), int64_t(offsets[e + 1]))) - first;
  }
  for (int m = indexed ? 0 : int(blockIdx.y) * 16; m < live; m += indexed ? 16 : int(gridDim.y) * 16) {
    int dst = first + m + r, src = dst;
    bool valid = m + r < live;
    if constexpr (indexed) {
      dst = valid ? sorted[dst] : -1;
      valid = dst >= 0 && dst < int64_t(rows) * top_k;
      src = valid ? dst / top_k : 0;
    }
    if (!valid) src = 0;
    I32x4 sum[2] = {};
    const auto* weights = w + long(e) * (k / 64) * (n / 32) * 64 + lane;
    const auto* act = a + long(src) * (int4 ? k / 2 : k);
    for (int h = 0; h < k / 64; h++) {
      std::conditional_t<int4, I32x2, N32Word> x;
      __builtin_memcpy(&x, act + (4 * h + g) * sizeof(x), sizeof(x));
      n32_dot(x, weights[long(weight_tile_offset(h, tile, n / 32)) * 64], sum);
    }
    if (valid) {
      const int col = tile * 32 + g * 8;
#pragma unroll
      for (int j = 0; j < 4; j++) {
#pragma unroll
        for (int p = 0; p < 2; p++) {
          float y = float(sum[p][j] / (int4 ? 1 : 16)) * sa[src] * sw[long(e) * n + col + j * 2 + p];
          if constexpr (std::is_same_v<Out, __half>) asm("" : "+v"(y));
          out[long(dst) * n + col + j * 2 + p] = static_cast<Out>(y);
        }
      }
    }
  }
  return;
}

// Place both K32 fragments of two output columns in a single 128-bit lane
// load. MMAC A-first gives the lane eight consecutive output channels.
template <bool int4>
__global__ void pack_n32(const unsigned* src, N32Word* dst, int n, int k) {
  const int t = blockIdx.x, h = blockIdx.y, e = blockIdx.z, lane = threadIdx.x;
  const int r = lane % 16, g = lane / 16;
  const int col = t * 32 + (r % 4) * 8 + (r / 4) * 2;
  const long index = (long(e) * n + col) * (k / 8) + h * 8 + g * 2;
  N32Word v;
#pragma unroll
  for (int pair = 0; pair < 2; pair++) {
#pragma unroll
    for (int half = 0; half < 2; half++) {
      unsigned x = src[index + long(pair) * k / 8 + half] ^ 0x88888888u;
      if constexpr (int4)
        v[2 * pair + half] = x;
      else {
        unsigned packed = 0;
#pragma unroll
        for (int j = 0; j < 4; j++)
          packed |= ((((x >> (4 * j)) & 15) << 4) | ((x >> (16 + 4 * j)) & 15)) << (8 * j);
        v[2 * pair + half] = packed;
      }
    }
  }
  dst[(long(e) * (k / 64) * (n / 32) + weight_tile_offset(h, t, n / 32)) * 64 + lane] = v;
  return;
}

template <class Out, class Count, bool int4 = false>
int dispatch_n32(const int8_t* input, const N32Word* weight, const float* sa, const float* sw, Out* output,
                 const void* layout, const int* sorted, const int* ids, const int* padded, int rows, int experts,
                 int n, int k, int mode, int blocks, int top_k, int block_rows, int sorted_capacity,
                 hipStream_t stream) {
  auto counts = static_cast<const Count*>(layout);
  if (mode == 1) {
    auto kernel = masked_w4a8_n32<Out, Count, int4>;
    kernel<<<4 * (n / 32), 256, 2048, stream>>>(input, weight, sa, sw, output, counts, rows / experts, experts, n,
                                                k);
  } else {
    auto kernel = mode == 3 ? n32_routed<Out, Count, true, int4> : n32_routed<Out, Count, false, int4>;
    kernel<<<dim3((n + 127) / 128, blocks, mode == 3 ? 1 : experts), 256, 0, stream>>>(
        input, weight, sa, sw, output, counts, sorted, ids, padded, rows, experts, n, k, top_k, block_rows,
        sorted_capacity);
  }
  return hipGetLastError();
}

}  // namespace humming::hip::gfx936

using namespace humming::hip::gfx936;
extern "C" int humming_pack_n32(const unsigned* src, N32Word* dst, int e, int n, int k, hipStream_t s) {
  pack_n32<false><<<dim3(n / 32, k / 64, e), 64, 0, s>>>(src, dst, n, k);
  return hipGetLastError();
}
extern "C" int humming_pack_i4_n32(const unsigned* src, N32Word* dst, int e, int n, int k, hipStream_t s) {
  pack_n32<true><<<dim3(n / 32, k / 64, e), 64, 0, s>>>(src, dst, n, k);
  return hipGetLastError();
}
template <bool int4>
static int launch_n32(const int8_t* a, const N32Word* w, const float* sa, const float* sw, void* o,
                      const void* counts, const int* sorted, const int* ids, const int* padded, int rows, int e,
                      int n, int k, int mode, int blocks, int top_k, int block_rows, int sorted_capacity, int fp16,
                      int wide, hipStream_t stream) {
  if (fp16) {
    auto f = wide ? dispatch_n32<half, int64_t, int4> : dispatch_n32<half, int32_t, int4>;
    return f(a, w, sa, sw, static_cast<half*>(o), counts, sorted, ids, padded, rows, e, n, k, mode, blocks, top_k,
             block_rows, sorted_capacity, stream);
  }
  auto f = wide ? dispatch_n32<hip_bfloat16, int64_t, int4> : dispatch_n32<hip_bfloat16, int32_t, int4>;
  return f(a, w, sa, sw, static_cast<hip_bfloat16*>(o), counts, sorted, ids, padded, rows, e, n, k, mode, blocks,
           top_k, block_rows, sorted_capacity, stream);
}
extern "C" int humming_gemm_n32(const int8_t* a, const N32Word* w, const float* sa, const float* sw, void* o,
                                const void* counts, const int* sorted, const int* ids, const int* padded, int rows,
                                int e, int n, int k, int mode, int blocks, int top_k, int block_rows,
                                int sorted_capacity, int fp16, int wide, hipStream_t stream) {
  return launch_n32<false>(a, w, sa, sw, o, counts, sorted, ids, padded, rows, e, n, k, mode, blocks, top_k,
                           block_rows, sorted_capacity, fp16, wide, stream);
}
extern "C" int humming_gemm_i4_n32(const int8_t* a, const N32Word* w, const float* sa, const float* sw, void* o,
                                   const void* counts, const int* sorted, const int* ids, const int* padded,
                                   int rows, int e, int n, int k, int mode, int blocks, int top_k, int block_rows,
                                   int sorted_capacity, int fp16, int wide, hipStream_t stream) {
  return launch_n32<true>(a, w, sa, sw, o, counts, sorted, ids, padded, rows, e, n, k, mode, blocks, top_k,
                          block_rows, sorted_capacity, fp16, wide, stream);
}
