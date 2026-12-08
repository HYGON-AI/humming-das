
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


using U16x8 = unsigned short __attribute__((ext_vector_type(8)));

__device__ __forceinline__ N32Word prefill_rsrc_a(const void* ptr, int stride, uint32_t size_bytes) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  uint32_t hi = uint32_t(addr >> 32);
  if (((stride ^ (stride - 1)) == 0) || ((stride & 128) == 0)) {
    hi |= (1u << 30) | ((uint32_t(stride) & 0x3fffu) << 16);
  }
  return {
      uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(addr))),
      uint32_t(__builtin_amdgcn_readfirstlane(hi)),
      size_bytes,
      0x00020000u};
}

template <uint32_t B_FLAGS>
__device__ __forceinline__ N32Word prefill_rsrc_b(const void* ptr) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  return {
      uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(addr))),
      uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(addr >> 32))) | B_FLAGS,
      0x80000000u,
      0x00020000u};
}

__device__ __forceinline__ N32Word prefill_rsrc_c(const void* ptr, uint32_t size_bytes) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  return {
      uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(addr))),
      uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(addr >> 32))),
      size_bytes,
      0x00020000u};
}

__device__ __forceinline__ void prefill_sync_cta() {
  __builtin_amdgcn_sched_barrier(0);
  asm volatile("s_barrier" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
}

template <typename Out>
__device__ __forceinline__ uint32_t pack_out_pair_n32(float v0, float v1) {
  if constexpr (std::is_same_v<Out, hip_bfloat16>) {
    uint32_t u0 = __builtin_bit_cast(uint32_t, v0);
    uint32_t u1 = __builtin_bit_cast(uint32_t, v1);
    u0 += 0x7fffu + ((u0 >> 16) & 1u);
    u1 += 0x7fffu + ((u1 >> 16) & 1u);
    return (u0 >> 16) | (u1 & 0xffff0000u);
  } else {
    __half h0 = __float2half(v0);
    __half h1 = __float2half(v1);
    uint16_t r0 = __builtin_bit_cast(uint16_t, h0);
    uint16_t r1 = __builtin_bit_cast(uint16_t, h1);
    return uint32_t(r0) | (uint32_t(r1) << 16);
  }
}

template <typename Count, bool ML_INNER>
__device__ __forceinline__ void lookup_csr_n32(
    const Count* __restrict__ offsets,
    int total_rows,
    int experts,
    int n_blocks,
    int cta_id,
    int& expert,
    int& m_start,
    int& m_valid,
    int& bx) {
  const int lane = threadIdx.x & 63;
  int cum_prev = 0;
  int found_e = -1, found_start = 0, found_valid = 0, found_bx = 0;
  for (int e_base = 0; e_base < experts; e_base += 64) {
    const int e = e_base + lane;
    int e_start = 0, e_end = 0, tiles = 0;
    if (e < experts) {
      int64_t s64 = max(int64_t{0}, min(int64_t(total_rows), static_cast<int64_t>(offsets[e])));
      int64_t e64 = max(s64, min(int64_t(total_rows), static_cast<int64_t>(offsets[e + 1])));
      e_start = int(s64);
      e_end = int(e64);
      tiles = (e_end - e_start + 127) >> 7;
    }
    const int ctas_e = tiles * n_blocks;
    int prefix = ctas_e;
#pragma unroll
    for (int sh = 1; sh < 64; sh <<= 1) {
      int up = __shfl_up(prefix, sh, 64);
      if (lane >= sh) prefix += up;
    }
    const int e_cta_end = cum_prev + prefix;
    const int e_cta_start = e_cta_end - ctas_e;
    const bool hit = (e < experts) && (ctas_e > 0) && (cta_id >= e_cta_start) && (cta_id < e_cta_end);
    const uint64_t mask = __ballot(hit);
    if (mask != 0ULL) {
      const int src_lane = __ffsll(static_cast<unsigned long long>(mask)) - 1;
      const int hit_e = __shfl(e, src_lane, 64);
      const int hit_start = __shfl(e_start, src_lane, 64);
      const int hit_end = __shfl(e_end, src_lane, 64);
      const int hit_tiles = __shfl(tiles, src_lane, 64);
      const int hit_local = cta_id - __shfl(e_cta_start, src_lane, 64);
      int hit_m_tile, hit_bx;
      if constexpr (ML_INNER) {
        hit_bx = hit_local / hit_tiles;
        hit_m_tile = hit_local - hit_bx * hit_tiles;
      } else {
        hit_m_tile = hit_local / n_blocks;
        hit_bx = hit_local - hit_m_tile * n_blocks;
      }
      found_e = hit_e;
      found_start = hit_start + hit_m_tile * 128;
      found_valid = min(128, hit_end - found_start);
      found_bx = hit_bx;
      break;
    }
    cum_prev += __shfl(prefix, 63, 64);
    if (cta_id < cum_prev) break;
  }
  expert = __builtin_amdgcn_readfirstlane(found_e);
  m_start = __builtin_amdgcn_readfirstlane(found_start);
  m_valid = __builtin_amdgcn_readfirstlane(found_valid);
  bx = __builtin_amdgcn_readfirstlane(found_bx);
}

template <typename Count, bool ML_INNER>
__device__ __forceinline__ void lookup_masked_n32(
    const Count* __restrict__ counts,
    int capacity,
    int experts,
    int n_blocks,
    int cta_id,
    int& expert,
    int& m_start,
    int& m_valid,
    int& bx) {
  const int lane = threadIdx.x & 63;
  int cum_prev = 0;
  int found_e = -1, found_start = 0, found_valid = 0, found_bx = 0;
  for (int e_base = 0; e_base < experts; e_base += 64) {
    const int e = e_base + lane;
    int live = 0, tiles = 0;
    if (e < experts) {
      int64_t lv = max(int64_t{0}, min(int64_t(capacity), static_cast<int64_t>(counts[e])));
      live = int(lv);
      tiles = (live + 127) >> 7;
    }
    const int ctas_e = tiles * n_blocks;
    int prefix = ctas_e;
#pragma unroll
    for (int sh = 1; sh < 64; sh <<= 1) {
      int up = __shfl_up(prefix, sh, 64);
      if (lane >= sh) prefix += up;
    }
    const int e_cta_end = cum_prev + prefix;
    const int e_cta_start = e_cta_end - ctas_e;
    const bool hit = (e < experts) && (ctas_e > 0) && (cta_id >= e_cta_start) && (cta_id < e_cta_end);
    const uint64_t mask = __ballot(hit);
    if (mask != 0ULL) {
      const int src_lane = __ffsll(static_cast<unsigned long long>(mask)) - 1;
      const int hit_e = __shfl(e, src_lane, 64);
      const int hit_live = __shfl(live, src_lane, 64);
      const int hit_tiles = __shfl(tiles, src_lane, 64);
      const int hit_local = cta_id - __shfl(e_cta_start, src_lane, 64);
      int hit_m_tile, hit_bx;
      if constexpr (ML_INNER) {
        hit_bx = hit_local / hit_tiles;
        hit_m_tile = hit_local - hit_bx * hit_tiles;
      } else {
        hit_m_tile = hit_local / n_blocks;
        hit_bx = hit_local - hit_m_tile * n_blocks;
      }
      found_e = hit_e;
      found_start = hit_e * capacity + hit_m_tile * 128;
      found_valid = min(128, hit_live - hit_m_tile * 128);
      found_bx = hit_bx;
      break;
    }
    cum_prev += __shfl(prefix, 63, 64);
    if (cta_id < cum_prev) break;
  }
  expert = __builtin_amdgcn_readfirstlane(found_e);
  m_start = __builtin_amdgcn_readfirstlane(found_start);
  m_valid = __builtin_amdgcn_readfirstlane(found_valid);
  bx = __builtin_amdgcn_readfirstlane(found_bx);
}

union PrefillReg16 {
  N32Word u4;
  I32x2 half[2];
};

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

__device__ __forceinline__ void prefill_load_b_pair(N32Word* dst, uint32_t b_lane, N32Word br, uint32_t soff) {
  asm volatile(
      "buffer_load_dwordx4 %0, %2, %3, %4 offen offset:0\n\t"
      "buffer_load_dwordx4 %1, %2, %3, %4 offen offset:1024\n"
      : "=&v"(dst[0]), "=&v"(dst[1])
      : "v"(b_lane), "s"(br), "s"(soff)
      : "memory");
  __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ void prefill_decode_b(const N32Word& src_vec, uint32_t mask_hi, I32x2 (&bd)[4]) {
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    union Pair64 { uint64_t q; uint32_t d[2]; } src, shl;
    src.d[0] = src_vec[p * 2 + 0];
    src.d[1] = src_vec[p * 2 + 1];
    asm volatile("v_lshlrev_b64 %0, 4, %1\n" : "=v"(shl.q) : "v"(src.q));
    bd[p * 2 + 0] = {int(src.d[0] & mask_hi), int(shl.d[0] & mask_hi)};
    bd[p * 2 + 1] = {int(src.d[1] & mask_hi), int(shl.d[1] & mask_hi)};
  }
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

template <int N_WAVES, int M_TILES, int CUR, bool FIRST>
__device__ __forceinline__ void prefill_k_step(
    int s, int stages, uint32_t next_b_soff,
    uint32_t lds_base, int wave, int row, int cg,
    uint32_t av0, uint32_t av1, N32Word ar,
    uint32_t b_lane, N32Word br, uint32_t mask_hi,
    PrefillReg16 (&a_reg)[M_TILES],
    N32Word (&packed)[2][2],
    I32x4 (&acc)[M_TILES][4]) {
  constexpr int NXT = CUR ^ 1;
  constexpr int HALF_M = (M_TILES + 1) / 2;
  I32x2 bd[4];

  prefill_read_a_lds<M_TILES, CUR>(a_reg, lds_base, row, cg);
  N32Word* r = packed[CUR];
  asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(r[0]), "+v"(r[1]) :: "memory");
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
    prefill_load_b_pair(packed[NXT], b_lane, br, next_b_soff);
  }

  prefill_decode_b(packed[CUR][0], mask_hi, bd);
  asm volatile("s_waitcnt lgkmcnt(%0)\n" : : "n"(M_TILES - HALF_M) : "memory");
  __builtin_amdgcn_sched_barrier(0);
  prefill_mma_half<M_TILES, 0, 0, FIRST>(a_reg, bd, acc);
  asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  prefill_mma_half<M_TILES, 0, 1, FIRST>(a_reg, bd, acc);

  prefill_decode_b(packed[CUR][1], mask_hi, bd);
  prefill_mma_half<M_TILES, 1, 0, FIRST>(a_reg, bd, acc);
  prefill_mma_half<M_TILES, 1, 1, FIRST>(a_reg, bd, acc);

  if (s + 1 < stages) {
    asm volatile("s_waitcnt vmcnt(2)\n" ::: "memory");
    prefill_sync_cta();
  }
}

template <typename Out, int N_WAVES, int M_TILES, uint32_t B_FLAGS>
__device__ __forceinline__ void compute_bm128_n32(
    const int8_t* __restrict__ a_ptr,
    const N32Word* __restrict__ b_ptr,
    const float* __restrict__ sa_ptr,
    const float* __restrict__ sb_ptr,
    Out* __restrict__ c_ptr,
    int expert,
    int m_start,
    int m_valid,
    int bx,
    int n,
    int k,
    uint8_t* smem) {
  constexpr int BN = N_WAVES * 64;
  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int row = lane & 15;
  const int cg = lane >> 4;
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
  const N32Word* be = b_ptr + int64_t(expert) * stages * n32 * 64;
  N32Word br = prefill_rsrc_b<B_FLAGS>(be);
  const uint32_t b_lane = uint32_t(lane * 16);
  const uint32_t mask_hi = uint32_t(__builtin_amdgcn_readfirstlane(0xf0f0f0f0u));

  const int n_tile_base = bx * (N_WAVES * 2) + wave * 2;
  const uint32_t b_n_base_bytes = uint32_t(__builtin_amdgcn_readfirstlane(
      uint32_t(((n_tile_base >> 4) * 64 + (n_tile_base & 15)) * 1024)));
  const uint32_t b_k4_stride_bytes = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t((n32 << 2) * 1024)));

  I32x4 acc[M_TILES][4];
  N32Word packed[2][2];
  PrefillReg16 a_reg[M_TILES];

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
  prefill_load_b_pair(packed[0], b_lane, br, b_n_base_bytes);
  asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
  prefill_sync_cta();

  // K % 256 == 0 guarantees stages >= 4 and stages % 4 == 0
  uint32_t k4_base = b_n_base_bytes;
  prefill_k_step<N_WAVES, M_TILES, 0, true>(
      0, stages, k4_base + 16384u, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc);
  prefill_k_step<N_WAVES, M_TILES, 1, false>(
      1, stages, k4_base + 32768u, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc);
  prefill_k_step<N_WAVES, M_TILES, 0, false>(
      2, stages, k4_base + 49152u, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc);
  k4_base += b_k4_stride_bytes;
  prefill_k_step<N_WAVES, M_TILES, 1, false>(
      3, stages, k4_base, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc);

#pragma unroll 1
  for (int s = 4; s < stages; s += 4) {
    prefill_k_step<N_WAVES, M_TILES, 0, false>(
        s + 0, stages, k4_base + 16384u, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc);
    prefill_k_step<N_WAVES, M_TILES, 1, false>(
        s + 1, stages, k4_base + 32768u, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc);
    prefill_k_step<N_WAVES, M_TILES, 0, false>(
        s + 2, stages, k4_base + 49152u, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc);
    k4_base += b_k4_stride_bytes;
    prefill_k_step<N_WAVES, M_TILES, 1, false>(
        s + 3, stages, k4_base, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc);
  }

  const int col_base = bx * BN + wave * 64;
  if (col_base >= n) return;
  const float* sb_e = sb_ptr + int64_t(expert) * n + col_base;
  float bs[2][8];
#pragma unroll
  for (int nh = 0; nh < 2; ++nh) {
    const int c = nh * 32 + cg * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) bs[nh][i] = sb_e[c + i];
  }

  const uint64_t c_span = uint64_t(m_valid) * uint64_t(n) * sizeof(Out);
  const bool use_buf = (c_span <= 0xffffffffull) && ((reinterpret_cast<uintptr_t>(c_ptr) & 15) == 0);
  N32Word cr = prefill_rsrc_c(c_ptr + int64_t(m_start) * n, uint32_t(c_span));

#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
    const int r_local = mi * 16 + row;
    if (r_local < m_valid) {
      const float as = sa_ptr[int64_t(m_start) + r_local] * 0.0625f;
#pragma unroll
      for (int nh = 0; nh < 2; ++nh) {
        const int c = col_base + nh * 32 + cg * 8;
        union OutVec { U16x8 v16; uint32_t u32[4]; } out_v;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          float v0 = float(acc[mi][nh * 2 + 0][r]) * as * bs[nh][2 * r + 0];
          float v1 = float(acc[mi][nh * 2 + 1][r]) * as * bs[nh][2 * r + 1];
          out_v.u32[r] = pack_out_pair_n32<Out>(v0, v1);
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

template <typename Out, typename Count, int N_WAVES, bool ML_INNER, uint32_t B_FLAGS, bool MASKED>
__global__ __launch_bounds__(N_WAVES * 64, N_WAVES == 8 ? 2 : 4)
void kernel_bm128_n32(
    const int8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  constexpr int BN = N_WAVES * 64;
  const int n_blocks = (n + BN - 1) / BN;
  int expert, m_start, m_valid, bx;
  if constexpr (MASKED) {
    lookup_masked_n32<Count, ML_INNER>(layout, rows_or_cap, experts, n_blocks, int(blockIdx.x), expert, m_start, m_valid, bx);
  } else {
    lookup_csr_n32<Count, ML_INNER>(layout, rows_or_cap, experts, n_blocks, int(blockIdx.x), expert, m_start, m_valid, bx);
  }
  if (expert < 0) return;

  if (m_valid > 64) {
    compute_bm128_n32<Out, N_WAVES, 8, B_FLAGS>(a, b, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem);
  } else if (m_valid > 32) {
    compute_bm128_n32<Out, N_WAVES, 4, B_FLAGS>(a, b, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem);
  } else if (m_valid > 16) {
    compute_bm128_n32<Out, N_WAVES, 2, B_FLAGS>(a, b, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem);
  } else {
    compute_bm128_n32<Out, N_WAVES, 1, B_FLAGS>(a, b, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem);
  }
}


// ============================================================================
// High-throughput Low-Latency Decode W4A8 Masked Kernels (N%512==0, K%256==0)
// Pure C++17, supports any E>=1, bf16/fp16, int32/int64 counts, HIP Graph safe.
// ============================================================================

template <int M_TILES>
__device__ __forceinline__ void decode_dot_n32_m(
    const N32Word (&a)[M_TILES], N32Word b, uint32_t mask, I32x4 (&sum)[M_TILES][2]) {
  I32x2 lo[2], hi[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    union Pair64 { uint64_t q; uint32_t d[2]; } src, shl;
    src.d[0] = b[2 * p + 0];
    src.d[1] = b[2 * p + 1];
    asm volatile("v_lshlrev_b64 %0, 4, %1\n" : "=v"(shl.q) : "v"(src.q));
    lo[p] = {int(src.d[0] & mask), int(shl.d[0] & mask)};
    hi[p] = {int(src.d[1] & mask), int(shl.d[1] & mask)};
  }
#pragma unroll
  for (int p = 0; p < 2; ++p) {
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      I32x2 x0 = {int(a[mi][0]), int(a[mi][1])};
      sum[mi][p] = mmac_i8(x0, lo[p], sum[mi][p]);
    }
  }
#pragma unroll
  for (int p = 0; p < 2; ++p) {
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      I32x2 x1 = {int(a[mi][2]), int(a[mi][3])};
      sum[mi][p] = mmac_i8(x1, hi[p], sum[mi][p]);
    }
  }
}

template <typename Count, int BM, int SHIFT>
__device__ __forceinline__ int decode_count_tiles(
    const Count* __restrict__ counts, int capacity, int experts, int lane,
    int& lane_live_64, int& cum_64) {
  int num_tiles = 0;
  if (experts <= 64) {
    lane_live_64 = lane < experts
        ? int(max(int64_t{0}, min(int64_t(capacity), static_cast<int64_t>(counts[lane]))))
        : 0;
    cum_64 = (lane_live_64 + (BM - 1)) >> SHIFT;
#pragma unroll
    for (int sh = 1; sh < 64; sh <<= 1) {
      int up = __shfl_up(cum_64, sh, 64);
      if (lane >= sh) cum_64 += up;
    }
    num_tiles = __shfl(cum_64, 63, 64);
  } else {
    for (int e_base = 0; e_base < experts; e_base += 64) {
      int e = e_base + lane;
      int lv = e < experts
          ? int(max(int64_t{0}, min(int64_t(capacity), static_cast<int64_t>(counts[e]))))
          : 0;
      int t = (lv + (BM - 1)) >> SHIFT;
#pragma unroll
      for (int sh = 1; sh < 64; sh <<= 1) {
        int up = __shfl_up(t, sh, 64);
        if (lane >= sh) t += up;
      }
      num_tiles += __shfl(t, 63, 64);
    }
  }
  return __builtin_amdgcn_readfirstlane(num_tiles);
}

template <typename Count, int BM, int SHIFT>
__device__ __forceinline__ void decode_resolve_tile(
    const Count* __restrict__ counts, int capacity, int experts, int lane,
    int lane_live_64, int cum_64, int tile,
    int& expert, int& live, int& m) {
  if (experts <= 64) {
    uint64_t mask = __ballot(cum_64 > tile);
    expert = __ffsll(static_cast<unsigned long long>(mask)) - 1;
    live = __builtin_amdgcn_readfirstlane(__shfl(lane_live_64, expert, 64));
    int first = __shfl(cum_64, expert, 64) - ((live + (BM - 1)) >> SHIFT);
    m = __builtin_amdgcn_readfirstlane((tile - first) * BM);
  } else {
    int cum_prev = 0;
    for (int e_base = 0; e_base < experts; e_base += 64) {
      int e = e_base + lane;
      int lv = e < experts
          ? int(max(int64_t{0}, min(int64_t(capacity), static_cast<int64_t>(counts[e]))))
          : 0;
      int t = (lv + (BM - 1)) >> SHIFT;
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
        live = __builtin_amdgcn_readfirstlane(__shfl(lv, src, 64));
        int first = __shfl(cum_prev + p - t, src, 64);
        m = __builtin_amdgcn_readfirstlane((tile - first) * BM);
        break;
      }
      cum_prev += __shfl(p, 63, 64);
    }
  }
}

// BK=128 (2 K64 stages overlapped, 4KB contiguous 4-wave HBM bursts) for M_TILES=1 (BM=16) and M_TILES=2 (BM=32)
template <typename Out, typename Count, int M_TILES>
__device__ __forceinline__ void decode_run_bk128(
    const int8_t* __restrict__ input,
    const N32Word* __restrict__ weight,
    const float* __restrict__ token_scale,
    const float* __restrict__ channel_scale,
    Out* __restrict__ output,
    const Count* __restrict__ counts,
    int capacity, int experts, int n, int k,
    uint8_t* smem) {
  constexpr int BM = M_TILES * 16;
  constexpr int SHIFT = (M_TILES == 2) ? 5 : 4;
  constexpr uint32_t STAGE_BYTES = M_TILES * 1024u;
  constexpr int A_LOADS = (M_TILES == 2) ? 1 : 2;
  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int lane = tid & 63;
  const int r = lane & 15;
  const int g = lane >> 4;
  const int nblocks = n >> 8;
  const int n32 = n >> 5;
  const int chunks = k >> 6;
  const uint32_t mask_hi = uint32_t(__builtin_amdgcn_readfirstlane(0xf0f0f0f0u));
  const uint32_t lds_base = uint32_t(reinterpret_cast<uintptr_t>(smem));
  const uint32_t b_k4_stride = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t((n32 << 2) * 1024)));

  int lane_live_64 = 0, cum_64 = 0;
  const int num_tiles = decode_count_tiles<Count, BM, SHIFT>(counts, capacity, experts, lane, lane_live_64, cum_64);
  if (num_tiles == 0) return;

  const int total_tasks = num_tiles * nblocks;
  const int active_grid = int(gridDim.x);
  const uint32_t rd_off_swiz = lds_base + uint32_t(r * 64 + ((g ^ ((r >> 1) & 3)) * 16));
  const uint32_t rd_off_lin  = lds_base + uint32_t((r * 4 + g) * 16);

  for (int task = int(blockIdx.x); task < total_tasks; task += active_grid) {
    const int tile = task / nblocks;
    int expert = 0, live = 0, m = 0;
    decode_resolve_tile<Count, BM, SHIFT>(counts, capacity, experts, lane, lane_live_64, cum_64, tile, expert, live, m);

    const int col = (task - tile * nblocks) * 256;
    const int m_valid = min(BM, live - m);
    const int64_t row_base = int64_t(expert) * capacity + m;
    const N32Word ad = prefill_rsrc_a(input + row_base * k, k, uint32_t(m_valid) * uint32_t(k));
    const N32Word bd = prefill_rsrc_b<0x00800000u>(weight + int64_t(expert) * chunks * n32 * 64);

    const int nt0 = (col >> 5) + wave;
    const int nt1 = nt0 + 4;
    const int b_base0 = __builtin_amdgcn_readfirstlane(((nt0 >> 4) * 64 + (nt0 & 15)) * 1024);
    const int b_base1 = __builtin_amdgcn_readfirstlane(((nt1 >> 4) * 64 + (nt1 & 15)) * 1024);

    uint32_t av0 = 0, a_m0_base = 0, a_soff_wave = 0;
    if constexpr (M_TILES == 2) {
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
      if constexpr (M_TILES == 2) {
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

    I32x4 sum[2][M_TILES][2] = {};
    stage(0);

    auto iter = [&](int h, uint32_t k4_off, uint32_t k_sub, auto more) {
      __builtin_amdgcn_sched_barrier(0);
      N32Word b0 = n32_weight(bd, lane * 16, int(k4_off + k_sub) + b_base0);
      N32Word b1 = n32_weight(bd, lane * 16, int(k4_off + k_sub + 16384u) + b_base0);
      wait_n32_loads<2, true>();

      N32Word x0[M_TILES], x1[M_TILES];
      if constexpr (M_TILES == 2) {
        const uint32_t off0 = rd_off_swiz;
        const uint32_t off1 = rd_off_swiz + STAGE_BYTES;
        asm volatile(
            "ds_read_b128 %0, %2 offset:0\n\t"
            "ds_read_b128 %1, %2 offset:1024\n"
            : "=&v"(x0[0]), "=&v"(x0[1]) : "v"(off0) : "memory");
        asm volatile(
            "ds_read_b128 %0, %2 offset:0\n\t"
            "ds_read_b128 %1, %2 offset:1024\n"
            : "=&v"(x1[0]), "=&v"(x1[1]) : "v"(off1) : "memory");
        asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
      } else {
        asm volatile(
            "ds_read_b128 %0, %2 offset:0\n\t"
            "ds_read_b128 %1, %2 offset:1024\n"
            : "=&v"(x0[0]), "=&v"(x1[0]) : "v"(rd_off_lin) : "memory");
        asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
      }
      __builtin_amdgcn_sched_barrier(0);

      N32Word next0 = n32_weight(bd, lane * 16, int(k4_off + k_sub) + b_base1);
      N32Word next1 = n32_weight(bd, lane * 16, int(k4_off + k_sub + 16384u) + b_base1);
      wait_n32_loads<3>();
      decode_dot_n32_m<M_TILES>(x0, b0, mask_hi, sum[0]);
      wait_n32_loads<2>();
      decode_dot_n32_m<M_TILES>(x1, b1, mask_hi, sum[0]);

      __syncthreads();
      if constexpr (decltype(more)::value) {
        stage(h + 2);
        wait_n32_loads<A_LOADS + 1>();
        decode_dot_n32_m<M_TILES>(x0, next0, mask_hi, sum[1]);
        wait_n32_loads<A_LOADS>();
        decode_dot_n32_m<M_TILES>(x1, next1, mask_hi, sum[1]);
      } else {
        wait_n32_loads<1, true>();
        decode_dot_n32_m<M_TILES>(x0, next0, mask_hi, sum[1]);
        wait_n32_loads<0, true>();
        decode_dot_n32_m<M_TILES>(x1, next1, mask_hi, sum[1]);
      }
    };

    uint32_t k4_off = 0u;
#pragma unroll 1
    for (int h = 0; h < chunks - 2; h += 2) {
      iter(h, k4_off, uint32_t((h & 2) << 14), std::true_type{});
      if (((h + 2) & 3) == 0) k4_off += b_k4_stride;
    }
    iter(chunks - 2, k4_off, 32768u, std::false_type{});

    const float* sb_e = channel_scale + int64_t(expert) * n;
    float bs[2][8];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      int c = col + (t * 4 + wave) * 32 + g * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) bs[t][i] = sb_e[c + i];
    }

    const uint64_t c_span = uint64_t(m_valid) * uint64_t(n) * sizeof(Out);
    const bool use_buf = (c_span <= 0xffffffffull) && ((reinterpret_cast<uintptr_t>(output) & 15) == 0);
    N32Word cr = prefill_rsrc_c(output + row_base * n, uint32_t(c_span));

#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      const int r_local = mi * 16 + r;
      if (r_local < m_valid) {
        const float as = token_scale[row_base + r_local] * 0.0625f;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          const int c = col + (t * 4 + wave) * 32 + g * 8;
          union OutVec { U16x8 v16; uint32_t u32[4]; } out_v;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            float v0 = float(sum[t][mi][0][j]) * as * bs[t][2 * j + 0];
            float v1 = float(sum[t][mi][1][j]) * as * bs[t][2 * j + 1];
            out_v.u32[j] = pack_out_pair_n32<Out>(v0, v1);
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
  }
}

// BK=64 double-buffered LDS BM64 x BN256 helper for live = 33..64 (and cap <= 128)
template <int CUR, bool FIRST>
__device__ __forceinline__ void decode_m4_bk64_step(
    int s, int stages, uint32_t nxt_k_off,
    uint32_t lds_base, int wave, int r, int g,
    uint32_t av0, N32Word ar,
    uint32_t b_lane, N32Word br, uint32_t b_base0, uint32_t b_base1, uint32_t mask_hi,
    PrefillReg16 (&a_reg)[4],
    N32Word (&packed)[2][2],
    I32x4 (&acc)[4][4]) {
  constexpr int NXT = CUR ^ 1;
  const uint32_t rd_off = lds_base + uint32_t(CUR * 4096u + r * 64 + ((g ^ ((r >> 1) & 3)) * 16));
  asm volatile(
      "ds_read_b128 %0, %4 offset:0\n\t"
      "ds_read_b128 %1, %4 offset:1024\n\t"
      "ds_read_b128 %2, %4 offset:2048\n\t"
      "ds_read_b128 %3, %4 offset:3072\n"
      : "=&v"(a_reg[0].u4), "=&v"(a_reg[1].u4), "=&v"(a_reg[2].u4), "=&v"(a_reg[3].u4) : "v"(rd_off) : "memory");

  N32Word* pk = packed[CUR];
  asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(pk[0]), "+v"(pk[1]) :: "memory");
  __builtin_amdgcn_sched_barrier(0);

  if (s + 1 < stages) {
    const uint32_t m0 = lds_base + uint32_t(((s + 1) & 1) * 4096u + wave * 1024);
    const uint32_t soff_a = uint32_t((s + 1) * 64);
    asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                 : : "v"(av0), "s"(m0), "s"(ar), "s"(soff_a) : "memory");
    __builtin_amdgcn_sched_barrier(0);
    N32Word* dst = packed[NXT];
    const uint32_t s0 = nxt_k_off + b_base0;
    const uint32_t s1 = nxt_k_off + b_base1;
    asm volatile(
        "buffer_load_dwordx4 %0, %2, %3, %4 offen\n\t"
        "buffer_load_dwordx4 %1, %2, %3, %5 offen\n"
        : "=&v"(dst[0]), "=&v"(dst[1]) : "v"(b_lane), "s"(br), "s"(s0), "s"(s1) : "memory");
    __builtin_amdgcn_sched_barrier(0);
  }

  I32x2 bd[4];
  prefill_decode_b(packed[CUR][0], mask_hi, bd);
  asm volatile("s_waitcnt lgkmcnt(2)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
#pragma unroll
  for (int p = 0; p < 2; ++p)
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
      acc[mi][p] = mmac_i8(a_reg[mi].half[0], bd[p * 2 + 0], FIRST ? I32x4{0, 0, 0, 0} : acc[mi][p]);
#pragma unroll
  for (int p = 0; p < 2; ++p)
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
      acc[mi][p] = mmac_i8(a_reg[mi].half[1], bd[p * 2 + 1], acc[mi][p]);

  asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
#pragma unroll
  for (int p = 0; p < 2; ++p)
#pragma unroll
    for (int mi = 2; mi < 4; ++mi)
      acc[mi][p] = mmac_i8(a_reg[mi].half[0], bd[p * 2 + 0], FIRST ? I32x4{0, 0, 0, 0} : acc[mi][p]);
#pragma unroll
  for (int p = 0; p < 2; ++p)
#pragma unroll
    for (int mi = 2; mi < 4; ++mi)
      acc[mi][p] = mmac_i8(a_reg[mi].half[1], bd[p * 2 + 1], acc[mi][p]);

  prefill_decode_b(packed[CUR][1], mask_hi, bd);
#pragma unroll
  for (int p = 0; p < 2; ++p)
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
      acc[mi][2 + p] = mmac_i8(a_reg[mi].half[0], bd[p * 2 + 0], FIRST ? I32x4{0, 0, 0, 0} : acc[mi][2 + p]);
#pragma unroll
  for (int p = 0; p < 2; ++p)
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
      acc[mi][2 + p] = mmac_i8(a_reg[mi].half[1], bd[p * 2 + 1], acc[mi][2 + p]);

  if (s + 1 < stages) {
    wait_n32_loads<2, true>();
  }
}

template <typename Out, typename Count>
__device__ __forceinline__ void decode_run_m4_bk64(
    const int8_t* __restrict__ input,
    const N32Word* __restrict__ weight,
    const float* __restrict__ token_scale,
    const float* __restrict__ channel_scale,
    Out* __restrict__ output,
    const Count* __restrict__ counts,
    int capacity, int experts, int n, int k,
    uint8_t* smem) {
  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int lane = tid & 63;
  const int r = lane & 15;
  const int g = lane >> 4;
  const int nblocks = n >> 8;
  const int n32 = n >> 5;
  const int stages = k >> 6;
  const uint32_t lds_base = uint32_t(reinterpret_cast<uintptr_t>(smem));
  const uint32_t mask_hi = uint32_t(__builtin_amdgcn_readfirstlane(0xf0f0f0f0u));
  const uint32_t b_k4_stride = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t((n32 << 2) * 1024)));
  const uint32_t b_lane = uint32_t(lane * 16);

  int lane_live_64 = 0, cum_64 = 0;
  const int num_tiles = decode_count_tiles<Count, 64, 6>(counts, capacity, experts, lane, lane_live_64, cum_64);
  if (num_tiles == 0) return;

  const int total_tasks = num_tiles * nblocks;
  const int active_grid = int(gridDim.x);

  for (int task = int(blockIdx.x); task < total_tasks; task += active_grid) {
    const int tile = task / nblocks;
    int expert = 0, live = 0, m = 0;
    decode_resolve_tile<Count, 64, 6>(counts, capacity, experts, lane, lane_live_64, cum_64, tile, expert, live, m);

    const int col = (task - tile * nblocks) * 256;
    const int m_valid = min(64, live - m);
    const int64_t row_base = int64_t(expert) * capacity + m;
    const N32Word ar = prefill_rsrc_a(input + row_base * k, k, uint32_t(m_valid) * uint32_t(k));
    const N32Word br = prefill_rsrc_b<0x00800000u>(weight + int64_t(expert) * stages * n32 * 64);

    const int rr = tid >> 2;
    const int cr_a = rr < m_valid ? rr : (m_valid - 1);
    const uint32_t av0 = uint32_t(cr_a) * uint32_t(k) + uint32_t(((tid & 3) ^ ((rr >> 1) & 3)) * 16);

    const int nt0 = (col >> 5) + wave;
    const int nt1 = nt0 + 4;
    const uint32_t b_base0 = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(((nt0 >> 4) * 64 + (nt0 & 15)) * 1024)));
    const uint32_t b_base1 = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(((nt1 >> 4) * 64 + (nt1 & 15)) * 1024)));

    I32x4 acc[4][4];
    N32Word packed[2][2];
    PrefillReg16 a_reg[4];

    // Stage 0 preload
    {
      const uint32_t m0 = lds_base + uint32_t(wave * 1024);
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, 0 offen lds\n"
                   : : "v"(av0), "s"(m0), "s"(ar) : "memory");
      __builtin_amdgcn_sched_barrier(0);
      asm volatile(
          "buffer_load_dwordx4 %0, %2, %3, %4 offen\n\t"
          "buffer_load_dwordx4 %1, %2, %3, %5 offen\n"
          : "=&v"(packed[0][0]), "=&v"(packed[0][1]) : "v"(b_lane), "s"(br), "s"(b_base0), "s"(b_base1) : "memory");
      wait_n32_loads<0, true>();
    }

    auto k_off_for = [&](int ns) -> uint32_t {
      return uint32_t(ns >> 2) * b_k4_stride + uint32_t((ns & 3) << 14);
    };
    decode_m4_bk64_step<0, true>(0, stages, k_off_for(1), lds_base, wave, r, g, av0, ar, b_lane, br, b_base0, b_base1, mask_hi, a_reg, packed, acc);
#pragma unroll 1
    for (int s = 1; s < stages; s += 2) {
      decode_m4_bk64_step<1, false>(s, stages, k_off_for(s + 1), lds_base, wave, r, g, av0, ar, b_lane, br, b_base0, b_base1, mask_hi, a_reg, packed, acc);
      if (s + 1 < stages) {
        decode_m4_bk64_step<0, false>(s + 1, stages, k_off_for(s + 2), lds_base, wave, r, g, av0, ar, b_lane, br, b_base0, b_base1, mask_hi, a_reg, packed, acc);
      }
    }

    const float* sb_e = channel_scale + int64_t(expert) * n;
    float bs[2][8];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      int c = col + (t * 4 + wave) * 32 + g * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) bs[t][i] = sb_e[c + i];
    }

    const uint64_t c_span = uint64_t(m_valid) * uint64_t(n) * sizeof(Out);
    const bool use_buf = (c_span <= 0xffffffffull) && ((reinterpret_cast<uintptr_t>(output) & 15) == 0);
    N32Word cr = prefill_rsrc_c(output + row_base * n, uint32_t(c_span));

#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int r_local = mi * 16 + r;
      if (r_local < m_valid) {
        const float as = token_scale[row_base + r_local] * 0.0625f;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          const int c = col + (t * 4 + wave) * 32 + g * 8;
          union OutVec { U16x8 v16; uint32_t u32[4]; } out_v;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            float v0 = float(acc[mi][t * 2 + 0][j]) * as * bs[t][2 * j + 0];
            float v1 = float(acc[mi][t * 2 + 1][j]) * as * bs[t][2 * j + 1];
            out_v.u32[j] = pack_out_pair_n32<Out>(v0, v1);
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
    prefill_sync_cta();
  }
}

template <typename Out, typename Count>
__global__ __launch_bounds__(256, 4)
void kernel_decode_n32_m12(
    const int8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ counts,
    int capacity, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  const int lane = threadIdx.x & 63;
  int mx = 0;
  for (int e_base = 0; e_base < experts; e_base += 64) {
    int e = e_base + lane;
    int lv = e < experts
        ? int(max(int64_t{0}, min(int64_t(capacity), static_cast<int64_t>(counts[e]))))
        : 0;
    mx = max(mx, lv);
  }
#pragma unroll
  for (int sh = 32; sh >= 1; sh >>= 1) mx = max(mx, __shfl_xor(mx, sh, 64));
  mx = __builtin_amdgcn_readfirstlane(mx);
  if (mx <= 0) return;
  if (mx <= 16) {
    decode_run_bk128<Out, Count, 1>(a, b, sa, sb, c, counts, capacity, experts, n, k, smem);
  } else {
    decode_run_bk128<Out, Count, 2>(a, b, sa, sb, c, counts, capacity, experts, n, k, smem);
  }
}

template <typename Out, typename Count>
__global__ __launch_bounds__(256, 4)
void kernel_decode_n32_m1(
    const int8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ counts,
    int capacity, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  decode_run_bk128<Out, Count, 1>(a, b, sa, sb, c, counts, capacity, experts, n, k, smem);
}

template <typename Out, typename Count>
__global__ __launch_bounds__(256, 4)
void kernel_decode_n32_adapt(
    const int8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ counts,
    int capacity, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  const int lane = threadIdx.x & 63;
  int mx = 0;
  for (int e_base = 0; e_base < experts; e_base += 64) {
    int e = e_base + lane;
    int lv = e < experts
        ? int(max(int64_t{0}, min(int64_t(capacity), static_cast<int64_t>(counts[e]))))
        : 0;
    mx = max(mx, lv);
  }
#pragma unroll
  for (int sh = 32; sh >= 1; sh >>= 1) mx = max(mx, __shfl_xor(mx, sh, 64));
  mx = __builtin_amdgcn_readfirstlane(mx);
  if (mx <= 0) return;

  if (mx <= 16) {
    decode_run_bk128<Out, Count, 1>(a, b, sa, sb, c, counts, capacity, experts, n, k, smem);
  } else if (mx <= 32) {
    decode_run_bk128<Out, Count, 2>(a, b, sa, sb, c, counts, capacity, experts, n, k, smem);
  } else {
    decode_run_m4_bk64<Out, Count>(a, b, sa, sb, c, counts, capacity, experts, n, k, smem);
  }
}

template <class Out, class Count, bool int4 = false>
int dispatch_n32(const int8_t* input, const N32Word* weight, const float* sa, const float* sw, Out* output,
                 const void* layout, const int* sorted, const int* ids, const int* padded, int rows, int experts,
                 int n, int k, int mode, int blocks, int top_k, int block_rows, int sorted_capacity,
                 hipStream_t stream) {
  auto counts = static_cast<const Count*>(layout);
  if (mode == 1) {
    const int capacity = rows / experts;
    if constexpr (!int4) {
      if (capacity <= 0) return hipSuccess;
      if (capacity > 128) {
        const int max_m_tiles = experts * ((capacity + 127) / 128);
        if (k > 4096) {
          const int n_blocks = (n + 511) >> 9;
          kernel_bm128_n32<Out, Count, 8, true, 0x00800000u, true>
              <<<dim3(n_blocks * max_m_tiles), dim3(512), 16384, stream>>>(
                  input, weight, sa, sw, output, counts, capacity, experts, n, k);
        } else {
          const int n_blocks = (n + 255) >> 8;
          kernel_bm128_n32<Out, Count, 4, false, 0x0u, true>
              <<<dim3(n_blocks * max_m_tiles), dim3(256), 16384, stream>>>(
                  input, weight, sa, sw, output, counts, capacity, experts, n, k);
        }
        return hipGetLastError();
      }
      int grid_x = n >> 5;
      if (grid_x < 128) {
        int max_tasks = experts * (n >> 8) * ((capacity + 15) >> 4);
        grid_x = max_tasks < 160 ? max(grid_x, max_tasks) : 160;
      }
      if (capacity <= 16) {
        kernel_decode_n32_m1<Out, Count>
            <<<dim3(grid_x), dim3(256), 2048, stream>>>(
                input, weight, sa, sw, output, counts, capacity, experts, n, k);
      } else if (capacity <= 32) {
        kernel_decode_n32_m12<Out, Count>
            <<<dim3(grid_x), dim3(256), 4096, stream>>>(
                input, weight, sa, sw, output, counts, capacity, experts, n, k);
      } else {
        kernel_decode_n32_adapt<Out, Count>
            <<<dim3(grid_x), dim3(256), 8192, stream>>>(
                input, weight, sa, sw, output, counts, capacity, experts, n, k);
      }
      return hipGetLastError();
    }
    auto kernel = masked_w4a8_n32<Out, Count, int4>;
    kernel<<<4 * (n / 32), 256, 2048, stream>>>(input, weight, sa, sw, output, counts, capacity, experts, n, k);
  } else if (mode == 2 && !int4) {
    const int max_m_tiles = (rows >> 7) + experts;
    if (rows <= 0 || max_m_tiles <= 0) return hipSuccess;
    if (k > 4096) {
      const int n_blocks = (n + 511) >> 9;
      kernel_bm128_n32<Out, Count, 8, true, 0x00800000u, false>
          <<<dim3(n_blocks * max_m_tiles), dim3(512), 16384, stream>>>(
              input, weight, sa, sw, output, counts, rows, experts, n, k);
    } else {
      const int n_blocks = (n + 255) >> 8;
      kernel_bm128_n32<Out, Count, 4, false, 0x0u, false>
          <<<dim3(n_blocks * max_m_tiles), dim3(256), 16384, stream>>>(
              input, weight, sa, sw, output, counts, rows, experts, n, k);
    }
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
