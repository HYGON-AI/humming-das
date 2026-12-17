
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include <humming/mma/hip/mmac.cuh>
#include <type_traits>

namespace humming::hip {
using N32Word = unsigned __attribute__((ext_vector_type(4)));

// A panel spans four K64 fragments and sixteen N32 tiles. Neighboring
// waves fetch contiguous weight vectors while each lane consumes two K32 MMACs.
__device__ __forceinline__ int weight_tile_offset(int k_tile, int n_tile, int n_tiles) {
  return (k_tile / 4) * n_tiles * 4 + (n_tile / 16) * 64 + (k_tile % 4) * 16 + n_tile % 16;
}

template <bool MACRO_PANEL>
__device__ __forceinline__ int w4_tile_offset(int h, int nt, int n32) {
  if constexpr (MACRO_PANEL) return weight_tile_offset(h, nt, n32);
  return h * n32 + nt;
}

// Keep the whole descriptor uniform, including the size computed from live rows.
__device__ __forceinline__ N32Word make_n32_resource(uintptr_t addr, uint32_t flags, uint32_t bytes) {
  return {
      uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(addr))),
      uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(addr >> 32) | flags)),
      uint32_t(__builtin_amdgcn_readfirstlane(bytes)),
      uint32_t(__builtin_amdgcn_readfirstlane(0x00020000u))};
}

__device__ __forceinline__ N32Word n32_resource(const void* ptr, bool activation) {
  return make_n32_resource(reinterpret_cast<uintptr_t>(ptr), activation ? 0x40800000u : 0x00800000u, 0x80000000u);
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
  sched_barrier();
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
#pragma unroll
  for (int p = 0; p < 2; p++) {
    I32x2 v = {int(b[2 * p]), int(b[2 * p + 1])};
    sum[p] =
        mmac_i4(a, v, sum[p]);
  }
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
#if defined(__gfx936__) || defined(__gfx938__)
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
      int base = 0;
#pragma clang loop unroll(disable)
      for (; base + Splits * Batch <= chunks; base += Splits * Batch) {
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
#pragma clang loop unroll(disable)
      for (; base < chunks; base += Splits) {
        int h = base + wave;
        if (h < chunks) {
          N32Word w0 = n32_weight(wb, lane * 16, weight_tile_offset(h, nt, n / 32) * 1024);
          AFragment x0 = act[h * 4 + g];
          wait_n32_loads<0>();
          n32_dot(x0, w0, acc);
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
template <typename Out, typename Count, bool indexed, bool int4, bool MACRO_PANEL = true>
__global__ void n32_routed(const int8_t* a, const N32Word* w, const float* sa, const float* sw, Out* out,
                           const Count* offsets, const int* sorted, const int* ids, const int* padded, int rows,
                           int experts, int n, int k, int top_k, int block_rows, int sorted_capacity) {
  const int tile = blockIdx.x * 4 + threadIdx.x / 64, lane = threadIdx.x % 64;
  const int r = lane % 16, g = lane / 16;
  if (tile >= n / 32) return;
  int e = blockIdx.z, first, live;
  if constexpr (indexed) {
    const int64_t start = int64_t(blockIdx.y) * block_rows;
    const int limit = min(*padded, sorted_capacity);
    if (start >= limit) return;
    first = int(start);
    live = min(block_rows, limit - first);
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
    using Frag = std::conditional_t<int4, I32x2, N32Word>;
    const auto* act_vec = reinterpret_cast<const Frag*>(act);
    for (int h = 0; h < k / 64; h++) {
      Frag x = act_vec[4 * h + g];
      n32_dot(x, weights[long(w4_tile_offset<MACRO_PANEL>(h, tile, n / 32)) * 64], sum);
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
template <bool int4, bool MACRO_PANEL = true>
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
      unsigned x = 0;
      if (MACRO_PANEL || col + pair < n) x = src[index + long(pair) * k / 8 + half] ^ 0x88888888u;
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
  const int n32 = (n + 31) / 32;
  dst[(long(e) * (k / 64) * n32 + w4_tile_offset<MACRO_PANEL>(h, t, n32)) * 64 + lane] = v;
  return;
}


using U16x8 = unsigned short __attribute__((ext_vector_type(8)));

__device__ __forceinline__ N32Word prefill_rsrc_a(const void* ptr, int stride, uint32_t size_bytes) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  uint32_t flags = 0;
  if (((stride ^ (stride - 1)) == 0) || ((stride & 128) == 0)) {
    flags = (1u << 30) | ((uint32_t(stride) & 0x3fffu) << 16);
  }
  return make_n32_resource(addr, flags, size_bytes);
}

template <uint32_t B_FLAGS>
__device__ __forceinline__ N32Word prefill_rsrc_b(const void* ptr) {
  return make_n32_resource(reinterpret_cast<uintptr_t>(ptr), B_FLAGS, 0x80000000u);
}

__device__ __forceinline__ N32Word prefill_rsrc_c(const void* ptr, uint32_t size_bytes) {
  return make_n32_resource(reinterpret_cast<uintptr_t>(ptr), 0, size_bytes);
}

__device__ __forceinline__ void prefill_sync_cta() {
  __builtin_amdgcn_sched_barrier(0);
  asm volatile("s_barrier" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
}

#if defined(__gfx938__)
constexpr int kDefaultCUs = 64;
#else
constexpr int kDefaultCUs = 80;
#endif

template <typename Out>
__device__ __forceinline__ uint32_t pack_out_pair_n32(float v0, float v1) {
  if constexpr (std::is_same_v<Out, hip_bfloat16>) {
#if defined(__gfx938__) && defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(uint32_t, __builtin_hcu_cvt_pk_bf16_f32(0, v0, 0, v1, false));
#else
    uint32_t u0 = __builtin_bit_cast(uint32_t, v0);
    uint32_t u1 = __builtin_bit_cast(uint32_t, v1);
    u0 += 0x7fffu + ((u0 >> 16) & 1u);
    u1 += 0x7fffu + ((u1 >> 16) & 1u);
    return (u0 >> 16) | (u1 & 0xffff0000u);
#endif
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
  } else if constexpr (M_TILES == 3) {
    asm volatile(
        "ds_read_b128 %0, %3 offset:0\n\t"
        "ds_read_b128 %1, %3 offset:1024\n\t"
        "ds_read_b128 %2, %3 offset:2048\n"
        : "=&v"(a_reg[0].u4), "=&v"(a_reg[1].u4), "=&v"(a_reg[2].u4)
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

template <bool PAIRED = false>
__device__ __forceinline__ void prefill_load_b_pair(
    N32Word* dst, uint32_t b_lane, N32Word br, uint32_t soff, uint32_t up_delta = 0) {
  if constexpr (PAIRED) {
    const uint32_t up_offset = soff + up_delta;
    asm volatile(
        "buffer_load_dwordx4 %0, %2, %3, %4 offen\n\t"
        "buffer_load_dwordx4 %1, %2, %3, %5 offen\n"
        : "=&v"(dst[0]), "=&v"(dst[1])
        : "v"(b_lane), "s"(br), "s"(soff), "s"(up_offset) : "memory");
  } else {
    asm volatile(
        "buffer_load_dwordx4 %0, %2, %3, %4 offen offset:0\n\t"
        "buffer_load_dwordx4 %1, %2, %3, %4 offen offset:1024\n"
        : "=&v"(dst[0]), "=&v"(dst[1])
        : "v"(b_lane), "s"(br), "s"(soff) : "memory");
  }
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

constexpr int kGateWidth = 2304;
constexpr int kGateUpWaves = 8;
constexpr int kGateUpPartials = kGateWidth / (32 * kGateUpWaves);
constexpr int kGateUpGemmSharedBytes = 16384;
constexpr int kGateUpSharedBytes = kGateUpGemmSharedBytes + kGateUpWaves * 128 * sizeof(float);

struct GateUpSwiGLU {
  const uint16_t* silu;
  float* partials;
  float limit;
};

__device__ __forceinline__ uint16_t float_to_bf16_bits_n32(float f);
__device__ __forceinline__ float bf16_bits_to_float_n32(uint16_t b);

template <int M_TILES>
__device__ __forceinline__ void store_gate_up_swiglu(
    I32x4 (&acc)[M_TILES][4], const float* token_scales, const float* weight_scales,
    uint16_t* output, GateUpSwiGLU epilogue, int expert, int m_start, int m_valid,
    int block_n, int wave, int row, int column_group, uint8_t* smem) {
  const int lane = int(threadIdx.x) & 63;
  const int panel = block_n * kGateUpWaves + wave;
  const int column = panel * 32 + column_group * 8;
  const float* sb = weight_scales + int64_t(expert) * (2 * kGateWidth) + column;
  float gate_scale[8], up_scale[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    gate_scale[i] = sb[i];
    up_scale[i] = sb[kGateWidth + i];
  }
  const float rounded_limit = bf16_bits_to_float_n32(float_to_bf16_bits_n32(epilogue.limit));
  // Keep the row-max exchange outside the GEMM's double-buffered input tiles.
  float* maxima = reinterpret_cast<float*>(smem + kGateUpGemmSharedBytes);

#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
    const int local_row = mi * 16 + row;
    float maximum = 0.0f;
    if (local_row < m_valid) {
      const int global_row = m_start + local_row;
      const float scale = token_scales[global_row] * 0.0625f;
      U16x8 activated;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float gate = float(acc[mi][i % 2][i / 2]) * scale * gate_scale[i];
        const float up = float(acc[mi][2 + i % 2][i / 2]) * scale * up_scale[i];
        const uint16_t gate_bits = float_to_bf16_bits_n32(gate);
        const float up_bf16 = bf16_bits_to_float_n32(float_to_bf16_bits_n32(up));
        const float clamped = up_bf16 < -epilogue.limit ? -rounded_limit :
                              up_bf16 > epilogue.limit ? rounded_limit : up_bf16;
        const float silu = bf16_bits_to_float_n32(epilogue.silu[gate_bits]);
        const float value = silu * clamped;
        activated[i] = isnan(value) ? uint16_t{0x7fc0} : float_to_bf16_bits_n32(value);
        maximum = fmaxf(maximum, fabsf(bf16_bits_to_float_n32(activated[i])));
      }
      auto* dst = reinterpret_cast<U16x8*>(output + int64_t(global_row) * kGateWidth + column);
      __builtin_nontemporal_store(activated, dst);
    }
    maximum = fmaxf(maximum, __shfl_xor(maximum, 16, 64));
    maximum = fmaxf(maximum, __shfl_xor(maximum, 32, 64));
    if (lane < 16 && local_row < m_valid) {
      maxima[wave * (M_TILES * 16) + local_row] = maximum;
    }
  }
  __syncthreads();
  for (int local_row = int(threadIdx.x); local_row < m_valid; local_row += blockDim.x) {
    float maximum = 0.0f;
#pragma unroll
    for (int wave_index = 0; wave_index < kGateUpWaves; ++wave_index) {
      maximum = fmaxf(maximum, maxima[wave_index * (M_TILES * 16) + local_row]);
    }
    epilogue.partials[int64_t(m_start + local_row) * kGateUpPartials + block_n] = maximum;
  }
}

template <int N_WAVES, int M_TILES, int CUR, bool FIRST, bool PAIRED = false>
__device__ __forceinline__ void prefill_k_step(
    int s, int stages, uint32_t next_b_soff,
    uint32_t lds_base, int wave, int row, int cg,
    uint32_t av0, uint32_t av1, N32Word ar,
    uint32_t b_lane, N32Word br, uint32_t mask_hi,
    PrefillReg16 (&a_reg)[M_TILES],
    N32Word (&packed)[2][2],
    I32x4 (&acc)[M_TILES][4], uint32_t up_delta = 0) {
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
    prefill_load_b_pair<PAIRED>(packed[NXT], b_lane, br, next_b_soff, up_delta);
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

template <typename Out, int N_WAVES, int M_TILES, uint32_t B_FLAGS, bool PAIRED = false>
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
    uint8_t* smem, GateUpSwiGLU epilogue = {}) {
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

  const int n_tile_base = PAIRED ? bx * N_WAVES + wave : bx * (N_WAVES * 2) + wave * 2;
  const uint32_t up_delta = PAIRED ? uint32_t((weight_tile_offset(0, n_tile_base + kGateWidth / 32, n32) -
                                               weight_tile_offset(0, n_tile_base, n32)) * 1024) : 0;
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
  prefill_load_b_pair<PAIRED>(packed[0], b_lane, br, b_n_base_bytes, up_delta);
  asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
  prefill_sync_cta();

  // K % 256 == 0 guarantees stages >= 4 and stages % 4 == 0
  uint32_t k4_base = b_n_base_bytes;
  prefill_k_step<N_WAVES, M_TILES, 0, true, PAIRED>(
      0, stages, k4_base + 16384u, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc, up_delta);
  prefill_k_step<N_WAVES, M_TILES, 1, false, PAIRED>(
      1, stages, k4_base + 32768u, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc, up_delta);
  prefill_k_step<N_WAVES, M_TILES, 0, false, PAIRED>(
      2, stages, k4_base + 49152u, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc, up_delta);
  k4_base += b_k4_stride_bytes;
  prefill_k_step<N_WAVES, M_TILES, 1, false, PAIRED>(
      3, stages, k4_base, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc, up_delta);

#pragma unroll 1
  for (int s = 4; s < stages; s += 4) {
    prefill_k_step<N_WAVES, M_TILES, 0, false, PAIRED>(
        s + 0, stages, k4_base + 16384u, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc, up_delta);
    prefill_k_step<N_WAVES, M_TILES, 1, false, PAIRED>(
        s + 1, stages, k4_base + 32768u, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc, up_delta);
    prefill_k_step<N_WAVES, M_TILES, 0, false, PAIRED>(
        s + 2, stages, k4_base + 49152u, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc, up_delta);
    k4_base += b_k4_stride_bytes;
    prefill_k_step<N_WAVES, M_TILES, 1, false, PAIRED>(
        s + 3, stages, k4_base, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc, up_delta);
  }

  if constexpr (PAIRED) {
    store_gate_up_swiglu<M_TILES>(
        acc, sa_ptr, sb_ptr, reinterpret_cast<uint16_t*>(c_ptr), epilogue, expert,
        m_start, m_valid, bx, wave, row, cg, smem);
    return;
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


__device__ __forceinline__ uint16_t float_to_bf16_bits_n32(float f) {
  uint32_t u = __builtin_bit_cast(uint32_t, f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float bf16_bits_to_float_n32(uint16_t b) {
  return __builtin_bit_cast(float, static_cast<uint32_t>(b) << 16);
}

// ============================================================================
// Unified Swizzled Tile Mapping for LAY_MODE: 0 = Dense, 1 = Masked, 2 = CSR
// ============================================================================

template <typename Count, int BM, int SHIFT, int LAY_MODE>
__device__ __forceinline__ int slider_expert_span(
    const Count* __restrict__ layout, int rows_or_cap, int e, int& first_row, int& live_rows) {
  if constexpr (LAY_MODE == 0) {
    first_row = 0;
    live_rows = e == 0 ? rows_or_cap : 0;
  } else if constexpr (LAY_MODE == 1) {
    first_row = e * rows_or_cap;
    live_rows = int(max(int64_t{0}, min(int64_t(rows_or_cap), static_cast<int64_t>(layout[e]))));
  } else {
    int64_t s64 = max(int64_t{0}, min(int64_t(rows_or_cap), static_cast<int64_t>(layout[e])));
    int64_t e64 = max(s64, min(int64_t(rows_or_cap), static_cast<int64_t>(layout[e + 1])));
    first_row = int(s64);
    live_rows = int(e64 - s64);
  }
  return (live_rows + (BM - 1)) >> SHIFT;
}

template <typename Count, int LAY_MODE>
__device__ __forceinline__ int slider_max_live(
    const Count* __restrict__ layout, int rows_or_cap, int experts) {
  if constexpr (LAY_MODE == 0) {
    return rows_or_cap;
  } else {
    const int lane = threadIdx.x & 63;
    int mx = 0;
    for (int e_base = 0; e_base < experts; e_base += 64) {
      const int e = e_base + lane;
      int dummy_first = 0, lv = 0;
      if (e < experts) {
        slider_expert_span<Count, 16, 4, LAY_MODE>(layout, rows_or_cap, e, dummy_first, lv);
      }
      mx = max(mx, lv);
    }
#pragma unroll
    for (int sh = 32; sh >= 1; sh >>= 1) mx = max(mx, __shfl_xor(mx, sh, 64));
    return __builtin_amdgcn_readfirstlane(mx);
  }
}

__device__ __forceinline__ void swizzle_expert_tile(
    int local_id, int e_tiles, int n_blocks, int group_n, int& m_tile, int& bx) {
  if (group_n <= 0) {
    m_tile = local_id / n_blocks;
    bx = local_id - m_tile * n_blocks;
  } else if (group_n == 1) {
    bx = local_id / e_tiles;
    m_tile = local_id - bx * e_tiles;
  } else {
    const int gspan = group_n * e_tiles;
    const int gid = local_id / gspan;
    const int in_g = local_id - gid * gspan;
    const int gcols = min(group_n, n_blocks - gid * group_n);
    m_tile = in_g / gcols;
    bx = gid * group_n + (in_g - m_tile * gcols);
  }
}

template <typename Count, int BM, int SHIFT, int LAY_MODE>
__device__ __forceinline__ void resolve_task_swizzled(
    const Count* __restrict__ layout, int rows_or_cap, int experts, int n_blocks, int group_n,
    int task, int& expert, int& m_start, int& m_valid, int& bx, int& total_tasks) {
  if constexpr (LAY_MODE == 0) {
    const int e_tiles = (rows_or_cap + (BM - 1)) >> SHIFT;
    total_tasks = e_tiles * n_blocks;
    if (task >= total_tasks || rows_or_cap <= 0) {
      expert = -1;
      return;
    }
    int m_tile, hbx;
    swizzle_expert_tile(task, e_tiles, n_blocks, group_n, m_tile, hbx);
    expert = 0;
    m_start = __builtin_amdgcn_readfirstlane(m_tile * BM);
    m_valid = __builtin_amdgcn_readfirstlane(min(BM, rows_or_cap - m_start));
    bx = __builtin_amdgcn_readfirstlane(hbx);
  } else if (experts <= 64) {
    const int lane = threadIdx.x & 63;
    int e_first = 0, e_live = 0, e_tiles = 0;
    if (lane < experts) {
      e_tiles = slider_expert_span<Count, BM, SHIFT, LAY_MODE>(layout, rows_or_cap, lane, e_first, e_live);
    }
    const int ctas_e = e_tiles * n_blocks;
    int prefix = ctas_e;
#pragma unroll
    for (int sh = 1; sh < 64; sh <<= 1) {
      int up = __shfl_up(prefix, sh, 64);
      if (lane >= sh) prefix += up;
    }
    const int e_cta_start = prefix - ctas_e;
    const uint64_t mask = __ballot((lane < experts) && (ctas_e > 0) && (task >= e_cta_start) && (task < prefix));
    total_tasks = __builtin_amdgcn_readfirstlane(__shfl(prefix, 63, 64));
    if (mask != 0ULL) {
      const int src = __ffsll(static_cast<unsigned long long>(mask)) - 1;
      const int hit_first = __shfl(e_first, src, 64);
      const int hit_live = __shfl(e_live, src, 64);
      const int hit_tiles = __shfl(e_tiles, src, 64);
      const int local_id = task - __shfl(e_cta_start, src, 64);
      int m_tile, hbx;
      swizzle_expert_tile(local_id, hit_tiles, n_blocks, group_n, m_tile, hbx);
      expert = __builtin_amdgcn_readfirstlane(src);
      m_start = __builtin_amdgcn_readfirstlane(
          LAY_MODE == 1 ? (src * rows_or_cap + m_tile * BM) : (hit_first + m_tile * BM));
      m_valid = __builtin_amdgcn_readfirstlane(min(BM, hit_live - m_tile * BM));
      bx = __builtin_amdgcn_readfirstlane(hbx);
    } else {
      expert = -1;
      m_start = 0;
      m_valid = 0;
      bx = 0;
    }
  } else {
    const int lane = threadIdx.x & 63;
    int cum_prev = 0;
    int found_e = -1, found_start = 0, found_valid = 0, found_bx = 0;
    for (int e_base = 0; e_base < experts; e_base += 64) {
      const int e = e_base + lane;
      int e_first = 0, e_live = 0, e_tiles = 0;
      if (e < experts) {
        e_tiles = slider_expert_span<Count, BM, SHIFT, LAY_MODE>(layout, rows_or_cap, e, e_first, e_live);
      }
      const int ctas_e = e_tiles * n_blocks;
      int prefix = ctas_e;
#pragma unroll
      for (int sh = 1; sh < 64; sh <<= 1) {
        int up = __shfl_up(prefix, sh, 64);
        if (lane >= sh) prefix += up;
      }
      const int e_cta_end = cum_prev + prefix;
      const int e_cta_start = e_cta_end - ctas_e;
      const bool hit = (e < experts) && (ctas_e > 0) && (task >= e_cta_start) && (task < e_cta_end);
      const uint64_t mask = __ballot(hit);
      if (mask != 0ULL && found_e < 0) {
        const int src = __ffsll(static_cast<unsigned long long>(mask)) - 1;
        const int hit_e = __shfl(e, src, 64);
        const int hit_first = __shfl(e_first, src, 64);
        const int hit_live = __shfl(e_live, src, 64);
        const int hit_tiles = __shfl(e_tiles, src, 64);
        const int local_id = task - __shfl(e_cta_start, src, 64);
        int m_tile, hbx;
        swizzle_expert_tile(local_id, hit_tiles, n_blocks, group_n, m_tile, hbx);
        found_e = hit_e;
        if constexpr (LAY_MODE == 1) {
          found_start = hit_e * rows_or_cap + m_tile * BM;
        } else {
          found_start = hit_first + m_tile * BM;
        }
        found_valid = min(BM, hit_live - m_tile * BM);
        found_bx = hbx;
      }
      cum_prev += __shfl(prefix, 63, 64);
    }
    total_tasks = __builtin_amdgcn_readfirstlane(cum_prev);
    expert = __builtin_amdgcn_readfirstlane(found_e);
    m_start = __builtin_amdgcn_readfirstlane(found_start);
    m_valid = __builtin_amdgcn_readfirstlane(found_valid);
    bx = __builtin_amdgcn_readfirstlane(found_bx);
  }
}

template <typename Out, typename Count, int N_WAVES, bool ML_INNER, uint32_t B_FLAGS, bool MASKED>
__global__ __launch_bounds__(N_WAVES * 64, N_WAVES == 8 ? 2 : 4)
void kernel_bm128_static_n32(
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

template <typename Out, typename Count, int N_WAVES, int GROUP_N, uint32_t B_FLAGS, int LAY_MODE>
__global__ __launch_bounds__(N_WAVES * 64, N_WAVES == 8 ? 2 : 4)
void kernel_bm128_n32(
    const int8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  constexpr int BN = N_WAVES * 64;
  const int n_blocks = (n + BN - 1) / BN;
  if constexpr (LAY_MODE == 2) {
    const int live_rows = int(min(int64_t(rows_or_cap), static_cast<int64_t>(layout[experts])));
    if (int(blockIdx.x) >= (((live_rows >> 7) + experts) * n_blocks)) return;
  }
  int expert, m_start, m_valid, bx, total_tasks;
  resolve_task_swizzled<Count, 128, 7, LAY_MODE>(
      layout, rows_or_cap, experts, n_blocks, GROUP_N, int(blockIdx.x),
      expert, m_start, m_valid, bx, total_tasks);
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
// Persistent Sliding-Tile ("婊戝潡") Kernels across LAY_MODE {0, 1, 2}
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

template <typename Count, int BM, int SHIFT, int LAY_MODE>
__device__ __forceinline__ int decode_count_tiles(
    const Count* __restrict__ layout, int rows_or_cap, int experts, int lane,
    int& lane_first_64, int& lane_live_64, int& cum_64) {
  if constexpr (LAY_MODE == 0) {
    return (rows_or_cap + (BM - 1)) >> SHIFT;
  } else {
    int num_tiles = 0;
    if (experts <= 64) {
      if (lane < experts) {
        int lv = 0;
        cum_64 = slider_expert_span<Count, BM, SHIFT, LAY_MODE>(layout, rows_or_cap, lane, lane_first_64, lv);
        lane_live_64 = lv;
      } else {
        lane_first_64 = 0;
        lane_live_64 = 0;
        cum_64 = 0;
      }
#pragma unroll
      for (int sh = 1; sh < 64; sh <<= 1) {
        int up = __shfl_up(cum_64, sh, 64);
        if (lane >= sh) cum_64 += up;
      }
      num_tiles = __shfl(cum_64, 63, 64);
    } else {
      for (int e_base = 0; e_base < experts; e_base += 64) {
        int e = e_base + lane;
        int t = 0, dummy_f = 0, dummy_l = 0;
        if (e < experts) {
          t = slider_expert_span<Count, BM, SHIFT, LAY_MODE>(layout, rows_or_cap, e, dummy_f, dummy_l);
        }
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
}

template <typename Count, int BM, int SHIFT, int LAY_MODE>
__device__ __forceinline__ void decode_resolve_tile(
    const Count* __restrict__ layout, int rows_or_cap, int experts, int lane,
    int lane_first_64, int lane_live_64, int cum_64, int tile,
    int& expert, int& first_row, int& live, int& m) {
  if constexpr (LAY_MODE == 0) {
    expert = 0;
    first_row = 0;
    live = rows_or_cap;
    m = __builtin_amdgcn_readfirstlane(tile * BM);
  } else if (experts <= 64) {
    uint64_t mask = __ballot(cum_64 > tile);
    expert = __ffsll(static_cast<unsigned long long>(mask)) - 1;
    first_row = __builtin_amdgcn_readfirstlane(__shfl(lane_first_64, expert, 64));
    live = __builtin_amdgcn_readfirstlane(__shfl(lane_live_64, expert, 64));
    int first = __shfl(cum_64, expert, 64) - ((live + (BM - 1)) >> SHIFT);
    m = __builtin_amdgcn_readfirstlane((tile - first) * BM);
  } else {
    int cum_prev = 0;
    for (int e_base = 0; e_base < experts; e_base += 64) {
      int e = e_base + lane;
      int fs = 0, lv = 0, t = 0;
      if (e < experts) {
        t = slider_expert_span<Count, BM, SHIFT, LAY_MODE>(layout, rows_or_cap, e, fs, lv);
      }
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
        first_row = __builtin_amdgcn_readfirstlane(__shfl(fs, src, 64));
        live = __builtin_amdgcn_readfirstlane(__shfl(lv, src, 64));
        int first = __shfl(cum_prev + p - t, src, 64);
        m = __builtin_amdgcn_readfirstlane((tile - first) * BM);
        break;
      }
      cum_prev += __shfl(p, 63, 64);
    }
  }
}

// BK=128 persistent slider for M_TILES=1 (BM=16, 2KB LDS) and M_TILES=2 (BM=32, 4KB LDS),
// supporting N_TILES=2 (BN=256) and narrow-column N_TILES=1 (BN=128) for low-latency Decode.
template <typename Out, typename Count, int M_TILES, int LAY_MODE, int N_TILES = 2>
__device__ __forceinline__ void decode_run_bk128(
    const int8_t* __restrict__ input,
    const N32Word* __restrict__ weight,
    const float* __restrict__ token_scale,
    const float* __restrict__ channel_scale,
    Out* __restrict__ output,
    const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k,
    uint8_t* smem) {
  constexpr int BM = M_TILES * 16;
  constexpr int BN = N_TILES * 128;
  constexpr int SHIFT = (M_TILES == 2) ? 5 : 4;
  constexpr int A_LOADS = (M_TILES == 2) ? 1 : 2;
  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int lane = tid & 63;
  const int r = lane & 15;
  const int g = lane >> 4;
  const int nblocks = (N_TILES == 1) ? (n >> 7) : (n >> 8);
  const int n32 = n >> 5;
  const int chunks = k >> 6;
  const uint32_t mask_hi = uint32_t(__builtin_amdgcn_readfirstlane(0xf0f0f0f0u));
  const uint32_t lds_base = uint32_t(reinterpret_cast<uintptr_t>(smem));
  const uint32_t b_k4_stride = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t((n32 << 2) * 1024)));

  int lane_first_64 = 0, lane_live_64 = 0, cum_64 = 0;
  const int num_tiles = decode_count_tiles<Count, BM, SHIFT, LAY_MODE>(
      layout, rows_or_cap, experts, lane, lane_first_64, lane_live_64, cum_64);
  if (num_tiles == 0) return;

  const int total_tasks = num_tiles * nblocks;
  const int active_grid = int(gridDim.x);
  const uint32_t rd_off_swiz = lds_base + uint32_t(r * 64 + ((g ^ ((r >> 1) & 3)) * 16));
  const uint32_t rd_off_lin  = lds_base + uint32_t((r * 4 + g) * 16);

  for (int task = int(blockIdx.x); task < total_tasks; task += active_grid) {
    const int tile = task / nblocks;
    int expert = 0, first_row = 0, live = 0, m = 0;
    decode_resolve_tile<Count, BM, SHIFT, LAY_MODE>(
        layout, rows_or_cap, experts, lane, lane_first_64, lane_live_64, cum_64,
        tile, expert, first_row, live, m);

    const int col = (task - tile * nblocks) * BN;
    const int m_valid = min(BM, live - m);
    const int64_t row_base = int64_t(first_row) + m;
    const N32Word ad = prefill_rsrc_a(input + row_base * k, k, uint32_t(m_valid) * uint32_t(k));
    const N32Word bd = prefill_rsrc_b<0x00800000u>(weight + int64_t(expert) * chunks * n32 * 64);

    const int nt0 = (col >> 5) + wave;
    const int b_base0 = __builtin_amdgcn_readfirstlane(((nt0 >> 4) * 64 + (nt0 & 15)) * 1024);
    const int nt1 = nt0 + 4;
    const int b_base1 = (N_TILES == 2) ? __builtin_amdgcn_readfirstlane(((nt1 >> 4) * 64 + (nt1 & 15)) * 1024) : 0;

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

    I32x4 sum[N_TILES][M_TILES][2] = {};
    stage(0);

    auto iter = [&](int h, uint32_t k4_off, uint32_t k_sub, auto more) {
      __builtin_amdgcn_sched_barrier(0);
      N32Word b0 = n32_weight(bd, lane * 16, int(k4_off + k_sub) + b_base0);
      N32Word b1 = n32_weight(bd, lane * 16, int(k4_off + k_sub + 16384u) + b_base0);
      wait_n32_loads<2, true>();

      N32Word x0[M_TILES], x1[M_TILES];
      if constexpr (M_TILES == 2) {
        asm volatile(
            "ds_read_b128 %0, %4 offset:0\n\t"
            "ds_read_b128 %1, %4 offset:1024\n\t"
            "ds_read_b128 %2, %4 offset:2048\n\t"
            "ds_read_b128 %3, %4 offset:3072\n"
            : "=&v"(x0[0]), "=&v"(x0[1]), "=&v"(x1[0]), "=&v"(x1[1]) : "v"(rd_off_swiz) : "memory");
        asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
      } else {
        asm volatile(
            "ds_read_b128 %0, %2 offset:0\n\t"
            "ds_read_b128 %1, %2 offset:1024\n"
            : "=&v"(x0[0]), "=&v"(x1[0]) : "v"(rd_off_lin) : "memory");
        asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
      }
      __builtin_amdgcn_sched_barrier(0);

      if constexpr (N_TILES == 2) {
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
      } else {
        __syncthreads();
        if constexpr (decltype(more)::value) {
          stage(h + 2);
          wait_n32_loads<A_LOADS + 1>();
          decode_dot_n32_m<M_TILES>(x0, b0, mask_hi, sum[0]);
          wait_n32_loads<A_LOADS>();
          decode_dot_n32_m<M_TILES>(x1, b1, mask_hi, sum[0]);
        } else {
          wait_n32_loads<1, true>();
          decode_dot_n32_m<M_TILES>(x0, b0, mask_hi, sum[0]);
          wait_n32_loads<0, true>();
          decode_dot_n32_m<M_TILES>(x1, b1, mask_hi, sum[0]);
        }
      }
    };

    uint32_t k4_off = 0u;
#pragma unroll 1
    for (int h = 0; h < chunks - 2; h += 2) {
      iter(h, k4_off, uint32_t((h & 2) << 14), std::true_type{});
      if (((h + 2) & 3) == 0) k4_off += b_k4_stride;
    }
    iter(chunks - 2, k4_off, uint32_t(((chunks - 2) & 2) << 14), std::false_type{});

    const float* sb_e = channel_scale + int64_t(expert) * n;
    float bs[N_TILES][8];
#pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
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
        for (int t = 0; t < N_TILES; ++t) {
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
    prefill_sync_cta();
  }
}

// BK=64 double-buffered 8KB LDS persistent slider for BM=64 x BN=256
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

template <typename Out, typename Count, uint32_t B_FLAGS, int LAY_MODE>
__device__ __forceinline__ void decode_run_m4_bk64(
    const int8_t* __restrict__ input,
    const N32Word* __restrict__ weight,
    const float* __restrict__ token_scale,
    const float* __restrict__ channel_scale,
    Out* __restrict__ output,
    const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k,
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

  int lane_first_64 = 0, lane_live_64 = 0, cum_64 = 0;
  const int num_tiles = decode_count_tiles<Count, 64, 6, LAY_MODE>(
      layout, rows_or_cap, experts, lane, lane_first_64, lane_live_64, cum_64);
  if (num_tiles == 0) return;

  const int total_tasks = num_tiles * nblocks;
  const int active_grid = int(gridDim.x);

  for (int task = int(blockIdx.x); task < total_tasks; task += active_grid) {
    const int tile = task / nblocks;
    int expert = 0, first_row = 0, live = 0, m = 0;
    decode_resolve_tile<Count, 64, 6, LAY_MODE>(
        layout, rows_or_cap, experts, lane, lane_first_64, lane_live_64, cum_64,
        tile, expert, first_row, live, m);

    const int col = (task - tile * nblocks) * 256;
    const int m_valid = min(64, live - m);
    const int64_t row_base = int64_t(first_row) + m;
    const N32Word ar = prefill_rsrc_a(input + row_base * k, k, uint32_t(m_valid) * uint32_t(k));
    const N32Word br = prefill_rsrc_b<B_FLAGS>(weight + int64_t(expert) * stages * n32 * 64);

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


// Branch-free per-tile BK=128 helper (M_TILES in {1, 2}, BN=256).
template <typename Out, int M_TILES>
__device__ __forceinline__ void masked_hybrid_tile_bk128(
    const int8_t* __restrict__ input,
    const N32Word* __restrict__ weight,
    const float* __restrict__ token_scale,
    const float* __restrict__ channel_scale,
    Out* __restrict__ output,
    int expert, int64_t row_base, int m_valid, int col,
    int n, int k, int n32, int chunks,
    int tid, int wave, int lane, int r, int g,
    uint32_t lds_base, uint32_t mask_hi, uint32_t b_k4_stride,
    uint32_t rd_off_swiz, uint32_t rd_off_lin) {
  constexpr int A_LOADS = (M_TILES == 2) ? 1 : 2;
  const N32Word ad = prefill_rsrc_a(input + row_base * k, k, uint32_t(m_valid) * uint32_t(k));
  const N32Word bd = prefill_rsrc_b<0x00800000u>(weight + int64_t(expert) * chunks * n32 * 64);

  const int nt0 = (col >> 5) + wave;
  const int b_base0 = __builtin_amdgcn_readfirstlane(((nt0 >> 4) * 64 + (nt0 & 15)) * 1024);
  const int nt1 = nt0 + 4;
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
      asm volatile(
          "ds_read_b128 %0, %4 offset:0\n\t"
          "ds_read_b128 %1, %4 offset:1024\n\t"
          "ds_read_b128 %2, %4 offset:2048\n\t"
          "ds_read_b128 %3, %4 offset:3072\n"
          : "=&v"(x0[0]), "=&v"(x0[1]), "=&v"(x1[0]), "=&v"(x1[1]) : "v"(rd_off_swiz) : "memory");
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
  iter(chunks - 2, k4_off, uint32_t(((chunks - 2) & 2) << 14), std::false_type{});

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
  prefill_sync_cta();
}

// Two-phase branch-free work-continuation hybrid BM=32 (hot) + BM=16 (cold)
// persistent grouped_masked kernel (BK=128, BN=256, 4KB LDS, HIP-Graph safe).
template <typename Out, typename Count>
__global__ __launch_bounds__(256, 4)
void kernel_masked_hybrid_bk128_n32(
    const int8_t* __restrict__ input,
    const N32Word* __restrict__ weight,
    const float* __restrict__ token_scale,
    const float* __restrict__ channel_scale,
    Out* __restrict__ output,
    const Count* __restrict__ counts,
    int capacity, int experts, int n, int k) {
#if defined(__gfx936__) || defined(__gfx938__)
  extern __shared__ uint8_t smem[];
  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int lane = tid & 63;
  const int r = lane & 15;
  const int g = lane >> 4;
  const int n32 = n >> 5;
  const int chunks = k >> 6;
  const int nblocks = n >> 8;
  const uint32_t lds_base = uint32_t(reinterpret_cast<uintptr_t>(smem));
  const uint32_t mask_hi = uint32_t(__builtin_amdgcn_readfirstlane(0xf0f0f0f0u));
  const uint32_t b_k4_stride = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t((n32 << 2) * 1024)));

  // 8KB dynamic LDS partition (disjoint across all phases):
  //   [0..4095]   : masked_hybrid_tile_bk128 A-tile staging
  //   [0..6143]   : Split-K4 red_lds (live <= 16)
  //   [6144..7167]: live_lds[256]
  //   [7168..8191]: hot_prefix_lds[256]
  int32_t* __restrict__ live_lds = reinterpret_cast<int32_t*>(smem + 6144);
  int32_t* __restrict__ hot_prefix_lds = reinterpret_cast<int32_t*>(smem + 7168);
  if (tid < 256) {
    const int lv = (tid < experts)
        ? int(min(int64_t(capacity), max(int64_t{0}, int64_t(counts[tid]))))
        : 0;
    live_lds[tid] = lv;
  }
  __syncthreads();

  uint64_t hot_masks[4];
  uint64_t cold_masks[4];
  int total_cold_experts = 0;
  bool any_hot = false;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const int lv = live_lds[w * 64 + lane];
    hot_masks[w] = __ballot(lv > 16);
    cold_masks[w] = __ballot(lv > 0 && lv <= 16);
    any_hot |= (hot_masks[w] != 0ULL);
    total_cold_experts += __popcll(cold_masks[w]);
  }
  if (!any_hot && total_cold_experts == 0) return;

  const int active_grid = int(gridDim.x);
  const int bx = int(blockIdx.x);
  const uint64_t lower = (uint64_t(1) << lane) - 1;
  const uint32_t rd_off_swiz = lds_base + uint32_t(r * 64 + ((g ^ ((r >> 1) & 3)) * 16));
  const uint32_t rd_off_lin = lds_base + uint32_t((r * 4 + g) * 16);

  // Pure-cold regime (!any_hot): run full BN=256 waves, and decompose any small
  // wave tail (1..60 BN=256 tasks, including bs=1) 1-to-8 into BN=32 Split-K4.
  if (!any_hot) {
    int cold_cum_w[4];
    int acc_c = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      acc_c += __popcll(cold_masks[w]);
      cold_cum_w[w] = acc_c;
    }
    const int total_cold_tasks = total_cold_experts * nblocks;
    const int rem_tasks = total_cold_tasks % active_grid;
    const bool split_tail = (k >= 2048) && (rem_tasks > 0) && (rem_tasks <= 60);
    const int bulk_cold_tasks = split_tail ? (total_cold_tasks - rem_tasks) : total_cold_tasks;

    for (int ctask = bx; ctask < bulk_cold_tasks; ctask += active_grid) {
      const int tile = ctask / nblocks;
      int w_idx = 0;
      int prev_c = 0;
      if (tile >= cold_cum_w[0]) {
        if (tile < cold_cum_w[1]) { w_idx = 1; prev_c = cold_cum_w[0]; }
        else if (tile < cold_cum_w[2]) { w_idx = 2; prev_c = cold_cum_w[1]; }
        else { w_idx = 3; prev_c = cold_cum_w[2]; }
      }
      const uint64_t cm = cold_masks[w_idx];
      const int rem = tile - prev_c;
      const int pos = __popcll(cm & lower);
      const uint64_t hit = __ballot(pos == rem && ((cm >> lane) & 1ULL));
      const int expert = w_idx * 64 + (__ffsll(static_cast<unsigned long long>(hit)) - 1);
      const int m_valid = __builtin_amdgcn_readfirstlane(live_lds[expert]);
      const int col = (ctask - tile * nblocks) * 256;
      const int64_t row_base = int64_t(expert) * capacity;

      masked_hybrid_tile_bk128<Out, 1>(
          input, weight, token_scale, channel_scale, output,
          expert, row_base, m_valid, col, n, k, n32, chunks,
          tid, wave, lane, r, g, lds_base, mask_hi, b_k4_stride, rd_off_swiz, rd_off_lin);
    }

    if (split_tail) {
      const int rem_sk_tasks = rem_tasks * 8;
      N32Word* __restrict__ red_lds = reinterpret_cast<N32Word*>(smem);

      for (int stask = bx; stask < rem_sk_tasks; stask += active_grid) {
        const int ctask = bulk_cold_tasks + (stask >> 3);
        const int tile = ctask / nblocks;
        const int nt = (ctask - tile * nblocks) * 8 + (stask & 7);
        int w_idx = 0;
        int prev_c = 0;
        if (tile >= cold_cum_w[0]) {
          if (tile < cold_cum_w[1]) { w_idx = 1; prev_c = cold_cum_w[0]; }
          else if (tile < cold_cum_w[2]) { w_idx = 2; prev_c = cold_cum_w[1]; }
          else { w_idx = 3; prev_c = cold_cum_w[2]; }
        }
        const uint64_t cm = cold_masks[w_idx];
        const int rem = tile - prev_c;
        const int pos = __popcll(cm & lower);
        const uint64_t hit = __ballot(pos == rem && ((cm >> lane) & 1ULL));
        const int expert = w_idx * 64 + (__ffsll(static_cast<unsigned long long>(hit)) - 1);
        const int live = __builtin_amdgcn_readfirstlane(live_lds[expert]);

        auto wb = n32_resource(weight + int64_t(expert) * n32 * chunks * 64, false);
        const int64_t first = int64_t(expert) * capacity;
        const N32Word* act = reinterpret_cast<const N32Word*>(input + (first + min(r, live - 1)) * int64_t(k));
        I32x4 acc[2] = {};
        int base = 0;
        constexpr int Splits = 4, Batch = 4;
#pragma clang loop unroll(disable)
        for (; base + Splits * Batch <= chunks; base += Splits * Batch) {
          N32Word wv[Batch];
          N32Word xv[Batch];
#pragma unroll
          for (int j = 0; j < Batch; ++j) {
            const int h = base + j * Splits + wave;
            wv[j] = n32_weight(wb, lane * 16, weight_tile_offset(h, nt, n32) * 1024);
            xv[j] = act[h * 4 + g];
          }
          wait_n32_loads<0>();
#pragma unroll
          for (int j = 0; j < Batch; ++j) {
            n32_dot(xv[j], wv[j], acc);
          }
        }
#pragma clang loop unroll(disable)
        for (; base < chunks; base += Splits) {
          const int h = base + wave;
          if (h < chunks) {
            N32Word w0 = n32_weight(wb, lane * 16, weight_tile_offset(h, nt, n32) * 1024);
            N32Word x0 = act[h * 4 + g];
            wait_n32_loads<0>();
            n32_dot(x0, w0, acc);
          }
        }

        if (wave && r < live) {
#pragma unroll
          for (int p = 0; p < 2; ++p) {
            red_lds[((wave - 1) * 2 + p) * 64 + g * 16 + r] = __builtin_bit_cast(N32Word, acc[p]);
          }
        }
        __syncthreads();
        if (!wave && r < live) {
#pragma unroll
          for (int q = 1; q < Splits; ++q) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
              acc[p] += __builtin_bit_cast(I32x4, red_lds[((q - 1) * 2 + p) * 64 + g * 16 + r]);
            }
          }
          const int col = nt * 32 + g * 8;
          const float sx = token_scale[first + r] * 0.0625f;
          const float* sb_e = channel_scale + int64_t(expert) * n + col;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
              float y = float(acc[p][j]) * sx * sb_e[2 * j + p];
              if constexpr (std::is_same_v<Out, __half>) asm("" : "+v"(y));
              output[(first + r) * n + col + 2 * j + p] = static_cast<Out>(y);
            }
          }
        }
        if (stask + active_grid < rem_sk_tasks) {
          __syncthreads();
        }
      }
    }
    return;
  }

  int total_hot_tasks = 0;

  // Phase 1: Hot experts (live > 16) run 100% branch-free BM=32 BK=128.
  {
    int hot_cum_w[4];
    int base_tiles = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int lv = live_lds[w * 64 + lane];
      int t_cnt = (lv > 16) ? ((lv + 31) >> 5) : 0;
#pragma unroll
      for (int shift = 1; shift < 64; shift <<= 1) {
        const int other = __shfl_up(t_cnt, shift, 64);
        if (lane >= shift) t_cnt += other;
      }
      if (wave == 0) {
        hot_prefix_lds[w * 64 + lane] = base_tiles + t_cnt;
      }
      base_tiles += __builtin_amdgcn_readfirstlane(__shfl(t_cnt, 63, 64));
      hot_cum_w[w] = base_tiles;
    }
    __syncthreads();
    total_hot_tasks = base_tiles * nblocks;

    for (int task = bx; task < total_hot_tasks; task += active_grid) {
      const int tile = task / nblocks;
      int w_idx = 0;
      if (tile >= hot_cum_w[0]) {
        if (tile < hot_cum_w[1]) w_idx = 1;
        else if (tile < hot_cum_w[2]) w_idx = 2;
        else w_idx = 3;
      }
      const int pfx = hot_prefix_lds[w_idx * 64 + lane];
      const uint64_t mask = __ballot(pfx > tile);
      const int idx = __ffsll(static_cast<unsigned long long>(mask)) - 1;
      const int expert = w_idx * 64 + idx;
      const int live = __builtin_amdgcn_readfirstlane(live_lds[expert]);
      const int first_tile = __builtin_amdgcn_readfirstlane(hot_prefix_lds[expert]) - ((live + 31) >> 5);
      const int m = __builtin_amdgcn_readfirstlane((tile - first_tile) * 32);
      const int m_valid = __builtin_amdgcn_readfirstlane(min(32, live - m));
      const int col = (task - tile * nblocks) * 256;
      const int64_t row_base = int64_t(expert) * capacity + m;

      masked_hybrid_tile_bk128<Out, 2>(
          input, weight, token_scale, channel_scale, output,
          expert, row_base, m_valid, col, n, k, n32, chunks,
          tid, wave, lane, r, g, lds_base, mask_hi, b_k4_stride, rd_off_swiz, rd_off_lin);
    }
  }

  // Phase 2: Cold experts (1 <= live <= 16) run 100% branch-free BM=16 BK=128
  // via zero-bubble persistent work-continuation across all CTAs.
  if (total_cold_experts > 0) {
    int cold_cum_w[4];
    int acc_c = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      acc_c += __popcll(cold_masks[w]);
      cold_cum_w[w] = acc_c;
    }
    const int total_cold_tasks = total_cold_experts * nblocks;
    const int first_cold = (bx >= total_hot_tasks)
        ? (bx - total_hot_tasks)
        : (bx + ((total_hot_tasks - bx + active_grid - 1) / active_grid) * active_grid - total_hot_tasks);

    for (int ctask = first_cold; ctask < total_cold_tasks; ctask += active_grid) {
      const int tile = ctask / nblocks;
      int w_idx = 0;
      int prev_c = 0;
      if (tile >= cold_cum_w[0]) {
        if (tile < cold_cum_w[1]) { w_idx = 1; prev_c = cold_cum_w[0]; }
        else if (tile < cold_cum_w[2]) { w_idx = 2; prev_c = cold_cum_w[1]; }
        else { w_idx = 3; prev_c = cold_cum_w[2]; }
      }
      const uint64_t cm = cold_masks[w_idx];
      const int rem = tile - prev_c;
      const int pos = __popcll(cm & lower);
      const uint64_t hit = __ballot(pos == rem && ((cm >> lane) & 1ULL));
      const int expert = w_idx * 64 + (__ffsll(static_cast<unsigned long long>(hit)) - 1);
      const int m_valid = __builtin_amdgcn_readfirstlane(live_lds[expert]);
      const int col = (ctask - tile * nblocks) * 256;
      const int64_t row_base = int64_t(expert) * capacity;

      masked_hybrid_tile_bk128<Out, 1>(
          input, weight, token_scale, channel_scale, output,
          expert, row_base, m_valid, col, n, k, n32, chunks,
          tid, wave, lane, r, g, lds_base, mask_hi, b_k4_stride, rd_off_swiz, rd_off_lin);
    }
  }
#elif defined(__HIP_DEVICE_COMPILE__)
  __builtin_trap();
#endif
}

// Persistent slider entrypoints (0 stack spills)
template <typename Out, typename Count, int LAY_MODE>
__global__ __launch_bounds__(256, 6)
void kernel_slider_bm16_n32(
    const int8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  decode_run_bk128<Out, Count, 1, LAY_MODE, 2>(a, b, sa, sb, c, layout, rows_or_cap, experts, n, k, smem);
}

template <typename Out, typename Count, int LAY_MODE>
__global__ __launch_bounds__(256, 8)
void kernel_slider_bm16_bn128_n32(
    const int8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  decode_run_bk128<Out, Count, 1, LAY_MODE, 1>(a, b, sa, sb, c, layout, rows_or_cap, experts, n, k, smem);
}

template <typename Out, typename Count, int LAY_MODE>
__global__ __launch_bounds__(256, 4)
void kernel_slider_bm32_n32(
    const int8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  decode_run_bk128<Out, Count, 2, LAY_MODE>(a, b, sa, sb, c, layout, rows_or_cap, experts, n, k, smem);
}

template <typename Out, typename Count, uint32_t B_FLAGS, int LAY_MODE>
__global__ __launch_bounds__(256, 4)
void kernel_slider_bm64_8kb_n32(
    const int8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  decode_run_m4_bk64<Out, Count, B_FLAGS, LAY_MODE>(a, b, sa, sb, c, layout, rows_or_cap, experts, n, k, smem);
}

template <typename Out, typename Count, int GROUP_N, uint32_t B_FLAGS, int LAY_MODE>
__global__ __launch_bounds__(256, 4)
void kernel_slider_bm64_16kb_n32(
    const int8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  const int n_blocks = (n + 255) >> 8;
  for (int task = int(blockIdx.x); ; task += int(gridDim.x)) {
    int expert, m_start, m_valid, bx, total_tasks;
    resolve_task_swizzled<Count, 64, 6, LAY_MODE>(
        layout, rows_or_cap, experts, n_blocks, GROUP_N, task, expert, m_start, m_valid, bx, total_tasks);
    if (expert < 0) break;
    compute_bm128_n32<Out, 4, 4, B_FLAGS>(a, b, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem);
    prefill_sync_cta();
  }
}

// Persistent BM=128 slider with MIN_BLK=3 for N_WAVES=4 (zero stack spill!) and MIN_BLK=2 for N_WAVES=8
template <typename Out, typename Count, int N_WAVES, int GROUP_N, uint32_t B_FLAGS, int LAY_MODE>
__global__ __launch_bounds__(N_WAVES * 64, N_WAVES == 8 ? 2 : 3)
void kernel_slider_bm128_n32(
    const int8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  constexpr int BN = N_WAVES * 64;
  const int n_blocks = (n + BN - 1) / BN;
  for (int task = int(blockIdx.x); ; task += int(gridDim.x)) {
    int expert, m_start, m_valid, bx, total_tasks;
    resolve_task_swizzled<Count, 128, 7, LAY_MODE>(
        layout, rows_or_cap, experts, n_blocks, GROUP_N, task, expert, m_start, m_valid, bx, total_tasks);
    if (expert < 0) break;
    compute_bm128_n32<Out, N_WAVES, 8, B_FLAGS>(a, b, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem);
    prefill_sync_cta();
  }
}

// Adaptive on-device slider (HIP-Graph safe under overallocated capacity/rows)
template <typename Out, typename Count, int LAY_MODE>
__global__ __launch_bounds__(256, 3)
void kernel_slider_adapt_n32(
    const int8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  const int mx = slider_max_live<Count, LAY_MODE>(layout, rows_or_cap, experts);
  if (mx <= 0) return;
  if (mx <= 16) {
    decode_run_bk128<Out, Count, 1, LAY_MODE>(a, b, sa, sb, c, layout, rows_or_cap, experts, n, k, smem);
  } else if (mx <= 32) {
    decode_run_bk128<Out, Count, 2, LAY_MODE>(a, b, sa, sb, c, layout, rows_or_cap, experts, n, k, smem);
  } else if (mx <= 64) {
    decode_run_m4_bk64<Out, Count, 0x00800000u, LAY_MODE>(a, b, sa, sb, c, layout, rows_or_cap, experts, n, k, smem);
  } else {
    const int n_blocks = (n + 255) >> 8;
    for (int task = int(blockIdx.x); ; task += int(gridDim.x)) {
      int expert, m_start, m_valid, bx, total_tasks;
      resolve_task_swizzled<Count, 128, 7, LAY_MODE>(
          layout, rows_or_cap, experts, n_blocks, 0, task, expert, m_start, m_valid, bx, total_tasks);
      if (expert < 0) break;
      compute_bm128_n32<Out, 4, 8, 0x0u>(a, b, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem);
      prefill_sync_cta();
    }
  }
}

// ============================================================================
// Indexed Mode (mode == 3) LDS Double-Buffered Persistent Sliding-Tile Kernel
// Supports block_rows in {16, 32, 64, 128} and k % 256 == 0
// ============================================================================

// ============================================================================
// Small-M Dense In-CTA Split-K=4 Kernel (BM=16/32/64, BN=32, 4 Waves Split K)
// Saturates all 80/64 CUs for M <= 64 with zero workspace & bit-exact INT32 sum.
// ============================================================================
template <typename Out, int M_TILES>
__global__ __launch_bounds__(256, 4)
void kernel_dense_splitk4_n32(
    const int8_t* __restrict__ input, const N32Word* __restrict__ weight,
    const float* __restrict__ token_scale, const float* __restrict__ channel_scale,
    Out* __restrict__ output, int rows, int n, int k) {
#if defined(__gfx936__) || defined(__gfx938__)
  constexpr int Splits = 4;
  constexpr int BM = M_TILES * 16;
  const int nt = int(blockIdx.x);
  const int m_base = int(blockIdx.y) * BM;
  const int m_valid = min(BM, rows - m_base);
  if (m_valid <= 0) return;

  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
  const int lane = threadIdx.x & 63;
  const int r = lane & 15;
  const int g = lane >> 4;
  const int chunks = k >> 6;
  const int n32 = n >> 5;
  extern __shared__ N32Word red_lds[];

  N32Word wb = n32_resource(weight, false);
  const N32Word* act_ptrs[M_TILES];
#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
    const int rc = min(mi * 16 + r, m_valid - 1);
    act_ptrs[mi] = reinterpret_cast<const N32Word*>(input + int64_t(m_base + rc) * k) + g;
  }

  I32x4 acc[M_TILES][2];
#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
    acc[mi][0] = I32x4{0, 0, 0, 0};
    acc[mi][1] = I32x4{0, 0, 0, 0};
  }

  constexpr int Batch = (M_TILES <= 2) ? 4 : 2;
  const int step = Splits * Batch;
  int base = 0;
#pragma clang loop unroll(disable)
  for (; base + step <= chunks; base += step) {
    N32Word wv[Batch];
    N32Word xv[Batch][M_TILES];
#pragma unroll
    for (int j = 0; j < Batch; ++j) {
      const int h = base + j * Splits + wave;
      wv[j] = n32_weight(wb, lane * 16, weight_tile_offset(h, nt, n32) * 1024);
#pragma unroll
      for (int mi = 0; mi < M_TILES; ++mi) {
        xv[j][mi] = act_ptrs[mi][h * 4];
      }
    }
    wait_n32_loads<0>();
#pragma unroll
    for (int j = 0; j < Batch; ++j) {
#pragma unroll
      for (int mi = 0; mi < M_TILES; ++mi) {
        n32_dot(xv[j][mi], wv[j], acc[mi]);
      }
    }
  }
  for (; base < chunks; base += Splits) {
    const int h = base + wave;
    if (h >= chunks) break;
    N32Word wv = n32_weight(wb, lane * 16, weight_tile_offset(h, nt, n32) * 1024);
    N32Word xv[M_TILES];
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      xv[mi] = act_ptrs[mi][h * 4];
    }
    wait_n32_loads<0>();
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      n32_dot(xv[mi], wv, acc[mi]);
    }
  }

  const int col = nt * 32 + g * 8;
  float bs[8];
  if (wave == 0) {
#pragma unroll
    for (int j = 0; j < 8; ++j) bs[j] = channel_scale[col + j];
  }
  const bool aligned_out = (reinterpret_cast<uintptr_t>(output) & 15) == 0;

#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
    if (wave > 0) {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        red_lds[((wave - 1) * 2 + p) * 64 + g * 16 + r] = __builtin_bit_cast(N32Word, acc[mi][p]);
      }
    }
    __syncthreads();
    if (wave == 0 && (mi * 16 + r) < m_valid) {
#pragma unroll
      for (int q = 0; q < Splits - 1; ++q) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          acc[mi][p] += __builtin_bit_cast(I32x4, red_lds[(q * 2 + p) * 64 + g * 16 + r]);
        }
      }
      const int64_t dst_row = int64_t(m_base) + mi * 16 + r;
      const float sx = token_scale[dst_row] * 0.0625f;
      union OutVec { U16x8 v16; uint32_t u32[4]; } out_v;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float v0 = float(acc[mi][0][j]) * sx * bs[2 * j + 0];
        float v1 = float(acc[mi][1][j]) * sx * bs[2 * j + 1];
        out_v.u32[j] = pack_out_pair_n32<Out>(v0, v1);
      }
      Out* dst = output + dst_row * n + col;
      if (aligned_out) {
        *reinterpret_cast<U16x8*>(dst) = out_v.v16;
      } else {
        const Out* elems = reinterpret_cast<const Out*>(&out_v);
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = elems[j];
      }
    }
    if constexpr (M_TILES > 1) {
      if (mi + 1 < M_TILES) __syncthreads();
    }
  }
#elif defined(__HIP_DEVICE_COMPILE__)
  __builtin_trap();
#endif
}

template <int M_TILES, int CUR, bool FIRST>
__device__ __forceinline__ void indexed_k_step_vec(
    int s, int stages, uint32_t next_b_off,
    uint32_t lds_base, uint8_t* smem, int row, int cg, int tid, int r0, int r1,
    const N32Word* a0_vec, const N32Word* a1_vec,
    uint32_t b_lane, N32Word br, uint32_t mask_hi,
    PrefillReg16 (&a_reg)[M_TILES], N32Word (&cur_b)[2], N32Word (&nxt_b)[2],
    I32x4 (&acc)[M_TILES][4]) {
  constexpr int NXT = CUR ^ 1;
  constexpr int BM = M_TILES * 16;

  prefill_read_a_lds<M_TILES, CUR>(a_reg, lds_base, row, cg);
  asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(cur_b[0]), "+v"(cur_b[1]) :: "memory");
  __builtin_amdgcn_sched_barrier(0);

  N32Word a_ldg0{0, 0, 0, 0};
  N32Word a_ldg1{0, 0, 0, 0};
  if (s + 1 < stages) {
    const int k_vec_off = (s + 1) * 4;
    if (r0 < BM) a_ldg0 = a0_vec[k_vec_off];
    if constexpr (M_TILES > 4) {
      if (r1 < BM) a_ldg1 = a1_vec[k_vec_off];
    }
    prefill_load_b_pair(nxt_b, b_lane, br, next_b_off);
  }

  asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);

  I32x2 bd[4];
  prefill_decode_b(cur_b[0], mask_hi, bd);
  prefill_mma_half<M_TILES, 0, 0, FIRST>(a_reg, bd, acc);
  prefill_mma_half<M_TILES, 0, 1, FIRST>(a_reg, bd, acc);
  prefill_decode_b(cur_b[1], mask_hi, bd);
  prefill_mma_half<M_TILES, 1, 0, FIRST>(a_reg, bd, acc);
  prefill_mma_half<M_TILES, 1, 1, FIRST>(a_reg, bd, acc);

  if (s + 1 < stages) {
    asm volatile("s_waitcnt vmcnt(2)\n" ::: "memory");
    uint8_t* stage_smem = smem + NXT * 8192;
    if (r0 < BM) *reinterpret_cast<N32Word*>(stage_smem + tid * 16) = a_ldg0;
    if constexpr (M_TILES > 4) {
      if (r1 < BM) *reinterpret_cast<N32Word*>(stage_smem + (tid + 256) * 16) = a_ldg1;
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
    prefill_sync_cta();
  }
}

template <typename Out, int M_TILES, uint32_t B_FLAGS>
__device__ __forceinline__ void compute_indexed_tile_n32(
    const int8_t* __restrict__ a_ptr, const N32Word* __restrict__ b_ptr,
    const float* __restrict__ sa_ptr, const float* __restrict__ sb_ptr,
    Out* __restrict__ c_ptr, const int* __restrict__ sorted,
    int rows, int experts, int n, int k, int top_k,
    int expert, int first, int live, int bx, uint8_t* smem) {
  constexpr int BM = M_TILES * 16;
  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int row = lane & 15;
  const int cg = lane >> 4;
  const uint32_t lds_base = uint32_t(reinterpret_cast<uintptr_t>(smem));
  const int stages = k >> 6;
  const int n32 = n >> 5;
  const int64_t row_limit = int64_t(rows) * top_k;

  const int r0 = tid >> 2;
  const int r1 = r0 + 64;
  const int cg_swiz0 = (tid & 3) ^ ((r0 >> 1) & 3);
  const int cg_swiz1 = (tid & 3) ^ ((r1 >> 1) & 3);

  auto resolve_in_row = [&](int rr) -> int64_t {
    if (rr >= live) return 0;
    int dst = sorted[first + rr];
    if (dst < 0 || int64_t(dst) >= row_limit) return 0;
    return int64_t(dst / top_k);
  };
  const int64_t safe_r0 = (r0 < BM) ? resolve_in_row(r0) : 0;
  const int64_t safe_r1 = (M_TILES > 4 && r1 < BM) ? resolve_in_row(r1) : 0;

  N32Word br = prefill_rsrc_b<B_FLAGS>(b_ptr + int64_t(expert) * stages * n32 * 64);
  const uint32_t b_lane = uint32_t(lane * 16);
  const uint32_t mask_hi = uint32_t(__builtin_amdgcn_readfirstlane(0xf0f0f0f0u));
  const int n_tile_base = bx * 8 + wave * 2;
  const uint32_t b_n_base = uint32_t(__builtin_amdgcn_readfirstlane(
      uint32_t(((n_tile_base >> 4) * 64 + (n_tile_base & 15)) * 1024)));
  const uint32_t b_k4_stride = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t((n32 << 2) * 1024)));

  I32x4 acc[M_TILES][4];
  PrefillReg16 a_reg[M_TILES];

  const int64_t a_bytes = int64_t(rows) * int64_t(k);
  if (a_bytes > 0 && a_bytes < (1LL << 31)) {
    // Fast path: Direct Global-to-LDS DMA (buffer_load_dwordx4 ... offen lds),
    // zero staging VGPRs and full 2-stage VMEM/MMAC overlap via prefill_k_step.
    N32Word ar = prefill_rsrc_c(a_ptr, uint32_t(a_bytes));
    const uint32_t av0 = uint32_t(safe_r0 * k + cg_swiz0 * 16);
    const uint32_t av1 = uint32_t(safe_r1 * k + cg_swiz1 * 16);
    N32Word packed[2][2];

    // Stage 0 preload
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
    prefill_load_b_pair(packed[0], b_lane, br, b_n_base);
    asm volatile("s_waitcnt vmcnt(2)\n" ::: "memory");
    prefill_sync_cta();

    uint32_t k4_base = b_n_base;
    prefill_k_step<4, M_TILES, 0, true>(0, stages, k4_base + 16384u, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc);
    prefill_k_step<4, M_TILES, 1, false>(1, stages, k4_base + 32768u, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc);
    prefill_k_step<4, M_TILES, 0, false>(2, stages, k4_base + 49152u, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc);
    k4_base += b_k4_stride;
    prefill_k_step<4, M_TILES, 1, false>(3, stages, k4_base, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc);

#pragma unroll 1
    for (int s = 4; s < stages; s += 4) {
      prefill_k_step<4, M_TILES, 0, false>(s + 0, stages, k4_base + 16384u, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc);
      prefill_k_step<4, M_TILES, 1, false>(s + 1, stages, k4_base + 32768u, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc);
      prefill_k_step<4, M_TILES, 0, false>(s + 2, stages, k4_base + 49152u, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc);
      k4_base += b_k4_stride;
      prefill_k_step<4, M_TILES, 1, false>(s + 3, stages, k4_base, lds_base, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc);
    }
  } else {
    // 64-bit pointer fallback for >= 2 GiB activation tensors using aligned 16B N32Word loads.
    const N32Word* a0_vec = reinterpret_cast<const N32Word*>(a_ptr + safe_r0 * k + cg_swiz0 * 16);
    const N32Word* a1_vec = reinterpret_cast<const N32Word*>(a_ptr + safe_r1 * k + cg_swiz1 * 16);
    N32Word b0[2], b1[2];

    {
      N32Word a0{0, 0, 0, 0}, a1{0, 0, 0, 0};
      if (r0 < BM) a0 = a0_vec[0];
      if constexpr (M_TILES > 4) {
        if (r1 < BM) a1 = a1_vec[0];
      }
      prefill_load_b_pair(b0, b_lane, br, b_n_base);
      if (r0 < BM) *reinterpret_cast<N32Word*>(smem + tid * 16) = a0;
      if constexpr (M_TILES > 4) {
        if (r1 < BM) *reinterpret_cast<N32Word*>(smem + (tid + 256) * 16) = a1;
      }
      asm volatile("s_waitcnt lgkmcnt(0) vmcnt(0)\n" ::: "memory");
      prefill_sync_cta();
    }

    uint32_t k4_base = b_n_base;
    indexed_k_step_vec<M_TILES, 0, true>(0, stages, k4_base + 16384u, lds_base, smem, row, cg, tid, r0, r1, a0_vec, a1_vec, b_lane, br, mask_hi, a_reg, b0, b1, acc);
    indexed_k_step_vec<M_TILES, 1, false>(1, stages, k4_base + 32768u, lds_base, smem, row, cg, tid, r0, r1, a0_vec, a1_vec, b_lane, br, mask_hi, a_reg, b1, b0, acc);
    indexed_k_step_vec<M_TILES, 0, false>(2, stages, k4_base + 49152u, lds_base, smem, row, cg, tid, r0, r1, a0_vec, a1_vec, b_lane, br, mask_hi, a_reg, b0, b1, acc);
    k4_base += b_k4_stride;
    indexed_k_step_vec<M_TILES, 1, false>(3, stages, k4_base, lds_base, smem, row, cg, tid, r0, r1, a0_vec, a1_vec, b_lane, br, mask_hi, a_reg, b1, b0, acc);

#pragma unroll 1
    for (int s = 4; s < stages; s += 4) {
      indexed_k_step_vec<M_TILES, 0, false>(s + 0, stages, k4_base + 16384u, lds_base, smem, row, cg, tid, r0, r1, a0_vec, a1_vec, b_lane, br, mask_hi, a_reg, b0, b1, acc);
      indexed_k_step_vec<M_TILES, 1, false>(s + 1, stages, k4_base + 32768u, lds_base, smem, row, cg, tid, r0, r1, a0_vec, a1_vec, b_lane, br, mask_hi, a_reg, b1, b0, acc);
      indexed_k_step_vec<M_TILES, 0, false>(s + 2, stages, k4_base + 49152u, lds_base, smem, row, cg, tid, r0, r1, a0_vec, a1_vec, b_lane, br, mask_hi, a_reg, b0, b1, acc);
      k4_base += b_k4_stride;
      indexed_k_step_vec<M_TILES, 1, false>(s + 3, stages, k4_base, lds_base, smem, row, cg, tid, r0, r1, a0_vec, a1_vec, b_lane, br, mask_hi, a_reg, b1, b0, acc);
    }
  }

  const int col_base = bx * 256 + wave * 64;
  if (col_base < n) {
    const float* sb_e = sb_ptr + int64_t(expert) * n + col_base;
    float bs[2][8];
#pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
      const int c = nh * 32 + cg * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) bs[nh][i] = sb_e[c + i];
    }
    const bool aligned_out = (reinterpret_cast<uintptr_t>(c_ptr) & 15) == 0;
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      const int r_local = mi * 16 + row;
      if (r_local < live) {
        const int dst_row = sorted[first + r_local];
        if (dst_row >= 0 && int64_t(dst_row) < row_limit) {
          const float as = sa_ptr[dst_row / top_k] * 0.0625f;
#pragma unroll
          for (int nh = 0; nh < 2; ++nh) {
            const int c = col_base + nh * 32 + cg * 8;
            union OutVec { U16x8 v16; uint32_t u32[4]; } out_v;
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
              float v0 = float(acc[mi][nh * 2 + 0][rr]) * as * bs[nh][2 * rr + 0];
              float v1 = float(acc[mi][nh * 2 + 1][rr]) * as * bs[nh][2 * rr + 1];
              out_v.u32[rr] = pack_out_pair_n32<Out>(v0, v1);
            }
            Out* dst = c_ptr + int64_t(dst_row) * n + c;
            if (aligned_out) {
              *reinterpret_cast<U16x8*>(dst) = out_v.v16;
            } else {
              const Out* elems = reinterpret_cast<const Out*>(&out_v);
#pragma unroll
              for (int i = 0; i < 8; ++i) dst[i] = elems[i];
            }
          }
        }
      }
    }
  }
}

template <typename Out, int M_TILES, uint32_t B_FLAGS>
__global__ __launch_bounds__(256, 3)
void kernel_indexed_slider_n32(
    const int8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const int* __restrict__ sorted,
    const int* __restrict__ ids, const int* __restrict__ padded,
    int rows, int experts, int n, int k, int top_k, int block_rows, int sorted_capacity,
    int num_blocks) {
  extern __shared__ uint8_t smem[];
  const int n_blocks = (n + 255) >> 8;
  const int max_active = min(*padded, sorted_capacity);
  const int total_tasks = num_blocks * n_blocks;
  const int gn = (n_blocks >= 4) ? 2 : 1;
  const int lane = threadIdx.x & 63;
  const int64_t row_limit = int64_t(rows) * top_k;

  for (int task = int(blockIdx.x); task < total_tasks; task += int(gridDim.x)) {
    // 2D L2 group swizzling over (rb, bx): keeps consecutive route-blocks of the
    // same expert sharing the same 512-column weight strip in the 8 MB L2 cache.
    int rb, bx;
    if (gn > 1) {
      const int strip_tasks = num_blocks * gn;
      const int strip = task / strip_tasks;
      const int rem = task - strip * strip_tasks;
      const int bx_base = strip * gn;
      const int strip_w = min(gn, n_blocks - bx_base);
      rb = rem / strip_w;
      bx = bx_base + (rem - rb * strip_w);
    } else {
      rb = task / n_blocks;
      bx = task - rb * n_blocks;
    }

    const int first = rb * block_rows;
    const int live = min(block_rows, max_active - first);
    if (live > 0) {
      const int e = ids[rb];
      if (e >= 0 && e < experts) {
        // Dynamically trim trailing sentinel padding inside this route-block.
        int eff_live = live;
        if constexpr (M_TILES > 1) {
          bool v0 = (lane < live);
          if (v0) {
            int d = sorted[first + lane];
            v0 = (d >= 0 && int64_t(d) < row_limit);
          }
          uint64_t m0 = __ballot(v0);
          uint64_t m1 = 0ULL;
          if constexpr (M_TILES > 4) {
            bool v1 = ((lane + 64) < live);
            if (v1) {
              int d = sorted[first + lane + 64];
              v1 = (d >= 0 && int64_t(d) < row_limit);
            }
            m1 = __ballot(v1);
          }
          if (m1 != 0ULL) {
            eff_live = 64 + (64 - __clzll(m1));
          } else if (m0 != 0ULL) {
            eff_live = 64 - __clzll(m0);
          } else {
            eff_live = 0;
          }
        }
        if (eff_live > 0) {
          if constexpr (M_TILES == 8) {
            if (eff_live <= 16) {
              compute_indexed_tile_n32<Out, 1, B_FLAGS>(a, b, sa, sb, c, sorted, rows, experts, n, k, top_k, e, first, eff_live, bx, smem);
            } else if (eff_live <= 32) {
              compute_indexed_tile_n32<Out, 2, B_FLAGS>(a, b, sa, sb, c, sorted, rows, experts, n, k, top_k, e, first, eff_live, bx, smem);
            } else if (eff_live <= 64) {
              compute_indexed_tile_n32<Out, 4, B_FLAGS>(a, b, sa, sb, c, sorted, rows, experts, n, k, top_k, e, first, eff_live, bx, smem);
            } else {
              compute_indexed_tile_n32<Out, 8, B_FLAGS>(a, b, sa, sb, c, sorted, rows, experts, n, k, top_k, e, first, eff_live, bx, smem);
            }
          } else if constexpr (M_TILES == 4) {
            if (eff_live <= 16) {
              compute_indexed_tile_n32<Out, 1, B_FLAGS>(a, b, sa, sb, c, sorted, rows, experts, n, k, top_k, e, first, eff_live, bx, smem);
            } else if (eff_live <= 32) {
              compute_indexed_tile_n32<Out, 2, B_FLAGS>(a, b, sa, sb, c, sorted, rows, experts, n, k, top_k, e, first, eff_live, bx, smem);
            } else {
              compute_indexed_tile_n32<Out, 4, B_FLAGS>(a, b, sa, sb, c, sorted, rows, experts, n, k, top_k, e, first, eff_live, bx, smem);
            }
          } else if constexpr (M_TILES == 2) {
            if (eff_live <= 16) {
              compute_indexed_tile_n32<Out, 1, B_FLAGS>(a, b, sa, sb, c, sorted, rows, experts, n, k, top_k, e, first, eff_live, bx, smem);
            } else {
              compute_indexed_tile_n32<Out, 2, B_FLAGS>(a, b, sa, sb, c, sorted, rows, experts, n, k, top_k, e, first, eff_live, bx, smem);
            }
          } else {
            compute_indexed_tile_n32<Out, 1, B_FLAGS>(a, b, sa, sb, c, sorted, rows, experts, n, k, top_k, e, first, eff_live, bx, smem);
          }
        }
      }
    }
    prefill_sync_cta();
  }
}


// ============================================================================
// 2D-Wave BM=256 x BN=256 x BK=64 Kernel (8 Waves = 2 M-Waves x 4 N-Waves)
// Each wave computes 128x64 (~191 VGPRs, 0 spill); 32 KB double-buffered A LDS.
// ============================================================================

template <int CUR, bool FIRST>
__device__ __forceinline__ void bm256_k_step(
    int s, int stages, uint32_t next_b_soff,
    uint32_t lds_base, uint32_t wave_lds_off, int wave, int row, int cg,
    uint32_t av0, uint32_t av1, N32Word ar,
    uint32_t b_lane, N32Word br, uint32_t mask_hi,
    PrefillReg16 (&a_reg)[8],
    N32Word (&packed)[2][2],
    I32x4 (&acc)[8][4]) {
  constexpr int NXT = CUR ^ 1;
  I32x2 bd[4];

  prefill_read_a_lds<8, 0>(a_reg, lds_base + uint32_t(CUR * 16384) + wave_lds_off, row, cg);
  N32Word* r = packed[CUR];
  asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(r[0]), "+v"(r[1]) :: "memory");
  __builtin_amdgcn_sched_barrier(0);

  if (s + 1 < stages) {
    const uint32_t soff_a = uint32_t((s + 1) * 64);
    const uint32_t buf_base = lds_base + uint32_t(((s + 1) & 1) * 16384);
    const uint32_t m0_0 = buf_base + uint32_t(wave * 1024);
    const uint32_t m0_1 = buf_base + uint32_t((wave + 8) * 1024);
    asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                 : : "v"(av0), "s"(m0_0), "s"(ar), "s"(soff_a) : "memory");
    asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                 : : "v"(av1), "s"(m0_1), "s"(ar), "s"(soff_a) : "memory");
    __builtin_amdgcn_sched_barrier(0);
    prefill_load_b_pair(packed[NXT], b_lane, br, next_b_soff);
  }

  prefill_decode_b(packed[CUR][0], mask_hi, bd);
  asm volatile("s_waitcnt lgkmcnt(4)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  prefill_mma_half<8, 0, 0, FIRST>(a_reg, bd, acc);
  asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
  prefill_mma_half<8, 0, 1, FIRST>(a_reg, bd, acc);

  prefill_decode_b(packed[CUR][1], mask_hi, bd);
  prefill_mma_half<8, 1, 0, FIRST>(a_reg, bd, acc);
  prefill_mma_half<8, 1, 1, FIRST>(a_reg, bd, acc);

  if (s + 1 < stages) {
    asm volatile("s_waitcnt vmcnt(2)\n" ::: "memory");
    prefill_sync_cta();
  }
}

template <typename Out, uint32_t B_FLAGS>
__device__ __forceinline__ void compute_bm256_2x4_n32(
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
  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int wave_m = __builtin_amdgcn_readfirstlane(wave >> 2);
  const int wave_n = __builtin_amdgcn_readfirstlane(wave & 3);
  const int row = lane & 15;
  const int cg = lane >> 4;
  const uint32_t lds_base = uint32_t(reinterpret_cast<uintptr_t>(smem));
  const uint32_t wave_lds_off = uint32_t(wave_m * 8192);

  const int safe_max_row = m_valid > 0 ? (m_valid - 1) : 0;
  N32Word ar = prefill_rsrc_a(a_ptr + int64_t(m_start) * k, k, uint32_t(m_valid) * uint32_t(k));
  const int r0 = tid >> 2;
  const int r1 = r0 + 128;
  const int cr0 = r0 < m_valid ? r0 : safe_max_row;
  const int cr1 = r1 < m_valid ? r1 : safe_max_row;
  const uint32_t av0 = uint32_t(cr0) * uint32_t(k) + uint32_t(((tid & 3) ^ ((r0 >> 1) & 3)) * 16);
  const uint32_t av1 = uint32_t(cr1) * uint32_t(k) + uint32_t(((tid & 3) ^ ((r1 >> 1) & 3)) * 16);

  const int n32 = n >> 5;
  const int stages = k >> 6;
  const N32Word* be = b_ptr + int64_t(expert) * stages * n32 * 64;
  N32Word br = prefill_rsrc_b<B_FLAGS>(be);
  const uint32_t b_lane = uint32_t(lane * 16);
  const uint32_t mask_hi = uint32_t(__builtin_amdgcn_readfirstlane(0xf0f0f0f0u));

  const int n_tile_base = bx * 8 + wave_n * 2;
  const uint32_t b_n_base_bytes = uint32_t(__builtin_amdgcn_readfirstlane(
      uint32_t(((n_tile_base >> 4) * 64 + (n_tile_base & 15)) * 1024)));
  const uint32_t b_k4_stride_bytes = uint32_t(__builtin_amdgcn_readfirstlane(uint32_t((n32 << 2) * 1024)));

  I32x4 acc[8][4];
  N32Word packed[2][2];
  PrefillReg16 a_reg[8];

  // Stage 0 preload (all 8 waves participate unconditionally)
  {
    const uint32_t m0_0 = lds_base + uint32_t(wave * 1024);
    const uint32_t m0_1 = lds_base + uint32_t((wave + 8) * 1024);
    asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, 0 offen lds\n"
                 : : "v"(av0), "s"(m0_0), "s"(ar) : "memory");
    asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, 0 offen lds\n"
                 : : "v"(av1), "s"(m0_1), "s"(ar) : "memory");
  }
  __builtin_amdgcn_sched_barrier(0);
  prefill_load_b_pair(packed[0], b_lane, br, b_n_base_bytes);
  asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
  prefill_sync_cta();

  uint32_t k4_base = b_n_base_bytes;
  bm256_k_step<0, true>(
      0, stages, k4_base + 16384u, lds_base, wave_lds_off, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc);
  bm256_k_step<1, false>(
      1, stages, k4_base + 32768u, lds_base, wave_lds_off, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc);
  bm256_k_step<0, false>(
      2, stages, k4_base + 49152u, lds_base, wave_lds_off, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc);
  k4_base += b_k4_stride_bytes;
  bm256_k_step<1, false>(
      3, stages, k4_base, lds_base, wave_lds_off, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc);

#pragma unroll 1
  for (int s = 4; s < stages; s += 4) {
    bm256_k_step<0, false>(
        s + 0, stages, k4_base + 16384u, lds_base, wave_lds_off, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc);
    bm256_k_step<1, false>(
        s + 1, stages, k4_base + 32768u, lds_base, wave_lds_off, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc);
    bm256_k_step<0, false>(
        s + 2, stages, k4_base + 49152u, lds_base, wave_lds_off, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc);
    k4_base += b_k4_stride_bytes;
    bm256_k_step<1, false>(
        s + 3, stages, k4_base, lds_base, wave_lds_off, wave, row, cg, av0, av1, ar, b_lane, br, mask_hi, a_reg, packed, acc);
  }

  const int m_wave_start = m_start + wave_m * 128;
  const int m_wave_valid = min(128, m_valid - wave_m * 128);
  const int col_base = bx * 256 + wave_n * 64;
  if (m_wave_valid <= 0 || col_base >= n) return;

  const float* sb_e = sb_ptr + int64_t(expert) * n + col_base;
  float bs[2][8];
#pragma unroll
  for (int nh = 0; nh < 2; ++nh) {
    const int c = nh * 32 + cg * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) bs[nh][i] = sb_e[c + i];
  }

  const uint64_t c_span = uint64_t(m_wave_valid) * uint64_t(n) * sizeof(Out);
  const bool use_buf = (c_span <= 0xffffffffull) && ((reinterpret_cast<uintptr_t>(c_ptr) & 15) == 0);
  N32Word cr = prefill_rsrc_c(c_ptr + int64_t(m_wave_start) * n, uint32_t(c_span));

#pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
    const int r_local = mi * 16 + row;
    if (r_local < m_wave_valid) {
      const float as = sa_ptr[int64_t(m_wave_start) + r_local] * 0.0625f;
#pragma unroll
      for (int nh = 0; nh < 2; ++nh) {
        const int c = col_base + nh * 32 + cg * 8;
        union OutVec { U16x8 v16; uint32_t u32[4]; } out_v;
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
          float v0 = float(acc[mi][nh * 2 + 0][rr]) * as * bs[nh][2 * rr + 0];
          float v1 = float(acc[mi][nh * 2 + 1][rr]) * as * bs[nh][2 * rr + 1];
          out_v.u32[rr] = pack_out_pair_n32<Out>(v0, v1);
        }
        if (use_buf) {
          const uint32_t voff = uint32_t((int64_t(r_local) * n + c) * sizeof(Out));
          asm volatile("buffer_store_dwordx4 %0, %1, %2, 0 offen\n"
                       : : "v"(out_v.v16), "v"(voff), "s"(cr) : "memory");
        } else {
          Out* dst = c_ptr + (int64_t(m_wave_start) + r_local) * n + c;
          const Out* elems = reinterpret_cast<const Out*>(&out_v);
#pragma unroll
          for (int i = 0; i < 8; ++i) dst[i] = elems[i];
        }
      }
    }
  }
}

template <typename Out, typename Count, int GROUP_N, uint32_t B_FLAGS, int LAY_MODE>
__global__ __launch_bounds__(512, 2)
void kernel_bm256_2x4_n32(
    const int8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  const int n_blocks = (n + 255) >> 8;
  int expert, m_start, m_valid, bx, total_tasks;
  resolve_task_swizzled<Count, 256, 8, LAY_MODE>(
      layout, rows_or_cap, experts, n_blocks, GROUP_N, int(blockIdx.x),
      expert, m_start, m_valid, bx, total_tasks);
  if (expert < 0) return;
  compute_bm256_2x4_n32<Out, B_FLAGS>(a, b, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem);
}

template <typename Out, typename Count, int GROUP_N, uint32_t B_FLAGS, int LAY_MODE>
__global__ __launch_bounds__(512, 2)
void kernel_slider_bm256_2x4_n32(
    const int8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  const int n_blocks = (n + 255) >> 8;
  for (int task = int(blockIdx.x); ; task += int(gridDim.x)) {
    int expert, m_start, m_valid, bx, total_tasks;
    resolve_task_swizzled<Count, 256, 8, LAY_MODE>(
        layout, rows_or_cap, experts, n_blocks, GROUP_N, task,
        expert, m_start, m_valid, bx, total_tasks);
    if (expert < 0) break;
    compute_bm256_2x4_n32<Out, B_FLAGS>(a, b, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem);
    prefill_sync_cta();
  }
}

// W4A8 dense decode and single-panel prefill. The packed nibbles are
// shifted into the high half of each byte, so all sums include a factor of 16.
// A uniform epilogue flag lets BF16 and FP16 share all VMEM and MMAC code.
__device__ __forceinline__ void store_dense_w4(
    I32x4 even, I32x4 odd, float token_scale, const float* sb, uint16_t* dst, bool fp16) {
  const float sx = token_scale * 0.0625f;
  N32Word packed;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float lo = float(even[j]) * sx * sb[2 * j];
    const float hi = float(odd[j]) * sx * sb[2 * j + 1];
    packed[j] = fp16 ? pack_out_pair_n32<half>(lo, hi) : pack_out_pair_n32<hip_bfloat16>(lo, hi);
  }
  if ((reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
    *reinterpret_cast<U16x8*>(dst) = __builtin_bit_cast(U16x8, packed);
  } else {
    __builtin_memcpy(dst, &packed, sizeof(packed));
  }
}

// INT32x4 vectors in [N32, split, parity, group, row] order. No padding along M.
__device__ __forceinline__ int64_t dense_partial_offset_w4(
    int nt, int splits, int split, int group, int rows, int row) {
  return ((int64_t(nt) * splits + split) * 8 + group) * rows + row;
}

template <bool MACRO_PANEL, int P>
__device__ __forceinline__ void load_dense_b_w4(
    N32Word (&bv)[P], N32Word br, int lane, int h, int nt, int n32) {
  const uint32_t offset = uint32_t(__builtin_amdgcn_readfirstlane(w4_tile_offset<MACRO_PANEL>(h, nt, n32))) * 1024u;
  if constexpr (P == 1) {
    bv[0] = n32_weight(br, lane * 16, offset);
  } else if constexpr (MACRO_PANEL) {
    // Even nt never straddles a 16-panel boundary.
    prefill_load_b_pair(bv, lane * 16, br, offset);
  } else {
    // Duplicate the last vector for an odd tail. Its stores are masked.
    prefill_load_b_pair<true>(bv, lane * 16, br, offset, nt + 1 < n32 ? 1024u : 0u);
  }
}

template <int T, int P>
__device__ __forceinline__ void mma_dense_w4(
    PrefillReg16 (&av)[T], N32Word (&bv)[P], I32x4 (&acc)[T][2 * P]) {
#pragma unroll
  for (int mi = 0; mi < T; ++mi) asm volatile("" : "+v"(av[mi].u4) :: "memory");
#pragma unroll
  for (int panel = 0; panel < P; ++panel) {
    asm volatile("" : "+v"(bv[panel]) :: "memory");
    I32x2 bd[4];
    prefill_decode_b(bv[panel], 0xf0f0f0f0u, bd);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int parity = 0; parity < 2; ++parity) {
        const int i = 2 * panel + parity;
#pragma unroll
        for (int mi = 0; mi < T; ++mi) {
          acc[mi][i] = mmac_i8(av[mi].half[half], bd[2 * parity + half], acc[mi][i]);
        }
      }
    }
  }
#pragma unroll
  for (int mi = 0; mi < T; ++mi) {
#pragma unroll
    for (int i = 0; i < 2 * P; ++i) asm volatile("" :: "v"(acc[mi][i]));
  }
}

template <bool MACRO_PANEL, int W, int T, int P>
__device__ __forceinline__ void accumulate_dense_w4(
    const uint32_t (&a_offsets)[T], N32Word ar, N32Word br, int nt, int n32,
    int lane, int h, int end, I32x4 (&acc)[T][2 * P]) {
  if (h >= end) return;
  auto load = [&](PrefillReg16 (&av)[T], N32Word (&bv)[P], int chunk) __attribute__((always_inline)) {
    load_dense_b_w4<MACRO_PANEL>(bv, br, lane, chunk, nt, n32);
#pragma unroll
    for (int mi = 0; mi < T; ++mi) {
      asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen"
                   : "=v"(av[mi].u4) : "v"(a_offsets[mi]), "s"(ar), "s"(uint32_t(chunk * 64)) : "memory");
    }
    __builtin_amdgcn_sched_barrier(0);
  };

  PrefillReg16 a0[T], a1[T];
  N32Word b0[P], b1[P];
  load(a0, b0, h);
  wait_n32_loads<0>();
#pragma clang loop unroll(disable)
  for (; h + 2 * W < end; h += 2 * W) {
    load(a1, b1, h + W);
    mma_dense_w4<T, P>(a0, b0, acc);
    wait_n32_loads<0>();
    load(a0, b0, h + 2 * W);
    mma_dense_w4<T, P>(a1, b1, acc);
    wait_n32_loads<0>();
  }
  if (h + W < end) {
    load(a1, b1, h + W);
    mma_dense_w4<T, P>(a0, b0, acc);
    wait_n32_loads<0>();
    mma_dense_w4<T, P>(a1, b1, acc);
  } else {
    mma_dense_w4<T, P>(a0, b0, acc);
  }
}

template <bool MACRO_PANEL, bool PARTIAL, int T, int P, int W>
__global__ __launch_bounds__(64 * W)
void dense_decode_w4_kernel(
    const int8_t* __restrict__ a, const N32Word* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    uint16_t* __restrict__ output, I32x4* __restrict__ partials,
    int rows, int n, int k, bool fp16) {
  using Acc = I32x4;
  static_assert(T >= 1 && T <= 4 && (P == 1 || P == 2));
  static_assert(W == 1 || W == 2 || W == 4 || W == 8);
  static_assert(!PARTIAL || P == 1);
  const int splits = PARTIAL ? int(gridDim.y) : 1;
  const int nt = int(blockIdx.x) * P;
  const int split = int(blockIdx.y);
  const int n32 = (n + 31) >> 5;
  const int chunks = k >> 6;
  const int begin = split * chunks / splits;
  const int end = (split + 1) * chunks / splits;
  const int wave = __builtin_amdgcn_readfirstlane(int(threadIdx.x) >> 6);
  const int lane = int(threadIdx.x) & 63;
  const int r = lane & 15;
  const int g = lane >> 4;
  const N32Word br = prefill_rsrc_b<0x00800000u>(b);
  const N32Word ar = prefill_rsrc_a(a, min(k & -k, 8192), uint32_t(rows) * k);
  uint32_t a_offsets[T];
#pragma unroll
  for (int mi = 0; mi < T; ++mi) {
    a_offsets[mi] = uint32_t(min(mi * 16 + r, rows - 1)) * k + g * 16;
  }

  Acc acc[T][2 * P] = {};
  accumulate_dense_w4<MACRO_PANEL, W, T, P>(a_offsets, ar, br, nt, n32, lane, begin + wave, end, acc);

  extern __shared__ N32Word dense_storage[];
  auto* dense_partials = reinterpret_cast<Acc*>(dense_storage);
  if constexpr (W > 1) {
#pragma unroll
    for (int mi = 0; mi < T; ++mi) {
      const int peer = (wave - mi) & (W - 1);
      if (peer != 0) {
        const int slot = mi * (W - 1) + peer - 1;
#pragma unroll
        for (int i = 0; i < 2 * P; ++i) {
          dense_partials[(slot * 2 * P + i) * 64 + lane] = acc[mi][i];
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int mi = 0; mi < T; ++mi) {
    const int row = mi * 16 + r;
    if (wave != mi % W || row >= rows) continue;
#pragma unroll
    for (int panel = 0; panel < P; ++panel) {
      const int col = (nt + panel) * 32 + g * 8;
      if (col >= n) continue;
      Acc even = acc[mi][2 * panel];
      Acc odd = acc[mi][2 * panel + 1];
      if constexpr (W > 1) {
#pragma unroll
        for (int q = 0; q < W - 1; ++q) {
          const int slot = mi * (W - 1) + q;
          const int base = (slot * 2 * P + 2 * panel) * 64 + lane;
          even += dense_partials[base];
          odd += dense_partials[base + 64];
        }
      }
      if constexpr (PARTIAL) {
        const int64_t offset = dense_partial_offset_w4(nt, splits, split, g, rows, row);
        partials[offset] = even;
        partials[offset + 4 * rows] = odd;
      } else {
        store_dense_w4(even, odd, sa[row], sb + col, output + int64_t(row) * n + col, fp16);
      }
    }
  }
}

// Four waves share a double-buffered A tile. Inactive N waves must still
// produce their rows of A and participate in every stage barrier.
template <bool MACRO_PANEL, bool PARTIAL, int T, int P, bool INDEXED = false>
__device__ __forceinline__ void compute_lds_w4(
    const int8_t* a, const N32Word* b, const float* sa, const float* sb, uint16_t* output,
    int rows, int n, int k, int bx, uint32_t lds0, bool fp16, I32x4* partials = nullptr,
    const int* sorted = nullptr, int source_rows = 0, int top_k = 1) {
  static_assert(T == 8 || (T >= 1 && T <= 4));
  static_assert(!PARTIAL || (P == 1 && !INDEXED));
  const uint32_t lds1 = lds0 + T * 1024u;
  const int tid = int(threadIdx.x);
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int lane = tid & 63;
  const int r = lane & 15;
  const int g = lane >> 4;
  const int nt = (bx * 4 + wave) * P;
  const int n32 = (n + 31) >> 5;
  const int splits = PARTIAL ? int(gridDim.y) : 1;
  const int split = PARTIAL ? int(blockIdx.y) : 0;
  const int chunks = k >> 6;
  const int begin = split * chunks / splits;
  const int end = (split + 1) * chunks / splits;
  const N32Word ar = INDEXED ? prefill_rsrc_c(a, uint32_t(source_rows) * k)
                             : prefill_rsrc_a(a, min(k & -k, 8192), uint32_t(rows) * k);
  const N32Word br = prefill_rsrc_b<0x00800000u>(b);
  const int producer_row = tid >> 2;
  const int producer_group = (tid & 3) ^ ((producer_row >> 1) & 3);
  auto a_offset = [&](int row) __attribute__((always_inline)) {
    int src = min(row, rows - 1);
    if constexpr (INDEXED) {
      const int dst = sorted[src];
      src = unsigned(dst) < unsigned(source_rows * top_k) ? dst / top_k : 0;
    }
    return uint32_t(src) * k + producer_group * 16;
  };
  const uint32_t av0 = a_offset(producer_row);
  const uint32_t av1 = T == 8 ? a_offset(producer_row + 64) : 0;
  I32x4 acc[T][2 * P] = {};

  auto mma = [&](uint32_t base, N32Word (&bv)[P]) __attribute__((always_inline)) {
    PrefillReg16 av[T];
    prefill_read_a_lds<T, 0>(av, base, r, g);
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    mma_dense_w4<T, P>(av, bv, acc);
  };
  auto stage = [&](int h, uint32_t next, N32Word (&dst)[P], uint32_t cur,
                   N32Word (&src)[P], bool first = false) __attribute__((always_inline)) {
    if (wave < T) {
      const uint32_t m0 = next + uint32_t(wave) * 1024u;
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                   : : "v"(av0), "s"(m0), "s"(ar), "s"(uint32_t(h * 64)) : "memory");
    }
    if constexpr (T == 8) {
      const uint32_t m0 = next + uint32_t(wave + 4) * 1024u;
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                   : : "v"(av1), "s"(m0), "s"(ar), "s"(uint32_t(h * 64)) : "memory");
    }
    if (nt < n32) {
      load_dense_b_w4<MACRO_PANEL>(dst, br, lane, h, nt, n32);
      if (!first) mma(cur, src);
      // Bind the loaded VGPRs to their wait before merging the tail paths.
      if constexpr (P == 2) {
        asm volatile("s_waitcnt vmcnt(0)" : "+v"(dst[0]), "+v"(dst[1]) :: "memory");
      } else {
        asm volatile("s_waitcnt vmcnt(0)" : "+v"(dst[0]) :: "memory");
      }
    } else {
      wait_n32_loads<0>();
    }
    __syncthreads();
  };

  if (begin < end) {
    N32Word b0[P] = {}, b1[P] = {};
    int h = begin;
    stage(h, lds0, b0, lds1, b1, true);
#pragma clang loop unroll(disable)
    for (; h + 2 < end; h += 2) {
      stage(h + 1, lds1, b1, lds0, b0);
      stage(h + 2, lds0, b0, lds1, b1);
    }
    if (h + 1 < end) {
      stage(h + 1, lds1, b1, lds0, b0);
      if (nt < n32) mma(lds1, b1);
    } else if (nt < n32) {
      mma(lds0, b0);
    }
  }

#pragma unroll
  for (int mi = 0; mi < T; ++mi) {
    const int row = mi * 16 + r;
    if (row >= rows) continue;
    int dst = row, src = row;
    if constexpr (INDEXED) {
      dst = sorted[row];
      if (unsigned(dst) >= unsigned(source_rows * top_k)) continue;
      src = dst / top_k;
    }
#pragma unroll
    for (int panel = 0; panel < P; ++panel) {
      const int col = (nt + panel) * 32 + g * 8;
      if (col >= n) continue;
      if constexpr (PARTIAL) {
        const int64_t offset = dense_partial_offset_w4(nt, splits, split, g, rows, row);
        partials[offset] = acc[mi][0];
        partials[offset + 4 * rows] = acc[mi][1];
      } else {
        store_dense_w4(acc[mi][2 * panel], acc[mi][2 * panel + 1], sa[src], sb + col,
                       output + int64_t(dst) * n + col, fp16);
      }
    }
  }
}

template <bool MACRO_PANEL, bool PARTIAL, int T, int P>
__global__ __launch_bounds__(256)
void dense_lds_w4_kernel(
    const int8_t* a, const N32Word* b, const float* sa, const float* sb, uint16_t* c,
    I32x4* partials, int rows, int n, int k, bool fp16) {
  extern __shared__ N32Word lds_a[];
  // For split producers y indexes K partitions. Direct stores also cover
  // prefill, where y indexes consecutive M tiles.
  if constexpr (!PARTIAL) {
    const int row = int(blockIdx.y) * T * 16;
    a += int64_t(row) * k;
    sa += row;
    c += int64_t(row) * n;
    rows = min(T * 16, rows - row);
  }
  compute_lds_w4<MACRO_PANEL, PARTIAL, T, P>(
      a, b, sa, sb, c, rows, n, k, blockIdx.x, uint32_t(reinterpret_cast<uintptr_t>(lds_a)), fp16, partials);
}

template <typename Out, int S>
__global__ __launch_bounds__(64)
void reduce_dense_decode_w4_kernel(
    const I32x4* __restrict__ partials, const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ output, int rows, int n) {
  const int nt = int(blockIdx.x);
  const int lane = int(threadIdx.x);
  const int row = int(blockIdx.y) * 16 + (lane & 15);
  const int g = lane >> 4;
  const int col = nt * 32 + g * 8;
  if (row >= rows || col >= n) return;
  I32x4 even = {}, odd = {};
#pragma unroll
  for (int split = 0; split < S; ++split) {
    const int64_t offset = dense_partial_offset_w4(nt, S, split, g, rows, row);
    even += partials[offset];
    odd += partials[offset + 4 * rows];
  }
  store_dense_w4(even, odd, sa[row], sb + col, reinterpret_cast<uint16_t*>(output) + int64_t(row) * n + col,
                 std::is_same_v<Out, half>);
}

template <bool MACRO_PANEL, typename Out, int T, int P, int W, int S = 1, bool LDS_A = false>
int launch_dense_w4(
    const int8_t* a, const N32Word* b, const float* sa, const float* sb, Out* out,
    void* workspace, int64_t workspace_bytes, int rows, int n, int k, hipStream_t stream) {
  // Stage 1 shares code across output types and takes S from gridDim.y.
  constexpr bool fp16 = std::is_same_v<Out, half>;
  auto* dst = reinterpret_cast<uint16_t*>(out);
  auto* partials = static_cast<I32x4*>(workspace);
  static_assert(!LDS_A || W == 4);
  constexpr int panels = LDS_A ? 4 * P : P;
  constexpr int lds_bytes = LDS_A ? 2048 * T : 2048 * T * P * (W - 1);
  static_assert(lds_bytes <= 64 * 1024);
  const int n32 = (n + 31) / 32;
  const int tiles = (n32 + panels - 1) / panels;
  if constexpr (S > 1) {
    const int64_t required = int64_t(n32) * S * rows * 32 * 4;
    if (!partials || (reinterpret_cast<uintptr_t>(partials) & 15) || workspace_bytes < required) {
      return hipErrorInvalidValue;
    }
  }
  const dim3 grid(tiles, S);
  if constexpr (LDS_A) {
    dense_lds_w4_kernel<MACRO_PANEL, (S > 1), T, P>
        <<<grid, 256, lds_bytes, stream>>>(a, b, sa, sb, dst, partials, rows, n, k, fp16);
  } else {
    dense_decode_w4_kernel<MACRO_PANEL, (S > 1), T, P, W>
        <<<grid, W * 64, lds_bytes, stream>>>(a, b, sa, sb, dst, partials, rows, n, k, fp16);
  }
  if constexpr (S > 1) {
    const hipError_t status = hipGetLastError();
    if (status != hipSuccess) return status;
    reduce_dense_decode_w4_kernel<Out, S>
        <<<dim3(n32, T), 64, 0, stream>>>(partials, sa, sb, out, rows, n);
  }
  return hipGetLastError();
}

template <bool MACRO_PANEL, typename Out, int T>
int dispatch_decode_w4(
    const int8_t* a, const N32Word* b, const float* sa, const float* sb, Out* c,
    void* ws, int64_t bytes, int m, int n, int k, int schedule, hipStream_t stream) {
  switch (schedule) {
    case 40: return launch_dense_w4<MACRO_PANEL, Out, T, 1, 1>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
    case 41: return launch_dense_w4<MACRO_PANEL, Out, T, 1, 2>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
    case 42: return launch_dense_w4<MACRO_PANEL, Out, T, 1, 4>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
    case 43: return launch_dense_w4<MACRO_PANEL, Out, T, 1, 8>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
    case 44: return launch_dense_w4<MACRO_PANEL, Out, T, 2, 1>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
    case 45: return launch_dense_w4<MACRO_PANEL, Out, T, 2, 2>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
    case 46: return launch_dense_w4<MACRO_PANEL, Out, T, 2, 4>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
    case 47: return launch_dense_w4<MACRO_PANEL, Out, T, 1, 2, 4>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
    case 48: return launch_dense_w4<MACRO_PANEL, Out, T, 1, 4, 7>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
    case 49: return launch_dense_w4<MACRO_PANEL, Out, T, 1, 2, 7>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
    case 50: return launch_dense_w4<MACRO_PANEL, Out, T, 1, 2, 8>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
    case 51: return launch_dense_w4<MACRO_PANEL, Out, T, 1, 4, 1, true>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
    case 52: return launch_dense_w4<MACRO_PANEL, Out, T, 2, 4, 1, true>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
    case 53: return launch_dense_w4<MACRO_PANEL, Out, T, 1, 4, 4, true>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
    case 54: return launch_dense_w4<MACRO_PANEL, Out, T, 1, 4, 8, true>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
    case 55: return launch_dense_w4<MACRO_PANEL, Out, T, 1, 2, 2>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
    case 56: return launch_dense_w4<MACRO_PANEL, Out, T, 1, 4, 2, true>(a, b, sa, sb, c, ws, bytes, m, n, k, stream);
    default: return hipErrorInvalidValue;
  }
}

template <bool MACRO_PANEL, typename Out>
int dispatch_dense_w4(
    const int8_t* a, const N32Word* b, const float* sa, const float* sb, void* output,
    void* ws, int64_t bytes, int m, int n, int k, int schedule, hipStream_t stream) {
  auto* c = static_cast<Out*>(output);
  if (schedule == 57 || schedule == 58) {
    const int bm = schedule == 57 ? 64 : 128;
    const dim3 grid((n + 127) / 128, (m - 1) / bm + 1);
    if (grid.y > 65535) return hipErrorInvalidValue;
    auto* dst = static_cast<uint16_t*>(output);
    constexpr bool fp16 = std::is_same_v<Out, half>;
    if (schedule == 57) {
      dense_lds_w4_kernel<MACRO_PANEL, false, 4, 1><<<grid, 256, 8192, stream>>>(a, b, sa, sb, dst, nullptr, m, n, k, fp16);
    } else {
      dense_lds_w4_kernel<MACRO_PANEL, false, 8, 1><<<grid, 256, 16384, stream>>>(a, b, sa, sb, dst, nullptr, m, n, k, fp16);
    }
    return hipGetLastError();
  }
  if (m > 64) return hipErrorInvalidValue;
  auto launch = m <= 16 ? dispatch_decode_w4<MACRO_PANEL, Out, 1>
              : m <= 32 ? dispatch_decode_w4<MACRO_PANEL, Out, 2>
              : m <= 48 ? dispatch_decode_w4<MACRO_PANEL, Out, 3>
                        : dispatch_decode_w4<MACRO_PANEL, Out, 4>;
  return launch(a, b, sa, sb, c, ws, bytes, m, n, k, schedule, stream);
}

// Compact MoE uses the same one-panel-per-wave LDS pipeline as dense prefill.
// Reuse the wave prefix sum for counts and CSR, including multiple groups of 64 experts.
template <typename Out, typename Count, int MODE, int T>
__global__ __launch_bounds__(256)
void linear_slider_w4_kernel(
    const int8_t* a, const N32Word* b, const float* sa, const float* sb, Out* c,
    const Count* layout, int rows_or_cap, int experts, int n, int k) {
  extern __shared__ N32Word lds_a[];
  constexpr int BM = T * 16;
  constexpr int shift = T == 1 ? 4 : (T == 2 ? 5 : 6);
  const int lane = threadIdx.x & 63;
  int first = 0, live = 0, prefix = 0;
  const int tiles = decode_count_tiles<Count, BM, shift, MODE>(
      layout, rows_or_cap, experts, lane, first, live, prefix);
  const int columns = (n + 127) / 128;
  for (int64_t task = blockIdx.x; task < int64_t(tiles) * columns; task += gridDim.x) {
    int e = 0, base = 0, count = 0, m = 0;
    decode_resolve_tile<Count, BM, shift, MODE>(
        layout, rows_or_cap, experts, lane, first, live, prefix, int(task / columns), e, base, count, m);
    const int64_t row = base + m;
    compute_lds_w4<false, false, T, 1>(
        a + row * k, b + int64_t(e) * (k / 64) * (n / 32) * 64, sa + row, sb + int64_t(e) * n,
        reinterpret_cast<uint16_t*>(c) + row * n, min(BM, count - m), n, k, int(task % columns),
        uint32_t(reinterpret_cast<uintptr_t>(lds_a)), std::is_same_v<Out, half>);
    __syncthreads();
  }
}

template <typename Out, typename Count, int MODE>
int launch_linear_slider_w4(
    const int8_t* a, const N32Word* b, const float* sa, const float* sb, void* output,
    const void* layout, int rows, int experts, int n, int k, int blocks, hipStream_t stream) {
  const int rows_or_cap = MODE == 1 ? rows / experts : rows;
  const int average = (rows - 1) / experts + 1;
  const int t = average <= 16 ? 1 : (average <= 32 ? 2 : 4);
  auto kernel = t == 1 ? linear_slider_w4_kernel<Out, Count, MODE, 1>
              : t == 2 ? linear_slider_w4_kernel<Out, Count, MODE, 2>
                       : linear_slider_w4_kernel<Out, Count, MODE, 4>;
  kernel<<<blocks, 256, t * 2048, stream>>>(
      a, b, sa, sb, static_cast<Out*>(output), static_cast<const Count*>(layout), rows_or_cap, experts, n, k);
  return hipGetLastError();
}

// Schedule 30 keeps four waves x two N32 tiles. A sorted block can contain
// more than one M tile, padding, and invalid destinations.
template <typename Out, int T>
__global__ __launch_bounds__(256)
void linear_indexed_w4_kernel(
    const int8_t* a, const N32Word* b, const float* sa, const float* sb, Out* c,
    const int* sorted, const int* ids, const int* padded, int rows, int experts,
    int n, int k, int top_k, int block_rows, int sorted_capacity, int blocks) {
  extern __shared__ N32Word lds_a[];
  constexpr int BM = T * 16;
  const int limit = max(0, min(*padded, sorted_capacity));
  const int active = limit ? min(blocks, (limit - 1) / block_rows + 1) : 0;
  const int columns = (n + 255) / 256;
  for (int64_t task = blockIdx.x; task < int64_t(active) * columns; task += gridDim.x) {
    const int block = int(task / columns);
    const int e = ids[block];
    if (unsigned(e) >= unsigned(experts)) continue;
    const int first = block * block_rows;
    const int live = min(block_rows, limit - first);
    for (int m = 0; m < live; m += BM) {
      compute_lds_w4<false, false, T, 2, true>(
          a, b + int64_t(e) * (k / 64) * (n / 32) * 64, sa, sb + int64_t(e) * n, reinterpret_cast<uint16_t*>(c),
          min(BM, live - m), n, k, int(task % columns), uint32_t(reinterpret_cast<uintptr_t>(lds_a)),
          std::is_same_v<Out, half>, nullptr, sorted + first + m, rows, top_k);
      __syncthreads();
    }
  }
}

template <typename Out>
int dispatch_linear_moe_w4(
    const int8_t* a, const N32Word* b, const float* sa, const float* sb, void* output,
    const void* layout, const int* sorted, const int* ids, const int* padded, int rows, int experts,
    int n, int k, int mode, int blocks, int top_k, int block_rows, int sorted_capacity, int wide,
    hipStream_t stream) {
  const int route = mode & 15;
  const int schedule = (mode >> 4) & 255;
  if (route == 1 || route == 2) {
    if (schedule != 0 || !layout || (route == 1 && rows % experts)) return hipErrorInvalidValue;
    auto launch = route == 1 ? (wide ? launch_linear_slider_w4<Out, int64_t, 1> : launch_linear_slider_w4<Out, int32_t, 1>)
                             : (wide ? launch_linear_slider_w4<Out, int64_t, 2> : launch_linear_slider_w4<Out, int32_t, 2>);
    return launch(a, b, sa, sb, output, layout, rows, experts, n, k, blocks, stream);
  }
  if (route != 3 || (schedule != 0 && schedule != 30) || top_k <= 0 || block_rows <= 0 ||
      !ids || !sorted || !padded || int64_t(rows) * top_k > 0x7fffffff) return hipErrorInvalidValue;
  auto* c = static_cast<Out*>(output);
  const bool standard = block_rows == 16 || block_rows == 32 || block_rows == 64 || block_rows == 128;
  if (!standard || int64_t(rows) * k >= (1LL << 31)) {
    if (schedule != 0 || blocks > 65535) return hipErrorInvalidValue;
    n32_routed<Out, int32_t, true, false, false><<<dim3((n + 127) / 128, blocks), 256, 0, stream>>>(
        a, b, sa, sb, c, nullptr, sorted, ids, padded, rows, experts, n, k, top_k, block_rows, sorted_capacity);
    return hipGetLastError();
  }
  const int hint = (mode >> 12) & 0xffff;
  const int grid = int(min(int64_t(blocks) * ((n + 255) / 256), int64_t(hint ? hint : 3 * kDefaultCUs)));
  const int t = min(4, block_rows / 16);
  auto kernel = t == 1 ? linear_indexed_w4_kernel<Out, 1>
              : t == 2 ? linear_indexed_w4_kernel<Out, 2>
                       : linear_indexed_w4_kernel<Out, 4>;
  kernel<<<grid, 256, t * 2048, stream>>>(
      a, b, sa, sb, c, sorted, ids, padded, rows, experts, n, k, top_k, block_rows, sorted_capacity, blocks);
  return hipGetLastError();
}

template <class Out, class Count, int LAY_MODE, bool int4>
int launch_mode_n32(
    const int8_t* input, const N32Word* weight, const float* sa, const float* sw, Out* output,
    const void* layout, int rows_or_cap, int experts, int n, int k, int sched_id, int blocks,
    hipStream_t stream) {
  auto counts = static_cast<const Count*>(layout);
  if (rows_or_cap <= 0 || experts <= 0) return hipSuccess;
  if constexpr (!int4) {
    const int n_blocks4 = (n + 255) >> 8;
    const int n_blocks8 = (n + 511) >> 9;
    const int default_grid = (blocks > 1) ? blocks : (2 * kDefaultCUs);
    const int bm64_grid = (blocks > 1) ? blocks : (3 * kDefaultCUs);
    const int bm128_grid = (blocks > 1) ? blocks : (3 * kDefaultCUs);
    const int bm256_grid = (blocks > 1) ? blocks : kDefaultCUs;
    const int m_tile_shift = (LAY_MODE == 2) ? ((rows_or_cap >> 7) + experts)
                                             : (experts * ((rows_or_cap + 127) >> 7));
    const int m_tile_256 = (LAY_MODE == 2) ? ((rows_or_cap >> 8) + experts)
                                           : (experts * ((rows_or_cap + 255) >> 8));
    int eff_sched = sched_id;
    if (eff_sched == 18) eff_sched = 17;
    if constexpr (LAY_MODE == 0) {
      if (eff_sched == 4) {
        eff_sched = (rows_or_cap <= 64) ? 6 : 16;
      }
    } else {
      if (eff_sched == 6) eff_sched = 3;
      if constexpr (LAY_MODE == 1) {
        if (eff_sched == 20 || eff_sched == 22) eff_sched = 10;
        else if (eff_sched == 21) eff_sched = 16;
        if (eff_sched == 12 || eff_sched == 13 || eff_sched == 19) eff_sched = 11;
      }
    }
    switch (eff_sched) {
      case 1:
        kernel_slider_bm16_n32<Out, Count, LAY_MODE>
            <<<dim3(default_grid), dim3(256), 2048, stream>>>(
                input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
        return hipGetLastError();
      case 2:
        kernel_slider_bm32_n32<Out, Count, LAY_MODE>
            <<<dim3(default_grid), dim3(256), 4096, stream>>>(
                input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
        return hipGetLastError();
      case 3:
        kernel_slider_bm64_8kb_n32<Out, Count, 0x00800000u, LAY_MODE>
            <<<dim3(bm64_grid), dim3(256), 8192, stream>>>(
                input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
        return hipGetLastError();
      case 7:
        kernel_slider_bm16_bn128_n32<Out, Count, LAY_MODE>
            <<<dim3(default_grid), dim3(256), 2048, stream>>>(
                input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
        return hipGetLastError();
      case 10:
        if constexpr (LAY_MODE == 0) {
          kernel_bm128_n32<Out, Count, 4, 0, 0x0u, 0>
              <<<dim3(max(1, n_blocks4 * m_tile_shift)), dim3(256), 16384, stream>>>(
                  input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
        } else {
          kernel_bm128_static_n32<Out, Count, 4, false, 0x0u, LAY_MODE == 1>
              <<<dim3(max(1, n_blocks4 * m_tile_shift)), dim3(256), 16384, stream>>>(
                  input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
        }
        return hipGetLastError();
      case 11:
        if constexpr (LAY_MODE == 0) {
          kernel_bm128_n32<Out, Count, 4, 1, 0x0u, 0>
              <<<dim3(max(1, n_blocks4 * m_tile_shift)), dim3(256), 16384, stream>>>(
                  input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
        } else {
          kernel_bm128_static_n32<Out, Count, 4, true, 0x0u, LAY_MODE == 1>
              <<<dim3(max(1, n_blocks4 * m_tile_shift)), dim3(256), 16384, stream>>>(
                  input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
        }
        return hipGetLastError();
      case 14:
        if constexpr (LAY_MODE == 0) {
          kernel_bm128_n32<Out, Count, 8, 1, 0x00800000u, 0>
              <<<dim3(max(1, n_blocks8 * m_tile_shift)), dim3(512), 16384, stream>>>(
                  input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
        } else {
          kernel_bm128_static_n32<Out, Count, 8, true, 0x00800000u, LAY_MODE == 1>
              <<<dim3(max(1, n_blocks8 * m_tile_shift)), dim3(512), 16384, stream>>>(
                  input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
        }
        return hipGetLastError();
      case 15:
        if constexpr (LAY_MODE == 0) {
          kernel_bm128_n32<Out, Count, 8, 2, 0x0u, 0>
              <<<dim3(max(1, n_blocks8 * m_tile_shift)), dim3(512), 16384, stream>>>(
                  input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
        } else {
          kernel_bm128_static_n32<Out, Count, 8, true, 0x0u, LAY_MODE == 1>
              <<<dim3(max(1, n_blocks8 * m_tile_shift)), dim3(512), 16384, stream>>>(
                  input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
        }
        return hipGetLastError();
      case 23:
        if constexpr (LAY_MODE == 0) {
          kernel_bm128_n32<Out, Count, 8, 0, 0x0u, 0>
              <<<dim3(max(1, n_blocks8 * m_tile_shift)), dim3(512), 16384, stream>>>(
                  input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
        } else {
          kernel_bm128_static_n32<Out, Count, 8, false, 0x0u, LAY_MODE == 1>
              <<<dim3(max(1, n_blocks8 * m_tile_shift)), dim3(512), 16384, stream>>>(
                  input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
        }
        return hipGetLastError();
      case 16:
        kernel_slider_bm128_n32<Out, Count, 4, 2, 0x0u, LAY_MODE>
            <<<dim3(bm128_grid), dim3(256), 16384, stream>>>(
                input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
        return hipGetLastError();
      case 17:
        kernel_slider_bm128_n32<Out, Count, 8, 2, 0x0u, LAY_MODE>
            <<<dim3(bm256_grid), dim3(512), 16384, stream>>>(
                input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
        return hipGetLastError();
      default:
        break;
    }
    if constexpr (LAY_MODE != 0) {
      if (eff_sched == 4) {
        kernel_slider_adapt_n32<Out, Count, LAY_MODE>
            <<<dim3(bm64_grid), dim3(256), 16384, stream>>>(
                input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
        return hipGetLastError();
      }
    }
    if constexpr (LAY_MODE != 1) {
      if (eff_sched == 12) {
        kernel_bm128_n32<Out, Count, 4, 2, 0x0u, LAY_MODE>
            <<<dim3(max(1, n_blocks4 * m_tile_shift)), dim3(256), 16384, stream>>>(
                input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
        return hipGetLastError();
      }
      if (eff_sched == 13) {
        kernel_bm128_n32<Out, Count, 4, 2, 0x00800000u, LAY_MODE>
            <<<dim3(max(1, n_blocks4 * m_tile_shift)), dim3(256), 16384, stream>>>(
                input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
        return hipGetLastError();
      }
      if (eff_sched == 19) {
        kernel_bm128_n32<Out, Count, 4, 4, 0x0u, LAY_MODE>
            <<<dim3(max(1, n_blocks4 * m_tile_shift)), dim3(256), 16384, stream>>>(
                input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
        return hipGetLastError();
      }
    }
    if constexpr (LAY_MODE == 0) {
      if (eff_sched == 6) {
        const int n32 = n >> 5;
        if (rows_or_cap <= 16) {
          kernel_dense_splitk4_n32<Out, 1>
              <<<dim3(n32, 1), dim3(256), 8192, stream>>>(input, weight, sa, sw, output, rows_or_cap, n, k);
        } else if (rows_or_cap <= 32) {
          kernel_dense_splitk4_n32<Out, 2>
              <<<dim3(n32, 1), dim3(256), 8192, stream>>>(input, weight, sa, sw, output, rows_or_cap, n, k);
        } else {
          const int m_blocks = (rows_or_cap + 63) >> 6;
          kernel_dense_splitk4_n32<Out, 4>
              <<<dim3(n32, m_blocks), dim3(256), 8192, stream>>>(input, weight, sa, sw, output, rows_or_cap, n, k);
        }
        return hipGetLastError();
      }
    }
    if constexpr (LAY_MODE != 1) {
      if (eff_sched == 20) {
        kernel_bm256_2x4_n32<Out, Count, 4, 0x0u, LAY_MODE>
            <<<dim3(max(1, n_blocks4 * m_tile_256)), dim3(512), 32768, stream>>>(
                input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
        return hipGetLastError();
      }
      if (eff_sched == 21) {
        kernel_slider_bm256_2x4_n32<Out, Count, 4, 0x0u, LAY_MODE>
            <<<dim3(bm256_grid), dim3(512), 32768, stream>>>(
                input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
        return hipGetLastError();
      }
      if (eff_sched == 22) {
        kernel_bm256_2x4_n32<Out, Count, 0, 0x0u, LAY_MODE>
            <<<dim3(max(1, n_blocks4 * m_tile_256)), dim3(512), 32768, stream>>>(
                input, weight, sa, sw, output, counts, rows_or_cap, experts, n, k);
        return hipGetLastError();
      }
    }
  }
  return hipErrorInvalidValue;
}

template <class Out, class Count, bool int4 = false>
int dispatch_n32(const int8_t* input, const N32Word* weight, const float* sa, const float* sw, Out* output,
                 const void* layout, const int* sorted, const int* ids, const int* padded, int rows, int experts,
                 int n, int k, int mode, int blocks, int top_k, int block_rows, int sorted_capacity,
                 hipStream_t stream) {
  auto counts = static_cast<const Count*>(layout);
  const int routing_mode = mode & 0xF;
  const int sched_id = (mode >> 4) & 0xFF;

  if (routing_mode == 1) {
    const int capacity = rows / experts;
    if (capacity <= 0) return hipSuccess;
    if constexpr (!int4) {
      if (sched_id == 5) {
        if (experts <= 256 && (n % 256 == 0) && (k % 128 == 0)) {
          const int grid_x = (blocks > 1) ? blocks : (2 * kDefaultCUs);
          kernel_masked_hybrid_bk128_n32<Out, Count>
              <<<dim3(grid_x), dim3(256), 8192, stream>>>(input, weight, sa, sw, output, counts, capacity, experts, n, k);
          return hipGetLastError();
        }
        masked_w4a8_n32<Out, Count, int4>
            <<<4 * (n / 32), 256, 2048, stream>>>(input, weight, sa, sw, output, counts, capacity, experts, n, k);
        return hipGetLastError();
      }
      if (sched_id != 0) {
        return launch_mode_n32<Out, Count, 1, false>(
            input, weight, sa, sw, output, layout, capacity, experts, n, k, sched_id, blocks, stream);
      }
      const int auto_sched = (capacity <= 16) ? 1 : (capacity <= 32 ? 2 : 4);
      int target_grid = (auto_sched == 4) ? (3 * kDefaultCUs) : (2 * kDefaultCUs);
      int max_tasks = experts * ((n + 255) >> 8) * ((capacity + 15) >> 4);
      int grid_x = max(1, min(target_grid, max_tasks));
      return launch_mode_n32<Out, Count, 1, false>(
          input, weight, sa, sw, output, layout, capacity, experts, n, k, auto_sched, grid_x, stream);
    }
    masked_w4a8_n32<Out, Count, int4>
        <<<4 * (n / 32), 256, 2048, stream>>>(input, weight, sa, sw, output, counts, capacity, experts, n, k);
    return hipGetLastError();
  }

  if (routing_mode == 2 && !int4) {
    if (rows <= 0) return hipSuccess;
    if (sched_id != 0) {
      return launch_mode_n32<Out, Count, 2, false>(
          input, weight, sa, sw, output, layout, rows, experts, n, k, sched_id, blocks, stream);
    }
    const int auto_sched = (k > 4096) ? 14 : 10;
    return launch_mode_n32<Out, Count, 2, false>(
        input, weight, sa, sw, output, layout, rows, experts, n, k, auto_sched, 0, stream);
  }

  if (routing_mode == 0 && !int4) {
    if (rows <= 0) return hipSuccess;
    if (sched_id != 0) {
      return launch_mode_n32<Out, int32_t, 0, false>(
          input, weight, sa, sw, output, nullptr, rows, 1, n, k, sched_id, blocks, stream);
    }
    const int auto_sched = (rows <= 64) ? 6 : ((k > 4096 && rows >= 2048) ? 15 : ((n > 4096 && rows >= 2048) ? 19 : 10));
    return launch_mode_n32<Out, int32_t, 0, false>(
        input, weight, sa, sw, output, nullptr, rows, 1, n, k, auto_sched, 2 * kDefaultCUs, stream);
  }

  if (routing_mode == 3 && !int4 && (sched_id == 30 || sched_id == 0) && (k % 256 == 0) &&
      (block_rows == 16 || block_rows == 32 || block_rows == 64 || block_rows == 128)) {
    const int persistent_hint = (mode >> 12) & 0xFFFF;
    const int grid_x = max(1, min(blocks * ((n + 255) >> 8), persistent_hint > 0 ? persistent_hint : (3 * kDefaultCUs)));
    if (block_rows == 16) {
      kernel_indexed_slider_n32<Out, 1, 0x0u><<<dim3(grid_x), dim3(256), 16384, stream>>>(
          input, weight, sa, sw, output, sorted, ids, padded, rows, experts, n, k, top_k, 16, sorted_capacity, blocks);
    } else if (block_rows == 32) {
      kernel_indexed_slider_n32<Out, 2, 0x0u><<<dim3(grid_x), dim3(256), 16384, stream>>>(
          input, weight, sa, sw, output, sorted, ids, padded, rows, experts, n, k, top_k, 32, sorted_capacity, blocks);
    } else if (block_rows == 64) {
      kernel_indexed_slider_n32<Out, 4, 0x0u><<<dim3(grid_x), dim3(256), 16384, stream>>>(
          input, weight, sa, sw, output, sorted, ids, padded, rows, experts, n, k, top_k, 64, sorted_capacity, blocks);
    } else {
      kernel_indexed_slider_n32<Out, 8, 0x0u><<<dim3(grid_x), dim3(256), 16384, stream>>>(
          input, weight, sa, sw, output, sorted, ids, padded, rows, experts, n, k, top_k, 128, sorted_capacity, blocks);
    }
    return hipGetLastError();
  }

  auto kernel = routing_mode == 3 ? n32_routed<Out, Count, true, int4> : n32_routed<Out, Count, false, int4>;
  kernel<<<dim3((n + 127) / 128, blocks, routing_mode == 3 ? 1 : experts), 256, 0, stream>>>(
      input, weight, sa, sw, output, counts, sorted, ids, padded, rows, experts, n, k, top_k, block_rows,
      sorted_capacity);
  return hipGetLastError();
}

}  // namespace humming::hip

using namespace humming::hip;
extern "C" int humming_pack_n32(const unsigned* src, N32Word* dst, int e, int n, int k, hipStream_t s) {
  pack_n32<false><<<dim3(n / 32, k / 64, e), 64, 0, s>>>(src, dst, n, k);
  return hipGetLastError();
}
extern "C" int humming_pack_w4a8_linear_n32(const unsigned* src, N32Word* dst, int e, int n, int k, hipStream_t s) {
  if (!src || !dst || e < 1 || e > 65535 || n <= 0 || n % (e == 1 ? 8 : 32) ||
      k <= 0 || k % 64 || k >= 131072 || int64_t(n) * k > (1LL << 32)) return hipErrorInvalidValue;
  pack_n32<false, false><<<dim3((n + 31) / 32, k / 64, e), 64, 0, s>>>(src, dst, n, k);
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
// The original ABI above remains available to existing macro-panel callers.
// The extended entry rejects legacy aliases instead of silently remapping explicit IDs.
static bool valid_macro_schedule_w4(int route, int id, int experts, int block_rows) {
  if (id == 0) return true;
  if (route == 3) {
    return id == 30 && (block_rows == 16 || block_rows == 32 || block_rows == 64 || block_rows == 128);
  }
  switch (id) {
    case 1: case 2: case 3: case 7: case 10: case 11: case 14: case 15: case 16: case 17: case 23: return true;
    case 4: return route != 0;
    case 5: return route == 1 && experts <= 256;
    case 6: return route == 0;
    case 12: case 13: case 19: case 20: case 21: case 22: return route != 1;
    default: return false;
  }
}

extern "C" int humming_gemm_w4a8_n32(
    const int8_t* a, const N32Word* w, const float* sa, const float* sw, void* o,
    const void* counts, const int* sorted, const int* ids, const int* padded, int rows,
    int e, int n, int k, int mode, int blocks, int top_k, int block_rows, int sorted_capacity,
    int fp16, int wide, int macro_panel, void* workspace, int64_t workspace_bytes, hipStream_t stream) {
  const int route = mode & 15;
  const int id = (mode >> 4) & 255;
  if (route > 3 || (route != 3 && (mode >> 12)) || rows < 0 || e < 1 || e > 65535 || (route == 0 && e != 1) ||
      n <= 0 || n % (route == 0 ? 8 : 32) || k <= 0 || k % 64 || k >= 131072 ||
      ((int64_t(n) + 31) / 32) * 32 * k > (1LL << 32) || (macro_panel && (n % 512 || k % 256))) {
    return hipErrorInvalidValue;
  }
  const bool dense_pipeline = route == 0 && ((id >= 40 && id <= 58) || (!macro_panel && !id));
  if (dense_pipeline) {
    if (id && id < 57 && rows > 64) return hipErrorInvalidValue;
  } else if (macro_panel) {
    if (!valid_macro_schedule_w4(route, id, e, block_rows)) return hipErrorInvalidValue;
  } else if (id && !(route == 3 && id == 30)) {
    return hipErrorInvalidValue;
  }
  if (!rows || (route == 3 && (!blocks || !sorted_capacity))) return hipSuccess;
  if (!a || !w || !sa || !sw || !o || blocks <= 0) return hipErrorInvalidValue;
  if ((route == 1 || route == 2) && (!counts || (route == 1 && rows % e))) return hipErrorInvalidValue;
  if (route == 3 && (!sorted || !ids || !padded || block_rows <= 0 || top_k <= 0 || sorted_capacity < 0 ||
                     int64_t(rows) * top_k > 0x7fffffff || int64_t(blocks) * block_rows < sorted_capacity)) {
    return hipErrorInvalidValue;
  }
  if (dense_pipeline) {
    const int schedule = id ? id : (rows <= 64 ? 42 : 57);
    auto launch = macro_panel ? (fp16 ? dispatch_dense_w4<true, half> : dispatch_dense_w4<true, hip_bfloat16>)
                              : (fp16 ? dispatch_dense_w4<false, half> : dispatch_dense_w4<false, hip_bfloat16>);
    return launch(a, w, sa, sw, o, workspace, workspace_bytes, rows, n, k, schedule, stream);
  }
  if (macro_panel) {
    return humming_gemm_n32(a, w, sa, sw, o, counts, sorted, ids, padded, rows, e, n, k, mode,
                            blocks, top_k, block_rows, sorted_capacity, fp16, wide, stream);
  }
  auto launch = fp16 ? dispatch_linear_moe_w4<half> : dispatch_linear_moe_w4<hip_bfloat16>;
  return launch(a, w, sa, sw, o, counts, sorted, ids, padded, rows, e, n, k, mode, blocks,
                top_k, block_rows, sorted_capacity, wide, stream);
}

extern "C" int humming_gemm_i4_n32(const int8_t* a, const N32Word* w, const float* sa, const float* sw, void* o,
                                   const void* counts, const int* sorted, const int* ids, const int* padded,
                                   int rows, int e, int n, int k, int mode, int blocks, int top_k, int block_rows,
                                   int sorted_capacity, int fp16, int wide, hipStream_t stream) {
  return launch_n32<true>(a, w, sa, sw, o, counts, sorted, ids, padded, rows, e, n, k, mode, blocks, top_k,
                          block_rows, sorted_capacity, fp16, wide, stream);
}


namespace humming::hip {

constexpr int kPullCap = 4096;
struct alignas(16) Act2048In8 {
  uint16_t x[8];
};
struct alignas(8) Act2048Out8 {
  int8_t x[8];
};

template <int WAVES>
__global__ __launch_bounds__(256, 4)
void humming_active_swiglu_2048_kernel(
    const Act2048In8* __restrict__ in,
    Act2048Out8* __restrict__ out,
    float* __restrict__ scales,
    const int* __restrict__ active,
    int capacity,
    float limit) {
  static_assert(WAVES == 1 || WAVES == 2 || WAVES == 4);
  constexpr int ROWS_PER_CTA = 4 / WAVES;
  constexpr int WORKERS = 64 * WAVES;
  constexpr int NREG = 256 / WORKERS;
  const int warp = int(threadIdx.x) >> 6;
  const int lane = int(threadIdx.x) & 63;
  const int id = warp / WAVES;
  const int sub = warp % WAVES;
  const int col = sub * 64 + lane;
  __shared__ float wave_max[4];
  const int count = min(*active, capacity);

  for (int base = int(blockIdx.x) * ROWS_PER_CTA; base < count; base += int(gridDim.x) * ROWS_PER_CTA) {
    const int row = base + id;
    const bool valid = row < count;
    uint16_t act[NREG][8];
    float m = 0.0f;
    if (valid) {
      const long row_in_base = static_cast<long>(row) * 512L;
#pragma unroll
      for (int j = 0; j < NREG; ++j) {
        const int c = col + j * WORKERS;
#if defined(__gfx936__) || defined(__gfx938__)
        const N32Word g_w = __builtin_nontemporal_load(reinterpret_cast<const N32Word*>(in + row_in_base + c));
        const N32Word u_w = __builtin_nontemporal_load(reinterpret_cast<const N32Word*>(in + row_in_base + 256 + c));
        Act2048In8 gates, ups;
        __builtin_memcpy(&gates, &g_w, sizeof(Act2048In8));
        __builtin_memcpy(&ups, &u_w, sizeof(Act2048In8));
#else
        const Act2048In8 gates = in[row_in_base + c];
        const Act2048In8 ups = in[row_in_base + 256 + c];
#endif
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float g = bf16_bits_to_float_n32(gates.x[i]);
          float u = bf16_bits_to_float_n32(ups.x[i]);
          g = fminf(g, limit);
          u = fminf(fmaxf(u, -limit), limit);
          g = bf16_bits_to_float_n32(float_to_bf16_bits_n32(g));
          u = bf16_bits_to_float_n32(float_to_bf16_bits_n32(u));
          float h = __fdividef(g, 1.0f + __builtin_amdgcn_exp2f(-g * 1.44269504088896340736f));
          h = bf16_bits_to_float_n32(float_to_bf16_bits_n32(h));
          const uint16_t p16 = float_to_bf16_bits_n32(h * u);
          act[j][i] = p16;
          m = fmaxf(m, fabsf(bf16_bits_to_float_n32(p16)));
        }
      }
    }
#pragma unroll
    for (int d = 32; d > 0; d >>= 1) m = fmaxf(m, __shfl_xor(m, d, 64));
    if constexpr (WAVES > 1) {
      if (lane == 0) wave_max[warp] = m;
      __syncthreads();
#pragma unroll
      for (int j = 0; j < WAVES; ++j) m = fmaxf(m, wave_max[id * WAVES + j]);
      __syncthreads();
    }
    if (valid) {
      m = fmaxf(m, 1.e-10f);
      if (col == 0) scales[row] = m * (1.0f / 127.0f);
      const float inv = __fdividef(127.0f, m);
      const long row_out_base = static_cast<long>(row) * 256L;
#pragma unroll
      for (int j = 0; j < NREG; ++j) {
        Act2048Out8 v;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          v.x[i] = static_cast<int8_t>(__float2int_rn(bf16_bits_to_float_n32(act[j][i]) * inv));
        }
        out[row_out_base + col + j * WORKERS] = v;
      }
    }
  }
}

}  // namespace humming::hip

extern "C" int humming_active_swiglu_2048(
    const void* x, void* o, float* s, const int* a,
    int cap, float lim, int waves, int blocks, hipStream_t stream) {
  if (blocks <= 0 || cap <= 0) return hipSuccess;
  auto xi = reinterpret_cast<const Act2048In8*>(x);
  auto oi = reinterpret_cast<Act2048Out8*>(o);
  if (waves == 1) {
    humming_active_swiglu_2048_kernel<1><<<dim3(blocks), dim3(256), 0, stream>>>(xi, oi, s, a, cap, lim);
    return hipGetLastError();
  }
  if (waves == 2) {
    humming_active_swiglu_2048_kernel<2><<<dim3(blocks), dim3(256), 0, stream>>>(xi, oi, s, a, cap, lim);
    return hipGetLastError();
  }
  if (waves == 4) {
    humming_active_swiglu_2048_kernel<4><<<dim3(blocks), dim3(256), 0, stream>>>(xi, oi, s, a, cap, lim);
    return hipGetLastError();
  }
  return hipErrorInvalidValue;
}

namespace humming::hip {

__global__ __launch_bounds__(kGateUpWaves * 64, 2)
void prefill_gate_up_swiglu(
    const int8_t* a, const N32Word* b, const float* sa, const float* sb, uint16_t* output,
    const int32_t* offsets, GateUpSwiGLU epilogue, int capacity, int experts) {
  extern __shared__ uint8_t smem[];
  const int live_rows = min(capacity, offsets[experts]);
  if (int(blockIdx.x) >= ((live_rows >> 7) + experts) * kGateUpPartials) return;
  int expert, m_start, m_valid, bx, total_tasks;
  resolve_task_swizzled<int32_t, 128, 7, 2>(
      offsets, capacity, experts, kGateUpPartials, 1, int(blockIdx.x),
      expert, m_start, m_valid, bx, total_tasks);
  if (expert < 0) return;

  auto* dst = reinterpret_cast<hip_bfloat16*>(output);
  if (m_valid > 64) {
    compute_bm128_n32<hip_bfloat16, kGateUpWaves, 8, 0x00800000u, true>(
        a, b, sa, sb, dst, expert, m_start, m_valid, bx, 2 * kGateWidth, 5120, smem, epilogue);
  } else if (m_valid > 32) {
    compute_bm128_n32<hip_bfloat16, kGateUpWaves, 4, 0x00800000u, true>(
        a, b, sa, sb, dst, expert, m_start, m_valid, bx, 2 * kGateWidth, 5120, smem, epilogue);
  } else if (m_valid > 16) {
    compute_bm128_n32<hip_bfloat16, kGateUpWaves, 2, 0x00800000u, true>(
        a, b, sa, sb, dst, expert, m_start, m_valid, bx, 2 * kGateWidth, 5120, smem, epilogue);
  } else {
    compute_bm128_n32<hip_bfloat16, kGateUpWaves, 1, 0x00800000u, true>(
        a, b, sa, sb, dst, expert, m_start, m_valid, bx, 2 * kGateWidth, 5120, smem, epilogue);
  }
}

__global__ void prefill_swiglu_quantize(const uint16_t* __restrict__ activated,
                                       const float* __restrict__ partials,
                                       const int32_t* __restrict__ active_rows,
                                       int8_t* __restrict__ output,
                                       float* __restrict__ scales, int capacity) {
  constexpr int kTile = 64 * 4;
  const int lane = int(threadIdx.x) & 63;
  const int rows = min(*active_rows, capacity);
  const int waves = int(blockDim.x) / 64;
  const int first = int(blockIdx.x) * waves + int(threadIdx.x) / 64;
  for (int row = first; row < rows; row += int(gridDim.x) * waves) {
    const float* stats = partials + int64_t(row) * kGateUpPartials;
    float maximum = lane < kGateUpPartials ? stats[lane] : 0.0f;
#pragma unroll
    // Only lanes 0 to 8 hold tile maxima, and lane 0 broadcasts the result.
    for (int delta = 8; delta > 0; delta /= 2) maximum = fmaxf(maximum, __shfl_xor(maximum, delta, 64));
    maximum = fmaxf(maximum, 1.0e-10f);
    float inverse = 0.0f;
    if (lane == 0) {
      scales[row] = maximum / 127.0f;
      inverse = 127.0f / maximum;
    }
    inverse = __shfl(inverse, 0, 64);
#pragma unroll
    for (int tile = 0; tile < kGateWidth / kTile; ++tile) {
      using Bf16x4 = uint16_t __attribute__((ext_vector_type(4)));
      using Int8x4 = int8_t __attribute__((ext_vector_type(4)));
      const int64_t offset = int64_t(row) * kGateWidth + tile * kTile + lane * 4;
      const Bf16x4 values = *reinterpret_cast<const Bf16x4*>(activated + offset);
      Int8x4 quantized;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float q = nearbyintf(bf16_bits_to_float_n32(values[i]) * inverse);
        quantized[i] = static_cast<int8_t>(q < -128.0f ? -128.0f : q > 127.0f ? 127.0f : q);
      }
      *reinterpret_cast<Int8x4*>(output + offset) = quantized;
    }
  }
}

}  // namespace humming::hip

extern "C" int humming_prefill_gate_up_swiglu(
    const int8_t* a, const N32Word* b, const float* sa, const float* sb, uint16_t* activated,
    const int32_t* offsets, const uint16_t* silu, float* partials, int8_t* output, float* scales,
    int capacity, int experts, float limit, hipStream_t stream) {
  if (capacity <= 0 || experts <= 0 || experts > 64) return hipErrorInvalidValue;
  const int grid = ((capacity >> 7) + experts) * kGateUpPartials;
  prefill_gate_up_swiglu<<<grid, kGateUpWaves * 64, kGateUpSharedBytes, stream>>>(
      a, b, sa, sb, activated, offsets, {silu, partials, limit}, capacity, experts);
  if (const hipError_t error = hipGetLastError(); error != hipSuccess) return error;

  const int quant_grid = min((capacity + 3) / 4, 640);
  prefill_swiglu_quantize<<<quant_grid, 256, 0, stream>>>(
      activated, partials, offsets + experts, output, scales, capacity);
  return hipGetLastError();
}
