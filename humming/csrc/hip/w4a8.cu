#include <algorithm>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <humming/kernel/hip/gate_lds.cuh>
#include <humming/mma/hip/mmac.cuh>

namespace {
using namespace humming::hip;
using U32x4 = unsigned __attribute__((ext_vector_type(4)));

// Each wave owns four adjacent 16x16 MMAC output tiles. Group the four
// packed weights of each lane in one aligned 128-bit load per K step.
enum class Routing { Dense,
  Masked,
  Contiguous,
  Indexed };
struct Routes {
  const void *layout;
  const int *sorted, *experts, *padded;
  int input_rows, expert_count, block_size, top_k, sorted_capacity;
};

template <Routing mode, typename Out, typename Count>
__global__ void w4a8(const int8_t *__restrict__ a, const U32x4 *__restrict__ b,
    const float *__restrict__ sa, const float *__restrict__ sb,
    Out *__restrict__ c, Routes routes, int n, int k) {
  const int tile_n = blockIdx.x * 4 + threadIdx.x / 64;
  const int row_lane = threadIdx.x % 16;
  const int group = (threadIdx.x % 64) / 16;
  const int tile_count = n / 64;
  if (tile_n >= tile_count) return;

  int expert = blockIdx.z;
  int64_t first = 0, live = routes.input_rows;
  const auto *layout = static_cast<const Count *>(routes.layout);
  if constexpr (mode == Routing::Masked) {
    const int capacity = routes.input_rows / routes.expert_count;
    first = static_cast<int64_t>(expert) * capacity;
    live = min(static_cast<int64_t>(capacity), static_cast<int64_t>(layout[expert]));
  } else if constexpr (mode == Routing::Contiguous) {
    first = max(int64_t{0}, static_cast<int64_t>(layout[expert]));
    live = min(live, static_cast<int64_t>(layout[expert + 1])) - first;
  } else if constexpr (mode == Routing::Indexed) {
    first = static_cast<int64_t>(blockIdx.y) * routes.block_size;
    live = min(static_cast<int64_t>(routes.block_size),
        min(*routes.padded, routes.sorted_capacity) - first);
    if (live <= 0) return;
    expert = routes.experts[blockIdx.y];
    if (expert < 0 || expert >= routes.expert_count) return;
  }
  const int64_t start = mode == Routing::Indexed ? 0 : blockIdx.y * 16;
  const int64_t stride = mode == Routing::Indexed ? 16 : gridDim.y * 16;
  for (int64_t m = start; m < live; m += stride) {
    bool active = m + row_lane < live;
    int64_t output_row = first + m + row_lane;
    int64_t input_row = output_row;
    if constexpr (mode == Routing::Indexed) {
      output_row = active ? routes.sorted[output_row] : -1;
      active = output_row >= 0 && output_row < static_cast<int64_t>(routes.input_rows) * routes.top_k;
      input_row = active ? output_row / routes.top_k : 0;
    }
    const auto *ap = reinterpret_cast<const I32x2 *>(a) + (active ? input_row * (k / 8) : 0) + group;
    const auto *bp = b + ((static_cast<int64_t>(expert) * tile_count + tile_n) * (k / 32) * 64) + group * 16 + row_lane;
    I32x4 acc[4] = {};
    for (int step = 0; step < k / 32; ++step) {
      U32x4 p = bp[step * 64];
      I32x2 av = active ? ap[step * 4] : I32x2{};
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        I32x2 bv = {static_cast<int>(p[t] & 0xf0f0f0f0u), static_cast<int>((p[t] << 4) & 0xf0f0f0f0u)};
        acc[t] = mmac_i8(av, bv, acc[t]);
      }
    }
    if (active) {
#pragma unroll
      for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int col = tile_n * 64 + t * 16 + group + 4 * r;
          float value = static_cast<float>(acc[t][r] / 16) * sa[input_row] * sb[static_cast<int64_t>(expert) * n + col];
          c[output_row * n + col] = static_cast<Out>(value);
        }
      }
    }
  }
}

template <typename Out, typename Count>
hipError_t launch_masked_split_k(const int8_t *a, const U32x4 *b, const float *sa, const float *sb, Out *c,
    const void *counts, int capacity, int experts, int n, int k, hipStream_t stream, bool use_gate_lds) {
  auto kernel = masked_split_k<4096, 8, Out, Count>;
  if (k == 2048) kernel = masked_split_k<2048, 0, Out, Count>;
  else if (k != 4096) return hipErrorInvalidValue;
  else if (use_gate_lds) kernel = gate_lds<Out, Count>;
  const int waves = k == 4096 ? kSplitWaves<4096> : kSplitWaves<2048>;
  const int blocks = std::min(kMaskedWorkgroups, experts * (n / 64));
  hipLaunchKernelGGL(kernel, dim3(blocks), dim3(64 * waves), 0, stream, a, b, sa, sb, c, static_cast<const Count *>(counts), capacity, experts, n);
  return hipGetLastError();
}


__device__ __forceinline__ U32x4 w4a8_rsrc_a(const void* ptr, int stride, uint32_t size_bytes) {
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

template <typename Out>
__device__ __forceinline__ Out w4a8_cvt_out(float v) {
  if constexpr (std::is_same_v<Out, hip_bfloat16>) {
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    u += 0x7fffu + ((u >> 16) & 1u);
    uint16_t b16 = uint16_t(u >> 16);
    return __builtin_bit_cast(hip_bfloat16, b16);
  } else {
    return __float2half(v);
  }
}

template <typename Count, bool MASKED>
__device__ __forceinline__ void w4a8_lookup_tile(
    const Count* __restrict__ layout,
    int rows_or_cap,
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
    int e_start = 0, live = 0, tiles = 0;
    if (e < experts) {
      if constexpr (MASKED) {
        int64_t lv = max(int64_t{0}, min(int64_t(rows_or_cap), static_cast<int64_t>(layout[e])));
        live = int(lv);
        e_start = e * rows_or_cap;
        tiles = (live + 127) >> 7;
      } else {
        int64_t s64 = max(int64_t{0}, min(int64_t(rows_or_cap), static_cast<int64_t>(layout[e])));
        int64_t e64 = max(s64, min(int64_t(rows_or_cap), static_cast<int64_t>(layout[e + 1])));
        e_start = int(s64);
        live = int(e64 - s64);
        tiles = (live + 127) >> 7;
      }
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
      const int hit_live = __shfl(live, src_lane, 64);
      const int hit_local = cta_id - __shfl(e_cta_start, src_lane, 64);
      const int hit_m_tile = hit_local / n_blocks;
      const int hit_bx = hit_local - hit_m_tile * n_blocks;
      found_e = hit_e;
      found_start = hit_start + hit_m_tile * 128;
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
  return;
}

template <typename Out, int M_TILES>
__device__ __forceinline__ void compute_bm128_k32(
    const int8_t* __restrict__ a_ptr,
    const U32x4* __restrict__ b_ptr,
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
  const int row = lane & 15;
  const int cg = lane >> 4;
  const uint32_t lds_base = uint32_t(reinterpret_cast<uintptr_t>(smem));

  const int tile_count = n >> 6;
  const int tile_n = bx * 4 + wave;
  const bool wave_active = tile_n < tile_count;
  const int stages = k >> 5;

  U32x4 ar = w4a8_rsrc_a(a_ptr + int64_t(m_start) * k, k, uint32_t(m_valid) * uint32_t(k));
  const int r0 = tid >> 1;
  const int cr0 = r0 < m_valid ? r0 : (m_valid - 1);
  const uint32_t av0 = uint32_t(cr0) * uint32_t(k) + uint32_t(((tid & 1) ^ ((r0 >> 1) & 1)) * 16);

  const U32x4* bp = wave_active
      ? (b_ptr + (int64_t(expert) * tile_count + tile_n) * stages * 64 + lane)
      : b_ptr;

  I32x4 acc[M_TILES][4];
#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
#pragma unroll
    for (int t = 0; t < 4; ++t) acc[mi][t] = I32x4{0, 0, 0, 0};
  }

  U32x4 b_buf[2];
  I32x2 a_reg[M_TILES];
  const uint32_t rd_off_base = uint32_t(row * 32 + (((cg >> 1) ^ ((row >> 1) & 1)) * 16) + ((cg & 1) * 8));

  // Preload stage 0
  {
    const uint32_t m0 = lds_base + uint32_t(wave * 1024);
    asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, 0 offen lds\n"
                 : : "v"(av0), "s"(m0), "s"(ar) : "memory");
    b_buf[0] = wave_active ? bp[0] : U32x4{0, 0, 0, 0};
    asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier\n" ::: "memory");
  }

  for (int s = 0; s < stages; ++s) {
    const int cur = s & 1;
    const int nxt = cur ^ 1;
    const uint32_t rd_off = lds_base + uint32_t(cur * 4096) + rd_off_base;
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      const uint32_t off = rd_off + uint32_t(mi * 512);
      asm volatile("ds_read_b64 %0, %1\n" : "=v"(a_reg[mi]) : "v"(off) : "memory");
    }
    if (s + 1 < stages) {
      const uint32_t m0 = lds_base + uint32_t(nxt * 4096 + wave * 1024);
      const uint32_t soff = uint32_t((s + 1) * 32);
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds\n"
                   : : "v"(av0), "s"(m0), "s"(ar), "s"(soff) : "memory");
      b_buf[nxt] = wave_active ? bp[(s + 1) * 64] : U32x4{0, 0, 0, 0};
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
    if (wave_active) {
      const U32x4 p = b_buf[cur];
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const I32x2 bv = {static_cast<int>(p[t] & 0xf0f0f0f0u), static_cast<int>((p[t] << 4) & 0xf0f0f0f0u)};
#pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
          acc[mi][t] = mmac_i8(a_reg[mi], bv, acc[mi][t]);
        }
      }
    }
    if (s + 1 < stages) {
      asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier\n" ::: "memory");
    }
  }

  if (!wave_active) return;
  const float* sb_e = sb_ptr + int64_t(expert) * n + tile_n * 64;
  float bs[4][4];
#pragma unroll
  for (int t = 0; t < 4; ++t) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      bs[t][r] = sb_e[t * 16 + cg + 4 * r];
    }
  }

#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
    const int r_local = mi * 16 + row;
    if (r_local < m_valid) {
      const int64_t out_row = int64_t(m_start) + r_local;
      const float as = sa_ptr[out_row] * 0.0625f;
      Out* dst_row = c_ptr + out_row * n + tile_n * 64;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          float value = static_cast<float>(acc[mi][t][r]) * as * bs[t][r];
          dst_row[t * 16 + cg + 4 * r] = w4a8_cvt_out<Out>(value);
        }
      }
    }
  }
}

template <Routing mode, typename Out, typename Count>
__global__ __launch_bounds__(256, 4)
void w4a8_tiled_k32(
    const int8_t* __restrict__ a, const U32x4* __restrict__ b,
    const float* __restrict__ sa, const float* __restrict__ sb,
    Out* __restrict__ c, const Count* __restrict__ layout,
    int rows_or_cap, int experts, int n, int k) {
  extern __shared__ uint8_t smem[];
  const int n_blocks = (n + 255) >> 8;
  int expert = 0, m_start = 0, m_valid = 0, bx = 0;
  if constexpr (mode == Routing::Dense) {
    const int cid = int(blockIdx.x);
    const int m_tile = cid / n_blocks;
    bx = cid - m_tile * n_blocks;
    m_start = m_tile * 128;
    m_valid = min(128, rows_or_cap - m_start);
    if (m_valid <= 0) return;
  } else if constexpr (mode == Routing::Masked) {
    w4a8_lookup_tile<Count, true>(layout, rows_or_cap, experts, n_blocks, int(blockIdx.x), expert, m_start, m_valid, bx);
    if (expert < 0) return;
  } else {
    w4a8_lookup_tile<Count, false>(layout, rows_or_cap, experts, n_blocks, int(blockIdx.x), expert, m_start, m_valid, bx);
    if (expert < 0) return;
  }

  if (m_valid > 64) {
    compute_bm128_k32<Out, 8>(a, b, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem);
  } else if (m_valid > 32) {
    compute_bm128_k32<Out, 4>(a, b, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem);
  } else if (m_valid > 16) {
    compute_bm128_k32<Out, 2>(a, b, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem);
  } else {
    compute_bm128_k32<Out, 1>(a, b, sa, sb, c, expert, m_start, m_valid, bx, n, k, smem);
  }
}


template <typename Out, int M_TILES>
__global__ __launch_bounds__(256, 4)
void w4a8_dense_splitk4_k32(
    const int8_t *__restrict__ a, const U32x4 *__restrict__ b,
    const float *__restrict__ sa, const float *__restrict__ sb,
    Out *__restrict__ c, int rows, int n, int k) {
  constexpr int Splits = 4;
  constexpr int BM = M_TILES * 16;
  const int tile_n = int(blockIdx.x);
  const int m_base = int(blockIdx.y) * BM;
  const int m_valid = min(BM, rows - m_base);
  if (m_valid <= 0) return;

  const int wave = threadIdx.x >> 6;
  const int lane = threadIdx.x & 63;
  const int row = lane & 15;
  const int cg = lane >> 4;
  const int stages = k >> 5;
  extern __shared__ I32x4 k32_red_lds[];

  const U32x4 *bp = b + int64_t(tile_n) * stages * 64 + lane;
  const I32x2 *ap[M_TILES];
#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
    const int rc = min(mi * 16 + row, m_valid - 1);
    ap[mi] = reinterpret_cast<const I32x2 *>(a + int64_t(m_base + rc) * k) + cg;
  }

  I32x4 acc[M_TILES][4];
#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
#pragma unroll
    for (int t = 0; t < 4; ++t) acc[mi][t] = I32x4{0, 0, 0, 0};
  }

  for (int s = wave; s < stages; s += Splits) {
    const U32x4 p = bp[s * 64];
    I32x2 av[M_TILES];
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      av[mi] = ap[mi][s * 4];
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const I32x2 bv = {static_cast<int>(p[t] & 0xf0f0f0f0u), static_cast<int>((p[t] << 4) & 0xf0f0f0f0u)};
#pragma unroll
      for (int mi = 0; mi < M_TILES; ++mi) {
        acc[mi][t] = mmac_i8(av[mi], bv, acc[mi][t]);
      }
    }
  }

  float bs[4][4];
  if (wave == 0) {
    const float *sb_e = sb + tile_n * 64;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        bs[t][r] = sb_e[t * 16 + cg + 4 * r];
      }
    }
  }

#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
    if (wave > 0) {
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        k32_red_lds[((wave - 1) * 4 + t) * 64 + lane] = acc[mi][t];
      }
    }
    __syncthreads();
    if (wave == 0 && (mi * 16 + row) < m_valid) {
#pragma unroll
      for (int q = 0; q < Splits - 1; ++q) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          acc[mi][t] += k32_red_lds[(q * 4 + t) * 64 + lane];
        }
      }
      const int64_t out_row = int64_t(m_base) + mi * 16 + row;
      const float as = sa[out_row] * 0.0625f;
      Out *dst_row = c + out_row * n + tile_n * 64;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          float value = static_cast<float>(acc[mi][t][r]) * as * bs[t][r];
          dst_row[t * 16 + cg + 4 * r] = w4a8_cvt_out<Out>(value);
        }
      }
    }
    if constexpr (M_TILES > 1) {
      if (mi + 1 < M_TILES) __syncthreads();
    }
  }
}

template <typename Out, typename Count>
hipError_t launch(const int8_t *a, const U32x4 *b, const float *sa, const float *sb, Out *c,
    Routes routes, Routing mode, int blocks, int n, int k, hipStream_t stream) {
  const int n_blocks = (n + 255) >> 8;
  const auto *layout = static_cast<const Count *>(routes.layout);
  if (mode == Routing::Dense && routes.input_rows > 0 && routes.input_rows <= 64 && (k % 128 == 0) &&
      (n_blocks * ((routes.input_rows + 127) >> 7) < 64)) {
    const int tile_count = n >> 6;
    if (routes.input_rows <= 16) {
      hipLaunchKernelGGL((w4a8_dense_splitk4_k32<Out, 1>), dim3(tile_count, 1), dim3(256), 12288,
          stream, a, b, sa, sb, c, routes.input_rows, n, k);
    } else if (routes.input_rows <= 32) {
      hipLaunchKernelGGL((w4a8_dense_splitk4_k32<Out, 2>), dim3(tile_count, 1), dim3(256), 12288,
          stream, a, b, sa, sb, c, routes.input_rows, n, k);
    } else {
      const int m_blocks = (routes.input_rows + 63) >> 6;
      hipLaunchKernelGGL((w4a8_dense_splitk4_k32<Out, 4>), dim3(tile_count, m_blocks), dim3(256), 12288,
          stream, a, b, sa, sb, c, routes.input_rows, n, k);
    }
    return hipGetLastError();
  }
  if (mode == Routing::Dense && routes.input_rows >= 32) {
    const int m_tiles = (routes.input_rows + 127) >> 7;
    hipLaunchKernelGGL((w4a8_tiled_k32<Routing::Dense, Out, Count>), dim3(n_blocks * m_tiles), dim3(256), 8192,
        stream, a, b, sa, sb, c, layout, routes.input_rows, 1, n, k);
    return hipGetLastError();
  }
  if (mode == Routing::Contiguous && routes.input_rows >= 32) {
    const int max_m_tiles = (routes.input_rows >> 7) + routes.expert_count;
    hipLaunchKernelGGL((w4a8_tiled_k32<Routing::Contiguous, Out, Count>), dim3(n_blocks * max_m_tiles), dim3(256),
        8192, stream, a, b, sa, sb, c, layout, routes.input_rows, routes.expert_count, n, k);
    return hipGetLastError();
  }
  if (mode == Routing::Masked) {
    const int capacity = routes.input_rows / routes.expert_count;
    if (capacity >= 64) {
      const int max_m_tiles = routes.expert_count * ((capacity + 127) >> 7);
      hipLaunchKernelGGL((w4a8_tiled_k32<Routing::Masked, Out, Count>), dim3(n_blocks * max_m_tiles), dim3(256),
          8192, stream, a, b, sa, sb, c, layout, capacity, routes.expert_count, n, k);
      return hipGetLastError();
    }
  }
  const dim3 grid((n + 255) / 256, blocks, mode == Routing::Indexed ? 1 : routes.expert_count);
  auto kernel = w4a8<Routing::Dense, Out, Count>;
  switch (mode) {
    case Routing::Masked: kernel = w4a8<Routing::Masked, Out, Count>; break;
    case Routing::Contiguous: kernel = w4a8<Routing::Contiguous, Out, Count>; break;
    case Routing::Indexed: kernel = w4a8<Routing::Indexed, Out, Count>; break;
    case Routing::Dense: break;
  }
  hipLaunchKernelGGL(kernel, grid, dim3(256), 0, stream, a, b, sa, sb, c, routes, n, k);
  return hipGetLastError();
}

int dispatch_masked_w4a8(const int8_t *a, const U32x4 *b, const float *sa, const float *sb, void *c,
    const void *counts, int capacity, int experts, int n, int k, int fp16, int count64, hipStream_t stream, bool use_gate_lds) {
  if (experts < 1 || experts > 64 || n != 4096) return hipErrorInvalidValue;
  if (fp16) {
    auto fn = count64 ? launch_masked_split_k<half, int64_t> : launch_masked_split_k<half, int32_t>;
    return fn(a, b, sa, sb, static_cast<half *>(c), counts, capacity, experts, n, k, stream, use_gate_lds);
  }
  auto fn = count64 ? launch_masked_split_k<hip_bfloat16, int64_t> : launch_masked_split_k<hip_bfloat16, int32_t>;
  return fn(a, b, sa, sb, static_cast<hip_bfloat16 *>(c), counts, capacity, experts, n, k, stream, use_gate_lds);
}

} // namespace

extern "C" int humming_masked_w4a8_split_k(const int8_t *a, const U32x4 *b, const float *sa, const float *sb, void *c,
    const void *counts, int capacity, int experts, int n, int k, int fp16, int count64, hipStream_t stream) {
  return dispatch_masked_w4a8(a, b, sa, sb, c, counts, capacity, experts, n, k, fp16, count64, stream, false);
}

extern "C" int humming_masked_w4a8_gate_lds(const int8_t *a, const U32x4 *b, const float *sa, const float *sb, void *c,
    const void *counts, int capacity, int experts, int n, int k, int fp16, int count64, hipStream_t stream) {
  return dispatch_masked_w4a8(a, b, sa, sb, c, counts, capacity, experts, n, k, fp16, count64, stream, true);
}

extern "C" int humming_w4a8(const int8_t *a, const U32x4 *b, const float *sa, const float *sb, void *c,
    const void *layout, const int *sorted, const int *experts, const int *padded,
    int rows, int e, int n, int k, int routing, int blocks, int block_size,
    int top_k, int sorted_capacity, int fp16, int count64, hipStream_t stream) {
  Routes routes{layout, sorted, experts, padded, rows, e, block_size, top_k, sorted_capacity};
  auto mode = static_cast<Routing>(routing);
  if (fp16) {
    auto fn = count64 ? launch<half, int64_t> : launch<half, int32_t>;
    return fn(a, b, sa, sb, static_cast<half *>(c), routes, mode, blocks, n, k, stream);
  }
  auto fn = count64 ? launch<hip_bfloat16, int64_t> : launch<hip_bfloat16, int32_t>;
  return fn(a, b, sa, sb, static_cast<hip_bfloat16 *>(c), routes, mode, blocks, n, k, stream);
}

namespace {
__global__ void pack_w4a8(const uint32_t *src, uint32_t *dst, int n, int k) {
  const int lane = threadIdx.x / 4;
  const int tile = threadIdx.x % 4;
  const int col = blockIdx.x * 64 + tile * 16 + lane % 16;
  const int word = blockIdx.y * 4 + lane / 16;
  const auto index = (static_cast<int64_t>(blockIdx.z) * n + col) * (k / 8) + word;
  const uint32_t v = src[index] ^ 0x88888888u;
  uint32_t packed = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const auto byte = (((v >> (i * 4)) & 15) << 4) | ((v >> (16 + i * 4)) & 15);
    packed |= byte << (8 * i);
  }
  const auto target = ((static_cast<int64_t>(blockIdx.z) * (n / 64) + blockIdx.x) * (k / 32) + blockIdx.y);
  dst[target * 256 + threadIdx.x] = packed;
  return;
}
} // namespace

extern "C" int humming_pack_w4a8(const uint32_t *src, uint32_t *dst, int e, int n, int k, hipStream_t stream) {
  hipLaunchKernelGGL(pack_w4a8, dim3(n / 64, k / 32, e), dim3(256), 0, stream, src, dst, n, k);
  return hipGetLastError();
}
