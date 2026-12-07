# okc: problem=muse_bf16_proj
"""Dense projections and router for Muse Spark Open on 8xH200.

Each shape runs whichever kernel prepare() times fastest under CUDA graph replay with a cold L2. Up to 32 tokens the candidates are a Triton split-K skinny GEMM (the grid covers blocks of output columns and a split of K, the weights are read row-major, as tile-major copies or through TMA descriptors, and the last split of a block adds the partials) and, up to 8 tokens, a CUDA kernel compiled with load_inline that reads losslessly compressed weights. Each BF16 weight is stored in 12 bits: the low byte raw and a 4-bit code (sign and a 3-bit offset into a window of 8 consecutive values of the exponent's top 7 bits, chosen per matrix) that a byte-permute table rebuilds into the high byte in registers. The few weights whose exponent falls outside the window are decoded to a nearby value and corrected exactly by adding (w - w_decoded) * x in FP32. Each CTA of the CUDA kernel owns whole row tiles and the full K: one warp streams its weights and x through a ring of shared-memory stages with bulk copies and mbarriers, four warps decode and multiply on BF16 tensor cores (mma.sync, weight rows on the M side, tokens on the N side) and add their sums through shared memory, and one warp adds the exact corrections for the out-of-window weights. The router reads its FP32 weights as a BF16 hi + lo pair. For 128 and 256 tokens cuBLAS is called in the layout and through the entry point (mm, addmm with a zero bias, bmm) that prepare() times fastest, with a transposed weight copy made when that wins.
"""

import time
from typing import Any, Dict, List, Optional, TypedDict

import torch
import triton
import triton.language as tl

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except Exception:
    TensorDescriptor = None

import os

os.environ.setdefault("DG_JIT_USE_NVRTC", "1")
try:
    import deep_gemm

    _DG = deep_gemm if hasattr(deep_gemm, "bf16_gemm_nt") else None
except Exception:
    _DG = None
# DeepGEMM routes: 0 lets the package pick (cuBLASLt in this version), 1 forces its own deterministic sm90 kernel. Both are raced from 16 tokens up.
_DG_MODES = (0, 1)

# Set to False to skip the search in prepare() and use the first working seed config of each layer (torch.mm for 128 and 256 tokens).
TUNE = True
# Seconds of prepare() after which the remaining shapes only get their first candidate, so prepare() stays inside its limit.
TUNE_BUDGET_S = 150.0
# The default torch.mm is kept unless a candidate is at least this much faster in prepare(), so that timing noise does not move a shape off cuBLAS.
MM_MARGIN = 1.02
# The cuBLAS calls prepare() times for 128 and 256 tokens, as (entry point, weight layout). mm, bmm and lt (addmm with a zero bias, which goes through cuBLASLt) read x @ W.T; t writes W @ x.T into the transposed view of the result; nk is the given [N, K] weight and kn a transposed [K, N] copy. The first is the default, and the others replace it only when faster by MM_MARGIN.
MM_CALLS = (("mm", "nk"), ("mm", "kn"), ("t", "nk"), ("lt", "nk"), ("lt", "kn"), ("bmm", "nk"), ("bmm", "kn"))
# Token counts that get a plan; a call with m tokens uses the plan of the smallest of these that is >= m.
PLAN_TOKENS = (1, 8, 16, 32, 128, 256)
# Kernel modes: DOT puts the activations on the left of tl.dot, SWAP puts the weight tile on the left (which lets Hopper use wgmma), FMA multiplies on CUDA cores.
DOT, SWAP, FMA = 0, 1, 2
# Weight layouts: ROW is the given [N, K], NK and KN are tile-major copies [N/bn, K/bk, bn, bk] and [K/bk, N/bn, bn, bk], TMA reads ROW through a host tensor descriptor.
ROW, NK, KN, TMA = 0, 1, 2, 3
_PART_CAP = 8 << 20  # floats of split-K scratch
_CNT_CAP = 8192  # split-K counters
_SMEM_BYTES = 224 * 1024
_TMA_OK = False  # set in prepare(): Hopper and a Triton with host tensor descriptors



# ---- CUDA mbarrier kernel constants
TILE_ROWS = 16
ITER_K = 64
WINDOW = 8
MAX_ESCAPE_SHARE = 1 / 200


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int      # output width; the unpooler's is 1024 up to 8 tokens (this GPU's slice), else 8192
    k: int
    layer: str  # which weight: "qkv_gate", "o", "pooler", "unpooler" or "router"


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [m, k]
    config: Config


# ---------------------------------------------------------------------------------------------
# CUDA mbarrier kernel: K-complete CTAs over losslessly compressed BF16 weights (up to 8 tokens)
# ---------------------------------------------------------------------------------------------

_CPP = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <vector>
void mb_launch(const void* x, const void* wq, const void* ent, const void* eoff, void* out, int m, const long long* cfg, cudaStream_t stream);
void mb(torch::Tensor x, torch::Tensor wq, torch::Tensor ent, torch::Tensor eoff, torch::Tensor out, std::vector<int64_t> cfg) {
  std::vector<long long> c(cfg.begin(), cfg.end());
  mb_launch(x.data_ptr(), wq.data_ptr(), ent.data_ptr(), eoff.data_ptr(), out.data_ptr(), (int)x.size(0), c.data(), c10::cuda::getCurrentCUDAStream());
}
"""

_CU = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdlib.h>

namespace {

constexpr int BLK = 1536;  // bytes of one packed (16-row tile, 64-k) block: 1024 low bytes, then 512 code bytes
constexpr int SPIN = 1 << 20;

struct MParams {
  const __nv_bfloat16* x;  // [m, kx]
  const unsigned char* wq;  // [nst][ncta][RT][U][BLK]
  const int4* ent;  // escapes sorted by CTA: (row in CTA, k, delta as float bits, 0)
  const int* eoff;  // [ncta + 1] first escape of each CTA
  __nv_bfloat16* out;  // [m, nout]
  int m, nout, nst, kx;
  int sj, sc;  // stride in stages of the stage index and of the CTA index inside wq
  uint32_t ta, tb;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

template <uint32_t SEL>
__device__ __forceinline__ uint32_t prmt_i(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "n"(SEL));
  return d;
}
__device__ __forceinline__ uint32_t prmt_r(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}

__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Rebuilds 8 BF16 weights: cw holds their 8 nibble codes (bit 3 = sign, bits 2..0 = offset into the table ta:tb of high bytes), lw0 / lw1 hold the raw low bytes of the first / last 4. o0 o1 are the first 4 as two BF16 pairs, o2 o3 the last 4.
__device__ __forceinline__ void decode8(uint32_t cw, uint32_t lw0, uint32_t lw1, uint32_t ta, uint32_t tb, uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
  const uint32_t y = cw << 4;
  const uint32_t xm = cw & 0x77777777u;
  const uint32_t xu = xm >> 16;
  const uint32_t h0 = prmt_r(ta, tb, xm) | (prmt_i<0x9D8Cu>(cw, y) & 0x80808080u);
  const uint32_t h1 = prmt_r(ta, tb, xu) | (prmt_i<0xBFAEu>(cw, y) & 0x80808080u);
  o0 = prmt_i<0x5140u>(lw0, h0);
  o1 = prmt_i<0x7362u>(lw0, h0);
  o2 = prmt_i<0x5140u>(lw1, h1);
  o3 = prmt_i<0x7362u>(lw1, h1);
}

__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  uint64_t st;
  asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(st) : "r"(smem_u32(b)) : "memory");
}
// Returns false when the barrier never completed (a safety exit so a bug gives wrong output instead of a hang).
__device__ __forceinline__ bool mbar_wait(uint64_t* b, uint32_t parity) {
  const uint32_t addr = smem_u32(b);
  uint32_t done = 0;
  for (int i = 0; i < SPIN && !done; ++i) {
#if __CUDA_ARCH__ >= 900
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(done) : "r"(addr), "r"(parity) : "memory");
#else
    asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(done) : "r"(addr), "r"(parity) : "memory");
#endif
  }
  return done != 0;
}

// Producer side of one stage for one lane: announce the bytes this lane will copy, copy them, and signal the barrier when they land. On sm_90 the copies are bulk copies that count bytes on the barrier; elsewhere they are 16-byte cp.async copies that arrive on it.
__device__ __forceinline__ void copy_begin(uint64_t* bar, uint32_t bytes) {
#if __CUDA_ARCH__ >= 900
  uint64_t st;
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], %2;" : "=l"(st) : "r"(smem_u32(bar)), "r"(bytes) : "memory");
#endif
}
__device__ __forceinline__ void copy_bytes(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
#if __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
#else
  for (uint32_t c = 0; c < bytes; c += 16) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(dst) + c), "l"((const char*)src + c) : "memory");
#endif
}
__device__ __forceinline__ void copy_end(uint64_t* bar) {
#if __CUDA_ARCH__ < 900
  asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(smem_u32(bar)) : "memory");
#endif
}

template <int MT, int RT, int U, int NS, bool XG>
struct Lay {
  static constexpr int STAGE_W = RT * U * BLK;
  static constexpr int XPITCH = U * 128 + 16;
  static __host__ __device__ int xst(int m) { return XG ? 0 : (m * XPITCH + 127) / 128 * 128; }
  static __host__ __device__ int bar_off(int m) { return NS * STAGE_W + NS * xst(m); }
  static __host__ __device__ int esc_off(int m) { return bar_off(m) + 16 * NS; }
  static __host__ __device__ int total(int m) { return esc_off(m) + RT * 16 * 8 * MT * 4; }
};

// One CTA owns RT tiles of 16 weight rows and the whole K. Warps 0-3 multiply: KS = 4 / RT warps share a tile and take alternate 64-k blocks of each stage. Warp 4 streams the weights into an NS-stage ring with one bulk copy per stage, and also the x rows when XG is false; with XG true the multiply warps read x straight from global memory one stage ahead. Warp 5 applies the exact escape corrections into shared memory.
template <int MT, int RT, int U, int NS, bool XG>
__global__ void __launch_bounds__(192, 2) mb_kernel(const MParams p) {
  using L = Lay<MT, RT, U, NS, XG>;
  constexpr int CW = 4;
  constexpr int KS = CW / RT;
  constexpr int NB = U / KS;
  extern __shared__ __align__(128) unsigned char smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int cta = blockIdx.x, ncta = gridDim.x;
  const int m = p.m;
  const int XST = L::xst(m);
  unsigned char* xring = smem + NS * L::STAGE_W;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::bar_off(m));
  uint64_t* empty = full + NS;
  float* esc = reinterpret_cast<float*>(smem + L::esc_off(m));
  const int NL = min(m, 31);

  if (tid == 0) {
    for (int s = 0; s < NS; ++s) {
      mbar_init(&full[s], XG ? 1 : 1 + NL);
      mbar_init(&empty[s], CW);
    }
#if __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
  }
  __syncthreads();

  float acc[MT][4][4];  // four independent chains per token tile so consecutive MMAs do not wait on each other
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int q = 0; q < 4; ++q) acc[mt][q][0] = acc[mt][q][1] = acc[mt][q][2] = acc[mt][q][3] = 0.f;

  if (warp < CW) {
    const int g = lane >> 2, t = lane & 3;
    const int tile = warp / KS, ws = warp % KS;
    int xoff[MT];
    const char* xp[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int row = min(g + 8 * mt, m - 1);
      xoff[mt] = row * L::XPITCH + t * 32;
      xp[mt] = reinterpret_cast<const char*>(p.x) + (size_t)row * p.kx * 2 + t * 32;
    }
    uint4 xr[XG ? NB : 1][MT][2], xn[XG ? NB : 1][MT][2];
    if constexpr (XG) {
#pragma unroll
      for (int i = 0; i < NB; ++i)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const char* a = xp[mt] + (size_t)(ws + KS * i) * 128;
          xr[i][mt][0] = __ldg(reinterpret_cast<const uint4*>(a));
          xr[i][mt][1] = __ldg(reinterpret_cast<const uint4*>(a + 16));
        }
    }
    int s = 0;
    uint32_t ph = 0;
    for (int j = 0; j < p.nst; ++j) {
      if constexpr (XG) {
        if (j + 1 < p.nst) {
#pragma unroll
          for (int i = 0; i < NB; ++i)
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              const char* a = xp[mt] + ((size_t)(j + 1) * U + ws + KS * i) * 128;
              xn[i][mt][0] = __ldg(reinterpret_cast<const uint4*>(a));
              xn[i][mt][1] = __ldg(reinterpret_cast<const uint4*>(a + 16));
            }
        }
      }
      if (!mbar_wait(&full[s], ph)) break;
      const unsigned char* wb = smem + s * L::STAGE_W + tile * U * BLK;
      const unsigned char* xb = xring + s * XST;
#pragma unroll
      for (int i = 0; i < NB; ++i) {
        const int u = ws + KS * i;
        const unsigned char* blk = wb + u * BLK;
        const uint4 la = *reinterpret_cast<const uint4*>(blk + lane * 16);
        const uint4 lb = *reinterpret_cast<const uint4*>(blk + 512 + lane * 16);
        const uint4 c = *reinterpret_cast<const uint4*>(blk + 1024 + lane * 16);
        uint4 v0[MT], v1[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          if constexpr (XG) {
            v0[mt] = xr[i][mt][0];
            v1[mt] = xr[i][mt][1];
          } else {
            v0[mt] = *reinterpret_cast<const uint4*>(xb + xoff[mt] + u * 128);
            v1[mt] = *reinterpret_cast<const uint4*>(xb + xoff[mt] + u * 128 + 16);
          }
        }
        uint32_t ag[8], ah[8];
        decode8(c.x, la.x, la.y, p.ta, p.tb, ag[0], ag[1], ag[2], ag[3]);
        decode8(c.y, la.z, la.w, p.ta, p.tb, ag[4], ag[5], ag[6], ag[7]);
        decode8(c.z, lb.x, lb.y, p.ta, p.tb, ah[0], ah[1], ah[2], ah[3]);
        decode8(c.w, lb.z, lb.w, p.ta, p.tb, ah[4], ah[5], ah[6], ah[7]);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816(acc[mt][0], ag[0], ah[0], ag[1], ah[1], v0[mt].x, v0[mt].y);
          mma16816(acc[mt][1], ag[2], ah[2], ag[3], ah[3], v0[mt].z, v0[mt].w);
          mma16816(acc[mt][2], ag[4], ah[4], ag[5], ah[5], v1[mt].x, v1[mt].y);
          mma16816(acc[mt][3], ag[6], ah[6], ag[7], ah[7], v1[mt].z, v1[mt].w);
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty[s]);
      if constexpr (XG) {
#pragma unroll
        for (int i = 0; i < NB; ++i)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            xr[i][mt][0] = xn[i][mt][0];
            xr[i][mt][1] = xn[i][mt][1];
          }
      }
      if (++s == NS) { s = 0; ph ^= 1; }
    }
  } else if (warp == CW) {
    int s = 0, rnd = 0;
    for (int j = 0; j < p.nst; ++j) {
      if (rnd > 0 && !mbar_wait(&empty[s], (rnd - 1) & 1)) break;
      if (lane == 0) {
        copy_begin(&full[s], L::STAGE_W);
        copy_bytes(smem + s * L::STAGE_W, p.wq + (size_t)(j * p.sj + cta * p.sc) * L::STAGE_W, L::STAGE_W, &full[s]);
        copy_end(&full[s]);
      } else if (!XG && lane <= NL) {
        const int rows = (m - lane + NL) / NL;
        copy_begin(&full[s], rows * U * 128);
        for (int r = lane - 1; r < m; r += NL) copy_bytes(xring + s * XST + r * L::XPITCH, p.x + (size_t)r * p.kx + (size_t)j * U * 64, U * 128, &full[s]);
        copy_end(&full[s]);
      }
      if (++s == NS) { s = 0; ++rnd; }
    }
  } else {
    for (int i = lane; i < RT * 16 * 8 * MT; i += 32) esc[i] = 0.f;
    __syncwarp();
    for (int e = p.eoff[cta] + lane; e < p.eoff[cta + 1]; e += 32) {
      const int4 q = p.ent[e];
      const float d = __int_as_float(q.z);
      float xv[32];
#pragma unroll
      for (int tk = 0; tk < 32; ++tk) xv[tk] = tk < m ? __bfloat162float(p.x[(size_t)tk * p.kx + q.y]) : 0.f;
#pragma unroll
      for (int tk = 0; tk < 32; ++tk)
        if (tk < m && tk < 8 * MT) atomicAdd(&esc[q.x * (8 * MT) + tk], d * xv[tk]);
    }
  }

  __syncthreads();
  float* red = reinterpret_cast<float*>(smem);
  if (warp < CW) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
      *reinterpret_cast<float4*>(red + ((warp * 32 + lane) * MT + mt) * 4) =
          make_float4(acc[mt][0][0] + acc[mt][1][0] + acc[mt][2][0] + acc[mt][3][0], acc[mt][0][1] + acc[mt][1][1] + acc[mt][2][1] + acc[mt][3][1],
                      acc[mt][0][2] + acc[mt][1][2] + acc[mt][2][2] + acc[mt][3][2], acc[mt][0][3] + acc[mt][1][3] + acc[mt][2][3] + acc[mt][3][3]);
  }
  __syncthreads();
  if (tid < RT * 32) {
    const int r = tid >> 5, gg = (tid & 31) >> 2, tt = tid & 3;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      float sv[4] = {0.f, 0.f, 0.f, 0.f};
      for (int k = 0; k < KS; ++k) {
        const float4 v = *reinterpret_cast<const float4*>(red + (((r * KS + k) * 32 + (tid & 31)) * MT + mt) * 4);
        sv[0] += v.x; sv[1] += v.y; sv[2] += v.z; sv[3] += v.w;
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int tok = 8 * mt + 2 * tt + c;
          const int row = gg + 8 * h;
          if (tok < m) p.out[(size_t)tok * p.nout + (cta * RT + r) * 16 + row] = __float2bfloat16_rn(sv[h * 2 + c] + esc[(r * 16 + row) * (8 * MT) + 8 * mt + 2 * tt + c]);
        }
      }
    }
  }
}

template <int MT, int RT, int U, int NS, bool XG>
void launch(const MParams& p, int grid, cudaStream_t stream) {
  auto kern = mb_kernel<MT, RT, U, NS, XG>;
  const int smem = Lay<MT, RT, U, NS, XG>::total(p.m);
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  kern<<<grid, 192, smem, stream>>>(p);
}

template <int MT, int RT, int U, bool XG, bool SIX>
bool pick(const MParams& p, int ns, int grid, cudaStream_t stream) {
  if (ns == 3) launch<MT, RT, U, 3, XG>(p, grid, stream);
  else if (ns == 4) launch<MT, RT, U, 4, XG>(p, grid, stream);
  else if (SIX && ns == 6) launch<MT, RT, U, SIX ? 6 : 4, XG>(p, grid, stream);
  else return false;
  return true;
}

}  // namespace

// cfg: mt, rt, u, ns, ncta, nst, kx, nout, ta, tb, stage_major, x_from_global
void mb_launch(const void* x, const void* wq, const void* ent, const void* eoff, void* out, int m, const long long* cfg, cudaStream_t stream) {
  MParams p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x);
  p.wq = reinterpret_cast<const unsigned char*>(wq);
  p.ent = reinterpret_cast<const int4*>(ent);
  p.eoff = reinterpret_cast<const int*>(eoff);
  p.out = reinterpret_cast<__nv_bfloat16*>(out);
  p.m = m;
  const int mt = (int)cfg[0], rt = (int)cfg[1], u = (int)cfg[2], ns = (int)cfg[3], ncta = (int)cfg[4];
  p.nst = (int)cfg[5];
  p.kx = (int)cfg[6];
  p.nout = (int)cfg[7];
  p.ta = (uint32_t)cfg[8];
  p.tb = (uint32_t)cfg[9];
  const bool stage_major = cfg[10] != 0;
  p.sj = stage_major ? ncta : 1;
  p.sc = stage_major ? 1 : p.nst;
  const bool xg = cfg[11] != 0;
  bool ok = false;
  if (m > 8 * mt) abort();
#define D(MT_, RT_, U_, XG_, SIX_) \
  if (!ok && mt == MT_ && rt == RT_ && u == U_ && xg == XG_) ok = pick<MT_, RT_, U_, XG_, SIX_>(p, ns, ncta, stream)
  D(1, 1, 8, false, true); D(1, 1, 8, true, true);
  D(1, 1, 16, false, false); D(1, 1, 16, true, false);
  D(1, 2, 4, false, true); D(1, 2, 4, true, true);
  D(1, 2, 8, true, false); D(1, 4, 4, true, false);
  D(2, 1, 8, true, false); D(2, 2, 4, true, false); D(2, 2, 8, true, false); D(2, 4, 4, true, false);
  D(4, 1, 8, true, false); D(4, 2, 4, true, false); D(4, 2, 8, true, false); D(4, 4, 4, true, false);
#undef D
  if (!ok) abort();
}
"""

_EXT = None
_EXT_ERROR = ""


def _build(name: str = "okc_bf16_mb5"):
    from torch.utils.cpp_extension import load_inline

    major, minor = torch.cuda.get_device_capability()
    arch = "90a" if major == 9 else f"{major}{minor}"
    flags = ["-O3", "-gencode", f"arch=compute_{arch},code=sm_{arch}"]
    return load_inline(name, cpp_sources=_CPP, cuda_sources=_CU, functions=["mb"], extra_cuda_cflags=flags, verbose=False)


def _get_ext():
    global _EXT, _EXT_ERROR
    if _EXT is None:
        try:
            _EXT = _build()
        except Exception as e:  # without the extension every shape keeps its Triton / cuBLAS plan
            _EXT_ERROR = f"{type(e).__name__}: {str(e)[:300]}"
            print(f"[cuda] build failed: {_EXT_ERROR}")
    return _EXT


class Pack:
    """One matrix in compressed form: stream is [nt, ki, 1536] bytes, ta / tb the high-byte table, and rows / ks / delta the weights outside the code window (global row, global k, exact correction)."""

    def __init__(self, stream, nt, ki, k, ta, tb, rows, ks, delta):
        self.stream, self.nt, self.ki, self.k, self.ta, self.tb = stream, nt, ki, k, ta, tb
        self.rows, self.ks, self.delta = rows, ks, delta


class MbPack:
    """A Pack rearranged for the mbarrier kernel: wq is [stage][cta][tile][block] bytes, ent / eoff the escapes sorted by CTA."""

    def __init__(self, wq, ent, eoff, ncta, nst, rt, u, sm, k, ta, tb):
        self.wq, self.ent, self.eoff, self.ncta, self.nst, self.rt, self.u, self.sm, self.k, self.ta, self.tb = wq, ent, eoff, ncta, nst, rt, u, sm, k, ta, tb


def _tables(base: int):
    ta = (base * 0x01010101 + 0x03020100) & 0xFFFFFFFF
    tb = (ta + 0x04040404) & 0xFFFFFFFF
    return ta, tb


def _pack_weight(w: torch.Tensor) -> Optional[Pack]:
    """Packs a bf16 [N, K] matrix into per (16-row tile, 64-k block) 1024 low bytes plus 512 bytes of 4-bit codes in the layout of the MMA A fragment. Returns None when too many weights fall outside the code window or a correction is not exact in FP32."""
    n, k = w.shape
    if n % TILE_ROWS or k % ITER_K:
        return None
    nt, ki = n // TILE_ROWS, k // ITER_K
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    pe = (u >> 8) & 0x7F
    hist = torch.bincount(pe.flatten(), minlength=128)
    cover = hist.unfold(0, WINDOW, 1).sum(1)
    base = int(cover.argmax())
    if int(hist.sum() - cover[base]) > w.numel() * MAX_ESCAPE_SHARE:
        return None
    sign = (u >> 15) & 1
    off = (pe - base).clamp_(0, WINDOW - 1)
    code = ((sign << 3) | off).to(torch.uint8)
    dec = (sign << 15) | ((base + off) << 8) | (u & 0xFF)
    dec_f = ((dec ^ 0x8000) - 0x8000).to(torch.int16).view(torch.bfloat16).float()
    w_f = w.float()
    esc = (pe < base) | (pe > base + WINDOW - 1)
    rows, ks = esc.nonzero(as_tuple=True)
    delta = w_f[rows, ks] - dec_f[rows, ks]
    if not bool(torch.isfinite(delta).all()) or not bool((dec_f[rows, ks] + delta == w_f[rows, ks]).all()) or not bool(((dec_f == w_f) | esc).all()):
        return None
    keep = delta != 0
    rows, ks, delta = rows[keep], ks[keep], delta[keep]
    low = (u & 0xFF).to(torch.uint8).view(nt, 2, 8, ki, 4, 4, 4).permute(0, 3, 1, 2, 4, 5, 6).reshape(nt, ki, 1024)
    c = code.view(nt, 2, 8, ki, 4, 4, 4).permute(0, 3, 2, 4, 1, 5, 6).reshape(nt, ki, 32, 2, 8, 2)
    codes = (c[..., 0] | (c[..., 1] << 4)).reshape(nt, ki, 512)
    ta, tb = _tables(base)
    return Pack(torch.cat([low, codes], dim=2).contiguous(), nt, ki, k, ta, tb, rows, ks, delta)


def _mb_layout(pack: Pack, rt: int, u: int, sm: int) -> Optional[MbPack]:
    """Arranges a Pack for CTAs of rt tiles and stages of u blocks: stage j of CTA c is one contiguous chunk, stored stage after stage across all CTAs when sm is 1 and CTA after CTA when sm is 0. Returns None when the tiles or blocks do not divide evenly."""
    if pack.nt % rt or pack.ki % u:
        return None
    ncta, nst = pack.nt // rt, pack.ki // u
    wq = pack.stream.view(ncta, rt, nst, u, 1536).permute(*((2, 0, 1, 3, 4) if sm else (0, 2, 1, 3, 4))).contiguous()
    cta = pack.rows // (TILE_ROWS * rt)
    order = torch.argsort(cta, stable=True)
    cta, rows, ks, delta = cta[order], pack.rows[order], pack.ks[order], pack.delta[order]
    counts = torch.bincount(cta, minlength=ncta)
    eoff = torch.zeros(ncta + 1, dtype=torch.int32, device=wq.device)
    eoff[1:] = torch.cumsum(counts, 0)
    ent = torch.zeros((max(int(rows.numel()), 1), 4), dtype=torch.int32, device=wq.device)
    if rows.numel():
        ent[: rows.numel(), 0] = (rows - cta * TILE_ROWS * rt).to(torch.int32)
        ent[: rows.numel(), 1] = ks.to(torch.int32)
        ent[: rows.numel(), 2] = delta.contiguous().view(torch.int32)
    return MbPack(wq, ent, eoff, ncta, nst, rt, u, sm, pack.k, pack.ta, pack.tb)


def _launch_mb(x: torch.Tensor, mp: MbPack, nout: int, ns: int, xg: int) -> torch.Tensor:
    out = torch.empty((x.shape[0], nout), dtype=torch.bfloat16, device=x.device)
    _EXT.mb(x, mp.wq, mp.ent, mp.eoff, out, [_mb_mt(x.shape[0]), mp.rt, mp.u, ns, mp.ncta, mp.nst, mp.k, nout, mp.ta, mp.tb, mp.sm, xg])
    return out


# ---------------------------------------------------------------------------------------------- router kernel (up to 32 tokens)
# out[m, 256] fp32 = x[m, 8192] bf16 . W[256, 8192] fp32, with W as a bf16 hi + lo pair. The grid is 8 row tiles of 32 rows x S splits of K; each CTA stages its x slice in shared memory, four warps split the CTA's K range and run mma.sync.m16n8k16 (weight rows on the M side, tokens on the N side, hi and lo into one fp32 accumulator) from fragment-ordered weights, the warps add their sums through shared memory, the CTA writes a partial tile, and the last CTA of a row tile to arrive adds the S partials in split order and writes the output.
_ROUTER_CPP = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
void router_launch(const void* x, const void* wq, void* part, void* cnt, void* out, int m, int splits, cudaStream_t stream);
void router(torch::Tensor x, torch::Tensor wq, torch::Tensor part, torch::Tensor cnt, torch::Tensor out, int64_t splits) {
  router_launch(x.data_ptr(), wq.data_ptr(), part.data_ptr(), cnt.data_ptr(), out.data_ptr(), (int)x.size(0), (int)splits, c10::cuda::getCurrentCUDAStream());
}
"""

_ROUTER_CU = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int K_TOTAL = 8192, N_ROWS = 256, ROW_TILE = 32, ROW_TILES = N_ROWS / ROW_TILE, THREADS = 128;

__device__ __forceinline__ void mma16816(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// NT = token tiles of 8, KT = k tiles of 16 per warp (the CTA covers 4 * KT * 16 of K). wq layout: [row tile][k tile of 16][row group of 16][lane][hi, lo][8 bf16], 32 bytes per lane per (k tile, group). Every weight load of the CTA is issued before x is staged, so the CTA waits for about one memory round trip in all.
template <int NT, int KT>
__global__ void __launch_bounds__(THREADS) router_kernel(const uint4* __restrict__ wq, const __nv_bfloat16* __restrict__ x, float* __restrict__ part, int* __restrict__ cnt, float* __restrict__ out, int m) {
  extern __shared__ __align__(16) unsigned char smem[];
  constexpr int MT = NT * 8, KW = KT * 16, KC = 4 * KW;
  constexpr int SPLITS = K_TOTAL / KC;
  const int r = blockIdx.x, s = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  constexpr int XS = KC + 8;
  const uint4* wp = wq + ((((size_t)r * (K_TOTAL / 16) + (s * KC + warp * KW) / 16) * 2) * 32 + lane) * 2;
  uint4 a[KT][4];
#pragma unroll
  for (int i = 0; i < KT; ++i) {
    const uint4* p = wp + (size_t)i * 128;
    a[i][0] = p[0]; a[i][1] = p[1]; a[i][2] = p[64]; a[i][3] = p[65];
  }
  __nv_bfloat16* xsm = reinterpret_cast<__nv_bfloat16*>(smem);
  constexpr int CHUNKS = KC / 8;
  for (int i = threadIdx.x; i < MT * CHUNKS; i += THREADS) {
    int row = i / CHUNKS, c = i - row * CHUNKS;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (row < m) v = *reinterpret_cast<const uint4*>(x + (size_t)row * K_TOTAL + (size_t)s * KC + c * 8);
    *reinterpret_cast<uint4*>(xsm + row * XS + c * 8) = v;
  }
  __syncthreads();
  float acc[2][NT][4];
#pragma unroll
  for (int g = 0; g < 2; ++g)
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[g][n][c] = 0.f;
#pragma unroll
  for (int i = 0; i < KT; ++i) {
    const int kl = warp * KW + i * 16 + (lane & 3) * 2;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      const __nv_bfloat16* xp = xsm + (n * 8 + (lane >> 2)) * XS + kl;
      uint32_t b0 = *reinterpret_cast<const uint32_t*>(xp);
      uint32_t b1 = *reinterpret_cast<const uint32_t*>(xp + 8);
      mma16816(acc[0][n], a[i][0], b0, b1);
      mma16816(acc[0][n], a[i][1], b0, b1);
      mma16816(acc[1][n], a[i][2], b0, b1);
      mma16816(acc[1][n], a[i][3], b0, b1);
    }
  }
  __syncthreads();
  float* red = reinterpret_cast<float*>(smem);  // [warp][g][n][lane][4]
#pragma unroll
  for (int g = 0; g < 2; ++g)
#pragma unroll
    for (int n = 0; n < NT; ++n)
      *reinterpret_cast<float4*>(red + (((warp * 2 + g) * NT + n) * 32 + lane) * 4) = make_float4(acc[g][n][0], acc[g][n][1], acc[g][n][2], acc[g][n][3]);
  __syncthreads();
  float* my_part = part + ((size_t)s * ROW_TILES + r) * ROW_TILE * MT;
  for (int i = threadIdx.x; i < ROW_TILE * MT; i += THREADS) {
    int row = i / MT, tok = i - row * MT;
    int g = row >> 4, rr = row & 15, ln = (rr & 7) * 4 + ((tok & 7) >> 1), c = (rr >> 3) * 2 + (tok & 1), n = tok >> 3;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) v += red[(((w * 2 + g) * NT + n) * 32 + ln) * 4 + c];
    my_part[i] = v;
  }
  __threadfence();
  __syncthreads();
  __shared__ int last;
  if (threadIdx.x == 0) last = atomicAdd(cnt + r, 1) == SPLITS - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  for (int i = threadIdx.x; i < ROW_TILE * MT; i += THREADS) {
    float v = 0.f;
    for (int q = 0; q < SPLITS; ++q) v += __ldcg(part + ((size_t)q * ROW_TILES + r) * ROW_TILE * MT + i);
    int row = i / MT, tok = i - row * MT;
    if (tok < m) out[(size_t)tok * N_ROWS + r * ROW_TILE + row] = v;
  }
  if (threadIdx.x == 0) cnt[r] = 0;
}

template <int NT, int KT>
void launch(const void* x, const void* wq, void* part, void* cnt, void* out, int m, cudaStream_t stream) {
  static bool attr = false;
  constexpr int KC = 4 * KT * 16, SPLITS = K_TOTAL / KC;
  const int x_bytes = NT * 8 * (KC + 8) * 2, red_bytes = 4 * 2 * NT * 32 * 4 * 4;
  const int smem = x_bytes > red_bytes ? x_bytes : red_bytes;
  if (!attr) {
    int dev = 0, cap = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&cap, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, router_kernel<NT, KT>);
    cudaFuncSetAttribute(router_kernel<NT, KT>, cudaFuncAttributeMaxDynamicSharedMemorySize, cap - (int)fa.sharedSizeBytes);
    attr = true;
  }
  router_kernel<NT, KT><<<dim3(ROW_TILES, SPLITS), THREADS, smem, stream>>>(reinterpret_cast<const uint4*>(wq), reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<float*>(part), reinterpret_cast<int*>(cnt), reinterpret_cast<float*>(out), m);
}

template <int NT>
void launch_kt(const void* x, const void* wq, void* part, void* cnt, void* out, int m, int kt, cudaStream_t stream) {
  if (kt == 2) launch<NT, 2>(x, wq, part, cnt, out, m, stream);
  else if (kt == 4) launch<NT, 4>(x, wq, part, cnt, out, m, stream);
  else launch<NT, 8>(x, wq, part, cnt, out, m, stream);
}
}  // namespace

// splits must be 16, 32 or 64 (k tiles per warp 8, 4 or 2).
void router_launch(const void* x, const void* wq, void* part, void* cnt, void* out, int m, int splits, cudaStream_t stream) {
  const int nt = (m + 7) / 8, kt = K_TOTAL / splits / 64;
  if (nt <= 1) launch_kt<1>(x, wq, part, cnt, out, m, kt, stream);
  else if (nt == 2) launch_kt<2>(x, wq, part, cnt, out, m, kt, stream);
  else if (nt == 3) launch_kt<3>(x, wq, part, cnt, out, m, kt, stream);
  else launch_kt<4>(x, wq, part, cnt, out, m, kt, stream);
}
"""

_RT = None
_RT_ERROR = ""
# K splits of the router kernel raced in prepare() (the CTA count is 8 x splits; 16, 32 or 64 only).
_RT_SPLITS = (16, 32, 64)
_RT_CNT_OFFSET = 4096  # counters of the router kernel live past the Triton kernels' counters in state["cnt"]


def _build_router():
    global _RT, _RT_ERROR
    if _RT is None and not _RT_ERROR:
        from torch.utils.cpp_extension import load_inline

        try:
            major, minor = torch.cuda.get_device_capability()
            arch = "90a" if major == 9 else f"{major}{minor}"
            _RT = load_inline("okc_bf16_router3", cpp_sources=_ROUTER_CPP, cuda_sources=_ROUTER_CU, functions=["router"], extra_cuda_cflags=["-O3", "-gencode", f"arch=compute_{arch},code=sm_{arch}"], verbose=False)
        except Exception as e:
            _RT_ERROR = f"{type(e).__name__}: {str(e)[:300]}"
            print(f"[router] build failed: {_RT_ERROR}")
    return _RT


def _pack_router(hi: torch.Tensor, lo: torch.Tensor) -> torch.Tensor:
    """Fragment-ordered copy of the bf16 hi and lo router weights [256, 8192]: [row tile of 32][k tile of 16][row group of 16][lane][hi, lo][8 values], so one lane's mma.m16n8k16 A fragment is 16 contiguous bytes.

    Within a 16 x 16 tile (row i, column j) lane (i % 8) * 4 + (j % 8) / 2 holds the value at position (j / 8) * 2 + i / 8 as element j % 2 of a pair."""

    def frag(w):
        t = w.reshape(8, 2, 2, 8, 512, 2, 4, 2)  # row tile, group, i/8, i%8, k tile, j/8, (j%8)/2, j%2
        return t.permute(0, 4, 1, 3, 6, 5, 2, 7).reshape(8, 512, 2, 32, 8)

    return torch.stack([frag(hi), frag(lo)], dim=4).contiguous()  # [8, 512, 2, 32, 2, 8]


def _launch_router(cfg, x: torch.Tensor, state) -> torch.Tensor:
    out = torch.empty((x.shape[0], 256), dtype=torch.float32, device=x.device)
    _RT.router(x, state["router_pack"], state["part"], state["cnt"][_RT_CNT_OFFSET:], out, cfg[1])
    return out


def _router_finalists(state, tokens: int, check) -> list:
    """The ("rt", splits) settings of the router kernel that pass check for this token count."""
    if _RT is None or tokens > 32 or "router_pack" not in state:
        return []
    return [("rt", sp) for sp in _RT_SPLITS if check(("rt", sp))]



# ---------------------------------------------------------------------------------------------- cluster K-split wgmma kernel (up to 32 tokens)
# out[m, N] bf16 = x[m, K] bf16 . W[N, K] bf16. A cluster of C CTAs owns RT weight rows (RT / 64 warpgroups); CTA c owns the K slice [c K/C, (c+1) K/C). The consumer warps first write the CTA's x slice into shared memory in the wgmma B layout (8-token x 16-byte core matrices, k permuted the same way as the weight stream), then a producer warp streams the CTA's BF16 weights through an NS-stage ring (one bulk copy per stage from a per-CTA contiguous, fragment-ordered copy made in prepare()) while each warpgroup runs wgmma.mma_async m64nNk16 with A from registers (its 64 rows, loaded from the stage) and B from the resident x. The partial sums of the C CTAs are added through distributed shared memory.
_WG_CPP = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <string>
std::string wg_launch(const void* x, const void* wq, const void* ent, const void* eoff, void* out, int m, int n, int k, int variant, int ns, int64_t ta, int64_t tb, int dbg, int hilo, cudaStream_t stream);
void wg(torch::Tensor x, torch::Tensor wq, torch::Tensor ent, torch::Tensor eoff, torch::Tensor out, int64_t variant, int64_t ns, int64_t ta, int64_t tb, int64_t dbg, int64_t hilo) {
  std::string err = wg_launch(x.data_ptr(), wq.data_ptr(), ent.data_ptr(), eoff.data_ptr(), out.data_ptr(), (int)x.size(0), (int)out.size(1), (int)x.size(1), (int)variant, (int)ns, ta, tb, (int)dbg, (int)hilo, c10::cuda::getCurrentCUDAStream());
  TORCH_CHECK(err.empty(), "wg: ", err);
}
"""

_WG_CU = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <string>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

namespace {
constexpr int SPIN = 1 << 22;

struct WParams {
  CUtensorMap xmap;         // x [m, k] as a 2-D bf16 tensor map, box [TOK tokens][64 k], 128-byte swizzle, rows past m read as zero
  const __nv_bfloat16* x;   // [m, k] (escape corrections only)
  const unsigned char* wq;  // [ncl][C][nst][STAGE bytes]
  const int4* ent;          // 12-bit only: escapes sorted by CTA, (row in cluster, k, delta as float bits, 0)
  const int* eoff;          // 12-bit only: [ncl * C + 1] first escape of each CTA
  void* out;                // [m, n] bf16, or fp32 when hilo is set
  int m, n, k, nst, ns;
  int hilo;                 // router: each RT-row tile holds RT/2 hi rows then their lo rows; the epilogue adds the pair and writes fp32 to n = RT/2 columns per cluster
  uint32_t ta, tb;          // 12-bit only: high-byte tables
  int dbg;                  // diagnostic bits (results wrong when set): 1 skip x staging, 2 skip wgmma, 4 skip the cluster reduce, 8 skip the escape warp
};

template <uint32_t SEL>
__device__ __forceinline__ uint32_t prmt_i(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "n"(SEL));
  return d;
}
__device__ __forceinline__ uint32_t prmt_r(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
// Rebuilds 8 BF16 weights from their 8 nibble codes cw (bit 3 sign, bits 2..0 offset into the high-byte table ta:tb) and raw low bytes lw0 / lw1 (first / last 4): o0 o1 are the first 4 as BF16 pairs, o2 o3 the last 4.
__device__ __forceinline__ void decode8(uint32_t cw, uint32_t lw0, uint32_t lw1, uint32_t ta, uint32_t tb, uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
  const uint32_t y = cw << 4;
  const uint32_t xm = cw & 0x77777777u;
  const uint32_t xu = xm >> 16;
  const uint32_t h0 = prmt_r(ta, tb, xm) | (prmt_i<0x9D8Cu>(cw, y) & 0x80808080u);
  const uint32_t h1 = prmt_r(ta, tb, xu) | (prmt_i<0xBFAEu>(cw, y) & 0x80808080u);
  o0 = prmt_i<0x5140u>(lw0, h0);
  o1 = prmt_i<0x7362u>(lw0, h0);
  o2 = prmt_i<0x5140u>(lw1, h1);
  o3 = prmt_i<0x7362u>(lw1, h1);
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  uint64_t st;
  asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(st) : "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ bool mbar_wait(uint64_t* b, uint32_t parity) {
  const uint32_t addr = smem_u32(b);
  uint32_t done = 0;
  // test_wait polls without suspending the thread; try_wait parks it and the wake-up after the phase completes costs a few hundred cycles per stage.
  for (int i = 0; i < SPIN && !done; ++i)
    asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(done) : "r"(addr), "r"(parity) : "memory");
  return done != 0;
}
__device__ __forceinline__ void expect_tx(uint64_t* bar, uint32_t bytes) {
  uint64_t st;
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], %2;" : "=l"(st) : "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void copy_bulk(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// One box of the 2-D tensor map (k0 along the inner dimension, row 0 along the outer) into dst, counted on bar.
__device__ __forceinline__ void copy_tile(void* dst, const CUtensorMap* map, int k0, int row0, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               ::"r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(k0), "r"(row0), "r"(smem_u32(bar)) : "memory");
}

// Shared memory matrix descriptor for a K-major operand tile in the 128-byte swizzled layout (rows of 128 bytes, 8-row atoms of 1024 bytes): the start address in 16-byte units, LBO 1 (unused for this layout), SBO 1024 bytes, layout type 1.
__device__ __forceinline__ uint64_t make_desc_sw128(const void* p) {
  uint64_t d = (uint64_t)((smem_u32(p) & 0x3FFFFu) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); }

// D[64 x 8 MT] += A[64 x 16] (registers, one 16-row tile per warp in the mma.m16n8k16 A layout) . B[16 x 8 MT] (shared memory descriptor).
template <int MT>
__device__ __forceinline__ void wgmma_rs(float* d, const uint4& a, uint64_t desc);
template <>
__device__ __forceinline__ void wgmma_rs<1>(float* d, const uint4& a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1));
}
template <>
__device__ __forceinline__ void wgmma_rs<2>(float* d, const uint4& a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1));
}
template <>
__device__ __forceinline__ void wgmma_rs<4>(float* d, const uint4& a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1));
}

// MT token tiles of 8 (TOK tokens per x tile), NT x tiles per CTA (NT * TOK tokens in all), RT rows per cluster (RT / 64 warpgroups), C CTAs per cluster, U 64-k blocks per stage, Q12: weights in the 12-bit stream (1536 bytes per 16-row tile and 64-k block, with an escape warp) instead of BF16 (2048 bytes).
template <int MT, int NT, int RT, int C, int U, bool Q12>
struct WLay {
  static constexpr int W = RT / 16, G = RT / 64, THREADS = 32 * (W + 1 + (Q12 ? 1 : 0)), BLK = Q12 ? 1536 : 2048, STAGE = RT / 16 * U * BLK, TOK = MT * 8, BTILE = TOK * 32;  // BTILE: bytes of one 16-k B tile
  static constexpr int XTILE = TOK * 128, XST = U * NT * XTILE, NTOK = NT * TOK;  // bytes of one [TOK][64 k] x tile and of one stage's x
  static_assert(!Q12 || NT == 1, "the escape warp maps lanes to tokens, so 12-bit variants take one x tile");
  static __host__ __device__ int xbytes(int ns) { return ns * XST; }
  static __host__ __device__ int bar_off(int k, int ns) { return xbytes(ns) + ns * STAGE; }
  static __host__ __device__ int esc_off(int k, int ns) { return bar_off(k, ns) + 16 * ns; }
  static __host__ __device__ int total(int k, int ns) { return esc_off(k, ns) + (Q12 ? RT * TOK * 4 : 0); }
};

template <int MT, int NT, int RT, int C, int U, bool Q12>
__global__ void __launch_bounds__(WLay<MT, NT, RT, C, U, Q12>::THREADS, (NT > 1 || RT > 64) ? 1 : 2) wg_kernel(const __grid_constant__ WParams p) {
  using L = WLay<MT, NT, RT, C, U, Q12>;
  constexpr int W = L::W, TOK = L::TOK, NTOK = L::NTOK;
  extern __shared__ __align__(1024) unsigned char smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int cl = blockIdx.x / C, c = blockIdx.x % C;
  const int tok0 = blockIdx.y * NTOK;  // first token of this CTA's token group
  const int m = p.m - tok0, k = p.k, ks = k / C, ns = p.ns, nst = (p.dbg & 32) ? 0 : p.nst;
  unsigned char* xb = smem;
  unsigned char* ring = smem + L::xbytes(ns);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::bar_off(k, ns));
  uint64_t* empty = full + ns;
  float* esc = reinterpret_cast<float*>(smem + L::esc_off(k, ns));

  if (tid == 0) {
    for (int s = 0; s < ns; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], W);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  // Four accumulator chains, one per 16-k step of a 64-k block: an m64n32k16 wgmma finishes its tensor work in about 32 cycles but a dependent one on the same accumulator waits for the full latency, so one chain issues at a quarter of the rate.
  float acc[4][NT][MT * 4];
#pragma unroll
  for (int q = 0; q < 4; ++q)
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int i = 0; i < MT * 4; ++i) acc[q][t][i] = 0.f;

  if (Q12 && warp == W + 1) {
    // Exact corrections for the weights outside the code window: esc[row][token] += (w - w_decoded) * x[token][k].
    for (int i = lane; i < RT * TOK; i += 32) esc[i] = 0.f;
    __syncwarp();
    const int cta = cl * C + c;
    // Lane = token, eight escapes per batch so their x loads are in flight together; no two lanes touch the same word, so plain adds suffice.
    if (!(p.dbg & 8)) {
      const int end = p.eoff[cta + 1];
      for (int e0 = p.eoff[cta]; e0 < end; e0 += 8) {
        int row[8];
        float dx[8];
#pragma unroll
        for (int b = 0; b < 8; ++b) {
          const int e = e0 + b;
          const int4 q = e < end ? p.ent[e] : make_int4(0, 0, 0, 0);
          row[b] = q.x;
          dx[b] = (e < end && lane < m && lane < TOK) ? __int_as_float(q.z) * __bfloat162float(p.x[(size_t)(tok0 + lane) * k + q.y]) : 0.f;
        }
#pragma unroll
        for (int b = 0; b < 8; ++b)
          if (e0 + b < end && lane < TOK) esc[row[b] * TOK + lane] += dx[b];
      }
    }
  } else if (warp == W) {
    if (lane == 0) {
      const unsigned char* src = p.wq + ((size_t)(cl * C + c) * nst) * L::STAGE;
      const bool with_x = !(p.dbg & 1), with_w = !(p.dbg & 16);
      int s = 0, rnd = 0;
      for (int j = 0; j < nst; ++j) {
        if (rnd > 0 && !mbar_wait(&empty[s], (rnd - 1) & 1)) break;
        expect_tx(&full[s], (with_w ? L::STAGE : 0) + (with_x ? L::XST : 0));
        if (with_w) copy_bulk(ring + s * L::STAGE, src + (size_t)j * L::STAGE, L::STAGE, &full[s]);
        if (with_x)
#pragma unroll
          for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int u = 0; u < U; ++u) copy_tile(xb + s * L::XST + (t * U + u) * L::XTILE, &p.xmap, c * ks + (j * U + u) * 64, tok0 + t * TOK, &full[s]);
        if (++s == ns) { s = 0; ++rnd; }
      }
    }
  } else {
    int s = 0, ps = -1;  // ps: stage whose wgmma group may still be running
    uint32_t ph = 0;
    uint4 a[2][U][4];    // two fragment sets, since the previous stage's wgmma group reads its set until wait_group retires it
    bool live = true;
    for (int j0 = 0; j0 < nst && live; j0 += 2) {
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        if (j0 + b >= nst || !live) break;
        if (!mbar_wait(&full[s], ph)) { live = false; break; }
        const unsigned char* st = ring + s * L::STAGE;
        if constexpr (Q12) {
#pragma unroll
          for (int u = 0; u < U; ++u) {
            const unsigned char* blk = st + (u * W + warp) * 1536;
            const uint4 la = *reinterpret_cast<const uint4*>(blk + lane * 16);
            const uint4 lb = *reinterpret_cast<const uint4*>(blk + 512 + lane * 16);
            const uint4 cw = *reinterpret_cast<const uint4*>(blk + 1024 + lane * 16);
            uint32_t ag[8], ah[8];
            decode8(cw.x, la.x, la.y, p.ta, p.tb, ag[0], ag[1], ag[2], ag[3]);
            decode8(cw.y, la.z, la.w, p.ta, p.tb, ag[4], ag[5], ag[6], ag[7]);
            decode8(cw.z, lb.x, lb.y, p.ta, p.tb, ah[0], ah[1], ah[2], ah[3]);
            decode8(cw.w, lb.z, lb.w, p.ta, p.tb, ah[4], ah[5], ah[6], ah[7]);
#pragma unroll
            for (int q = 0; q < 4; ++q) a[b][u][q] = make_uint4(ag[2 * q], ah[2 * q], ag[2 * q + 1], ah[2 * q + 1]);
          }
        } else {
#pragma unroll
          for (int u = 0; u < U; ++u)
#pragma unroll
            for (int q = 0; q < 4; ++q) a[b][u][q] = *reinterpret_cast<const uint4*>(st + ((u * 4 + q) * W + warp) * 512 + lane * 16);
        }
        if (!(p.dbg & 2)) {
          wg_fence();
#pragma unroll
          for (int u = 0; u < U; ++u)
#pragma unroll
            for (int t = 0; t < NT; ++t) {
              const uint64_t d0 = make_desc_sw128(xb + s * L::XST + (t * U + u) * L::XTILE);
#pragma unroll
              for (int q = 0; q < 4; ++q) wgmma_rs<MT>(acc[q][t], a[b][u][q], d0 + 2 * q);  // 16 k = 32 bytes further into the swizzle atom
            }
          wg_commit();
          wg_wait1();  // the previous stage's group has retired; this stage's may still run while the next fragments load
        } else {
          acc[0][0][0] += __uint_as_float(a[b][0][0].x & 0x7FFFu);
        }
        if (ps >= 0) {
          __syncwarp();
          if (lane == 0) mbar_arrive(&empty[ps]);
        }
        ps = s;
        if (++s == ns) { s = 0; ph ^= 1; }
      }
    }
    wg_wait0();
  }
  __syncthreads();
  // Partial sums of this CTA at the start of shared memory (every copy has landed): part[row][token] fp32, RT * NTOK * 4 bytes. Thread (warp, lane) holds rows warp * 16 + lane / 4 (+ 8) at tokens t * TOK + 8 i + 2 (lane % 4) (+ 1).
  float* part = reinterpret_cast<float*>(smem);
  if (warp < W) {
    const int g = lane >> 2, tq = lane & 3;
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r0 = (warp * 16 + g) * NTOK + t * TOK + i * 8 + tq * 2, r1 = r0 + 8 * NTOK;
        float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
        if constexpr (Q12) { e0 = esc[r0]; e1 = esc[r0 + 1]; e2 = esc[r1]; e3 = esc[r1 + 1]; }
        float v0 = e0, v1 = e1, v2 = e2, v3 = e3;
#pragma unroll
        for (int q = 0; q < 4; ++q) { v0 += acc[q][t][4 * i]; v1 += acc[q][t][4 * i + 1]; v2 += acc[q][t][4 * i + 2]; v3 += acc[q][t][4 * i + 3]; }
        *reinterpret_cast<float2*>(part + r0) = make_float2(v0, v1);
        *reinterpret_cast<float2*>(part + r1) = make_float2(v2, v3);
      }
  }
  __syncthreads();
  // CTA c of the cluster reduces rows [c * RR, (c + 1) * RR) over the C partials; with hilo each output row is the hi row plus the lo row RT / 2 further down.
  const int RR = p.hilo ? RT / C / 2 : RT / C, orows = p.hilo ? RT / 2 : RT;
  cg::cluster_group cluster = cg::this_cluster();
  if constexpr (C > 1) cluster.sync();
  if (!(p.dbg & 4))
    for (int i = tid; i < RR * NTOK / 4; i += L::THREADS) {
      const int row = c * RR + i / (NTOK / 4), tok = (i % (NTOK / 4)) * 4;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int r = 0; r < C; ++r) {
        const float* pr = C > 1 ? cluster.map_shared_rank(part, r) : part;
        float4 pv = *reinterpret_cast<const float4*>(pr + row * NTOK + tok);
        if (p.hilo) {
          const float4 pl = *reinterpret_cast<const float4*>(pr + (row + RT / 2) * NTOK + tok);
          pv.x += pl.x; pv.y += pl.y; pv.z += pl.z; pv.w += pl.w;
        }
        v.x += pv.x; v.y += pv.y; v.z += pv.z; v.w += pv.w;
      }
      const size_t o0 = (size_t)(tok0 + tok) * p.n + (size_t)cl * orows + row;
      if (p.hilo) {
        float* o = reinterpret_cast<float*>(p.out) + o0;
        if (tok < m) o[0] = v.x;
        if (tok + 1 < m) o[p.n] = v.y;
        if (tok + 2 < m) o[2 * (size_t)p.n] = v.z;
        if (tok + 3 < m) o[3 * (size_t)p.n] = v.w;
      } else {
        __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(p.out) + o0;
        if (tok < m) o[0] = __float2bfloat16(v.x);
        if (tok + 1 < m) o[p.n] = __float2bfloat16(v.y);
        if (tok + 2 < m) o[2 * (size_t)p.n] = __float2bfloat16(v.z);
        if (tok + 3 < m) o[3 * (size_t)p.n] = __float2bfloat16(v.w);
      }
    }
  if constexpr (C > 1) cluster.sync();
}

template <int MT, int NT, int RT, int C, int U, bool Q12>
std::string launch(const WParams& p, int ncl, cudaStream_t stream) {
  using L = WLay<MT, NT, RT, C, U, Q12>;
  if (RT * L::NTOK * 4 > L::xbytes(p.ns) + p.ns * L::STAGE) return "partials do not fit";
  static bool attr = false;
  if (!attr) {
    int dev = 0, cap = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&cap, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, wg_kernel<MT, NT, RT, C, U, Q12>);
    if (cudaFuncSetAttribute(wg_kernel<MT, NT, RT, C, U, Q12>, cudaFuncAttributeMaxDynamicSharedMemorySize, cap - (int)fa.sharedSizeBytes) != cudaSuccess) return "smem attribute";
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(ncl * C, (p.m + L::NTOK - 1) / L::NTOK);  // token groups of NTOK along y re-read the weights (from L2 for the router)
  cfg.blockDim = dim3(L::THREADS);
  cfg.dynamicSmemBytes = L::total(p.k, p.ns);
  if (L::total(p.k, p.ns) > 227 * 1024) return "shared memory";
  cfg.stream = stream;
  cudaLaunchAttribute at[1];
  if (C > 1) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = C;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
  }
  if (cudaLaunchKernelEx(&cfg, wg_kernel<MT, NT, RT, C, U, Q12>, p) != cudaSuccess) return std::string("launch failed: ") + cudaGetErrorString(cudaGetLastError());
  return "";
}

template <int RT, int C, int U, bool Q12>
std::string launch_mt(const WParams& p, int ncl, int m, cudaStream_t stream) {
  const int mt = (m + 7) / 8;
  if (mt <= 1) return launch<1, 1, RT, C, U, Q12>(p, ncl, stream);
  if (mt == 2) return launch<2, 1, RT, C, U, Q12>(p, ncl, stream);
  if (mt <= 4) return launch<4, 1, RT, C, U, Q12>(p, ncl, stream);
  if constexpr (Q12) {
    return "12-bit variants take at most 32 tokens";
  } else {
    return launch<4, 2, RT, C, U, Q12>(p, ncl, stream);  // 64 tokens per CTA, the rest along grid.y
  }
}
}  // namespace

// variant: index into the (RT, C, U, Q12) table that prepare() packs for; ns: ring stages; ent / eoff / ta / tb only for 12-bit variants.
typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

// Tensor map over x [m, k] bf16 with a box of [tok rows][64 k] and the 128-byte swizzle; rows past m are zero-filled by the copy.
std::string make_xmap(CUtensorMap* map, const void* x, int m, int k, int tok) {
  static EncodeFn encode = nullptr;
  if (!encode) {
    cudaDriverEntryPointQueryResult q;
    void* fn = nullptr;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess || fn == nullptr) return "cuTensorMapEncodeTiled unavailable";
    encode = reinterpret_cast<EncodeFn>(fn);
  }
  cuuint64_t dims[2] = {(cuuint64_t)k, (cuuint64_t)m};
  cuuint64_t strides[1] = {(cuuint64_t)k * 2};
  cuuint32_t box[2] = {64u, (cuuint32_t)tok};
  cuuint32_t estr[2] = {1u, 1u};
  if (encode(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(x), dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) return "tensor map";
  return "";
}

std::string wg_launch(const void* x, const void* wq, const void* ent, const void* eoff, void* out, int m, int n, int k, int variant, int ns, int64_t ta, int64_t tb, int dbg, int hilo, cudaStream_t stream) {
  WParams p;
  p.dbg = dbg;
  p.hilo = hilo;
  const int rows = hilo ? 2 * n : n;  // packed weight rows: hi and lo for the router
  {
    const int mt0 = (m + 7) / 8, tok = mt0 <= 1 ? 8 : mt0 == 2 ? 16 : 32;
    std::string err = make_xmap(&p.xmap, x, m, k, tok);
    if (!err.empty()) return err;
  }
  p.x = reinterpret_cast<const __nv_bfloat16*>(x);
  p.wq = reinterpret_cast<const unsigned char*>(wq);
  p.ent = reinterpret_cast<const int4*>(ent);
  p.eoff = reinterpret_cast<const int*>(eoff);
  p.out = out;
  p.m = m; p.n = n; p.k = k; p.ns = ns;
  p.ta = (uint32_t)ta; p.tb = (uint32_t)tb;
  if (m < 1 || m > 256 || ns < 2) return "bad shape";
  switch (variant) {
@WG_CASES@
  }
  return "bad variant";
}
"""

# (rows per cluster, CTAs per cluster, 64-k blocks per stage, 12-bit weights) of the wgmma kernels compiled; a layer uses the variants whose CTA count fits its row count and K.
_WG_VARIANTS = ((128, 4, 1, 0), (128, 2, 2, 0), (64, 2, 2, 0), (64, 4, 1, 0), (64, 4, 2, 0), (64, 8, 2, 0), (128, 4, 1, 1), (128, 2, 2, 1), (64, 2, 2, 1), (64, 2, 4, 1), (64, 4, 1, 1), (64, 4, 2, 1), (64, 8, 1, 1), (64, 8, 2, 1))
_WG_STAGES = (4, 6, 8, 12, 16)
_WG = None
_WG_ERROR = ""


def _wg_source() -> str:
    cases = []
    for i, (rt, c, u, q12) in enumerate(_WG_VARIANTS):
        cases.append(f"    case {i}: if (rows % {rt} || k % ({c} * {u} * 64)) return \"shape not divisible\"; p.nst = k / ({c} * {u} * 64); return launch_mt<{rt}, {c}, {u}, {'true' if q12 else 'false'}>(p, rows / {rt}, m, stream);")
    return _WG_CU.replace("@WG_CASES@", "\n".join(cases))


def _build_wg():
    """Compiles the wgmma kernels (sm_90a only) with load_inline, or records why that failed."""
    global _WG, _WG_ERROR
    if _WG is None and not _WG_ERROR and torch.cuda.is_available():
        from torch.utils.cpp_extension import load_inline

        try:
            if torch.cuda.get_device_capability()[0] != 9:
                raise RuntimeError("needs sm_90a")
            _WG = load_inline("okc_bf16_wg10", cpp_sources=_WG_CPP, cuda_sources=_wg_source(), functions=["wg"], extra_cuda_cflags=["-O3", "-gencode", "arch=compute_90a,code=sm_90a"], verbose=False)
        except Exception as e:
            msg = str(e)
            _WG_ERROR = f"{type(e).__name__}: {msg[:200]}"
            print(f"[wg] build failed: {type(e).__name__}")
            print("\n".join(["[wg] " + l[:500] for l in msg.splitlines() if "error" in l.lower()][:30]))
    return _WG


def _wg_pack(w: torch.Tensor, rt: int, c: int, u: int) -> torch.Tensor:
    """Per-CTA contiguous, fragment-ordered copy of w [N, K]: [cluster][CTA][stage][64-k block][k tile q][16-row tile][lane][8 bf16]. Lane l = 4 i + t of a tile holds, as mma A fragment registers (position h * 2 + i8, element e), the weights of rows i + 8 i8 at k = 64 kb + 16 q + 8 h + 2 t + e, the natural k order of the mma fragment, so the B tile is a plain [tokens][64 k] slice of x."""
    n, k = w.shape
    nst = (k // c) // (u * 64)
    t = w.reshape(n // rt, rt // 16, 2, 8, c, nst, u, 4, 2, 4, 2)  # cluster, tile, i8, i, cta, stage, block, q, h, t, e
    return t.permute(0, 4, 5, 6, 7, 1, 3, 9, 8, 2, 10).contiguous()


def _pack_weight_nat(w: torch.Tensor) -> Optional[Pack]:
    """_pack_weight with the fragment bytes in the natural k order: within a 64-k block, lane 4 i + t holds for k tile q the weights at k = 16 q + 8 h + 2 t + e as low bytes [q][h][e] and codes in the same order."""
    pack = _pack_weight(w)
    if pack is None:
        return None
    n, k = w.shape
    nt, ki = n // TILE_ROWS, k // ITER_K
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    pe = (u >> 8) & 0x7F
    base = int(((pack.ta & 0xFF)))
    sign = (u >> 15) & 1
    off = (pe - base).clamp_(0, WINDOW - 1)
    code = ((sign << 3) | off).to(torch.uint8)
    low = (u & 0xFF).to(torch.uint8).view(nt, 2, 8, ki, 4, 2, 4, 2).permute(0, 3, 1, 2, 6, 4, 5, 7).reshape(nt, ki, 1024)  # tile, block, i8, i, t, q, h, e
    c = code.view(nt, 2, 8, ki, 4, 2, 4, 2).permute(0, 3, 2, 6, 1, 4, 5, 7).reshape(nt, ki, 32, 2, 8, 2)  # tile, block, i, t, i8, (q, h), e
    codes = (c[..., 0] | (c[..., 1] << 4)).reshape(nt, ki, 512)
    return Pack(torch.cat([low, codes], dim=2).contiguous(), nt, ki, k, pack.ta, pack.tb, pack.rows, pack.ks, pack.delta)


class WgPack:
    """Weights arranged for one wgmma kernel variant: wq the per-CTA streams, ent / eoff the escapes sorted by CTA (empty for BF16), ta / tb the high-byte tables."""

    def __init__(self, wq, ent, eoff, ta, tb):
        self.wq, self.ent, self.eoff, self.ta, self.tb = wq, ent, eoff, ta, tb


def _wg12_layout(pack: Pack, rt: int, c: int, u: int) -> WgPack:
    """Arranges a 12-bit Pack ([tile, block, 1536] stream) for clusters of rt rows and CTAs of K / c: [cluster][CTA][stage][block][tile][1536], with the escapes sorted by CTA index cluster * c + k-slice as (row in cluster, k, delta bits, 0)."""
    n, k = pack.nt * TILE_ROWS, pack.k
    ks = k // c
    nst = ks // (u * 64)
    wq = pack.stream.view(n // rt, rt // 16, c, nst, u, 1536).permute(0, 2, 3, 4, 1, 5).contiguous()
    ncta = n // rt * c
    cta = (pack.rows // rt) * c + pack.ks // ks
    order = torch.argsort(cta, stable=True)
    cta, rows, kk, delta = cta[order], pack.rows[order], pack.ks[order], pack.delta[order]
    eoff = torch.zeros(ncta + 1, dtype=torch.int32, device=wq.device)
    eoff[1:] = torch.cumsum(torch.bincount(cta, minlength=ncta), 0)
    ent = torch.zeros((max(int(rows.numel()), 1), 4), dtype=torch.int32, device=wq.device)
    if rows.numel():
        ent[: rows.numel(), 0] = (rows % rt).to(torch.int32)
        ent[: rows.numel(), 1] = kk.to(torch.int32)
        ent[: rows.numel(), 2] = delta.contiguous().view(torch.int32)
    return WgPack(wq, ent, eoff, pack.ta, pack.tb)


def _router_hilo_rows(hilo: torch.Tensor, rt: int) -> torch.Tensor:
    """Reorders the router's [2 n, k] hi-then-lo rows so each rt-row tile holds rt / 2 hi rows followed by their lo rows. Input: hilo (rows 0..n-1 hi, n..2n-1 lo). Output: [2 n, k]."""
    n2, k = hilo.shape
    n = n2 // 2
    return torch.stack([hilo[:n].view(-1, rt // 2, k), hilo[n:].view(-1, rt // 2, k)], 1).reshape(n2, k).contiguous()


def _wg_fits(layer: str, n: int, k: int, v: int) -> bool:
    rt, c, u, _ = _WG_VARIANTS[v]
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    rows = 2 * n if layer == "router" else n
    return rows % rt == 0 and (k // c) % (u * 64) == 0 and rows // rt * c <= 4 * sms


def _launch_wg(cfg, x: torch.Tensor, layer: str, n: int, state, dbg: int = 0) -> torch.Tensor:
    """x @ W.T with the wgmma kernel (cfg = ("wg", variant, stages)); dbg skips parts of the kernel for timing only."""
    hilo = layer == "router"
    out = torch.empty((x.shape[0], n), dtype=torch.float32 if hilo else torch.bfloat16, device=x.device)
    wp = state["wg"][(layer, n, cfg[1])]
    _WG.wg(x, wp.wq, wp.ent, wp.eoff, out, cfg[1], cfg[2], wp.ta, wp.tb, dbg, int(hilo))
    return out


def _wg_diag(state, flush, flush_us: float) -> None:
    """Times pooler and router wgmma variants with parts of the kernel switched off (1 x copies, 2 wgmma, 4 cluster reduce, 8 escape warp, 16 weight copies, 32 the whole ring loop)."""
    gen = torch.Generator(device="cuda").manual_seed(11)
    for layer, n, vs, toks in (("pooler", 4096, (0, 8, 11), (1, 16, 32)), ("router", 256, (3, 4, 5), (16, 128, 256))):
        k = state["k"][layer]
        for v in vs:
            if (layer, n, v) not in state["wg"]:
                continue
            rt, c, u, q12 = _WG_VARIANTS[v]
            for tokens in toks:
                x = torch.randn((tokens, k), generator=gen, device="cuda").to(torch.bfloat16)
                tok = min(32, max(8, (tokens + 7) // 8 * 8)) * (2 if tokens > 32 else 1)
                ns = 4
                if ns * tok * u * 128 + ns * (rt // 16) * u * (1536 if q12 else 2048) + 16 * ns + (rt * tok * 4 if q12 else 0) > 227 * 1024:
                    continue
                flags = [0, 1, 2, 4, 15, 31, 63] + ([8] if q12 else [])
                try:
                    us = [t - flush_us for t in _race([lambda f=f: _launch_wg(("wg", v, ns), x, layer, n, state, f) for f in flags], flush, reps=4, rounds=3, replays=3)]
                except Exception as e:
                    print(f"[wgdiag] {layer} variant {_WG_VARIANTS[v]} m={tokens}: {type(e).__name__}: {str(e)[:80]}")
                    continue
                print(f"[wgdiag] {layer} variant {_WG_VARIANTS[v]} ns={ns} m={tokens}: " + " ".join(f"dbg{f}={t:.1f}" for f, t in zip(flags, us)))


def _wg_finalists(state, layer: str, n: int, tokens: int, x: torch.Tensor, check, flush, flush_us: float, top: int = 2) -> list:
    """Packs the weights for every variant that fits this layer (once), races the variants and ring depths, and returns the fastest `top` that pass check as ("wg", variant, stages)."""
    if _WG is None or tokens > 256 or (tokens > 32 and layer != "router"):  # above 32 tokens one warpgroup per SM is compute-starved; only the router's 8 MB of weights can afford token groups that re-read them
        return []
    k = state["k"][layer]
    smem_max = getattr(torch.cuda.get_device_properties(0), "shared_memory_per_block_optin", 99 * 1024)
    cfgs = []
    for v, (rt, c, u, q12) in enumerate(_WG_VARIANTS):
        if not _wg_fits(layer, n, k, v) or (q12 and ((layer, n) not in state["pack12"] or tokens > 32)):
            continue
        if (layer, n, v) not in state["wg"]:
            try:
                if q12:
                    if (layer, n) not in state["pack12n"]:
                        state["pack12n"][(layer, n)] = _pack_weight_nat(state["w"][(layer, n)])
                    state["wg"][(layer, n, v)] = _wg12_layout(state["pack12n"][(layer, n)], rt, c, u)
                else:
                    dummy = torch.zeros(4, dtype=torch.int32, device=x.device)
                    w = _router_hilo_rows(state["router_hilo"], rt) if layer == "router" else state["w"][(layer, n)]
                    state["wg"][(layer, n, v)] = WgPack(_wg_pack(w, rt, c, u), dummy, dummy, 0, 0)
            except Exception as e:
                print(f"[wg] pack {layer} n={n} variant {v}: {type(e).__name__}: {str(e)[:80]}")
                continue
        tok = min(32, max(8, (tokens + 7) // 8 * 8)) * (2 if tokens > 32 else 1)  # x rows staged per stage: one tile of 8/16/32 tokens, or two tiles of 32
        cfgs += [("wg", v, ns) for ns in _WG_STAGES if ns * tok * u * 128 + ns * (rt // 16) * u * (1536 if q12 else 2048) + 16 * ns + (rt * tok * 4 if q12 else 0) <= smem_max]
    cfgs = [cf for cf in cfgs if check(cf)]
    if not cfgs:
        return []
    us = [t - flush_us for t in _race([lambda cf=cf: _launch_wg(cf, x, layer, n, state) for cf in cfgs], flush, reps=4, rounds=3, replays=3)]
    order = sorted(range(len(cfgs)), key=us.__getitem__)
    print(f"[wg] {layer} n={n} m={tokens}: " + " ".join(f"{cfgs[i][1:]}={us[i]:.1f}" for i in order[:8]))
    return [cfgs[i] for i in order[:top]]

def _launch_dg(cfg, x: torch.Tensor, layer: str, n: int, state) -> torch.Tensor:
    """x @ W.T through deep_gemm.bf16_gemm_nt (cfg = ("dg", mode)); the router multiplies its hi|lo rows into fp32 and adds the halves."""
    w = state["router_hilo"] if layer == "router" else state["w"][(layer, n)]
    out = torch.empty((x.shape[0], w.shape[0]), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    if hasattr(_DG, "use_deterministic_algorithms"):
        _DG.use_deterministic_algorithms(bool(cfg[1]))
    _DG.bf16_gemm_nt(x, w, out)
    return torch.add(out[:, :256], out[:, 256:]) if layer == "router" else out


def _dg_finalists(state, layer: str, n: int, tokens: int, x: torch.Tensor, check, deadline: float) -> list:
    """The DeepGEMM routes that build and pass check for this shape, as ("dg", mode); each first call JIT-compiles a kernel, so none is tried after the deadline."""
    if _DG is None or tokens < 16 or time.time() > deadline:
        return []
    out = []
    for mode in _DG_MODES:
        t0 = time.time()
        ok = check(("dg", mode))
        print(f"[dg] {layer} n={n} m={tokens} mode {mode}: {'ok' if ok else 'rejected'} ({time.time() - t0:.1f}s)")
        if ok:
            out.append(("dg", mode))
    return out


# Kernel settings that are timed in prepare(), by token tiles of 8 (1: up to 8 tokens, 2: up to 16, 4: up to 32): (tiles of 16 rows per CTA, 64-k blocks per stage) -> ring depths built. The weight layout (1: stage after stage across CTAs, 0: CTA after CTA) is timed for every setting.
_MB_TABLE = {
    1: {(1, 8): ((3, 4, 6), (0, 1)), (1, 16): ((3, 4), (0, 1)), (2, 4): ((3, 4, 6), (0, 1)), (2, 8): ((3, 4), (1,)), (4, 4): ((3, 4), (1,))},
    2: {(1, 8): ((3, 4), (1,)), (2, 4): ((3, 4), (1,)), (2, 8): ((3, 4), (1,)), (4, 4): ((3, 4), (1,))},
    4: {(1, 8): ((3, 4), (1,)), (2, 4): ((3, 4), (1,)), (2, 8): ((3, 4), (1,)), (4, 4): ((3, 4), (1,))},
}
_MB_GEOMETRIES = sorted({g for table in _MB_TABLE.values() for g in table})
_MB_LAYOUTS = (1, 0)


def _mb_mt(tokens: int) -> int:
    return 1 if tokens <= 8 else 2 if tokens <= 16 else 4


def _mb_smem(rt: int, u: int, ns: int, m: int, xg: int) -> int:
    stage_x = 0 if xg else (m * (u * 128 + 16) + 127) // 128 * 128
    return ns * rt * u * 1536 + ns * stage_x + 16 * ns + rt * 16 * 8 * _mb_mt(m) * 4


def _mb_variants(mps: dict, tokens: int) -> list:
    """The (tiles per CTA, blocks per stage, weight layout, ring depth, x from global) settings built for this token count that fit in shared memory."""
    smem_max = getattr(torch.cuda.get_device_properties(0), "shared_memory_per_block_optin", 99 * 1024)
    table = _MB_TABLE[_mb_mt(tokens)]
    out = []
    for rt, u, sm in mps:
        nss, xgs = table.get((rt, u), ((), ()))
        out += [(rt, u, sm, ns, xg) for ns in nss for xg in xgs if _mb_smem(rt, u, ns, tokens, xg) <= smem_max]
    return out


MB_BUDGET_S = 100.0


@triton.jit
def _epilogue(acc, out_ptr, part_ptr, cnt_ptr, M, N, pid_n, pid_k, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, SPLIT_K: tl.constexpr):
    """Writes acc [BLOCK_M, BLOCK_N] to out, or with split-K stores it as a partial tile and lets the last split to arrive sum the tiles in split order, so the result does not depend on arrival order."""
    offs_m = tl.arange(0, BLOCK_M)
    offs_c = tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    out_ptrs = out_ptr + offs_m[:, None] * N + (pid_n * BLOCK_N + offs_c)[None, :]
    if SPLIT_K == 1:
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=mask_m[:, None])
    else:
        tile = offs_m[:, None] * BLOCK_N + offs_c[None, :]
        tile_size = BLOCK_M * BLOCK_N
        n_blocks = tl.num_programs(0)
        tl.store(part_ptr + (pid_k * n_blocks + pid_n) * tile_size + tile, acc, cache_modifier=".cg")
        arrived = tl.atomic_add(cnt_ptr + pid_n, 1, sem="acq_rel")
        if arrived == SPLIT_K - 1:
            total = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
            for s in tl.static_range(SPLIT_K):
                total += tl.load(part_ptr + (s * n_blocks + pid_n) * tile_size + tile, cache_modifier=".cg")
            tl.store(out_ptrs, total.to(out_ptr.dtype.element_ty), mask=mask_m[:, None])
            tl.atomic_xchg(cnt_ptr + pid_n, 0)


@triton.jit(do_not_specialize=["M"])
def _skinny_gemm_kernel(
    x_ptr,  # [M, K] bf16
    w_ptr,  # [N, K] weight (bf16, or fp32 in FMA mode), or the hi half of the router weight; tile-major when PACKED
    w2_ptr,  # [N, K] bf16 lo half of the router weight (read only when TWO_W)
    out_ptr,  # [M, N] bf16, or fp32 for the router
    part_ptr,  # split-K partial tiles, fully overwritten before they are read
    cnt_ptr,  # one int32 per N block, zero between launches
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    MODE: tl.constexpr,
    TWO_W: tl.constexpr,
    PACKED: tl.constexpr,  # 0 row-major, 1 [N/BLOCK_N, K/BLOCK_K, BLOCK_N, BLOCK_K], 2 [K/BLOCK_K, N/BLOCK_N, BLOCK_N, BLOCK_K]
    STAGES: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_c = tl.arange(0, BLOCK_N)
    offs_n = pid_n * BLOCK_N + offs_c
    iters = K // BLOCK_K
    first_iter = pid_k * iters // SPLIT_K
    n_iters = (pid_k + 1) * iters // SPLIT_K - first_iter
    mask_m = offs_m < M

    if MODE == 2:
        # CUDA-core path: the K loop is cut into chunks so the product tile stays small, and tl.range pipelines the loads.
        CH: tl.constexpr = BLOCK_K if BLOCK_K < 256 else 256
        offs_ck = tl.arange(0, CH)
        xp = x_ptr + offs_m[:, None] * K + first_iter * BLOCK_K + offs_ck[None, :]
        wp = w_ptr + offs_n[:, None] * K + first_iter * BLOCK_K + offs_ck[None, :]
        acc3 = tl.zeros((BLOCK_M, BLOCK_N, CH), tl.float32)
        for _ in tl.range(n_iters, num_stages=STAGES):
            for c in tl.static_range(BLOCK_K // CH):
                xt = tl.load(xp + c * CH, mask=mask_m[:, None], other=0.0).to(tl.float32)
                wt = tl.load(wp + c * CH, eviction_policy="evict_first").to(tl.float32)
                acc3 += xt[:, None, :] * wt[None, :, :]
            xp += BLOCK_K
            wp += BLOCK_K
        acc = tl.sum(acc3, axis=2)
    else:
        offs_k = first_iter * BLOCK_K + tl.arange(0, BLOCK_K)
        x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
        if PACKED == 1:
            tile_off = (pid_n * iters + first_iter) * (BLOCK_N * BLOCK_K)
            w_step = BLOCK_N * BLOCK_K
        elif PACKED == 2:
            tile_off = (first_iter * (N // BLOCK_N) + pid_n) * (BLOCK_N * BLOCK_K)
            w_step = N * BLOCK_K
        if PACKED == 0:
            w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]
            w2_ptrs = w2_ptr + offs_n[:, None] * K + offs_k[None, :]
            w_step = BLOCK_K
        else:
            w_ptrs = w_ptr + tile_off + offs_c[:, None] * BLOCK_K + tl.arange(0, BLOCK_K)[None, :]
            w2_ptrs = w2_ptr + tile_off + offs_c[:, None] * BLOCK_K + tl.arange(0, BLOCK_K)[None, :]
        if MODE == 1:
            acc = tl.zeros((BLOCK_N, BLOCK_M), tl.float32)
        else:
            acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for _ in range(n_iters):
            xt = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0, eviction_policy="evict_last")
            wt = tl.load(w_ptrs, eviction_policy="evict_first")
            if MODE == 1:
                acc = tl.dot(wt, tl.trans(xt), acc)
            else:
                acc = tl.dot(xt, tl.trans(wt), acc)
            if TWO_W:
                w2t = tl.load(w2_ptrs, eviction_policy="evict_first")
                if MODE == 1:
                    acc = tl.dot(w2t, tl.trans(xt), acc)
                else:
                    acc = tl.dot(xt, tl.trans(w2t), acc)
                w2_ptrs += w_step
            x_ptrs += BLOCK_K
            w_ptrs += w_step
        if MODE == 1:
            acc = tl.trans(acc)

    _epilogue(acc, out_ptr, part_ptr, cnt_ptr, M, N, pid_n, pid_k, BLOCK_M, BLOCK_N, SPLIT_K)


@triton.jit(do_not_specialize=["M"])
def _tma_gemm_kernel(
    x_ptr,  # [M, K] bf16
    w_desc,  # host tensor descriptor of the [N, K] bf16 weight with block [BLOCK_N, BLOCK_K]
    out_ptr,  # [M, N] bf16
    part_ptr,
    cnt_ptr,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    MODE: tl.constexpr,
    STAGES: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    iters = K // BLOCK_K
    first_iter = pid_k * iters // SPLIT_K
    n_iters = (pid_k + 1) * iters // SPLIT_K - first_iter
    mask_m = offs_m < M
    if MODE == 1:
        acc = tl.zeros((BLOCK_N, BLOCK_M), tl.float32)
    else:
        acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for i in tl.range(0, n_iters, num_stages=STAGES):
        k0 = (first_iter + i) * BLOCK_K
        wt = w_desc.load([pid_n * BLOCK_N, k0])
        xt = tl.load(x_ptr + offs_m[:, None] * K + (k0 + offs_k)[None, :], mask=mask_m[:, None], other=0.0, eviction_policy="evict_last")
        if MODE == 1:
            acc = tl.dot(wt, tl.trans(xt), acc)
        else:
            acc = tl.dot(xt, tl.trans(wt), acc)
    if MODE == 1:
        acc = tl.trans(acc)
    _epilogue(acc, out_ptr, part_ptr, cnt_ptr, M, N, pid_n, pid_k, BLOCK_M, BLOCK_N, SPLIT_K)


# A config is (BLOCK_N, BLOCK_K, SPLIT_K, num_stages, num_warps, mode, layout). SPLIT_K splits the K loop into that many near-equal parts.
# Fallback configs, best known on H200 first. The first entry that builds and passes the check is used when TUNE is False, or when none of a shape's finalists does.
_SEEDS = {
    "qkv_gate": [(64, 128, 3, 5, 4, SWAP, NK), (64, 128, 3, 6, 4, SWAP, ROW), (64, 128, 3, 5, 4, SWAP, KN), (64, 128, 3, 5, 4, SWAP, TMA), (64, 128, 4, 4, 4, SWAP, ROW),
                 (128, 128, 7, 4, 4, SWAP, ROW), (64, 64, 4, 8, 4, SWAP, ROW), (64, 64, 3, 7, 4, SWAP, TMA), (128, 64, 7, 6, 8, SWAP, ROW), (64, 256, 3, 3, 4, SWAP, ROW)],
    "o": [(64, 64, 1, 7, 4, SWAP, NK), (64, 64, 1, 8, 4, SWAP, ROW), (64, 128, 1, 6, 4, SWAP, ROW), (64, 64, 1, 7, 4, SWAP, KN), (64, 64, 1, 7, 4, SWAP, TMA),
          (64, 128, 1, 8, 4, SWAP, TMA), (32, 256, 1, 4, 4, DOT, ROW), (128, 128, 1, 5, 8, SWAP, ROW)],
    "pooler": [(64, 128, 1, 6, 4, SWAP, NK), (64, 128, 2, 5, 4, SWAP, ROW), (64, 128, 1, 7, 4, SWAP, KN), (64, 128, 1, 6, 4, SWAP, TMA), (32, 256, 1, 4, 4, DOT, ROW),
               (64, 128, 2, 6, 4, SWAP, NK), (128, 128, 4, 4, 8, SWAP, ROW), (64, 64, 2, 8, 4, SWAP, TMA), (64, 128, 4, 4, 4, SWAP, ROW)],
    "unpooler_slice": [(64, 128, 8, 7, 4, SWAP, ROW), (64, 128, 8, 6, 4, SWAP, TMA), (64, 128, 8, 7, 4, SWAP, NK), (64, 256, 8, 5, 4, SWAP, ROW), (64, 64, 8, 8, 4, SWAP, ROW),
                       (8, 512, 1, 8, 8, FMA, ROW), (4, 1024, 1, 6, 4, FMA, ROW), (2, 2048, 1, 3, 4, FMA, ROW), (8, 256, 1, 8, 8, FMA, ROW), (32, 256, 4, 4, 4, DOT, ROW)],
    "unpooler": [(64, 128, 1, 5, 4, SWAP, NK), (64, 128, 1, 8, 4, SWAP, NK), (64, 64, 1, 7, 4, SWAP, NK), (64, 128, 1, 5, 4, SWAP, KN), (64, 128, 1, 5, 4, SWAP, TMA),
                 (64, 128, 1, 5, 4, SWAP, ROW), (32, 256, 1, 4, 4, DOT, ROW), (128, 128, 2, 4, 8, SWAP, ROW)],
    "router": [(32, 128, 16, 4, 4, DOT, ROW), (32, 128, 16, 6, 4, DOT, ROW), (32, 64, 16, 6, 4, DOT, ROW), (16, 128, 16, 5, 4, DOT, ROW), (16, 256, 8, 4, 2, DOT, ROW),
               (2, 1024, 1, 8, 4, FMA, ROW), (1, 1024, 1, 8, 4, FMA, ROW), (4, 512, 1, 8, 4, FMA, ROW), (2, 512, 1, 8, 4, FMA, ROW), (16, 64, 32, 8, 4, DOT, ROW),
               (64, 128, 32, 4, 4, SWAP, ROW)],
}


# The configs prepare() re-times for each (layer, tokens) up to 32 tokens: the three that won, or came within 2% of the winner, most often in the H200 searches of versions 2 to 5 (runs that lost to the best of versions 4 and 5 by more than 3% do not count).
_FINALISTS = {
    ("qkv_gate", 1): [(64, 128, 3, 5, 4, SWAP, KN), (64, 128, 3, 5, 4, SWAP, NK), (64, 128, 3, 5, 8, SWAP, KN)],
    ("qkv_gate", 8): [(64, 128, 3, 5, 4, SWAP, KN), (64, 128, 3, 5, 4, SWAP, ROW), (64, 128, 3, 5, 4, SWAP, NK)],
    ("qkv_gate", 16): [(64, 128, 3, 5, 4, SWAP, KN), (64, 128, 3, 5, 4, SWAP, ROW), (64, 128, 3, 6, 4, SWAP, ROW)],
    ("qkv_gate", 32): [(64, 128, 3, 5, 4, SWAP, NK), (64, 128, 3, 5, 4, SWAP, KN), (64, 128, 3, 6, 4, SWAP, KN)],
    ("o", 1): [(64, 128, 1, 8, 4, SWAP, ROW), (64, 64, 1, 7, 4, SWAP, KN), (64, 64, 1, 7, 4, SWAP, NK)],
    ("o", 8): [(64, 64, 1, 7, 4, SWAP, KN), (64, 128, 1, 6, 4, SWAP, ROW), (64, 64, 1, 8, 4, SWAP, KN)],
    ("o", 16): [(64, 64, 1, 8, 4, SWAP, NK), (64, 64, 1, 8, 4, SWAP, KN), (64, 64, 1, 7, 4, SWAP, NK)],
    ("o", 32): [(64, 64, 1, 7, 4, SWAP, KN), (64, 64, 1, 6, 4, SWAP, KN), (64, 64, 1, 8, 4, SWAP, ROW)],
    ("pooler", 1): [(64, 128, 1, 8, 4, SWAP, KN), (64, 128, 1, 7, 4, SWAP, KN), (64, 128, 1, 7, 4, SWAP, NK)],
    ("pooler", 8): [(64, 128, 1, 7, 4, SWAP, KN), (64, 128, 1, 8, 4, SWAP, KN), (64, 128, 1, 6, 4, SWAP, KN)],
    ("pooler", 16): [(64, 128, 1, 8, 4, SWAP, KN), (64, 128, 1, 7, 4, SWAP, KN), (64, 128, 1, 7, 4, SWAP, NK)],
    ("pooler", 32): [(64, 128, 1, 7, 4, SWAP, NK), (64, 128, 1, 8, 4, SWAP, NK), (64, 128, 1, 6, 4, SWAP, NK)],
    ("unpooler_slice", 1): [(4, 1024, 1, 4, 4, FMA, ROW), (4, 1024, 1, 6, 4, FMA, ROW), (4, 1024, 1, 5, 4, FMA, ROW)],
    ("unpooler_slice", 8): [(64, 128, 8, 7, 4, SWAP, ROW), (64, 256, 8, 5, 4, SWAP, ROW), (64, 128, 8, 6, 4, SWAP, ROW)],
    ("unpooler", 16): [(64, 128, 1, 5, 4, SWAP, NK), (64, 128, 1, 6, 4, SWAP, NK), (64, 128, 1, 5, 4, SWAP, KN)],
    ("unpooler", 32): [(64, 128, 1, 5, 4, SWAP, KN), (64, 128, 1, 6, 4, SWAP, NK), (64, 128, 1, 5, 8, SWAP, KN)],
    ("router", 1): [(2, 512, 1, 8, 4, FMA, ROW), (2, 512, 1, 6, 4, FMA, ROW), (2, 1024, 1, 8, 4, FMA, ROW)],
    ("router", 8): [(32, 128, 16, 4, 4, DOT, ROW), (2, 1024, 1, 8, 4, FMA, ROW), (32, 64, 16, 6, 4, DOT, ROW)],
    ("router", 16): [(32, 128, 16, 4, 4, DOT, ROW), (32, 64, 16, 6, 4, DOT, ROW), (32, 256, 16, 4, 4, DOT, ROW)],
    ("router", 32): [(32, 128, 16, 4, 4, DOT, ROW), (16, 128, 16, 5, 4, DOT, ROW), (32, 128, 16, 6, 4, DOT, ROW)],
}


def _plan_tokens(m: int) -> Optional[int]:
    """The smallest PLAN_TOKENS entry >= m, or None when m is above all of them or the plan would waste more than half of its rows (128 and 256 tokens)."""
    for t in PLAN_TOKENS:
        if m <= t:
            return t if t <= 32 or 2 * m > t else None
    return None


def _seed_key(layer: str, n: int) -> str:
    return "unpooler_slice" if layer == "unpooler" and n == 1024 else layer


# Triton split-K configs tried above 32 tokens, where cuBLAS is otherwise the only candidate: (bn, bk, splits, stages, warps, mode, layout). The router (hi + lo) keeps 128 to 256 programs; the dense layers try a 4-way split so a 128- or 256-token GEMM covers every SM.
_BIG_SEEDS = {
    ("router", 128): [(32, 64, 16, 3, 4, DOT, ROW), (32, 128, 8, 3, 4, DOT, ROW), (16, 128, 16, 3, 4, DOT, ROW), (64, 64, 8, 3, 4, DOT, ROW)],
    ("router", 256): [(32, 64, 8, 3, 4, DOT, ROW), (16, 64, 16, 3, 4, DOT, ROW), (16, 128, 16, 2, 4, DOT, ROW), (32, 128, 8, 2, 4, DOT, ROW)],
    ("dense", 128): [(128, 64, 4, 3, 4, DOT, ROW), (64, 64, 8, 3, 4, DOT, ROW)],
    ("dense", 256): [(64, 64, 4, 3, 4, DOT, ROW), (128, 64, 2, 3, 4, DOT, ROW)],
}


def _block_m(tokens: int, mode: int) -> int:
    """Rows of x per program: the FMA mode takes the token count itself, the tl.dot modes at least 16."""
    return tokens if mode == FMA else max(16, tokens)


def _valid(cfg, n: int, k: int, tokens: int, two_w: bool) -> bool:
    """Whether cfg can run this shape: tile sizes divide the shape, the scratch buffers are big enough, shared memory and registers are plausible, the grid is neither tiny nor huge, and the last split to arrive does not have to sum more than 64K values."""
    bn, bk, sk, stages, warps, mode, layout = cfg
    bm = _block_m(tokens, mode)
    if min(bn, bk, sk) < 1 or n % bn or k % bk or not 1 <= sk <= k // bk or not 2 <= stages <= 8 or sk * n * bm > _PART_CAP or n // bn > _CNT_CAP:
        return False
    if not 32 <= (n // bn) * sk <= 1100 or sk * bm * bn > 65536:
        return False
    if mode == FMA:
        welem = 4 if two_w else 2
        loaded = bn * bk * welem // 4 // (32 * warps)
        return (tokens <= 8 and layout == ROW and bn <= 16 and 128 <= bk <= 8192 and bm * bn * min(bk, 256) // (32 * warps) <= 64 and loaded <= 64
                and stages * (2 * bm + welem * bn) * bk <= _SMEM_BYTES)
    if bm < 16 or bn < (64 if mode == SWAP else 16) or bn > 256 or bk < 32 or bk > 1024:
        return False
    if layout >= TMA and (not _TMA_OK or two_w or bk > 256):
        return False
    return stages * ((2 * bn if two_w else bn) + bm) * bk * 2 <= _SMEM_BYTES


def _packed_weight(layer: str, n: int, bn: int, bk: int, layout: int, state) -> torch.Tensor:
    """The weight as tile-major [N/bn, K/bk, bn, bk] (NK) or [K/bk, N/bn, bn, bk] (KN), made on first use and kept in state."""
    key = (layer, n, bn, bk, layout)
    if key not in state["packed"]:
        w = state["w"][(layer, n)]
        tiles = w.view(n // bn, bn, w.shape[1] // bk, bk)
        state["packed"][key] = (tiles.permute(0, 2, 1, 3) if layout == NK else tiles.permute(2, 0, 1, 3)).contiguous()
    return state["packed"][key]


def _weight_desc(layer: str, n: int, bn: int, bk: int, state):
    key = (layer, n, bn, bk)
    if key not in state["desc"]:
        state["desc"][key] = TensorDescriptor.from_tensor(state["w"][(layer, n)], [bn, bk])
    return state["desc"][key]


def _launch_triton(cfg, x: torch.Tensor, w: torch.Tensor, w2: Optional[torch.Tensor], n: int, out_dtype, tokens: int, state) -> torch.Tensor:
    bn, bk, sk, stages, warps, mode, layout = cfg
    m, k = x.shape
    out = torch.empty((m, n), dtype=out_dtype, device=x.device)
    _skinny_gemm_kernel[(n // bn, sk)](
        x, w, w if w2 is None else w2, out, state["part"], state["cnt"], m, n, k,
        BLOCK_M=_block_m(tokens, mode), BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=sk, MODE=mode, TWO_W=w2 is not None, PACKED=layout if layout in (NK, KN) else 0, STAGES=stages,
        num_warps=warps, num_stages=stages,
    )
    return out


def _launch_tma(cfg, x: torch.Tensor, desc, n: int, tokens: int, state) -> torch.Tensor:
    bn, bk, sk, stages, warps, mode, layout = cfg
    m, k = x.shape
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _tma_gemm_kernel[(n // bn, sk)](
        x, desc, out, state["part"], state["cnt"], m, n, k,
        BLOCK_M=_block_m(tokens, mode), BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=sk, MODE=mode, STAGES=stages,
        num_warps=warps, num_stages=stages,
    )
    return out


def _run_cfg(cfg, x: torch.Tensor, layer: str, n: int, tokens: int, state) -> torch.Tensor:
    if cfg[0] == "mm":
        return _run_mm(x, layer, n, state, cfg[1], cfg[2])
    if cfg[0] == "mb":
        return _launch_mb(x, state["mb"][(layer, n)][(cfg[1], cfg[2], cfg[3])], n, cfg[4], cfg[5])
    if cfg[0] == "dg":
        return _launch_dg(cfg, x, layer, n, state)
    if cfg[0] == "rt":
        return _launch_router(cfg, x, state)
    if cfg[0] == "wg":
        return _launch_wg(cfg, x, layer, n, state)
    mode, layout = cfg[5], cfg[6]
    if layer == "router":
        if mode == FMA:
            return _launch_triton(cfg, x, state["router_raw"][:n], None, n, torch.float32, tokens, state)
        hilo = state["router_hilo"]
        return _launch_triton(cfg, x, hilo[:n], hilo[256:256 + n], n, torch.float32, tokens, state)
    if layout >= TMA:
        return _launch_tma(cfg, x, _weight_desc(layer, n, cfg[0], cfg[1], state), n, tokens, state)
    w = _packed_weight(layer, n, cfg[0], cfg[1], layout, state) if layout in (NK, KN) else state["w"][(layer, n)]
    return _launch_triton(cfg, x, w, None, n, torch.bfloat16, tokens, state)


def _run_mm(x: torch.Tensor, layer: str, n: int, state, op: str = "mm", layout: str = "nk") -> torch.Tensor:
    """x @ W.T through cuBLAS, with op and layout from MM_CALLS (the defaults are plain torch.mm on the given weight). The router multiplies its stacked bf16 hi and lo halves into fp32 and adds the halves."""
    if layer == "router":
        if n != 256:
            return torch.mm(x.float(), state["router_raw"][:n].t())
        w, kw = state["router_hilo"], {"out_dtype": torch.float32}
    else:
        w, kw = state["w"][(layer, n)], {}
    b = w.t() if layout == "nk" else state["wkn"][(layer, n)]
    if op == "mm":
        res = torch.mm(x, b, **kw)
    elif op == "bmm":
        res = torch.bmm(x[None], b[None], **kw)[0]
    elif op == "lt":
        res = torch.addmm(state["bias0"][n], x, b)
    else:
        res = torch.empty((x.shape[0], w.shape[0]), dtype=torch.float32 if kw else x.dtype, device=x.device)
        torch.mm(w, x.t(), out=res.t())
    return torch.add(res[:, :256], res[:, 256:]) if layer == "router" else res


def kernel_fn(data: Inputs, state: Dict[str, Any]) -> torch.Tensor:
    x = data["x"]
    layer = data["config"]["layer"]
    n = data["config"]["n"]
    tokens = _plan_tokens(x.shape[0])
    cfg = None if tokens is None else state["plans"].get((layer, n, tokens))
    if cfg is None:
        return _run_mm(x, layer, n, state)
    if not x.is_contiguous():
        x = x.contiguous()
    return _run_cfg(cfg, x, layer, n, tokens, state)


def _race(fns, flush, reps: int = 8, rounds: int = 8, replays: int = 5) -> List[float]:
    """Microseconds per flush-then-fn pair of each fn, inf for one that cannot be captured. Each fn becomes `reps` pairs in one CUDA graph, the graphs are replayed in turn `rounds` x `replays` times each, and the best replay of each counts."""
    graphs = []
    for fn in fns:
        try:
            fn()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(reps):
                    flush()
                    fn()
            graphs.append(graph)
        except Exception as e:
            print(f"[plan] could not capture a candidate: {type(e).__name__}: {str(e)[:80]}")
            graphs.append(None)
    best = [float("inf")] * len(fns)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(rounds):
        for i, graph in enumerate(graphs):
            for _ in range(replays if graph is not None else 0):
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                best[i] = min(best[i], start.elapsed_time(end))
    return [b * 1000.0 / reps for b in best]


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm().clamp(min=1e-30))


def _checker(state, layer: str, n: int, tokens: int, x: torch.Tensor, ref: torch.Tensor, tol: float, failures: List[int]):
    """Returns check(cfg): whether cfg is valid for the shape, builds and runs on this GPU, and matches ref within tol in relative L2."""
    k = state["k"][layer]
    two_w = layer == "router"

    def check(cfg):
        if cfg[0] not in ("mm", "mb", "dg", "rt", "wg") and not _valid(cfg, n, k, tokens, two_w):
            return False
        try:
            err = _rel_l2(_run_cfg(cfg, x, layer, n, tokens, state), ref)
            if not err <= tol:
                print(f"[plan] {layer} n={n} m={tokens} {cfg} rejected: rel L2 {err:.2e} > {tol:g}")
                return False
            return True
        except Exception as e:  # for example more shared memory than this GPU has
            failures[0] += 1
            if failures[0] <= 6:
                print(f"[plan] {layer} n={n} m={tokens} {cfg} failed: {type(e).__name__}: {str(e)[:80]}")
            return False

    return check


def _soak(cfg, x, layer: str, n: int, tokens: int, state, ref: torch.Tensor, runs: int = 200) -> float:
    """Runs cfg `runs` times on the same input and returns the worst relative L2 error against ref, to catch races that a single check misses."""
    den = ref.norm()
    worst = torch.zeros((), dtype=torch.float64, device=ref.device)
    for _ in range(runs):
        out = _run_cfg(cfg, x, layer, n, tokens, state)
        worst = torch.maximum(worst, (out.double() - ref).norm() / den)
    return float(worst)


def _reference(state, layer: str, n: int, tokens: int, gen, w_ref: torch.Tensor):
    k = state["k"][layer]
    x = torch.randn((tokens, k), generator=gen, device="cuda").to(torch.bfloat16)
    return x, x.double() @ w_ref.T


def _mb_finalists(state, layer: str, n: int, tokens: int, x: torch.Tensor, check, flush, flush_us: float, top: int = 2) -> list:
    """Races the launch variants of the mbarrier kernel for this shape and returns the fastest `top` that pass check as ("mb", tiles per CTA, blocks per stage, weight layout, stages, x from global)."""
    if time.time() > state["cu_deadline"]:
        return []
    mps = state["mb"][(layer, n)]
    variants = _mb_variants(mps, tokens)
    if not variants:
        return []
    fns = [lambda v=v: _launch_mb(x, mps[v[:3]], n, v[3], v[4]) for v in variants]
    us = [t - flush_us for t in _race(fns, flush, reps=4, rounds=3, replays=3)]
    out = []
    for t, v in sorted(zip(us, variants)):
        cfg = ("mb",) + v
        if check(cfg):
            out.append((cfg, t))
        if len(out) == top:
            break
    print(f"[cuda] {layer} n={n} m={tokens}: " + " ".join(f"{c[1:]}={t:.1f}" for c, t in out))
    return [c for c, _ in out]


def _plan_group(state, layer: str, n: int, token_list: List[int], deadline: float, flush, flush_us: float, gen) -> None:
    """Choose the config of every token count in token_list for one (layer, n) and record it in state["plans"] when it beats the default torch.mm. Up to 32 tokens the candidates are the shape's finalists, from 128 tokens the cuBLAS calls of MM_CALLS."""
    k = state["k"][layer]
    two_w = layer == "router"
    w = state["router_hilo"] if two_w else state["w"][(layer, n)]
    w_ref = (state["router_raw"][:n] if two_w else w).double()
    tol = 2e-5 if two_w else 5e-3
    failures = [0]
    for tokens in token_list:
        late = time.time() > deadline
        if tokens > 32:
            calls = [c for c in MM_CALLS[1:] if not (two_w and c[0] in ("t", "lt"))]
            cands = [("mm",) + c for c in calls] if TUNE and not late else []
            if cands:
                state["wkn"].setdefault((layer, n), w.t().contiguous())
                cands += _BIG_SEEDS[("router" if two_w else "dense", tokens)]
        elif TUNE:
            cands = _FINALISTS[(_seed_key(layer, n), tokens)][:1 if late else 3]
        else:
            cands = _SEEDS[_seed_key(layer, n)]
        x, ref = _reference(state, layer, n, tokens, gen, w_ref)
        check = _checker(state, layer, n, tokens, x, ref, tol, failures)
        ok = []
        for cfg in cands:
            if check(cfg):
                ok.append(cfg)
                if not TUNE:
                    break
        if TUNE and tokens <= 32 and not ok:  # no finalist builds here: take the first fallback config that does
            ok = next(([c] for c in _SEEDS[_seed_key(layer, n)] if check(c)), [])
        if TUNE and tokens <= 32 and (layer, n) in state["mb"]:
            try:
                ok += _mb_finalists(state, layer, n, tokens, x, check, flush, flush_us)
            except Exception as e:
                print(f"[cuda] {layer} n={n} m={tokens} search failed: {type(e).__name__}: {str(e)[:120]}")
        if TUNE and layer == "router":
            ok += _router_finalists(state, tokens, check)
        if TUNE and _WG is not None:
            try:
                ok += _wg_finalists(state, layer, n, tokens, x, check, flush, flush_us)
            except Exception as e:
                print(f"[wg] {layer} n={n} m={tokens} search failed: {type(e).__name__}: {str(e)[:120]}")
        if TUNE:
            try:
                ok += _dg_finalists(state, layer, n, tokens, x, check, deadline)
            except Exception as e:
                print(f"[dg] {layer} n={n} m={tokens} search failed: {type(e).__name__}: {str(e)[:120]}")
        best, shown = None, ""
        if ok and not TUNE:
            best = ok[0]
        elif ok:
            fns = [lambda: _run_mm(x, layer, n, state)] + [lambda c=c: _run_cfg(c, x, layer, n, tokens, state) for c in ok]
            us = [t - flush_us for t in _race(fns, flush)]
            for i in sorted(range(1, len(fns)), key=us.__getitem__):
                if us[0] < us[i] * MM_MARGIN:
                    break
                worst = _soak(ok[i - 1], x, layer, n, tokens, state, ref)
                if worst <= tol:
                    best = ok[i - 1]
                    break
                print(f"[plan] {layer} n={n} m={tokens} {ok[i - 1]} rejected in soak: worst rel L2 {worst:.2e} > {tol:g}")
            shown = f" | us mm={us[0]:.1f} " + " ".join(f"{c}={t:.1f}" for c, t in zip(ok, us[1:]))
        if best is not None:
            state["plans"][(layer, n, tokens)] = best
        print(f"[plan] {layer} n={n} m={tokens}: {best if best is not None else 'mm'}{shown}")
    planned = [c for (l, nn, _), c in state["plans"].items() if (l, nn) == (layer, n)]
    used_wg = {c[1] for c in planned if c[0] == "wg"}
    if layer not in ("pooler", "router"):  # these copies stay for the diagnostic sweep
        state["wg"] = {key: copy for key, copy in state["wg"].items() if key[:2] != (layer, n) or key[2] in used_wg}
    if not any(c[0] == "mm" and c[2] == "kn" for c in planned):
        state["wkn"].pop((layer, n), None)
    used = {key[2:] for key in state["packed"] if key[:2] == (layer, n)} & {(c[0], c[1], c[6]) for c in planned if c[0] not in ("mm", "mb", "dg", "rt", "wg")}
    state["packed"] = {key: copy for key, copy in state["packed"].items() if key[:2] != (layer, n) or key[2:] in used}


def _plan_shapes(state, groups) -> None:
    """Fill state["plans"] with one config per (layer, n, tokens), or leave it out to use torch.mm.

    groups is a list of (layer, n, [tokens]) in search order. Each candidate is built and checked against an FP64 reference on random input, which also compiles it, and a candidate that fails to build or is wrong is dropped. With TUNE the survivors and the default torch.mm are raced under CUDA graph replay with a cold L2 and the fastest wins; otherwise the first survivor wins.
    """
    props = torch.cuda.get_device_properties(0)
    l2_bytes = getattr(props, "L2_cache_size", 0) or (64 << 20)
    flush_buf = torch.empty(max(int(l2_bytes * 2.5), 32 << 20) // 4, dtype=torch.int32, device="cuda")
    flush = lambda: flush_buf.sum()
    flush_us = _race([lambda: None], flush)[0] if TUNE else 0.0
    start = time.time()
    gen = torch.Generator(device="cuda").manual_seed(1234)
    for layer, n, token_list in groups:
        try:
            _plan_group(state, layer, n, token_list, start + TUNE_BUDGET_S, flush, flush_us, gen)
        except Exception as e:  # a failed search leaves the plans found so far and torch.mm for the rest of this layer
            print(f"[plan] {layer} n={n} search stopped: {type(e).__name__}: {str(e)[:120]}")
    print(f"[plan] planning took {time.time() - start:.0f}s, flush-only {flush_us:.1f}us per replay, {len(state['packed'])} packed weights and {len(state['wkn'])} transposed weights kept")


def _mb_diag(state, flush, flush_us) -> None:
    """Prints the sweep over the kernel settings for 1, 8, 16 and 32 tokens: each variant is (tiles per CTA, blocks per stage, weight layout, ring depth, x from global) with its time in microseconds, fastest 8 of them."""
    gen = torch.Generator(device="cuda").manual_seed(7)
    for (layer, n), mps in state["mb"].items():
        for tokens in (1, 8, 16, 32):
            if layer == "unpooler" and (n == 1024) != (tokens <= 8):  # the unpooler runs a 1024-row slice up to 8 tokens and all rows above
                continue
            x = torch.randn((tokens, state["k"][layer]), generator=gen, device="cuda").to(torch.bfloat16)
            variants = _mb_variants(mps, tokens)
            us = [t - flush_us for t in _race([lambda v=v: _launch_mb(x, mps[v[:3]], n, v[3], v[4]) for v in variants], flush, reps=4, rounds=3, replays=3)]
            order = sorted(range(len(variants)), key=us.__getitem__)
            print(f"[mbsweep] {layer} n={n} m={tokens} of {len(variants)}: " + " ".join(f"{variants[i]}={us[i]:.1f}" for i in order[:8]) + f" slowest {us[order[-1]]:.1f}")


def prepare(weights: Weights) -> Dict[str, Any]:
    global _TMA_OK
    started = time.time()
    device = weights["qkv_gate"].device
    _TMA_OK = TensorDescriptor is not None and torch.cuda.get_device_capability()[0] >= 9
    state: Dict[str, Any] = {"plans": {}, "w": {}, "k": {}, "packed": {}, "desc": {}, "wkn": {}, "bias0": {}, "wg": {}, "pack12": {}, "pack12n": {}}
    _build_wg()
    groups = []
    for layer in ("qkv_gate", "o", "pooler", "unpooler"):
        w = weights[layer].contiguous()
        state["k"][layer] = w.shape[1]
        state["w"][(layer, w.shape[0])] = w
        state["bias0"][w.shape[0]] = torch.zeros(w.shape[0], dtype=torch.bfloat16, device=device)
        if layer == "unpooler":
            # The unpooler computes only its 1024-row slice up to 8 tokens and all rows above that.
            state["w"][(layer, 1024)] = w[:1024].contiguous()
            groups.append((layer, 1024, [8, 1]))
            groups.append((layer, w.shape[0], [16, 32, 128, 256]))
        else:
            groups.append((layer, w.shape[0], [8, 1, 16, 32, 128, 256]))

    router = weights["router"].contiguous()
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state["router_raw"] = router
    state["router_hilo"] = torch.cat([hi, lo]).contiguous()  # [512, 8192]: rows 0-255 hi, rows 256-511 lo
    if router.shape == (256, 8192) and _build_router() is not None:
        state["router_pack"] = _pack_router(hi, lo)
    state["k"]["router"] = router.shape[1]
    groups.append(("router", router.shape[0], [8, 1, 16, 32, 128, 256]))

    state["part"] = torch.empty(_PART_CAP, dtype=torch.float32, device=device)
    state["cnt"] = torch.zeros(_CNT_CAP, dtype=torch.int32, device=device)

    state["mb"] = {}
    if _get_ext() is not None:
        try:
            for layer, n in (("qkv_gate", 2304), ("o", 8192), ("pooler", 4096), ("unpooler", 1024), ("unpooler", 8192)):
                pack = _pack_weight(state["w"][(layer, n)])
                print(f"[pack] {layer} n={n}: {'ok, ' + str(int(pack.rows.numel())) + ' escapes' if pack else 'rejected'} ({time.time() - started:.0f}s)")
                if pack is not None:
                    state["pack12"][(layer, n)] = pack
                    state["mb"][(layer, n)] = {(rt, u, sm): mp for (rt, u) in _MB_GEOMETRIES for sm in _MB_LAYOUTS if (mp := _mb_layout(pack, rt, u, sm)) is not None}
        except Exception as e:  # without packs every shape keeps its Triton / cuBLAS plan
            print(f"[pack] failed: {type(e).__name__}: {str(e)[:200]}")
            state["mb"] = {}
    state["cu_deadline"] = time.time() + MB_BUDGET_S

    try:
        _plan_shapes(state, groups)
    except Exception as e:  # any planning failure leaves torch.mm for every shape
        print(f"[plan] planning failed, using torch.mm everywhere: {type(e).__name__}: {str(e)[:200]}")
        state["plans"].clear()
        state["wkn"].clear()
    try:
        props = torch.cuda.get_device_properties(0)
        l2_bytes = getattr(props, "L2_cache_size", 0) or (64 << 20)
        fb = torch.empty(max(int(l2_bytes * 2.5), 32 << 20) // 4, dtype=torch.int32, device="cuda")
        fl = lambda: fb.sum()
        fus = _race([lambda: None], fl)[0]
        if _WG is not None:
            _wg_diag(state, fl, fus)
    except Exception as e:
        print(f"[wgdiag] failed: {type(e).__name__}: {str(e)[:200]}")
    for (layer, n, tokens), cfg in list(state["plans"].items()):
        if cfg[0] != "dg":
            continue
        for m in sorted({tokens - 1, tokens // 2 + 1, tokens // 2 + 2}):
            try:
                _launch_dg(cfg, torch.zeros((m, state["k"][layer]), dtype=torch.bfloat16, device=device), layer, n, state)
            except Exception as e:
                print(f"[dg] {layer} n={n} m={m}: {type(e).__name__}: {str(e)[:100]}; plan for {tokens} tokens dropped")
                state["plans"].pop((layer, n, tokens), None)
                break
    torch.cuda.synchronize()
    print(f"[plan] prepare() took {time.time() - started:.0f}s")
    return state


try:
    _get_ext()
    _build_router()
    _build_wg()
except Exception as _e:  # a missing GPU at import time only delays the build to prepare()
    print(f"[cuda] import-time build skipped: {type(_e).__name__}: {str(_e)[:100]}")
