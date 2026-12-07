# okc: problem=muse_prefill_layer
"""Optimized prefill layer for Muse Spark Open on NVIDIA H200 under TP8/EP8.

Fusions and cross-layer optimizations:
1. Unified Pre-Attention Triton Kernel (_fused_pre_attn_kernel):
   Fuses per-head RMSNorm of Q and K, interleaved RoPE (for sliding layers), per-tensor scaling (k_scale/v_scale GPU pointers), direct FP8 quantization and store of K and V into the paged KV cache (supporting arbitrary page sizes and slot 0), and direct FP8 quantization of Q into a contiguous query buffer in a SINGLE kernel launch.
2. In-Place Post-Attention Norm + Gate (_fused_post_attn_kernel):
   Reads gate logits directly from the strided QKV tensor at offset (Hq + 2*Hkv)*d, computes per-head RMSNorm and sigmoid gate, writing out in-place in BF16.
3. Concatenated Pooler + Router GEMM:
   Packs [pooler; router_hi; router_lo] into a single contiguous [4608, 8192] BF16 matrix, computing pooler and router in ONE single GEMM on the main stream, completely eliminating side stream launches, events, and stream synchronization.
4. Fused Routing & EP8 Local ID Mapping (fused_routing_kernel):
   In ONE single Triton kernel, adds hi + lo router logits in FP32, computes sigmoid, biased top-8 expert selection, score renormalization, and maps global expert IDs to local expert IDs (0..31 or -1) via (topk_ids - local_start) % 256.
5. Post-Expert Norm:
   _post_expert_norm_weighted_sum_kernel early-exits on non-local slots (< 0), and rounds (x * w) to BF16 before computing variance to match reference.py.
6. Zero-Aware Sliced Unpooler & Fused FFN Boundary (ffn_boundary_sliced_kernel):
   Handles both sliced unpooling (tokens <= 8) and full unpooling (prefill shapes).
7. Triton Routed Experts (replaces the Marlin MoE path):
   prepare() repacks the NVFP4 expert weights losslessly into 16-bit words (see LAYOUT), once in the plane layout and once in the block layout (see SCALE_ASM_FOLDED), and tunes the expert kernels on the judge GPU for each of the token counts 753, 3012 and 16384, on a synthetic skewed routing under CUDA-graph replay with a cold L2.
   The gate-up GEMM and the down GEMM are tuned separately (block size, tile width, warps, stages, programs per SM, K split), and every candidate is checked against a float32 PyTorch dequantize reference on a sample of routes before it can be chosen.
   The Triton path is a multi-block align (_align_count_kernel, _align_scatter_kernel) and one grouped GEMM kernel per weight layout (_moe_gemm_block_kernel and _moe_gemm_plane_kernel) used for the gate-up GEMM with SiLU and mul fused in, and for the down GEMM.
   The grouped-GEMM path dequantizes the experts that have routes to a bf16 scratch on every call and runs torch._grouped_mm on it.
   When the tuner finds it faster, the grouped-GEMM path instead dequantizes all 32 experts on a side CUDA stream that kernel_fn forks at its start and joins before the first grouped GEMM, so the dequantization runs while the attention and dense GEMMs do.
   kernel_fn runs the plan of the bucket nearest in log scale to its token count.
8. Pre- and post-attention kernels with fewer programs: one program per token and four q heads (_fused_pre_attn_kernel), one program per token (_fused_post_attn_kernel).
"""

import math
import time
from typing import TypedDict

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn
from torch.utils.cpp_extension import load_inline

try:
    from sgl_kernel.flash_attn import flash_attn_with_kvcache
except ImportError:
    flash_attn_with_kvcache = None

try:
    from sglang.kernels.ops.kvcache.kvcache import store_cache
    from sglang.srt.layers.muse_spark_layers import (
        MuseSpark1xNormPreservingResidualConnection,
        MuseSpark1xRMSNorm,
        MuseSpark1xRMSNormWithInputScale,
    )
    from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl
    from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
    from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
    from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
except ImportError:
    # Local runs without SGLang: every SGLang name is None.
    store_cache = None
    MuseSpark1xNormPreservingResidualConnection = MuseSpark1xRMSNorm = MuseSpark1xRMSNormWithInputScale = None
    _bf16_gemm_dispatch_impl = None
    FusedPostNormResidualPreNorm = FusedRMSNormGate = FusedQKNorm = None


class Weights(TypedDict):
    qkv_gate: torch.Tensor            # bfloat16 [2304, 8192]: q 16x64, k 2x64, v 2x64, output gate 16x64
    o: torch.Tensor                   # bfloat16 [8192, 1024]
    attn_residual_gate: torch.Tensor  # bfloat16 [8192], the post-attention residual gate's weight
    pre_ffn_norm: torch.Tensor        # bfloat16 [8192] (applied as 1 + w)
    router: torch.Tensor              # float32 [256, 8192]
    router_bias: torch.Tensor         # float32 [256], added to the scores only to choose experts
    pooler: torch.Tensor              # bfloat16 [4096, 8192]
    pre_expert_norm: torch.Tensor     # bfloat16 [4096] (applied as 1 + w)
    w13: torch.Tensor                 # uint8 [32, 8192, 2048]: this GPU's experts, gate then up rows, packed E2M1
    w13_sf: torch.Tensor              # float8_e4m3fn [32, 8192, 256]
    w13_gs: torch.Tensor              # float32 [32]
    w2: torch.Tensor                  # uint8 [32, 4096, 2048]
    w2_sf: torch.Tensor               # float8_e4m3fn [32, 4096, 256]
    w2_gs: torch.Tensor               # float32 [32]
    post_expert_norm: torch.Tensor    # bfloat16 [4096] (applied as 1 + w, before normalizing)
    unpooler: torch.Tensor            # bfloat16 [8192, 4096]; up to 8 tokens only rows 0-1023 (this GPU's slice)
    post_ffn_norm: torch.Tensor       # bfloat16 [8192] (applied as 1 + w, before normalizing)
    ffn_residual_gate: torch.Tensor   # bfloat16 [8192]
    next_pre_attn_norm: torch.Tensor  # bfloat16 [8192], the next layer's input norm (applied as 1 + w)


class Config(TypedDict):
    batch: int            # B sequences
    q_len: int            # L: 1 for decode, 8 for a verify block (causal inside it); 200-16384 on muse_prefill_layer
    tokens: int           # T = B * L, request-major
    hidden: int           # 8192
    num_q_heads: int      # 16 per GPU under TP8
    num_kv_heads: int     # 2
    head_dim: int         # 64
    page_size: int        # 1 in the scored cases (as SGLang serves Muse on H200), 64 in some tests
    window: int           # 2048 on sliding-window layers (a token and the 2,047 before it); 0 = all
    rope_theta: float     # 500000 on sliding-window layers (interleaved RoPE); 0 = no RoPE
    qk_scale_factor: float
    sm_scale: float       # 1/8
    kv_scale: float       # the cache scales' value: 1 in the scored cases (SGLang leaves them unset)
    n_experts: int        # 256
    top_k: int            # 8
    local_experts: int    # 32: this GPU computes experts local_start .. local_start + 31


class Inputs(TypedDict):
    stream: torch.Tensor      # float32 [T, 8192], the residual stream
    attn_input: torch.Tensor  # bfloat16 [T, 8192], the normalized stream (the previous layer's boundary wrote it)
    k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    positions: torch.Tensor   # int64 [T], each new token's position (seq_lens[b] + i)
    cache_loc: torch.Tensor   # int64 [T], each new token's flat cache row (page * page_size + offset)
    cache_seqlens: torch.Tensor  # int32 [B], seq_lens + L
    cu_seqlens_q: torch.Tensor   # int32 [B+1], 0, L, 2L, ...
    scheduler_metadata: torch.Tensor | None  # int32, FA3's tile schedule (get_scheduler_metadata) on full-attention decode steps, else None
    k_scale: torch.Tensor     # float32 [], key = e4m3 * k_scale: 1 in the scored cases, 1/64 in some tests
    v_scale: torch.Tensor     # float32 []
    page_table: torch.Tensor  # int32 [B, max_pages], physical page of each logical page (-1 unused)
    seq_lens: torch.Tensor    # int32 [B], cached tokens per request; the block starts at this position
    local_start: torch.Tensor # int32 [1], this GPU's first expert (a multiple of 32; its weights are w13[0], ...)
    config: Config


HIDDEN = 8192
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
FP8_E4M3_MAX = 448.0
FP8 = torch.float8_e4m3fn
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096
SLICED_UNPOOL_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8 # 1024
ROPE_THETA = 500_000.0
PRE_ATTN_Q_SPLIT = 4
PRE_ATTN_WARPS = 4
POST_ATTN_WARPS = 4
HAS_NATIVE_FP8 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9
ROUTER_MULTIPLIER = 0.1767766952966369


def _gemm(x, w):
    if _bf16_gemm_dispatch_impl is None:
        return x @ w.T
    return _bf16_gemm_dispatch_impl(x, w, None)


def _param(w):
    return nn.Parameter(w.contiguous(), requires_grad=False)


def _norm(cls, w, size, eps, **kw):
    norm = cls(size, eps=eps, has_weight=w is not None, zero_centered_gamma=True, **kw)
    if w is not None:
        norm.weight = _param(w)
        norm.precompute_effective_weight()
    return norm


def _residual(w):
    gate = MuseSpark1xNormPreservingResidualConnection(HIDDEN, temperature=0.3)
    gate.gate = _param(w)
    gate.precompute_coefficients()
    return gate


@triton.jit
def _store_fp32_as_fp8(ptr, x, mask, HAS_NATIVE_FP8: tl.constexpr):
    """Stores x as E4M3 at ptr: a plain store when the GPU converts FP32 to FP8 (SM89 and later), else the byte is built by hand and ptr points at uint8."""
    if HAS_NATIVE_FP8:
        tl.store(ptr, x, mask=mask)
    else:
        sign = tl.where(x < 0, 1, 0)
        ax = tl.abs(x)
        is_sub = ax < 0.015625
        sub_mant = tl.minimum(7, (ax * 512.0 + 0.5).to(tl.int32))
        log2_ax = tl.log2(tl.maximum(ax, 1e-12))
        exp = tl.minimum(15, tl.maximum(1, (log2_ax + 7.0).to(tl.int32)))
        scale = tl.exp2((exp - 7).to(tl.float32))
        mant = ((ax / scale - 1.0) * 8.0 + 0.5).to(tl.int32)
        overflow = mant >= 8
        exp = tl.where(overflow, tl.minimum(15, exp + 1), exp)
        mant = tl.where(overflow, 0, tl.minimum(7, tl.maximum(0, mant)))
        u = tl.where(is_sub, sub_mant, (exp << 3) | mant)
        u = tl.where((exp >= 15) & (mant >= 7), 0x7E, u)
        val = (sign << 7) | u
        tl.store(ptr, val.to(tl.uint8), mask=mask)


@triton.jit
def _norm_rope(base, heads, cols, eps, cos, sin, HAS_ROPE: tl.constexpr, D: tl.constexpr):
    """RMS-normalizes each head's D values starting at base + heads * D, rounds to BF16, then applies the interleaved RoPE with cos and sin of shape [1, D]. Returns FP32 [len(heads), D]."""
    raw = tl.load(base + heads[:, None] * D + cols[None, :]).to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(raw * raw, axis=1) / D + eps)[:, None]
    x = (raw * rstd).to(tl.bfloat16).to(tl.float32)
    if HAS_ROPE:
        raw_p = tl.load(base + heads[:, None] * D + (cols ^ 1)[None, :]).to(tl.float32)
        xp = (raw_p * rstd).to(tl.bfloat16).to(tl.float32)
        x = tl.where((cols % 2 == 0)[None, :], x * cos - xp * sin, xp * sin + x * cos)
    return x


@triton.jit
def _fused_pre_attn_kernel(
    QKV,
    POS,
    INV_FREQ_PTR,
    CACHE_LOC,
    K_CACHE,
    V_CACHE,
    Q_FP8,
    K_SCALE_PTR,
    V_SCALE_PTR,
    stride_qkv,
    eps,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    Q_SPLIT: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    SCALED: tl.constexpr,
    HAS_NATIVE_FP8: tl.constexpr,
    FP8_MAX: tl.constexpr = FP8_E4M3_MAX,
):
    """QK-norm and RoPE on the q and k heads, FP8 q for the attention kernel, and FP8 k and v written to the cache row of the token.
    Grid (tokens, Q_SPLIT + 1): programs 0..Q_SPLIT-1 each take an equal share of the q heads and the last program takes the k and v heads."""
    token = tl.program_id(0)
    part = tl.program_id(1)
    cols = tl.arange(0, D)
    row = QKV + token * stride_qkv

    cos = 0.0
    sin = 0.0
    if HAS_ROPE:
        angle = tl.load(POS + token).to(tl.float32) * tl.load(INV_FREQ_PTR + cols // 2)
        cos = tl.cos(angle)[None, :]
        sin = tl.sin(angle)[None, :]

    if part < Q_SPLIT:
        q_heads = part * (NUM_Q_HEADS // Q_SPLIT) + tl.arange(0, NUM_Q_HEADS // Q_SPLIT)
        q = _norm_rope(row, q_heads, cols, eps, cos, sin, HAS_ROPE, D)
        q = tl.minimum(tl.maximum(q, -FP8_MAX), FP8_MAX)
        q_dst = token * (NUM_Q_HEADS * D) + q_heads[:, None] * D + cols[None, :]
        _store_fp32_as_fp8(Q_FP8 + q_dst, q, None, HAS_NATIVE_FP8)
    else:
        kv_heads = tl.arange(0, NUM_KV_HEADS)
        loc = tl.load(CACHE_LOC + token).to(tl.int64)
        kv_dst = loc * (NUM_KV_HEADS * D) + kv_heads[:, None] * D + cols[None, :]

        k = _norm_rope(row + NUM_Q_HEADS * D, kv_heads, cols, eps, cos, sin, HAS_ROPE, D)
        if SCALED:
            k = k / tl.load(K_SCALE_PTR)
        k = tl.minimum(tl.maximum(k, -FP8_MAX), FP8_MAX)
        if loc >= 0:
            _store_fp32_as_fp8(K_CACHE + kv_dst, k, None, HAS_NATIVE_FP8)

        v = tl.load(row + (NUM_Q_HEADS + NUM_KV_HEADS) * D + kv_heads[:, None] * D + cols[None, :]).to(tl.float32)
        if SCALED:
            v = v / tl.load(V_SCALE_PTR)
        v = tl.minimum(tl.maximum(v, -FP8_MAX), FP8_MAX)
        if loc >= 0:
            _store_fp32_as_fp8(V_CACHE + kv_dst, v, None, HAS_NATIVE_FP8)


@triton.jit
def _fused_post_attn_kernel(
    OUT,
    QKV,
    Y,
    stride_qkv,
    gate_offset,
    eps,
    NUM_Q_HEADS: tl.constexpr,
    D: tl.constexpr,
):
    """Per head RMSNorm of the attention output times sigmoid of the output gate, one program per token.
    Input: OUT [tokens, NUM_Q_HEADS * D] bf16; the gate is read from QKV at column gate_offset. Output: Y [tokens, NUM_Q_HEADS * D] bf16."""
    token = tl.program_id(0)
    index = tl.arange(0, NUM_Q_HEADS)[:, None] * D + tl.arange(0, D)[None, :]

    x = tl.load(OUT + token * (NUM_Q_HEADS * D) + index).to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(x * x, axis=1) / D + eps)[:, None]
    gate = tl.load(QKV + token * stride_qkv + gate_offset + index).to(tl.float32)
    y = x * rstd * tl.sigmoid(gate)
    tl.store(Y + token * (NUM_Q_HEADS * D) + index, y.to(tl.bfloat16))


@triton.jit
def fused_routing_kernel(
    HILO_PTR,
    BIAS_PTR,
    TOPK_WEIGHTS_PTR,
    TOPK_IDS_PTR,
    LOCAL_IDS_PTR,
    LOCAL_START_PTR,
    num_tokens,
    stride_hilo_m,
    stride_w_m,
    stride_id_m,
    ROUTER_MULTIPLIER: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    LOCAL_EXPERTS: tl.constexpr,
):
    token_id = tl.program_id(0)
    if token_id >= num_tokens:
        return

    expert_offs = tl.arange(0, 256)
    hilo_row = HILO_PTR + token_id * stride_hilo_m
    hi = tl.load(hilo_row + expert_offs).to(tl.float32)
    lo = tl.load(hilo_row + 256 + expert_offs).to(tl.float32)
    logits = (hi + lo) * ROUTER_MULTIPLIER

    scores = tl.sigmoid(logits)
    bias = tl.load(BIAS_PTR + expert_offs)
    scores_for_topk = scores + bias

    selected_mask = tl.zeros([256], dtype=tl.int1)
    topk_ids = tl.zeros([8], dtype=tl.int32)
    topk_scores = tl.zeros([8], dtype=tl.float32)

    for k in tl.static_range(8):
        masked_scores = tl.where(selected_mask, -float("inf"), scores_for_topk)
        max_idx = tl.argmax(masked_scores, axis=0)
        is_max = expert_offs == max_idx
        selected_mask = selected_mask | is_max
        score_val = tl.sum(tl.where(is_max, scores, 0.0), axis=0)

        topk_ids = tl.where(tl.arange(0, 8) == k, max_idx.to(tl.int32), topk_ids)
        topk_scores = tl.where(tl.arange(0, 8) == k, score_val, topk_scores)

    score_sum = tl.sum(topk_scores, axis=0) + 1e-15
    norm_weights = topk_scores / score_sum

    local_start = tl.load(LOCAL_START_PTR).to(tl.int32)
    local_rel = (topk_ids - local_start) & (NUM_EXPERTS - 1)
    local_ids = tl.where(local_rel < LOCAL_EXPERTS, local_rel, -1)

    offs_k = tl.arange(0, 8)
    tl.store(TOPK_WEIGHTS_PTR + token_id * stride_w_m + offs_k, norm_weights)
    tl.store(TOPK_IDS_PTR + token_id * stride_id_m + offs_k, topk_ids)
    tl.store(LOCAL_IDS_PTR + token_id * stride_id_m + offs_k, local_ids)


@triton.jit
def _perm(k, PLANE: tl.constexpr):
    """Position, in the block layout, of the activation with index k in a row of 4 * PLANE activations.
    Index 64T + 16c + 4j + 2hh + e is stored at j * PLANE + 16T + 8hh + 2c + e: the activations of plane j are one contiguous run of PLANE elements, in the order of the plane's weight words (word 16T + 8hh + 2c + e of the plane's tile)."""
    b = k % 64
    return (b % 16 // 4) * PLANE + (k // 64) * 16 + 8 * (b % 4 // 2) + 2 * (b // 16) + b % 2


@triton.jit
def _strided_pre_expert_norm_kernel(
    X_PTR,
    W_PTR,
    Y_PTR,
    num_tokens,
    stride_x_m,
    stride_y_m,
    eps,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_LAYOUT: tl.constexpr,
):
    token_id = tl.program_id(0)
    if token_id >= num_tokens:
        return

    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    x = tl.load(X_PTR + token_id * stride_x_m + offs, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / D
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(W_PTR + offs, mask=mask, other=0.0).to(tl.float32)

    y = (x * rstd * w).to(tl.bfloat16)
    # BLOCK_LAYOUT stores column k at _perm(k). Otherwise column 16g + 4j + u is stored at column j * (D // 4) + 4g + u, the plane order of _permute_k.
    if BLOCK_LAYOUT:
        out_offs = _perm(offs, D // 4)
    else:
        out_offs = offs % 4 + (offs // 16) * 4 + ((offs // 4) % 4) * (D // 4)
    tl.store(Y_PTR + token_id * stride_y_m + out_offs, y, mask=mask)


@triton.jit
def _post_expert_norm_weighted_sum_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    ids_ptr,
    row_of_ptr,
    TOPK: tl.constexpr,
    H: tl.constexpr,
    eps,
    BLOCK_H: tl.constexpr,
    INDIRECT: tl.constexpr,
):
    tok = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    # Check if this token routes to any local expert before loading weights
    has_any_local = False
    for k in tl.static_range(TOPK):
        if tl.load(ids_ptr + tok * TOPK + k) >= 0:
            has_any_local = True

    if not has_any_local:
        tl.store(out_ptr + tok * H + offs, tl.zeros([BLOCK_H], dtype=tl.bfloat16), mask=mask)
        return

    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)

    for k in tl.static_range(TOPK):
        expert_id = tl.load(ids_ptr + tok * TOPK + k)
        if expert_id >= 0:
            if INDIRECT:
                base = tl.load(row_of_ptr + tok * TOPK + k) * H
            else:
                base = (tok * TOPK + k) * H
            x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            # Ensure (x * w) is rounded to bfloat16 before computing variance to match post_expert_norm in reference.py
            y = (x * w).to(tl.bfloat16).to(tl.float32)
            var = tl.sum(y * y, axis=0) / H
            y = y * tl.rsqrt(var + eps)
            s = tl.load(s_ptr + tok * TOPK + k).to(tl.float32)
            acc += y * s

    tl.store(out_ptr + tok * H + offs, acc.to(tl.bfloat16), mask=mask)


@triton.jit
def ffn_boundary_sliced_kernel(
    UNPOOLED_PTR,       # [T, 1024] bf16
    STREAM_PTR,         # [T, 8192] fp32 (in)
    NEXT_ATTN_OUT_PTR,  # [T, 8192] bf16 (out)
    STREAM_OUT_PTR,     # [T, 8192] fp32 (out)
    POST_W_PTR,         # [8192] bf16 (post_ffn_norm 1+w)
    ALPHA_PTR,          # [8192] fp32
    BETA_PTR,           # [8192] fp32
    PRE_W_PTR,          # [8192] bf16 (next_pre_attn_norm 1+w)
    num_tokens,
    stride_u_m,
    stride_s_m,
    stride_out_m,
    POST_NORM_EPS: tl.constexpr,
    RMS_EPS: tl.constexpr,
    HIDDEN: tl.constexpr,       # 8192
    UNPOOL_SLICE: tl.constexpr, # 1024
):
    token_id = tl.program_id(0)
    if token_id >= num_tokens:
        return

    offs = tl.arange(0, 8192)
    is_slice = offs < UNPOOL_SLICE

    u_ptr = UNPOOLED_PTR + token_id * stride_u_m
    u_val = tl.load(u_ptr + offs, mask=is_slice, other=0.0).to(tl.float32)

    post_w = tl.load(POST_W_PTR + offs).to(tl.float32)
    post_in = tl.where(is_slice, (u_val * post_w).to(tl.bfloat16).to(tl.float32), 0.0)

    post_sum_sq = tl.sum(post_in * post_in, axis=0)
    post_rstd = tl.rsqrt(post_sum_sq / 8192.0 + POST_NORM_EPS)

    normed_branch = tl.where(is_slice, (post_in * post_rstd).to(tl.bfloat16).to(tl.float32), 0.0)

    s_ptr = STREAM_PTR + token_id * stride_s_m
    stream = tl.load(s_ptr + offs).to(tl.float32)

    alpha = tl.load(ALPHA_PTR + offs).to(tl.float32)
    beta = tl.load(BETA_PTR + offs).to(tl.float32)

    new_stream = alpha * stream + beta * normed_branch
    s_out_ptr = STREAM_OUT_PTR + token_id * stride_s_m
    tl.store(s_out_ptr + offs, new_stream)

    pre_sum_sq = tl.sum(new_stream * new_stream, axis=0)
    pre_rstd = tl.rsqrt(pre_sum_sq / 8192.0 + RMS_EPS)

    pre_w = tl.load(PRE_W_PTR + offs).to(tl.float32)
    next_attn = (new_stream * pre_rstd * pre_w).to(tl.bfloat16)

    out_ptr = NEXT_ATTN_OUT_PTR + token_id * stride_out_m
    tl.store(out_ptr + offs, next_attn)


# ---------------------------------------------------------------------------------------------
# Triton and grouped-GEMM routed-experts paths: lossless repack of the NVFP4 weights, a multi-block align kernel, a grouped GEMM that dequantizes the weights in registers, and a dequantize-then-torch._grouped_mm alternative.
# ---------------------------------------------------------------------------------------------

MD = tl.constexpr(D_EXPERT)  # width of the MoE block: the hidden size of its input and output, and each expert's intermediate size
TOPK = tl.constexpr(TOP_K)
NLOCAL = tl.constexpr(LOCAL_EXPERTS)
NVFP4_BLOCK = 16  # weights per E4M3 block scale
GROUP = tl.constexpr(NVFP4_BLOCK)

# Weight layout.
# A row of K weights is stored as K / 4 sixteen-bit words.
# Group g of 16 weights (one E4M3 scale) is stored in the 4 words 4g..4g+3, word 4g+u holding the 4 weights 16g + 4j + u for j = 0..3, one E2M1 code per plane j.
# LAYOUT[j][field] is the bit of the word that holds that field of plane j's code (m is the mantissa bit, e0 and e1 the exponent bits, s the sign).
# Plane 3 has every field already at its bf16 bit position (one mask), plane 0 needs one shift for all of its fields, and planes 1 and 2 each need two shifts.
LAYOUT = (
    {"m": 0, "e0": 1, "e1": 2, "s": 9},
    {"m": 10, "e0": 3, "e1": 4, "s": 11},
    {"m": 12, "e0": 13, "e1": 14, "s": 5},
    {"m": 6, "e0": 7, "e1": 8, "s": 15},
)
# Bit position the same field has in the bf16 that is built from it: a code (s, e1, e0, m) placed at sign bit 15, exponent bits 8-7 and top mantissa bit 6 is code * 2^-126 (denormal for 0.5).
_BF16_BIT = {"m": 6, "e0": 7, "e1": 8, "s": 15}
_FIELDS = ("m", "e0", "e1", "s")


def _plane_asm(j: int) -> str:
    """PTX for plane j. $0 = output bf16x2, $1 = two packed 16-bit words, $2 = bf16x2 scale for each word.
    Each field of the code is shifted to its bf16 position and masked, fields that share a shift are taken together, and one bf16x2 fma by the scale finishes the dequantization."""
    by_shift = {}
    for f in _FIELDS:
        by_shift.setdefault(_BF16_BIT[f] - LAYOUT[j][f], []).append(f)
    lines = [".reg .b32 z, a, b;", "mov.b32 z, 0;"]
    for i, (shift, fields) in enumerate(sorted(by_shift.items())):
        mask = sum(1 << _BF16_BIT[f] for f in fields)
        mask |= mask << 16
        dst = "a" if i == 0 else "b"
        if shift > 0:
            lines.append(f"shl.b32 {dst}, $1, {shift};")
        elif shift < 0:
            lines.append(f"shr.b32 {dst}, $1, {-shift};")
        else:
            lines.append(f"mov.b32 {dst}, $1;")
        lines.append(f"and.b32 {dst}, {dst}, 0x{mask:08X};")
        if i:
            lines.append("or.b32 a, a, b;")
    lines.append("fma.rn.bf16x2 $0, a, $2, z;")
    return "{\n" + "\n".join(lines) + "\n}"


PLANE0_ASM = tl.constexpr(_plane_asm(0))
PLANE1_ASM = tl.constexpr(_plane_asm(1))
PLANE2_ASM = tl.constexpr(_plane_asm(2))
PLANE3_ASM = tl.constexpr(_plane_asm(3))
# E4M3 scale byte to bf16: the byte's sign, exponent and mantissa are placed at bf16 bits 15, 10-7 and 6-4 (value scale * 2^-120, denormal for small bytes), then two fmas by 2^119 and 2^120 give scale * 2^119.
# The weight tile therefore comes out as weight * 2^-7, which the epilogue undoes together with the global scale.
# $0 and $1 are two bf16x2 outputs, $2 holds four scale bytes.
SCALE_ASM = tl.constexpr("""
{
.reg .b32 z, c119, c120, u, v;
mov.b32 z, 0;
mov.b32 c119, 0x7B007B00;
mov.b32 c120, 0x7B807B80;
prmt.b32 u, $2, z, 0x1404;
and.b32 v, u, 0x7F007F00;
shr.b32 v, v, 4;
and.b32 u, u, 0x80008000;
or.b32 u, u, v;
fma.rn.bf16x2 u, u, c119, z;
fma.rn.bf16x2 $0, u, c120, z;
prmt.b32 u, $2, z, 0x3424;
and.b32 v, u, 0x7F007F00;
shr.b32 v, v, 4;
and.b32 u, u, 0x80008000;
or.b32 u, u, v;
fma.rn.bf16x2 u, u, c119, z;
fma.rn.bf16x2 $1, u, c120, z;
}
""")
# Factor the epilogue applies to undo the 2^-7 in the dequantized tile.
TILE_SCALE = tl.constexpr(128.0)


@triton.jit
def _dequant_tile(w_ptrs, s_ptrs, BN: tl.constexpr, BK: tl.constexpr):
    """Loads a [BN, BK / 4] block of weight words and the matching [BN, BK / 16] scale bytes (one scale per 4 words) and returns the 4 dequantized planes, each bf16 [BN, BK / 4].
    Plane j column 4g + u is weight 16g + 4j + u of the BK-weight block."""
    q = tl.load(w_ptrs)
    sc = tl.load(s_ptrs)
    x = tl.inline_asm_elementwise(SCALE_ASM, "=r,=r,r", [sc], tl.bfloat16, is_pure=True, pack=4)
    x = tl.reshape(tl.broadcast_to(x[:, :, None], (BN, BK // 16, 4)), (BN, BK // 4))
    p0 = tl.inline_asm_elementwise(PLANE0_ASM, "=r,r,r", [q, x], tl.bfloat16, is_pure=True, pack=2)
    p1 = tl.inline_asm_elementwise(PLANE1_ASM, "=r,r,r", [q, x], tl.bfloat16, is_pure=True, pack=2)
    p2 = tl.inline_asm_elementwise(PLANE2_ASM, "=r,r,r", [q, x], tl.bfloat16, is_pure=True, pack=2)
    p3 = tl.inline_asm_elementwise(PLANE3_ASM, "=r,r,r", [q, x], tl.bfloat16, is_pure=True, pack=2)
    return p0, p1, p2, p3


@triton.jit(do_not_specialize=["n"])
def _align_count_kernel(ids_ptr, counts_ptr, n, CHUNK: tl.constexpr):
    """Program p counts, for each local expert, the routes among ids[p * CHUNK : (p + 1) * CHUNK] that go to it.
    Input: ids [n] int32, the local expert of each route or -1 for a route to another GPU.
    Output: counts [programs, 32] int32."""
    p = tl.program_id(0)
    offs = p * CHUNK + tl.arange(0, CHUNK)
    ids = tl.load(ids_ptr + offs, mask=offs < n, other=-1)
    experts = tl.arange(0, NLOCAL)
    hits = (ids[:, None] == experts[None, :]).to(tl.int32)
    tl.store(counts_ptr + p * NLOCAL + experts, tl.sum(hits, axis=0))


@triton.jit(do_not_specialize=["n", "P"])
def _align_scatter_kernel(ids_ptr, counts_ptr, sorted_ptr, bexp_ptr, nblk_ptr, ends_ptr, row_of_ptr, n, P,
                          BM: tl.constexpr, CHUNK: tl.constexpr, PP: tl.constexpr):
    """Second half of the align: program p places the routes of its chunk into their expert's BM-row blocks.
    Input: ids [n], counts [P, 32] from _align_count_kernel (P programs, PP >= P a power of two).
    Output: sorted_ptr, route indices grouped by expert in blocks of BM rows with the unused tail of each expert's last block set to n; bexp_ptr, the expert of each block; nblk_ptr[0], the number of blocks; ends_ptr[e], the row after expert e's last block; row_of_ptr[r], the position of local route r in sorted_ptr (not written for routes to other GPUs).
    Routes of one expert keep their original order."""
    pid = tl.program_id(0)
    experts = tl.arange(0, NLOCAL)
    rows = tl.arange(0, PP)
    table = tl.load(counts_ptr + rows[:, None] * NLOCAL + experts[None, :], mask=(rows < P)[:, None], other=0)
    totals = tl.sum(table, axis=0)
    before = tl.sum(tl.where((rows < pid)[:, None], table, 0), axis=0)
    blocks = (totals + BM - 1) // BM
    first_block = tl.cumsum(blocks, axis=0) - blocks
    start = first_block * BM + before

    offs = pid * CHUNK + tl.arange(0, CHUNK)
    ids = tl.load(ids_ptr + offs, mask=offs < n, other=-1)
    hits = (ids[:, None] == experts[None, :]).to(tl.int32)
    dest = tl.sum(hits * (tl.cumsum(hits, axis=0) - 1 + start[None, :]), axis=1)
    tl.store(sorted_ptr + dest, offs, mask=ids >= 0)
    tl.store(row_of_ptr + offs, dest, mask=ids >= 0)

    pad = tl.arange(0, BM)
    for e in range(pid, NLOCAL, P):
        mine = experts == e
        count = tl.sum(tl.where(mine, totals, 0))
        nb = tl.sum(tl.where(mine, blocks, 0))
        fb = tl.sum(tl.where(mine, first_block, 0))
        tl.store(sorted_ptr + fb * BM + count + pad, n, mask=(nb > 0) & (count + pad < nb * BM))
        tl.store(ends_ptr + e, (fb + nb) * BM)
        for b0 in range(0, nb, 64):
            bi = b0 + tl.arange(0, 64)
            tl.store(bexp_ptr + fb + bi, e, mask=bi < nb)
    if pid == 0:
        tl.store(nblk_ptr, tl.sum(blocks))


# Block layout, the second weight and activation layout: the GEMM reads its scales with one 64-bit shared-memory load per lane and its activations in 16-element runs.
# Words: group g of 16 weights is still 4 words, word u holding the 4 weights 16g + 4j + u for j = 0..3, but with g = 4t + c and u = 2hh + e that word is column 16t + 8hh + 2c + e of the row (see _repack_block_words).
# In the tensor-core operand layout a thread holds columns 2c, 2c + 1, 2c + 8 and 2c + 9 of every block of 16 columns, which are the 4 words of one group, so each thread needs one scale per row and block of 4 groups.
# Scales: see _repack_block_scales. A negative scale byte is made positive by flipping the signs of the 16 codes it covers, so the dequantization is a plain multiplication.
# Activations: _perm gives the position of each activation.
# E4M3 scale byte (non-negative) to bf16: shifting the byte left by 4 puts its exponent at bf16 bits 10-7 and its mantissa at bits 6-4, which is scale * 2^-120 (denormal for small bytes), and two fmas by 2^119 and 2^120 give scale * 2^119.
# $0 and $1 are two bf16x2 outputs, $2 holds four scale bytes; byte 2i goes to the low half of output i and byte 2i + 1 to its high half.
SCALE_ASM_FOLDED = tl.constexpr("""
{
.reg .b32 z, c119, c120, u;
mov.b32 z, 0;
mov.b32 c119, 0x7B007B00;
mov.b32 c120, 0x7B807B80;
prmt.b32 u, $2, z, 0x4140;
shl.b32 u, u, 4;
fma.rn.bf16x2 u, u, c119, z;
fma.rn.bf16x2 $0, u, c120, z;
prmt.b32 u, $2, z, 0x4342;
shl.b32 u, u, 4;
fma.rn.bf16x2 u, u, c119, z;
fma.rn.bf16x2 $1, u, c120, z;
}
""")


@triton.jit
def _scale_ptrs(s_base, pn, k0, n_w, BN: tl.constexpr, BK: tl.constexpr):
    """Pointers to the scale bytes [2 * BN, BK / 32] of output rows [pn * BN, (pn + 1) * BN) and weights [k0, k0 + BK), for a matrix of n_w rows that starts at s_base (see _repack_block_scales for the order)."""
    offs = tl.multiple_of(pn * (16 * BN) + (k0 // 256) * (16 * n_w) + (k0 % 256) // 32, BK // 32)
    return s_base + offs + tl.arange(0, 2 * BN)[:, None] * 8 + tl.arange(0, BK // 32)[None, :]


@triton.jit
def _dequant_planes(q, sc, BN: tl.constexpr, BK: tl.constexpr):
    """Dequantizes the weight words q [BN, BK / 4] with the scale bytes sc [2 * BN, BK / 32] into 4 planes, each bf16 [BN, BK / 4] and equal to weight * 2^-7.
    Plane j column w is weight 64 * (w // 16) + 16 * (w % 8 // 2) + 4 * j + 2 * (w % 16 // 8) + w % 2 of the BK-weight block."""
    sc = tl.reshape(sc, (BN // 16, 8, 4, BK // 128, 2, 2))
    x = tl.inline_asm_elementwise(SCALE_ASM_FOLDED, "=r,=r,r", [sc], tl.bfloat16, is_pure=True, pack=4)
    x = tl.reshape(tl.permute(x, (0, 5, 1, 3, 4, 2)), (BN, BK // 64, 4))
    x = tl.reshape(tl.broadcast_to(x[:, :, None, :, None], (BN, BK // 64, 2, 4, 2)), (BN, BK // 4))
    p0 = tl.inline_asm_elementwise(PLANE0_ASM, "=r,r,r", [q, x], tl.bfloat16, is_pure=True, pack=2)
    p1 = tl.inline_asm_elementwise(PLANE1_ASM, "=r,r,r", [q, x], tl.bfloat16, is_pure=True, pack=2)
    p2 = tl.inline_asm_elementwise(PLANE2_ASM, "=r,r,r", [q, x], tl.bfloat16, is_pure=True, pack=2)
    p3 = tl.inline_asm_elementwise(PLANE3_ASM, "=r,r,r", [q, x], tl.bfloat16, is_pure=True, pack=2)
    return p0, p1, p2, p3


@triton.jit
def _dequant_dot(acc, q, sc, a0, a1, a2, a3, BN: tl.constexpr, BK: tl.constexpr):
    """Returns acc + sum over j of plane_j @ a_j, where the planes are the dequantized weight block (q, sc) and a_j holds the activations that go with plane j."""
    p0, p1, p2, p3 = _dequant_planes(q, sc, BN, BK)
    acc = tl.dot(p0, a0, acc)
    acc = tl.dot(p1, a1, acc)
    acc = tl.dot(p2, a2, acc)
    acc = tl.dot(p3, a3, acc)
    return acc


@triton.jit
def _store_result(acc, acc_up, scale, out_ptrs, valid, SWIGLU: tl.constexpr):
    """Scales the finished sums by the global scale and stores them as bf16, skipping padding rows.
    SWIGLU=True stores silu(gate) * up from the sums acc (gate) and acc_up (up). SWIGLU=False stores acc and ignores acc_up."""
    if SWIGLU:
        gate = acc * scale
        up = acc_up * scale
        res = gate / (1.0 + tl.exp(-gate)) * up
    else:
        res = acc * scale
    tl.store(out_ptrs, res.to(tl.bfloat16), mask=valid[None, :])


@triton.jit(do_not_specialize=["n"])
def _moe_gemm_block_kernel(a_ptr, w_ptr, s_ptr, gs_ptr, sorted_ptr, bexp_ptr, nblk_ptr, out_ptr, part_ptr, cnt_ptr, n,
                           SWIGLU: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PERSIST: tl.constexpr, SPLIT: tl.constexpr):
    """_moe_gemm_plane_kernel on the block layout: weights, scales and activations as described at SCALE_ASM_FOLDED.
    SWIGLU=True: a_ptr is the layer's expert input [tokens, 4096] in the order of _perm, the weights are w13, and out [n, 4096] gets silu(gate) * up as bf16 at the row of each route, in the order of _perm.
    SWIGLU=False: a_ptr is that intermediate [n, 4096], the weights are w2, and out [n, 4096] gets the expert output as bf16 at the row of each route in natural column order.
    The grid and the PERSIST loop are those of _moe_gemm_plane_kernel, with SPLIT work items per tile: item i is slice i % SPLIT of the K range of tile i // SPLIT.
    With SPLIT > 1 every item writes its fp32 partial sums to part_ptr and counts itself in cnt_ptr; the last item of a tile adds the partials in slice order (so the result does not depend on arrival order), stores the result and sets the counter back to zero."""
    NPN: tl.constexpr = MD // BN
    nprog = tl.num_programs(0)
    if PERSIST:
        step = nprog
    else:
        step = 1 << 30
    total = tl.load(nblk_ptr) * (NPN * SPLIT)
    for item in range(tl.program_id(0) + tl.program_id(1) * nprog, total, step):
        tile = item // SPLIT
        ks = item % SPLIT
        b = tile // NPN
        pn = tile % NPN
        e = tl.load(bexp_ptr + b)
        rows = tl.load(sorted_ptr + b * BM + tl.arange(0, BM))
        valid = rows < n
        if SWIGLU:
            a_rows = rows // TOPK
            n_w = 2 * MD
        else:
            a_rows = rows
            n_w = MD
        n0 = pn * BN + tl.arange(0, BN)
        wcol = tl.arange(0, BK // 4)
        # Column w of plane j holds weight 64 * (w // 16) + 16 * (w % 8 // 2) + 4 * j + 2 * (w % 16 // 8) + w % 2 of the BK-weight block, whose activation is stored at j * (MD // 4) + k0 // 4 + w (see _perm).
        a_ptrs = a_ptr + a_rows[None, :] * MD + wcol[:, None]
        e64 = e.to(tl.int64)
        w_ptrs = w_ptr + e64 * (n_w * (MD // 4)) + n0[:, None] * (MD // 4) + wcol[None, :]
        s_base = s_ptr + e64 * ((MD // GROUP) * n_w)
        acc = tl.zeros((BN, BM), tl.float32)
        if SWIGLU:
            acc_up = tl.zeros((BN, BM), tl.float32)
        for kk in range(0, MD // SPLIT, BK):
            k0 = ks * (MD // SPLIT) + kk
            a0 = tl.load(a_ptrs + k0 // 4, mask=valid[None, :], other=0.0)
            a1 = tl.load(a_ptrs + (k0 // 4 + MD // 4), mask=valid[None, :], other=0.0)
            a2 = tl.load(a_ptrs + (k0 // 4 + MD // 2), mask=valid[None, :], other=0.0)
            a3 = tl.load(a_ptrs + (k0 // 4 + 3 * (MD // 4)), mask=valid[None, :], other=0.0)
            q = tl.load(w_ptrs + k0 // 4)
            sc = tl.load(_scale_ptrs(s_base, pn, k0, n_w, BN, BK))
            acc = _dequant_dot(acc, q, sc, a0, a1, a2, a3, BN, BK)
            if SWIGLU:
                qu = tl.load(w_ptrs + (MD * (MD // 4) + k0 // 4))
                scu = tl.load(_scale_ptrs(s_base + 16 * MD, pn, k0, n_w, BN, BK))
                acc_up = _dequant_dot(acc_up, qu, scu, a0, a1, a2, a3, BN, BK)
        scale = tl.load(gs_ptr + e) * TILE_SCALE
        if SWIGLU:
            out_ptrs = out_ptr + rows[None, :] * MD + _perm(n0, MD // 4)[:, None]
        else:
            out_ptrs = out_ptr + rows[None, :] * MD + n0[:, None]
        if SPLIT == 1:
            if SWIGLU:
                _store_result(acc, acc_up, scale, out_ptrs, valid, SWIGLU)
            else:
                _store_result(acc, acc, scale, out_ptrs, valid, SWIGLU)
        else:
            cell = tl.arange(0, BN)[:, None] * BM + tl.arange(0, BM)[None, :]
            if SWIGLU:
                slot = 2 * BN * BM
            else:
                slot = BN * BM
            first = tile.to(tl.int64) * SPLIT * slot
            tl.store(part_ptr + first + ks * slot + cell, acc, cache_modifier=".cg")
            if SWIGLU:
                tl.store(part_ptr + first + ks * slot + BN * BM + cell, acc_up, cache_modifier=".cg")
            arrived = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel")
            if arrived == SPLIT - 1:
                total_acc = tl.zeros((BN, BM), tl.float32)
                for s in tl.static_range(SPLIT):
                    total_acc += tl.load(part_ptr + first + s * slot + cell, cache_modifier=".cg")
                if SWIGLU:
                    total_up = tl.zeros((BN, BM), tl.float32)
                    for s in tl.static_range(SPLIT):
                        total_up += tl.load(part_ptr + first + s * slot + BN * BM + cell, cache_modifier=".cg")
                    _store_result(total_acc, total_up, scale, out_ptrs, valid, SWIGLU)
                else:
                    _store_result(total_acc, total_acc, scale, out_ptrs, valid, SWIGLU)
                tl.atomic_xchg(cnt_ptr + tile, 0)


@triton.jit(do_not_specialize=["n"])
def _moe_gemm_plane_kernel(a_ptr, w_ptr, s_ptr, gs_ptr, sorted_ptr, bexp_ptr, nblk_ptr, out_ptr, n,
                           SWIGLU: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PERSIST: tl.constexpr):
    """Grouped GEMM over the BM-row blocks of the align output, each against its expert's weights.
    SWIGLU=True: a_ptr is the layer's expert input [tokens, 4096], the weights are w13 (gate rows then up rows), and out [n, 4096] gets silu(gate) * up as bf16 at the row of each route.
    SWIGLU=False: a_ptr is that intermediate [n, 4096], the weights are w2, and out [n, 4096] gets the expert output as bf16 at the row of each route.
    Both activation inputs are in the plane order of _permute_k, so the A tile of one plane is 64 contiguous bytes per row; the SWIGLU output is written in that order too, and the other output is in natural column order.
    A tile is BN output columns of one block. With PERSIST the grid is 1-D and each program walks the tiles pid, pid + grid, ... up to the number of blocks the align kernel found. Without it the grid is (4096 / BN, upper bound on blocks) and each program does one tile or none.
    The weights are the left operand of the matrix multiply (rows = output columns) and the BM activation rows the right operand, so the dequantized weight tile feeds the tensor cores without a transpose."""
    NPN: tl.constexpr = MD // BN
    nprog = tl.num_programs(0)
    if PERSIST:
        step = nprog
    else:
        step = 1 << 30
    total = tl.load(nblk_ptr) * NPN
    for tile in range(tl.program_id(0) + tl.program_id(1) * nprog, total, step):
        b = tile // NPN
        pn = tile % NPN
        e = tl.load(bexp_ptr + b)
        rows = tl.load(sorted_ptr + b * BM + tl.arange(0, BM))
        valid = rows < n
        if SWIGLU:
            a_rows = rows // TOPK
            n_w = 2 * MD
        else:
            a_rows = rows
            n_w = MD
        n0 = pn * BN + tl.arange(0, BN)
        wcol = tl.arange(0, BK // 4)
        g = tl.arange(0, BK // 16)
        # Word w of plane j holds weight 16 * (w // 4) + 4 * j + w % 4, which the plane order stores at column j * (MD // 4) + w.
        a_ptrs = a_ptr + a_rows[None, :] * MD + wcol[:, None]
        e64 = e.to(tl.int64)
        w_ptrs = w_ptr + e64 * (n_w * (MD // 4)) + n0[:, None] * (MD // 4) + wcol[None, :]
        s_ptrs = s_ptr + e64 * ((MD // GROUP) * n_w) + n0[:, None] + g[None, :] * n_w
        acc = tl.zeros((BN, BM), tl.float32)
        if SWIGLU:
            acc_up = tl.zeros((BN, BM), tl.float32)
        for k0 in range(0, MD, BK):
            a0 = tl.load(a_ptrs + k0 // 4, mask=valid[None, :], other=0.0)
            a1 = tl.load(a_ptrs + (k0 // 4 + MD // 4), mask=valid[None, :], other=0.0)
            a2 = tl.load(a_ptrs + (k0 // 4 + 2 * (MD // 4)), mask=valid[None, :], other=0.0)
            a3 = tl.load(a_ptrs + (k0 // 4 + 3 * (MD // 4)), mask=valid[None, :], other=0.0)
            p0, p1, p2, p3 = _dequant_tile(w_ptrs + k0 // 4, s_ptrs + (k0 // GROUP) * n_w, BN, BK)
            acc = tl.dot(p0, a0, acc)
            acc = tl.dot(p1, a1, acc)
            acc = tl.dot(p2, a2, acc)
            acc = tl.dot(p3, a3, acc)
            if SWIGLU:
                p0, p1, p2, p3 = _dequant_tile(w_ptrs + (MD * (MD // 4) + k0 // 4), s_ptrs + (MD + (k0 // GROUP) * n_w), BN, BK)
                acc_up = tl.dot(p0, a0, acc_up)
                acc_up = tl.dot(p1, a1, acc_up)
                acc_up = tl.dot(p2, a2, acc_up)
                acc_up = tl.dot(p3, a3, acc_up)
        scale = tl.load(gs_ptr + e) * TILE_SCALE
        if SWIGLU:
            out_col = n0 % 4 + (n0 // 16) * 4 + ((n0 // 4) % 4) * (MD // 4)
        else:
            out_col = n0
        out_ptrs = out_ptr + rows[None, :] * MD + out_col[:, None]
        if SWIGLU:
            gate = acc * scale
            up = acc_up * scale
            res = gate / (1.0 + tl.exp(-gate)) * up
        else:
            res = acc * scale
        tl.store(out_ptrs, res.to(tl.bfloat16), mask=valid[None, :])


@triton.jit
def _dequant_experts_kernel(w_ptr, s_ptr, ends_ptr, out_ptr, N_W: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Dequantizes the experts that have routes to bf16, for torch._grouped_mm. Grid (experts, N_W // BN).
    Input: w [E, N_W, 1024] int16 words and s [E, 256, N_W] scale bytes (the layout _plane_bank returns), ends [32] from _align_routes.
    Output: out [E, N_W, 4096] bf16 holding weight * 2^-7 (the scale _moe_gemm_plane_kernel undoes in its epilogue), the weight at column 16g + 4j + u of a row stored at column j * 1024 + 4g + u, the plane order of _permute_k. Experts without routes are not written."""
    e = tl.program_id(0)
    first_row = tl.load(ends_ptr + e - 1, mask=e > 0, other=0)
    if tl.load(ends_ptr + e) > first_row:
        n0 = tl.program_id(1) * BN + tl.arange(0, BN)
        wcol = tl.arange(0, BK // 4)
        g = tl.arange(0, BK // 16)
        e64 = e.to(tl.int64)
        w_ptrs = w_ptr + e64 * (N_W * (MD // 4)) + n0[:, None] * (MD // 4) + wcol[None, :]
        s_ptrs = s_ptr + e64 * ((MD // GROUP) * N_W) + n0[:, None] + g[None, :] * N_W
        o_ptrs = out_ptr + e64 * (N_W * MD) + n0[:, None] * MD + wcol[None, :]
        for k0 in range(0, MD, BK):
            p0, p1, p2, p3 = _dequant_tile(w_ptrs + k0 // 4, s_ptrs + (k0 // GROUP) * N_W, BN, BK)
            o = o_ptrs + k0 // 4
            tl.store(o, p0)
            tl.store(o + MD // 4, p1)
            tl.store(o + 2 * (MD // 4), p2)
            tl.store(o + 3 * (MD // 4), p3)


@triton.jit(do_not_specialize=["n"])
def _gather_rows_kernel(x_ptr, sorted_ptr, nblk_ptr, a_ptr, n, BM: tl.constexpr, BC: tl.constexpr):
    """Copies the rows of x that the align put in sorted order. Grid (upper bound on blocks, 4096 // BC).
    Input: x [T, 4096], sorted [blocks * BM] route indices (n marks padding), nblk[0] blocks in use.
    Output: a [blocks * BM, 4096] with a[r] = x[sorted[r] // 8] and zeros for padding rows. Blocks past nblk[0] are not written."""
    b = tl.program_id(0)
    if b < tl.load(nblk_ptr):
        rows = b * BM + tl.arange(0, BM)
        routes = tl.load(sorted_ptr + rows)
        cols = tl.program_id(1) * BC + tl.arange(0, BC)
        v = tl.load(x_ptr + (routes // TOPK).to(tl.int64)[:, None] * MD + cols[None, :], mask=(routes < n)[:, None], other=0.0)
        tl.store(a_ptr + rows.to(tl.int64)[:, None] * MD + cols[None, :], v)


@triton.jit
def _swiglu_kernel(h_ptr, bexp_ptr, nblk_ptr, gs13_ptr, gs2_ptr, out_ptr, BM: tl.constexpr, BC: tl.constexpr):
    """silu(gate) * up of the gate-up GEMM output, with both global scales of the expert applied. Grid (upper bound on blocks, 4096 // BC).
    Input: h [blocks * BM, 8192] bf16 from the GEMM of the dequantized w13, which holds the true value / (128 * gs13[e]).
    Output: out [blocks * BM, 4096] bf16 in the plane order of _permute_k, multiplied by 128 * gs2[e] so the down GEMM of the dequantized w2 gives the true output."""
    b = tl.program_id(0)
    if b < tl.load(nblk_ptr):
        e = tl.load(bexp_ptr + b)
        scale1 = tl.load(gs13_ptr + e) * TILE_SCALE
        scale2 = tl.load(gs2_ptr + e) * TILE_SCALE
        rows = (b * BM + tl.arange(0, BM)).to(tl.int64)
        cols = tl.program_id(1) * BC + tl.arange(0, BC)
        gate = tl.load(h_ptr + rows[:, None] * (2 * MD) + cols[None, :]).to(tl.float32) * scale1
        up = tl.load(h_ptr + rows[:, None] * (2 * MD) + MD + cols[None, :]).to(tl.float32) * scale1
        res = gate / (1.0 + tl.exp(-gate)) * up * scale2
        out_cols = cols % 4 + (cols // 16) * 4 + ((cols // 4) % 4) * (MD // 4)
        tl.store(out_ptr + rows[:, None] * MD + out_cols[None, :], res.to(tl.bfloat16))


def _group_words(packed: torch.Tensor) -> torch.Tensor:
    """uint8 [R, K/2] with weight 2i in the low nibble of byte i, to int32 [R, K/4] holding one 16-bit word per 4 weights in the word layout described at LAYOUT: group g of 16 weights is the 4 words 4g .. 4g + 3."""
    rows = packed.shape[0]
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(rows, -1, 4, 4).to(torch.int32)
    word = torch.zeros((rows, codes.shape[1], 4), dtype=torch.int32, device=packed.device)
    for j in range(4):
        for bit, field in enumerate(_FIELDS):
            word |= ((codes[:, :, j, :] >> bit) & 1) << LAYOUT[j][field]
    return word.reshape(rows, -1)


def _as_int16(word: torch.Tensor) -> torch.Tensor:
    """int32 [R, N] holding 16-bit values to int16 [R, N]."""
    rows = word.shape[0]
    return torch.stack(((word & 255).to(torch.uint8), (word >> 8).to(torch.uint8)), dim=-1).reshape(rows, -1).view(torch.int16)


def _repack_words(packed: torch.Tensor) -> torch.Tensor:
    """Plane layout: uint8 [R, K/2] to int16 [R, K/4], word 4g + u of the row being word u of group g."""
    return _as_int16(_group_words(packed))


def _repack_block_words(packed: torch.Tensor) -> torch.Tensor:
    """Block layout: uint8 [R, K/2] to int16 [R, K/4], word u of group g going to column 16 * (g // 4) + 8 * (u // 2) + 2 * (g % 4) + u % 2."""
    rows = packed.shape[0]
    word = _group_words(packed).reshape(rows, -1, 4, 2, 2).permute(0, 1, 3, 2, 4).reshape(rows, -1)
    return _as_int16(word)


def _repack_block_scales(scales: torch.Tensor) -> torch.Tensor:
    """uint8 [R, G] (row, group) to a flat uint8 array in the order _moe_gemm_block_kernel reads it.
    Row n = 16 * B + 8 * rbit + r and group g = 16 * s + 4 * t + c are stored at index ((((s * (R / 16) + B) * 8 + r) * 4 + c) * 4 + t) * 2 + rbit.
    In the tensor-core operand layout the thread with lane = 4 * r + c holds columns 2c, 2c + 1, 2c + 8 and 2c + 9 of every block of 16 word columns in rows r and r + 8 of each block of 16 rows.
    The block word layout puts all of those columns in group 4t + c of the block of 4 groups t, so this thread needs the scales of rows r and r + 8 of groups 4t + c, and they are 8 consecutive bytes per block of 16 groups: a single 64-bit shared-memory load."""
    rows, groups = scales.shape
    return scales.reshape(rows // 16, 2, 8, groups // 16, 4, 4).permute(3, 0, 2, 5, 4, 1).reshape(-1)


def _plane_bank(codes, scales, gs):
    """Plane layout bank. Input: one expert bank, codes uint8 [E, rows, K/2], block scales float8_e4m3fn [E, rows, K/16], per-expert global scales float32 [E].
    Output: the weights as int16 words [E, rows, K/4], the scales as uint8 [E, K/16, rows] so the row dimension is contiguous, and the global scales as a float32 copy."""
    experts, rows, half_k = codes.shape
    w = torch.empty((experts, rows, half_k // 2), dtype=torch.int16, device=codes.device)
    s = torch.empty((experts, scales.shape[2], rows), dtype=torch.uint8, device=codes.device)
    for e in range(experts):
        w[e] = _repack_words(codes[e])
        s[e] = scales[e].view(torch.uint8).t()
    return w, s, gs.to(torch.float32).clone()


def _block_bank(codes, scales, gs):
    """Block layout bank, same input as _plane_bank. Output: the weights as int16 words [E, rows, K/4], the scales as uint8 [E, rows * K/16] in the order of _repack_block_scales, and the global scales as a float32 copy.
    A negative scale is made positive by flipping the sign of the 16 codes it covers, which gives the same weights; block scales from NVFP4 quantization are never negative, so this changes nothing for them. A NaN scale byte (0x7F or 0xFF) is not supported."""
    experts, rows, half_k = codes.shape
    w = torch.empty((experts, rows, half_k // 2), dtype=torch.int16, device=codes.device)
    s = torch.empty((experts, rows * scales.shape[2]), dtype=torch.uint8, device=codes.device)
    for e in range(experts):
        scale_bytes = scales[e].view(torch.uint8)
        flip = (scale_bytes >> 7).repeat_interleave(NVFP4_BLOCK // 2, dim=1) * 0x88
        w[e] = _repack_block_words(codes[e] ^ flip)
        s[e] = _repack_block_scales(scale_bytes & 0x7F)
    return w, s, gs.to(torch.float32).clone()


# Scratch of the block kernel's K split: floats of partial sums (all tiles of one launch) and one arrival counter per tile, which the kernel leaves at zero.
SPLIT_PART_FLOATS = 1 << 27
SPLIT_COUNTERS = 1 << 18


def _split_scratch(device):
    return dict(part=torch.empty(SPLIT_PART_FLOATS, dtype=torch.float32, device=device), cnt=torch.zeros(SPLIT_COUNTERS, dtype=torch.int32, device=device))


def _split_fits(cfg, bm, max_blocks, which):
    """Whether the K split of `cfg` divides the K range into whole loop steps and its partial sums fit the scratch for up to max_blocks blocks of bm rows."""
    tiles = max_blocks * (D_EXPERT // cfg["bn"])
    slot = (2 if which == "13" else 1) * cfg["bn"] * bm
    return (D_EXPERT // cfg["split"]) % cfg["bk"] == 0 and tiles <= SPLIT_COUNTERS and tiles * cfg["split"] * slot <= SPLIT_PART_FLOATS


def _expert_bank(bank_fn, weights):
    """The repacked w13 and w2 of one layout (bank_fn is _plane_bank or _block_bank) as the dict _run_gemm reads: w13, s13, gs13, w2, s2, gs2."""
    w13, s13, gs13 = bank_fn(weights["w13"], weights["w13_sf"], weights["w13_gs"])
    w2, s2, gs2 = bank_fn(weights["w2"], weights["w2_sf"], weights["w2_gs"])
    bank = {"w13": w13, "s13": s13, "gs13": gs13, "w2": w2, "s2": s2, "gs2": gs2}
    if bank_fn is _block_bank:
        bank.update(_split_scratch(w13.device))
    return bank


# ---------------------------------------------------------------------------------------------
# Plans: how the routed experts run. prepare() chooses one plan per token-count bucket.
# A "triton" plan is {"kind": "triton", "layout", "bm", "gemm1", "gemm2"}: routes are aligned into blocks of bm rows, then the gate-up GEMM and the down GEMM each run the kernel of the layout with their own launch settings.
# The layout is "block" (_moe_gemm_block_kernel, the block bank, activations in the order of _perm) or "plane" (_moe_gemm_plane_kernel, the plane bank, activations in the order of _permute_k).
# A "gmm" plan is {"kind": "gmm", "layout": "plane", "bm", "dequant", "overlap"}: the experts are dequantized from the plane bank to a bf16 scratch on every call and torch._grouped_mm runs on it, with bm the rows per align block and dequant the (weight rows per program, weights per loop step, warps) of _dequant_experts_kernel.
# Without overlap only the experts that have routes are dequantized, just before the grouped GEMMs. With overlap all experts are dequantized on a side stream forked at the start of kernel_fn.
# ---------------------------------------------------------------------------------------------


def _gemm_cfg(bn=128, bk=128, warps=4, stages=3, occ=2, nreg=None, split=1):
    """Launch settings of one GEMM kernel.
    bn: output columns per tile (the gate-up GEMM gives gate and up bn each). bk: weights consumed per loop step. warps, stages: Triton launch options.
    occ: programs per SM of a persistent grid, or 0 for a 2-D grid with one program per tile. nreg: cap on registers per thread, or None.
    split: number of K slices that run as separate work items (block layout only; 1 means no split)."""
    return dict(bn=bn, bk=bk, warps=warps, stages=stages, occ=occ, nreg=nreg, split=split)


def _triton_plan(bm, gemm1, gemm2, layout="block"):
    return dict(kind="triton", layout=layout, bm=bm, gemm1=gemm1, gemm2=gemm2)


GMM_DEFAULT_DEQUANT = (64, 512, 4)


def _gmm_plan(bm, dequant=GMM_DEFAULT_DEQUANT, overlap=False):
    return dict(kind="gmm", layout="plane", bm=bm, dequant=dequant, overlap=overlap)


def _cfg_name(cfg):
    return f"bn{cfg['bn']} bk{cfg['bk']} w{cfg['warps']} s{cfg['stages']} " + (f"occ{cfg['occ']}" if cfg["occ"] else "np") + (f" reg{cfg['nreg']}" if cfg["nreg"] else "") + (f" split{cfg['split']}" if cfg["split"] > 1 else "")


def _plan_name(plan):
    if plan["kind"] == "gmm":
        return f"gmm bm{plan['bm']} dequant bn{plan['dequant'][0]} bk{plan['dequant'][1]} w{plan['dequant'][2]}" + (" overlapped" if plan["overlap"] else "")
    return f"triton {plan['layout']} bm{plan['bm']} gemm1 [{_cfg_name(plan['gemm1'])}] gemm2 [{_cfg_name(plan['gemm2'])}]"


# Plans used for each bucket when tuning is off or finds nothing.
DEFAULT_PLANS = {
    753: _triton_plan(64, _gemm_cfg(bn=64, occ=0), _gemm_cfg(occ=0, nreg=168), "plane"),
    3012: _triton_plan(64, _gemm_cfg(bn=64, stages=2, occ=0, nreg=128), _gemm_cfg(occ=0, nreg=168), "plane"),
    16384: _gmm_plan(32),
}
# Launch settings the tuner tries for each layout and block size bm, as (gate-up GEMM candidates, down GEMM candidates), the default first.
# A persistent grid of sms * occ programs only fits when occ programs are resident on an SM, so occ follows the registers and shared memory each setting uses (checked with check_sm90_compile_v5.py).
# The plane lists are the ones H200 timing chose from in cand_prefill_v4.py. The gate-up GEMM holds two accumulators and needs about 250 registers at bm=64 with bn=128 or at bm=128, so the register caps and bn=256 settings are tried for the down GEMM only.
_BM32 = (_gemm_cfg(), _gemm_cfg(stages=4), _gemm_cfg(occ=0), _gemm_cfg(bn=64, occ=3))
_PLANE_BM64 = (
    _gemm_cfg(occ=0), _gemm_cfg(), _gemm_cfg(stages=2), _gemm_cfg(bn=64, occ=3),
    _gemm_cfg(warps=8, stages=2, nreg=128), _gemm_cfg(warps=8, stages=2, occ=0, nreg=128), _gemm_cfg(warps=8, occ=1),
    _gemm_cfg(bn=256, warps=8, stages=2, occ=1), _gemm_cfg(bk=256, warps=8, stages=2, occ=1),
    _gemm_cfg(bn=64, stages=2, occ=4, nreg=128), _gemm_cfg(bn=64, occ=0), _gemm_cfg(bn=64, stages=2, occ=0, nreg=128),
)
_PLANE_BM128 = (
    _gemm_cfg(warps=8, occ=1), _gemm_cfg(warps=8, occ=0), _gemm_cfg(warps=8, stages=4, occ=1), _gemm_cfg(bn=64, occ=1),
    _gemm_cfg(bk=256, warps=8, stages=2, occ=1),
)
# The block kernel reads whole blocks of 128 weights, so bk >= 128. Its gate-up GEMM needs more registers than the plane kernel's (179 against 147 at bm=64, bn=64, 4 warps), which leaves 2 programs per SM, so the bn=64 and bm=32 settings also come with a cap of 168 registers (3 programs per SM, no spill).
# At bn=128 with bm=64 and 4 warps, at bn=256, and at bn=128 with bm=128 the gate-up GEMM spills 1.6 to 2.8 KB, so those settings are left to the plane layout.
_BLOCK_BM64 = (
    _gemm_cfg(bn=64, occ=0), _gemm_cfg(bn=64, occ=3), _gemm_cfg(bn=64, occ=0, nreg=168), _gemm_cfg(bn=64, occ=3, nreg=168), _gemm_cfg(bn=64, stages=2, occ=0, nreg=128), _gemm_cfg(bn=64, stages=2, occ=4, nreg=128),
    _gemm_cfg(warps=8, stages=2, nreg=128), _gemm_cfg(warps=8, stages=2, occ=0, nreg=128), _gemm_cfg(warps=8, occ=1), _gemm_cfg(bk=256, warps=8, stages=2, occ=1),
)
_BLOCK_BM128_DOWN = _PLANE_BM128 + (
    _gemm_cfg(bn=256, warps=8, stages=2, occ=1), _gemm_cfg(warps=8, stages=2, nreg=128), _gemm_cfg(warps=8, stages=2, occ=0, nreg=128), _gemm_cfg(warps=4, stages=2),
)
# K-split settings of the block kernel, tried where the scratch fits (only at the smallest token count): they cut the tail of the last wave of tiles.
_BLOCK_BM32 = _BM32 + (_gemm_cfg(occ=3, nreg=168), _gemm_cfg(occ=0, nreg=168))
_BLOCK_SPLIT_BM32 = (_gemm_cfg(bn=64, occ=3, split=2), _gemm_cfg(occ=0, split=2))
_BLOCK_SPLIT_BM64_GATE_UP = (_gemm_cfg(bn=64, occ=0, split=2), _gemm_cfg(warps=8, occ=1, split=2))
_BLOCK_SPLIT_BM64_DOWN = _BLOCK_SPLIT_BM64_GATE_UP + (_gemm_cfg(bn=64, occ=0, split=4), _gemm_cfg(occ=0, nreg=168, split=2))
GEMM_CANDIDATES = {
    "block": {
        32: (_BLOCK_BM32 + _BLOCK_SPLIT_BM32, _BLOCK_BM32 + _BLOCK_SPLIT_BM32),
        64: (_BLOCK_BM64 + _BLOCK_SPLIT_BM64_GATE_UP, _BLOCK_BM64 + _BLOCK_SPLIT_BM64_DOWN + (_gemm_cfg(occ=0), _gemm_cfg(), _gemm_cfg(stages=2), _gemm_cfg(bn=256, warps=8, stages=2, occ=1),
                                                                                   _gemm_cfg(occ=3, nreg=168), _gemm_cfg(occ=0, nreg=168))),
        128: ((_gemm_cfg(bn=64, occ=1), _gemm_cfg(bn=64, warps=8, occ=1)), _BLOCK_BM128_DOWN),
    },
    "plane": {
        32: (_BM32, _BM32),
        64: (_PLANE_BM64 + (_gemm_cfg(bk=64, stages=4),),
             _PLANE_BM64 + (_gemm_cfg(bk=64, stages=4, occ=3), _gemm_cfg(occ=3, nreg=168), _gemm_cfg(occ=0, nreg=168))),
        128: (_PLANE_BM128 + (_gemm_cfg(bk=64, warps=8, stages=3, occ=1), _gemm_cfg(bk=64, warps=8, stages=4, occ=1)),
              _PLANE_BM128 + (_gemm_cfg(bn=256, warps=8, stages=2, occ=1), _gemm_cfg(warps=8, stages=2, nreg=128),
                              _gemm_cfg(bk=64, warps=8, stages=3, nreg=128), _gemm_cfg(bk=64, warps=8, stages=4, nreg=128),
                              _gemm_cfg(warps=8, stages=2, occ=0, nreg=128), _gemm_cfg(warps=4, stages=2))),
    },
}
# Per token-count bucket: the (layout, block size) pairs to try for the Triton plans and the bm of the grouped-GEMM plans to try.
# The plane plan that H200 timing chose in cand_prefill_v4.py comes first, so a spent time budget still leaves it as the fallback.
TUNE_BUCKETS = {
    753: dict(triton=(("plane", 64), ("block", 64), ("block", 32), ("block", 128)), gmm=()),
    3012: dict(triton=(("plane", 64), ("block", 64), ("block", 128), ("plane", 128)), gmm=()),
    16384: dict(triton=(("plane", 128),), gmm=(32, 64)),
}
# (weight rows per program, weights per loop step, warps) of _dequant_experts_kernel that the tuner tries for the grouped-GEMM plan, the default first.
DEQUANT_CANDIDATES = ((64, 512, 4), (128, 128, 4), (64, 256, 4), (32, 512, 4), (32, 1024, 4), (16, 1024, 4), (16, 2048, 4), (64, 1024, 8), (32, 2048, 8), (128, 512, 8), (16, 4096, 4))
ALIGN_MAX_PROGRAMS = 256
# Elements per program of _gather_rows_kernel and _swiglu_kernel (rows * columns).
GMM_ACT_TILE = 8192


def _permute_k(x):
    """Input: x [T, 4096]. Output: the same rows with column 16g + 4j + u moved to column j * 1024 + 4g + u (g < 256, j < 4, u < 4), the plane order of the plane layout and of the grouped-GEMM path."""
    return x.view(-1, D_EXPERT // 16, 4, 4).permute(0, 2, 1, 3).reshape(-1, D_EXPERT)


def _permute_block(x):
    """Input: x [T, 4096]. Output: the same rows with column k moved to column _perm(k), the order of the block layout."""
    out = torch.empty_like(x)
    out[:, _perm.fn(torch.arange(D_EXPERT, device=x.device), D_EXPERT // 4)] = x
    return out


def _permute_x(x, layout):
    return _permute_block(x) if layout == "block" else _permute_k(x)


class Aligned:
    """Routes grouped by local expert in blocks of bm rows, as _align_routes returns them.
    sorted_ids [max_blocks * bm] holds route indices (n marks padding), block_experts [max_blocks] the expert of each block, num_blocks [1] the number of blocks in use, ends [32] the row after each expert's last block, row_of [n] the position of each local route in sorted_ids."""

    def __init__(self, sorted_ids, block_experts, num_blocks, ends, row_of, max_blocks):
        self.sorted_ids, self.block_experts, self.num_blocks = sorted_ids, block_experts, num_blocks
        self.ends, self.row_of, self.max_blocks = ends, row_of, max_blocks


def _align_routes(local_ids, bm):
    """Input: local_ids [T, 8] int32 (the local expert of each route or -1), bm the rows per block (a multiple of 16).
    Output: an Aligned. max_blocks is an upper bound on the blocks in use that depends on T only: each expert wastes less than one block."""
    device = local_ids.device
    n = local_ids.numel()
    max_blocks = n // bm + min(n, LOCAL_EXPERTS)
    chunk = max(512, triton.next_power_of_2(triton.cdiv(n, ALIGN_MAX_PROGRAMS)))
    programs = triton.cdiv(n, chunk)
    counts = torch.empty((programs, LOCAL_EXPERTS), dtype=torch.int32, device=device)
    sorted_ids = torch.empty(max_blocks * bm, dtype=torch.int32, device=device)
    block_experts = torch.empty(max_blocks, dtype=torch.int32, device=device)
    num_blocks = torch.empty(1, dtype=torch.int32, device=device)
    ends = torch.empty(LOCAL_EXPERTS, dtype=torch.int32, device=device)
    row_of = torch.empty(n, dtype=torch.int32, device=device)
    ids = local_ids.view(-1)
    _align_count_kernel[(programs,)](ids, counts, n, CHUNK=chunk, num_warps=4)
    _align_scatter_kernel[(programs,)](ids, counts, sorted_ids, block_experts, num_blocks, ends, row_of, n, programs,
                                       BM=bm, CHUNK=chunk, PP=ALIGN_MAX_PROGRAMS, num_warps=8)
    return Aligned(sorted_ids, block_experts, num_blocks, ends, row_of, max_blocks)


def _run_gemm(src, dst, bank, which, aligned, bm, cfg, sms, layout):
    """One GEMM kernel launch over the blocks of `aligned`, _moe_gemm_block_kernel for the "block" layout and _moe_gemm_plane_kernel for "plane"; bank must be the bank of that layout and src in its activation order.
    which "13": the gate-up GEMM with SiLU and mul, src = the expert input [T, 4096] and dst = [n, 4096] intermediate. which "2": the down GEMM, src = that intermediate and dst = [n, 4096] expert output. Both are indexed by route.
    A K split whose partial sums do not fit the scratch at this token count runs unsplit."""
    n = aligned.row_of.numel()
    if cfg["split"] > 1 and not _split_fits(cfg, bm, aligned.max_blocks, which):
        cfg = dict(cfg, split=1)
    items_per_block = (D_EXPERT // cfg["bn"]) * cfg["split"]
    if cfg["occ"]:
        grid = (min(items_per_block * aligned.max_blocks, sms * cfg["occ"]),)
    else:
        grid = (items_per_block, aligned.max_blocks)
    options = {"maxnreg": cfg["nreg"]} if cfg["nreg"] else {}
    args = (src, bank["w" + which], bank["s" + which], bank["gs" + which], aligned.sorted_ids, aligned.block_experts, aligned.num_blocks, dst)
    constants = dict(SWIGLU=which == "13", BM=bm, BN=cfg["bn"], BK=cfg["bk"], PERSIST=cfg["occ"] > 0, num_warps=cfg["warps"], num_stages=cfg["stages"], **options)
    if layout == "block":
        _moe_gemm_block_kernel[grid](*args, bank["part"], bank["cnt"], n, SPLIT=cfg["split"], **constants)
    else:
        _moe_gemm_plane_kernel[grid](*args, n, **constants)


def _triton_experts(x, local_ids, state, plan):
    """The routed experts on the Triton path.
    Input: x [T, 4096] bf16, the pre-expert norm output in the activation order of plan["layout"]; local_ids [T, 8] int32 (the local expert of each route or -1); plan a "triton" plan.
    Output: y [T * 8, 4096] bf16 with the down-projection output of route r in row r. Rows of routes to other GPUs are not written."""
    layout = plan["layout"]
    bank = state[layout + "_bank"]
    n = local_ids.numel()
    aligned = _align_routes(local_ids, plan["bm"])
    inter = torch.empty((n, D_EXPERT), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((n, D_EXPERT), dtype=torch.bfloat16, device=x.device)
    _run_gemm(x, inter, bank, "13", aligned, plan["bm"], plan["gemm1"], state["sms"], layout)
    _run_gemm(inter, y, bank, "2", aligned, plan["bm"], plan["gemm2"], state["sms"], layout)
    return y


def _empty_scratch(bank, device, alloc=torch.empty):
    """The bf16 scratch of _dequantize_experts: w13 [E, 8192, 4096] and w2 [E, 4096, 4096]."""
    experts = bank["w13"].shape[0]
    return (alloc((experts, 2 * D_EXPERT, D_EXPERT), dtype=torch.bfloat16, device=device),
            alloc((experts, D_EXPERT, D_EXPERT), dtype=torch.bfloat16, device=device))


def _dequantize_experts(bank, ends, w13, w2, bn, bk, warps):
    """Fills w13 [E, 8192, 4096] and w2 [E, 4096, 4096] bf16 with the dequantized weights of the experts that have routes (ends from _align_routes), using bn weight rows and bk weights per loop step in each program, and `warps` warps."""
    experts = bank["w13"].shape[0]
    for src, scales, dst, out_features in ((bank["w13"], bank["s13"], w13, 2 * D_EXPERT), (bank["w2"], bank["s2"], w2, D_EXPERT)):
        _dequant_experts_kernel[(experts, out_features // bn)](src, scales, ends, dst, N_W=out_features, BN=bn, BK=bk, num_warps=warps)


def _start_dequant(state, plan, device):
    """Forks state["side_stream"] from the current stream and dequantizes all experts on it, so the work runs alongside whatever the current stream launches next. Returns the scratch (w13, w2); _join_dequant must run before it is read.
    The scratch is allocated here and filled again on every call."""
    bank = state["plane_bank"]
    scratch = _empty_scratch(bank, device)
    side = state["side_stream"]
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        _dequantize_experts(bank, state["all_experts_ends"], *scratch, *plan["dequant"])
    return scratch


def _join_dequant(state):
    """Makes the current stream wait for the work _start_dequant put on the side stream."""
    torch.cuda.current_stream().wait_stream(state["side_stream"])


def _gmm_experts(x, local_ids, state, plan, scratch=None):
    """The routed experts as two torch._grouped_mm calls on a bf16 copy of the experts, which is rebuilt on every call.
    Input: x [T, 4096] bf16 in the plane order of _permute_k, local_ids [T, 8] int32, plan a "gmm" plan, scratch the (w13, w2) that _start_dequant returned for the overlapped plan, or None to dequantize the experts that have routes here.
    Output: (y, row_of): y [rows, 4096] bf16 in sorted order and row_of [T * 8] int32, the row of y holding each local route."""
    bank = state["plane_bank"]
    experts = bank["w13"].shape[0]
    n = local_ids.numel()
    bm = plan["bm"]
    aligned = _align_routes(local_ids, bm)
    rows = aligned.max_blocks * bm
    if scratch is None:
        w13, w2 = _empty_scratch(bank, x.device)
        _dequantize_experts(bank, aligned.ends, w13, w2, *plan["dequant"])
    else:
        w13, w2 = scratch
    cols = GMM_ACT_TILE // bm
    a = torch.empty((rows, D_EXPERT), dtype=torch.bfloat16, device=x.device)
    _gather_rows_kernel[(aligned.max_blocks, D_EXPERT // cols)](x, aligned.sorted_ids, aligned.num_blocks, a, n, BM=bm, BC=cols, num_warps=4)
    if scratch is not None:
        _join_dequant(state)
    ends = aligned.ends[:experts]
    h = torch._grouped_mm(a, w13.transpose(-2, -1), offs=ends)
    inter = torch.empty((rows, D_EXPERT), dtype=torch.bfloat16, device=x.device)
    _swiglu_kernel[(aligned.max_blocks, D_EXPERT // cols)](
        h, aligned.block_experts, aligned.num_blocks, bank["gs13"], bank["gs2"], inter, BM=bm, BC=cols, num_warps=8)
    return torch._grouped_mm(inter, w2.transpose(-2, -1), offs=ends), aligned.row_of


KS_STAGES = 64  # K = 4096 in stages of 64
CUDA_EMU = False  # local tests only: also take the CUDA path on a GPU that is not a Hopper (the tests substitute an sm_86 build of the source)


# ---------------------------------------------------------------------------------------------
# CUDA routed experts: grouped NVFP4 x BF16 GEMMs on wgmma (the source is CUDA_SRC at the end of this file).
# kernel_fn path: route kernel (top-k, grouping by expert, tile plan, norm and gather) -> gate-up GEMM with SwiGLU -> down GEMM -> post-expert norm and sum.
# The expert weights are repacked once in prepare() into blocks of 128 weight rows x 64 K, in the order each thread of the GEMM reads them.
# ---------------------------------------------------------------------------------------------

CUDA_ALIGN = 32
CUDA_ROW_TILES = (64, 32)  # row tiles of 128 weight rows: gate-up (8192 rows), down (4096 rows)
CUDA_BLOCK_BYTES = 4608    # one row tile x 64 K: 4096 code bytes + 512 scale bytes
CUDA_TEST_TOKENS = (753, 3012, 16384)
CUDA_TOLERANCE = 0.02
# Kernel variants (see moe_gemm in CUDA_SRC): the fastest one that passes the check is used at each bucket. The experiment modes only run for the timing printout.
CUDA_MODES = ((2112, False), (4160, False), (2112, True), (4160, True))   # (kernel mode, fused): fused runs both GEMMs in one launch
CUDA_TRACE_MODES = (4192,)
CUDA_CONTROL_INTS = 2 + 4096   # counters of the fused launch: work, CTAs finished, gate-up items finished per tile
CUDA_PREFETCH = (6, 4, 2, 0)   # L2 prefetch distances (stages) tried per token count, the first is the default
CUDA_PREFETCH_GAIN = 0.02     # another distance is taken only when it is this much faster
CUDA_DECL = """
void moe_gemm(int64_t gated, int64_t mode, int64_t wbank, int64_t x, int64_t out, int64_t tiles, int64_t ntiles, int64_t gscale, int64_t counter, int64_t err, int64_t rt, int64_t grid, int64_t trace, int64_t pf, int64_t stream);
void moe_fused(int64_t mode, int64_t bank13, int64_t xt, int64_t inter, int64_t gscale13, int64_t bank2, int64_t y, int64_t gscale2, int64_t tiles, int64_t ntiles, int64_t counter, int64_t err, int64_t grid, int64_t pf, int64_t stream);
void moe_route(int64_t pooled, int64_t stride, int64_t bias, int64_t local_start, int64_t w, int64_t topk_w, int64_t topk_ids, int64_t local_ids, int64_t tiles, int64_t ntiles, int64_t eplan, int64_t xt, int64_t row_of, int64_t work, int64_t err, int64_t tokens, double eps, double mult, int64_t given, int64_t stream);
void moe_repack(int64_t codes, int64_t scales, int64_t out, int64_t experts, int64_t R, int64_t gated, int64_t err, int64_t stream);
"""


def _cuda_load():
    """Builds the CUDA extension."""
    flags = ["-gencode", "arch=compute_90a,code=sm_90a", "-O3"]
    return load_inline("okc_prefill_moe_cu13", cpp_sources=CUDA_DECL, cuda_sources=CUDA_SRC, functions=["moe_gemm", "moe_fused", "moe_route", "moe_repack"], extra_cuda_cflags=flags, verbose=False)


def _cuda_route(pooled, local_start, state, ids=None):
    """Routing, grouping of the routes by expert, tile plan and normalized activation gather for the CUDA experts, in one kernel.
    Input: pooled [T, 4608] bf16, the pooler and router output (the norm of its first 4096 columns is the expert input); local_start int32 [1], the first local expert; ids None to route from the router logits, or int32 [T, 8] local expert ids (-1 for other GPUs) to use as given.
    Output: a dict of the buffers the two GEMMs and the post-expert norm use: tiles, ntiles, eplan, xt (normalized activations in token tiles), inter, y [rows, 4096] bf16, row_of [T * 8] int32, topk_weights [T, 8] float32, topk_ids [T, 8] int32, local_ids [T, 8] int32."""
    ext, cu = state["cuda_ext"], state["cuda"]
    device, tokens = pooled.device, pooled.shape[0]
    n = tokens * TOP_K
    sorted_rows = (n // CUDA_ALIGN + min(n, LOCAL_EXPERTS)) * CUDA_ALIGN
    rows = sorted_rows + LOCAL_EXPERTS * 224
    buf = dict(
        tiles=torch.empty(((sorted_rows >> 8) + LOCAL_EXPERTS + 1, 4), dtype=torch.int32, device=device),
        ntiles=torch.empty(1, dtype=torch.int32, device=device),
        eplan=torch.empty((LOCAL_EXPERTS, 4), dtype=torch.int32, device=device),
        xt=torch.empty((rows, D_EXPERT), dtype=torch.bfloat16, device=device),
        inter=torch.empty((rows, D_EXPERT), dtype=torch.bfloat16, device=device),
        y=torch.empty((rows, D_EXPERT), dtype=torch.bfloat16, device=device),
        row_of=torch.empty(n, dtype=torch.int32, device=device),
    )
    if ids is None:
        buf.update(topk_weights=torch.empty((tokens, TOP_K), dtype=torch.float32, device=device), topk_ids=torch.empty((tokens, TOP_K), dtype=torch.int32, device=device),
                   local_ids=torch.empty((tokens, TOP_K), dtype=torch.int32, device=device))
    else:
        buf.update(topk_weights=None, topk_ids=None, local_ids=ids)
    unused = buf["local_ids"].data_ptr()
    ext.moe_route(pooled.data_ptr(), pooled.stride(0), state["router_bias"].data_ptr(), local_start.data_ptr(), state["pre_expert_norm_w"].data_ptr(),
                  unused if ids is not None else buf["topk_weights"].data_ptr(), unused if ids is not None else buf["topk_ids"].data_ptr(), unused,
                  buf["tiles"].data_ptr(), buf["ntiles"].data_ptr(), buf["eplan"].data_ptr(), buf["xt"].data_ptr(), buf["row_of"].data_ptr(), cu["work"].data_ptr(), cu["err"].data_ptr() + 12,
                  tokens, RMS_EPS, ROUTER_MULTIPLIER, int(ids is not None), torch.cuda.current_stream().cuda_stream)
    return buf


def _cuda_gemms(buf, state, mode, marks=None, trace=(0, 0), pf=6, fused=False):
    """The gate-up GEMM (with SwiGLU) then the down GEMM on the buffers of _cuda_route, with kernel variant `mode`. With fused, one launch runs both and a down item starts as soon as the gate-up items of its token tile are done."""
    ext, cu = state["cuda_ext"], state["cuda"]
    stream = torch.cuda.current_stream().cuda_stream
    err, counters, sms = cu["err"].data_ptr(), cu["counters"].data_ptr(), state["sms"]

    def mark(name):
        if marks is not None:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            marks.append((name, event))

    if fused and buf["tiles"].shape[0] + 2 <= CUDA_CONTROL_INTS:
        ext.moe_fused(mode, cu["bank13"].data_ptr(), buf["xt"].data_ptr(), buf["inter"].data_ptr(), cu["gs13"].data_ptr(), cu["bank2"].data_ptr(), buf["y"].data_ptr(), cu["gs2"].data_ptr(),
                      buf["tiles"].data_ptr(), buf["ntiles"].data_ptr(), cu["control"].data_ptr(), err + 4, sms, pf, stream)
        mark("fused")
        return
    ext.moe_gemm(1, mode, cu["bank13"].data_ptr(), buf["xt"].data_ptr(), buf["inter"].data_ptr(), buf["tiles"].data_ptr(), buf["ntiles"].data_ptr(), cu["gs13"].data_ptr(),
                 counters, err + 4, CUDA_ROW_TILES[0], sms, trace[0], pf, stream)
    mark("gemm1")
    ext.moe_gemm(0, mode, cu["bank2"].data_ptr(), buf["inter"].data_ptr(), buf["y"].data_ptr(), buf["tiles"].data_ptr(), buf["ntiles"].data_ptr(), cu["gs2"].data_ptr(),
                 counters + 4, err + 8, CUDA_ROW_TILES[1], sms, trace[1], pf, stream)
    mark("gemm2")


def _cuda_post_expert(buf, state):
    """The post-expert norm and the weighted sum of each token's routes (Triton). Input: the buffers of _cuda_route after the two GEMMs, and the state. Output: [T, 4096] bf16."""
    local_ids = buf["local_ids"]
    tokens = local_ids.shape[0]
    out = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=local_ids.device)
    _post_expert_norm_weighted_sum_kernel[(tokens,)](buf["y"], state["post_expert_w"], buf["topk_weights"], out, local_ids, buf["row_of"], TOPK=TOP_K, H=D_EXPERT, eps=POST_NORM_EPS, BLOCK_H=D_EXPERT,
                                                     INDIRECT=True, num_warps=8, num_stages=2)
    return out


def _cuda_layer_experts(pooled, local_start, state, plan):
    """Routing and the routed experts on the CUDA path. Input: pooled [T, 4608] bf16, the pooler and router output; local_start int32 [1]; plan a CUDA plan (kernel mode and prefetch distance).
    Output: (expert output [T, 4096] bf16 after the post-expert norm and weighted sum, topk_ids [T, 8] int32)."""
    buf = _cuda_route(pooled, local_start, state)
    _cuda_gemms(buf, state, plan["mode"], pf=plan["pf"], fused=plan["fused"])
    return _cuda_post_expert(buf, state), buf["topk_ids"]


def _cuda_decode_rows(rows_buf, q, eplan_row):
    """The 4096 values of the route in row q of the tile space (xt or inter), read back from the swizzled token tiles (float32). eplan_row = (region start, full tiles, width of the last tile) of its expert; full tiles are 256 rows."""
    start, full, width = eplan_row[:3]
    tw = 256
    off = q - start
    row0, n = (start + off // tw * tw, tw) if off < full * tw else (start + full * tw, width)
    lr = q - row0
    c = torch.arange(D_EXPERT, device=rows_buf.device)
    idx = row0 * D_EXPERT + (c // 64) * n * 64 + lr * 64 + ((((c % 64) // 8) ^ (lr & 7)) * 8) + c % 8
    return rows_buf.view(-1)[idx].float()


def _cuda_stage_us(buf, state, mode, flush, reps=5, pf=6):
    """Median microseconds of the gate-up and the down GEMM alone (eager, events), with the L2 cache flushed before each run."""
    samples = []
    for _ in range(reps):
        flush.zero_()
        start = torch.cuda.Event(enable_timing=True)
        start.record()
        marks = [("start", start)]
        _cuda_gemms(buf, state, mode, marks, pf=pf)
        torch.cuda.synchronize()
        samples.append([1000.0 * a[1].elapsed_time(b[1]) for a, b in zip(marks[:-1], marks[1:])])
    return [sorted(s[i] for s in samples)[reps // 2] for i in range(2)]


def _cuda_trace(buf, state, flush, tokens, mode, notes):
    """Runs the two GEMMs once with per-item timing records and prints, for each GEMM, the time per tile width (cycles per K stage in total and waiting for data, epilogue time) and how busy the CTAs were."""
    sms = state["sms"]
    device = buf["xt"].device
    traces = [torch.zeros((sms * 128, 16), dtype=torch.int32, device=device) for _ in range(2)]
    flush.zero_()
    start = torch.cuda.Event(enable_timing=True)
    start.record()
    marks = [("start", start)]
    _cuda_gemms(buf, state, mode, marks, trace=(traces[0].data_ptr(), traces[1].data_ptr()))
    torch.cuda.synchronize()
    kernel_us = [1000.0 * a[1].elapsed_time(b[1]) for a, b in zip(marks[:-1], marks[1:])]
    for name, trace, us in zip(("gate-up", "down"), traces, kernel_us):
        rec = trace.cpu().long()
        rec = rec[rec[:, 1] > 0]
        if len(rec) == 0:
            continue
        ref = int(rec[0, 2])
        start_ns = ((rec[:, 2] - ref + (1 << 31)) % (1 << 32)) - (1 << 31)
        end_ns = ((rec[:, 7] - ref + (1 << 31)) % (1 << 32)) - (1 << 31)
        cycles = rec[:, 3] + rec[:, 4] + rec[:, 5]
        ghz = float(cycles.sum()) / float((end_ns - start_ns).sum())
        t0, t1 = int(start_ns.min()), int(end_ns.max())
        busy = {}
        last = {}
        for cta, s0, s1 in zip(rec[:, 0].tolist(), start_ns.tolist(), end_ns.tolist()):
            busy[cta] = busy.get(cta, 0) + s1 - s0
            last[cta] = max(last.get(cta, 0), s1)
        span = (t1 - t0) / 1000.0
        ends = [(last[c] - t0) / 1000.0 for c in last]
        by_width = {}
        for row in rec.tolist():
            by_width.setdefault(row[1], []).append(row)
        rows = []
        short = []
        for n, v in sorted(by_width.items()):
            short.append(f"N{n}:{sum(r[4] for r in v) / len(v) / KS_STAGES:.0f}")
            k = len(v)
            rows.append(f"N={n}: {k} items, per stage {sum(r[4] for r in v) / k / KS_STAGES:.0f} clk of which waiting for data {sum(r[6] for r in v) / k / KS_STAGES:.0f} and blocked in wgmma wait {sum(r[8] for r in v) / k / KS_STAGES:.0f}, first stage {sum(r[3] for r in v) / k:.0f} clk, epilogue {sum(r[5] for r in v) / k:.0f} clk")
        notes.append(f"[cuda trace T={tokens} mode {mode} {name}] kernel {us:.0f} us, clk per stage by tile width: " + " ".join(short))
        print(f"[cuda trace T={tokens} mode {mode} {name}] kernel {us:.1f} us, first start to last end {span:.1f} us, clock {ghz:.2f} GHz, {len(rec)} items on {len(busy)} CTAs, "
              f"CTA busy mean {sum(busy.values()) / len(busy) / 1000.0:.1f} max {max(busy.values()) / 1000.0:.1f} us, last end mean {sum(ends) / len(ends):.1f} min {min(ends):.1f} us; " + "; ".join(rows), flush=True)


def _cuda_replay_us(fns, flush, rounds=9):
    """Median microseconds of a CUDA-graph replay of each function in fns (the L2 flushed before each replay). The replays alternate between the functions, so a slow drift of the GPU clock affects all of them alike."""
    torch.cuda.synchronize()
    graphs = []
    for fn in fns:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        graphs.append(graph)
    times = [[] for _ in fns]
    for _ in range(rounds):
        for k, graph in enumerate(graphs):
            flush.zero_()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            times[k].append(1000.0 * start.elapsed_time(end))
    del graphs
    torch.cuda.empty_cache()
    return [sorted(t)[len(t) // 2] for t in times]


def _cuda_small_report(state, tokens, pooled, local_start, buf, flush):
    """Prints the graph-replay time (L2 flushed) of the route kernel and of the post-expert kernel at this token count, next to the time of an empty graph."""
    scratch = torch.empty(1, dtype=torch.float32, device=pooled.device)
    parts = [("empty", lambda: scratch.zero_()), ("route", lambda: _cuda_route(pooled, local_start, state)),
             ("post-expert", lambda: _cuda_post_expert(buf, state))]
    try:
        torch.cuda.synchronize()
        print(f"[cuda small T={tokens}] " + ", ".join(f"{name} {_replay_us(fn, flush):.1f}" for name, fn in parts) + " us", flush=True)
    except Exception as exc:
        print(f"[cuda small T={tokens}] failed: {type(exc).__name__}: {str(exc)[:200]}", flush=True)


def _cuda_check_route(state, pooled, local_start, x_norm, tokens):
    """Routes the synthetic router logits with the route kernel and raises when its experts differ from torch's top 8 for more than 0.1% of the tokens, or when the normalized rows it wrote differ from x_norm.
    Input: pooled [T, 4608] bf16, local_start int32 [1], x_norm [T, 4096] bf16 the expected expert input.
    Output: the buffers of the production routing."""
    buf = _cuda_route(pooled, local_start, state)
    torch.cuda.synchronize()
    score = torch.sigmoid((pooled[:, D_EXPERT:D_EXPERT + N_EXPERTS].float() + pooled[:, D_EXPERT + N_EXPERTS:D_EXPERT + 2 * N_EXPERTS].float()) * ROUTER_MULTIPLIER)
    ref_ids = torch.topk(score + state["router_bias"], TOP_K, dim=1).indices.int()
    same = (ref_ids.sort(dim=1).values == buf["topk_ids"].sort(dim=1).values).all(dim=1).float().mean().item()
    rel = (buf["topk_ids"].long() - int(local_start)) & (N_EXPERTS - 1)
    local_ok = bool((torch.where(rel < LOCAL_EXPERTS, rel, -1).int() == buf["local_ids"]).all())
    ids = buf["local_ids"].view(-1)
    routes = torch.nonzero(ids >= 0).view(-1)[:: max(1, int((ids >= 0).sum()) // 200)].cpu().tolist()
    plan_rows = buf["eplan"].cpu().tolist()
    worst = max((_rel_l2(_cuda_decode_rows(buf["xt"], int(buf["row_of"][r]), plan_rows[int(ids[r])]), x_norm[r // TOP_K].float()) for r in routes), default=0.0)
    print(f"[cuda T={tokens}] route kernel: experts equal to torch's top 8 for {100 * same:.2f}% of tokens, local ids consistent {local_ok}, worst gathered row rel L2 {worst:.2e}", flush=True)
    if same < 0.999 or not local_ok or worst > 5e-3:
        raise RuntimeError(f"route kernel check failed at T={tokens}")
    return buf


def _cuda_label(mode, fused):
    """Name of a kernel variant in the log: the mode number, with an f when both GEMMs run in one launch."""
    return f"{mode}{'f' if fused else ''}"


def _cuda_note(notes, text):
    """Prints a result line now and keeps it, so the summary printed at the end of prepare() (the part of the log that survives truncation) has it too."""
    print(text, flush=True)
    notes.append(text)


def _cuda_prepare(state, weights, flush):
    """Repacks the expert weights for the CUDA kernels and checks every kernel variant on the synthetic routing of each bucket against the float32 reference.
    Output: True when a variant passed at every bucket (state["cuda"], state["cuda_ext"] and state["cuda_modes"] and state["cuda_pf"] set); on any failure the CUDA state is dropped and False returned."""
    device = weights["w13"].device
    experts = weights["w13"].shape[0]
    try:
        began = time.perf_counter()
        state["cuda_ext"] = ext = _cuda_load()
        print(f"[cuda] build {time.perf_counter() - began:.1f} s", flush=True)
        err = torch.zeros(8, dtype=torch.int32, device=device)
        stream = torch.cuda.current_stream().cuda_stream
        bank13 = torch.empty((experts, CUDA_ROW_TILES[0], KS_STAGES, CUDA_BLOCK_BYTES), dtype=torch.uint8, device=device)
        bank2 = torch.empty((experts, CUDA_ROW_TILES[1], KS_STAGES, CUDA_BLOCK_BYTES), dtype=torch.uint8, device=device)
        w13, w13_sf = weights["w13"].contiguous(), weights["w13_sf"].contiguous().view(torch.uint8)
        w2, w2_sf = weights["w2"].contiguous(), weights["w2_sf"].contiguous().view(torch.uint8)
        ext.moe_repack(w13.data_ptr(), w13_sf.data_ptr(), bank13.data_ptr(), experts, 2 * D_EXPERT, 1, err.data_ptr(), stream)
        ext.moe_repack(w2.data_ptr(), w2_sf.data_ptr(), bank2.data_ptr(), experts, D_EXPERT, 0, err.data_ptr(), stream)
        torch.cuda.synchronize()
        print(f"[cuda] repack {time.perf_counter() - began:.1f} s, flags {err.tolist()}", flush=True)
        if int(err[0]):
            raise RuntimeError("a block scale is subnormal or NaN")
        state["cuda"] = dict(bank13=bank13, bank2=bank2, gs13=weights["w13_gs"].float().contiguous(), gs2=weights["w2_gs"].float().contiguous(),
                             err=err, counters=torch.zeros(2, dtype=torch.int32, device=device), work=torch.zeros(66, dtype=torch.int32, device=device),
                             control=torch.zeros(CUDA_CONTROL_INTS, dtype=torch.int32, device=device))
        state["cuda_modes"] = {}
        state["cuda_pf"] = {}
        notes = []
        gen = torch.Generator().manual_seed(SYNTH_SEED + 2)
        local_start = torch.zeros(1, dtype=torch.int32, device=device)
        for tokens in CUDA_TEST_TOKENS:
            ids = _synthetic_routing(tokens, device)
            ids = torch.where(ids < experts, ids, -1).to(torch.int32).contiguous()
            pooled = (3.0 * torch.randn((tokens, 4608), generator=gen)).to(device=device, dtype=torch.bfloat16)
            xf = pooled[:, :D_EXPERT].float()
            x_norm = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + RMS_EPS) * state["pre_expert_norm_w"].float()).to(torch.bfloat16)
            routes = _check_routes(ids)
            ref_inter, ref_y = _reference_routes(weights, x_norm, ids, routes)
            buf = _cuda_route(pooled, local_start, state, ids)
            torch.cuda.synchronize()
            widths = buf["tiles"][: int(buf["ntiles"]), 2].cpu().tolist()
            print(f"[cuda T={tokens}] local routes {int((ids >= 0).sum())}, tile columns {sum(widths)}, tiles by width { {w: widths.count(w) for w in sorted(set(widths))} }, flags {err.tolist()}", flush=True)
            plan_rows = buf["eplan"].cpu().tolist()
            rows = buf["row_of"][routes].long()
            experts_of = ids.view(-1)[routes].long().cpu().tolist()
            passed = []
            for mode, fused in CUDA_MODES:
                buf["inter"].zero_()
                buf["y"].zero_()
                _cuda_gemms(buf, state, mode, fused=fused)
                torch.cuda.synchronize()
                flags = err.tolist()
                got_inter = torch.stack([_cuda_decode_rows(buf["inter"], int(q), plan_rows[e]) for q, e in zip(rows.cpu().tolist(), experts_of)])
                err_inter, err_y = _rel_l2(got_inter, ref_inter), _rel_l2(buf["y"][rows], ref_y)
                print(f"[cuda T={tokens} mode {_cuda_label(mode, fused)}] routes checked {len(routes)}, tiles {int(buf['ntiles'])}, rel L2 gate-up {err_inter:.2e} down {err_y:.2e}, flags {flags}", flush=True)
                if err_y <= CUDA_TOLERANCE and err_inter <= CUDA_TOLERANCE and not any(flags):
                    passed.append((mode, fused))
                err.zero_()
            if passed:
                times = _cuda_replay_us([lambda m=m, f=f: _cuda_gemms(buf, state, m, fused=f) for m, f in passed], flush)
                results = list(zip(times, passed))
                _cuda_note(notes, f"[cuda T={tokens}] gemms graph replay us by mode: " + ", ".join(f"{_cuda_label(*c)}: {t:.1f}" for t, c in results))
                for mode, fused in passed:
                    if not fused:
                        us1, us2 = _cuda_stage_us(buf, state, mode, flush)
                        print(f"[cuda T={tokens} mode {mode}] eager gate-up {us1:.1f} down {us2:.1f} us", flush=True)
                best_mode, best_fused = min(results)[1]
                prefetch = []
                for pf in CUDA_PREFETCH:
                    prefetch.append((_cuda_replay_us([lambda: _cuda_gemms(buf, state, best_mode, pf=pf, fused=best_fused)], flush)[0], pf))
                _cuda_note(notes, f"[cuda T={tokens}] mode {_cuda_label(best_mode, best_fused)} graph replay us by prefetch distance: " + ", ".join(f"{pf}: {us:.1f}" for us, pf in prefetch))
                state["cuda_pf"][tokens] = min(prefetch)[1] if min(prefetch)[0] < (1 - CUDA_PREFETCH_GAIN) * prefetch[0][0] else CUDA_PREFETCH[0]
            else:
                results = []
            for trace_mode in CUDA_TRACE_MODES:
                try:
                    _cuda_trace(buf, state, flush, tokens, trace_mode, notes)
                except Exception as exc:
                    print(f"[cuda trace T={tokens} mode {trace_mode}] failed: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
                err.zero_()
            if not results:
                raise RuntimeError(f"T={tokens}: no kernel variant passed")
            state["cuda_modes"][tokens] = min(results)[1]
            plan = {"mode": state["cuda_modes"][tokens][0], "fused": state["cuda_modes"][tokens][1], "pf": state["cuda_pf"][tokens]}
            prod = _cuda_check_route(state, pooled, local_start, x_norm, tokens)
            _cuda_small_report(state, tokens, pooled, local_start, prod, flush)
            total = _replay_us(lambda: _cuda_layer_experts(pooled, local_start, state, plan), flush)
            _cuda_note(notes, f"[cuda T={tokens}] mode {_cuda_label(*state['cuda_modes'][tokens])} with prefetch distance {state['cuda_pf'][tokens]} chosen; whole expert path graph replay {total:.1f} us")
            del buf, pooled
            torch.cuda.empty_cache()
        print(f"[cuda] self-test and tuning done, {time.perf_counter() - began:.1f} s after the start of the build", flush=True)
        print("[cuda] summary\n" + "\n".join(notes), flush=True)
        return True
    except Exception as exc:
        state["cuda_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        print(f"[cuda] disabled: {state['cuda_error']}", flush=True)
        state.pop("cuda", None)
        state.pop("cuda_ext", None)
        torch.cuda.empty_cache()
        return False


def prepare(weights: Weights):
    started = time.perf_counter()
    device = weights["qkv_gate"].device
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)

    # Concatenate pooler + router hi + router lo into ONE single GEMM weight
    cat_pooler_router = torch.cat([weights["pooler"], hi, lo], dim=0).contiguous()

    # Pre-slice unpooler for tokens <= 8
    unpooler = weights["unpooler"].contiguous()
    unpooler_slice = unpooler[:UNPOOL_SLICE].contiguous()

    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64.0))

    pre_ffn = _norm(MuseSpark1xRMSNorm, weights["pre_ffn_norm"], HIDDEN, RMS_EPS) if MuseSpark1xRMSNorm is not None else None
    next_pre_attn = _norm(MuseSpark1xRMSNorm, weights["next_pre_attn_norm"], HIDDEN, RMS_EPS) if MuseSpark1xRMSNorm is not None else None
    post_attn = _norm(MuseSpark1xRMSNorm, None, HIDDEN, POST_NORM_EPS, is_post_norm=True,
                      post_norm_gain_center_type="one", residual_id=1) if MuseSpark1xRMSNorm is not None else None
    post_ffn = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_ffn_norm"], HIDDEN, POST_NORM_EPS,
                     is_post_norm=True, post_norm_gain_center_type="one", residual_id=2) if MuseSpark1xRMSNormWithInputScale is not None else None
    post_expert = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_expert_norm"], D_EXPERT, POST_NORM_EPS,
                        is_post_norm=True, post_norm_gain_center_type="one", residual_id=2) if MuseSpark1xRMSNormWithInputScale is not None else None

    # Precompute FFN residual gate coefficients
    w_ffn = weights["ffn_residual_gate"].float() / 0.3
    beta_ffn = torch.sigmoid(w_ffn)
    alpha_ffn = torch.sqrt(torch.clamp(torch.sigmoid(-w_ffn) * (1.0 + beta_ffn), min=1e-3))

    is_hopper = torch.cuda.get_device_capability(device)[0] >= 9

    state = {
        "dense": {
            "qkv_gate": weights["qkv_gate"].contiguous(),
            "o": weights["o"].contiguous(),
            "unpooler": unpooler,
        },
        "cat_pooler_router": cat_pooler_router,
        "unpooler_slice": unpooler_slice,
        "router_bias": weights["router_bias"].float().contiguous(),
        "inv_freq": inv_freq,
        "attn_boundary": FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn) if FusedPostNormResidualPreNorm is not None else None,
        "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn) if FusedPostNormResidualPreNorm is not None else None,
        "pre_expert_norm": _norm(MuseSpark1xRMSNorm, weights["pre_expert_norm"], D_EXPERT, RMS_EPS) if MuseSpark1xRMSNorm is not None else None,
        "pre_expert_norm_w": (1.0 + weights["pre_expert_norm"].float()).to(torch.bfloat16).contiguous(),
        "post_expert_w": (post_expert._get_effective_weight().detach().to(torch.bfloat16)) if post_expert is not None else (1.0 + weights["post_expert_norm"].float()).to(torch.bfloat16).contiguous(),
        "post_ffn_w": (post_ffn._get_effective_weight().detach().to(torch.bfloat16)) if post_ffn is not None else (1.0 + weights["post_ffn_norm"].float()).to(torch.bfloat16).contiguous(),
        "next_pre_attn_w": (next_pre_attn._get_effective_weight().detach().to(torch.bfloat16)) if next_pre_attn is not None else (1.0 + weights["next_pre_attn_norm"].float()).to(torch.bfloat16).contiguous(),
        "alpha_ffn": alpha_ffn.contiguous(),
        "beta_ffn": beta_ffn.contiguous(),
        "plane_bank": None,
        "block_bank": None,
        "sms": sms,
        "side_stream": torch.cuda.Stream(),
        "all_experts_ends": torch.arange(1, weights["w13"].shape[0] + 1, dtype=torch.int32, device=device),
        "moe_plan": DEFAULT_PLANS,
        "is_hopper": is_hopper,
        "qk_norm": (FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=RMS_EPS) if FusedQKNorm is not None else None) if not is_hopper else None,
        "o_norm_gate": (FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64) if FusedRMSNormGate is not None else None) if not is_hopper else None,
        "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert),
    }
    torch.cuda.synchronize()
    flush = torch.empty(FLUSH_BYTES, dtype=torch.uint8, device=device)
    if (is_hopper or CUDA_EMU) and _cuda_prepare(state, weights, flush):
        state["moe_plan"] = {tokens: {"kind": "cuda", "mode": state["cuda_modes"][tokens][0], "fused": state["cuda_modes"][tokens][1], "pf": state["cuda_pf"][tokens]} for tokens in DEFAULT_PLANS}
        del flush
        torch.cuda.empty_cache()
        return state
    del flush
    state["plane_bank"] = _expert_bank(_plane_bank, weights)
    state["block_bank"] = _expert_bank(_block_bank, weights)
    state["moe_plan"] = _tune_experts(state, weights, started)
    if state.get("cuda_error"):
        print(f"[cuda] fell back to Triton: {state['cuda_error']}", flush=True)
    for layout in ("plane", "block"):
        if all(plan["layout"] != layout for plan in state["moe_plan"].values()):
            del state[layout + "_bank"]
    torch.cuda.empty_cache()
    return state


# ---------------------------------------------------------------------------------------------
# prepare()-time tuning of the plans, per token-count bucket.
# ---------------------------------------------------------------------------------------------

# Wall seconds the tuning may use, and the seconds since prepare() began after which it stops trying new candidates (prepare() may run 300 s).
TUNE_BUDGET_S = 150.0
PREPARE_BUDGET_S = 220.0
TUNE_REPS = 7
# Largest relative L2 difference from the float32 reference a candidate's output may have.
TUNE_TOLERANCE = 0.015
# Shape of the synthetic routing: per-expert popularity ~ N(0, SYNTH_POPULARITY_STD^2) plus unit noise per token and expert.
# The busiest 32-expert range then gets about 23% of the routes and its hottest expert about a third of those, like the judge's routing.
SYNTH_POPULARITY_STD = 1.6
SYNTH_SEED = 55
FLUSH_BYTES = 256 << 20
# Routes checked against the reference for each of the busiest, median and quietest used expert.
CHECK_ROUTES_PER_EXPERT = 32
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _synthetic_routing(num_tokens, device):
    """Input: a token count. Output: local_ids int32 [T, 8], the local expert (0..31) of each route to the busiest 32-expert range and -1 for the others.
    The random numbers come from a CPU generator so the routing does not depend on the GPU."""
    gen = torch.Generator().manual_seed(SYNTH_SEED)
    popularity = SYNTH_POPULARITY_STD * torch.randn(N_EXPERTS, generator=gen)
    noise = torch.randn((num_tokens, N_EXPERTS), generator=gen)
    ids = (popularity + noise).topk(TOP_K, dim=-1).indices
    busiest = int(torch.bincount(ids.flatten() // LOCAL_EXPERTS, minlength=N_EXPERTS // LOCAL_EXPERTS).argmax())
    local = ids - LOCAL_EXPERTS * busiest
    return torch.where((local >= 0) & (local < LOCAL_EXPERTS), local, -1).to(torch.int32).to(device)


def _replay_us(fn, flush):
    """Median microseconds of a CUDA-graph replay of fn() with the L2 flushed before it. fn must already have run once, so every kernel is compiled."""
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    times = []
    for _ in range(TUNE_REPS):
        flush.zero_()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(1000.0 * start.elapsed_time(end))
    del graph
    torch.cuda.empty_cache()
    return sorted(times)[len(times) // 2]


def _rel_l2(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12))


def _dequantize_nvfp4(packed, scales, global_scale):
    """uint8 [rows, K / 2] (weight 2i in the low nibble of byte i), float8_e4m3fn [rows, K / 16] and a float32 scalar to float32 [rows, K]."""
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    magnitude = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=packed.device)[(codes & 7).long()]
    values = torch.where((codes & 8) != 0, -magnitude, magnitude)
    rows = values.shape[0]
    return (values.view(rows, -1, NVFP4_BLOCK) * (scales.float() * global_scale).unsqueeze(-1)).view(rows, -1)


def _check_routes(local_ids):
    """Flat indices of up to CHECK_ROUTES_PER_EXPERT local routes of each of the busiest, median and quietest used expert, int64 on the device of local_ids."""
    flat = local_ids.view(-1)
    counts = torch.bincount(flat[flat >= 0].long(), minlength=LOCAL_EXPERTS)
    used = counts.nonzero().flatten()
    by_count = used[counts[used].argsort(descending=True)]
    experts = by_count[[0, len(by_count) // 2, len(by_count) - 1]].unique()
    return torch.cat([(flat == e).nonzero().flatten()[:CHECK_ROUTES_PER_EXPERT] for e in experts.tolist()])


def _reference_routes(weights, x, local_ids, routes):
    """float32 PyTorch experts for the given routes from the original NVFP4 weights.
    Input: x [T, 4096] in natural column order, local_ids [T, 8], routes the flat indices of local routes.
    Output: (inter, y): the gate-up GEMM output silu(gate) * up and the down GEMM output of each route, float32 [len(routes), 4096], the latter computed from the bf16-rounded intermediate like the kernels do."""
    expert = local_ids.view(-1)[routes].long()
    inter = torch.empty((len(routes), D_EXPERT), dtype=torch.float32, device=x.device)
    y = torch.empty_like(inter)
    for e in expert.unique().tolist():
        rows = (expert == e).nonzero().flatten()
        h = x[routes[rows] // TOP_K].float() @ _dequantize_nvfp4(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e]).T
        inter[rows] = F.silu(h[:, :D_EXPERT]) * h[:, D_EXPERT:]
        y[rows] = inter[rows].to(torch.bfloat16).float() @ _dequantize_nvfp4(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e]).T
    return inter, y


# The overlapped grouped-GEMM plan is used only if it beats the serial one by this fraction in the stand-in test of _overlap_helps.
OVERLAP_MIN_GAIN = 0.03


def _overlap_helps(state, plan, ids, flush):
    """Whether dequantizing all experts on the side stream while a dense GEMM runs beats running that GEMM and then dequantizing the experts that have routes.
    Input: the prepare() state, a "gmm" plan, ids the local_ids of the synthetic routing [T, 8], the L2 flush buffer.
    Output: True if the overlapped graph replays at least OVERLAP_MIN_GAIN faster. The GEMM is the pooler and router one at T rows, which stands in for the attention and dense GEMMs of the layer; the attention kernels are not part of this test."""
    bank, device = state["plane_bank"], flush.device
    weight = state["cat_pooler_router"]
    activations = torch.randn((ids.shape[0], weight.shape[1]), device=device).to(torch.bfloat16)
    ends = _align_routes(ids, plan["bm"]).ends

    def serial():
        w13, w2 = _empty_scratch(bank, device)
        _gemm(activations, weight)
        _dequantize_experts(bank, ends, w13, w2, *plan["dequant"])

    def overlapped():
        scratch = _start_dequant(state, plan, device)
        _gemm(activations, weight)
        _join_dequant(state)
        del scratch

    serial()
    overlapped()
    torch.cuda.synchronize()
    serial_us, overlapped_us = _replay_us(serial, flush), _replay_us(overlapped, flush)
    print(f"[tune T={ids.shape[0]}] dequantize and dense GEMM: serial {serial_us:.1f} us, overlapped {overlapped_us:.1f} us", flush=True)
    return overlapped_us < (1.0 - OVERLAP_MIN_GAIN) * serial_us


def _tune_bucket(tokens, state, weights, flush, deadline):
    """Input: a token count, the prepare() state, the original weights, the L2 flush buffer and the time.perf_counter() value after which no new candidate is started.
    Output: the fastest plan for a synthetic routing of that many tokens, or DEFAULT_PLANS[tokens] when no candidate passed.
    Every launch setting of each GEMM is timed alone under CUDA-graph replay and kept only if its output on the checked routes is within TUNE_TOLERANCE of the float32 reference. The fastest setting of each GEMM at each block size is then timed together with the align, and the result is compared with the grouped-GEMM plans."""
    spec = TUNE_BUCKETS[tokens]
    device = flush.device
    bank, sms = state["plane_bank"], state["sms"]
    gen = torch.Generator().manual_seed(SYNTH_SEED + 1)
    x_natural = torch.randn((tokens, D_EXPERT), generator=gen).to(device=device, dtype=torch.bfloat16)
    experts = bank["w13"].shape[0]
    ids = _synthetic_routing(tokens, device)
    ids = torch.where(ids < experts, ids, -1)
    n = ids.numel()
    routes = _check_routes(ids)
    ref_inter_natural, ref_y = _reference_routes(weights, x_natural, ids, routes)
    x = _permute_k(x_natural)
    inter = torch.empty((n, D_EXPERT), dtype=torch.bfloat16, device=device)
    y = torch.empty_like(inter)
    label = f"[tune T={tokens}]"

    def time_checked(name, launch, output, reference):
        """Microseconds of launch() if output() on the checked routes matches the reference, else None."""
        try:
            launch()
            torch.cuda.synchronize()
            err = _rel_l2(output(), reference)
            if not err <= TUNE_TOLERANCE:
                print(f"{label} {name}: rejected, rel L2 {err:.2e}", flush=True)
                return None
            us = _replay_us(launch, flush)
        except Exception as exc:
            print(f"{label} {name}: failed: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
            torch.cuda.empty_cache()
            return None
        print(f"{label} {name}: {us:.1f} us, rel L2 {err:.2e}", flush=True)
        return us

    def best_gemm(layout, bm, aligned, which, src, dst, reference):
        best = (math.inf, None)
        for cfg in GEMM_CANDIDATES[layout][bm][which == "2"]:
            if best[1] is not None and time.perf_counter() > deadline:
                break
            if cfg["split"] > 1 and not _split_fits(cfg, bm, aligned.max_blocks, which):
                continue
            us = time_checked(f"{layout} bm{bm} gemm{which} [{_cfg_name(cfg)}]",
                              lambda: _run_gemm(src, dst, state[layout + "_bank"], which, aligned, bm, cfg, sms, layout), lambda: dst[routes], reference)
            if us is not None and us < best[0]:
                best = (us, cfg)
        return best

    results = []
    for layout, bm in spec["triton"]:
        if results and time.perf_counter() > deadline:
            break
        aligned = _align_routes(ids, bm)
        x_layout = _permute_x(x_natural, layout)
        ref_inter = _permute_x(ref_inter_natural, layout)
        us1, cfg1 = best_gemm(layout, bm, aligned, "13", x_layout, inter, ref_inter)
        if cfg1 is None:
            continue
        _run_gemm(x_layout, inter, state[layout + "_bank"], "13", aligned, bm, cfg1, sms, layout)
        us2, cfg2 = best_gemm(layout, bm, aligned, "2", inter, y, ref_y)
        if cfg2 is None:
            continue
        plan = _triton_plan(bm, cfg1, cfg2, layout)
        us = time_checked(f"{layout} bm{bm} together", lambda: _triton_experts(x_layout, ids, state, plan), lambda: _triton_experts(x_layout, ids, state, plan)[routes], ref_y)
        if us is not None:
            print(f"{label} {layout} bm{bm}: gemm1 {us1:.1f} + gemm2 {us2:.1f} us alone, {us:.1f} us with the align", flush=True)
            results.append((us, plan))

    for bm in spec["gmm"]:
        if results and time.perf_counter() > deadline:
            break
        plan = _gmm_plan(bm)
        try:
            aligned = _align_routes(ids, bm)
            w13, w2 = _empty_scratch(bank, device, torch.zeros)
            best_dequant, reference_rows = (math.inf, GMM_DEFAULT_DEQUANT), None
            for dequant in DEQUANT_CANDIDATES:
                launch = lambda: _dequantize_experts(bank, aligned.ends, w13, w2, *dequant)
                launch()
                torch.cuda.synchronize()
                rows = torch.cat((w13[:, :64].flatten(), w2[:, :64].flatten()))
                if reference_rows is None:
                    reference_rows = rows
                if not torch.equal(rows, reference_rows):
                    print(f"{label} dequantize {dequant}: rejected, output differs", flush=True)
                    continue
                us = _replay_us(launch, flush)
                print(f"{label} dequantize {dequant} (rows, weights per step, warps): {us:.1f} us", flush=True)
                if us < best_dequant[0]:
                    best_dequant = (us, dequant)
            del w13, w2
            torch.cuda.empty_cache()
            plan = _gmm_plan(bm, best_dequant[1])
        except Exception as exc:
            print(f"{label} gmm bm{bm}: dequantize tuning failed: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
            torch.cuda.empty_cache()

        def gmm_output():
            out, row_of = _gmm_experts(x, ids, state, plan)
            return out[row_of[routes].long()]

        us = time_checked(f"gmm bm{bm}", lambda: _gmm_experts(x, ids, state, plan), gmm_output, ref_y)
        if us is not None:
            results.append((us, plan))

    if not results:
        print(f"{label} no candidate passed, using the default plan", flush=True)
        return DEFAULT_PLANS[tokens]
    us, plan = min(results, key=lambda r: r[0])
    if plan["kind"] == "gmm":
        try:
            plan = dict(plan, overlap=_overlap_helps(state, plan, ids, flush))
        except Exception as exc:
            print(f"{label} overlap test failed: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
            torch.cuda.empty_cache()
    print(f"{label} chose {_plan_name(plan)}: {us:.1f} us", flush=True)
    return plan


def _tune_experts(state, weights, started):
    """Input: the prepare() state, the original weights, started = time.perf_counter() when prepare() began.
    Output: the plan dict {bucket token count: plan} that _plan_for reads.
    Buckets are tuned one after the other, each with an equal share of the time that is left."""
    plans = dict(DEFAULT_PLANS)
    if TUNE_BUDGET_S <= 0:
        return plans
    began = time.perf_counter()
    end = min(began + TUNE_BUDGET_S, started + PREPARE_BUDGET_S)
    flush = torch.empty(FLUSH_BYTES, dtype=torch.uint8, device=state["dense"]["qkv_gate"].device)
    buckets = list(TUNE_BUCKETS)
    for i, tokens in enumerate(buckets):
        now = time.perf_counter()
        try:
            plans[tokens] = _tune_bucket(tokens, state, weights, flush, now + max(0.0, end - now) / (len(buckets) - i))
        except Exception as exc:
            print(f"[tune T={tokens}] failed: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
            torch.cuda.empty_cache()
    print(f"[tune] {time.perf_counter() - began:.1f} s", flush=True)
    torch.cuda.empty_cache()
    return plans


def _plan_for(state, num_tokens):
    """Input: a token count. Output: the plan of the bucket nearest in log scale."""
    plan = state["moe_plan"]
    return plan[min(plan, key=lambda t: abs(math.log(num_tokens / t)))]


def _experts_with(x, topk_weights, local_ids, state, plan, scratch=None):
    """The routed experts with a given plan, then the post-expert norm and weighted sum.
    Input: x [T, 4096] bf16 in the activation order of plan["layout"], topk_weights [T, 8] float32, local_ids [T, 8] int32, plan a "triton" or "gmm" plan, scratch the _start_dequant result of an overlapped "gmm" plan.
    Output: [T, 4096] bf16."""
    num_tokens, size_k = x.shape
    row_of = None
    if plan["kind"] == "gmm":
        routed, row_of = _gmm_experts(x, local_ids, state, plan, scratch)
    else:
        routed = _triton_experts(x, local_ids, state, plan)

    expert_output = torch.empty((num_tokens, size_k), device=x.device, dtype=x.dtype)
    _post_expert_norm_weighted_sum_kernel[(num_tokens,)](
        routed,
        state["post_expert_w"],
        topk_weights,
        expert_output,
        local_ids,
        local_ids if row_of is None else row_of,
        TOPK=TOP_K,
        H=size_k,
        eps=POST_NORM_EPS,
        BLOCK_H=size_k,
        INDIRECT=row_of is not None,
        num_warps=8,
        num_stages=2,
    )
    return expert_output


def kernel_fn(data: Inputs, state):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dense = state["dense"]
    device = data["attn_input"].device

    scaled = cfg["kv_scale"] != 1.0
    has_rope = bool(cfg["rope_theta"])

    # 0. Experts plan; an overlapped grouped-GEMM plan starts dequantizing the experts on the side stream now.
    moe_plan = _plan_for(state, tokens)
    scratch = _start_dequant(state, moe_plan, device) if moe_plan["kind"] == "gmm" and moe_plan["overlap"] else None

    # 1. QKV projection
    qkv = _gemm(data["attn_input"], dense["qkv_gate"])

    # 2. Pre-Attention: fused QK-Norm + RoPE + store cache + Q to FP8
    if state["is_hopper"]:
        q_fp8 = torch.empty((tokens, hq, d), dtype=torch.float8_e4m3fn, device=device)
        q_pass = q_fp8 if HAS_NATIVE_FP8 else q_fp8.view(torch.uint8)
        k_pass = data["k_cache"] if HAS_NATIVE_FP8 else data["k_cache"].view(torch.uint8)
        v_pass = data["v_cache"] if HAS_NATIVE_FP8 else data["v_cache"].view(torch.uint8)
        _fused_pre_attn_kernel[(tokens, PRE_ATTN_Q_SPLIT + 1)](
            qkv,
            data["positions"],
            state["inv_freq"],
            data["cache_loc"],
            k_pass,
            v_pass,
            q_pass,
            data["k_scale"],
            data["v_scale"],
            qkv.stride(0),
            RMS_EPS,
            NUM_Q_HEADS=hq,
            NUM_KV_HEADS=hkv,
            D=d,
            Q_SPLIT=PRE_ATTN_Q_SPLIT,
            HAS_ROPE=has_rope,
            SCALED=scaled,
            HAS_NATIVE_FP8=HAS_NATIVE_FP8,
            num_warps=PRE_ATTN_WARPS,
        )
    else:
        # Fallback for non-Hopper local development
        if has_rope:
            pos = data["positions"].float()
            ang = pos[:, None] * state["inv_freq"][None, :]
            cos_sin = torch.cat([ang.cos(), ang.sin()], dim=-1)
            q, k = state["qk_norm"](qkv, data["positions"], cos_sin)
        else:
            q, k = state["qk_norm"](qkv)
        v = qkv[:, hq * d + hkv * d: hq * d + 2 * hkv * d]
        k = k.reshape(tokens, hkv * d)
        if scaled:
            k, v = k / data["k_scale"], v / data["v_scale"]
        store_cache(
            k.to(FP8).view(torch.uint8),
            v.to(FP8).view(torch.uint8),
            data["k_cache"].view(-1, hkv * d).view(torch.uint8),
            data["v_cache"].view(-1, hkv * d).view(torch.uint8),
            data["cache_loc"],
            reserved_skip_index=-1,
        )
        q_fp8 = q.view(tokens, hq, d).to(FP8)

    # 3. FlashAttention-3
    window = cfg["window"]
    descale = {}
    if scaled:
        descale = dict(
            k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
            v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv),
        )

    out = flash_attn_with_kvcache(
        q=q_fp8,
        k_cache=data["k_cache"],
        v_cache=data["v_cache"],
        page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"],
        cu_seqlens_q=data["cu_seqlens_q"],
        max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
        causal=True,
        window_size=(window - 1, 0) if window else (-1, -1),
        scheduler_metadata=data["scheduler_metadata"],
        **descale,
    )
    if isinstance(out, tuple):
        out = out[0]

    # 4. Post-Attention Norm + Gate & O projection
    gate_offset = (hq + 2 * hkv) * d
    out_normed_gate = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=device)
    _fused_post_attn_kernel[(tokens,)](
        out,
        qkv,
        out_normed_gate,
        qkv.stride(0),
        gate_offset,
        RMS_EPS,
        NUM_Q_HEADS=hq,
        D=d,
        num_warps=POST_ATTN_WARPS,
    )
    attn_output = _gemm(out_normed_gate, dense["o"])

    # 5. Post-Attention Residual Boundary
    ffn_input, stream, _ = state["attn_boundary"](data["stream"], attn_output, branch_dtype=torch.bfloat16)

    # 6. Concatenated Pooler + Router GEMM & Fused Routing
    pooler_router_out = _gemm(ffn_input, state["cat_pooler_router"])
    pre_expert_input = None
    if moe_plan["kind"] != "cuda":
        pre_expert_input = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=device)
        _strided_pre_expert_norm_kernel[(tokens,)](
            pooler_router_out,
            state["pre_expert_norm_w"],
            pre_expert_input,
            tokens,
            pooler_router_out.stride(0),
            pre_expert_input.stride(0),
            RMS_EPS,
            D=D_EXPERT,
            BLOCK_D=D_EXPERT,
            BLOCK_LAYOUT=moe_plan["layout"] == "block",
            num_warps=8,
        )

    if moe_plan["kind"] == "cuda":
        expert_output, topk_ids = _cuda_layer_experts(pooler_router_out, data["local_start"], state, moe_plan)
    else:
        topk_weights = torch.empty((tokens, TOP_K), dtype=torch.float32, device=device)
        topk_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=device)
        local_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=device)

        fused_routing_kernel[(tokens,)](
            pooler_router_out[:, D_EXPERT:],
            state["router_bias"],
            topk_weights,
            topk_ids,
            local_ids,
            data["local_start"],
            tokens,
            pooler_router_out.stride(0),
            topk_weights.stride(0),
            topk_ids.stride(0),
            ROUTER_MULTIPLIER,
            N_EXPERTS,
            LOCAL_EXPERTS,
        )

        # 7. Experts (W4A16, dequantized inside the Triton kernels or into a bf16 scratch for grouped GEMM)
        expert_output = _experts_with(pre_expert_input, topk_weights, local_ids, state, moe_plan, scratch)

    # 8. Sliced Unpooler & FFN Boundary
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:
        unpooled = _gemm(expert_output, state["unpooler_slice"])
        next_attn_input = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=device)
        new_stream = torch.empty((tokens, HIDDEN), dtype=torch.float32, device=device)
        ffn_boundary_sliced_kernel[(tokens,)](
            unpooled,
            stream,
            next_attn_input,
            new_stream,
            state["post_ffn_w"],
            state["alpha_ffn"],
            state["beta_ffn"],
            state["next_pre_attn_w"],
            tokens,
            unpooled.stride(0),
            stream.stride(0),
            next_attn_input.stride(0),
            POST_NORM_EPS=POST_NORM_EPS,
            RMS_EPS=RMS_EPS,
            HIDDEN=HIDDEN,
            UNPOOL_SLICE=UNPOOL_SLICE,
            num_warps=8,
        )
        return next_attn_input, new_stream, topk_ids
    else:
        ffn_output = _gemm(expert_output, dense["unpooler"])
        next_attn_input, stream, _ = state["ffn_boundary"](stream, ffn_output, branch_dtype=torch.bfloat16)
        return next_attn_input, stream, topk_ids


CUDA_SRC = r'''// Grouped NVFP4 x BF16 expert GEMM for the prefill MoE (32 local experts, K = 4096).
// out^T[weight rows, tokens] = W[weight rows, K] (NVFP4, dequantized in registers) x X^T[K, tokens] (BF16).
// Hopper build: 1 producer warpgroup issues bulk copies, 2 consumer warpgroups run wgmma m64nNk16 with the weights as the register A operand.
// OKC_EMU build (sm_86, tests only): the same code with cp.async copies and mma.sync in place of bulk copies and wgmma.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

// MODE bit 9 (512) selects the narrow ring: tiles at most 128 tokens wide and 9 ring slots of 21504 bytes instead of 5 slots of 37888 bytes (tiles up to 256 tokens wide).
#ifdef OKC_EMU
#define NSLOT_OF(M) 2
#else
#define NSLOT_OF(M) (((M) & 512) ? 9 : 5)
#endif
#define KSTAGES 64                      // K = 4096 in stages of 64
#define WBLK 4608                       // bytes of one (row tile, stage) weight block: 4096 code bytes + 512 scale bytes
#define WSLOT_OF(M) 5120                // weight part of a ring slot (one row-tile block), padded so the token tile after it is 1024-byte aligned
#define TOKCAP_OF(M) (((M) & 512) ? 128 : 256)
#define SLOT_OF(M) (WSLOT_OF(M) + TOKCAP_OF(M) * 128)  // weights + the largest token tile of the mode (128 B per token)
#define STAGE_BYTES 17408               // epilogue staging: 64 tokens x 272 B
#define HDR_BYTES 1024                  // barriers + item descriptors
#define SMEM_OF(M) (HDR_BYTES + NSLOT_OF(M) * SLOT_OF(M) + STAGE_BYTES + 1024)
#define LOCAL_E 32
#define DEPHASE_CLK 220                 // delay of warpgroup 1 in MODE bit 11 (2048), cycles
#define ROW_BYTES 8192                  // one activation row of 4096 bf16

// One GEMM of the expert: out^T[weight rows, tokens] = W x X^T.
struct GemmArgs {
  const uint8_t* wbank;   // [E][rt][KSTAGES][WBLK]
  const uint8_t* x;       // token tiles: tile (row0, n) is at row0 * ROW_BYTES, stage ks at + ks * n * 128, each token 128 B with 16-byte chunk c stored at c ^ (token & 7)
  uint8_t* out;           // gate-up: token tiles of the intermediate; down: y [rows][4096] bf16
  const float* gscale;    // [E]
  int rt;                 // row tiles of 128 weight rows per expert: 64 (gate-up) or 32 (down)
};

// KIND 0 runs the gate-up items of the tiles, KIND 1 the down items (a standalone launch uses g[KIND]), KIND 2 both in one launch: the gate-up items first, and a down item starts after all gate-up items of its token tile.
// The kind is a template parameter so that a standalone launch reads its arguments from fixed places: ptxas then keeps the producer's addresses in uniform registers.
struct MoeArgs {
  GemmArgs g[2];          // [0] gate-up with SwiGLU, [1] down
  const int4* tiles;      // (expert, row0, n, 0)
  const int* ntiles;
  int* counter;           // work counter, zero when the kernel starts. KIND 2 also uses counter[1] (CTAs that finished) and counter[2 + tile] (gate-up items finished per tile), and zeroes all of them at the end
  int* reset;             // standalone launch: the other GEMM's counter, set to zero by this kernel so the next GEMM needs no memset (counters[0] is gate-up, counters[1] down); null for the fused launch
  int* err;               // set to 1 when a wait times out
  uint32_t* trace;        // timing records, 16 words per work item (null: off): CTA, tile width, start (ns), cycles until the first stage arrives, cycles in the K loop, cycles in the epilogue, cycles waiting for data inside the loop, end (ns), cycles blocked in wgmma wait inside the loop
  int pf;                 // the producer prefetches the weight block of stage ks + pf into L2
};

// ------------------------------------------------------------------------------------------------
// Barriers and copies
// ------------------------------------------------------------------------------------------------
DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEVI void mbar_init(uint32_t bar, uint32_t count) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory"); }
DEVI void mbar_arrive(uint32_t bar) {
  uint64_t state;
  asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(state) : "r"(bar) : "memory");
}
DEVI uint32_t gtimer_lo() {
  uint32_t t;
  asm volatile("mov.u32 %0, %%globaltimer_lo;" : "=r"(t));
  return t;
}
DEVI uint64_t gtimer() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
// Waits until the phase of `bar` with the given parity completes. Returns false after 2 seconds and sets *err, so a broken pipeline ends the kernel instead of hanging it.
DEVI bool mbar_wait(uint32_t bar, uint32_t parity, int* err) {
  uint32_t done = 0;
  uint64_t t0 = 0;
  while (true) {
#ifdef OKC_EMU
    asm volatile("{\n.reg .pred P1;\nmbarrier.test_wait.parity.shared.b64 P1, [%1], %2;\nselp.u32 %0, 1, 0, P1;\n}\n" : "=r"(done) : "r"(bar), "r"(parity) : "memory");
#else
    asm volatile("{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared.b64 P1, [%1], %2;\nselp.u32 %0, 1, 0, P1;\n}\n" : "=r"(done) : "r"(bar), "r"(parity) : "memory");
#endif
    if (done) return true;
    if (t0 == 0) t0 = gtimer();
    else if (gtimer() - t0 > 2000000000ull) {
      atomicExch(err, 1);
      return false;
    }
  }
}
DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEVI void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }
// Polls *p with acquire loads until it reaches `need`; returns false after about a second. Written as one asm block so the compiler sees no loop and keeps the producer's counters in uniform registers.
DEVI bool wait_count(const int* p, int need) {
  int ok;
  asm volatile(
      "{\n.reg .pred a, b;\n.reg .s32 v, i;\nmov.s32 i, 0;\nmov.s32 %0, 1;\n"
      "POLL:\nld.acquire.gpu.global.s32 v, [%1];\nsetp.ge.s32 a, v, %2;\n@a bra DONE;\nadd.s32 i, i, 1;\nsetp.ge.s32 b, i, 3000000;\n@b mov.s32 %0, 0;\n@b bra DONE;\nnanosleep.u32 20;\nbra POLL;\nDONE:\n}\n"
      : "=r"(ok) : "l"(p), "r"(need) : "memory");
  return ok != 0;
}
DEVI void add_release(int* p, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }
// KIND 2: the producer thread and the consumer thread that signals each call this once when they will not touch the counters again. The last of the 2 x gridDim.x calls zeroes the counters, so the next launch needs no memset.
DEVI void finish_counters(int* counter, int tiles, int grid) {
  __threadfence();
  if (atomicAdd(counter + 1, 1) == 2 * grid - 1) {
    __threadfence();
    for (int i = 0; i < tiles + 2; ++i) counter[i] = 0;
  }
}
// Makes this thread's earlier generic-proxy global writes visible to the bulk copies (async proxy) that another CTA issues after it acquires the counter.
DEVI void fence_async_global() {
#ifndef OKC_EMU
  asm volatile("fence.proxy.async.global;" ::: "memory");
#endif
}

#ifndef OKC_EMU
DEVI void mbar_arrive_expect_tx(uint32_t bar, uint32_t bytes) {
  uint64_t state;
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 %0, [%1], %2;" : "=l"(state) : "r"(bar), "r"(bytes) : "memory");
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEVI void prefetch_l2(const void* src, uint32_t bytes) { asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory"); }
DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K>
DEVI void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(K) : "memory"); }
// Descriptor of a K-major token tile with the 128-byte swizzle: rows of 128 B, 8-row groups 1024 B apart.
DEVI uint64_t make_desc(uint32_t saddr) {
  uint64_t d = (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
#else
DEVI void wgmma_fence() {}
DEVI void wgmma_commit() {}
template <int K>
DEVI void wgmma_wait() {}
DEVI void cp_async16(uint8_t* dst, const uint8_t* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(dst)), "l"(src) : "memory"); }
#endif
DEVI void fence_reg(float& r) { asm volatile("" : "+f"(r)::"memory"); }
DEVI void fence_reg(uint32_t& r) { asm volatile("" : "+r"(r)::"memory"); }

// ------------------------------------------------------------------------------------------------
// MMA step: acc[64 x N] += A (4 registers per thread, the m64k16 fragment) x B (token tile, k16 step j)
// ------------------------------------------------------------------------------------------------
#ifdef OKC_EMU
DEVI void mma16816(float* c, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Same accumulator layout as the wgmma: this warp's 16 weight rows against N tokens, B read with ldmatrix from the swizzled token tile.
template <int N>
DEVI void mma_step(float (&acc)[N / 2], const uint32_t (&a)[4], uint32_t sB, int j) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int nb2 = 0; nb2 < N / 16; ++nb2) {
    const int mi = lane >> 3;
    const int tok = nb2 * 16 + ((mi >> 1) << 3) + (lane & 7);
    const int chunk = 2 * j + (mi & 1);
    const uint32_t addr = sB + tok * 128 + ((chunk ^ (tok & 7)) << 4);
    uint32_t b0, b1, b2, b3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
    mma16816(&acc[8 * nb2], a, b0, b1);
    mma16816(&acc[8 * nb2 + 4], a, b2, b3);
  }
}
#else
template <int N>
DEVI void mma_step(float (&acc)[N / 2], const uint32_t (&a)[4], uint32_t sB, int j);
template <>
DEVI void mma_step<32>(float (&d)[16], const uint32_t (&a)[4], uint32_t sB, int j) {
  const uint64_t desc = make_desc(sB) + 2 * j;
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <>
DEVI void mma_step<64>(float (&d)[32], const uint32_t (&a)[4], uint32_t sB, int j) {
  const uint64_t desc = make_desc(sB) + 2 * j;
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <>
DEVI void mma_step<96>(float (&d)[48], const uint32_t (&a)[4], uint32_t sB, int j) {
  const uint64_t desc = make_desc(sB) + 2 * j;
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\nwgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <>
DEVI void mma_step<128>(float (&d)[64], const uint32_t (&a)[4], uint32_t sB, int j) {
  const uint64_t desc = make_desc(sB) + 2 * j;
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <>
DEVI void mma_step<160>(float (&d)[80], const uint32_t (&a)[4], uint32_t sB, int j) {
  const uint64_t desc = make_desc(sB) + 2 * j;
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %85, 0;\nwgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, {%80, %81, %82, %83}, %84, p, 1, 1, 0;\n}\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <>
DEVI void mma_step<192>(float (&d)[96], const uint32_t (&a)[4], uint32_t sB, int j) {
  const uint64_t desc = make_desc(sB) + 2 * j;
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\nwgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, {%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <>
DEVI void mma_step<224>(float (&d)[112], const uint32_t (&a)[4], uint32_t sB, int j) {
  const uint64_t desc = make_desc(sB) + 2 * j;
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %117, 0;\nwgmma.mma_async.sync.aligned.m64n224k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111}, {%112, %113, %114, %115}, %116, p, 1, 1, 0;\n}\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
template <>
DEVI void mma_step<256>(float (&d)[128], const uint32_t (&a)[4], uint32_t sB, int j) {
  const uint64_t desc = make_desc(sB) + 2 * j;
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\nwgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
#endif

// ------------------------------------------------------------------------------------------------
// Dequantization
// ------------------------------------------------------------------------------------------------
// A 32-bit weight word q holds the 8 E2M1 codes of one thread and one k16 step: registers a0..a3 of the A fragment, each a (low half, high half) pair of codes.
//   a0: row g,   k 2t, 2t+1       a1: row g+8, k 2t, 2t+1       a2: row g,   k 2t+8, 2t+9       a3: row g+8, k 2t+8, 2t+9
// A code (sign s, magnitude bits e1 e0 m) is placed so that after a rotate and a mask it sits at bf16 bits (15, 8, 7, 6), which reads as code * 2^-126.
// The bit positions of (m, e0, e1, s) for the low / high half of each register are in MOE_POS, and moe_repack_kernel writes words with them.
__constant__ int MOE_POS[4][2][4] = {
    {{6, 7, 8, 15}, {22, 23, 24, 31}},
    {{9, 10, 11, 18}, {25, 26, 27, 2}},
    {{3, 4, 5, 12}, {19, 20, 21, 28}},
    {{13, 14, 16, 17}, {29, 30, 0, 1}},
};
DEVI uint32_t rotr32(uint32_t q, int r) { return __funnelshift_r(q, q, r); }
DEVI uint32_t hmul2_u32(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
// The four bf16x2 bit patterns that the code word q holds.
DEVI void extract8(uint32_t q, uint32_t (&e)[4]) {
  const uint32_t M = 0x81C081C0u;
  e[0] = q & M;
  e[1] = rotr32(q, 3) & M;
  e[2] = rotr32(q, 29) & M;
  e[3] = (rotr32(q, 7) & 0x00C000C0u) | (rotr32(q, 8) & 0x01000100u) | (rotr32(q, 2) & 0x80008000u);
}
// sg, sh: bf16x2 (scale * 2^119 in both halves) for rows g and g+8. The result a[] is the weights * 2^-7.
DEVI void dequant8(uint32_t q, uint32_t sg, uint32_t sh, uint32_t (&a)[4]) {
  uint32_t e[4];
  extract8(q, e);
  a[0] = hmul2_u32(e[0], sg);
  a[1] = hmul2_u32(e[1], sh);
  a[2] = hmul2_u32(e[2], sg);
  a[3] = hmul2_u32(e[3], sh);
}
// Four E4M3 scale bytes (non-negative, normal) in w; byte j to a bf16x2 of scale * 2^119 in both halves.
template <int J>
DEVI uint32_t scale_pair(uint32_t w) {
  return __byte_perm(w, 0u, 0x4040 + J * 0x0101) * 16u + 0x77807780u;
}

// MODE bit 12 (4096): the two scales of K steps 2k and 2k+1 are prepared together as one bf16x2 (scale_two) and each step multiplies by one half of it, so a pair of steps needs one byte permute and one multiply-add for the scales instead of two of each.
template <int K2>
DEVI uint32_t scale_two(uint32_t w) {
  return __byte_perm(w, 0u, K2 ? 0x4342 : 0x4140) * 16u + 0x77807780u;
}
template <bool HI>
DEVI uint32_t hmul2_half(uint32_t a, uint32_t s2) {
  const __nv_bfloat162 s = *reinterpret_cast<const __nv_bfloat162*>(&s2);
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), HI ? __high2bfloat162(s) : __low2bfloat162(s));
  return *reinterpret_cast<uint32_t*>(&r);
}
template <bool HI>
DEVI void dequant8_two(uint32_t q, uint32_t sg2, uint32_t sh2, uint32_t (&a)[4]) {
  uint32_t e[4];
  extract8(q, e);
  a[0] = hmul2_half<HI>(e[0], sg2);
  a[1] = hmul2_half<HI>(e[1], sh2);
  a[2] = hmul2_half<HI>(e[2], sg2);
  a[3] = hmul2_half<HI>(e[3], sh2);
}

DEVI float silu(float x) { return __fdividef(x, 1.f + __expf(-x)); }

// ------------------------------------------------------------------------------------------------
// Consumer: one work item = one tile of 128 weight rows x N tokens over the 64 stages of K
// ------------------------------------------------------------------------------------------------
template <int N, bool GATED>
DEVI void epilogue(const GemmArgs& ga, const int4 m, float (&acc)[N / 2], uint8_t* stage, int wg, int w, int sl, int g, int t, int tid) {
  constexpr int PT = N % 64 == 0 ? 64 : 32;   // tokens per staging pass
  constexpr int NPASS = N / PT;
  const float cs = ga.gscale[m.x] * 128.f;
#pragma unroll
  for (int pass = 0; pass < NPASS; ++pass) {
#pragma unroll
    for (int jj0 = 0; jj0 < PT / 8; ++jj0) {
      const int jj = pass * (PT / 8) + jj0;
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        const int tl = 8 * jj0 + 2 * t + b;
        if (GATED) {
          const float h = silu(acc[4 * jj + b] * cs) * (acc[4 * jj + 2 + b] * cs);
          *reinterpret_cast<__nv_bfloat16*>(stage + tl * 128 + ((sl ^ (tl & 7)) << 4) + 2 * g) = __float2bfloat16_rn(h);
        } else {
          __nv_bfloat16* r = reinterpret_cast<__nv_bfloat16*>(stage + tl * 272);
          r[64 * wg + 16 * w + g] = __float2bfloat16_rn(acc[4 * jj + b] * cs);
          r[64 * wg + 16 * w + g + 8] = __float2bfloat16_rn(acc[4 * jj + 2 + b] * cs);
        }
      }
    }
    named_bar(1, 256);
    if (GATED) {
      uint8_t* dst = ga.out + (size_t)m.y * ROW_BYTES + (size_t)m.w * N * 128 + (size_t)pass * PT * 128;
      for (int i = tid; i < PT * 8; i += 256) *reinterpret_cast<uint4*>(dst + i * 16) = *reinterpret_cast<const uint4*>(stage + i * 16);
    } else {
      for (int i = tid; i < PT * 16; i += 256) {
        const int tok = i >> 4, c = i & 15;
        *reinterpret_cast<uint4*>(ga.out + (((size_t)(m.y + pass * PT + tok)) * 4096 + (size_t)m.w * 128) * 2 + c * 16) = *reinterpret_cast<const uint4*>(stage + tok * 272 + c * 16);
      }
    }
    named_bar(1, 256);
  }
}

// Dequantizes the 16 weights per row of K step J of a stage (this thread's four registers of the wgmma A fragment).
template <int J, int MODE>
DEVI void dequant_step(const uint4& wq, const uint2& sc, uint32_t (&a)[4]) {
  const uint32_t q = J == 0 ? wq.x : J == 1 ? wq.y : J == 2 ? wq.z : wq.w;
  if constexpr (MODE & 4096) dequant8_two<(J & 1) != 0>(q, scale_two<J / 2>(sc.x), scale_two<J / 2>(sc.y), a);
  else dequant8(q, scale_pair<J>(sc.x), scale_pair<J>(sc.y), a);
}

// One K stage of a tile: waits for the stage's data, dequantizes this warpgroup's 64 weight rows into the registers a, and issues the four wgmmas as one commit group.
// trace_wait receives the cycles spent waiting for the data (only when tracing).
template <int N, int MODE>
DEVI void issue_stage(const MoeArgs& p, uint32_t bf, uint8_t* ring, uint32_t u, int sl, int lane, int g, bool& dead, float (&acc)[N / 2], uint32_t (&a)[4][4], bool tracing, long long& trace_wait) {
  const uint32_t s = u % NSLOT_OF(MODE), par = (u / NSLOT_OF(MODE)) & 1;
  const long long w0 = tracing ? clock64() : 0;
  if (!dead) dead = !mbar_wait(bf + 8 * s, par, p.err);
  if (tracing) trace_wait = clock64() - w0;
  uint8_t* slot = ring + s * SLOT_OF(MODE);
  const uint4 wq = *reinterpret_cast<const uint4*>(slot + (sl * 32 + lane) * 16);
  const uint2 sc = *reinterpret_cast<const uint2*>(slot + 4096 + (sl * 8 + g) * 8);
  const uint32_t sB = smem_u32(slot + WSLOT_OF(MODE));
  dequant_step<0, MODE>(wq, sc, a[0]);
  dequant_step<1, MODE>(wq, sc, a[1]);
  dequant_step<2, MODE>(wq, sc, a[2]);
  dequant_step<3, MODE>(wq, sc, a[3]);
  wgmma_fence();
#pragma unroll
  for (int j = 0; j < 4; ++j) mma_step<N>(acc, a[j], sB, j);
  wgmma_commit();
}

// Hands the ring slot of stage u back to the producer once every wgmma that reads it has finished.
template <int MODE>
DEVI void release_stage(uint32_t be, uint32_t u, int lane) {
  __syncwarp();
  if (lane == 0) mbar_arrive(be + 8 * (u % NSLOT_OF(MODE)));
}

// One commit group: SPG consecutive k16 steps of a stage (group G holds steps G * SPG .. G * SPG + SPG - 1), dequantized into the registers a and issued as wgmmas.
template <int N, int MODE, int SPG, int G>
DEVI void pipelined_group(const uint4& wq, const uint2& sc, uint32_t sB, float (&acc)[N / 2], uint32_t (&a)[SPG][4]) {
  constexpr int J0 = G * SPG;
  dequant_step<J0, MODE>(wq, sc, a[0]);
  if constexpr (SPG == 2) dequant_step<J0 + 1, MODE>(wq, sc, a[1]);
  wgmma_fence();
  mma_step<N>(acc, a[0], sB, J0);
  if constexpr (SPG == 2) mma_step<N>(acc, a[1], sB, J0 + 1);
  wgmma_commit();
}

// wgmma_wait<1>, adding the cycles it blocks to `blocked` in the timing modes.
template <int MODE>
DEVI void timed_wait_one(long long& blocked) {
  if constexpr (MODE & 32) {
    const long long t0 = clock64();
    wgmma_wait<1>();
    blocked += clock64() - t0;
  } else {
    wgmma_wait<1>();
  }
}

// One K stage as 4 / SPG commit groups. Two register sets alternate between groups, so the next group is dequantized while the previous group's wgmmas run.
// After a group's commit, wait_group<1> leaves only that group in flight; the previous stage's last group is therefore done after the first group of this stage, and its ring slot is released there.
// FIRST is true for the first stage of a tile, which has no previous stage (a conditional release inside the loop makes ptxas serialize the wgmmas).
template <int N, int MODE, int SPG, bool FIRST>
DEVI void pipelined_stage(const MoeArgs& p, uint32_t bf, uint32_t be, uint8_t* ring, uint32_t u, int sl, int lane, int g, bool& dead, float (&acc)[N / 2], uint32_t (&sets)[2][SPG][4], long long& waited, long long& mma_waited) {
  const uint32_t s = u % NSLOT_OF(MODE);
  const long long w0 = (MODE & 32) ? clock64() : 0;
  if (!dead) dead = !mbar_wait(bf + 8 * s, (u / NSLOT_OF(MODE)) & 1, p.err);
  if constexpr (MODE & 32) waited += clock64() - w0;
  uint8_t* slot = ring + s * SLOT_OF(MODE);
  const uint4 wq = *reinterpret_cast<const uint4*>(slot + (sl * 32 + lane) * 16);
  const uint2 sc = *reinterpret_cast<const uint2*>(slot + 4096 + (sl * 8 + g) * 8);
  const uint32_t sB = smem_u32(slot + WSLOT_OF(MODE));
  pipelined_group<N, MODE, SPG, 0>(wq, sc, sB, acc, sets[0]);
  timed_wait_one<MODE>(mma_waited);
  if constexpr (!FIRST) release_stage<MODE>(be, u - 1, lane);
  pipelined_group<N, MODE, SPG, 1>(wq, sc, sB, acc, sets[1]);
  timed_wait_one<MODE>(mma_waited);
  if constexpr (SPG == 1) {
    pipelined_group<N, MODE, SPG, 2>(wq, sc, sB, acc, sets[0]);
    timed_wait_one<MODE>(mma_waited);
    pipelined_group<N, MODE, SPG, 3>(wq, sc, sB, acc, sets[1]);
    timed_wait_one<MODE>(mma_waited);
  }
}

// MODE 0 runs one stage at a time. Bit 6 (64) issues each k16 step as its own commit group and bit 7 (128) issues two steps per group; in both, two groups are in flight while the next one is dequantized. Bit 5 (32) records per-item timing into p.trace.
template <int N, int KIND, int MODE>
DEVI void run_tile(const MoeArgs& p, uint32_t bf, uint32_t be, uint8_t* ring, uint8_t* stage, uint32_t& st, const int4 m, int kind, int tile_index, bool& dead, int& traced) {
  const bool tracing = (MODE & 32) && p.trace != nullptr && threadIdx.x == 128;
  const long long c0 = tracing ? clock64() : 0;
  const uint32_t g0 = tracing ? gtimer_lo() : 0;
  long long c1 = c0, waited = 0, mma_waited = 0, one_wait = 0;
  const int tid = threadIdx.x - 128;
  const int wg = tid >> 7, w = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int sl = wg * 4 + w;
  if constexpr (MODE & 2048) {
    // Warpgroup 1 starts the item a fraction of a stage after warpgroup 0, so the two do not dequantize in the same cycles.
    if (wg == 1) {
      const long long t0 = clock64();
      while (clock64() - t0 < DEPHASE_CLK) {}
    }
  }
  float acc[N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
  uint32_t a0[4][4];
  if constexpr (MODE & (64 | 128)) {
    constexpr int SPG = (MODE & 128) ? 2 : 1;
    uint32_t sets[2][SPG][4];
    pipelined_stage<N, MODE, SPG, true>(p, bf, be, ring, st, sl, lane, g, dead, acc, sets, waited, mma_waited);
    if (tracing) c1 = clock64();
#pragma unroll 1
    for (int ks = 1; ks < KSTAGES; ++ks) pipelined_stage<N, MODE, SPG, false>(p, bf, be, ring, st + ks, sl, lane, g, dead, acc, sets, waited, mma_waited);
    wgmma_wait<0>();
    release_stage<MODE>(be, st + KSTAGES - 1, lane);
  } else {
#pragma unroll 1
    for (int ks = 0; ks < KSTAGES; ++ks) {
      issue_stage<N, MODE>(p, bf, ring, st + ks, sl, lane, g, dead, acc, a0, tracing, one_wait);
      if (ks == 0) c1 = c0 + one_wait; else waited += one_wait;
      wgmma_wait<0>();
      release_stage<MODE>(be, st + ks, lane);
    }
  }
#pragma unroll
  for (int i = 0; i < N / 2; ++i) fence_reg(acc[i]);
  st += KSTAGES;
  const long long c2 = tracing ? clock64() : 0;
  if constexpr (KIND == 0) {
    epilogue<N, true>(p.g[0], m, acc, stage, wg, w, sl, g, t, tid);
  } else if constexpr (KIND == 1) {
    epilogue<N, false>(p.g[1], m, acc, stage, wg, w, sl, g, t, tid);
  } else if (kind == 0) {
    epilogue<N, true>(p.g[0], m, acc, stage, wg, w, sl, g, t, tid);
    // This item's slice of the intermediate is written, so the down items of the tile may read it once all of the tile's gate-up items have counted in.
    fence_async_global();
    named_bar(1, 256);
    if (tid == 0) add_release(p.counter + 2 + tile_index, 1);
  } else {
    epilogue<N, false>(p.g[1], m, acc, stage, wg, w, sl, g, t, tid);
  }
  if (tracing) {
    uint32_t* rec = p.trace + ((size_t)blockIdx.x * 128 + (traced & 127)) * 16;
    rec[0] = blockIdx.x; rec[1] = N; rec[2] = g0; rec[3] = (uint32_t)(c1 - c0); rec[4] = (uint32_t)(c2 - c1); rec[5] = (uint32_t)(clock64() - c2); rec[6] = (uint32_t)waited; rec[7] = gtimer_lo(); rec[8] = (uint32_t)mma_waited;
  }
  ++traced;
}

template <int KIND, int MODE>
DEVI void consumer(const MoeArgs& p, uint32_t bf, uint32_t be, uint8_t* ring, int4* meta, uint8_t* stage) {
  uint32_t st = 0;
  bool dead = false;
  int traced = 0;
  while (!dead) {
    const uint32_t s = st % NSLOT_OF(MODE), par = (st / NSLOT_OF(MODE)) & 1;
    if (!mbar_wait(bf + 8 * s, par, p.err)) break;
    const int4 item = meta[s];
    if (item.z == 0) break;
    // KIND 2: the producer packs the expert (bits 0..7), the GEMM kind (bit 8) and the tile index (bits 16..) into item.x.
    const int kind = KIND == 2 ? (item.x >> 8) & 1 : KIND, tile_index = KIND == 2 ? item.x >> 16 : 0;
    const int4 m = KIND == 2 ? make_int4(item.x & 255, item.y, item.z, item.w) : item;
    switch (m.z) {
#define CASE(W) case W: if constexpr (W <= TOKCAP_OF(MODE)) run_tile<W, KIND, MODE>(p, bf, be, ring, stage, st, m, kind, tile_index, dead, traced); else atomicExch(p.err, 2); break;
      CASE(256) CASE(224) CASE(192) CASE(160) CASE(128) CASE(96) CASE(64) CASE(32)
#undef CASE
      default: atomicExch(p.err, 2); dead = true; break;
    }
  }
  if constexpr (KIND == 2) {
    if (threadIdx.x == 128) finish_counters(p.counter, *p.ntiles, gridDim.x);
  }
}

// ------------------------------------------------------------------------------------------------
// Producer: fetches work items from the counter and fills the ring
// ------------------------------------------------------------------------------------------------
template <int KIND, int MODE>
DEVI void producer(const MoeArgs& p, uint32_t bf, uint32_t be, uint8_t* ring, int4* meta, int lane) {
  uint32_t st = 0;
  bool dead = false;
  const int n_first = (*p.ntiles) * p.g[KIND == 1 ? 1 : 0].rt;   // items of the gate-up GEMM (KIND 0 and 2) or of the down GEMM (KIND 1)
  const int total = n_first + (KIND == 2 ? (*p.ntiles) * p.g[1].rt : 0);
  while (!dead) {
    int id = 0;
    if (lane == 0) id = atomicAdd(p.counter, 1);
    id = __shfl_sync(0xffffffffu, id, 0);
    if (id >= total) break;
    const int kind = KIND == 2 ? (id < n_first ? 0 : 1) : KIND;
    const int local = KIND == 2 && kind == 1 ? id - n_first : id;
    // The kind is chosen by selects when it is only known at run time: an indexed read of the kernel arguments would put these addresses in per-thread registers and cost conversions at every stage.
    const uint8_t* const wbank = KIND == 2 ? (kind == 1 ? p.g[1].wbank : p.g[0].wbank) : p.g[KIND % 2].wbank;
    const uint8_t* const xbase = KIND == 2 ? (kind == 1 ? p.g[1].x : p.g[0].x) : p.g[KIND % 2].x;
    const int rt = KIND == 2 ? (kind == 1 ? p.g[1].rt : p.g[0].rt) : p.g[KIND % 2].rt;
    const int tile_index = local / rt;
    const int4 tile = p.tiles[tile_index];
    const int rtile = local % rt;
    const int n = tile.z;
    if (KIND == 2 && kind == 1) {
      // Wait until every gate-up item of this token tile has stored its slice of the intermediate.
      if (!wait_count(p.counter + 2 + tile_index, p.g[0].rt)) {
        if (lane == 0) atomicExch(p.err, 1);
        dead = true;
        break;
      }
      fence_async_global();
    }
    const uint8_t* wsrc = wbank + ((size_t)(tile.x * rt + rtile) * KSTAGES) * WBLK;
    const uint8_t* xsrc = xbase + (size_t)tile.y * ROW_BYTES;
    for (int ks = 0; ks < KSTAGES; ++ks, ++st) {
      const uint32_t s = st % NSLOT_OF(MODE), par = ((st / NSLOT_OF(MODE)) & 1) ^ 1;
      if (!mbar_wait(be + 8 * s, par, p.err)) { dead = true; break; }
      uint8_t* slot = ring + s * SLOT_OF(MODE);
      if (ks == 0 && lane == 0) meta[s] = make_int4(KIND == 2 ? tile.x | (kind << 8) | (tile_index << 16) : tile.x, tile.y, n, rtile);
#ifdef OKC_EMU
      __syncwarp();
      for (int i = lane; i < WBLK / 16; i += 32) cp_async16(slot + i * 16, wsrc + (size_t)ks * WBLK + i * 16);
      for (int i = lane; i < n * 8; i += 32) cp_async16(slot + WSLOT_OF(MODE) + i * 16, xsrc + (size_t)ks * n * 128 + i * 16);
      asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(bf + 8 * s) : "memory");
#else
      if (lane == 0) {
        mbar_arrive_expect_tx(bf + 8 * s, WBLK + n * 128);
        bulk_g2s(smem_u32(slot), wsrc + (size_t)ks * WBLK, WBLK, bf + 8 * s);
        bulk_g2s(smem_u32(slot + WSLOT_OF(MODE)), xsrc + (size_t)ks * n * 128, n * 128, bf + 8 * s);
        if (p.pf > 0 && ks + p.pf < KSTAGES) prefetch_l2(wsrc + (size_t)(ks + p.pf) * WBLK, WBLK);
      }
#endif
    }
  }
  if (!dead) {
    // Sentinel: an item with no tokens ends the consumers.
    const uint32_t s = st % NSLOT_OF(MODE), par = ((st / NSLOT_OF(MODE)) & 1) ^ 1;
    if (mbar_wait(be + 8 * s, par, p.err)) {
      if (lane == 0) meta[s] = make_int4(0, 0, 0, 0);
      __syncwarp();
#ifdef OKC_EMU
      mbar_arrive(bf + 8 * s);
#else
      if (lane == 0) mbar_arrive(bf + 8 * s);
#endif
    }
  }
  if constexpr (KIND == 2) {
    if (lane == 0) finish_counters(p.counter, *p.ntiles, gridDim.x);
  }
}

template <int KIND, int MODE>
__global__ void __launch_bounds__(384, 1) moe_gemm_kernel(MoeArgs p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  uint8_t* base = smem_raw + (((raw + 1023) & ~1023u) - raw);
  const uint32_t bf = smem_u32(base), be = bf + 8 * NSLOT_OF(MODE);
  int4* meta = reinterpret_cast<int4*>(base + 256);
  uint8_t* ring = base + HDR_BYTES;
  uint8_t* stage = ring + NSLOT_OF(MODE) * SLOT_OF(MODE);
  const int tid = threadIdx.x;
  if (tid == 0) {
    if (blockIdx.x == 0 && p.reset != nullptr) *p.reset = 0;
    for (int s = 0; s < NSLOT_OF(MODE); ++s) {
#ifdef OKC_EMU
      mbar_init(bf + 8 * s, 32);
#else
      mbar_init(bf + 8 * s, 1);
#endif
      mbar_init(be + 8 * s, 8);
    }
#ifndef OKC_EMU
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
  }
  __syncthreads();
  if (tid < 128) {
#ifndef OKC_EMU
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;");
#endif
    if (tid < 32) producer<KIND, MODE>(p, bf, be, ring, meta, tid);
  } else {
#ifndef OKC_EMU
    asm volatile("setmaxnreg.inc.sync.aligned.u32 224;");
#endif
    consumer<KIND, MODE>(p, bf, be, ring, meta, stage);
  }
}

// ------------------------------------------------------------------------------------------------
// Plan, gather and repack kernels
// ------------------------------------------------------------------------------------------------
// One launch from the router logits to the token tiles the GEMMs read.
// Phase A: one warp per token picks the top 8 experts (or reads the given local expert ids) and the block counts the routes of each local expert.
// Grid barrier. Phase B: every block turns the counts into the tile plan (blocks of 32 rows per expert, experts with more routes first); each warp then gives every route of its token a row in the tile space, normalizes the token once, and writes the normalized row to the row of each of its routes.
// work (int[66], zero before the launch and again after it): 0..31 route counts, 32..63 next free row of each expert, 64 blocks that arrived at the barrier, 65 blocks that finished.
struct RouteArgs {
  const __nv_bfloat16* pooled;   // [T][stride]: columns 0..4095 the pooler output, 4096..4351 the high and 4352..4607 the low part of the router logits
  long stride;
  const float* bias;             // [256] router bias, added to the scores only to choose experts
  const int* local_start;        // [1] first local expert
  const __nv_bfloat16* w;        // [4096] pre-expert norm weight
  float* topk_w;                 // [T][8] normalized weights of the chosen experts (unused when given)
  int* topk_ids;                 // [T][8] chosen experts (unused when given)
  int* local_ids;                // [T][8] local expert of each route or -1; input when given, else output
  int4* tiles;                   // (expert, row0, n, 0) heaviest expert first
  int* ntiles;
  int4* eplan;                   // (region start, full tiles, width of the last tile, 0) per local expert
  uint8_t* xt;
  int* row_of;                   // [T][8] row of each local route in the tile space
  int* work;
  int* err;
  int tokens;
  float eps, mult;
  int given;
};

DEVI uint32_t ordered_key(float f) {
  const uint32_t u = __float_as_uint(f);
  return u ^ ((u >> 31) ? 0xFFFFFFFFu : 0x80000000u);
}

// Warp-wide top 8 of sigmoid(logit) + bias over 256 experts for one token; ties go to the lower expert. Lane k < 8 returns its local expert id (or -1) and writes the token's outputs.
DEVI int route_token(const RouteArgs& a, int t, int lane, int local_start) {
  const __nv_bfloat16* row = a.pooled + (long)t * a.stride + 4096;
  const uint4 hv = *reinterpret_cast<const uint4*>(row + 8 * lane);
  const uint4 lv = *reinterpret_cast<const uint4*>(row + 256 + 8 * lane);
  const float4 b0 = reinterpret_cast<const float4*>(a.bias + 8 * lane)[0], b1 = reinterpret_cast<const float4*>(a.bias + 8 * lane)[1];
  const float bias[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
  float score[8];
  uint32_t key[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 h = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&hv)[j]);
    const float2 l = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&lv)[j]);
    score[2 * j] = 1.f / (1.f + __expf(-(h.x + l.x) * a.mult));
    score[2 * j + 1] = 1.f / (1.f + __expf(-(h.y + l.y) * a.mult));
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) key[j] = ordered_key(score[j] + bias[j]);
  float sel_s[8];
  int sel_e[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    uint32_t best = key[0];
    int bj = 0;
#pragma unroll
    for (int j = 1; j < 8; ++j) if (key[j] > best) { best = key[j]; bj = j; }
    const uint32_t m = __reduce_max_sync(0xffffffffu, best);
    const int wl = __ffs(__ballot_sync(0xffffffffu, best == m)) - 1;
    float sc = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) if (j == bj) sc = score[j];
    sel_s[r] = __shfl_sync(0xffffffffu, sc, wl);
    sel_e[r] = 8 * wl + __shfl_sync(0xffffffffu, bj, wl);
    if (lane == wl) {
#pragma unroll
      for (int j = 0; j < 8; ++j) if (j == bj) key[j] = 0u;
    }
  }
  float sum = 1e-15f;
#pragma unroll
  for (int r = 0; r < 8; ++r) sum += sel_s[r];
  int lid = -1;
  if (lane < 8) {
    int e = 0;
    float s = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) if (lane == r) { e = sel_e[r]; s = sel_s[r]; }
    const int rel = (e - local_start) & 255;
    lid = rel < LOCAL_E ? rel : -1;
    a.topk_w[t * 8 + lane] = s / sum;
    a.topk_ids[t * 8 + lane] = e;
    a.local_ids[t * 8 + lane] = lid;
  }
  return lid;
}

__global__ void __launch_bounds__(256) moe_route_kernel(RouteArgs a) {
  __shared__ int s_hist[LOCAL_E], s_rstart[LOCAL_E], s_full[LOCAL_E], s_width[LOCAL_E];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nwarps = gridDim.x * 8, first = blockIdx.x * 8 + warp;
  if (tid < LOCAL_E) s_hist[tid] = 0;
  __syncthreads();

  const int local_start = a.given ? 0 : *a.local_start;
  for (int t = first; t < a.tokens; t += nwarps) {
    int lid = -1;
    if (a.given) {
      if (lane < 8) lid = a.local_ids[t * 8 + lane];
    } else {
      lid = route_token(a, t, lane, local_start);
    }
    if (lane < 8 && lid >= 0) atomicAdd(&s_hist[lid], 1);
  }
  __syncthreads();
  if (tid < LOCAL_E && s_hist[tid]) atomicAdd(&a.work[tid], s_hist[tid]);
  __threadfence();
  __syncthreads();

  if (tid == 0) {
    atomicAdd(&a.work[64], 1);
    const long long t0 = clock64();
    while (*reinterpret_cast<volatile int*>(&a.work[64]) < (int)gridDim.x) {
      if (clock64() - t0 > 4000000000LL) { atomicOr(a.err, 1); break; }
    }
    __threadfence();
  }
  __syncthreads();

  if (warp == 0) {
    // Lane e = local expert e: its routes padded to a multiple of 32, split into full tiles of 256 rows and one last tile; experts with more rows come first.
    const int cnt = (__ldcg(&a.work[lane]) + 31) & ~31;
    const int full = cnt >> 8, rem = cnt & 255;
    const int nt = full + (rem ? 1 : 0);
    const int region = full * 256 + rem;
    int rank = 0;
    for (int o = 0; o < 32; ++o) {
      const int c2 = __shfl_sync(0xffffffffu, cnt, o);
      rank += (c2 > cnt) || (c2 == cnt && o < lane);
    }
    int tstart = 0, rstart = 0, total = 0;
    for (int o = 0; o < 32; ++o) {
      const int r2 = __shfl_sync(0xffffffffu, rank, o);
      const int nt2 = __shfl_sync(0xffffffffu, nt, o);
      const int g2 = __shfl_sync(0xffffffffu, region, o);
      total += nt2;
      if (r2 < rank) { tstart += nt2; rstart += g2; }
    }
    s_rstart[lane] = rstart; s_full[lane] = full; s_width[lane] = rem;
    if (blockIdx.x == 0) {
      for (int i = 0; i < nt; ++i) a.tiles[tstart + i] = make_int4(lane, rstart + i * 256, i < full ? 256 : rem, 0);
      a.eplan[lane] = make_int4(rstart, full, rem, 0);
      if (lane == 0) *a.ntiles = total;
    }
  }
  __syncthreads();

  for (int t = first; t < a.tokens; t += nwarps) {
    __syncwarp();
    const int lid = lane < 8 ? __ldcg(&a.local_ids[t * 8 + lane]) : -1;
    if (!__any_sync(0xffffffffu, lid >= 0)) continue;
    int q = -1;
    if (lid >= 0) {
      q = s_rstart[lid] + atomicAdd(&a.work[LOCAL_E + lid], 1);
      a.row_of[t * 8 + lane] = q;
    }
    // Destination of each route: byte offset of its row in the tile space and the width of its tile.
    size_t dst[8];
    int width[8], swz[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int qk = __shfl_sync(0xffffffffu, q, k), ek = __shfl_sync(0xffffffffu, lid, k);
      width[k] = 0;
      if (qk >= 0) {
        const int start = s_rstart[ek], off = qk - start, fullrows = s_full[ek] << 8;
        const int row0 = off < fullrows ? start + (off & ~255) : start + fullrows;
        const int n = off < fullrows ? 256 : s_width[ek];
        const int lr = qk - row0;
        dst[k] = (size_t)row0 * ROW_BYTES + (size_t)lr * 128;
        width[k] = n;
        swz[k] = lr & 7;
      }
    }
    const uint4* src = reinterpret_cast<const uint4*>(a.pooled + (long)t * a.stride);
    float ss = 0.f;
#pragma unroll
    for (int i0 = 0; i0 < 16; i0 += 4) {
      uint4 v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = src[(i0 + i) * 32 + lane];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&v[i])[k]);
          ss += f.x * f.x + f.y * f.y;
        }
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float rstd = rsqrtf(ss * (1.f / 4096.f) + a.eps);
#pragma unroll
    for (int i0 = 0; i0 < 16; i0 += 4) {
      uint4 v[4], wv[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = src[(i0 + i) * 32 + lane];
        wv[i] = reinterpret_cast<const uint4*>(a.w)[(i0 + i) * 32 + lane];
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int c = (i0 + i) * 32 + lane;
        uint4 o;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&v[i])[k]);
          const float2 wf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&wv[i])[k]);
          reinterpret_cast<__nv_bfloat162*>(&o)[k] = __floats2bfloat162_rn(f.x * rstd * wf.x, f.y * rstd * wf.y);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          if (width[k]) *reinterpret_cast<uint4*>(a.xt + dst[k] + (size_t)(c >> 3) * width[k] * 128 + (((c & 7) ^ swz[k]) << 4)) = o;
        }
      }
    }
  }

  __syncthreads();
  if (tid == 0) {
    __threadfence();
    if (atomicAdd(&a.work[65], 1) == (int)gridDim.x - 1) {
      __threadfence();
      for (int i = 0; i < 66; ++i) a.work[i] = 0;
      __threadfence();
    }
  }
}

// One block per (stage, row tile, expert). Packs codes [E][R][2048] (two codes per byte, low nibble = even k) and block scales [E][R][256] (E4M3 bytes) into the weight bank.
// A negative scale flips the signs of its 16 codes; a zero scale zeroes them. A subnormal or NaN scale sets *err (the fast scale conversion cannot represent it).
__global__ void __launch_bounds__(256) moe_repack_kernel(const uint8_t* codes, const uint8_t* scales, uint8_t* out, int R, int RT, int gated, int* err) {
  const int ks = blockIdx.x, rt = blockIdx.y, e = blockIdx.z;
  const int sl = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  uint8_t* blk = out + (((size_t)e * RT + rt) * KSTAGES + ks) * WBLK;
  int row[2];
  if (gated) {
    const int c = 64 * rt + 8 * sl + g;
    row[0] = c;
    row[1] = 4096 + c;
  } else {
    row[0] = 128 * rt + 16 * sl + g;
    row[1] = row[0] + 8;
  }
  uint32_t qj[4];
  uint32_t sbytes[2] = {0, 0};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t nib[4][2];   // [register][half] = codes of a0..a3
    uint32_t sg[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint8_t sb = scales[((size_t)e * R + row[r]) * 256 + 4 * ks + j];
      const uint32_t mag = sb & 0x7F;
      if ((mag != 0 && mag < 8) || mag == 0x7F) atomicOr(err, 1);
      const uint32_t flip = (sb >> 7) ? 8u : 0u;
      const bool zero = mag == 0;
      sg[r] = zero ? 0x08u : mag;
      sbytes[r] |= sg[r] << (8 * j);
#pragma unroll
      for (int hk = 0; hk < 2; ++hk) {
        const uint8_t byte = codes[((size_t)e * R + row[r]) * 2048 + (64 * ks + 16 * j + 2 * t + 8 * hk) / 2];
        const uint32_t lo = zero ? 0u : ((byte & 15u) ^ flip), hi = zero ? 0u : ((byte >> 4) ^ flip);
        nib[r + 2 * hk][0] = lo;
        nib[r + 2 * hk][1] = hi;
      }
    }
    uint32_t q = 0;
#pragma unroll
    for (int reg = 0; reg < 4; ++reg)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int b = 0; b < 4; ++b) q |= ((nib[reg][h] >> b) & 1u) << MOE_POS[reg][h][b];
    qj[j] = q;
  }
  *reinterpret_cast<uint4*>(blk + (sl * 32 + lane) * 16) = make_uint4(qj[0], qj[1], qj[2], qj[3]);
  if (t == 0) *reinterpret_cast<uint2*>(blk + 4096 + (sl * 8 + g) * 8) = make_uint2(sbytes[0], sbytes[1]);
}

// ------------------------------------------------------------------------------------------------
// Launchers (plain pointers as integers, so Python passes tensor.data_ptr() and the current stream)
// ------------------------------------------------------------------------------------------------
#define PTR(T, v) reinterpret_cast<T>(static_cast<uintptr_t>(v))

// Kernel variants: (kind, mode) with kind 0 gate-up, 1 down, 2 both in one launch.
#define GEMM_VARIANTS(X) X(0, 2112) X(1, 2112) X(0, 4160) X(1, 4160) X(0, 4192) X(1, 4192) X(2, 2112) X(2, 4160)

template <int K, int M>
static void configure_gemm() { cudaFuncSetAttribute(moe_gemm_kernel<K, M>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_OF(M)); }

static void launch_gemm(int kind, const MoeArgs& a, int64_t mode, int64_t grid, int64_t stream) {
  static bool configured = false;
  if (!configured) {
#define CONFIG(K, M) configure_gemm<K, M>();
    GEMM_VARIANTS(CONFIG)
#undef CONFIG
    configured = true;
  }
  cudaStream_t st = PTR(cudaStream_t, stream);
  const unsigned g = (unsigned)grid;
#define CASE(K, M) if (kind == K && mode == M) { moe_gemm_kernel<K, M><<<g, 384, SMEM_OF(M), st>>>(a); return; }
  GEMM_VARIANTS(CASE)
#undef CASE
}

static GemmArgs gemm_args(int64_t wbank, int64_t x, int64_t out, int64_t gscale, int64_t rt) {
  GemmArgs g;
  g.wbank = PTR(const uint8_t*, wbank); g.x = PTR(const uint8_t*, x); g.out = PTR(uint8_t*, out); g.gscale = PTR(const float*, gscale); g.rt = (int)rt;
  return g;
}

// Standalone launch of one GEMM. mode: 2112 pipelined with one k16 step per commit group and the second warpgroup delayed; 4160 the same with the paired scale conversion and no delay; 4192 is 4160 with timing records. trace: device pointer for the timing mode, else 0. pf: L2 prefetch distance in stages.
void moe_gemm(int64_t gated, int64_t mode, int64_t wbank, int64_t x, int64_t out, int64_t tiles, int64_t ntiles, int64_t gscale, int64_t counter, int64_t err, int64_t rt, int64_t grid, int64_t trace, int64_t pf, int64_t stream) {
  MoeArgs a;
  a.g[gated ? 0 : 1] = gemm_args(wbank, x, out, gscale, rt);
  a.tiles = PTR(const int4*, tiles); a.ntiles = PTR(const int*, ntiles);
  a.counter = PTR(int*, counter); a.reset = PTR(int*, counter) + (gated ? 1 : -1); a.err = PTR(int*, err); a.trace = PTR(uint32_t*, trace); a.pf = (int)pf;
  launch_gemm(gated ? 0 : 1, a, mode, grid, stream);
}

// Both GEMMs in one launch. counter: int32 [2 + max tiles], zero before the first launch (the kernel leaves it zero).
void moe_fused(int64_t mode, int64_t bank13, int64_t xt, int64_t inter, int64_t gscale13, int64_t bank2, int64_t y, int64_t gscale2, int64_t tiles, int64_t ntiles, int64_t counter, int64_t err, int64_t grid, int64_t pf, int64_t stream) {
  MoeArgs a;
  a.g[0] = gemm_args(bank13, xt, inter, gscale13, 64);
  a.g[1] = gemm_args(bank2, inter, y, gscale2, 32);
  a.tiles = PTR(const int4*, tiles); a.ntiles = PTR(const int*, ntiles);
  a.counter = PTR(int*, counter); a.reset = nullptr; a.err = PTR(int*, err); a.trace = nullptr; a.pf = (int)pf;
  launch_gemm(2, a, mode, grid, stream);
}

void moe_route(int64_t pooled, int64_t stride, int64_t bias, int64_t local_start, int64_t w, int64_t topk_w, int64_t topk_ids, int64_t local_ids, int64_t tiles, int64_t ntiles, int64_t eplan, int64_t xt,
               int64_t row_of, int64_t work, int64_t err, int64_t tokens, double eps, double mult, int64_t given, int64_t stream) {
  static int cap = 0;
  if (!cap) {
    int device = 0, sms = 0, per_sm = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, moe_route_kernel, 256, 0);
    cap = sms * per_sm;
  }
  RouteArgs a;
  a.pooled = PTR(const __nv_bfloat16*, pooled); a.stride = (long)stride; a.bias = PTR(const float*, bias); a.local_start = PTR(const int*, local_start); a.w = PTR(const __nv_bfloat16*, w);
  a.topk_w = PTR(float*, topk_w); a.topk_ids = PTR(int*, topk_ids); a.local_ids = PTR(int*, local_ids); a.tiles = PTR(int4*, tiles); a.ntiles = PTR(int*, ntiles); a.eplan = PTR(int4*, eplan);
  a.xt = PTR(uint8_t*, xt); a.row_of = PTR(int*, row_of); a.work = PTR(int*, work); a.err = PTR(int*, err); a.tokens = (int)tokens; a.eps = (float)eps; a.mult = (float)mult; a.given = (int)given;
  const int64_t blocks = (tokens + 7) / 8;
  moe_route_kernel<<<(unsigned)(blocks < cap ? blocks : cap), 256, 0, PTR(cudaStream_t, stream)>>>(a);
}

void moe_repack(int64_t codes, int64_t scales, int64_t out, int64_t experts, int64_t R, int64_t gated, int64_t err, int64_t stream) {
  const int rt = gated ? 64 : 32;
  moe_repack_kernel<<<dim3(KSTAGES, rt, (unsigned)experts), 256, 0, PTR(cudaStream_t, stream)>>>(PTR(const uint8_t*, codes), PTR(const uint8_t*, scales), PTR(uint8_t*, out), (int)R, rt, (int)gated, PTR(int*, err));
}
'''
