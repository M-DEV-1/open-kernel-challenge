# okc: problem=muse_decode_layer
"""Optimized decoder layer for Muse Spark Open on NVIDIA H200 under TP8/EP8."""

import itertools
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, NamedTuple, Optional, TypedDict
import types

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn

try:
    from sgl_kernel.flash_attn import flash_attn_with_kvcache
except ImportError:
    flash_attn_with_kvcache = None

try:
    from sgl_kernel.scalar_type import scalar_types
except ImportError:
    scalar_types = None

try:
    from sglang.kernels.ops.activation.activation import silu_and_mul, activation_module
    from sglang.kernels.ops.kvcache.kvcache import store_cache
    from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm, _jit_moe_wna16_marlin_module
    from sglang.kernels.ops.gemm.hopper_bf16_gemv import _jit_hopper_bf16_gemv_module
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
    from sglang.srt.layers.muse_spark_layers import (
        MuseSpark1xNormPreservingResidualConnection,
        MuseSpark1xRMSNorm,
        MuseSpark1xRMSNormWithInputScale,
    )
    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
    from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
    from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl
    from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
    from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
    from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
except ImportError:
    moe_wna16_marlin_gemm = None
    _jit_moe_wna16_marlin_module = None
    activation_module = None
    _jit_hopper_bf16_gemv_module = None
    FusedPostNormResidualPreNorm = None
    prepare_moe_nvfp4_layer_for_marlin = None

try:
    from nvfp4 import dequantize
except ImportError:
    dequantize = None


class Weights(TypedDict):
    qkv_gate: torch.Tensor
    o: torch.Tensor
    attn_residual_gate: torch.Tensor
    pre_ffn_norm: torch.Tensor
    router: torch.Tensor
    router_bias: torch.Tensor
    pooler: torch.Tensor
    pre_expert_norm: torch.Tensor
    w13: torch.Tensor
    w13_sf: torch.Tensor
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    w2_gs: torch.Tensor
    post_expert_norm: torch.Tensor
    unpooler: torch.Tensor
    post_ffn_norm: torch.Tensor
    ffn_residual_gate: torch.Tensor
    next_pre_attn_norm: torch.Tensor


class Config(TypedDict):
    batch: int
    q_len: int
    tokens: int
    hidden: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    window: int
    rope_theta: float
    qk_scale_factor: float
    sm_scale: float
    kv_scale: float
    n_experts: int
    top_k: int
    local_experts: int


class Inputs(TypedDict):
    stream: torch.Tensor
    attn_input: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    positions: torch.Tensor
    cache_loc: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    scheduler_metadata: torch.Tensor | None
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    local_start: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    config: Config


RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
HIDDEN = 8192
D_EXPERT = 4096
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
ROUTER_MULTIPLIER = 0.1767766952966369
UNPOOL_SLICE = HIDDEN // 8
SLICED_UNPOOL_MAX_TOKENS = 8
FP8_E4M3_MAX = 448.0
BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
ROUTE_NORM_WARPS = 2
PRE_ATTN_WARPS = 4
PRE_ATTN_Q_SPLIT = 4
# At or above this many tokens the layer boundaries use _norm_residual_kernel instead of SGLang's fused kernel. Up to 8 tokens the FFN boundary always uses it, because the zero columns of the sliced unpooler output are never stored.
NORM_RESIDUAL_TRITON_MIN_TOKENS = 128
# Rows handled by one _norm_residual_kernel program are chosen so that about this many programs run, one per SM of an H200.
NORM_RESIDUAL_PROGRAMS = 128
HAS_NATIVE_FP8 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9
_GEMV_MODULES = {}

# Switch for the Triton weight-streaming experts (from muse_moe_w4a16/submission.py). Above MARLIN_MAX_TOKENS tokens they replace the Marlin experts; with the switch off every token count runs the Marlin path.
USE_TRITON_MOE = True
MARLIN_MAX_TOKENS = 64
# Switch for the attention kernels and per-shape plan table from muse_attention_decode/cand_attn_v5.py.
USE_NEW_ATTENTION = True
# Switch for the Triton-only experts of muse_moe_w4a16/cand_moe_v8a.py at every token count. When on, prepare() skips the Marlin JIT, activation JIT and Marlin repack, and the GEMM search may use GEMM_TUNE_BUDGET_NO_MARLIN_S. When off the layer runs Marlin up to MARLIN_MAX_TOKENS tokens and the USE_TRITON_MOE experts above it.
USE_TRITON_MOE_ALL_T = True
# Programmatic dependent launch for the kernels of one layer call, for token counts up to PDL_MAX_T on SM90. Each kernel signals that its successor may launch as soon as all of its own programs have started, does its independent loads, and waits for the previous kernel to finish before it reads that kernel's output. On the H200 it helps at one token (about 5 percent) and is neutral at 8 to 32 tokens.
LAYER_PDL = True
PDL_MAX_T = 1
# L2 prefetch of dense-GEMM weights: while the kernel waits for its predecessor, each program asks L2 to fetch the start of its weights, up to this many bytes for all programs together. Set to 0 to turn it off.
GEMM_PREFETCH_BYTES = 0
# From this many tokens up, prepare() also times each dense GEMM as a batched cuBLAS GEMM over SPLITK_CANDIDATES slices of K and keeps it when it beats torch.matmul.
SPLITK_MIN_TOKENS = 64
SPLITK_CANDIDATES = (2, 4, 8)
# Switch for the tuned Triton skinny GEMMs (from muse_bf16_proj/submission.py). With it off prepare() skips the search and every dense GEMM runs the hopper GEMV (one token) or torch.matmul.
USE_SKINNY_GEMM = True
# Seconds of prepare() that the skinny-GEMM config search may use. Each shape gets an equal share of what is left, and a shape past its share keeps the best config found so far.
GEMM_TUNE_BUDGET_S = 80.0
# The same, when the Marlin JIT and repack are skipped (USE_TRITON_MOE_ALL_T), which frees about 160 s of prepare(). PREPARE_DEADLINE_S still ends the search.
GEMM_TUNE_BUDGET_NO_MARLIN_S = 215.0
# The search starts no new shape once this many seconds have passed since prepare() began, whatever GEMM_TUNE_BUDGET_S says, so that prepare() ends at about 150 s. A shape left unsearched keeps the layer's previous GEMM. With the Marlin JIT on (USE_TRITON_MOE_ALL_T off) the JIT alone passes it, so no shape is searched.
PREPARE_DEADLINE_S = 145.0
# torch.matmul and the hopper GEMV are kept unless a Triton config is at least this much faster in prepare(), so that timing noise does not move a shape off them.
MM_MARGIN = 1.02


def _pdl_on(tokens: int) -> bool:
    return LAYER_PDL and HAS_NATIVE_FP8 and tokens <= PDL_MAX_T


def _rms(x: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)


def _post_expert_norm(y: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    yf = (y.float() * (1.0 + weight.float())).to(torch.bfloat16).float()
    return yf * torch.rsqrt(yf.pow(2).mean(-1, keepdim=True) + POST_NORM_EPS)


def _gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if x.shape[0] == 1 and (weight.shape[0], weight.shape[1]) in _GEMV_MODULES:
        mod = _GEMV_MODULES[(weight.shape[0], weight.shape[1])]
        out = torch.empty((1, weight.shape[0]), dtype=x.dtype, device=x.device)
        mod.run(x, weight, out)
        return out
    return torch.matmul(x, weight.t())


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


def _get_layer_workspace(state, device: torch.device, batch: int, hkv: int, num_splits: int, length: int, d: int):
    key = (batch, num_splits, length)
    ws = state["attn_workspaces"].get(key)
    if ws is None:
        po = torch.empty((batch, hkv, num_splits, length * 8, d), dtype=torch.float32, device=device)
        pl = torch.empty((batch, hkv, num_splits, length * 8), dtype=torch.float32, device=device)
        ws = state["attn_workspaces"][key] = (po, pl)
    return ws


@triton.jit
def _load_fp8_as_bf16(ptr, mask, HAS_NATIVE_FP8: tl.constexpr):
    if HAS_NATIVE_FP8:
        return tl.load(ptr, mask=mask, other=0.0).to(tl.bfloat16)
    else:
        u = tl.load(ptr, mask=mask, other=0).to(tl.int32)
        sign = (u >> 7) & 1
        exp = (u >> 3) & 0xF
        mant = u & 0x7
        val = tl.where(
            exp == 0,
            (mant.to(tl.float32)) * (1.0 / 512.0),
            (1.0 + mant.to(tl.float32) * (1.0 / 8.0)) * tl.exp2((exp - 7).to(tl.float32)),
        )
        return tl.where(sign == 1, -val, val).to(tl.bfloat16)


@triton.jit
def _store_fp32_as_fp8(ptr, x, mask, HAS_NATIVE_FP8: tl.constexpr):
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
    CACHE_LOC,
    K_CACHE,
    V_CACHE,
    Q_FP8,
    K_SCALE_PTR,
    V_SCALE_PTR,
    stride_qkv,
    eps,
    rope_theta,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    Q_SPLIT: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    SCALED: tl.constexpr,
    HAS_NATIVE_FP8: tl.constexpr,
    FP8_MAX: tl.constexpr = FP8_E4M3_MAX,
):
    """QK-norm and RoPE on the q and k heads, FP8 q for the attention kernel, and FP8 k and v written to the cache row of the token. Grid (tokens, Q_SPLIT + 1): programs 0..Q_SPLIT-1 each take an equal share of the q heads and the last program takes the k and v heads."""
    token = tl.program_id(0)
    part = tl.program_id(1)
    cols = tl.arange(0, D)
    row = QKV + token * stride_qkv

    cos = 0.0
    sin = 0.0
    if HAS_ROPE:
        pos = tl.load(POS + token).to(tl.float32)
        inv_freq = tl.exp2((cols // 2).to(tl.float32) * (-2.0 / D) * tl.log2(rope_theta))
        cos = tl.cos(pos * inv_freq)[None, :]
        sin = tl.sin(pos * inv_freq)[None, :]

    if part < Q_SPLIT:
        q_heads = part * (NUM_Q_HEADS // Q_SPLIT) + tl.arange(0, NUM_Q_HEADS // Q_SPLIT)
        q = _norm_rope(row, q_heads, cols, eps, cos, sin, HAS_ROPE, D)
        q = tl.minimum(tl.maximum(q, -FP8_MAX), FP8_MAX)
        q_dst = token * (NUM_Q_HEADS * D) + q_heads[:, None] * D + cols[None, :]
        _store_fp32_as_fp8(Q_FP8 + q_dst, q, mask=None, HAS_NATIVE_FP8=HAS_NATIVE_FP8)
    else:
        kv_heads = tl.arange(0, NUM_KV_HEADS)
        loc = tl.load(CACHE_LOC + token).to(tl.int64)
        kv_dst = loc * (NUM_KV_HEADS * D) + kv_heads[:, None] * D + cols[None, :]

        k = _norm_rope(row + NUM_Q_HEADS * D, kv_heads, cols, eps, cos, sin, HAS_ROPE, D)
        if SCALED:
            k = k / tl.load(K_SCALE_PTR)
        k = tl.minimum(tl.maximum(k, -FP8_MAX), FP8_MAX)
        if loc >= 0:
            _store_fp32_as_fp8(K_CACHE + kv_dst, k, mask=None, HAS_NATIVE_FP8=HAS_NATIVE_FP8)

        v = tl.load(row + (NUM_Q_HEADS + NUM_KV_HEADS) * D + kv_heads[:, None] * D + cols[None, :]).to(tl.float32)
        if SCALED:
            v = v / tl.load(V_SCALE_PTR)
        v = tl.minimum(tl.maximum(v, -FP8_MAX), FP8_MAX)
        if loc >= 0:
            _store_fp32_as_fp8(V_CACHE + kv_dst, v, mask=None, HAS_NATIVE_FP8=HAS_NATIVE_FP8)


@triton.jit
def _flash_decode_stage1_kernel(
    Q_PTR,
    K_CACHE,
    V_CACHE,
    PAGE_TABLE,
    CACHE_SEQLENS,
    PARTIAL_OUT,
    PARTIAL_LSE,
    K_SCALE_PTR,
    V_SCALE_PTR,
    stride_pt_b,
    stride_po_b,
    stride_po_h,
    stride_po_s,
    stride_po_r,
    stride_pl_b,
    stride_pl_h,
    stride_pl_s,
    scale_log2,
    L: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    M_TILE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    WINDOW: tl.constexpr,
    SCALED: tl.constexpr,
    HAS_NATIVE_FP8: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    b = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)

    seq_len = tl.load(CACHE_SEQLENS + b).to(tl.int32)

    if WINDOW > 0:
        start_k = tl.maximum(0, seq_len - L - (WINDOW - 1))
        start_tile = start_k // BLOCK_N
    else:
        start_tile = 0
    end_tile = tl.cdiv(seq_len, BLOCK_N)
    total_tiles = tl.maximum(0, end_tile - start_tile)
    tiles_per_split = tl.cdiv(total_tiles, NUM_SPLITS)
    my_start_tile = start_tile + split_id * tiles_per_split
    my_end_tile = tl.minimum(end_tile, my_start_tile + tiles_per_split)

    rows = tl.arange(0, M_TILE)
    l_idx = rows // 8
    g_idx = rows % 8
    q_head = kv_head * 8 + g_idx
    valid_q = rows < (L * 8)
    q_pos = seq_len - L + l_idx
    cols = tl.arange(0, D)

    if my_start_tile >= my_end_tile:
        lse_ptr = PARTIAL_LSE + b * stride_pl_b + kv_head * stride_pl_h + split_id * stride_pl_s + rows
        tl.store(lse_ptr, -float("inf"), mask=valid_q)
        out_ptr = PARTIAL_OUT + b * stride_po_b + kv_head * stride_po_h + split_id * stride_po_s + rows[:, None] * stride_po_r + cols[None, :]
        tl.store(out_ptr, 0.0, mask=valid_q[:, None])
        return

    q_offset = (b * L + l_idx) * (NUM_Q_HEADS * D) + q_head * D
    q_tile = _load_fp8_as_bf16(Q_PTR + q_offset[:, None] + cols[None, :], mask=valid_q[:, None], HAS_NATIVE_FP8=HAS_NATIVE_FP8)

    if SCALED:
        k_scale = tl.load(K_SCALE_PTR).to(tl.float32)
        v_scale = tl.load(V_SCALE_PTR).to(tl.float32)
        row_scale = scale_log2 * k_scale
    else:
        row_scale = scale_log2

    m_i = tl.full([M_TILE], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([M_TILE], dtype=tl.float32)
    acc = tl.zeros([M_TILE, D], dtype=tl.float32)

    for tile_idx in range(my_start_tile, my_end_tile):
        k_pos = tile_idx * BLOCK_N + tl.arange(0, BLOCK_N)
        if PAGE_SIZE == 1:
            phys_slot = tl.load(PAGE_TABLE + b * stride_pt_b + k_pos, mask=k_pos < seq_len, other=0).to(tl.int64)
        else:
            block_id = tl.load(PAGE_TABLE + b * stride_pt_b + tile_idx, mask=tile_idx * BLOCK_N < seq_len, other=0).to(tl.int64)
            phys_slot = block_id * PAGE_SIZE + (k_pos % PAGE_SIZE).to(tl.int64)

        k_off = (phys_slot[:, None] * NUM_KV_HEADS + kv_head) * D + cols[None, :]
        v_off = (phys_slot[:, None] * NUM_KV_HEADS + kv_head) * D + cols[None, :]
        k_mask = k_pos < seq_len
        k_tile = _load_fp8_as_bf16(K_CACHE + k_off, mask=k_mask[:, None], HAS_NATIVE_FP8=HAS_NATIVE_FP8)
        v_tile = _load_fp8_as_bf16(V_CACHE + v_off, mask=k_mask[:, None], HAS_NATIVE_FP8=HAS_NATIVE_FP8)

        qk = tl.dot(q_tile, tl.trans(k_tile))
        qk = qk * row_scale

        mask = valid_q[:, None] & (k_pos[None, :] <= q_pos[:, None]) & (k_pos[None, :] >= 0)
        if WINDOW > 0:
            mask = mask & (k_pos[None, :] >= (q_pos[:, None] - (WINDOW - 1)))

        qk = tl.where(mask, qk, -float("inf"))
        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        m_new_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_new_safe)
        p = tl.exp2(qk - m_new_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_tile)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    if SCALED:
        acc = acc * (inv_l[:, None] * v_scale)
    else:
        acc = acc * inv_l[:, None]
    lse = tl.where(l_i > 0.0, m_i + tl.log2(l_i), -float("inf"))

    lse_ptr = PARTIAL_LSE + b * stride_pl_b + kv_head * stride_pl_h + split_id * stride_pl_s + rows
    tl.store(lse_ptr, lse, mask=valid_q)
    out_ptr = PARTIAL_OUT + b * stride_po_b + kv_head * stride_po_h + split_id * stride_po_s + rows[:, None] * stride_po_r + cols[None, :]
    tl.store(out_ptr, acc, mask=valid_q[:, None])


@triton.jit
def _flash_decode_merge_norm_gate_kernel(
    PARTIAL_OUT,
    PARTIAL_LSE,
    QKV,
    OUT,
    stride_po_b,
    stride_po_h,
    stride_po_s,
    stride_po_r,
    stride_pl_b,
    stride_pl_h,
    stride_pl_s,
    stride_qkv,
    gate_offset,
    eps,
    L: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    token_idx = tl.program_id(0)
    head_id = tl.program_id(1)

    b = token_idx // L
    l_idx = token_idx % L
    kv_head = head_id // 8
    g_idx = head_id % 8
    r = l_idx * 8 + g_idx

    s_offs = tl.arange(0, NUM_SPLITS)
    d_offs = tl.arange(0, D)

    lse_ptr = PARTIAL_LSE + b * stride_pl_b + kv_head * stride_pl_h + s_offs * stride_pl_s + r
    lse = tl.load(lse_ptr)

    m_max = tl.max(lse, axis=0)
    m_max_safe = tl.where(m_max == -float("inf"), 0.0, m_max)
    w = tl.exp2(lse - m_max_safe)
    w_sum = tl.sum(w, axis=0)

    po_ptr = PARTIAL_OUT + b * stride_po_b + kv_head * stride_po_h + s_offs[:, None] * stride_po_s + r * stride_po_r + d_offs[None, :]
    p_out = tl.load(po_ptr)

    o = tl.sum(p_out * w[:, None], axis=0) / tl.where(w_sum > 0.0, w_sum, 1.0)
    o = o.to(tl.bfloat16).to(tl.float32)

    var = tl.sum(o * o, axis=0) / D
    rstd = tl.math.rsqrt(var + eps)
    normed = o * rstd

    gate_ptr = QKV + token_idx * stride_qkv + gate_offset + head_id * D + d_offs
    gate = tl.load(gate_ptr).to(tl.float32)
    sig = tl.sigmoid(gate)

    res = (normed * sig).to(tl.bfloat16)

    out_ptr = OUT + token_idx * (NUM_Q_HEADS * D) + head_id * D + d_offs
    tl.store(out_ptr, res)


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
    token = tl.program_id(0)
    head_id = tl.program_id(1)
    cols = tl.arange(0, D)

    out_idx = token * (NUM_Q_HEADS * D) + head_id * D + cols
    x = tl.load(OUT + out_idx).to(tl.float32)

    var = tl.sum(x * x, axis=0) / D
    rstd = tl.math.rsqrt(var + eps)
    x_norm = x * rstd

    gate_idx = token * stride_qkv + gate_offset + head_id * D + cols
    gate = tl.load(QKV + gate_idx).to(tl.float32)

    sig = tl.sigmoid(gate)
    y = x_norm * sig

    tl.store(Y + out_idx, y.to(tl.bfloat16))


@triton.jit
def _route_and_norm_kernel(
    X_PTR,
    NORM_W_PTR,
    BIAS_PTR,
    Y_PTR,
    TOPK_WEIGHTS_PTR,
    TOPK_IDS_PTR,
    LOCAL_IDS_PTR,
    LOCAL_START_PTR,
    stride_x_m,
    stride_y_m,
    stride_w_m,
    stride_id_m,
    eps,
    lo_scale,
    ROUTER_MULTIPLIER: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    LOCAL_EXPERTS: tl.constexpr,
    TOPK: tl.constexpr,
    D: tl.constexpr,
    PDL: tl.constexpr = False,
):
    """Both consumers of one row of the pooler_router GEMM output, in one launch. Program (t, 0) writes the RMS-normed pooler columns of token t; program (t, 1) picks the top-8 experts from the router columns."""
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    token_id = tl.program_id(0)
    x_row = X_PTR + token_id * stride_x_m

    if tl.program_id(1) == 0:
        offs = tl.arange(0, D)
        w = tl.load(NORM_W_PTR + offs).to(tl.float32)
        if PDL:
            tl.extra.cuda.gdc_wait()
        x = tl.load(x_row + offs).to(tl.float32)
        var = tl.sum(x * x, axis=0) / D
        rstd = tl.math.rsqrt(var + eps)
        tl.store(Y_PTR + token_id * stride_y_m + offs, (x * rstd * w).to(tl.bfloat16))
    else:
        expert_offs = tl.arange(0, NUM_EXPERTS)
        bias = tl.load(BIAS_PTR + expert_offs)
        if PDL:
            tl.extra.cuda.gdc_wait()
        hi = tl.load(x_row + D + expert_offs).to(tl.float32)
        lo = tl.load(x_row + D + NUM_EXPERTS + expert_offs).to(tl.float32)
        scores = tl.sigmoid((hi + lo * lo_scale) * ROUTER_MULTIPLIER)
        scores_for_topk = scores + bias

        selected_mask = tl.zeros([NUM_EXPERTS], dtype=tl.int1)
        topk_ids = tl.zeros([TOPK], dtype=tl.int32)
        topk_scores = tl.zeros([TOPK], dtype=tl.float32)

        for k in tl.static_range(TOPK):
            masked_scores = tl.where(selected_mask, -float("inf"), scores_for_topk)
            max_idx = tl.argmax(masked_scores, axis=0)
            is_max = expert_offs == max_idx
            selected_mask = selected_mask | is_max
            score_val = tl.sum(tl.where(is_max, scores, 0.0), axis=0)

            topk_ids = tl.where(tl.arange(0, TOPK) == k, max_idx.to(tl.int32), topk_ids)
            topk_scores = tl.where(tl.arange(0, TOPK) == k, score_val, topk_scores)

        norm_weights = topk_scores / (tl.sum(topk_scores, axis=0) + 1e-15)

        local_start = tl.load(LOCAL_START_PTR).to(tl.int32)
        local_rel = (topk_ids - local_start) & (NUM_EXPERTS - 1)
        local_ids = tl.where(local_rel < LOCAL_EXPERTS, local_rel, -1)

        offs_k = tl.arange(0, TOPK)
        tl.store(TOPK_WEIGHTS_PTR + token_id * stride_w_m + offs_k, norm_weights)
        tl.store(TOPK_IDS_PTR + token_id * stride_id_m + offs_k, topk_ids)
        tl.store(LOCAL_IDS_PTR + token_id * stride_id_m + offs_k, local_ids)


@triton.jit
def _post_expert_norm_weighted_sum_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    ids_ptr,
    TOPK: tl.constexpr,
    H: tl.constexpr,
    eps,
    BLOCK_H: tl.constexpr,
    PDL: tl.constexpr = False,
):
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    tok = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    if PDL:
        tl.extra.cuda.gdc_wait()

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
            base = (tok * TOPK + k) * H
            x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            y = (x * w).to(tl.bfloat16).to(tl.float32)
            var = tl.sum(y * y, axis=0) / H
            y = y * tl.rsqrt(var + eps)
            s = tl.load(s_ptr + tok * TOPK + k).to(tl.float32)
            acc += y * s

    tl.store(out_ptr + tok * H + offs, acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _align_local_ids_kernel(
    local_ids_ptr,
    sorted_ptr,
    expert_ptr,
    num_post_ptr,
    n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MAX_BLOCKS_PER_EXPERT: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_N)
    in_range = offs < n
    local = tl.load(local_ids_ptr + offs, mask=in_range, other=-1)
    ok = in_range & (local >= 0)

    block_start = 0
    bo = tl.arange(0, MAX_BLOCKS_PER_EXPERT)
    pad_offs = tl.arange(0, 64)

    for e in range(32):
        hit = ok & (local == e)
        cnt = tl.sum(hit.to(tl.int32), axis=0)
        if cnt > 0:
            rank = tl.cumsum(hit.to(tl.int32), axis=0) - 1
            nb = (cnt + BLOCK_M - 1) // BLOCK_M
            tl.store(sorted_ptr + block_start * BLOCK_M + rank, offs, mask=hit)
            rem = cnt - (nb - 1) * BLOCK_M
            tl.store(
                sorted_ptr + (block_start + nb - 1) * BLOCK_M + pad_offs,
                n,
                mask=(pad_offs >= rem) & (pad_offs < BLOCK_M),
            )
            tl.store(expert_ptr + block_start + bo, e, mask=bo < nb)
            block_start += nb

    tl.store(num_post_ptr, block_start * BLOCK_M)


@triton.jit
def _norm_residual_kernel(
    BRANCH_PTR,
    STREAM_PTR,
    OUT_PTR,
    NEW_STREAM_PTR,
    POST_W_PTR,
    PRE_W_PTR,
    ALPHA_PTR,
    BETA_PTR,
    num_tokens,
    stride_branch,
    post_eps,
    pre_eps,
    H: tl.constexpr,
    BRANCH_COLS: tl.constexpr,
    POST_WEIGHTED: tl.constexpr,
    ROWS: tl.constexpr,
    PDL: tl.constexpr = False,
):
    """Post-norm, gated residual add and pre-norm of one layer boundary, for ROWS rows per program.

    Per row: branch is the BF16 sublayer output, of which only the first BRANCH_COLS columns are stored and the rest are zero. With POST_WEIGHTED it is multiplied by POST_W_PTR and rounded to BF16, then it is divided by its RMS over H columns and rounded to BF16. new_stream = alpha * stream + beta * that, in FP32. OUT is new_stream divided by its RMS times PRE_W_PTR, rounded to BF16. The per-column vectors are loaded once and used for every row.
    """
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.arange(0, H)
    in_branch = offs < BRANCH_COLS
    alpha = tl.load(ALPHA_PTR + offs)
    beta = tl.load(BETA_PTR + offs)
    pre_w = tl.load(PRE_W_PTR + offs).to(tl.float32)
    if POST_WEIGHTED:
        post_w = tl.load(POST_W_PTR + offs, mask=in_branch, other=0.0).to(tl.float32)
    if PDL:
        tl.extra.cuda.gdc_wait()

    for r in tl.static_range(ROWS):
        row = tl.program_id(0) * ROWS + r
        live = row < num_tokens

        post_in = tl.load(BRANCH_PTR + row * stride_branch + offs, mask=in_branch & live, other=0.0).to(tl.float32)
        if POST_WEIGHTED:
            post_in = (post_in * post_w).to(tl.bfloat16).to(tl.float32)
        post_rstd = tl.rsqrt(tl.sum(post_in * post_in, axis=0) / H + post_eps)
        normed_branch = (post_in * post_rstd).to(tl.bfloat16).to(tl.float32)

        stream = tl.load(STREAM_PTR + row * H + offs, mask=live, other=0.0)
        new_stream = alpha * stream + beta * normed_branch
        tl.store(NEW_STREAM_PTR + row * H + offs, new_stream, mask=live)

        pre_rstd = tl.rsqrt(tl.sum(new_stream * new_stream, axis=0) / H + pre_eps)
        tl.store(OUT_PTR + row * H + offs, (new_stream * pre_rstd * pre_w).to(tl.bfloat16), mask=live)


# Triton weight-streaming experts, from muse_moe_w4a16/submission.py (its Triton path), adapted to take the layer's local expert ids and to reuse the layer's post-expert norm kernel.
MOE_D = tl.constexpr(D_EXPERT)
MOE_TOPK = tl.constexpr(TOP_K)
MOE_NLOCAL = tl.constexpr(LOCAL_EXPERTS)
MOE_GROUP = tl.constexpr(16)

# Tile configs, first row whose max_rows >= (tokens * TOP_K / N_EXPERTS) wins, i.e. the mean routes per local expert.
# bm: rows of routes per tile.
# bn1 / bn2: output columns per program for the gate/up GEMM (gate and up each get bn1) and the down GEMM.
# warps / stages: num_warps and num_stages for both GEMMs.
# bk: weights per row consumed by one loop step of the GEMMs, 128 or 256.
MOE_CONFIGS = (
    dict(max_rows=0.3, bm=16, bn1=32, bn2=32, warps=2, stages=4, bk=128),
    dict(max_rows=1.1, bm=16, bn1=64, bn2=64, warps=4, stages=4, bk=128),
    dict(max_rows=4.5, bm=16, bn1=128, bn2=128, warps=4, stages=3, bk=128),
    dict(max_rows=8.5, bm=32, bn1=128, bn2=128, warps=4, stages=3, bk=128),
    dict(max_rows=48.0, bm=64, bn1=128, bn2=128, warps=8, stages=3, bk=128),
    dict(max_rows=float("inf"), bm=128, bn1=128, bn2=128, warps=8, stages=2, bk=128),
)


def _moe_config(tokens: int):
    rows = tokens * TOP_K / N_EXPERTS
    for cfg in MOE_CONFIGS:
        if rows <= cfg["max_rows"]:
            return cfg
    return MOE_CONFIGS[-1]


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
def _align_kernel(ids_ptr, sorted_ptr, bexp_ptr, nblk_ptr, n, BM: tl.constexpr, BLOCK: tl.constexpr):
    """One program per local expert.
    Input: local_ids [n], each route's local expert 0..31 or -1.
    Output: sorted_ptr, the route indices grouped by expert in BM-row blocks padded with n; bexp_ptr, the expert of each block; nblk_ptr[0], the number of blocks."""
    e = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    bins = tl.arange(0, 64)
    counts = tl.zeros([64], tl.int32)
    for c0 in range(0, n, BLOCK):
        idx = c0 + offs
        m = idx < n
        loc = tl.load(ids_ptr + idx, mask=m, other=-1)
        ok = m & (loc >= 0) & (loc < MOE_NLOCAL)
        counts += tl.histogram(tl.where(ok, loc, MOE_NLOCAL), 64)
    blocks = tl.where(bins < MOE_NLOCAL, (counts + BM - 1) // BM, 0)
    first = tl.cumsum(blocks, 0) - blocks
    mine = bins == e
    my_cnt = tl.sum(tl.where(mine, counts, 0))
    my_nb = tl.sum(tl.where(mine, blocks, 0))
    my_first = tl.sum(tl.where(mine, first, 0))

    seen = 0
    for c0 in range(0, n, BLOCK):
        idx = c0 + offs
        m = idx < n
        loc = tl.load(ids_ptr + idx, mask=m, other=-1)
        hit = m & (loc == e)
        hit_i = hit.to(tl.int32)
        rank = seen + tl.cumsum(hit_i, 0) - 1
        tl.store(sorted_ptr + my_first * BM + rank, idx, mask=hit)
        seen += tl.sum(hit_i)

    pad = tl.arange(0, BM)
    tail = (my_first + my_nb - 1) * BM
    tl.store(sorted_ptr + tail + pad, n, mask=(my_nb > 0) & (pad >= my_cnt - (my_nb - 1) * BM))
    for b0 in range(0, my_nb, 64):
        bi = b0 + bins
        tl.store(bexp_ptr + my_first + bi, e, mask=bi < my_nb)
    if e == 0:
        tl.store(nblk_ptr, tl.sum(blocks))


@triton.jit(do_not_specialize=["n"])
def _moe_gemm_kernel(a_ptr, w_ptr, s_ptr, gs_ptr, sorted_ptr, bexp_ptr, nblk_ptr, out_ptr, n,
                     SWIGLU: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Grouped GEMM over the routes of one BM-row block, for the expert that block belongs to.
    SWIGLU=True: a_ptr is the normed pooler output [tokens, 4096], the weights are w13 (gate rows then up rows), out is silu(gate) * up as bf16 [n, 4096].
    SWIGLU=False: a_ptr is that intermediate [n, 4096], the weights are w2, out is bf16 [n, 4096].
    Program (pn, b) computes output columns [pn * BN, (pn + 1) * BN) of block b, and does nothing when b is past the number of blocks.
    The weights are the left operand of the matrix multiply (rows = output columns) and the BM activation rows the right operand, so the dequantized weight tile feeds the tensor cores without a transpose."""
    pn = tl.program_id(0)
    b = tl.program_id(1)
    if b < tl.load(nblk_ptr):
        e = tl.load(bexp_ptr + b)
        rows = tl.load(sorted_ptr + b * BM + tl.arange(0, BM))
        valid = rows < n
        if SWIGLU:
            a_rows = rows // MOE_TOPK
            n_w = 2 * MOE_D
        else:
            a_rows = rows
            n_w = MOE_D
        n0 = pn * BN + tl.arange(0, BN)
        wcol = tl.arange(0, BK // 4)
        g = tl.arange(0, BK // 16)
        # Column w of plane j holds weight 16 * (w // 4) + 4 * j + w % 4 of the BK-weight block.
        acol = 16 * (wcol // 4) + wcol % 4
        a_ptrs = a_ptr + a_rows[None, :] * MOE_D + acol[:, None]
        e64 = e.to(tl.int64)
        w_ptrs = w_ptr + e64 * (n_w * (MOE_D // 4)) + n0[:, None] * (MOE_D // 4) + wcol[None, :]
        s_ptrs = s_ptr + e64 * ((MOE_D // MOE_GROUP) * n_w) + n0[:, None] + g[None, :] * n_w
        acc = tl.zeros((BN, BM), tl.float32)
        if SWIGLU:
            acc_up = tl.zeros((BN, BM), tl.float32)
        for k0 in range(0, MOE_D, BK):
            a0 = tl.load(a_ptrs + k0, mask=valid[None, :], other=0.0)
            a1 = tl.load(a_ptrs + k0 + 4, mask=valid[None, :], other=0.0)
            a2 = tl.load(a_ptrs + k0 + 8, mask=valid[None, :], other=0.0)
            a3 = tl.load(a_ptrs + k0 + 12, mask=valid[None, :], other=0.0)
            p0, p1, p2, p3 = _dequant_tile(w_ptrs + k0 // 4, s_ptrs + (k0 // MOE_GROUP) * n_w, BN, BK)
            acc = tl.dot(p0, a0, acc)
            acc = tl.dot(p1, a1, acc)
            acc = tl.dot(p2, a2, acc)
            acc = tl.dot(p3, a3, acc)
            if SWIGLU:
                p0, p1, p2, p3 = _dequant_tile(w_ptrs + (MOE_D * (MOE_D // 4) + k0 // 4), s_ptrs + (MOE_D + (k0 // MOE_GROUP) * n_w), BN, BK)
                acc_up = tl.dot(p0, a0, acc_up)
                acc_up = tl.dot(p1, a1, acc_up)
                acc_up = tl.dot(p2, a2, acc_up)
                acc_up = tl.dot(p3, a3, acc_up)
        scale = tl.load(gs_ptr + e) * TILE_SCALE
        out_ptrs = out_ptr + rows[None, :] * MOE_D + n0[:, None]
        if SWIGLU:
            gate = acc * scale
            up = acc_up * scale
            res = gate / (1.0 + tl.exp(-gate)) * up
        else:
            res = acc * scale
        tl.store(out_ptrs, res.to(tl.bfloat16), mask=valid[None, :])


def _repack_words(packed: torch.Tensor) -> torch.Tensor:
    """uint8 [R, K/2] with weight 2i in the low nibble of byte i, to int16 [R, K/4] in the word layout described at LAYOUT."""
    rows = packed.shape[0]
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(rows, -1, 4, 4).to(torch.int32)
    word = torch.zeros((rows, codes.shape[1], 4), dtype=torch.int32, device=packed.device)
    for j in range(4):
        for bit, field in enumerate(_FIELDS):
            word |= ((codes[:, :, j, :] >> bit) & 1) << LAYOUT[j][field]
    word = word.reshape(rows, -1)
    return torch.stack(((word & 255).to(torch.uint8), (word >> 8).to(torch.uint8)), dim=-1).reshape(rows, -1).view(torch.int16)


def _moe_bank(codes, scales, gs, device):
    """Repacks the 32 local experts of one weight: codes uint8 [32, R, K/2] (indexable per expert) to int16 words [32, R, K/4], scales to uint8 [32, K/16, R] so the row dimension is contiguous, and the global scales to FP32 [32]."""
    rows, half_k = codes[0].shape
    w = torch.empty((LOCAL_EXPERTS, rows, half_k // 2), dtype=torch.int16, device=device)
    s = torch.empty((LOCAL_EXPERTS, half_k // 8, rows), dtype=torch.uint8, device=device)
    for e in range(LOCAL_EXPERTS):
        w[e] = _repack_words(codes[e].to(device))
        s[e] = scales[e].to(device).view(torch.uint8).t()
    return w, s, gs[:LOCAL_EXPERTS].to(device=device, dtype=torch.float32).clone()


def _triton_moe_state(weights, device):
    """The repacked w13 and w2 banks of the Triton experts: the cand_moe_v6.py layout with USE_TRITON_MOE_ALL_T, else the layout of the experts that run above MARLIN_MAX_TOKENS."""
    repack = _moe_bank_v6 if USE_TRITON_MOE_ALL_T else _moe_bank
    w13, s13, gs13 = repack(weights["w13"], weights["w13_sf"], weights["w13_gs"], device)
    w2, s2, gs2 = repack(weights["w2"], weights["w2_sf"], weights["w2_gs"], device)
    bank = {"w13": w13, "s13": s13, "gs13": gs13, "w2": w2, "s2": s2, "gs2": gs2}
    if USE_TRITON_MOE_ALL_T:
        bank["part"] = torch.empty(_MOE_PART_CAP, dtype=torch.float32, device=device)
        bank["cnt"] = torch.zeros(_MOE_CNT_CAP, dtype=torch.int32, device=device)
    return bank


def _align_sizes(tokens: int, bm: int):
    """Upper bounds, from the token count and tile height alone, on the number of BM-row blocks the align kernel can emit and on the length of its sorted-id array."""
    n = tokens * TOP_K
    blocks = min(n, LOCAL_EXPERTS) + n // bm
    return blocks, blocks * bm


def _triton_experts(x: torch.Tensor, topk_weights: torch.Tensor, local_ids: torch.Tensor, state: dict) -> torch.Tensor:
    """The moe_experts seam on the Triton path: align the routes by expert, gate/up GEMM with SiLU, down GEMM, then the layer's post-expert norm and weighted sum. Same inputs and output as moe_experts."""
    bank = state["triton_moe"]
    tokens = x.shape[0]
    n = tokens * TOP_K
    cfg = _moe_config(tokens)
    bm = cfg["bm"]
    max_blocks, padded = _align_sizes(tokens, bm)
    int32 = dict(dtype=torch.int32, device=x.device)
    sorted_ids, block_experts, n_blocks = torch.empty(padded, **int32), torch.empty(max_blocks, **int32), torch.empty(1, **int32)
    inter = torch.empty((n, D_EXPERT), dtype=x.dtype, device=x.device)
    y = torch.empty((n, D_EXPERT), dtype=x.dtype, device=x.device)
    _align_kernel[(LOCAL_EXPERTS,)](local_ids, sorted_ids, block_experts, n_blocks, n, BM=bm,
                                    BLOCK=min(4096, max(128, triton.next_power_of_2(n))), num_warps=4)
    _moe_gemm_kernel[(D_EXPERT // cfg["bn1"], max_blocks)](
        x, bank["w13"], bank["s13"], bank["gs13"], sorted_ids, block_experts, n_blocks,
        inter, n, SWIGLU=True, BM=bm, BN=cfg["bn1"], BK=cfg["bk"], num_warps=cfg["warps"], num_stages=cfg["stages"])
    _moe_gemm_kernel[(D_EXPERT // cfg["bn2"], max_blocks)](
        inter, bank["w2"], bank["s2"], bank["gs2"], sorted_ids, block_experts, n_blocks,
        y, n, SWIGLU=False, BM=bm, BN=cfg["bn2"], BK=cfg["bk"], num_warps=cfg["warps"], num_stages=cfg["stages"])
    expert_output = torch.empty((tokens, D_EXPERT), dtype=x.dtype, device=x.device)
    _post_expert_norm_weighted_sum_kernel[(tokens,)](
        y,
        state["post_expert_w"],
        topk_weights,
        expert_output,
        local_ids,
        TOPK=TOP_K,
        H=D_EXPERT,
        eps=POST_NORM_EPS,
        BLOCK_H=D_EXPERT,
        num_warps=8,
        num_stages=2,
    )
    return expert_output


# Triton-only experts, from muse_moe_w4a16/cand_moe_v8a.py (the cand_moe_v6.py kernels with the new CONFIGS table and REG_CAP; its PDL option is left out because it is off there): split-K slices of the K loop, a scale layout in the order a tensor-core thread reads it, and the hidden states reordered into the order the gate/up GEMM reads them. Local ids as input, and the layer's post-expert norm after the GEMMs.
# The weights use their own repack (_moe_bank_v6), so they are not shared with the experts above.
# Limits on the split-K scratch: floats of partial sums and int32 arrival counters.
_MOE_PART_CAP = 1 << 26
_MOE_CNT_CAP = 1 << 15
# A GEMM config is (bn, warps, stages, bk, split): output columns per program, num_warps, num_stages, weights per row consumed by one loop step (128 or 256), and the number of K slices (1 means no split).
# A plan has bm (rows of routes per tile), g1 (config of the gate/up GEMM) and g2 (config of the down GEMM). The plan for a token count is the first row whose max_rows >= tokens * TOP_K / N_EXPERTS, i.e. the mean routes per local expert.
# REG_CAP maps (swiglu, bm, gemm config) to a limit on registers per thread. The limit raises the number of resident programs per SM when the compiler would otherwise use more registers than the shared memory allows to fill.
REG_CAP = {
    (True, 32, (128, 4, 3, 128, 1)): 168,
    (False, 16, (128, 4, 3, 256, 1)): 168,
    (False, 16, (128, 4, 3, 256, 2)): 168,
    (False, 16, (128, 4, 3, 256, 4)): 168,
}
MOE4_CONFIGS = (
    dict(max_rows=0.25, bm=16, g1=(64, 4, 3, 256, 2), g2=(64, 4, 3, 256, 2)),
    dict(max_rows=0.5, bm=16, g1=(64, 4, 3, 256, 2), g2=(128, 4, 3, 256, 4)),
    dict(max_rows=1.0, bm=16, g1=(64, 4, 3, 256, 2), g2=(128, 4, 3, 256, 2)),
    dict(max_rows=4.0, bm=16, g1=(128, 4, 3, 256, 1), g2=(128, 4, 3, 256, 1)),
    dict(max_rows=8.5, bm=16, g1=(128, 4, 3, 256, 1), g2=(128, 4, 3, 256, 1)),
    dict(max_rows=48.0, bm=64, g1=(128, 8, 3, 128, 1), g2=(128, 8, 3, 128, 1)),
    dict(max_rows=float("inf"), bm=128, g1=(128, 8, 2, 128, 1), g2=(128, 8, 2, 128, 1)),
)


def _moe4_plan(tokens: int):
    rows = tokens * TOP_K / N_EXPERTS
    for cfg in MOE4_CONFIGS:
        if rows <= cfg["max_rows"]:
            return cfg
    return MOE4_CONFIGS[-1]


# E4M3 scale byte to bf16 for a non-negative scale: shifting the byte left by 4 puts its exponent at bf16 bits 10-7 and its mantissa at bits 6-4, which is scale * 2^-120 (denormal for small bytes).
# Two fmas by 2^119 and 2^120 then give scale * 2^119, so the weight tile comes out as weight * 2^-7, which the epilogue undoes together with the global scale.
# $0 and $1 are two bf16x2 outputs, $2 holds four scale bytes; byte 2i goes to the low half of output i and byte 2i + 1 to its high half.
SCALE_ASM_V6 = tl.constexpr("""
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
    """Pointers to the scale bytes [2 * BN, BK / 32] of output rows [pn * BN, (pn + 1) * BN) and weights [k0, k0 + BK), for a matrix of n_w rows that starts at s_base (see _repack_scales for the order)."""
    offs = tl.multiple_of(pn * (16 * BN) + (k0 // 256) * (16 * n_w) + (k0 % 256) // 32, BK // 32)
    return s_base + offs + tl.arange(0, 2 * BN)[:, None] * 8 + tl.arange(0, BK // 32)[None, :]


@triton.jit
def _dequant_planes(q, sc, BN: tl.constexpr, BK: tl.constexpr):
    """Dequantizes the weight words q [BN, BK / 4] with the scale bytes sc [2 * BN, BK / 32] into 4 planes, each bf16 [BN, BK / 4] and equal to weight * 2^-7.
    Plane j column w is weight 64 * (w // 16) + 16 * (w % 8 // 2) + 4 * j + 2 * (w % 16 // 8) + w % 2 of the BK-weight block."""
    sc = tl.reshape(sc, (BN // 16, 8, 4, BK // 128, 2, 2))
    x = tl.inline_asm_elementwise(SCALE_ASM_V6, "=r,=r,r", [sc], tl.bfloat16, is_pure=True, pack=4)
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
def _perm(k):
    """Position, in the order the GEMMs read activations, of the activation with index k.
    Inside each block of 64 activations, index 16c + 4j + 2hh + e is stored at 16j + 8hh + 2c + e, so the 16 activations that plane j pairs with one block of 16 weight words are 16 consecutive elements."""
    b = k % 64
    return k - b + 16 * (b % 16 // 4) + 8 * (b % 4 // 2) + 2 * (b // 16) + b % 2


@triton.jit
def _align_expert(ids_ptr, sorted_ptr, bexp_ptr, nblk_ptr, n, local_start, e,
                  BM: tl.constexpr, BLOCK: tl.constexpr):
    """Align for local expert e.
    Input: topk_ids [n] global expert ids.
    Output: sorted_ptr, the route indices grouped by expert in BM-row blocks padded with n; bexp_ptr, the expert of each block; nblk_ptr[0], the number of blocks."""
    offs = tl.arange(0, BLOCK)
    bins = tl.arange(0, 64)
    counts = tl.zeros([64], tl.int32)
    for c0 in range(0, n, BLOCK):
        idx = c0 + offs
        m = idx < n
        loc = tl.load(ids_ptr + idx, mask=m, other=-1) - local_start
        ok = m & (loc >= 0) & (loc < MOE_NLOCAL)
        counts += tl.histogram(tl.where(ok, loc, MOE_NLOCAL), 64)
    blocks = tl.where(bins < MOE_NLOCAL, (counts + BM - 1) // BM, 0)
    first = tl.cumsum(blocks, 0) - blocks
    mine = bins == e
    my_cnt = tl.sum(tl.where(mine, counts, 0))
    my_nb = tl.sum(tl.where(mine, blocks, 0))
    my_first = tl.sum(tl.where(mine, first, 0))

    seen = 0
    for c0 in range(0, n, BLOCK):
        idx = c0 + offs
        m = idx < n
        loc = tl.load(ids_ptr + idx, mask=m, other=-1) - local_start
        hit = m & (loc == e)
        hit_i = hit.to(tl.int32)
        rank = seen + tl.cumsum(hit_i, 0) - 1
        tl.store(sorted_ptr + my_first * BM + rank, idx, mask=hit)
        seen += tl.sum(hit_i)

    pad = tl.arange(0, BM)
    tail = (my_first + my_nb - 1) * BM
    tl.store(sorted_ptr + tail + pad, n, mask=(my_nb > 0) & (pad >= my_cnt - (my_nb - 1) * BM))
    for b0 in range(0, my_nb, 64):
        bi = b0 + bins
        tl.store(bexp_ptr + my_first + bi, e, mask=bi < my_nb)
    if e == 0:
        tl.store(nblk_ptr, tl.sum(blocks))


@triton.jit(do_not_specialize=["n", "local_start"])
def _align_perm_kernel(ids_ptr, x_ptr, xp_ptr, sorted_ptr, bexp_ptr, nblk_ptr, n, local_start,
                  BM: tl.constexpr, BLOCK: tl.constexpr, PDL: tl.constexpr = False):
    """Programs 0 to LOCAL_EXPERTS - 1 each align one local expert (see _align_expert).
    Program LOCAL_EXPERTS + t writes row t of the hidden states x_ptr to xp_ptr in the activation order of _perm."""
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0)
    if pid < MOE_NLOCAL:
        _align_expert(ids_ptr, sorted_ptr, bexp_ptr, nblk_ptr, n, local_start, pid, BM, BLOCK)
    else:
        row = (pid - MOE_NLOCAL).to(tl.int64)
        col = tl.arange(0, MOE_D)
        tl.store(xp_ptr + row * MOE_D + _perm(col), tl.load(x_ptr + row * MOE_D + col))



@triton.jit
def _store_result(acc, acc_up, scale, out_ptrs, valid, SWIGLU: tl.constexpr):
    """Scales the finished sums by the global scale and stores them as bf16, skipping padding rows.
    SWIGLU=True stores silu(gate) * up from the sums acc (gate) and acc_up (up).
    SWIGLU=False stores acc and ignores acc_up."""
    if SWIGLU:
        gate = acc * scale
        up = acc_up * scale
        res = gate / (1.0 + tl.exp(-gate)) * up
    else:
        res = acc * scale
    tl.store(out_ptrs, res.to(tl.bfloat16), mask=valid[None, :])


@triton.jit(do_not_specialize=["n"])
def _moe_split_gemm_kernel(a_ptr, w_ptr, s_ptr, gs_ptr, sorted_ptr, bexp_ptr, nblk_ptr, out_ptr, part_ptr, cnt_ptr, n,
                     SWIGLU: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr, PDL: tl.constexpr = False):
    """Grouped GEMM over the routes of one BM-row block, for the expert that block belongs to.
    SWIGLU=True: a_ptr is the hidden states [bs, H] in the order of _perm, the weights are w13 (gate rows then up rows), out is silu(gate) * up as bf16 [n, I] in the order of _perm.
    SWIGLU=False: a_ptr is that intermediate [n, I], the weights are w2, out is bf16 [n, H] in the original order.
    Program (pn, ks, b) computes output columns [pn * BN, (pn + 1) * BN) of block b over the K slice ks of SPLIT equal slices, and does nothing when b is past the number of blocks.
    The weights are the left operand of the matrix multiply (rows = output columns) and the BM activation rows the right operand, so the dequantized weight tile feeds the tensor cores without a transpose.
    With SPLIT > 1 every program writes its fp32 partial sums to part_ptr and counts itself in cnt_ptr; the last program of a tile adds the partials in slice order, stores the result and sets the counter back to zero."""
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    pn = tl.program_id(0)
    ks = tl.program_id(1)
    b = tl.program_id(2)
    # These three loads are independent of each other and stay inside the buffers for every b in the grid; e and rows are only used when b is a real block.
    n_blocks = tl.load(nblk_ptr)
    e = tl.load(bexp_ptr + b)
    rows = tl.load(sorted_ptr + b * BM + tl.arange(0, BM))
    if b < n_blocks:
        scale = tl.load(gs_ptr + e) * TILE_SCALE
        valid = rows < n
        if SWIGLU:
            a_rows = rows // MOE_TOPK
            n_w = 2 * MOE_D
        else:
            a_rows = rows
            n_w = MOE_D
        n0 = pn * BN + tl.arange(0, BN)
        wcol = tl.arange(0, BK // 4)
        # Column w of plane j holds weight 64 * (w // 16) + 16 * (w % 8 // 2) + 4 * j + 2 * (w % 16 // 8) + w % 2 of the BK-weight block, whose activation is stored at 64 * (w // 16) + 16 * j + w % 16 (see _perm).
        acol = tl.multiple_of(tl.max_contiguous(64 * (wcol // 16) + wcol % 16, 16), 16)
        a_ptrs = a_ptr + a_rows[None, :] * MOE_D + acol[:, None]
        e64 = e.to(tl.int64)
        w_ptrs = w_ptr + e64 * (n_w * (MOE_D // 4)) + n0[:, None] * (MOE_D // 4) + wcol[None, :]
        s_base = s_ptr + e64 * ((MOE_D // MOE_GROUP) * n_w)
        KC = MOE_D // SPLIT
        if SPLIT == 1:
            k_begin = 0
        else:
            k_begin = ks * KC
        acc = tl.zeros((BN, BM), tl.float32)
        if SWIGLU:
            acc_up = tl.zeros((BN, BM), tl.float32)
        for kk in range(0, KC, BK):
            k0 = k_begin + kk
            a0 = tl.load(a_ptrs + k0, mask=valid[None, :], other=0.0)
            a1 = tl.load(a_ptrs + k0 + 16, mask=valid[None, :], other=0.0)
            a2 = tl.load(a_ptrs + k0 + 32, mask=valid[None, :], other=0.0)
            a3 = tl.load(a_ptrs + k0 + 48, mask=valid[None, :], other=0.0)
            q = tl.load(w_ptrs + k0 // 4)
            sc = tl.load(_scale_ptrs(s_base, pn, k0, n_w, BN, BK))
            acc = _dequant_dot(acc, q, sc, a0, a1, a2, a3, BN, BK)
            if SWIGLU:
                qu = tl.load(w_ptrs + (MOE_D * (MOE_D // 4) + k0 // 4))
                scu = tl.load(_scale_ptrs(s_base + 16 * MOE_D, pn, k0, n_w, BN, BK))
                acc_up = _dequant_dot(acc_up, qu, scu, a0, a1, a2, a3, BN, BK)
        if SWIGLU:
            out_ptrs = out_ptr + rows[None, :] * MOE_D + _perm(n0)[:, None]
        else:
            out_ptrs = out_ptr + rows[None, :] * MOE_D + n0[:, None]
        if SPLIT == 1:
            if SWIGLU:
                _store_result(acc, acc_up, scale, out_ptrs, valid, SWIGLU)
            else:
                _store_result(acc, acc, scale, out_ptrs, valid, SWIGLU)
        else:
            tile_id = b * (MOE_D // BN) + pn
            tile = tl.arange(0, BN)[:, None] * BM + tl.arange(0, BM)[None, :]
            if SWIGLU:
                slot = 2 * BN * BM
            else:
                slot = BN * BM
            base = (tile_id.to(tl.int64) * SPLIT + ks) * slot
            tl.store(part_ptr + base + tile, acc, cache_modifier=".cg")
            if SWIGLU:
                tl.store(part_ptr + base + BN * BM + tile, acc_up, cache_modifier=".cg")
            arrived = tl.atomic_add(cnt_ptr + tile_id, 1, sem="acq_rel")
            if arrived == SPLIT - 1:
                first = tile_id.to(tl.int64) * SPLIT * slot
                total = tl.zeros((BN, BM), tl.float32)
                for s in tl.static_range(SPLIT):
                    total += tl.load(part_ptr + first + s * slot + tile, cache_modifier=".cg")
                if SWIGLU:
                    total_up = tl.zeros((BN, BM), tl.float32)
                    for s in tl.static_range(SPLIT):
                        total_up += tl.load(part_ptr + first + s * slot + BN * BM + tile, cache_modifier=".cg")
                    _store_result(total, total_up, scale, out_ptrs, valid, SWIGLU)
                else:
                    _store_result(total, total, scale, out_ptrs, valid, SWIGLU)
                tl.atomic_xchg(cnt_ptr + tile_id, 0)



def _repack_words_v6(packed: torch.Tensor) -> torch.Tensor:
    """uint8 [R, K/2] with weight 2i in the low nibble of byte i, to int16 [R, K/4] in the word layout described at LAYOUT."""
    rows = packed.shape[0]
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(rows, -1, 4, 4).to(torch.int32)
    word = torch.zeros((rows, codes.shape[1], 4), dtype=torch.int32, device=packed.device)
    for j in range(4):
        for bit, field in enumerate(_FIELDS):
            word |= ((codes[:, :, j, :] >> bit) & 1) << LAYOUT[j][field]
    # Word u of group g goes to column 16 * (g // 4) + 8 * (u // 2) + 2 * (g % 4) + u % 2.
    word = word.reshape(rows, -1, 4, 2, 2).permute(0, 1, 3, 2, 4).reshape(rows, -1)
    return torch.stack(((word & 255).to(torch.uint8), (word >> 8).to(torch.uint8)), dim=-1).reshape(rows, -1).view(torch.int16)


def _repack_scales(scales: torch.Tensor) -> torch.Tensor:
    """uint8 [R, G] (row, group) to a flat uint8 array in the order the GEMM reads it.
    Row n = 16 * B + 8 * rbit + r and group g = 16 * s + 4 * t + c are stored at index ((((s * (R / 16) + B) * 8 + r) * 4 + c) * 4 + t) * 2 + rbit.
    In the tensor-core operand layout the thread with lane = 4 * r + c holds columns 2c, 2c + 1, 2c + 8 and 2c + 9 of every block of 16 word columns in rows r and r + 8 of each block of 16 rows.
    The word layout puts all of those columns in group 4t + c of the block of 4 groups t, so this thread needs the scales of rows r and r + 8 of groups 4t + c, and they are 8 consecutive bytes per block of 16 groups: a single 64-bit shared-memory load."""
    rows, groups = scales.shape
    return scales.reshape(rows // 16, 2, 8, groups // 16, 4, 4).permute(3, 0, 2, 5, 4, 1).reshape(-1)


def _moe_bank_v6(codes, scales, gs, device):
    """Repacks the first LOCAL_EXPERTS experts: weights as int16 words, scales as uint8 in the order of _repack_scales.
    A negative scale is made positive by flipping the sign of the 16 codes it covers, which gives the same weights; block scales from NVFP4 quantization are never negative, so this changes nothing for them.
    A NaN scale byte (0x7F or 0xFF) is not supported."""
    w = torch.empty((LOCAL_EXPERTS, codes[0].shape[0], codes[0].shape[1] // 2), dtype=torch.int16, device=device)
    s = torch.empty((LOCAL_EXPERTS, scales[0].numel()), dtype=torch.uint8, device=device)
    for e in range(LOCAL_EXPERTS):
        sf = scales[e].to(device).view(torch.uint8)
        flip = (sf >> 7).repeat_interleave(8, dim=1) * 0x88
        w[e] = _repack_words_v6(codes[e].to(device) ^ flip)
        s[e] = _repack_scales(sf & 0x7F)
    return w, s, gs[:LOCAL_EXPERTS].to(device=device, dtype=torch.float32).clone()


def _launch_split_gemm(swiglu, a, w, s, gs, out, sorted_ids, block_experts, n_blocks, bank, n, bm, g, max_blocks, pdl):
    bn, warps, stages, bk, split = g
    cap = REG_CAP.get((swiglu, bm, g))
    _moe_split_gemm_kernel[(D_EXPERT // bn, split, max_blocks)](
        a, w, s, gs, sorted_ids, block_experts, n_blocks, out, bank["part"], bank["cnt"], n,
        SWIGLU=swiglu, BM=bm, BN=bn, BK=bk, SPLIT=split, PDL=pdl, launch_pdl=pdl,
        num_warps=warps, num_stages=stages, **({"maxnreg": cap} if cap else {}))


def _triton_experts_v4(x: torch.Tensor, topk_weights: torch.Tensor, local_ids: torch.Tensor, state: dict, aligned=None) -> torch.Tensor:
    """The moe_experts seam on the cand_moe_v8a.py kernels, for any token count. Same inputs and output as moe_experts; x must be contiguous.
    The align launch also writes x in the order the gate/up GEMM reads it (x_perm). The gate/up GEMM writes its output in the order the down GEMM reads it, and the down GEMM writes y in route order, which is what the post-expert norm takes."""
    bank = state["triton_moe"]
    tokens = x.shape[0]
    n = tokens * TOP_K
    plan = _moe4_plan(tokens)
    bm, g1, g2 = plan["bm"], plan["g1"], plan["g2"]
    max_blocks, padded = _align_sizes(tokens, bm)
    inter = torch.empty((n, D_EXPERT), dtype=x.dtype, device=x.device)
    y = torch.empty((n, D_EXPERT), dtype=x.dtype, device=x.device)
    pdl = _pdl_on(tokens)
    if aligned is None:
        int32 = dict(dtype=torch.int32, device=x.device)
        sorted_ids, block_experts, n_blocks = torch.empty(padded, **int32), torch.empty(max_blocks, **int32), torch.empty(1, **int32)
        x_perm = torch.empty((tokens, D_EXPERT), dtype=x.dtype, device=x.device)
        _align_perm_kernel[(LOCAL_EXPERTS + tokens,)](local_ids, x, x_perm, sorted_ids, block_experts, n_blocks, n, 0,
                                                      BM=bm, BLOCK=min(4096, max(128, triton.next_power_of_2(n))), PDL=pdl, launch_pdl=pdl, num_warps=4)
    else:
        x_perm = x
        sorted_ids, block_experts, n_blocks = aligned
    _launch_split_gemm(True, x_perm, bank["w13"], bank["s13"], bank["gs13"], inter, sorted_ids, block_experts, n_blocks, bank, n, bm, g1, max_blocks, pdl)
    _launch_split_gemm(False, inter, bank["w2"], bank["s2"], bank["gs2"], y, sorted_ids, block_experts, n_blocks, bank, n, bm, g2, max_blocks, pdl)
    expert_output = torch.empty((tokens, D_EXPERT), dtype=x.dtype, device=x.device)
    if _small_ok(tokens):
        status = _SMALL_EXT.post_launch(y.data_ptr(), state["post_expert_w"].data_ptr(), topk_weights.data_ptr(), local_ids.data_ptr(), expert_output.data_ptr(),
                                        tokens, POST_NORM_EPS, 1 if pdl else 0, torch.cuda.current_stream().cuda_stream)
        assert status == 0, status
        return expert_output
    _post_expert_norm_weighted_sum_kernel[(tokens,)](
        y,
        state["post_expert_w"],
        topk_weights,
        expert_output,
        local_ids,
        TOPK=TOP_K,
        H=D_EXPERT,
        eps=POST_NORM_EPS,
        BLOCK_H=D_EXPERT,
        PDL=pdl,
        launch_pdl=pdl,
        num_warps=8,
        num_stages=2,
    )
    return expert_output


# Tuned skinny GEMMs, from muse_bf16_proj/submission.py, for the layer's dense weights (the router and its TWO_W mode are left out: the router runs inside the stacked pooler_router GEMM).
# Token counts that get a plan; a call with m tokens uses the plan of the smallest of these that is >= m.
PLAN_TOKENS = (1, 8, 16, 32, 128, 256)
# Kernel modes: DOT puts the activations on the left of tl.dot, SWAP puts the weight tile on the left (which lets Hopper use wgmma), FMA multiplies on CUDA cores.
DOT, SWAP, FMA = 0, 1, 2
_PART_CAP = 8 << 20  # floats of split-K scratch
_CNT_CAP = 8192  # split-K counters
_SMEM_BYTES = 224 * 1024


@triton.jit
def _l2_prefetch(ptrs, nbytes):
    """Asks L2 to fetch nbytes (a multiple of 16) starting at each 16-byte aligned pointer of ptrs. Writes nothing."""
    tl.inline_asm_elementwise("cp.async.bulk.prefetch.L2.global [$1], $2; // $0", "=r,l,r", [ptrs, nbytes + tl.zeros(ptrs.shape, tl.int32)], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit(do_not_specialize=["M", "pf_bytes"])
def _skinny_gemm_kernel(
    x_ptr,  # [M, K] bf16
    w_ptr,  # [N, K] bf16; tile-major [N/BLOCK_N, K/BLOCK_K, BLOCK_N, BLOCK_K] when PACKED
    out_ptr,  # [M, N] bf16
    part_ptr,  # split-K partial tiles, fully overwritten before they are read
    cnt_ptr,  # one int32 per N block, zero between launches
    M,
    N,
    K,
    pf_bytes,  # bytes of its weights that each program asks L2 to fetch while it waits for the previous kernel (a multiple of 16), when PREFETCH
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    MODE: tl.constexpr,
    PACKED: tl.constexpr,
    PDL: tl.constexpr = False,
    PREFETCH: tl.constexpr = False,
):
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_c = tl.arange(0, BLOCK_N)
    offs_n = pid_n * BLOCK_N + offs_c
    iters = K // BLOCK_K
    first_iter = pid_k * iters // SPLIT_K
    offs_k = first_iter * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    if PACKED:
        tile_k = tl.arange(0, BLOCK_K)
        w_ptrs = w_ptr + (pid_n * iters + first_iter) * (BLOCK_N * BLOCK_K) + offs_c[:, None] * BLOCK_K + tile_k[None, :]
        w_step = BLOCK_N * BLOCK_K
    else:
        w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]
        w_step = BLOCK_K
    n_iters = (pid_k + 1) * iters // SPLIT_K - first_iter
    if PREFETCH:
        if PACKED:
            pf_ptrs = w_ptr + (pid_n * iters + first_iter) * (BLOCK_N * BLOCK_K) + offs_c * (n_iters * BLOCK_K)
        else:
            pf_ptrs = w_ptr + offs_n * K + first_iter * BLOCK_K
        _l2_prefetch(pf_ptrs, tl.minimum(n_iters * BLOCK_K * 2, pf_bytes))
    if PDL:
        tl.extra.cuda.gdc_wait()

    if MODE == 2:
        acc3 = tl.zeros((BLOCK_M, BLOCK_N, BLOCK_K), tl.float32)
        for _ in range(n_iters):
            xt = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
            wt = tl.load(w_ptrs, eviction_policy="evict_first").to(tl.float32)
            acc3 += xt[:, None, :] * wt[None, :, :]
            x_ptrs += BLOCK_K
            w_ptrs += w_step
        acc = tl.sum(acc3, axis=2)
    else:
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
            x_ptrs += BLOCK_K
            w_ptrs += w_step
        if MODE == 1:
            acc = tl.trans(acc)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    if SPLIT_K == 1:
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=mask_m[:, None])
    else:
        # Each split writes its tile; the last split to arrive sums the tiles in split order, so the result does not depend on arrival order.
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


# A config is (BLOCK_N, BLOCK_K, SPLIT_K, num_stages, num_warps, mode, packed). SPLIT_K splits the K loop into that many near-equal parts. packed=1 reads a tile-major copy of the weight made in prepare().
# ("mm",) is torch.matmul and ("gemv",) is SGLang's Hopper GEMV for one token; both are the layer's previous paths and stay in the search so that no shape gets slower.
# Seeds the search starts from, best known first. The seeds of "pooler_router" are those of the pooler in muse_bf16_proj.
_SEEDS = {
    "qkv_gate": [(64, 128, 3, 5, 4, SWAP), (64, 128, 4, 4, 4, SWAP), (128, 128, 7, 4, 4, SWAP), (64, 64, 4, 8, 4, SWAP), (128, 64, 7, 6, 8, SWAP),
                 (64, 128, 6, 4, 4, SWAP), (64, 256, 3, 3, 4, SWAP), (32, 256, 3, 4, 4, DOT)],
    "o": [(64, 128, 1, 8, 4, SWAP), (64, 64, 1, 8, 4, SWAP), (64, 256, 1, 5, 4, SWAP), (32, 256, 1, 4, 4, DOT), (128, 128, 1, 5, 8, SWAP),
          (64, 128, 2, 6, 4, SWAP)],
    "pooler_router": [(32, 256, 1, 4, 4, DOT), (64, 128, 2, 6, 4, SWAP), (128, 128, 4, 4, 8, SWAP), (64, 64, 2, 8, 4, SWAP), (64, 128, 4, 4, 4, SWAP),
                      (32, 128, 2, 6, 4, DOT), (64, 256, 2, 3, 4, SWAP), (128, 64, 4, 6, 4, SWAP)],
    "unpooler_slice": [(64, 128, 8, 5, 4, SWAP), (64, 64, 8, 8, 4, SWAP), (128, 128, 16, 4, 4, SWAP), (64, 128, 16, 4, 4, SWAP), (32, 256, 4, 4, 4, DOT),
                       (2, 512, 1, 3, 4, FMA), (4, 256, 1, 4, 4, FMA), (1, 512, 1, 3, 4, FMA), (8, 512, 1, 3, 8, FMA)],
    "unpooler": [(64, 128, 1, 4, 4, SWAP), (32, 256, 1, 4, 4, DOT), (128, 128, 2, 4, 8, SWAP), (64, 64, 1, 8, 4, SWAP), (64, 256, 1, 3, 4, SWAP),
                 (128, 64, 2, 6, 4, SWAP), (64, 128, 2, 4, 4, SWAP)],
}


# With PIN_PLANS the search times only the config pinned here for each (weight, token count), against torch.matmul, instead of climbing from the seeds. The pins are the configs that won most often in H200 searches, whose timings differ by 1 to 3% between the best few, so the choice of one only moves the layer by noise. ("mm",) skips the search: cuBLAS won every time at 128 and 256 tokens.
PIN_PLANS = True
PINNED_PLANS = {
    ("qkv_gate", 1): (64, 128, 3, 5, 4, SWAP, 1), ("qkv_gate", 8): (64, 128, 3, 5, 4, SWAP, 0), ("qkv_gate", 16): (64, 128, 3, 5, 4, SWAP, 1), ("qkv_gate", 32): (64, 128, 3, 5, 4, SWAP, 1),
    ("o", 1): (64, 128, 1, 5, 4, SWAP, 0), ("o", 8): (64, 64, 1, 7, 4, SWAP, 1), ("o", 16): (64, 128, 1, 6, 4, SWAP, 0), ("o", 32): (64, 128, 1, 8, 4, SWAP, 0),
    ("pooler_router", 1): (64, 128, 1, 8, 4, SWAP, 1), ("pooler_router", 8): (64, 64, 1, 8, 4, SWAP, 1), ("pooler_router", 16): (64, 128, 1, 7, 4, SWAP, 1), ("pooler_router", 32): (64, 128, 1, 7, 4, SWAP, 1),
    ("unpooler_slice", 1): (64, 128, 8, 5, 4, SWAP, 0), ("unpooler_slice", 8): (64, 128, 8, 5, 4, SWAP, 0),
    ("unpooler", 16): (64, 128, 1, 5, 4, SWAP, 1), ("unpooler", 32): (64, 128, 1, 5, 4, SWAP, 1),
    ("qkv_gate", 128): ("mm",), ("qkv_gate", 256): ("mm",), ("o", 128): ("mm",), ("o", 256): ("mm",), ("pooler_router", 128): ("mm",), ("pooler_router", 256): ("mm",),
    ("unpooler", 128): ("mm",), ("unpooler", 256): ("mm",),
}


def _plan_tokens(m: int) -> Optional[int]:
    """The smallest PLAN_TOKENS entry >= m, or None when m is above all of them or the plan would waste more than half of its rows (128 and 256 tokens)."""
    for t in PLAN_TOKENS:
        if m <= t:
            return t if t <= 32 or 2 * m > t else None
    return None


def _block_m(tokens: int, mode: int) -> int:
    """Rows of x per program: the FMA mode takes the token count itself, the tl.dot modes at least 16."""
    return tokens if mode == FMA else max(16, tokens)


def _valid(cfg, n: int, k: int, tokens: int) -> bool:
    """Whether cfg can run this shape: tile sizes divide the shape, the scratch buffers are big enough, shared memory and registers are plausible, the grid is neither tiny nor huge, and the last split to arrive does not have to sum more than 64K values."""
    bn, bk, sk, stages, warps, mode, packed = cfg
    bm = _block_m(tokens, mode)
    if min(bn, bk, sk) < 1 or n % bn or k % bk or not 1 <= sk <= k // bk or not 2 <= stages <= 8 or sk * n * bm > _PART_CAP or n // bn > _CNT_CAP:
        return False
    if not 32 <= (n // bn) * sk <= 1100 or sk * bm * bn > 65536:
        return False
    if mode == FMA:
        return tokens <= 8 and not packed and bn <= 16 and 128 <= bk <= 4096 and bm * bn * bk // (32 * warps) <= 64
    if bm < 16 or bn < (64 if mode == SWAP else 16) or bn > 256 or bk < 32 or bk > 1024:
        return False
    return stages * (bn + bm) * bk * 2 <= _SMEM_BYTES


def _neighbors(cfg, n: int, k: int, tokens: int):
    """Configs that differ from cfg in one field, for the hill climb."""
    bn, bk, sk, stages, warps, mode, packed = cfg
    out = [(bn, bk, sk, stages + d, warps, mode, packed) for d in (-2, -1, 1, 2)]
    out += [(bn, bk, sk, stages, 8 if warps == 4 else 4, mode, packed)]
    out += [(bn, bk * 2, sk, stages, warps, mode, packed), (bn, bk // 2, sk, stages, warps, mode, packed)]
    out += [(bn, bk, s, stages, warps, mode, packed) for s in {sk - 1, sk + 1, sk * 2, sk // 2}]
    out += [(bn * 2, bk, sk, stages, warps, mode, packed), (bn // 2, bk, sk, stages, warps, mode, packed)]
    if mode != FMA:
        out += [(bn, bk, sk, stages, warps, 1 - mode, packed), (bn, bk, sk, stages, warps, mode, 1 - packed)]
    return [c for c in dict.fromkeys(out) if c != cfg and _valid(c, n, k, tokens)]


def _big_seeds(n: int, k: int, tokens: int):
    """Seeds for 128 and 256 tokens: one config per (mode, BLOCK_N, BLOCK_K) with about 120 programs."""
    out = []
    for mode in (DOT, SWAP):
        for bn in (64, 128):
            for bk in (64, 128):
                sk = max(1, min(round(120 * bn / n), k // bk // 4, 65536 // (_block_m(tokens, mode) * bn)))
                warps = 4 if bn == 64 else 8
                for stages in (5, 4, 3, 2):
                    cfg = (bn, bk, sk, stages, warps, mode, 0)
                    if _valid(cfg, n, k, tokens):
                        out.append(cfg)
                        break
    return out


def _packed_weight(name: str, w: torch.Tensor, bn: int, bk: int, gemm: dict) -> torch.Tensor:
    """The weight as tile-major [N/bn, K/bk, bn, bk], made on first use and kept in gemm["packed"]."""
    key = (name, bn, bk)
    if key not in gemm["packed"]:
        n, k = w.shape
        gemm["packed"][key] = w.view(n // bn, bn, k // bk, bk).permute(0, 2, 1, 3).contiguous()
    return gemm["packed"][key]


@triton.jit
def _sum_splits_kernel(part_ptr, out_ptr, total, SPLITS: tl.constexpr, BLOCK: tl.constexpr):
    """out[i] = bf16(sum over s of part[s, i]), added in split order."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    acc = tl.zeros((BLOCK,), tl.float32)
    for s in tl.static_range(SPLITS):
        acc += tl.load(part_ptr + s * total + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, acc.to(tl.bfloat16), mask=mask)


def _splitk_run(x: torch.Tensor, w: torch.Tensor, splits: int) -> torch.Tensor:
    """x [m, K] times w [N, K] transposed as one batched cuBLAS GEMM over `splits` slices of K with FP32 output, then the slices added in order. Gives cuBLAS splits * (tiles of one GEMM) CTAs when the shape has too few tiles to fill the GPU."""
    m, k = x.shape
    n = w.shape[0]
    part = torch.bmm(x.view(m, splits, k // splits).permute(1, 0, 2), w.view(n, splits, k // splits).permute(1, 2, 0), out_dtype=torch.float32)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _sum_splits_kernel[(triton.cdiv(m * n, 1024),)](part, out, m * n, SPLITS=splits, BLOCK=1024)
    return out


def _run_cfg(cfg, x: torch.Tensor, name: str, w: torch.Tensor, tokens: int, gemm: dict) -> torch.Tensor:
    """x [m, K] BF16 contiguous times the weight w [N, K] transposed, with the config cfg of the plan size `tokens`. Returns a new BF16 [m, N] tensor."""
    n, k = w.shape
    if cfg[0] == "mb":
        return _mb_run(x, gemm["mb"][(name, cfg[1], cfg[2])], n, cfg[3], _pdl_on(x.shape[0]) and not gemm["tuning"], cfg[4], cfg[5])
    if cfg[0] == "mm":
        return torch.matmul(x, w.t())
    if cfg[0] == "sk":
        return _splitk_run(x, w, cfg[1])
    if cfg[0] == "gemv":
        out = torch.empty((x.shape[0], n), dtype=x.dtype, device=x.device)
        _GEMV_MODULES[(n, k)].run(x, w, out)
        return out
    bn, bk, sk, stages, warps, mode, packed = cfg
    out = torch.empty((x.shape[0], n), dtype=x.dtype, device=x.device)
    pdl = _pdl_on(x.shape[0]) and not gemm["tuning"]
    # Each program prefetches the start of its slice of the weights; the budget is shared by all (n // bn) * sk programs and bn rows each.
    pf_bytes = (GEMM_PREFETCH_BYTES // ((n // bn) * sk * bn)) // 16 * 16 if pdl else 0
    _skinny_gemm_kernel[(n // bn, sk)](
        x, _packed_weight(name, w, bn, bk, gemm) if packed else w, out, gemm["part"], gemm["cnt"], x.shape[0], n, k, pf_bytes,
        BLOCK_M=_block_m(tokens, mode), BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=sk, MODE=mode, PACKED=packed,
        PDL=pdl, PREFETCH=pf_bytes > 0, launch_pdl=pdl,
        num_warps=warps, num_stages=stages,
    )
    return out


def _make_flush(device):
    """Returns (flush, flush_us): a function that evicts the L2 cache, and the microseconds one flush takes inside a CUDA graph."""
    l2_bytes = getattr(torch.cuda.get_device_properties(device), "L2_cache_size", 0) or (64 << 20)
    flush_buf = torch.empty(max(int(l2_bytes * 2.5), 32 << 20) // 4, dtype=torch.int32, device=device)
    flush = lambda: flush_buf.sum()
    return flush, _time_graph(lambda: None, flush)


def _time_graph(fn, flush, reps: int = 8, trials: int = 6) -> float:
    """Microseconds per flush-then-fn pair: `reps` pairs captured in one CUDA graph, replayed `trials` times, best replay."""
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(reps):
            flush()
            fn()
    graph.replay()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(trials):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        best = min(best, start.elapsed_time(end))
    del graph
    return best * 1000.0 / reps


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm().clamp(min=1e-30))


def _climb(evaluate, seeds, neighbors, deadline: float, rounds: int, keep: int) -> Dict[Any, float]:
    """Hill climb: time the seeds, then the neighbors of the `keep` fastest configs, `rounds` times. Stops early once past `deadline` with at least one working config. Returns {config: microseconds}, with inf for configs that failed."""
    seen: Dict[Any, float] = {}

    def run(cfg):
        if cfg not in seen:
            seen[cfg] = evaluate(cfg)

    def done():
        return time.perf_counter() > deadline and any(t < float("inf") for t in seen.values())

    for cfg in seeds:
        if done():
            return seen
        run(cfg)
    for _ in range(rounds):
        best = sorted((c for c, t in seen.items() if t < float("inf")), key=seen.get)[:keep]
        for cfg in best:
            for nb in neighbors(cfg):
                if done():
                    return seen
                run(nb)
    return seen


def _race_mb(gemm: dict, name: str, w: torch.Tensor, tokens: int, x: torch.Tensor, ref: torch.Tensor, tol: float, flush, flush_us: float):
    """Times the GEMV kernel's geometries and ring depths for one weight and token count. Returns (best config, microseconds), or (None, inf) when the weight cannot be packed or no variant is correct."""
    packs = gemm.setdefault("mb_packs", {})
    if name not in packs:
        try:
            packs[name] = _mb_pack_weight(w)
        except Exception as e:
            print(f"[plan] {name}: GEMV packing failed: {type(e).__name__}: {str(e)[:100]}")
            packs[name] = None
    pack = packs[name]
    if pack is None:
        return None, float("inf")
    smem_max = getattr(torch.cuda.get_device_properties(0), "shared_memory_per_block_optin", 99 * 1024)
    best_cfg, best_us = None, float("inf")
    for rt, u in MB_GEOMETRIES:
        if (name, rt, u) not in gemm["mb"]:
            mp = _mb_layout(pack, rt, u)
            if mp is None:
                continue
            gemm["mb"][(name, rt, u)] = mp
        for ns, xg in itertools.product(MB_STAGES, (0, 1)):
            if _mb_smem(rt, u, ns, tokens, xg) > smem_max:
                continue
            cfg = ("mb", rt, u, ns, 0, xg)
            try:
                run = lambda cfg=cfg: _run_cfg(cfg, x, name, w, tokens, gemm)
                err = _rel_l2(run(), ref)
                if not err <= tol:
                    print(f"[plan] {name} m={tokens} {cfg} rejected: rel L2 {err:.2e} > {tol:g}")
                    continue
                us = _time_graph(run, flush) - flush_us
            except Exception as e:
                print(f"[plan] {name} m={tokens} {cfg} failed: {type(e).__name__}: {str(e)[:80]}")
                continue
            if us < best_us:
                best_cfg, best_us = cfg, us
    return best_cfg, best_us


def _plan_group(gemm: dict, name: str, w: torch.Tensor, token_list: List[int], budget_end: float, hard_end: float, shapes_left: int, overruns: List[float], flush, flush_us: float, gen) -> None:
    """Search the configs of every token count in token_list for one weight and record the winners in gemm["plans"][(name, tokens)].
    Each candidate is checked against an FP64 product on random input, which also compiles it, and timed under CUDA graph replay with a cold L2. A Triton config wins only when it beats torch.matmul (and at one token the Hopper GEMV, when built) by MM_MARGIN. A token count whose turn comes after hard_end gets no plan."""
    n, k = w.shape
    w_ref = w.double()
    tol = 5e-3
    failures = [0]
    carried: List[Any] = []
    for tokens in token_list:
        now = time.perf_counter()
        if now > hard_end:
            print(f"[plan] {name} m={tokens}: not searched, past the prepare() deadline")
            continue
        mean_overrun = sum(overruns) / len(overruns) if overruns else 0.0
        deadline = min(now + max((budget_end - now) / shapes_left - mean_overrun, 0.0), hard_end)
        shapes_left -= 1
        x = torch.randn((tokens, k), generator=gen, device="cuda").to(torch.bfloat16)
        ref = x.double() @ w_ref.T

        def evaluate(cfg):
            if not _valid(cfg, n, k, tokens):
                return float("inf")
            run = lambda: _run_cfg(cfg, x, name, w, tokens, gemm)
            try:
                err = _rel_l2(run(), ref)
                if not err <= tol:
                    print(f"[plan] {name} m={tokens} {cfg} rejected: rel L2 {err:.2e} > {tol:g}")
                    return float("inf")
                return _time_graph(run, flush) - flush_us
            except Exception as e:  # for example more shared memory than this GPU has
                failures[0] += 1
                if failures[0] <= 6:
                    print(f"[plan] {name} m={tokens} {cfg} failed: {type(e).__name__}: {str(e)[:80]}")
                return float("inf")

        big = tokens > 32
        pin = PINNED_PLANS.get((name, tokens)) if PIN_PLANS else None
        if pin is not None:
            results = {} if pin == ("mm",) else _climb(evaluate, [pin], lambda c: [], deadline, rounds=0, keep=1)
        else:
            if big:
                seeds = _big_seeds(n, k, tokens)
            else:
                seeds = list(dict.fromkeys(carried + [tuple(c) + (0,) for c in _SEEDS[name]]))
            wide = big or not carried
            results = _climb(evaluate, seeds, lambda c: _neighbors(c, n, k, tokens), deadline, rounds=2 if wide else 1, keep=2 if wide else 1)
        previous = [("mm",)] + ([("gemv",)] if tokens == 1 and (n, k) in _GEMV_MODULES else [])
        if tokens >= SPLITK_MIN_TOKENS:
            for splits in SPLITK_CANDIDATES:
                if k % (splits * 64) == 0 and _rel_l2(_splitk_run(x, w, splits), ref) <= tol:
                    previous.append(("sk", splits))
        previous_us = {c: _time_graph(lambda c=c: _run_cfg(c, x, name, w, tokens, gemm), flush) - flush_us for c in previous}
        base = min(previous_us, key=previous_us.get)
        finite = sorted((c for c, t in results.items() if t < float("inf")), key=results.get)
        confirmed = {c: min(results[c], _time_graph(lambda c=c: _run_cfg(c, x, name, w, tokens, gemm), flush, trials=10) - flush_us) for c in finite[:3]}
        best = min(confirmed, key=confirmed.get) if confirmed else None
        if best is None or previous_us[base] < confirmed[best] * MM_MARGIN:
            best = base
        if not big:
            carried = list(finite[:4])
        if tokens <= MB_MAX_TOKENS and _GEMV_EXT is not None and time.perf_counter() < hard_end:
            best_us = previous_us[base] if best == base else confirmed[best]
            mb_cfg, mb_us = _race_mb(gemm, name, w, tokens, x, ref, tol, flush, flush_us)
            if mb_cfg is not None and mb_us * MM_MARGIN < best_us:
                print(f"[plan] {name} m={tokens}: GEMV {mb_cfg} {mb_us:.1f}us beats {best} {best_us:.1f}us")
                gemm.setdefault("fallback", {})[(name, tokens)] = best
                best = mb_cfg
            elif mb_cfg is not None:
                print(f"[plan] {name} m={tokens}: GEMV {mb_cfg} {mb_us:.1f}us does not beat {best} {best_us:.1f}us")
        gemm["plans"][(name, tokens)] = best
        top = " ".join(f"{c}={t:.1f}" for c, t in list(confirmed.items())[:3])
        print(f"[plan] {name} m={tokens}: {best} | us " + " ".join(f"{c}={t:.1f}" for c, t in previous_us.items()) + f" {top} | tried {len(results)}")
        overruns.append(max(time.perf_counter() - deadline, 0.0))
    used = {(c[1], c[2]) for (nm, _), c in gemm["plans"].items() if nm == name and len(c) > 6 and c[6]}
    gemm["packed"] = {key: p for key, p in gemm["packed"].items() if key[0] != name or key[1:] in used}
    used_mb = {(c[1], c[2]) for (nm, _), c in gemm["plans"].items() if nm == name and c[0] == "mb"}
    gemm["mb"] = {key: p for key, p in gemm["mb"].items() if key[0] != name or key[1:] in used_mb}


def _gemm_state(dense: dict, device, prepare_start: float, budget_s: float) -> dict:
    """Builds the split-K scratch and searches a config for every (weight, token count) the layer runs: gemm["plans"] maps (name, plan tokens) to a config. A weight or token count without a plan runs the layer's previous GEMM. prepare_start is time.perf_counter() at the start of prepare(); the search uses at most budget_s seconds and never runs past prepare_start + PREPARE_DEADLINE_S."""
    gemm: Dict[str, Any] = {"plans": {}, "packed": {}, "mb": {}, "tuning": True}  # "tuning" keeps the search runs free of PDL and prefetch, which only help inside a chain of kernels
    gemm["part"] = torch.empty(_PART_CAP, dtype=torch.float32, device=device)
    gemm["cnt"] = torch.zeros(_CNT_CAP, dtype=torch.int32, device=device)
    # The unpooler runs its 1024-row slice up to 8 tokens and all rows above that.
    groups = [("qkv_gate", [8, 1, 16, 32, 128, 256]), ("o", [8, 1, 16, 32, 128, 256]), ("pooler_router", [8, 1, 16, 32, 128, 256]),
              ("unpooler_slice", [8, 1]), ("unpooler", [16, 32, 128, 256])]
    try:
        flush, flush_us = _make_flush(device)
        start = time.perf_counter()
        gen = torch.Generator(device=device).manual_seed(1234)
        shapes_left = sum(len(tokens) for _, tokens in groups)
        overruns: List[float] = []
        for name, token_list in groups:
            try:
                _plan_group(gemm, name, dense[name], token_list, min(start + budget_s, prepare_start + PREPARE_DEADLINE_S),
                            prepare_start + PREPARE_DEADLINE_S, shapes_left, overruns, flush, flush_us, gen)
            except Exception as e:  # a failed search leaves the plans found so far; the rest of this weight runs the previous GEMM
                print(f"[plan] {name} search stopped: {type(e).__name__}: {str(e)[:120]}")
            shapes_left -= len(token_list)
        print(f"[plan] planning took {time.perf_counter() - start:.0f}s, flush-only {flush_us:.1f}us per replay, {len(gemm['packed'])} packed weights kept")
    except Exception as e:  # any planning failure leaves the previous GEMM for every shape
        print(f"[plan] planning failed, using the previous GEMM everywhere: {type(e).__name__}: {str(e)[:200]}")
        gemm["plans"].clear()
        gemm["packed"].clear()
    gemm["tuning"] = False
    return gemm


def _marlin_bank(weights):
    if prepare_moe_nvfp4_layer_for_marlin is None:
        return None
    device = weights["w13"].device
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"].contiguous(),
        w2_weight=weights["w2"].contiguous(),
        w13_weight_scale=weights["w13_sf"].contiguous(),
        w2_weight_scale=weights["w2_sf"].contiguous(),
        w13_weight_scale_2=weights["w13_gs"].contiguous(),
        w2_weight_scale_2=weights["w2_gs"].contiguous(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    return {
        "w13": layer.w13_weight.data,
        "w13_s": layer.w13_weight_scale.data,
        "w13_gs": layer.w13_weight_scale_2.data,
        "w2": layer.w2_weight.data,
        "w2_s": layer.w2_weight_scale.data,
        "w2_gs": layer.w2_weight_scale_2.data,
        "size_n": layer.intermediate_size_per_partition,
        "workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
    }


def _stage(name: str, t0: float) -> None:
    """Prints the seconds since t0 (the start of prepare()) after the GPU work of a prepare() stage has finished, for the judge log."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"[prep] {name} {time.perf_counter() - t0:.1f}s", flush=True)


def prepare(weights: Weights):
    t0 = time.perf_counter()
    device = weights["qkv_gate"].device
    if _ATTN_EXT is not None:
        _attn_cuda_workspace(device)
    router = weights["router"]
    p_len = weights["pooler"].shape[0]
    cat_pooler_router = torch.empty((p_len + 512, 8192), dtype=torch.bfloat16, device=device)
    cat_pooler_router[:p_len] = weights["pooler"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    # The low part of the router is about 2^-9 times its high part. Multiplying it by 2^shift (exact in BF16) puts its exponents in the same range as the pooler's, which the GEMV's weight codec needs; the routing kernels multiply the low logit by 2^-shift.
    lo_shift = 0
    if _GEMV_EXT is not None:
        e_hi = torch.frexp(hi.float().abs()[hi != 0]).exponent.float().median()
        e_lo = torch.frexp(lo.float().abs()[lo != 0]).exponent.float().median()
        lo_shift = int(round(float(e_hi - e_lo)))
    cat_pooler_router[p_len:p_len + 256] = hi
    cat_pooler_router[p_len + 256:] = (lo.float() * 2.0 ** lo_shift).to(torch.bfloat16)
    del hi, lo

    unpooler = weights["unpooler"].contiguous()
    unpooler_slice = unpooler[:UNPOOL_SLICE]
    _stage("pooler_router stack", t0)

    has_sglang = FusedPostNormResidualPreNorm is not None
    if has_sglang:
        pre_ffn = _norm(MuseSpark1xRMSNorm, weights["pre_ffn_norm"], HIDDEN, RMS_EPS)
        next_pre_attn = _norm(MuseSpark1xRMSNorm, weights["next_pre_attn_norm"], HIDDEN, RMS_EPS)
        post_attn = _norm(MuseSpark1xRMSNorm, None, HIDDEN, POST_NORM_EPS, is_post_norm=True,
                          post_norm_gain_center_type="one", residual_id=1)
        post_ffn = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_ffn_norm"], HIDDEN, POST_NORM_EPS,
                         is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
        post_expert = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_expert_norm"], D_EXPERT, POST_NORM_EPS,
                            is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
        attn_boundary = FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn)
        ffn_boundary = FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn)
        post_expert_w = post_expert._get_effective_weight().detach().to(torch.bfloat16)
        post_ffn_w = post_ffn._get_effective_weight().detach().to(torch.bfloat16)
        next_pre_attn_w = next_pre_attn._get_effective_weight().detach().to(torch.bfloat16)
        modules = (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert)
    else:
        attn_boundary = None
        ffn_boundary = None
        post_expert_w = (1.0 + weights["post_expert_norm"].float()).to(torch.bfloat16)
        post_ffn_w = (1.0 + weights["post_ffn_norm"].float()).to(torch.bfloat16)
        next_pre_attn_w = (1.0 + weights["next_pre_attn_norm"].float()).to(torch.bfloat16)
        modules = ()

    _stage("norm modules", t0)

    w_attn = weights["attn_residual_gate"].float() / 0.3
    beta_attn = torch.sigmoid(w_attn)
    alpha_attn = torch.sqrt(torch.clamp(torch.sigmoid(-w_attn) * (1.0 + beta_attn), min=1e-3))

    w_ffn = weights["ffn_residual_gate"].float() / 0.3
    beta_ffn = torch.sigmoid(w_ffn)
    alpha_ffn = torch.sqrt(torch.clamp(torch.sigmoid(-w_ffn) * (1.0 + beta_ffn), min=1e-3))

    attn_workspaces = {}
    small_counter = torch.zeros(1, dtype=torch.int32, device=device)

    use_marlin = not USE_TRITON_MOE_ALL_T
    marlin_mod = None
    if use_marlin and _jit_moe_wna16_marlin_module is not None:
        try:
            marlin_mod = _jit_moe_wna16_marlin_module(torch.bfloat16, False, False)
        except Exception:
            marlin_mod = None
    _stage("marlin jit module", t0)

    act_mod = None
    if use_marlin and activation_module is not None:
        try:
            act_mod = activation_module(torch.bfloat16)
        except Exception:
            act_mod = None
    _stage("activation jit module", t0)

    if torch.cuda.is_available():
        sms = torch.cuda.get_device_properties(device).multi_processor_count
    else:
        sms = 132

    c_tmp = torch.empty(sms * 4 * 64 * 256, dtype=torch.float32, device=device)
    a_tmp = torch.empty(0, dtype=torch.bfloat16, device=device)
    empty_i32 = torch.empty(0, dtype=torch.int32, device=device)
    empty_bf16 = torch.empty(0, dtype=torch.bfloat16, device=device)
    sorted_ids_buf = torch.empty(4096 * 64, dtype=torch.int32, device=device)
    block_experts_buf = torch.empty(4096, dtype=torch.int32, device=device)
    n_padded = torch.empty(1, dtype=torch.int32, device=device)

    # Each hopper GEMV is built with nvcc, about 20 s. With the skinny GEMMs on, torch.matmul and the tuned Triton configs cover one token, so the GEMVs are built only for the switch-off comparison.
    gemv_modules = {}
    if not USE_SKINNY_GEMM and HAS_NATIVE_FP8 and _jit_hopper_bf16_gemv_module is not None:
        for n, k in ((2304, 8192), (8192, 1024), (4608, 8192), (1024, 4096)):
            try:
                gemv_modules[(n, k)] = _jit_hopper_bf16_gemv_module(n, k)
            except Exception:
                pass
    _GEMV_MODULES.update(gemv_modules)
    _stage("hopper gemv modules", t0)

    triton_moe = _triton_moe_state(weights, device) if USE_TRITON_MOE or USE_TRITON_MOE_ALL_T else None
    _stage("triton moe repack", t0)
    dense = {
        "qkv_gate": weights["qkv_gate"].contiguous(),
        "o": weights["o"].contiguous(),
        "pooler_router": cat_pooler_router,
        "unpooler_slice": unpooler_slice,
        "unpooler": unpooler,
    }
    bank = _marlin_bank(weights) if use_marlin else None
    _stage("marlin repack", t0)
    gemm = _gemm_state(dense, device, t0, GEMM_TUNE_BUDGET_S if use_marlin else GEMM_TUNE_BUDGET_NO_MARLIN_S) if USE_SKINNY_GEMM else None
    _stage("skinny gemm search", t0)

    state = {
        "dense": dense,
        "gemm": gemm,
        "triton_moe": triton_moe,
        "raw_weights": weights,
        "router_bias": weights["router_bias"].float().contiguous(),
        "attn_boundary": attn_boundary,
        "ffn_boundary": ffn_boundary,
        "pre_expert_norm_w": (1.0 + weights["pre_expert_norm"].float()).to(torch.bfloat16).contiguous(),
        "pre_ffn_w": (1.0 + weights["pre_ffn_norm"].float()).to(torch.bfloat16).contiguous(),
        "post_expert_w": post_expert_w,
        "post_ffn_w": post_ffn_w,
        "next_pre_attn_w": next_pre_attn_w,
        "alpha_attn": alpha_attn.contiguous(),
        "beta_attn": beta_attn.contiguous(),
        "alpha_ffn": alpha_ffn.contiguous(),
        "beta_ffn": beta_ffn.contiguous(),
        "bank": bank,
        "attn_workspaces": attn_workspaces,
        "small_counter": small_counter,
        "lo_scale": 2.0 ** -lo_shift,
        "_modules": modules,
        "marlin_mod": marlin_mod,
        "act_mod": act_mod,
        "c_tmp": c_tmp,
        "a_tmp": a_tmp,
        "empty_i32": empty_i32,
        "empty_bf16": empty_bf16,
        "sorted_ids_buf": sorted_ids_buf,
        "block_experts_buf": block_experts_buf,
        "n_padded": n_padded,
        "gemv_modules": gemv_modules,
    }
    _stage("pre f1", t0)
    if USE_TRITON_MOE_ALL_T and triton_moe is not None:
        _prepare_moe(state, weights, device)
    if MOE_PDL_RACE:
        try:
            _race_moe_pdl(state, device)
        except Exception as e:
            print(f"[moe-pdl] failed: {type(e).__name__}: {str(e)[:300]}")
    if MB_CHAIN_RACE:
        try:
            _race_mb_chain(state, device)
        except Exception as e:
            print(f"[chain] failed: {type(e).__name__}: {str(e)[:300]}")
    if state["gemm"] is not None:
        try:
            _verify_mb(state, device)
        except Exception as e:
            print(f"[mb-check] failed: {type(e).__name__}: {str(e)[:300]}")
        state["gemm"].pop("mb_packs", None)
    if DIAG_GEMV:
        try:
            _diag_gemv(state, device)
        except Exception as e:
            print(f"[gemv] diagnostic failed: {type(e).__name__}: {str(e)[:300]}")
    if DIAG:
        try:
            _diag(state, device)
        except Exception as e:
            print(f"[diag] failed: {type(e).__name__}: {str(e)[:300]}")
    _stage("prepare done", t0)
    return state


def moe_experts(x: torch.Tensor, topk_weights: torch.Tensor, local_ids: torch.Tensor, state: dict, aligned=None) -> torch.Tensor:
    """Seam: this GPU's routed experts, with the post-expert norm and the routing weights applied and summed per token.

    Input: x [T, 4096] BF16 contiguous (the normed pooler output); topk_weights [T, 8] FP32 (the renormalized routing weights); local_ids [T, 8] INT32, the local expert index 0..31 for each of a token's 8 choices or -1 when the choice lives on another GPU. All three are read only.
    Output: a new BF16 [T, 4096] tensor, sum over k of topk_weights[t, k] * postnorm(expert_{local_ids[t, k]}(x[t])), zero for tokens with no local choice.
    Scratch: may write the buffers in state (sorted_ids_buf, block_experts_buf, n_padded, c_tmp, a_tmp, bank["workspace"]) and allocate temporaries. Nothing else is written.
    Above MARLIN_MAX_TOKENS tokens with USE_TRITON_MOE the Triton experts run instead of Marlin and write nothing in state. With USE_TRITON_MOE_ALL_T the cand_moe_v8a.py experts run at every token count and write only the scratch in state["triton_moe"].
    """
    path = state.get("moe_route", {}).get(_f1_bucket(x.shape[0]))
    if path == "cu8":
        return _moe8_run(x, topk_weights, local_ids, state["cu8"])
    if path is not None:
        return _f1_run(x, topk_weights, local_ids, state["f1"], path)
    if USE_TRITON_MOE_ALL_T:
        return _triton_experts_v4(x, topk_weights, local_ids, state, aligned)
    if state["triton_moe"] is not None and x.shape[0] > MARLIN_MAX_TOKENS:
        return _triton_experts(x, topk_weights, local_ids, state)
    bank = state["bank"]
    marlin_mod = state.get("marlin_mod")
    if bank is not None and marlin_mod is not None:
        num_tokens, size_k = x.shape
        size_n = bank["size_n"]
        gemm1_n = 2 * size_n
        n = num_tokens * TOP_K

        for block_size_m in BLOCK_SIZE_M_CANDIDATES:
            if n / N_EXPERTS / block_size_m < 0.9:
                break

        if num_tokens <= 512:
            sorted_ids = state["sorted_ids_buf"]
            block_experts = state["block_experts_buf"]
            n_padded = state["n_padded"]
            BLOCK_N = max(128, triton.next_power_of_2(n))
            MAX_BLOCKS_PER_EXPERT = max(16, triton.next_power_of_2(triton.cdiv(n, block_size_m)))
            _align_local_ids_kernel[(1,)](
                local_ids,
                sorted_ids,
                block_experts,
                n_padded,
                n,
                BLOCK_M=block_size_m,
                BLOCK_N=BLOCK_N,
                MAX_BLOCKS_PER_EXPERT=MAX_BLOCKS_PER_EXPERT,
                num_warps=4 if BLOCK_N <= 512 else 8,
            )
        else:
            sorted_ids, block_experts, n_padded = moe_align_block_size(
                local_ids, block_size_m, LOCAL_EXPERTS, True
            )

        cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
        cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
        cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
        cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)

        act_mod = state.get("act_mod")
        ws = bank["workspace"]
        a_tmp = state["a_tmp"]
        c_tmp = state["c_tmp"]
        empty_i32 = state["empty_i32"]
        empty_bf16 = state["empty_bf16"]
        b_q_type_id = scalar_types.float4_e2m1f.id if scalar_types is not None else 562949953495298

        num_groups1 = bank["w13_s"].size(1)
        group_size1 = size_k // num_groups1 if num_groups1 > 1 else -1

        marlin_mod.moe_wna16_marlin_gemm(
            x,
            cache1,
            bank["w13"],
            empty_bf16,
            bank["w13_s"],
            bank["w13_gs"],
            empty_bf16,
            empty_i32,
            empty_i32,
            ws,
            sorted_ids,
            block_experts,
            n_padded,
            topk_weights,
            a_tmp,
            c_tmp,
            block_size_m,
            TOP_K,
            False,
            False,
            b_q_type_id,
            num_tokens,
            gemm1_n,
            size_k,
            False,
            False,
            True,
            False,
            num_groups1,
            group_size1,
            False,
            True,
            False,
        )

        if act_mod is not None:
            act_mod.run_activation_filtered(
                cache1.view(-1, gemm1_n), cache2, local_ids.view(-1), 1, "silu"
            )
        else:
            silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)

        num_groups2 = bank["w2_s"].size(1)
        group_size2 = size_n // num_groups2 if num_groups2 > 1 else -1

        marlin_mod.moe_wna16_marlin_gemm(
            cache2,
            cache3,
            bank["w2"],
            empty_bf16,
            bank["w2_s"],
            bank["w2_gs"],
            empty_bf16,
            empty_i32,
            empty_i32,
            ws,
            sorted_ids,
            block_experts,
            n_padded,
            topk_weights,
            a_tmp,
            c_tmp,
            block_size_m,
            1,
            False,
            False,
            b_q_type_id,
            num_tokens * TOP_K,
            size_k,
            size_n,
            False,
            False,
            True,
            False,
            num_groups2,
            group_size2,
            False,
            True,
            False,
        )
        y = cache3.view(num_tokens, TOP_K, size_k)

        expert_output = torch.empty((num_tokens, size_k), device=x.device, dtype=x.dtype)
        _post_expert_norm_weighted_sum_kernel[(num_tokens,)](
            y,
            state["post_expert_w"],
            topk_weights,
            expert_output,
            local_ids,
            TOPK=TOP_K,
            H=size_k,
            eps=POST_NORM_EPS,
            BLOCK_H=size_k,
            num_warps=8,
            num_stages=2,
        )
        return expert_output
    elif bank is not None and moe_wna16_marlin_gemm is not None:
        num_tokens, size_k = x.shape
        size_n = bank["size_n"]
        gemm1_n = 2 * size_n

        for block_size_m in BLOCK_SIZE_M_CANDIDATES:
            if num_tokens * TOP_K / N_EXPERTS / block_size_m < 0.9:
                break

        sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, LOCAL_EXPERTS, True)

        cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
        cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
        cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
        cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)

        common = dict(
            moe_block_size=block_size_m,
            mul_topk_weights=False,
            is_ep=False,
            b_q_type=scalar_types.float4_e2m1f if scalar_types is not None else None,
            is_k_full=True,
            use_atomic_add=False,
            use_fp32_reduce=True,
            is_zp_float=False,
        )
        ws = bank["workspace"]
        cache1 = moe_wna16_marlin_gemm(
            x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
            sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
            size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common,
        )
        silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
        y = moe_wna16_marlin_gemm(
            cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
            sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
            size_m=num_tokens * TOP_K, size_n=size_k, size_k=size_n, **common,
        ).view(num_tokens, TOP_K, size_k)

        expert_output = torch.empty((num_tokens, size_k), device=x.device, dtype=x.dtype)
        _post_expert_norm_weighted_sum_kernel[(num_tokens,)](
            y,
            state["post_expert_w"],
            topk_weights,
            expert_output,
            local_ids,
            TOPK=TOP_K,
            H=size_k,
            eps=POST_NORM_EPS,
            BLOCK_H=size_k,
            num_warps=8,
            num_stages=2,
        )
        return expert_output
    else:
        weights = state["raw_weights"]
        out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        for e in torch.unique(local_ids).tolist():
            if not 0 <= e < min(LOCAL_EXPERTS, len(weights["w13"])):
                continue
            tok, slot = (local_ids == e).nonzero(as_tuple=True)
            w13_dec = dequantize(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e])
            w2_dec = dequantize(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e])
            h = x[tok].float() @ w13_dec.t()
            inter = F.silu(h[:, :D_EXPERT]) * h[:, D_EXPERT:]
            y = inter @ w2_dec.t()
            out.index_add_(0, tok, _post_expert_norm(y, weights["post_expert_norm"]) * topk_weights[tok, slot, None])
        return out.to(x.dtype)


# Attention kernels and the per-shape path table, from muse_attention_decode/cand_attn_v5.py. _attention_dispatch below is its kernel_fn adapted to the layer's attention seam.
ATTN_FP8_MAX = tl.constexpr(448.0)
NEW_TILE = tl.constexpr(16)  # rows of the tile that holds a block's new keys and values: at least q_len, and 16 because that is the smallest tensor-core tile
# ATTN_PDL: the attention plans that ask for programmatic dependent launch use it. Off, every plan launches plainly. Only the sliding q_len 1 plan with batch below 16 asks, on SM90.
ATTN_PDL = False
UNFUSED, FUSED, FA3 = "unfused", "fused", "fa3"


class Plan(NamedTuple):
    min_batch: int  # this row applies from this batch size up, until the next row's min_batch
    path: str  # UNFUSED is the pre-attention kernel, the split-KV kernel and the merge. FUSED folds the pre-attention work into the split-KV kernel. FA3 is the pre-attention kernel, FA3 and the post-attention kernel, and falls back to UNFUSED where sgl_kernel is missing.
    pdl: bool  # lets each kernel start launching while the one before it still runs, and has it wait for that kernel before it reads what it wrote (SM90 only)
    k_asm: bool  # turns FP8 keys into fp16 with integer instructions instead of the hardware convert, which moves that work off the pipe that also runs exp2 (SM90 only, and only where the keys are upcast, which is every q_len 1 tile)
    block_n: int  # keys per tile
    stages: int  # pipeline stages. A tile's keys and values are found through a page-table load, so Triton's pipeline needs more than 4 stages before it lets any tile's loads run during the previous tile's compute: at 3 or 4 stages every loop iteration waits for all loads right after issuing them, at 5 or 6 it overlaps one tile, at 7 or 8 it overlaps two. More stages use more shared memory per CTA.
    target_ctas: int  # the CTA count stage 1 aims for. The GPU runs a wave of 132 SMs times the CTAs that fit on one SM, so a whole number of waves leaves no SM idle at the end.
    max_splits: int  # most splits per (request, kv head). Each split writes a partial output that the merge kernel reads back, and a q_len 8 split writes 64 rows of it.


# The plan of each (sliding layer, q_len above 1) pair: the row with the largest min_batch that is at most the batch size. A wave is 396 CTAs for q_len 1 at block_n 128 with 7 stages (3 per SM), 660 for q_len 1 at block_n 64 with 8 stages (5 per SM), and 528 for q_len 8 at block_n 64 with 8 stages (4 per SM). Sliding layers have about 16 tiles of 128 keys per request, so they aim for no more than one wave.
PLANS = {
    (True, False): [
        Plan(1, UNFUSED, True, False, 128, 7, 256, 192),
        Plan(16, UNFUSED, False, False, 128, 7, 256, 192),
        Plan(32, UNFUSED, False, False, 128, 7, 256, 192),
    ],
    (True, True): [
        Plan(1, UNFUSED, False, False, 64, 8, 256, 192),
        Plan(16, UNFUSED, False, False, 64, 8, 256, 192),
        Plan(32, FUSED, False, False, 64, 8, 256, 192),
    ],
    (False, False): [
        Plan(1, FUSED, False, False, 128, 7, 1188, 128),
        Plan(16, FUSED, False, False, 128, 7, 1188, 192),
        Plan(32, FUSED, False, False, 128, 7, 1188, 192),
    ],
    (False, True): [
        Plan(1, FUSED, False, False, 128, 6, 1024, 128),
        Plan(16, FUSED, False, False, 64, 8, 1024, 128),
        Plan(32, FUSED, False, False, 64, 8, 1024, 128),
    ],
}

MERGE_MANY_PROGRAMS = 1024  # at this many merge programs, each runs on one warp and loads 16 splits at a time, so they all fit on the GPU at once

# Settings for blocks of more than one query token (q_len 8): warps per CTA and a register cap.
VERIFY_NUM_WARPS = 4
VERIFY_MAXNREG = None  # a cap on registers per thread, which lets more CTAs share an SM; None leaves it to the compiler

# QK_FP8 (SM90 only) multiplies the FP8 query tile by the FP8 key tile directly instead of upcasting the keys to fp16 first. It applies to the 64-row tiles of q_len 8 only, because Triton upcasts the operands of the 16-row tiles of q_len 1 to fp16 anyway.
QK_FP8 = True


@triton.jit
def _attn_pre_kernel(
    QKV,
    POS,
    CACHE_LOC,
    K_CACHE,
    V_CACHE,
    Q_FP8,
    K_SCALE_PTR,
    V_SCALE_PTR,
    stride_qkv,
    eps,
    rope_theta,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    SCALED: tl.constexpr,
    HAS_NATIVE_FP8: tl.constexpr,
    FP8_MAX: tl.constexpr = ATTN_FP8_MAX,
    PDL: tl.constexpr = False,
):
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    token = tl.program_id(0)
    head_id = tl.program_id(1)
    cols = tl.arange(0, D)

    if head_id < NUM_Q_HEADS:
        q_src = token * stride_qkv + head_id * D + cols
        raw = tl.load(QKV + q_src).to(tl.float32)
        var = tl.sum(raw * raw, axis=0) / D
        rstd = tl.math.rsqrt(var + eps)
        x_norm = raw * rstd
        x_bf = x_norm.to(tl.bfloat16).to(tl.float32)

        if HAS_ROPE:
            pos = tl.load(POS + token).to(tl.float32)
            freq = (cols // 2).to(tl.float32)
            inv_freq = tl.exp2(freq * (-2.0 / D) * tl.log2(rope_theta))
            ang = pos * inv_freq
            cos = tl.cos(ang)
            sin = tl.sin(ang)

            partner_cols = cols ^ 1
            raw_p = tl.load(QKV + token * stride_qkv + head_id * D + partner_cols).to(tl.float32)
            xp_bf = (raw_p * rstd).to(tl.bfloat16).to(tl.float32)

            is_even = (cols % 2 == 0)
            x = tl.where(is_even, x_bf * cos - xp_bf * sin, xp_bf * sin + x_bf * cos)
        else:
            x = x_bf

        x_clamped = tl.minimum(tl.maximum(x, -FP8_MAX), FP8_MAX)
        q_dst = token * (NUM_Q_HEADS * D) + head_id * D + cols
        _store_fp32_as_fp8(Q_FP8 + q_dst, x_clamped, mask=None, HAS_NATIVE_FP8=HAS_NATIVE_FP8)

    elif head_id < NUM_Q_HEADS + NUM_KV_HEADS:
        kv_head = head_id - NUM_Q_HEADS
        k_src = token * stride_qkv + (NUM_Q_HEADS + kv_head) * D + cols
        raw = tl.load(QKV + k_src).to(tl.float32)
        var = tl.sum(raw * raw, axis=0) / D
        rstd = tl.math.rsqrt(var + eps)
        x_norm = raw * rstd
        x_bf = x_norm.to(tl.bfloat16).to(tl.float32)

        if HAS_ROPE:
            pos = tl.load(POS + token).to(tl.float32)
            freq = (cols // 2).to(tl.float32)
            inv_freq = tl.exp2(freq * (-2.0 / D) * tl.log2(rope_theta))
            ang = pos * inv_freq
            cos = tl.cos(ang)
            sin = tl.sin(ang)

            partner_cols = cols ^ 1
            raw_p = tl.load(QKV + token * stride_qkv + (NUM_Q_HEADS + kv_head) * D + partner_cols).to(tl.float32)
            xp_bf = (raw_p * rstd).to(tl.bfloat16).to(tl.float32)

            is_even = (cols % 2 == 0)
            x = tl.where(is_even, x_bf * cos - xp_bf * sin, xp_bf * sin + x_bf * cos)
        else:
            x = x_bf

        if SCALED:
            k_scale = tl.load(K_SCALE_PTR)
            x = x / k_scale

        x_clamped = tl.minimum(tl.maximum(x, -FP8_MAX), FP8_MAX)
        loc = tl.load(CACHE_LOC + token).to(tl.int64)
        if loc >= 0:
            k_dst = loc * (NUM_KV_HEADS * D) + kv_head * D + cols
            _store_fp32_as_fp8(K_CACHE + k_dst, x_clamped, mask=None, HAS_NATIVE_FP8=HAS_NATIVE_FP8)

    else:
        kv_head = head_id - (NUM_Q_HEADS + NUM_KV_HEADS)
        v_src = token * stride_qkv + (NUM_Q_HEADS + NUM_KV_HEADS + kv_head) * D + cols
        raw = tl.load(QKV + v_src).to(tl.float32)

        if SCALED:
            v_scale = tl.load(V_SCALE_PTR)
            x = raw / v_scale
        else:
            x = raw

        x_clamped = tl.minimum(tl.maximum(x, -FP8_MAX), FP8_MAX)
        loc = tl.load(CACHE_LOC + token).to(tl.int64)
        if loc >= 0:
            v_dst = loc * (NUM_KV_HEADS * D) + kv_head * D + cols
            _store_fp32_as_fp8(V_CACHE + v_dst, x_clamped, mask=None, HAS_NATIVE_FP8=HAS_NATIVE_FP8)



@triton.jit
def _scan_plan(seq_len, num_splits, L: tl.constexpr, WINDOW: tl.constexpr, BLOCK_N: tl.constexpr, FUSED: tl.constexpr):
    """Input: one request's cache length, which includes the block's L new tokens, and the split count. Output: (scan_end, scan_start, n_tiles, tiles_per_split), where the keys to read are positions [scan_start, scan_end) cut into n_tiles tiles of BLOCK_N, and split s owns tiles [s * tiles_per_split, (s + 1) * tiles_per_split). The unfused path reads the new tokens back from the cache, so scan_end is seq_len. The fused path attends them from registers and reads only the cached keys, so scan_end is seq_len - L and n_tiles can be 0. Stage 1 and the merge kernel both call this so they agree on which splits hold data."""
    if FUSED:
        scan_end = seq_len - L
    else:
        scan_end = seq_len
    if WINDOW > 0:
        scan_start = tl.maximum(seq_len - L - (WINDOW - 1), 0)
    else:
        scan_start = 0
    n_tiles = tl.cdiv(scan_end - scan_start, BLOCK_N)
    if FUSED:
        tiles_per_split = tl.maximum(tl.cdiv(n_tiles, num_splits), 1)
    else:
        tiles_per_split = tl.cdiv(n_tiles, num_splits)
    return scan_end, scan_start, n_tiles, tiles_per_split


@triton.jit
def _gather_slots(PAGE_TABLE, b, stride_pt_b, pos, seq_len, tile_ok, PAGE_SIZE: tl.constexpr):
    """Input: key positions [BLOCK_N] of request b. Output: their flat cache rows (int64) and a mask of positions that exist and belong to a tile this CTA reads."""
    valid = (pos < seq_len) & tile_ok
    page = tl.load(PAGE_TABLE + b.to(tl.int64) * stride_pt_b + pos // PAGE_SIZE, mask=valid, other=0).to(tl.int64)
    return page * PAGE_SIZE + pos % PAGE_SIZE, valid


@triton.jit
def _load_fp8(ptrs, mask, HAS_NATIVE_FP8: tl.constexpr):
    """Loads FP8 bytes where mask is set and zeros elsewhere. The fill value is a float for float8e4nv pointers and an int for uint8 pointers."""
    if HAS_NATIVE_FP8:
        return tl.load(ptrs, mask=mask, other=0.0)
    else:
        return tl.load(ptrs, mask=mask, other=0)


@triton.jit
def _load_rows(CACHE, slots, valid, kv_head, cols, NUM_KV_HEADS: tl.constexpr, D: tl.constexpr, HAS_NATIVE_FP8: tl.constexpr):
    """Loads the [BLOCK_N, D] FP8 rows of one kv head at the given cache rows, as 64-byte contiguous runs."""
    return _load_fp8(CACHE + (slots[:, None] * NUM_KV_HEADS + kv_head) * D + cols[None, :], valid[:, None], HAS_NATIVE_FP8)


# e4m3 byte b = s.eeee.mmm. Each pair of bytes is moved into the top byte of two 16-bit lanes, shifted so that the exponent and mantissa land in the target format's fields, and then multiplied by 2^120 (bf16) or 2^8 (fp16) to fix the exponent bias. The multiply also turns e4m3 subnormals into the right values. This uses only integer ops and one packed multiply per two values, which run at several times the rate of the float-convert instructions.
_E4M3X4_TO_BF16 = tl.constexpr("""
{
.reg .b32 t, u, a, s, scale, negzero;
mov.b32 scale, 0x7B807B80;
mov.b32 negzero, 0x80008000;
prmt.b32 t, $2, 0, 0x1404;
shr.u32 u, t, 4;
and.b32 a, u, 0x07F007F0;
and.b32 s, t, 0x80008000;
or.b32 a, a, s;
fma.rn.bf16x2 $0, a, scale, negzero;
prmt.b32 t, $2, 0, 0x3424;
shr.u32 u, t, 4;
and.b32 a, u, 0x07F007F0;
and.b32 s, t, 0x80008000;
or.b32 a, a, s;
fma.rn.bf16x2 $1, a, scale, negzero;
}
""")

_E4M3X4_TO_FP16 = tl.constexpr("""
{
.reg .b32 t, u, a, s, scale, negzero;
mov.b32 scale, 0x5C005C00;
mov.b32 negzero, 0x80008000;
prmt.b32 t, $2, 0, 0x1404;
shr.u32 u, t, 1;
and.b32 a, u, 0x3F803F80;
and.b32 s, t, 0x80008000;
or.b32 a, a, s;
fma.rn.f16x2 $0, a, scale, negzero;
prmt.b32 t, $2, 0, 0x3424;
shr.u32 u, t, 1;
and.b32 a, u, 0x3F803F80;
and.b32 s, t, 0x80008000;
or.b32 a, a, s;
fma.rn.f16x2 $1, a, scale, negzero;
}
""")


@triton.jit
def _fp8_to_bf16(x, HAS_NATIVE_FP8: tl.constexpr):
    """Input: a loaded FP8 tile (float8e4nv on SM90, raw uint8 bytes elsewhere). Output: the same values as bf16. The asm is marked impure so Triton converts the tile in registers and stages the bf16 values through shared memory for the dot, instead of moving the conversion after the shared-memory read where it would fetch single bytes."""
    if HAS_NATIVE_FP8:
        x = x.to(tl.uint8, bitcast=True)
    return tl.inline_asm_elementwise(_E4M3X4_TO_BF16, "=r,=r,r", [x], dtype=tl.bfloat16, is_pure=False, pack=4)


@triton.jit
def _fp8_to_fp16(x, HAS_NATIVE_FP8: tl.constexpr, ASM: tl.constexpr = False):
    """Input: a loaded FP8 tile. Output: the same values as fp16, which holds every e4m3 value exactly. SM90 has a one-instruction hardware convert, used unless ASM asks for the integer-instruction version. The SM90 integer version is marked impure for the same reason as in _fp8_to_bf16."""
    if HAS_NATIVE_FP8 and not ASM:
        return x.to(tl.float16)
    elif HAS_NATIVE_FP8:
        return tl.inline_asm_elementwise(_E4M3X4_TO_FP16, "=r,=r,r", [x.to(tl.uint8, bitcast=True)], dtype=tl.float16, is_pure=False, pack=4)
    else:
        return tl.inline_asm_elementwise(_E4M3X4_TO_FP16, "=r,=r,r", [x], dtype=tl.float16, is_pure=True, pack=4)


@triton.jit
def _softmax_pv(qk, v_tile, m_i, l_i, acc, qk_scale):
    """Online-softmax update of (m_i, l_i, acc) with the masked logits of one tile and its bf16 values. m_i stays in the unscaled logit domain and qk_scale (log2 e times the softmax scale and the key scale, positive) is applied inside the exp2, so each logit costs one multiply-add."""
    m_new = tl.maximum(m_i, tl.max(qk, axis=1))
    m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
    alpha = tl.exp2((m_i - m_safe) * qk_scale)
    p = tl.exp2(qk * qk_scale - (m_safe * qk_scale)[:, None])
    l_i = l_i * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_tile)
    return m_new, l_i, acc


@triton.jit
def _attend_tile(q_tile, k_tile, v_tile, m_i, l_i, acc, k_pos, q_pos, valid_q, qk_scale, WINDOW: tl.constexpr, MASKED: tl.constexpr, HAS_NATIVE_FP8: tl.constexpr, QK_FP8: tl.constexpr, K_ASM: tl.constexpr):
    """Attends one tile of FP8 keys and values that the cache already holds, including the block's new tokens. The softmax update is written out here instead of calling _softmax_pv so that the unfused path compiles to the same code as cand_attn_v3.py. MASKED adds the causal and window mask; unmasked tiles lie entirely inside every row's range."""
    if QK_FP8:
        qk = tl.dot(q_tile, tl.trans(k_tile))
    else:
        qk = tl.dot(q_tile, tl.trans(_fp8_to_fp16(k_tile, HAS_NATIVE_FP8, K_ASM)))
    if MASKED:
        ok = valid_q[:, None] & (k_pos[None, :] <= q_pos[:, None])
        if WINDOW > 0:
            ok = ok & (k_pos[None, :] >= q_pos[:, None] - (WINDOW - 1))
        qk = tl.where(ok, qk, -float("inf"))
    m_new = tl.maximum(m_i, tl.max(qk, axis=1))
    m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
    alpha = tl.exp2((m_i - m_safe) * qk_scale)
    p = tl.exp2(qk * qk_scale - (m_safe * qk_scale)[:, None])
    l_i = l_i * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), _fp8_to_bf16(v_tile, HAS_NATIVE_FP8))
    return m_new, l_i, acc


@triton.jit(do_not_specialize=["stride_pt_b", "num_splits"])
def _attn_stage1_kernel(
    Q_PTR,
    K_CACHE,
    V_CACHE,
    PAGE_TABLE,
    CACHE_SEQLENS,
    PARTIAL_OUT,
    PARTIAL_LSE,
    K_SCALE_PTR,
    V_SCALE_PTR,
    stride_pt_b,
    num_splits,
    scale_log2,
    L: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    M_TILE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    WINDOW: tl.constexpr,
    HAS_NATIVE_FP8: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    MASKED_STAGES: tl.constexpr,
    QK_FP8: tl.constexpr,
    K_ASM: tl.constexpr,
    PDL: tl.constexpr,
):
    """One CTA reads one split of one request's keys for one kv head and all 8 of its query heads times L tokens. Writes the split's normalized output [L*8, D] and its log2-sum-exp [L*8] to the partial buffers. Full-attention layers run their interior tiles without a mask and only the few tiles that touch the causal edge with one, unpipelined. Every sliding-window tile needs the mask and is pipelined. Key and value tiles are fetched by Triton's software pipeline (the plan's stages), which also prefetches the page-table rows."""
    kv_head = tl.program_id(0)
    split_id = tl.program_id(1)
    b = tl.program_id(2)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()

    seq_len = tl.load(CACHE_SEQLENS + b)
    _, scan_start, n_tiles, tiles_per_split = _scan_plan(seq_len, num_splits, L, WINDOW, BLOCK_N, False)
    first_tile = split_id * tiles_per_split
    n_iter = tl.minimum(tiles_per_split, n_tiles - first_tile)
    if n_iter <= 0:
        return

    rows = tl.arange(0, M_TILE)
    cols = tl.arange(0, D)
    l_idx = rows // 8
    valid_q = rows < L * 8
    q_pos = seq_len - L + l_idx
    q_off = ((b * L + l_idx) * NUM_Q_HEADS + kv_head * 8 + rows % 8) * D
    if PDL:
        tl.extra.cuda.gdc_wait()
    q_tile = _load_fp8(Q_PTR + q_off[:, None] + cols[None, :], valid_q[:, None], HAS_NATIVE_FP8)
    if not QK_FP8:
        q_tile = _fp8_to_fp16(q_tile, HAS_NATIVE_FP8)

    qk_scale = scale_log2 * tl.load(K_SCALE_PTR)
    v_scale = tl.load(V_SCALE_PTR)

    m_i = tl.full([M_TILE], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([M_TILE], dtype=tl.float32)
    acc = tl.zeros([M_TILE, D], dtype=tl.float32)

    offs_n = tl.arange(0, BLOCK_N)
    pos0 = scan_start + first_tile * BLOCK_N
    if WINDOW > 0:
        n_unmasked = 0
    else:
        n_unmasked = tl.minimum(tl.maximum(seq_len - L + 1 - pos0, 0) // BLOCK_N, n_iter)

    for i in tl.range(0, n_unmasked, num_stages=NUM_STAGES):
        k_pos = pos0 + i * BLOCK_N + offs_n
        slots, valid = _gather_slots(PAGE_TABLE, b, stride_pt_b, k_pos, seq_len, True, PAGE_SIZE)
        k_tile = _load_rows(K_CACHE, slots, valid, kv_head, cols, NUM_KV_HEADS, D, HAS_NATIVE_FP8)
        v_tile = _load_rows(V_CACHE, slots, valid, kv_head, cols, NUM_KV_HEADS, D, HAS_NATIVE_FP8)
        m_i, l_i, acc = _attend_tile(q_tile, k_tile, v_tile, m_i, l_i, acc, k_pos, q_pos, valid_q, qk_scale, WINDOW, False, HAS_NATIVE_FP8, QK_FP8, K_ASM)

    for i in tl.range(n_unmasked, n_iter, num_stages=MASKED_STAGES):
        k_pos = pos0 + i * BLOCK_N + offs_n
        slots, valid = _gather_slots(PAGE_TABLE, b, stride_pt_b, k_pos, seq_len, True, PAGE_SIZE)
        k_tile = _load_rows(K_CACHE, slots, valid, kv_head, cols, NUM_KV_HEADS, D, HAS_NATIVE_FP8)
        v_tile = _load_rows(V_CACHE, slots, valid, kv_head, cols, NUM_KV_HEADS, D, HAS_NATIVE_FP8)
        m_i, l_i, acc = _attend_tile(q_tile, k_tile, v_tile, m_i, l_i, acc, k_pos, q_pos, valid_q, qk_scale, WINDOW, True, HAS_NATIVE_FP8, QK_FP8, K_ASM)

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    lse = tl.where(l_i > 0.0, m_i * qk_scale + tl.log2(l_i), -float("inf"))
    row_base = ((b * NUM_KV_HEADS + kv_head) * num_splits + split_id) * (L * 8) + rows
    tl.store(PARTIAL_LSE + row_base, lse, mask=valid_q)
    tl.store(PARTIAL_OUT + row_base[:, None] * D + cols[None, :], acc * (inv_l * v_scale)[:, None], mask=valid_q[:, None])


@triton.jit
def _quantize_e4m3(x, HAS_NATIVE_FP8: tl.constexpr):
    """Input: fp32 values within +-448. Output: their nearest e4m3 encoding, as float8e4nv on SM90 and as uint8 bytes elsewhere (rounded in software)."""
    if HAS_NATIVE_FP8:
        return x.to(tl.float8e4nv)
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
        return ((sign << 7) | u).to(tl.uint8)


@triton.jit
def _rope_cos_sin(pos, rope_theta, D: tl.constexpr):
    """Input: positions [R] as fp32. Output: cos and sin of position times the RoPE frequency of each column pair, [R, D // 2]."""
    pair = tl.arange(0, D // 2)
    inv_freq = tl.exp2(pair.to(tl.float32) * (-2.0 / D) * tl.log2(rope_theta))
    ang = pos[:, None] * inv_freq[None, :]
    return tl.cos(ang), tl.sin(ang)


@triton.jit
def _norm_rope_rows(QKV, row_base, valid, pos, rope_theta, eps, D: tl.constexpr, HAS_ROPE: tl.constexpr):
    """Input: for each row, the offset of a 64-wide head in QKV, whether the row exists, and its position as fp32 [rows] (used when HAS_ROPE). Output: the head RMS-normalized, rounded to bf16 and rotated by RoPE (columns 2i and 2i+1 form a pair), as fp32 [rows, D]. Matches the pre-attention kernel of the unfused version."""
    cols = tl.arange(0, D)
    raw = tl.load(QKV + row_base[:, None] + cols[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(raw * raw, axis=1) / D + eps)
    x = (raw * rstd[:, None]).to(tl.bfloat16).to(tl.float32)
    if HAS_ROPE:
        cos, sin = _rope_cos_sin(pos, rope_theta, D)
        x_even, x_odd = tl.split(tl.reshape(x, (x.shape[0], D // 2, 2)))
        x = tl.reshape(tl.join(x_even * cos - x_odd * sin, x_odd * cos + x_even * sin), (x.shape[0], D))
    return x


@triton.jit
def _prepare_q(QKV, POS, b, kv_head, stride_qkv, rope_theta, eps, L: tl.constexpr, D: tl.constexpr, M_TILE: tl.constexpr, HAS_ROPE: tl.constexpr, HAS_NATIVE_FP8: tl.constexpr, QK_FP8: tl.constexpr):
    """Input: request b and kv head. Output: the [M_TILE, D] query tile of its 8 query heads times L tokens, normalized, rotated and rounded to FP8 E4M3 the way the unfused version stores it, as an FP8 tile when QK_FP8 and as fp16 otherwise."""
    rows = tl.arange(0, M_TILE)
    row_base = (b * L + rows // 8).to(tl.int64) * stride_qkv + (kv_head * 8 + rows % 8) * D
    valid = rows < L * 8
    pos = tl.load(POS + b * L + rows // 8, mask=valid, other=0).to(tl.float32) if HAS_ROPE else 0.0
    x = _norm_rope_rows(QKV, row_base, valid, pos, rope_theta, eps, D, HAS_ROPE)
    x = tl.minimum(tl.maximum(x, -ATTN_FP8_MAX), ATTN_FP8_MAX)
    q_code = _quantize_e4m3(x, HAS_NATIVE_FP8)
    if QK_FP8:
        return q_code
    else:
        return _fp8_to_fp16(q_code, HAS_NATIVE_FP8)


@triton.jit
def _prepare_new_kv(QKV, POS, CACHE_LOC, K_CACHE, V_CACHE, K_SCALE_PTR, V_SCALE_PTR, b, kv_head, stride_qkv, rope_theta, eps, L: tl.constexpr, NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr, D: tl.constexpr, HAS_ROPE: tl.constexpr, SCALED: tl.constexpr, HAS_NATIVE_FP8: tl.constexpr, QK_FP8: tl.constexpr):
    """Input: request b and kv head. Output: its L new keys and values as [NEW_TILE, D] tiles holding the FP8 values that go into the cache, and writes those FP8 bytes to the cache rows in CACHE_LOC. Keys are an FP8 tile when QK_FP8 and fp16 otherwise, values are a bf16 tile. Rows past L are zero."""
    j = tl.arange(0, NEW_TILE)
    cols = tl.arange(0, D)
    valid = j < L
    token = b * L + j
    row_base = token.to(tl.int64) * stride_qkv
    pos = tl.load(POS + token, mask=valid, other=0).to(tl.float32) if HAS_ROPE else 0.0
    k = _norm_rope_rows(QKV, row_base + (NUM_Q_HEADS + kv_head) * D, valid, pos, rope_theta, eps, D, HAS_ROPE)
    v = tl.load(QKV + row_base[:, None] + ((NUM_Q_HEADS + NUM_KV_HEADS + kv_head) * D + cols)[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    if SCALED:
        k = k / tl.load(K_SCALE_PTR)
        v = v / tl.load(V_SCALE_PTR)
    k_code = _quantize_e4m3(tl.minimum(tl.maximum(k, -ATTN_FP8_MAX), ATTN_FP8_MAX), HAS_NATIVE_FP8)
    v_code = _quantize_e4m3(tl.minimum(tl.maximum(v, -ATTN_FP8_MAX), ATTN_FP8_MAX), HAS_NATIVE_FP8)
    loc = tl.load(CACHE_LOC + token, mask=valid, other=-1).to(tl.int64)
    dst = loc[:, None] * (NUM_KV_HEADS * D) + kv_head * D + cols[None, :]
    store_ok = (valid & (loc >= 0))[:, None]
    tl.store(K_CACHE + dst, k_code, mask=store_ok)
    tl.store(V_CACHE + dst, v_code, mask=store_ok)
    if not QK_FP8:
        k_code = _fp8_to_fp16(k_code, HAS_NATIVE_FP8)
    return k_code, _fp8_to_bf16(v_code, HAS_NATIVE_FP8)


@triton.jit
def _attend_cached_tile(q_tile, k_tile, v_tile, m_i, l_i, acc, k_pos, window_lo, cached_end, qk_scale, WINDOW: tl.constexpr, MASKED: tl.constexpr, HAS_NATIVE_FP8: tl.constexpr, QK_FP8: tl.constexpr, K_ASM: tl.constexpr):
    """Attends one tile of FP8 keys and values from the cache, excluding the block's new tokens. Unmasked tiles lie entirely inside every row's range. MASKED drops keys at or past cached_end and, on sliding layers, keys before each row's window start window_lo [rows]. Causality needs no mask because every cached key precedes every new token."""
    if QK_FP8:
        qk = tl.dot(q_tile, tl.trans(k_tile))
    else:
        qk = tl.dot(q_tile, tl.trans(_fp8_to_fp16(k_tile, HAS_NATIVE_FP8, K_ASM)))
    if MASKED:
        ok = (k_pos < cached_end)[None, :]
        if WINDOW > 0:
            ok = ok & (k_pos[None, :] >= window_lo[:, None])
        qk = tl.where(ok, qk, -float("inf"))
    return _softmax_pv(qk, _fp8_to_bf16(v_tile, HAS_NATIVE_FP8), m_i, l_i, acc, qk_scale)


@triton.jit(do_not_specialize=["stride_pt_b", "num_splits"])
def _attn_fused_stage1_kernel(
    QKV,
    POS,
    CACHE_LOC,
    K_CACHE,
    V_CACHE,
    PAGE_TABLE,
    CACHE_SEQLENS,
    PARTIAL_OUT,
    PARTIAL_LSE,
    K_SCALE_PTR,
    V_SCALE_PTR,
    stride_qkv,
    stride_pt_b,
    num_splits,
    scale_log2,
    rope_theta,
    eps,
    L: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    M_TILE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    WINDOW: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    SCALED: tl.constexpr,
    HAS_NATIVE_FP8: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    MASKED_STAGES: tl.constexpr,
    QK_FP8: tl.constexpr,
    K_ASM: tl.constexpr,
    PDL: tl.constexpr,
):
    """One CTA reads one split of one request's cached keys for one kv head and all 8 of its query heads times L tokens. Every CTA normalizes, rotates and FP8-rounds its own queries from QKV. Split 0 also does the same for the block's new keys and values, writes them to the cache and attends them from registers, so the other splits never read the rows it writes. Writes the split's normalized output [L*8, D] and its log2-sum-exp [L*8] to the partial buffers."""
    kv_head = tl.program_id(0)
    split_id = tl.program_id(1)
    b = tl.program_id(2)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()

    seq_len = tl.load(CACHE_SEQLENS + b)
    cached_end, scan_start, n_tiles, tiles_per_split = _scan_plan(seq_len, num_splits, L, WINDOW, BLOCK_N, True)
    first_tile = split_id * tiles_per_split
    n_iter = tl.maximum(tl.minimum(tiles_per_split, n_tiles - first_tile), 0)
    if (n_iter == 0) & (split_id > 0):
        return

    rows = tl.arange(0, M_TILE)
    cols = tl.arange(0, D)
    l_idx = rows // 8
    valid_q = rows < L * 8
    if PDL:
        tl.extra.cuda.gdc_wait()
    q_tile = _prepare_q(QKV, POS, b, kv_head, stride_qkv, rope_theta, eps, L, D, M_TILE, HAS_ROPE, HAS_NATIVE_FP8, QK_FP8)

    qk_scale = scale_log2 * tl.load(K_SCALE_PTR)
    v_scale = tl.load(V_SCALE_PTR)

    m_i = tl.full([M_TILE], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([M_TILE], dtype=tl.float32)
    acc = tl.zeros([M_TILE, D], dtype=tl.float32)

    offs_n = tl.arange(0, BLOCK_N)
    pos0 = scan_start + first_tile * BLOCK_N
    window_lo = cached_end + l_idx - (WINDOW - 1)
    if WINDOW > 0:
        n_unmasked = 0
    else:
        n_unmasked = tl.minimum(tl.maximum(cached_end - pos0, 0) // BLOCK_N, n_iter)

    for i in tl.range(0, n_unmasked, num_stages=NUM_STAGES):
        k_pos = pos0 + i * BLOCK_N + offs_n
        slots, valid = _gather_slots(PAGE_TABLE, b, stride_pt_b, k_pos, cached_end, True, PAGE_SIZE)
        k_tile = _load_rows(K_CACHE, slots, valid, kv_head, cols, NUM_KV_HEADS, D, HAS_NATIVE_FP8)
        v_tile = _load_rows(V_CACHE, slots, valid, kv_head, cols, NUM_KV_HEADS, D, HAS_NATIVE_FP8)
        m_i, l_i, acc = _attend_cached_tile(q_tile, k_tile, v_tile, m_i, l_i, acc, k_pos, window_lo, cached_end, qk_scale, WINDOW, False, HAS_NATIVE_FP8, QK_FP8, K_ASM)

    for i in tl.range(n_unmasked, n_iter, num_stages=MASKED_STAGES):
        k_pos = pos0 + i * BLOCK_N + offs_n
        slots, valid = _gather_slots(PAGE_TABLE, b, stride_pt_b, k_pos, cached_end, True, PAGE_SIZE)
        k_tile = _load_rows(K_CACHE, slots, valid, kv_head, cols, NUM_KV_HEADS, D, HAS_NATIVE_FP8)
        v_tile = _load_rows(V_CACHE, slots, valid, kv_head, cols, NUM_KV_HEADS, D, HAS_NATIVE_FP8)
        m_i, l_i, acc = _attend_cached_tile(q_tile, k_tile, v_tile, m_i, l_i, acc, k_pos, window_lo, cached_end, qk_scale, WINDOW, True, HAS_NATIVE_FP8, QK_FP8, K_ASM)

    if split_id == 0:
        k_new, v_new = _prepare_new_kv(QKV, POS, CACHE_LOC, K_CACHE, V_CACHE, K_SCALE_PTR, V_SCALE_PTR, b, kv_head, stride_qkv, rope_theta, eps, L, NUM_Q_HEADS, NUM_KV_HEADS, D, HAS_ROPE, SCALED, HAS_NATIVE_FP8, QK_FP8)
        j = tl.arange(0, NEW_TILE)
        qk = tl.dot(q_tile, tl.trans(k_new))
        qk = tl.where((j[None, :] <= l_idx[:, None]) & (j[None, :] < L), qk, -float("inf"))
        m_i, l_i, acc = _softmax_pv(qk, v_new, m_i, l_i, acc, qk_scale)

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    lse = tl.where(l_i > 0.0, m_i * qk_scale + tl.log2(l_i), -float("inf"))
    row_base = ((b * NUM_KV_HEADS + kv_head) * num_splits + split_id) * (L * 8) + rows
    tl.store(PARTIAL_LSE + row_base, lse, mask=valid_q)
    tl.store(PARTIAL_OUT + row_base[:, None] * D + cols[None, :], acc * (inv_l * v_scale)[:, None], mask=valid_q[:, None])


@triton.jit(do_not_specialize=["num_splits"])
def _attn_merge_kernel(
    PARTIAL_OUT,
    PARTIAL_LSE,
    CACHE_SEQLENS,
    QKV,
    OUT,
    stride_qkv,
    gate_offset,
    eps,
    num_splits,
    L: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_N: tl.constexpr,
    FUSED: tl.constexpr,
    CHUNK: tl.constexpr,
    PDL: tl.constexpr,
):
    """One program per (token, query head): combines that row's split outputs weighted by exp2(lse), rounds to bf16, applies the per-head RMSNorm times sigmoid(gate), and writes OUT. Only splits that stage 1 filled are read."""
    token_idx = tl.program_id(0)
    head_id = tl.program_id(1)
    b = token_idx // L
    kv_head = head_id // 8
    r = (token_idx % L) * 8 + head_id % 8

    seq_len = tl.load(CACHE_SEQLENS + b)
    _, _, n_tiles, tiles_per_split = _scan_plan(seq_len, num_splits, L, WINDOW, BLOCK_N, FUSED)
    used = tl.cdiv(n_tiles, tiles_per_split)
    if FUSED:
        used = tl.maximum(used, 1)

    base = (b * NUM_KV_HEADS + kv_head) * num_splits
    s_offs = tl.arange(0, CHUNK)
    d_offs = tl.arange(0, D)

    if PDL:
        tl.extra.cuda.gdc_wait()
    gate = tl.load(QKV + token_idx * stride_qkv + gate_offset + head_id * D + d_offs).to(tl.float32)

    m_run = tl.max(tl.full([CHUNK], -float("inf"), dtype=tl.float32), axis=0)
    w_run = tl.zeros([CHUNK], dtype=tl.float32)
    acc = tl.zeros([D], dtype=tl.float32)
    for s0 in range(0, used, CHUNK):
        s = s0 + s_offs
        ok = s < used
        lse = tl.load(PARTIAL_LSE + (base + s) * (L * 8) + r, mask=ok, other=-float("inf"))
        part = tl.load(PARTIAL_OUT + ((base + s) * (L * 8) + r)[:, None] * D + d_offs[None, :], mask=ok[:, None], other=0.0)
        m_new = tl.maximum(m_run, tl.max(lse, axis=0))
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        rescale = tl.exp2(m_run - m_safe)
        w = tl.exp2(lse - m_safe)
        acc = acc * rescale + tl.sum(part * w[:, None], axis=0)
        w_run = w_run * rescale + w
        m_run = m_new
    w_sum = tl.sum(w_run, axis=0)

    o = (acc / tl.where(w_sum > 0.0, w_sum, 1.0)).to(tl.bfloat16).to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(o * o, axis=0) / D + eps)
    res = (o * rstd * tl.sigmoid(gate)).to(tl.bfloat16)
    tl.store(OUT + token_idx * (NUM_Q_HEADS * D) + head_id * D + d_offs, res)



def _num_splits(batch: int, hkv: int, window: int, fused: bool, length: int, plan: Plan) -> int:
    """Splits per (request, kv head): as many as make the plan's target_ctas CTAs, at most plan.max_splits, and on a sliding layer at most one per tile. The fused path leaves the block's new tokens out of the tile count."""
    splits = min(max(1, plan.target_ctas // (batch * hkv)), plan.max_splits)
    if window > 0:
        splits = min(splits, triton.cdiv(window - 1 + (0 if fused else length), plan.block_n))
    return splits


def _choose_plan(window: int, length: int, batch: int) -> Plan:
    """Input: the layer's window and q_len and the batch size. Output: the row of PLANS for that shape, with FA3 replaced by UNFUSED where sgl_kernel is missing. Depends only on the config."""
    plan = [row for row in PLANS[(window > 0, length > 1)] if batch >= row.min_batch][-1]
    if plan.path == FA3 and flash_attn_with_kvcache is None:
        plan = plan._replace(path=UNFUSED)
    return plan


# Small CUDA kernels for up to SMALL_CUDA_MAX_T tokens: pooler norm + routing + expert alignment, the post-expert norm and weighted sum, and the two residual boundaries.
_SMALL_CUDA_SRC = r"""#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Small row kernels of the decode layer for up to 64 tokens: pooler norm + routing + expert alignment, the post-expert norm and weighted sum, and the residual boundary. Each launch can use programmatic dependent launch.

namespace {

#define DEVI __device__ __forceinline__

typedef __nv_bfloat16 bf16;

DEVI void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
DEVI void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

DEVI float bf16_round(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
DEVI float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
DEVI float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
DEVI uint32_t pack_bf2(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}

DEVI float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// Sum over the block of one value per thread; every thread gets the total. red holds up to 32 floats, one per warp, and must not be shared with another call that can still be reading it.
DEVI float block_sum(float v, float* red) {
  const int lane = threadIdx.x & 31, nwarps = blockDim.x >> 5;
  v = warp_sum(v);
  if (lane == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  return warp_sum(lane < nwarps ? red[lane] : 0.f);
}

// Position, in the order the expert GEMMs read activations, of activation k: inside each block of 64, index 16c + 4j + 2hh + e is stored at 16j + 8hh + 2c + e.
DEVI int perm_col(int k) {
  const int b = k & 63;
  return k - b + 16 * ((b & 15) >> 2) + 8 * ((b & 3) >> 1) + 2 * (b >> 4) + (b & 1);
}

// ------------------------------------------------------------------------------------------------
// Pooler norm, routing and expert alignment. Grid (T, 2), 256 threads.
// Block (t, 0) writes the RMS-normed pooler columns of token t (in the GEMM activation order when permute is set). Block (t, 1) picks the top 8 experts of token t from the router columns; with align set, the last such block to finish also sorts all routes by local expert into blocks of bm routes.
// ------------------------------------------------------------------------------------------------
constexpr int D_POOL = 4096;
constexpr int N_EXP = 256;
constexpr int TOPK = 8;
constexpr int N_LOCAL = 32;
constexpr int MAX_ROUTES = 512;

struct RouteParams {
  const bf16* x;         // [T, ld_x]: pooler columns 0..4095, router high part 4096..4351, router low part 4352..4607
  const bf16* norm_w;    // [4096], already 1 + weight
  const float* bias;     // [256]
  const int* local_start;
  bf16* y;               // [T, 4096]
  float* topk_w;         // [T, 8]
  int* topk_ids;         // [T, 8]
  int* local_ids;        // [T, 8]
  int* sorted;           // routes grouped by expert in blocks of bm, padded with T * 8
  int* bexp;             // expert of each block
  int* nblk;             // number of blocks
  int* counter;          // zero between launches
  int T, ld_x, bm, align, permute;
  float eps, mult, lo_scale;
};

__global__ void __launch_bounds__(256) route_kernel(const RouteParams p) {
  pdl_trigger();
  const int t = blockIdx.x, tid = threadIdx.x;
  __shared__ float red[8];
  if (blockIdx.y == 0) {
    uint4 wv[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) wv[h] = *reinterpret_cast<const uint4*>(p.norm_w + 8 * tid + 2048 * h);
    pdl_wait();
    uint4 xv[2];
    float ss = 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      xv[h] = *reinterpret_cast<const uint4*>(p.x + (size_t)t * p.ld_x + 8 * tid + 2048 * h);
      const uint32_t w[4] = {xv[h].x, xv[h].y, xv[h].z, xv[h].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) ss += bf_lo(w[i]) * bf_lo(w[i]) + bf_hi(w[i]) * bf_hi(w[i]);
    }
    const float rstd = rsqrtf(block_sum(ss, red) * (1.f / D_POOL) + p.eps);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t xw[4] = {xv[h].x, xv[h].y, xv[h].z, xv[h].w};
      const uint32_t ww[4] = {wv[h].x, wv[h].y, wv[h].z, wv[h].w};
      const int col0 = 8 * tid + 2048 * h;
      bf16* row = p.y + (size_t)t * D_POOL;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float a = bf_lo(xw[i]) * rstd * bf_lo(ww[i]);
        const float b = bf_hi(xw[i]) * rstd * bf_hi(ww[i]);
        row[p.permute ? perm_col(col0 + 2 * i) : col0 + 2 * i] = __float2bfloat16_rn(a);
        row[p.permute ? perm_col(col0 + 2 * i + 1) : col0 + 2 * i + 1] = __float2bfloat16_rn(b);
      }
    }
    return;
  }

  // Routing: thread e owns expert e. Each warp finds the top 8 of its 32 experts, then warp 0 finds the top 8 of those 64 candidates. Ties go to the lower expert index.
  __shared__ float s_score[N_EXP];
  __shared__ float s_cand_v[8][TOPK];
  __shared__ int s_cand_i[8][TOPK];
  const int lane = tid & 31, warp = tid >> 5;
  const float bias = p.bias[tid];
  pdl_wait();
  const float hi = __bfloat162float(p.x[(size_t)t * p.ld_x + D_POOL + tid]);
  const float lo = __bfloat162float(p.x[(size_t)t * p.ld_x + D_POOL + N_EXP + tid]);
  const float score = 1.f / (1.f + __expf(-(hi + lo * p.lo_scale) * p.mult));
  s_score[tid] = score;
  {
    float v = score + bias;
    for (int r = 0; r < TOPK; ++r) {
      float bv = v;
      int bi = tid;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      if (lane == r) { s_cand_v[warp][r] = bv; s_cand_i[warp][r] = bi; }
      if (tid == bi) v = -INFINITY;
    }
  }
  __syncthreads();
  if (warp == 0) {
    float v0 = (&s_cand_v[0][0])[lane], v1 = (&s_cand_v[0][0])[lane + 32];
    int i0 = (&s_cand_i[0][0])[lane], i1 = (&s_cand_i[0][0])[lane + 32];
    int sel = 0;
    float sel_score = 0.f;
    for (int r = 0; r < TOPK; ++r) {
      float bv = v0;
      int bi = i0;
      if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      if (lane == r) { sel = bi; sel_score = s_score[bi]; }
      if (i0 == bi) v0 = -INFINITY;
      if (i1 == bi) v1 = -INFINITY;
    }
    // Lane r now holds the r-th choice; lanes 8 and above hold nothing.
    float s = lane < TOPK ? sel_score : 0.f;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    s = __shfl_sync(0xffffffffu, s, 0);
    if (lane < TOPK) {
      const int rel = (sel - *p.local_start) & (N_EXP - 1);
      p.topk_w[t * TOPK + lane] = sel_score / (s + 1e-15f);
      p.topk_ids[t * TOPK + lane] = sel;
      p.local_ids[t * TOPK + lane] = rel < N_LOCAL ? rel : -1;
    }
  }
  if (!p.align) return;

  // The last routing block to finish aligns all routes.
  __shared__ int s_last;
  __threadfence();
  __syncthreads();
  if (tid == 0) s_last = atomicAdd(p.counter, 1) == p.T - 1;
  __syncthreads();
  if (!s_last) return;
  __threadfence();

  const int n = p.T * TOPK;
  const int bm = p.bm;
  __shared__ int s_loc[MAX_ROUTES];
  __shared__ int chunk_cnt[MAX_ROUTES / 32][N_LOCAL];
  __shared__ int chunk_base[MAX_ROUTES / 32][N_LOCAL];
  __shared__ int s_first[N_LOCAL];
  const int nchunks = (n + 31) >> 5;
  for (int i = tid; i < n; i += 256) s_loc[i] = __ldcg(p.local_ids + i);
  for (int i = tid; i < (MAX_ROUTES / 32) * N_LOCAL; i += 256) (&chunk_cnt[0][0])[i] = 0;
  __syncthreads();
  // Rank of each route among the routes of its expert inside its chunk of 32 routes.
  int rank_in_chunk[2] = {0, 0};
  for (int it = 0; it < 2; ++it) {
    const int c = warp + 8 * it;
    if (c >= nchunks) break;
    const int i = 32 * c + lane;
    const int e = i < n ? s_loc[i] : -1;
    const unsigned same = __match_any_sync(0xffffffffu, e);
    rank_in_chunk[it] = __popc(same & ((1u << lane) - 1u));
    if (e >= 0 && rank_in_chunk[it] == 0) chunk_cnt[c][e] = __popc(same);
  }
  __syncthreads();
  if (warp == 0) {
    int running = 0;
    for (int c = 0; c < nchunks; ++c) {
      chunk_base[c][lane] = running;
      running += chunk_cnt[c][lane];
    }
    const int nb = (running + bm - 1) / bm;
    int scan = nb;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int up = __shfl_up_sync(0xffffffffu, scan, o);
      if (lane >= o) scan += up;
    }
    const int first = scan - nb;
    s_first[lane] = first;
    for (int b = 0; b < nb; ++b) p.bexp[first + b] = lane;
    for (int j = running; j < nb * bm; ++j) p.sorted[first * bm + j] = n;
    if (lane == 31) *p.nblk = scan;
  }
  __syncthreads();
  for (int it = 0; it < 2; ++it) {
    const int c = warp + 8 * it;
    if (c >= nchunks) break;
    const int i = 32 * c + lane;
    const int e = i < n ? s_loc[i] : -1;
    if (e >= 0) p.sorted[s_first[e] * bm + chunk_base[c][e] + rank_in_chunk[it]] = i;
  }
  if (tid == 0) *p.counter = 0;
}

// ------------------------------------------------------------------------------------------------
// Post-expert norm and weighted sum. Grid T, 256 threads, 64 KB of dynamic shared memory. For each of a token's local routes: the expert output row y is multiplied by w, rounded to bf16, divided by its RMS and scaled by the routing weight; the routes are then added in order.
// Warp k loads route k's whole row once and keeps it in registers. For each half of the row it writes its scaled terms to shared memory, and the block adds the terms of the local routes column by column.
// ------------------------------------------------------------------------------------------------
constexpr int POST_HALF = D_POOL / 2;
constexpr int POST_SMEM = TOPK * POST_HALF * 4;

__global__ void __launch_bounds__(256) post_kernel(const bf16* __restrict__ y, const bf16* __restrict__ w, const float* __restrict__ topk_w, const int* __restrict__ local_ids,
                                                   bf16* __restrict__ out, float eps) {
  pdl_trigger();
  extern __shared__ __align__(16) float terms[];  // [route][2048]
  const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  uint4 wv[16];
#pragma unroll
  for (int c = 0; c < 16; ++c) wv[c] = *reinterpret_cast<const uint4*>(w + 8 * (32 * c + lane));
  pdl_wait();
  int ids[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; ++k) ids[k] = local_ids[t * TOPK + k];
  const int my_id = local_ids[t * TOPK + warp];
  const float scale = topk_w[t * TOPK + warp];
  uint4 xv[16];
  float rs = 0.f;
  if (my_id >= 0) {
    const bf16* row = y + ((size_t)t * TOPK + warp) * D_POOL;
#pragma unroll
    for (int c = 0; c < 16; ++c) xv[c] = *reinterpret_cast<const uint4*>(row + 8 * (32 * c + lane));
    float ss = 0.f;
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      const uint32_t xs[4] = {xv[c].x, xv[c].y, xv[c].z, xv[c].w}, ws[4] = {wv[c].x, wv[c].y, wv[c].z, wv[c].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float a = bf16_round(bf_lo(xs[i]) * bf_lo(ws[i])), b = bf16_round(bf_hi(xs[i]) * bf_hi(ws[i]));
        ss += a * a + b * b;
      }
    }
    rs = rsqrtf(warp_sum(ss) * (1.f / D_POOL) + eps);
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (my_id >= 0) {
#pragma unroll
      for (int cc = 0; cc < 8; ++cc) {
        const int c = 8 * h + cc;
        const uint32_t xs[4] = {xv[c].x, xv[c].y, xv[c].z, xv[c].w}, ws[4] = {wv[c].x, wv[c].y, wv[c].z, wv[c].w};
        float tv[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          tv[2 * i] = bf16_round(bf_lo(xs[i]) * bf_lo(ws[i])) * rs * scale;
          tv[2 * i + 1] = bf16_round(bf_hi(xs[i]) * bf_hi(ws[i])) * rs * scale;
        }
        float4* dst = reinterpret_cast<float4*>(terms + warp * POST_HALF + 8 * (32 * cc + lane));
        dst[0] = make_float4(tv[0], tv[1], tv[2], tv[3]);
        dst[1] = make_float4(tv[4], tv[5], tv[6], tv[7]);
      }
    }
    __syncthreads();
    // Thread tid adds the terms of the half's columns 8 tid .. 8 tid + 7 over the local routes, in route order.
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      if (ids[k] < 0) continue;
      const float4* src = reinterpret_cast<const float4*>(terms + k * POST_HALF + 8 * tid);
      const float4 a = src[0], b = src[1];
      acc[0] += a.x; acc[1] += a.y; acc[2] += a.z; acc[3] += a.w;
      acc[4] += b.x; acc[5] += b.y; acc[6] += b.z; acc[7] += b.w;
    }
    uint4 o;
    o.x = pack_bf2(acc[0], acc[1]); o.y = pack_bf2(acc[2], acc[3]); o.z = pack_bf2(acc[4], acc[5]); o.w = pack_bf2(acc[6], acc[7]);
    *reinterpret_cast<uint4*>(out + (size_t)t * D_POOL + POST_HALF * h + 8 * tid) = o;
    __syncthreads();
  }
}

// ------------------------------------------------------------------------------------------------
// Residual boundary. Grid T, 1024 threads, one row of 8192 columns per block, 8 columns per thread.
// branch holds the first branch_cols columns of the sublayer output, the others are zero. With weighted, branch is multiplied by post_w and rounded to bf16. It is divided by its RMS over all 8192 columns and rounded to bf16; new_stream = alpha * stream + beta * that; out = new_stream / its RMS * pre_w.
// ------------------------------------------------------------------------------------------------
constexpr int H_ROW = 8192;

__global__ void __launch_bounds__(1024) boundary_kernel(const bf16* __restrict__ branch, const float* __restrict__ stream, bf16* __restrict__ out, float* __restrict__ new_stream,
                                                        const bf16* __restrict__ post_w, const bf16* __restrict__ pre_w, const float* __restrict__ alpha, const float* __restrict__ beta,
                                                        int ld_branch, int branch_cols, int weighted, float post_eps, float pre_eps, int stream_is_input) {
  pdl_trigger();
  const int t = blockIdx.x, tid = threadIdx.x;
  __shared__ float red[32], red2[32];
  const int c0 = 8 * tid;
  const bool in_branch = c0 < branch_cols;
  uint4 pw = make_uint4(0, 0, 0, 0), prw;
  float4 al0, al1, be0, be1;
  prw = *reinterpret_cast<const uint4*>(pre_w + c0);
  if (weighted && in_branch) pw = *reinterpret_cast<const uint4*>(post_w + c0);
  al0 = *reinterpret_cast<const float4*>(alpha + c0);
  al1 = *reinterpret_cast<const float4*>(alpha + c0 + 4);
  be0 = *reinterpret_cast<const float4*>(beta + c0);
  be1 = *reinterpret_cast<const float4*>(beta + c0 + 4);
  float4 st0 = make_float4(0, 0, 0, 0), st1 = st0;
  if (stream_is_input) {
    st0 = *reinterpret_cast<const float4*>(stream + (size_t)t * H_ROW + c0);
    st1 = *reinterpret_cast<const float4*>(stream + (size_t)t * H_ROW + c0 + 4);
  }
  pdl_wait();
  if (!stream_is_input) {
    st0 = *reinterpret_cast<const float4*>(stream + (size_t)t * H_ROW + c0);
    st1 = *reinterpret_cast<const float4*>(stream + (size_t)t * H_ROW + c0 + 4);
  }
  float v[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = 0.f;
  if (in_branch) {
    const uint4 bv = *reinterpret_cast<const uint4*>(branch + (size_t)t * ld_branch + c0);
    const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w}, ww[4] = {pw.x, pw.y, pw.z, pw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[2 * i] = bf_lo(bw[i]);
      v[2 * i + 1] = bf_hi(bw[i]);
      if (weighted) {
        v[2 * i] = bf16_round(v[2 * i] * bf_lo(ww[i]));
        v[2 * i + 1] = bf16_round(v[2 * i + 1] * bf_hi(ww[i]));
      }
    }
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += v[i] * v[i];
  const float post_rstd = rsqrtf(block_sum(ss, red) * (1.f / H_ROW) + post_eps);
  const float al[8] = {al0.x, al0.y, al0.z, al0.w, al1.x, al1.y, al1.z, al1.w};
  const float be[8] = {be0.x, be0.y, be0.z, be0.w, be1.x, be1.y, be1.z, be1.w};
  const float st[8] = {st0.x, st0.y, st0.z, st0.w, st1.x, st1.y, st1.z, st1.w};
  float ns[8];
  float ss2 = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    ns[i] = al[i] * st[i] + be[i] * bf16_round(v[i] * post_rstd);
    ss2 += ns[i] * ns[i];
  }
  *reinterpret_cast<float4*>(new_stream + (size_t)t * H_ROW + c0) = make_float4(ns[0], ns[1], ns[2], ns[3]);
  *reinterpret_cast<float4*>(new_stream + (size_t)t * H_ROW + c0 + 4) = make_float4(ns[4], ns[5], ns[6], ns[7]);
  const float pre_rstd = rsqrtf(block_sum(ss2, red2) * (1.f / H_ROW) + pre_eps);
  const uint32_t pwv[4] = {prw.x, prw.y, prw.z, prw.w};
  uint4 o;
  o.x = pack_bf2(ns[0] * pre_rstd * bf_lo(pwv[0]), ns[1] * pre_rstd * bf_hi(pwv[0]));
  o.y = pack_bf2(ns[2] * pre_rstd * bf_lo(pwv[1]), ns[3] * pre_rstd * bf_hi(pwv[1]));
  o.z = pack_bf2(ns[4] * pre_rstd * bf_lo(pwv[2]), ns[5] * pre_rstd * bf_hi(pwv[2]));
  o.w = pack_bf2(ns[6] * pre_rstd * bf_lo(pwv[3]), ns[7] * pre_rstd * bf_hi(pwv[3]));
  *reinterpret_cast<uint4*>(out + (size_t)t * H_ROW + c0) = o;
}

template <typename... KArgs, typename... Args>
void launch(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool pdl, Args... args) {
  if (smem > 48 * 1024) cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}

}  // namespace

int route_launch(int64_t x, int64_t norm_w, int64_t bias, int64_t local_start, int64_t y, int64_t topk_w, int64_t topk_ids, int64_t local_ids, int64_t sorted, int64_t bexp,
                 int64_t nblk, int64_t counter, int64_t T, int64_t ld_x, int64_t bm, int64_t align, int64_t permute, double eps, double mult, double lo_scale, int64_t pdl, int64_t stream) {
  RouteParams p;
  p.x = reinterpret_cast<const bf16*>(x);
  p.norm_w = reinterpret_cast<const bf16*>(norm_w);
  p.bias = reinterpret_cast<const float*>(bias);
  p.local_start = reinterpret_cast<const int*>(local_start);
  p.y = reinterpret_cast<bf16*>(y);
  p.topk_w = reinterpret_cast<float*>(topk_w);
  p.topk_ids = reinterpret_cast<int*>(topk_ids);
  p.local_ids = reinterpret_cast<int*>(local_ids);
  p.sorted = reinterpret_cast<int*>(sorted);
  p.bexp = reinterpret_cast<int*>(bexp);
  p.nblk = reinterpret_cast<int*>(nblk);
  p.counter = reinterpret_cast<int*>(counter);
  p.T = (int)T; p.ld_x = (int)ld_x; p.bm = (int)bm; p.align = (int)align; p.permute = (int)permute;
  p.eps = (float)eps; p.mult = (float)mult; p.lo_scale = (float)lo_scale;
  if (align && T * TOPK > MAX_ROUTES) return -2;
  launch(route_kernel, dim3((unsigned)T, 2), dim3(256), 0, reinterpret_cast<cudaStream_t>(stream), pdl != 0, p);
  return (int)cudaGetLastError();
}

int post_launch(int64_t y, int64_t w, int64_t topk_w, int64_t local_ids, int64_t out, int64_t T, double eps, int64_t pdl, int64_t stream) {
  launch(post_kernel, dim3((unsigned)T), dim3(256), POST_SMEM, reinterpret_cast<cudaStream_t>(stream), pdl != 0, reinterpret_cast<const bf16*>(y), reinterpret_cast<const bf16*>(w),
         reinterpret_cast<const float*>(topk_w), reinterpret_cast<const int*>(local_ids), reinterpret_cast<bf16*>(out), (float)eps);
  return (int)cudaGetLastError();
}

int boundary_launch(int64_t branch, int64_t stream_in, int64_t out, int64_t new_stream, int64_t post_w, int64_t pre_w, int64_t alpha, int64_t beta, int64_t T, int64_t ld_branch,
                    int64_t branch_cols, int64_t weighted, double post_eps, double pre_eps, int64_t stream_is_input, int64_t pdl, int64_t stream) {
  launch(boundary_kernel, dim3((unsigned)T), dim3(1024), 0, reinterpret_cast<cudaStream_t>(stream), pdl != 0, reinterpret_cast<const bf16*>(branch), reinterpret_cast<const float*>(stream_in),
         reinterpret_cast<bf16*>(out), reinterpret_cast<float*>(new_stream), reinterpret_cast<const bf16*>(post_w), reinterpret_cast<const bf16*>(pre_w),
         reinterpret_cast<const float*>(alpha), reinterpret_cast<const float*>(beta), (int)ld_branch, (int)branch_cols, (int)weighted, (float)post_eps, (float)pre_eps, (int)stream_is_input);
  return (int)cudaGetLastError();
}
"""

_SMALL_CUDA_DECL = """
int route_launch(int64_t x, int64_t norm_w, int64_t bias, int64_t local_start, int64_t y, int64_t topk_w, int64_t topk_ids, int64_t local_ids, int64_t sorted, int64_t bexp, int64_t nblk, int64_t counter, int64_t T, int64_t ld_x, int64_t bm, int64_t align, int64_t permute, double eps, double mult, double lo_scale, int64_t pdl, int64_t stream);
int post_launch(int64_t y, int64_t w, int64_t topk_w, int64_t local_ids, int64_t out, int64_t T, double eps, int64_t pdl, int64_t stream);
int boundary_launch(int64_t branch, int64_t stream_in, int64_t out, int64_t new_stream, int64_t post_w, int64_t pre_w, int64_t alpha, int64_t beta, int64_t T, int64_t ld_branch, int64_t branch_cols, int64_t weighted, double post_eps, double pre_eps, int64_t stream_is_input, int64_t pdl, int64_t stream);
"""

SMALL_CUDA = False
SMALL_CUDA_MAX_T = 64  # the routing kernel sorts at most 512 routes in one block


def _build_small_cuda():
    """Compiles the small-kernel extension for this GPU. Returns the module, or None when it cannot be built; the Triton kernels then cover every shape."""
    if not SMALL_CUDA or not torch.cuda.is_available():
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major == 9 else "")
        return load_inline(
            name="okc_decode_small",
            cpp_sources=_SMALL_CUDA_DECL,
            cuda_sources=_SMALL_CUDA_SRC,
            functions=["route_launch", "post_launch", "boundary_launch"],
            extra_cuda_cflags=["-O3", "-gencode", f"arch=compute_{arch},code=sm_{arch}"],
            verbose=False,
        )
    except Exception as exc:
        print("CUDA small kernels unavailable:", exc)
        return None




def _small_ok(tokens: int) -> bool:
    return _SMALL_EXT is not None and tokens <= SMALL_CUDA_MAX_T


# CUDA GEMV over losslessly compressed BF16 weights, for up to 8 tokens, from muse_bf16_proj/cand_bf16_cu8.py. Each weight is stored in 12 bits: the low byte raw and a 4-bit code (sign and a 3-bit offset into a window of 8 consecutive values of the exponent's top 7 bits) that a byte permute rebuilds into the high byte; the few weights outside the window are corrected exactly in FP32. One CTA owns whole row tiles and the full K, a producer warp streams weights and x through a ring of shared-memory stages with bulk copies and mbarriers, and four warps decode and multiply on tensor cores.
_GEMV_CUDA_SRC = r"""#include <cstdint>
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
  int m, nout, nst, kx, flags;
  uint32_t ta, tb;
};

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// Asks L2 to fetch `bytes` (a multiple of 16) starting at `ptr`, without waiting for the data.
__device__ __forceinline__ void l2_prefetch(const void* ptr, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(ptr), "r"(bytes) : "memory");
#endif
}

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

// One CTA owns RT tiles of 16 weight rows and the whole K. Warps 0-3 multiply: KS = 4 / RT warps share a tile and take alternate 64-k blocks of each stage, with four independent accumulator chains per token tile. Warp 4 streams the weights into an NS-stage ring with one bulk copy per stage, and also the x rows when XG is false; with XG true the multiply warps read x straight from global memory one stage ahead. Warp 5 applies the exact escape corrections into shared memory. Bit 1 of flags selects XG, bit 16 the programmatic launch, and the bits above 8 give how many stages beyond the ring the producer asks L2 to fetch before the CTA waits for the previous kernel.
template <int MT, int RT, int U, int NS, bool XG>
__global__ void __launch_bounds__(192, 2) mb_kernel(const MParams p) {
  using L = Lay<MT, RT, U, NS, XG>;
  pdl_trigger();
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

  float acc[MT][4][4];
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
      pdl_wait();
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
    // The weights of the first NS stages do not depend on the previous kernel, so lane 0 issues them (and the L2 prefetch) before any lane reaches griddepcontrol.wait.
    auto weights = [&](int j) {
      const int sj = j % NS;
      copy_begin(&full[sj], L::STAGE_W);
      copy_bytes(smem + sj * L::STAGE_W, p.wq + ((size_t)j * ncta + cta) * L::STAGE_W, L::STAGE_W, &full[sj]);
      copy_end(&full[sj]);
    };
    if (lane == 0) {
      const int first = min(NS, p.nst);
      for (int j = 0; j < first; ++j) weights(j);
      const int pf = min(p.flags >> 8, p.nst - first);
      for (int q = 0; q < pf; ++q) l2_prefetch(p.wq + ((size_t)(first + q) * ncta + cta) * L::STAGE_W, L::STAGE_W);
    }
    int s = 0, rnd = 0;
    for (int j = 0; j < p.nst; ++j) {
      if (rnd > 0 && !mbar_wait(&empty[s], (rnd - 1) & 1)) break;
      if (lane == 0) {
        if (j >= NS) weights(j);
      } else if (!XG && lane <= NL) {
        if (j == 0) pdl_wait();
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
    pdl_wait();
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
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(192);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = (p.flags & 16) ? 1 : 0;
  cudaLaunchKernelEx(&cfg, kern, p);
}

template <int RT, int U, bool XG>
bool pick_ns(const MParams& p, int ns, int grid, cudaStream_t stream) {
  if (ns == 3) launch<1, RT, U, 3, XG>(p, grid, stream);
  else if (ns == 4) launch<1, RT, U, 4, XG>(p, grid, stream);
  else if (ns == 6) launch<1, RT, U, 6, XG>(p, grid, stream);
  else return false;
  return true;
}

}  // namespace

int mb_run(int64_t x, int64_t wq, int64_t ent, int64_t eoff, int64_t out, int64_t m, int64_t mt, int64_t rt, int64_t u, int64_t ns, int64_t ncta, int64_t nst, int64_t kx, int64_t nout,
           int64_t ta, int64_t tb, int64_t flags, int64_t stream) {
  MParams p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x);
  p.wq = reinterpret_cast<const unsigned char*>(wq);
  p.ent = reinterpret_cast<const int4*>(ent);
  p.eoff = reinterpret_cast<const int*>(eoff);
  p.out = reinterpret_cast<__nv_bfloat16*>(out);
  p.m = (int)m;
  p.nst = (int)nst;
  p.kx = (int)kx;
  p.nout = (int)nout;
  p.ta = (uint32_t)ta;
  p.tb = (uint32_t)tb;
  p.flags = (int)flags;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  bool ok = false;
  const bool xg = (p.flags & 1) != 0;
  if (mt == 1 && m <= 8) {
    if (rt == 1 && u == 8) ok = xg ? pick_ns<1, 8, true>(p, (int)ns, (int)ncta, st) : pick_ns<1, 8, false>(p, (int)ns, (int)ncta, st);
    else if (rt == 2 && u == 4) ok = xg ? pick_ns<2, 4, true>(p, (int)ns, (int)ncta, st) : pick_ns<2, 4, false>(p, (int)ns, (int)ncta, st);
  }
  if (!ok) return -1;
  return (int)cudaGetLastError();
}

// Reads `bytes` with 16-byte loads and no use of the data: the time of a kernel that only streams that many bytes from DRAM, to compare the GEMV against.
__global__ void stream_kernel(const int4* p, size_t n, int* out) {
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  int acc = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += 4 * stride) {
    int4 v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const size_t at = i + k * stride;
      if (at < n) asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v[k].x), "=r"(v[k].y), "=r"(v[k].z), "=r"(v[k].w) : "l"(p + at));
      else v[k] = make_int4(0, 0, 0, 0);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) acc ^= v[k].x ^ v[k].y ^ v[k].z ^ v[k].w;
  }
  if (acc == 0x5eed1234 && threadIdx.x == 1023) out[0] = acc;
}

int stream_run(int64_t p, int64_t bytes, int64_t out, int64_t grid, int64_t block, int64_t stream) {
  stream_kernel<<<(unsigned)grid, (unsigned)block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(reinterpret_cast<const int4*>(p), (size_t)bytes / 16, reinterpret_cast<int*>(out));
  return (int)cudaGetLastError();
}
"""

_GEMV_CUDA_DECL = """
int mb_run(int64_t x, int64_t wq, int64_t ent, int64_t eoff, int64_t out, int64_t m, int64_t mt, int64_t rt, int64_t u, int64_t ns, int64_t ncta, int64_t nst, int64_t kx, int64_t nout, int64_t ta, int64_t tb, int64_t flags, int64_t stream);
int stream_run(int64_t p, int64_t bytes, int64_t out, int64_t grid, int64_t block, int64_t stream);
"""

GEMV_CUDA = True
MB_TILE_ROWS = 16
MB_ITER_K = 64
MB_WINDOW = 8
MB_MAX_ESCAPE_SHARE = 1 / 200
MB_MAX_TOKENS = 8  # most tokens the GEMV takes: one tensor-core column group of 8; with more tokens the x traffic per CTA made it slower than the Triton GEMMs
MB_GEOMETRIES = ((1, 8), (2, 4))  # (row tiles per CTA, 64-k blocks per stage)
MB_STAGES = (3, 4, 6)


def _build_gemv_cuda():
    """Compiles the GEMV extension for this GPU. Returns the module, or None when it cannot be built; the Triton and cuBLAS GEMMs then cover every shape."""
    if not GEMV_CUDA or not torch.cuda.is_available():
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major == 9 else "")
        return load_inline(
            name="okc_decode_gemv",
            cpp_sources=_GEMV_CUDA_DECL,
            cuda_sources=_GEMV_CUDA_SRC,
            functions=["mb_run", "stream_run"],
            extra_cuda_cflags=["-O3", "-gencode", f"arch=compute_{arch},code=sm_{arch}"],
            verbose=False,
        )
    except Exception as exc:
        print("CUDA GEMV unavailable:", exc)
        return None




class MbPack:
    """A compressed weight arranged for the GEMV kernel: wq is [stage][cta][tile][block] bytes, ent / eoff the weights outside the code window sorted by CTA, ta / tb the high-byte table."""

    def __init__(self, wq, ent, eoff, ncta, nst, rt, u, k, ta, tb):
        self.wq, self.ent, self.eoff, self.ncta, self.nst, self.rt, self.u, self.k, self.ta, self.tb = wq, ent, eoff, ncta, nst, rt, u, k, ta, tb


def _mb_pack_weight(w: torch.Tensor):
    """Packs a bf16 [N, K] matrix into per (16-row tile, 64-k block) 1024 low bytes plus 512 bytes of 4-bit codes in the layout of the MMA A fragment. Returns (stream [nt, ki, 1536] uint8, nt, ki, k, ta, tb, rows, ks, delta), or None when too many weights fall outside the code window or a correction is not exact in FP32."""
    n, k = w.shape
    if n % MB_TILE_ROWS or k % MB_ITER_K:
        return None
    nt, ki = n // MB_TILE_ROWS, k // MB_ITER_K
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    pe = (u >> 8) & 0x7F
    hist = torch.bincount(pe.flatten(), minlength=128)
    cover = hist.unfold(0, MB_WINDOW, 1).sum(1)
    base = int(cover.argmax())
    if int(hist.sum() - cover[base]) > w.numel() * MB_MAX_ESCAPE_SHARE:
        return None
    sign = (u >> 15) & 1
    off = (pe - base).clamp_(0, MB_WINDOW - 1)
    code = ((sign << 3) | off).to(torch.uint8)
    dec = (sign << 15) | ((base + off) << 8) | (u & 0xFF)
    dec_f = ((dec ^ 0x8000) - 0x8000).to(torch.int16).view(torch.bfloat16).float()
    w_f = w.float()
    esc = (pe < base) | (pe > base + MB_WINDOW - 1)
    rows, ks = esc.nonzero(as_tuple=True)
    delta = w_f[rows, ks] - dec_f[rows, ks]
    if not bool(torch.isfinite(delta).all()) or not bool((dec_f[rows, ks] + delta == w_f[rows, ks]).all()) or not bool(((dec_f == w_f) | esc).all()):
        return None
    keep = delta != 0
    rows, ks, delta = rows[keep], ks[keep], delta[keep]
    low = (u & 0xFF).to(torch.uint8).view(nt, 2, 8, ki, 4, 4, 4).permute(0, 3, 1, 2, 4, 5, 6).reshape(nt, ki, 1024)
    c = code.view(nt, 2, 8, ki, 4, 4, 4).permute(0, 3, 2, 4, 1, 5, 6).reshape(nt, ki, 32, 2, 8, 2)
    codes = (c[..., 0] | (c[..., 1] << 4)).reshape(nt, ki, 512)
    ta = (base * 0x01010101 + 0x03020100) & 0xFFFFFFFF
    tb = (ta + 0x04040404) & 0xFFFFFFFF
    return torch.cat([low, codes], dim=2).contiguous(), nt, ki, k, ta, tb, rows, ks, delta


def _mb_layout(pack, rt: int, u: int):
    """Arranges a packed weight for CTAs of rt tiles and stages of u blocks: stage j of CTA c is one contiguous chunk. Returns None when the tiles or blocks do not divide evenly."""
    stream, nt, ki, k, ta, tb, prow, pks, pdelta = pack
    if nt % rt or ki % u:
        return None
    ncta, nst = nt // rt, ki // u
    wq = stream.view(ncta, rt, nst, u, 1536).permute(2, 0, 1, 3, 4).contiguous()
    cta = prow // (MB_TILE_ROWS * rt)
    order = torch.argsort(cta, stable=True)
    cta, rows, ks, delta = cta[order], prow[order], pks[order], pdelta[order]
    counts = torch.bincount(cta, minlength=ncta)
    eoff = torch.zeros(ncta + 1, dtype=torch.int32, device=wq.device)
    eoff[1:] = torch.cumsum(counts, 0)
    ent = torch.zeros((max(int(rows.numel()), 1), 4), dtype=torch.int32, device=wq.device)
    if rows.numel():
        ent[: rows.numel(), 0] = (rows - cta * MB_TILE_ROWS * rt).to(torch.int32)
        ent[: rows.numel(), 1] = ks.to(torch.int32)
        ent[: rows.numel(), 2] = delta.contiguous().view(torch.int32)
    return MbPack(wq, ent, eoff, ncta, nst, rt, u, k, ta, tb)


def _mb_smem(rt: int, u: int, ns: int, m: int, xg: int) -> int:
    """Shared memory bytes of the GEMV kernel for rt tiles per CTA, u blocks per stage, ns ring stages and m tokens; xg 1 reads x from global memory instead of staging it."""
    stage_x = 0 if xg else (m * (u * 128 + 16) + 127) // 128 * 128
    mt = 1 if m <= 8 else 2 if m <= 16 else 4
    return ns * rt * u * 1536 + ns * stage_x + 16 * ns + rt * 16 * 8 * mt * 4


def _mb_run(x: torch.Tensor, mp: MbPack, nout: int, ns: int, pdl: bool, prefetch_stages: int = 0, x_from_global: int = 0) -> torch.Tensor:
    """Runs the GEMV on x [m, K], m <= 8. prefetch_stages is how many stages beyond the ring each CTA asks L2 to fetch before it waits for the previous kernel; x_from_global 1 makes the multiply warps read x straight from global memory instead of through the ring."""
    out = torch.empty((x.shape[0], nout), dtype=torch.bfloat16, device=x.device)
    status = _GEMV_EXT.mb_run(x.data_ptr(), mp.wq.data_ptr(), mp.ent.data_ptr(), mp.eoff.data_ptr(), out.data_ptr(), x.shape[0], 1 if x.shape[0] <= 8 else 2 if x.shape[0] <= 16 else 4, mp.rt, mp.u, ns, mp.ncta, mp.nst, mp.k, nout,
                              mp.ta, mp.tb, (16 if pdl else 0) | x_from_global | (prefetch_stages << 8), torch.cuda.current_stream().cuda_stream)
    assert status == 0, status
    return out


# CUDA split-KV decode attention (q_len 1 on full layers), from muse_attention_decode/cand_attn_cu10.py: QK-norm, RoPE, FP8 cache write, attention, merge, per-head RMSNorm and gate in one kernel.
_ATTN_CUDA_SRC = r"""#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace {

#define DEVI __device__ __forceinline__

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// Copies 16 bytes global -> shared; src_bytes = 0 fills the 16 bytes with zeros and reads nothing.
DEVI void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
DEVI void cp_async4(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

DEVI float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}

// Software e4m3 -> f16 for GPUs without the convert instruction (the local SM86 test GPU). Two bytes in the low 16 bits of x give a f16x2 (low byte in the low half).
DEVI uint32_t sw_e4m3x2_to_h2(uint32_t x) {
  uint32_t b0 = x & 0xffu, b1 = (x >> 8) & 0xffu;
  uint32_t h = (((b0 & 0x80u) << 8) | ((b0 & 0x7fu) << 7)) | ((((b1 & 0x80u) << 8) | ((b1 & 0x7fu) << 7)) << 16);
  __half2 r = __hmul2(*reinterpret_cast<__half2*>(&h), __float2half2_rn(256.f));
  return *reinterpret_cast<uint32_t*>(&r);
}
// The two e4m3 bytes in the low / high half of x as a f16x2.
DEVI uint32_t cvt_lo(uint32_t x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t r;
  asm("{\n.reg .b16 lo, hi;\nmov.b32 {lo, hi}, %1;\ncvt.rn.f16x2.e4m3x2 %0, lo;\n}" : "=r"(r) : "r"(x));
  return r;
#else
  return sw_e4m3x2_to_h2(x & 0xffffu);
#endif
}
DEVI uint32_t cvt_hi(uint32_t x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t r;
  asm("{\n.reg .b16 lo, hi;\nmov.b32 {lo, hi}, %1;\ncvt.rn.f16x2.e4m3x2 %0, hi;\n}" : "=r"(r) : "r"(x));
  return r;
#else
  return sw_e4m3x2_to_h2(x >> 16);
#endif
}

DEVI void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

DEVI uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}

DEVI void red_add4(float* a, float x, float y, float z, float w) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
#else
  atomicAdd(a, x);
  atomicAdd(a + 1, y);
  atomicAdd(a + 2, z);
  atomicAdd(a + 3, w);
#endif
}

DEVI void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
DEVI void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

DEVI float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

constexpr float NEG_BIG = -1e30f;

DEVI void fast_sincos(float ang, float* s, float* c) {
  // Range reduction in double, then the hardware sine and cosine on |r| <= pi.
  const double a = (double)ang;
  const double k = rint(a * 0.15915494309189535);
  const float r = (float)(a - k * 6.283185307179586);
  *s = __sinf(r);
  *c = __cosf(r);
}
// Orders this thread's earlier writes (and the writes of threads that synchronized with it) before its later atomic, or an earlier atomic before its later reads, at device scope.
DEVI void fence_gpu() { asm volatile("fence.acq_rel.gpu;\n" ::: "memory"); }
DEVI void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
DEVI float bf16_round(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
DEVI uint32_t pack_bf2(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}
DEVI float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
DEVI float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
DEVI uint8_t to_e4m3(float x) { return (uint8_t)__nv_cvt_float_to_fp8(fminf(fmaxf(x, -448.f), 448.f), __NV_SATFINITE, __NV_E4M3); }

// ------------------------------------------------------------------------------------------------
// Splitting the lines of all requests over the grid. cum[b] is the first offset of request b's line and cum[B] the total, both in keys.
// By default CTA i of N takes the i-th equal slice of the whole line, so a slice can cover the end of one request and the start of the next. With whole_requests, each request instead gets its own CTAs when every request can have at least one: the first CTA of request b is cum[b] N / total rounded to the nearest integer, and the request's line is split evenly over its CTAs.
// ------------------------------------------------------------------------------------------------
DEVI int first_cta_of(int line_offset, float ctas_per_key) { return (int)((float)line_offset * ctas_per_key + 0.5f); }

// Run by one warp: turns the lengths in cum[1..B] into prefix sums and writes to *aligned whether every request gets CTAs of its own.
DEVI void line_prefix_sum(int* cum, int B, int lane, int grid_x, bool whole_requests, int* aligned) {
  int carry = 0;
  for (int base = 0; base < B; base += 32) {
    int v = (base + lane < B) ? cum[base + lane + 1] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int t = __shfl_up_sync(0xffffffffu, v, o);
      if (lane >= o) v += t;
    }
    v += carry;
    if (base + lane < B) cum[base + lane + 1] = v;
    carry = __shfl_sync(0xffffffffu, v, 31);
  }
  __syncwarp();
  bool every_request_has_a_cta = whole_requests;
  if (whole_requests) {
    const float ctas_per_key = (float)grid_x / (float)carry;
    for (int base = 0; base < B; base += 32) {
      const int i = base + lane;
      if (i < B) every_request_has_a_cta &= first_cta_of(cum[i + 1], ctas_per_key) > first_cta_of(cum[i], ctas_per_key);
    }
    every_request_has_a_cta = __all_sync(0xffffffffu, every_request_has_a_cta);
  }
  if (lane == 0) *aligned = every_request_has_a_cta;
}

// This CTA's slice [a_lo, a_hi) of the line and the first request b it touches. Returns false when the slice is empty.
DEVI bool cta_slice(const int* cum, int B, bool aligned, long long& a_lo, long long& a_hi, int& b) {
  const int x = blockIdx.x, grid_x = gridDim.x;
  int lo = 0, hi = B - 1;
  if (aligned) {
    const float ctas_per_key = (float)grid_x / (float)cum[B];
    while (lo < hi) {
      const int mid = (lo + hi + 1) >> 1;
      if (first_cta_of(cum[mid], ctas_per_key) <= x) lo = mid; else hi = mid - 1;
    }
    const int first = first_cta_of(cum[lo], ctas_per_key);
    const int n = first_cta_of(cum[lo + 1], ctas_per_key) - first;
    const long long len = cum[lo + 1] - cum[lo];
    a_lo = cum[lo] + len * (x - first) / n;
    a_hi = cum[lo] + len * (x - first + 1) / n;
  } else {
    const long long total = cum[B];
    a_lo = (long long)x * total / grid_x;
    a_hi = (long long)(x + 1) * total / grid_x;
    while (lo < hi) {
      const int mid = (lo + hi + 1) >> 1;
      if (cum[mid] <= a_lo) lo = mid; else hi = mid - 1;
    }
  }
  b = lo;
  return a_lo < a_hi;
}

// ------------------------------------------------------------------------------------------------
// Decode attention (q_len 1). One unit of work is a request and a pair of kv heads, i.e. 16 query heads (rows 0-7: head 0 of the pair, rows 8-15: head 1).
// Every request contributes a line of (cached keys in its range) + 1 elements, the last being the step's own new key. The lines of all requests are laid end to end, and CTA i of N takes the i-th equal slice of that line.
// Inside a CTA, each warp takes every NW-th group of 16 cached keys, gathers it into a private ring of S stages with cp.async, and keeps its own online softmax. The CTA whose slice holds a request's last element also normalizes and rotates the new key, stores it in the cache and attends to it from shared memory.
// At the end of a request's slice the warps' partial sums are added in shared memory, added into a global per-request accumulator with red.add (weights are 2^logit, no shared maximum), and the CTA that completes the request normalizes it and writes the gated output.
// ------------------------------------------------------------------------------------------------
struct DecodeParams {
  const __nv_bfloat16* qkv;
  const int* seq_lens;
  const int* page_table;
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const float* k_scale;
  const float* v_scale;
  float* ws_acc;
  float* ws_l;
  int* ws_cnt;
  __nv_bfloat16* out;
  int B, hq, hkv, pt_stride, page_log2, window, ld_qkv, gate_off, rope, scaled;
  float scale_log2;
  float rope_log2_theta;
  float eps;
  long long* dbg;  // optional per-CTA timeline: [cta][16] (null when not profiling)
};

constexpr int STAGE_BYTES = 4096;  // 16 keys: K 2048 bytes then V 2048 bytes, 128-byte rows

template <int NW, int S>
struct Layout {
  static constexpr int LA = S - 1;           // groups of keys in flight behind the one being computed
  static constexpr int SR = 2 * LA + 2;      // groups of page-table entries buffered per warp
  static constexpr int RING = NW * S * STAGE_BYTES;
  static constexpr int SLOTS = NW * SR * 16 * 4;
  static size_t smem_bytes(int B) { return (size_t)RING + SLOTS + (size_t)(2 * B + 2) * 4 + 256; }
};

template <int NW, int S>
__global__ void __launch_bounds__(NW * 32, 1) decode_kernel(const DecodeParams p) {
  using LY = Layout<NW, S>;
  constexpr int NT = NW * 32;
  constexpr int LA = LY::LA;
  constexpr int SR = LY::SR;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* ring = smem;
  int* slotbuf = reinterpret_cast<int*>(smem + LY::RING);
  int* cum = reinterpret_cast<int*>(smem + LY::RING + LY::SLOTS);  // cum[b] = first line offset of request b, B + 1 entries
  int* kst = cum + p.B + 1;                                        // kst[b] = position of request b's first scanned key
  float* rope_tab = reinterpret_cast<float*>(kst + p.B + 1);       // cos, sin of the new key's position times each of the 32 rotation frequencies
  __shared__ int s_flag, s_aligned;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, c = lane & 3;
  const int B = p.B;
  const int pair = blockIdx.y;
  const int npairs = p.hkv >> 1;
  const long long t_entry = clock64();
  const float k_scale = *p.k_scale, v_scale = *p.v_scale;
  long long* dbg = p.dbg ? p.dbg + (size_t)(blockIdx.y * gridDim.x + blockIdx.x) * 16 : nullptr;
  if (dbg && tid == 0) {
    unsigned long long gt;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(gt));
    dbg[0] = (long long)gt;
  }
int b_first = -1;
#define STAMP(k) do { if (dbg && tid == 0 && (b_first < 0 || b == b_first)) dbg[k] = clock64() - t_entry; } while (0)

  // Lengths of the lines and their prefix sums.
  for (int b = tid; b < B; b += NT) {
    const int end = p.seq_lens[b] + 1;
    const int start = p.window > 0 ? max(end - p.window, 0) : 0;
    kst[b] = start;
    cum[b + 1] = end - start;
  }
  if (tid == 0) cum[0] = 0;
  __syncthreads();
  if (warp == 0) line_prefix_sum(cum, B, lane, gridDim.x, p.window > 0, &s_aligned);
  __syncthreads();
  long long a_lo, a_hi;
  int b;
  if (!cta_slice(cum, B, s_aligned != 0, a_lo, a_hi, b)) return;
  if (dbg && tid == 0) dbg[1] = clock64() - t_entry;

  b_first = b;

  const float sl = p.scale_log2 * k_scale;
  const int page_mask = (1 << p.page_log2) - 1;
  const size_t row_bytes = (size_t)p.hkv * 64;

  uint8_t* wring = ring + warp * S * STAGE_BYTES;
  int* wslots = slotbuf + warp * SR * 16;
  const uint32_t wring_u = smem_u32(wring);

  // Destination offsets of this lane's 16-byte pieces: row r = (lane >> 3) + 4 m, chunk = lane & 7 stored at chunk ^ (r & 7).
  uint32_t dst_off[4];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int r = (lane >> 3) + 4 * m;
    dst_off[m] = r * 128 + (((lane & 7) ^ (r & 7)) << 4);
  }

  for (; b < B && cum[b] < a_hi; ++b) {
    const int line_n = cum[b + 1] - cum[b];           // cached keys + the new key
    const int seg_lo = (int)(max(a_lo, (long long)cum[b]) - cum[b]);
    const int seg_hi = (int)(min(a_hi, (long long)cum[b + 1]) - cum[b]);
    const int seg_n = seg_hi - seg_lo;
    const bool has_new = seg_hi == line_n;
    const int cache_n = seg_n - (has_new ? 1 : 0);    // cached keys in this slice
    const int n_groups = (cache_n + 15) >> 4;
    const int n_my = n_groups > warp ? (n_groups - warp + NW - 1) / NW : 0;
    const int pos0 = kst[b] + seg_lo;
    const int seq = kst[b] + line_n - 1;              // the new key's position
    const int* pt = p.page_table + (size_t)b * p.pt_stride;
    const int req = b * npairs + pair;

    // Page-table entries of group i of this warp (keys pos0 + 16 (warp + NW i) + lane, lanes 0-15), into slot ring entry i % SR.
    auto issue_slots = [&](int i) {
      if (i < n_my && lane < 16) {
        const int kk = 16 * (warp + NW * i) + lane;
        cp_async4(smem_u32(wslots + (i % SR) * 16 + lane), pt + ((pos0 + kk) >> p.page_log2), kk < cache_n ? 4 : 0);
      }
    };
    // K and V rows of group i into ring stage i % S.
    auto issue_kv = [&](int i) {
      if (i < n_my) {
        const uint32_t stage = wring_u + (i % S) * STAGE_BYTES;
        const int* sl_i = wslots + (i % SR) * 16;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const int r = (lane >> 3) + 4 * m;
          const int kk = 16 * (warp + NW * i) + r;
          const int ok = kk < cache_n ? 16 : 0;
          const int tbl = sl_i[r];
          const size_t slot = ((size_t)tbl << p.page_log2) + ((pos0 + kk) & page_mask);
          const size_t off = slot * row_bytes + (size_t)pair * 128 + (lane & 7) * 16;
          cp_async16(stage + dst_off[m], ok ? (const void*)(p.k_cache + off) : (const void*)p.k_cache, ok);
          cp_async16(stage + 2048 + dst_off[m], ok ? (const void*)(p.v_cache + off) : (const void*)p.v_cache, ok);
        }
      }
    };

    for (int i = 0; i < 2 * LA + 1; ++i) issue_slots(i);
    cp_commit();
    // The gate rows of this request and pair are read by whichever CTA finishes the request; pulling them into L2 now hides their DRAM latency.
    if (warp == 0 && lane < 16) prefetch_l2(p.qkv + (size_t)b * p.ld_qkv + p.gate_off + (pair * 16 + lane) * 64);

    // The raw new key and value of the two kv heads, loaded now so that their latency hides behind the page-table loads. Lane l of warp 0 holds dims 4 (l & 15)..+3 of head l >> 4.
    uint2 kraw = make_uint2(0, 0), vraw = make_uint2(0, 0);
    if (has_new && warp == 0) {
      const size_t base = (size_t)b * p.ld_qkv + (size_t)(p.hq + pair * 2 + (lane >> 4)) * 64 + 4 * (lane & 15);
      kraw = *reinterpret_cast<const uint2*>(p.qkv + base);
      vraw = *reinterpret_cast<const uint2*>(p.qkv + base + (size_t)p.hkv * 64);
    }

    // Query row of this thread, loaded first so that its DRAM latency overlaps the RoPE table below. Thread (g, c) owns dims [32 c, 32 c + 32) of the 128-wide concatenation of the pair's two kv heads (c >> 1 is the head). Its query row is normalized, rounded to bf16, rotated by RoPE on sliding layers and rounded to f16.
    const int hh = c >> 1;
    uint32_t rw[16];
    {
      const uint4* qrow = reinterpret_cast<const uint4*>(p.qkv + (size_t)b * p.ld_qkv + (pair * 16 + hh * 8 + g) * 64 + (c & 1) * 32);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint4 v = qrow[k];
        rw[4 * k] = v.x; rw[4 * k + 1] = v.y; rw[4 * k + 2] = v.z; rw[4 * k + 3] = v.w;
      }
    }

    if (p.rope) {
      if (warp == 0) {
        float sn, cs;
        fast_sincos((float)seq * exp2f((float)lane * (-2.f / 64.f) * p.rope_log2_theta), &sn, &cs);
        rope_tab[2 * lane] = cs;
        rope_tab[2 * lane + 1] = sn;
      }
      __syncthreads();
    }

    uint32_t qa[8][4];
    {
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < 16; ++k) ss += bf_lo(rw[k]) * bf_lo(rw[k]) + bf_hi(rw[k]) * bf_hi(rw[k]);
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
      uint32_t qw[16];
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        float y0 = bf16_round(bf_lo(rw[k]) * rstd), y1 = bf16_round(bf_hi(rw[k]) * rstd);
        if (p.rope) {
          const float2 t = *reinterpret_cast<const float2*>(rope_tab + 2 * ((c & 1) * 16 + k));
          const float cs = t.x, sn = t.y;
          const float r0 = y0 * cs - y1 * sn;
          const float r1 = y0 * sn + y1 * cs;
          y0 = r0;
          y1 = r1;
        }
        qw[k] = pack_h2(y0, y1);
      }
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        qa[s][0] = hh == 0 ? qw[2 * s] : 0u;
        qa[s][1] = hh == 1 ? qw[2 * s] : 0u;
        qa[s][2] = hh == 0 ? qw[2 * s + 1] : 0u;
        qa[s][3] = hh == 1 ? qw[2 * s + 1] : 0u;
      }
    }

    float m_r[2] = {NEG_BIG, NEG_BIG};
    float l_r[2] = {0.f, 0.f};
    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) { acc[n][0] = 0.f; acc[n][1] = 0.f; acc[n][2] = 0.f; acc[n][3] = 0.f; }

    // One group of 16 keys (K and V stage in shared memory, the first nvalid rows are real) into the warp's softmax state.
    auto do_group = [&](const uint8_t* Ks, const uint8_t* Vs, int nvalid) {
      // Scores of the group's 16 keys against the 16 query rows: two 8-key tiles, 8 steps of 16 dims each.
      float sc[2][4];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        float sa[2][4];
#pragma unroll
        for (int e = 0; e < 4; ++e) { sa[0][e] = 0.f; sa[1][e] = 0.f; }
        const uint8_t* rp = Ks + (8 * j + g) * 128;
        const uint4 w0 = *reinterpret_cast<const uint4*>(rp + (((2 * c) ^ g) << 4));
        const uint4 w1 = *reinterpret_cast<const uint4*>(rp + (((2 * c + 1) ^ g) << 4));
        const uint32_t wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int t = 0; t < 8; ++t) mma16816(sa[t & 1], qa[t][0], qa[t][1], qa[t][2], qa[t][3], cvt_lo(wv[t]), cvt_hi(wv[t]));
#pragma unroll
        for (int e = 0; e < 4; ++e) sc[j][e] = sa[0][e] + sa[1][e];
      }
      if (nvalid < 16) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
          for (int e = 0; e < 4; ++e)
            if (8 * j + 2 * c + (e & 1) >= nvalid) sc[j][e] = -INFINITY;
      }

      // Online softmax per row (row g: sc[.][0..1], row g + 8: sc[.][2..3]), with the maximum shared by the 4 threads of the quad.
      float mx0 = fmaxf(fmaxf(sc[0][0], sc[0][1]), fmaxf(sc[1][0], sc[1][1]));
      float mx1 = fmaxf(fmaxf(sc[0][2], sc[0][3]), fmaxf(sc[1][2], sc[1][3]));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
      const float mn0 = fmaxf(m_r[0], mx0 * sl), mn1 = fmaxf(m_r[1], mx1 * sl);
      const float al0 = ex2(m_r[0] - mn0), al1 = ex2(m_r[1] - mn1);
      m_r[0] = mn0;
      m_r[1] = mn1;
      float pr[2][4];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        pr[j][0] = ex2(fmaf(sc[j][0], sl, -mn0));
        pr[j][1] = ex2(fmaf(sc[j][1], sl, -mn0));
        pr[j][2] = ex2(fmaf(sc[j][2], sl, -mn1));
        pr[j][3] = ex2(fmaf(sc[j][3], sl, -mn1));
      }
      l_r[0] = l_r[0] * al0 + ((pr[0][0] + pr[0][1]) + (pr[1][0] + pr[1][1]));
      l_r[1] = l_r[1] * al1 + ((pr[0][2] + pr[0][3]) + (pr[1][2] + pr[1][3]));
      const uint32_t pa0 = pack_h2(pr[0][0], pr[0][1]), pa1 = pack_h2(pr[0][2], pr[0][3]);
      const uint32_t pa2 = pack_h2(pr[1][0], pr[1][1]), pa3 = pack_h2(pr[1][2], pr[1][3]);
#pragma unroll
      for (int n = 0; n < 8; ++n) { acc[n][0] *= al0; acc[n][1] *= al0; }
#pragma unroll
      for (int n = 8; n < 16; ++n) { acc[n][2] *= al1; acc[n][3] *= al1; }

      // P times V. Thread (g, c) supplies the values of keys 2c, 2c+1 (b0) and 2c+8, 2c+9 (b1) for dims 8 g + jj, jj = 0..7 (the dims of a head are spread over the n-tiles this way).
#pragma unroll
      for (int hd = 0; hd < 2; ++hd) {
        const int cb = 4 * hd + (g >> 1);
        const int ho = (g & 1) * 8;
        const uint2 ua = *reinterpret_cast<const uint2*>(Vs + (2 * c) * 128 + ((cb ^ ((2 * c) & 7)) << 4) + ho);
        const uint2 ub = *reinterpret_cast<const uint2*>(Vs + (2 * c + 1) * 128 + ((cb ^ ((2 * c + 1) & 7)) << 4) + ho);
        const uint2 uc = *reinterpret_cast<const uint2*>(Vs + (2 * c + 8) * 128 + ((cb ^ ((2 * c) & 7)) << 4) + ho);
        const uint2 ud = *reinterpret_cast<const uint2*>(Vs + (2 * c + 9) * 128 + ((cb ^ ((2 * c + 1) & 7)) << 4) + ho);
#pragma unroll
        for (int w = 0; w < 2; ++w) {
          const uint32_t xa = w ? ua.y : ua.x, xb = w ? ub.y : ub.x, xc = w ? uc.y : uc.x, xd = w ? ud.y : ud.x;
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const uint32_t sel = q ? 0x7362u : 0x5140u;
            const uint32_t t0 = prmt(xa, xb, sel), t1 = prmt(xc, xd, sel);
            const int jj = 4 * w + 2 * q;
            mma16816(acc[8 * hd + jj], pa0, pa1, pa2, pa3, cvt_lo(t0), cvt_lo(t1));
            mma16816(acc[8 * hd + jj + 1], pa0, pa1, pa2, pa3, cvt_hi(t0), cvt_hi(t1));
          }
        }
      }
    };

    STAMP(2);
    cp_wait<0>();
    __syncwarp();
    STAMP(3);
    if (!(n_my == 0)) {
      for (int i = 0; i < LA; ++i) { issue_kv(i); cp_commit(); }
    }
    STAMP(13);

    for (int i = 0; i < n_my; ++i) {
      issue_kv(i + LA);
      issue_slots(i + 2 * LA + 1);
      cp_commit();
      cp_wait<LA>();
      __syncwarp();
      if (i == 0) STAMP(14);
      const uint8_t* Ks = wring + (i % S) * STAGE_BYTES;
      do_group(Ks, Ks + 2048, min(16, cache_n - 16 * (warp + NW * i)));
      __syncwarp();
      if (i == 0) STAMP(15);
    }
    cp_wait<0>();
    __syncwarp();
    STAMP(4);

    // The step's own key and value: normalized and rotated like the query, rounded to e4m3, stored in the cache and attended to as a group of one key.
    if (has_new && warp == 0) {
      const int hh = lane >> 4;
      float k0 = bf_lo(kraw.x), k1 = bf_hi(kraw.x), k2 = bf_lo(kraw.y), k3 = bf_hi(kraw.y);
      float ss = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
      float y[4] = {bf16_round(k0 * rstd), bf16_round(k1 * rstd), bf16_round(k2 * rstd), bf16_round(k3 * rstd)};
      if (p.rope) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const float2 t = *reinterpret_cast<const float2*>(rope_tab + 2 * (2 * (lane & 15) + k));
          const float cs = t.x, sn = t.y;
          const float r0 = y[2 * k] * cs - y[2 * k + 1] * sn;
          const float r1 = y[2 * k] * sn + y[2 * k + 1] * cs;
          y[2 * k] = r0;
          y[2 * k + 1] = r1;
        }
      }
      float vv[4] = {bf_lo(vraw.x), bf_hi(vraw.x), bf_lo(vraw.y), bf_hi(vraw.y)};
      if (p.scaled) {
        const float ik = 1.f / k_scale, iv = 1.f / v_scale;
#pragma unroll
        for (int k = 0; k < 4; ++k) { y[k] *= ik; vv[k] *= iv; }
      }
      uint32_t kw = 0, vw = 0;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        kw |= (uint32_t)to_e4m3(y[k]) << (8 * k);
        vw |= (uint32_t)to_e4m3(vv[k]) << (8 * k);
      }
      const int64_t loc = p.cache_loc[b];
      if (loc >= 0) {
        const size_t off = (size_t)loc * row_bytes + (size_t)(pair * 2 + hh) * 64 + 4 * (lane & 15);
        *reinterpret_cast<uint32_t*>(p.k_cache + off) = kw;
        *reinterpret_cast<uint32_t*>(p.v_cache + off) = vw;
      }
      // Stage: row 0 holds the key, the other 15 rows are zero. Row 0 is not swizzled (row & 7 = 0): head hh occupies chunks 4 hh .. 4 hh + 3.
      uint4* z = reinterpret_cast<uint4*>(wring);
#pragma unroll
      for (int k = 0; k < 8; ++k) z[lane + 32 * k] = make_uint4(0, 0, 0, 0);
      __syncwarp();
      *reinterpret_cast<uint32_t*>(wring + hh * 64 + 4 * (lane & 15)) = kw;
      *reinterpret_cast<uint32_t*>(wring + 2048 + hh * 64 + 4 * (lane & 15)) = vw;
      __syncwarp();
      do_group(wring, wring + 2048, 1);
    }

    // ---- end of the request's slice: add the warps' partial sums, add them into the request's accumulator, and finish the request if this was the last slice ----
    STAMP(5);
    __syncwarp();
    l_r[0] += __shfl_xor_sync(0xffffffffu, l_r[0], 1);
    l_r[1] += __shfl_xor_sync(0xffffffffu, l_r[1], 1);
    l_r[0] += __shfl_xor_sync(0xffffffffu, l_r[0], 2);
    l_r[1] += __shfl_xor_sync(0xffffffffu, l_r[1], 2);
    const float e0 = ex2(m_r[0]), e1 = ex2(m_r[1]);
    float* dump = reinterpret_cast<float*>(wring);
    float* ldump = reinterpret_cast<float*>(wring + 4096);
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      dump[g * 64 + 16 * c + jj] = acc[jj][0] * e0;
      dump[g * 64 + 16 * c + 8 + jj] = acc[jj][1] * e0;
      dump[(8 + g) * 64 + 16 * c + jj] = acc[8 + jj][2] * e1;
      dump[(8 + g) * 64 + 16 * c + 8 + jj] = acc[8 + jj][3] * e1;
    }
    if (c == 0) {
      ldump[g] = l_r[0] * e0;
      ldump[8 + g] = l_r[1] * e1;
    }
    __syncthreads();
    STAMP(6);
    float* wsa = p.ws_acc + (size_t)req * 1024;
    for (int idx = tid; idx < 256; idx += NT) {
      float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int w = 0; w < NW; ++w) {
        const float4 v = reinterpret_cast<const float4*>(ring + w * S * STAGE_BYTES)[idx];
        a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
      }
      red_add4(wsa + idx * 4, a.x, a.y, a.z, a.w);
    }
    if (tid < 16) {
      float a = 0.f;
#pragma unroll
      for (int w = 0; w < NW; ++w) a += reinterpret_cast<const float*>(ring + w * S * STAGE_BYTES + 4096)[tid];
      atomicAdd(p.ws_l + (size_t)req * 16 + tid, a);
    }
    __syncthreads();
    STAMP(7);
    if (tid == 0) {
      fence_gpu();
      STAMP(8);
      const int old = atomicAdd(p.ws_cnt + req, seg_n);
      s_flag = (old + seg_n == line_n);
    }
    __syncthreads();
    STAMP(9);
    if (s_flag) {
      // Rows are finished 4 dims per lane, two rows per warp. The gate is loaded before the fence so that it overlaps the accumulator reads.
      const int sub = lane & 15;
      for (int r = 2 * warp + (lane >> 4); r < 16; r += 2 * NW) {
        const int qh = pair * 16 + r;
        const uint2 gt = *reinterpret_cast<const uint2*>(p.qkv + (size_t)b * p.ld_qkv + p.gate_off + qh * 64 + 4 * sub);
        fence_gpu();
        const float4 a = __ldcg(reinterpret_cast<const float4*>(wsa + r * 64 + 4 * sub));
        const float l = __ldcg(p.ws_l + (size_t)req * 16 + r);
        const float scale = v_scale / l;
        const float o0 = bf16_round(a.x * scale), o1 = bf16_round(a.y * scale), o2 = bf16_round(a.z * scale), o3 = bf16_round(a.w * scale);
        float ss = o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
        const float y0 = o0 * rstd / (1.f + __expf(-bf_lo(gt.x)));
        const float y1 = o1 * rstd / (1.f + __expf(-bf_hi(gt.x)));
        const float y2 = o2 * rstd / (1.f + __expf(-bf_lo(gt.y)));
        const float y3 = o3 * rstd / (1.f + __expf(-bf_hi(gt.y)));
        *reinterpret_cast<uint2*>(p.out + (size_t)b * p.hq * 64 + qh * 64 + 4 * sub) = make_uint2(pack_bf2(y0, y1), pack_bf2(y2, y3));
        *reinterpret_cast<float4*>(wsa + r * 64 + 4 * sub) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (sub == 0) p.ws_l[(size_t)req * 16 + r] = 0.f;
      }
      if (tid == 0) p.ws_cnt[req] = 0;
    }
    __syncthreads();
    STAMP(10);
    if (dbg && tid == 0) {
      unsigned long long gt;
      asm volatile("mov.u64 %0, %globaltimer;" : "=l"(gt));
      dbg[12] = (long long)gt;
      if (s_flag) dbg[11] = clock64() - t_entry;
    }
  }
}

template <int NW, int S>
void run_decode(const DecodeParams& p, int grid_x, int grid_y, cudaStream_t stream) {
  const size_t smem = Layout<NW, S>::smem_bytes(p.B);
  cudaFuncSetAttribute(decode_kernel<NW, S>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  decode_kernel<NW, S><<<dim3(grid_x, grid_y, 1), NW * 32, smem, stream>>>(p);
}

}  // namespace

int decode_launch(int64_t qkv, int64_t seq_lens, int64_t page_table, int64_t cache_loc, int64_t k_cache, int64_t v_cache, int64_t k_scale,
                  int64_t v_scale, int64_t ws_acc, int64_t ws_l, int64_t ws_cnt, int64_t out, int64_t B, int64_t hq, int64_t hkv,
                  int64_t pt_stride, int64_t page_log2, int64_t window, int64_t ld_qkv, int64_t gate_off, int64_t rope, double rope_theta,
                  int64_t scaled, double scale_log2, double eps, int64_t grid_x, int64_t nw, int64_t stages, int64_t dbg, int64_t stream) {
  DecodeParams p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv);
  p.seq_lens = reinterpret_cast<const int*>(seq_lens);
  p.page_table = reinterpret_cast<const int*>(page_table);
  p.cache_loc = reinterpret_cast<const int64_t*>(cache_loc);
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache);
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache);
  p.k_scale = reinterpret_cast<const float*>(k_scale);
  p.v_scale = reinterpret_cast<const float*>(v_scale);
  p.ws_acc = reinterpret_cast<float*>(ws_acc);
  p.ws_l = reinterpret_cast<float*>(ws_l);
  p.ws_cnt = reinterpret_cast<int*>(ws_cnt);
  p.out = reinterpret_cast<__nv_bfloat16*>(out);
  p.B = (int)B; p.hq = (int)hq; p.hkv = (int)hkv; p.pt_stride = (int)pt_stride; p.page_log2 = (int)page_log2;
  p.window = (int)window; p.ld_qkv = (int)ld_qkv; p.gate_off = (int)gate_off; p.rope = (int)rope; p.scaled = (int)scaled;
  p.scale_log2 = (float)scale_log2; p.rope_log2_theta = rope ? (float)std::log2(rope_theta) : 0.f; p.eps = (float)eps;
  p.dbg = reinterpret_cast<long long*>(dbg);
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  const int gy = (int)(hkv / 2);
  if (false) {}
#ifdef OKC_SMALL_VARIANTS
  else if (nw == 4 && stages == 3) run_decode<4, 3>(p, (int)grid_x, gy, st);
  else if (nw == 6 && stages == 3) run_decode<6, 3>(p, (int)grid_x, gy, st);
#endif
  else if (nw == 8 && stages == 4) run_decode<8, 4>(p, (int)grid_x, gy, st);
  else if (nw == 12 && stages == 3) run_decode<12, 3>(p, (int)grid_x, gy, st);
  else return -1;
  return (int)cudaGetLastError();
}
"""

_ATTN_CUDA_DECL = """
int decode_launch(int64_t qkv, int64_t seq_lens, int64_t page_table, int64_t cache_loc, int64_t k_cache, int64_t v_cache, int64_t k_scale, int64_t v_scale, int64_t ws_acc, int64_t ws_l, int64_t ws_cnt, int64_t out, int64_t B, int64_t hq, int64_t hkv, int64_t pt_stride, int64_t page_log2, int64_t window, int64_t ld_qkv, int64_t gate_off, int64_t rope, double rope_theta, int64_t scaled, double scale_log2, double eps, int64_t grid_x, int64_t nw, int64_t stages, int64_t dbg, int64_t stream);
"""

ATTN_CUDA_SLIDING = False  # decode on sliding layers: the Triton kernels are faster on the H200
ATTN_CUDA_FULL_MIN_BATCH = 4  # decode on full layers: the Triton kernels are faster below this batch size
ATTN_CUDA_MAX_PAIRS = 4096  # workspace entries: one per (request, pair of kv heads)
ATTN_CUDA_MAX_BATCH = 1024  # the kernel keeps two int arrays of batch + 1 entries in shared memory


def _build_attn_cuda():
    """Compiles the CUDA attention extension for this GPU. Returns the module, or None when it cannot be built; the Triton kernels then cover every shape."""
    if not torch.cuda.is_available():
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major == 9 else "")
        return load_inline(
            name="okc_decode_attn",
            cpp_sources=_ATTN_CUDA_DECL,
            cuda_sources=_ATTN_CUDA_SRC,
            functions=["decode_launch"],
            extra_cuda_cflags=["-O3", "-gencode", f"arch=compute_{arch},code=sm_{arch}"] + (["-DOKC_SMALL_VARIANTS"] if major < 9 else []),
            verbose=False,
        )
    except Exception as exc:
        print("CUDA attention extension unavailable:", exc)
        return None



# CUDA persistent NVFP4 MoE from muse_moe_w4a16/cand_moe_f5.py: one kernel does the routing tables, the gate/up GEMM with SwiGLU, the down GEMM, the post-expert norm and the weighted sum. A warp streams 256-row weight stages by bulk copies into an mbarrier ring and eight warps dequantize them into tensor-core fragments. It reads local_ids directly, so the align launch is not needed.
_MOE_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// One persistent kernel for the routed experts. Warp 8 streams work items through an mbarrier ring of NS stages; warps 0 to 7 dequantize NVFP4 weights into mma.sync A fragments and multiply them against the item's tokens.
// A stage always holds 8 warp chunks of 2304 bytes (32 weight rows x 128 k: 2048 bytes of codes, 256 of scales) plus the token rows that go with them.
// MODE 0 (wide items): an item is 256 weight rows x the full K of one expert and one token tile; a stage is one 128-k slice of all 256 rows (one bulk copy) and each warp owns 32 rows.
// MODE 1 (narrow items): an item is 32 weight rows x the full K; a stage is 1024 k of those rows, warp w takes k [128 w, 128 w + 128) of it, and the 8 partial sums are added through shared memory at the end of the item.
// Weight layout per expert (same for both modes): [block of 256 rows][k slice of 128][warp slot of 32 rows][2304 bytes]. Phase 0 (gate/up) has 32 blocks, phase 1 (down) 16.

constexpr int KDIM = 4096;
constexpr int NLOC = 32;
constexpr int F_BK = 128;
constexpr int F_WCH = 2304;
constexpr int F_WB = 8 * F_WCH;  // 18,432 weight bytes per stage: 8 chunks
constexpr int F_NT_MAX = 17 * 32;  // threads with 16 consumer warps
constexpr int F_SLICES = KDIM / F_BK;  // 32 k slices per block
constexpr long long F_EXP13 = 32LL * F_SLICES * F_WB;
constexpr long long F_EXP2 = 16LL * F_SLICES * F_WB;
constexpr int C_ITEM = 0, C_DONE1 = 1, C_EXIT = 2, C_GATHER = 3, C_E0 = 8, C_PAIR0 = 64;  // cnt[C_PAIR0 + item] pairs the two K halves of a split item
constexpr int F_NMAX = 4096;  // route rows in ax, h and y; y holds two more blocks of F_NMAX rows for the gate and up partial sums of split items
constexpr int SPIN = 1 << 22;

struct FParams {
  const __nv_bfloat16* x;
  const int* ids;
  const float* tw;
  const uint8_t* w13;
  const uint8_t* w2;
  const float* gs13;
  const float* gs2;
  const float* normw;
  __nv_bfloat16* ax;  // hidden states gathered in sorted-route order, stage-major: [k slab][route][KPS] with 16-byte chunks XOR-swizzled by route & 7
  __nv_bfloat16* h;   // silu(gate) * up, same layout as ax
  float* y;           // [routes, KDIM] down projection in sorted-route order
  float* ssp;         // [routes, 256] partial sums of squares of y * (1 + w), one per 16 columns
  __nv_bfloat16* out;
  int* cnt;
  int M;
  int local_start;
  int mode;  // diagnostics: bit 0 skips the weight and token copies, bit 1 skips the multiply, bit 2 writes timestamps
  unsigned long long* stamps;  // with mode bit 2: per CTA [8] nanoseconds: start, routing done, first item grabbed, spin on phase-1 dependencies, producer done, consumers done, final pass done, items run
};

template <int MAXN>
struct FTab {
  int16_t pos[MAXN];  // sorted place of a route, -1 if not local
  int16_t tok[MAXN];  // token of a sorted place
  int8_t loc[MAXN];   // local expert of a route, -1 when the route belongs to another rank
  int count[32], start[32], cursor[32], order[32], nt[32];
  int wc[F_NT_MAX / 32][32];
  int it0[33], it1[33];  // exclusive prefix sums of the items per expert in rank order, phases 0 and 1
  int n0, n_items, nloc;
};

struct FDesc {
  int kh;    // K half of a split item (MODE 4), else 0
  int pair;  // item index of the K half 0 of this item's pair (MODE 4)
  int it, kc, ph, e, b, roff, tv;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  uint64_t st;
  asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(st) : "r"(smem_u32(b)) : "memory");
  (void)st;
}
// Returns false if the barrier never completed, so a bug gives wrong output instead of a hang.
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
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
#if __CUDA_ARCH__ >= 900
  uint64_t st;
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], %2;" : "=l"(st) : "r"(smem_u32(b)), "r"(bytes) : "memory");
  (void)st;
#endif
}
// Bulk copy of `bytes` (a multiple of 16) from global to shared memory, completing on the barrier; below sm_90 the calling lane copies the bytes itself.
__device__ __forceinline__ void bulk_copy(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
#if __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
#else
  for (uint32_t c = 0; c < bytes; c += 16) *reinterpret_cast<uint4*>((char*)dst + c) = *reinterpret_cast<const uint4*>((const char*)src + c);
#endif
}
// Asks L2 to fetch `bytes` (a multiple of 16) at src; no-op below sm_90.
__device__ __forceinline__ void prefetch_l2(const void* src, uint32_t bytes) {
#if __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
#endif
}
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ void warp_copy(void* dst, const void* src, uint32_t bytes, int lane) {
  for (uint32_t c = lane * 16; c < bytes; c += 512) *reinterpret_cast<uint4*>((char*)dst + c) = *reinterpret_cast<const uint4*>((const char*)src + c);
}
template <int NCW>
__device__ __forceinline__ void named_bar_consumers() { asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory"); }

// E2M1 codes to bf16 (value * 2^-126), 8 codes per word into the four A-fragment registers; the bit positions are the table _POS in the Python repack.
// Plain shifts where no bit wraps (planes 1 and 3), so the compiler can run them as integer multiplies on the FMA pipe; only plane 2 needs a rotation.
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  r0 = q & 0x81C081C0u;
  r1 = (q << 4) & 0x81C081C0u;
  r2 = __funnelshift_l(q, q, 10) & 0x81C081C0u;
  r3 = ((q << 6) & 0x80C080C0u) | ((q >> 2) & 0x01000100u);
}
__device__ __forceinline__ uint32_t bmul_lo(uint32_t a, uint32_t s) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&s)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul_hi(uint32_t a, uint32_t s) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&s)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Routing, identical in every CTA. Output in T: per-expert counts and starts, pos/tok (places assigned in route order so every CTA agrees), experts ranked by token count (busiest first), the item prefix sums.
template <int NG, int NB0, int NB1, int MAXN, int NT>
__device__ void f_route(const FParams& p, FTab<MAXN>& T) {
  constexpr int TT = 8 * NG;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int n = p.M * 8;
  if (tid < 32) T.count[tid] = T.cursor[tid] = 0;
  {
    // Issue every id load at once; one dependent load per loop iteration costs a DRAM latency each.
    constexpr int PER = (MAXN + NT - 1) / NT;
    int v[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) {
      const int i = tid + k * NT;
      v[k] = i < n ? __ldg(p.ids + i) : -1;
    }
#pragma unroll
    for (int k = 0; k < PER; ++k) {
      const int i = tid + k * NT;
      if (i < n) {
        const int loc = v[k] - p.local_start;
        T.loc[i] = (int8_t)((loc >= 0 && loc < NLOC) ? loc : -1);
      }
    }
  }
  __syncthreads();
  for (int i = tid; i < n; i += NT) {
    const int loc = T.loc[i];
    if (loc >= 0) atomicAdd(&T.count[loc], 1);
  }
  __syncthreads();
  if (tid < 32) {
    const int c = T.count[lane];
    int incl = c;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, d);
      if (lane >= d) incl += v;
    }
    T.start[lane] = incl - c;
    const int nt = (c + TT - 1) / TT;
    T.nt[lane] = nt;
    int rank = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int cj = __shfl_sync(0xffffffffu, c, j);
      rank += (cj > c || (cj == c && j < lane)) ? 1 : 0;
    }
    T.order[rank] = lane;
    __syncwarp();
    const int e = T.order[lane];
    const int i0 = T.nt[e] * NB0, i1 = T.nt[e] * NB1;
    int s0 = i0, s1 = i1;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v0 = __shfl_up_sync(0xffffffffu, s0, d), v1 = __shfl_up_sync(0xffffffffu, s1, d);
      if (lane >= d) { s0 += v0; s1 += v1; }
    }
    T.it0[lane] = s0 - i0;
    T.it1[lane] = s1 - i1;
    if (lane == 31) {
      T.it0[32] = s0;
      T.it1[32] = s1;
      T.n0 = s0;
      T.n_items = s0 + s1;
      T.nloc = T.start[31] + T.count[31];
    }
  }
  __syncthreads();
  const unsigned lt = (1u << lane) - 1u;
  for (int c0 = 0; c0 < n; c0 += NT) {
    const int i = c0 + tid;
    const int loc = i < n ? (int)T.loc[i] : -1;
    const unsigned m = __match_any_sync(0xffffffffu, loc);
    const int rank = __popc(m & lt);
    T.wc[warp][lane] = 0;
    __syncthreads();
    if (loc >= 0 && rank == 0) T.wc[warp][loc] = __popc(m);
    __syncthreads();
    if (i < n) {
      int pos = -1;
      if (loc >= 0) {
        pos = T.start[loc] + T.cursor[loc] + rank;
        for (int w = 0; w < warp; ++w) pos += T.wc[w][loc];
        T.tok[pos] = (int16_t)(i >> 3);
      }
      T.pos[i] = (int16_t)pos;
    }
    __syncthreads();
    if (tid < 32) {
      int add = 0;
      for (int w = 0; w < NT / 32; ++w) add += T.wc[w][tid];
      T.cursor[tid] += add;
    }
    __syncthreads();
  }
}

// Item number to its description. Items of an expert are ordered block-major with the token tile fastest, so the token tiles of one weight block run at the same time and share the weight bytes in L2.
template <int NG, int MAXN, bool KS = false>
__device__ __forceinline__ FDesc f_decode(const FTab<MAXN>& T, int it) {
  FDesc d;
  d.it = it;
  d.kc = 0;
  d.ph = it >= T.n0 ? 1 : 0;
  const int* pre = d.ph ? T.it1 : T.it0;
  const int local_it = d.ph ? it - T.n0 : it;
  int r = 0;
  while (r < 31 && pre[r + 1] <= local_it) ++r;
  d.e = T.order[r];
  const int nt = T.nt[d.e], rem = local_it - pre[r];
  int tt;
  if (KS) {
    // items of a block: K half 0 of every token tile, then K half 1
    d.b = rem / (2 * nt);
    const int r2 = rem - d.b * 2 * nt;
    d.kh = r2 >= nt ? 1 : 0;
    tt = r2 - d.kh * nt;
    d.pair = it - d.kh * nt;
  } else {
    d.b = rem / nt;
    tt = rem - d.b * nt;
    d.kh = 0;
    d.pair = it;
  }
  d.roff = T.start[d.e] + tt * 8 * NG;
  d.tv = min(8 * NG, T.count[d.e] - tt * 8 * NG);
  return d;
}

// One warp chunk (2 tiles of 16 rows x 128 k) against NGE groups of 8 tokens. arow is this lane's token row at the chunk's 128-k offset (row pitch ROWB), boff[j] the swizzled byte offset of k16 step j inside a 64-k half. acc[t * STRIDE + q * NCE + chain].
// Consumes k halves [HF_LO, HF_HI) of NSL adjacent chunk slots (F_WCH apart) against the same token rows. Tile t of slot sl accumulates into acc[(2 sl + t) * STRIDE ...].
// TSEL 2: both tiles of the chunk; 0 or 1 (NSL 1 only): that tile only, into acc[0 .. STRIDE).
template <int NGE, int NCE, int STRIDE, int ROWB, int HF_LO, int HF_HI, int TSEL = 2, int NSL = 1>
__device__ __forceinline__ void f_consume(const uint8_t* wc, const uint8_t* arow, const int* boff, int lane, float (*acc)[4]) {
  const int g = lane >> 2;
#pragma unroll
  for (int hf = HF_LO; hf < HF_HI; ++hf) {
    uint4 q0[NSL], q1[NSL];
    uint2 s0[NSL], s1[NSL];
#pragma unroll
    for (int sl = 0; sl < NSL; ++sl) {
      const uint8_t* w = wc + sl * F_WCH;
      q0[sl] = *reinterpret_cast<const uint4*>(w + hf * 512 + lane * 16);
      q1[sl] = *reinterpret_cast<const uint4*>(w + (2 + hf) * 512 + lane * 16);
      s0[sl] = *reinterpret_cast<const uint2*>(w + 2048 + hf * 64 + g * 8);
      s1[sl] = *reinterpret_cast<const uint2*>(w + 2048 + (2 + hf) * 64 + g * 8);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint2 b[NGE];
#pragma unroll
      for (int q = 0; q < NGE; ++q) b[q] = *reinterpret_cast<const uint2*>(arow + q * 8 * ROWB + hf * 128 + boff[j]);
      const uint32_t sel = (j & 1) ? 0x4342u : 0x4140u;
#pragma unroll
      for (int sl = 0; sl < NSL; ++sl) {
        const uint32_t w0 = j == 0 ? q0[sl].x : j == 1 ? q0[sl].y : j == 2 ? q0[sl].z : q0[sl].w;
        const uint32_t w1 = j == 0 ? q1[sl].x : j == 1 ? q1[sl].y : j == 2 ? q1[sl].z : q1[sl].w;
        const uint32_t sw0 = (j >> 1) ? s0[sl].y : s0[sl].x, sw1 = (j >> 1) ? s1[sl].y : s1[sl].x;
        // two scale bytes (row g, row g + 8) as bf16x2 holding scale * 2^119
        const uint32_t sc0 = __byte_perm(sw0, 0u, sel) * 16u + 0x77807780u;
        const uint32_t sc1 = __byte_perm(sw1, 0u, sel) * 16u + 0x77807780u;
        uint32_t r0, r1, r2, r3;
        if (TSEL != 1) {
          dq4(w0, r0, r1, r2, r3);
          const uint32_t a0 = bmul_lo(r0, sc0), a1 = bmul_hi(r1, sc0), a2 = bmul_lo(r2, sc0), a3 = bmul_hi(r3, sc0);
#pragma unroll
          for (int q = 0; q < NGE; ++q) mma_bf16(acc[2 * sl * STRIDE + q * NCE + (j & (NCE - 1))], a0, a1, a2, a3, b[q].x, b[q].y);
        }
        if (TSEL != 0) {
          dq4(w1, r0, r1, r2, r3);
          const uint32_t a0 = bmul_lo(r0, sc1), a1 = bmul_hi(r1, sc1), a2 = bmul_lo(r2, sc1), a3 = bmul_hi(r3, sc1);
#pragma unroll
          for (int q = 0; q < NGE; ++q) mma_bf16(acc[(TSEL == 2 ? (2 * sl + 1) * STRIDE : 0) + q * NCE + (j & (NCE - 1))], a0, a1, a2, a3, b[q].x, b[q].y);
        }
      }
    }
  }
}

template <int MODE, int NG, int NS, int MAXN, int NCW, int SLW>
struct FLay;

// Byte offset of column col of a route's activation row in the stage-major swizzled layout of ax and h (KPS columns per k slab, nloc routes).
template <int KPS>
__device__ __forceinline__ size_t a_offset(int kc_cols_route, int route, int col, int nloc) {
  const int kc = col / KPS, cin = (col % KPS) >> 3;
  return (((size_t)kc * nloc + route) * KPS) + ((cin ^ (route & 7)) << 3) + (col & 7);
}

// One work item for a consumer warp: consumes its NKC stages (the first one's barrier has already been passed), then runs the epilogue.
// With 8 consumer warps, warp w takes chunk w of each stage; with 16, warps 2 i and 2 i + 1 take the two 64-k halves of chunk i and add their partials at the end.
// NGE token groups of 8 and NCE accumulator chains per group; acc[t * NGE * NCE + q * NCE + chain] holds tile t (rows g8 and g8 + 8 of tile t), token group q.
template <int MODE, int NG, int NS, int MAXN, int NCW, int SLW, int NGE, int NCE>
__device__ __forceinline__ void f_item(const FParams& p, const FTab<MAXN>& T, const FDesc d0, uint32_t& stage, uint64_t* full, uint64_t* empty, const FDesc* desc,
                                       float* red, int* done_cnt, const uint8_t* arow_base, const uint8_t* smem, int warp, int lane) {
  using L = FLay<MODE, NG, NS, MAXN, NCW, SLW>;
  constexpr int SLOTS = NGE * NCE;
  constexpr bool PAIR = NCW == 16;
  constexpr bool HALF = MODE == 2 && NCW == 8;  // 128-row items: warps 2 i and 2 i + 1 take the two tiles of chunk slot i; with 4 consumer warps each warp takes a whole chunk
  constexpr bool QUAD = MODE == 3;  // 256-row items, 8 warps: warp w takes chunk slots 2 (w & 3) and 2 (w & 3) + 1 for k half w >> 2, so one B fragment feeds 4 tiles
  constexpr bool KS = MODE == 4;    // 256-row items over half of K; the two halves of a (block, token tile) pair meet through cnt[C_PAIR0 + pair]: the first to finish stores its partial sums, the second adds them and finishes
  const int g8 = lane >> 2, c4 = lane & 3;
  const int chunk = (PAIR || HALF) ? warp >> 1 : QUAD ? 2 * (warp & 3) : warp;
  const int khalf = warp >> 2;
  // swizzled B offsets of the 4 k16 steps of a 64-k half for this lane's token row (key = route & 7)
  const int key = (d0.roff + g8) & 7;
  int boff[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) boff[j] = (((j * 2 + (c4 >> 1)) ^ key) << 4) + (c4 & 1) * 8;
  constexpr int NTILE = QUAD ? 4 : 2;
  float acc[NTILE * SLOTS][4];
#pragma unroll
  for (int q = 0; q < NTILE * SLOTS; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.f;
  const FDesc& d = d0;
  for (int kc = 0;; ++kc, ++stage) {
    const int s = stage % NS;
    if (kc > 0) mbar_wait(&full[s], (stage / NS) & 1);
    if (!(p.mode & 2)) {
#pragma unroll
      for (int i = 0; i < SLW; ++i) {
        // narrow: this warp's chunks are k slices 8 i + chunk of the stage; wide: slice i, chunk slot `chunk`
        const uint8_t* wc = smem + s * L::STAGE + i * L::SLB + chunk * F_WCH;
        const uint8_t* ar = arow_base + s * L::STAGE + (MODE == 1 ? i * 8 * 256 : i * 256);
        if (QUAD) {
          if (khalf) f_consume<NGE, NCE, SLOTS, L::ROWB, 1, 2, 2, 2>(wc, ar, boff, lane, acc);
          else f_consume<NGE, NCE, SLOTS, L::ROWB, 0, 1, 2, 2>(wc, ar, boff, lane, acc);
        } else if (HALF) {
          if (warp & 1) f_consume<NGE, NCE, SLOTS, L::ROWB, 0, 2, 1>(wc, ar, boff, lane, acc);
          else f_consume<NGE, NCE, SLOTS, L::ROWB, 0, 2, 0>(wc, ar, boff, lane, acc);
        } else if (!PAIR) f_consume<NGE, NCE, SLOTS, L::ROWB, 0, 2>(wc, ar, boff, lane, acc);
        else if (warp & 1) f_consume<NGE, NCE, SLOTS, L::ROWB, 1, 2>(wc, ar, boff, lane, acc);
        else f_consume<NGE, NCE, SLOTS, L::ROWB, 0, 1>(wc, ar, boff, lane, acc);
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[s]);
    if (kc == L::NKC - 1) {
      ++stage;
      break;
    }
  }
  if (NCE == 2) {
#pragma unroll
    for (int q = 0; q < NGE; ++q)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int t = 0; t < NTILE; ++t)
          if (t == 0 || !HALF) acc[t * SLOTS + 2 * q][i] += acc[t * SLOTS + 2 * q + 1][i];
      }
  }

  // Epilogue. Pair (q, i) of an item: tokens 8 q + 2 c4 + (i & 1), row g8 + 8 (i >> 1) of each tile; pr = 4 q + i.
  // MODE 0, 8 warps: warp w holds rows 32 w .. + 31 of the block and finishes every pair. MODE 0, 16 warps: the two warps of a chunk exchange halves of their partials and each finishes half the pairs.
  // MODE 1: every warp holds a K-partial of the same 32 rows; all partials are added through shared memory and warp w finishes pair w.
  int col0, pr_lo, pr_hi;
  if (QUAD) {
    // warp w and w ^ 4 hold the two k halves of the same 4 tiles; the k-half-0 warp finishes slot `chunk` and sends its slot chunk + 1 partials, the k-half-1 warp the reverse
#pragma unroll
    for (int j = 0; j < 8 * NGE; ++j) {
      const int t = j / (4 * NGE), q = (j % (4 * NGE)) >> 2, i = j & 3;
      red[(warp * 8 * NGE + j) * 32 + lane] = khalf ? acc[t * SLOTS + q * NCE][i] : acc[(2 + t) * SLOTS + q * NCE][i];
    }
    named_bar_consumers<NCW>();
    col0 = d.ph ? 256 * d.b + 32 * (chunk + khalf) + g8 : 128 * d.b + 16 * (chunk + khalf) + g8;
    pr_lo = 0;
    pr_hi = 4 * NGE;
  } else if (HALF) {
    // warp pairs: the even warp holds tile 0 (gate), the odd warp tile 1 (up); each sends the values of the pairs the partner finishes and finishes half the pairs itself
    const int mine = (warp & 1) * 2 * NGE;
#pragma unroll
    for (int j = 0; j < 2 * NGE; ++j) {
      const int qa = (2 * NGE + j) >> 2, ia = (2 * NGE + j) & 3, qb = j >> 2, ib = j & 3;
      red[(warp * 2 * NGE + j) * 32 + lane] = (warp & 1) ? acc[qb * NCE][ib] : acc[qa * NCE][ia];
    }
    named_bar_consumers<NCW>();
    col0 = d.ph ? 128 * d.b + 32 * chunk + g8 : 64 * d.b + 16 * chunk + g8;
    pr_lo = mine;
    pr_hi = mine + 2 * NGE;
  } else if (MODE == 1) {
#pragma unroll
    for (int q = 0; q < NGE; ++q)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        red[((warp * 2 * NGE + q) * 4 + i) * 32 + lane] = acc[q * NCE][i];
        red[((warp * 2 * NGE + NGE + q) * 4 + i) * 32 + lane] = acc[SLOTS + q * NCE][i];
      }
    named_bar_consumers<NCW>();
    col0 = (d.ph ? 32 : 16) * d.b + g8;
    pr_lo = warp;
    pr_hi = warp < 4 * NGE ? warp + 1 : warp;
  } else {
    col0 = MODE == 2 ? (d.ph ? 128 * d.b + 32 * chunk + g8 : 64 * d.b + 16 * chunk + g8) : (d.ph ? 256 * d.b + 32 * chunk + g8 : 128 * d.b + 16 * chunk + g8);
    if (PAIR) {
      // this warp finishes pairs [mine, mine + 2 NGE) and hands the other half to its partner: slot j of the exchange = pair (other + j)
      const int mine = (warp & 1) * 2 * NGE;
#pragma unroll
      for (int j = 0; j < 2 * NGE; ++j) {
        // pair other + j, with other = 2 NGE - mine, selected at compile time for both values of mine
        const int qa = (2 * NGE + j) >> 2, ia = (2 * NGE + j) & 3, qb = j >> 2, ib = j & 3;
        const float v0 = (warp & 1) ? acc[qb * NCE][ib] : acc[qa * NCE][ia];
        const float v1 = (warp & 1) ? acc[SLOTS + qb * NCE][ib] : acc[SLOTS + qa * NCE][ia];
        red[((warp * 2 + 0) * 2 * NGE + j) * 32 + lane] = v0;
        red[((warp * 2 + 1) * 2 * NGE + j) * 32 + lane] = v1;
      }
      named_bar_consumers<NCW>();
      pr_lo = mine;
      pr_hi = mine + 2 * NGE;
    } else {
      pr_lo = 0;
      pr_hi = 4 * NGE;
    }
  }
  // KS role: 1 = first half done (store partials), 2 = second (add the stored partials and finish). Arrival adds 1; the first adds 2 more once its partials are visible, so the second waits for 4.
  int role = 0;
  int* pc = p.cnt + C_PAIR0 + d.pair;
  float* part_g = p.y + (size_t)F_NMAX * KDIM;
  float* part_u = part_g + (size_t)F_NMAX * KDIM;
  if (KS) {
    if (warp == 0 && lane == 0) done_cnt[2 + (d.it & 1)] = atomicAdd(pc, 1) == 0 ? 1 : 2;
    named_bar_consumers<NCW>();
    role = done_cnt[2 + (d.it & 1)];
    if (role == 2) {
      if (warp == 0 && lane == 0) {
        while (ld_acquire(pc) < 4) {
        }
      }
      named_bar_consumers<NCW>();
    }
  }
  const float sc = (d.ph ? p.gs2[d.e] : p.gs13[d.e]) * 128.f;
  if (p.mode & 8) pr_hi = pr_lo;  // diagnostic: no epilogue stores
  const float* nw = reinterpret_cast<const float*>(smem + L::NW_OFF);
  // Pass 1: the value pair of every pr this warp finishes, in registers (constant indices).
  float va0[4 * NGE], va1[4 * NGE];
#pragma unroll
  for (int pr = 0; pr < 4 * NGE; ++pr) {
    const int q = pr >> 2, i = pr & 3;
    float a0, a1;
    if (QUAD && khalf) {
      a0 = acc[2 * SLOTS + q * NCE][i];
      a1 = acc[3 * SLOTS + q * NCE][i];
    } else {
      a0 = acc[q * NCE][i];
      a1 = acc[SLOTS + q * NCE][i];
    }
    if (pr >= pr_lo && pr < pr_hi) {
      if (QUAD) {
        a0 += red[((warp ^ 4) * 8 * NGE + pr) * 32 + lane];
        a1 += red[((warp ^ 4) * 8 * NGE + 4 * NGE + pr) * 32 + lane];
      } else if (HALF) {
        const float other = red[((warp ^ 1) * 2 * NGE + (pr - pr_lo)) * 32 + lane];
        if (warp & 1) { a1 = a0; a0 = other; } else { a1 = other; }
      } else if (MODE == 1) {
        a0 = a1 = 0.f;
#pragma unroll
        for (int w = 0; w < NCW; ++w) {
          a0 += red[((w * 2 * NGE + q) * 4 + i) * 32 + lane];
          a1 += red[((w * 2 * NGE + NGE + q) * 4 + i) * 32 + lane];
        }
      } else if (PAIR) {
        const int partner = warp ^ 1, j = pr - pr_lo;
        a0 += red[((partner * 2 + 0) * 2 * NGE + j) * 32 + lane];
        a1 += red[((partner * 2 + 1) * 2 * NGE + j) * 32 + lane];
      }
    }
    va0[pr] = a0;
    va1[pr] = a1;
  }
  // Pass 2 (split items): the first half stores its partials; the second issues all partial loads at once, then adds them.
  if (KS) {
#pragma unroll
    for (int pr = 0; pr < 4 * NGE; ++pr) {
      const int q = pr >> 2, i = pr & 3, hh = i & 1, half = i >> 1;
      const int tk = q * 8 + 2 * c4 + hh;
      if (pr < pr_lo || pr >= pr_hi || tk >= d.tv) continue;
      const size_t ro = (size_t)(d.roff + tk) * KDIM + col0 + 8 * half;
      float* pg = d.ph ? p.y + ro : part_g + ro;
      float* pu = d.ph ? p.y + ro + 16 : part_u + ro;
      if (role == 1) {
        *pg = va0[pr];
        *pu = va1[pr];
      } else {
        va0[pr] += __ldcg(pg);
        va1[pr] += __ldcg(pu);
      }
    }
  }
  // Pass 3: finish. Phase 0 writes h = silu(gate) * up; phase 1 writes y and the squared-norm partials.
  if (!(KS && role == 1)) {
#pragma unroll
    for (int pr = 0; pr < 4 * NGE; ++pr) {
      const int q = pr >> 2, i = pr & 3, hh = i & 1, half = i >> 1;
      if (pr < pr_lo || pr >= pr_hi) continue;
      const int tk = q * 8 + 2 * c4 + hh;
      const bool valid = tk < d.tv;
      const float a0 = va0[pr], a1 = va1[pr];
      if (d.ph == 0) {
        const float ga = a0 * sc, ua = a1 * sc;
        if (valid) p.h[a_offset<L::KPS>(0, d.roff + tk, col0 + 8 * half, T.nloc)] = __float2bfloat16(__fdividef(ga, 1.f + __expf(-ga)) * ua);
      } else {
        const int c0 = col0 + 8 * half;
        const float y0 = a0 * sc, y1 = a1 * sc;
        if (valid) {
          float* yr = p.y + (size_t)(d.roff + tk) * KDIM + c0;
          yr[0] = y0;
          yr[16] = y1;
        }
        const float v0 = y0 * nw[c0], v1 = y1 * nw[c0 + 16];
        float v = v0 * v0 + v1 * v1;
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        // one partial per (32-column slice, row half): columns c0 - g8 .. + 7 and + 16 .. + 23
        if (valid && g8 == 0) p.ssp[(size_t)(d.roff + tk) * 256 + (col0 - g8) / 16 + half] = v;
      }
    }
  }
  if (KS && role == 1) {
    __threadfence();
    named_bar_consumers<NCW>();
    if (warp == 0 && lane == 0) atomicAdd(pc, 2);
  }
  // Signal the item once per CTA. With a named barrier every warp's stores are ordered before it, so one GPU-scope fence by warp 0 covers them; without one, each warp fences at block scope and counts itself in shared memory, and the last warp fences at GPU scope.
  if (MODE || PAIR) {
    named_bar_consumers<NCW>();  // (MODE 2 included) also keeps the exchanged partials from being overwritten by the next item before they are read
    if (warp == 0 && lane == 0) {
      __threadfence();
      atomicAdd(p.cnt + (d.ph ? C_DONE1 : C_E0 + d.e), 1);
    }
  } else {
    __threadfence_block();
    __syncwarp();
    if (lane == 0 && atomicAdd(&done_cnt[d.it & 1], 1) == NCW - 1) {
      done_cnt[d.it & 1] = 0;
      __threadfence();
      atomicAdd(p.cnt + (d.ph ? C_DONE1 : C_E0 + d.e), 1);
    }
  }
}

template <int MODE, int NG, int NS, int MAXN, int NCW, int SLW>
struct FLay {
  static constexpr int NT = (NCW + 1) * 32;
  static constexpr int SLB = MODE == 2 ? 4 * F_WCH : F_WB;      // weight bytes of one k slice in a stage: 4 chunks for 128-row items, 8 otherwise
  static constexpr int WB = SLB * SLW;                         // weight bytes per stage: narrow 8 SLW chunks (one k slice each), wide SLW slices
  static constexpr int KPS = MODE == 1 ? 8 * SLW * F_BK : SLW * F_BK;  // k per stage
  static constexpr int ROWB = 2 * KPS;                         // bytes per token row in a stage
  static constexpr int ABYTES = NG * 8 * ROWB;
  static constexpr int STAGE = WB + ABYTES;
  static constexpr int NKC = KDIM / KPS / (MODE == 4 ? 2 : 1);  // stages per item (MODE 4 items cover half of K)
  static constexpr int NB0 = MODE == 1 ? 256 : (MODE == 2 || MODE == 4) ? 64 : 32;  // phase-0 items per expert and token tile
  static constexpr int NB1 = NB0 / 2;
  static constexpr int RED_OFF = NS * STAGE;
  // Partial sums exchanged at the end of an item: MODE 1 all NCW warps x 2 tiles x 4 NG values x 32 lanes; MODE 0 with 16 warps half of a warp's values for its partner.
  static constexpr int RED_BYTES = MODE == 1 ? NCW * 2 * 4 * NG * 32 * 4 : MODE == 2 ? NCW * 2 * NG * 32 * 4 : MODE == 3 ? NCW * 8 * NG * 32 * 4 : (NCW == 16 ? NCW * 2 * 2 * NG * 32 * 4 : 0);
  static constexpr int BAR_OFF = RED_OFF + RED_BYTES;
  static constexpr int DESC_OFF = BAR_OFF + 2 * NS * 8;
  static constexpr int TAB_OFF = (DESC_OFF + NS * (int)sizeof(FDesc) + 16 + 127) / 128 * 128;
  static constexpr int NW_OFF = (TAB_OFF + (int)sizeof(FTab<MAXN>) + 15) / 16 * 16;  // copy of normw (1 + w), KDIM floats
  static constexpr int TOTAL = NW_OFF + KDIM * 4;
};


template <int MODE, int NG, int NS, int MAXN, int NCW, int SLW>
__global__ void __launch_bounds__((NCW + 1) * 32, 1) f1_kernel(FParams p) {
  using L = FLay<MODE, NG, NS, MAXN, NCW, SLW>;
  extern __shared__ __align__(128) uint8_t smem[];
  float* red = reinterpret_cast<float*>(smem + L::RED_OFF);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR_OFF);
  uint64_t* empty = full + NS;
  FDesc* desc = reinterpret_cast<FDesc*>(smem + L::DESC_OFF);
  int* done_cnt = reinterpret_cast<int*>(desc + NS);  // warps done with the current item, by item parity
  FTab<MAXN>& T = *reinterpret_cast<FTab<MAXN>*>(smem + L::TAB_OFF);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g8 = lane >> 2, c4 = lane & 3;
  const int G = gridDim.x, cta = blockIdx.x;
  const bool stamp = (p.mode & 4) != 0;
  unsigned long long* st = p.stamps + cta * 8;
  if (stamp && tid == 0) st[0] = gtime();

  if (tid == 0) {
    done_cnt[0] = done_cnt[1] = done_cnt[2] = done_cnt[3] = 0;
    for (int s = 0; s < NS; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], NCW);
    }
#if __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
  }
  for (int i = tid; i < KDIM / 4; i += L::NT) reinterpret_cast<float4*>(smem + L::NW_OFF)[i] = reinterpret_cast<const float4*>(p.normw)[i];
  f_route<NG, L::NB0, L::NB1, MAXN, L::NT>(p, T);
  // Gather the hidden states of the local routes into ax (stage-major, swizzled), a share per CTA, then wait for every CTA.
  {
    const int total = T.nloc * (KDIM / 8);
    for (int idx = cta * L::NT + tid; idx < total; idx += G * L::NT) {
      const int r = idx >> 9, ch = idx & 511;
      const uint4 v = *reinterpret_cast<const uint4*>(p.x + (size_t)T.tok[r] * KDIM + ch * 8);
      *reinterpret_cast<uint4*>(p.ax + a_offset<L::KPS>(0, r, ch * 8, T.nloc)) = v;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      atomicAdd(p.cnt + C_GATHER, 1);
      while (ld_acquire(p.cnt + C_GATHER) < G) {
      }
#if __CUDA_ARCH__ >= 900
      asm volatile("fence.proxy.async.global;" ::: "memory");
#endif
    }
    __syncthreads();
  }
  if (stamp && tid == 0) st[1] = gtime();

  if (warp == NCW) {
    // Producer warp: grabs items, waits for an expert's phase 0 before its phase 1, and streams the stages.
    uint32_t stage = 0;
    int it = 0;
    if (lane == 0) it = atomicAdd(p.cnt + C_ITEM, 1);
    it = __shfl_sync(0xffffffffu, it, 0);
    unsigned long long spin = 0, nitems = 0;
    if (stamp && lane == 0) st[2] = gtime();
    while (it < T.n_items) {
      ++nitems;
      FDesc d = f_decode<NG, MAXN, MODE == 4>(T, it);
      int next = 0;
      if (lane == 0) next = atomicAdd(p.cnt + C_ITEM, 1);
      next = __shfl_sync(0xffffffffu, next, 0);
      if (d.ph == 1) {
        if (lane == 0) {
          const int target = L::NB0 * T.nt[d.e];
          const unsigned long long t0 = stamp ? gtime() : 0;
          while (ld_acquire(p.cnt + C_E0 + d.e) < target) {
          }
          if (stamp) spin += gtime() - t0;
        }
        __syncwarp();
#if __CUDA_ARCH__ >= 900
        asm volatile("fence.proxy.async.global;" ::: "memory");
#endif
      }
      // MODE 0: item b is a 256-row block, its stage kc is one contiguous 18,432-byte slice. MODE 1: item b is 32-row slot b % 8 of block b / 8; its stage covers k slices 8 kc .. 8 kc + 7, one 2304-byte chunk each.
      const uint8_t* wbase = d.ph ? p.w2 + (long long)d.e * F_EXP2 : p.w13 + (long long)d.e * F_EXP13;
      const uint8_t* wsrc = MODE == 1 ? wbase + (long long)(d.b >> 3) * (F_SLICES * F_WB) + (d.b & 7) * F_WCH
                          : MODE == 2 ? wbase + (long long)(d.b >> 1) * (F_SLICES * F_WB) + (d.b & 1) * (4 * F_WCH)
                                      : wbase + (long long)d.b * (F_SLICES * F_WB);
      // the item's token rows at k slab kc are contiguous: slab kc, routes roff .. roff + tv - 1
      const uint8_t* abase = reinterpret_cast<const uint8_t*>((d.ph ? p.h : p.ax) + (size_t)d.roff * L::KPS);
      const size_t aslab = (size_t)T.nloc * L::ROWB;
      const int kc0 = d.kh * L::NKC;
      for (int kc = 0; kc < L::NKC; ++kc, ++stage) {
        const int s = stage % NS;
        if (stage >= NS) mbar_wait(&empty[s], ((stage / NS) - 1) & 1);
        uint8_t* ws = smem + s * L::STAGE;
        uint8_t* as = ws + L::WB;
        d.kc = kc;
        if (p.mode & 1) {
          if (lane == 0) {
            desc[s] = d;
            mbar_arrive(&full[s]);
          }
          continue;
        }
        const uint8_t* asrc = abase + (kc0 + kc) * aslab;
        const uint32_t abytes = d.tv * L::ROWB;
#if __CUDA_ARCH__ >= 900
        if (lane == 0) {
          desc[s] = d;
          mbar_expect_tx(&full[s], L::WB + abytes);
        }
        __syncwarp();
        if (MODE == 1) {
          if (lane < 8 * SLW) bulk_copy(ws + lane * F_WCH, wsrc + (size_t)(kc * 8 * SLW + lane) * F_WB, F_WCH, &full[s]);
        } else if (MODE == 2) {
          if (lane < SLW) bulk_copy(ws + lane * L::SLB, wsrc + (size_t)(kc * SLW + lane) * F_WB, L::SLB, &full[s]);
        } else {
          if (lane == 0) bulk_copy(ws, wsrc + (size_t)(kc0 + kc) * L::WB, L::WB, &full[s]);
        }
        if (lane == 1) bulk_copy(as, asrc, abytes, &full[s]);
#else
        if (MODE == 1) {
          for (int l = 0; l < 8 * SLW; ++l) warp_copy(ws + l * F_WCH, wsrc + (size_t)(kc * 8 * SLW + l) * F_WB, F_WCH, lane);
        } else if (MODE == 2) {
          for (int l = 0; l < SLW; ++l) warp_copy(ws + l * L::SLB, wsrc + (size_t)(kc * SLW + l) * F_WB, L::SLB, lane);
        } else {
          warp_copy(ws, wsrc + (size_t)(kc0 + kc) * L::WB, L::WB, lane);
        }
        warp_copy(as, asrc, abytes, lane);
        __syncwarp();
        if (lane == 0) {
          desc[s] = d;
          __threadfence_block();
          mbar_arrive(&full[s]);
        }
#endif
      }
      it = next;
    }
    const int s = stage % NS;
    if (stage >= NS) mbar_wait(&empty[s], ((stage / NS) - 1) & 1);
    if (lane == 0) {
      desc[s].it = -1;
      mbar_arrive(&full[s]);
      if (stamp) {
        st[3] = spin;
        st[4] = gtime();
        st[7] = nitems;
      }
    }
  } else {
    // Consumer warps: each item runs with the token-group count its token tile needs, so the accumulators stay in registers.
    const uint8_t* arow_base = smem + L::WB + g8 * L::ROWB + (MODE == 1 ? (NCW == 16 ? warp >> 1 : warp) * (2 * F_BK) : 0);
    uint32_t stage = 0;
    for (;;) {
      const int s = stage % NS;
      if (!mbar_wait(&full[s], (stage / NS) & 1)) break;
      const FDesc d = desc[s];
      if (d.it < 0) break;
      const int nge = d.tv <= 8 ? 1 : d.tv <= 16 ? 2 : 4;
      if (nge == 1) f_item<MODE, NG, NS, MAXN, NCW, SLW, 1, 2>(p, T, d, stage, full, empty, desc, red, done_cnt, arow_base, smem, warp, lane);
      else if (NG >= 2 && nge == 2) f_item<MODE, NG, NS, MAXN, NCW, SLW, 2, 1>(p, T, d, stage, full, empty, desc, red, done_cnt, arow_base, smem, warp, lane);
      else if (NG >= 4) f_item<MODE, NG, NS, MAXN, NCW, SLW, 4, 1>(p, T, d, stage, full, empty, desc, red, done_cnt, arow_base, smem, warp, lane);
    }
  }

  // Final pass: out[token] = sum over its local routes of weight * rmsnorm(y * (1 + w)). Item = (token, 256 columns), one warp each.
  __syncthreads();
  if (stamp && tid == 0) st[5] = gtime();
  if (tid == 0) {
    const int target = T.n_items - T.n0;
    while (ld_acquire(p.cnt + C_DONE1) < target) {
    }
  }
  __syncthreads();
  const int items = p.M * 16;
  constexpr int NW = NCW + 1;
  for (int item = cta * NW + warp; item < items; item += G * NW) {
    const int tok = item >> 4, col0 = (item & 15) * 256 + lane * 4;
    float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f), a1 = a0;
    for (int k = 0; k < 8; ++k) {
      const int pos = T.pos[tok * 8 + k];
      if (pos < 0) continue;
      const float4 sq0 = __ldcg(reinterpret_cast<const float4*>(p.ssp + (size_t)pos * 256) + lane);
      const float4 sq1 = __ldcg(reinterpret_cast<const float4*>(p.ssp + (size_t)pos * 256) + 32 + lane);
      float s = sq0.x + sq0.y + sq0.z + sq0.w + sq1.x + sq1.y + sq1.z + sq1.w;
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
      const float f = rsqrtf(s * (1.f / KDIM) + 1e-8f) * p.tw[tok * 8 + k];
      const float4 y0 = __ldcg(reinterpret_cast<const float4*>(p.y + (size_t)pos * KDIM + col0));
      const float4 y1 = __ldcg(reinterpret_cast<const float4*>(p.y + (size_t)pos * KDIM + col0 + 128));
      const float4 n0 = *reinterpret_cast<const float4*>(p.normw + col0);
      const float4 n1 = *reinterpret_cast<const float4*>(p.normw + col0 + 128);
      a0.x += y0.x * n0.x * f; a0.y += y0.y * n0.y * f; a0.z += y0.z * n0.z * f; a0.w += y0.w * n0.w * f;
      a1.x += y1.x * n1.x * f; a1.y += y1.y * n1.y * f; a1.z += y1.z * n1.z * f; a1.w += y1.w * n1.w * f;
    }
    __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)tok * KDIM + col0);
    o[0] = __floats2bfloat162_rn(a0.x, a0.y);
    o[1] = __floats2bfloat162_rn(a0.z, a0.w);
    o[64] = __floats2bfloat162_rn(a1.x, a1.y);
    o[65] = __floats2bfloat162_rn(a1.z, a1.w);
  }

  // The last CTA to finish resets the counters for the next launch.
  __syncthreads();
  if (tid == 0) {
    if (stamp) st[6] = gtime();
    __threadfence();
    done_cnt[0] = atomicAdd(p.cnt + C_EXIT, 1) == G - 1 ? 1 : 0;
  }
  __syncthreads();
  if (done_cnt[0]) {
    for (int i = tid; i < C_PAIR0 + (MODE == 4 ? T.n_items : 0); i += L::NT) p.cnt[i] = 0;
  }
}

template <int MODE, int NG, int NS, int MAXN, int NCW, int SLW>
static void f_launch(const FParams& p, int grid, cudaStream_t st) {
  using L = FLay<MODE, NG, NS, MAXN, NCW, SLW>;
  cudaFuncSetAttribute(f1_kernel<MODE, NG, NS, MAXN, NCW, SLW>, cudaFuncAttributeMaxDynamicSharedMemorySize, L::TOTAL);
  f1_kernel<MODE, NG, NS, MAXN, NCW, SLW><<<grid, L::NT, L::TOTAL, st>>>(p);
}

// Variants (see F1_VARIANTS in Python): <mode, token groups, stages, routes, consumer warps, 128-k slices per wide stage>.
void f1_run(int64_t x, int64_t ids, int64_t tw, int64_t w13, int64_t w2, int64_t gs13, int64_t gs2, int64_t normw, int64_t ax, int64_t h, int64_t y,
            int64_t ssp, int64_t out, int64_t cnt, int64_t M, int64_t local_start, int64_t grid, int64_t variant, int64_t mode, int64_t stamps, int64_t stream) {
  FParams p;
  p.mode = (int)mode;
  p.stamps = reinterpret_cast<unsigned long long*>(stamps);
  p.x = reinterpret_cast<const __nv_bfloat16*>(x);
  p.ids = reinterpret_cast<const int*>(ids);
  p.tw = reinterpret_cast<const float*>(tw);
  p.w13 = reinterpret_cast<const uint8_t*>(w13);
  p.w2 = reinterpret_cast<const uint8_t*>(w2);
  p.gs13 = reinterpret_cast<const float*>(gs13);
  p.gs2 = reinterpret_cast<const float*>(gs2);
  p.normw = reinterpret_cast<const float*>(normw);
  p.ax = reinterpret_cast<__nv_bfloat16*>(ax);
  p.h = reinterpret_cast<__nv_bfloat16*>(h);
  p.y = reinterpret_cast<float*>(y);
  p.ssp = reinterpret_cast<float*>(ssp);
  p.out = reinterpret_cast<__nv_bfloat16*>(out);
  p.cnt = reinterpret_cast<int*>(cnt);
  p.M = (int)M;
  p.local_start = (int)local_start;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  switch (variant) {
    case 0: f_launch<1, 1, 5, 512, 8, 1>(p, (int)grid, st); break;
    case 2: f_launch<0, 4, 7, 4096, 8, 1>(p, (int)grid, st); break;
    case 5: f_launch<1, 1, 5, 512, 16, 1>(p, (int)grid, st); break;
    case 6: f_launch<0, 4, 6, 4096, 16, 1>(p, (int)grid, st); break;
    case 9: f_launch<0, 2, 4, 4096, 8, 2>(p, (int)grid, st); break;
    case 10: f_launch<0, 2, 4, 4096, 16, 2>(p, (int)grid, st); break;
    case 11: f_launch<0, 4, 3, 4096, 8, 2>(p, (int)grid, st); break;
    case 14: f_launch<1, 1, 3, 512, 8, 2>(p, (int)grid, st); break;
    case 16: f_launch<2, 2, 6, 4096, 8, 2>(p, (int)grid, st); break;
    case 17: f_launch<2, 4, 5, 4096, 8, 2>(p, (int)grid, st); break;
    case 18: f_launch<2, 2, 2, 512, 8, 2>(p, (int)grid, st); break;
    case 19: f_launch<3, 2, 4, 4096, 8, 2>(p, (int)grid, st); break;
    case 20: f_launch<3, 4, 3, 4096, 8, 2>(p, (int)grid, st); break;
    case 21: f_launch<3, 1, 5, 512, 8, 2>(p, (int)grid, st); break;
    case 22: f_launch<3, 2, 2, 512, 8, 1>(p, (int)grid, st); break;
    case 23: f_launch<4, 2, 4, 4096, 8, 2>(p, (int)grid, st); break;
    case 24: f_launch<4, 4, 3, 4096, 8, 2>(p, (int)grid, st); break;
    case 25: f_launch<4, 1, 5, 512, 8, 2>(p, (int)grid, st); break;
    case 26: f_launch<4, 2, 2, 512, 8, 1>(p, (int)grid, st); break;
    case 27: f_launch<2, 2, 5, 4096, 4, 1>(p, (int)grid, st); break;
    case 28: f_launch<2, 4, 4, 4096, 4, 1>(p, (int)grid, st); break;
    case 29: f_launch<2, 2, 2, 512, 4, 1>(p, (int)grid, st); break;
    case 15: f_launch<1, 1, 1, 512, 8, 2>(p, (int)grid, st); break;
    case 3: f_launch<1, 1, 2, 512, 8, 1>(p, (int)grid, st); break;
    case 4: f_launch<0, 2, 3, 512, 8, 1>(p, (int)grid, st); break;
    case 7: f_launch<1, 1, 2, 512, 16, 1>(p, (int)grid, st); break;
    case 8: f_launch<0, 2, 2, 4096, 16, 1>(p, (int)grid, st); break;
    case 12: f_launch<0, 2, 2, 512, 8, 2>(p, (int)grid, st); break;
    default: f_launch<0, 1, 2, 512, 16, 2>(p, (int)grid, st); break;
  }
}
"""

_MOE_CUDA_DECL = ("void f1_run(int64_t x, int64_t ids, int64_t tw, int64_t w13, int64_t w2, int64_t gs13, int64_t gs2, int64_t normw, int64_t ax, int64_t h, "
            "int64_t y, int64_t ssp, int64_t out, int64_t cnt, int64_t M, int64_t local_start, int64_t grid, int64_t variant, int64_t mode, int64_t stamps, int64_t stream);")

F1_CUDA = True
F1_MAX_TOKENS = 512  # the routing tables of the wide variants hold this many tokens
F1_WEIGHT_BYTES = 18432  # weight bytes of one stage: 8 warp chunks of 2304
# Variants raced in prepare(): index -> (description). The first dict is for GPUs with Hopper's shared memory, the second for smaller ones (local tests).
F1_VARIANTS = {9: "wide 256-row items, 256-k stages, 16-token tiles", 11: "wide 256-row items, 256-k stages, 32-token tiles"}
F1_VARIANTS_LOCAL = {4: "wide 128 k stages, 16-token tiles, 3 stages"}
F1_RACE_TOKENS = (1, 8, 16, 32, 64, 128, 256)  # a token count runs the winner of the smallest of these that holds it
# Spread of the per-expert popularity in the race routings, per bucket. Chosen so that the mean number of distinct local experts per call matches the task's loads: about 7.5, 7.6, 9 and 18 to 21 at 8, 16, 32 and 128 to 256 tokens.
F1_RACE_SKEW = {1: 0.03, 8: 0.05, 16: 0.09, 32: 0.08, 64: 0.06, 128: 0.04, 256: 0.035}
F1_RACE_ROUTINGS = 4  # routings averaged per bucket
F1_MARGIN = 0.98  # a variant replaces the Triton experts only when it is at least this much faster

# Layout of the 8 E2M1 codes of a word: code i // 2 pair, half i % 2 goes to bf16 register i, with field f (code bit 0 = mantissa, 1 and 2 = exponent, 3 = sign) stored at bit (target[f] + 16 * half - rot[i][f]) mod 32. The f1 kernel and the cu8 kernel use different rotations for plane 3 (f1 shifts its e1 field right by 2 where cu8 rotates by 14).
_F1_TARGET = (6, 7, 8, 15)
_F1_ROT = ((0, 0, 0, 0), (4, 4, 4, 4), (10, 10, 10, 10), (6, 6, 30, 6))
_MOE8_ROT = ((0, 0, 0, 0), (4, 4, 4, 4), (10, 10, 10, 10), (6, 6, 14, 6))
_F1_POS = [[[(_F1_TARGET[f] + 16 * h - _F1_ROT[i][f]) % 32 for f in range(4)] for h in range(2)] for i in range(4)]
_MOE8_POS = [[[(_F1_TARGET[f] + 16 * h - _MOE8_ROT[i][f]) % 32 for f in range(4)] for h in range(2)] for i in range(4)]
assert sorted(p for i in _F1_POS for h in i for p in h) == list(range(32))
assert sorted(p for i in _MOE8_POS for h in i for p in h) == list(range(32))


def _build_f1_cuda():
    """Compiles the MoE extension for this GPU. Returns the module, or None when it cannot be built; the Triton experts then run at every token count."""
    if not F1_CUDA or not torch.cuda.is_available():
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major == 9 else "")
        return load_inline(
            name="okc_decode_moe_f1",
            cpp_sources=_MOE_CUDA_DECL,
            cuda_sources=_MOE_CUDA_SRC,
            functions=["f1_run"],
            extra_cuda_cflags=["-O3", "-gencode", f"arch=compute_{arch},code=sm_{arch}"],
            verbose=False,
        )
    except Exception as exc:
        print("CUDA MoE unavailable:", exc)
        return None



# CUDA small-batch MoE from muse_moe_w4a16/cand_moe_cu8.py: one persistent kernel with a warp per 16-row weight tile. Used for one token, where it is faster than the Triton experts and the f1 kernel; same inputs and output as f1.
_MOE8_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Routed NVFP4 experts on one GPU: one persistent kernel with routing, gate/up GEMM + SwiGLU, down GEMM and the norm/weighted sum.
// Work is cut into tiles of 16 weight rows by the full K = 4096. One warp owns one tile; its weights stream through a private ring of 2304-byte chunks in shared memory.
// Weight layout (see the Python repack): a tile is 16 chunks of 256 k; a chunk is 2048 bytes of codes (4 sub-blocks of 64 k, 32 lanes, 4 words of 8 codes) then 256 bytes of scales.

constexpr int KDIM = 4096;
constexpr int NLOC = 32;
constexpr int NCH = 16;
constexpr int CHUNK_B = 2304;
constexpr int TILE_B = NCH * CHUNK_B;
constexpr int T1U = 512;  // gate/up tiles per expert: 8 gate rows + 8 up rows each
constexpr int T2U = 256;  // down tiles per expert: 16 output rows each
constexpr int ROWB = 2 * KDIM + 32;  // bytes per activation row in shared memory, padded so the fragment loads do not conflict
constexpr int MAXN = 512;  // routes held by the routing tables (at most 64 tokens)
constexpr int MAXJ = 96;
constexpr int CNT2 = MAXJ;
constexpr int CNTEXIT = MAXJ + 1;
constexpr long long EXP13 = (long long)T1U * TILE_B;
constexpr long long EXP2 = (long long)T2U * TILE_B;

struct Params {
  const __nv_bfloat16* x;
  const int* ids;
  const float* tw;
  const uint8_t* w13;
  const uint8_t* w2;
  const float* gs13;
  const float* gs2;
  const float* normw;
  __nv_bfloat16* inter;
  float* y;
  float* ssp;
  __nv_bfloat16* out;
  int* cnt;
  uint8_t* xs_g;  // only with XS_GLOBAL: per-CTA activation rows kept in global memory
  int M;
  int local_start;
};

struct Tab {
  int8_t loc[MAXN];
  int16_t pos[MAXN];
  int16_t tok[MAXN];
  int bc[16 * 32];
  int total[32];
  int start[32];
  int jexp[MAXJ];
  int joff[MAXJ];
  int jlen[MAXJ];
  int J;
  int nloc;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// Programmatic dependent launch: the trigger lets the next kernel start its blocks early, the wait blocks until the previous kernel has finished and its writes are visible. Both do nothing when the kernel is launched without the attribute.
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "l"(pol));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ uint64_t evict_first_policy() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}

// E2M1 codes to bf16 (value * 2^-126), 8 codes per word into the four A-fragment registers. The bit positions are the table D in the Python repack.
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  r0 = q & 0x81C081C0u;
  r1 = __funnelshift_l(q, q, 4) & 0x81C081C0u;
  r2 = __funnelshift_l(q, q, 10) & 0x81C081C0u;
  r3 = (__funnelshift_l(q, q, 6) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
}
__device__ __forceinline__ uint32_t bmul_lo(uint32_t a, uint32_t s) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&s)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul_hi(uint32_t a, uint32_t s) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&s)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Routing, identical in every CTA. Input: p.ids. Output in T: pos[route] = place of a local route in expert order (-1 if not local), tok[place] = its token, and the job list (an expert's routes cut into groups of TJ).
template <int NW, int TJ>
__device__ void route(const Params& p, Tab& T) {
  constexpr int NT = NW * 32;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int n = p.M * 8;
  for (int i = tid; i < 16 * 32; i += NT) T.bc[i] = 0;
  for (int i = tid; i < n; i += NT) {
    const int loc = p.ids[i] - p.local_start;
    T.loc[i] = (loc >= 0 && loc < NLOC) ? loc : -1;
  }
  __syncthreads();
  const int nb = (n + 31) >> 5;
  for (int b = warp; b < nb; b += NW) {
    const int idx = b * 32 + lane;
    const int loc = idx < n ? T.loc[idx] : -1;
    const unsigned m = __match_any_sync(0xffffffffu, loc);
    if (loc >= 0 && lane == __ffs(m) - 1) T.bc[b * 32 + loc] = __popc(m);
  }
  __syncthreads();
  if (warp == 0) {
    int run = 0;
    for (int b = 0; b < nb; ++b) {
      const int c = T.bc[b * 32 + lane];
      T.bc[b * 32 + lane] = run;
      run += c;
    }
    int incl = run;
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, d);
      if (lane >= d) incl += v;
    }
    const int start = incl - run;
    T.total[lane] = run;
    T.start[lane] = start;
    const int nj = (run + TJ - 1) / TJ;
    int jincl = nj;
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, jincl, d);
      if (lane >= d) jincl += v;
    }
    const int jfirst = jincl - nj;
    for (int q = 0; q < nj; ++q) {
      T.jexp[jfirst + q] = lane;
      T.joff[jfirst + q] = start + q * TJ;
      T.jlen[jfirst + q] = min(TJ, run - q * TJ);
    }
    if (lane == 31) {
      T.nloc = incl;
      T.J = jincl;
    }
  }
  __syncthreads();
  for (int b = warp; b < nb; b += NW) {
    const int idx = b * 32 + lane;
    const int loc = idx < n ? T.loc[idx] : -1;
    const unsigned m = __match_any_sync(0xffffffffu, loc);
    if (idx < n) {
      int pos = -1;
      if (loc >= 0) {
        pos = T.start[loc] + T.bc[b * 32 + loc] + __popc(m & ((1u << lane) - 1u));
        T.tok[pos] = (int16_t)(idx >> 3);
      }
      T.pos[idx] = (int16_t)pos;
    }
  }
  __syncthreads();
}

// The tasks of a CTA are a contiguous range [lo, hi) of the task numbers of each phase (phase 0: gate/up tiles, phase 1: down tiles), and a task number is job * tiles-per-expert + tile.
// A segment is the part of that range that belongs to one job. Warp w of the CTA takes tasks t0 + w, t0 + w + NW, ... of every segment.
// Gen walks the chunk stream of one warp (task by task, 16 chunks each) so the prefetch can run ahead of the compute across segments.
struct Lim {
  int lo[2], hi[2];
  int warp;
  const uint8_t* w[2];
};
struct Gen {
  int ph, t0, t, seg_hi, ck;
  bool done;
  const uint8_t* tb;
};

template <int NW>
__device__ __forceinline__ void gen_fix(Gen& g, const Lim& L, const Tab& T) {
  while (!g.done && g.t >= g.seg_hi) {
    g.t0 = g.seg_hi;
    if (g.t0 >= L.hi[g.ph]) {
      if (g.ph == 1) {
        g.done = true;
        break;
      }
      g.ph = 1;
      g.t0 = L.lo[1];
      if (g.t0 >= L.hi[1]) {
        g.done = true;
        break;
      }
    }
    const int Tj = g.ph ? T2U : T1U;
    g.seg_hi = min(L.hi[g.ph], (g.t0 / Tj + 1) * Tj);
    g.t = g.t0 + L.warp;
  }
  if (!g.done) {
    const int Tj = g.ph ? T2U : T1U;
    const int job = g.t / Tj;
    g.tb = L.w[g.ph] + (long long)T.jexp[job] * (g.ph ? EXP2 : EXP13) + (long long)(g.t - job * Tj) * TILE_B;
  }
}
template <int NW>
__device__ __forceinline__ void gen_step(Gen& g, const Lim& L, const Tab& T) {
  if (++g.ck == NCH) {
    g.ck = 0;
    g.t += NW;
    gen_fix<NW>(g, L, T);
  }
}

__device__ __forceinline__ void issue_chunk(uint32_t dst, const uint8_t* src, int lane, uint64_t pol) {
#pragma unroll
  for (int i = 0; i < 4; ++i) cp16(dst + (lane + 32 * i) * 16, src + (lane + 32 * i) * 16, pol);
  if (lane < 16) cp16(dst + (128 + lane) * 16, src + (128 + lane) * 16, pol);
}

// One chunk of one tile: 16 steps of k16. Input: the chunk in shared memory (codes then scales), the activation rows xs (NG groups of 8 tokens), chunk number ck. Output: acc += weights * activations.
template <int NG>
__device__ __forceinline__ void consume(const uint8_t* slot, const uint8_t* xs, int ck, int lane, float (*acc)[4]) {
  const int g = lane >> 2, c = lane & 3;
  const uint8_t* xrow = xs + g * ROWB + (ck * 256 + 4 * c) * 2;
#pragma unroll
  for (int sub = 0; sub < 4; ++sub) {
    const uint4 q = *reinterpret_cast<const uint4*>(slot + sub * 512 + lane * 16);
    const uint2 sc = *reinterpret_cast<const uint2*>(slot + 2048 + sub * 64 + g * 8);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t w = j == 0 ? q.x : j == 1 ? q.y : j == 2 ? q.z : q.w;
      const uint32_t sw = (j >> 1) ? sc.y : sc.x;
      // two scale bytes (row g, row g + 8) as bf16x2 holding scale * 2^119
      const uint32_t s = __byte_perm(sw, 0u, (j & 1) ? 0x4342u : 0x4140u) * 16u + 0x77807780u;
      uint32_t r0, r1, r2, r3;
      dq4(w, r0, r1, r2, r3);
      const uint32_t a0 = bmul_lo(r0, s), a1 = bmul_hi(r1, s), a2 = bmul_lo(r2, s), a3 = bmul_hi(r3, s);
#pragma unroll
      for (int q8 = 0; q8 < NG; ++q8) {
        const uint2 b = *reinterpret_cast<const uint2*>(xrow + q8 * 8 * ROWB + (sub * 64 + j * 16) * 2);
        mma_bf16(acc[q8], a0, a1, a2, a3, b.x, b.y);
      }
    }
  }
}

// Loads the activation rows of one job into shared memory. Phase 0 rows are hidden states of the job's tokens; phase 1 rows are the intermediate rows written by the phase 0 tasks, so it first waits until all of them are done.
template <int NW>
__device__ __forceinline__ void switch_x(const Params& p, const Tab& T, uint8_t* xs, int ph, int job) {
  constexpr int NT = NW * 32;
  __syncthreads();
  if (ph == 1) {
    if (threadIdx.x == 0) {
      while (ld_acquire(p.cnt + job) < T1U) {
      }
    }
    __syncthreads();
  }
  const int len = T.jlen[job], off = T.joff[job];
  const int total = len * 512;
  for (int base = threadIdx.x; base < total; base += 4 * NT) {
    uint4 v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int idx = base + k * NT;
      if (idx < total) {
        const int r = idx >> 9, c = idx & 511;
        const uint4* src = ph == 0 ? reinterpret_cast<const uint4*>(p.x + (size_t)T.tok[off + r] * KDIM)
                                   : reinterpret_cast<const uint4*>(p.inter + (size_t)(off + r) * KDIM);
        v[k] = __ldcg(src + c);
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int idx = base + k * NT;
      if (idx < total) {
        const int r = idx >> 9, c = idx & 511;
        *reinterpret_cast<uint4*>(xs + r * ROWB + c * 16) = v[k];
      }
    }
  }
  __syncthreads();
}

template <int NG, int NS, int NW>
__device__ __forceinline__ void run_chunks(const Lim& L, const Tab& T, Gen& g, uint32_t ring_s, const uint8_t* ring, int& cidx, const uint8_t* xs,
                                           int lane, uint64_t pol, float (*acc)[4]) {
  for (int ck = 0; ck < NCH; ++ck) {
    cp_wait<NS - 2>();
    __syncwarp();
    if (!g.done) {
      issue_chunk(ring_s + ((cidx + NS - 1) & (NS - 1)) * CHUNK_B, g.tb + g.ck * CHUNK_B, lane, pol);
      gen_step<NW>(g, L, T);
    }
    cp_commit();
    consume<NG>(ring + (cidx & (NS - 1)) * CHUNK_B, xs, ck, lane, acc);
    ++cidx;
  }
}

template <int NG, int NS, int NW>
__global__ void __launch_bounds__(NW * 32, 1) moe_kernel(Params p) {
  constexpr int NT = NW * 32;
  constexpr int TJ = 8 * NG;
  extern __shared__ __align__(128) uint8_t smem[];
#ifdef XS_GLOBAL
  uint8_t* xs = p.xs_g + (size_t)blockIdx.x * (NG * 8 * ROWB);
  uint8_t* ring_all = smem;
#else
  uint8_t* xs = smem;
  uint8_t* ring_all = smem + NG * 8 * ROWB;
#endif
  Tab& T = *reinterpret_cast<Tab*>(ring_all + NW * NS * CHUNK_B);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g8 = lane >> 2, c4 = lane & 3;

  pdl_trigger();
  pdl_wait();
  if (p.M <= 16) {
    for (int i = tid; i < p.M * 64; i += NT) asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const uint8_t*>(p.x) + (size_t)(i >> 6) * (2 * KDIM) + (size_t)(i & 63) * 128));
  }
  route<NW, TJ>(p, T);

  const int G = gridDim.x, cta = blockIdx.x;
  const int J = T.J;
  const int T1 = J * T1U, T2 = J * T2U;
  Lim L;
  L.lo[0] = (int)((long long)cta * T1 / G);
  L.hi[0] = (int)((long long)(cta + 1) * T1 / G);
  L.lo[1] = (int)((long long)cta * T2 / G);
  L.hi[1] = (int)((long long)(cta + 1) * T2 / G);
  L.warp = warp;
  L.w[0] = p.w13;
  L.w[1] = p.w2;

  Gen g;
  g.ph = 0;
  g.t0 = g.t = g.seg_hi = L.lo[0];
  g.ck = 0;
  g.done = false;
  g.tb = nullptr;
  gen_fix<NW>(g, L, T);

  const uint64_t pol = evict_first_policy();
  const uint8_t* ring = ring_all + warp * NS * CHUNK_B;
  const uint32_t ring_s = smem_u32(ring);
  // The activation rows of the first segment are loaded before the weight prefetch, so they are not queued behind it.
  bool first = true;
  if (L.lo[0] < L.hi[0]) switch_x<NW>(p, T, xs, 0, L.lo[0] / T1U);
  else if (L.lo[1] < L.hi[1]) switch_x<NW>(p, T, xs, 1, L.lo[1] / T2U);
  for (int i = 0; i < NS - 1; ++i) {
    if (!g.done) {
      issue_chunk(ring_s + i * CHUNK_B, g.tb + g.ck * CHUNK_B, lane, pol);
      gen_step<NW>(g, L, T);
    }
    cp_commit();
  }
  int cidx = 0;

  for (int ph = 0; ph < 2; ++ph) {
    const int Tj = ph ? T2U : T1U;
    const int hi = L.hi[ph];
    for (int t0 = L.lo[ph]; t0 < hi;) {
      const int job = t0 / Tj;
      const int seg_hi = min(hi, (job + 1) * Tj);
      if (first) first = false;
      else switch_x<NW>(p, T, xs, ph, job);
      const int e = T.jexp[job], off = T.joff[job], len = T.jlen[job];
      for (int t = t0 + warp; t < seg_hi; t += NW) {
        const int u = t - job * Tj;
        float acc[NG][4];
#pragma unroll
        for (int q = 0; q < NG; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.f;
        run_chunks<NG, NS, NW>(L, T, g, ring_s, ring, cidx, xs, lane, pol, acc);
        if (ph == 0) {
          // acc rows g8 and g8 + 8 are the gate and up value of intermediate column 8u + g8
          const float sc = p.gs13[e] * 128.f;
#pragma unroll
          for (int q = 0; q < NG; ++q) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int col = q * 8 + 2 * c4 + h;
              if (col < len) {
                const float gate = acc[q][h] * sc, up = acc[q][2 + h] * sc;
                const float val = __fdividef(gate, 1.f + __expf(-gate)) * up;
                p.inter[(size_t)(off + col) * KDIM + 8 * u + g8] = __float2bfloat16(val);
              }
            }
          }
          __threadfence();
          __syncwarp();
          if (lane == 0) {
            __threadfence();
            atomicAdd(p.cnt + job, 1);
          }
        } else {
          const float sc = p.gs2[e] * 128.f;
          const int n0 = 16 * u;
          const float w0 = p.normw[n0 + g8], w1 = p.normw[n0 + g8 + 8];
#pragma unroll
          for (int q = 0; q < NG; ++q) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int col = q * 8 + 2 * c4 + h;
              const float ya = acc[q][h] * sc, yb = acc[q][2 + h] * sc;
              const bool valid = col < len;
              if (valid) {
                float* yr = p.y + (size_t)(off + col) * KDIM + n0;
                yr[g8] = ya;
                yr[g8 + 8] = yb;
              }
              const float va = ya * w0, vb = yb * w1;
              float v = va * va + vb * vb;
              v += __shfl_xor_sync(0xffffffffu, v, 4);
              v += __shfl_xor_sync(0xffffffffu, v, 8);
              v += __shfl_xor_sync(0xffffffffu, v, 16);
              if (valid && g8 == 0) p.ssp[(size_t)(off + col) * 256 + u] = v;
            }
          }
          __threadfence();
          __syncwarp();
          if (lane == 0) {
            __threadfence();
            atomicAdd(p.cnt + CNT2, 1);
          }
        }
      }
      t0 = seg_hi;
    }
  }
  cp_wait<0>();

  // Final pass: out[token] = sum over its local routes of weight * rmsnorm(y * (1 + w)). Item = (token, 256 columns), one warp each.
  if (tid == 0) {
    while (ld_acquire(p.cnt + CNT2) < T2) {
    }
  }
  __syncthreads();
  const int items = p.M * 16;
  for (int item = cta * NW + warp; item < items; item += G * NW) {
    const int tok = item >> 4, col0 = (item & 15) * 256 + lane * 4;
    float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f), a1 = a0;
    for (int k = 0; k < 8; ++k) {
      const int pos = T.pos[tok * 8 + k];
      if (pos < 0) continue;
      float s = 0.f;
      for (int u = lane; u < 256; u += 32) s += __ldcg(p.ssp + (size_t)pos * 256 + u);
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
      const float f = rsqrtf(s * (1.f / KDIM) + 1e-8f) * p.tw[tok * 8 + k];
      const float4 y0 = __ldcg(reinterpret_cast<const float4*>(p.y + (size_t)pos * KDIM + col0));
      const float4 y1 = __ldcg(reinterpret_cast<const float4*>(p.y + (size_t)pos * KDIM + col0 + 128));
      const float4 n0 = *reinterpret_cast<const float4*>(p.normw + col0);
      const float4 n1 = *reinterpret_cast<const float4*>(p.normw + col0 + 128);
      a0.x += y0.x * n0.x * f; a0.y += y0.y * n0.y * f; a0.z += y0.z * n0.z * f; a0.w += y0.w * n0.w * f;
      a1.x += y1.x * n1.x * f; a1.y += y1.y * n1.y * f; a1.z += y1.z * n1.z * f; a1.w += y1.w * n1.w * f;
    }
    __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)tok * KDIM + col0);
    o[0] = __floats2bfloat162_rn(a0.x, a0.y);
    o[1] = __floats2bfloat162_rn(a0.z, a0.w);
    o[64] = __floats2bfloat162_rn(a1.x, a1.y);
    o[65] = __floats2bfloat162_rn(a1.z, a1.w);
  }

  // The last CTA to finish resets the counters for the next launch.
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    if (atomicAdd(p.cnt + CNTEXIT, 1) == G - 1) {
      for (int i = 0; i <= CNTEXIT; ++i) atomicExch(p.cnt + i, 0);
    }
  }
}

template <int NG, int NS, int NW>
static size_t smem_bytes() {
#ifdef XS_GLOBAL
  return (size_t)NW * NS * CHUNK_B + sizeof(Tab);
#else
  return (size_t)NG * 8 * ROWB + (size_t)NW * NS * CHUNK_B + sizeof(Tab);
#endif
}

template <int NG, int NS, int NW>
static void launch(const Params& p, int grid, cudaStream_t st, bool pdl) {
  cudaFuncSetAttribute(moe_kernel<NG, NS, NW>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes<NG, NS, NW>());
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(NW * 32);
  cfg.dynamicSmemBytes = smem_bytes<NG, NS, NW>();
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  cudaLaunchKernelEx(&cfg, moe_kernel<NG, NS, NW>, p);
}

// variant 0: up to 8 tokens per job (NG = 1); variant 1: up to 16 (NG = 2). Variants 2 and 3 are the same with 4-slot rings, for GPUs with less shared memory (built with XS_GLOBAL).
void moe_run(int64_t x, int64_t ids, int64_t tw, int64_t w13, int64_t w2, int64_t gs13, int64_t gs2, int64_t normw, int64_t inter, int64_t y,
             int64_t ssp, int64_t out, int64_t cnt, int64_t xs_g, int64_t M, int64_t local_start, int64_t grid, int64_t variant, int64_t pdl, int64_t stream) {
  Params p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x);
  p.ids = reinterpret_cast<const int*>(ids);
  p.tw = reinterpret_cast<const float*>(tw);
  p.w13 = reinterpret_cast<const uint8_t*>(w13);
  p.w2 = reinterpret_cast<const uint8_t*>(w2);
  p.gs13 = reinterpret_cast<const float*>(gs13);
  p.gs2 = reinterpret_cast<const float*>(gs2);
  p.normw = reinterpret_cast<const float*>(normw);
  p.inter = reinterpret_cast<__nv_bfloat16*>(inter);
  p.y = reinterpret_cast<float*>(y);
  p.ssp = reinterpret_cast<float*>(ssp);
  p.out = reinterpret_cast<__nv_bfloat16*>(out);
  p.cnt = reinterpret_cast<int*>(cnt);
  p.xs_g = reinterpret_cast<uint8_t*>(xs_g);
  p.M = (int)M;
  p.local_start = (int)local_start;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  switch (variant) {
    case 0: launch<1, 8, 8>(p, (int)grid, st, pdl != 0); break;
    case 1: launch<2, 4, 8>(p, (int)grid, st, pdl != 0); break;
    case 2: launch<1, 4, 8>(p, (int)grid, st, pdl != 0); break;
    default: launch<2, 4, 8>(p, (int)grid, st, pdl != 0); break;
  }
}

"""

_MOE8_CUDA_DECL = ("void moe_run(int64_t x, int64_t ids, int64_t tw, int64_t w13, int64_t w2, int64_t gs13, int64_t gs2, int64_t normw, int64_t inter, "
                   "int64_t y, int64_t ssp, int64_t out, int64_t cnt, int64_t xs_g, int64_t M, int64_t local_start, int64_t grid, int64_t variant, int64_t pdl, int64_t stream);")

MOE8_CUDA = True
MOE8_RACE_TOKENS = (1,)  # token buckets where the race tries this kernel
MOE8_TILE_BYTES = 16 * 2304


def _build_moe8_cuda():
    """Compiles the small-batch MoE extension for this GPU. Returns the module, or None when it cannot be built."""
    if not MOE8_CUDA or not torch.cuda.is_available():
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major == 9 else "")
        return load_inline(
            name="okc_decode_moe_cu8" + ("_local" if major < 9 else ""),
            cpp_sources=_MOE8_CUDA_DECL,
            cuda_sources=_MOE8_CUDA_SRC,
            functions=["moe_run"],
            extra_cuda_cflags=["-O3", "-gencode", f"arch=compute_{arch},code=sm_{arch}"] + (["-DXS_GLOBAL"] if major < 9 else []),
            verbose=False,
        )
    except Exception as exc:
        print("CUDA small-batch MoE unavailable:", exc)
        return None


BUILD_WORKERS = 3  # extensions compiled at the same time; each build is mostly nvcc plus the torch extension wrapper


def _build_all_cuda():
    """Builds the five CUDA extensions, in parallel threads when BUILD_WORKERS is above 1."""
    builders = (_build_attn_cuda, _build_small_cuda, _build_gemv_cuda, _build_f1_cuda, _build_moe8_cuda)
    if BUILD_WORKERS <= 1:
        return [b() for b in builders]
    with ThreadPoolExecutor(BUILD_WORKERS) as pool:
        return [f.result() for f in [pool.submit(b) for b in builders]]


_ATTN_EXT, _SMALL_EXT, _GEMV_EXT, _F1_EXT, _MOE8_EXT = _build_all_cuda()
_ATTN_WS = {}
_N_SM = torch.cuda.get_device_properties(0).multi_processor_count if torch.cuda.is_available() else 132
_BIG_SMEM = torch.cuda.is_available() and torch.cuda.get_device_properties(0).shared_memory_per_block_optin >= 160 * 1024


def _f1_variants() -> dict:
    return F1_VARIANTS_LOCAL if torch.cuda.get_device_capability()[0] < 9 else F1_VARIANTS


def _f1_pack(codes: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """codes uint8 [B * 256, 4096 / 2] (low nibble first) and scale bytes uint8 [B * 256, 4096 / 16], rows already in the order [block][warp][tile][row in tile], to uint8 [B, 32 stages, 18432].
    A stage holds 8 warp chunks; a chunk is 2048 bytes of codes [sub = 2 tile + 64-k half][lane][k16 step] then 256 bytes of scales [sub][g][step][row g or g + 8]."""
    rows = codes.shape[0]
    nb = rows // 256
    nib = torch.stack((codes & 15, codes >> 4), dim=-1).reshape(rows, D_EXPERT).to(torch.int32)
    nib ^= (sf >> 7).to(torch.int32).repeat_interleave(16, dim=1) * 8  # a negative scale becomes a positive one with the signs of its 16 codes flipped
    sfp = sf & 0x7F
    # nib: block, warp, tile, half, g, kc, hf, step, c, element -> block, kc, warp, tile, hf, g, c, step, half, element
    n = nib.reshape(nb, 8, 2, 2, 8, 32, 2, 4, 4, 4).permute(0, 5, 1, 2, 6, 4, 8, 7, 3, 9)
    word = torch.zeros((nb, 32, 8, 2, 2, 8, 4, 4), dtype=torch.int32, device=codes.device)
    for i in range(4):
        for half in range(2):
            code = n[..., i & 1, 2 * (i >> 1) + half]
            for f in range(4):
                word |= ((code >> f) & 1) << _F1_POS[i][half][f]
    code_bytes = word.reshape(nb, 32, 8, 512).contiguous().view(torch.uint8).reshape(nb, 32, 8, 2048)
    # sfp: block, warp, tile, half, g, kc, hf, step -> block, kc, warp, tile, hf, g, step, half
    scale_bytes = sfp.reshape(nb, 8, 2, 2, 8, 32, 2, 4).permute(0, 5, 1, 2, 6, 4, 7, 3).reshape(nb, 32, 8, 256)
    return torch.cat((code_bytes, scale_bytes), dim=3).reshape(nb, 32, F1_WEIGHT_BYTES)


def _f1_prepare(weights: Weights, device):
    """Repacks the local experts for the f1 kernel. Returns None if a scale byte is outside the normal E4M3 range 0x08..0x7E (after clearing its sign)."""
    w13 = torch.empty((LOCAL_EXPERTS, 32 * 32 * F1_WEIGHT_BYTES), dtype=torch.uint8, device=device)
    w2 = torch.empty((LOCAL_EXPERTS, 16 * 32 * F1_WEIGHT_BYTES), dtype=torch.uint8, device=device)
    # Phase 0 block b, warp w: gate rows 128 b + 16 w .. + 15 then the same up rows. Phase 1 block b, warp w: rows 256 b + 32 w .. + 31 (already in order).
    gate = torch.arange(D_EXPERT, device=device).reshape(32, 8, 16)
    order0 = torch.stack((gate, gate + D_EXPERT), dim=2).reshape(-1)
    for e in range(LOCAL_EXPERTS):
        sfb13 = weights["w13_sf"][e].to(device).view(torch.uint8)
        sfb2 = weights["w2_sf"][e].to(device).view(torch.uint8)
        for sfb in (sfb13, sfb2):
            mag = sfb & 0x7F
            if int(mag.min()) < 0x08 or int(mag.max()) > 0x7E:
                return None
        w13[e] = _f1_pack(weights["w13"][e].to(device)[order0], sfb13[order0]).reshape(-1)
        w2[e] = _f1_pack(weights["w2"][e].to(device), sfb2).reshape(-1)
    n = F1_MAX_TOKENS * TOP_K
    return {
        "w13": w13, "w2": w2,
        "gs13": weights["w13_gs"][:LOCAL_EXPERTS].to(device=device, dtype=torch.float32).contiguous(),
        "gs2": weights["w2_gs"][:LOCAL_EXPERTS].to(device=device, dtype=torch.float32).contiguous(),
        "normw": (1.0 + weights["post_expert_norm"].float()).to(device).contiguous(),
        "ax": torch.empty((n, D_EXPERT), dtype=torch.bfloat16, device=device),
        "h": torch.empty((n, D_EXPERT), dtype=torch.bfloat16, device=device),
        "y": torch.empty((3 * n, D_EXPERT), dtype=torch.float32, device=device),  # rows [n, 3 n): gate and up partial sums of split items
        "ssp": torch.empty((n, 256), dtype=torch.float32, device=device),
        "out": torch.empty((F1_MAX_TOKENS, D_EXPERT), dtype=torch.bfloat16, device=device),
        "cnt": torch.zeros(64 + 16384, dtype=torch.int32, device=device),  # 64 counters, then one pair counter per item
        "stamps": torch.zeros(1024 * 8, dtype=torch.int64, device=device),
        "grid": _N_SM,
    }


def _f1_run(x: torch.Tensor, topk_weights: torch.Tensor, local_ids: torch.Tensor, f1: dict, variant: int) -> torch.Tensor:
    """The moe_experts seam on the f1 kernel. Same inputs as moe_experts; the output is a slice of a buffer kept in f1, valid until the next call."""
    tokens = x.shape[0]
    out = f1["out"][:tokens]
    _F1_EXT.f1_run(x.data_ptr(), local_ids.data_ptr(), topk_weights.data_ptr(), f1["w13"].data_ptr(), f1["w2"].data_ptr(), f1["gs13"].data_ptr(), f1["gs2"].data_ptr(),
                   f1["normw"].data_ptr(), f1["ax"].data_ptr(), f1["h"].data_ptr(), f1["y"].data_ptr(), f1["ssp"].data_ptr(), out.data_ptr(), f1["cnt"].data_ptr(),
                   tokens, 0, f1["grid"], variant, 0, f1["stamps"].data_ptr(), torch.cuda.current_stream().cuda_stream)
    return out


def _moe8_pack_tiles(codes: torch.Tensor, sf: torch.Tensor, gate_up: bool) -> torch.Tensor:
    """codes uint8 [R, 4096 / 2] (low nibble first), scale bytes uint8 [R, 4096 / 16] -> uint8 [tiles, 16 * 2304].
    gate_up: R = 2 * 4096 and tile t holds gate rows 8t..8t+7 then up rows 8t..8t+7; otherwise tile t holds rows 16t..16t+15.
    A tile is 16 chunks of 256 weights per row; a chunk is the 2048 bytes of codes in the order [sub-block of 64][lane][step j] followed by 256 bytes of scales [sub][g][j][row g or g + 8]."""
    rows = codes.shape[0]
    nib = torch.stack((codes & 15, codes >> 4), dim=-1).reshape(rows, D_EXPERT).to(torch.int32)
    nib ^= (sf >> 7).to(torch.int32).repeat_interleave(16, dim=1) * 8  # a negative scale becomes a positive one with the signs of its 16 codes flipped
    sfp = sf & 0x7F
    if gate_up:
        half = rows // 2
        nib = torch.cat((nib[:half].reshape(-1, 8, D_EXPERT), nib[half:].reshape(-1, 8, D_EXPERT)), dim=1)
        sfp = torch.cat((sfp[:half].reshape(-1, 8, D_EXPERT // 16), sfp[half:].reshape(-1, 8, D_EXPERT // 16)), dim=1)
    else:
        nib = nib.reshape(-1, 16, D_EXPERT)
        sfp = sfp.reshape(-1, 16, D_EXPERT // 16)
    tiles = nib.shape[0]
    n = nib.reshape(tiles, 2, 8, 16, 4, 4, 4, 4)  # tile, row half, g, chunk, sub-block, step, c, element
    word = torch.zeros((tiles, 16, 4, 8, 4, 4), dtype=torch.int32, device=codes.device)  # tile, chunk, sub-block, g, c, step
    for i in range(4):
        for half in range(2):
            code = n[:, i & 1, :, :, :, :, :, 2 * (i >> 1) + half].permute(0, 2, 3, 1, 5, 4)
            for f in range(4):
                word |= ((code >> f) & 1) << _MOE8_POS[i][half][f]
    code_bytes = word.reshape(tiles, 16, 4, 32, 4).contiguous().view(torch.uint8).reshape(tiles, 16, 2048)
    scale_bytes = sfp.reshape(tiles, 2, 8, 16, 4, 4).permute(0, 3, 4, 2, 5, 1).reshape(tiles, 16, 256)
    return torch.cat((code_bytes, scale_bytes), dim=2).reshape(tiles, MOE8_TILE_BYTES)


def _moe8_prepare(weights: Weights, device):
    """Repacks the local experts for the small-batch kernel. Returns None if a scale byte is outside the normal E4M3 range 0x08..0x7E (after clearing its sign)."""
    w13 = torch.empty((LOCAL_EXPERTS, 512 * MOE8_TILE_BYTES), dtype=torch.uint8, device=device)
    w2 = torch.empty((LOCAL_EXPERTS, 256 * MOE8_TILE_BYTES), dtype=torch.uint8, device=device)
    for e in range(LOCAL_EXPERTS):
        for src, sfs, dst, gate_up in ((weights["w13"], weights["w13_sf"], w13, True), (weights["w2"], weights["w2_sf"], w2, False)):
            sfb = sfs[e].to(device).view(torch.uint8)
            mag = sfb & 0x7F
            if int(mag.min()) < 0x08 or int(mag.max()) > 0x7E:
                return None
            dst[e] = _moe8_pack_tiles(src[e].to(device), sfb, gate_up).reshape(-1)
    n = 64 * TOP_K
    local = torch.cuda.get_device_capability()[0] < 9
    return {
        "w13": w13, "w2": w2,
        "gs13": weights["w13_gs"][:LOCAL_EXPERTS].to(device=device, dtype=torch.float32).contiguous(),
        "gs2": weights["w2_gs"][:LOCAL_EXPERTS].to(device=device, dtype=torch.float32).contiguous(),
        "normw": (1.0 + weights["post_expert_norm"].float()).to(device).contiguous(),
        "inter": torch.empty((n, D_EXPERT), dtype=torch.bfloat16, device=device),
        "y": torch.empty((n, D_EXPERT), dtype=torch.float32, device=device),
        "ssp": torch.empty((n, 256), dtype=torch.float32, device=device),
        "out": torch.empty((64, D_EXPERT), dtype=torch.bfloat16, device=device),
        "cnt": torch.zeros(128, dtype=torch.int32, device=device),
        "xs_g": torch.empty(132 * 2 * 8 * (2 * D_EXPERT + 32) if local else 1, dtype=torch.uint8, device=device),
        "grid": _N_SM,
        "variant": 2 if local else 0,
    }


def _moe8_run(x: torch.Tensor, topk_weights: torch.Tensor, local_ids: torch.Tensor, cu: dict) -> torch.Tensor:
    """The moe_experts seam on the small-batch kernel, for up to 8 tokens. The output is a slice of a buffer kept in cu, valid until the next call."""
    tokens = x.shape[0]
    out = cu["out"][:tokens]
    _MOE8_EXT.moe_run(x.data_ptr(), local_ids.data_ptr(), topk_weights.data_ptr(), cu["w13"].data_ptr(), cu["w2"].data_ptr(), cu["gs13"].data_ptr(), cu["gs2"].data_ptr(),
                      cu["normw"].data_ptr(), cu["inter"].data_ptr(), cu["y"].data_ptr(), cu["ssp"].data_ptr(), out.data_ptr(), cu["cnt"].data_ptr(), cu["xs_g"].data_ptr(),
                      tokens, 0, cu["grid"], cu["variant"], int(cu.get("pdl", False) and _pdl_on(tokens)), torch.cuda.current_stream().cuda_stream)
    return out


def _f1_bucket(tokens: int):
    """The smallest entry of F1_RACE_TOKENS that holds tokens, or None above the largest."""
    return next((b for b in F1_RACE_TOKENS if tokens <= b), None)


def _moe_race_inputs(tokens: int, seed: int, skew: float):
    """Random normed hidden states and a routing: top-8 of 256 experts under heavy-tailed per-expert popularity of spread `skew`, the ids rotated so that experts 0 to 31 are the busiest range. Returns (x, topk_weights, local_ids)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((tokens, D_EXPERT), generator=gen, device="cuda").to(torch.bfloat16)
    scores = torch.rand((tokens, N_EXPERTS), generator=gen, device="cuda")
    z = torch.randn((N_EXPERTS,), generator=gen, device="cuda")
    u = torch.rand((N_EXPERTS,), generator=gen, device="cuda").clamp(min=1e-12)
    scores = scores + skew * z / (-u.log()).sqrt()
    routed = scores.topk(TOP_K, dim=-1)
    busiest = torch.bincount((routed.indices // LOCAL_EXPERTS).flatten(), minlength=N_EXPERTS // LOCAL_EXPERTS).argmax()
    ids = (routed.indices - LOCAL_EXPERTS * busiest) % N_EXPERTS
    local_ids = torch.where(ids < LOCAL_EXPERTS, ids, -1).to(torch.int32).contiguous()
    return x, (routed.values / routed.values.sum(-1, keepdim=True)).float().contiguous(), local_ids


def _race_moe(state: dict, flush, flush_us: float) -> None:
    """Times the Triton experts and each CUDA path for every bucket of F1_RACE_TOKENS under cold-L2 graph replay on F1_RACE_ROUTINGS random routings, and records in state["moe_route"][bucket] the fastest path: an f1 variant number, "cu8", or None when Triton wins. A path whose output differs from Triton's by more than 4e-3 in relative L2 is dropped."""
    f1, cu8 = state["f1"], state["cu8"]
    state["moe_route"] = {}
    for bucket in F1_RACE_TOKENS:
        datas = [_moe_race_inputs(bucket, 1000 + 7 * bucket + r, F1_RACE_SKEW[bucket]) for r in range(F1_RACE_ROUTINGS)]
        refs = [_triton_experts_v4(x, tw, ids, state).clone() for x, tw, ids in datas]
        paths = {None: lambda x, tw, ids: _triton_experts_v4(x, tw, ids, state)}
        for v in (f1["variants"] if f1 is not None else []):
            paths[v] = lambda x, tw, ids, v=v: _f1_run(x, tw, ids, f1, v)
        if cu8 is not None and bucket in MOE8_RACE_TOKENS:
            paths["cu8"] = lambda x, tw, ids: _moe8_run(x, tw, ids, cu8)
        times = {}
        for name, run in paths.items():
            try:
                if name is not None and not all(_rel_l2(run(*d), r) <= 4e-3 for d, r in zip(datas, refs)):
                    print(f"[moe] bucket {bucket} path {name} rejected: output differs from the Triton experts")
                    continue
                times[name] = (_time_graph(lambda: [run(*d) for d in datas], flush) - flush_us) / len(datas)
            except Exception as e:
                print(f"[moe] bucket {bucket} path {name} failed: {type(e).__name__}: {str(e)[:100]}")
                torch.cuda.synchronize()
        best = None
        for name, t in times.items():
            if name is not None and t < times[None] * F1_MARGIN and (best is None or t < times[best]):
                best = name
        state["moe_route"][bucket] = best
        label = lambda n: "triton" if n is None else n if isinstance(n, str) else f"f1v{n}"
        print(f"[moe] bucket {bucket}: " + ", ".join(f"{label(n)} {t:.1f}" for n, t in times.items()) + f" us -> {label(best)}")


def _prepare_moe(state: dict, weights: Weights, device) -> None:
    """Sets state["f1"], state["cu8"] and the per-bucket state["moe_route"] when the extensions built, the scale bytes fit and the race runs; a path that fails is left out and the Triton experts run in its place."""
    t0 = time.perf_counter()
    state["f1"] = state["cu8"] = None
    state["moe_route"] = {}
    for key, ext, prepare_fn in (("f1", _F1_EXT, _f1_prepare), ("cu8", _MOE8_EXT, _moe8_prepare)):
        if ext is None:
            continue
        try:
            state[key] = prepare_fn(weights, device)
            if state[key] is None:
                print(f"[moe] {key}: scale bytes outside the normal range, path off")
        except Exception as e:
            state[key] = None
            print(f"[moe] {key} off: {type(e).__name__}: {str(e)[:300]}")
            torch.cuda.synchronize()
    if state["f1"] is not None:
        state["f1"]["variants"] = sorted(_f1_variants())
    if state["f1"] is None and state["cu8"] is None:
        return
    try:
        flush, flush_us = _make_flush(device)
        _race_moe(state, flush, flush_us)
        torch.cuda.synchronize()
        print(f"[moe] repack and race took {time.perf_counter() - t0:.0f}s; routes {state['moe_route']}")
    except Exception as e:  # a failed race leaves the Triton experts everywhere
        state["moe_route"] = {}
        print(f"[moe] race failed, Triton everywhere: {type(e).__name__}: {str(e)[:300]}")
        torch.cuda.synchronize()


def _attn_cuda_workspace(device):
    """The split-KV accumulators and per-request counters. The kernel leaves them zeroed, so they are made once per device."""
    ws = _ATTN_WS.get(device)
    if ws is None:
        ws = _ATTN_WS[device] = (
            torch.zeros(ATTN_CUDA_MAX_PAIRS * 1024, dtype=torch.float32, device=device),
            torch.zeros(ATTN_CUDA_MAX_PAIRS * 16, dtype=torch.float32, device=device),
            torch.zeros(ATTN_CUDA_MAX_PAIRS, dtype=torch.int32, device=device),
        )
    return ws


def _attn_cuda_plan(window: int, batch: int):
    """Returns (CTAs along the key line, warps per CTA, K/V groups buffered per warp)."""
    warps, stages = (12, 3) if _BIG_SMEM else (4, 3)
    if window > 0 and batch == 1:
        return 11, warps, stages
    if _BIG_SMEM and window == 0 and batch == 16:
        return _N_SM, 8, 4
    return _N_SM, warps, stages


def _attn_cuda_supported(data: Inputs) -> bool:
    cfg = data["config"]
    page = cfg["page_size"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    wins = ATTN_CUDA_SLIDING if cfg["window"] > 0 else cfg["batch"] >= ATTN_CUDA_FULL_MIN_BATCH
    return (
        _ATTN_EXT is not None
        and cfg["q_len"] == 1
        and wins
        and cfg["head_dim"] == 64
        and hq == 8 * hkv
        and hkv % 2 == 0
        and page & (page - 1) == 0
        and cfg["batch"] <= ATTN_CUDA_MAX_BATCH
        and cfg["batch"] * (hkv // 2) <= ATTN_CUDA_MAX_PAIRS
        and data["positions"].dtype == torch.int64
        and data["cache_loc"].dtype == torch.int64
        and data["seq_lens"].dtype == torch.int32
        and data["page_table"].dtype == torch.int32
        and data["k_cache"].is_contiguous()
        and data["v_cache"].is_contiguous()
    )


def _attention_cuda(data: Inputs, qkv: torch.Tensor) -> torch.Tensor:
    """Same input and output as attention(), for q_len 1. Positions are taken as seq_lens, which holds for decode steps."""
    cfg = data["config"]
    batch = cfg["batch"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    device = qkv.device
    out = torch.empty((batch, hq * 64), dtype=torch.bfloat16, device=device)
    ws_acc, ws_l, ws_cnt = _attn_cuda_workspace(device)
    grid_x, warps, stages = _attn_cuda_plan(cfg["window"], batch)
    scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634
    status = _ATTN_EXT.decode_launch(
        qkv.data_ptr(), data["seq_lens"].data_ptr(), data["page_table"].data_ptr(), data["cache_loc"].data_ptr(),
        data["k_cache"].data_ptr(), data["v_cache"].data_ptr(), data["k_scale"].data_ptr(), data["v_scale"].data_ptr(),
        ws_acc.data_ptr(), ws_l.data_ptr(), ws_cnt.data_ptr(), out.data_ptr(),
        batch, hq, hkv, data["page_table"].stride(0), cfg["page_size"].bit_length() - 1, cfg["window"], qkv.stride(0),
        (hq + 2 * hkv) * 64, 1 if cfg["rope_theta"] else 0, float(cfg["rope_theta"]), 1 if cfg["kv_scale"] != 1.0 else 0,
        scale_log2, RMS_EPS, grid_x, warps, stages, 0, torch.cuda.current_stream().cuda_stream,
    )
    assert status == 0, status
    return out


def _attention_dispatch(data: Inputs, state: dict, qkv: torch.Tensor) -> torch.Tensor:
    """The attention seam on the cand_attn_v5.py kernels. Input and output are those of attention(): qkv [T, 2304] BF16 in, a new BF16 [T, 1024] tensor out. The plan comes from PLANS by layer type, q_len and batch."""
    if _attn_cuda_supported(data):
        return _attention_cuda(data, qkv)
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    assert hq == 8 * hkv
    device = qkv.device
    has_rope = bool(cfg["rope_theta"])
    window = cfg["window"]
    scaled = cfg["kv_scale"] != 1.0
    plan = _choose_plan(window, length, batch)
    path = plan.path
    pdl = _pdl_on(tokens) if LAYER_PDL else plan.pdl and ATTN_PDL and HAS_NATIVE_FP8

    q_fp8 = torch.empty((tokens, hq, d), dtype=torch.float8_e4m3fn, device=device)
    out = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=device)
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    q_pass = q_fp8 if HAS_NATIVE_FP8 else q_fp8.view(torch.uint8)
    k_pass = k_cache if HAS_NATIVE_FP8 else k_cache.view(torch.uint8)
    v_pass = v_cache if HAS_NATIVE_FP8 else v_cache.view(torch.uint8)
    gate_offset = (hq + 2 * hkv) * d

    if path != FUSED:
        _attn_pre_kernel[(tokens, hq + 2 * hkv)](
            qkv,
            data["positions"],
            data["cache_loc"],
            k_pass,
            v_pass,
            q_pass,
            data["k_scale"],
            data["v_scale"],
            qkv.stride(0),
            RMS_EPS,
            cfg["rope_theta"],
            NUM_Q_HEADS=hq,
            NUM_KV_HEADS=hkv,
            D=d,
            HAS_ROPE=has_rope,
            SCALED=scaled,
            HAS_NATIVE_FP8=HAS_NATIVE_FP8,
            PDL=pdl,
            launch_pdl=pdl,
            num_warps=2,
        )

    if path == FA3:
        descale = {}
        if scaled:
            descale = dict(
                k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv),
            )
        fa_out = flash_attn_with_kvcache(
            q=q_fp8,
            k_cache=k_cache,
            v_cache=v_cache,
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
        if isinstance(fa_out, tuple):
            fa_out = fa_out[0]
        _fused_post_attn_kernel[(tokens, hq)](
            fa_out,
            qkv,
            out,
            qkv.stride(0),
            gate_offset,
            RMS_EPS,
            NUM_Q_HEADS=hq,
            D=d,
            num_warps=2,
        )
        return out

    fused = path == FUSED
    block_n = plan.block_n
    num_warps = 4 if length == 1 else VERIFY_NUM_WARPS
    num_stages = plan.stages
    reg_cap = {} if length == 1 or VERIFY_MAXNREG is None else {"maxnreg": VERIFY_MAXNREG}
    m_tile = max(16, triton.next_power_of_2(8 * length))
    qk_fp8 = QK_FP8 and HAS_NATIVE_FP8 and m_tile >= 64
    k_asm = plan.k_asm and HAS_NATIVE_FP8
    num_splits = _num_splits(batch, hkv, window, fused, length, plan)
    partial_out, partial_lse = _get_layer_workspace(state, device, batch, hkv, num_splits, length, d)
    scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634

    if fused:
        _attn_fused_stage1_kernel[(hkv, num_splits, batch)](
            qkv,
            data["positions"],
            data["cache_loc"],
            k_pass,
            v_pass,
            data["page_table"],
            data["cache_seqlens"],
            partial_out,
            partial_lse,
            data["k_scale"],
            data["v_scale"],
            qkv.stride(0),
            data["page_table"].stride(0),
            num_splits,
            scale_log2,
            cfg["rope_theta"],
            RMS_EPS,
            L=length,
            NUM_Q_HEADS=hq,
            NUM_KV_HEADS=hkv,
            D=d,
            BLOCK_N=block_n,
            M_TILE=m_tile,
            PAGE_SIZE=cfg["page_size"],
            WINDOW=window,
            HAS_ROPE=has_rope,
            SCALED=scaled,
            HAS_NATIVE_FP8=HAS_NATIVE_FP8,
            NUM_STAGES=num_stages,
            MASKED_STAGES=num_stages if window > 0 else 1,
            QK_FP8=qk_fp8,
            K_ASM=k_asm,
            PDL=pdl,
            launch_pdl=pdl,
            num_warps=num_warps,
            **reg_cap,
        )
    else:
        _attn_stage1_kernel[(hkv, num_splits, batch)](
            q_pass,
            k_pass,
            v_pass,
            data["page_table"],
            data["cache_seqlens"],
            partial_out,
            partial_lse,
            data["k_scale"],
            data["v_scale"],
            data["page_table"].stride(0),
            num_splits,
            scale_log2,
            L=length,
            NUM_Q_HEADS=hq,
            NUM_KV_HEADS=hkv,
            D=d,
            BLOCK_N=block_n,
            M_TILE=m_tile,
            PAGE_SIZE=cfg["page_size"],
            WINDOW=window,
            HAS_NATIVE_FP8=HAS_NATIVE_FP8,
            NUM_STAGES=num_stages,
            MASKED_STAGES=num_stages if window > 0 else 1,
            QK_FP8=qk_fp8,
            K_ASM=k_asm,
            PDL=pdl,
            launch_pdl=pdl,
            num_warps=num_warps,
            **reg_cap,
        )

    merge_chunk, merge_warps = (16, 1) if tokens * hq >= MERGE_MANY_PROGRAMS else (64, 4)
    _attn_merge_kernel[(tokens, hq)](
        partial_out,
        partial_lse,
        data["cache_seqlens"],
        qkv,
        out,
        qkv.stride(0),
        gate_offset,
        RMS_EPS,
        num_splits,
        L=length,
        NUM_Q_HEADS=hq,
        NUM_KV_HEADS=hkv,
        D=d,
        WINDOW=window,
        BLOCK_N=block_n,
        FUSED=fused,
        CHUNK=merge_chunk,
        PDL=pdl,
        launch_pdl=pdl,
        num_warps=merge_warps,
    )
    return out


def dense_gemm(x: torch.Tensor, state: dict, name: str) -> torch.Tensor:
    """Seam: BF16 GEMM against one of the layer's dense weights, out = x @ W.T.

    Input: x [T, K] BF16 contiguous; state["dense"][name], the weight W [N, K] BF16 as prepare() stored it. The names, as (N, K), are "qkv_gate" (2304, 8192), "o" (8192, 1024), "pooler_router" (4608, 8192), "unpooler_slice" (1024, 4096) and "unpooler" (8192, 4096).
    Output: a new BF16 [T, N] contiguous tensor. Nothing else is written.
    With USE_SKINNY_GEMM the call runs the config that prepare() chose for this weight and token count, which may be torch.matmul or the hopper GEMV.
    The "pooler_router" weight is the pooler [4096, 8192] stacked over the router's BF16 high part [256, 8192] and low part [256, 8192] times 2^shift, so output columns 0..4095 are the pooler output and expert e's router logit is out[:, 4096 + e] + out[:, 4352 + e] * state["lo_scale"], with lo_scale = 2^-shift.
    """
    weight = state["dense"][name]
    gemm = state["gemm"]
    if gemm is not None:
        tokens = _plan_tokens(x.shape[0])
        cfg = None if tokens is None else gemm["plans"].get((name, tokens))
        if cfg is not None:
            return _run_cfg(cfg, x.contiguous(), name, weight, tokens, gemm)
    return _gemm(x, weight)


def attention(data: Inputs, state: dict, qkv: torch.Tensor) -> torch.Tensor:
    """Seam: QK-norm, RoPE, KV-cache write, attention over the cache, then the per-head output norm and gate.

    Input: qkv [T, 2304] BF16 (the row stride may differ from 2304) with columns q 0..1023, k 1024..1151, v 1152..1279 and output gate 1280..2303; data holds positions, cache_loc, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q, scheduler_metadata, k_scale, v_scale and config.
    Output: a new BF16 [T, 1024] tensor, each head's 64 attention values RMS-normalized and multiplied by sigmoid(gate).
    Side effects: writes the T new tokens' FP8 keys and values into k_cache and v_cache at row cache_loc[t], skipping rows with cache_loc < 0, and may use the buffers kept in state["attn_workspaces"]. Nothing else is written.
    """
    if USE_NEW_ATTENTION:
        return _attention_dispatch(data, state, qkv)
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    device = qkv.device

    scaled = cfg["kv_scale"] != 1.0
    has_rope = bool(cfg["rope_theta"])

    q_fp8 = torch.empty((tokens, hq, d), dtype=torch.float8_e4m3fn, device=device)

    q_pass = q_fp8 if HAS_NATIVE_FP8 else q_fp8.view(torch.uint8)
    k_pass = data["k_cache"] if HAS_NATIVE_FP8 else data["k_cache"].view(torch.uint8)
    v_pass = data["v_cache"] if HAS_NATIVE_FP8 else data["v_cache"].view(torch.uint8)

    _fused_pre_attn_kernel[(tokens, PRE_ATTN_Q_SPLIT + 1)](
        qkv,
        data["positions"],
        data["cache_loc"],
        k_pass,
        v_pass,
        q_pass,
        data["k_scale"],
        data["v_scale"],
        qkv.stride(0),
        RMS_EPS,
        cfg["rope_theta"],
        NUM_Q_HEADS=hq,
        NUM_KV_HEADS=hkv,
        D=d,
        Q_SPLIT=PRE_ATTN_Q_SPLIT,
        HAS_ROPE=has_rope,
        SCALED=scaled,
        HAS_NATIVE_FP8=HAS_NATIVE_FP8,
        num_warps=PRE_ATTN_WARPS,
    )

    window = cfg["window"]
    gate_offset = (hq + 2 * hkv) * d
    out_normed_gate = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=device)

    # Sliding layers use the Triton flash-decode kernels. Full-attention layers use FA3; the Triton path stands in only when sgl_kernel is missing.
    use_custom_triton = (window > 0) or (flash_attn_with_kvcache is None)

    if use_custom_triton:
        if window > 0:
            if batch == 1:
                num_splits = 16
            elif batch <= 8:
                num_splits = 8
            else:
                num_splits = 4
        else:
            if batch == 1:
                num_splits = 64
            elif batch <= 4:
                num_splits = 32
            else:
                num_splits = 16

        m_tile = 16 if length == 1 else 64
        partial_out, partial_lse = _get_layer_workspace(state, device, batch, hkv, num_splits, length, d)
        scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634

        _flash_decode_stage1_kernel[(batch, hkv, num_splits)](
            q_pass,
            k_pass,
            v_pass,
            data["page_table"],
            data["cache_seqlens"],
            partial_out,
            partial_lse,
            data["k_scale"],
            data["v_scale"],
            data["page_table"].stride(0),
            partial_out.stride(0),
            partial_out.stride(1),
            partial_out.stride(2),
            partial_out.stride(3),
            partial_lse.stride(0),
            partial_lse.stride(1),
            partial_lse.stride(2),
            scale_log2,
            L=length,
            NUM_Q_HEADS=hq,
            NUM_KV_HEADS=hkv,
            D=d,
            BLOCK_N=64,
            M_TILE=m_tile,
            PAGE_SIZE=cfg["page_size"],
            WINDOW=window,
            SCALED=scaled,
            HAS_NATIVE_FP8=HAS_NATIVE_FP8,
            NUM_SPLITS=num_splits,
            num_warps=4,
        )

        _flash_decode_merge_norm_gate_kernel[(tokens, hq)](
            partial_out,
            partial_lse,
            qkv,
            out_normed_gate,
            partial_out.stride(0),
            partial_out.stride(1),
            partial_out.stride(2),
            partial_out.stride(3),
            partial_lse.stride(0),
            partial_lse.stride(1),
            partial_lse.stride(2),
            qkv.stride(0),
            gate_offset,
            RMS_EPS,
            L=length,
            NUM_Q_HEADS=hq,
            NUM_KV_HEADS=hkv,
            D=d,
            NUM_SPLITS=num_splits,
            num_warps=2,
        )
    else:
        descale = {}
        if scaled:
            descale = dict(
                k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv),
            )

        fa_out = flash_attn_with_kvcache(
            q=q_fp8,
            k_cache=data["k_cache"],
            v_cache=data["v_cache"],
            page_table=data["page_table"],
            cache_seqlens=data["cache_seqlens"],
            cu_seqlens_q=data["cu_seqlens_q"],
            max_seqlen_q=length,
            softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
            causal=True,
            window_size=(-1, -1),
            scheduler_metadata=data["scheduler_metadata"],
            **descale,
        )
        if isinstance(fa_out, tuple):
            fa_out = fa_out[0]

        _fused_post_attn_kernel[(tokens, hq)](
            fa_out,
            qkv,
            out_normed_gate,
            qkv.stride(0),
            gate_offset,
            RMS_EPS,
            NUM_Q_HEADS=hq,
            D=d,
            num_warps=2,
        )
    return out_normed_gate


def _norm_residual(stream, branch, post_w, pre_w, alpha, beta, post_eps, pre_eps, stream_is_input=False):
    """Runs the boundary kernel. Input: stream [T, 8192] FP32 (stream_is_input says it is an input of the layer call, not the output of an earlier kernel, so a PDL kernel may read it before waiting); branch [T, C] BF16, the first C columns of the sublayer output with the rest taken as zero; post_w [8192] BF16 or None for a post-norm without weight; pre_w [8192] BF16; alpha and beta [8192] FP32. Output: (BF16 [T, 8192] pre-norm output, FP32 [T, 8192] new stream)."""
    tokens = stream.shape[0]
    if _small_ok(tokens) and tokens < NORM_RESIDUAL_TRITON_MIN_TOKENS:
        out = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=stream.device)
        new_stream = torch.empty((tokens, HIDDEN), dtype=torch.float32, device=stream.device)
        status = _SMALL_EXT.boundary_launch(
            branch.data_ptr(), stream.data_ptr(), out.data_ptr(), new_stream.data_ptr(), (pre_w if post_w is None else post_w).data_ptr(), pre_w.data_ptr(),
            alpha.data_ptr(), beta.data_ptr(), tokens, branch.stride(0), branch.shape[1], 0 if post_w is None else 1, post_eps, pre_eps,
            1 if stream_is_input else 0, 1 if _pdl_on(tokens) else 0, torch.cuda.current_stream().cuda_stream)
        assert status == 0, status
        return out, new_stream
    rows = triton.cdiv(tokens, NORM_RESIDUAL_PROGRAMS)
    out = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=stream.device)
    new_stream = torch.empty((tokens, HIDDEN), dtype=torch.float32, device=stream.device)
    _norm_residual_kernel[(triton.cdiv(tokens, rows),)](
        branch,
        stream,
        out,
        new_stream,
        pre_w if post_w is None else post_w,
        pre_w,
        alpha,
        beta,
        tokens,
        branch.stride(0),
        post_eps,
        pre_eps,
        H=HIDDEN,
        BRANCH_COLS=branch.shape[1],
        POST_WEIGHTED=post_w is not None,
        ROWS=rows,
        PDL=_pdl_on(tokens),
        launch_pdl=_pdl_on(tokens),
        num_warps=8 if rows == 1 else 16,
    )
    return out, new_stream


def attn_boundary(stream: torch.Tensor, attn_output: torch.Tensor, state: dict):
    """The attention residual boundary.

    Input: stream [T, 8192] FP32 (the layer's input residual stream); attn_output [T, 8192] BF16 (the o projection).
    Output: (ffn_input [T, 8192] BF16, new_stream [T, 8192] FP32), where new_stream = alpha1 * stream + beta1 * rmsnorm(attn_output) and ffn_input = rmsnorm(new_stream) * (1 + pre_ffn_norm). Both outputs are new tensors.
    """
    if stream.shape[0] >= NORM_RESIDUAL_TRITON_MIN_TOKENS or _pdl_on(stream.shape[0]) or _small_ok(stream.shape[0]):
        return _norm_residual(stream, attn_output, None, state["pre_ffn_w"], state["alpha_attn"], state["beta_attn"], POST_NORM_EPS, RMS_EPS, stream_is_input=True)
    if state["attn_boundary"] is not None:
        ffn_input, new_stream, _ = state["attn_boundary"](stream, attn_output, branch_dtype=torch.bfloat16)
        return ffn_input, new_stream
    new_stream = state["alpha_attn"] * stream.float() + state["beta_attn"] * _rms(attn_output, POST_NORM_EPS)
    return (_rms(new_stream) * state["pre_ffn_w"]).to(torch.bfloat16), new_stream


def route_and_pre_expert_norm(pooler_router_out: torch.Tensor, data: Inputs, state: dict):
    """The pooler output's norm and the router's top-8.

    Input: pooler_router_out [T, 4608] BF16, the "pooler_router" GEMM output (layout in dense_gemm); data["local_start"] [1] INT32.
    Output: (pre_expert_input [T, 4096] BF16 = rmsnorm(pooler out) * (1 + pre_expert_norm); topk_weights [T, 8] FP32, the routing weights renormalized to sum to 1; topk_ids [T, 8] INT32, the chosen global expert ids; local_ids [T, 8] INT32, each id minus local_start mod 256 when that is below 32, else -1, and aligned). All are new tensors.
    aligned is None, or, when the small CUDA kernels run, (sorted_ids, block_experts, n_blocks) from the expert alignment, in which case pre_expert_input is already in the order the expert GEMMs read activations and must be passed to moe_experts together with aligned.
    """
    tokens = pooler_router_out.shape[0]
    device = pooler_router_out.device
    pre_expert_input = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=device)
    topk_weights = torch.empty((tokens, TOP_K), dtype=torch.float32, device=device)
    topk_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=device)
    local_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=device)
    if _small_ok(tokens) and USE_TRITON_MOE_ALL_T:
        bm = _moe4_plan(tokens)["bm"]
        max_blocks, padded = _align_sizes(tokens, bm)
        int32 = dict(dtype=torch.int32, device=device)
        sorted_ids, block_experts, n_blocks = torch.empty(padded, **int32), torch.empty(max_blocks, **int32), torch.empty(1, **int32)
        status = _SMALL_EXT.route_launch(
            pooler_router_out.data_ptr(), state["pre_expert_norm_w"].data_ptr(), state["router_bias"].data_ptr(), data["local_start"].data_ptr(), pre_expert_input.data_ptr(),
            topk_weights.data_ptr(), topk_ids.data_ptr(), local_ids.data_ptr(), sorted_ids.data_ptr(), block_experts.data_ptr(), n_blocks.data_ptr(), state["small_counter"].data_ptr(),
            tokens, pooler_router_out.stride(0), bm, 1, 1, RMS_EPS, ROUTER_MULTIPLIER, state["lo_scale"], 1 if _pdl_on(tokens) else 0, torch.cuda.current_stream().cuda_stream)
        assert status == 0, status
        return pre_expert_input, topk_weights, topk_ids, local_ids, (sorted_ids, block_experts, n_blocks)

    _route_and_norm_kernel[(tokens, 2)](
        pooler_router_out,
        state["pre_expert_norm_w"],
        state["router_bias"],
        pre_expert_input,
        topk_weights,
        topk_ids,
        local_ids,
        data["local_start"],
        pooler_router_out.stride(0),
        pre_expert_input.stride(0),
        topk_weights.stride(0),
        topk_ids.stride(0),
        RMS_EPS,
        state["lo_scale"],
        ROUTER_MULTIPLIER=ROUTER_MULTIPLIER,
        NUM_EXPERTS=N_EXPERTS,
        LOCAL_EXPERTS=LOCAL_EXPERTS,
        TOPK=TOP_K,
        D=D_EXPERT,
        PDL=_pdl_on(tokens),
        launch_pdl=_pdl_on(tokens),
        num_warps=ROUTE_NORM_WARPS,
    )
    return pre_expert_input, topk_weights, topk_ids, local_ids, None


def ffn_boundary(stream: torch.Tensor, expert_output: torch.Tensor, state: dict):
    """Unpooler, then the FFN residual boundary that also writes the next layer's attention input.

    Input: stream [T, 8192] FP32 (the stream after the attention boundary); expert_output [T, 4096] BF16.
    Output: (next_attn_input [T, 8192] BF16, new_stream [T, 8192] FP32), where new_stream = alpha2 * stream + beta2 * rmsnorm(unpooled * (1 + post_ffn_norm)) and next_attn_input = rmsnorm(new_stream) * (1 + next_pre_attn_norm). Up to 8 tokens only the first 1024 unpooler columns are computed and the other branch columns are zero. Both outputs are new tensors.
    """
    tokens = stream.shape[0]
    weights = (state["post_ffn_w"], state["next_pre_attn_w"], state["alpha_ffn"], state["beta_ffn"], POST_NORM_EPS, RMS_EPS)
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:
        return _norm_residual(stream, dense_gemm(expert_output, state, "unpooler_slice"), *weights)
    ffn_output = dense_gemm(expert_output, state, "unpooler")
    if tokens >= NORM_RESIDUAL_TRITON_MIN_TOKENS or _pdl_on(tokens) or _small_ok(tokens):
        return _norm_residual(stream, ffn_output, *weights)
    if state["ffn_boundary"] is not None:
        next_attn_input, new_stream, _ = state["ffn_boundary"](stream, ffn_output, branch_dtype=torch.bfloat16)
        return next_attn_input, new_stream
    new_stream = state["alpha_ffn"] * stream + state["beta_ffn"] * _rms(ffn_output * state["post_ffn_w"], POST_NORM_EPS)
    return (_rms(new_stream) * state["next_pre_attn_w"]).to(torch.bfloat16), new_stream


MB_VERIFY_RUNS = 24


def _verify_mb(state: dict, device) -> None:
    """Runs every planned GEMV MB_VERIFY_RUNS times on fresh random inputs and compares each run with the FP64 product. A config with any run above the planning tolerance goes back to the config it replaced."""
    gemm = state["gemm"]
    gen = torch.Generator(device=device).manual_seed(77)
    for (name, tokens), cfg in list(gemm["plans"].items()):
        if cfg[0] != "mb":
            continue
        w = state["dense"][name]
        w64 = w.double()
        worst = 0.0
        for _ in range(MB_VERIFY_RUNS):
            x = torch.randn((tokens, w.shape[1]), generator=gen, device=device).to(torch.bfloat16)
            worst = max(worst, _rel_l2(_run_cfg(cfg, x, name, w, tokens, gemm), x.double() @ w64.T))
        if worst > 5e-3:
            back = gemm.get("fallback", {}).get((name, tokens), ("mm",))
            print(f"[mb-check] {name} m={tokens} {cfg[1:]}: worst rel L2 {worst:.2e} over {MB_VERIFY_RUNS} runs, back to {back}")
            gemm["plans"][(name, tokens)] = back
        else:
            print(f"[mb-check] {name} m={tokens} {cfg[1:]}: worst rel L2 {worst:.2e}")
        del w64


# The GEMV plans are raced alone, where PDL and L2 prefetch cannot help. At one token PDL is on, so this races ring depth and L2 prefetch size with the kernel that runs just before each GEMV.
MB_CHAIN_RACE = True
MB_PREFETCH_STAGES = (0, 6, 16)
MB_CHAIN_MARGIN = 0.98


def _chain_cases(state: dict, device):
    """Returns (data, cases, tail). cases maps each one-token GEMV name to (a function that runs the kernel just before it in the layer, the GEMV's input x). tail runs the route kernel, the MoE and the FFN boundary in layer order. Built from generated decode-1 sliding inputs."""
    data = _diag_data(1, 1, 80000, "sliding", "fixed", device)
    stream_in, x = data["stream"], data["attn_input"]
    qkv = dense_gemm(x, state, "qkv_gate")
    attn = attention(data, state, qkv)
    attn_out = dense_gemm(attn, state, "o")
    ffn_in, _ = attn_boundary(stream_in, attn_out, state)
    race_x, race_tw, race_ids = _moe_race_inputs(1, 99, F1_RACE_SKEW[_f1_bucket(1)])
    expert_out = moe_experts(race_x, race_tw, race_ids, state).contiguous()
    pooler_out = dense_gemm(ffn_in, state, "pooler_router")
    cases = {
        "qkv_gate": (lambda: None, x),  # the first kernel of a layer call: the harness runs it right after the cache flush, which never signals a dependent launch
        "o": (lambda: attention(data, state, qkv), attn),
        "pooler_router": (lambda: attn_boundary(stream_in, attn_out, state), ffn_in),
        "unpooler_slice": (lambda: moe_experts(race_x, race_tw, race_ids, state), expert_out),
    }
    stream = data["stream"]
    tail = lambda: (route_and_pre_expert_norm(pooler_out, data, state), moe_experts(race_x, race_tw, race_ids, state), ffn_boundary(stream, expert_out, state))
    return data, cases, tail


# At one token the cu8 MoE kernel can be launched early under PDL, so its start overlaps the route kernel and the next kernels' weight prefetch overlaps its run. prepare() times both and keeps the faster.
MOE_PDL_RACE = True
MOE_PDL_MARGIN = 0.99


def _race_moe_pdl(state: dict, device) -> None:
    """Times the route kernel, the cu8 MoE and the FFN boundary back to back at one token, with the MoE launched with and without PDL, and sets state["cu8"]["pdl"] to the faster. Does nothing unless the 1-token bucket runs the cu8 kernel."""
    cu = state.get("cu8")
    if cu is None or state.get("moe_route", {}).get(1) != "cu8" or not _pdl_on(1):
        return
    flush, flush_us = _make_flush(device)
    data, _, tail = _chain_cases(state, device)
    us = {}
    for on in (False, True):
        cu["pdl"] = on
        us[on] = _time_graph(tail, flush) - flush_us
    cu["pdl"] = us[True] < us[False] * MOE_PDL_MARGIN
    print(f"[moe-pdl] route + cu8 MoE + FFN boundary at 1 token: {us[False]:.1f}us without PDL on the MoE, {us[True]:.1f}us with; PDL {'on' if cu['pdl'] else 'off'}")
    del data


def _race_mb_chain(state: dict, device) -> None:
    """For each one-token GEMV, times the kernel before it followed by the GEMV, with PDL on, for every geometry, ring depth and L2 prefetch size. Replaces the plan with the fastest config when it beats the same config without prefetch by MB_CHAIN_MARGIN."""
    gemm = state["gemm"]
    if gemm is None or _GEMV_EXT is None or not _pdl_on(1):
        return
    flush, flush_us = _make_flush(device)
    data, cases, _ = _chain_cases(state, device)
    smem_max = getattr(torch.cuda.get_device_properties(0), "shared_memory_per_block_optin", 99 * 1024)
    for name, (before, x) in cases.items():
        cfg0 = gemm["plans"].get((name, 1))
        if cfg0 is None or cfg0[0] != "mb":
            continue
        w = state["dense"][name]
        ref = _run_cfg(cfg0, x, name, w, 1, gemm)
        times = {}
        for rt, u in MB_GEOMETRIES:
            if (name, rt, u) not in gemm["mb"]:
                mp = _mb_layout(gemm["mb_packs"][name], rt, u)
                if mp is None:
                    continue
                gemm["mb"][(name, rt, u)] = mp
            for ns, xg in itertools.product(MB_STAGES, (0, 1)):
                if _mb_smem(rt, u, ns, 1, xg) > smem_max:
                    continue
                for pf in MB_PREFETCH_STAGES:
                    cfg = ("mb", rt, u, ns, pf, xg)
                    try:
                        if _rel_l2(_run_cfg(cfg, x, name, w, 1, gemm), ref) > 1e-2:
                            continue
                        times[cfg] = _time_graph(lambda cfg=cfg: (before(), _run_cfg(cfg, x, name, w, 1, gemm)), flush) - flush_us
                    except Exception as e:
                        print(f"[chain] {name} {cfg} failed: {type(e).__name__}: {str(e)[:80]}")
        base = tuple(cfg0[:4]) + (0, cfg0[5])
        if base not in times:
            continue
        best = min(times, key=times.get)
        if times[best] < times[base] * MB_CHAIN_MARGIN:
            gemm["plans"][(name, 1)] = best
        top = " ".join(f"{c[1:]}={t:.1f}" for c, t in sorted(times.items(), key=lambda kv: kv[1])[:5])
        print(f"[chain] {name}: plan {cfg0[1:]} chain {times[base]:.1f}us (no prefetch); best {best[1:]} {times[best]:.1f}us; kept {gemm['plans'][(name, 1)][1:]} | top: {top}")
        used = {(c[1], c[2]) for (nm, _), c in gemm["plans"].items() if nm == name and c[0] == "mb"}
        gemm["mb"] = {key: p for key, p in gemm["mb"].items() if key[0] != name or key[1:] in used}
    del data


# Diagnostic: with DIAG_GEMV on, prepare() prints, for each one-token GEMV, its time alone and the time of a kernel that only streams the same bytes.
DIAG_GEMV = True


def _diag_gemv(state: dict, device) -> None:
    gemm = state["gemm"]
    flush, flush_us = _make_flush(device)
    handle = lambda: torch.cuda.current_stream().cuda_stream
    sink = torch.zeros(1, dtype=torch.int32, device=device)
    launch_only = _time_graph(lambda: _GEMV_EXT.stream_run(sink.data_ptr(), 16, sink.data_ptr(), 132, 256, handle()), flush) - flush_us
    for name in ("qkv_gate", "o", "pooler_router", "unpooler_slice"):
        cfg = gemm["plans"].get((name, 1))
        if cfg is None or cfg[0] != "mb":
            continue
        w = state["dense"][name]
        n, k = w.shape
        x = torch.randn((1, k), device=device).to(torch.bfloat16)
        alone = _time_graph(lambda: _run_cfg(cfg, x, name, w, 1, gemm), flush) - flush_us
        nbytes = gemm["mb"][(name, cfg[1], cfg[2])].wq.numel()
        buf = torch.empty(nbytes, dtype=torch.uint8, device=device)
        stream = {(g, b): _time_graph(lambda g=g, b=b: _GEMV_EXT.stream_run(buf.data_ptr(), nbytes, sink.data_ptr(), g, b, handle()), flush) - flush_us
                  for g in (132, 264, 528, 1056) for b in (256, 512)}
        best = min(stream, key=stream.get)
        print(f"[gemv] {name} plan {cfg[1:]} {nbytes / 1e6:.1f} MB alone {alone:.1f}us | stream-only best {stream[best]:.1f}us at grid {best[0]} block {best[1]} ({nbytes / stream[best] / 1e6:.2f} TB/s), all "
              + " ".join(f"{g}x{b}={v:.1f}" for (g, b), v in stream.items()) + f" | launch-only {launch_only:.1f}us | 4.8 TB/s floor {nbytes / 4.8e6:.1f}us")
        del buf


# Diagnostic: with DIAG on, prepare() ends by timing each component of the layer on generated inputs of three shapes and printing one table per shape. Off in the submitted candidates.
DIAG = False
DIAG_SHAPES = (("decode 1 sliding", 1, 1, 80000, "sliding", "fixed"), ("decode 32 full", 32, 1, 80000, "full", "agentic"), ("verify 32 full", 32, 8, 80000, "full", "agentic"))


def _diag_data(batch: int, q_len: int, ctx: int, layer: str, spread: str, device) -> dict:
    """Inputs shaped like the task's: scattered one-token pages, per-request lengths (spread agentic: ctx times 0.925 to 1.075), random FP8 caches, a random residual stream."""
    gen = torch.Generator(device=device).manual_seed(7)
    tokens = batch * q_len
    if spread == "agentic":
        seq_lens = (ctx * (1 + 0.075 * (2 * torch.rand((batch,), generator=gen, device=device) - 1))).long()
        longest = int(ctx * 1.075) + 1
    else:
        seq_lens = torch.full((batch,), ctx, dtype=torch.int64, device=device)
        longest = ctx
    max_pages = longest + q_len
    total = batch * max_pages
    perm = torch.randperm(total, generator=gen, device=device).to(torch.int32)
    page_table = torch.full((batch, max_pages), -1, dtype=torch.int32, device=device)
    pages_per = seq_lens + q_len
    offsets = torch.cumsum(pages_per, 0) - pages_per
    for b in range(batch):
        n, o = int(pages_per[b]), int(offsets[b])
        page_table[b, :n] = perm[o:o + n]
    positions = (seq_lens[:, None] + torch.arange(q_len, device=device)).reshape(-1)
    cache_loc = torch.gather(page_table.long(), 1, positions.view(batch, q_len)).reshape(-1)
    shape = (total, 1, 2, 64)
    k_cache = torch.randint(0, 110, shape, dtype=torch.uint8, generator=gen, device=device).view(torch.float8_e4m3fn)
    v_cache = torch.randint(0, 110, shape, dtype=torch.uint8, generator=gen, device=device).view(torch.float8_e4m3fn)
    stream = torch.randn((tokens, HIDDEN), generator=gen, device=device)
    cache_seqlens = (seq_lens + q_len).to(torch.int32)
    return {
        "stream": stream, "attn_input": _rms(stream).to(torch.bfloat16), "positions": positions, "cache_loc": cache_loc,
        "cache_seqlens": cache_seqlens, "cu_seqlens_q": torch.arange(0, tokens + 1, q_len, dtype=torch.int32, device=device),
        "scheduler_metadata": None, "k_cache": k_cache, "v_cache": v_cache, "k_scale": torch.tensor(1.0, device=device), "v_scale": torch.tensor(1.0, device=device),
        "page_table": page_table, "seq_lens": seq_lens.to(torch.int32), "local_start": torch.zeros(1, dtype=torch.int32, device=device),
        "config": {"batch": batch, "q_len": q_len, "tokens": tokens, "hidden": HIDDEN, "num_q_heads": 16, "num_kv_heads": 2, "head_dim": 64, "page_size": 1,
                   "window": 2048 if layer == "sliding" else 0, "rope_theta": 500000.0 if layer == "sliding" else 0.0, "qk_scale_factor": 5.4730064863875,
                   "sm_scale": 0.125, "kv_scale": 1.0, "n_experts": N_EXPERTS, "top_k": TOP_K, "local_experts": LOCAL_EXPERTS},
    }


def _diag(state: dict, device) -> None:
    """Prints, for each of DIAG_SHAPES, the cold-L2 graph-replay time of each component of the layer run alone, its share of the whole layer, and the whole layer's time against the sum of the components."""
    flush, flush_us = _make_flush(device)
    time_us = lambda fn: _time_graph(fn, flush) - flush_us
    for label, batch, q_len, ctx, layer, spread in DIAG_SHAPES:
        data = _diag_data(batch, q_len, ctx, layer, spread, device)
        tokens = batch * q_len
        stream_in, x = data["stream"], data["attn_input"]
        qkv = dense_gemm(x, state, "qkv_gate")
        attn = attention(data, state, qkv)
        attn_out = dense_gemm(attn, state, "o")
        ffn_in, stream = attn_boundary(stream_in, attn_out, state)
        pooler_out = dense_gemm(ffn_in, state, "pooler_router")
        routed = route_and_pre_expert_norm(pooler_out, data, state)
        bucket = _f1_bucket(tokens)
        race_x, race_tw, race_ids = _moe_race_inputs(tokens, 99, F1_RACE_SKEW[bucket])
        expert_out = moe_experts(routed[0], routed[1], routed[3], state, routed[4])
        unpool = "unpooler_slice" if tokens <= SLICED_UNPOOL_MAX_TOKENS else "unpooler"
        rows = [
            ("qkv_gate GEMM", lambda: dense_gemm(x, state, "qkv_gate")),
            ("attention block (qk-norm, rope, cache write, attention, merge, gate)", lambda: attention(data, state, qkv)),
            ("o GEMM", lambda: dense_gemm(attn, state, "o")),
            ("attention boundary (residual, pre-FFN norm)", lambda: attn_boundary(stream_in, attn_out, state)),
            ("pooler_router GEMM", lambda: dense_gemm(ffn_in, state, "pooler_router")),
            ("route (pooler norm, top-8, local ids)", lambda: route_and_pre_expert_norm(pooler_out, data, state)),
            ("MoE experts, task-calibrated routing", lambda: moe_experts(race_x, race_tw, race_ids, state)),
            ("unpooler GEMM", lambda: dense_gemm(expert_out, state, unpool)),
            ("FFN boundary (unpooler, residual, next input norm)", lambda: ffn_boundary(stream, expert_out, state)),
        ]
        times = [(name, time_us(fn)) for name, fn in rows]
        moe_pipeline = time_us(lambda: moe_experts(routed[0], routed[1], routed[3], state, routed[4]))
        whole = time_us(lambda: kernel_fn(data, state))
        # The FFN boundary row already contains the unpooler GEMM; the rows that add up to the layer are every row except the unpooler line.
        parts = [t for name, t in times if name != "unpooler GEMM"]
        total = sum(parts)
        print(f"[diag] {label}: batch {batch} q_len {q_len} ctx {ctx} {layer}; whole layer {whole:.1f} us (pipeline routing), sum of components {total:.1f} us")
        for name, t in times:
            note = " (inside the FFN boundary row)" if name == "unpooler GEMM" else ""
            print(f"[diag]   {name:<72} {t:7.1f} us {100 * t / whole:5.1f}%{note}")
        print(f"[diag]   MoE experts on the pipeline's own routing {' ' * 21} {moe_pipeline:7.1f} us")
        print(f"[diag]   whole layer minus sum of components: {whole - total:+.1f} us")
        del data
        torch.cuda.empty_cache()


def kernel_fn(data: Inputs, state: dict):
    qkv = dense_gemm(data["attn_input"], state, "qkv_gate")
    attn_gated = attention(data, state, qkv)
    attn_output = dense_gemm(attn_gated, state, "o")
    ffn_input, stream = attn_boundary(data["stream"], attn_output, state)
    pooler_router_out = dense_gemm(ffn_input, state, "pooler_router")
    pre_expert_input, topk_weights, topk_ids, local_ids, aligned = route_and_pre_expert_norm(pooler_router_out, data, state)
    expert_output = moe_experts(pre_expert_input, topk_weights, local_ids, state, aligned)
    next_attn_input, new_stream = ffn_boundary(stream, expert_output, state)
    return next_attn_input, new_stream, topk_ids
