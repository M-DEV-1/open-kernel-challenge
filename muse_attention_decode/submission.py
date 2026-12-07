# okc: problem=muse_attention_decode
"""Gated attention decode step for Muse Spark Open on NVIDIA H200."""

from typing import NamedTuple, TypedDict

import torch
import triton
import triton.language as tl

try:
    from sgl_kernel.flash_attn import flash_attn_with_kvcache
except ImportError:
    flash_attn_with_kvcache = None


class Config(TypedDict):
    batch: int
    q_len: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    window: int
    rope_theta: float
    qk_scale_factor: float
    sm_scale: float
    kv_scale: float


class Inputs(TypedDict):
    qkv: torch.Tensor
    positions: torch.Tensor
    cache_loc: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    scheduler_metadata: torch.Tensor | None
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    config: Config


RMS_EPS = 1e-5
FP8_E4M3_MAX = tl.constexpr(448.0)
NEW_TILE = tl.constexpr(16)  # rows of the tile that holds a block's new keys and values: at least q_len, and 16 because that is the smallest tensor-core tile
HAS_NATIVE_FP8 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9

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
    pv_fp16: bool  # multiplies fp16 softmax weights by fp16 values instead of bf16 ones. SM90 then converts the FP8 values with the one-instruction hardware convert, where the bf16 values need about 5 integer instructions per pair.
    merge_in_stage1: bool  # the last split CTA of each (request, kv head) merges the partial outputs itself, so no merge kernel is launched. It reads every split's partial output through one CTA, so it suits shapes with few splits.


# The plan of each (sliding layer, q_len above 1) pair: the row with the largest min_batch that is at most the batch size. A wave is 396 CTAs for q_len 1 at block_n 128 with 7 stages (3 per SM), 660 for q_len 1 at block_n 64 with 8 stages (5 per SM), and 528 for q_len 8 at block_n 64 with 8 stages (4 per SM). Sliding layers have about 16 tiles of 128 keys per request, so they aim for no more than one wave.
PLANS = {
    (True, False): [
        Plan(1, UNFUSED, True, False, 128, 7, 256, 192, True, False),
        Plan(16, UNFUSED, False, False, 128, 7, 256, 192, True, True),
        Plan(32, UNFUSED, False, False, 128, 7, 256, 192, True, True),
    ],
    (True, True): [
        Plan(1, UNFUSED, False, False, 64, 8, 256, 192, True, False),
        Plan(16, UNFUSED, False, False, 64, 8, 256, 192, True, False),
        Plan(32, FUSED, False, False, 64, 8, 256, 192, True, False),
    ],
    (False, False): [
        Plan(1, FUSED, False, False, 128, 7, 1188, 128, True, False),
        Plan(16, FUSED, False, False, 128, 7, 1188, 192, True, False),
        Plan(32, FUSED, False, False, 128, 7, 1188, 192, True, False),
    ],
    (False, True): [
        Plan(1, FUSED, False, False, 128, 6, 1024, 128, True, False),
        Plan(16, FUSED, False, False, 64, 8, 1024, 128, True, False),
        Plan(32, FUSED, False, False, 64, 8, 1024, 128, True, False),
    ],
}

MERGE_STEP_ELEMS = 8192  # partial-output values the last CTA of merge_in_stage1 has in flight per step: 16 splits of the 8 rows of a q_len 1 block, 2 splits of the 64 rows of a q_len 8 block
MERGE_MANY_PROGRAMS = 1024  # at this many merge programs, each runs on one warp and loads 16 splits at a time, so they all fit on the GPU at once

# Settings for blocks of more than one query token (q_len 8): warps per CTA and a register cap.
VERIFY_NUM_WARPS = 4
VERIFY_MAXNREG = None  # a cap on registers per thread, which lets more CTAs share an SM; None leaves it to the compiler

# QK_FP8 (SM90 only) multiplies the FP8 query tile by the FP8 key tile directly instead of upcasting the keys to fp16 first. It applies to the 64-row tiles of q_len 8 only, because Triton upcasts the operands of the 16-row tiles of q_len 1 to fp16 anyway.
QK_FP8 = True

_WORKSPACE_CACHE = {}
_BUFFER_CACHE = {}


def _get_workspace(device: torch.device, batch: int, hkv: int, num_splits: int, length: int, d: int):
    key = (device, batch, hkv, num_splits, length, d)
    ws = _WORKSPACE_CACHE.get(key)
    if ws is None:
        po = torch.empty((batch, hkv, num_splits, length * 8, d), dtype=torch.float32, device=device)
        pl = torch.empty((batch, hkv, num_splits, length * 8), dtype=torch.float32, device=device)
        counts = torch.zeros((batch, hkv), dtype=torch.int32, device=device)
        ws = _WORKSPACE_CACHE[key] = (po, pl, counts)
    return ws


def _get_buffers(device: torch.device, tokens: int, hq: int, d: int):
    key = (device, tokens, hq, d)
    bufs = _BUFFER_CACHE.get(key)
    if bufs is None:
        q_fp8 = torch.empty((tokens, hq, d), dtype=torch.float8_e4m3fn, device=device)
        out = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=device)
        bufs = _BUFFER_CACHE[key] = (q_fp8, out)
    return bufs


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
    HAS_ROPE: tl.constexpr,
    SCALED: tl.constexpr,
    HAS_NATIVE_FP8: tl.constexpr,
    FP8_MAX: tl.constexpr = FP8_E4M3_MAX,
    PDL: tl.constexpr = False,
):
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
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


# The SM90 convert instruction takes two e4m3 bytes and gives two fp16 values.
_E4M3X4_TO_FP16_HW = tl.constexpr("""
{
.reg .b16 lo, hi;
mov.b32 {lo, hi}, $2;
cvt.rn.f16x2.e4m3x2 $0, lo;
cvt.rn.f16x2.e4m3x2 $1, hi;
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
def _values_to_16bit(v_tile, HAS_NATIVE_FP8: tl.constexpr, PV_FP16: tl.constexpr):
    """Input: a loaded FP8 value tile. Output: the same values as fp16 when PV_FP16 and as bf16 otherwise. Both conversions are marked impure for the reason given in _fp8_to_bf16, and the fp16 one uses the SM90 convert instruction where there is one."""
    if PV_FP16 and HAS_NATIVE_FP8:
        return tl.inline_asm_elementwise(_E4M3X4_TO_FP16_HW, "=r,=r,r", [v_tile.to(tl.uint8, bitcast=True)], dtype=tl.float16, is_pure=False, pack=4)
    elif PV_FP16:
        return tl.inline_asm_elementwise(_E4M3X4_TO_FP16, "=r,=r,r", [v_tile], dtype=tl.float16, is_pure=False, pack=4)
    else:
        return _fp8_to_bf16(v_tile, HAS_NATIVE_FP8)


@triton.jit
def _softmax_pv(qk, v_tile, m_i, l_i, acc, qk_scale, PV_FP16: tl.constexpr):
    """Online-softmax update of (m_i, l_i, acc) with the masked logits of one tile and its 16-bit values (fp16 when PV_FP16, bf16 otherwise). m_i stays in the unscaled logit domain and qk_scale (log2 e times the softmax scale and the key scale, positive) is applied inside the exp2, so each logit costs one multiply-add."""
    m_new = tl.maximum(m_i, tl.max(qk, axis=1))
    m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
    alpha = tl.exp2((m_i - m_safe) * qk_scale)
    p = tl.exp2(qk * qk_scale - (m_safe * qk_scale)[:, None])
    l_i = l_i * alpha + tl.sum(p, axis=1)
    if PV_FP16:
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v_tile)
    else:
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_tile)
    return m_new, l_i, acc


@triton.jit
def _attend_tile(q_tile, k_tile, v_tile, m_i, l_i, acc, k_pos, q_pos, valid_q, qk_scale, WINDOW: tl.constexpr, MASKED: tl.constexpr, HAS_NATIVE_FP8: tl.constexpr, QK_FP8: tl.constexpr, K_ASM: tl.constexpr, PV_FP16: tl.constexpr):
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
    v16 = _values_to_16bit(v_tile, HAS_NATIVE_FP8, PV_FP16)
    if PV_FP16:
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v16)
    else:
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v16)
    return m_new, l_i, acc


@triton.jit
def _merge_if_last(PARTIAL_OUT, PARTIAL_LSE, COUNTERS, QKV, OUT, b, kv_head, used, num_splits, stride_qkv, gate_offset, eps, L: tl.constexpr, NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr, D: tl.constexpr, MR: tl.constexpr, UNROLL: tl.constexpr):
    """Called by each of the `used` CTAs that wrote a partial output for request b and kv head, right after its stores. Each adds 1 to the (request, kv head) counter. The one that arrives last merges the `used` partial outputs of the block's L * 8 rows (MR is that count rounded up to a power of two), applies the per-head RMSNorm and sigmoid gate, writes OUT, and sets the counter back to 0 for the next launch. It computes what _flash_decode_merge_norm_gate_kernel computes, UNROLL splits at a time."""
    tl.debug_barrier()
    counter = COUNTERS + b * NUM_KV_HEADS + kv_head
    arrived = tl.atomic_add(counter, 1, sem="acq_rel")
    if arrived == used - 1:
        tl.store(counter, 0)
        rows = tl.arange(0, MR)[:, None]
        cols = tl.arange(0, D)[None, :]
        valid = rows < L * 8
        base = (b * NUM_KV_HEADS + kv_head) * num_splits
        m_run = tl.full([MR, 1], -float("inf"), dtype=tl.float32)
        w_run = tl.zeros([MR, 1], dtype=tl.float32)
        acc = tl.zeros([MR, D], dtype=tl.float32)
        for s0 in range(0, used, UNROLL):
            for j in tl.static_range(UNROLL):
                ok = valid & (s0 + j < used)
                row_idx = (base + s0 + j) * (L * 8) + rows
                lse = tl.load(PARTIAL_LSE + row_idx, mask=ok, other=-float("inf"), cache_modifier=".cg")
                part = tl.load(PARTIAL_OUT + row_idx * D + cols, mask=ok, other=0.0, cache_modifier=".cg")
                m_new = tl.maximum(m_run, lse)
                m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
                rescale = tl.exp2(m_run - m_safe)
                w = tl.exp2(lse - m_safe)
                acc = acc * rescale + part * w
                w_run = w_run * rescale + w
                m_run = m_new
        o = (acc / tl.where(w_run > 0.0, w_run, 1.0)).to(tl.bfloat16).to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(o * o, axis=1, keep_dims=True) / D + eps)
        token = b * L + rows // 8
        head_id = kv_head * 8 + rows % 8
        gate = tl.load(QKV + token * stride_qkv + gate_offset + head_id * D + cols, mask=valid, other=0.0).to(tl.float32)
        tl.store(OUT + token * (NUM_Q_HEADS * D) + head_id * D + cols, (o * rstd * tl.sigmoid(gate)).to(tl.bfloat16), mask=valid)


@triton.jit(do_not_specialize=["stride_pt_b", "num_splits"])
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
    num_splits,
    scale_log2,
    QKV,
    OUT,
    COUNTERS,
    stride_qkv,
    gate_offset,
    eps,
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
    PV_FP16: tl.constexpr,
    PDL: tl.constexpr,
    MERGE: tl.constexpr,
    MR: tl.constexpr,
    MERGE_UNROLL: tl.constexpr,
):
    """One CTA reads one split of one request's keys for one kv head and all 8 of its query heads times L tokens. Writes the split's normalized output [L*8, D] and its log2-sum-exp [L*8] to the partial buffers. Full-attention layers run their interior tiles without a mask and only the few tiles that touch the causal edge with one, unpipelined. Every sliding-window tile needs the mask and is pipelined. Key and value tiles are fetched by Triton's software pipeline (the plan's stages), which also prefetches the page-table rows. With MERGE, the last CTA of each (request, kv head) to finish also merges the splits and writes OUT, and no merge kernel runs."""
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
        m_i, l_i, acc = _attend_tile(q_tile, k_tile, v_tile, m_i, l_i, acc, k_pos, q_pos, valid_q, qk_scale, WINDOW, False, HAS_NATIVE_FP8, QK_FP8, K_ASM, PV_FP16)

    for i in tl.range(n_unmasked, n_iter, num_stages=MASKED_STAGES):
        k_pos = pos0 + i * BLOCK_N + offs_n
        slots, valid = _gather_slots(PAGE_TABLE, b, stride_pt_b, k_pos, seq_len, True, PAGE_SIZE)
        k_tile = _load_rows(K_CACHE, slots, valid, kv_head, cols, NUM_KV_HEADS, D, HAS_NATIVE_FP8)
        v_tile = _load_rows(V_CACHE, slots, valid, kv_head, cols, NUM_KV_HEADS, D, HAS_NATIVE_FP8)
        m_i, l_i, acc = _attend_tile(q_tile, k_tile, v_tile, m_i, l_i, acc, k_pos, q_pos, valid_q, qk_scale, WINDOW, True, HAS_NATIVE_FP8, QK_FP8, K_ASM, PV_FP16)

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    lse = tl.where(l_i > 0.0, m_i * qk_scale + tl.log2(l_i), -float("inf"))
    row_base = ((b * NUM_KV_HEADS + kv_head) * num_splits + split_id) * (L * 8) + rows
    tl.store(PARTIAL_LSE + row_base, lse, mask=valid_q)
    tl.store(PARTIAL_OUT + row_base[:, None] * D + cols[None, :], acc * (inv_l * v_scale)[:, None], mask=valid_q[:, None])
    if MERGE:
        _merge_if_last(PARTIAL_OUT, PARTIAL_LSE, COUNTERS, QKV, OUT, b, kv_head, tl.cdiv(n_tiles, tiles_per_split), num_splits, stride_qkv, gate_offset, eps, L, NUM_Q_HEADS, NUM_KV_HEADS, D, MR, MERGE_UNROLL)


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
    x = tl.minimum(tl.maximum(x, -FP8_E4M3_MAX), FP8_E4M3_MAX)
    q_code = _quantize_e4m3(x, HAS_NATIVE_FP8)
    if QK_FP8:
        return q_code
    else:
        return _fp8_to_fp16(q_code, HAS_NATIVE_FP8)


@triton.jit
def _prepare_new_kv(QKV, POS, CACHE_LOC, K_CACHE, V_CACHE, K_SCALE_PTR, V_SCALE_PTR, b, kv_head, stride_qkv, rope_theta, eps, L: tl.constexpr, NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr, D: tl.constexpr, HAS_ROPE: tl.constexpr, SCALED: tl.constexpr, HAS_NATIVE_FP8: tl.constexpr, QK_FP8: tl.constexpr, PV_FP16: tl.constexpr):
    """Input: request b and kv head. Output: its L new keys and values as [NEW_TILE, D] tiles holding the FP8 values that go into the cache, and writes those FP8 bytes to the cache rows in CACHE_LOC. Keys are an FP8 tile when QK_FP8 and fp16 otherwise, values are a 16-bit tile (fp16 when PV_FP16, bf16 otherwise). Rows past L are zero."""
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
    k_code = _quantize_e4m3(tl.minimum(tl.maximum(k, -FP8_E4M3_MAX), FP8_E4M3_MAX), HAS_NATIVE_FP8)
    v_code = _quantize_e4m3(tl.minimum(tl.maximum(v, -FP8_E4M3_MAX), FP8_E4M3_MAX), HAS_NATIVE_FP8)
    loc = tl.load(CACHE_LOC + token, mask=valid, other=-1).to(tl.int64)
    dst = loc[:, None] * (NUM_KV_HEADS * D) + kv_head * D + cols[None, :]
    store_ok = (valid & (loc >= 0))[:, None]
    tl.store(K_CACHE + dst, k_code, mask=store_ok)
    tl.store(V_CACHE + dst, v_code, mask=store_ok)
    if not QK_FP8:
        k_code = _fp8_to_fp16(k_code, HAS_NATIVE_FP8)
    return k_code, _values_to_16bit(v_code, HAS_NATIVE_FP8, PV_FP16)


@triton.jit
def _attend_cached_tile(q_tile, k_tile, v_tile, m_i, l_i, acc, k_pos, window_lo, cached_end, qk_scale, WINDOW: tl.constexpr, MASKED: tl.constexpr, HAS_NATIVE_FP8: tl.constexpr, QK_FP8: tl.constexpr, K_ASM: tl.constexpr, PV_FP16: tl.constexpr):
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
    return _softmax_pv(qk, _values_to_16bit(v_tile, HAS_NATIVE_FP8, PV_FP16), m_i, l_i, acc, qk_scale, PV_FP16)


@triton.jit(do_not_specialize=["stride_pt_b", "num_splits"])
def _fused_decode_stage1_kernel(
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
    OUT,
    COUNTERS,
    gate_offset,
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
    PV_FP16: tl.constexpr,
    PDL: tl.constexpr,
    MERGE: tl.constexpr,
    MR: tl.constexpr,
    MERGE_UNROLL: tl.constexpr,
):
    """One CTA reads one split of one request's cached keys for one kv head and all 8 of its query heads times L tokens. Every CTA normalizes, rotates and FP8-rounds its own queries from QKV. Split 0 also does the same for the block's new keys and values, writes them to the cache and attends them from registers, so the other splits never read the rows it writes. Writes the split's normalized output [L*8, D] and its log2-sum-exp [L*8] to the partial buffers. With MERGE, the last CTA of each (request, kv head) to finish also merges the splits and writes OUT, and no merge kernel runs."""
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
        m_i, l_i, acc = _attend_cached_tile(q_tile, k_tile, v_tile, m_i, l_i, acc, k_pos, window_lo, cached_end, qk_scale, WINDOW, False, HAS_NATIVE_FP8, QK_FP8, K_ASM, PV_FP16)

    for i in tl.range(n_unmasked, n_iter, num_stages=MASKED_STAGES):
        k_pos = pos0 + i * BLOCK_N + offs_n
        slots, valid = _gather_slots(PAGE_TABLE, b, stride_pt_b, k_pos, cached_end, True, PAGE_SIZE)
        k_tile = _load_rows(K_CACHE, slots, valid, kv_head, cols, NUM_KV_HEADS, D, HAS_NATIVE_FP8)
        v_tile = _load_rows(V_CACHE, slots, valid, kv_head, cols, NUM_KV_HEADS, D, HAS_NATIVE_FP8)
        m_i, l_i, acc = _attend_cached_tile(q_tile, k_tile, v_tile, m_i, l_i, acc, k_pos, window_lo, cached_end, qk_scale, WINDOW, True, HAS_NATIVE_FP8, QK_FP8, K_ASM, PV_FP16)

    if split_id == 0:
        k_new, v_new = _prepare_new_kv(QKV, POS, CACHE_LOC, K_CACHE, V_CACHE, K_SCALE_PTR, V_SCALE_PTR, b, kv_head, stride_qkv, rope_theta, eps, L, NUM_Q_HEADS, NUM_KV_HEADS, D, HAS_ROPE, SCALED, HAS_NATIVE_FP8, QK_FP8, PV_FP16)
        j = tl.arange(0, NEW_TILE)
        qk = tl.dot(q_tile, tl.trans(k_new))
        qk = tl.where((j[None, :] <= l_idx[:, None]) & (j[None, :] < L), qk, -float("inf"))
        m_i, l_i, acc = _softmax_pv(qk, v_new, m_i, l_i, acc, qk_scale, PV_FP16)

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    lse = tl.where(l_i > 0.0, m_i * qk_scale + tl.log2(l_i), -float("inf"))
    row_base = ((b * NUM_KV_HEADS + kv_head) * num_splits + split_id) * (L * 8) + rows
    tl.store(PARTIAL_LSE + row_base, lse, mask=valid_q)
    tl.store(PARTIAL_OUT + row_base[:, None] * D + cols[None, :], acc * (inv_l * v_scale)[:, None], mask=valid_q[:, None])
    if MERGE:
        _merge_if_last(PARTIAL_OUT, PARTIAL_LSE, COUNTERS, QKV, OUT, b, kv_head, tl.maximum(tl.cdiv(n_tiles, tiles_per_split), 1), num_splits, stride_qkv, gate_offset, eps, L, NUM_Q_HEADS, NUM_KV_HEADS, D, MR, MERGE_UNROLL)


@triton.jit(do_not_specialize=["num_splits"])
def _flash_decode_merge_norm_gate_kernel(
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

    gate = tl.load(QKV + token_idx * stride_qkv + gate_offset + head_id * D + d_offs).to(tl.float32)
    if PDL:
        tl.extra.cuda.gdc_wait()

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


def _kernel_fn_triton(data: Inputs) -> torch.Tensor:
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    assert hq == 8 * hkv
    tokens = batch * length
    qkv = data["qkv"].view(tokens, -1)
    device = qkv.device

    has_rope = bool(cfg["rope_theta"])
    window = cfg["window"]
    plan = _choose_plan(window, length, batch)
    path = plan.path
    pdl = plan.pdl and HAS_NATIVE_FP8

    q_fp8, out = _get_buffers(device, tokens, hq, d)
    k_cache, v_cache = data["k_cache"], data["v_cache"]

    scaled = cfg["kv_scale"] != 1.0
    total_heads = hq + 2 * hkv

    q_pass = q_fp8 if HAS_NATIVE_FP8 else q_fp8.view(torch.uint8)
    k_pass = k_cache if HAS_NATIVE_FP8 else k_cache.view(torch.uint8)
    v_pass = v_cache if HAS_NATIVE_FP8 else v_cache.view(torch.uint8)

    gate_offset = (hq + 2 * hkv) * d

    if path != FUSED:
        _fused_pre_attn_kernel[(tokens, total_heads)](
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
        return out.view(batch, length, hq * d)

    fused = path == FUSED
    block_n = plan.block_n
    num_warps = 4 if length == 1 else VERIFY_NUM_WARPS
    num_stages = plan.stages
    reg_cap = {} if length == 1 or VERIFY_MAXNREG is None else {"maxnreg": VERIFY_MAXNREG}
    m_tile = max(16, triton.next_power_of_2(8 * length))
    qk_fp8 = QK_FP8 and HAS_NATIVE_FP8 and m_tile >= 64
    k_asm = plan.k_asm and HAS_NATIVE_FP8
    num_splits = _num_splits(batch, hkv, window, fused, length, plan)
    partial_out, partial_lse, counters = _get_workspace(device, batch, hkv, num_splits, length, d)
    merge_here = plan.merge_in_stage1
    mr = triton.next_power_of_2(8 * length)
    merge_unroll = max(1, MERGE_STEP_ELEMS // (mr * d))
    scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634

    if fused:
        _fused_decode_stage1_kernel[(hkv, num_splits, batch)](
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
            out,
            counters,
            gate_offset,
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
            PV_FP16=plan.pv_fp16,
            PDL=pdl,
            MERGE=merge_here,
            MR=mr,
            MERGE_UNROLL=merge_unroll,
            num_warps=num_warps,
            **reg_cap,
        )
    else:
        _flash_decode_stage1_kernel[(hkv, num_splits, batch)](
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
            qkv,
            out,
            counters,
            qkv.stride(0),
            gate_offset,
            RMS_EPS,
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
            PV_FP16=plan.pv_fp16,
            PDL=pdl,
            MERGE=merge_here,
            MR=mr,
            MERGE_UNROLL=merge_unroll,
            launch_pdl=pdl,
            num_warps=num_warps,
            **reg_cap,
        )

    if merge_here:
        return out.view(batch, length, hq * d)

    merge_chunk, merge_warps = (16, 1) if tokens * hq >= MERGE_MANY_PROGRAMS else (64, 4)
    _flash_decode_merge_norm_gate_kernel[(tokens, hq)](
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
    return out.view(batch, length, hq * d)


_CUDA_SRC = r'''#include <cmath>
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

// ------------------------------------------------------------------------------------------------
// Verify attention (q_len 8). One unit of work is a request and a pair of kv heads: 128 query rows (2 heads x 8 tokens x 8 query heads).
// A CTA of 4 warps streams 64-key tiles through a ring of S stages; warp (hd, rh) owns the 32 rows of head hd and tokens 4 rh .. 4 rh + 3, so every row's softmax state lives in one warp. Queries, keys and the softmax weights are e4m3: QK^T and P V run on m16n8k32 e4m3 mma, keys are read as ldmatrix fragments, and values are transposed byte-wise in registers.
// Lines, slices, the new block of 8 keys and the merge work as in the decode kernel; the new block is attended from a staging tile with a causal mask.
// ------------------------------------------------------------------------------------------------
DEVI void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

// D += A B for a 16 x 32 e4m3 A (row) and a 32 x 8 e4m3 B (col). Register r of A holds 4 consecutive k values of row g (a0, a2) or g + 8 (a1, a3), at k = 4c.. (a0, a1) and 16 + 4c.. (a2, a3).
DEVI void mma_e4m3(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  // Two f16 mma over the same 32 k slots, for GPUs without e4m3 mma.
  mma16816(d, cvt_lo(a0), cvt_lo(a1), cvt_hi(a0), cvt_hi(a1), cvt_lo(b0), cvt_hi(b0));
  mma16816(d, cvt_lo(a2), cvt_lo(a3), cvt_hi(a2), cvt_hi(a3), cvt_lo(b1), cvt_hi(b1));
#endif
}

// Two floats to two e4m3 bytes (lo in the low byte).
DEVI uint32_t pack_e4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t r;
  asm("{\n.reg .b16 t;\ncvt.rn.satfinite.e4m3x2.f32 t, %2, %1;\ncvt.u32.u16 %0, t;\n}" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
#else
  return (uint32_t)to_e4m3(lo) | ((uint32_t)to_e4m3(hi) << 8);
#endif
}

#ifndef VERIFY_MINB
#define VERIFY_MINB 2
#endif
constexpr int VTILE = 64;                    // keys per tile
constexpr int VSTAGE = VTILE * 128 * 2;      // K then V, 128-byte rows
constexpr float P_OFFSET = 7.f;              // softmax weights are scaled by 2^7 so that e4m3 keeps small ones

struct VerifyParams {
  const __nv_bfloat16* qkv;
  const int* seq_lens;
  const int* page_table;
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const float* k_scale;
  const float* v_scale;
  float* ws_acc;   // [request-pair][128 rows][64]
  float* ws_l;     // [request-pair][128]
  int* ws_cnt;
  __nv_bfloat16* out;
  int B, hq, hkv, pt_stride, page_log2, window, ld_qkv, gate_off, rope, scaled;
  float scale_log2;
  float rope_log2_theta;
  float eps;
};

template <int S>
struct VLayout {
  static constexpr int LA = S - 1;
  static constexpr int SR = LA + 2;          // tiles of page-table entries buffered
  static constexpr int RING = S * VSTAGE;
  static constexpr int SLOTS = SR * VTILE * 4;
  static constexpr int EXTRA = 4096 + 2048;   // raw new keys and values, then the RoPE table of 8 tokens x 32 pairs
  static size_t smem_bytes(int B) { return (size_t)RING + SLOTS + EXTRA + (size_t)(2 * B + 2) * 4; }
};

template <int S>
__global__ void __launch_bounds__(128, VERIFY_MINB) verify_kernel(const VerifyParams p) {
  using LY = VLayout<S>;
  constexpr int NT = 128;
  constexpr int LA = LY::LA;
  constexpr int SR = LY::SR;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* ring = smem;
  int* slotbuf = reinterpret_cast<int*>(smem + LY::RING);
  uint4* newraw = reinterpret_cast<uint4*>(smem + LY::RING + LY::SLOTS);                       // [2][128] raw new keys and values
  float* rope_tab = reinterpret_cast<float*>(smem + LY::RING + LY::SLOTS + 4096);            // [8 tokens][32 pairs] cos, sin
  int* cum = reinterpret_cast<int*>(smem + LY::RING + LY::SLOTS + LY::EXTRA);
  int* kst = cum + p.B + 1;
  __shared__ int s_flag, s_aligned;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, c = lane & 3;
  const int hd = warp >> 1, rh = warp & 1;     // kv head of the pair, half of the head's tokens
  const int B = p.B;
  const int pair = blockIdx.y;
  const int npairs = p.hkv >> 1;

  for (int b = tid; b < B; b += NT) {
    const int seq = p.seq_lens[b];
    const int start = p.window > 0 ? max(seq - p.window + 1, 0) : 0;
    kst[b] = start;
    cum[b + 1] = seq - start + 1;               // cached keys + the new block
  }
  if (tid == 0) cum[0] = 0;
  __syncthreads();
  if (warp == 0) line_prefix_sum(cum, B, lane, gridDim.x, p.window > 0, &s_aligned);
  __syncthreads();
  long long a_lo, a_hi;
  int b;
  if (!cta_slice(cum, B, s_aligned != 0, a_lo, a_hi, b)) return;

  const float sl = p.scale_log2 * (*p.k_scale);
  const float v_scale = *p.v_scale;
  const int page_mask = (1 << p.page_log2) - 1;
  const size_t row_bytes = (size_t)p.hkv * 64;
  const uint32_t ring_u = smem_u32(ring);

  uint32_t dst_off[4];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int r = (tid >> 3) + 16 * m;
    dst_off[m] = r * 128 + (((tid & 7) ^ (r & 7)) << 4);
  }

  for (; b < B && cum[b] < a_hi; ++b) {
    const int line_n = cum[b + 1] - cum[b];
    const int seg_lo = (int)(max(a_lo, (long long)cum[b]) - cum[b]);
    const int seg_hi = (int)(min(a_hi, (long long)cum[b + 1]) - cum[b]);
    const int seg_n = seg_hi - seg_lo;
    const bool has_new = seg_hi == line_n;
    const int cache_n = seg_n - (has_new ? 1 : 0);
    const int n_tiles = (cache_n + VTILE - 1) / VTILE;
    const int pos0 = kst[b] + seg_lo;
    const int seq = kst[b] + line_n - 1;              // position of the block's first new token
    const int* pt = p.page_table + (size_t)b * p.pt_stride;
    const int req = b * npairs + pair;

    auto issue_slots = [&](int j) {
      if (j < n_tiles && tid < VTILE) {
        const int kk = VTILE * j + tid;
        cp_async4(smem_u32(slotbuf + (j % SR) * VTILE + tid), pt + ((pos0 + kk) >> p.page_log2), kk < cache_n ? 4 : 0);
      }
    };
    auto issue_kv = [&](int j) {
      if (j < n_tiles) {
        const uint32_t stage = ring_u + (j % S) * VSTAGE;
        const int* sl_j = slotbuf + (j % SR) * VTILE;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const int r = (tid >> 3) + 16 * m;
          const int kk = VTILE * j + r;
          const int ok = kk < cache_n ? 16 : 0;
          const size_t slot = ((size_t)sl_j[r] << p.page_log2) + ((pos0 + kk) & page_mask);
          const size_t off = slot * row_bytes + (size_t)pair * 128 + (tid & 7) * 16;
          cp_async16(stage + dst_off[m], ok ? (const void*)(p.k_cache + off) : (const void*)p.k_cache, ok);
          cp_async16(stage + VTILE * 128 + dst_off[m], ok ? (const void*)(p.v_cache + off) : (const void*)p.v_cache, ok);
        }
      }
    };

    for (int j = 0; j <= LA; ++j) issue_slots(j);
    cp_commit();

    // Raw new keys and values for the block (designated CTA only): thread = (token t, kv head hk, 8 dims). They wait in shared memory until the main loop is done.
    const int nt_tok = tid >> 4, nt_hk = (tid >> 3) & 1, nt_th = tid & 7;
    if (has_new) {
      const size_t base = (size_t)(b * 8 + nt_tok) * p.ld_qkv + (size_t)(p.hq + pair * 2 + nt_hk) * 64 + 8 * nt_th;
      cp_async16(smem_u32(newraw + tid), p.qkv + base, 16);
      cp_async16(smem_u32(newraw + 128 + tid), p.qkv + base + (size_t)p.hkv * 64, 16);
    }

    if (p.rope) {
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int e = tid + NT * k;            // token e >> 5, pair e & 31
        float sn, cs;
        fast_sincos((float)(seq + (e >> 5)) * exp2f((float)(e & 31) * (-2.f / 64.f) * p.rope_log2_theta), &sn, &cs);
        rope_tab[2 * e] = cs;
        rope_tab[2 * e + 1] = sn;
      }
      __syncthreads();
    }

    // Query fragments. Thread (g, c), m-tile mt, row r (0: query head g of token 4 rh + 2 mt, 1: the next token): dims 16 q + 4 c .. +3 for q = 0..3.
    uint32_t qa[2][2][4];
    {
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const int t = 4 * rh + 2 * mt + r;
          const uint2* src = reinterpret_cast<const uint2*>(p.qkv + (size_t)(b * 8 + t) * p.ld_qkv + (pair * 16 + hd * 8 + g) * 64 + 4 * c);
          uint32_t w[8];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const uint2 v = src[4 * q];
            w[2 * q] = v.x;
            w[2 * q + 1] = v.y;
          }
          float ss = 0.f;
#pragma unroll
          for (int k = 0; k < 8; ++k) ss += bf_lo(w[k]) * bf_lo(w[k]) + bf_hi(w[k]) * bf_hi(w[k]);
          ss += __shfl_xor_sync(0xffffffffu, ss, 1);
          ss += __shfl_xor_sync(0xffffffffu, ss, 2);
          const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
          uint32_t packed[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            float y[4] = {bf16_round(bf_lo(w[2 * q]) * rstd), bf16_round(bf_hi(w[2 * q]) * rstd), bf16_round(bf_lo(w[2 * q + 1]) * rstd),
                          bf16_round(bf_hi(w[2 * q + 1]) * rstd)};
            if (p.rope) {
#pragma unroll
              for (int h2 = 0; h2 < 2; ++h2) {
                const float2 tb = *reinterpret_cast<const float2*>(rope_tab + 2 * (t * 32 + 8 * q + 2 * c + h2));
                const float cs = tb.x, sn = tb.y;
                const float r0 = y[2 * h2] * cs - y[2 * h2 + 1] * sn;
                const float r1 = y[2 * h2] * sn + y[2 * h2 + 1] * cs;
                y[2 * h2] = r0;
                y[2 * h2 + 1] = r1;
              }
            }
            packed[q] = pack_e4m3x2(y[0], y[1]) | (pack_e4m3x2(y[2], y[3]) << 16);
          }
          // step s uses dim chunks 2 s (a0 / a1) and 2 s + 1 (a2 / a3)
#pragma unroll
          for (int s = 0; s < 2; ++s) {
            qa[mt][s][r] = packed[2 * s];          // a0 (r = 0) or a1 (r = 1)
            qa[mt][s][2 + r] = packed[2 * s + 1];  // a2 or a3
          }
        }
      }
    }

    float m_r[2][2] = {{NEG_BIG, NEG_BIG}, {NEG_BIG, NEG_BIG}};
    float l_r[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
    float acc[2][8][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int n = 0; n < 8; ++n) { acc[mt][n][0] = 0.f; acc[mt][n][1] = 0.f; acc[mt][n][2] = 0.f; acc[mt][n][3] = 0.f; }

    // 32 keys (sub-step u of the tile in K/V shared memory) into the softmax state. mode 0: no mask. mode 1: cached keys, mask keys past nvalid and keys before a token's window. mode 2: the new block, causal.
    auto do_sub = [&](const uint8_t* Ks, const uint8_t* Vs, int u, int mode, int nvalid, int tile_pos) {
      float sc[2][4][4];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int jn = 0; jn < 4; ++jn)
#pragma unroll
          for (int e = 0; e < 4; ++e) sc[mt][jn][e] = 0.f;
#pragma unroll
      for (int jn = 0; jn < 4; ++jn) {
        const int krow = 32 * u + 8 * jn + (lane & 7);
        const uint32_t addr = smem_u32(Ks) + krow * 128 + ((((4 * hd) + (lane >> 3)) ^ (krow & 7)) << 4);
        uint32_t k0, k1, k2, k3;
        ldsm_x4(addr, k0, k1, k2, k3);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          mma_e4m3(sc[mt][jn], qa[mt][0][0], qa[mt][0][1], qa[mt][0][2], qa[mt][0][3], k0, k1);
          mma_e4m3(sc[mt][jn], qa[mt][1][0], qa[mt][1][1], qa[mt][1][2], qa[mt][1][3], k2, k3);
        }
      }
      if (mode != 0) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
          for (int jn = 0; jn < 4; ++jn)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int kk = 32 * u + 8 * jn + 2 * c + (e & 1);
              const int t = 4 * rh + 2 * mt + (e >> 1);
              bool ok;
              if (mode == 2) ok = kk <= t;
              else ok = kk < nvalid && (p.window == 0 || tile_pos + kk >= seq + t - p.window + 1);
              if (!ok) sc[mt][jn][e] = -INFINITY;
            }
      }

      // Softmax update per row, and the weights as e4m3 A fragments (slot order: keys 2c, 2c+1, 8+2c, 9+2c | 16+2c, 17+2c, 24+2c, 25+2c).
      uint32_t pa[2][4];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        float mx0 = NEG_BIG, mx1 = NEG_BIG;
#pragma unroll
        for (int jn = 0; jn < 4; ++jn) {
          mx0 = fmaxf(mx0, fmaxf(sc[mt][jn][0], sc[mt][jn][1]));
          mx1 = fmaxf(mx1, fmaxf(sc[mt][jn][2], sc[mt][jn][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float mn0 = fmaxf(m_r[mt][0], mx0 * sl), mn1 = fmaxf(m_r[mt][1], mx1 * sl);
        const float al0 = ex2(m_r[mt][0] - mn0), al1 = ex2(m_r[mt][1] - mn1);
        m_r[mt][0] = mn0;
        m_r[mt][1] = mn1;
        const float o0 = P_OFFSET - mn0, o1 = P_OFFSET - mn1;
        float ps0 = 0.f, ps1 = 0.f;
        uint32_t pk[4][2];  // per n-tile: packed (row g, row g + 8) pairs
#pragma unroll
        for (int jn = 0; jn < 4; ++jn) {
          const float p0 = ex2(fmaf(sc[mt][jn][0], sl, o0)), p1 = ex2(fmaf(sc[mt][jn][1], sl, o0));
          const float p2 = ex2(fmaf(sc[mt][jn][2], sl, o1)), p3 = ex2(fmaf(sc[mt][jn][3], sl, o1));
          ps0 += p0 + p1;
          ps1 += p2 + p3;
          pk[jn][0] = pack_e4m3x2(p0, p1);
          pk[jn][1] = pack_e4m3x2(p2, p3);
        }
        l_r[mt][0] = l_r[mt][0] * al0 + ps0;
        l_r[mt][1] = l_r[mt][1] * al1 + ps1;
        pa[mt][0] = pk[0][0] | (pk[1][0] << 16);   // row g, keys of n-tiles 0, 1
        pa[mt][1] = pk[0][1] | (pk[1][1] << 16);   // row g + 8
        pa[mt][2] = pk[2][0] | (pk[3][0] << 16);   // row g, n-tiles 2, 3
        pa[mt][3] = pk[2][1] | (pk[3][1] << 16);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          acc[mt][n][0] *= al0; acc[mt][n][1] *= al0;
          acc[mt][n][2] *= al1; acc[mt][n][3] *= al1;
        }
      }

      // P times V: thread (g, c) supplies dims 8 g + jj for the keys of the 8 rows below.
      const int vrow[8] = {32 * u + 2 * c, 32 * u + 2 * c + 1, 32 * u + 2 * c + 8, 32 * u + 2 * c + 9,
                           32 * u + 16 + 2 * c, 32 * u + 17 + 2 * c, 32 * u + 24 + 2 * c, 32 * u + 25 + 2 * c};
      uint2 vv[8];
#pragma unroll
      for (int i = 0; i < 8; ++i)
        vv[i] = *reinterpret_cast<const uint2*>(Vs + vrow[i] * 128 + ((((4 * hd) + (g >> 1)) ^ (vrow[i] & 7)) << 4) + (g & 1) * 8);
      uint32_t vb0[8], vb1[8];
#pragma unroll
      for (int grp = 0; grp < 2; ++grp) {       // b0 rows (0..3) and b1 rows (4..7)
        uint32_t bt[8];                         // dims 0..7 of this thread's column: 4 keys per word
#pragma unroll
        for (int w = 0; w < 2; ++w) {
          const uint32_t x0 = w ? vv[4 * grp].y : vv[4 * grp].x, x1 = w ? vv[4 * grp + 1].y : vv[4 * grp + 1].x;
          const uint32_t x2 = w ? vv[4 * grp + 2].y : vv[4 * grp + 2].x, x3 = w ? vv[4 * grp + 3].y : vv[4 * grp + 3].x;
          const uint32_t t0 = prmt(x0, x1, 0x5140u), t1 = prmt(x2, x3, 0x5140u), t2 = prmt(x0, x1, 0x7362u), t3 = prmt(x2, x3, 0x7362u);
          bt[4 * w + 0] = prmt(t0, t1, 0x5410u);
          bt[4 * w + 1] = prmt(t0, t1, 0x7632u);
          bt[4 * w + 2] = prmt(t2, t3, 0x5410u);
          bt[4 * w + 3] = prmt(t2, t3, 0x7632u);
        }
        if (grp == 0) {
#pragma unroll
          for (int jj = 0; jj < 8; ++jj) vb0[jj] = bt[jj];
        } else {
#pragma unroll
          for (int jj = 0; jj < 8; ++jj) vb1[jj] = bt[jj];
        }
      }
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) mma_e4m3(acc[mt][jj], pa[mt][0], pa[mt][1], pa[mt][2], pa[mt][3], vb0[jj], vb1[jj]);
    };

    cp_wait<0>();
    __syncthreads();
    for (int j = 0; j < LA; ++j) {
      __syncthreads();  // everyone has read the page-table entries that the next copy replaces
      issue_kv(j);
      issue_slots(j + LA + 1);
      cp_commit();
    }

    for (int i = 0; i < n_tiles; ++i) {
      cp_wait<LA - 1>();
      __syncthreads();
      issue_kv(i + LA);
      issue_slots(i + 2 * LA + 1);
      cp_commit();
      const uint8_t* Ks = ring + (i % S) * VSTAGE;
      const int nvalid = min(VTILE, cache_n - VTILE * i);
      const int tile_pos = pos0 + VTILE * i;
      const int mode = (nvalid < VTILE || (p.window > 0 && tile_pos < seq - p.window + 8)) ? 1 : 0;
      do_sub(Ks, Ks + VTILE * 128, 0, mode, nvalid, tile_pos);
      do_sub(Ks, Ks + VTILE * 128, 1, mode, nvalid, tile_pos);
    }
    cp_wait<0>();
    __syncthreads();

    // The block's own keys and values: normalized and rotated like the queries, rounded to e4m3, stored in the cache and attended to from a staging tile.
    if (has_new) {
      const uint4 kraw = newraw[tid], vraw = newraw[128 + tid];
      float kf[8] = {bf_lo(kraw.x), bf_hi(kraw.x), bf_lo(kraw.y), bf_hi(kraw.y), bf_lo(kraw.z), bf_hi(kraw.z), bf_lo(kraw.w), bf_hi(kraw.w)};
      float vf[8] = {bf_lo(vraw.x), bf_hi(vraw.x), bf_lo(vraw.y), bf_hi(vraw.y), bf_lo(vraw.z), bf_hi(vraw.z), bf_lo(vraw.w), bf_hi(vraw.w)};
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) ss += kf[k] * kf[k];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float rstd = rsqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
      for (int k = 0; k < 8; ++k) kf[k] = bf16_round(kf[k] * rstd);
      if (p.rope) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 tb = *reinterpret_cast<const float2*>(rope_tab + 2 * (nt_tok * 32 + 4 * nt_th + k));
          const float cs = tb.x, sn = tb.y;
          const float r0 = kf[2 * k] * cs - kf[2 * k + 1] * sn;
          const float r1 = kf[2 * k] * sn + kf[2 * k + 1] * cs;
          kf[2 * k] = r0;
          kf[2 * k + 1] = r1;
        }
      }
      if (p.scaled) {
        const float ik = 1.f / *p.k_scale, iv = 1.f / v_scale;
#pragma unroll
        for (int k = 0; k < 8; ++k) { kf[k] *= ik; vf[k] *= iv; }
      }
      uint2 kq, vq;
      kq.x = pack_e4m3x2(kf[0], kf[1]) | (pack_e4m3x2(kf[2], kf[3]) << 16);
      kq.y = pack_e4m3x2(kf[4], kf[5]) | (pack_e4m3x2(kf[6], kf[7]) << 16);
      vq.x = pack_e4m3x2(vf[0], vf[1]) | (pack_e4m3x2(vf[2], vf[3]) << 16);
      vq.y = pack_e4m3x2(vf[4], vf[5]) | (pack_e4m3x2(vf[6], vf[7]) << 16);
      const int64_t loc = p.cache_loc[b * 8 + nt_tok];
      if (loc >= 0) {
        const size_t off = (size_t)loc * row_bytes + (size_t)(pair * 2 + nt_hk) * 64 + 8 * nt_th;
        *reinterpret_cast<uint2*>(p.k_cache + off) = kq;
        *reinterpret_cast<uint2*>(p.v_cache + off) = vq;
      }
      uint4* z = reinterpret_cast<uint4*>(ring);
#pragma unroll
      for (int k = 0; k < 8; ++k) z[tid + NT * k] = make_uint4(0, 0, 0, 0);
      __syncthreads();
      const int soff = nt_tok * 128 + ((((4 * nt_hk) + (nt_th >> 1)) ^ (nt_tok & 7)) << 4) + (nt_th & 1) * 8;
      *reinterpret_cast<uint2*>(ring + soff) = kq;
      *reinterpret_cast<uint2*>(ring + VTILE * 128 + soff) = vq;
      __syncthreads();
      do_sub(ring, ring + VTILE * 128, 0, 2, 8, 0);
    }
    __syncthreads();

    // ---- end of the slice ----
    float* dump = reinterpret_cast<float*>(ring);                 // [128 rows][64]
    float* ldump = reinterpret_cast<float*>(ring + 128 * 64 * 4);  // [128]
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      l_r[mt][0] += __shfl_xor_sync(0xffffffffu, l_r[mt][0], 1);
      l_r[mt][1] += __shfl_xor_sync(0xffffffffu, l_r[mt][1], 1);
      l_r[mt][0] += __shfl_xor_sync(0xffffffffu, l_r[mt][0], 2);
      l_r[mt][1] += __shfl_xor_sync(0xffffffffu, l_r[mt][1], 2);
      const float e0 = ex2(m_r[mt][0] - P_OFFSET), e1 = ex2(m_r[mt][1] - P_OFFSET);
      const int r0 = hd * 64 + (4 * rh + 2 * mt) * 8 + g, r1 = r0 + 8;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        dump[r0 * 64 + 16 * c + jj] = acc[mt][jj][0] * e0;
        dump[r0 * 64 + 16 * c + 8 + jj] = acc[mt][jj][1] * e0;
        dump[r1 * 64 + 16 * c + jj] = acc[mt][jj][2] * e1;
        dump[r1 * 64 + 16 * c + 8 + jj] = acc[mt][jj][3] * e1;
      }
      if (c == 0) {
        ldump[r0] = l_r[mt][0] * e0;
        ldump[r1] = l_r[mt][1] * e1;
      }
    }
    __syncthreads();
    float* wsa = p.ws_acc + (size_t)req * 8192;
    for (int idx = tid; idx < 2048; idx += NT) {
      const float4 v = reinterpret_cast<const float4*>(ring)[idx];
      red_add4(wsa + idx * 4, v.x, v.y, v.z, v.w);
    }
    atomicAdd(p.ws_l + (size_t)req * 128 + tid, ldump[tid]);
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      const int old = atomicAdd(p.ws_cnt + req, seg_n);
      s_flag = (old + seg_n == line_n);
    }
    __syncthreads();
    if (s_flag) {
      __threadfence();
      for (int r = warp; r < 128; r += 4) {
        const int rhd = r >> 6, rt = (r >> 3) & 7, rq = r & 7;
        const int qh = pair * 16 + rhd * 8 + rq;
        const float2 a = __ldcg(reinterpret_cast<const float2*>(wsa + r * 64 + 2 * lane));
        const float l = __ldcg(p.ws_l + (size_t)req * 128 + r);
        const float scale = v_scale / l;
        const float o0 = bf16_round(a.x * scale);
        const float o1 = bf16_round(a.y * scale);
        const float rstd = rsqrtf(warp_sum(o0 * o0 + o1 * o1) * (1.f / 64.f) + p.eps);
        const size_t tok = (size_t)b * 8 + rt;
        const __nv_bfloat162 gt = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + tok * p.ld_qkv + p.gate_off + qh * 64 + 2 * lane);
        const float g0 = __bfloat162float(gt.x), g1 = __bfloat162float(gt.y);
        const float y0 = o0 * rstd / (1.f + __expf(-g0));
        const float y1 = o1 * rstd / (1.f + __expf(-g1));
        *reinterpret_cast<__nv_bfloat162*>(p.out + tok * p.hq * 64 + qh * 64 + 2 * lane) = __floats2bfloat162_rn(y0, y1);
        *reinterpret_cast<float2*>(wsa + r * 64 + 2 * lane) = make_float2(0.f, 0.f);
        if (lane == 0) p.ws_l[(size_t)req * 128 + r] = 0.f;
      }
      if (tid == 0) p.ws_cnt[req] = 0;
    }
    __syncthreads();
  }
}

template <int S>
void run_verify(const VerifyParams& p, int grid_x, int grid_y, cudaStream_t stream) {
  const size_t smem = VLayout<S>::smem_bytes(p.B);
  cudaFuncSetAttribute(verify_kernel<S>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  verify_kernel<S><<<dim3(grid_x, grid_y, 1), 128, smem, stream>>>(p);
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

int verify_launch(int64_t qkv, int64_t seq_lens, int64_t page_table, int64_t cache_loc, int64_t k_cache, int64_t v_cache, int64_t k_scale,
                  int64_t v_scale, int64_t ws_acc, int64_t ws_l, int64_t ws_cnt, int64_t out, int64_t B, int64_t hq, int64_t hkv,
                  int64_t pt_stride, int64_t page_log2, int64_t window, int64_t ld_qkv, int64_t gate_off, int64_t rope, double rope_theta,
                  int64_t scaled, double scale_log2, double eps, int64_t grid_x, int64_t stages, int64_t stream) {
  VerifyParams p;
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
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  const int gy = (int)(hkv / 2);
  if (stages == 3) run_verify<3>(p, (int)grid_x, gy, st);
  else if (stages == 4) run_verify<4>(p, (int)grid_x, gy, st);
  else return -1;
  return (int)cudaGetLastError();
}
'''

_CPP_DECL = """
int verify_launch(int64_t qkv, int64_t seq_lens, int64_t page_table, int64_t cache_loc, int64_t k_cache, int64_t v_cache, int64_t k_scale, int64_t v_scale, int64_t ws_acc, int64_t ws_l, int64_t ws_cnt, int64_t out, int64_t B, int64_t hq, int64_t hkv, int64_t pt_stride, int64_t page_log2, int64_t window, int64_t ld_qkv, int64_t gate_off, int64_t rope, double rope_theta, int64_t scaled, double scale_log2, double eps, int64_t grid_x, int64_t stages, int64_t stream);
int decode_launch(int64_t qkv, int64_t seq_lens, int64_t page_table, int64_t cache_loc, int64_t k_cache, int64_t v_cache, int64_t k_scale, int64_t v_scale, int64_t ws_acc, int64_t ws_l, int64_t ws_cnt, int64_t out, int64_t B, int64_t hq, int64_t hkv, int64_t pt_stride, int64_t page_log2, int64_t window, int64_t ld_qkv, int64_t gate_off, int64_t rope, double rope_theta, int64_t scaled, double scale_log2, double eps, int64_t grid_x, int64_t nw, int64_t stages, int64_t dbg, int64_t stream);
"""

USE_CUDA_VERIFY = False  # the q_len 8 kernel; slower than the Triton one on the H200 so far
CUDA_SLIDING = False  # decode on sliding layers: the Triton path is faster on the H200
CUDA_FULL_MIN_BATCH = 4  # decode on full layers: the Triton path is faster below this batch size
PROFILE_CALLS = False  # print a per-CTA timeline of the first eager call of each decode shape (skipped while a CUDA graph is being captured)
MAX_REQUEST_PAIRS = 4096  # workspace entries: one per (request, kv head pair)
MAX_BATCH_CUDA = 1024  # the kernel keeps two int arrays of batch + 1 entries in shared memory


def _build_ext():
    if not torch.cuda.is_available():
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major == 9 else "")
        return load_inline(
            name="okc_attn_cu10",
            cpp_sources=_CPP_DECL,
            cuda_sources=_CUDA_SRC,
            functions=["decode_launch", "verify_launch"],
            extra_cuda_cflags=["-O3", "-gencode", f"arch=compute_{arch},code=sm_{arch}"] + (["-DOKC_SMALL_VARIANTS"] if major < 9 else []),
            verbose=False,
        )
    except Exception as exc:  # the Triton path below covers every shape
        print("CUDA attention extension unavailable:", exc)
        return None


_EXT = _build_ext()
_WS = {}
_WS_VERIFY = {}
MAX_VERIFY_PAIRS = 512
_CUDA_BUFFERS = {}
_N_SM = torch.cuda.get_device_properties(0).multi_processor_count if torch.cuda.is_available() else 132


def _workspace(device):
    ws = _WS.get(device)
    if ws is None:
        ws = _WS[device] = (
            torch.zeros(MAX_REQUEST_PAIRS * 1024, dtype=torch.float32, device=device),
            torch.zeros(MAX_REQUEST_PAIRS * 16, dtype=torch.float32, device=device),
            torch.zeros(MAX_REQUEST_PAIRS, dtype=torch.int32, device=device),
        )
    return ws


def _workspace_verify(device):
    ws = _WS_VERIFY.get(device)
    if ws is None:
        ws = _WS_VERIFY[device] = (
            torch.zeros(MAX_VERIFY_PAIRS * 8192, dtype=torch.float32, device=device),
            torch.zeros(MAX_VERIFY_PAIRS * 128, dtype=torch.float32, device=device),
            torch.zeros(MAX_VERIFY_PAIRS, dtype=torch.int32, device=device),
        )
    return ws


if _EXT is not None and torch.cuda.is_available():
    _workspace(torch.device("cuda", torch.cuda.current_device()))
    _workspace_verify(torch.device("cuda", torch.cuda.current_device()))


class CudaPlan(NamedTuple):
    grid_x: int  # CTAs along the key line; each takes an equal share of all requests' keys
    warps: int  # warps per CTA
    stages: int  # K/V groups of 16 keys buffered per warp


_BIG_SMEM = torch.cuda.is_available() and torch.cuda.get_device_properties(0).shared_memory_per_block_optin >= 160 * 1024


def _cuda_plan(window: int, batch: int) -> CudaPlan:
    warps, stages = (12, 3) if _BIG_SMEM else (4, 3)  # GPUs with less shared memory (the SM86 test GPU) run a smaller CTA
    if window > 0 and batch == 1:
        return CudaPlan(11, warps, stages)
    if _BIG_SMEM and window == 0 and batch == 16:
        return CudaPlan(_N_SM, 8, 4)
    return CudaPlan(_N_SM, warps, stages)


class VerifyPlan(NamedTuple):
    grid_x: int  # CTAs along the key line
    stages: int  # 64-key tiles buffered per CTA


def _verify_plan(window: int, batch: int) -> VerifyPlan:
    return VerifyPlan(3 * _N_SM if _BIG_SMEM else 8, 4 if _BIG_SMEM else 3)


def _cuda_wins(cfg) -> bool:
    if cfg["q_len"] == 8:
        return USE_CUDA_VERIFY
    if cfg["q_len"] != 1:
        return False
    return CUDA_SLIDING if cfg["window"] > 0 else cfg["batch"] >= CUDA_FULL_MIN_BATCH


def _cuda_supported(data) -> bool:
    cfg = data["config"]
    page = cfg["page_size"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    return (
        _EXT is not None
        and _cuda_wins(cfg)
        and cfg["head_dim"] == 64
        and hq == 8 * hkv
        and hkv % 2 == 0
        and page & (page - 1) == 0
        and cfg["batch"] <= MAX_BATCH_CUDA
        and cfg["batch"] * (hkv // 2) <= (MAX_REQUEST_PAIRS if cfg["q_len"] == 1 else MAX_VERIFY_PAIRS)
        and data["qkv"].dtype == torch.bfloat16
        and data["qkv"].stride(-1) == 1
        and data["positions"].dtype == torch.int64
        and data["cache_loc"].dtype == torch.int64
        and data["seq_lens"].dtype == torch.int32
        and data["page_table"].dtype == torch.int32
        and data["k_cache"].is_contiguous()
        and data["v_cache"].is_contiguous()
    )


_PROFILED = set()


def _print_timeline(tag, dbg):
    a = dbg.view(-1, 16).cpu().double()
    a = a[a[:, 0] > 0]
    names = {1: "scan", 2: "qprep", 3: "slots", 13: "kvissued", 14: "kvarrived", 15: "group0", 4: "loop", 5: "newkey", 6: "dump", 7: "red", 8: "fence", 9: "arrive", 10: "done"}
    line = [f"[timeline {tag}] ctas={a.shape[0]} start_spread_ns={(a[:, 0].max() - a[:, 0].min()).item():.0f} end_minus_first_start_ns={(a[:, 12].max() - a[:, 0].min()).item():.0f}"]
    for k, name in names.items():
        col = a[:, k]
        col = col[col > 0]
        if col.numel():
            line.append(f"{name}: min {col.min().item():.0f} med {col.median().item():.0f} max {col.max().item():.0f}")
    fin = a[:, 11]
    fin = fin[fin > 0]
    if fin.numel():
        line.append(f"finalizer(end) cycles: {fin.max().item():.0f}")
    print("; ".join(line), flush=True)


def _kernel_fn_cuda(data: Inputs) -> torch.Tensor:
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"].view(batch * length, -1)
    device = qkv.device
    key = (device, batch * length, hq)
    out = _CUDA_BUFFERS.get(key)
    if out is None:
        out = _CUDA_BUFFERS[key] = torch.empty((batch * length, hq * 64), dtype=torch.bfloat16, device=device)
    scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634
    common = (
        qkv.data_ptr(), data["seq_lens"].data_ptr(), data["page_table"].data_ptr(), data["cache_loc"].data_ptr(),
        data["k_cache"].data_ptr(), data["v_cache"].data_ptr(), data["k_scale"].data_ptr(), data["v_scale"].data_ptr(),
    )
    geometry = (
        batch, hq, hkv, data["page_table"].stride(0), cfg["page_size"].bit_length() - 1, cfg["window"], qkv.stride(0),
        (hq + 2 * hkv) * 64, 1 if cfg["rope_theta"] else 0, float(cfg["rope_theta"]), 1 if cfg["kv_scale"] != 1.0 else 0,
        scale_log2, RMS_EPS,
    )
    stream = torch.cuda.current_stream().cuda_stream
    if length == 1:
        ws_acc, ws_l, ws_cnt = _workspace(device)
        plan = _cuda_plan(cfg["window"], batch)
        shape_key = (cfg["window"] > 0, batch)
        if PROFILE_CALLS and shape_key not in _PROFILED and not torch.cuda.is_current_stream_capturing():
            _PROFILED.add(shape_key)
            dbg = torch.zeros(plan.grid_x * (hkv // 2) * 16, dtype=torch.int64, device=device)
            flush = torch.empty(1 << 28, dtype=torch.uint8, device=device)
            for label in ("cold", "warm"):
                if label == "cold":
                    flush.zero_()
                dbg.zero_()
                torch.cuda.synchronize()
                _EXT.decode_launch(*common, ws_acc.data_ptr(), ws_l.data_ptr(), ws_cnt.data_ptr(), out.data_ptr(), *geometry,
                                   plan.grid_x, plan.warps, plan.stages, dbg.data_ptr(), stream)
                torch.cuda.synchronize()
                _print_timeline(f"{label} window={cfg['window']} batch={batch}", dbg)
        status = _EXT.decode_launch(*common, ws_acc.data_ptr(), ws_l.data_ptr(), ws_cnt.data_ptr(), out.data_ptr(), *geometry,
                                    plan.grid_x, plan.warps, plan.stages, 0, stream)
    else:
        ws_acc, ws_l, ws_cnt = _workspace_verify(device)
        plan = _verify_plan(cfg["window"], batch)
        status = _EXT.verify_launch(*common, ws_acc.data_ptr(), ws_l.data_ptr(), ws_cnt.data_ptr(), out.data_ptr(), *geometry,
                                    plan.grid_x, plan.stages, stream)
    assert status == 0, status
    return out.view(batch, length, hq * 64)


def kernel_fn(data: Inputs) -> torch.Tensor:
    if _cuda_supported(data):
        return _kernel_fn_cuda(data)
    return _kernel_fn_triton(data)
