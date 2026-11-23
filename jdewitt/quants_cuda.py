# SPDX-License-Identifier: AGPL-3.0-only
"""Torch port of the GGML block codecs in ``jdewitt/quants.py`` (CUDA or CPU device).

Why this file exists: the 2-vCPU proxy measured a 4B bank-apply at ~496 s of
wall clock, and ZeroGPU adds a GPU without adding CPU cores, so the numpy edit
path cannot fit ``@spaces.GPU(duration=120)``. The fix is not a *different*
codec — a cheaper-but-different quantizer would ship bytes nobody measured — it
is the same arithmetic on a GPU core.

So this module is a transcription, not a redesign. Every function mirrors its
numpy twin in ``quants.py`` operation by operation:

  * the same float32 rounding at every step (no fused multiply-add, because the
    reference rounds each product separately),
  * the same sequential left folds (``_fold_last``) — pairwise or tree
    summation flips float32 optimiser ties, which changes stored bytes,
  * the same numpy promotion quirks: in the reference the K-quant dequantizers
    multiply a float32 tensor by a uint64/int64 quant array, and numpy promotes
    that to float64 before storing back into float32. Mirroring the *promotion*
    is required for bit-identical output, so it is done explicitly here.
  * the same round-half-to-even (``np.rint`` -> ``torch.round``) versus
    round-half-away-from-zero (``np.trunc(x+0.5)`` in q8_0).

Identity is proven, not assumed: ``verification/space/cuda-codec/identity.py``
compares these routines against ``quants.py`` block for block on real blocks cut
from a real artifact, bit for bit, and ``verification/space/cuda-codec.json``
records the result per type.

Public API (all take/return torch tensors on ``device``; bytes are uint8):

    dequantize_q4_k(raw, n) / quantize_q4_k(x)
    dequantize_q5_k(raw, n) / quantize_q5_k(x)
    dequantize_q6_k(raw, n) / quantize_q6_k(x)
    dequantize_q8_0(raw, n) / quantize_q8_0(x)
    dequantize_f16(raw, n)  / quantize_f16(x)
    CODECS  -- {name: (block_bytes, block_els, quantize, dequantize)}
"""
import torch

QK_K = 256
GROUP_MAX_EPS = 1e-15

TORCH_DTYPES = {'float32': torch.float32, 'float64': torch.float64}


def _f32(value, device):
    return torch.tensor(value, dtype=torch.float32, device=device)


def _mul(a, b):
    """An exact float32 product: ``(a*b)`` with ONE rounding, whatever nvcc wants.

    numpy rounds each product separately; nvcc is free to contract ``a*b + c`` into
    a fused multiply-add, which rounds once instead of twice and flips float32 ties.
    ``make_qkx2_quants``'s error test then accepts a different refinement and the
    stored ``the_min`` moves by one ULP — a different byte in the block.

    Computing the product in float64 (exact for two float32 inputs) and rounding back
    to float32 reproduces the IEEE float32 multiply bit for bit, and the conversion
    is a barrier the compiler cannot fuse across.
    """
    return (a.to(torch.float64) * b.to(torch.float64)).to(torch.float32)


def _div(a, b):
    """An exact float32 quotient, for the same reason ``_mul`` exists.

    This torch build's CUDA ``/`` on float32 is not correctly rounded (63/0.0742645
    comes back one ULP low), while numpy's is. Dividing in float64 and rounding once
    reproduces the numpy quotient; the double intermediate is exact for a correctly
    rounded quotient and the conversion stops any fast-math rewrite.
    """
    if not torch.is_tensor(a):
        a = torch.as_tensor(float(a), dtype=torch.float32, device=b.device)
    if not torch.is_tensor(b):
        b = torch.as_tensor(float(b), dtype=torch.float32, device=a.device)
    return (a.to(torch.float64) / b.to(torch.float64)).to(torch.float32)


def _fold_last(a, init):
    """Left-fold over the last axis, in element order, float32 at every step.

    Mirrors ``quants._fold_last``: a running scalar-order sum, because C's
    ``for i: sum += a[i]`` and a tree reduction disagree in the last bits and
    the optimiser's ``cur < best_err`` test then picks a different scale.
    """
    acc = init
    for i in range(a.shape[-1]):
        acc = acc + a[..., i:i + 1]
    return acc


# ---------------------------------------------------------------- scale packing

def _kpack_scales(ls, lm):
    """Mirror of ``quants._kpack_scales``; int64 in, int64 0..255 out."""
    out = torch.zeros(ls.shape[0], 12, dtype=torch.int64, device=ls.device)
    out[:, 0:4] = ls[:, 0:4]
    out[:, 4:8] = lm[:, 0:4]
    out[:, 8:12] = (ls[:, 4:8] & 0xF) | ((lm[:, 4:8] & 0xF) << 4)
    out[:, 0:4] = out[:, 0:4] | ((ls[:, 4:8] >> 4) << 6)
    out[:, 4:8] = out[:, 4:8] | ((lm[:, 4:8] >> 4) << 6)
    return out


def _kunpack_scales(scales):
    """Mirror of ``quants._kunpack_scales``; returns (sc, m) as float32.

    The reference casts the unpacked ints to float32 before multiplying, so the
    products stay float32 rather than promoting the divisor to float64.
    """
    s = scales.to(torch.int64)
    sc = torch.empty(s.shape[0], 8, dtype=torch.int64, device=s.device)
    m = torch.empty_like(sc)
    sc[:, 0:4] = s[:, 0:4] & 63
    m[:, 0:4] = s[:, 4:8] & 63
    sc[:, 4:8] = (s[:, 8:12] & 0xF) | ((s[:, 0:4] >> 6) << 4)
    m[:, 4:8] = (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)
    return sc.to(torch.float32), m.to(torch.float32)


def _fp16_bits(values):
    """float32 -> the uint16 bit pattern of its float16 rounding (as int64)."""
    half = values.to(torch.float16)
    return half.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF


def _bits_fp16(lo, hi):
    """Two byte columns -> the float32 value their little-endian float16 decodes to."""
    bits = (lo.to(torch.int64) & 0xFF) | ((hi.to(torch.int64) & 0xFF) << 8)
    # int64 -> int16 keeps the low 16 bits (C cast); view(float16) is a bitcast.
    return bits.to(torch.int16).contiguous().view(torch.float16).to(torch.float32)


def _int8_values(byte_columns):
    """Byte columns 0..255 -> the signed value their int8 reinterpretation holds.

    A ``view(torch.int8)`` is NOT this: it reinterprets the last dimension at half
    width, so a [nb, 32] int16 tensor views to [nb, 64] int8 with the zero high
    bytes interleaved. The wrap arithmetic is exact and keeps the shape.
    """
    return (((byte_columns.to(torch.int64) + 128) & 0xFF) - 128).to(torch.float32)


# ------------------------------------------------------------------- the search

def _make_qkx2(x, nmax, rmin, rdelta, nstep, use_mad=False, weights='av'):
    """Mirror of ``quants._make_qkx2`` (ggml ``make_qkx2_quants``).

    x: [nb, 8, 32] float32 -> scale [nb,8], the_min [nb,8], L uint8 [nb,8,32].
    """
    x = x.to(torch.float32)
    n = x.shape[-1]
    device = x.device
    zero = torch.zeros_like(x[..., :1])
    w = torch.abs(x)
    if weights == 'av':
        av_x = torch.sqrt(_div(_fold_last(x * x, zero), n))
        w = av_x + w

    mn = x[..., :1].clone()
    mx_ = x[..., :1].clone()
    sw = w[..., :1].clone()
    wx = w[..., 0:1] * x[..., 0:1]
    for i in range(1, n):
        xi, wi = x[..., i:i + 1], w[..., i:i + 1]
        mn = torch.minimum(mn, xi)
        mx_ = torch.maximum(mx_, xi)
        sw = sw + wi
        wx = wx + wi * xi
    mn = torch.where(mn > 0, torch.zeros_like(mn), mn)
    flat = mx_ == mn
    span = torch.where(flat, torch.ones_like(mx_), mx_ - mn)
    iscale = _div(_f32(float(nmax), device), span)
    scale = _div(1.0, iscale)

    def _Ls(iscale_):
        q = torch.round(iscale_ * (x - mn))
        q = torch.where(torch.isfinite(q), q, torch.zeros_like(q))
        return torch.clamp(q, 0.0, float(nmax))

    L = _Ls(iscale)
    best_L = L
    best_scale = scale

    def _err(s_, l_, m_):
        diff = _mul(s_, l_) + m_ - x
        return _fold_last(w * (torch.abs(diff) if use_mad else diff * diff), zero.clone())

    best_err = _err(scale, L, mn)
    for step in range(nstep + 1):
        span = mx_ - mn  # the *running* min: it drifts after an accepted refinement
        num = _f32(rmin, device) + _f32(rdelta, device) * _f32(float(step), device)
        num = num + _f32(float(nmax), device)
        iscale = _div(num, span)
        Laf = _Ls(iscale)
        sl = _fold_last(w * Laf, zero.clone())
        sl2 = _fold_last(w * Laf * Laf, zero.clone())
        sxl = _fold_last(w * Laf * x, zero.clone())
        D = _mul(sw, sl2) - _mul(sl, sl)
        safeD = torch.where(D > 0, D, torch.ones_like(D))
        this_scale = _div(_mul(sw, sxl) - _mul(sl, wx), safeD)
        this_min = _div(_mul(sl2, wx) - _mul(sl, sxl), safeD)
        pos = this_min > 0
        this_scale = torch.where(pos, _div(sxl, torch.where(sl2 != 0, sl2, torch.ones_like(sl2))),
                                 this_scale)
        this_min = torch.where(pos, torch.zeros_like(this_min), this_min)
        cur = _err(this_scale, Laf, this_min)
        good = (D > 0) & (cur < best_err)
        best_L = torch.where(good, Laf, best_L)
        best_scale = torch.where(good, this_scale, best_scale)
        mn = torch.where(good, this_min, mn)
        best_err = torch.where(good, cur, best_err)
    best_L = torch.where(flat, torch.zeros_like(best_L), best_L)
    best_scale = torch.where(flat, torch.zeros_like(best_scale), best_scale)
    return (best_scale.squeeze(-1), (-mn).squeeze(-1), best_L.to(torch.uint8))


def _make_qx_quants(x, nmax, rmse_type=1):
    """Mirror of ``quants._make_qx_quants`` (ggml ``make_qx_quants``)."""
    device = x.device
    ax = torch.abs(x)
    idx = torch.argmax(ax, dim=-1, keepdim=True)
    amax = torch.gather(ax, -1, idx)
    maxv = torch.gather(x, -1, idx)
    zero = amax < _f32(GROUP_MAX_EPS, device)
    maxv = torch.where(zero, _f32(1.0, device), maxv)
    iscale = _div(-_f32(float(nmax), device), maxv)
    q = torch.clamp(torch.round(iscale * x), -float(nmax), float(nmax - 1)).to(torch.float32)
    L = (q + float(nmax)).to(torch.int64)
    w = (x * x) if rmse_type == 1 else torch.ones_like(x)
    zero1 = torch.zeros_like(ax[:, :1])
    lx = _fold_last(w * x * q, zero1.clone())
    l2 = _fold_last(w * q * q, zero1.clone())
    l2nz = l2 != 0
    scale = torch.where(l2nz, _div(lx, torch.where(l2nz, l2, torch.ones_like(l2))),
                        torch.zeros_like(l2))
    best = scale * lx
    for is_ in range(-9, 10):
        if is_ == 0:
            continue
        iscale = _div(-(_f32(float(nmax), device) + _f32(0.1, device) * _f32(float(is_), device)), maxv)
        qa = torch.clamp(torch.round(iscale * x), -float(nmax), float(nmax - 1)).to(torch.float32)
        La = (qa + float(nmax)).to(torch.int64)
        lx2 = _fold_last(w * x * qa, zero1.clone())
        l22 = _fold_last(w * qa * qa, zero1.clone())
        good = (l22 > 0) & (lx2 * lx2 > best * l22)
        L = torch.where(good, La, L)
        l22nz = l22 != 0
        scale = torch.where(good, _div(lx2, torch.where(l22nz, l22, torch.ones_like(l22))), scale)
        best = torch.where(good, scale * lx2, best)
    scale = torch.where(zero, torch.zeros_like(scale), scale)
    L = torch.where(zero, torch.zeros_like(L), L)
    return scale.squeeze(-1), L.to(torch.int8)


# ------------------------------------------------------------------------ q4_K

def quantize_q4_k(x):
    """Mirror of ``quants.quantize_q4_k``; x [n] float32 -> uint8 [nb*144]."""
    x = x.to(torch.float32)
    n = x.numel()
    nb = n // QK_K
    blocks = x.reshape(nb, QK_K)
    scales, mins, L = _make_qkx2(blocks.reshape(nb, 8, 32), 15, -1.0, 0.1, 20)
    max_scale = torch.where(scales > 0, scales, torch.zeros_like(scales)).max(dim=-1).values
    max_min = torch.where(mins > 0, mins, torch.zeros_like(mins)).max(dim=-1).values
    msp = torch.where(max_scale > 0, max_scale, torch.ones_like(max_scale))
    mmp = torch.where(max_min > 0, max_min, torch.ones_like(max_min))
    inv_scale = torch.where(max_scale > 0, _div(63.0, msp), torch.zeros_like(max_scale))
    inv_min = torch.where(max_min > 0, _div(63.0, mmp), torch.zeros_like(max_min))
    ls = torch.clamp(torch.round(inv_scale[:, None] * scales), max=63.0).to(torch.int64)
    lm = torch.clamp(torch.round(inv_min[:, None] * mins), max=63.0).to(torch.int64)
    packed = _kpack_scales(ls, lm)
    d = _div(max_scale, 63.0)
    dmin = _div(max_min, 63.0)
    # C requantizes from the stored f16-rounded scales, not the float32 ones.
    d = d.to(torch.float16).to(torch.float32)
    dmin = dmin.to(torch.float16).to(torch.float32)
    sc, m = _kunpack_scales(packed)
    dsub = (d[:, None] * sc)[:, :, None]
    dminsub = (dmin[:, None] * m)[:, :, None]
    Lf = L.to(torch.int64).reshape(nb, 8, 32)
    nonzero = dsub > 0
    q = torch.clamp(torch.round(_div(blocks.reshape(nb, 8, 32) + dminsub,
                                     torch.where(nonzero, dsub, torch.ones_like(dsub)))),
                    0.0, 15.0).to(torch.int64)
    Lf = torch.where(nonzero, q, Lf)
    qs = torch.empty(nb, 128, dtype=torch.int64, device=x.device)
    for p in range(4):
        qs[:, 32 * p:32 * p + 32] = Lf[:, 2 * p] | (Lf[:, 2 * p + 1] << 4)
    out = torch.empty(nb, 144, dtype=torch.int64, device=x.device)
    dbits = _fp16_bits(d)
    out[:, 0] = dbits & 0xFF
    out[:, 1] = dbits >> 8
    mnbits = _fp16_bits(dmin)
    out[:, 2] = mnbits & 0xFF
    out[:, 3] = mnbits >> 8
    out[:, 4:16] = packed
    out[:, 16:144] = qs
    return out.to(torch.uint8).reshape(-1)


def dequantize_q4_k(raw, n):
    """Mirror of ``quants.dequantize_q4_k``; raw uint8 [nb*144] -> float32 [n]."""
    flat = raw.to(torch.int64).reshape(-1)
    nb = flat.numel() // 144
    b = flat.reshape(nb, 144)
    d = _bits_fp16(b[:, 0], b[:, 1])
    dmin = _bits_fp16(b[:, 2], b[:, 3])
    sc, m = _kunpack_scales(b[:, 4:16])
    qs = b[:, 16:144]
    # numpy computes (float32 * float32) then multiplies by the uint64 quant, which
    # promotes THAT product to float64; the min term stays float32 and is widened
    # exactly. Mirrored with an explicit float64 stage so the rounding matches.
    dsc = (d[:, None] * sc)                        # [nb,8] float32
    dm = (dmin[:, None] * m)                       # [nb,8] float32
    y = torch.empty(nb, QK_K, dtype=torch.float32, device=raw.device)
    for p in range(4):
        lo = qs[:, 32 * p:32 * p + 32] & 0xF
        hi = qs[:, 32 * p:32 * p + 32] >> 4
        t1 = (dsc[:, 2 * p][:, None].double() * lo.double())
        t2 = (dsc[:, 2 * p + 1][:, None].double() * hi.double())
        y[:, 64 * p:64 * p + 32] = (t1 - dm[:, 2 * p][:, None].double()).to(torch.float32)
        y[:, 64 * p + 32:64 * p + 64] = (t2 - dm[:, 2 * p + 1][:, None].double()).to(torch.float32)
    return y.reshape(-1)[:n]


# ------------------------------------------------------------------------ q5_K

def quantize_q5_k(x):
    """Mirror of ``quants.quantize_q5_k``; x [n] float32 -> uint8 [nb*176]."""
    x = x.to(torch.float32)
    n = x.numel()
    nb = n // QK_K
    blocks = x.reshape(nb, QK_K)
    scales, mins, L = _make_qkx2(blocks.reshape(nb, 8, 32), 31, -0.5, 0.1, 15)
    max_scale = torch.where(scales > 0, scales, torch.zeros_like(scales)).max(dim=-1).values
    max_min = torch.where(mins > 0, mins, torch.zeros_like(mins)).max(dim=-1).values
    msp = torch.where(max_scale > 0, max_scale, torch.ones_like(max_scale))
    mmp = torch.where(max_min > 0, max_min, torch.ones_like(max_min))
    inv_scale = torch.where(max_scale > 0, _div(63.0, msp), torch.zeros_like(max_scale))
    inv_min = torch.where(max_min > 0, _div(63.0, mmp), torch.zeros_like(max_min))
    ls = torch.clamp(torch.round(inv_scale[:, None] * scales), max=63.0).to(torch.int64)
    lm = torch.clamp(torch.round(inv_min[:, None] * mins), max=63.0).to(torch.int64)
    packed = _kpack_scales(ls, lm)
    d = _div(max_scale, 63.0)
    dmin = _div(max_min, 63.0)
    d = d.to(torch.float16).to(torch.float32)
    dmin = dmin.to(torch.float16).to(torch.float32)
    sc, m = _kunpack_scales(packed)
    dsub = (d[:, None] * sc)[:, :, None]
    dminsub = (dmin[:, None] * m)[:, :, None]
    Lf = L.to(torch.int64).reshape(nb, 8, 32)
    nonzero = dsub > 0
    q = torch.clamp(torch.round(_div(blocks.reshape(nb, 8, 32) + dminsub,
                                     torch.where(nonzero, dsub, torch.ones_like(dsub)))),
                    0.0, 31.0).to(torch.int64)
    Lf = torch.where(nonzero, q, Lf)
    ql = torch.empty(nb, 128, dtype=torch.int64, device=x.device)
    qh = torch.zeros(nb, 32, dtype=torch.int64, device=x.device)
    for p in range(4):
        l1 = Lf[:, 2 * p]
        l2 = Lf[:, 2 * p + 1]
        ql[:, 32 * p:32 * p + 32] = (l1 & 0xF) | ((l2 & 0xF) << 4)
        qh = qh | ((l1 >> 4).to(torch.int64) << (2 * p)) | ((l2 >> 4).to(torch.int64) << (2 * p + 1))
    out = torch.empty(nb, 176, dtype=torch.int64, device=x.device)
    dbits = _fp16_bits(d)
    out[:, 0] = dbits & 0xFF
    out[:, 1] = dbits >> 8
    mnbits = _fp16_bits(dmin)
    out[:, 2] = mnbits & 0xFF
    out[:, 3] = mnbits >> 8
    out[:, 4:16] = packed
    out[:, 16:48] = qh
    out[:, 48:176] = ql
    return out.to(torch.uint8).reshape(-1)


def dequantize_q5_k(raw, n):
    """Mirror of ``quants.dequantize_q5_k``; raw uint8 [nb*176] -> float32 [n]."""
    flat = raw.to(torch.int64).reshape(-1)
    nb = flat.numel() // 176
    b = flat.reshape(nb, 176)
    d = _bits_fp16(b[:, 0], b[:, 1])
    dmin = _bits_fp16(b[:, 2], b[:, 3])
    sc, m = _kunpack_scales(b[:, 4:16])
    qh = b[:, 16:48]
    ql = b[:, 48:176]
    dsc = (d[:, None] * sc)
    dm = (dmin[:, None] * m)
    y = torch.empty(nb, QK_K, dtype=torch.float32, device=raw.device)
    for p in range(4):
        lo = ql[:, 32 * p:32 * p + 32] & 0xF
        hi = ql[:, 32 * p:32 * p + 32] >> 4
        bit1 = (qh >> (2 * p)) & 1
        bit2 = (qh >> (2 * p + 1)) & 1
        t1 = dsc[:, 2 * p][:, None].double() * (lo + bit1 * 16).double()
        t2 = dsc[:, 2 * p + 1][:, None].double() * (hi + bit2 * 16).double()
        y[:, 64 * p:64 * p + 32] = (t1 - dm[:, 2 * p][:, None].double()).to(torch.float32)
        y[:, 64 * p + 32:64 * p + 64] = (t2 - dm[:, 2 * p + 1][:, None].double()).to(torch.float32)
    return y.reshape(-1)[:n]


# ------------------------------------------------------------------------ q6_K

def quantize_q6_k(x):
    """Mirror of ``quants.quantize_q6_k``; x [n] float32 -> uint8 [nb*210]."""
    x = x.to(torch.float32)
    n = x.numel()
    nb = n // QK_K
    blocks = x.reshape(nb, QK_K).reshape(nb, 16, 16)
    scales16, Lq = _make_qx_quants(blocks.reshape(-1, 16), 32, rmse_type=1)
    scales16 = scales16.reshape(nb, 16).to(torch.float32)
    max_abs = torch.abs(scales16).max(dim=-1).values
    arg = torch.argmax(torch.abs(scales16), dim=-1)
    max_scale = scales16[torch.arange(nb, device=x.device), arg]
    zero = max_abs < _f32(GROUP_MAX_EPS, x.device)
    # numpy keeps these as [nb, 1] (zero[:, None]); the trailing axis is the
    # broadcast against scales16's 16 subgroups.
    safe_scale = torch.where(zero, torch.ones_like(max_scale), max_scale)[:, None]
    iscale = torch.where(zero[:, None], torch.zeros_like(safe_scale),
                         _div(-128.0, safe_scale))
    d = torch.where(zero[:, None], torch.zeros_like(iscale),
                    torch.where(iscale != 0, _div(1.0, torch.where(iscale != 0, iscale,
                                                                   torch.ones_like(iscale))),
                                torch.zeros_like(iscale)))
    sbyte = torch.where(zero[:, None], torch.zeros_like(iscale),
                        torch.clamp(torch.round(iscale * scales16), max=127.0)).to(torch.int8)
    d = d.to(torch.float16).to(torch.float32)
    dsub = d.reshape(-1, 1, 1) * sbyte.to(torch.float32)[:, :, None]
    blocks3 = blocks.to(torch.float32)
    nonzero = dsub != 0
    q = torch.clamp(torch.round(_div(blocks3, torch.where(nonzero, dsub,
                                                           torch.ones_like(dsub)))),
                    -32.0, 31.0) + 32.0
    Lf = torch.where(nonzero, q.to(torch.int64), Lq.to(torch.int64).reshape(nb, 16, 16))
    Lf = Lf.reshape(nb, QK_K)
    ql = torch.empty(nb, 128, dtype=torch.int64, device=x.device)
    qh = torch.empty(nb, 64, dtype=torch.int64, device=x.device)
    for half in range(2):
        base = half * 128
        l0 = Lf[:, base + 0:base + 32]
        l1 = Lf[:, base + 32:base + 64]
        l2 = Lf[:, base + 64:base + 96]
        l3 = Lf[:, base + 96:base + 128]
        ql[:, half * 64:half * 64 + 32] = (l0 & 0xF) | ((l2 & 0xF) << 4)
        ql[:, half * 64 + 32:half * 64 + 64] = (l1 & 0xF) | ((l3 & 0xF) << 4)
        qh[:, half * 32:half * 32 + 32] = ((l0 >> 4) | ((l1 >> 4) << 2)
                                           | ((l2 >> 4) << 4) | ((l3 >> 4) << 6))
    out = torch.empty(nb, 210, dtype=torch.int64, device=x.device)
    out[:, 0:128] = ql
    out[:, 128:192] = qh
    out[:, 192:208] = sbyte.to(torch.int64) & 0xFF
    dbits = _fp16_bits(d.reshape(-1))  # numpy writes d's one value per block
    out[:, 208] = dbits & 0xFF
    out[:, 209] = dbits >> 8
    out[zero, :] = 0
    return out.to(torch.uint8).reshape(-1)


def dequantize_q6_k(raw, n):
    """Mirror of ``quants.dequantize_q6_k``; raw uint8 [nb*210] -> float32 [n]."""
    flat = raw.to(torch.int64).reshape(-1)
    nb = flat.numel() // 210
    b = flat.reshape(nb, 210)
    d = _bits_fp16(b[:, 208], b[:, 209])
    sc = _int8_values(b[:, 192:208])
    ql = b[:, 0:128].reshape(nb, 2, 64)
    qh = b[:, 128:192].reshape(nb, 2, 32)
    sc = sc.reshape(nb, 2, 8)
    lane = torch.arange(32, device=raw.device)
    y = torch.empty(nb, 2, 4, 32, dtype=torch.float32, device=raw.device)
    for half in range(2):
        qh_h = qh[:, half, :]                      # [nb,32]
        ql_lo = ql[:, half, 0:32]
        ql_hi = ql[:, half, 32:64]
        q1 = ((ql_lo & 0xF) | (((qh_h >> 0) & 3) << 4)) - 32
        q2 = ((ql_hi & 0xF) | (((qh_h >> 2) & 3) << 4)) - 32
        q3 = ((ql_lo >> 4) | (((qh_h >> 4) & 3) << 4)) - 32
        q4 = ((ql_hi >> 4) | (((qh_h >> 6) & 3) << 4)) - 32
        groups = lane // 16                      # subblock index within the half
        for j, qj in enumerate((q1, q2, q3, q4)):
            # numpy: d * sc[:, is_] * q1 -> ((f32*f32) * int64) promotes to float64
            scale_col = sc[:, half, :][:, groups + 2 * j]          # [nb,32]
            t = (d[:, None] * scale_col).double() * qj.double()
            y[:, half, j, :] = t.to(torch.float32)
    return y.reshape(-1)[:n]


# ------------------------------------------------------------------------ q8_0

def quantize_q8_0(x):
    """Mirror of ``quants.quantize_q8_0``; x [n] float32 -> uint8 [nb*34]."""
    x = x.to(torch.float32)
    n = x.numel()
    nb = n // 32
    blocks = x.reshape(nb, 32)
    amax = torch.abs(blocks).max(dim=-1).values
    d = _div(amax, 127.0)
    dp = torch.where(d != 0, d, torch.ones_like(d))
    idv = torch.where(d != 0, _div(1.0, dp), torch.zeros_like(d))
    x0 = blocks * idv[:, None]
    # C's roundf is half AWAY from zero; torch.round is half to even, a real difference.
    q = torch.where(x0 >= 0, torch.trunc(x0 + 0.5),
                    -torch.trunc(-x0 + 0.5)).to(torch.int8)
    out = torch.empty(nb, 34, dtype=torch.int64, device=x.device)
    dbits = _fp16_bits(d)
    out[:, 0] = dbits & 0xFF
    out[:, 1] = dbits >> 8
    out[:, 2:34] = q.to(torch.int64) & 0xFF
    return out.to(torch.uint8).reshape(-1)


def dequantize_q8_0(raw, n):
    """Mirror of ``quants.dequantize_q8_0``; raw uint8 [nb*34] -> float32 [n]."""
    flat = raw.to(torch.int64).reshape(-1)
    nb = flat.numel() // 34
    b = flat.reshape(nb, 34)
    d = _bits_fp16(b[:, 0], b[:, 1])
    q = _int8_values(b[:, 2:34])
    return (q * d[:, None]).reshape(-1)[:n]


# ------------------------------------------------------------------------- F16

def quantize_f16(x):
    """Mirror of ``quants.quantize_f16``."""
    x = x.to(torch.float32)
    return x.to(torch.float16).contiguous().view(torch.uint8).reshape(-1)


def dequantize_f16(raw, n):
    """Mirror of ``quants.dequantize_f16``."""
    flat = raw.to(torch.uint8).reshape(-1)
    return flat.contiguous().view(torch.float16).to(torch.float32)[:n]


CODECS = {
    'Q4_K': (144, QK_K, quantize_q4_k, dequantize_q4_k),
    'Q5_K': (176, QK_K, quantize_q5_k, dequantize_q5_k),
    'Q6_K': (210, QK_K, quantize_q6_k, dequantize_q6_k),
    'Q8_0': (34, 32, quantize_q8_0, dequantize_q8_0),
    'F16': (2, 1, quantize_f16, dequantize_f16),
}


def device_for(prefer='cuda'):
    """cuda when this torch build can run it, else cpu (the tests still hold)."""
    if prefer == 'cuda':
        if torch.cuda.is_available():
            return torch.device('cuda')
        raise RuntimeError('cuda requested but this torch build has no CUDA device')
    return torch.device(prefer)


# ------------------------------------------------------- numpy-facing adapters
#
# The writer and the read-back measurement are numpy code; only the codec moves to
# the GPU. These adapters take and return numpy arrays so a caller switches codecs
# by naming a device, not by rewriting its own loops, and so the bytes it gets back
# are the bytes `quants.py` would have produced (proven by identity.py).

def _type_key(type_name):
    key = str(type_name).upper()
    if key not in CODECS:
        raise KeyError(f'{type_name!r} has no CUDA codec; the numpy path is the fallback')
    return key


def _uint8_tensor(raw, device):
    import numpy as np
    data = np.asarray(raw, dtype=np.uint8).reshape(-1)
    if not data.flags.c_contiguous or not data.flags.writeable:
        data = np.ascontiguousarray(data).copy()
    return torch.from_numpy(data).to(device)


def decode_numpy(raw, type_name, n, device='cuda'):
    """numpy uint8 blocks -> numpy float32 values, through the torch dequantizer."""
    key = _type_key(type_name)
    return CODECS[key][3](_uint8_tensor(raw, device), int(n)).float().cpu().numpy()


def encode_numpy(values, type_name, device='cuda'):
    """numpy float32 values -> numpy uint8 blocks, through the torch quantizer."""
    import numpy as np
    key = _type_key(type_name)
    data = np.ascontiguousarray(np.asarray(values, dtype=np.float32).reshape(-1))
    out = CODECS[key][2](torch.from_numpy(data).to(device))
    return out.cpu().numpy()


def reencode_numpy(values, type_name, n, device='cuda'):
    """Encode then decode the same window: what ``preview_edit`` measures."""
    return decode_numpy(encode_numpy(values, type_name, device), type_name, n, device)


def available():
    return bool(torch.cuda.is_available())

