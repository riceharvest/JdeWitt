# SPDX-License-Identifier: AGPL-3.0-or-later
"""Quant-aware rounding for edited tensors: error diffusion on the codec's own grid.

Every writer here re-encodes an edited tensor with the codec's reference quantizer,
which rounds each element to the nearest grid point on its own. A delta smaller than
half a grid step then lands on the same code it started on and the edit is gone (the
0.5-space demo needed F16 because Q8_0 missed the cosine floor). ``--round-error-diffuse``
keeps the codec's block structure, its scale/min bytes and every offset, and only
changes WHICH neighbouring code an element rounds to: the rounding error of each
element is carried into the next element of the same row, so a sub-step delta
survives as a local density of one-step moves instead of rounding to nothing.

What the variant is, exactly (one sentence each, so it can be audited):

* **Grid.** The block's scales/mins are taken from the codec's ordinary encode of the
  edited block (the same bytes the default path ships), and only the integer codes
  are re-chosen. ``value = a*q + b`` per element, ``a``/``b`` read from those bytes.
* **Scan.** Per row (the tensor's last logical dimension), first-order error feedback:
  ``x'_j = x_j + carry``, ``q_j = round((x'_j - b_j)/a_j)`` clipped to the code range,
  ``carry = clip(x'_j - (a_j q_j + b_j), +-0.5|a_j|)``. This is Floyd-Steinberg
  restricted to its right-hand neighbour (weight 1.0). Odd rows run right-to-left
  (serpentine), so no spatial drift accumulates in one direction. Rows are mutually
  independent, which is also what lets the scan vectorise across rows.
* **Why along the row.** ``y = W x`` sums over the row, so an error that is
  cancelled along the row is cancelled in the quantity the model computes.
* **What it costs.** Nearest rounding minimises the per-element error, so shaping the
  error can never lower the total L2 error energy; it moves error to high spatial
  frequency along the scan. It wins when the intended delta is below about one grid
  step (the dead zone, where nearest rounding returns zero) and loses when the delta
  is many steps wide. ``ROUNDING.md`` carries the measured crossover; the per-tensor
  report always shows both roundings so the choice is never made blind.
* **Guard.** After diffusion every element's deviation from the UNQUANTIZED edited
  value is measured in that element's own grid steps. If any element exceeds
  ``max_dev_steps`` (default 1.0 -- the theoretical bound of 0.5 carry + 0.5
  rounding) AND is also worse than plain rounding left it, the writer refuses with
  ``ROUND_DEVIATION`` before a byte moves. An element the codec already saturated
  under plain rounding is judged against that plain deviation, so a clipped
  outlier cannot make a healthy tensor refuse, and diffusion cannot make it worse.

``--keep-block-scale`` (mutually exclusive with the above) is the separable half of that:
each block keeps its ORIGINAL scale/min bytes and its edited values are rounded to nearest on
that grid, with no error feedback. The original weights are then exactly on the grid, so the
re-rounding noise the default refit adds to every block whose scale moves is gone. A block is
refit -- shipped as the codec's ordinary encode of that block, never clipped -- when the edited
values do not fit its original grid (a zero scale, or a value more than half a step outside the
code range). It needs the tensor's own bytes, so it applies when the edited tensor is
re-encoded at its own type; across a type change there are no original bytes and the report says
``applied: false``.

Supported codecs are the uniform affine ones: Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K,
Q5_K, Q6_K. Everything else (F16/BF16/F32, Q2_K/Q3_K, IQ*) has no uniform grid to
diffuse over; the report says ``applied: false`` and the ordinary encode is used --
never silently pretending diffusion ran.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

NEAREST = 'nearest'
DIFFUSE = 'error-diffuse'
KEEP_SCALE = 'keep-block-scale'
DEFAULT_MAX_DEV_STEPS = 1.0
CARRY_CLAMP_STEPS = 0.5
CARRY_GAIN = 1.0
GUARD_TOLERANCE = 1e-3          # of a step: float32 slack, not a looser bound
TILE_ELEMENTS = 1 << 22         # row-aligned working tile, ~4M elements

SCAN_DESCRIPTION = ('row-serpentine 1-D error feedback (Floyd-Steinberg restricted to the '
                    'right neighbour, weight 1.0), carry clamped to +-0.5 grid step, codes '
                    're-chosen on the codec\'s own scale/min bytes')

KEEP_DESCRIPTION = ('nearest rounding on each block\'s ORIGINAL scale/min bytes; a block whose edited '
                    'values do not fit that grid is shipped as the codec\'s ordinary encode')


@dataclass(frozen=True)
class RoundingPolicy:
    """How an edited tensor is rounded onto the codec's grid. Default = nearest, unchanged."""

    mode: str = NEAREST
    max_dev_steps: float = DEFAULT_MAX_DEV_STEPS

    def __post_init__(self):
        if self.mode not in (NEAREST, DIFFUSE, KEEP_SCALE):
            raise ValueError(f'rounding mode must be {NEAREST!r}, {DIFFUSE!r} or {KEEP_SCALE!r}, '
                             f'not {self.mode!r}')
        if not (float(self.max_dev_steps) > 0.0) or not math.isfinite(float(self.max_dev_steps)):
            raise ValueError(f'--round-max-dev must be a positive number of grid steps, '
                             f'got {self.max_dev_steps!r}')

    @property
    def active(self):
        return self.mode != NEAREST

    @property
    def diffuses(self):
        return self.mode == DIFFUSE

    @property
    def flag_name(self):
        return {DIFFUSE: '--round-error-diffuse', KEEP_SCALE: '--keep-block-scale'}.get(self.mode)

    def to_json(self, compact=False):
        """The policy as a report block; ``compact`` is the short form an artifact carries."""
        if not self.active:
            return {'mode': NEAREST}
        if self.mode == KEEP_SCALE:
            block = {'mode': KEEP_SCALE}
            if not compact:
                block['rule'] = KEEP_DESCRIPTION
            return block
        block = {'mode': DIFFUSE, 'max_dev_steps': float(self.max_dev_steps)}
        if not compact:
            block['scan'] = SCAN_DESCRIPTION
        return block

    def flags(self):
        """The CLI flags that reproduce this policy (empty for the default)."""
        if not self.active:
            return []
        if self.mode == KEEP_SCALE:
            return ['--keep-block-scale']
        flags = ['--round-error-diffuse']
        if float(self.max_dev_steps) != DEFAULT_MAX_DEV_STEPS:
            flags += ['--round-max-dev', repr(float(self.max_dev_steps))]
        return flags


def policy_from_args(args):
    """The :class:`RoundingPolicy` an argparse namespace asks for, or None for the default."""
    diffuse = bool(getattr(args, 'round_error_diffuse', False))
    keep = bool(getattr(args, 'keep_block_scale', False))
    if diffuse and keep:
        raise ValueError('--round-error-diffuse and --keep-block-scale are alternatives: one '
                         'diffuses the rounding error, the other keeps the original scale bytes '
                         'and rounds to nearest; pick one')
    if keep:
        if getattr(args, 'round_max_dev', None) is not None:
            raise ValueError('--round-max-dev bounds the error-diffusion rounding; '
                             '--keep-block-scale has no diffusion to bound')
        return RoundingPolicy(KEEP_SCALE)
    if not diffuse:
        if getattr(args, 'round_max_dev', None) is not None:
            raise ValueError('--round-max-dev bounds the error-diffusion rounding and means '
                             'nothing without --round-error-diffuse')
        return None
    max_dev = getattr(args, 'round_max_dev', None)
    return RoundingPolicy(DIFFUSE, DEFAULT_MAX_DEV_STEPS if max_dev is None else float(max_dev))


def active(policy):
    return policy is not None and policy.active


# --------------------------------------------------------------------------- layouts

class _Layout:
    """Where each element's integer code lives in a codec block, and its affine grid.

    ``parts`` is a list of ``(byte, bitpos, nbits, shift)`` arrays of length ``els``: the
    code of element ``e`` is ``sum(((byte[e] >> bitpos[e]) & mask) << shift[e])`` over
    parts. ``grid(blocks)`` returns per-element ``(a, b)`` with ``value = a*q + b``.
    """

    def __init__(self, name, block_bytes, els, parts, grid, qmin, qmax, signed=False):
        self.name, self.block_bytes, self.els = name, block_bytes, els
        self.parts = [tuple(np.asarray(x, dtype=np.int64) for x in part) for part in parts]
        self.grid, self.qmin, self.qmax, self.signed = grid, qmin, qmax, signed

    def unpack(self, blocks):
        bt = np.ascontiguousarray(blocks.T)                       # (bs, nb): contiguous rows
        q = np.zeros((blocks.shape[0], self.els), dtype=np.int32)
        for byte, bitpos, nbits, shift in self.parts:
            vals = bt[byte].astype(np.int32)                       # (els, nb)
            q |= (((vals >> bitpos[:, None]) & ((1 << nbits[:, None]) - 1))
                  << shift[:, None]).T
        if self.signed:
            q = np.where(q >= 128, q - 256, q).astype(np.int32)
        return q

    def scale_bytes(self, blocks):
        """The blocks with every code bit zeroed: exactly the scale/min/header bytes."""
        return self.pack(blocks, np.zeros((blocks.shape[0], self.els), dtype=np.int32))

    def pack(self, blocks, q):
        bt = np.ascontiguousarray(blocks.T).copy()
        qt = np.asarray(q, dtype=np.int32)
        if self.signed:
            qt = qt & 0xFF
        qt = np.ascontiguousarray(qt.T)                            # (els, nb)
        for byte, bitpos, nbits, shift in self.parts:
            for e in range(self.els):
                width_mask = (1 << int(nbits[e])) - 1
                mask = width_mask << int(bitpos[e])
                piece = ((qt[e] >> int(shift[e])) & width_mask) << int(bitpos[e])
                col = bt[int(byte[e])].astype(np.int32)
                bt[int(byte[e])] = ((col & ~mask & 0xFF) | piece).astype(np.uint8)
        return np.ascontiguousarray(bt.T)


def _f16(blocks, lo):
    return np.ascontiguousarray(blocks[:, lo:lo + 2]).view(np.float16).astype(np.float32).reshape(-1)


def _nibble_parts(els, first_byte, high_after=16):
    """32-element block whose element e<16 is the low nibble of byte e, e>=16 the high one."""
    e = np.arange(els)
    return (first_byte + e % high_after, 4 * (e // high_after), np.full(els, 4), np.zeros(els))


def _q8_0():
    e = np.arange(32)

    def grid(blocks):
        d = _f16(blocks, 0)[:, None]
        return np.broadcast_to(d, (blocks.shape[0], 32)), np.zeros((blocks.shape[0], 32), np.float32)
    return _Layout('Q8_0', 34, 32, [(2 + e, np.zeros(32), np.full(32, 8), np.zeros(32))],
                   grid, -127, 127, signed=True)


def _q4_0():
    def grid(blocks):
        d = _f16(blocks, 0)[:, None]
        return np.broadcast_to(d, (blocks.shape[0], 32)), np.broadcast_to(-8.0 * d, (blocks.shape[0], 32))
    return _Layout('Q4_0', 18, 32, [_nibble_parts(32, 2)], grid, 0, 15)


def _q4_1():
    def grid(blocks):
        d, m = _f16(blocks, 0)[:, None], _f16(blocks, 2)[:, None]
        return (np.broadcast_to(d, (blocks.shape[0], 32)), np.broadcast_to(m, (blocks.shape[0], 32)))
    return _Layout('Q4_1', 20, 32, [_nibble_parts(32, 4)], grid, 0, 15)


def _qh_part(first_byte):
    e = np.arange(32)
    return (first_byte + e // 8, e % 8, np.ones(32), np.full(32, 4))


def _q5_0():
    def grid(blocks):
        d = _f16(blocks, 0)[:, None]
        return np.broadcast_to(d, (blocks.shape[0], 32)), np.broadcast_to(-16.0 * d, (blocks.shape[0], 32))
    return _Layout('Q5_0', 22, 32, [_nibble_parts(32, 6), _qh_part(2)], grid, 0, 31)


def _q5_1():
    def grid(blocks):
        d, m = _f16(blocks, 0)[:, None], _f16(blocks, 2)[:, None]
        return (np.broadcast_to(d, (blocks.shape[0], 32)), np.broadcast_to(m, (blocks.shape[0], 32)))
    return _Layout('Q5_1', 24, 32, [_nibble_parts(32, 8), _qh_part(4)], grid, 0, 31)


def _k_scale_grid(blocks):
    """Q4_K/Q5_K per-element (a, b): a = d*sc[e//32], b = -dmin*m[e//32]."""
    from .quants import _kunpack_scales

    d, dmin = _f16(blocks, 0)[:, None], _f16(blocks, 2)[:, None]
    sc, m = _kunpack_scales(blocks[:, 4:16])
    sub = np.arange(256) // 32
    return (d * sc)[:, sub], (-dmin * m)[:, sub]


def _kquant_low_parts(first_byte):
    e = np.arange(256)
    p, lane, hi = e // 64, e % 32, (e // 32) % 2
    return (first_byte + 32 * p + lane, 4 * hi, np.full(256, 4), np.zeros(256))


def _q4_k():
    return _Layout('Q4_K', 144, 256, [_kquant_low_parts(16)], _k_scale_grid, 0, 15)


def _q5_k():
    e = np.arange(256)
    p, lane, hi = e // 64, e % 32, (e // 32) % 2
    high_bit = (16 + lane, 2 * p + hi, np.ones(256), np.full(256, 4))
    return _Layout('Q5_K', 176, 256, [_kquant_low_parts(48), high_bit], _k_scale_grid, 0, 31)


def _q6_k():
    e = np.arange(256)
    half, rest = e // 128, e % 128
    k, lane = rest // 32, rest % 32
    low = (64 * half + lane + 32 * (k % 2), 4 * (k // 2), np.full(256, 4), np.zeros(256))
    high = (128 + 32 * half + lane, 2 * k, np.full(256, 2), np.full(256, 4))
    scale_index = 8 * half + lane // 16 + 2 * k

    def grid(blocks):
        d = _f16(blocks, 208)[:, None]
        sc = np.ascontiguousarray(blocks[:, 192:208]).view(np.int8).astype(np.float32)
        a = d * sc[:, scale_index]
        return a, -32.0 * a
    return _Layout('Q6_K', 210, 256, [low, high], grid, 0, 63)


_BUILDERS = {'Q8_0': _q8_0, 'Q4_0': _q4_0, 'Q4_1': _q4_1, 'Q5_0': _q5_0, 'Q5_1': _q5_1,
             'Q4_K': _q4_k, 'Q5_K': _q5_k, 'Q6_K': _q6_k}
_LAYOUTS = {}


def supported(codec_name):
    return str(codec_name).upper() in _BUILDERS


def layout(codec_name):
    name = str(codec_name).upper()
    if name not in _BUILDERS:
        raise KeyError(name)
    if name not in _LAYOUTS:
        _LAYOUTS[name] = _BUILDERS[name]()
    return _LAYOUTS[name]


# --------------------------------------------------------------------------- the scan

def _diffuse_codes(x, a, b, qmin, qmax, plain_q, odd_first_row_parity, clamp=CARRY_CLAMP_STEPS):
    """Choose codes for ``x`` (rows, L) on the grid ``a*q + b``; rows are independent.

    Rows whose global index is odd run right-to-left. Elements with a == 0 (a block the
    codec zeroed) keep the plain code and reset the carry: there is no grid to land on.
    """
    rows, length = x.shape
    flip = (np.arange(rows) + odd_first_row_parity) % 2 == 1
    xs, as_, bs, ps = x.copy(), a.copy(), b.copy(), plain_q.copy()
    for arr in (xs, as_, bs, ps):
        arr[flip] = arr[flip][:, ::-1]
    xt, at, bt = (np.ascontiguousarray(v.T) for v in (xs, as_, bs))     # (L, rows)
    out = np.empty((length, rows), dtype=np.int32)
    carry = np.zeros(rows, dtype=np.float32)
    clamp = np.float32(clamp)
    for j in range(length):
        aj, bj = at[j], bt[j]
        live = aj != 0
        inv = np.where(live, np.float32(1.0) / np.where(live, aj, np.float32(1.0)), np.float32(0.0))
        limit = clamp * np.abs(aj)
        # The carry is clipped to THIS element's step before it is used, so a carry that
        # crosses a scale boundary (a coarse sub-block into a fine one) can still move an
        # element by at most 0.5 step of its own grid, and the guard's 1.0-step bound holds.
        adjusted = xt[j] + np.clip(carry, -limit, limit)
        q = np.clip(np.rint((adjusted - bj) * inv), qmin, qmax)
        error = adjusted - (aj * q + bj)
        carry = np.where(live, error * np.float32(CARRY_GAIN), np.float32(0.0)).astype(np.float32)
        out[j] = q.astype(np.int32)
    codes = np.ascontiguousarray(out.T)
    codes = np.where(as_ != 0, codes, ps)
    codes[flip] = codes[flip][:, ::-1]
    return codes


def _nearest_codes(x, a, b, qmin, qmax, plain_q):
    """Nearest-code rounding on the SAME grid the diffusion used (no carry): the control
    that separates "kept the original scales" from "diffused the error"."""
    live = a != 0
    inv = np.where(live, np.float32(1.0) / np.where(live, a, np.float32(1.0)), np.float32(0.0))
    q = np.clip(np.rint((x - b) * inv), qmin, qmax).astype(np.int32)
    return np.where(live, q, plain_q)


# --------------------------------------------------------------------------- measurement

class Measure:
    """Streaming per-tensor error statistics of a realized encode against the intended edit.

    ``intended`` is the UNQUANTIZED edited value minus the base (the delta the caller
    asked for); ``realized`` is decode(encode(edited)) minus the base. Both are
    accumulated tile by tile so a 136M-element embedding needs no second copy.
    """

    def __init__(self, els):
        self.els = int(els)
        self.n = 0
        self.sum_err_sq = self.sum_abs_err = self.max_abs_err = 0.0
        self.sum_delta_sq = self.sum_real_sq = self.sum_dot = 0.0
        self.sum_block_err_sq = self.sum_block_delta_sq = 0.0
        self.max_dev_steps = 0.0

    def add(self, delta, realized, steps=None):
        delta = np.asarray(delta, dtype=np.float64).reshape(-1)
        realized = np.asarray(realized, dtype=np.float64).reshape(-1)
        err = realized - delta
        self.n += delta.size
        self.sum_err_sq += float(np.dot(err, err))
        self.sum_abs_err += float(np.abs(err).sum())
        if err.size:
            self.max_abs_err = max(self.max_abs_err, float(np.abs(err).max()))
        self.sum_delta_sq += float(np.dot(delta, delta))
        self.sum_real_sq += float(np.dot(realized, realized))
        self.sum_dot += float(np.dot(realized, delta))
        if delta.size % self.els == 0 and delta.size:
            self.sum_block_err_sq += float((err.reshape(-1, self.els).sum(axis=1) ** 2).sum())
            self.sum_block_delta_sq += float((delta.reshape(-1, self.els).sum(axis=1) ** 2).sum())
        if steps is not None and steps.size:
            self.max_dev_steps = max(self.max_dev_steps, float(steps.max()))

    def result(self):
        def sig(value):
            return None if value is None else float(f'{value:.6g}')

        delta_norm = math.sqrt(self.sum_delta_sq)
        real_norm = math.sqrt(self.sum_real_sq)
        delta_rms = math.sqrt(self.sum_delta_sq / self.n) if self.n else 0.0
        cos = (self.sum_dot / (delta_norm * real_norm)) if delta_norm > 0 and real_norm > 0 else 0.0
        has_signal = delta_rms > 0
        return {
            'cos': round(cos, 6),
            'error_energy': sig(self.sum_err_sq),
            'rel_l2_error': sig(math.sqrt(self.sum_err_sq) / delta_norm) if delta_norm > 0 else None,
            'max_abs_error': sig(self.max_abs_err),
            'max_rel_delta_error': sig(self.max_abs_err / delta_rms) if has_signal else None,
            'mean_rel_delta_error': sig(self.sum_abs_err / self.n / delta_rms) if has_signal and self.n else None,
            'block_sum_rel_error': (sig(math.sqrt(self.sum_block_err_sq / self.sum_block_delta_sq))
                                    if self.sum_block_delta_sq > 0 else None),
            'max_dev_steps': sig(self.max_dev_steps),
            'norm_ratio': sig(real_norm / delta_norm) if delta_norm > 0 else None,
            'delta_rms': sig(delta_rms),
        }


# --------------------------------------------------------------------------- the encoder

def _decode_check(decode, raw, n):
    return np.asarray(decode(raw, n), dtype=np.float32).reshape(-1)


def encode_tensor(codec_name, target, *, line, policy, base=None, base_raw=None, name='',
                  start=0, raise_on_guard=True):
    """Encode ``target`` (flat float32, the UNQUANTIZED edited values) onto the codec's grid.

    ``line`` is the scan length (the tensor's last logical dimension); ``start`` is the
    flat element offset of ``target[0]`` in the full tensor, so a sampled window keeps
    the same row parity the whole-tensor writer uses. ``base`` (flat, same length) turns
    on the per-tensor measurement: with it the report carries plain and diffused
    statistics of the realized delta against the intended one.

    ``base_raw`` (the same elements' ORIGINAL bytes, same codec as ``codec_name``) lets a
    block keep its own scale/min bytes: the base is then exactly on the grid, so the only
    error left is the rounding of the delta itself and no base re-rounding noise is added.
    A block falls back to the codec's refit scales when the edited values do not fit the
    original grid (a zero scale, or a value more than half a step outside its code range);
    the report counts both kinds of block. Without ``base_raw`` every block is refit.

    Returns ``(raw_uint8, report)``. With a policy that is not active, or a codec with
    no uniform grid, ``raw`` is the ordinary encode and ``report['applied']`` is False.
    """
    from .errors import EditRefused
    from .quants import CODECS

    key = str(codec_name).upper()
    target = np.ascontiguousarray(target, dtype=np.float32).reshape(-1)
    block_bytes, els, quantize, decode = CODECS[key]
    base_flat = None if base is None else np.asarray(base, dtype=np.float32).reshape(-1)
    mode = policy.mode if active(policy) else NEAREST
    keep = mode == KEEP_SCALE
    report = {'mode': mode, 'applied': False, 'codec': key}
    if not active(policy) or not supported(key) or (keep and base_raw is None):
        if active(policy):
            report['reason'] = (f'{key} has no uniform affine code grid (float, Q2_K/Q3_K and '
                                f'IQ types round differently); the ordinary encode was used'
                                if not supported(key) else
                                'the tensor is re-encoded at another type, so there are no original '
                                'scale bytes to keep; the ordinary encode was used')
        return _plain_tiles(quantize, target, block_bytes, els), report
    lay = layout(key)
    n = target.size
    if n % els:
        raise ValueError(f'{name or key}: {n} values is not a whole number of {key} blocks')
    scan = int(line) if int(line) > 0 and n % int(line) == 0 and int(line) % els == 0 else els
    rows_per_tile = max(1, TILE_ELEMENTS // scan)
    raw = np.empty(n // els * block_bytes, dtype=np.uint8)
    plain_m, diff_m = Measure(els), Measure(els)
    worst_plain = worst_diff = 0.0
    violations = 0
    first_bad = None
    held_blocks = refit_blocks = 0
    step_sum = step_count = 0
    grid_nearest = Measure(els) if base_raw is not None else None
    total_rows = n // scan
    for row0 in range(0, total_rows, rows_per_tile):
        rows = min(rows_per_tile, total_rows - row0)
        lo, hi = row0 * scan, (row0 + rows) * scan
        x = target[lo:hi]
        plain_raw = np.asarray(quantize(np.ascontiguousarray(x)), dtype=np.uint8).reshape(-1)
        blocks = plain_raw.reshape(-1, block_bytes)
        carrier = blocks
        if base_raw is not None:
            held = np.asarray(base_raw, dtype=np.uint8).reshape(-1)[
                lo // els * block_bytes:hi // els * block_bytes].reshape(-1, block_bytes)
            held_a, held_b = lay.grid(held)
            with np.errstate(divide='ignore', invalid='ignore'):
                code = (x.reshape(-1, els) - held_b) / held_a
            fits = (held_a != 0).all(axis=1) & np.all(
                (code >= lay.qmin - 0.5 - 1e-3) & (code <= lay.qmax + 0.5 + 1e-3), axis=1)
            carrier = np.where(fits[:, None], held, blocks)
            held_blocks += int(fits.sum())
            refit_blocks += int((~fits).sum())
        a, b = lay.grid(carrier)
        a = np.ascontiguousarray(a, dtype=np.float32).reshape(rows, scan)
        b = np.ascontiguousarray(b, dtype=np.float32).reshape(rows, scan)
        plain_q = lay.unpack(carrier).reshape(rows, scan)
        if keep:
            q = _nearest_codes(x.reshape(rows, scan), a, b, lay.qmin, lay.qmax, plain_q)
            packed = lay.pack(carrier, q.reshape(-1, els))
            # held blocks: original scale bytes + nearest codes; refit blocks: the codec's own bytes
            new_raw = np.where(fits[:, None], packed, blocks).reshape(-1)
        else:
            parity = ((start // scan) + row0) % 2
            q = _diffuse_codes(x.reshape(rows, scan), a, b, lay.qmin, lay.qmax, plain_q, parity)
            new_raw = lay.pack(carrier, q.reshape(-1, els)).reshape(-1)
        raw[lo // els * block_bytes:hi // els * block_bytes] = new_raw
        plain_val = _decode_check(decode, plain_raw, x.size)
        diff_val = _decode_check(decode, new_raw, x.size)
        plain_a = np.asarray(lay.grid(blocks)[0], dtype=np.float32).reshape(-1)
        live = a.reshape(-1) != 0
        step_sum += float(np.abs(a.reshape(-1))[live].sum())
        step_count += int(live.sum())
        safe = np.where(live, np.abs(a.reshape(-1)), np.float32(1.0))
        plain_dev = np.where(plain_a != 0, np.abs(plain_val - x) / np.where(
            plain_a != 0, np.abs(plain_a), np.float32(1.0)), 0.0)
        diff_dev = np.where(live, np.abs(diff_val - x) / safe, 0.0)
        worst_plain, worst_diff = max(worst_plain, float(plain_dev.max(initial=0.0))), \
            max(worst_diff, float(diff_dev.max(initial=0.0)))
        bad = (np.zeros(diff_dev.shape, dtype=bool) if keep else
               diff_dev > np.maximum(float(policy.max_dev_steps), plain_dev) + GUARD_TOLERANCE)
        if bad.any():
            violations += int(bad.sum())
            if first_bad is None:
                at = int(np.argmax(np.where(bad, diff_dev, -1.0)))
                first_bad = {'element': int(start + lo + at), 'dev_steps': float(diff_dev[at]),
                             'plain_dev_steps': float(plain_dev[at])}
        if base_flat is not None:
            ref = base_flat[lo:hi]
            intended = x - ref
            plain_m.add(intended, plain_val - ref, plain_dev)
            diff_m.add(intended, diff_val - ref, diff_dev)
            if grid_nearest is not None and not keep:
                near_q = _nearest_codes(x.reshape(rows, scan), a, b, lay.qmin, lay.qmax, plain_q)
                near_val = _decode_check(decode, lay.pack(carrier, near_q.reshape(-1, els)).reshape(-1),
                                         x.size)
                grid_nearest.add(intended, near_val - ref)
    guard = {'ok': violations == 0, 'max_dev_steps_limit': (None if keep else float(policy.max_dev_steps)),
             'max_dev_steps': float(f'{worst_diff:.6g}'),
             'plain_max_dev_steps': float(f'{worst_plain:.6g}'), 'violations': violations}
    if keep:
        guard['applicable'] = False      # nearest rounding is within 0.5 step by construction
    step_mean = step_sum / step_count if step_count else 0.0
    report.update({'applied': True, 'scan': scan, 'guard': guard,
                   'step_mean': float(f'{step_mean:.6g}'),
                   'grid': {'source': 'base-scales' if base_raw is not None else 'refit',
                            'base_scale_blocks': held_blocks, 'refit_blocks': (
                                refit_blocks if base_raw is not None else n // els)}})
    if base_flat is not None:
        stat_key = 'keep_block_scale' if keep else 'error_diffuse'
        report['plain'], report[stat_key] = plain_m.result(), diff_m.result()
        if grid_nearest is not None and not keep:
            report['nearest_on_base_scales'] = grid_nearest.result()
        rms = report[stat_key].get('delta_rms')
        report['delta_rms_steps'] = (float(f'{rms / step_mean:.6g}')
                                     if rms is not None and step_mean else None)
    if violations:
        guard['first_violation'] = first_bad
        if raise_on_guard:
            raise EditRefused(
                'ROUND_DEVIATION',
                f'{name or key}: error diffusion would move {violations} element(s) more than '
                f'{policy.max_dev_steps} grid steps from the unquantized edited value (worst '
                f'{worst_diff:.4g} steps against {worst_plain:.4g} for plain rounding). Nothing '
                f'was written. Raise --round-max-dev only if that deviation is acceptable, or '
                f'drop --round-error-diffuse.')
    return raw, report


def _plain_tiles(quantize, flat, block_bytes, els):
    """The ordinary encode, tiled exactly like ggufio._requantize_tiles."""
    n = flat.size
    nb = n // els
    out = np.empty(nb * block_bytes, dtype=np.uint8)
    per_tile = max(1, (1 << 24) // els)
    for start in range(0, nb, per_tile):
        tile = min(per_tile, nb - start)
        piece = np.asarray(quantize(np.ascontiguousarray(flat[start * els:(start + tile) * els])),
                           dtype=np.uint8).reshape(-1)
        out[start * block_bytes:(start + tile) * block_bytes] = piece
    return out


def plain_report(codec_name, target, base, *, line=None):
    """Measurement of the ordinary encode alone (used when diffusion does not apply)."""
    from .quants import CODECS

    key = str(codec_name).upper()
    block_bytes, els, quantize, decode = CODECS[key]
    target = np.ascontiguousarray(target, dtype=np.float32).reshape(-1)
    raw = _plain_tiles(quantize, target, block_bytes, els)
    ref = np.asarray(base, dtype=np.float32).reshape(-1)
    measure = Measure(els)
    measure.add(target - ref, _decode_check(decode, raw, target.size) - ref)
    return measure.result()


def compare_rounding(codec_name, base, intended, final, shipped_raw, policy, *, base_raw=None,
                     line=None, name='', scoped=False):
    """What the SHIPPED tensor kept, next to what each rounding would have stored.

    ``base``/``final`` are the source and shipped values, ``intended`` the unquantized
    delta. The shipped statistics always come from ``final``; the two counterfactuals are
    re-encodes of ``base + intended`` at the shipped codec, and ``shipped_matches`` is a
    byte comparison against the shipped bytes (not a cosine, so it cannot be fooled).
    """
    from .quants import CODECS

    key = str(codec_name).upper()
    block_bytes, els, quantize, _decode = CODECS[key]
    base_flat = np.asarray(base, dtype=np.float32).reshape(-1)
    intended_flat = np.asarray(intended, dtype=np.float32).reshape(-1)
    shipped = Measure(els)
    shipped.add(intended_flat, np.asarray(final, dtype=np.float32).reshape(-1) - base_flat)
    out = {'mode': policy.mode if policy is not None else NEAREST, 'codec': key,
           'shipped': shipped.result()}
    if scoped or not supported(key):
        out.update({'applied': False, 'shipped_matches': 'n/a',
                    'reason': ('a per-expert tensor is measured on its named experts only'
                               if scoped else f'{key} has no uniform affine code grid')})
        return out
    target = base_flat + intended_flat
    raw, report = encode_tensor(key, target, line=line or els, policy=policy, base=base_flat,
                                base_raw=base_raw, name=name, raise_on_guard=False)
    plain_raw = _plain_tiles(quantize, target, block_bytes, els)
    shipped_bytes = np.asarray(shipped_raw, dtype=np.uint8).reshape(-1)
    matches = (policy.mode if raw.size == shipped_bytes.size and np.array_equal(raw, shipped_bytes)
               else 'nearest' if np.array_equal(plain_raw, shipped_bytes) else 'neither')
    out.update(report)
    out['shipped_matches'] = matches
    return out


def guard_failures(rows):
    """Names of preview/report rows whose rounding guard did not hold."""
    return [row.get('name') or row.get('tensor') for row in rows
            if (row.get('rounding') or {}).get('guard', {}).get('ok') is False]
