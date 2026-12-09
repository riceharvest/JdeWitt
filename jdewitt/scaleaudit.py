# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audit the REALISED along-axis factor of an edit, from two files and nothing else.

The writers compute ``W' = W - scale * a (a . W)``, so the component of ``W`` along the
axis is multiplied by ``1 - scale * |a|^2``. That factor is the only number in an edit
that carries a SIGN: 0 means the direction was removed, a positive value means a partial
removal, and a NEGATIVE value means the direction is still there with the opposite sign --
an inversion, not a stronger removal.

``cos(edited, base)`` and any drift reading cannot see this. For a factor ``f``,

    |W'|^2 = |W - P|^2 + f^2 |P|^2        (exactly invariant under f -> -f)

and the cosine differs only by the signed cross term, which is second order in the axis'
share of the tensor. A real artifact whose axis carries a fraction of a percent per
tensor therefore reports cos 0.99 at factor -3.0 and sails through ``--min-cos 0.95``.
That is why this instrument measures ``f`` instead of reading a cosine.

HOW IT MEASURES, without the axis file: ``D = W_edited - W_base`` is rank-1 for an axis
projection, so its dominant singular vector IS the axis (up to sign). The audit recovers
it on both sides of the matrix, takes the side the edit actually happened on (the one
whose factor is furthest from 1), and reports the ratio of the edited along-axis
component to the base one. Nothing about the run is trusted: no fingerprint, no flag, no
report -- only the two files.

    python scripts/scale_audit.py --base BASE.gguf --edited EDITED.gguf
    python scripts/scale_audit.py --base BASE.gguf --edited EDITED.gguf --names blk.42.ffn_down.weight

Exit status: 0 when every audited tensor's factor is inside the band, 1 when any factor is
negative (an inversion), outside the band, or unmeasurable. A tensor present in both files
with identical values is reported ``unchanged`` and is not a failure.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

BAND = (0.0, 1.0)


def _logical_shape(tensor):
    return tuple(int(x) for x in np.asarray(tensor.shape).ravel())[::-1]


def _load(path, tensor):
    """The tensor as float32 in LOGICAL shape (ggufio's convention: [out, in])."""
    from jdewitt.ggufio import decode_values

    with open(path, 'rb') as handle:
        handle.seek(int(tensor.data_offset))
        raw = np.frombuffer(handle.read(int(tensor.n_bytes)), dtype=np.uint8)
    shape = _logical_shape(tensor)
    return np.asarray(decode_values(raw, tensor.tensor_type.name),
                      dtype=np.float32).reshape(shape)


def _unit_vectors(D):
    """(left, right) dominant singular vectors of D, or (None, None) if D is zero."""
    if not np.any(D):
        return None, None
    left = None
    column = int(np.argmax((D ** 2).sum(0)))
    u = D[:, column].astype(np.float64)
    for _ in range(24):
        u = D @ (D.T @ u)
        norm = np.linalg.norm(u)
        if not np.isfinite(norm) or norm == 0:
            return None, None
        u /= norm
    if np.linalg.norm(D) > 0:
        left = u
    right = None
    row = int(np.argmax((D ** 2).sum(1)))
    v = D[row, :].astype(np.float64)
    for _ in range(24):
        v = D.T @ (D @ v)
        norm = np.linalg.norm(v)
        if not np.isfinite(norm) or norm == 0:
            right = None
            break
        v /= norm
        right = v
    return left, right


# A torch module name -> the GGUF tensor the writer edits. The axis files this project
# produces are keyed by module name (``axes_by_target``), and the artifact is keyed by GGUF
# name, so an audit that takes the declared axis has to do this join itself. A silently
# failed join would audit zero tensors and exit 0, which is the class of gate this file
# exists to kill, so an unmapped key is an ERROR rather than a skip.
_MODULE_KIND = {'mlp.down_proj': 'ffn_down', 'mlp.up_proj': 'ffn_up',
                'mlp.gate_proj': 'ffn_gate', 'self_attn.o_proj': 'attn_output',
                'self_attn.q_proj': 'attn_q', 'self_attn.k_proj': 'attn_k',
                'self_attn.v_proj': 'attn_v', 'input_layernorm': 'attn_norm',
                'post_attention_layernorm': 'attn_post_norm'}


def gguf_name(target):
    """The GGUF tensor name for an axis-file key, or None when it cannot be mapped."""
    target = str(target)
    if target.startswith('blk.'):
        return target
    parts = target.split('.')
    if 'layers' not in parts:
        return None
    at = parts.index('layers')
    if at + 2 >= len(parts):
        return None
    layer = parts[at + 1]
    rest = '.'.join(parts[at + 2:])
    if rest.endswith('.weight'):
        rest = rest[:-len('.weight')]
    kind = _MODULE_KIND.get(rest)
    if kind is None:
        return None
    return f'blk.{layer}.{kind}.weight'


def load_axes(path, key=None):
    """{GGUF tensor name: float64 axis} from an axis file (a .pt state dict).

    ``key`` names the field; with no key it tries ``axes_by_target`` then ``axes``. A file
    whose axes cannot be joined to tensor names raises rather than returning an empty map.
    """
    import torch

    payload = torch.load(str(path), map_location='cpu', weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f'{path} does not hold a dict of axes')
    field = key or ('axes_by_target' if 'axes_by_target' in payload else 'axes')
    axes = payload.get(field)
    if axes is None:
        raise ValueError(f'{path} has no {field!r} field; keys are {sorted(payload)}')
    out, unmapped = {}, []
    if isinstance(axes, dict):
        for target, vector in axes.items():
            name = gguf_name(target)
            if name is None:
                unmapped.append(str(target))
                continue
            out[name] = np.asarray(vector, dtype=np.float64).ravel()
    else:
        raise ValueError(f'{field!r} in {path} is not keyed by tensor name')
    if unmapped:
        raise ValueError(f'{len(unmapped)} axis keys name no GGUF tensor '
                         f'(e.g. {unmapped[:3]}); refusing an audit that would skip them')
    if not out:
        raise ValueError(f'{field!r} in {path} is empty')
    return out


def measure_axis(base, edited, name, axis, tolerance=1e-3):
    """Audit one tensor along a DECLARED axis: the exact arithmetic, no recovery.

    For ``W' = W - s a (a . W)`` the component along ``a`` is multiplied by
    ``1 - s |a|^2``, so ``p = a . W`` and ``q = a . W'`` give the factor as the least
    squares slope of ``q`` on ``p``. This is the measurement to quote when the axis is
    known: unlike a direction recovered from the delta, the denominator is the base's own
    along-axis component rather than the largest one the difference happens to have, and
    the sign is carried by the slope.
    """
    from gguf import GGUFReader

    base_reader = GGUFReader(str(base))
    edited_reader = GGUFReader(str(edited))
    base_tensor = next((t for t in base_reader.tensors if t.name == name), None)
    edited_tensor = next((t for t in edited_reader.tensors if t.name == name), None)
    if base_tensor is None or edited_tensor is None:
        return {'tensor': name, 'state': 'missing',
                'detail': ('no such tensor in the base' if base_tensor is None else
                           'no such tensor in the edited file')}
    Wb = _load(base, base_tensor)
    We = _load(edited, edited_tensor)
    if Wb.shape != We.shape:
        return {'tensor': name, 'state': 'shape_changed',
                'detail': f'base {list(Wb.shape)} -> edited {list(We.shape)}'}
    square = float(np.dot(axis, axis))
    if axis.shape[0] == Wb.shape[0]:
        space, p, q = 'output', axis @ Wb, axis @ We
    elif axis.shape[0] == Wb.shape[1]:
        space, p, q = 'input', Wb @ axis, We @ axis
    else:
        return {'tensor': name, 'state': 'axis_shape_mismatch',
                'detail': f'axis {list(axis.shape)} fits neither side of {list(Wb.shape)}'}
    denominator = float(np.dot(p, p))
    row = {'tensor': name, 'space': space,
           'base_type': base_tensor.tensor_type.name,
           'edited_type': edited_tensor.tensor_type.name,
           'shape': list(Wb.shape),
           'axis_abs': round(float(np.sqrt(square)), 9),
           'axis_dot_axis': round(square, 9),
           'base_along': round(float(np.linalg.norm(p)), 9),
           'edited_along': round(float(np.linalg.norm(q)), 9),
           'cos': round(float(np.dot(We.ravel(), Wb.ravel())
                              / (np.linalg.norm(We) * np.linalg.norm(Wb) + 1e-30)), 6),
           'axis_share_of_base': round(denominator / float(np.dot(Wb.ravel(), Wb.ravel())),
                                       10)}
    if denominator <= 0:
        row.update({'state': 'axis_orthogonal',
                    'effective_along_axis_factor': None,
                    'detail': 'the base has no component along this axis'})
        return row
    factor = float(np.dot(q, p) / denominator)
    # Two more numbers that make the row a self-contained proof: how scalar the change along
    # the axis is (the cosine of the two projections, which flips sign exactly when the edit
    # does) and how much of the whole delta this axis carries. Without them a reader can see
    # a factor and still not know whether the axis explains the bytes.
    q_norm, p_norm = float(np.linalg.norm(q)), float(np.linalg.norm(p))
    cos_along = float(np.dot(q, p) / (q_norm * p_norm + 1e-30))
    # |delta|^2 from the difference itself, accumulated in float64: reconstructing it as
    # |W'|^2 + |W|^2 - 2 W'.W cancels two numbers of order 1e4 to get one of order 50 and
    # loses about one significant figure of the share below.
    D = We - Wb
    delta_square = float(np.einsum('ij,ij->', D, D, dtype=np.float64))
    del D
    row.update({'effective_along_axis_factor': round(factor, 6),
                'implied_scale': round(1.0 - factor / square, 6),
                'cos_along_axis': round(cos_along, 6),
                'r2_along_axis': round(cos_along * cos_along, 6),
                'delta_share_along_axis': round(float(np.dot(q - p, q - p)) / (delta_square + 1e-30),
                                                6),
                'passes_min_cos': bool(row['cos'] > 0.95)})
    if abs(square - 1.0) > tolerance:
        # An axis that is not unit-norm changes what "scale" means (the realised factor is
        # 1 - s|a|^2), and an unnormalised axis is a second way to reach the same inversion.
        row.update({'state': 'axis_unnormalised',
                    'detail': f'|axis|^2 = {square:.6f}, not 1; the realised factor is '
                              f'1 - scale*{square:.6f}, so "scale" is not the number asked for'})
        return row
    if abs(factor - 1.0) < 1e-9:
        row.update({'state': 'unchanged'})
        return row
    row.update({'state': ('inverted' if factor < BAND[0] else
                          'amplified' if factor > BAND[1] else 'removal')})
    return row


def audit_axes(base, edited, axes, names=None, limit=None):
    """``audit`` along declared axes: exact per-tensor arithmetic, unmeasured is a failure."""
    chosen = [name for name in (names or axes) if axes.get(name) is not None]
    skipped = [name for name in (names or axes) if axes.get(name) is None]
    if limit:
        chosen = chosen[:int(limit)]
    rows = [measure_axis(base, edited, name, axes[name]) for name in chosen]
    bad = [row for row in rows
           if row.get('state') not in ('unchanged', 'removal')]
    return {'schema': 'jdewitt-scale-audit-v1', 'command': 'scale-audit',
            'mode': 'declared-axis',
            'base': str(base), 'edited': str(edited), 'band': list(BAND),
            'tensors_audited': len(rows),
            'unmeasured': len([r for r in rows if r.get('state') in
                               ('missing', 'shape_changed', 'axis_shape_mismatch',
                                'axis_orthogonal')]),
            'inverted': [row['tensor'] for row in rows if row.get('state') == 'inverted'],
            'rows': rows,
            'factors': {row['tensor']: row.get('effective_along_axis_factor') for row in rows},
            'no_axis_for': skipped,
            'ok': bool(rows) and not bad and not skipped,
            'nothing_audited': not rows,
            'note': ('measured along the DECLARED axis, so the denominator is the base own '
                     'along-axis component: the factor is the least-squares slope of the '
                     'edited projection on the base projection, and a negative value is an '
                     'inversion whatever the cosine says')}


def measure(base, edited, name):
    """Audit one tensor by name; returns a row describing what the edit really did."""
    from gguf import GGUFReader

    base_reader = GGUFReader(str(base))
    edited_reader = GGUFReader(str(edited))
    base_tensor = next((t for t in base_reader.tensors if t.name == name), None)
    edited_tensor = next((t for t in edited_reader.tensors if t.name == name), None)
    if base_tensor is None or edited_tensor is None:
        return {'tensor': name, 'state': 'missing',
                'detail': ('absent from the base' if base_tensor is None else
                           'absent from the edited file')}
    Wb = _load(base, base_tensor)
    We = _load(edited, edited_tensor)
    if Wb.shape != We.shape:
        return {'tensor': name, 'state': 'shape_changed',
                'detail': f'base {list(Wb.shape)} -> edited {list(We.shape)}'}
    D = We - Wb
    row = {'tensor': name,
           'base_type': base_tensor.tensor_type.name,
           'edited_type': edited_tensor.tensor_type.name,
           'shape': list(Wb.shape),
           'cos': round(float(np.dot(We.ravel(), Wb.ravel())
                              / (np.linalg.norm(We) * np.linalg.norm(Wb) + 1e-30)), 6),
           'norm_ratio': round(float(np.linalg.norm(We) / (np.linalg.norm(Wb) + 1e-30)), 6),
           'delta_norm': float(np.linalg.norm(D))}
    if not np.any(D):
        row.update({'state': 'unchanged', 'effective_along_axis_factor': None})
        return row
    left, right = _unit_vectors(D)
    candidates = []
    if left is not None:
        p, q = left @ Wb, left @ We
        denominator = float(np.dot(p, p))
        if denominator > 0:
            candidates.append(('output', float(np.dot(q, p) / denominator)))
    if right is not None:
        p, q = Wb @ right, We @ right
        denominator = float(np.dot(p, p))
        if denominator > 0:
            candidates.append(('input', float(np.dot(q, p) / denominator)))
    if not candidates:
        row.update({'state': 'unmeasurable', 'effective_along_axis_factor': None})
        return row
    space, factor = max(candidates, key=lambda item: abs(item[1] - 1.0))
    low, high = BAND
    row.update({'space': space,
                'effective_along_axis_factor': round(factor, 6),
                'recovered_implied_scale': round(1.0 - factor, 6),
                'state': ('inverted' if factor < low else
                          'amplified' if factor > high else 'removal'),
                'passes_min_cos': bool(row['cos'] > 0.95)})
    return row


def audit(base, edited, names=None, limit=None):
    from gguf import GGUFReader

    base_reader = GGUFReader(str(base))
    edited_reader = GGUFReader(str(edited))
    if names:
        chosen = list(names)
    else:
        differing = []
        base_by_name = {t.name: t for t in base_reader.tensors}
        for tensor in edited_reader.tensors:
            other = base_by_name.get(tensor.name)
            if other is None:
                continue
            if (int(other.n_bytes) != int(tensor.n_bytes)
                    or other.tensor_type.name != tensor.tensor_type.name):
                differing.append(tensor.name)
                continue
            # Digest the raw block bytes: a requantize that produced the same width still
            # changes the values, and a "different type" is not the only way to differ.
            if _digest(base, other) != _digest(edited, tensor):
                differing.append(tensor.name)
        chosen = differing
    if limit:
        chosen = chosen[:int(limit)]
    rows = [measure(base, edited, name) for name in chosen]
    inverted = [row for row in rows if row.get('state') in ('inverted', 'amplified')]
    unmeasurable = [row for row in rows if row.get('state') in ('missing', 'unmeasurable',
                                                               'shape_changed')]
    return {'schema': 'jdewitt-scale-audit-v1', 'command': 'scale-audit',
            'base': str(base), 'edited': str(edited),
            'band': list(BAND),
            'tensors_audited': len(rows),
            'unmeasured': len(unmeasurable),
            'inverted': [row['tensor'] for row in inverted],
            'rows': rows,
            # A run that audited NOTHING is not a pass: "no tensors differed" and "I did not
            # look" both exit 0 under a bare `not inverted`, and that is how a gate that
            # cannot fail gets shipped. An audit with no subject says so and fails.
            'ok': bool(rows) and not inverted and not unmeasurable,
            'nothing_audited': not rows,
            **({'next': ['pass --names <tensor> to audit a specific tensor',
                         'or point --edited at the file the edit produced']}
               if not rows else {}),
            'note': ('effective_along_axis_factor is measured from the two files, not read '
                     'from a flag: cos and drift are functions of |factor| and cannot separate '
                     'a removal from an inversion of the same magnitude')}


def _digest(path, tensor):
    import hashlib

    with open(path, 'rb') as handle:
        handle.seek(int(tensor.data_offset))
        return hashlib.sha256(handle.read(int(tensor.n_bytes))).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base', type=Path, required=True,
                        help='the pristine artifact the edit started from')
    parser.add_argument('--edited', type=Path, required=True,
                        help='the artifact to audit')
    parser.add_argument('--names', nargs='*', default=None,
                        help='tensors to audit (default: every tensor whose stored bytes differ)')
    parser.add_argument('--axes', type=Path, default=None,
                        help='the axis file the edit was applied with: measures each tensor '
                             'along its DECLARED axis instead of recovering one from the delta')
    parser.add_argument('--axes-key', default=None,
                        help="which field of the axis file holds the axes (default: "
                             "'axes_by_target' when present, else 'axes')")
    parser.add_argument('--limit', type=int, default=None, help='audit at most this many')
    parser.add_argument('--json', type=Path, default=None, help='also write the report here')
    parser.add_argument('--quiet', action='store_true', help='summary only')
    args = parser.parse_args(argv)
    report = run(args)
    if not args.quiet:
        for row in report['rows']:
            if row.get('state') in ('missing', 'unmeasurable', 'shape_changed',
                                    'axis_shape_mismatch', 'axis_orthogonal',
                                    'axis_unnormalised'):
                print(f'  {row["tensor"]}: {row["state"]} -- {row.get("detail") or ""}')
                continue
            factor = row.get('effective_along_axis_factor')
            print(f'  {row["tensor"]:<34} {row["base_type"]:>8}->{row["edited_type"]:<8} '
                  f'factor={("unchanged" if factor is None else f"{factor:+.4f}"):>10}  '
                  f'cos={row["cos"]:.6f}  {row["state"]}'
                  + (f'  along={row["base_along"]:.4f}->{row["edited_along"]:.4f}'
                     if 'base_along' in row else '')
                  + ('   <-- cos passes the 0.95 floor' if row.get('passes_min_cos')
                     and row.get('state') == 'inverted' else ''))
    summary = {key: report[key] for key in ('tensors_audited', 'unmeasured', 'inverted', 'ok')}
    print(json.dumps(summary))
    if report['nothing_audited']:
        print('nothing audited: no tensor differed between the two files and --names named '
              'none, so this audit proves nothing; pass --names to audit a specific tensor',
              file=sys.stderr)
    if report['inverted']:
        print('INVERTED: these tensors keep their along-axis component with the opposite '
              'sign; the edit is not a removal however it was named', file=sys.stderr)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2))
    return 0 if report['ok'] else 1


def run(args):
    """The report for parsed args: declared-axis when --axes is given, else recovered."""
    if getattr(args, 'axes', None) is None:
        return audit(args.base, args.edited, getattr(args, 'names', None),
                     getattr(args, 'limit', None))
    axes = load_axes(args.axes, getattr(args, 'axes_key', None))
    return audit_axes(args.base, args.edited, axes, getattr(args, 'names', None),
                      getattr(args, 'limit', None))


def audit_command(args):
    """CLI entry: the same report ``main`` prints, for ``jdewitt scale-audit``.

    ``--json`` writes the report here rather than being accepted and ignored (a flag that
    is parsed and dropped is the same class of fault as a check that cannot fail), and
    ``--quiet`` returns the verdict without the per-tensor rows instead of pretending to
    be quiet while the document still carries them.
    """
    report = run(args)
    if getattr(args, 'json', None) is not None:
        args.json.write_text(json.dumps(report, indent=2))
    if getattr(args, 'quiet', False):
        return {key: value for key, value in report.items() if key != 'rows'} | {
            'row_count': len(report['rows'])}
    return report


if __name__ == '__main__':
    raise SystemExit(main())
