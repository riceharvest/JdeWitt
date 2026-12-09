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
    parser.add_argument('--limit', type=int, default=None, help='audit at most this many')
    parser.add_argument('--json', type=Path, default=None, help='also write the report here')
    parser.add_argument('--quiet', action='store_true', help='summary only')
    args = parser.parse_args(argv)
    report = audit(args.base, args.edited, args.names, args.limit)
    if not args.quiet:
        for row in report['rows']:
            if row.get('state') in ('missing', 'unmeasurable', 'shape_changed'):
                print(f'  {row["tensor"]}: {row["state"]} -- {row.get("detail") or ""}')
                continue
            factor = row.get('effective_along_axis_factor')
            print(f'  {row["tensor"]:<34} {row["base_type"]:>8}->{row["edited_type"]:<8} '
                  f'factor={("unchanged" if factor is None else f"{factor:+.4f}"):>10}  '
                  f'cos={row["cos"]:.6f}  {row["state"]}'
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


def audit_command(args):
    """CLI entry: the same report ``main`` prints, for ``jdewitt scale-audit``.

    ``--json`` writes the report here rather than being accepted and ignored (a flag that
    is parsed and dropped is the same class of fault as a check that cannot fail), and
    ``--quiet`` returns the verdict without the per-tensor rows instead of pretending to
    be quiet while the document still carries them.
    """
    report = audit(args.base, args.edited, args.names, args.limit)
    if getattr(args, 'json', None) is not None:
        args.json.write_text(json.dumps(report, indent=2))
    if getattr(args, 'quiet', False):
        return {key: value for key, value in report.items() if key != 'rows'} | {
            'row_count': len(report['rows'])}
    return report


if __name__ == '__main__':
    raise SystemExit(main())
