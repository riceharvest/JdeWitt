"""Stack two fitted axis files into one, with a conflict read.

Two recipes can compose (``base + anti_overrefusal + anti_sycophancy``) only if
their directions do not hit the same target along the same axis: adding two
near-parallel removals doubles the subtraction silently, while orthogonal ones
compose. This module does the join and refuses an overlap above a stated
cosine, so a stack is either honest or stopped.

The pure function takes and returns numpy arrays, so it runs without torch; the
CLI wrapper is the only part that loads or writes a ``.pt`` file.
"""
from __future__ import annotations

import numpy as np


class StackRefused(ValueError):
    """A stack that cannot be composed, with a stable code and the numbers."""

    def __init__(self, code, message, **facts):
        super().__init__(f'{code}: {message}')
        self.code = code
        self.message = message
        self.facts = facts


def _unit_rows(value, name):
    """One direction per target as unit rows ``[K, hidden]``."""
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2:
        raise StackRefused('AXIS_SHAPE', f'{name} is not a vector or a row block: {array.shape}')
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise StackRefused('AXIS_EMPTY', f'{name} carries a zero direction')
    return array / norms


def combine_axes(first, second, *, threshold=0.95, allow_overlap=False):
    """Add the per-target directions; refuse a target pair above ``threshold``.

    Rank-1 blocks add as vectors and are renormalised, so the combined axis is
    again one unit direction per target. A target present in only one axis is
    carried through unchanged. Rank-k blocks are concatenated and
    re-orthonormalised, which is the same operator as applying both rows.
    """
    threshold = float(threshold)
    report = {'targets_first': len(first), 'targets_second': len(second),
              'shared': 0, 'only_first': 0, 'only_second': 0, 'rank2_targets': 0,
              'conflicts': [], 'max_abs_cos': 0.0, 'combined': {}}
    conflicts = []
    for name in sorted(set(first) | set(second)):
        if name not in second:
            rows = _unit_rows(first[name], name)
            report['only_first'] += 1
        elif name not in first:
            rows = _unit_rows(second[name], name)
            report['only_second'] += 1
        else:
            rows_a, rows_b = _unit_rows(first[name], name), _unit_rows(second[name], name)
            report['shared'] += 1
            if rows_a.shape[0] == 1 and rows_b.shape[0] == 1:
                cosine = float(abs(rows_a[0] @ rows_b[0]))
                report['max_abs_cos'] = max(report['max_abs_cos'], cosine)
                if cosine >= threshold:
                    conflicts.append({'target': name, 'abs_cos': round(cosine, 6)})
                rows = rows_a + rows_b
                norms = np.linalg.norm(rows, axis=1, keepdims=True)
                if np.any(norms < 1e-12):
                    raise StackRefused('AXIS_CANCEL',
                                       f'{name} carries exactly opposed directions; the stack cancels')
                rows = rows / norms
            else:
                report['rank2_targets'] += 1
                rows = np.vstack([rows_a, rows_b])
                # Re-orthonormalise the stacked block so the combined edit is
                # still a projection onto a well-defined subspace.
                q, r = np.linalg.qr(rows.T)
                keep = np.abs(np.diag(r)) > 1e-9
                rows = q[:, keep].T
        if rows.size == 0:
            raise StackRefused('AXIS_EMPTY', f'{name} collapsed to no direction')
        report['combined'][name] = rows.astype(np.float32)
    report['conflicts'] = conflicts
    if conflicts and not allow_overlap:
        shown = ', '.join(f"{item['target']} ({item['abs_cos']})" for item in conflicts[:3])
        raise StackRefused(
            'AXIS_OVERLAP',
            f'{len(conflicts)} target(s) carry near-parallel directions at or above cosine '
            f'{threshold}: {shown}. Adding them doubles that removal; pass allow_overlap=True '
            'only when that doubling is the intent', conflicts=conflicts)
    return report


def combine_command(args):
    """CLI: load two axis files, combine the per-target blocks, write the result."""
    from .directions import load_axis, save_axis

    payloads = []
    for path in (args.a, args.b):
        payload = load_axis(path)
        blocks = payload.get('axes_by_target') or {}
        if not blocks:
            raise StackRefused(
                'AXIS_NO_TARGETS',
                f'{path} carries no axes_by_target; a shared-only axis cannot be stacked '
                'per target (apply it with --axes instead)')
        payloads.append(blocks)
    report = combine_axes(payloads[0], payloads[1], threshold=args.threshold,
                          allow_overlap=bool(args.allow_overlap))
    payload = {'schema': 'jdewitt-axis-stack-v1',
               'axes_by_target': report.pop('combined'),
               'sources': [str(args.a), str(args.b)],
               'stack': report}
    digest = save_axis(args.out, payload)
    report['out'] = str(args.out)
    report['sha256'] = digest
    return report
