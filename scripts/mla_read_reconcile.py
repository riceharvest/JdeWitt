#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reconcile the MLA read-side check with the recorded real-artifact evidence.

``/home/dario/jw-cr-vr/results/verify-read-real.json`` holds what ``verify-read``
said about five real public GGUFs on a rented box. Two of its findings are the
reason the read-side declaration changed:

  * DeepSeek-V2-Lite-Chat stores its query **full-rank** — ``blk.N.attn_q`` at
    ne=(2048, 3072), no ``attn_q_a``/``attn_q_b``, no ``q_lora_rank`` key — so
    the q-LoRA table could never resolve it (54 missing names, one per q_a/q_b
    per layer). The full-rank variant is the table that describes this file.
  * one passed ``qwen35`` report marked *all seven* hybrid architectures,
    including ``qwen3_5_moe`` and ``qwen4_exp``, which were never checked.

This script does not take those claims on trust and does not touch a model. It
reads the recorded facts and asserts, against the current code:

  1. every tensor name and width the record says the real V2-Lite file carries
     is what our synthetic V2-Lite fixture carries (real attention geometry,
     real names, toy FFN, ``--layers`` layers);
  2. ``verify-read`` on that fixture passes on the full-rank variant, and the
     q-LoRA table applied to the same names reproduces the recorded refusal
     character for character;
  3. the q-LoRA variant still verifies on a q-LoRA fixture (that path is tested,
     it has no real artifact behind it);
  4. the recorded qwen35/qwen3next discovery lists shrink to the architectures
     whose own GGUF spelling was checked, and every recorded sibling stays
     unverified.

  python scripts/mla_read_reconcile.py [--recorded PATH] [--work-dir DIR]
                                       [--layers N] [--keep]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gguf  # noqa: E402

from jdewitt.layoutfixtures import V2LITE, write_mla  # noqa: E402
from jdewitt.layouts import (LAYOUTS, discovery_status,  # noqa: E402
                             verify_read)

DEFAULT_RECORDED = Path('/home/dario/jw-cr-vr/results/verify-read-real.json')
V2LITE_FAMILY = 'DeepSeek-V2-Lite-Chat (MLA+MoE, deepseek2) mradermacher'


def _tensor_shapes(path):
    reader = gguf.GGUFReader(str(path))
    return {tensor.name: tuple(int(x) for x in tensor.shape) for tensor in reader.tensors}


def _header(path):
    reader = gguf.GGUFReader(str(path))
    out = {}
    for key, field in reader.fields.items():
        try:
            out[key] = field.contents()
        except Exception:  # noqa: BLE001 - a field we cannot read is not a fact
            continue
    return out


def check_v2lite(record, work, layers):
    """The recorded real names/widths, and the refusal the q-LoRA table gives."""
    if record is None:
        return {'check': 'v2lite-recorded', 'ok': False,
                'detail': f'no {V2LITE_FAMILY!r} entry in the recorded report'}
    rows = []
    geometry = dict(V2LITE, layers=layers)
    path = work / 'v2lite-full-rank.gguf'
    write_mla(path, geometry=geometry, full_rank_query=True)
    shapes = _tensor_shapes(path)
    header = _header(path)
    report = verify_read('mla', path)

    # 1. The header facts the record states.
    kv_lora = header.get('deepseek2.attention.kv_lora_rank')
    rows.append({'fact': 'kv_lora_rank', 'recorded': 512, 'fixture': kv_lora,
                 'ok': kv_lora == 512})
    rows.append({'fact': 'q_lora_rank key absent', 'recorded': True,
                 'fixture': 'deepseek2.attention.q_lora_rank' not in header,
                 'ok': 'deepseek2.attention.q_lora_rank' not in header})
    rows.append({'fact': 'gguf architecture', 'recorded': record['gguf_architecture'],
                 'fixture': report['gguf_architecture'],
                 'ok': report['gguf_architecture'] == record['gguf_architecture']})
    # 2. The one width the record states outright.
    attn_q = shapes.get('blk.0.attn_q.weight')
    rows.append({'fact': 'blk.0.attn_q ne', 'recorded': [2048, 3072],
                 'fixture': list(attn_q or ()), 'ok': list(attn_q or ()) == [2048, 3072]})
    # 3. Every name the record's missing list says the real file does NOT carry
    #    must be absent here too, and the names it says are present must resolve.
    recorded_missing = record.get('mla_missing_all_names') or []
    present_names = ('attn_q', 'attn_kv_a_mqa', 'attn_kv_a_norm', 'attn_kv_b', 'attn_output')
    absent_ok = not any(name in shapes for name in recorded_missing)
    rows.append({'fact': 'recorded missing names absent', 'recorded': len(recorded_missing),
                 'fixture_matches': absent_ok, 'ok': absent_ok})
    for name in present_names:
        full = f'blk.0.{name}.weight'
        rows.append({'fact': full, 'recorded': 'present (resolved in the real report)',
                     'fixture': list(shapes.get(full, ())), 'ok': full in shapes})
    rows.append({'fact': 'recorded missing_count', 'recorded': record['verify_read']['mla']['missing_count'],
                 'fixture_computes': len(recorded_missing), 'ok': len(recorded_missing) == 54})

    # 4. The new table verifies it.
    resolved = set(report['resolved']['read']) | set(report['resolved']['write'])
    rows.append({'fact': 'verify-read ok', 'recorded': False, 'fixture': report['ok'],
                 'ok': report['ok'] is True and report['variant'] == 'full-rank-query'})
    for name in present_names:
        rows.append({'fact': f'resolved {name}', 'recorded': 'resolved',
                     'fixture': f'blk.{{layer}}.{name}' in resolved,
                     'ok': f'blk.{{layer}}.{name}' in resolved})

    # 5. The q-LoRA table on the same artifact reproduces the recorded refusal.
    #    This is the pre-change declaration: every base row plus the q_a/q_a_norm/
    #    q_b trio, with those three required on every block.
    mla = LAYOUTS['mla']
    lora_rows = tuple(mla['tensors']) + tuple(mla['variants']['q-lora']['tensors'])
    lora_only = {'family': 'mla', 'layer_kinds': ('mla',),
                 'gguf_architectures': mla['gguf_architectures'],
                 'tensors': lora_rows, 'groups': (),
                 'required_by_kind': {'mla': ('blk.{layer}.attn_q_a', 'blk.{layer}.attn_q_b')}}
    old = verify_read(lora_only, path)
    exact = record.get('exact_error')
    rows.append({'fact': 'q-LoRA table refusal', 'recorded': exact,
                 'fixture': old.get('refusal'),
                 'ok': old['ok'] is False and old.get('refusal') == exact})
    return {'check': 'v2lite-recorded', 'ok': all(row['ok'] for row in rows),
            'fixture': str(path), 'layers': layers, 'rows': rows,
            'note': ('real attention geometry and names; FFN widths are toy and '
                     'the layer count is a --layers subset of the recorded 27')}


def check_q_lora_variant(work):
    """The q-LoRA path still verifies: synthetic only, no real artifact exists."""
    path = work / 'mla-q-lora.gguf'
    write_mla(path)
    report = verify_read('mla', path)
    shapes = _tensor_shapes(path)
    rows = [
        {'fact': 'verify-read ok', 'fixture': report['ok'], 'ok': report['ok'] is True},
        {'fact': 'variant', 'fixture': report['variant'], 'ok': report['variant'] == 'q-lora'},
        {'fact': 'attn_q_a resolved',
         'fixture': list(shapes.get('blk.0.attn_q_a.weight', ())),
         'ok': 'blk.{layer}.attn_q_a' in report['resolved']['read']},
        {'fact': 'attn_q_b resolved',
         'fixture': list(shapes.get('blk.0.attn_q_b.weight', ())),
         'ok': 'blk.{layer}.attn_q_b' in report['resolved']['write']},
        {'fact': 'no full-rank attn_q declared', 'fixture': 'blk.{layer}.attn_q' in report['declared']['read'],
         'ok': 'blk.{layer}.attn_q' not in report['declared']['read']},
    ]
    return {'check': 'q-lora-variant-synthetic', 'ok': all(row['ok'] for row in rows),
            'rows': rows,
            'note': 'no real q-LoRA artifact was read on the box; this is a fixture'}


def check_discovery(recorded, work):
    """One passed qwen35/qwen3next report marks only its own architectures."""
    hybrid = verify_read('hybrid', _write_hybrid(work))
    rows = []
    for entry in recorded:
        arch = entry.get('gguf_architecture')
        old = entry.get('discovery_read_verified_architectures') or []
        if not old:
            continue
        report = dict(hybrid, gguf_architecture=arch)
        new = sorted(name for name in old
                     if discovery_status(name, {'hybrid-linear-full': report})['status']
                     == 'read_verified')
        expected = [name for name in ('qwen3_5', 'qwen3_5_text')] if arch == 'qwen35' \
            else ['qwen3_next']
        rows.append({'artifact_architecture': arch, 'recorded_labelled': old,
                     'now_labelled': new, 'expected': expected, 'ok': new == expected})
        for sibling in set(old) - set(expected):
            status = discovery_status(sibling, {'hybrid-linear-full': report})
            rows.append({'artifact_architecture': arch, 'sibling': sibling,
                         'status': status['status'],
                         'ok': status['status'] != 'read_verified'})
    return {'check': 'discovery-per-architecture', 'ok': bool(rows) and all(r['ok'] for r in rows),
            'rows': rows,
            'note': 'the recorded lists are what the old code produced; the new lists are narrower'}


def _write_hybrid(work):
    from jdewitt.layoutfixtures import write_hybrid
    path = work / 'hybrid.gguf'
    write_hybrid(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=(__doc__ or '').splitlines()[0])
    parser.add_argument('--recorded', type=Path, default=DEFAULT_RECORDED)
    parser.add_argument('--work-dir', type=Path, default=None)
    parser.add_argument('--layers', type=int, default=2,
                        help='decoder blocks in the V2-Lite fixture (recorded real file: 27)')
    parser.add_argument('--keep', action='store_true', help='keep the work directory')
    args = parser.parse_args()

    work = args.work_dir or Path(tempfile.mkdtemp(prefix='mla-reconcile-'))
    work.mkdir(parents=True, exist_ok=True)
    document = json.loads(args.recorded.read_text())
    record = next((row for row in document['results']
                   if row.get('family') == V2LITE_FAMILY), None)
    checks = [check_v2lite(record, work, args.layers),
              check_q_lora_variant(work),
              check_discovery(document['results'], work)]
    ok = all(check['ok'] for check in checks)
    print(json.dumps({'ok': ok, 'recorded': str(args.recorded), 'work_dir': str(work),
                      'checks': checks,
                      'note': ('no model, no GPU: the real artifact is not re-read; its '
                               'recorded names and widths are checked against a fixture '
                               'written at those widths')},
                     indent=1, sort_keys=False))
    if not args.keep and args.work_dir is None:
        shutil.rmtree(work, ignore_errors=True)
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
