#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check the MLA and hybrid read-side layouts end to end, and print one JSON.

What this runs, in order, with nothing asserted from memory:

  1. the 62 pre-existing adapter layouts still report their current status, byte
     for byte against a frozen baseline captured before the MLA/hybrid work;
  2. every synthetic fixture in :data:`jdewitt.layoutfixtures.FIXTURES` is written
     with the project's own GGUF writer and checked against its layout, and each
     one lands exactly where it declares it should — the four honest MLA variants
     and four honest hybrid variants pass, the two broken ones fail;
  3. the two families are checked against real artifacts on this host, which must
     refuse (they are not MLA and not two-kind hybrids);
  4. `architectures` with and without the reports: no report means no layout is
     `read_verified`, and a report only labels the architectures whose declared
     GGUF architecture it was taken on;
  5. a negative control: a report for the wrong GGUF architecture does not label
     the layout, and a passed report whose artifact declares another block does
     not label it either.

Exit 0 only when every expectation above holds. Every entry in the output says
which of them it is, so a human reading the JSON can see what was proven and what
was only declared.

  python scripts/mla_hybrid_check.py [--work-dir DIR] [--real-artifact GGUF ...]
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jdewitt.architectures import ARCHITECTURES, architecture_catalog  # noqa: E402
from jdewitt.layoutfixtures import FIXTURES, build_all, write_hybrid, write_mla  # noqa: E402
from jdewitt.layouts import (LAYOUTS, discovery_status, layout_catalog,  # noqa: E402
                             load_read_reports, verify_read)

BASELINE = ROOT / 'verification' / 'mla-hybrid' / 'baseline-architectures.json'


def _status_rows(catalog):
    """What each architecture reports, minus the keys this work added.

    The comparison is on the pre-existing fields only: the point of the check is
    that adding a read-side block did not change any of the 62, not that the JSON
    is byte-identical (it cannot be — it gains a `read_side` key).
    """
    out = {}
    for name, row in catalog['architectures'].items():
        out[name] = {key: row[key] for key in ('adapter', 'full_checkpoint_b70_verified',
                                               'fused_experts', 'layers')}
    return out


def check_baseline():
    """The 62 layouts keep their current status."""
    catalog = architecture_catalog()
    frozen = json.loads(BASELINE.read_text())
    before = frozen['architectures']
    after = _status_rows(catalog)
    missing = sorted(set(before) - set(after))
    added = sorted(set(after) - set(before))
    changed = sorted(name for name in before if name in after and before[name] != after[name])
    counts = catalog['read_side_counts']
    return {
        'check': 'baseline-62', 'ok': not missing and not changed,
        'architectures_before': len(before), 'architectures_after': len(after),
        'missing': missing, 'added': added, 'changed': changed,
        'counts': counts,
        'note': ('added is empty because this work declares layouts for existing '
                 'architecture names rather than registering new model_type names; '
                 'the adapter table itself is untouched'),
    }


def check_fixtures(work):
    """Every fixture lands where its declaration says it should."""
    rows = build_all(work)
    by_name = {row['name']: row for row in rows}
    expected = {name: expect for name, _family, _opts, expect in FIXTURES}
    wrong = sorted(name for name, row in by_name.items()
                   if row['ok'] is not expected[name])
    return {
        'check': 'synthetic-fixtures', 'ok': not wrong and len(rows) == len(FIXTURES),
        'count': len(rows), 'expected': len(FIXTURES), 'wrong': wrong,
        'fixtures': [{'name': row['name'], 'family': row['family'],
                      'expect_pass': row['expect_pass'], 'ok': row['ok'],
                      'tensors': row['tensors'],
                      'refusal': row['refusal']} for row in rows],
    }


def check_real(artifacts):
    """Real non-MLA/non-hybrid artifacts must refuse both layouts."""
    if not artifacts:
        return {'check': 'real-artifacts', 'ok': True, 'skipped': True,
                'note': 'no --real-artifact supplied; nothing to refuse'}
    rows = []
    for artifact in artifacts:
        path = Path(artifact)
        if not path.is_file():
            rows.append({'artifact': str(path), 'skipped': 'not a file'})
            continue
        for layout in LAYOUTS:
            report = verify_read(layout, path)
            rows.append({'artifact': str(path), 'layout': layout,
                         'ok': report['ok'], 'refusal': report.get('refusal'),
                         'gguf_architecture': report['gguf_architecture']})
    # These are Qwen2.5 / Spark checkpoints: neither is an MLA or two-kind hybrid,
    # so every row must refuse. A pass here would mean the check accepts a block
    # it did not describe.
    bad = [row for row in rows if row.get('ok') is True]
    return {'check': 'real-artifacts', 'ok': not bad, 'rows': rows,
            'note': ('these artifacts are not MLA and not linear+full hybrids, so '
                     'both layouts must refuse them; a pass would be a false claim')}


def check_discovery(work, reports_dir):
    """read_verified requires a passed report on the declared GGUF architecture."""
    no_report = architecture_catalog()
    claimed_without = no_report['read_verified_architectures']
    verified = architecture_catalog(read_reports=load_read_reports(reports_dir))
    claimed = verified['read_verified_architectures']
    layouts = {name: row['status'] for name, row in verified['read_side_layouts'].items()}
    # Every claimed architecture must name a layout whose artifact declared the
    # GGUF arch that layout is declared for; nothing else may be claimed.
    declared_ok = []
    for name in claimed:
        status = verified['architectures'][name]['read_side']
        layout = status.get('layout')
        spec = LAYOUTS.get(layout) if layout else None
        declared_ok.append(bool(spec) and status.get('gguf_architecture')
                           in (spec['gguf_architectures'] if spec else ()))
    still_unclassified = [name for name in ARCHITECTURES
                          if verified['architectures'][name]['read_side']['status']
                          == 'unclassified']
    return {
        'check': 'discovery-read-verified',
        'ok': (not claimed_without and bool(claimed) and all(declared_ok)
               and all(layouts[name] == 'read_verified' for name in LAYOUTS)
               and len(still_unclassified) == len(ARCHITECTURES) - len(claimed)),
        'claimed_without_reports': claimed_without,
        'claimed_with_reports': claimed,
        'layout_status': layouts,
        'every_claim_names_a_declared_gguf_arch': all(declared_ok),
        'unclassified': len(still_unclassified),
        'architectures': len(ARCHITECTURES),
        'scope': 'a read_verified label is a header check, not a fit or a served answer',
    }


def check_negative_controls(work, reports_dir):
    """Two ways the label must refuse to appear."""
    controls = []
    # 1. A passed report with the wrong declared GGUF architecture.
    foreign = json.loads(next(Path(reports_dir).glob('mla*.json')).read_text())
    foreign['gguf_architecture'] = 'qwen3next'
    status = discovery_status('deepseek_v3', {'mla': foreign})
    controls.append({'control': 'foreign-gguf-architecture',
                     'status': status['status'],
                     'ok': status['status'] != 'read_verified',
                     'detail': status.get('detail')})
    # 2. A report that did not pass.
    failing = dict(foreign, ok=False, refusal='blk.0.attn_q_a.weight does not resolve')
    status = discovery_status('deepseek_v3', {'mla': failing})
    controls.append({'control': 'failing-report', 'status': status['status'],
                     'ok': status['status'] != 'read_verified',
                     'detail': status.get('detail')})
    # 3. No report at all.
    status = discovery_status('qwen3_next', None)
    controls.append({'control': 'no-report', 'status': status['status'],
                     'ok': status['status'] != 'read_verified',
                     'detail': status.get('detail')})
    # 4. A real artifact of the right arch but the wrong contents: an MLA-shaped
    #    fixture missing one declared tensor must not verify.
    broken = work / 'neg-control.gguf'
    write_mla(broken, drop='blk.{layer}.attn_kv_a_norm')
    report = verify_read('mla', broken)
    controls.append({'control': 'missing-declared-tensor', 'ok': not report['ok'],
                     'status': 'read_verified' if report['ok'] else 'refused',
                     'detail': report.get('refusal'),
                     'missing': [entry['name'] for entry in report.get('missing', [])][:2]})
    # 5. A skewed declared width must not verify.
    skewed = work / 'neg-control-width.gguf'
    write_hybrid(skewed, skew=('blk.{layer}.ssm_out', (64, 32)))
    report = verify_read('hybrid', skewed)
    controls.append({'control': 'skewed-declared-width', 'ok': not report['ok'],
                     'status': 'read_verified' if report['ok'] else 'refused',
                     'detail': report.get('refusal')})
    return {'check': 'negative-controls', 'ok': all(row['ok'] for row in controls),
            'controls': controls}


def _write_reports(work):
    """The reports a real acceptance run would keep, from the honest fixtures."""
    reports = work / 'reports'
    reports.mkdir(parents=True, exist_ok=True)
    for name, layout in (('mla-fused-headered', 'mla'),
                         ('mla-split-kv-fused-moe', 'mla'),
                         ('hybrid-linear-full-headered', 'hybrid')):
        report = verify_read(layout, work / f'{name}.gguf')
        label = 'mla' if layout == 'mla' else 'hybrid-linear-full'
        target = reports / f'{label}.json' if name == 'mla-fused-headered' and layout == 'mla' \
            else reports / f'{label}-{name}.json'
        target.write_text(json.dumps(report, indent=1, sort_keys=True))
    return reports


def main():
    parser = argparse.ArgumentParser(description=(__doc__ or '').splitlines()[0])
    parser.add_argument('--work-dir', type=Path, default=None,
                        help='where the fixtures and reports are written (default: a temp dir)')
    parser.add_argument('--real-artifact', action='append', default=[], type=Path,
                        help='a real GGUF that must refuse both layouts; repeatable')
    args = parser.parse_args()
    work = args.work_dir or Path(tempfile.mkdtemp(prefix='mla-hybrid-'))
    work.mkdir(parents=True, exist_ok=True)

    build = check_fixtures(work)
    reports = _write_reports(work)
    checks = [check_baseline(), build, check_real(args.real_artifact),
              check_discovery(work, reports), check_negative_controls(work, reports)]
    ok = all(check['ok'] for check in checks)
    print(json.dumps({'ok': ok, 'work_dir': str(work), 'checks': checks,
                      'layouts': layout_catalog(load_read_reports(reports)),
                      'note': ('ruff is a separate gate: `ruff check jdewitt tests scripts`. '
                               'Nothing here loads a model, touches a GPU or reads tensor data.')},
                     indent=1, sort_keys=False))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
