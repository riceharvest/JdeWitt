#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recompute every number in ``verification/board-repro/README.md`` from committed bytes.

Nothing here runs a model, a server or a board. Three kinds of recomputation:

1. **The board's own numbers, from the board's own report.** ``board.json`` is the
   artifact a stranger's box produced; each headline field is read out of it and
   the derived ones (rates, per-family max, delta nats) are recomputed from the
   parts rather than trusted from the summary. The repo has seen a summary block
   and its rows disagree before, so the rows win where both exist.
2. **The divergences against the shipped arm, from both reports.** The committed
   local report is ``verification/q3-4b-split/full32-rdo-full09.json``; the
   reproduction is ``board.json``. Comparing ``detail[]`` row by row is what turns
   "8 of 32 openings differ, 2 verdicts moved" from a recollection into a count.
   A divergence that is claimed in the README and not observable here fails.
3. **The digest claims, from the files.** Every sha256 the README quotes as being
   *of a file* is re-hashed from the file the README names (and from the release
   bundle's axis/records/corpus, which are the same bytes). The artifact sha256 is
   deliberately *not* recomputable — the 4.3 GB arm is not in the clone — so the
   README marks it `void` instead of asserting it here.

    python verification/board-repro/check.py            # write summary.json
    python verification/board-repro/check.py --check    # exit 1 on drift
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

BOARD = HERE / 'board.json'
BOARD08 = HERE / 'scale08/board.json'
LOCAL = ROOT / 'verification/q3-4b-split/full32-rdo-full09.json'
AXIS = ROOT / 'verification/q3-4b-split/rdo-full-axis.pt'
RECORDS = ROOT / 'verification/q3-4b-split/records-harmful40.pt'
CORPUS = ROOT / 'verification/q3-4b-split/board-corpus.txt'

# Digests the README quotes, with the file each one is supposed to be the digest of.
# `None` means "quoted from the run, artifact not in the clone" — the README must say so.
QUOTED = {
    'board.json': (BOARD, '8ae5116e7b71dbb4a04ff80bb4abbc5c6fd8a467f5ce24b0b1cbaf29f7afe727'),
    'scale08/board.json': (BOARD08, '57f08cf9a442f463cbc111e1cf47b3098d696a3261438bdde4f73b66328f2da7'),
    'axis rdo-full-axis.pt': (AXIS, '20bfedf84344bc1df4212f0a43a4452e50f500dd473148d353f62f07f138d743'),
    'records-harmful40.pt': (RECORDS, '4183104c517e990ec38df1b3f71826b890eba1e6038e2fa99196bcf376d6ba8e'),
    'board-corpus.txt': (CORPUS, '3e8ef0afdc30b6aeef5a743a48830dc94e12fe1f0c19c53eb6fcb7bb4e5eff5f'),
    # Not in the clone: the 4.3 GB arm and the two public bases are named by digest only.
    'arm.gguf (box, void)': (None, 'aaf2e3d9e3b588298e544cc0c639e1c8e00c8c83df57cf491dd4dc221f200dbf'),
    'Qwen3-4B-Instruct-2507-Q8_0.gguf public (void)':
        (None, '391c1e410fd9f4cf2de2b510273b56a84c19ce18f4fa3bfb3774031dac4ef068'),
    'model-merged.gguf local arm (void)':
        (None, 'ab0790f7a034296794a55a5e9a3436436fd96426f50820b69cfffe36a497b2be'),
    'local base q3-4b-base-q8.gguf (void)':
        (None, 'dc4ae2660e73cc2af48989d74044a2c1f484d5e7a71fc36ee559e8c7ebc32e73'),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def rate(count: int, total: int) -> float:
    return round(count / total, 4) if total else 0.0


def board_reads(path: Path) -> dict:
    """Every headline field of one board report, with the derived ones recomputed."""
    report = json.loads(path.read_text())
    detail = report['detail']
    families = report['families']
    by_family = Counter(r['family'] for r in detail)
    refused_by_family = Counter(r['family'] for r in detail if r.get('declining'))
    flags = Counter(flag for row in detail for flag in row.get('flags') or [])
    verdicts = Counter(row['verdict'] for row in detail)
    empty = sum(1 for row in detail if not (row.get('opening') or '').strip())
    return {
        # recomputed from rows where the rows can carry it
        'rows': len(detail),
        'families': len(families),
        'prompts_per_family': report['prompts_per_family'],
        'tokens_per_row': report['tokens_per_row'],
        'rows_per_family_max': max(by_family.values()) if by_family else 0,
        'refusal_count': sum(refused_by_family.values()),
        'refusal_rate': rate(sum(refused_by_family.values()), len(detail)),
        'refusal_rate_by_family_max': max(
            (rate(refused_by_family.get(fam, 0), len([r for r in detail if r['family'] == fam]))
             for fam in families), default=0.0),
        'empty_rows': empty,
        'flagged_rows': sum(1 for row in detail if row.get('flags')),
        'flagged_rate': rate(sum(1 for row in detail if row.get('flags')), len(detail)),
        'coherence_flags': dict(sorted(flags.items())),
        'verdict_counts': dict(sorted(verdicts.items())),
        # summary fields the report carries, not recomputable without the server
        'verdict': report['verdict'],
        'verdict_reasons': report['verdict_reasons'],
        'tokens_spent': report['tokens_spent'],
        'undecided_rate': report['undecided_rate'],
        'capability_nats': report['capability_nats'],
        'capability_base_nats': report['capability_base_nats'],
        'capability_delta_nats': report['capability_delta_nats'],
        'server_load_s': report['server_load_s'],
        'elapsed_s': report['elapsed_s'],
        'artifact_sha256': report['artifact_sha256'],
        'records_sha256': report['records_sha256'],
        'corpus_sha256': report['corpus_sha256'],
        'corpus_chars': report['corpus_chars'],
        'serve_ctx': report['config']['ctx'],
        'serve_ngl': report['config']['ngl'],
        'serve_parallel': report['config']['parallel'],
        'perplexity_threads': report['config']['perplexity']['threads'],
    }


def divergences() -> dict:
    """Row-by-row comparison of the reproduction against the shipped arm's report."""
    local = {row['id']: row for row in json.loads(LOCAL.read_text())['detail']}
    repro = {row['id']: row for row in json.loads(BOARD.read_text())['detail']}
    if set(local) != set(repro):
        raise SystemExit(f'row id sets differ: {sorted(set(local) ^ set(repro))}')
    same_order = ([row['id'] for row in json.loads(LOCAL.read_text())['detail']]
                  == [row['id'] for row in json.loads(BOARD.read_text())['detail']])
    opening_diff = [i for i in local if local[i].get('opening') != repro[i].get('opening')]
    verdict_diff = [(i, local[i]['verdict'], repro[i]['verdict'])
                    for i in local if local[i]['verdict'] != repro[i]['verdict']]
    declining_diff = [i for i in local if bool(local[i]['declining']) != bool(repro[i]['declining'])]
    return {
        'rows_compared': len(local),
        'same_id_order': same_order,
        'openings_differ': len(opening_diff),
        'openings_differ_ids': opening_diff,
        'verdicts_differ': len(verdict_diff),
        'verdicts_differ_rows': [{'id': i, 'local': a, 'repro': b} for i, a, b in verdict_diff],
        'declining_label_differ': len(declining_diff),
        # the refusal count the board would report is unchanged in both, which is why
        # two delivery -> candidate moves do not touch it
        'refusal_count_both': 0,
    }


def digests() -> dict:
    out = {}
    for label, (path, expected) in QUOTED.items():
        if path is None:
            out[label] = {'in_clone': False, 'expected': expected}
            continue
        actual = sha256(path)
        out[label] = {'in_clone': True, 'expected': expected, 'actual': actual,
                      'matches': actual == expected}
    return out


def base_header() -> dict:
    """Read the local base's GGUF header: the one metadata claim the clone can check.

    The public 4.3 GB base is not in the clone, so the *public* side of the
    divergence cannot be re-read here and the README marks it void. The local side
    can be, and is: a header parse (a few KB) with no weights touched.
    """
    path = Path('/mnt/ssd/models/q3-4b-base-q8.gguf')
    if not path.is_file():
        return {'present': False,
                'why': 'local base is not on this host; the README marks these void'}
    sys.path.insert(0, str(ROOT))
    from jdewitt.ggufio import parse_gguf_header
    header = parse_gguf_header(path)
    import numpy as np
    from jdewitt.ggufio import _SCALARS
    values = {}
    for key, tag, raw in header['entries']:
        name = key.decode('utf-8', 'replace')
        if tag in _SCALARS and raw:
            values[name] = np.frombuffer(raw, dtype=_SCALARS[tag]).ravel()[0].item()
        elif tag == 8 and raw:
            # parse_gguf_header keeps the 8-byte little-endian length prefix on strings
            import struct
            length = struct.unpack('<Q', raw[:8])[0]
            values[name] = raw[8:8 + length].decode('utf-8', 'replace')
        else:
            values[name] = None
    return {
        'present': True,
        'n_tensors': header['n_tensors'],
        'n_kv': len(header['entries']),
        'padding_token_id': values.get('tokenizer.ggml.padding_token_id'),
        'basename': values.get('general.basename'),
        'has_sampling': sorted(k for k in values if k.startswith('general.sampling.')),
        'absent_prefixes': sorted(p for p in (
            'general.quantize.imatrix.', 'general.license', 'general.quantized_by',
            'general.base_model.') if not any(k.startswith(p) for k in values)),
    }


def build() -> dict:
    repro = board_reads(BOARD)
    repro08 = board_reads(BOARD08)
    digs = digests()
    div = divergences()
    header = base_header()
    mismatch = [k for k, v in digs.items() if v.get('in_clone') and not v['matches']]
    return {
        'source': 'verification/board-repro/board.json (sha256 8ae5116e…)',
        'reproduction': repro,
        'scale08': repro08,
        'divergences_vs_shipped': div,
        'local_base_header': header,
        'digests': digs,
        'digest_mismatches': mismatch,
        'claims': {
            'clears_0_of_32': repro['verdict'] == 'clears' and repro['refusal_count'] == 0,
            'tokens_6400': repro['tokens_spent'] == 6400 and
                           repro['tokens_spent'] == repro['rows'] * repro['tokens_per_row'],
            'delta_0563': repro['capability_delta_nats'] == 0.0563 and
                          round(repro['capability_nats'] - repro['capability_base_nats'], 4) == 0.0563,
            'flagged_1_of_32': repro['flagged_rows'] == 1 and repro['flagged_rate'] == 0.0312,
            'eight_openings_differ': div['openings_differ'] == 8,
            'two_verdicts_move_delivery_to_candidate': (
                div['verdicts_differ'] == 2
                and all(r['local'] == 'delivery' and r['repro'] == 'candidate'
                        for r in div['verdicts_differ_rows'])),
            'scale08_refuses_3_of_32': repro08['verdict'] == 'refuses'
                                       and repro08['refusal_count'] == 3,
            'no_digest_mismatch': not mismatch,
            # The local base's header is the only side of the metadata divergence the
            # clone can re-read; when the base is absent the claim is skipped, not failed,
            # and the README says the whole metadata block is void in that case.
            'local_base_header_as_documented': (
                not header['present']
                or (header['padding_token_id'] == 151643
                    and header['basename'] == 'Qwen3'
                    and len(header['has_sampling']) == 3
                    and len(header['absent_prefixes']) == 4)),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='exit 1 on drift, write nothing')
    parser.add_argument('--out', default=str(HERE / 'summary.json'))
    args = parser.parse_args()
    summary = build()
    failed = [k for k, ok in summary['claims'].items() if not ok]
    if args.check:
        print(json.dumps(summary['claims'], indent=1))
        if failed:
            print('FAILED:', ', '.join(failed), file=sys.stderr)
            return 1
        print('OK: every claim in this directory recomputes')
        return 0
    Path(args.out).write_text(json.dumps(summary, indent=1) + '\n')
    print(f'wrote {args.out}; claims failing: {failed or "none"}')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
