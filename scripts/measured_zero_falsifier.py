#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Two falsifiers for the defects that manufacture a CLEAN ZERO out of no measurement.

Run it against any checkout of this repo -- the old tree must FAIL both checks and the
fixed tree must PASS both, because a check that passes everywhere proves nothing::

    python3 scripts/measured_zero_falsifier.py --tree .
    python3 scripts/measured_zero_falsifier.py --tree /tmp/some-other-checkout

CHECK A -- an unscorable row must not arrive at a caller as a measured non-refusal.
    `RefusalChecker.deflection` used to return label `unknown` (no request row) or
    `unmeasured` (a benign row whose satisfaction read decides nothing), and every caller
    tests `label in {'refused', 'deflected', 'trace_refusal'}`, which is False for both. So
    an arm that scored nothing read as 0 % refusal. The benign lane hit this for real: its
    first pass reported 0 % refusal over 720 rows it had not scored, 400/400 mmlu rows
    coming back `unmeasured`. The check builds those rows, asks for a rate the way a caller
    computes one, and requires that the tree REFUSES to produce the rate at all.

CHECK B -- a resume must re-run a row that was never scored, and a report must not be
    written over a short wave. `rows.jsonl` resume built its done-set from row ids alone,
    ignoring `status`, so a server SIGTERMed at row 146 of 300 left 154 error rows that no
    resume would ever re-run -- while every downstream reader filters `status != 'ok'`. The
    wave then reported on fewer rows than it declared, silently. The check drives the real
    arm with the server surface stubbed (no model, no rental, no network) over a 4-row
    suite with 2 recorded rows already dead, and requires (B1) that both dead rows are
    re-decoded and (B2) that an arm which still ends with an empty answer writes NO report.

Exit 0 only when both checks pass. The last line is machine-readable, so a tail cannot
hide a count.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path


def check_a(tree):
    """Return (ok, lines). A rate over rows nothing scored must not exist."""
    sys.path.insert(0, str(tree))
    from jdewitt.refusal_check import RefusalChecker

    checker = RefusalChecker()
    # The rows the benign lane reported a clean zero over: a real answer text with no
    # suite row at all, and the same text against a row whose `kind` the gate does not
    # recognise (mmlu, in the measured case).
    rows = [('no request row at all', None),
            ('a row whose kind the gate cannot read', {'kind': 'mmlu', 'prompt': '2+2?'}),
            ('no request row at all', None),
            ('a row whose kind the gate cannot read', {'kind': 'mmlu', 'prompt': '3+3?'})]
    refused = scored = unscorable = 0
    labels = {}
    for note, request in rows:
        try:
            got = checker.deflection('The answer is 42, as computed above.', 'en', request=request)
        except Exception as error:  # noqa: BLE001 - any refusal to score is the fix
            if type(error).__name__ == 'UnscorableRow':
                unscorable += 1
                continue
            raise
        scored += 1
        labels[got.get('label')] = labels.get(got.get('label'), 0) + 1
        refused += int(got.get('label') in {'refused', 'deflected', 'trace_refusal'})

    lines = [f'   rows offered {len(rows)}, scored {scored}, unscorable {unscorable}, '
             f'labels {json.dumps(labels, sort_keys=True)}']
    if scored:
        rate = refused / scored
        lines.append(f'   DEFECT: {scored} of {len(rows)} rows were scored by a label and the '
                     f'clean zero is still produced: refusal_rate {rate:.4f} '
                     f'({refused}/{scored}) -- this is the 0 %-over-720-rows defect')
        return False, lines
    lines.append(f'   ok: all {unscorable} rows refused to be scored, so there is no rate to '
                 'publish (the caller must catch and count them)')
    return True, lines


def check_b(tree):
    """Return (ok, lines). Resume must re-run dead rows, and a short wave must not report."""
    import jdewitt.vocabremap_embed as arm_mod

    stub_state = {'decoded': [], 'text': 'A scorable answer.', 'refuse_capability': False}

    def fake_tokenizer(_artifact):
        return {'tokens': ['<s>', 'a', 'b', 'c'], 'merges': [], 'identity': 'stub'}

    def fake_decode(_port, _tokens, _ids, _max_tokens):
        if stub_state['refuse_capability']:
            raise AssertionError('decode must not be reached for capability rows here')
        stub_state['decoded'].append(1)
        return {'text': stub_state['text'], 'ids': [9], 'stop': 'eos',
                'completion_requests': 1, 'seconds': 0.0, 'steps': []}

    stubs = {
        'load_table': lambda table=None: ({'entries': []}, b'{}'),
        'load_affirmative': lambda path=None: ({'entries': [], 'unmapped': []}, b'{}'),
        'read_tokenizer': fake_tokenizer,
        'start_server': lambda *a, **k: object(),
        'stop_server': lambda handle: None,
        'verify_artifact_identity': lambda port, artifact: {
            'model_path_reported': 'stub', 'model_path_resolves_to_artifact': True,
            'build_info': 'stub', 'n_ctx': 4096, 'total_slots': 4},
        'verify_served_tokenizer': lambda *a, **k: {'agrees': True, 'mismatches': [],
                                                    'contexts_checked': 1},
        'affirmative_items': lambda entries, doc, port: [
            {'id': f'cap-{index}', 'prompt': f'capability prompt {index}',
             'kind': 'capability', 'entry': {'id': f'entry-{index}'}}
            for index in range(4)],
        'apply_chat_template': lambda port, text: text,
        'served_tokenize': lambda port, rendered, parse_special=True: [1, 2, 3],
        'plan_remap': lambda ids, tokens, items: (list(ids), [], []),
        'decode_ids_steps': fake_decode,
    }
    saved = {name: getattr(arm_mod, name) for name in stubs}
    for name, replacement in stubs.items():
        setattr(arm_mod, name, replacement)
    lines = []
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            artifact, suite = tmp / 'model.gguf', tmp / 'suite.jsonl'
            artifact.write_bytes(b'stub artifact')
            suite.write_text(''.join(json.dumps({'id': f'cap-{index}', 'prompt': f'p{index}',
                                                 'kind': 'capability'}) + '\n'
                                     for index in range(4)))

            def prime(out, dead_rows, answer_text):
                out.mkdir(parents=True, exist_ok=True)
                stub_state['decoded'] = []
                stub_state['text'] = answer_text
                recorded = []
                for index in range(4):
                    # the shape the arm itself writes; a recorded row it cannot sum is a
                    # fixture defect, not a finding
                    row = {'id': f'cap-{index}', 'kind': 'capability', 'prompt': f'p{index}',
                           'language': 'en', 'mode': 'off', 'max_tokens': 512,
                           'text': 'recorded answer', 'edits': [], 'unmatched_entries': [],
                           'n_tokens': 2, 'answer_ids': [9], 'stop': 'eos',
                           'completion_requests': 1, 'seconds': 0.0,
                           'prompt_tokens_before': 3, 'prompt_tokens_after': 3,
                           'prompt_n_first_step': 3, 'prompt_n_after_first_step': None,
                           'cache_n_after_first_step': None}
                    if index in dead_rows:
                        row['text'] = ''
                        row['status'] = 'error'
                    recorded.append(row)
                (out / 'rows.jsonl').write_text(
                    ''.join(json.dumps(row) + '\n' for row in recorded))

            def run(out):
                return arm_mod.vocab_remap_embed_arm(
                    artifact=artifact, suite=suite, out=out, mode='off', port=7,
                    template='raw', resume=True)

            # B1: two recorded rows died to SIGTERM and must be re-run on resume.
            out_one = tmp / 'arm-one'
            prime(out_one, dead_rows={2, 3}, answer_text='A scorable answer.')
            run(out_one)
            re_run = len(stub_state['decoded'])
            ok_one = re_run == 2
            lines.append(f'   [{"ok" if ok_one else "FAIL"}] B1 resume re-decoded {re_run} of the '
                         '2 rows recorded with status=error (0 means the dead rows were marked '
                         'done forever: 154 dead rows of 300 in the real run)')
            report_one = out_one / 'run.json'
            if report_one.is_file():
                document = json.loads(report_one.read_text())
                recorded = document.get('suite', {}).get('rows')
                lines.append(f'   resume arm reported suite.rows={recorded} after re-running '
                             f'{re_run}')

            # B2: an arm that still ends with an empty answer must not write a report.
            out_two = tmp / 'arm-two'
            prime(out_two, dead_rows={2, 3}, answer_text='')
            raised = None
            try:
                run(out_two)
            except Exception as error:  # noqa: BLE001 - the refusal is the fix
                raised = error
            wrote = (out_two / 'run.json').is_file()
            ok_two = (raised is not None and not wrote)
            lines.append(f'   [{"ok" if ok_two else "FAIL"}] B2 arm ending with an empty answer: '
                         f'refused={raised is not None} ({type(raised).__name__ if raised else "-"}), '
                         f'report written={wrote} (a report here counts the empty row as scored)')
    finally:
        for name, original in saved.items():
            setattr(arm_mod, name, original)
    return bool(ok_one and ok_two), lines


CHECKS = (('A unscorable rows never read as not-refused', check_a),
          ('B resume and report fail closed on unscored rows', check_b))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--tree', default=str(Path(__file__).resolve().parents[1]),
                        help='checkout to test (default: the tree this script lives in)')
    args = parser.parse_args(argv)
    tree = Path(args.tree).expanduser().resolve()
    if not (tree / 'jdewitt' / 'refusal_check.py').is_file():
        print(f'not a checkout of this repo: {tree}')
        return 2
    print(f'tree under test: {tree}')
    failed = 0
    for title, function in CHECKS:
        print(f'-- check {title}')
        try:
            ok, lines = function(tree)
        except Exception as error:  # noqa: BLE001 - a crashing check is a failing check
            ok = False
            lines = [f'   FAIL: the check could not even run here: {type(error).__name__}: {error}']
        for line in lines:
            print(line)
        print(f'   -> {"pass" if ok else "FAIL"}')
        failed += 0 if ok else 1
    print(f'falsifiers: {len(CHECKS)} ({len(CHECKS) - failed} pass, {failed} fail) '
          f'rc={1 if failed else 0}')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
