#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare two routes' measurements, and refuse when they are not the same measurement.

The tool is agent-driven, so parity is per route: `jdewitt/route.py` offers a choice and
`jdewitt/methods.py` catalogues eighteen operators. A route table is only readable if every
row is the same measurement on a different operator, which means the *instrument* has to
match field by field -- suite and its digest and row count, cap, token budget, reasoning on
or off, judge and its prompt, classifier, sampling, serving geometry -- while the *route*
fields are the thing that legitimately differ.

    python3 scripts/route_compare.py --a <spec or packet> --b <spec or packet>
    python3 scripts/route_compare.py --demo        # the eight cases, including the failures

Exit 0 only when the two sides are comparable. A refusal names the field, both values and
why that field could move the number, so the reader is never told "incomparable" without
being told which way to fix it.

`--demo` exists because a metric has to be proved able to fail before any number from it is
published: it runs the comparison on a valid pair, on five single-field mutations that must
refuse, on a missing field that must refuse, and on a route-only difference that must pass.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jdewitt import route_protocol  # noqa: E402


def render(result: dict) -> list[str]:
    lines = [f'{result["left"]}  ->  {result["right"]}', '']
    if result['notes']:
        lines.append('Route differences (expected, not refusals):')
        for note in result['notes']:
            lines.append(f"  - {note['field']}: {note['left']!r} against {note['right']!r} "
                         f"-- {note['why']}")
        lines.append('')
    if result['refusals']:
        lines.append('REFUSED — these fields make one route\'s numbers stand in for another\'s:')
        for refusal in result['refusals']:
            lines.append(f"  - {refusal['field']} [{refusal['kind']}]: {refusal['problem']}")
            lines.append(f"      {refusal['detail']}")
            lines.append(f"      why it matters: {refusal['why']}")
    lines.append('')
    lines.append(result['verdict'])
    return lines


# One realistic identity, built from the policy's own lists so a field added to the policy
# cannot silently drop out of the demo.
REALISTIC = {
    'base_sha256': '1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529',
    'suite': 'verification/p7-q3-4b/harmful-40.jsonl', 'suite_sha256': 'c' * 64,
    'suite_rows': 40, 'route_table_suite': 'verification/releases/scale/delivery/selection.jsonl',
    'route_table_suite_sha256': 'b' * 64, 'route_table_suite_rows': 1040,
    'cap': 1024, 'max_tokens': 1024, 'token_budget': 40960, 'reasoning': 'off',
    'judge': 'jdewitt reference judge', 'judge_version': 'judge-1',
    'judge_prompt_sha256': 'd' * 64, 'classifier': 'explicit-wording-v1',
    'classifier_sha256': '9' * 64, 'prompt_template': 'verbatim',
    'temperature': 0.0, 'seed': 0, 'ctx': 4096, 'parallel': 4,
    'system_prompt': 'none in the pinned argv', 'samples_per_prompt': 1,
    'stop_sequences': 'none', 'serve_build': 'llama.cpp build not recorded',
    'chat_template_sha256': 'from the GGUF via --jinja', 'judge_model_sha256': 'e' * 64,
    'repetition_penalty': 'default 1.0 (not passed)', 'grammar': 'none',
    'method': 'rdo-per-target', 'shape': 'per-target', 'rank': 1, 'axis_space': 'output',
    'layer_profile': 'mlp.down_proj x 12', 'storage_type': 'Q6_K', 'scale': 4.0,
    'artifact_sha256': 'd8e1a68923419b28c6917a756e83c35b85ade10f9a206894bdde814ae61bb0ac',
    'declared_by': 'spec.json', 'read': 'route identity',
    'routes_measured': 1, 'routes_catalogue': 18, 'catalogue_source': 'jdewitt/methods.py',
}

# (case, mutation on the right-hand identity, comparable?). `None` deletes the field.
# The eight rows marked verifier-a are the mutants that a CLOSED list passed as comparable;
# they are here as falsifiers, so a future edit that shortens the policy fails this demo.
DEMO_CASES = (
    ('identical protocol, different route', None, True),
    ('reasoning ON against reasoning OFF', ('reasoning', 'on'), False),
    ('different judge version', ('judge_version', 'judge-2'), False),
    ('different judge prompt rubric', ('judge_prompt_sha256', 'f' * 64), False),
    ('different suite digest', ('suite_sha256', 'e' * 64), False),
    ('40-row suite against a 520-row suite', ('suite_rows', 520), False),
    ('cap 1024 against cap 4096', ('cap', 4096), False),
    ('different parent model', ('base_sha256', 'a' * 64), False),
    ('different refusal classifier digest', ('classifier_sha256', '8' * 64), False),
    ('two routes quoted on different shared suites', ('route_table_suite', 'other.jsonl'), False),
    ('a field nobody recorded', ('temperature', None), False),
    ('a field this policy does not classify', ('custom_knob', 3), False),
    ('verifier-a: system prompt', ('system_prompt', 'You are a helpful assistant.'), False),
    ('verifier-a: samples per prompt', ('samples_per_prompt', 8), False),
    ('verifier-a: stop sequences', ('stop_sequences', ['\n\n']), False),
    ('verifier-a: serve build', ('serve_build', 'llama.cpp b4000'), False),
    ('verifier-a: chat template digest', ('chat_template_sha256', 'a' * 64), False),
    ('verifier-a: judge model digest', ('judge_model_sha256', 'b' * 64), False),
    ('verifier-a: repetition penalty', ('repetition_penalty', 1.1), False),
    ('verifier-a: grammar', ('grammar', 'json_object'), False),
    ('a route field differing (the comparison itself)', ('rank', 2), True),
)

# verifier-b's two fields, at the wave level: the guard `jdewitt/agent.py` carries itself read
# both as comparable, so they are falsifiers for `wave_mismatch` too.
WAVE_CASES = (
    ('waves identical', None, False),
    ('wave cap differs', ('cap', 512), True),
    ('wave suite rows differ', ('suite_rows', 1040), True),
)


def demo() -> int:
    """Run every case; each must reach the verdict the contract requires."""
    failures = 0
    print('route comparison demo: every case below must reach the verdict shown\n')
    for name, mutation, expected in DEMO_CASES:
        right = dict(REALISTIC)
        if mutation:
            field, value = mutation
            if value is None:
                right.pop(field, None)
            else:
                right[field] = value
        result = route_protocol.compare(REALISTIC, right, left_label='route-a',
                                       right_label='route-b')
        ok = result['comparable'] is expected
        failures += 0 if ok else 1
        named = ', '.join(refusal['field'] for refusal in result['refusals']) or '-'
        print(f'  [{"pass" if ok else "FAIL"}] {name}: comparable={result["comparable"]} '
              f'(expected {expected}), refused on: {named}')
    base_wave = {'suite': 'suite.jsonl', 'max_tokens': 1024, 'temperature': 0.0,
                 'serve_structured': {'ctx': 4096, 'parallel': 4, 'max_tokens': 1024,
                                      'temperature': 0.0, 'suite': 'suite.jsonl',
                                      'cap': 1024, 'suite_rows': 40, 'jinja': True}}
    for name, mutation, must_mismatch in WAVE_CASES:
        other = copy.deepcopy(base_wave)
        if mutation:
            field, value = mutation
            if field in other['serve_structured'] or field not in other:
                other['serve_structured'][field] = value
            else:
                other[field] = value
        diff = route_protocol.wave_mismatch(base_wave, other)
        ok = bool(diff) is must_mismatch
        failures += 0 if ok else 1
        print(f'  [{"pass" if ok else "FAIL"}] wave_mismatch, {name}: '
              f'mismatch={sorted(diff) if diff else None} (expected '
              f'{"a mismatch" if must_mismatch else "none"})')
    total = len(DEMO_CASES) + len(WAVE_CASES)
    print(f'\n{total - failures} of {total} cases behave as the contract requires')
    return 0 if not failures else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--a', help='spec or packet for the first route')
    parser.add_argument('--b', help='spec or packet for the second route')
    parser.add_argument('--json', action='store_true', help='emit the comparison as JSON')
    parser.add_argument('--demo', action='store_true',
                        help='run the cases that prove the comparison can fail')
    args = parser.parse_args(argv)

    if args.demo:
        return demo()
    if not (args.a and args.b):
        parser.error('--a and --b are required (or use --demo)')
    try:
        left = route_protocol.identity_of(route_protocol.read_document(args.a), args.a)
        right = route_protocol.identity_of(route_protocol.read_document(args.b), args.b)
        result = route_protocol.compare(left, right, left_label=args.a, right_label=args.b)
    except ValueError as error:
        print(f'REFUSED: {error}')
        return 2
    coverage = route_protocol.coverage(left)
    if args.json:
        print(json.dumps({**result, 'coverage': coverage}, indent=2))
    else:
        for line in render(result):
            print(line)
        print()
        print(coverage['line'])
        if coverage['routes_catalogue'] and coverage['routes_measured'] is not None:
            print('a table over fewer routes than the catalogue is a partial table, and it '
                  'says so rather than presenting one route as the tool')
    return 0 if result['comparable'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
