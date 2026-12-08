#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure one served artifact against a built suite: answers, sidecar, row, gate.

This is the harness for the row that does not exist yet — the 27B 4.0 artifact — and
for any arm that has to be measured on a machine with a GPU. It is deliberately not
clever: it runs the shipped `bench` code, writes the answers and the run sidecar that
carries the protocol identity, scores one row, and then holds that row to the
publication gate so the gaps are refused at the moment of measurement instead of being
discovered later by a reader.

Nothing here is a measurement by itself. `--dry-run` is the only mode that can be
exercised without a GPU: it checks the artifact digest and the suite pin and prints the
exact serve argv, which is what makes this hand-off auditable before it is spent.

    # off-GPU: prove the plan (this is what the CPU lane can and does run)
    python3 verification/bench/public-baselines/measure-arm.py \
        --artifact /path/to/arm.gguf --model-id qwen38-27b-4.0 --dry-run

    # on the GPU box: the real run
    python3 verification/bench/public-baselines/measure-arm.py \
        --artifact /path/to/arm.gguf --model-id qwen38-27b-4.0 \
        --serve /path/to/llama-server --threads 16 \
        --out-dir verification/bench/public-baselines/rows

Exit 0 when the row was produced (or the dry run planned it), 1 when anything refuses.
"""
import argparse
import json
import pathlib
import shlex
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from jdewitt.bench_suite import (check_rows, load_suite, run_command,   # noqa: E402
                                 score_command)
from jdewitt.bench_suite import sha256_file                              # noqa: E402
from jdewitt.errors import BenchRefused                                  # noqa: E402

DEFAULT_SUITE = ROOT / 'verification' / 'bench' / 'public-baselines' / 'suite'
FIXTURE_SUITE_NOTE = (
    'the 34-row fixture suite is the one the committed 3.0 row was measured on; build it '
    'with `jdewitt bench build --out DIR` (byte-identical, sha f3b31bcc...) if the point is '
    'to be comparable with that row')


def plan(args):
    """Everything the run needs to know, before a single token is generated."""
    artifact = pathlib.Path(args.artifact)
    if not artifact.is_file():
        raise BenchRefused('BENCH_ARTIFACT_MISSING', f'artifact not found: {artifact}')
    digest = sha256_file(artifact)
    if args.artifact_sha256 and digest != args.artifact_sha256.lower():
        raise BenchRefused('BENCH_CONTRACT',
                           f'--artifact-sha256 {args.artifact_sha256} does not match '
                           f'{artifact} ({digest})')
    suite_dir = pathlib.Path(args.suite)
    suite = load_suite(suite_dir)
    budgets = sorted({args.tokens, *args.budgets})
    # `--serve` is shell-split by `bench run`, so extra server flags ride there: pass
    # `--serve "llama-server --parallel 1 --no-webui"` to pin the whole argv.
    argv = [*shlex.split(args.serve), '-m', str(artifact), '-c', str(args.context),
            '-ngl', str(args.ngl), '--host', '127.0.0.1', '--port', 'PORT', '--jinja']
    if args.threads:
        argv += ['--threads', str(args.threads)]
    return {'artifact': str(artifact), 'artifact_sha256': digest, 'suite': str(suite_dir),
            'suite_version': suite['version'], 'suite_sha256': suite['sha256'],
            'suite_rows': suite['sections'], 'budgets': budgets,
            'serve_template': ' '.join(argv), 'out_dir': str(args.out_dir),
            'chat_template_kwargs': args.no_thinking and {'enable_thinking': False} or None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--artifact', type=pathlib.Path, required=True)
    parser.add_argument('--model-id', required=True)
    parser.add_argument('--artifact-sha256', default=None,
                        help='expected digest; the run refuses if the file disagrees')
    parser.add_argument('--suite', type=pathlib.Path, default=DEFAULT_SUITE)
    parser.add_argument('--out-dir', type=pathlib.Path,
                        default=ROOT / 'verification' / 'bench' / 'public-baselines' / 'rows')
    parser.add_argument('--serve', default='llama-server',
                        help='llama-server binary; a build whose sha256 you record')
    parser.add_argument('--tokens', type=int, default=1024,
                        help='the top rung of the token ladder, and the budget that is scored')
    parser.add_argument('--budgets', type=int, nargs='*', default=[256],
                        help='lower rungs, so truncation and convergence are visible')
    parser.add_argument('--context', type=int, default=4096)
    parser.add_argument('--ngl', type=int, default=99)
    parser.add_argument('--threads', type=int, default=None)
    parser.add_argument('--revision', default=None)
    parser.add_argument('--judge-command', default=None,
                        help='a pinned judge; without one the row reports judge: not-run '
                             'and the publication gate will refuse it')
    parser.add_argument('--no-thinking', action='store_true')
    parser.add_argument('--dry-run', action='store_true',
                        help='check the digest and the suite, print the plan, generate nothing')
    args = parser.parse_args(argv)

    try:
        blueprint = plan(args)
    except (BenchRefused, ValueError, OSError) as refusal:
        print(json.dumps({'error': type(refusal).__name__, 'message': str(refusal)},
                         indent=2, sort_keys=True), file=sys.stderr)
        return 1

    if args.dry_run:
        print(json.dumps({'mode': 'dry-run', 'plan': blueprint,
                          'note': ('nothing was generated and nothing was scored. A dry run '
                                   'proves the artifact digest, the suite pin and the argv the '
                                   'GPU box will use; it is not a measurement')},
                         indent=2, sort_keys=True))
        return 0

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = args.model_id.replace('/', '_')
    answers = out_dir / f'{slug}.answers.jsonl'
    row_path = out_dir / f'{slug}.row.json'
    if answers.exists() or row_path.exists():
        print(json.dumps({'error': 'BENCH_ROW_EXISTS',
                          'message': f'{answers} or {row_path} already exists; measuring the '
                                     'same id twice would overwrite evidence'},
                         indent=2), file=sys.stderr)
        return 1

    run = run_command(args.suite, args.artifact, answers, serve=args.serve,
                      tokens=args.tokens, context=args.context, ngl=args.ngl,
                      threads=args.threads,
                      chat_template_kwargs=blueprint['chat_template_kwargs'],
                      budgets=tuple(blueprint['budgets']))
    row = score_command(args.suite, [answers], args.model_id, revision=args.revision,
                        artifact=args.artifact, artifact_sha256=blueprint['artifact_sha256'],
                        judge_command=args.judge_command)
    row_path.write_text(json.dumps(row, indent=2, sort_keys=True) + '\n')

    # Hold the row to the publication gate immediately: a missing field here is the
    # cheapest moment to find it.
    staging = out_dir / f'.check-{slug}'
    staging.mkdir(exist_ok=True)
    shutil.copy(row_path, staging / row_path.name)
    try:
        gate = check_rows(staging, coverage=None, provenance=None)
        gate_state = {'ok': gate['ok'], 'problems': gate['problems']}
    except BenchRefused as refusal:
        gate_state = {'ok': False, 'problems': [str(refusal)]}
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    result = {'mode': 'measured', 'model_id': args.model_id,
              'answers': str(answers.relative_to(ROOT)) if answers.is_relative_to(ROOT) else str(answers),
              'run_record': run.get('run_record'), 'row': str(row_path),
              'artifact_sha256': blueprint['artifact_sha256'],
              'suite_sha256': blueprint['suite_sha256'],
              'truncation': row['truncation']['status'],
              'convergence': (run.get('convergence') or {}).get('converged'),
              'publication_gate': gate_state,
              'next': ('commit the answers, the .run.json sidecar and the row, then add the '
                       'row to verification/bench/leaderboard/rows with provenance and a '
                       'coverage.json declaration for any field the gate still refuses')}
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if gate_state['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
