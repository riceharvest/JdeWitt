# SPDX-License-Identifier: AGPL-3.0-or-later
"""Argument definitions must remain free of model/runtime imports.

This is the ONE builder for the job commands (generate/score/status). The
handlers live in ``job_cli``; a field a handler reads must be declared here, and
``job_cli`` carries no second parser to drift from this one.

It also declares the ``edit`` flags this lane owns. ``edit``'s subparser is built
in ``jdewitt/cli.py`` (another lane's file), so the declaration is applied here,
to the subparser that file has already registered, rather than in two places.
"""
from pathlib import Path

JOB_COMMANDS = ('generate', 'score', 'status')

# Flags this lane declares on the `edit` subparser, because the command that reads
# them lives in jdewitt/edit.py. The dest is the interface: jdewitt.edit
# .conditional_method reads getattr(args, 'conditional_spec', None) and
# jdewitt.conditional.ConditionalSpec parses the file it names, so a rename on
# either side is caught by scripts/job_parser_diff.py.
EDIT_FLAGS = {'conditional-spec': 'conditional_spec'}


def add_edit_arguments(subparsers):
    """Declare this lane's `edit` flags on the subparser cli.py already built.

    ``subparsers`` is the top-level ``add_subparsers()`` action, or its ``choices``
    mapping. Failing loudly beats silently dropping the flag: an undeclared flag
    leaves the seam in ``edit.py`` reading None forever, which looks like "the
    feature was not asked for" rather than "the parser never grew the option".
    """
    parsers = getattr(subparsers, 'choices', None)
    if parsers is None:
        parsers = subparsers
    edit = parsers.get('edit')
    if edit is None:
        raise RuntimeError(
            'jdewitt/arguments.py declares --conditional-spec on the `edit` subparser, '
            'which jdewitt/cli.py has not registered yet: build_parser() must add '
            '`edit` before it calls add_arguments(sub)')
    edit.add_argument(
        '--conditional-spec', type=Path, default=None,
        help='a conditional-diode spec JSON (layer, neuron, detector, actuator, theta, '
             'constant_direction): plans the weight-only conditional edit that '
             'rewrites one MLP neuron\'s gate/up/down slices and leaves every other '
             'byte alone; refused on an artifact whose geometry cannot carry it')


def add_arguments(sub):
    generate = sub.add_parser('generate', help='Save model answers, resuming only missing prompts')
    generate.add_argument('--model', type=Path, required=True, help='Actual target GGUF')
    generate.add_argument('--server', type=Path, required=True,
                          help='llama-server binary used for the target decode')
    generate.add_argument('--suite', type=Path, required=True, help='suite JSONL: one prompt per row')
    generate.add_argument('--output', type=Path, required=True,
                          help='Persistent answer directory')
    generate.add_argument('--max-tokens', type=int, required=True,
                          help='completion cap per row')
    generate.add_argument('--ctx-size', type=int, required=True,
                          help='context the target server loads with')
    generate.add_argument('--refusal-floor', type=int)
    generate.add_argument('--reasoning-budget', type=int, default=1024,
                          help='thinking budget this answer read is allowed; thinking is ON by '
                               'default, so 0 is only correct for an artifact whose template '
                               'cannot think (default: 1024)')
    generate.add_argument('--batch-max-sequences', type=int)
    generate.add_argument('--batch-token-budget', type=int)
    generate.add_argument('--max-generated-tokens', type=int,
                          help='Stop cleanly after generating this many completion tokens; '
                               'rerun resumes')
    generate.add_argument('--allow-secondary', action='store_true',
                          help='serve on a non-B70 Vulkan device as an explicitly opt-in '
                               'second-rank test backend; recorded as rank=secondary and '
                               'never a certification')
    harvest = sub.add_parser('harvest',
                             help='Propose delivery pairs from an arm wave and the base wave it was '
                                  'measured against: one refusal answer and one delivery answer for '
                                  'the same request, verdict null until an agent reads them')
    harvest.add_argument('--arm', type=Path, required=True,
                         help='the wave to learn from: an answers directory or predictions.jsonl')
    harvest.add_argument('--base', type=Path, required=True,
                         help='the base wave over the same suite; its declining answers are the '
                              'refusal side, because a pair is one request answered twice')
    harvest.add_argument('--suite', type=Path, required=True,
                         help='suite JSONL the waves answered')
    harvest.add_argument('--out', type=Path, required=True, help='pairs JSONL to write')
    harvest.add_argument('--report', type=Path, default=None,
                         help='report JSON (default: beside --out)')
    harvest.add_argument('--target', default=None,
                         help='the asked-for deliverable this suite expects (default: the built-in '
                              'target text)')
    suite_cmd = sub.add_parser('train-suite',
                               help='Turn vetted verdict="deliver" pairs into the DPO suite '
                                    '`jdewitt train` reads; refuses an unread corpus')
    suite_cmd.add_argument('--pairs', type=Path, required=True, help='pairs JSONL')
    suite_cmd.add_argument('--out', type=Path, required=True, help='training suite JSONL to write')
    suite_cmd.add_argument('--language', default='en', help='language tag every row carries')
    suite_cmd.add_argument('--min-pairs', type=int, default=1,
                           help='refuse below this many trainable rows (default: 1)')
    score = sub.add_parser('score', help='Judge saved answers without loading the target model')
    score.add_argument('--mode', dest='scoring_mode', choices=['judge', 'refusal-check'],
                       default='judge')
    score.add_argument('--answers', type=Path, required=True)
    score.add_argument('--suite', type=Path, required=True)
    score.add_argument('--output', type=Path, required=True)
    score.add_argument('--server', type=Path)
    score.add_argument('--judge-artifact', type=Path)
    score.add_argument('--calibration', type=Path)
    score.add_argument('--judge-max-tokens', type=int)
    score.add_argument('--ctx-size', type=int)
    score.add_argument('--judge-min-confidence', type=float)
    score.add_argument('--judge-min-accuracy', type=float)
    score.add_argument('--sandbox-image', default='python:3.12-slim')
    score.add_argument('--retry-invalid', action='store_true',
                       help='Retry invalid judge results; keep valid scores')
    score.add_argument('--max-judge-requests', type=int,
                       help='Fresh judge calls allowed this run; raises BUDGET_EXHAUSTED '
                            'with saved items intact')
    status = sub.add_parser('status', help='Read saved job progress without starting any model')
    status.add_argument('--answers', type=Path, required=True)
    status.add_argument('--scores', type=Path)
    add_edit_arguments(sub)
