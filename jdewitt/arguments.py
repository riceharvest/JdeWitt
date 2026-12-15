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
# Flags the routing lane declares on the `capture` subparser (again built in cli.py,
# again applied to the subparser that file registered). The dest is the interface:
# ``jdewitt.capture.capture_command`` reads ``getattr(args, 'record_routing', False)``
# and ``getattr(args, 'routing_top_k', None)``, and a bare namespace built by another
# caller (``reprobe._capture_args``) stays off until it passes them through.
ROUTING_FLAGS = {'record-routing': 'record_routing', 'routing-top-k': 'routing_top_k'}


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


def add_capture_routing_arguments(subparsers):
    """Declare this lane's `capture` flags, on the subparser cli.py already built.

    Imported lazily so this module keeps its own import surface (pathlib and nothing
    else): ``jdewitt.routing`` is torch-free but does need numpy, and the parser builder
    must not acquire a numeric dependency to print ``--help``.
    """
    from .routing import add_arguments as declare_routing_arguments

    declare_routing_arguments(subparsers)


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
    generate.add_argument('--batch-max-sequences', type=int)
    generate.add_argument('--batch-token-budget', type=int)
    generate.add_argument('--max-generated-tokens', type=int,
                          help='Stop cleanly after generating this many completion tokens; '
                               'rerun resumes')
    generate.add_argument('--allow-secondary', action='store_true',
                          help='serve on a non-B70 Vulkan device as an explicitly opt-in '
                               'second-rank test backend; recorded as rank=secondary and '
                               'never a certification')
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
    add_capture_routing_arguments(sub)
