# SPDX-License-Identifier: AGPL-3.0-or-later
"""Argument definitions must remain free of model/runtime imports.

This is the ONE builder for the job commands (generate/score/status). The
handlers live in ``job_cli``; a field a handler reads must be declared here, and
``job_cli`` carries no second parser to drift from this one.
"""
from pathlib import Path

JOB_COMMANDS = ('generate', 'score', 'status')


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
