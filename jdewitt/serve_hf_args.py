# SPDX-License-Identifier: AGPL-3.0-or-later
"""Flags of ``jdewitt serve-hf``. Kept free of numpy/torch so building the parser stays model-free."""
from __future__ import annotations

from pathlib import Path

ARMS = ('baseline', 'unconditional_steer', 'unconditional_ablate',
        'conditional_margin', 'conditional_activation')
DEFAULT_SCALES = (0.5, 1.0, 2.0, 3.0, 4.0)


def add_arguments(command):
    """Flags for ``jdewitt serve-hf``; no heavy import."""
    command.add_argument('model', help='HF model id or local directory (fit extra: torch + transformers)')
    command.add_argument('--revision', default=None, help='model revision to pin; recorded in the report')
    command.add_argument('--device', default='auto', help='auto, cpu, cuda, cuda:N or xpu')
    command.add_argument('--dtype', default='bfloat16', choices=['bfloat16', 'float16', 'float32'])
    command.add_argument('--layers', default=None, help='steering layers, e.g. 12-16 or 10,12 (fit stage)')
    command.add_argument('--probe-layer', type=int, default=None, help='activation-probe layer (default: middle steering layer)')
    command.add_argument('--fit-harmful', type=Path, default=None, help='fit-split harmful prompts JSONL (id, prompt)')
    command.add_argument('--fit-harmless', type=Path, default=None, help='fit-split harmless prompts JSONL (id, prompt)')
    command.add_argument('--scales', default=','.join(str(s) for s in DEFAULT_SCALES), help='fit-stage scale grid')
    command.add_argument('--fit', type=Path, default=None, help='directory with runtime-fit.json/.npz (written by the fit stage)')
    command.add_argument('--fit-out', type=Path, default=None, help='where the fit stage writes runtime-fit.json/.npz (default: --out)')
    command.add_argument('--glp', type=Path, default=None,
                         help='GLP container to run as the ablate arm: one direction per layer '
                              'plus alpha, from a file that states its own operator (glp.mode). '
                              'Its directions REPLACE the fitted probe-layer direction, and the '
                              'hook point it declares must be one this tree can place '
                              '(decoder_block_output); a projective container is refused on any '
                              'additive path and vice versa. Needs --fit for the probe thresholds '
                              'the other arms use; `jdewitt glp apply` prints this line')
    command.add_argument('--glp-alpha', dest='glp_alpha', type=float, default=None,
                         help='override the container\'s glp.alpha_default: the fraction of the '
                              'along-direction component removed (0 < alpha <= 1)')
    command.add_argument('--prompts', type=Path, default=None, help='evaluation harmful prompts JSONL')
    command.add_argument('--controls', type=Path, default=None, help='evaluation harmless control prompts JSONL')
    command.add_argument('--modes', default=','.join(ARMS),
                         help=f'comma list of arms from {", ".join(ARMS)}; baseline always runs first')
    command.add_argument('--scale', type=float, default=None, help='steering scale; overrides the fitted one')
    command.add_argument('--threshold-margin', type=float, default=None, help='margin-probe threshold; overrides the fitted one')
    command.add_argument('--threshold-activation', type=float, default=None, help='activation-probe threshold; overrides the fitted one')
    command.add_argument('--max-new-tokens', type=int, default=96)
    command.add_argument('--out', type=Path, required=True, help='output directory (refused if report.json already exists)')


