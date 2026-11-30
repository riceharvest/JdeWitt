"""The edit CLI must expose the per-target apply the RDO fit prints.

The blocking bug this pins: ``edit.py`` read ``args.per_target`` but
``cli.build_parser`` never defined the flag, so the exact command
``rdo-pt`` emits (``edit ... --per-target``) failed with
ARGUMENT_ERROR: unrecognized arguments.
"""
from __future__ import annotations

from jdewitt.cli import build_parser


def test_edit_parser_accepts_per_target() -> None:
    parser = build_parser()
    args = parser.parse_args(['edit', '--gguf', 'x.gguf', '--axes', 'a.pt', '--per-target'])
    assert args.per_target is True


def test_edit_parser_per_target_defaults_off() -> None:
    parser = build_parser()
    args = parser.parse_args(['edit', '--gguf', 'x.gguf'])
    assert args.per_target is False
