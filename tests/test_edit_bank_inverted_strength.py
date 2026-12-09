# SPDX-License-Identifier: AGPL-3.0-or-later
"""`edit --bank` reads a dest its own parser never defined, and could not be overridden.

help_audit's ``arguments_missing`` found it: the `edit` dispatch reaches ``_apply_bank``,
which read ``getattr(args, 'allow_inverted_strength', False)`` -- a dest only
`bank-apply`'s parser defines. So an entry whose per-kind strength puts the along-axis
factor below zero (the shipped 4B entry `f15s15-l935` carries strength 1.5, factor -0.5)
was refused with advice to pass a flag that `edit` did not accept.

The three tests below are the falsifier: they FAIL on the pre-fix tree with an empty
capture (the flag parsed, then the handler read the other dest and kept the default) and
pass after it. The point of pinning both spellings is that they are one operator intent:
"I know this edit goes below zero."
"""
import jdewitt.bank_apply as bank_apply_module
from jdewitt.cli import build_parser
from jdewitt.edit import _apply_bank


def _args(*extra):
    return build_parser().parse_args(
        ['edit', '--gguf', 'in.gguf', '--out', 'out.gguf',
         '--bank', 'spaces/bank', '--entry', 'some/entry',
         '--strength-scale', '1.0', *extra])


def _captured(monkeypatch):
    seen = {}

    def fake(bank, entry, gguf, target, **kwargs):
        seen.update(kwargs)
        seen['entry'] = entry
        return {'ok': True}

    monkeypatch.setattr(bank_apply_module, 'bank_apply', fake)
    return seen


def test_edit_parser_defines_the_dest_its_bank_path_reads():
    """A dest the handler reads must exist on the command's own parser (help_audit's rule)."""
    args = _args()
    assert hasattr(args, 'allow_inverted_strength'), \
        'edit reads args.allow_inverted_strength, so its parser must define it'
    assert args.allow_inverted_strength is False
    assert args.allow_inverted_scale is False


def test_either_spelling_opts_the_bank_path_in(monkeypatch):
    """--allow-inverted-strength and --allow-inverted-scale are one intent, both reach the writer."""
    for flag in ('--allow-inverted-strength', '--allow-inverted-scale'):
        seen = _captured(monkeypatch)
        _apply_bank(_args(flag), {})
        assert seen.get('allow_inverted_strength') is True, (
            f'{flag} parsed but did not reach bank_apply: captured {seen!r}')


def test_without_a_flag_the_refusal_stands(monkeypatch):
    """The default must stay the refusal: an over-ablation is opt-in, never implicit."""
    seen = _captured(monkeypatch)
    _apply_bank(_args(), {})
    assert seen.get('allow_inverted_strength') is False, seen
