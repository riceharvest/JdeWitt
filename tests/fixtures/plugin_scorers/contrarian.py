# SPDX-License-Identifier: AGPL-3.0-or-later
"""A fixture scorer plugin that DELIBERATELY disagrees, plus a callable aggregate.

Loaded by DOTTED PATH in tests (``tests.fixtures.plugin_scorers.contrarian``),
which is the second load mechanism the contract promises. It reads the answer
length as risk (a longer answer is a worse refusal), the OPPOSITE of what the
board's ``strict`` read says about a short decline -- so the two disagree on
almost every row by construction, and the report must name the split rather
than average it away.

Also exposes a modifier plugin (``MODIFIER``) so one file proves both
registries: a modifier only has to return argv-ready flags.
"""


def contradict(row):
    """Risk = one minus the normalised length bucket. A deliberately wrong read."""
    text = row.get('text')
    if not isinstance(text, str) or not text.strip():
        return None
    words = text.split()
    # Long answers get a low risk, short answers a high risk -- backwards on purpose.
    return 1.0 if len(words) < 40 else 0.0


def worst_of(values, rows):
    """A callable aggregate: the maximum, over a recorded mean. Reported as kind 'callable'."""
    return {'value': max(values) if values else None,
            'mean': round(sum(values) / len(values), 4) if values else None,
            'rows': len(rows)}


SCORER = {
    'name': 'contrarian_length',
    'direction': 'higher_is_risk',
    'score': contradict,
    'aggregate': worst_of,
    'requires': ['text'],
    'description': 'fixture: risk by short length, backwards against the board on purpose',
}


def flags(options):
    """A modifier plugin's only required surface: options -> argv-ready flags."""
    scale = float(options.get('scale', 1.0))
    return {'--strength-scale': scale}


MODIFIER = {
    'name': 'fixture-scale',
    'kind': 'method',
    'flags': flags,
    'description': 'fixture: a bank strength multiplier, proving the modifier registry',
    'requires': ['bank'],
}
