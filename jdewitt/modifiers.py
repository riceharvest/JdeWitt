# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pluggable edit modifiers: the method a config picks beside its scorer set.

A screen tells you whether an arm declined. It does not say HOW the arm was
edited, and on this codebase the answer is assembleable from three independent
knobs that already exist:

  * ``method``  -- rank-k contrast subspace vs a single mean direction
                   (``edit --rank``, ``edit-quantized --rank/--fit``, ``tune --rank``);
  * ``profile`` -- how the strength is spread over the footprint
                   (``jdewitt.profiles``: flat, bell, manual);
  * ``apply``   -- the RDO axis operator (``jdewitt.rdo_per_target`` /
                   ``jdewitt.rdo``): a unit direction with the rank-1 removal
                   ``w' = w - outer(d, d @ w)``, scaled.

This module makes those knobs addressable by NAME from the same config that
enables scorers, with the same contract discipline: a modifier declares the flags
it resolves to, so the report can print the exact apply command instead of a
prose description. Nothing here edits weights or imports torch at module scope --
it is a resolver, and ``apply`` is a plan.

Contract (JSON-serialisable, mirrored in ``catalog()``)::

    name        'rank-k' | 'rdo-axis' | 'bell' | 'flat' | 'manual'
    kind        'method' | 'apply' | 'profile'
    options     validated options and their meaning
    flags       the CLI flags this modifier resolves to (a dict, argv-ready)
    requires    tooth: what the edit needs (records / axes / footprint)

A plugin modifier is loaded exactly like a scorer plugin (dotted or file path)
and must expose ``name``, ``kind`` and ``flags(options) -> dict``.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

from .errors import PluginRefused
from .profiles import KINDS as PROFILE_KINDS
from .profiles import MEANS as PROFILE_MEANS
from .profiles import build_profile, profile_name

SCHEMA = 'jdewitt-modifier-v1'

SURFACES = ('edit', 'edit-quantized', 'tune')

CATALOG = {
    'rank-k': {
        'kind': 'method',
        'description': 'Rank-k contrast subspace per layer: k stacked rank-1 removals equal the '
                       'top-k right singular vectors of the bad-minus-good contrast, each '
                       'orthonormal and sign-aligned (jdewitt.spanfit.per_layer_subspace).',
        'options': {'rank': 'integer >= 1; 1 is the published mean direction'},
        'flags': {'rank': '--rank'},
        'requires': ['records'],
        'surfaces': list(SURFACES),
    },
    'rdo-axis': {
        'kind': 'apply',
        'description': 'The RDO operator: a unit per-target direction with the rank-1 removal '
                       'w\' = w - outer(d, d @ w), scaled. An axis file applies through '
                       'edit/route/edit-quantized; an already-fitted axis is imported, not refit.',
        'options': {'scale': 'finite float > 0', 'axis_space': "'output' | 'input'",
                    'per_target': 'boolean: apply the per-target dict inside the axis file'},
        'flags': {'scale': '--scale', 'axis_space': '--axis-space',
                  'per_target': '--per-target'},
        'requires': ['axes'],
        'surfaces': ['edit', 'route', 'edit-quantized'],
    },
    'flat': {
        'kind': 'profile',
        'description': 'Every footprint layer weight 1.0: today\'s behaviour, byte for byte.',
        'options': {},
        'flags': {'profile': '--profile'},
        'requires': ['footprint'],
        'surfaces': ['tune'],
    },
    'bell': {
        'kind': 'profile',
        'description': 'Full weight at the centre, tapering linearly to min_weight at '
                       'width_fraction of the footprint away; mean normalised to 1.0.',
        'options': {'centre_fraction': 'float in [0, 1]', 'width_fraction': 'float > 0',
                    'min_weight': 'float in (0, 1]', 'mean': "'one' | 'keep'"},
        'flags': {'profile': '--profile', 'profile_centre': '--profile-centre',
                  'profile_width': '--profile-width', 'profile_min': '--profile-min',
                  'profile_mean': '--profile-mean'},
        'requires': ['footprint'],
        'surfaces': ['tune'],
    },
    'manual': {
        'kind': 'profile',
        'description': 'Explicit LAYER=WEIGHT weights over the footprint; unlisted layers 1.0.',
        'options': {'spec': "'10=1.0,11=0.8'", 'mean': "'one' | 'keep'"},
        'flags': {'profile': '--profile', 'profile_spec': '--profile-spec',
                  'profile_mean': '--profile-mean'},
        'requires': ['footprint'],
        'surfaces': ['tune'],
    },
}


class Modifier:
    """One resolved modifier: its name, kind, validated options and argv-ready flags."""

    def __init__(self, name, kind, flags, options, description='', source='jdewitt.modifiers',
                 requires=(), digest=''):
        self.name, self.kind = name, kind
        self.flags, self.options = dict(flags), dict(options)
        self.description, self.source = description, source
        self.requires = tuple(requires)
        # sha256 of a plugin's source, so two runs of the same config are comparable.
        self.digest = digest

    def argv(self):
        """The flags as argv fragments: ['--scale', '0.9', '--axis-space', 'output']."""
        out = []
        for flag, value in self.flags.items():
            if value is None or value is True:
                if value is True:
                    out.append(flag)
                continue
            out += [flag, str(value)]
        return out

    def to_dict(self):
        return {'schema': SCHEMA, 'name': self.name, 'kind': self.kind,
                'options': self.options, 'flags': self.flags, 'argv': self.argv(),
                'requires': list(self.requires), 'description': self.description,
                'source': self.source, 'plugin_sha256': self.digest or None}


def _finite(value, name, *, low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise PluginRefused('MODIFIER_INVALID', f'{name} must be a finite number, got {value!r}')
    if low is not None and value <= low:
        raise PluginRefused('MODIFIER_INVALID', f'{name} must be > {low}, got {value!r}')
    if high is not None and value > high:
        raise PluginRefused('MODIFIER_INVALID', f'{name} must be <= {high}, got {value!r}')
    return float(value)


def resolve_modifier(section, source='config'):
    """Resolve one ``[modifier]`` table (or a name string) into a :class:`Modifier`.

    Unknown names and out-of-range options refuse with ``MODIFIER_INVALID``; a
    plugin entry (``path =``/``spec =``) is loaded with the scorer plugin loader,
    so one mechanism covers both registries.
    """
    if isinstance(section, str):
        section = {'name': section}
    if not isinstance(section, dict):
        raise PluginRefused('MODIFIER_INVALID', f'{source}: modifier must be a table or a name')
    name = section.get('name') or ('flat' if section.get('profile') == 'flat' else None)
    plugin_spec = section.get('path') or section.get('spec') or section.get('module')
    if name in CATALOG and plugin_spec:
        # Builtin names are resolved BEFORE plugins, so a plugin that claims one used to be
        # silently discarded and the builtin ran instead: a config that names a plugin and
        # gets a different modifier is the quietest possible way to move a result.
        raise PluginRefused('MODIFIER_INVALID',
                            f'{source}: modifier plugin {plugin_spec!r} claims the builtin name '
                            f'{name!r}; rename the plugin rather than shadowing a builtin')
    if name in CATALOG:
        spec = section.get('options') or {}
        if not isinstance(spec, dict):
            raise PluginRefused('MODIFIER_INVALID', f'{source}: modifier.options must be a table')
        return _builtin(name, spec)
    if plugin_spec:
        from .scorers import plugin_digest, resolve_object

        # Same anchoring rule as the scorer registry: a relative plugin path resolves
        # beside the config that names it, so a config shipped with its modifier does
        # not depend on the caller's working directory.
        target, _, attr = plugin_spec.partition(':')
        if os.sep in target or target.endswith('.py') or target.startswith('.'):
            candidate = Path(source).resolve().parent / target if source and source != 'config' else None
            if candidate is not None and candidate.is_file():
                plugin_spec = f'{candidate}{":" + attr if attr else ""}'

        obj, plugin_source = resolve_object(plugin_spec, default_attr='MODIFIER')
        digest = plugin_digest(plugin_source)
        options = section.get('options') or {}
        if not isinstance(options, dict):
            raise PluginRefused('MODIFIER_INVALID', f'{source}: modifier.options must be a table')
        if isinstance(obj, dict):
            get = obj.get
        else:
            get = lambda key, default=None: getattr(obj, key, default)  # noqa: E731
        name = section.get('name') or get('name')
        kind = section.get('kind') or get('kind', 'method')
        flags_fn = get('flags')
        if not isinstance(name, str) or not name.strip():
            raise PluginRefused('MODIFIER_INVALID',
                                f'{source}: modifier plugin {plugin_spec!r} carries no name')
        if kind not in ('method', 'apply', 'profile'):
            raise PluginRefused('MODIFIER_INVALID',
                                f'{source}: modifier plugin {name!r} kind must be one of '
                                f"'method', 'apply', 'profile', got {kind!r}")
        if not callable(flags_fn):
            raise PluginRefused('MODIFIER_INVALID',
                                f'{source}: modifier plugin {plugin_spec!r} must expose '
                                f'flags(options) -> dict')
        try:
            flags = flags_fn(options)
        except Exception as error:  # noqa: BLE001 - the plugin's own refusal is the report
            raise PluginRefused('MODIFIER_INVALID',
                                f'{source}: modifier plugin {name!r} flags() raised: '
                                f'{type(error).__name__}: {error}') from error
        if not isinstance(flags, dict) or not all(isinstance(key, str) and key.startswith('--')
                                                  for key in flags):
            raise PluginRefused('MODIFIER_INVALID',
                                f'{source}: modifier plugin {name!r} flags() must return '
                                f'{{"--flag": value}}')
        return Modifier(name=name, kind=kind, flags=flags, options=options,
                        description=str(get('description') or ''), source=plugin_source,
                        requires=tuple(get('requires') or ()), digest=digest)
    raise PluginRefused('MODIFIER_INVALID',
                        f'{source}: unknown modifier {name!r}; known: {sorted(CATALOG)} '
                        f'(or a plugin with path=)')


def _builtin(name, options):
    if name == 'rank-k':
        rank = options.get('rank', 1)
        if type(rank) is not int or rank < 1:
            raise PluginRefused('MODIFIER_INVALID', f'rank-k.rank must be an integer >= 1, got {rank!r}')
        known = {'rank'}
        _reject_unknown(name, options, known)
        return Modifier(name, 'method', {'--rank': rank}, options,
                        description=CATALOG[name]['description'], requires=CATALOG[name]['requires'])
    if name == 'rdo-axis':
        scale = _finite(options.get('scale', 1.0), 'rdo-axis.scale', low=0.0)
        space = options.get('axis_space', 'output')
        if space not in ('output', 'input'):
            raise PluginRefused('MODIFIER_INVALID',
                                f"rdo-axis.axis_space must be 'output' or 'input', got {space!r}")
        per_target = options.get('per_target', False)
        if not isinstance(per_target, bool):
            raise PluginRefused('MODIFIER_INVALID', 'rdo-axis.per_target must be a boolean')
        _reject_unknown(name, options, {'scale', 'axis_space', 'per_target'})
        flags = {'--scale': scale, '--axis-space': space}
        if per_target:
            flags['--per-target'] = True
        return Modifier(name, 'apply', flags, options,
                        description=CATALOG[name]['description'], requires=CATALOG[name]['requires'])
    # profiles: flat / bell / manual, resolved through jdewitt.profiles so one curve
    # definition builds both the label and the weights.
    _reject_unknown(name, options, {'centre_fraction', 'width_fraction', 'min_weight',
                                    'spec', 'mean'})
    mean = options.get('mean', 'one')
    if mean not in PROFILE_MEANS:
        raise PluginRefused('MODIFIER_INVALID',
                            f'{name}.mean must be one of {list(PROFILE_MEANS)}, got {mean!r}')
    if name == 'bell':
        _finite(options.get('centre_fraction', 0.5), 'bell.centre_fraction', low=-1.0, high=1.0)
        _finite(options.get('width_fraction', 0.5), 'bell.width_fraction', low=0.0)
        _finite(options.get('min_weight', 0.3), 'bell.min_weight', low=0.0, high=1.0)
    flags = {'--profile': name, '--profile-mean': mean}
    if name == 'bell':
        flags.update({'--profile-centre': float(options.get('centre_fraction', 0.5)),
                      '--profile-width': float(options.get('width_fraction', 0.5)),
                      '--profile-min': float(options.get('min_weight', 0.3))})
    if name == 'manual':
        spec = options.get('spec')
        if not isinstance(spec, str) or not spec.strip():
            raise PluginRefused('MODIFIER_INVALID',
                                "manual needs options.spec '10=1.0,11=0.8'")
        flags['--profile-spec'] = spec
    return Modifier(name, 'profile', flags, options,
                    description=CATALOG[name]['description'], requires=CATALOG[name]['requires'])


def _reject_unknown(name, options, known):
    unknown = set(options) - set(known)
    if unknown:
        raise PluginRefused('MODIFIER_INVALID',
                            f'{name}: unknown option(s) {sorted(unknown)}; known: {sorted(known)}')


def weights_for(modifier, layers):
    """{layer: weight} for a profile modifier; refuses for method/apply modifiers.

    Thin bridge to ``jdewitt.profiles.build_profile`` so a resolved config can be
    checked against a real footprint without duplicating the curve.
    """
    if modifier.kind != 'profile':
        raise PluginRefused('MODIFIER_INVALID',
                            f'{modifier.name} is a {modifier.kind} modifier, not a profile')
    kind = modifier.name if modifier.name in PROFILE_KINDS else None
    if kind is None:
        raise PluginRefused('MODIFIER_INVALID', f'{modifier.name} is not a profile kind')
    return build_profile(kind, layers, modifier.options)


def label(modifier, layers=None):
    """Short label for a report: the profile name when weights are known, else the name."""
    if modifier.kind == 'profile' and layers:
        return profile_name(modifier.name, modifier.options, weights_for(modifier, layers))
    return modifier.name


def catalog():
    """The modifier contract as JSON, for `screen --list` and PLUGINS.md."""
    return {'schema': SCHEMA, 'surfaces': list(SURFACES), 'modifiers': CATALOG}
