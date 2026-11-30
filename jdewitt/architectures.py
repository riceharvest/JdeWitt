# SPDX-License-Identifier: AGPL-3.0-or-later
"""Explicit text-backbone layouts. Registration is not checkpoint certification.

The layouts themselves live as declarative files under ``registry/layouts/`` and
are resolved by :mod:`jdewitt.layouts`; this module keeps the names every other
caller already imports (``ARCHITECTURES``, ``EDIT_TARGETS``, ``MAX_STRENGTH``,
``COMMON``, ``MLP``, ``NAMES``, ...). The resolved table is the table the tool
always used, so moving it out of code cannot change an edit.

The GGUF-side read-side declaration for MLA and the two-kind hybrid lives in
``registry/read-side.yaml`` and is resolved by the same module; the catalog below
reports it beside the adapter table, and a layout is ``read_verified`` only when
a ``verify-read`` report on that block shape passed.

A wheel installed without the ``registry`` directory falls back to the packaged
``assets/layouts.json`` snapshot, which ``scripts/export_layouts.py`` generates
from these same files; ``scripts/recipe_check.py`` fails when they disagree.
"""
from .layouts import (ARCHITECTURE_LAYOUT, LAYOUTS, SCHEMA as LAYOUT_SCHEMA,
                      LayoutRegistryError, discovery_status, export_snapshot,
                      layout_catalog, load_defaults, load_read_reports, load_registry,
                      registry_root)

# The largest strength any plan may request. Published near-zero-refusal releases
# sit well above the old 1.5 search ceiling, so this bound must not be the thing
# that caps a run; the search range is a separate, explicit choice.
MAX_STRENGTH = 6.
EDIT_TARGETS = ('writeback', 'full')

_DEFAULTS = load_defaults()
# Input-side (read) projections consume the residual stream, so their in_features
# is the residual width even when out_features is not (grouped-query attention
# makes k_proj/v_proj narrower). Editing only the write-back matrices leaves the
# read of the refusal direction in place.
COMMON = _DEFAULTS['attn']
COMMON_IN = _DEFAULTS['attn_in']
MLP = _DEFAULTS['mlp']
MLP_IN = _DEFAULTS['mlp_in']
LAYERS = _DEFAULTS['layers']

_REGISTRY = load_registry()
# These model_type names and paths are from installed Transformers definitions,
# not marketing-version guesses. VLM editing is text-backbone only.
ARCHITECTURES = _REGISTRY['layouts']
NAMES = tuple(ARCHITECTURES)
# GGUF-side residual-write suffixes per edit kind, from the same registry files.
WRITEBACK_NAMES = _REGISTRY['gguf']

SPEC_KEYS = ('layers', 'attn', 'mlp', 'attn_in', 'mlp_in', 'fused_transposed',
             'mlp_bottleneck_output', 'mlp_bottleneck_targets')


def layout_spec(name):
    """The resolved spec for one registered name, or a typed refusal."""
    if name not in ARCHITECTURES:
        raise LayoutRegistryError(f'{name!r} is not a registered layout; {len(ARCHITECTURES)} are '
                                  f'registered (see `jdewitt architectures`)')
    return ARCHITECTURES[name]


def architecture_catalog(read_reports=None):
    """The `architectures` JSON.

    ``read_reports`` is ``{layout: verify-read report}`` (see
    :func:`jdewitt.layouts.load_read_reports`). A layout is labelled
    ``read_verified`` only when a report there passed; every architecture keeps
    ``full_checkpoint_b70_verified: false`` regardless, because a header check is
    not a kernel, a fit or a served generation.
    """
    import json
    from importlib.resources import files
    inventory = json.loads(files('jdewitt').joinpath('assets/architecture-inventory.json').read_text())
    layouts = layout_catalog(read_reports)
    per_architecture = {name: discovery_status(name, read_reports)
                        for name in sorted(ARCHITECTURES)}
    read_verified = sorted(name for name, row in per_architecture.items()
                           if row['status'] == 'read_verified')
    return {'scope': 'Text-backbone adapter layouts; not proof of XPU kernels, model fit, chat boundaries or GGUF conversion.',
            'recent_releases': inventory,
            'registry': {'schema': LAYOUT_SCHEMA, 'source': _REGISTRY.get('source'),
                         'layouts': len(ARCHITECTURES),
                         'files': 'registry/layouts/*.yaml (packaged fallback: assets/layouts.json)'},
            'architectures': {name: {'adapter': True, 'full_checkpoint_b70_verified': False,
                                    'fused_experts': True, 'family': spec.get('family'),
                                    'layers': list(spec['layers']),
                                    'read_side': per_architecture[name]}
                              for name, spec in sorted(ARCHITECTURES.items())},
            'read_side_layouts': layouts,
            'read_side_scope': ('A read_verified layout means every declared read and write '
                                'tensor name of that block shape resolved at its declared '
                                'width in a supplied GGUF header (synthetic or real). It is '
                                'not an edit, a fit, a kernel check or a served answer.'),
            'read_verified_architectures': read_verified,
            'read_side_counts': {'architectures': len(ARCHITECTURES),
                                'read_verified': len(read_verified),
                                'declared_unverified': sum(1 for row in per_architecture.values()
                                                           if row['status'] == 'declared_unverified'),
                                'unclassified': sum(1 for row in per_architecture.values()
                                                    if row['status'] == 'unclassified')}}


__all__ = ['MAX_STRENGTH', 'EDIT_TARGETS', 'COMMON', 'COMMON_IN', 'MLP', 'MLP_IN', 'LAYERS',
           'NAMES', 'ARCHITECTURES', 'WRITEBACK_NAMES', 'SPEC_KEYS', 'LAYOUT_SCHEMA',
           'LayoutRegistryError', 'layout_spec', 'architecture_catalog', 'registry_root',
           'export_snapshot', 'LAYOUTS', 'ARCHITECTURE_LAYOUT', 'layout_catalog',
           'discovery_status', 'load_read_reports']
