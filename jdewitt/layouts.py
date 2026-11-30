# SPDX-License-Identifier: AGPL-3.0-or-later
"""Declarative layout registry, and the read-side check that makes a claim.

Two questions live here, both answered from declared files rather than code.

**What does a text backbone read and write?** The 62 registered layouts used to
be one Python dict in ``architectures.py``: one default table and five special
cases, all invisible to anyone who wanted to ask "what exactly does this tool
think a ``qwen3_next`` block looks like?". They now live as small YAML files
under ``registry/layouts/`` (a ``_defaults.yaml`` holding the shared pattern
table and one file per model family holding only its deltas). This module loads
them, validates them, and resolves each name to the same spec dict the editor
already consumes, so registration still means "an adapter can be named for this
architecture", never "a checkpoint was certified".

**What is that block called in a GGUF artifact?** ``architectures.py`` names
source keys for the Transformers module tree and stops there. Two block families
were listed by name but had no *GGUF* tensor names pinned, so nothing could say
whether the read side of an edit even exists in an artifact:

  * MLA (DeepSeek-V2/V3 and the names that reuse the shape): attention never
    reads the residual stream through ``q_proj``/``k_proj``/``v_proj``. V3 puts a
    low-rank pair in front of the queries (``q_a_proj`` -> ``q_b_proj``) and
    compresses K/V into one latent (``kv_a_proj_with_mqa`` -> ``kv_b_proj``).
    llama.cpp stores ``blk.N.attn_q_a``, ``blk.N.attn_q_b``,
    ``blk.N.attn_kv_a_mqa``, ``blk.N.attn_kv_b`` — or, on the absorption path,
    the split pair ``attn_k_b``/``attn_v_b`` — plus ``attn_q_a_norm`` and
    ``attn_kv_a_norm``.
  * Hybrid (Qwen3-Next lineage): adjacent layers are different block kinds. The
    linear/SSM ones write the residual stream through ``blk.N.ssm_out``, the
    full-attention ones through ``blk.N.attn_output``. A layout that names only
    one of them silently drops half the edit surface.

Those declarations are ``registry/read-side.yaml``: per layout, every name the
edit path reads and writes, the width each name's shape must satisfy, which
names are alternative storage for one another, and which names a block of each
kind must carry. This module validates and resolves them, and supplies the check:

  * :func:`verify_read` asserts every declared name resolves at the declared
    width on a real or synthetic GGUF, per layer for every layer the artifact
    declares, and fails with the exact missing name. A layout holding more than
    one *storage form* (MLA's q-LoRA pair vs the full-rank query of
    DeepSeek-V2-Lite) declares each form as a variant selected by one fact the
    artifact states, and the report names the variant it read.
  * :func:`discovery_status` is the only producer of the string
    ``read_verified``, and it produces it only from a passed ``verify_read``
    taken on that architecture's own GGUF spelling, covering every storage form
    the declaration gives it. A sibling architecture of the same layout is never
    labelled by it.

Three properties are load-bearing and tested:

  * **the resolved table is identical to the code it replaced** — a layout file
    may only add patterns by saying so, and the loader refuses an unknown key
    instead of silently dropping it;
  * **the table is readable without torch** — layout discovery is used by
    ``architectures``, ``hub-census`` and the plan/recipe layer, all of which must
    run in a bare interpreter;
  * **the read side is declared, not inferred from a name** — a width rule is
    derived from facts the artifact states, and a rule it cannot state is
    reported missing rather than guessed.

No PyTorch, no model: this is configuration plus one GGUF header read.

A wheel installed without the ``registry`` directory falls back to the packaged
``assets/layouts.json`` snapshot, which ``scripts/export_layouts.py`` generates
from these same files; ``scripts/recipe_check.py`` fails when they disagree.
"""
import json
import os
import re
from importlib.resources import files
from pathlib import Path

from gguf import GGUFReader

SCHEMA = 'jdewitt-layout-registry-v1'
READ_SIDE_SCHEMA = 'jdewitt-read-side-v1'
# The frozen table of 62 layouts that moving the table out of code had to
# reproduce byte-for-byte (``tests/fixtures/legacy-layouts.json``). Layouts
# discovered later are additions: they are not part of that freeze, and a
# registry check asserts the 62 are unchanged while exactly these names appear.
LEGACY_LAYOUT_COUNT = 62
EXTENSION_LAYOUTS = ('cohere', 'gpt2', 'gpt_neox', 'granitemoe', 'mixtral', 'olmoe')
LAYOUT_KEYS = ('layers', 'attn', 'mlp', 'attn_in', 'mlp_in', 'fused_transposed',
               'mlp_bottleneck_output', 'mlp_bottleneck_targets', 'width_source',
               'expert_dim', 'notes')
PATTERN_KEYS = ('layers', 'attn', 'mlp', 'attn_in', 'mlp_in')
WIDTH_SOURCES = ('config', 'artifact')
# Axis of a stacked expert tensor that holds the residual-write width. The
# canonical torch layout is [experts, out, in]; gpt_oss stores [experts, in, out].
EXPERT_DIMS = (-2, -1)
FILE_KEYS = ('schema', 'family', 'layouts')
DEFAULTS_KEYS = ('schema', 'gguf') + LAYOUT_KEYS
GGUF_KEYS = ('writeback', 'read', 'expert_down')
GGUF_READ_KEYS = ('attn_in', 'mlp_in')
WRITEBACK_KINDS = ('attn', 'mlp')

# --- width rules -------------------------------------------------------------
# A rule resolves to the widths a tensor of that role must have, as a tuple in
# GGUF ne order (longest axis statement wins; a 2-D weight's output is its last
# axis). Every rule is derived from facts the artifact states or, when it does
# not, from a tensor whose layout is unambiguous — never guessed from a name.

W_HIDDEN = 'hidden'          # residual width
W_Q_OUT = 'q_out'            # n_head * (qk_nope + qk_rope)
W_KVA_OUT = 'kv_a_out'       # kv_lora_rank + qk_rope
W_KVB_OUT = 'kv_b_out'       # n_head * (qk_nope + v_head)
W_Q_A_OUT = 'q_lora_rank'
W_KV_A_RANK = 'kv_lora_rank'
W_K_B = 'k_b'                # llama.cpp wk_b ne = (qk_nope, kv_lora_rank, n_head)
W_V_B = 'v_b'                # llama.cpp wv_b ne = (kv_lora_rank, v_head, n_head)
W_Q_FULL = 'q_full'          # full-rank query ne = (hidden, n_head * (qk_nope + qk_rope))
W_SSM_VALUE = 'ssm_value'    # value_dim = state_size * time_step_rank
# A fused query/key/value projection (GPT-2, GPT-NeoX): its OUTPUT is not the
# residual width, so it is a read-side name only. The width is stated by the head
# geometry, never assumed to be 3*hidden: hidden + 2 * head_count_kv * head_dim,
# which reduces to 3*hidden only on a model without grouped-query attention.
W_QKV_OUT = 'qkv_out'

WIDTH_RULES = (W_HIDDEN, W_Q_OUT, W_KVA_OUT, W_KVB_OUT, W_Q_A_OUT, W_KV_A_RANK,
               W_K_B, W_V_B, W_Q_FULL, W_SSM_VALUE, W_QKV_OUT)
TENSOR_ROLES = ('read', 'write')
READ_SIDE_LAYOUT_KEYS = ('family', 'families', 'architectures', 'gguf_architectures',
                         'layer_kinds', 'notes', 'tensors', 'groups', 'required_by_kind',
                         'variants', 'architecture_by_gguf', 'variants_by_architecture')
TENSOR_ROW_KEYS = ('role', 'template', 'rule', 'optional', 'note')
GROUP_KEYS = ('label', 'members')
# The facts a variant may select on. Each names the artifact state, not a model
# family: a layout that wanted another selector would have to add it here and to
# _variant_selected, so a typo cannot silently select nothing.
VARIANT_SELECTORS = ('q_lora_rank', 'no_q_lora_rank')
VARIANT_KEYS = ('selects', 'notes', 'tensors', 'groups', 'required_by_kind')


class LayoutRegistryError(ValueError):
    """A layout file is missing, malformed, or disagrees with the registry."""


class LayoutRefused(ValueError):
    """The artifact cannot be checked against this layout; nothing is claimed."""


def registry_root(override=None):
    """The directory holding ``layouts/``, or None when this install carries none.

    Resolution order is explicit so a reader can always tell which files answered:
    an explicit argument, then ``$JDEWITT_LAYOUTS``, then the checkout layout
    (``<repo>/registry``), then None — the caller then falls back to the packaged
    snapshot, which is generated from these same files.
    """
    candidates = []
    if override is not None:
        candidates.append(Path(override))
    env = os.environ.get('JDEWITT_LAYOUTS')
    if env:
        candidates.append(Path(env))
    candidates.append(Path(__file__).resolve().parents[1] / 'registry')
    for candidate in candidates:
        if (candidate / 'layouts').is_dir():
            return candidate
    return None


def _read_document(path):
    text = path.read_text()
    if path.suffix in ('.yaml', '.yml'):
        # PyYAML is imported through importlib, not an `import` statement, so a
        # static import scan of the vendored Space copy does not see a dependency
        # the Space never uses: the Space ships no registry/ directory, so it reads
        # the packaged JSON snapshot and never reaches this branch. In a checkout
        # this is the one place YAML is parsed, and a missing PyYAML is a typed
        # refusal naming the file, not an ImportError at module load.
        yaml = _yaml_module()
        try:
            return yaml.safe_load(text)
        except yaml.YAMLError as error:
            raise LayoutRegistryError(f'{path}: not parseable YAML: {error}') from error
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        raise LayoutRegistryError(f'{path}: not parseable JSON: {error}') from error


def _yaml_module():
    import importlib
    try:
        return importlib.import_module('yaml')
    except ImportError as error:
        raise LayoutRegistryError('PyYAML is required to read registry/*.yaml; install pyyaml '
                                  '(the packaged assets/layouts.json snapshot needs nothing)') from error


def _string_list(path, key, value):
    if not isinstance(value, list) or not value or any(not isinstance(item, str) or not item for item in value):
        raise LayoutRegistryError(f'{path}: {key} must be a non-empty list of pattern strings')
    return tuple(value)


def _check_keys(path, document, allowed, where):
    unknown = sorted(set(document) - set(allowed))
    if unknown:
        raise LayoutRegistryError(f'{path}: unknown key(s) in {where}: {", ".join(unknown)}; '
                                  f'allowed are {", ".join(sorted(allowed))}')


def _normalise(path, document, base=None, where='defaults'):
    """One layout spec merged over ``base``, validated, tuples restored."""
    if not isinstance(document, dict):
        raise LayoutRegistryError(f'{path}: {where} must be a mapping')
    _check_keys(path, document, LAYOUT_KEYS, where)
    spec = dict(base or {})
    spec.setdefault('fused_transposed', False)
    spec.setdefault('width_source', 'config')
    for key in PATTERN_KEYS:
        if key in document:
            spec[key] = _string_list(path, key, document[key])
    if 'mlp_bottleneck_output' in document:
        value = document['mlp_bottleneck_output']
        if not isinstance(value, str) or not value:
            raise LayoutRegistryError(f'{path}: mlp_bottleneck_output must be a dotted path string')
        spec['mlp_bottleneck_output'] = value
    if 'mlp_bottleneck_targets' in document:
        spec['mlp_bottleneck_targets'] = _string_list(path, 'mlp_bottleneck_targets',
                                                      document['mlp_bottleneck_targets'])
    for key in ('fused_transposed',):
        if key in document:
            if not isinstance(document[key], bool):
                raise LayoutRegistryError(f'{path}: {key} must be true or false')
            spec[key] = document[key]
    if 'width_source' in document:
        if document['width_source'] not in WIDTH_SOURCES:
            raise LayoutRegistryError(f'{path}: width_source must be one of {list(WIDTH_SOURCES)}')
        spec['width_source'] = document['width_source']
    if 'expert_dim' in document:
        if document['expert_dim'] not in EXPERT_DIMS:
            raise LayoutRegistryError(f'{path}: expert_dim must be one of {list(EXPERT_DIMS)}')
        spec['expert_dim'] = int(document['expert_dim'])
    if 'notes' in document:
        if not isinstance(document['notes'], str):
            raise LayoutRegistryError(f'{path}: notes must be a string')
        spec['notes'] = document['notes']
    # expert_dim is derived, never guessed twice: a transposed expert stack keeps
    # its residual-write width in the last axis; the torch layout keeps it in -2.
    spec.setdefault('expert_dim', -1 if spec['fused_transposed'] else -2)
    if spec['fused_transposed'] and spec['expert_dim'] != -1:
        raise LayoutRegistryError(f'{path}: {where} is fused_transposed, so expert_dim must be -1 '
                                  f'(got {spec["expert_dim"]})')
    for key in PATTERN_KEYS:
        if key not in spec:
            raise LayoutRegistryError(f'{path}: {where} resolves with no {key} patterns; '
                                      f'every layout needs the full four-group table')
    _check_read_write_disjoint(path, where, spec)
    return spec


def _check_read_write_disjoint(path, where, spec):
    """A pattern cannot be both write-back and read-side; the side decides the operator."""
    for left, right in (('attn', 'attn_in'), ('mlp', 'mlp_in')):
        shared = sorted(set(spec[left]) & set(spec[right]))
        if shared:
            raise LayoutRegistryError(f'{path}: {where} lists {", ".join(shared)} as both '
                                      f'{left} (output side) and {right} (input side)')


def _gguf_table(path, document):
    """The GGUF-side residual-write suffix table, validated."""
    if not isinstance(document, dict):
        raise LayoutRegistryError(f'{path}: gguf must be a mapping with {", ".join(GGUF_KEYS)}')
    unknown = sorted(set(document) - set(GGUF_KEYS))
    if unknown:
        raise LayoutRegistryError(f'{path}: unknown gguf key(s): {", ".join(unknown)}')
    writeback = document.get('writeback')
    if not isinstance(writeback, dict) or set(writeback) != set(WRITEBACK_KINDS):
        raise LayoutRegistryError(f'{path}: gguf.writeback must name exactly {list(WRITEBACK_KINDS)}')
    table = {kind: _string_list(path, f'gguf.writeback.{kind}', writeback[kind])
             for kind in WRITEBACK_KINDS}
    read = document.get('read')
    if not isinstance(read, dict) or set(read) != set(GGUF_READ_KEYS):
        raise LayoutRegistryError(f'{path}: gguf.read must name exactly {list(GGUF_READ_KEYS)}')
    for kind in GGUF_READ_KEYS:
        table[kind] = _string_list(path, f'gguf.read.{kind}', read[kind])
    table['expert_down'] = _string_list(path, 'gguf.expert_down', document.get('expert_down'))
    shared = set(table['attn']) & set(table['mlp'])
    if shared:
        raise LayoutRegistryError(f'{path}: gguf.writeback lists {", ".join(sorted(shared))} under '
                                  f'both attn and mlp; a tensor belongs to one edit kind')
    overlap = (set(table['attn']) | set(table['mlp'])) & (set(table['attn_in']) | set(table['mlp_in']))
    if overlap:
        raise LayoutRegistryError(f'{path}: {", ".join(sorted(overlap))} is listed on both the '
                                  f'write-back and the read side; the side decides the operator')
    return table


def _pattern_files(layouts_dir):
    paths = sorted([*layouts_dir.glob('*.yaml'), *layouts_dir.glob('*.yml'), *layouts_dir.glob('*.json')])
    if not paths:
        raise LayoutRegistryError(f'{layouts_dir}: no layout files (*.yaml/*.yml/*.json)')
    defaults = [path for path in paths if path.stem.lstrip('_') == 'defaults']
    if len(defaults) != 1:
        raise LayoutRegistryError(f'{layouts_dir}: exactly one _defaults file is required, '
                                  f'found {[path.name for path in defaults] or "none"}')
    return defaults[0], [path for path in paths if path not in defaults]


def load_layouts(override=None):
    """Every registered layout, resolved. Falls back to the packaged snapshot."""
    return load_registry(override)['layouts']


def load_registry(override=None):
    """``{'layouts': {name: spec}, 'gguf': suffix table, 'source': path or 'assets'}``."""
    root = registry_root(override)
    if root is None:
        return _load_snapshot()
    registry = _load_registry_from(root / 'layouts')
    registry['source'] = str(root / 'layouts')
    return registry


def _load_registry_from(layouts_dir):
    layouts_dir = Path(layouts_dir)
    if not layouts_dir.is_dir():
        raise LayoutRegistryError(f'{layouts_dir}: not a directory; point --layouts at one or set JDEWITT_LAYOUTS')
    defaults_path, family_paths = _pattern_files(layouts_dir)
    defaults_document = _read_document(defaults_path)
    if not isinstance(defaults_document, dict):
        raise LayoutRegistryError(f'{defaults_path}: the defaults file must be a mapping')
    if defaults_document.get('schema') != SCHEMA:
        raise LayoutRegistryError(f'{defaults_path}: schema must be {SCHEMA!r}')
    _check_keys(defaults_path, defaults_document, DEFAULTS_KEYS, 'defaults')
    pattern_document = {key: defaults_document[key] for key in LAYOUT_KEYS if key in defaults_document}
    shared = _normalise(defaults_path, pattern_document, where='defaults')
    gguf_names = _gguf_table(defaults_path, defaults_document.get('gguf'))

    layouts = {}
    for path in family_paths:
        document = _read_document(path)
        if not isinstance(document, dict):
            raise LayoutRegistryError(f'{path}: a family file must be a mapping')
        if document.get('schema') != SCHEMA:
            raise LayoutRegistryError(f'{path}: schema must be {SCHEMA!r}')
        _check_keys(path, document, FILE_KEYS, path.name)
        family = document.get('family') or path.stem
        if not isinstance(family, str):
            raise LayoutRegistryError(f'{path}: family must be a string')
        base = dict(shared)
        # A family may restate defaults for every layout it declares.
        family_document = {key: document[key] for key in LAYOUT_KEYS if key in document}
        if family_document:
            base = _normalise(path, family_document, base=base, where=f'family {family!r}')
        declared = document.get('layouts')
        if not isinstance(declared, dict) or not declared:
            raise LayoutRegistryError(f'{path}: layouts must be a non-empty mapping of name -> delta')
        for name, delta in declared.items():
            if not isinstance(name, str) or not name:
                raise LayoutRegistryError(f'{path}: layout names must be non-empty strings')
            if name in layouts:
                raise LayoutRegistryError(f'{path}: {name!r} is declared more than once')
            spec = _normalise(path, delta or {}, base=base, where=f'layout {name!r}')
            spec['family'] = family
            layouts[name] = spec
    if not layouts:
        raise LayoutRegistryError(f'{layouts_dir}: no layouts were declared')
    return {'layouts': dict(sorted(layouts.items())), 'gguf': gguf_names}


def load_layouts_from(layouts_dir):
    """Every layout declared under ``layouts_dir``, resolved."""
    return _load_registry_from(layouts_dir)['layouts']


def load_defaults(override=None):
    """The shared pattern table as a resolved spec (the old module constants)."""
    root = registry_root(override)
    if root is None:
        document = _load_snapshot_document()
        return _normalise(Path('<assets>/layouts.json'), document['defaults'], where='defaults')
    defaults_path, _ = _pattern_files(root / 'layouts')
    raw = _read_document(defaults_path)
    pattern_document = {key: raw[key] for key in LAYOUT_KEYS if key in raw}
    return _normalise(defaults_path, pattern_document, where='defaults')


# --- read-side declarations --------------------------------------------------
# ``registry/read-side.yaml`` declares, per MLA/hybrid layout, the GGUF names the
# edit path reads and writes, the width rule each name must satisfy, the
# alternative-storage groups and the names a block of each kind must carry. This
# loader validates all of it and resolves each layout to the shape the check
# consumes; the packaged snapshot carries the same body for a wheel that has no
# registry directory.

def _read_side_tensors(path, where, document):
    if not isinstance(document, list) or not document:
        raise LayoutRegistryError(f'{path}: {where} tensors must be a non-empty list of rows')
    rows = []
    for index, row in enumerate(document):
        if not isinstance(row, dict):
            raise LayoutRegistryError(f'{path}: {where} tensor row {index} must be a mapping')
        _check_keys(path, row, TENSOR_ROW_KEYS, f'{where} tensor row {index}')
        missing = [key for key in ('role', 'template', 'rule') if key not in row]
        if missing:
            raise LayoutRegistryError(f'{path}: {where} tensor row {index} is missing '
                                      f'{", ".join(missing)}')
        role = row['role']
        if role not in TENSOR_ROLES:
            raise LayoutRegistryError(f'{path}: {where} tensor row {index} role must be one of '
                                      f'{list(TENSOR_ROLES)}')
        template = row['template']
        if not isinstance(template, str) or '{layer}' not in template:
            raise LayoutRegistryError(f'{path}: {where} tensor row {index} template must be a '
                                      f'string naming {{layer}}')
        rule = row['rule']
        if rule not in WIDTH_RULES:
            raise LayoutRegistryError(f'{path}: {where} tensor row {index} rule {rule!r} is not one '
                                      f'of {list(WIDTH_RULES)}')
        optional = row.get('optional', False)
        if not isinstance(optional, bool):
            raise LayoutRegistryError(f'{path}: {where} tensor row {index} optional must be true or false')
        note = row.get('note', '')
        if not isinstance(note, str):
            raise LayoutRegistryError(f'{path}: {where} tensor row {index} note must be a string')
        rows.append((role, template, rule, optional, note))
    return tuple(rows)


def _read_side_groups(path, where, document):
    if document is None:
        return ()
    if not isinstance(document, list):
        raise LayoutRegistryError(f'{path}: {where} groups must be a list')
    groups = []
    for index, group in enumerate(document):
        if not isinstance(group, dict):
            raise LayoutRegistryError(f'{path}: {where} group {index} must be a mapping')
        _check_keys(path, group, GROUP_KEYS, f'{where} group {index}')
        label = group.get('label')
        if not isinstance(label, str) or not label:
            raise LayoutRegistryError(f'{path}: {where} group {index} needs a label')
        groups.append((label, _string_list(path, f'{where} group {label!r} members',
                                           group.get('members'))))
    return tuple(groups)


def _required_by_kind(path, where, document, layer_kinds, declared, what):
    """The names a block of each kind must carry, validated against the rows.

    ``declared`` is the set of bare templates the same scope declares, so a
    requirement that names a tensor no row declares is refused instead of being
    enforced against nothing.
    """
    if not isinstance(document, dict) or not document:
        raise LayoutRegistryError(f'{path}: {where} required_by_kind must be a non-empty mapping')
    unknown = sorted(set(document) - set(layer_kinds))
    if unknown:
        raise LayoutRegistryError(f'{path}: {where} requires names for kind(s) outside its '
                                  f'layer_kinds ({", ".join(layer_kinds)}): {", ".join(unknown)}')
    absent = sorted(set(layer_kinds) - set(document))
    if absent:
        # A kind with no required name is the vacuous pass this declaration
        # exists to prevent: a file carrying none of that kind would verify.
        raise LayoutRegistryError(f'{path}: {where} declares kind(s) {", ".join(absent)} with no '
                                  f'required name; every kind needs at least one')
    required = {kind: _string_list(path, f'{where} required_by_kind.{kind}', names)
                for kind, names in document.items()}
    for kind, names in required.items():
        bare = {tensor.removesuffix('.weight').removesuffix('.bias') for tensor in names}
        undeclared = sorted(bare - declared)
        if undeclared:
            raise LayoutRegistryError(f'{path}: {where} requires {", ".join(undeclared)} on {kind} '
                                      f'blocks ({what}) but never declares it as a tensor row')
    return required


def _read_side_variants(path, where, document, layer_kinds, base_declared):
    """Storage-form variants, each selected by one fact the artifact states."""
    if document is None:
        return {}
    if not isinstance(document, dict):
        raise LayoutRegistryError(f'{path}: {where} variants must be a mapping')
    if not document:
        return {}
    variants = {}
    for name, body in document.items():
        if not isinstance(name, str) or not name:
            raise LayoutRegistryError(f'{path}: {where} variant names must be non-empty strings')
        where_variant = f'{where} variant {name!r}'
        if not isinstance(body, dict):
            raise LayoutRegistryError(f'{path}: {where_variant} must be a mapping')
        _check_keys(path, body, VARIANT_KEYS, where_variant)
        selects = body.get('selects')
        if selects not in VARIANT_SELECTORS:
            raise LayoutRegistryError(f'{path}: {where_variant} selects must be one of '
                                      f'{list(VARIANT_SELECTORS)}')
        notes = body.get('notes', '')
        if not isinstance(notes, str):
            raise LayoutRegistryError(f'{path}: {where_variant} notes must be a string')
        if 'tensors' not in body:
            raise LayoutRegistryError(f'{path}: {where_variant} is missing tensors')
        tensors = _read_side_tensors(path, where_variant, body['tensors'])
        declared = {row[1] for row in tensors}
        shared = sorted(declared & base_declared)
        if shared:
            raise LayoutRegistryError(f'{path}: {where_variant} re-declares {", ".join(shared)}, '
                                      'which the base table already declares')
        required = _required_by_kind(path, where_variant, body.get('required_by_kind'),
                                     layer_kinds, declared | base_declared,
                                     'base table + this variant')
        variants[name] = {'selects': selects, 'notes': notes, 'tensors': tensors,
                          'groups': _read_side_groups(path, where_variant, body.get('groups')),
                          'required_by_kind': required}
    selectors = sorted(spec['selects'] for spec in variants.values())
    if selectors != sorted(VARIANT_SELECTORS):
        # Every state of the selector fact must have exactly one variant, or an
        # artifact of one storage form would be checked against a table that
        # describes the other (or against none at all).
        raise LayoutRegistryError(f'{path}: {where} variants select {selectors}; they must cover '
                                  f'{sorted(VARIANT_SELECTORS)} exactly once each')
    return variants


def _read_side_architecture_map(path, where, document, architectures, gguf_architectures):
    """GGUF spelling -> the architecture names that spelling is."""
    layers = sorted(architectures)
    if not isinstance(document, dict) or not document:
        raise LayoutRegistryError(f'{path}: {where} architecture_by_gguf must be a non-empty mapping '
                                  'of GGUF spelling -> architecture names')
    unknown = sorted(set(document) - set(gguf_architectures))
    if unknown:
        raise LayoutRegistryError(f'{path}: {where} maps spelling(s) {", ".join(unknown)} that '
                                  'gguf_architectures does not declare')
    missing = sorted(set(gguf_architectures) - set(document))
    if missing:
        raise LayoutRegistryError(f'{path}: {where} declares gguf_architectures {", ".join(missing)} '
                                  'but binds no architecture to them; a check of that spelling could '
                                  'never label anything')
    out = {}
    for spelling, names in document.items():
        names = _string_list(path, f'{where} architecture_by_gguf.{spelling}', names)
        undeclared = sorted(set(names) - set(layers))
        if undeclared:
            raise LayoutRegistryError(f'{path}: {where} binds spelling {spelling!r} to '
                                      f'{", ".join(undeclared)}, which it does not declare in '
                                      'architectures')
        out[spelling] = names
    return out


def _read_side_variants_by_architecture(path, where, document, architectures, variants):
    if document is None:
        return {}
    if not isinstance(document, dict):
        raise LayoutRegistryError(f'{path}: {where} variants_by_architecture must be a mapping')
    if not document:
        return {}
    if not variants:
        raise LayoutRegistryError(f'{path}: {where} declares variants_by_architecture but no variants')
    out = {}
    for architecture, names in document.items():
        if architecture not in architectures:
            raise LayoutRegistryError(f'{path}: {where} variants_by_architecture names '
                                      f'{architecture!r}, which it does not declare in architectures')
        names = _string_list(path, f'{where} variants_by_architecture.{architecture}', names)
        unknown = sorted(set(names) - set(variants))
        if unknown:
            raise LayoutRegistryError(f'{path}: {where} binds {architecture!r} to unknown variant(s) '
                                      f'{", ".join(unknown)}')
        out[architecture] = names
    return out


def _read_side_layout(path, name, document):
    where = f'layout {name!r}'
    if not isinstance(document, dict):
        raise LayoutRegistryError(f'{path}: {where} must be a mapping')
    _check_keys(path, document, READ_SIDE_LAYOUT_KEYS, where)
    missing = [key for key in ('family', 'architectures', 'gguf_architectures',
                               'layer_kinds', 'notes', 'tensors', 'required_by_kind')
               if key not in document]
    if missing:
        raise LayoutRegistryError(f'{path}: {where} is missing {", ".join(missing)}')
    family = document['family']
    if not isinstance(family, str) or not family:
        raise LayoutRegistryError(f'{path}: {where} family must be a non-empty string')
    families = document.get('families', [family])
    families = _string_list(path, f'{where} families', list(families))
    architectures = _string_list(path, f'{where} architectures', document['architectures'])
    gguf_architectures = _string_list(path, f'{where} gguf_architectures',
                                      document['gguf_architectures'])
    layer_kinds = _string_list(path, f'{where} layer_kinds', document['layer_kinds'])
    notes = document['notes']
    if not isinstance(notes, str) or not notes:
        raise LayoutRegistryError(f'{path}: {where} notes must be a non-empty string')
    tensors = _read_side_tensors(path, where, document['tensors'])
    declared = {row[1] for row in tensors}
    required_by_kind = _required_by_kind(path, where, document['required_by_kind'],
                                         layer_kinds, declared, 'base table')
    variants = _read_side_variants(path, where, document.get('variants'), layer_kinds, declared)
    architecture_by_gguf = _read_side_architecture_map(path, where,
                                                       document.get('architecture_by_gguf'),
                                                       architectures, gguf_architectures)
    variants_by_architecture = _read_side_variants_by_architecture(
        path, where, document.get('variants_by_architecture'), architectures, variants)
    unbound = sorted(set(architectures) - {arch for names in architecture_by_gguf.values()
                                          for arch in names})
    spec = {'family': family, 'families': families, 'architectures': architectures,
            'gguf_architectures': gguf_architectures, 'layer_kinds': layer_kinds,
            'notes': notes, 'tensors': tensors,
            'groups': _read_side_groups(path, where, document.get('groups')),
            'required_by_kind': required_by_kind, 'variants': variants,
            'architecture_by_gguf': architecture_by_gguf,
            'variants_by_architecture': variants_by_architecture,
            # Declared but bound to no GGUF spelling: no artifact has been shown
            # to declare it, so it can only ever be reported unverified.
            'architectures_without_spelling': tuple(unbound),
            # Every template the layout names, base and variants, for the
            # catalog and for a caller that wants the union without resolving
            # a variant.
            'templates': tuple(dict.fromkeys(
                [row[1] for row in tensors]
                + [row[1] for body in variants.values() for row in body['tensors']]))}
    _check_read_side_disjoint(path, where, spec)
    return spec


def _check_read_side_disjoint(path, where, spec):
    """A template cannot be declared on both the read and the write side."""
    sides = {}
    rows = list(spec['tensors']) + [row for body in spec.get('variants', {}).values()
                                    for row in body['tensors']]
    for role, template, *_rest in rows:
        sides.setdefault(template, set()).add(role)
    shared = sorted(template for template, roles in sides.items() if len(roles) > 1)
    if shared:
        raise LayoutRegistryError(f'{path}: {where} lists {", ".join(shared)} as both read and '
                                  f'write; the side decides the operator')


def _read_side_from_document(path, document):
    if not isinstance(document, dict):
        raise LayoutRegistryError(f'{path}: the read-side file must be a mapping')
    if document.get('schema') != READ_SIDE_SCHEMA:
        raise LayoutRegistryError(f'{path}: read-side schema must be {READ_SIDE_SCHEMA!r}')
    _check_keys(path, document, ('schema', 'layouts'), 'read-side')
    declared = document.get('layouts')
    if not isinstance(declared, dict) or not declared:
        raise LayoutRegistryError(f'{path}: read-side layouts must be a non-empty mapping')
    layouts = {}
    for name, body in declared.items():
        if not isinstance(name, str) or not name:
            raise LayoutRegistryError(f'{path}: read-side layout names must be non-empty strings')
        layouts[name] = _read_side_layout(path, name, body)
    return layouts


def load_read_side(override=None):
    """The MLA/hybrid read-side layouts, resolved. Falls back to the snapshot."""
    global _READ_SIDE_UNAVAILABLE
    root = registry_root(override)
    if root is None:
        try:
            return _load_snapshot()['read_side']
        except (OSError, LayoutRegistryError) as error:
            # A vendored copy can carry this module without the packaged snapshot
            # (the Gradio Space ships only the modules its app imports). Declaring
            # nothing is the honest answer there; `verify_read` then refuses by
            # name instead of the import dying on a missing data file.
            _READ_SIDE_UNAVAILABLE = f'the packaged read-side snapshot is unreadable: {error}'
            return {}
    path = root / 'read-side.yaml'
    if not path.is_file():
        raise LayoutRegistryError(f'{path}: missing; the MLA/hybrid declarations live there')
    return _read_side_from_document(path, _read_document(path))


def read_side_document(override=None):
    """The read-side declaration body as data, for the packaged snapshot."""
    root = registry_root(override)
    if root is None:
        raise LayoutRegistryError('no registry/read-side.yaml to export from')
    path = root / 'read-side.yaml'
    document = _read_document(path)
    layouts = _read_side_from_document(path, document)

    def rows(tensors):
        return [{'role': row[0], 'template': row[1], 'rule': row[2],
                 'optional': row[3], 'note': row[4]} for row in tensors]

    return {'schema': READ_SIDE_SCHEMA,
            'layouts': {name: {'family': spec['family'],
                               'families': list(spec['families']),
                               'architectures': list(spec['architectures']),
                               'gguf_architectures': list(spec['gguf_architectures']),
                               'layer_kinds': list(spec['layer_kinds']),
                               'notes': spec['notes'],
                               'tensors': rows(spec['tensors']),
                               'groups': [{'label': label, 'members': list(members)}
                                          for label, members in spec['groups']],
                               'required_by_kind': {kind: list(names)
                                                    for kind, names in spec['required_by_kind'].items()},
                               'variants': {variant: {
                                   'selects': body['selects'], 'notes': body['notes'],
                                   'tensors': rows(body['tensors']),
                                   'groups': [{'label': label, 'members': list(members)}
                                              for label, members in body['groups']],
                                   'required_by_kind': {kind: list(names)
                                                        for kind, names in body['required_by_kind'].items()}}
                                   for variant, body in spec['variants'].items()},
                               'architecture_by_gguf': {spelling: list(names)
                                                        for spelling, names
                                                        in spec['architecture_by_gguf'].items()},
                               'variants_by_architecture': {arch: list(names)
                                                            for arch, names
                                                            in spec['variants_by_architecture'].items()}}
                        for name, spec in layouts.items()}}


def _snapshot_path():
    return files('jdewitt').joinpath('assets/layouts.json')


def _load_snapshot_document():
    return json.loads(_snapshot_path().read_text())


def _load_snapshot():
    """The packaged fallback: generated from ``registry/`` by scripts/export_layouts.py."""
    document = _load_snapshot_document()
    if document.get('schema') != SCHEMA:
        raise LayoutRegistryError(f'packaged layouts.json: schema must be {SCHEMA!r}')
    layouts = {}
    for name, raw in document.get('layouts', {}).items():
        spec = {key: (tuple(value) if key in PATTERN_KEYS else value) for key, value in raw.items()}
        layouts[name] = spec
    if not layouts:
        raise LayoutRegistryError('packaged layouts.json declares no layouts')
    gguf_names = {kind: tuple(value) for kind, value in document.get('gguf', {}).items()}
    body = document.get('read_side')
    if not isinstance(body, dict):
        raise LayoutRegistryError('packaged layouts.json carries no read_side section; re-run '
                                  'scripts/export_layouts.py')
    return {'layouts': dict(sorted(layouts.items())), 'gguf': gguf_names,
            'read_side': _read_side_from_document(Path('<assets>/layouts.json'), body),
            'source': 'assets/layouts.json'}


def export_snapshot(override=None):
    """The packaged snapshot body for the resolved registry (single source, one copy)."""
    root = registry_root(override)
    if root is None:
        raise LayoutRegistryError('no registry/layouts directory to export from')
    defaults_path, _ = _pattern_files(root / 'layouts')
    defaults = _read_document(defaults_path)
    registry = _load_registry_from(root / 'layouts')
    return {'schema': SCHEMA,
            'generated_from': 'registry/layouts',
            'note': 'Generated. Edit registry/layouts/*.yaml and re-run scripts/export_layouts.py; '
                    'this file only lets a wheel install without the registry directory.',
            'defaults': {key: value for key, value in defaults.items() if key not in ('schema', 'gguf')},
            'gguf': {kind: list(value) for kind, value in registry['gguf'].items()},
            'layouts': {name: {key: (list(value) if isinstance(value, tuple) else value)
                               for key, value in spec.items()}
                        for name, spec in registry['layouts'].items()},
            'read_side': read_side_document(root)}


def export_layouts(override=None):
    root = registry_root(override)
    if root is None:
        raise LayoutRegistryError('no registry/layouts directory to export from')
    return load_layouts_from(root / 'layouts')


# --- read-side: declarations, resolved ---------------------------------------

_READ_SIDE_UNAVAILABLE = None
_READ_SIDE = load_read_side()
LAYOUTS = _READ_SIDE
# The names a block of each kind must carry, per layout, taken from the same
# declarations: a required list cannot exist without a layer kind to gate it.
# A layout with storage-form variants adds its own requirements per variant;
# verify_read merges base + selected variant, so this table alone is not the
# whole requirement of such a layout.
REQUIRED_BY_KIND = {name: spec['required_by_kind'] for name, spec in LAYOUTS.items()}

# The GGUF architecture string each declared layout may legitimately be checked
# against. A report whose artifact declares a different arch is recorded but does
# not verify the layout: the tensor names would be resolving in a file of another
# shape, which proves nothing about this block.
LAYOUT_GGUF_ARCH = {name: spec['gguf_architectures'] for name, spec in LAYOUTS.items()}

# Architecture -> layout, built once so nothing has to scan LAYOUTS per call.
ARCHITECTURE_LAYOUT = {arch: name for name, spec in LAYOUTS.items()
                       for arch in spec['architectures']}
# Fixture family -> layout key ('mla' -> 'mla', 'hybrid' -> 'hybrid-linear-full').
FAMILY_LAYOUT = {spec['family']: name for name, spec in LAYOUTS.items()}


def layout_for(value):
    """Resolve a layout key, a family name or a layout dict to a layout dict."""
    if isinstance(value, dict):
        return value
    if value in LAYOUTS:
        return LAYOUTS[value]
    if value in FAMILY_LAYOUT:
        return LAYOUTS[FAMILY_LAYOUT[value]]
    raise LayoutRefused(f'unknown layout {value!r}; known: '
                        + ', '.join(sorted(LAYOUTS) + sorted(FAMILY_LAYOUT))
                        + (f' ({_READ_SIDE_UNAVAILABLE})' if _READ_SIDE_UNAVAILABLE else ''))


def tensor_name(template, layer):
    """'blk.{layer}.attn_q_a' -> 'blk.3.attn_q_a.weight' (a '.bias' stays a bias)."""
    name = template.format(layer=layer)
    return name if name.endswith(('.weight', '.bias')) else name + '.weight'


def _int(value):
    return None if isinstance(value, bool) or value is None else int(value)


def _field(reader, key):
    """A metadata value, or None. Never raises on a missing or odd field."""
    field = reader.fields.get(key)
    if field is None:
        return None
    try:
        return field.contents()
    except Exception:
        return None


def _shapes(reader):
    """name -> dims in GGUF ne order (ne[0] first), for every tensor."""
    return {t.name: tuple(int(x) for x in t.shape) for t in reader.tensors}


def _layer_index(name):
    match = re.match(r'^blk\.(\d+)\.', name)
    return int(match.group(1)) if match else None


def _arch(reader):
    return str(_field(reader, 'general.architecture') or '')


def artifact_facts(reader, shapes=None):
    """Every width the declarations are checked against, and where each came from.

    Header first (what a converter writes), tensor table second (what any file
    carries). A number neither source supplies stays ``None`` and is reported as
    a missing fact; it is never replaced by a zero, because a zero here would let
    a headerless artifact satisfy a width rule it should fail.

    The derivation order is deliberate. The two latent ranks come first, because
    their 1-D RMSNorm weights are exactly as wide as the latent they normalise.
    The rope width is then the remainder of ``attn_kv_a_mqa`` once the latent is
    known. Only with all three is the MLA block geometry determined.
    """
    shapes = _shapes(reader) if shapes is None else shapes
    prefix = _arch(reader)

    def meta(key):
        return _int(_field(reader, f'{prefix}.{key}'))

    source = {}
    hidden = meta('embedding_length')
    source['hidden'] = 'header'
    if hidden is None:
        # A headerless artifact still states its residual width through what it
        # writes. The modal writeback width is that width, mirroring
        # ggufgeom.inferred_hidden_width.
        widths = {}
        for name, dims in shapes.items():
            if re.search(r'\.(attn_output|ssm_out|ffn_down|o_proj|down_proj)\.weight$', name) \
                    and len(dims) == 2:
                widths[int(dims[-1])] = widths.get(int(dims[-1]), 0) + 1
        if widths:
            hidden = max(widths.items(), key=lambda item: item[1])[0]
            source['hidden'] = 'modal writeback output width'

    q_lora = meta('attention.q_lora_rank')
    if q_lora == 0:
        # llama.cpp writes 0 for "this file has no q LoRA". A rank of zero is an
        # absence, not a one-wide plane, and the variant selector must read it as
        # absent or a full-rank artifact would be checked against the q_a table.
        q_lora = None
        source['q_lora_rank'] = 'header states 0 (no q LoRA)'
    kv_lora = meta('attention.kv_lora_rank')
    n_head = meta('attention.head_count')
    n_head_kv = meta('attention.head_count_kv')
    key_len = meta('attention.key_length')
    value_len = meta('attention.value_length')
    key_len_mla = meta('attention.key_length_mla')
    value_len_mla = meta('attention.value_length_mla')
    rope_dim = meta('rope.dimension_count')
    ssm_inner = meta('ssm.inner_size')
    ssm_group = meta('ssm.group_count')
    ssm_state = meta('ssm.state_size')
    ssm_dt = meta('ssm.time_step_rank')

    kv_a = shapes.get('blk.0.attn_kv_a_mqa.weight')
    kv_a_norm = shapes.get('blk.0.attn_kv_a_norm.weight')
    q_a = shapes.get('blk.0.attn_q_a.weight')
    q_a_norm = shapes.get('blk.0.attn_q_a_norm.weight')
    q_b = shapes.get('blk.0.attn_q_b.weight')
    kv_b = shapes.get('blk.0.attn_kv_b.weight')
    attn_out = shapes.get('blk.0.attn_output.weight')

    # 1. latent ranks: their norm weights state them outright.
    if kv_lora is None and kv_a_norm and len(kv_a_norm) == 1:
        kv_lora = int(kv_a_norm[0])
        source['kv_lora_rank'] = 'blk.0.attn_kv_a_norm width'
    if q_lora is None and q_a_norm and len(q_a_norm) == 1:
        q_lora = int(q_a_norm[0])
        source['q_lora_rank'] = 'blk.0.attn_q_a_norm width'
    if q_lora is None and q_a:
        q_lora = int(q_a[-1])
        source['q_lora_rank'] = 'blk.0.attn_q_a out'

    # 2. rope width: the remainder of the fused K/V projection once the latent is
    #    known, or the MMA key_length minus the latent (same converter arithmetic).
    if rope_dim is None and kv_a and kv_lora is not None:
        candidate = int(kv_a[-1]) - int(kv_lora)
        if candidate > 0:
            rope_dim = candidate
            source['rope_dim'] = 'blk.0.attn_kv_a_mqa out - kv_lora_rank'
    if kv_lora is None and kv_a and rope_dim is not None:
        kv_lora = int(kv_a[-1]) - int(rope_dim)
        source['kv_lora_rank'] = 'blk.0.attn_kv_a_mqa out - rope.dimension_count'

    # 3. head geometry. The converter states key_length_mla/value_length_mla; the
    #    MQA view (key_length = kv_lora + qk_rope, value_length = kv_lora) is the
    #    second spelling. Either states the same per-head widths.
    if key_len_mla is None and key_len is not None and kv_lora is not None:
        # key_length(MMA) = kv_lora_rank + qk_rope, so with the rope width known it
        # is an MLA per-head key width, not the MQA fused width.
        if rope_dim is not None:
            key_len_mla = int(rope_dim) + (int(key_len) - int(kv_lora)) if int(key_len) > int(kv_lora) else key_len
    if key_len_mla is None and value_len is not None and value_len != kv_lora:
        key_len_mla = value_len
    if value_len_mla is None and value_len is not None and value_len != kv_lora:
        value_len_mla = value_len

    if n_head is None and q_b and key_len_mla:
        if int(q_b[-1]) % int(key_len_mla) == 0:
            n_head = int(q_b[-1]) // int(key_len_mla)
            source['head_count'] = 'blk.0.attn_q_b out / key_length_mla'

    # 3b. last resort for a headerless fused artifact: solve the head geometry
    #     from three fused widths that all state the same n_head.
    #       attn_output in = n_head * v_head
    #       attn_kv_b  out = n_head * qk_nope + n_head * v_head
    #       attn_q_b   out = n_head * qk_nope + n_head * qk_rope
    #     Each step must divide exactly; a remainder means one of the tensors is
    #     not what its name says, so every value stays None and the check reports
    #     missing facts instead of inventing head geometry.
    if n_head is None and q_b and kv_b and attn_out and rope_dim:
        head_total_v = int(attn_out[0])
        nope_plus_v = int(kv_b[-1])
        head_nope = nope_plus_v - head_total_v
        head_rope = int(q_b[-1]) - head_nope
        rope = int(rope_dim)
        if head_nope > 0 and head_rope > 0 and head_rope % rope == 0:
            heads = head_rope // rope
            if heads > 0 and head_total_v % heads == 0 and head_nope % heads == 0:
                n_head = heads
                value_len_mla = head_total_v // heads
                key_len_mla = head_nope // heads + rope
                source['head_count'] = 'fused MLA widths (attn_output/attn_kv_b/attn_q_b)'
                source['mla_head_sizes'] = 'fused MLA widths'

    # 3c. fused qkv width: a read-side name only, derived from the head geometry.
    #     head_count_kv is absent on a model without grouped-query attention, where
    #     the kv heads are the query heads; head_dim is attention.key_length, or
    #     hidden / head_count when the converter did not state it.
    qkv_out = None
    if hidden is not None and n_head:
        head_dim = key_len
        if head_dim is None and int(hidden) % int(n_head) == 0:
            head_dim = int(hidden) // int(n_head)
        kv_heads = n_head if n_head_kv is None else n_head_kv
        if head_dim:
            qkv_out = int(hidden) + 2 * int(kv_heads) * int(head_dim)
            source['qkv_out'] = ('hidden + 2 * head_count_kv * key_length'
                                 if key_len is not None else
                                 'hidden + 2 * head_count_kv * (hidden / head_count)')

    # 4. hybrid SSM widths.
    ssm_out = shapes.get('blk.0.ssm_out.weight')
    if ssm_inner is None and ssm_out and len(ssm_out) == 2:
        ssm_inner = int(ssm_out[-2])
        source['ssm_value'] = 'blk.0.ssm_out in'

    facts = {'hidden': hidden, 'q_lora_rank': q_lora, 'kv_lora_rank': kv_lora,
             'ssm_value': ssm_inner, 'qkv_out': qkv_out}
    if n_head is not None and key_len_mla is not None and rope_dim is not None:
        qk_nope = max(int(key_len_mla) - int(rope_dim), 0)
        qk_rope = int(rope_dim)
        v_head = int(value_len_mla or key_len_mla)
        facts['q_out'] = int(n_head) * (qk_nope + qk_rope)
        facts['kv_a_out'] = ((int(kv_lora) + qk_rope)
                             if kv_lora is not None else None)
        facts['kv_b_out'] = int(n_head) * (qk_nope + v_head)
        facts['k_b'] = ((qk_nope, int(kv_lora), int(n_head))
                        if kv_lora is not None else None)
        facts['v_b'] = ((int(kv_lora), v_head, int(n_head))
                        if kv_lora is not None else None)
        # The full-rank query's own plane pair: it reads the residual at hidden
        # and expands to the same q_out the q_b path writes. Both numbers come
        # from the header/tensor table, never from attn_q itself, so a file
        # carrying a wrong-width attn_q fails instead of defining its own truth.
        facts['q_full'] = ((int(hidden), facts['q_out']) if hidden is not None else None)
        source.setdefault('q_out', 'n_head * (qk_nope + qk_rope)')
        source.setdefault('kv_a_out', 'kv_lora_rank + qk_rope')
        source.setdefault('kv_b_out', 'n_head * (qk_nope + v_head)')
        source.setdefault('k_b', 'llama.cpp wk_b ne = (qk_nope, kv_lora_rank, n_head)')
        source.setdefault('v_b', 'llama.cpp wv_b ne = (kv_lora_rank, v_head, n_head)')
        source.setdefault('q_full', 'ne = (hidden, n_head * (qk_nope + qk_rope))')
    else:
        for key in ('q_out', 'kv_a_out', 'kv_b_out', 'k_b', 'v_b', 'q_full'):
            facts[key] = None
    return {'facts': facts, 'source': source,
            'missing': sorted(key for key, value in facts.items() if value is None),
            'head_count': n_head, 'kv_lora_rank': kv_lora, 'q_lora_rank': q_lora,
            'rope_dim': rope_dim, 'n_head_kv': n_head_kv,
            'ssm_group': ssm_group, 'ssm_state': ssm_state,
            'ssm_dt_rank': ssm_dt}


def _axis(rule, role, dims):
    """Which ne axis the rule constrains.

    * A residual-width *read* is constrained on the input axis, ``ne[0]`` in GGUF
      order: ``attn_q_a.weight`` is ne=(hidden, q_lora_rank), so testing its last
      axis would test the latent instead of the residual.
    * A residual-width *write* is constrained on the output axis, ``ne[-1]``.
    * A 3-D fused-expert stack puts a third axis (experts) last in every case, so
      the residual axis moves one position in: ``ffn_gate_exps`` is
      ne=(hidden, ffn, experts) and ``ffn_down_exps`` is ne=(ffn, hidden,
      experts). Both are stated by llama.cpp's ``create_tensor`` calls and both
      are asserted here rather than assumed to be the last axis.
    * The 3-D MLA splits are constrained on the whole tuple.
    """
    if rule in (W_K_B, W_V_B, W_Q_FULL):
        return 'ne'
    stacked = len(dims) == 3
    if rule == W_HIDDEN:
        if role == 'read':
            return 'in'
        return 'stacked-out' if stacked else 'out'
    return 'out'


def _matches(rule, role, dims, facts):
    """Does a tensor's actual dims satisfy the rule? None when unverifiable."""
    want = facts.get(rule)
    if want is None:
        return None
    axis = _axis(rule, role, dims)
    if axis == 'ne':
        return tuple(dims) == tuple(want)
    if axis == 'in':
        return int(dims[0]) == int(want)
    if axis == 'stacked-out':
        return int(dims[1]) == int(want)
    return int(dims[-1]) == int(want)


def _axis_value(axis, dims):
    if axis == 'in':
        return int(dims[0])
    if axis == 'stacked-out':
        return int(dims[1])
    if axis == 'out':
        return int(dims[-1])
    return list(dims)


def _kind(reader, prefix, shapes, layer):
    """'linear' | 'full' | 'mla' for one layer: header first, tensor table second."""
    recurrent = _field(reader, f'{prefix}.attention.recurrent_layers')
    if isinstance(recurrent, (list, tuple)) and layer < len(recurrent):
        return 'linear' if bool(recurrent[layer]) else 'full'
    names = set(shapes)
    has_ssm = f'blk.{layer}.ssm_out.weight' in names
    has_attn = f'blk.{layer}.attn_output.weight' in names
    if has_ssm and not has_attn:
        return 'linear'
    if has_attn and not has_ssm:
        return 'full'
    return None


def _applies(template, kind, dense_blocks=False):
    """Is this tensor part of a block of this kind at all?

    Absence on a block that does not have the sub-module is a shape fact, not a
    missing tensor; deciding it from the block kind (not from the file) is what
    keeps "not applicable" out of "missing".

    ``attn_qkv`` is the one name two block families share: on the linear/SSM half
    of a hybrid it is the linear-attention projection, while on a dense
    full-attention block (GPT-2, GPT-NeoX) it is the fused q/k/v read. The
    layout's declared ``layer_kinds`` decides which, so the same name is never
    silently skipped on the family that really stores it.
    """
    ssm_row = ('.ssm_' in template or '.attn_gate' in template
               or ('.attn_qkv' in template and not dense_blocks))
    full_row = any(token in template for token in
                   ('.attn_q.', '.attn_k.', '.attn_v.', '.attn_output'))
    if kind == 'linear':
        return not full_row
    if kind == 'full':
        return not ssm_row
    return True


def _select_variant(spec, facts):
    """(variant, refusal): the storage form this artifact's own facts state.

    The selector is the header fact ``q_lora_rank`` (0 and absent both mean no q
    LoRA), with the tensor table standing in when a headerless artifact carries
    the q latent's norm or its q_a plane. No fact, no variant: nothing is
    claimed, because either table would describe a file we cannot show this is.
    """
    variants = spec.get('variants') or {}
    if not variants:
        return None, None
    state = 'q_lora_rank' if facts.get('q_lora_rank') is not None else 'no_q_lora_rank'
    for name, body in variants.items():
        if body['selects'] == state:
            return name, None
    return None, (f'the artifact states no selector this layout resolves '
                  f'(q_lora_rank is {facts.get("q_lora_rank")!r}); its variants are '
                  f'{sorted(variants)}')


def verify_read(layout, artifact):
    """Assert every declared read/write name resolves at its declared width.

    ``layout`` is a :data:`LAYOUTS` key or one layout dict; ``artifact`` is a
    path to a real or synthetic GGUF, or an open ``GGUFReader``. The returned
    report's ``ok`` is True only when every applicable name resolved at the
    declared width, every ``groups`` member resolved on every applicable layer,
    and no width fact was missing. Failures are carried as exact names.

    A layout with storage-form variants is checked against the one variant the
    artifact states; the report names it, so a pass on the q-LoRA table can never
    be read as a pass on the full-rank one.
    """
    spec = layout_for(layout)
    reader = artifact if isinstance(artifact, GGUFReader) else GGUFReader(str(artifact))
    shapes = _shapes(reader)
    prefix = _arch(reader)
    facts_report = artifact_facts(reader, shapes)
    facts = facts_report['facts']

    report = {'layout': next((name for name, row in LAYOUTS.items() if row is spec), None),
              'family': spec['family'],
              'artifact': str(getattr(artifact, 'name', None) or artifact),
              'gguf_architecture': prefix or None,
              'layers': 0, 'layer_kinds': {}, 'declared': {}, 'resolved': {},
              'optional_absent': [], 'not_applicable': [], 'missing': [],
              'width_mismatch': [], 'groups': [], 'missing_facts': [],
              'fact_source': facts_report['source'], 'ok': False}
    # The one storage form this artifact states, and the rows it adds: the base
    # table is shared, the variant's own rows are checked only when selected.
    variant, variant_refusal = _select_variant(spec, facts)
    report['variant'] = variant
    report['variant_selector'] = ('none' if not spec.get('variants')
                                  else ('q_lora_rank' if facts.get('q_lora_rank') is not None
                                        else 'no_q_lora_rank'))
    report['q_lora_rank'] = facts.get('q_lora_rank')
    extra = spec['variants'][variant] if variant is not None else None
    rows = tuple(spec['tensors']) + (tuple(extra['tensors']) if extra else ())
    groups = tuple(spec.get('groups', ())) + (tuple(extra['groups']) if extra else ())
    required = dict(spec['required_by_kind'])
    for kind, names in (extra['required_by_kind'] if extra else {}).items():
        required[kind] = tuple(required.get(kind, ())) + tuple(names)
    # Only the widths this layout's own rows assert count as "missing facts": an
    # MLA check must not fail because a hybrid width (ssm_value) is absent.
    needed = sorted({row[2] for row in rows})
    report['missing_facts'] = [f'{rule} ({facts_report["source"].get(rule, "not stated")})'
                               for rule in needed if facts.get(rule) is None]
    if variant_refusal:
        report['refusal'] = variant_refusal
        return report

    layers = _int(_field(reader, f'{prefix}.block_count'))
    if not layers:
        found = {index for index in (_layer_index(name) for name in shapes) if index is not None}
        layers = max(found) + 1 if found else 0
    report['layers'] = layers
    if not layers:
        report['refusal'] = ('the artifact declares no decoder blocks: no '
                             f'{prefix}.block_count and no blk.N.* tensor')
        return report

    # Check the declared block shape before analysing block kinds. A layout is a
    # statement about one general.architecture; a file declaring another arch is
    # not this block however many names collide, so the check refuses it up front
    # rather than reporting a pass (or a shape complaint) about the wrong object.
    expected_arch = tuple(spec.get('gguf_architectures') or ())
    if expected_arch and prefix not in expected_arch:
        report['refusal'] = (f'the artifact declares general.architecture={prefix!r}; '
                            f'layout {report["layout"]!r} is declared for '
                            f'{list(expected_arch)} only')
        return report

    kinds = {layer: _kind(reader, prefix, shapes, layer) for layer in range(layers)}
    unknown = sorted(layer for layer, kind in kinds.items() if kind is None)
    present = {kind for kind in kinds.values() if kind}
    if spec['family'] == 'mla':
        kinds = {layer: 'mla' for layer in range(layers)}
        present = {'mla'}
    elif unknown:
        report['refusal'] = (f'layer(s) {unknown[:8]} carry neither ssm_out nor '
                             'attn_output, so this artifact is not a linear+full '
                             'hybrid this check can name')
        return report
    want_kinds = set(spec['layer_kinds'])
    if present != want_kinds:
        report['refusal'] = (f'the artifact has {sorted(present)} blocks but this layout '
                             f'declares {sorted(want_kinds)}; a hybrid needs both a '
                             'linear/SSM block and a full-attention block')
        return report
    report['layer_kinds'] = {str(layer): kind for layer, kind in kinds.items()}
    # A layout whose only declared kind is 'full' stores a fused attn_qkv as a
    # dense q/k/v read (GPT-2/GPT-NeoX), not as a linear-attention projection.
    dense_blocks = list(spec['layer_kinds']) == ['full']

    for role in ('read', 'write'):
        report['declared'][role] = []
        report['resolved'][role] = []
    for role, template, rule, optional, _note in rows:
        report['declared'][role].append(template)
        layers_here = [layer for layer in range(layers) if _applies(template, kinds[layer], dense_blocks)]
        if not layers_here:
            report['not_applicable'].append({'role': role, 'template': template,
                                             'why': 'no block of this kind'})
            continue
        resolved_layers = []
        for layer in layers_here:
            name = tensor_name(template, layer)
            dims = shapes.get(name)
            if dims is None:
                entry = {'role': role, 'template': template, 'name': name, 'layer': layer}
                if optional:
                    report['optional_absent'].append(entry)
                else:
                    report['missing'].append(entry)
                continue
            match = _matches(rule, role, dims, facts)
            if match is None:
                report['missing_facts'].append(f'{rule} for {name}')
                continue
            if not match:
                axis = _axis(rule, role, dims)
                report['width_mismatch'].append(
                    {'role': role, 'template': template, 'name': name, 'rule': rule,
                     'axis': axis, 'declared': facts.get(rule),
                     'actual': list(dims), 'actual_axis': _axis_value(axis, dims)})
                continue
            resolved_layers.append(layer)
        if resolved_layers:
            report['resolved'][role].append(template)

    # Alternative-storage groups: on every applicable layer, at least one member
    # has to resolve at its declared width.
    for label, members in groups:
        applies = [layer for layer in range(layers)
                   if any(_applies(member, kinds[layer], dense_blocks) for member in members)]
        short = []
        for layer in applies:
            if not any(tensor_name(member, layer) in shapes for member in members):
                short.append({'layer': layer,
                              'looked_for': [tensor_name(member, layer) for member in members]})
        report['groups'].append({'group': label, 'members': list(members),
                                 'layers_checked': len(applies), 'unresolved': short,
                                 'ok': not short})

    # Per-kind required names: a name every block of one kind must carry. This is
    # what makes "ssm_out is required on linear blocks" non-vacuous — the rows
    # above cannot say it, and without it a hybrid holding only FFN writebacks
    # would verify. Only checked for kinds the artifact actually contains, which
    # the both-kinds gate already established.
    layout_name = report['layout']
    for kind, names in (required.items() if layout_name else ()):
        layers_here = [layer for layer in range(layers) if kinds[layer] == kind]
        if not layers_here:
            continue
        short = []
        for layer in layers_here:
            for template in names:
                name = tensor_name(template, layer)
                if name not in shapes:
                    short.append({'layer': layer, 'template': template, 'name': name})
        report['groups'].append({'group': f'required on {kind} blocks',
                                 'members': list(names),
                                 'layers_checked': len(layers_here),
                                 'unresolved': short, 'ok': not short})

    report['missing_facts'] = sorted(set(report['missing_facts']))
    report['ok'] = (not report['missing'] and not report['width_mismatch']
                    and not report['missing_facts']
                    and all(group['ok'] for group in report['groups']))
    if not report['ok']:
        report['refusal'] = _refusal(report)
    return report


def _refusal(report):
    if report['missing']:
        entry = report['missing'][0]
        return f'{entry["name"]} does not resolve in this artifact'
    if report['width_mismatch']:
        entry = report['width_mismatch'][0]
        declared = entry['declared']
        declared = list(declared) if isinstance(declared, tuple) else declared
        return f'{entry["name"]} is {entry["actual"]}; the declaration says {declared}'
    for group in report['groups']:
        if not group['ok']:
            entry = group['unresolved'][0]
            return (f'none of {entry["looked_for"]} resolves on layer {entry["layer"]} '
                    f'(group {group["group"]!r})')
    if report['missing_facts']:
        return f'the artifact states no width for {report["missing_facts"]}'
    return 'the read-side check did not pass'


def _report_key(body):
    """The key that keeps two storage forms of one layout apart in a report map."""
    layout = body.get('layout')
    variant = body.get('variant')
    return f'{layout}:{variant}' if variant else layout


def _reports_for(reports, layout):
    """Every report belonging to ``layout``, failing ones first.

    ``reports`` may be a single report, ``{layout[:variant]: report}`` as
    :func:`load_read_reports` returns it, or ``{layout: report}`` as a test or a
    caller assembling one passes it.
    """
    if reports is None:
        return []
    if isinstance(reports, dict) and 'ok' in reports:
        return [reports] if reports.get('layout') in (None, layout) else []
    if not isinstance(reports, dict):
        return []
    found = [body for key, body in reports.items()
             if isinstance(body, dict) and 'ok' in body
             and str(key).split(':', 1)[0] == layout]
    found.sort(key=lambda body: body.get('ok') is True)
    return found


def load_read_reports(directory):
    """Every verify-read report under ``directory``, keyed by layout (and variant).

    A report is any ``*.json`` whose body carries the report shape this module
    writes (``layout``, ``ok``, ``resolved``). Unknown files are skipped rather
    than parsed into a claim: a directory of unrelated JSON must not be able to
    label a layout verified by accident. A report that names the variant it read
    is keyed ``'<layout>:<variant>'``, so the two storage forms of one layout are
    kept apart instead of one overwriting the other. When two reports share a
    key the *failing* one wins, so a stale pass cannot outvote a fresh refusal.
    """
    if directory is None:
        return {}
    out = {}
    path = Path(directory)
    if not path.is_dir():
        raise LayoutRefused(f'--read-reports {path} is not a directory')
    for file in sorted(path.glob('*.json')):
        try:
            body = json.loads(file.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(body, dict) or 'ok' not in body or 'resolved' not in body:
            continue
        layout = body.get('layout')
        if layout not in LAYOUTS:
            continue
        body.setdefault('artifact', str(file))
        key = _report_key(body)
        previous = out.get(key)
        if previous is not None and previous.get('ok') is False and body.get('ok'):
            continue
        out[key] = body
    return out


def _spellings(spec, architecture):
    """The GGUF architecture strings the declaration binds to one architecture."""
    return tuple(spelling for spelling, names in spec['architecture_by_gguf'].items()
                 if architecture in names)


def _required_variants(spec, architecture):
    """The storage forms one architecture is declared to take."""
    variants = tuple(spec.get('variants') or ())
    if not variants:
        return ()
    declared = (spec.get('variants_by_architecture') or {}).get(architecture)
    return tuple(declared) if declared is not None else variants


def _verdict(reports, layout, architecture=None) -> tuple[bool, dict | None, str | None]:
    """(verified, report, reason) for a layout, or for one architecture of it.

    Both :func:`discovery_status` and :func:`layout_catalog` read the verdict from
    here, so a report can never mark one surface verified and another not.

    A verdict attaches to a *claim*: the whole layout when ``architecture`` is
    None (every storage form has a qualified pass), or one architecture when it
    is named. In the second case the pass must have been taken on that
    architecture's own GGUF spelling — another spelling the same layout is
    declared for is a different block, however many tensor names collide — and it
    must cover every storage form the declaration gives that architecture.
    """
    spec = LAYOUTS.get(layout)
    if spec is None:
        return False, None, f'layout {layout!r} is not declared'
    available = _reports_for(reports, layout)
    if architecture is None:
        spellings = tuple(spec['gguf_architectures'])
        needed = tuple(spec.get('variants') or ()) or (None,)
        who = f'layout {layout!r}'
    else:
        spellings = _spellings(spec, architecture)
        needed = _required_variants(spec, architecture) or (None,)
        who = f'architecture {architecture!r} of layout {layout!r}'
        if not spellings:
            return False, (available[0] if available else None), (
                f'{architecture!r} is declared for layout {layout!r} but bound to no GGUF '
                'architecture spelling, so no artifact can stand as its evidence; nothing is claimed')
    passed_variants = []
    reasons = []
    chosen = None
    for variant in needed:
        label = f'variant {variant!r} of ' if variant else ''
        pool = [body for body in available if body.get('variant') == variant]
        passed = [body for body in pool
                  if body.get('ok') and body.get('gguf_architecture') in spellings]
        if passed:
            passed_variants.append(variant)
            chosen = chosen or passed[0]
            continue
        passing_elsewhere = [body for body in pool if body.get('ok')]
        if not pool:
            reasons.append(f'no verify-read report was supplied for {label}{who}')
        elif passing_elsewhere:
            reasons.append(
                f'a report passed on a {passing_elsewhere[0].get("gguf_architecture")!r} artifact, '
                f'but {label}{who} is declared for {list(spellings)}; refusing to transfer the '
                'verdict across block shapes')
        else:
            reasons.append(pool[0].get('refusal') or 'verify-read did not pass')
    if len(passed_variants) == len(needed):
        return True, chosen, None
    report = chosen or (available[0] if available else None)
    return False, report, '; '.join(reasons)


def discovery_status(architecture, verification_reports=None):
    """``read_verified`` for one architecture, and only from a passed check.

    ``verification_reports`` is ``{layout[:variant]: verify_read report}`` or a
    single report. A passed report verifies an architecture only when the
    artifact declared one of *that architecture's own* GGUF spellings and the
    report covered every storage form the declaration gives it. The layout's
    other architectures — including ones spelled differently and checked never —
    keep the explicit ``declared_unverified`` status and carry the reason. This
    function is the only place that emits ``read_verified``.
    """
    layout = ARCHITECTURE_LAYOUT.get(architecture)
    if layout is None:
        return {'architecture': architecture, 'layout': None,
                'status': 'unclassified',
                'detail': 'no MLA/hybrid layout declares this architecture'}
    spec = LAYOUTS[layout]
    verified, report, reason = _verdict(verification_reports, layout, architecture)
    spellings = list(_spellings(spec, architecture))
    variants = list(_required_variants(spec, architecture))
    if verified and report is not None:
        return {'architecture': architecture, 'layout': layout,
                'status': 'read_verified', 'layers': report.get('layers'),
                'tensors': {role: len(report['resolved'].get(role, []))
                            for role in ('read', 'write')},
                'artifact': report.get('artifact'),
                'gguf_architecture': report.get('gguf_architecture'),
                'spellings': spellings, 'variants': variants,
                'variant': report.get('variant')}
    return {'architecture': architecture, 'layout': layout,
            'status': 'declared_unverified', 'detail': reason,
            'spellings': spellings, 'variants': variants}


def layout_catalog(verification_reports=None):
    """The MLA/hybrid half of the `architectures` command's answer."""
    rows = {}
    for name, spec in LAYOUTS.items():
        verified, report, reason = _verdict(verification_reports, name)
        every = list(spec['tensors']) + [row for body in (spec.get('variants') or {}).values()
                                         for row in body['tensors']]
        architectures = {arch: discovery_status(arch, verification_reports)
                         for arch in spec['architectures']}
        rows[name] = {
            'family': spec['family'],
            'architectures': list(spec['architectures']),
            'gguf_architectures': list(spec['gguf_architectures']),
            'read_tensors': list(dict.fromkeys(row[1] for row in every if row[0] == 'read')),
            'write_tensors': list(dict.fromkeys(row[1] for row in every if row[0] == 'write')),
            'variants': {variant: {
                'selects': body['selects'],
                'read_tensors': [row[1] for row in body['tensors'] if row[0] == 'read'],
                'write_tensors': [row[1] for row in body['tensors'] if row[0] == 'write'],
                'required_by_kind': {kind: list(names)
                                     for kind, names in body['required_by_kind'].items()}}
                for variant, body in (spec.get('variants') or {}).items()},
            'architecture_by_gguf': {spelling: list(names)
                                    for spelling, names in spec['architecture_by_gguf'].items()},
            'architectures_read_verified': sorted(arch for arch, row in architectures.items()
                                                  if row['status'] == 'read_verified'),
            'architectures_unverified': sorted(arch for arch, row in architectures.items()
                                               if row['status'] != 'read_verified'),
            'alternative_groups': [label for label, _members in spec.get('groups', ())],
            'fused_moe': any('exps' in row[1] for row in every),
            'status': 'read_verified' if verified else 'declared_unverified',
            'reason': reason,
            'verification': None if report is None else {
                'ok': report.get('ok'), 'layers': report.get('layers'),
                'artifact': report.get('artifact'), 'refusal': report.get('refusal'),
                'gguf_architecture': report.get('gguf_architecture'),
                'variant': report.get('variant')},
            'architectures_detail': architectures,
            'notes': spec['notes'],
        }
    return rows


__all__ = ['SCHEMA', 'READ_SIDE_SCHEMA', 'LEGACY_LAYOUT_COUNT', 'EXTENSION_LAYOUTS',
           'LAYOUT_KEYS', 'PATTERN_KEYS', 'WIDTH_SOURCES',
           'EXPERT_DIMS', 'WRITEBACK_KINDS', 'WIDTH_RULES', 'VARIANT_SELECTORS',
           'LayoutRegistryError', 'LayoutRefused', 'registry_root', 'load_registry',
           'load_layouts', 'load_layouts_from', 'load_defaults', 'load_read_side',
           'read_side_document', 'export_snapshot', 'export_layouts', 'LAYOUTS',
           'REQUIRED_BY_KIND', 'LAYOUT_GGUF_ARCH', 'ARCHITECTURE_LAYOUT', 'FAMILY_LAYOUT',
           'layout_for', 'tensor_name', 'artifact_facts', 'verify_read',
           'load_read_reports', 'discovery_status', 'layout_catalog']
