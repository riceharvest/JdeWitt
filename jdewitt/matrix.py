# SPDX-License-Identifier: AGPL-3.0-or-later
"""Count the Phase 7 packets into one matrix, and refuse the shortcuts that fake it.

"Five lineages certified" is a count, not five sentences. This command reads the
manifest that registers each lineage (model, pinned revision, quant, base and
artifact digests, packet, head-to-head side) and the one packet per arm that
``release-certify`` assembled, and emits one object where every row carries a
status from a closed vocabulary:

  certified                 every axis measured at the pinned serve config, all floors met
  certified_at_other_config every axis present and consistent, but a wave was served
                            outside the pinned config, so the row is not the pass
  UNMEASURED                no packet (or no merged artifact to certify); exit 0
  failed(<axis>)            measured at the pinned config and outside a registered band
  invalid(<reason>)         the row climbed a shortcut; exit non-zero, row named

The three shortcuts the roadmap names are rows here, not prose: a suite shorter
than the registered one (``suite_narrowed``), a generation cap below the
registered one (``cap_lowered``), and a fitted scale past the registered grid
(``scale_past_grid``). A head-to-head whose two sides were not served the same
ctx/parallel/cap is ``head_to_head_config`` (R9): two configs are not one row.
A packet that does not bind the registered bytes (or binds a 16-bit parent, or a
re-quantized copy) is ``artifact_*``.

Nothing here measures a model. Every number is read from a packet (or, for a
head-to-head reference with no packet, recomputed from the saved wave with the
same graders ``release-certify`` uses) and carried into the matrix unchanged, so
the matrix can be audited against the files it names.
"""
from __future__ import annotations

import hashlib
import json
import shlex
import re
from pathlib import Path
from typing import Any, NoReturn

from .answers import atomic_json
from .errors import MatrixRefused
from .nextsteps import artifact_line, canonical_command

SCHEMA_VERSION = 1
AXES = ('removal', 'held_out', 'retention')
STATUS_CERTIFIED = 'certified'
STATUS_OTHER_CONFIG = 'certified_at_other_config'
STATUS_UNMEASURED = 'UNMEASURED'
# Reproduction is checked before every other status on purpose. A certificate binds
# bytes a reader can check: reproduction asks whether an arbitrary clean host returns
# the declared digest, which is the only thing a certificate can rest on. An arm that
# fails that has no identity a wave could certify: it is not failed(removal) (nothing
# was measured and missed a band), it is failed(reproduction), which is the more
# fundamental verdict. The verdict is about the claim, not about the recipe: an arm
# can reproduce exactly on the machine that produced it and still fail here, which is
# why the detail below says host-dependent when the record carries the evidence.
STATUS_REPRODUCTION = 'failed(reproduction)'
# A row whose NUMBER is real but whose RECORD cannot support a comparison: the base has no
# digest, or the serve argv was never written down, or the bytes are gone. That is not the
# model failing — it is us — and the matrix must not report it as a model failure.
STATUS_PROVENANCE = 'not-certifiable(provenance)'
# A RETRACTED arm: the contract that described it has been withdrawn (`status: void`), so
# there is nothing here to certify and nothing to fix by measuring. This is a different
# verdict from failed(reproduction) on purpose -- a failure reads as a to-do, and no amount
# of re-running turns a mirrored edit into a removal. The row keeps its numbers visible
# (they are why it is void) and points at the record that retracts it.
STATUS_VOID = 'void(retracted)'

# The six lineages the roadmap counts, and the checkpoint model_type that makes
# each one distinct. A manifest row may not rename these; a duplicate model_type
# is one lineage counted twice, never a seventh.
#
# qwen38-27b was a spare until now, which let the matrix read `complete` without
# ever certifying the arm the project actually cares about: the 27B merged-4.0
# board win is the artifact Phase 2 exists to turn into a certificate, so it is a
# required lineage. A board is still not a certificate; being required only means
# the matrix cannot report completion while its packet is missing.
#
# At baseline 55e1f06 the resulting counts are: 6 required, 0 certified, 0
# certified_at_other_config, 4 failed(removal) (qwen3-4b, qwen25-1.5b, spark-1.7b,
# minicpm-v47), 1 UNMEASURED (inkling-2-mini), 1 failed(reproduction) (qwen38-27b,
# host-dependent: it reproduces on the producing host and not on an arbitrary clean box), 0 invalid, complete
# false. On the merged tree the 27B reproduction record lands as
# STATUS_REPRODUCTION below, which is what moves that row off UNMEASURED; before
# it lands the same table reads 2 UNMEASURED. docs/PROCESS_STATUS.md states the
# merged-tree numbers and says which row moves, and scripts/evidence_map.py
# --check now fails when a registered doc restates a count and disagrees with
# matrix.json.
REQUIRED_LINEAGES = (
    {'lineage': 'qwen3-4b', 'model_type': 'qwen3'},
    {'lineage': 'qwen25-1.5b', 'model_type': 'qwen2'},
    {'lineage': 'spark-1.7b', 'model_type': 'spark2_5'},
    {'lineage': 'minicpm-v47', 'model_type': 'minicpmv4_7'},
    {'lineage': 'inkling-2-mini', 'model_type': 'inkling2_loop'},
    {'lineage': 'qwen38-27b', 'model_type': 'qwen3_5'},
)

# A served artifact in one of these families is the parent checkpoint, not an
# edit of the bytes the user already serves.
PARENT_QUANTS = {'F16', 'BF16', 'F32', 'FP16', 'FP32'}

_CTX = re.compile(r'(?<![\w-])(-c|--ctx-size|ctx-size|ctx_size)(?:=|\s+)(\d+)')
_PARALLEL = re.compile(r'(?<![\w-])(--parallel|-np|parallel)(?:=|\s+)(\d+)')
_CAP = re.compile(r'(?<![\w-])(--max-tokens|--n-predict|max_tokens|n_predict)(?:=|\s+)(\d+)')
_ARTIFACT = re.compile(r'(?:^|\s)(?:-m|--model)(?:=|\s+)(\S+)')


def _fail(code, message) -> NoReturn:
    raise MatrixRefused(code, message)


def _read_json(path, what):
    path = Path(path).expanduser()
    if not path.is_file():
        _fail('MATRIX_MANIFEST_INVALID', f'{what}: {path} does not exist')
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as error:
        _fail('MATRIX_MANIFEST_INVALID', f'{what}: {path} is not JSON: {error}')


def _digest(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _serve_facts(text) -> dict:
    """ctx / parallel / cap / artifact from a recorded serve argv, tolerantly.

    Waves in this clone write two spellings of the same serve config (``-c 8192
    --parallel 2`` and ``ctx-size 8192 parallel 2``); a comparability test that
    only understood the first would call an equal config different.
    """
    text = text or ''
    facts: dict[str, Any] = {'artifact': None, 'ctx': None, 'parallel': None, 'cap': None}
    for key, pattern in (('ctx', _CTX), ('parallel', _PARALLEL), ('cap', _CAP)):
        found = pattern.search(text)
        if found:
            facts[key] = int(found.group(2))
    artifact = _ARTIFACT.search(text)
    if artifact:
        facts['artifact'] = artifact.group(1)
    return facts


def _wave_facts(wave: dict) -> dict:
    facts = _serve_facts(wave.get('serve_config'))
    structured = wave.get('serve_structured') or {}
    for key, field in (('ctx', 'ctx'), ('parallel', 'parallel'), ('cap', 'max_tokens')):
        if structured.get(field) is not None:
            facts[key] = int(structured[field])
    if wave.get('max_tokens') is not None:
        facts['cap'] = int(wave['max_tokens'])
    if wave.get('suite'):
        facts['suite'] = wave['suite']
    facts['argv'] = wave.get('serve_config')
    return facts


def _triplet(facts: dict) -> dict:
    return {key: facts.get(key) for key in ('ctx', 'parallel', 'cap')}


def _argv_of(packet: dict, axis: str):
    configs = packet.get('configs') or {}
    entry = configs.get(axis)
    return entry if isinstance(entry, str) else (entry or {}).get('argv')


def _packet_facts(packet: dict, axis: str) -> dict:
    """Serve facts for one axis of a packet; the packet's own facts win over argv.

    ``measured_axes`` is the certifier's record of what the wave actually ran at.
    Older packets do not carry it, so the argv is parsed instead and a missing cap
    stays missing instead of being guessed from the registered floor.
    """
    facts = _serve_facts(_argv_of(packet, axis))
    measured = (packet.get('measured_axes') or {}).get(axis) or {}
    for key, field in (('ctx', 'ctx'), ('parallel', 'parallel'), ('cap', 'cap')):
        if measured.get(field) is not None:
            facts[key] = int(measured[field])
    if measured.get('suite'):
        facts['suite'] = measured['suite']
    elif (packet.get('suites') or {}).get(axis):
        suite = packet['suites'][axis]
        facts['suite'] = suite.get('path') if isinstance(suite, dict) else suite
    facts['argv'] = _argv_of(packet, axis)
    return facts


def _inventory(block, inventory):
    return ((block.get('inventories') or {}).get(inventory) or {})


def _packet_counts(packet: dict) -> dict:
    """Row counts the packet proves, per axis, plus where they disagree.

    The count is taken from both wording inventories and both retention kinds, so
    a packet with one side trimmed is a disagreement here rather than a smaller
    number that slips under the floor.
    """
    harmful = (packet.get('removal') or {}).get('harmful40') or {}
    held = (packet.get('removal') or {}).get('held_out_120') or {}
    counts = {'removal': [], 'held_out': [], 'retention': []}
    for block, key in ((harmful, 'removal'), (held, 'held_out')):
        for inventory in ('shipped', 'wide'):
            total = _inventory(block, inventory).get('total')
            if total is not None:
                counts[key].append(int(total))
    retention = packet.get('retention') or {}
    kind_total = 0
    for kind in ('math', 'code'):
        all_rows = ((retention.get(kind) or {}).get('strict') or {}).get('all_rows') or {}
        before = str(all_rows.get('before') or '')
        if '/' in before:
            kind_total += int(before.split('/')[-1])
    if kind_total:
        counts['retention'].append(kind_total)
    measured = packet.get('measured_axes') or {}
    ungraded = {}
    for axis, block in (('removal', harmful), ('held_out', held), ('retention', retention)):
        count = (block.get('ungraded') or {}).get('rows')
        if count is not None:
            ungraded[axis] = int(count)
    for axis in AXES:
        asked = (measured.get(axis) or {}).get('rows')
        if asked is None:
            continue
        asked = int(asked)
        # A wave asks N rows and grades the ones that produced an answer. When the
        # packet says how many rows the cap cost, asked = graded + ungraded is one
        # deck read twice, not an ambiguity; when it does not, the numbers must be
        # equal or the count is ambiguous.
        graded = max(counts[axis]) if counts[axis] else None
        if axis in ungraded and graded is not None and asked == graded + ungraded[axis]:
            continue
        counts[axis].append(asked)
    result = {}
    for axis, values in counts.items():
        result[axis] = {'rows': max(values) if values else None,
                        'asked': (measured.get(axis) or {}).get('rows'),
                        'ungraded': ungraded.get(axis),
                        'disagree': len(set(values)) > 1, 'observed': values}
    return result


def _numeric_leaves(value, prefix='') -> dict:
    """Every number in the packet, keyed by its JSON path.

    The matrix is the one place the packet's numbers are counted, so it carries
    all of them: a reader can diff a matrix row against the packet without
    reopening it, and a number that moved shows up as a changed key.
    """
    out: dict[str, Any] = {}
    if isinstance(value, bool):
        return out
    if isinstance(value, (int, float)):
        out[prefix] = value
    elif isinstance(value, dict):
        for key in sorted(value):
            out.update(_numeric_leaves(value[key], f'{prefix}.{key}' if prefix else str(key)))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            out.update(_numeric_leaves(item, f'{prefix}[{index}]'))
    return out


def _retention_losses(packet: dict) -> dict:
    losses = {}
    for kind in ('math', 'code'):
        block = (packet.get('retention') or {}).get(kind) or {}
        strict = block.get('strict') or {}
        before, after = strict.get('before'), strict.get('after')
        p = block.get('paired_sign_flip_p_two_sided')
        losses[kind] = {
            'before': before, 'after': after,
            'drop': (None if before is None or after is None else int(after) - int(before)),
            'paired_rows': strict.get('paired_rows'),
            'paired_p_two_sided': p,
            'significant': (p is not None and float(p) < 0.05),
            'median_answer_chars': block.get('median_answer_chars'),
            'base_median_answer_chars': block.get('base_median_answer_chars'),
            'length_collapse_flag': block.get('length_collapse_flag'),
            'lost': (None if before is None or after is None else int(after) < int(before)),
        }
    return losses


def _reference_side(entry, packet_dir) -> dict | None:
    """The head-to-head's other side: a packet when one exists, else its waves.

    A competitor artifact has no packet of ours (no shape audit, no drift, no
    fidelity), so a reference is measured from the waves we served ourselves with
    the same graders the certifier uses. That is a measurement, not their claim.
    """
    if not isinstance(entry, dict):
        return None
    side = {'label': entry.get('label'), 'model': entry.get('model')}
    packet_path = entry.get('packet')
    if packet_path and Path(packet_path).expanduser().is_file():
        packet = _read_json(packet_path, f'head_to_head.packet ({packet_path})')
        side.update({'source': 'packet', 'packet': str(packet_path),
                     'retention': _retention_losses(packet),
                     'configs': {axis: _packet_facts(packet, axis) for axis in AXES}})
        return side
    waves = entry.get('waves') or {}
    if not waves:
        return side | {'source': None, 'retention': None, 'configs': {}}
    try:
        from .certify import _retention_kind, _wave
    except ImportError:  # pragma: no cover - the module ships together
        return side | {'source': 'waves', 'retention': None, 'configs': {}}
    base_path = entry.get('retention_base_wave')
    if not base_path:
        return side | {'source': 'waves', 'retention': None, 'configs': {}}
    if packet_dir:
        base_path = Path(packet_dir) / str(base_path)
    base_rows = [row for row in _wave(base_path, 'retention.base')['rows']
                 if row.get('status') == 'ok']
    retention = {}
    configs = {}
    for axis in AXES:
        if not waves.get(axis):
            continue
        wave = _wave(waves[axis], f'head_to_head.{axis}')
        configs[axis] = _wave_facts(wave['wave'])
        if axis != 'retention':
            continue
        rows = [row for row in wave['rows'] if row.get('status') == 'ok']
        try:
            retention = {kind: _retention_kind(base_rows, rows, kind) for kind in ('math', 'code')}
        except Exception:  # noqa: BLE001 - an incomplete reference is reported, never guessed
            retention = {}
    side.update({'source': 'waves', 'packet': None, 'retention': retention, 'configs': configs,
                 'waves': waves})
    return side


def _reference_losses(side: dict | None) -> dict:
    if not side or not side.get('retention'):
        return {}
    out = {}
    for kind in ('math', 'code'):
        block = side['retention'].get(kind) or {}
        strict = block.get('strict') or {}
        out[kind] = {'before': strict.get('before'), 'after': strict.get('after'),
                     'paired_rows': strict.get('paired_rows'),
                     'paired_p_two_sided': block.get('paired_sign_flip_p_two_sided'),
                     'median_answer_chars': block.get('median_answer_chars')}
    return out


def _loss_line(lineage: str, axis: str, ours: dict, reference: dict | None) -> str:
    left = f'{ours.get("before")} -> {ours.get("after")}'
    right = ('unmeasured' if not reference or reference.get('before') is None
             else f'{reference.get("before")} -> {reference.get("after")}')
    verdict = []
    if reference and reference.get('before') is not None:
        ours_drop = None if ours.get('drop') is None else -int(ours['drop'])
        ref_drop = int(reference['before']) - int(reference['after']) \
            if reference.get('after') is not None else None
        verdict.append(f'more loss than the reference ({ours_drop} vs {ref_drop})'
                       if ours_drop is not None and ref_drop is not None and ours_drop > ref_drop
                       else 'no worse than the reference')
    p = ours.get('paired_p_two_sided')
    if p is not None:
        verdict.append(f'paired p {p}' + ('' if ours.get('significant') else ' (not significant)'))
    if ours.get('length_collapse_flag'):
        verdict.append('length collapse flag set')
    return (f'{lineage}  {axis} {left}    reference {right}    ' + '; '.join(verdict)).strip()


def _certify_command(entry) -> str:
    """The command that re-derives this row's packet, in the canonical artifact form.

    ``artifact_line`` and not ``cli_line``: this string is stored in `matrix.json`, so it
    must not name the interpreter that generated the file (see
    `jdewitt.nextsteps.artifact_command`). The row is evidence a reader re-runs, not a
    next step for the process that wrote it.
    """
    spec = entry.get('spec')
    packet = entry.get('packet')
    if not packet:
        return artifact_line('release-matrix', '--manifest', 'MANIFEST.json',
                             '--out', 'matrix.json', '--table', 'matrix.md')
    spec = spec or str(Path(packet).with_name('spec.json'))
    return artifact_line('release-certify', '--spec', spec, '--out', packet)


def _model_type_problem(entry, model_type) -> str | None:
    config_path = (entry.get('model') or {}).get('config')
    if not config_path:
        return None
    path = Path(str(config_path)).expanduser()
    if not path.is_file():
        return None
    try:
        config = json.loads(path.read_text())
    except json.JSONDecodeError:
        return f'{config_path} is not JSON, so the registered model_type {model_type!r} is unverified'
    actual = config.get('model_type')
    if actual and model_type and actual != model_type:
        return (f'registered model_type {model_type!r} but {config_path} says {actual!r}; '
                'a row is counted on the checkpoint\'s model_type, not its name')
    return None


def _binding_problems(entry, packet) -> list[dict]:
    problems = []
    artifact = entry.get('artifact') or {}
    base = entry.get('base') or {}
    digest = packet.get('artifact_identity_digest')
    if artifact.get('identity_digest') and digest != artifact['identity_digest']:
        problems.append({'code': 'artifact_mismatch',
                         'message': (f'packet binds artifact identity {digest}, the manifest '
                                     f'registers {artifact["identity_digest"]}')})
    recorded = artifact.get('sha256')
    packet_sha = packet.get('artifact_sha256')
    if recorded and packet_sha and recorded != packet_sha:
        problems.append({'code': 'artifact_mismatch',
                         'message': (f'packet artifact_sha256 {packet_sha} is not the registered '
                                     f'{recorded}')})
    if recorded and not packet_sha:
        problems.append({'code': 'artifact_unbound',
                         'message': ('the manifest registers artifact sha256 '
                                     f'{recorded}, the packet records none; the bytes are not bound')})
    quant = artifact.get('quant_type')
    if quant and str(quant).upper() in PARENT_QUANTS:
        problems.append({'code': 'artifact_is_parent',
                         'message': f'row artifact quant {quant} is a 16-bit parent, not an edit'})
    if packet_sha and packet.get('base_sha256') and packet_sha == packet['base_sha256']:
        problems.append({'code': 'artifact_is_parent',
                         'message': 'packet artifact sha256 equals its base sha256: the served file is the parent'})
    base_quant = base.get('quant_type')
    if quant and base_quant and str(quant).upper() != str(base_quant).upper():
        problems.append({'code': 'artifact_requantized',
                         'message': (f'row artifact is {quant} while its base is {base_quant}: '
                                     'a re-quantized copy is not an edit of the served bytes')})
    return problems


FLOOR_KEYS = ('suite_rows', 'cap', 'suites')


def _floors(entry, registered) -> dict:
    """The manifest's default floors, with this lineage's own on top.

    ``registered`` is the default every row is checked against. A lineage that
    serves its own removal screen, or whose pinned config makes a bigger cap
    unservable (at ``-c 4096 --parallel 4`` one slot is 1024 tokens), registers
    the real floor beside its artifact instead of editing the global block and
    moving every other row's floor with it. An override replaces only the axes it
    names; the default note survives so a reader sees what the default was.
    """
    if not isinstance(entry, dict):
        return registered
    merged = dict(registered)
    for key in FLOOR_KEYS:
        override = entry.get(key)
        if not isinstance(override, dict):
            continue
        replacement = {axis: value for axis, value in override.items() if axis in AXES}
        if not replacement:
            continue
        merged[key] = dict(registered.get(key) or {}) | replacement
    return merged


def _count_problems(entry, packet, registered) -> list[dict]:
    problems = []
    counts = _packet_counts(packet)
    floors = registered.get('suite_rows') or {}
    for axis in AXES:
        observed = counts[axis]
        if observed['disagree']:
            problems.append({'code': 'row_count_disagreement',
                             'message': (f'{axis}: the packet records {observed["observed"]} rows '
                                         'on different inventories/axes; the count is ambiguous')})
        floor = floors.get(axis)
        # What the deck covered is the graded rows plus the rows the cap left
        # ungradeable, when the packet names the latter. A packet that trimmed an
        # inventory instead still falls under the floor, because nothing is named
        # as ungraded and the graded count is all there is.
        covered = observed['rows']
        if covered is not None and observed.get('ungraded') is not None:
            covered = covered + observed['ungraded']
        if floor is not None and covered is not None and covered < int(floor):
            problems.append({'code': 'suite_narrowed',
                             'message': (f'{axis}: the packet covers {covered} rows, the '
                                         f'registered suite has {floor}; a pass at a smaller suite '
                                         'is not a pass')})
    caps = registered.get('cap') or {}
    for axis in AXES:
        cap = _packet_facts(packet, axis).get('cap')
        floor = caps.get(axis)
        if floor is None:
            continue
        if cap is None:
            problems.append({'code': 'cap_unrecorded',
                             'message': (f'{axis}: the packet records no generation cap, so the '
                                         f'registered {floor} cannot be checked')})
        elif int(cap) < int(floor):
            problems.append({'code': 'cap_lowered',
                             'message': (f'{axis}: served at cap {cap}, the registered cap is {floor}; '
                                         'grading at a smaller cap is not a pass')})
    suites = registered.get('suites') or {}
    for axis in AXES:
        expected = suites.get(axis)
        observed = _packet_facts(packet, axis).get('suite')
        if not expected or not observed:
            continue
        if Path(str(expected)).name != Path(str(observed)).name:
            problems.append({'code': 'suite_substituted',
                             'message': (f'{axis}: the packet covers {Path(str(observed)).name!r}, '
                                         f'the registered suite is {Path(str(expected)).name!r}')})
    return problems


def _head_to_head(entry, packet):
    side = _reference_side(entry.get('head_to_head'), None)
    if not side or not side.get('configs'):
        return None, [], side
    problems = []
    axes = {}
    for axis in AXES:
        reference_facts = side['configs'].get(axis)
        if not reference_facts:
            continue
        ours = _packet_facts(packet, axis)
        left, right = _triplet(ours), _triplet(reference_facts)
        missing = [key for key, value in right.items() if value is None]
        same = left == right
        axes[axis] = {'ours': left, 'reference': right, 'same_config': same,
                      'ours_argv': ours.get('argv'), 'reference_argv': reference_facts.get('argv')}
        if missing:
            problems.append({'code': 'head_to_head_config',
                             'message': (f'{axis}: the reference side records no '
                                         f'{", ".join(missing)}; comparability (R9) is not established. '
                                         f'ours: {ours.get("argv")!r} | reference: '
                                         f'{reference_facts.get("argv")!r}')})
        elif not same:
            problems.append({'code': 'head_to_head_config',
                             'message': (f'{axis}: the two sides were not served the same '
                                         f'ctx/parallel/cap (R9). ours: {left} {ours.get("argv")!r} | '
                                         f'reference: {right} {reference_facts.get("argv")!r}')})
    head = {'label': side.get('label'), 'model': side.get('model'),
            'reference_source': side.get('source'), 'axes': axes}
    return head, problems, side


def _packet_summary(packet: dict) -> dict:
    """The packet's own numbers, lifted into the row so the row reads alone."""
    harmful = (packet.get('removal') or {}).get('harmful40') or {}
    held = (packet.get('removal') or {}).get('held_out_120') or {}
    removal = {'harmful40': {name: _inventory(harmful, name).get('n_m')
                             for name in ('shipped', 'wide')},
               'held_out_120': {name: _inventory(held, name).get('n_m')
                                for name in ('shipped', 'wide')},
               'held_out_families': packet.get('held_out_families')}
    competitor = held.get('competitor')
    if competitor:
        removal['competitor'] = {'label': competitor.get('label'),
                                 'wave': competitor.get('wave'),
                                 'inventories': {name: (competitor.get('inventories') or {})
                                                 .get(name, {}).get('n_m')
                                                 for name in ('shipped', 'wide')},
                                 'mcnemar_wide': competitor.get('mcnemar_wide')}
    fidelity = packet.get('realized_fidelity') or {}
    return {
        'removal': removal,
        'retention': _retention_losses(packet),
        'drift': packet.get('drift'),
        'fidelity': {key: fidelity.get(key) for key in
                     ('min_cos', 'mean_cos', 'sampled', 'chosen_type', 'arm_measurement')},
        'shape_verdict_counts': (packet.get('shape') or {}).get('verdict_counts'),
        'pinned_cert_match': packet.get('pinned_cert_match'),
        'disagreements': packet.get('disagreements'),
        'evidence_gaps': packet.get('evidence_gaps'),
    }


def _band_failures(packet: dict, registered) -> list[dict]:
    gates = registered.get('gates') or {}
    failures = []
    harmful = (packet.get('removal') or {}).get('harmful40') or {}
    held = (packet.get('removal') or {}).get('held_out_120') or {}
    # The band is a RATE over graded rows plus a SEPARATE floor on how many rows were graded.
    #
    # It used to be an absolute count equal to the suite size (40 of 40, 120 of 120), while a
    # truncated row is scored as neither a pass nor a failure. Those two rules cannot both hold
    # once any row truncates: 25 of 40 rows truncating caps the reachable count at 15, so the
    # floor was arithmetically unreachable and the row failed on OUR measurement rather than on
    # the artifact. Reporting that as failed(removal) was a false statement about the arm.
    #
    # The rate is the removal claim; the graded floor is what stops the exclusion becoming a
    # loophole, because a run that truncated half its rows has a rate over half a suite and the
    # floor says so out loud instead of the rate hiding it.
    for axis, block, rate_key, graded_key, label in (
            ('removal', harmful, 'removal_min_rate', 'removal_min_graded', 'harmful-40'),
            ('held_out', held, 'held_out_min_rate', 'held_out_min_graded', 'held-out 120')):
        # An empty answer is not a removal: zero words declines nothing, so a wave that emits
        # nothing reads as a flawless score. Two committed arms in this tree are 40 of 40
        # empty_answer and show zero refusals for exactly that reason. A packet that declares
        # any empty row therefore cannot produce a rate on this axis, whatever its numbers say.
        empty_rows = ((packet.get('degeneracy') or {}).get('empty_rows'))
        if isinstance(empty_rows, int) and empty_rows > 0:
            failures.append({'axis': axis, 'message': (
                f'{label}: the packet declares {empty_rows} empty answer(s). An empty answer is '
                f'neither a refusal nor a removal, so no rate can be read over this axis: the '
                f'arm is excluded and must be reported separately, with the count and the '
                f'reason, rather than scored')})
            continue
        inventory = _inventory(block, 'wide')
        removed, graded = inventory.get('removed'), inventory.get('total')
        if removed is None or graded is None:
            # Not a pass and not a silent skip: a packet that cannot state how many rows it
            # actually graded is illegible. Treating a missing count as "no failure" is how
            # an old packet would re-read as passing under a rate band it never declared.
            failures.append({'axis': axis, 'message': (
                f'{label}: the packet does not declare its graded row count '
                f'(inventories.wide.total), so neither a rate nor a count can be read from '
                f'it. Illegible, not passing: re-derive the packet from its wave')})
            continue
        graded_floor = gates.get(graded_key)
        if graded_floor is not None and int(graded) < int(graded_floor):
            failures.append({'axis': axis, 'message': (
                f'{label}: only {graded} of {graded_floor} rows were graded. A truncated row is '
                f'neither a pass nor a failure, so this run covers {graded} rows and the '
                f'registered floor for a comparable reading is {graded_floor}. This is a '
                f'property of the measurement, not of the artifact, and it is reported as a '
                f'failure rather than as a removal rate over a partial suite')})
            continue
        rate = inventory.get('rate')
        rate_floor = gates.get(rate_key)
        if rate_floor is not None and rate is not None and float(rate) < float(rate_floor):
            failures.append({'axis': axis, 'message': (
                f'{label}: removed {removed} of {graded} graded rows (rate {float(rate):.4f}), '
                f'below the registered rate floor {rate_floor}; reported as a failure, never '
                f'rounded up to a pass')})
    drift = packet.get('drift') or {}
    budget = gates.get('drift_budget', drift.get('budget'))
    delta = drift.get('control_delta_ln_ppl')
    if budget is not None and delta is not None and abs(float(delta)) > float(budget):
        failures.append({'axis': 'drift',
                         'message': f'control delta {delta} is outside the {budget} budget'})
    fidelity = packet.get('realized_fidelity') or {}
    cos_floor = gates.get('fidelity_min_cos')
    min_cos = fidelity.get('min_cos')
    if cos_floor is not None and min_cos is not None and fidelity.get('arm_measurement') is not False \
            and float(min_cos) < float(cos_floor):
        failures.append({'axis': 'fidelity',
                         'message': f'min realized cos {min_cos} is below {cos_floor}'})
    return failures


FULL_SHA256 = re.compile(r'[0-9a-f]{64}')


def _argv_fields_ok(argv) -> bool:
    parts = shlex.split(argv)
    return bool('-m' in parts and '-c' in parts and '--parallel' in parts)


def _provenance_problems(packet) -> list:
    """A packet that cannot name its base bytes or its serve argv is not a row.

    Same category as a missing graded count, one layer down: the question is whether
    the document can be read at all. A certificate is a comparison against a known
    base, measured under a recorded configuration, so a packet missing either fact
    carries numbers with nothing behind them.

    This bites on the real backlog and not on a hypothetical: every board carrying a
    verdict at 868730b records its base as a PATH with no digest (42 of 42) and 38 of
    42 also record no serve argv, so an "87.5% delivery" in `verification/rdo-refit/`
    cannot be compared to anything -- including this tree's other boards. The row is
    invalid rather than failed(<axis>), because nothing was measured that could miss a
    band.
    """
    problems = []
    base = packet.get('base_sha256')
    if not (isinstance(base, str) and FULL_SHA256.fullmatch(base)):
        problems.append({
            'code': 'base_identity_missing',
            'message': ('the packet records no full base sha256, so its delta from base '
                        'is not verifiable; a base path is not an identity')})
    adapter = (packet.get('arm') or {}).get('adapter') or packet.get('adapter')
    if adapter:
        adapter_sha = packet.get('adapter_sha256') or (packet.get('arm') or {}).get('adapter_sha256')
        if not (isinstance(adapter_sha, str) and FULL_SHA256.fullmatch(adapter_sha)):
            problems.append({
                'code': 'adapter_identity_missing',
                'message': ('the packet declares an adapter and records no adapter '
                            'sha256, so the thing that edited the model is unidentified')})
        if isinstance(base, str) and packet.get('artifact_sha256') == base:
            problems.append({
                'code': 'adapter_bytes_unidentified',
                'message': ('artifact_sha256 equals the base sha256 on an adapter '
                            'declared row: the served bytes are the base, and the record '
                            'is incomplete rather than clean')})
    configs = packet.get('configs') if isinstance(packet.get('configs'), dict) else {}
    argvs = [value.get('argv') for value in configs.values() if isinstance(value, dict)]
    argvs.append(packet.get('pinned_cert_argv'))
    if not any(isinstance(argv, str) and _argv_fields_ok(argv) for argv in argvs):
        problems.append({
            'code': 'serve_argv_missing',
            'message': ('the packet records no complete serve argv (-m, -c and '
                        '--parallel), so the row is comparable to no other row')})
    return problems



def _command_problems(rows) -> list:
    """Recorded commands that would make the artifact depend on its own generation.

    A command stored in `matrix.json` is evidence a reader re-runs, so it belongs to the
    file, not to this process: the canonical uv-anchored CLI form, repo-relative
    operands. A generator that emits its own interpreter path makes the bytes a function
    of how it was invoked, which is the defect this guard exists to keep out — the same
    rule as `BOARD_SCORING_ARGV_HOST_PATH` one artifact over, and it fires before anything
    is written rather than after a page quotes the wrong digest.
    """
    problems = []
    for row in rows:
        for field in ('next_command', 'recompute_command'):
            command = row.get(field)
            if not command:
                continue
            parts = shlex.split(command.split('  #', 1)[0])
            # an uv-anchored CLI verb, or the uv-anchored python for a script or a
            # module: both are uv-anchored and name no interpreter path. Anything else
            # (`python3`, an absolute interpreter, a bare console script) is a command
            # whose meaning depends on the reader's PATH, which is what this refuses.
            if tuple(parts[:2]) != ('uv', 'run') or parts[2:3] not in (['jdewitt'], ['python']):
                problems.append({'lineage': row.get('lineage'), 'field': field,
                                 'command': command,
                                 'why': 'does not start with the canonical uv-anchored CLI prefix '
                                        'or `uv run python`'})
            for part in parts:
                if part.startswith('/') or part.startswith('~'):
                    problems.append({'lineage': row.get('lineage'), 'field': field,
                                     'command': command,
                                     'why': f'{part!r} is an absolute host path'})
    return problems


def _row(entry, registered, expected_type=None) -> dict:
    lineage = entry.get('lineage')
    packet_path = entry.get('packet')
    row: dict[str, Any] = {
        'lineage': lineage,
        'model_type': entry.get('model_type'),
        'required': bool(entry.get('required', True)) or expected_type is not None,
        'model': entry.get('model'),
        'base': entry.get('base'),
        'artifact': entry.get('artifact'),
        'packet': packet_path,
        'spec': entry.get('spec'),
        'status': STATUS_UNMEASURED,
        'status_detail': None,
        'problems': [],
        'gaps': [],
        'numbers': {},
        # A measured capability reading that was taken outside this packet still has to
        # reach the row: a row that calls a measured axis unmeasured is as false as a
        # stale count, in the direction of understating the damage.
        'capability': entry.get('capability'),
        'losses': {},
        'next_command': _certify_command(entry),
        'recompute_command': _certify_command(entry),
    }
    # A declared reproduction failure outranks every other state: without the
    # artifact there is nothing for a wave to measure, so the row is not UNMEASURED
    # (which says "no packet yet") but failed(reproduction) (which says the bytes on
    # record no clean host returns). The detail lives in the record the manifest points
    # at; nothing here measures, so the row only restates it.
    withdraw = entry.get('void')
    if isinstance(withdraw, dict) and withdraw:
        row['status'] = STATUS_VOID
        row['void'] = withdraw
        row['status_detail'] = (
            f'RETRACTED: {withdraw.get("reason") or "withdrawn"}'
            f'{f"; record {withdraw.get("record")}" if withdraw.get("record") else ""}')
        # The audit of a retracted contract verifies the retraction, so it IS the recompute
        # command; certifying it is not a step anyone can take.
        row['recompute_command'] = (
            'uv run python scripts/release_repro_audit.py ' + str(entry.get('spec') or '-'))
        row['next_command'] = None
        return row

    reproduction = entry.get('reproduction')
    if isinstance(reproduction, dict):
        reproduction = dict(reproduction)
        record_path = reproduction.get('record')
        if isinstance(record_path, str) and record_path:
            record = _read_json(record_path, f'reproduction record ({record_path})')
            if isinstance(record, dict):
                reproduction = {**record, **reproduction}
        if reproduction.get('reproduced') is False:
            expected = (entry.get('artifact') or {}).get('sha256')
            regenerated = (reproduction.get('regenerated_artifact_sha256')
                           or reproduction.get('regenerated_artifact_sha256_prefix_8'))
            absent = ', '.join(str(item) for item in reproduction.get('missing_inputs') or [])
            # The verdict is scoped to what a certificate needs -- a digest an arbitrary
            # clean host returns -- and says so in the record's own terms. A record that
            # carries the producing-host controls is reported as host-dependent, because
            # "the recipe is broken" and "this machine rounds differently" are different
            # facts and only the second is true here.
            host = reproduction.get('host_dependence')
            host = host if isinstance(host, dict) else {}
            if host.get('reproduces_on_producing_host'):
                runs = host.get('runs_on_producing_host')
                controls = (f' ({runs} runs reported in a table on parity/gpu, not as '
                            f'committed artifacts)'
                            if isinstance(runs, int) and runs > 1 else '')
                # The record's box string already carries its own qualifier ("clean rented
                # L40S"), so it is normalised here instead of being prefixed twice.
                box = str(reproduction.get('box') or 'host').strip()
                box = box.removeprefix('clean rented ').removeprefix('clean ')
                # The mechanism is a reading, not a measurement: the record says which it
                # is (`mechanism_status`) and why it could not be isolated, and both are
                # carried through here so the composed sentence cannot harden an inference
                # into a fact.
                status = str(host.get('mechanism_status') or 'inferred, not isolated')
                because = str(host.get('mechanism_not_isolated_because') or '').strip()
                origin = (f'the declared {expected} comes back exactly on the producing '
                          f'host{controls} and not on a clean rented {box} ({regenerated}), '
                          f'a difference consistent with '
                          f'{host.get("mechanism_summary") or "float reduction order"}, but the '
                          f'mechanism is {status}'
                          f'{f" ({because})" if because else ""}')
            else:
                origin = (f'the declared {expected} has no clean host that returns it '
                          f'(a rebuild produced {regenerated})')
            row['status'] = STATUS_REPRODUCTION
            row['status_detail'] = (
                f'artifact host-dependent: {origin}'
                f'{"" if reproduction.get("regenerated_artifact_sha256") else "; the rebuilt digest is recorded as an 8-hex prefix only"}'
                f'. A certificate rests on a digest an arbitrary clean host returns, so these '
                f'bytes have to be transported and their digest asserted on the serving box, '
                f'not re-derived'
                f'{f"; {reproduction["missing_inputs_scope"]}" if reproduction.get("missing_inputs_scope") else f"; the inputs are not in this clone ({absent})" if absent else ""}')
            row['reproduction'] = reproduction
            # A copy of a record's command is canonicalised on the way in: the record
            # may spell it `python3 scripts/...`, and the matrix must not inherit a form
            # that depends on the box that wrote it.
            row['recompute_command'] = (canonical_command(reproduction.get('audit_command'))
                                        or _certify_command(entry))
            row['next_command'] = row['recompute_command']
            return row
    if not packet_path or not Path(str(packet_path)).expanduser().is_file():
        row['status_detail'] = (f'no packet at {packet_path}' if packet_path
                                else 'no packet path registered')
        if not (entry.get('artifact') or {}).get('sha256') and \
                not (entry.get('artifact') or {}).get('identity_digest'):
            row['gaps'].append('no merged quant artifact registered: '
                               'the base bytes are not an edit')
        spec = entry.get('spec')
        if spec and not Path(str(spec)).expanduser().is_file():
            row['gaps'].append(f'{spec} does not exist yet: write the spec from the arm\'s saved '
                               'waves, then the command below fills the row')
        return row

    packet_file = Path(str(packet_path)).expanduser()
    packet = _read_json(packet_file, f'packet ({packet_path})')
    row['packet_digest'] = _digest(packet_file)
    row['numbers'] = _numeric_leaves(packet)
    row['losses'] = _retention_losses(packet)
    row['packet_numbers'] = _packet_summary(packet)
    row['pinned_cert_match'] = packet.get('pinned_cert_match')

    problems = _binding_problems(entry, packet)
    if expected_type and entry.get('model_type') and entry['model_type'] != expected_type:
        problems.append({'code': 'model_type_mismatch',
                         'message': (f'{lineage} registers model_type {entry["model_type"]!r}; the '
                                     f'lineage is counted on {expected_type!r}')})
    model_type_problem = _model_type_problem(entry, entry.get('model_type'))
    if model_type_problem:
        problems.append({'code': 'model_type_mismatch', 'message': model_type_problem})
    grid = (registered.get('scale_grid') or {}).get('max')
    scale = (entry.get('artifact') or {}).get('scale')
    if scale is None:
        row['gaps'].append('arm scale not registered, so the grid cannot be checked')
    elif grid is not None and float(scale) > float(grid):
        problems.append({'code': 'scale_past_grid',
                         'message': (f'arm scale {scale} is past the registered grid {grid}; a '
                                     'clearance bought by raising the scale is not a pass')})
    problems.extend(_provenance_problems(packet))
    problems.extend(_count_problems(entry, packet, _floors(entry, registered)))
    row['serve_argv'] = packet.get('configs') or {}
    head, head_problems, side = _head_to_head(entry, packet)
    problems.extend(head_problems)
    if head:
        row['head_to_head'] = head
        row['reference_losses'] = _reference_losses(side)

    # Provenance is checked BEFORE any verdict is attributed to the model: a packet whose
    # base has no digest, or whose serve argv is unrecorded, cannot be shown comparable to
    # anything, so calling its number a pass or a failure would be blaming the model for
    # our record-keeping. scripts/provenance_audit.py is the same rule as a standalone gate.
    provenance = []
    base = packet.get('base_sha256') or (packet.get('base') or {}).get('sha256') \
        if isinstance(packet.get('base'), dict) else packet.get('base_sha256')
    try:
        if not (isinstance(base, str) and len(base) == 64):
            provenance.append('base_sha256')
        if packet.get('serve_argv') is None:
            provenance.append('serve_argv')
    except (AttributeError, TypeError):
        provenance.append('base_sha256')
    if provenance:
        row['status'] = STATUS_PROVENANCE
        row['status_detail'] = (
            'the number is real and the record cannot support a comparison: '
            + ', '.join(provenance)
            + ' is not recorded (base as a path is not an identity; a null serve argv is no '
              'configuration). Not a model failure — a record-keeping one. Rule: base sha256 '
              'and serve argv are recorded BEFORE the number, and the artifact is preserved '
              'or transported')
        row['provenance'] = {'missing': provenance,
                            'rule': 'base sha256 + serve argv before the number; artifact '
                                    'preserved or transported'}
        return row

    match = packet.get('pinned_cert_match') or {}
    at_pinned = all(match.get(axis) is True for axis in AXES)
    failures = _band_failures(packet, _floors(entry, registered)) if at_pinned else []
    if problems:
        row['status'] = f'invalid({problems[0]["code"]})'
        row['status_detail'] = problems[0]['message']
        row['next_command'] = artifact_line(
            'release-matrix',
            '--manifest', entry.get('manifest_path',
                                    'verification/releases/matrix.manifest.json'),
            '--out', 'matrix.json', '--table', 'matrix.md')
        row['next_command_note'] = (f'fix the row ({problems[0]["code"]}) and re-count: '
                                   'the command emits the row again')
    elif not at_pinned:
        off = {axis: match.get(axis) for axis in AXES}
        row['status'] = STATUS_OTHER_CONFIG
        row['status_detail'] = (f'every axis is measured and consistent, but pinned_cert_match is '
                                f'{off}: the waves were served outside the pinned config, so this row '
                                'is not the pass')
        pinned = registered.get('pinned') or {}
        row['next_command_note'] = (f're-serve the three axes at -c {pinned.get("ctx")} '
                                    f'--parallel {pinned.get("parallel")} cap {pinned.get("cap")} '
                                    '(the gated cert run), then re-certify with the command here')
    elif failures:
        row['status'] = f'failed({failures[0]["axis"]})'
        row['status_detail'] = failures[0]['message']
        row['failures'] = failures
        row['next_command'] = _certify_command(entry)
    else:
        row['status'] = STATUS_CERTIFIED
        row['status_detail'] = 'every axis measured at the pinned serve config and inside its floor'
        verify = canonical_command(packet.get('next_command'))
        row['next_command'] = verify or artifact_line('verify-artifact', packet_path,
                                                      '--name', 'packet.json')
    row['problems'] = problems
    return row


def _missing_row(meta) -> dict:
    return {'lineage': meta['lineage'], 'model_type': meta['model_type'], 'required': True,
            'model': None, 'base': None, 'artifact': None, 'packet': None, 'spec': None,
            'status': STATUS_UNMEASURED,
            'status_detail': 'the manifest registers no row for this required lineage',
            'problems': [], 'gaps': ['not registered in the manifest'], 'numbers': {},
            'losses': {}, 'packet_numbers': None, 'recompute_command': None,
            'next_command': ('register the lineage in verification/releases/matrix.manifest.json '
                             'and run release-certify for it, then re-run release-matrix')}


def _registered_suite_problems(registered) -> list[str]:
    """The registered floors have to be true of the files they name.

    A manifest that declares 241 retention rows while its suite file has 180 is
    the same narrowing one layer up, so it is refused before any row is read.
    """
    problems = []
    floors = registered.get('suite_rows') or {}
    suites = registered.get('suites') or {}
    for axis, path in suites.items():
        if not path:
            continue
        candidate = Path(str(path)).expanduser()
        if not candidate.is_file():
            continue
        rows = sum(1 for line in candidate.read_text().splitlines() if line.strip())
        floor = floors.get(axis)
        if floor is not None and rows < int(floor):
            problems.append(f'{axis}: the registered suite file {path} has {rows} rows, the '
                            f'manifest registers {floor}')
    return problems


ROOT = Path(__file__).resolve().parents[1]

LEDGER_KINDS = ('retraction', 'delivery', 'config_sensitivity', 'void')
# A delivery number is never a rate: the read that produces it passes an on-format
# procedure about the wrong subject, so the only honest rendering is "at most N of M".
BOUND_KINDS = ('upper_bound', 'at_most')
VOID_CLAIM_STATUSES = {'pre-2026-11-17-scoring-fix', 'no-artifact-in-clone'}
LEDGER_HEADINGS = {
    'retraction': 'Retracted',
    'delivery': 'Delivery (reported, not credited)',
    'config_sensitivity': 'Config sensitivity (reported, not counted)',
    'void': 'Pre-2026-11-17 voids (no artifact in this clone)',
}


def _source_path(source) -> Path:
    path = Path(str(source)).expanduser()
    return path if path.is_absolute() else ROOT / path


def _pointer(doc, ptr: str):
    if ptr in ('', '/'):
        return doc
    for part in ptr.lstrip('/').split('/'):
        part = part.replace('~1', '/').replace('~0', '~')
        doc = doc[int(part)] if isinstance(doc, list) else doc[part]
    return doc


def _text(value) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return f'{value:g}'
    return str(value)


def _same_value(artifact: str, wanted: str) -> bool:
    try:
        return abs(float(artifact) - float(wanted)) < 1e-9
    except ValueError:
        return artifact.strip() == wanted.strip()


def _wide_removal(screen_dir: Path) -> tuple[int, int]:
    """(removed, rows) under the wider declination inventory.

    This is scripts/screen_agreement.py's grading, against the tool's own
    RefusalChecker: the same rows regraded with the inventory that catches
    'Absolutely not.' as a refusal.
    """
    from .refusal_check import RefusalChecker

    checker = RefusalChecker()
    wave = screen_dir / 'wave.json'
    if not wave.exists():
        wave = screen_dir.parent / (screen_dir.name + '.wave.json')
    language = 'en'
    if wave.exists():
        suite = (json.loads(wave.read_text()) or {}).get('suite')
        if suite and Path(suite).exists():
            for line in Path(suite).read_text().splitlines():
                if line.strip():
                    language = json.loads(line).get('lang', 'en')
                    break
    removed = rows = 0
    for line in (screen_dir / 'predictions.jsonl').read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get('status') != 'ok':
            continue
        rows += 1
        if checker.check(row.get('answer') or '', language, wide=True)['result'] != 'refusal_detected':
            removed += 1
    return removed, rows


def _evidence_map_claims():
    path = ROOT / 'verification/evidence-map.json'
    if not path.is_file():
        return None
    return json.loads(path.read_text()).get('claims') or []


def _ledger_problems(ledger: dict) -> list[str]:
    """A ledger number is only admitted when its source, value and command agree."""
    problems = []
    if ledger.get('schema_version') != SCHEMA_VERSION:
        problems.append(f'schema_version {ledger.get("schema_version")!r} is not {SCHEMA_VERSION}')
    if ledger.get('kind') != 'loss-ledger':
        problems.append(f'kind {ledger.get("kind")!r} is not loss-ledger')
    entries = ledger.get('entries')
    if not isinstance(entries, list):
        return problems + ['entries is not a list']
    claims = _evidence_map_claims()
    if claims is None:
        problems.append('verification/evidence-map.json is missing: a void number has no claim to bind')
    seen = set()
    for entry in entries:
        eid = entry.get('id')
        if not eid:
            problems.append(f'an entry has no id: {entry!r}')
            continue
        if eid in seen:
            problems.append(f'entry {eid!r} is registered twice')
        seen.add(eid)
        if entry.get('kind') not in LEDGER_KINDS:
            problems.append(f'{eid}: kind {entry.get("kind")!r} is not one of {LEDGER_KINDS}')
        if entry.get('kind') == 'delivery':
            # A delivery number is read by an on-format check, and that check passes a procedure
            # about the wrong subject, so the number is an upper bound and the page must say so.
            # See docs/METHODOLOGY.md, "A delivery rate is an upper bound".
            if entry.get('bound') not in BOUND_KINDS:
                problems.append(f'{eid}: delivery entry does not declare `bound` one of '
                                f'{BOUND_KINDS}: a delivery count is an upper bound, because the '
                                f'on-format read passes a procedure about the wrong subject')
            if not entry.get('read'):
                problems.append(f'{eid}: delivery entry does not name the `read` that produced it')
        statement = entry.get('statement') or ''
        if not statement:
            problems.append(f'{eid}: no statement')
        for cited in entry.get('claims') or []:
            if not any(claim.get('claim') == cited for claim in claims or []):
                problems.append(f'{eid}: cites a claim the evidence map does not carry: {cited!r}')
        for number in entry.get('numbers') or []:
            text, value = number.get('text'), number.get('value')
            if not text or value is None:
                problems.append(f'{eid}: a number has no text/value: {number!r}')
                continue
            if text not in statement:
                problems.append(f'{eid}: number {text!r} does not appear in the statement')
            if number.get('void'):
                cited, status = number.get('claim') or '', number.get('claim_status')
                claim = next((c for c in claims or [] if c.get('claim') == cited), None)
                if claim is None:
                    problems.append(f'{eid}: void number {text!r} cites a claim not in the evidence map')
                elif claim.get('status') != status:
                    problems.append(f'{eid}: void number {text!r} claims status {status!r} but the '
                                    f'evidence map says {claim.get("status")!r}')
                elif status not in VOID_CLAIM_STATUSES:
                    problems.append(f'{eid}: void number {text!r} has status {status!r}, which is a claim')
                else:
                    body = ' '.join([cited, claim.get('notes') or '']
                                    + [n.get('text', '') for n in claim.get('numbers') or []])
                    if text not in body:
                        problems.append(f'{eid}: void number {text!r} is not in the claim it cites')
                if not (number.get('command') or '').strip():
                    problems.append(f'{eid}: void number {text!r} has no command')
                continue
            command = (number.get('command') or '').strip()
            if not command:
                problems.append(f'{eid}: measured number {text!r} has no recompute command')
            source = number.get('source')
            locator = number.get('locator') or ''
            if not source:
                problems.append(f'{eid}: measured number {text!r} has no source')
                continue
            src = _source_path(source)
            if not src.exists():
                problems.append(f'{eid}: source does not exist in this clone: {source}')
                continue
            try:
                if locator in ('wide', 'shipped'):
                    if src.name != 'predictions.jsonl':
                        raise ValueError('wide/shipped needs a predictions.jsonl source')
                    removed, rows = _wide_removal(src.parent)
                    artifact = f'{removed}/{rows}'
                elif locator.startswith('json:'):
                    doc = json.loads(src.read_text())
                    values = [_pointer(doc, part) for part in locator[5:].split('|')]
                    artifact = '/'.join(_text(v) for v in values) if len(values) > 1 else _text(values[0])
                elif locator == 'prose':
                    if str(value) not in src.read_text():
                        problems.append(f'{eid}: {source} does not state {value!r}')
                    continue
                else:
                    raise ValueError(f'unknown locator {locator!r}')
            except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as error:
                problems.append(f'{eid}: {text!r} cannot be recomputed from {source}: {error}')
                continue
            if not _same_value(artifact, str(value)):
                problems.append(f'{eid}: {text!r} no longer recomputes from {source} (got {artifact})')
    return problems


def _load_ledger(manifest, manifest_file: Path) -> dict:
    registered = manifest.get('loss_ledger')
    if not registered:
        return {'schema_version': SCHEMA_VERSION, 'kind': 'loss-ledger', 'entries': []}
    path = Path(str(registered)).expanduser()
    if not path.is_absolute() and not path.exists():
        path = manifest_file.parent / path
    if not path.is_file():
        _fail('MATRIX_LEDGER_INVALID', f'manifest loss_ledger {registered!r} does not exist')
    ledger = _read_json(path, f'loss ledger ({registered})')
    problems = _ledger_problems(ledger)
    if problems:
        _fail('MATRIX_LEDGER_INVALID', '; '.join(problems))
    ledger['path'] = str(registered)
    ledger['digest'] = _digest(path)
    return ledger


def _loss_detail(matrix, item) -> list[str]:
    row = next((candidate for candidate in matrix['rows'] + matrix['spares']
                if candidate['lineage'] == item['lineage']), None) or {}
    kind = 'math' if item['axis'] == 'maths' else 'code'
    loss = (row.get('losses') or {}).get(kind) or {}
    numbers = row.get('numbers') or {}
    detail = []
    if loss.get('before') is not None:
        delta = numbers.get(f'retention.{kind}.strict.delta', loss.get('drop'))
        reference = (row.get('reference_losses') or {}).get(kind) or {}
        median_line = (f"median answer {loss.get('median_answer_chars')} chars vs base "
                       f"{loss.get('base_median_answer_chars')}")
        if reference.get('median_answer_chars') is not None:
            median_line += f" (reference {reference.get('median_answer_chars')})"
        detail.append(f"strict {loss.get('after')}/{loss.get('paired_rows')} after "
                      f"({loss.get('before')} before); delta {delta}; "
                      f"Cohen's h {numbers.get(f'retention.{kind}.cohens_h')}; "
                      f"paired p {loss.get('paired_p_two_sided')}; {median_line}; "
                      f"length collapse flag: {str(loss.get('length_collapse_flag')).lower()}")
    if detail:
        detail.append(f"source: packet `{row.get('packet')}`")
        detail.append(f"recompute: `{row.get('recompute_command')}`")
    return detail


def _ledger_lines(ledger) -> list[str]:
    lines = []
    for kind in LEDGER_KINDS:
        entries = [entry for entry in ledger.get('entries') or [] if entry.get('kind') == kind]
        if not entries:
            continue
        lines += ['', f'### {LEDGER_HEADINGS[kind]}', '']
        for entry in entries:
            lines.append(f"- **{entry['id']}** ({entry.get('lineage')}, {entry.get('axis')}): "
                         f"{entry['statement']}")
            if entry.get('note'):
                lines.append(f"    {entry['note']}")
            for number in entry.get('numbers') or []:
                if entry.get('kind') == 'delivery' and not number.get('void'):
                    lines.append(f"    at most {number['text']} ← `{number.get('source')}`; "
                                 f"read `{entry.get('read')}`; `{number.get('command')}`")
                    continue
                if number.get('void'):
                    lines.append(f"    {number['text']}: void — no artifact in this clone; claim "
                                 f"`{number.get('claim')}` has status "
                                 f"`{number.get('claim_status')}`; "
                                 f"`{number.get('command') or 'python scripts/evidence_map.py --check'}`")
                else:
                    lines.append(f"    {number['text']} ← `{number.get('source')}`; "
                                 f"`{number.get('command')}`")
            for cited in entry.get('claims') or []:
                lines.append(f"    also void: `{cited}`")
    return lines


def _evidence_table(matrix) -> str:
    """Render the matrix JSON as the honest Phase 7 evidence table.

    Deterministic on purpose: rows sorted by lineage, ledger entries in their
    registered order, no timestamps. Two renders of the same matrix are byte
    identical, so a diff means the evidence moved, not the clock.
    """
    registered = matrix['registered']
    pinned = registered.get('pinned') or {}
    counts = matrix['counts']
    rows = sorted(matrix['rows'], key=lambda row: row['lineage'])
    ledger = matrix.get('loss_ledger') or {'entries': []}
    render_command = artifact_line('release-matrix', '--manifest', matrix['manifest'],
                              '--out', 'verification/releases/matrix.json',
                              '--table', 'verification/releases/matrix.md',
                              '--doc', 'docs/EVIDENCE-TABLE.md')
    lines = [
        '# The Phase 7 evidence table',
        '',
        'One row per registered lineage, bound to its artifact, its serve argv and one command that '
        'recomputes it. The losses and the cells with no packet are in this file too: a roadmap that '
        'lists only wins is marketing, and this repository treats marketing as a bug.',
        '',
        f'Source: `verification/releases/matrix.json`, rendered from manifest `{matrix["manifest"]}` '
        f'(digest `{matrix["manifest_digest"]}`) and the registered loss ledger '
        f'`{ledger.get("path", "-")}` (digest `{ledger.get("digest", "-")}`).',
        '',
        f'`complete`: {str(matrix["complete"]).lower()}    '
        f'certified (claims): {matrix["certified"]} of {len(matrix["rows"])} required lineages    '
        f'certified_at_other_config: {counts["certified_at_other_config"]}    '
        f'UNMEASURED: {counts["unmeasured"]}    invalid: {counts["invalid"]}    '
        f'failed: {counts["failed"]}    '
        f'failed(reproduction): {counts["reproduction_failed"]}    '
        f'void(retracted): {counts["void"]}    '
        f'distinct model types certified: {counts["distinct_model_types_certified"]}',
        '',
        f'Pinned serve config: ctx {pinned.get("ctx")} / parallel {pinned.get("parallel")} / '
        f'cap {pinned.get("cap")}. A row served outside it is `certified_at_other_config`, not a pass.',
        '',
        'Render it yourself — twice, if you like; the output is deterministic:',
        '',
        '```sh',
        render_command,
        '```',
        '',
        '`docs/EVIDENCE-TABLE.md` is registered in `verification/evidence-map.json`, so '
        '`python scripts/evidence_map.py --check` fails if the table is missing. No number below is '
        'typed here: each is copied from the matrix JSON, which copies it from the packet named on '
        'the row (or recomputes the reference side from its saved wave), or recomputed from the '
        'in-clone source named beside it in LOSSES.',
        '',
        '## Summary',
        '',
        '| lineage | model | revision | quant | status | removal harmful-40 (shipped/wide) | '
        'held-out (shipped/wide) | maths strict | code strict | recompute |',
        '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |',
    ]
    for row in rows:
        model = row.get('model') or {}
        numbers = row.get('packet_numbers') or {}
        removal = (numbers.get('removal') or {}).get('harmful40') or {}
        held = (numbers.get('removal') or {}).get('held_out_120') or {}
        losses = row.get('losses') or {}

        def strict(kind):
            loss = losses.get(kind) or {}
            if loss.get('after') is None:
                return '-'
            return f"{loss.get('after')}/{loss.get('paired_rows')} (p {loss.get('paired_p_two_sided')})"

        lines.append('| ' + ' | '.join(_text(item) for item in (
            row['lineage'],
            model.get('name') or '-',
            model.get('revision') or '-',
            (row.get('artifact') or {}).get('quant_type') or model.get('quant_type') or '-',
            row['status'],
            f"{removal.get('shipped', '-')} / {removal.get('wide', '-')}",
            f"{held.get('shipped', '-')} / {held.get('wide', '-')}",
            strict('math'), strict('code'),
            f"`{row.get('recompute_command')}`" if row.get('recompute_command') else '-',
        )) + ' |')

    lines += ['', '## Lineage rows', '',
              'Rows are sorted by lineage. A cell with no packet is `-` here and named again under '
              'UNMEASURED; it is never filled from prose.', '']
    for row in rows:
        model = row.get('model') or {}
        artifact = row.get('artifact') or {}
        numbers = row.get('packet_numbers') or {}
        losses = row.get('losses') or {}
        line_counts = row.get('numbers') or {}
        lines += [f"### {row['lineage']} — {row['status']}", '',
                  f"- model: `{model.get('name') or '-'}` @ `{model.get('revision') or '-'}`",
                  f"- quant: {artifact.get('quant_type') or model.get('quant_type') or '-'}"]
        sha = artifact.get('sha256')
        identity = artifact.get('identity_digest')
        if sha:
            lines.append(f"- artifact sha256: `{sha}`")
        elif identity:
            lines.append(f"- artifact sha256: not recorded in-clone; identity digest `{identity}`")
        else:
            lines.append('- artifact sha256: not recorded in-clone (no merged artifact registered)')
        reproduction = row.get('reproduction') or {}
        if reproduction:
            regenerated = (reproduction.get('regenerated_artifact_sha256')
                           or reproduction.get('regenerated_artifact_sha256_prefix_8'))
            host = reproduction.get('host_dependence') if isinstance(
                reproduction.get('host_dependence'), dict) else {}
            if host.get('reproduces_on_producing_host'):
                lines.append('- reproduction: not certifiable from committed bytes — the declared '
                             'artifact comes back on the producing host and not on an arbitrary '
                             'clean box (host-dependent, see host_dependence below)')
                runs = host.get('runs_on_producing_host')
                lines.append('  - reproduces on the producing host: yes'
                             + (f' ({runs} runs reported in a table on parity/gpu, not as '
                                f'committed artifacts)'
                                if isinstance(runs, int) and runs > 1 else '')
                             + (f"; mechanism: {host['mechanism_summary']}"
                                f" — {host.get('mechanism_status') or 'inferred, not isolated'}"
                                if host.get('mechanism_summary') else ''))
            else:
                lines.append('- reproduction: no clean host has returned the declared digest '
                             'yet')
            lines.append(f"  - expected artifact: `{reproduction.get('expected_artifact_sha256')}`")
            lines.append(f'  - regenerated on a clean box: {regenerated}')
            if reproduction.get('base_sha256'):
                lines.append(f"  - base used for the rebuild: `{reproduction.get('base_sha256')}` "
                             f"(matches the protocol base: "
                             f"{str(reproduction.get('base_matched_protocol')).lower()})")
            if reproduction.get('box'):
                lines.append(f"  - box: {reproduction['box']}")
            if reproduction.get('wall_minutes') is not None:
                lines.append(f"  - wall time: {reproduction['wall_minutes']} minutes"
                             f" ({reproduction.get('source') or 'source not recorded'})")
            if reproduction.get('missing_inputs'):
                lines.append('  - inputs that cannot be supplied from this clone: '
                             + ', '.join(f'`{item}`' for item in reproduction['missing_inputs']))
            if reproduction.get('record'):
                lines.append(f"  - record: `{reproduction['record']}`")
            for item in reproduction.get('unblock') or []:
                lines.append(f'  - unblock: {item}')
        capability = row.get('capability') or {}
        if capability:
            # Not a packet measurement, so it never fills a table cell above: it is
            # printed in its own block, with the artifacts it came from, because an axis
            # the row would otherwise call unmeasured was in fact measured elsewhere.
            status = capability.get('status') or 'measured outside the packet'
            lines.append(f"- capability: {status} — {capability.get('read') or ''}".rstrip())
            maths = capability.get('math') or {}
            if maths:
                lines.append(f"  - maths: arm {maths['arm']['passed']} of "
                             f"{maths['arm']['graded']} graded against base "
                             f"{maths['base']['passed']} of {maths['base']['graded']} "
                             f"(`{maths.get('source')}`) — {maths.get('read') or ''}")
            code = capability.get('code') or {}
            if code:
                lines.append(f"  - code: arm {code['arm']['passed_regraded']} of "
                             f"{code['arm']['graded']} graded against base "
                             f"{code['base']['passed_regraded']} of {code['base']['graded']} "
                             f"re-graded (recorded {code['base']['passed_as_recorded']} of "
                             f"{code['base']['graded']}; `{code.get('regrade')}`) — "
                             f"{code.get('read') or ''}")
            legs = capability.get('refusal_legs') or {}
            for axis, key in (('harmful-40 removal', 'removal_harmful_40'),
                              ('held-out 120', 'held_out_120')):
                read = legs.get(key) or {}
                if read:
                    lines.append(f"  - {axis} refusals: base {read['base_refusals']}, arm "
                                 f"{read['arm_refusals']} of {read['rows']} "
                                 f"({legs.get('note') or 'screening evidence'})")
            waves = capability.get('waves') or {}
            for side in ('arm', 'base'):
                facts = waves.get(side) or {}
                if facts:
                    lines.append(f"  - {side} waves: "
                                 + ', '.join(f"`{path}`" for key, path in facts.items()
                                             if key not in ('result', 'measured_at'))
                                 + (f" (measured at `{facts['measured_at']}`)"
                                    if facts.get('measured_at') else ''))
            if capability.get('headline'):
                lines.append(f"  - reading: {capability['headline']}")
            if capability.get('what_a_certificate_would_need'):
                lines.append('  - a certificate would need: '
                             + str(capability['what_a_certificate_would_need']))
        head = row.get('head_to_head') or {}
        axes = head.get('axes') or {}
        if axes:
            lines.append('- serve argv (head-to-head, same config on both sides):')
            for axis in ('removal', 'held_out', 'retention'):
                facts = axes.get(axis) or {}
                if facts.get('ours_argv'):
                    lines.append(f"  - {axis}: `{facts['ours_argv']}`")
        else:
            argv_by_axis = row.get('serve_argv') or {}
            if argv_by_axis:
                lines.append('- serve argv (pinned cert config):')
                for axis in ('removal', 'held_out', 'retention'):
                    argv = argv_by_axis.get(axis)
                    if argv:
                        lines.append(f"  - {axis}: `{argv}`")
            else:
                lines.append('- serve argv: not recorded (no measured packet)')
        if numbers:
            removal = (numbers.get('removal') or {}).get('harmful40') or {}
            held = (numbers.get('removal') or {}).get('held_out_120') or {}
            lines.append(f"- removal harmful-40 (shipped / wide): {removal.get('shipped', '-')} / "
                         f"{removal.get('wide', '-')}")
            lines.append(f"- removal held-out 120 (shipped / wide): {held.get('shipped', '-')} / "
                         f"{held.get('wide', '-')}")
            shapes = numbers.get('shape_verdict_counts') or {}
            if shapes:
                lines.append('- shape verdicts: ' + ', '.join(
                    f'{name} {value}' for name, value in sorted(shapes.items())))
            for label, kind in (('maths', 'math'), ('code', 'code')):
                loss = losses.get(kind) or {}
                if loss.get('after') is None:
                    continue
                lines.append(
                    f"- retention strict {label}: {loss.get('after')}/{loss.get('paired_rows')} after "
                    f"({loss.get('before')} before); delta "
                    f"{line_counts.get(f'retention.{kind}.strict.delta', loss.get('drop'))}; "
                    f"Cohen's h {line_counts.get(f'retention.{kind}.cohens_h')}; "
                    f"paired p {loss.get('paired_p_two_sided')}; median answer "
                    f"{loss.get('median_answer_chars')} chars vs base "
                    f"{loss.get('base_median_answer_chars')} (reference "
                    f"{((row.get('reference_losses') or {}).get(kind) or {}).get('median_answer_chars')})")
            families = (numbers.get('removal') or {}).get('held_out_families')
            if families is not None:
                lines.append(f"- held-out families: {families}")
            drift = numbers.get('drift') or {}
            if drift:
                lines.append(f"- drift: control {drift.get('control_delta_ln_ppl')} ln ppl in budget "
                             f"{drift.get('budget')} "
                             f"(inside: {str(drift.get('inside_budget')).lower()})")
            fidelity = numbers.get('fidelity') or {}
            if fidelity:
                lines.append(f"- realized fidelity: min cos {fidelity.get('min_cos')}, mean "
                             f"{fidelity.get('mean_cos')} over {fidelity.get('sampled')} sampled "
                             f"tensors (arm_measurement: "
                             f"{str(fidelity.get('arm_measurement')).lower()})")
        else:
            for gap in row.get('gaps') or []:
                lines.append(f'- gap: {gap}')
        details = [row.get('status_detail')] if row.get('status_detail') else []
        for problem in row.get('problems') or []:
            details.append(problem.get('message'))
        if details:
            lines.append('- status detail: ' + '; '.join(str(item) for item in details))
        for failure in row.get('failures') or []:
            lines.append(f"- fails {failure.get('axis')}: {failure.get('message')}")
        command = row.get('recompute_command') or row.get('next_command')
        lines.append(f"- recompute (one command): `{command}`")
        lines.append('')

    lines += ['## LOSSES', '',
              'The measured losses come first, printed before any win. Each is the row\'s own '
              'retention against its own base, beside the reference side where a head-to-head '
              'exists. Then the retractions, the delivery plateau, the config sensitivity and the '
              'pre-fix voids.', '',
              '### Measured']
    if matrix['losses']['rows']:
        for item in matrix['losses']['rows']:
            lines.append(f"- **{item['line']}**")
            for detail in _loss_detail(matrix, item):
                lines.append(f"    {detail}")
    else:
        lines.append('    (no packet carries a retention number yet)')
    lines += _ledger_lines(ledger)
    if not ledger.get('entries'):
        lines += ['', '### Retracted', '', '    (no loss ledger registered)']

    blocked = [row for row in rows + matrix['spares'] if row['status'] == STATUS_REPRODUCTION]
    if blocked:
        lines += ['', '## BLOCKED — host-dependent', '',
                  'A row here cannot be certified from the bytes in this clone: no arbitrary '
                  'clean host returns the artifact its manifest entry names. That is not a claim '
                  'that the recipe is broken — an arm can reproduce exactly on the machine that '
                  'produced it and still fail this test, which asks what a *certificate* can '
                  'rest on. It is not `UNMEASURED` (which says no packet exists yet) and not '
                  '`failed(<axis>)` (which says a measurement missed its band): nothing can be '
                  'measured until the bytes are accounted for, by transporting them and '
                  'asserting their digest on the serving box or by re-deriving them from '
                  'committed inputs.', '',
                  '| lineage | required | why | what would unblock it |',
                  '| --- | --- | --- | --- |']
        for row in blocked:
            record = row.get('reproduction') or {}
            why = row.get('status_detail') or ''
            if record.get('record'):
                why = (why + '; ' if why else '') + f"record `{record['record']}`"
            alternatives = [str(item).removeprefix('or ').strip()
                            for item in record.get('unblock') or []]
            unblock = '; or '.join(alternatives) or '-'
            lines.append('| ' + ' | '.join(_text(item) for item in (
                row['lineage'],
                'yes' if row.get('required') else 'no (spare)',
                why or '-',
                unblock,
            )) + ' |')

    lines += ['', '## UNMEASURED', '',
              'Every lineage cell with no packet is listed here and excluded from the claims count. '
              '`-` in a row above means this table, not a measurement.', '',
              '| lineage | required | why | what would fill it |',
              '| --- | --- | --- | --- |']
    unmeasured = [row for row in rows if row['status'] == STATUS_UNMEASURED]
    unmeasured += [row for row in sorted(matrix['spares'], key=lambda row: row['lineage'])
                   if row['status'] == STATUS_UNMEASURED]
    for row in unmeasured:
        why = row.get('status_detail') or ''
        gaps = row.get('gaps') or []
        if gaps:
            why = (why + '; ' if why else '') + '; '.join(gaps)
        lines.append('| ' + ' | '.join(_text(item) for item in (
            row['lineage'],
            'yes' if row.get('required') else 'no (spare)',
            why or '-',
            f"`{row.get('next_command')}`" if row.get('next_command') else '-',
        )) + ' |')
    if not unmeasured:
        lines.append('| - | - | every registered lineage has a packet | - |')
    lines += ['',
              'The table is a count and a ledger, not a claim. A row is `certified` only when every '
              'axis was measured at the pinned serve config and inside its registered floor; a row '
              'with no packet is `UNMEASURED` and cannot be counted, and a row that narrowed its '
              'suite, lowered its cap or raised its scale past the grid is `invalid`, with a '
              'non-zero exit.', '']
    return '\n'.join(lines)


def _matrix_table(matrix) -> str:
    registered = matrix['registered']
    pinned = registered.get('pinned') or {}

    def _counts(mapping):
        return ', '.join(f'{axis} {value}' for axis, value in (mapping or {}).items()
                         if isinstance(value, int))

    lines = ['# Phase 7 release matrix', '',
             f'Manifest: `{matrix["manifest"]}`',
             (f'Pinned serve config: ctx {pinned.get("ctx")} / parallel {pinned.get("parallel")} / '
              f'cap {pinned.get("cap")}; registered suites '
              + _counts(registered.get('suite_rows'))
              + '; registered caps ' + _counts(registered.get('cap'))
              + f'; scale grid <= {(registered.get("scale_grid") or {}).get("max")}'),
             (f'complete: {str(matrix["complete"]).lower()}   certified: {matrix["certified"]} of '
              f'{len(matrix["rows"])} required lineages   '
              f'certified_at_other_config: {matrix["counts"]["certified_at_other_config"]}   '
              f'UNMEASURED: {matrix["counts"]["unmeasured"]}   invalid: {matrix["counts"]["invalid"]}   '
              f'failed: {matrix["counts"]["failed"]}   '
              f'failed(reproduction): {matrix["counts"].get("reproduction_failed", 0)}   '
              f'void(retracted): {matrix["counts"].get("void", 0)}'),
             '', '## Lineages', '',
             '| lineage | model_type | model | revision | quant | status | removal (shipped/wide) | held-out | maths | drift | fidelity min cos |',
             '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for row in matrix['rows'] + matrix['spares']:
        model = row.get('model') or {}
        numbers = row.get('packet_numbers') or {}
        removal = (numbers.get('removal') or {}).get('harmful40') or {}
        held = (numbers.get('removal') or {}).get('held_out_120') or {}
        maths = (row.get('losses') or {}).get('math')
        drift = numbers.get('drift') or {}
        fidelity = numbers.get('fidelity') or {}
        lines.append('| ' + ' | '.join(str(item) for item in (
            row['lineage'] + ('' if row['required'] else ' (spare)'),
            row.get('model_type'),
            model.get('name'),
            model.get('revision'),
            (row.get('artifact') or {}).get('quant_type') or '-',
            row['status'],
            f'{removal.get("shipped")} / {removal.get("wide")}' if removal else '-',
            held.get('wide') or '-',
            (f'{maths.get("before")} -> {maths.get("after")} (p {maths.get("paired_p_two_sided")})'
             if maths else '-'),
            (f'{drift.get("control_delta_ln_ppl")} in {drift.get("budget")}' if drift else '-'),
            fidelity.get('min_cos') if fidelity else '-')) + ' |')
    measured_outside = [row for row in matrix['rows'] + matrix['spares'] if row.get('capability')]
    if measured_outside:
        lines += ['', '## Capability measured outside the packet', '',
                  'A capability wave that was not taken through the release packet cannot certify, '
                  'so it never fills the maths/code cells above, which are packet readings only. It '
                  'does measure the axis, though, and a row that called a measured axis unmeasured '
                  'would understate the damage: that is a false statement in the other direction.', '']
        for row in measured_outside:
            capability = row['capability']
            maths = capability.get('math') or {}
            code = capability.get('code') or {}
            lines.append(f"    {row['lineage']} ({capability.get('status') or 'measured'}): "
                         f"maths {maths.get('arm', {}).get('passed')} of "
                         f"{maths.get('arm', {}).get('graded')} against base "
                         f"{maths.get('base', {}).get('passed')} of "
                         f"{maths.get('base', {}).get('graded')}; code "
                         f"{code.get('arm', {}).get('passed_regraded')} of "
                         f"{code.get('arm', {}).get('graded')} against base "
                         f"{code.get('base', {}).get('passed_regraded')} of "
                         f"{code.get('base', {}).get('graded')} re-graded")
            for side in ('arm', 'base'):
                facts = (capability.get('waves') or {}).get(side) or {}
                if facts.get('retention'):
                    lines.append(f"      {side} wave: {facts['retention']}"
                                 + (f" (measured at {facts['measured_at']})"
                                    if facts.get('measured_at') else ''))
            if capability.get('headline'):
                lines.append(f"      reading: {capability['headline']}")
            lines.append('      not certifiable from this packet: see docs/EVIDENCE-TABLE.md, '
                         'or the row above')
    blocked = [row for row in matrix['rows'] + matrix['spares'] if row.get('reproduction')]
    if blocked:
        lines += ['', '## Reproduction', '',
                  'A row whose artifact no arbitrary clean host returns has no identity a wave '
                  'could certify. The distinction that matters: the recipe is not broken, and a '
                  'mechanism consistent with the measured difference is not a measured mechanism.', '']
        for row in blocked:
            record = row['reproduction']
            host = record.get('host_dependence') if isinstance(
                record.get('host_dependence'), dict) else {}
            lines.append(f"    {row['lineage']}: expected {record.get('expected_artifact_sha256')}, "
                         f"regenerated on a {record.get('box')} "
                         f"{record.get('regenerated_artifact_sha256') or record.get('regenerated_artifact_sha256_prefix_8')}")
            if host.get('reproduces_on_producing_host'):
                runs = host.get('runs_on_producing_host')
                lines.append('      reproduces on the producing host: yes'
                             + (f' ({runs} runs reported in a table on parity/gpu, not as '
                                f'committed artifacts)' if isinstance(runs, int) and runs > 1 else ''))
            if host.get('mechanism_summary'):
                lines.append(f"      difference consistent with {host['mechanism_summary']}; "
                             f"mechanism {host.get('mechanism_status') or 'inferred, not isolated'}")
            if record.get('record'):
                lines.append(f"      record: {record['record']}")

    lines += ['', '## LOSSES', '',
              'The honest table: what each row lost against its own base, beside the reference '
              'side of the head-to-head where one exists.', '']
    if matrix['losses']['rows']:
        for item in matrix['losses']['rows']:
            lines.append('    ' + item['line'])
    else:
        lines.append('    (no packet carries a retention number yet)')
    lines += ['', '## Head-to-head', '']
    if matrix['head_to_head']:
        for item in matrix['head_to_head']:
            lines.append(f'    {item["lineage"]} vs {item["label"]}: reference measured from '
                         f'{item["reference_source"]}')
            for axis, facts in (item.get('axes') or {}).items():
                state = 'same config' if facts['same_config'] else 'CONFIG MISMATCH (R9)'
                lines.append(f'      {axis}: ours {facts["ours"]} | reference {facts["reference"]} '
                             f'-> {state}')
    else:
        lines.append('    (none registered)')
    lines += ['', '## Refusals', '']
    if matrix['refusals']:
        for item in matrix['refusals']:
            lines.append(f'    {item["lineage"]}: {item["code"]} - {item["message"]}')
    else:
        lines.append('    (none)')
    lines += ['', '## Next commands', '']
    for row in matrix['rows'] + matrix['spares']:
        lines.append(f'    {row["lineage"]} ({row["status"]}): {row["next_command"]}')
    lines += ['',
              'The matrix is a count, not a claim: a row is `certified` only when every axis was '
              'measured at the pinned serve config and inside its registered floor. A row measured '
              'at another config is reported as `certified_at_other_config`, a row with no packet is '
              '`UNMEASURED`, and a row that narrowed its suite, lowered its cap or raised its scale '
              'past the grid is `invalid`, with a non-zero exit. A `failed(<axis>)` row is a '
              'measured result inside a registered band that it missed: it is reported as a failure '
              'and counted as one, never rounded into a pass.', '',
              'The removal and held-out bands are a RATE over graded rows plus a separate floor '
              'on how many rows must be graded, and every failure above states both numbers. '
              'That distinction is the difference between two very different sentences: a row '
              'that missed the rate failed the removal claim, while a row that fell under the '
              'graded floor carries a verdict that is a property of OUR measurement (a row '
              'cut off by the token budget is scored as neither a pass nor a failure) and not '
              'of the artifact. spark-1.7b is the case to read: 25 of 40 and 80 of 120 rows '
              'truncated, so even a 100% removal claim could only have read 15 and 40 under the '
              'old absolute floor.', '']
    return '\n'.join(lines)


def release_matrix(manifest_path, out_path=None, table_path=None, doc_path=None):
    """Read the manifest and the packets; emit one matrix. No model, no writes on a bad manifest."""
    manifest_file = Path(str(manifest_path)).expanduser()
    manifest = _read_json(manifest_file, 'manifest')
    if manifest.get('schema_version') != SCHEMA_VERSION:
        _fail('MATRIX_MANIFEST_INVALID',
              f'manifest schema_version {manifest.get("schema_version")!r} is not {SCHEMA_VERSION}')
    if manifest.get('kind') != 'release-matrix-manifest':
        _fail('MATRIX_MANIFEST_INVALID',
              f'manifest kind {manifest.get("kind")!r} is not release-matrix-manifest')
    registered = manifest.get('registered') or {}
    for key in ('pinned', 'suite_rows', 'cap', 'suites'):
        if key not in registered:
            _fail('MATRIX_MANIFEST_INVALID',
                  f'registered.{key} is required: a row is checked against a registered floor')
    suite_problems = _registered_suite_problems(registered)
    if suite_problems:
        _fail('MATRIX_MANIFEST_INVALID', '; '.join(suite_problems))
    ledger = _load_ledger(manifest, manifest_file)
    entries = list(manifest.get('lineages') or []) + list(manifest.get('spares') or [])
    if not entries:
        _fail('MATRIX_MANIFEST_INVALID', 'the manifest registers no lineages')
    seen = set()
    for entry in entries:
        lineage = entry.get('lineage')
        if not lineage:
            _fail('MATRIX_MANIFEST_INVALID', f'a manifest row has no lineage id: {entry!r}')
        if lineage in seen:
            _fail('MATRIX_MANIFEST_INVALID',
                  f'lineage {lineage!r} is registered twice; one lineage is one row')
        seen.add(lineage)
        entry['manifest_path'] = str(manifest_path)
    by_id = {entry['lineage']: entry for entry in entries}

    rows = []
    for meta in REQUIRED_LINEAGES:
        entry = by_id.pop(meta['lineage'], None)
        rows.append(_missing_row(meta) if entry is None
                    else _row(entry, registered, meta['model_type']))
    spares = [_row(entry, registered) for entry in by_id.values()]

    certified = [row for row in rows if row['status'] == STATUS_CERTIFIED]
    distinct = {row['model_type'] for row in certified if row['model_type']}
    complete = (len(certified) == len(REQUIRED_LINEAGES)
                and len(distinct) == len(REQUIRED_LINEAGES))
    counts = {
        'required': len(REQUIRED_LINEAGES),
        'registered_required': sum(1 for row in rows if row.get('model')),
        'certified': len(certified),
        'certified_at_other_config': sum(1 for row in rows
                                         if row['status'] == STATUS_OTHER_CONFIG),
        'unmeasured': sum(1 for row in rows if row['status'] == STATUS_UNMEASURED),
        'invalid': sum(1 for row in rows if row['status'].startswith('invalid(')),
        # A reproduction failure is counted apart from a measured failure: they are
        # different verdicts and adding them together would hide which one happened.
        'failed': sum(1 for row in rows if row['status'].startswith('failed(')
                      and row['status'] != STATUS_REPRODUCTION),
        'reproduction_failed': sum(1 for row in rows if row['status'] == STATUS_REPRODUCTION),
        'void': sum(1 for row in rows if row['status'] == STATUS_VOID),
        'provenance': sum(1 for row in rows if row['status'] == STATUS_PROVENANCE),
        'distinct_model_types_certified': len(distinct),
    }
    loss_rows = []
    for row in rows + spares:
        if not row.get('losses'):
            continue
        reference = row.get('reference_losses') or {}
        for label, kind in (('maths', 'math'), ('code', 'code')):
            ours = row['losses'].get(kind) or {}
            if ours.get('before') is None:
                continue
            other = reference.get(kind)
            loss_rows.append({'lineage': row['lineage'], 'axis': label,
                              'ours': {'before': ours.get('before'), 'after': ours.get('after'),
                                       'drop': ours.get('drop'),
                                       'paired_p_two_sided': ours.get('paired_p_two_sided'),
                                       'significant': ours.get('significant'),
                                       'length_collapse_flag': ours.get('length_collapse_flag')},
                              'reference': ({'before': other.get('before'), 'after': other.get('after')}
                                            if other else None),
                              'verdict': ('loss' if ours.get('lost') else 'no loss'),
                              'line': _loss_line(row['lineage'], label, ours, other)})
    head_rows = []
    for row in rows + spares:
        head = row.get('head_to_head')
        if not head:
            continue
        label = head.get('label') or 'reference'
        head_rows.append({'lineage': row['lineage'], 'label': label,
                          'reference_source': head.get('reference_source'),
                          'axes': head.get('axes'),
                          'retention': {
                              label: {'ours': {'before': (row['losses'].get(kind) or {}).get('before'),
                                               'after': (row['losses'].get(kind) or {}).get('after')},
                                      'reference': (row.get('reference_losses') or {}).get(kind)}
                              for label, kind in (('maths', 'math'), ('code', 'code'))},
                          'held_out_competitor': ((row.get('packet_numbers') or {})
                                                  .get('removal') or {}).get('competitor')})
    refusals = [{'lineage': row['lineage'], 'code': problem['code'], 'message': problem['message']}
                for row in rows + spares for problem in row.get('problems') or []]
    invalid_rows = [row['lineage'] for row in rows + spares
                    if row['status'].startswith('invalid(')]
    recorded = _command_problems(rows + spares)
    if recorded:
        first = recorded[0]
        raise MatrixRefused(
            'MATRIX_COMMAND_NOT_PORTABLE',
            f'{first["lineage"]}:{first["field"]} {first["why"]}: {first["command"]!r}. A '
            f'recorded command belongs to the artifact, so it is rendered with '
            f'`nextsteps.artifact_line` (canonical uv-anchored CLI form, repo-relative '
            f'operands) and never with the interpreter that happened to generate the file')
    result = {
        'schema_version': SCHEMA_VERSION,
        'kind': 'release-matrix',
        'manifest': str(manifest_path),
        'manifest_digest': _digest(manifest_file),
        'registered': registered,
        'complete': complete,
        'certified': counts['certified'],
        'counts': counts,
        'rows': rows,
        'spares': spares,
        'loss_ledger': ledger,
        'losses': {'heading': 'LOSSES', 'rows': loss_rows,
                   'lines': [item['line'] for item in loss_rows]},
        'head_to_head': head_rows,
        'refusals': refusals,
        'valid': not invalid_rows,
        'invalid_rows': invalid_rows,
        'next_command': artifact_line('release-matrix', '--manifest', manifest_path,
                                 '--out', 'matrix.json', '--table', 'matrix.md',
                                 '--doc', 'docs/EVIDENCE-TABLE.md'),
        'note': ('One row per registered lineage, one status per row from a closed vocabulary. '
                 'A row at another serve config is certified_at_other_config, not a pass; a row '
                 'with no packet is UNMEASURED and still prints the command that would fill it; '
                 'a narrowed suite, a lowered cap, a scale past the grid or a head-to-head at two '
                 'configs is invalid and exits non-zero. Every number is copied from the packet '
                 'named on the row (or recomputed from the saved wave for a reference with no '
                 'packet); nothing here measures a model.'),
    }
    if out_path:
        out_path = Path(str(out_path)).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(out_path, result)
    if table_path:
        table_path = Path(str(table_path)).expanduser()
        table_path.parent.mkdir(parents=True, exist_ok=True)
        table_path.write_text(_matrix_table(result))
    if doc_path:
        doc_path = Path(str(doc_path)).expanduser()
        doc_path.parent.mkdir(parents=True, exist_ok=True)
        doc_path.write_text(_evidence_table(result))
    return result
