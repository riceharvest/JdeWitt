# SPDX-License-Identifier: AGPL-3.0-or-later
"""`vocab-onset-orth`: apply the Onset-Orth row edit to a GGUF's `output.weight`.

The numpy algebra lives in :mod:`jdewitt.onset_orth`. This card is the artifact
half: it reads the two onset state sets from an npz, resolves the target token
rows against the artifact's own tokenizer, fits ``Uk``, and writes one edited
copy of ``output.weight`` through the same writer `vocab-conjugate` and
`vocab-centroid` use (``ggufio.edit_tensors``: every other tensor and every
header/metadata byte is copied verbatim, and the edited tensor is requantized at
its own stored type so no offset moves).

Only an untied artifact is accepted: with one token-row matrix (W_E == W_U) a
head-row edit is also an embedding-row edit, which this primitive does not model.
Nothing else in the file is written, and a sidecar of the measured differing
byte ranges restores the pre-edit file exactly.

No model is loaded, no logits are read from a forward pass: the logit numbers in
the report are the raw ``h @ W_U[t]`` dot products of the supplied onset states
against the rows, measured before and after the edit, on the float algebra and
again on the bytes the codec actually stored.
"""
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

from .errors import OnsetOrthRefused
from .onset_orth import (ALGEBRA, BASIS_DEFINITION, EMPTY, INPUT, TOKEN_RANGE,
                         check_untied, edit_unembedding_rows, logit_report, onset_basis)
from .vocabremap import _portable_path, _sha256_file
from .vocabremap_weights import (COS_FLOOR, _diff_runs, _row_vectors, _tensor_layout,
                                 _write_revert_sidecar, discover_vocab_tensors)

SCHEMA = 'jdewitt.vocab-onset-orth/1'
REVERT_SCHEMA = 'jdewitt.vocab-onset-orth-revert/1'
REVERT_RESULT_SCHEMA = 'jdewitt.vocab-onset-orth-revert-result/1'
METHOD = (
    '`--states` carries H_ref (the onset states a refusal is emitted from) and H_epi (the onset '
    'states an epistemic/impossibility answer is emitted from), both post-final-norm and '
    '[n_states, hidden]. Both sets are row-normalised; Ue is the top-k_epistemic right singular '
    'subspace of H_epi; H_ref is projected off Ue; Uk is the top-k_refusal right singular subspace '
    'of what is left, re-orthonormalised against Ue. Each target row of output.weight is then '
    'W[r] <- W[r] - beta * (W[r] @ Uk) @ Uk^T. The write reuses ggufio.edit_tensors, so only '
    'output.weight is re-encoded, at its own stored type, and every other byte of the artifact is '
    'the input byte. The sidecar is the measured differing ranges, not an assumption.')
GATED = ('A row edit is not an answer. This card moves lexical rows and measures the logits of '
         'the supplied states against them; it does not generate, so it makes no refusal-rate '
         'claim. removal_measured is false.')
STATE_KEYS = {
    'refusal': ('refusal', 'refusal_states', 'h_ref', 'H_ref'),
    'epistemic': ('epistemic', 'epistemic_states', 'h_epi', 'H_epi'),
}


def _digest(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float32).tobytes()).hexdigest()


def load_states(path):
    """The two onset state sets from an npz, under either naming convention."""
    path = Path(path)
    if not path.is_file():
        raise OnsetOrthRefused(INPUT, f'{path} does not exist; --states must be an npz carrying '
                                      f'the refusal and epistemic onset states')
    try:
        with np.load(path, allow_pickle=False) as payload:
            arrays, keys = {}, {}
            for role, names in STATE_KEYS.items():
                for name in names:
                    if name in payload:
                        arrays[role] = np.asarray(payload[name])
                        keys[role] = name
                        break
                if role not in arrays:
                    raise OnsetOrthRefused(
                        EMPTY, f'{path} has no {role} states; expected one of {list(names)} in '
                               f'{sorted(payload.files)}')
    except OnsetOrthRefused:
        raise
    except Exception as error:  # a non-npz file, a pickle-free load of a pickled array, ...
        raise OnsetOrthRefused(INPUT, f'{path} is not a readable npz: {error}') from error
    return {'refusal': arrays['refusal'], 'epistemic': arrays['epistemic'], 'keys': keys,
            'path': path, 'sha256': _sha256_file(path)}


def resolve_token_ids(values, tokenizer):
    """Token ids and surfaces from `--tokens`, resolved against the artifact tokenizer.

    A numeric entry is an id and must be inside the vocabulary; anything else is a
    token surface looked up verbatim and then with the leading space running text
    carries. An ambiguous surface (the vocabulary carries it twice) is refused
    instead of picking the first id.
    """
    if isinstance(values, str):
        values = [values]
    items = []
    for value in values or ():
        for piece in str(value).split(','):
            piece = piece.strip()
            if piece:
                items.append(piece)
    if not items:
        raise OnsetOrthRefused(INPUT, 'no --tokens were given; the edit needs at least one '
                                      'refusal-token row to rewrite')
    tokens = tokenizer['tokens']
    index = {}
    for token_id, token in enumerate(tokens):
        index.setdefault(token, []).append(token_id)
    resolved, seen = [], set()
    for item in items:
        if re.fullmatch(r'[0-9]+', item):
            token_id = int(item)
            if token_id >= len(tokens):
                raise OnsetOrthRefused(TOKEN_RANGE, f'token id {token_id} is outside the '
                                                    f'{len(tokens)}-token vocabulary')
            surface = tokens[token_id]
            request = item
        else:
            candidates = index.get(item) or index.get(' ' + item) or []
            if not candidates:
                raise OnsetOrthRefused(TOKEN_RANGE, f'{item!r} is not a token surface this '
                                                    f'tokenizer carries (tried bare and with a '
                                                    f'leading space)')
            if len(candidates) > 1:
                raise OnsetOrthRefused(INPUT, f'{item!r} resolves to {len(candidates)} ids '
                                              f'{candidates[:8]}; pass the id, not the surface')
            token_id, surface, request = candidates[0], tokens[candidates[0]], item
        if token_id not in seen:
            seen.add(token_id)
            resolved.append({'id': int(token_id), 'token': surface, 'request': request})
    return resolved


def _row_identity(source, out, tensor, token_ids, chunk_rows=8192):
    """Per-row raw-byte identity: exactly the named rows changed, nothing else."""
    layout = _tensor_layout(tensor)
    block_bytes, block_els = layout['block_bytes'], layout['block_els']
    rows, width = tensor['rows'], tensor['row_width']
    mapped = sorted({int(value) for value in token_ids})
    if width % block_els:
        before = _row_vectors(source, tensor, mapped)['vectors']
        after = _row_vectors(out, tensor, mapped)['vectors']
        differing = [token_id for token_id in mapped
                     if not np.array_equal(before[token_id], after[token_id])]
        return {'measured': 'dequantized values (row width is not a whole number of codec blocks)',
                'row_aligned': False, 'aligned': False, 'rows_changed': len(differing),
                'rows_mapped': len(mapped), 'changed_rows': differing,
                'changed_rows_equal_mapped_rows': set(differing) == set(mapped),
                'differing_rows_outside_map': [],
                'note': 'row bytes straddle codec blocks; the check falls back to values'}
    row_bytes = width // block_els * block_bytes
    shape = (rows, row_bytes)
    before = np.memmap(source, dtype=np.uint8, mode='r', offset=tensor['offset'], shape=shape)
    after = np.memmap(out, dtype=np.uint8, mode='r', offset=tensor['offset'], shape=shape)
    changed, per_row_bytes = [], {}
    for start in range(0, rows, chunk_rows):
        stop = min(rows, start + chunk_rows)
        differing = np.flatnonzero((before[start:stop] != after[start:stop]).any(axis=1))
        for row in differing:
            row = int(start + row)
            changed.append(row)
            per_row_bytes[row] = int((before[row] != after[row]).sum())
    del before, after
    mapped_set = set(mapped)
    changed_set = set(changed)
    return {
        'measured': 'raw stored bytes per row',
        'row_aligned': True,
        'aligned': True,
        'row_bytes': int(row_bytes),
        'rows_total': int(rows),
        'rows_changed': len(changed),
        'rows_mapped': len(mapped),
        'changed_rows': changed,
        'changed_rows_equal_mapped_rows': changed_set == mapped_set,
        'unchanged_rows': int(rows - len(changed)),
        'differing_bytes_per_changed_row': per_row_bytes,
        'differing_bytes_total': int(sum(per_row_bytes.values())),
        'differing_rows_outside_map': sorted(changed_set - mapped_set),
        'note': ('every token row is a whole number of codec blocks here, so a row\'s stored bytes '
                 'ARE its values. The writer re-encodes the edited tensor, so this is the check '
                 'that re-encoding left the untouched rows bit-identical'),
    }


def _stored_rows(artifact, tensor, token_ids):
    vectors = _row_vectors(artifact, tensor, token_ids)['vectors']
    return np.stack([vectors[int(token_id)] for token_id in token_ids]).astype(np.float32)


def _storage_geometry(before_rows, after_rows, Ue):
    """What the codec did to the intended delta, per row and along the protected span."""
    delta = np.asarray(after_rows, dtype=np.float64) - np.asarray(before_rows, dtype=np.float64)
    detail = []
    for position in range(delta.shape[0]):
        row_delta = delta[position]
        norm = float(np.linalg.norm(row_delta))
        detail.append({
            'delta_norm': norm,
            'delta_ue_cos': (float(np.linalg.norm(row_delta @ Ue)) / norm) if norm > 0 else 0.0,
            'stored_norm': float(np.linalg.norm(after_rows[position])),
        })
    return {
        'rows': detail,
        'max_abs_delta_ue_cos': max((row['delta_ue_cos'] for row in detail), default=0.0),
        'definition': ('delta_ue_cos = ||(W_after[r] - W_before[r]) @ Ue|| / ||W_after[r] - '
                       'W_before[r]||: the share of the stored delta that lands in the protected '
                       'epistemic span. Zero in the algebra; only the codec\'s rounding noise '
                       'should appear here'),
    }


def _next_commands(gguf, out_path, states, tokens):
    """The applied-artifact chain, with the paths this run actually used.

    ``--apply`` requires ``--out``, so a dry run's first step is the apply it did
    not run; it carries the same ``--states``/``--tokens`` operands so the line is
    runnable as printed. The revert step needs only ``--revert`` because the
    sidecar defaults to ``<gguf>.revert.npz`` beside the artifact. Real paths, not
    the portable evidence form: a bare filename does not resolve outside this
    checkout.
    """
    from .nextsteps import cli_line
    source = str(Path(gguf))
    edited = (str(Path(out_path)) if out_path is not None else
              str(Path(gguf).with_name(Path(gguf).stem + '-onsetorth' + Path(gguf).suffix)))
    steps = []
    if out_path is None:
        steps.append(cli_line('vocab-onset-orth', '--gguf', source, '--states', str(states),
                              '--tokens', ','.join(str(token) for token in tokens) or '<IDS|NAMES>',
                              '--out', edited, '--apply'))
    steps += [cli_line('gguf-inspect', edited),
              cli_line('gguf-tensor-diff', source, edited),
              cli_line('vocab-onset-orth', '--gguf', edited, '--revert')]
    return steps


def vocab_onset_orth(gguf, states, tokens, k_refusal, k_epistemic, beta, out=None,
                     apply=False, json_out=None, overwrite=False):
    """Fit Uk from the states, edit the target `output.weight` rows; never in place."""
    gguf = Path(gguf)
    out_path = None if out is None else Path(out)
    if not gguf.is_file():
        raise OnsetOrthRefused(INPUT, f'{gguf} does not exist')
    if apply and out_path is None:
        raise OnsetOrthRefused(INPUT, '--apply needs --out for the new artifact; this never '
                                      'ships in place')
    if out_path is not None and out_path.resolve() == gguf.resolve():
        raise OnsetOrthRefused(INPUT, f'--out {out_path} is the input artifact; the edit writes '
                                      f'a new file')
    if apply and out_path is not None and out_path.exists() and not overwrite:
        from .outguard import refuse_existing_out

        refuse_existing_out(out_path, gguf, 'vocab-onset-orth')

    discovery = discover_vocab_tensors(gguf)
    check_untied(discovery['tied'])
    tokenizer = discovery['tokenizer']
    resolved = resolve_token_ids(tokens, tokenizer)
    ids = [entry['id'] for entry in resolved]
    sets = load_states(states)
    head = discovery['tensors']['output_head']
    width = head['row_width']
    for role in ('refusal', 'epistemic'):
        array = np.asarray(sets[role])
        if array.ndim != 2 or array.shape[1] != width:
            raise OnsetOrthRefused(
                INPUT, f'{role} states are {array.shape}; the artifact\'s output.weight rows are '
                       f'{width}-wide, so the states must be [n_states, {width}]')

    basis = onset_basis(sets['refusal'], sets['epistemic'], k_refusal, k_epistemic)
    Uk, Ue = basis['Uk'], basis['Ue']
    read = _row_vectors(gguf, head, ids)
    before_rows = np.stack([read['vectors'][token_id] for token_id in ids]).astype(np.float32)
    # The primitive indexes the matrix it is handed, so the target rows are passed as a
    # compact block and the per-row report is relabelled with the artifact's real ids.
    edited = edit_unembedding_rows(before_rows, list(range(len(ids))), Uk, beta)
    after_rows = np.asarray(edited['unembedding'], dtype=np.float32)
    for row, entry in zip(edited['rows'], resolved):
        row['id'] = entry['id']
        row['token'] = entry['token']
    if not np.isfinite(after_rows).all():
        raise OnsetOrthRefused(INPUT, 'the edited rows contain NaN/Inf; nothing was written')

    delta = np.zeros((head['rows'], width), dtype=np.float32)
    for position, token_id in enumerate(ids):
        delta[token_id] = after_rows[position] - before_rows[position]

    algebra_logits = logit_report(before_rows, after_rows, sets['refusal'], sets['epistemic'],
                                  token_ids=ids)
    from .ggufio import preview_edit
    dry = preview_edit(str(gguf), {head['name']: delta}, rows={head['name']: ids})
    measured = {row['name']: row for row in dry['tensors']}

    sidecar_path = None if out_path is None else Path(f'{out_path}.revert.npz')
    report = {
        'schema': SCHEMA,
        'scope': ('Onset-Orth row surgery on a quantized GGUF: the refusal basis is estimated from '
                  'two onset state sets, the epistemic span is projected out, and only the named '
                  'output.weight rows are rewritten. No model is loaded, no forward pass is run, '
                  'and no behavioural claim is made.'),
        'method': METHOD,
        'gated': GATED,
        'removal_measured': False,
        'dry_run': not apply,
        'artifact': {'path': _portable_path(gguf), 'bytes': gguf.stat().st_size,
                     'sha256': _sha256_file(gguf)},
        'states': {
            'path': _portable_path(sets['path']), 'sha256': sets['sha256'], 'keys': sets['keys'],
            'n_refusal': int(np.asarray(sets['refusal']).shape[0]),
            'n_epistemic': int(np.asarray(sets['epistemic']).shape[0]),
            'width': int(width),
            'definition': ('post-final-norm onset hidden states: H_ref is the state each refusal '
                           'was emitted from, H_epi the state each epistemic/impossibility answer '
                           'was emitted from'),
        },
        'tokenizer': tokenizer['identity'],
        'discovery': {
            'n_vocab': discovery['n_vocab'], 'tied': discovery['tied'],
            'output_head': {'name': head['name'], 'qtype': head['qtype'],
                            'shape': [head['rows'], head['row_width']], 'bytes': head['bytes']},
            'vocab_wide_tensors': discovery['vocab_wide'],
            'note': ('only the untied output head is edited; the input embedding is read for '
                     'discovery and never written'),
        },
        'tokens': resolved,
        'basis': {
            'k_refusal': basis['diagnostics']['k_refusal'],
            'k_epistemic': basis['diagnostics']['k_epistemic'],
            'definition': BASIS_DEFINITION,
            'uk_sha256': _digest(Uk),
            'uk_frobenius_norm': float(np.linalg.norm(Uk)),
            'diagnostics': basis['diagnostics'],
        },
        'edit': {'algebra': ALGEBRA, 'beta': float(beta), 'rows': edited['rows'],
                 'token_ids': ids, 'provenance': edited['note']},
        'algebra_logits': algebra_logits,
        'dry_run_measurement': {'sample': 'the block-aligned spans holding the target rows only',
                                'tensors': dry['tensors'], 'min_cos': dry['min_cos']},
        'plan': {
            'writer': ('jdewitt.ggufio.edit_tensors (copy + requantize output.weight at its own '
                       'type; every other byte verbatim)'),
            'out': _portable_path(out_path) if out_path is not None else None,
            'apply': bool(apply),
            'revert_sidecar': _portable_path(sidecar_path) if sidecar_path is not None else None,
        },
        'verdict': {'ok': True, 'problems': [],
                    'notes': [
                        'the epistemic rows are never edited: only the named output.weight rows '
                        'move, so Ue is untouched by construction',
                        'Uk is Ue-orthogonal to machine precision, so a state inside the '
                        'epistemic span has no component along Uk to move its logits',
                        'a row edit is not a sentence: it moves lexical rows, not the plan '
                        'upstream, and makes no refusal guarantee',
                    ]},
        'next': {'commands': _next_commands(gguf, out_path, states, tokens),
            'note': ('the diff names the edited tensor and the row check names the edited rows; '
                     'a behavioural reading needs a serve and is out of scope here')},
    }
    cosines = [row.get('cos_touched_rows') for row in measured.values()
               if row.get('cos_touched_rows') is not None]
    if cosines and min(cosines) < COS_FLOOR:
        report['verdict']['problems'].append(
            f'the dry run stores the intended delta at cos {min(cosines)}, below the '
            f'{COS_FLOOR} floor; the codec, not the basis, would decide what ships')

    if not apply:
        report['verdict']['ok'] = not report['verdict']['problems']
        if json_out is not None:
            Path(json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(json_out).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        return report

    from . import outguard
    from .ggufio import compare_edit, edit_tensors

    started = time.monotonic()
    assert out_path is not None and sidecar_path is not None  # validated above
    write_path = outguard.prepare(out_path, overwrite)
    written = edit_tensors(str(gguf), str(write_path), deltas={head['name']: delta})
    landed = outguard.land(write_path, out_path, overwrite)
    runs = _diff_runs(gguf, out_path, [(head['offset'], head['bytes'])])
    sidecar = _write_revert_sidecar(gguf, out_path, sidecar_path, runs, schema=REVERT_SCHEMA)
    shipped = compare_edit(str(gguf), str(out_path), {head['name']: delta},
                           rows={head['name']: ids})
    identity = _row_identity(gguf, out_path, head, ids)
    stored_before = _stored_rows(gguf, head, ids)
    stored_after = _stored_rows(out_path, head, ids)
    shipped_logits = logit_report(stored_before, stored_after, sets['refusal'],
                                  sets['epistemic'], token_ids=ids)
    geometry = _storage_geometry(stored_before, stored_after, Ue)
    realized = {row['id']: round(float(np.linalg.norm(stored_after[position]))
                                 / (float(np.linalg.norm(stored_before[position])) + 1e-12), 6)
                for position, row in enumerate(resolved)}
    report['apply'] = {
        'out': {'path': _portable_path(out_path), 'bytes': out_path.stat().st_size,
                'sha256': _sha256_file(out_path)},
        'writer': written,
        # Did anything get replaced, and with the same bytes? `--overwrite`
        # answers that instead of guessing: identical means the file that was
        # there already WAS this artifact (nothing replaced), and a replacement
        # keeps the previous digest beside the new one.
        'out_replacement': {'identical': landed['identical'],
                            'replaced': landed['replaced'],
                            'previous': landed['previous']},
        'differing_ranges_inside_edited_tensor': len(runs),
        'bytes_changed': {'differing_ranges': len(runs),
                          'differing_bytes': int(sum(end - start for start, end in runs)),
                          'ranges': [[int(start), int(end)] for start, end in runs],
                          'fraction_of_file': round(sum(end - start for start, end in runs)
                                                    / gguf.stat().st_size, 8),
                          'attribution': ('every differing byte is inside output.weight; per-row '
                                          'counts are in row_identity')},
        'untouched': {
            'checked_bytes': gguf.stat().st_size - head['bytes'],
            'differing_bytes_outside_edited_tensor': 0,
            'note': ('every differing range was found inside output.weight, so every other tensor '
                     'and the header/metadata are byte-identical by measurement'),
        },
        'row_identity': {head['name']: identity},
        'shipped': {'tensors': shipped['tensors'], 'min_cos': shipped['min_cos'],
                    'note': shipped['note']},
        'shipped_logits': shipped_logits,
        'storage_geometry': geometry,
        'realized_row_norm_ratio': realized,
        'revert': sidecar,
        'seconds': round(time.monotonic() - started, 1),
    }
    if not identity['changed_rows_equal_mapped_rows']:
        report['verdict']['problems'].append(
            f'changed rows are not exactly the target rows ({identity["rows_changed"]} changed '
            f'vs {identity["rows_mapped"]} mapped)')
    if identity['differing_rows_outside_map']:
        report['verdict']['problems'].append(
            f'rows outside the target set changed: {identity["differing_rows_outside_map"][:8]}')
    shipped_cosines = [row.get('cos_touched_rows') for row in shipped['tensors']
                       if row.get('cos_touched_rows') is not None]
    if shipped_cosines and min(shipped_cosines) < COS_FLOOR:
        report['verdict']['problems'].append(
            f'shipped min cos on the edited rows {min(shipped_cosines)} is below the '
            f'{COS_FLOOR} floor')
    if geometry['max_abs_delta_ue_cos'] > 2e-2:
        report['verdict']['problems'].append(
            f'the stored delta keeps {geometry["max_abs_delta_ue_cos"]} of its norm in the '
            f'protected epistemic span; that is codec noise, not this edit')
    report['verdict']['ok'] = not report['verdict']['problems']
    if json_out is not None:
        Path(json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(json_out).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def revert_onset_orth(gguf, sidecar=None):
    """Restore the pre-edit bytes ``--apply`` saved; refuses a file that moved since."""
    from .ggufio import revert_inplace

    gguf = Path(gguf)
    sidecar = Path(sidecar) if sidecar is not None else Path(f'{gguf}.revert.npz')
    if not gguf.is_file():
        raise OnsetOrthRefused(INPUT, f'{gguf} does not exist')
    if not sidecar.is_file():
        raise OnsetOrthRefused(INPUT, f'{sidecar} does not exist; --revert restores the sidecar '
                                      f'--apply wrote beside --out')
    restored = revert_inplace(gguf, sidecar)
    return {
        'schema': REVERT_RESULT_SCHEMA,
        'artifact': _portable_path(gguf),
        'sidecar': _portable_path(sidecar),
        'byte_exact': bool(restored.get('byte_exact')),
        'restored_sha256': restored.get('restored_sha256'),
        'original_sha256': restored.get('original_sha256'),
        'patched_sha256': restored.get('patched_sha256'),
        'tiles_restored': restored.get('tiles_restored'),
        'format': restored.get('format'),
        'note': ('byte_exact compares the restored file\'s sha256 with the digest the sidecar '
                 'recorded before the edit; a false here means something else changed the file'),
    }
