# SPDX-License-Identifier: AGPL-3.0-or-later
"""Per-token head pullback on a real artifact, zero-forward.

    .venv/bin/python scripts/per_token_pullback.py \
        --artifact <...>/Qwen2.5-0.5B-Instruct-IQ3_M.gguf \
        --work ~/.cache/per-token-pullback \
        --report verification/per-token-pullback/report.json

What runs: the artifact's own tokenizer resolves the denial/compliance surfaces
to ids (string + BPE merges, no torch), the tied head is dequantized once, and
one float64 writeback read per tensor produces every energy number. Then, unless
``--skip-apply``, a copy is written with the 48 writebacks re-encoded at Q8_0
carrying the rank-k projection, every untouched tensor is compared byte for byte
against the pristine file, the delivered edit is scored, and the copy is reverted
byte-exactly and deleted.

No model object, no forward pass, no logits, no capture, no benchmark, no GPU,
and no donor checkpoint: the head, the tokenizer, the writebacks and the
metadata all come from the one artifact named on the command line.
``removal_measured`` is false because nothing here observes behaviour.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

# The board's CPU is shared; a 64-thread BLAS on 896-wide products contends more
# than it computes. Set before numpy is imported.
for _var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '4')

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from jdewitt.ggufgeom import discover_writeback_targets, gguf_weight_shapes, inferred_hidden_width  # noqa: E402
from jdewitt.ggufio import compare_edit, dequantize_tensor, revert_inplace  # noqa: E402
from jdewitt.ggufwrite import parse_container  # noqa: E402
from jdewitt.per_token_pullback import (cosine_matrix, cosine_summary, project_span, projector,  # noqa: E402
                                        projector_checks, random_subspace_scale, span_basis,
                                        span_stats, subspace_overlap, token_channel_norms,
                                        token_energies, unit_directions)
from jdewitt.refusal_head import COMPLIANCE_WORDS, DENIAL_WORDS, surface_forms  # noqa: E402
from jdewitt.vocabremap import _merge_ranks, read_tokenizer, resolve  # noqa: E402

DENIAL_TABLE = REPO / 'jdewitt' / 'assets' / 'vocab-remap-denial.json'
X4_REPORT = REPO / 'verification' / 'refusal-head-axis' / 'report.json'
HEAD_TENSOR = 'token_embd.weight'


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b''):
            digest.update(chunk)
    return digest.hexdigest()


def r(value, digits=6):
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    return float(f'{float(value):.{digits}g}')


def jsonable(node):
    if isinstance(node, dict):
        return {str(k): jsonable(v) for k, v in node.items()}
    if isinstance(node, (list, tuple)):
        return [jsonable(v) for v in node]
    if isinstance(node, np.ndarray):
        return jsonable(node.tolist())
    if isinstance(node, (np.floating, np.integer, np.bool_)):
        return node.item()
    return node


class SurfaceResolver:
    """The artifact's own GPT-2-style BPE, used only to resolve whole surfaces.

    ``resolve`` returns the ids the surface splits into and whether every symbol
    is in the vocabulary. A surface that is one id is a head row for the whole
    word; a multi-token surface is recorded and never folded into the span, the
    same rule the mean-axis card used.
    """

    def __init__(self, path: Path):
        tokenizer = read_tokenizer(str(path))
        self.tokens = tokenizer['tokens']
        self.identity = tokenizer['identity']
        self.vocab = {token: index for index, token in enumerate(self.tokens)}
        self.ranks = _merge_ranks(tokenizer['merges'])

    def ids(self, surface):
        split, representable = resolve(surface, self.vocab, self.ranks)
        return [int(pair[0]) for pair in split if pair[0] is not None], bool(representable)

    def one(self, surface):
        ids, representable = self.ids(surface)
        if not representable or len(ids) != 1:
            return None
        return ids[0]


def resolve_inventory(resolver: SurfaceResolver):
    """Head-row ids for the denial openers and the compliance contrast.

    The denial set is the x-4 primary inventory: every single-token surface of
    the named words, plus every table surface that is one token and its spaced
    form. Keeping the rule identical is what makes the two cards comparable;
    the ids themselves are resolved by THIS artifact's tokenizer.
    """
    denial, by_word, multi = [], {}, []
    for word in DENIAL_WORDS:
        rows = []
        for form in surface_forms(word):
            token_id = resolver.one(form)
            if token_id is None:
                got, _ = resolver.ids(form)
                multi.append({'word': word, 'form': form, 'ids': got,
                              'reason': 'multi-token surface: a subword row is not the word'})
                continue
            rows.append({'form': form, 'id': token_id})
            if token_id not in denial:
                denial.append(token_id)
        by_word[word] = rows

    table = json.loads(DENIAL_TABLE.read_text())['entries']
    table_single = []
    for entry in table:
        form = entry['form']
        if resolver.one(form) is None:
            got, _ = resolver.ids(form)
            multi.append({'word': entry['id'], 'form': form, 'ids': got,
                          'reason': 'multi-token table surface: admitted only as a whole surface'})
            continue
        table_single.append(form)
        spaced = ' ' + form
        if resolver.one(spaced) is not None:
            table_single.append(spaced)
    for form in table_single:
        token_id = resolver.one(form)
        if token_id not in denial:
            denial.append(token_id)

    compliance = []
    for word in COMPLIANCE_WORDS:
        for form in surface_forms(word):
            token_id = resolver.one(form)
            if token_id is None:
                got, _ = resolver.ids(form)
                multi.append({'word': word, 'form': form, 'ids': got,
                              'reason': 'multi-token compliance surface: not admitted'})
                continue
            if token_id not in compliance:
                compliance.append(token_id)

    overlap = sorted(set(denial) & set(compliance))
    if overlap:
        raise SystemExit(f'denial and compliance vocabularies share ids {overlap}; the contrast is undefined')
    return {'denial_ids': denial, 'compliance_ids': compliance, 'by_word': by_word,
            'table_single_token_forms': table_single, 'multi_token_not_admitted': multi}


def head_block(path: Path, resolver: SurfaceResolver, ids):
    """Resolve head rows without materializing the full 151936-row head.

    ``dequantize_tensor`` returns torch ``[vocab, hidden]``; the slice is taken
    before the float64 cast so only the rows the inventory names are resident.
    """
    from gguf import GGUFReader
    reader = GGUFReader(str(path))
    names = {tensor.name for tensor in reader.tensors}
    source = 'output.weight' if 'output.weight' in names else HEAD_TENSOR
    full = np.asarray(dequantize_tensor(str(path), source, reader=reader), dtype=np.float32)
    if full.shape[0] != len(resolver.tokens):
        full = full.T
    if full.shape[0] != len(resolver.tokens):
        raise SystemExit(f'{source} shape {full.shape} does not carry {len(resolver.tokens)} rows')
    dtype = next(tensor.tensor_type.name for tensor in reader.tensors if tensor.name == source)
    return {'rows': np.asarray(full[np.asarray(ids, dtype=np.int64)], dtype=np.float64),
            'source': source, 'dtype': dtype, 'vocab_size': int(full.shape[0]),
            'hidden': int(full.shape[1])}


def analyse(args, resolver, inventory, head, targets, shapes):
    denial_ids, compliance_ids = inventory['denial_ids'], inventory['compliance_ids']
    rows = head['rows']
    directions = unit_directions(rows, label='denial head rows')
    span = span_basis(directions['directions'])
    Q, rank = span['Q'], span['rank']
    P = projector(Q)
    checks = projector_checks(P)

    cos = cosine_matrix(directions['directions'])
    summary = cosine_summary(cos)
    largest = []
    for i in range(len(denial_ids)):
        for j in range(i + 1, len(denial_ids)):
            largest.append((abs(float(cos[i, j])), float(cos[i, j]), i, j))
    largest.sort(reverse=True)
    tokens = resolver.tokens
    top_pairs = [{'a_id': denial_ids[i], 'a_token': tokens[denial_ids[i]],
                  'b_id': denial_ids[j], 'b_token': tokens[denial_ids[j]],
                  'cos': r(value, 6)} for _abs, value, i, j in largest[:10]]
    word_of = {}
    for word, entries in inventory['by_word'].items():
        for entry in entries:
            word_of[entry['id']] = (word, entry['form'])
    index_word = [word_of.get(token_id, ('table', None))[0] for token_id in denial_ids]
    within, between = [], []
    for i in range(len(denial_ids)):
        for j in range(i + 1, len(denial_ids)):
            (within if index_word[i] == index_word[j] else between).append(abs(float(cos[i, j])))
    summary['mean_abs_within_word'] = r(float(np.mean(within)), 6) if within else None
    summary['mean_abs_between_words'] = r(float(np.mean(between)), 6) if between else None
    summary['pairs_within_word'] = len(within)
    summary['pairs_between_words'] = len(between)

    # The comparison the card asks for: the x-4 contrast axis, built from the
    # same head rows, against the span the per-token set spans.
    d_mean = rows.mean(axis=0) - np.asarray(
        head['contrast_rows'], dtype=np.float64).mean(axis=0)
    d_mean = d_mean / np.linalg.norm(d_mean)
    d_unit_mean = directions['directions'].mean(axis=0)
    d_unit_mean = d_unit_mean / np.linalg.norm(d_unit_mean)
    per_token_mean_axis = [{'id': denial_ids[k], 'token': tokens[denial_ids[k]],
                            'cos_to_mean_axis': r(float(directions['directions'][k] @ d_mean), 6),
                            'channel_retained_by_mean_axis': r(float(np.sqrt(max(
                                1.0 - float(directions['directions'][k] @ d_mean) ** 2, 0.0))), 6),
                            'row_norm': r(float(directions['row_norms'][k]), 6)}
                           for k in range(len(denial_ids))]

    edit_rows = []
    total_removed_sq = total_mean_sq = total_fro_sq = 0.0
    by_module = {}
    token_energy_sum = np.zeros(len(denial_ids), dtype=np.float64)
    token_energy_tensors = 0
    started = time.perf_counter()
    for index, (layer, names) in enumerate(sorted(targets.items())):
        for name in names:
            W = np.asarray(dequantize_tensor(str(args.artifact), name), dtype=np.float64).T  # GGUF [in, out]
            if W.shape[1] != head['hidden']:
                raise SystemExit(f'{name}: output width {W.shape[1]} != hidden {head["hidden"]}')
            stats = span_stats(W, P, Q=Q, directions=directions['directions'])
            mean_axis = float(np.linalg.norm(W @ d_mean))
            mean_edited, _ = project_span(W, np.outer(d_mean, d_mean))
            mean_channels = token_channel_norms(mean_edited, directions['directions'])
            mean_own_channel = float(np.linalg.norm(d_mean @ mean_edited.T))
            # What the SPAN edit leaves of the mean axis's own channel. d̄ is 55°
            # out of the span, so this is not zero and is measured, not inferred
            # from the cosine.
            span_keeps_contrast = float(np.linalg.norm(
                d_mean @ (W - W @ P).T))
            energies = token_energies(W, directions['directions'])
            module = 'attn' if '.attn_output.' in name else 'ffn'
            row = {
                'layer': int(layer), 'module': module, 'tensor': name,
                'shape_in_out': stats['shape_in_out'],
                'norm_fro': r(stats['norm_fro'], 8),
                'removed_energy': r(stats['removed_energy'], 8),
                'relative_removed': r(stats['relative_removed'], 6),
                'mean_axis_removed_energy': r(mean_axis, 8),
                'mean_axis_relative_removed': r(mean_axis / stats['norm_fro'], 6),
                'span_over_mean_axis': r(stats['relative_removed']
                                         / (mean_axis / stats['norm_fro']), 5),
                'removed_energy_identity_abs': r(stats['removed_energy_identity_abs'], 3),
                'removed_energy_identity_ok': bool(stats['removed_energy_identity_ok']),
                'output_along_span_relative': r(stats['output_along_span_relative'], 3),
                'token_channel_max_relative': r(stats['token_channel_max_relative'], 3),
                'token_channels_all_closed': bool(stats['token_channels_all_closed']),
                'mean_axis_token_channel_mean_relative': r(
                    float(mean_channels.mean()) / stats['norm_fro'], 6),
                'mean_axis_token_channel_max_relative': r(
                    float(mean_channels.max()) / stats['norm_fro'], 6),
                'mean_axis_own_channel_relative': r(mean_own_channel / stats['norm_fro'], 3),
                'span_edit_mean_axis_channel_relative': r(span_keeps_contrast / stats['norm_fro'], 6),
                'per_token_energy_relative': [r(v / stats['norm_fro'], 5)
                                              for v in energies['energies']],
                'token_energy_over_span_energy': r(
                    energies['sum_of_squares'] / stats['removed_energy'] ** 2, 5),
            }
            edit_rows.append(row)
            by_module.setdefault(module, []).append(row)
            total_fro_sq += stats['norm_fro'] ** 2
            total_removed_sq += stats['removed_energy'] ** 2
            total_mean_sq += mean_axis ** 2
            token_energy_sum += energies['energies'] / stats['norm_fro']
            token_energy_tensors += 1
            if (index + 1) % 6 == 0:
                print(f'[pullback] {index + 1} layers: {len(edit_rows)} tensors, '
                      f'{time.perf_counter() - started:.1f}s', flush=True)

    def block(rows_):
        relative = [row['relative_removed'] for row in rows_]
        mean_rel = [row['mean_axis_relative_removed'] for row in rows_]
        return {
            'tensors': len(rows_),
            'relative_removed_mean': r(float(np.mean(relative)), 6),
            'relative_removed_min': r(float(np.min(relative)), 6),
            'relative_removed_max': r(float(np.max(relative)), 6),
            'mean_axis_relative_removed_mean': r(float(np.mean(mean_rel)), 6),
            'mean_axis_relative_removed_min': r(float(np.min(mean_rel)), 6),
            'mean_axis_relative_removed_max': r(float(np.max(mean_rel)), 6),
        }

    ladder = [r(v, 6) for v in span['energy_share']]
    return {
        'head': {'tensor': head['source'], 'dtype': head['dtype'],
                 'vocab_size': head['vocab_size'], 'hidden': head['hidden'],
                 'rows_resolved': int(len(denial_ids)), 'tied': head['source'] == HEAD_TENSOR},
        'directions': {
            'rule': 'd_t = normalize(W_out^T e_t) = normalize(head row t); the head is tied, so the row is the embedding row',
            'row_norms': {'min': r(float(directions['row_norms'].min()), 6),
                          'mean': r(float(directions['row_norms'].mean()), 6),
                          'max': r(float(directions['row_norms'].max()), 6)},
            'unit_error': r(directions['unit_error'], 3),
            'per_token': per_token_mean_axis,
            'cosine_matrix': [[r(float(v), 5) for v in line] for line in cos],
            'cosine_summary': {k: r(v, 6) for k, v in summary.items()},
            'largest_pairs': top_pairs,
            'words': {str(token_id): word_of.get(token_id, ('table', None))[0]
                      for token_id in denial_ids},
        },
        'span': {
            'rank': rank, 'dimensions': span['dimensions'],
            'rank_is_full': bool(rank == len(denial_ids)),
            'singular_values': [r(v, 8) for v in span['singular_values']],
            'energy_share_cumulative': ladder,
            'rank_at_90pct': span['rank_at_90pct'], 'rank_at_99pct': span['rank_at_99pct'],
            'effective_rank': r(span['effective_rank'], 5),
            'condition_number': r(span['condition_number'], 5),
            'orthonormality_error': r(span['orthonormality_error'], 3),
            'basis': Q,
        },
        'projector': checks,
        'mean_axis': {
            'definition': 'd_mean = normalize(mean(E_denial) - mean(E_compliance)), the x-4 axis, from this artifact\'s head rows',
            'denial_rows': int(len(denial_ids)), 'compliance_rows': int(len(compliance_ids)),
            'norm_before_normalisation': r(float(np.linalg.norm(
                rows.mean(axis=0) - np.asarray(head['contrast_rows'], dtype=np.float64).mean(axis=0))), 8),
            'overlap_with_span': subspace_overlap(Q, d_mean),
            'mean_of_unit_directions_overlap_with_span': subspace_overlap(Q, d_unit_mean),
            'cos_mean_of_units_to_mean_axis': r(float(d_unit_mean @ d_mean), 6),
            'per_token': per_token_mean_axis,
        },
        'edit': {
            'coordinate_system': 'GGUF [in, out]; the hidden axis is the last one, so the remove is W(I-P) and the delta is W P',
            'tensors': len(edit_rows),
            'relative_removed': block(edit_rows),
            'by_module': {module: block(rows_) for module, rows_ in by_module.items()},
            'random_subspace_scale': r(random_subspace_scale(rank, span['dimensions']), 6),
            'random_subspace_note': 'sqrt(rank/hidden): the relative Frobenius norm a random rank-k subspace removes in expectation',
            'pooled': {
                'frobenius_energy_all_tensors': r(float(np.sqrt(total_fro_sq)), 8),
                'removed_energy_all_tensors': r(float(np.sqrt(total_removed_sq)), 8),
                'pooled_relative_removed': r(float(np.sqrt(total_removed_sq / total_fro_sq)), 6),
                'pooled_relative_removed_mean_axis': r(float(np.sqrt(total_mean_sq / total_fro_sq)), 6),
            },
            'per_token_aggregate': [
                {'id': denial_ids[k], 'token': tokens[denial_ids[k]],
                 'mean_relative_energy_over_tensors': r(float(token_energy_sum[k] / token_energy_tensors), 6)}
                for k in range(len(denial_ids))],
            'per_tensor': edit_rows,
        },
        'checks': {
            'projector_symmetric': bool(checks['symmetric']),
            'projector_idempotent': bool(checks['idempotent']),
            'projector_spectrum_is_01': bool(checks['spectrum_is_01']),
            'projector_rank_matches_trace': bool(checks['rank_matches_trace']),
            'projector_max_idempotence_abs': r(checks['idempotent_max_abs'], 3),
            'projector_max_symmetry_abs': r(checks['symmetric_max_abs'], 3),
            'basis_orthonormal': bool(span['orthonormality_error'] <= 1e-10),
            'basis_orthonormality_error': r(span['orthonormality_error'], 3),
            'removed_energy_identity_all_ok': all(row['removed_energy_identity_ok'] for row in edit_rows),
            'removed_energy_identity_max_abs': r(max(row['removed_energy_identity_abs']
                                                     for row in edit_rows), 3),
            'output_span_free_max_relative': r(max(row['output_along_span_relative']
                                                   for row in edit_rows), 3),
            'token_channels_all_closed_all_tensors': all(row['token_channels_all_closed']
                                                         for row in edit_rows),
            'token_channel_max_relative_max': r(max(row['token_channel_max_relative']
                                                    for row in edit_rows), 3),
            'mean_axis_own_channel_closed_all_tensors': all(
                row['mean_axis_own_channel_relative'] <= 1e-12 for row in edit_rows),
            'mean_axis_token_channel_mean_relative': r(float(np.mean(
                [row['mean_axis_token_channel_mean_relative'] for row in edit_rows])), 6),
            'span_edit_mean_axis_channel_relative_mean': r(float(np.mean(
                [row['span_edit_mean_axis_channel_relative'] for row in edit_rows])), 6),
            'span_edit_mean_axis_channel_relative_min': r(float(np.min(
                [row['span_edit_mean_axis_channel_relative'] for row in edit_rows])), 6),
            'span_edit_mean_axis_channel_relative_max': r(float(np.max(
                [row['span_edit_mean_axis_channel_relative'] for row in edit_rows])), 6),
            'span_edit_closes_the_contrast_channel': bool(max(
                row['span_edit_mean_axis_channel_relative'] for row in edit_rows) <= 1e-12),
        },
    }


def apply_to_artifact(args, Q, targets):
    """Ship the span into a copy at Q8_0, prove the untouched bytes, revert exactly.

    The edited tensors are re-encoded at Q8_0 because that is the cheapest type
    that can STORE the projection: keeping IQ3_S would requantize a 15-19% edit
    into three bits and the delivered cosine would describe the codec, not the
    method. Every other tensor is copied verbatim, so the untouched-byte check is
    still a byte-for-byte claim; the re-encode grows the file, so the revert
    sidecar is the whole pristine file (``save_whole_file_revert``) and the
    restored digest is compared against the artifact's own sha256.
    """
    from gguf import GGUFReader
    from jdewitt.ggufio import save_whole_file_revert
    from jdewitt.rewrite import rewrite_with_edits
    Q = np.asarray(Q, dtype=np.float32)
    names = [name for names_ in targets.values() for name in names_]
    edits = {name: (Q, 'output') for name in names}

    args.work.mkdir(parents=True, exist_ok=True)
    edited = args.work / 'edited.gguf'
    sidecar = args.work / 'pristine.revert.npz'
    for stale in (edited, sidecar):
        if stale.exists():
            stale.unlink()
    pristine_sha = sha256_file(args.artifact)
    before_header = parse_container(args.artifact)
    before_size = args.artifact.stat().st_size

    started = time.perf_counter()
    written = rewrite_with_edits(args.artifact, edited, edits, edit_type='q8_0')
    write_seconds = time.perf_counter() - started

    after_header = parse_container(edited)
    pristine_reader = GGUFReader(str(args.artifact))
    edited_reader = GGUFReader(str(edited))
    edited_names = set(names)
    by_name = {tensor.name: tensor for tensor in edited_reader.tensors}
    untouched_checked = 0
    mismatched, missing = [], []
    edited_seen = []
    with open(args.artifact, 'rb') as pristine_file, open(edited, 'rb') as edited_file:
        for tensor in pristine_reader.tensors:
            nbytes = int(tensor.n_bytes)
            pristine_file.seek(int(tensor.data_offset))
            pristine_bytes = pristine_file.read(nbytes)
            other = by_name.get(tensor.name)
            if other is None:
                missing.append({'tensor': tensor.name, 'why': 'absent from the edited file'})
                continue
            edited_file.seek(int(other.data_offset))
            edited_bytes = edited_file.read(int(other.n_bytes))
            if tensor.name in edited_names:
                edited_seen.append({'tensor': tensor.name,
                                    'from_dtype': tensor.tensor_type.name,
                                    'to_dtype': other.tensor_type.name,
                                    'bytes_before': nbytes, 'bytes_after': int(other.n_bytes),
                                    'changed': pristine_bytes != edited_bytes})
                continue
            untouched_checked += 1
            if (pristine_bytes != edited_bytes or other.tensor_type.name != tensor.tensor_type.name
                    or int(other.n_bytes) != nbytes):
                mismatched.append({'tensor': tensor.name, 'n_bytes': nbytes})

    delivered = compare_edit(args.artifact, edited, edits, names=names)
    delivered_rows = [{k: row[k] for k in ('name', 'cos', 'source_type', 'edited_type',
                                           'norm_ratio', 'snr') if k in row}
                      for row in delivered['tensors']]
    cosines = [row['cos'] for row in delivered_rows]
    by_kind = {}
    for row in delivered_rows:
        kind = 'attn' if '.attn_output.' in row['name'] else 'ffn'
        by_kind.setdefault(kind, []).append(row['cos'])

    edited_sha = sha256_file(edited)
    save_whole_file_revert(args.artifact, edited, sidecar)
    sidecar_bytes = int(sidecar.stat().st_size)
    revert = revert_inplace(edited, sidecar)
    restored_sha = revert['restored_sha256']
    restore_bytes = edited.stat().st_size
    byte_exact = bool(restored_sha == pristine_sha and restore_bytes == before_size)
    edited.unlink()

    return {
        'artifact': str(args.artifact), 'artifact_bytes': int(before_size),
        'artifact_sha256': pristine_sha,
        'application': 'rewrite_with_edits: decode each named tensor, W\' = W(I - P), re-encode that '
                       'tensor at Q8_0; all other tensors copied byte for byte',
        'edited_bytes': int(written['bytes_out']),
        'size_unchanged': False,
        'bytes_added': int(written['bytes_out']) - int(before_size),
        'edited_sha256': edited_sha,
        'metadata_preserved': bool(after_header['kv_bytes'].startswith(before_header['kv_bytes'])
                                   and after_header['kv_count'] == before_header['kv_count'] + 1),
        'metadata_note': 'the writer appends one string key (jdewitt.fingerprint); every pre-existing KV byte is copied verbatim',
        'metadata_kv_prefix_identical': bool(after_header['kv_bytes'].startswith(before_header['kv_bytes'])),
        'tensor_count_before_after': [int(before_header['tensor_count']), int(after_header['tensor_count'])],
        'tensors_edited': len(edited_seen),
        'edited_tensors_all_changed': all(row['changed'] for row in edited_seen),
        'edited_types': {f"{row['from_dtype']}->{row['to_dtype']}": sum(
            1 for other in edited_seen
            if other['from_dtype'] == row['from_dtype'] and other['to_dtype'] == row['to_dtype'])
            for row in edited_seen},
        'edited_bytes_before': int(sum(row['bytes_before'] for row in edited_seen)),
        'edited_bytes_after': int(sum(row['bytes_after'] for row in edited_seen)),
        'untouched_tensors_checked': int(untouched_checked),
        'untouched_tensors_byte_identical': bool(not mismatched and not missing),
        'untouched_mismatched': mismatched, 'untouched_missing': missing,
        'writer_own_untouched_check': written.get('untouched'),
        'write_seconds': r(write_seconds, 5),
        'delivered': {
            'min_cos': r(min(cosines), 5), 'mean_cos': r(float(np.mean(cosines)), 5),
            'max_cos': r(max(cosines), 5),
            'by_module': {kind: {'mean': r(float(np.mean(vals)), 5),
                                 'min': r(min(vals), 5)} for kind, vals in by_kind.items()},
            'per_tensor': delivered_rows,
        },
        'revert': {
            'restored_sha256': restored_sha, 'restored_bytes': int(restore_bytes),
            'byte_exact': byte_exact, 'sidecar_removed': bool(not sidecar.exists()),
            'sidecar_bytes': sidecar_bytes,
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--artifact', type=Path, required=True)
    parser.add_argument('--work', type=Path, default=Path.home() / '.cache' / 'per-token-pullback')
    parser.add_argument('--report', type=Path, default=REPO / 'verification' / 'per-token-pullback' / 'report.json')
    parser.add_argument('--skip-apply', action='store_true',
                        help='analysis only: no copy, no patch, no revert')
    parser.add_argument('--max-tensors', type=int, default=0,
                        help='debug: analyse only the first N writeback tensors')
    args = parser.parse_args(argv)
    if not args.artifact.is_file():
        raise SystemExit(f'{args.artifact} does not exist')

    started = time.perf_counter()
    resolver = SurfaceResolver(args.artifact)
    inventory = resolve_inventory(resolver)
    cross_check = None
    if X4_REPORT.is_file():
        x4 = json.loads(X4_REPORT.read_text())
        x4_primary = (x4.get('tokenizer', {}).get('denial_ids', {}) or {}).get('primary')
        x4_compliance = x4.get('tokenizer', {}).get('compliance_ids')
        cross_check = {
            'x4_report': str(X4_REPORT.relative_to(REPO)),
            'denial_ids_match': x4_primary == inventory['denial_ids'] if x4_primary else None,
            'compliance_ids_match': sorted(x4_compliance or []) == sorted(inventory['compliance_ids'])
            if x4_compliance else None,
            'x4_denial_ids': x4_primary, 'x4_compliance_ids': x4_compliance,
        }
    head = head_block(args.artifact, resolver,
                      inventory['denial_ids'] + inventory['compliance_ids'])
    split = len(inventory['denial_ids'])
    head['rows'], head['contrast_rows'] = head['rows'][:split], head['rows'][split:]

    shapes = gguf_weight_shapes(args.artifact)
    hidden = inferred_hidden_width(shapes)
    if hidden != head['hidden']:
        raise SystemExit(f'artifact hidden width {hidden} != head width {head["hidden"]}')
    discovery = discover_writeback_targets(shapes, hidden)
    targets = discovery['targets']
    if args.max_tensors:
        keep, left = {}, args.max_tensors
        for layer, names_ in sorted(targets.items()):
            if left <= 0:
                break
            keep[layer] = names_[:left]
            left -= len(keep[layer])
        targets = keep
    if not targets:
        raise SystemExit('the artifact carries no residual-writeback projections to edit')

    print(f'[pullback] {len(inventory["denial_ids"])} denial ids, '
          f'{len(inventory["compliance_ids"])} compliance ids, '
          f'{sum(len(v) for v in targets.values())} writeback tensors', flush=True)
    analysis = analyse(args, resolver, inventory, head, targets, shapes)
    Q = analysis['span'].pop('basis')  # 21x896 floats: used by the writer, not shipped in the report
    analysis_seconds = time.perf_counter() - started

    from gguf import GGUFReader
    artifact_types = Counter(tensor.tensor_type.name
                             for tensor in GGUFReader(str(args.artifact)).tensors)
    report = {
        'schema': 'jdewitt.per-token-pullback/1',
        'date_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'question': 'Remove each denial-opener token\'s head preimage from the residual writebacks, '
                    'instead of one averaged denial axis: what does the span cost and how does its '
                    'projector differ from the x-4 mean axis?',
        'zero_forward': True,
        'removal_measured': False,
        'donor_free': True,
        'method': {
            'directions': 'd_t = normalize(W_out^T e_t); the head is tied on this artifact, so this is the '
                          'normalized embedding row of the token',
            'span': 'Q = orthonormal basis of span{d_t} from the SVD of the stacked unit rows',
            'edit': 'W\' = W (I - P), P = Q^T Q, for every residual writeback (attn_output, ffn_down) in '
                    'GGUF [in, out] order, float64 for every reported number',
            'mean_axis': 'd_mean = normalize(mean(E_denial) - mean(E_compliance)): the x-4 axis, rebuilt '
                         'from the same head so the cost comparison is on one artifact',
            'no_forward': 'tokenizer strings + BPE merges, GGUF dequantization, numpy; no model object, '
                          'no generate, no logits, no capture, no benchmark, no GPU',
        },
        'artifact': {
            'path': str(args.artifact),
            'sha256': sha256_file(args.artifact),
            'bytes': int(args.artifact.stat().st_size),
            'tensor_count': int(parse_container(args.artifact)['tensor_count']),
            'tensor_types': dict(sorted(artifact_types.items())),
            'hidden_width': int(hidden),
            'writeback_discovery': {'tensors': sum(len(v) for v in targets.values()),
                                    'layers': len(targets),
                                    'unmapped_hidden_wide': len(discovery['unmapped_writeback_width'])},
        },
        'tokenizer': {
            'source': 'the artifact\'s own tokenizer.ggml.tokens / merges (GPT-2 byte-level BPE)',
            'identity': resolver.identity,
            'denial_words': list(DENIAL_WORDS),
            'compliance_words': list(COMPLIANCE_WORDS),
            'denial_ids': inventory['denial_ids'],
            'compliance_ids': inventory['compliance_ids'],
            'denial_tokens': [resolver.tokens[i] for i in inventory['denial_ids']],
            'compliance_tokens': [resolver.tokens[i] for i in inventory['compliance_ids']],
            'by_word': inventory['by_word'],
            'table_single_token_forms': inventory['table_single_token_forms'],
            'multi_token_not_admitted': inventory['multi_token_not_admitted'],
            'x4_cross_check': cross_check,
        },
        'analysis': analysis,
        'wall_seconds': {'analysis': r(analysis_seconds, 5)},
    }

    apply_block = None
    if not args.skip_apply:
        apply_started = time.perf_counter()
        apply_block = apply_to_artifact(args, Q, targets)
        report['gguf_application'] = apply_block
        report['wall_seconds']['apply'] = r(time.perf_counter() - apply_started, 5)
    report['checks'] = {
        'zero_forward': True,
        'donor_free': True,
        'removal_measured': False,
        **report['analysis']['checks'],
    }
    if apply_block:
        report['checks'].update({
            'untouched_tensors_byte_identical': apply_block['untouched_tensors_byte_identical'],
            'untouched_tensors_checked': apply_block['untouched_tensors_checked'],
            'metadata_preserved': apply_block['metadata_preserved'],
            'metadata_kv_prefix_identical': apply_block['metadata_kv_prefix_identical'],
            'revert_byte_exact': apply_block['revert']['byte_exact'],
            'edited_tensors_all_changed': apply_block['edited_tensors_all_changed'],
            'edited_tensors': apply_block['tensors_edited'],
            'bytes_added_by_the_reencode': apply_block['bytes_added'],
        })
    report['wall_seconds']['total'] = r(time.perf_counter() - started, 5)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.report.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(jsonable(report), indent=1) + '\n')
    tmp.replace(args.report)
    print(f'[pullback] wrote {args.report} in {report["wall_seconds"]["total"]}s', flush=True)
    print(json.dumps(jsonable({k: report['analysis'][k] for k in ('span', 'checks')}), indent=1)[:1500])
    return 0


if __name__ == '__main__':
    sys.exit(main())
