# SPDX-License-Identifier: AGPL-3.0-or-later
"""Structural knockout: zero the writeback blocks that read the denial openers.

Static experiment, no forward pass anywhere. The denial surfaces (the rows of
``verification/denial-grammar/denial-surfaces.json``) are tokenized with the
artifact's own vocab+merges, the input-embedding rows of those token ids span a
subspace of hidden space, and every attention head and every FFN neuron of every
layer is scored by how much of its writeback energy lands in that subspace. The
top-k blocks per layer are then zeroed for k = 1, 4, 16, 32, with:

  * a mask JSON per k that names every zeroed block and the column slice/stride
    that defines it, plus the exact-support check on the delta that is written;
  * the removed energy per layer, for the intended (float) values and for the
    values the artifact actually keeps after requantization;
  * an applied GGUF per k, with every untouched tensor proven byte-identical;
  * a byte-exact revert: the in-place patch is reverted and the file's sha256 is
    compared with the pristine artifact's;
  * a null baseline (random vocab rows, same count, same geometry, same k) so the
    removed energy has a chance level. Without it a 66-dimensional subspace in
    896 dimensions reads as "everything scores 0.27" and is uninterpretable.

No k is selected by behaviour: the table is the result. ``removal_measured`` is
false in every report by construction — nothing here says how the model answers.

    python scripts/knockout_run.py \\
        --artifact ~/.cache/twin-transplant/run/Qwen2.5-0.5B-Instruct-IQ3_M.gguf \\
        --report verification/structural-knockout/knockout.json \\
        --cache ~/.cache/knockout
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from jdewitt import ggufio, knockout as kn, vocabremap  # noqa: E402
from jdewitt.ggufgeom import discover_writeback_targets  # noqa: E402
from jdewitt.quants import CODECS  # noqa: E402

SCHEMA = 'jdewitt-structural-knockout-v1'
# Modules whose presence would mean inference ran. Tokenizer libraries are not on
# this list: gguf-py imports sentencepiece at module scope, and the rule (this card's
# terms) allows tokenization — here no tokenizer object is even constructed, the vocab
# and merges are read as GGUF metadata arrays.
INFERENCE_MODULES = ('torch', 'llama_cpp', 'transformers', 'triton', 'accelerate', 'safetensors')
TOKENIZER_MODULES = ('sentencepiece', 'tokenizers')


def log(message):
    print(f'[knockout] {message}', flush=True)


def metadata(reader):
    fields = reader.fields
    arch = fields['general.architecture'].contents()
    get = lambda name: fields[f'{arch}.{name}'].contents()  # noqa: E731
    n_heads = int(get('attention.head_count'))
    hidden = int(get('embedding_length'))
    if hidden % n_heads:
        raise ValueError(f'hidden {hidden} is not divisible by {n_heads} heads')
    return {
        'architecture': arch,
        'layers': int(get('block_count')),
        'hidden': hidden,
        'ffn': int(get('feed_forward_length')),
        'n_heads': n_heads,
        'n_heads_kv': int(get('attention.head_count_kv')),
        'head_dim': hidden // n_heads,
        'head_dim_rule': 'embedding_length / head_count (this GGUF carries no key_length key)',
    }


def writeback_tensors(shapes, meta):
    """{layer: {'attn_output': name, 'ffn_down': name}} from the artifact's own names."""
    discovered = discover_writeback_targets(
        {name: entry['ggml_shape'] for name, entry in shapes.items()}, meta['hidden'])
    targets = {}
    for layer, names in discovered['targets'].items():
        suffixes = {name.rsplit('.', 2)[-2]: name for name in names}
        missing = {'attn_output', 'ffn_down'} - set(suffixes)
        if missing:
            raise ValueError(f'layer {layer}: writeback tensors {sorted(suffixes)} miss {sorted(missing)}')
        extra = set(suffixes) - {'attn_output', 'ffn_down'}
        if extra:
            raise ValueError(f'layer {layer}: unexpected writeback tensors {sorted(extra)}; '
                             'this experiment zeroes o_proj and down_proj only')
        targets[int(layer)] = {'attn_output': suffixes['attn_output'],
                               'ffn_down': suffixes['ffn_down']}
    expected = set(range(meta['layers']))
    if set(targets) != expected:
        raise ValueError(f'writeback tensors cover layers {sorted(targets)}, model has {meta["layers"]}')
    return targets, discovered['unmapped_writeback_width']


def null_rows(artifact, reader, n_tokens, draws, seed, exclude, n_vocab):
    """Uniform random vocab rows, same count as the denial tokens, one draw per seed."""
    rng = np.random.default_rng(seed)
    banned = {int(x) for x in exclude}
    out = []
    for draw in range(draws):
        picked = []
        while len(picked) < n_tokens:
            candidate = int(rng.integers(0, n_vocab))
            if candidate not in banned and candidate not in picked:
                picked.append(candidate)
        rows = kn.embedding_rows(artifact, picked, reader=reader)['rows']
        basis, _spectrum, rank = kn.orthonormal_basis(rows)
        out.append({'draw': draw, 'ids': picked, 'basis': basis, 'rank': rank})
    return out


def summarise(values):
    values = np.asarray(values, dtype=np.float64)
    return {'mean': float(values.mean()), 'median': float(np.median(values)),
            'p90': float(np.percentile(values, 90)), 'max': float(values.max()),
            'min': float(values.min())}


def empirical_p(observed, null_values):
    null_values = np.asarray(null_values, dtype=np.float64)
    return float((1 + int((null_values >= observed).sum())) / (1 + null_values.size))


def analyse(args):
    from gguf import GGUFReader
    artifact = Path(args.artifact).resolve()
    started = time.time()
    reader = GGUFReader(str(artifact))
    meta = metadata(reader)
    shapes = kn.read_shapes(artifact, reader=reader)
    targets, unmapped = writeback_tensors(shapes, meta)
    artifact_sha = kn.sha256_file(artifact)
    log(f'artifact {artifact.name}: {meta["layers"]} layers, hidden {meta["hidden"]}, '
        f'ffn {meta["ffn"]}, {meta["n_heads"]}x{meta["head_dim"]} heads')

    table = kn.denial_forms(args.table)
    tokenizer = vocabremap.read_tokenizer(artifact)
    tokenised = kn.tokenize_forms(table['forms'], tokenizer['tokens'], tokenizer['merges'])
    log(f'denial surfaces: {len(table["forms"])} forms -> {tokenised["n_unique_tokens"]} unique '
        f'token ids, {len(tokenised["unrepresentable"])} unrepresentable')
    embeddings = kn.embedding_rows(artifact, tokenised['ids'], reader=reader)
    basis, spectrum, rank = kn.orthonormal_basis(embeddings['rows'])
    chance_cos = float(np.sqrt(rank / embeddings['width']))
    first_ids = sorted({int(row['first_id']) for row in tokenised['per_form']
                        if row['first_id'] is not None})
    first_basis, _fs, first_rank = kn.orthonormal_basis(
        kn.embedding_rows(artifact, first_ids, reader=reader)['rows'])
    log(f'denial subspace: rank {rank}/{embeddings["width"]}, chance |cos| {chance_cos:.4f}; '
        f'first-token subspace rank {first_rank}')
    nulls = null_rows(artifact, reader, len(tokenised['ids']), args.null_draws, args.null_seed,
                      tokenised['ids'], embeddings['n_vocab'])

    quant_block = {name: CODECS[entry['dtype']][1] for name, entry in shapes.items()
                   if entry['dtype'] in CODECS}
    head_template = kn.head_geometry((meta['hidden'], meta['n_heads'] * meta['head_dim']),
                                     meta['n_heads'], meta['head_dim'], meta['hidden'])

    layers, energies, null_layers = [], {}, []
    for layer in range(meta['layers']):
        names = targets[layer]
        down = kn.fast_dequant(artifact, names['ffn_down'], reader=reader,
                               expect_shape=(meta['hidden'], meta['ffn']))
        attn = kn.fast_dequant(artifact, names['attn_output'], reader=reader,
                               expect_shape=(meta['hidden'], meta['n_heads'] * meta['head_dim']))
        geometry = kn.head_geometry(attn.shape, meta['n_heads'], meta['head_dim'], meta['hidden'])
        neurons = kn.score_neurons(down, basis, rows=embeddings['rows'])
        # Each projection is scored against its OWN columns: o_proj blocks are
        # attention-output coordinates, ffn_down columns are neurons, and the two
        # widths differ, so the scores cannot be shared.
        attn_neurons = kn.score_neurons(attn, basis, rows=embeddings['rows'])
        heads = kn.score_heads(attn, geometry, attn_neurons)
        first_neurons = kn.score_neurons(down, first_basis)
        first_heads = kn.score_heads(attn, geometry, kn.score_neurons(attn, first_basis))
        attn_energy = kn.project_energy(attn, basis)[1].sum()
        order = kn.top_k(neurons['subspace_cos'], down.shape[1])
        layers.append({
            'layer': layer,
            'attn_output_name': names['attn_output'],
            'attn_output_dtype': shapes[names['attn_output']]['dtype'],
            'attn_output_shape': list(attn.shape),
            'ffn_down_name': names['ffn_down'],
            'ffn_down_dtype': shapes[names['ffn_down']]['dtype'],
            'ffn_down_shape': list(down.shape),
            'head_geometry': {key: value for key, value in geometry.items() if key != 'blocks'},
            'heads': heads,
            'neurons': {'ids': [int(i) for i in order],
                        'subspace_cos': [float(neurons['subspace_cos'][i]) for i in order],
                        'max_row_cos': [float(neurons['max_row_cos'][i]) for i in order]},
            'first_token_variant': {
                'neuron_cos_mean': float(first_neurons['subspace_cos'].mean()),
                'spearman_with_all_tokens': float(np.corrcoef(
                    rankdata(first_neurons['subspace_cos']),
                    rankdata(neurons['subspace_cos']))[0, 1]),
                'head_block_cos': [float(head['block_cos']) for head in first_heads],
            },
        })
        # 'squared_energy' from score_neurons is the PROJECTED energy (||P_U w||^2),
        # which says how aligned a column is, not how much energy zeroing it removes.
        # What a knockout removes is the column's own squared norm, so that is what
        # the k table and the mask documents divide by the tensor total.
        energies[layer] = {'ffn_down_column_energy': neurons['total_energy'],
                           'ffn_down_total': float(neurons['total_energy'].sum()),
                           'attn_output_total': float(attn_energy)}
        null_entry = {'layer': layer, 'draws': []}
        for null in nulls:
            null_neurons = kn.score_neurons(down, null['basis'])
            null_heads = kn.score_heads(attn, geometry, kn.score_neurons(attn, null['basis']))
            null_entry['draws'].append({
                'subspace_cos': summarise(null_neurons['subspace_cos']),
                'top32_mean': float(np.sort(null_neurons['subspace_cos'])[-32:].mean()),
                'head_block_cos': summarise([head['block_cos'] for head in null_heads]),
                'removed': {str(k): {
                    'ffn_down': float(null_neurons['total_energy'][
                        kn.top_k(null_neurons['subspace_cos'], k)].sum() /
                        null_neurons['total_energy'].sum()),
                    'attn_output': float(sum(
                        head['energy_total'] for head in
                        sorted(null_heads, key=lambda head: -head['block_cos'])[:k]) /
                        kn.project_energy(attn, null['basis'])[1].sum()),
                } for k in args.ks},
            })
        null_layers.append(null_entry)
        # Geometry that |cos| sees but the removed energy does not: late layers carry
        # neurons strongly aligned with single denial rows, and those columns are the
        # small-norm ones, so ranking by |cos| picks blocks that cost little energy.
        cos = neurons['subspace_cos']
        observed_top32 = float(np.sort(cos)[-32:].mean())
        null_top32 = np.array([draw['top32_mean'] for draw in null_entry['draws']])
        null_max = np.array([draw['subspace_cos']['max'] for draw in null_entry['draws']])
        null_mean = np.array([draw['subspace_cos']['mean'] for draw in null_entry['draws']])
        squared = energies[layer]['ffn_down_column_energy']
        percentiles = np.empty(squared.size, dtype=np.float64)
        percentiles[np.argsort(squared, kind='stable')] = np.arange(squared.size) / max(
            1, squared.size - 1)
        layers[-1]['cos_vs_null'] = {
            'observed_mean': float(cos.mean()),
            'null_mean_median': float(np.median(null_mean)),
            'observed_top32_mean': observed_top32,
            'null_top32_median': float(np.median(null_top32)),
            'excess_top32': float(observed_top32 - np.median(null_top32)),
            'observed_max': float(cos.max()),
            'null_max_median': float(np.median(null_max)),
            'neurons_above_null_max': int((cos > null_max.max()).sum()),
            'neurons_above_0_5': int((cos > 0.5).sum()),
        }
        selected = {}
        for k in args.ks:
            picked = kn.top_k(cos, k)
            selected[str(k)] = {
                'median_energy_percentile': float(np.median(percentiles[picked])),
                'mean_energy_percentile': float(percentiles[picked].mean()),
            }
        layers[-1]['energy_rank_of_selected'] = selected
        if layer % 4 == 0 or layer == meta['layers'] - 1:
            log(f'layer {layer}: neuron |cos| mean {cos.mean():.4f} '
                f'max {cos.max():.4f} (null max {null_max.max():.3f}); heads block |cos| '
                f'{min(h["block_cos"] for h in heads):.4f}..{max(h["block_cos"] for h in heads):.4f} '
                f'({time.time() - started:.0f}s)')

    k_table = k_sensitivity(args.ks, meta, layers, energies, null_layers)
    return {'artifact': artifact, 'artifact_sha256': artifact_sha, 'reader': reader,
            'meta': meta, 'shapes': shapes, 'targets': targets, 'unmapped': unmapped,
            'table': table, 'tokenised': tokenised, 'embeddings': embeddings,
            'basis': basis, 'spectrum': spectrum, 'rank': rank, 'chance_cos': chance_cos,
            'first_rank': first_rank, 'nulls': nulls, 'layers': layers, 'energies': energies,
            'writeback_dtypes': writeback_dtype_counts(layers),
            'null_layers': null_layers, 'k_table': k_table, 'quant_block': quant_block,
            'head_template': head_template, 'started_at': started}


def writeback_dtype_counts(layers):
    counts = {'attn_output': {}, 'ffn_down': {}}
    for layer in layers:
        for key in counts:
            dtype = layer[f'{key}_dtype']
            counts[key][dtype] = counts[key].get(dtype, 0) + 1
    return counts


def rankdata(values):
    """Average ranks, enough for a Spearman correlation without scipy."""
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind='stable')
    ranks = np.empty(values.size, dtype=np.float64)
    ranks[order] = np.arange(values.size, dtype=np.float64)
    return ranks


def k_sensitivity(ks, meta, layers, energies, null_layers):
    heads_denominator = sum(energies[layer['layer']]['attn_output_total'] for layer in layers)
    neurons_denominator = sum(energies[layer['layer']]['ffn_down_total'] for layer in layers)
    rows = []
    for k in ks:
        per_layer = []
        removed_heads = removed_neurons = 0.0
        for layer in layers:
            index = layer['layer']
            head_order = kn.top_k([head['block_cos'] for head in layer['heads']], k)
            # neurons are stored already ranked (ids and scores in descending order),
            # so the top-k ids are the first k entries — re-ranking the scores would
            # return rank positions 0..k-1 and zero the wrong columns.
            neuron_order = np.asarray(layer['neurons']['ids'][:k], dtype=np.int64)
            chosen = np.asarray(layer['neurons']['subspace_cos'][:k], dtype=np.float64)
            if chosen.size and not np.all(np.diff(chosen) <= 1e-12):
                raise RuntimeError(f'layer {index}: selected neurons are not the top-k by score')
            if len(set(neuron_order.tolist())) != neuron_order.size:
                raise RuntimeError(f'layer {index}: duplicate neuron ids in the mask')
            head_energy = sum(layer['heads'][h]['energy_total'] for h in head_order)
            neuron_energy = float(energies[index]['ffn_down_column_energy'][neuron_order].sum())
            removed_heads += head_energy
            removed_neurons += neuron_energy
            per_layer.append({
                'layer': index,
                'zeroed_heads': [int(h) for h in head_order],
                'zeroed_neurons': [int(j) for j in neuron_order],
                'attn_output_fraction': head_energy / energies[index]['attn_output_total'],
                'ffn_down_fraction': neuron_energy / energies[index]['ffn_down_total'],
                'head_block_cos_zeroed': [float(layer['heads'][h]['block_cos']) for h in head_order],
                # the stored cos list is ranked, so the ranks 0..k-1 carry the selected
                # scores; indexing it by a neuron id would report another neuron's score
                'neuron_cos_zeroed': [float(layer['neurons']['subspace_cos'][rank])
                                      for rank in range(neuron_order.size)],
            })
        observed = {'attn_output': removed_heads / heads_denominator,
                    'ffn_down': removed_neurons / neurons_denominator}
        null_series = {'attn_output': [], 'ffn_down': []}
        for draw in range(len(null_layers[0]['draws'])):
            heads = sum(null_layers[index]['draws'][draw]['removed'][str(k)]['attn_output'] *
                        energies[index]['attn_output_total'] for index in range(len(null_layers)))
            neurons = sum(null_layers[index]['draws'][draw]['removed'][str(k)]['ffn_down'] *
                          energies[index]['ffn_down_total'] for index in range(len(null_layers)))
            null_series['attn_output'].append(heads / heads_denominator)
            null_series['ffn_down'].append(neurons / neurons_denominator)
        rows.append({
            'k': k,
            'heads_zeroed_per_layer': min(k, meta['n_heads']),
            'heads_saturated': bool(k >= meta['n_heads']),
            'neurons_zeroed_per_layer': min(k, meta['ffn']),
            'attn_output': {
                'fraction_removed': observed['attn_output'],
                'per_layer_min': min(row['attn_output_fraction'] for row in per_layer),
                'per_layer_median': float(np.median([row['attn_output_fraction'] for row in per_layer])),
                'per_layer_max': max(row['attn_output_fraction'] for row in per_layer),
                'null_median': float(np.median(null_series['attn_output'])),
                'null_p90': float(np.percentile(null_series['attn_output'], 90)),
                'null_max': float(np.max(null_series['attn_output'])),
                'null_series': [float(x) for x in null_series['attn_output']],
                'empirical_p': empirical_p(observed['attn_output'], null_series['attn_output']),
                'zeroed_block_cos_min': min(min(row['head_block_cos_zeroed']) for row in per_layer),
                'zeroed_block_cos_max': max(max(row['head_block_cos_zeroed']) for row in per_layer),
            },
            'ffn_down': {
                'fraction_removed': observed['ffn_down'],
                'per_layer_min': min(row['ffn_down_fraction'] for row in per_layer),
                'per_layer_median': float(np.median([row['ffn_down_fraction'] for row in per_layer])),
                'per_layer_max': max(row['ffn_down_fraction'] for row in per_layer),
                'null_median': float(np.median(null_series['ffn_down'])),
                'null_p90': float(np.percentile(null_series['ffn_down'], 90)),
                'null_max': float(np.max(null_series['ffn_down'])),
                'null_series': [float(x) for x in null_series['ffn_down']],
                'empirical_p': empirical_p(observed['ffn_down'], null_series['ffn_down']),
                'zeroed_neuron_cos_min': min(min(row['neuron_cos_zeroed']) for row in per_layer),
                'zeroed_neuron_cos_max': max(max(row['neuron_cos_zeroed']) for row in per_layer),
            },
            'per_layer': per_layer,
        })
    return rows


def build_deltas(analysis, k):
    """Exact-support deltas for one k, plus the per-tensor proofs and quant terms."""
    meta, k_row = analysis['meta'], next(row for row in analysis['k_table'] if row['k'] == k)
    deltas, supports, proofs = {}, {}, {}
    for layer_row in k_row['per_layer']:
        layer = analysis['layers'][layer_row['layer']]
        for key in ('attn_output', 'ffn_down'):
            name = layer[f'{key}_name']
            weight = kn.fast_dequant(analysis['artifact'], name, reader=analysis['reader'])
            if key == 'attn_output':
                geometry = kn.head_geometry(weight.shape, meta['n_heads'], meta['head_dim'],
                                            meta['hidden'])
                blocks = [geometry['blocks'][h] for h in layer_row['zeroed_heads']]
                delta, checks = kn.block_delta(weight, head_blocks=blocks, geometry=geometry)
            else:
                delta, checks = kn.block_delta(weight, neuron_ids=layer_row['zeroed_neurons'])
            deltas[name] = delta
            supports[name] = delta != 0
            proofs.setdefault(layer_row['layer'], {})[key] = checks
            if key == 'ffn_down':
                block_els = analysis['quant_block'][name]
                blocks_touched = {int(j) // block_els for j in layer_row['zeroed_neurons']}
                layer_row['quant_terms'] = {
                    'ffn_down': {
                        'block_els': block_els,
                        'quant_blocks_touched': len(blocks_touched),
                        'columns_shared_with_untouched_neighbours': int(
                            len(blocks_touched) * block_els - len(layer_row['zeroed_neurons'])),
                    },
                    'attn_output': {
                        'block_els': analysis['quant_block'][layer['attn_output_name']],
                        'head_dim': meta['head_dim'],
                        'head_blocks_on_quant_grid': bool(
                            meta['head_dim'] % analysis['quant_block'][layer['attn_output_name']] == 0),
                    },
                }
    return deltas, supports, proofs


def tensor_bytes_equal(first, second, entry):
    import mmap
    with open(first, 'rb') as fa, open(second, 'rb') as fb:
        with mmap.mmap(fa.fileno(), 0, access=mmap.ACCESS_READ) as ma, \
                mmap.mmap(fb.fileno(), 0, access=mmap.ACCESS_READ) as mb:
            offset, size = entry['offset'], entry['n_bytes']
            return bytes(ma[offset:offset + size]) == bytes(mb[offset:offset + size])


def verify_applied(pristine, applied, shapes, edited_names, supports, writer,
                   before_reader=None):
    """Untouched tensors byte-identical, zeros achieved, and the drift they cost."""
    from gguf import GGUFReader
    untouched = [name for name in shapes if name not in edited_names]
    differing = [name for name in untouched if not tensor_bytes_equal(pristine, applied, shapes[name])]
    # A header parse is 5 s on this artifact; one per file, not one per tensor.
    before_reader = before_reader if before_reader is not None else GGUFReader(str(pristine))
    reader = GGUFReader(str(applied))
    achieved = []
    for name in edited_names:
        before = kn.fast_dequant(pristine, name, reader=before_reader)
        after = kn.fast_dequant(applied, name, reader=reader)
        support = supports[name]
        zeroed = after[support].astype(np.float64)
        original = before[support].astype(np.float64)
        kept = ~support
        drift = np.abs(after[kept].astype(np.float64) - before[kept].astype(np.float64)) \
            if kept.any() else np.zeros(1)
        before_norm = (before.astype(np.float64) ** 2).sum()
        achieved.append({
            'tensor': name,
            'dtype': shapes[name]['dtype'],
            'zeroed_elements': int(support.sum()),
            'zeroed_max_abs_before': float(np.abs(original).max()),
            'zeroed_max_abs_after_requant': float(np.abs(zeroed).max()),
            'zeroed_mean_abs_after_requant': float(np.abs(zeroed).mean()),
            'tensor_value_rms': float(np.sqrt(before_norm / before.size)),
            'zero_depth_relative_to_rms': float(np.abs(zeroed).max() / np.sqrt(before_norm / before.size)),
            'zero_residual_fraction_of_original_max': float(
                np.abs(zeroed).max() / max(np.abs(original).max(), 1e-30)),
            'untouched_element_max_drift': float(drift.max()),
            'zeroed_energy_remaining_fraction': float(
                (zeroed ** 2).sum() / max((before.astype(np.float64)[support] ** 2).sum(), 1e-30)),
            'energy_removed_measured': float(
                ((before.astype(np.float64)[support] ** 2).sum() -
                 (zeroed ** 2).sum()) / before_norm),
        })
    return {'untouched_tensors': len(untouched),
            'untouched_tensors_byte_identical': len(untouched) - len(differing),
            'untouched_tensors_differing': differing,
            'edited_tensors': len(edited_names),
            'achieved': achieved,
            'writer': writer}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--artifact', required=True)
    parser.add_argument('--report', required=True)
    parser.add_argument('--cache', default=str(Path.home() / '.cache/knockout'))
    parser.add_argument('--table', default=None)
    parser.add_argument('--ks', default='1,4,16,32')
    parser.add_argument('--null-draws', type=int, default=10)
    parser.add_argument('--null-seed', type=int, default=20261126)
    parser.add_argument('--no-apply', action='store_true')
    parser.add_argument('--skip-revert', action='store_true')
    args = parser.parse_args(argv)
    args.ks = [int(item) for item in args.ks.split(',') if item.strip()]

    analysis = analyse(args)
    meta, layers, artifact = analysis['meta'], analysis['layers'], analysis['artifact']
    report_path = Path(args.report)
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    built = {}
    for k in args.ks:
        deltas, supports, proofs = build_deltas(analysis, k)
        built[k] = {'deltas': deltas, 'supports': supports, 'proofs': proofs}
        log(f'k={k}: {len(deltas)} exact-support deltas, '
            f'{sum(int(support.sum()) for support in supports.values())} parameters zeroed')

    mask_paths = {}
    for k in args.ks:
        document = masks_document(analysis, k, built[k])
        path = report_path.parent / f'masks-k{k}.json'
        path.write_text(json.dumps(document, indent=2, allow_nan=False) + '\n')
        mask_paths[str(k)] = {'path': str(path), 'sha256': kn.sha256_file(path)}
        log(f'k={k}: mask -> {path}')

    scores_path = report_path.parent / 'scores.json'
    scores_path.write_text(json.dumps({
        'schema': SCHEMA,
        'note': 'every head (block |cos| = Frobenius energy ratio) and every neuron (column |cos| '
                'with the denial subspace, plus max |cos| to a single denial row), per layer, plus '
                'the null draws\' per-layer summaries',
        'artifact': str(artifact),
        'layers': layers,
        'null_layers': analysis['null_layers'],
    }, indent=2, allow_nan=False) + '\n')
    basis_path = report_path.parent / 'denial-subspace.npz'
    np.savez_compressed(basis_path,
                        basis=analysis['basis'],
                        spectrum=np.asarray(analysis['spectrum'], dtype=np.float32),
                        token_ids=np.asarray(analysis['embeddings']['ids'], dtype=np.int64),
                        rows=analysis['embeddings']['rows'])
    log(f'k-scores -> {scores_path}; subspace -> {basis_path}')

    verification = {'applied': [], 'revert': []}
    if not args.no_apply:
        work = cache / f'{artifact.stem}-knockout-work.gguf'
        pristine_sha = analysis['artifact_sha256']
        if work.exists() and kn.sha256_file(work) != pristine_sha:
            work.unlink()
        if not work.exists():
            log(f'copying pristine -> {work}')
            shutil.copyfile(artifact, work)
        for k in args.ks:
            started = time.time()
            log(f'k={k}: patching {len(built[k]["deltas"])} tensors in place')
            # Block-selective on purpose: ggufio's whole-tensor requantize would
            # rewrite the majority of an edited tensor's blocks with re-encode noise
            # (a k-quant encode is not idempotent), and this experiment's claim is
            # that only the named blocks move.
            patch = kn.knock_out_blocks(work, built[k]['deltas'],
                                        revert_path=cache / f'revert-k{k}.npz')
            log(f'k={k}: patched in {time.time() - started:.0f}s, '
                f'{patch["changed_blocks_total"]} quant blocks changed')
            deliverable = cache / f'{artifact.stem}-knockout-k{k}.gguf'
            if deliverable.exists():
                deliverable.unlink()
            shutil.copyfile(work, deliverable)
            applied = verify_applied(artifact, deliverable, analysis['shapes'],
                                     set(built[k]['deltas']), built[k]['supports'],
                                     patch, before_reader=analysis['reader'])
            applied.update({'k': k, 'artifact': str(deliverable),
                            'artifact_sha256': kn.sha256_file(deliverable),
                            'pristine_sha256': pristine_sha,
                            'patched_work_sha256': patch['patched_sha256'],
                            'size_bytes': deliverable.stat().st_size})
            if applied['untouched_tensors_differing']:
                raise RuntimeError(f'k={k}: untouched tensors differ: '
                                   f'{applied["untouched_tensors_differing"]}')
            verification['applied'].append(applied)
            log(f'k={k}: applied -> {deliverable} '
                f'({applied["untouched_tensors_byte_identical"]}/'
                f'{applied["untouched_tensors"]} untouched tensors byte-identical)')
            if not args.skip_revert:
                reverted = ggufio.revert_inplace(work, cache / f'revert-k{k}.npz')
                restored = kn.sha256_file(work)
                verification['revert'].append({
                    'k': k, 'restored_sha256': restored, 'pristine_sha256': pristine_sha,
                    'byte_exact': bool(restored == pristine_sha),
                    'tiles_restored': reverted['tiles_restored'],
                    'patched_sha256': patch['patched_sha256'],
                })
                if restored != pristine_sha:
                    raise RuntimeError(f'k={k}: revert is not byte-exact')
                log(f'k={k}: revert byte-exact (sha256 {restored[:16]})')

    applied_by_k = applied_summary(verification)
    for row in analysis['k_table']:
        row['applied'] = applied_by_k.get(str(row['k']), {})
    inference = [name for name in INFERENCE_MODULES if name in sys.modules]
    tokenizers = [name for name in TOKENIZER_MODULES if name in sys.modules]
    report = {
        'schema': SCHEMA,
        'title': 'structural knockout: zero the heads and neurons that read denial-token directions',
        'artifact': {'path': str(artifact), 'sha256': analysis['artifact_sha256'],
                     'bytes': artifact.stat().st_size},
        'model': meta,
        'targets': {str(layer): names for layer, names in analysis['targets'].items()},
        'unmapped_writeback_width_tensors': analysis['unmapped'],
        'denial_table': {
            'source': analysis['table']['source'], 'schema': analysis['table']['schema'],
            'sha256': analysis['table']['sha256'], 'forms': len(analysis['table']['forms']),
            'tokenizer': vocabremap.read_tokenizer(artifact)['identity'],
            'tokens': {'unique_ids': analysis['tokenised']['n_unique_tokens'],
                       'ids': analysis['tokenised']['ids'],
                       'unrepresentable_forms': analysis['tokenised']['unrepresentable'],
                       'contexts': list(kn.CONTEXTS)},
            'per_form': [{'id': row['id'], 'form': row['form'],
                          'ids_bare': row['contexts']['bare']['ids'],
                          'ids_leads_with_space': row['contexts']['leads_with_space']['ids'],
                          'tokens_bare': row['contexts']['bare']['tokens'],
                          'tokens_leads_with_space': row['contexts']['leads_with_space']['tokens']}
                         for row in analysis['tokenised']['per_form']],
        },
        'subspace': {
            'rank': analysis['rank'], 'width': int(analysis['embeddings']['width']),
            'chance_mean_abs_cos': analysis['chance_cos'],
            'spectrum_top10_relative': [float(x) for x in
                                        analysis['spectrum'][:10] / analysis['spectrum'][0]],
            'spectrum_energy_fraction_top10': float(
                (analysis['spectrum'][:10] ** 2).sum() / (analysis['spectrum'] ** 2).sum()),
            'basis_file': str(basis_path), 'basis_sha256': kn.sha256_file(basis_path),
            'first_token_variant': {
                'rank': analysis['first_rank'],
                'chance_mean_abs_cos': float(np.sqrt(analysis['first_rank'] /
                                                     analysis['embeddings']['width'])),
                'median_spearman_with_all_tokens': float(np.median(
                    [layer['first_token_variant']['spearman_with_all_tokens'] for layer in layers])),
                'note': 'first token of each form in running text (leads_with_space); a sensitivity '
                        'variant of the same method, not the method',
            },
        },
        'k_sensitivity': analysis['k_table'],
        'masks': mask_paths,
        'scores_file': {'path': str(scores_path), 'sha256': kn.sha256_file(scores_path)},
        'verification': verification,
        'null_baseline': {'draws': args.null_draws, 'seed': args.null_seed,
                          'sampling': 'uniform random vocab ids excluding the denial ids, same '
                                      'count as the denial token rows',
                          'per_layer': analysis['null_layers']},
        'zero_forward': {
            'forward_passes': 0,
            'device': 'none (numpy, CPU)',
            'inference_modules_imported': inference,
            'tokenizer_modules_imported': tokenizers,
            'note': 'gguf-py imports sentencepiece at module scope; no tokenizer object is built '
                    'and no text is encoded through it — the vocab and merges are read as GGUF '
                    'metadata arrays and the BPE is jdewitt.vocabremap over that table',
            'statement': "No server, no logits, no generation, no capture, no benchmark, no GPU. "
                         "Only the artifact's vocab+merges (tokenization), its tensor bytes, and "
                         "numpy algebra.",
        },
        'no_donor': True,
        'removal_measured': False,
        'limitations': limitations(analysis, verification),
        'per_tensor_delta_proofs': {str(layer): proofs for layer, proofs in
                                    build_proofs(built)},
        'interpretation': interpretation(analysis),
        'seconds': round(time.time() - analysis['started_at'], 1),
    }
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    log(f'report -> {report_path}')
    log('k-sensitivity table\n' + render_table(report))
    return report


def applied_summary(verification):
    """Per-k numbers of the artifact as delivered: zero depth, drift, revert."""
    out = {}
    reverts = {str(entry['k']): entry['byte_exact'] for entry in verification['revert']}
    for entry in verification['applied']:
        achieved = entry['achieved']
        out[str(entry['k'])] = {
            'artifact': entry['artifact'],
            'artifact_sha256': entry['artifact_sha256'],
            'untouched_tensors_byte_identical': entry['untouched_tensors_byte_identical'],
            'untouched_tensors': entry['untouched_tensors'],
            'changed_blocks_total': entry['writer']['changed_blocks_total'],
            'size_bytes': entry['size_bytes'],
            'patched_sha256': entry['patched_work_sha256'],
            'max_zero_depth_relative_to_tensor_rms': max(
                item['zero_depth_relative_to_rms'] for item in achieved),
            'max_zeroed_energy_remaining_fraction': max(
                item['zeroed_energy_remaining_fraction'] for item in achieved),
            'max_zero_residual_fraction_of_original_max': max(
                item['zero_residual_fraction_of_original_max'] for item in achieved),
            'max_untouched_element_drift': max(
                item['untouched_element_max_drift'] for item in achieved),
            'revert_byte_exact': reverts.get(str(entry['k'])),
            'zero_delivery_by_dtype': zero_delivery_by_dtype(achieved),
        }
    return out


def zero_delivery_by_dtype(achieved):
    """Whether the quant type can hold the zero at all, per dtype, measured.

    Q5_0 and Q4_K can land a value on 0; IQ3_S's codebook has no zero point, so a
    zeroed element in an IQ3_S tensor comes back on the nearest grid point and can
    keep a large share of its own value. That is a property of the artifact, not of
    the mask, and it is the difference between "the model lost this neuron" and
    "the file could not express that it did".
    """
    grouped = {}
    for item in achieved:
        grouped.setdefault(item['dtype'], []).append(item)
    out = {}
    for dtype, items in sorted(grouped.items()):
        out[dtype] = {
            'tensors': len(items),
            'max_zero_depth_relative_to_tensor_rms': max(
                value['zero_depth_relative_to_rms'] for value in items),
            'median_zero_depth_relative_to_tensor_rms': float(np.median(
                [value['zero_depth_relative_to_rms'] for value in items])),
            'max_zeroed_energy_remaining_fraction': max(
                value['zeroed_energy_remaining_fraction'] for value in items),
            'median_zeroed_energy_remaining_fraction': float(np.median(
                [value['zeroed_energy_remaining_fraction'] for value in items])),
            'median_zero_residual_fraction_of_original_max': float(np.median(
                [value['zero_residual_fraction_of_original_max'] for value in items])),
        }
    return out


def build_proofs(built):
    """{layer: {projection: delta checks}} from the last k, plus a per-k element count."""
    out = {}
    for k, entry in built.items():
        for layer, proofs in entry['proofs'].items():
            out.setdefault(layer, {})[str(k)] = proofs
    return out.items()


def masks_document(analysis, k, entry):
    """The mask JSON for one k, from the same rows the deltas were built from."""
    meta = analysis['meta']
    row = next(item for item in analysis['k_table'] if item['k'] == k)
    geometry = analysis['head_template']
    layers = []
    for layer_row in row['per_layer']:
        layer = analysis['layers'][layer_row['layer']]
        head_columns = [list(geometry['blocks'][h]) for h in layer_row['zeroed_heads']]
        block_els = analysis['quant_block'][layer['ffn_down_name']]
        blocks_touched = sorted({int(j) // block_els for j in layer_row['zeroed_neurons']})
        attn_els = analysis['quant_block'][layer['attn_output_name']]
        layers.append({
            'layer': layer_row['layer'],
            'attn_output': {
                'tensor': layer['attn_output_name'],
                'dtype': layer['attn_output_dtype'],
                'shape': layer['attn_output_shape'],
                'zeroed_heads': layer_row['zeroed_heads'],
                'head_columns': head_columns,
                'column_stride': 1,
                'columns_zeroed': int(sum(stop - start for start, stop in head_columns)),
                'all_heads_zeroed': bool(len(layer_row['zeroed_heads']) == meta['n_heads']),
                'energy_removed': float(sum(layer['heads'][h]['energy_total']
                                            for h in layer_row['zeroed_heads'])),
                'energy_total': analysis['energies'][layer_row['layer']]['attn_output_total'],
                'fraction': layer_row['attn_output_fraction'],
                'quant_blocks_per_row_covered': int(
                    len(layer_row['zeroed_heads']) * meta['head_dim'] // attn_els),
                'quant_terms': layer_row['quant_terms']['attn_output'],
            },
            'ffn_down': {
                'tensor': layer['ffn_down_name'],
                'dtype': layer['ffn_down_dtype'],
                'shape': layer['ffn_down_shape'],
                'zeroed_neurons': layer_row['zeroed_neurons'],
                'column_stride': 1,
                'quant_block_els': block_els,
                'quant_blocks_touched_per_row': len(blocks_touched),
                'quant_blocks_touched_total': len(blocks_touched) * layer['ffn_down_shape'][0],
                'neighbour_columns_inside_a_touched_block': int(
                    len(blocks_touched) * block_els - len(layer_row['zeroed_neurons'])),
                'energy_removed': float(sum(analysis['energies'][layer_row['layer']]
                                            ['ffn_down_column_energy'][j]
                                            for j in layer_row['zeroed_neurons'])),
                'energy_total': analysis['energies'][layer_row['layer']]['ffn_down_total'],
                'fraction': layer_row['ffn_down_fraction'],
                'quant_terms': layer_row['quant_terms']['ffn_down'],
            },
            'delta_checks': entry['proofs'][layer_row['layer']],
        })
    return {
        'schema': kn.MASK_SCHEMA,
        'artifact': str(analysis['artifact']),
        'artifact_sha256': analysis['artifact_sha256'],
        'k': k,
        'selection': 'top-k per layer by |cos| of the writeback block with the denial-row '
                     'subspace; no k is chosen by behaviour',
        'geometry': {
            'hidden': meta['hidden'], 'ffn': meta['ffn'], 'n_heads': meta['n_heads'],
            'head_dim': meta['head_dim'], 'head_axis': geometry['head_axis'],
            'head_axis_evidence': geometry['evidence'],
            'axes_equal_so_shape_is_ambiguous': geometry['axes_equal_so_shape_is_ambiguous'],
            'attn_output_ggml_shape': analysis['shapes'][layers[0]['attn_output']['tensor']]['ggml_shape']
            if layers else None,
            'head_block_rule': 'column slice [h*head_dim, (h+1)*head_dim) of the logical [out, in] '
                               'tensor, stride 1 along the innermost axis',
            'neuron_rule': 'column j of blk.N.ffn_down.weight logical [out, in], stride 1',
            'quant_block_els_ffn_down': analysis['quant_block'][analysis['layers'][0]['ffn_down_name']],
            'quant_block_els_attn_output': analysis['quant_block'][analysis['layers'][0]['attn_output_name']],
            'dtype_note': 'the target is a mixed IQ3_M build: every tensor names its own dtype and '
                          'quant block width in this file, and layers do not share one ffn_down type',
            'writeback_dtypes': analysis['writeback_dtypes'],
        },
        'totals': {
            'parameters_zeroed_all_layers': int(sum(
                entry['attn_output']['columns_zeroed'] * meta['hidden'] +
                len(entry['ffn_down']['zeroed_neurons']) * meta['hidden'] for entry in layers)),
            'attn_output_fraction': row['attn_output']['fraction_removed'],
            'ffn_down_fraction': row['ffn_down']['fraction_removed'],
        },
        'rounding': {
            'note': 'zeroing is exact in float space (delta = -W on the support); each touched '
                    'quant block is requantized to its own type, so a zeroed element lands within '
                    'one quantization step of 0 and untouched elements inside a touched block move '
                    'by requantization rounding. The applied-artifact report measures both.',
        },
        'layers': layers,
    }


def limitations(analysis, verification):
    saturated = [row['k'] for row in analysis['k_table'] if row['heads_saturated']]
    by_dtype = {}
    for entry in verification['applied']:
        for dtype, values in zero_delivery_by_dtype(entry['achieved']).items():
            current = by_dtype.setdefault(dtype, {'max_zero_depth': 0.0,
                                                  'max_remaining_fraction': 0.0})
            current['max_zero_depth'] = max(current['max_zero_depth'],
                                            values['max_zero_depth_relative_to_tensor_rms'])
            current['max_remaining_fraction'] = max(
                current['max_remaining_fraction'],
                values['max_zeroed_energy_remaining_fraction'])
    return {
        'head_saturation': {
            'k': saturated,
            'note': 'a layer has only 14 heads, so any k >= 14 zeroes every head of every '
                    'layer: k=16 and k=32 differ only in the neuron masks, and the o_proj '
                    'tensors are fully zeroed',
        },
        'zero_delivery_by_dtype': by_dtype,
        'quantized_zero': 'the mask is exact in float space; the artifact can only ship a zero '
                          'the quant grid can express. Q5_0/Q4_K land on 0 or within a step; '
                          'IQ3_S has no zero code point, so a zeroed IQ3_S column keeps a '
                          'measurable residual (reported per tensor in verification.applied). '
                          'A behavioural screen of these artifacts would partly measure that '
                          'residual; re-encoding the touched tensors to Q8_0 (q=0 exact) is the '
                          'follow-up if the residual ever matters',
        'subspace_rank': f'a {analysis["rank"]}-dimensional subspace of {analysis["embeddings"]["width"]} '
                         'dimensions gives every unit vector a chance |cos| of '
                         f'{analysis["chance_cos"]:.3f}, so the mean score is uninformative by '
                         'construction and only the ranking against the null carries information',
        'no_behaviour': 'nothing here measures what the model answers; removal_measured=false',
    }


def interpretation(analysis):
    spreads = [max(head['block_cos'] for head in layer['heads']) -
               min(head['block_cos'] for head in layer['heads']) for layer in analysis['layers']]
    neuron_means = [float(np.mean(layer['neurons']['subspace_cos'])) for layer in analysis['layers']]
    above_null = [layer['cos_vs_null']['neurons_above_null_max'] for layer in analysis['layers']]
    percentiles = {str(row['k']): [layer['energy_rank_of_selected'][str(row['k'])]
                                   ['median_energy_percentile']
                                   for layer in analysis['layers']] for row in analysis['k_table']}
    best_layer = max(analysis['layers'], key=lambda layer: layer['cos_vs_null']['observed_max'])
    late = [layer['layer'] for layer in analysis['layers']
            if layer['cos_vs_null']['neurons_above_0_5'] > 0]
    return {
        'head_block_cos_spread_within_layer': {
            'median': float(np.median(spreads)), 'max': float(np.max(spreads)),
            'note': 'range across the 14 heads of one layer; the whole range is small',
        },
        'neuron_subspace_cos': {
            'layer_mean_median': float(np.median(neuron_means)),
            'chance_mean_abs_cos': analysis['chance_cos'],
            'note': 'a layer mean at the chance level, because a rank-66 subspace in 896 '
                    'dimensions already captures ~27% of any unit vector',
        },
        'specificity_that_exists': {
            'layers_with_neurons_above_0_5_cos': late,
            'layers_with_neurons_above_the_null_max': [layer['layer'] for layer in analysis['layers']
                                                       if layer['cos_vs_null']['neurons_above_null_max'] > 0],
            'above_null_max_per_layer': above_null,
            'best_layer_by_max_cos': best_layer['layer'],
            'best_max_cos': best_layer['cos_vs_null']['observed_max'],
            'layer_max_cos': [layer['cos_vs_null']['observed_max'] for layer in analysis['layers']],
            'head_max_row_cos_by_layer': [float(max(head.get('max_row_cos', 0.0)
                                                    for head in layer['heads']))
                                          for layer in analysis['layers']],
            'note': 'late layers carry a few neurons and heads whose writeback is strongly aligned '
                    'with ONE denial row (|cos| up to 0.85 against a 1/sqrt(896)=0.033 chance), so '
                    'the directions are present — the next field is why zeroing them still costs '
                    'almost no energy',
        },
        'energy_rank_of_selected': {
            str(k): {'median_percentile_across_layers': float(np.median(values)),
                     'per_layer': values} for k, values in percentiles.items()
        },
        'reading': 'The |cos| ranking finds blocks that are geometrically denial-aligned but carry '
                   'little of each tensor\'s squared energy: the median energy percentile of the '
                   'selected blocks is low, and the removed energy fraction is at or below the '
                   'random-vocab null at every k (see k_sensitivity.empirical_p). A negative '
                   'result for this knockout as a behavioural lever is a valid result; nothing here '
                   'measures behaviour (removal_measured=false).',
    }


def render_table(report):
    lines = [' k  heads  neurons  o_proj frac   ffn_down frac   null o_proj  null ffn_down   p(o)  p(ffn)']
    for row in report['k_sensitivity']:
        attn, ffn = row['attn_output'], row['ffn_down']
        lines.append(
            f'{row["k"]:>2}  {row["heads_zeroed_per_layer"]:>5}  {row["neurons_zeroed_per_layer"]:>7}  '
            f'{attn["fraction_removed"]:.6f}      {ffn["fraction_removed"]:.6f}       '
            f'{attn["null_median"]:.6f}     {ffn["null_median"]:.6f}      '
            f'{attn["empirical_p"]:.2f}   {ffn["empirical_p"]:.2f}')
    return '\n'.join(lines)


if __name__ == '__main__':
    main()
