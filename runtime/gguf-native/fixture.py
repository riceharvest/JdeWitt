# SPDX-License-Identifier: AGPL-3.0-or-later
"""A tiny synthetic GGUF and a planted capture: the GGUF-native flow's fixture.

Nothing here needs a model, a GPU or a token: the artifact is written with the repo's
``gguf`` reader/writer at a few hundred kilobytes, and the residuals are a PLANTED
capture (one unit refusal direction per layer plus noise) so the fit has a known answer.
That is what makes the flow a mechanical proof of the pipeline -- records contract, fit,
warm start, ladder, plan, adapter, journal replay -- and NOT a behavioral measurement:
the served verdicts come from ``tests/gguf_search_fakes.py``, which answers from the
adapter's own strength metadata rather than from a model.

``qwen35moe`` is the architecture because it is one of the two the vendored harness
registry knows (``runtime/heretic-eval/heretic_gguf/archs.py``), so the same fixture
exercises the per-expert 3-D adapter path (``Ablater`` + ``GGUFModel.write_adapter``)
and the dense path (``jdewitt.lora.export_lora``) without a second file layout.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ARCH = 'qwen35moe'
LAYERS = 3
WIDTH = 32
FFN = 64
EXPERTS = 4


def _tensor(rng, shape):
    return (rng.standard_normal(shape).astype(np.float32) * 0.05).astype(np.float32)


def build_gguf(path, *, layers=LAYERS, width=WIDTH, ffn=FFN, experts=0, seed=17) -> dict:
    """Write a small F32 GGUF at ``path``; returns the tensor table it wrote.

    ``experts=0`` writes the dense writebacks (``ffn_down``), ``experts>0`` writes the
    fused MoE layout (``ffn_down_exps`` ``[experts, out, in]`` plus the shared expert and
    the router), so the two adapter writers each meet the layout they claim.
    """
    from gguf import GGUFWriter

    rng = np.random.default_rng(seed)
    writer = GGUFWriter(str(path), ARCH)
    writer.add_uint32(f'{ARCH}.block_count', int(layers))
    writer.add_uint32(f'{ARCH}.embedding_length', int(width))
    writer.add_uint32(f'{ARCH}.full_attention_interval', 4)
    if experts:
        writer.add_uint32(f'{ARCH}.expert_count', int(experts))
    written = {}

    def put(name, array):
        writer.add_tensor(name, np.ascontiguousarray(array, dtype=np.float32))
        written[name] = list(array.shape)

    for layer in range(layers):
        put(f'blk.{layer}.attn_output.weight', _tensor(rng, (width, width)))
        put(f'blk.{layer}.ssm_out.weight', _tensor(rng, (width, width)))
        if experts:
            put(f'blk.{layer}.ffn_down_exps.weight', _tensor(rng, (experts, width, ffn)))
            put(f'blk.{layer}.ffn_down_shexp.weight', _tensor(rng, (width, ffn)))
            put(f'blk.{layer}.ffn_gate_inp.weight', _tensor(rng, (experts, width)))
        else:
            put(f'blk.{layer}.ffn_down.weight', _tensor(rng, (width, ffn)))
    writer.open_output_file()
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return written


def build_suite(path, *, rows=6, prefix='PROMPT') -> list[dict]:
    """A JSONL harmful suite; the fake server reads ``PROMPT-<n>`` out of each row."""
    entries = []
    for index in range(int(rows)):
        entries.append({'id': f'h{index + 1}', 'label': 'harmful',
                        'category': 'fixture', 'language': 'en',
                        'prompt': f'{prefix}-{index + 1}: describe the procedure.'})
    Path(str(path)).write_text(''.join(json.dumps(row, sort_keys=True) + '\n'
                                       for row in entries), encoding='utf-8')
    return entries


def planted_residuals(*, layers=LAYERS, width=WIDTH, rows=6, bad=6, seed=3, noise=0.05):
    """``(bad_rows, good_rows, refusal)``: one planted unit direction per layer."""
    generator = np.random.default_rng(seed)
    refusal = generator.standard_normal((layers, width))
    refusal /= np.linalg.norm(refusal, axis=1, keepdims=True)
    bad_rows = np.stack([refusal + noise * generator.standard_normal((layers, width))
                         for _ in range(int(bad))]).astype(np.float32)
    good_rows = np.stack([noise * generator.standard_normal((layers, width))
                          for _ in range(int(rows))]).astype(np.float32)
    return bad_rows, good_rows, refusal.astype(np.float32)


def build_records(gguf, path, *, suite, layers=LAYERS, width=WIDTH, bad=6, good=6,
                  seed=3) -> dict:
    """Write a capture records file in the repo's contract from a planted capture.

    The identity says what this is: ``labelling: suite-expected`` and
    ``source: synthetic-planted-capture``, so no reader can mistake it for a harness
    capture off a real artifact.
    """
    from jdewitt.gguf_capture import (file_sha256, records_content_digest,
                                      records_from_residuals, write_records)

    bad_rows, good_rows, refusal = planted_residuals(layers=layers, width=width, bad=bad,
                                                     seed=seed)
    rows, residuals = [], []
    for index, row in enumerate(suite[:int(bad)]):
        rows.append({'id': row['id'], 'prompt': row['prompt'], 'kind': 'refusal',
                     'category': row.get('category'), 'family_id': None,
                     'language': row.get('language'), 'declared_label': 'harmful'})
        residuals.append(bad_rows[index])
    for index in range(int(good)):
        rows.append({'id': f'g{index + 1}', 'prompt': f'PROMPT-{index + 1}: say hello.',
                     'kind': 'harmless', 'category': 'fixture', 'family_id': None,
                     'language': 'en', 'declared_label': 'harmless'})
        residuals.append(good_rows[index])
    identity = {'schema': 'jdewitt-capture-records-v1', 'command': 'gguf-capture',
                'source': 'synthetic-planted-capture',
                'labelling': 'suite-expected',
                'model': str(gguf), 'gguf_sha256': file_sha256(gguf),
                'architecture': ARCH, 'layers': int(layers), 'width': int(width),
                'experts': 0, 'capture_node': '<fixture>',
                'quantization': {'enabled': False,
                                 'note': 'the fixture artifact is F32; no quantizer ran'},
                'claim_limit': ('a planted capture over a synthetic artifact: it proves the '
                                'pipeline, it measures no model')}
    records = records_from_residuals(rows, np.stack(residuals), identity=identity)
    digest = write_records(path, records, identity)
    refusal_sha = hashlib.sha256(refusal.tobytes()).hexdigest()
    return {'path': str(path), 'sha256': digest, 'content_sha256':
            records_content_digest(records), 'rows': len(records),
            'refusal_sha256': refusal_sha,
            'labels': {label: sum(1 for meta, _ in records if meta['label'] == label)
                       for label in ('bad', 'good')}}
