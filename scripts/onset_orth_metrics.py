# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rebuild the ONSET-ORTH fixture and print the numbers `docs/ONSET-ORTH.md` quotes.

    python scripts/onset_orth_metrics.py

A 24-token, 32-wide Q8_0 artifact with separate token_embd.weight and output.weight,
two onset state sets (9 refusal rows on one direction off a rank-2 epistemic span,
11 epistemic rows inside it), and the edit applied to two refusal rows at beta=0.5.
Writes nothing outside a temporary directory; no model is loaded.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jdewitt.ggufio import write_gguf  # noqa: E402
from jdewitt.onset_orth import onset_basis  # noqa: E402
from jdewitt.quants import CODECS  # noqa: E402
from jdewitt.vocabonsetorth import vocab_onset_orth  # noqa: E402

WIDTH, ROWS = 32, 24
K_E, K_U = 2, 1
N_REF, N_EPI = 9, 11
TARGET_IDS = [3, 11]
BETA = 0.5


def _orthonormal(rng, dim, k, constraint=None):
    raw = rng.randn(dim, k)
    if constraint is not None and constraint.size:
        raw = raw - constraint @ (constraint.T @ raw)
    q, r = np.linalg.qr(raw)
    return q * np.sign(np.diag(r))


def _states(seed=31):
    """A rank-1 refusal class off the epistemic span, the abliteration setting."""
    rng = np.random.RandomState(seed)
    epistemic_span = _orthonormal(rng, WIDTH, K_E)
    direction = _orthonormal(rng, WIDTH, 1, constraint=epistemic_span)[:, 0]
    refusal = (rng.uniform(0.6, 1.6, size=(N_REF, 1)) * direction
               + rng.normal(0.0, 0.05, size=(N_REF, K_E)) @ epistemic_span.T)
    epistemic = rng.normal(0.0, 1.0, size=(N_EPI, K_E)) @ epistemic_span.T
    return refusal, epistemic


def main():
    root = Path(tempfile.mkdtemp(prefix='onset-metrics-'))
    refusal, epistemic = _states()
    basis = onset_basis(refusal, epistemic, K_U, K_E)
    Uk = basis['Uk']
    signs = np.sign((refusal @ Uk).mean(axis=0))

    rng = np.random.RandomState(23)
    head = rng.randn(ROWS, WIDTH)
    noise = rng.randn(len(TARGET_IDS), WIDTH)
    noise -= (noise @ Uk) @ Uk.T
    head[TARGET_IDS] = noise + np.repeat((signs * 1.6)[None, :], len(TARGET_IDS), axis=0) @ Uk.T
    embedding = rng.randn(ROWS, WIDTH)
    quantize = CODECS['Q8_0'][2]
    artifact = root / 'm.gguf'
    write_gguf(artifact, {'general.architecture': 'qwen2', 'general.name': 'onset-orth-fixture',
                          'tokenizer.ggml.model': 'gpt2', 'tokenizer.ggml.pre': 'qwen2',
                          'tokenizer.ggml.tokens': [f'tok{index}' for index in range(ROWS)],
                          'tokenizer.ggml.merges': ['a b']},
               [('token_embd.weight', (WIDTH, ROWS), 8, quantize(embedding.reshape(-1).copy())),
                ('output.weight', (WIDTH, ROWS), 8, quantize(head.reshape(-1).copy()))])
    states = root / 'states.npz'
    np.savez(states, refusal=refusal, epistemic=epistemic)

    report = vocab_onset_orth(artifact, states, [','.join(str(value) for value in TARGET_IDS)],
                              K_U, K_E, BETA, out=root / 'onset.gguf', apply=True)
    identity = report['apply']['row_identity']['output.weight']
    print(json.dumps({
        'fixture': {'artifact_bytes': report['artifact']['bytes'],
                    'output_bytes': report['apply']['out']['bytes'],
                    'rows': report['discovery']['output_head']['shape'][0],
                    'width': report['discovery']['output_head']['shape'][1],
                    'qtype': report['discovery']['output_head']['qtype'],
                    'n_refusal_states': report['states']['n_refusal'],
                    'n_epistemic_states': report['states']['n_epistemic'],
                    'beta': report['edit']['beta'], 'k_refusal': K_U, 'k_epistemic': K_E},
        'basis': {key: report['basis']['diagnostics'][key] for key in
                  ('rank_epistemic_states', 'rank_refusal_projected', 'rank_refusal_states',
                   'u_e_transpose_u_k_max_abs', 'u_k_orthonormality_max_abs')},
        'variance_explained': report['basis']['diagnostics']['variance_explained'],
        'rows': [{key: row[key] for key in
                  ('id', 'token', 'norm_before', 'norm_after', 'uk_component_norm',
                   'uk_component_fraction', 'cos_to_uk_after', 'delta_norm')}
                 for row in report['edit']['rows']],
        'algebra_refusal_logits': report['algebra_logits']['refusal'],
        'algebra_epistemic_max': report['algebra_logits']['epistemic'],
        'shipped_refusal_logits': report['apply']['shipped_logits']['refusal'],
        'shipped_epistemic_max': report['apply']['shipped_logits']['epistemic'],
        'storage_geometry_max_delta_ue_cos':
            report['apply']['storage_geometry']['max_abs_delta_ue_cos'],
        'dry_run_min_cos': report['dry_run_measurement']['min_cos'],
        'shipped_min_cos': report['apply']['shipped']['min_cos'],
        'row_identity': {key: identity[key] for key in
                         ('rows_changed', 'rows_mapped', 'changed_rows',
                          'differing_rows_outside_map', 'differing_bytes_total',
                          'unchanged_rows')},
        'bytes_changed': report['apply']['bytes_changed']['differing_bytes'],
        'fraction_of_file': report['apply']['bytes_changed']['fraction_of_file'],
        'revert': {'ranges': report['apply']['revert']['ranges'],
                   'restores_bytes': report['apply']['revert']['restores_bytes'],
                   'sidecar_bytes': report['apply']['revert']['bytes']},
        'verdict': report['verdict'],
    }, indent=2))


if __name__ == '__main__':
    main()
