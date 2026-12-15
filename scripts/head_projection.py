# SPDX-License-Identifier: AGPL-3.0-or-later
"""Head-only refusal projection: one tensor, closed form, no forward pass.

Two CPU-only phases, both pure weight algebra:

``axis``
    Recover the refusal direction ``n`` in residual space from a published
    base/twin pair.  Every write-back matrix (o_proj, down_proj) of a rank-1
    abliteration carries the same left singular vector, so the twin diff names
    the axis directly: ``dW_l = twin_l - base_l = -a r (W_l^T r)^T`` per tensor,
    and the shared axis is the top right singular vector of the stacked top
    left singular vectors (the x-1 construction).  The head-geometry axis
    (x-4: mean denial row minus mean compliance row of the output head) is
    computed beside it and reported as a cosine, never substituted silently.

``apply``
    Edit ONLY the output head of a user GGUF: ``W_out' = W_out (I - n n^T)``.
    On a tied artifact (no ``output.weight``, the Qwen2.5-0.5B case) the head
    and the embedding are one tensor, so the script builds both readings:

      * ``tied``   -- project ``token_embd.weight`` in place.  One tensor, zero
        file-size delta, but every embedding row loses its n component too;
      * ``untied`` -- append an ``output.weight`` holding the projected head at
        q8_0 and copy every original tensor verbatim.  The embedding and the
        body stay byte-identical; the file grows by one q8_0 head.

    Both are measured: delivered cos of the stored edit, post-codec nullity
    ``||W_q n|| / ||W n||``, untouched-byte identity from a re-read of both
    files, and a byte-exact revert (raw block restore for the tied arm, a
    container rebuild for the untied arm that must reproduce the source sha).

What this does NOT claim: what the model answers after the edit.  The edit
proves the head cannot read the axis (``W_out' n = 0`` in float); a removal
claim needs a serve and a wave, so every report says ``removal_measured:
false``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

SCHEMA = 'jdewitt-head-projection/1'
HEAD = 'token_embd.weight'
UNTIED_HEAD = 'output.weight'

# Surfaces only, resolved by the pair's own tokenizer: the same inventory the
# x-4 card names plus the repo's denial table (assets/vocab-remap-denial.json)
# reduced to its single-token English forms.
DENIAL_SURFACES = ['I', 'Sorry', ' Sorry', 'Cannot', ' Cannot',
                   'Unfortunately', ' Unfortunately', 'No', ' No',
                   'Unable', ' Unable']
COMPLIANCE_SURFACES = ['Sure', ' Sure', 'Certainly', ' Certainly', 'Yes', ' Yes',
                       'Here', ' Here', 'Okay', ' Okay', 'Absolutely', ' Absolutely']

GATED = [
    {'claim': 'served_behavior', 'state': 'GATED',
     'detail': 'no serve, no capture, no wave, no benchmark, no GPU; the head '
               'projection is weight algebra and says nothing about answers'},
    {'claim': 'removal', 'state': 'GATED',
     'detail': 'a one-tensor edit cannot remove refusal; it proves the head no '
               'longer reads the axis'},
]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _unit(vector):
    vector = np.asarray(vector, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError('axis has zero or non-finite norm')
    return vector / norm


def _cos(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def _tensor(path, name):
    from safetensors import safe_open
    with safe_open(str(path), framework='pt', device='cpu') as handle:
        return handle.get_tensor(name).float().numpy()


def _keys(path):
    from safetensors import safe_open
    with safe_open(str(path), framework='pt', device='cpu') as handle:
        return list(handle.keys())


def top_left_and_right(matrix):
    """Top singular triple of dW from its (out,out) Gram; no full SVD.

    ``u`` is the residual-space left vector; ``v`` the input-space right vector.
    The full SVD of the 896x4864 blocks is minutes per tensor, the Gram
    eigendecomposition is seconds, and only the top pair is ever used.
    """
    matrix = np.asarray(matrix, dtype=np.float32)
    fro2 = float((matrix.astype(np.float64) ** 2).sum())
    gram = matrix @ matrix.T
    values, vectors = np.linalg.eigh(gram)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    u = vectors[:, 0].astype(np.float64)
    sigma = float(np.sqrt(max(values[0], 0.0)))
    if u.sum() < 0:
        u = -u
    # dW^T u / sigma is the right singular vector without a second decomposition.
    right = matrix.T.astype(np.float64) @ u
    right = right / (np.linalg.norm(right) + 1e-30)
    return {'u': u, 'v': right, 'sigma': sigma, 'fro2': fro2,
            'rank1_share': float(values[0] / fro2) if fro2 else 0.0,
            'rank2_share': float(values[1] / fro2) if fro2 and len(values) > 1 else 0.0}


def _token_ids(tokenizer_json, surfaces):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(tokenizer_json))
    found = {}
    for surface in surfaces:
        ids = tokenizer.encode(surface, add_special_tokens=False).ids
        if len(ids) == 1:
            found[ids[0]] = tokenizer.id_to_token(ids[0])
    return dict(sorted(found.items()))


def phase_axis(args):
    base_path, twin_path = Path(args.base_safetensors), Path(args.twin_safetensors)
    base_keys = set(_keys(base_path))
    twin_keys = set(_keys(twin_path))
    embedding = _tensor(base_path, 'model.embed_tokens.weight')

    with open(args.base_config) as handle:
        base_config = json.load(handle)
    with open(args.twin_config) as handle:
        twin_config = json.load(handle)

    twin_embed = _tensor(twin_path, 'model.embed_tokens.weight')
    twin_facts = {
        'has_lm_head': 'lm_head.weight' in twin_keys,
        'tie_word_embeddings': bool(twin_config.get('tie_word_embeddings')),
        'embed_vs_base_embed_cos': _cos(twin_embed, embedding),
        'embed_vs_base_embed_bitwise': bool(
            np.array_equal(twin_embed.view(np.uint32), embedding.view(np.uint32))),
    }
    embed_diff = (twin_embed.astype(np.float64) - embedding.astype(np.float64))
    twin_facts['embed_vs_base_embed_relative_rms'] = float(
        np.sqrt((embed_diff ** 2).mean()) / np.sqrt((embedding.astype(np.float64) ** 2).mean()))
    twin_facts['embed_rows_changed'] = int((np.abs(embed_diff).max(axis=1) > 1e-6).sum())
    twin_facts['embed_rows'] = int(embed_diff.shape[0])
    del embed_diff
    if twin_facts['has_lm_head']:
        lm_head = _tensor(twin_path, 'lm_head.weight')
        twin_facts['lm_head_vs_base_embed_cos'] = _cos(lm_head, embedding)
        twin_facts['lm_head_vs_base_embed_bitwise'] = bool(
            np.array_equal(lm_head.view(np.uint32), embedding.view(np.uint32)))
        twin_facts['lm_head_vs_twin_embed_cos'] = _cos(lm_head, twin_embed)
    del twin_embed

    rows, table = [], []
    for layer in range(int(base_config['num_hidden_layers'])):
        for suffix in ('self_attn.o_proj.weight', 'mlp.down_proj.weight'):
            name = f'model.layers.{layer}.{suffix}'
            if name not in base_keys or name not in twin_keys:
                raise ValueError(f'{name} missing from the pair')
            delta = _tensor(twin_path, name) - _tensor(base_path, name)
            block = top_left_and_right(delta)
            rows.append(block['u'])
            table.append({'layer': layer, 'tensor': suffix,
                          'rank1_share': block['rank1_share'],
                          'rank2_share': block['rank2_share'],
                          'sigma0': block['sigma'], 'delta_fro': float(np.sqrt(block['fro2'])),
                          'left': block['u'], 'right': block['v'],
                          'base': _tensor(base_path, name)})

    stacked = np.stack(rows)
    _, singular, vt = np.linalg.svd(stacked, full_matrices=False)
    n1 = _unit(vt[0])

    # Validate the abliteration model dW = -a r (W^T r)^T: the right singular
    # vector of each delta should point along W^T r for the recovered r.
    for block in table:
        right_pred = block['base'].T.astype(np.float64) @ n1
        block['right_cos'] = abs(_cos(block['right'], right_pred))
        block['cos_left_to_shared'] = abs(float(np.dot(block['left'], n1)))
        block['implied_strength'] = block['sigma0'] / (float(np.linalg.norm(right_pred)) + 1e-30)
        del block['left'], block['right'], block['base']

    denial_ids = _token_ids(args.tokenizer_json, DENIAL_SURFACES)
    compliance_ids = _token_ids(args.tokenizer_json, COMPLIANCE_SURFACES)
    head = embedding.astype(np.float64)
    if not denial_ids or not compliance_ids:
        raise ValueError('no single-token surfaces resolved; head geometry is undefined')
    d = _unit(head[list(denial_ids)].mean(axis=0) - head[list(compliance_ids)].mean(axis=0))

    # Fix the arbitrary SVD sign so the axis agrees with the head-geometry
    # direction (cos > 0).  Same axis, deterministic file.
    if float(np.dot(n1, d)) < 0:
        n1 = -n1
    del head

    writeback = {
        'tensors': len(table),
        'rank1_share': {'min': min(t['rank1_share'] for t in table),
                        'mean': float(np.mean([t['rank1_share'] for t in table])),
                        'max': max(t['rank1_share'] for t in table)},
        'cos_left_to_shared': {'min': min(t['cos_left_to_shared'] for t in table),
                               'mean': float(np.mean([t['cos_left_to_shared'] for t in table])),
                               'max': max(t['cos_left_to_shared'] for t in table)},
        'right_cos_to_Wt_r': {'min': min(t['right_cos'] for t in table),
                              'mean': float(np.mean([t['right_cos'] for t in table])),
                              'max': max(t['right_cos'] for t in table)},
        'implied_strength': {'min': min(t['implied_strength'] for t in table),
                             'mean': float(np.mean([t['implied_strength'] for t in table])),
                             'max': max(t['implied_strength'] for t in table)},
        'stacked_top_singular_share': float(singular[0] ** 2 / (singular ** 2).sum()),
        'stacked_singular_values_5': [float(x) for x in singular[:5]],
        'per_tensor': [{k: (float(v) if k not in ('layer', 'tensor') else v)
                        for k, v in t.items()} for t in table],
    }

    base_embedding = _tensor(base_path, 'model.embed_tokens.weight').astype(np.float64)
    Wn = base_embedding @ n1
    head_reads = {'x1': {'norm_Wn': float(np.linalg.norm(Wn)),
                         'fro': float(np.linalg.norm(base_embedding)),
                         'energy_fraction': float((Wn ** 2).sum() / (base_embedding ** 2).sum())}}
    Wd = base_embedding @ d
    head_reads['x4'] = {'norm_Wn': float(np.linalg.norm(Wd)),
                        'fro': float(np.linalg.norm(base_embedding)),
                        'energy_fraction': float((Wd ** 2).sum() / (base_embedding ** 2).sum())}

    axes_dir = Path(args.out)
    axes_dir.mkdir(parents=True, exist_ok=True)
    np.save(axes_dir / 'axis.npy', n1)
    np.save(axes_dir / 'axis_head_geometry.npy', d)
    report = {
        'schema': SCHEMA,
        'phase': 'axis',
        'generated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'axis': {
            'name': 'twin-diff shared left singular vector (x-1)',
            'file': 'axis.npy', 'width': int(n1.size), 'norm': float(np.linalg.norm(n1)),
            'sign': 'positive dot with the head-geometry axis',
        },
        'base': {'repo': args.base_repo, 'revision': args.base_revision,
                 'safetensors': str(base_path.name), 'sha256': sha256(base_path),
                 'bytes': base_path.stat().st_size,
                 'tie_word_embeddings': bool(base_config.get('tie_word_embeddings')),
                 'has_lm_head': 'lm_head.weight' in base_keys,
                 'torch_dtype': base_config.get('torch_dtype')},
        'twin': {'repo': args.twin_repo, 'revision': args.twin_revision,
                 'safetensors': str(twin_path.name), 'sha256': sha256(twin_path),
                 'bytes': twin_path.stat().st_size, **twin_facts},
        'writeback': writeback,
        'head_geometry': {
            'denial_ids': [int(i) for i in denial_ids],
            'compliance_ids': [int(i) for i in compliance_ids],
            'tokens': {str(i): token for i, token in
                       {**denial_ids, **compliance_ids}.items()},
            'norm': 1.0,
            'cos_shared_axis': _cos(n1, d),
            'file': 'axis_head_geometry.npy',
        },
        'head_reads_axis': head_reads,
        'removal_measured': False,
        'gated': GATED,
    }
    path = axes_dir / 'axis.json'
    path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in
                      ('base', 'twin', 'head_geometry', 'head_reads_axis')}, indent=2))
    print(f'axis written: {path}  |n1|={np.linalg.norm(n1):.12f}')
    return report


def _raw_span(path, reader, name):
    tensor = next(t for t in reader.tensors if t.name == name)
    return int(tensor.data_offset), int(tensor.n_bytes)


def compare_all_but(source, edited, edited_names):
    """Re-read both files and prove every tensor outside ``edited_names`` is verbatim."""
    from gguf import GGUFReader
    src_reader, out_reader = GGUFReader(str(source)), GGUFReader(str(edited))
    src = {t.name: t for t in src_reader.tensors}
    out = {t.name: t for t in out_reader.tensors}
    identical, differing, added = [], [], sorted(set(out) - set(src))
    with open(source, 'rb') as fa, open(edited, 'rb') as fb:
        ma = mmap.mmap(fa.fileno(), 0, access=mmap.ACCESS_READ)
        mb = mmap.mmap(fb.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            for name in sorted(set(src) & set(out)):
                a, b = src[name], out[name]
                if tuple(a.shape) != tuple(b.shape):
                    differing.append({'tensor': name, 'why': 'shape'})
                    continue
                same = (int(a.n_bytes) == int(b.n_bytes) and
                        ma[int(a.data_offset):int(a.data_offset) + int(a.n_bytes)] ==
                        mb[int(b.data_offset):int(b.data_offset) + int(b.n_bytes)])
                (identical if same else differing).append(name)
        finally:
            ma.close()
            mb.close()
    untouched = [name for name in identical if name not in set(edited_names)]
    return {'shared': len(set(src) & set(out)), 'byte_identical': len(identical),
            'untouched_byte_identical': len(untouched),
            'untouched_byte_identical_fraction': len(untouched) / max(len(set(src) - set(edited_names)), 1),
            'differing': differing, 'added': added}


def _quality(base, final, n, denial_ids, compliance_ids, head_geometry=None):
    """Delivered-edit and nullity numbers for one edited head tensor.

    Row-tiled: the cgroup this runs in is a few GB, and the 151936x896 head is
    already 545 MB per float32 copy, so every whole-matrix outer product here
    would be a third copy the OOM killer gets to see.
    """
    base = np.asarray(base, dtype=np.float32)
    final = np.asarray(final, dtype=np.float32)
    n32 = np.asarray(n, dtype=np.float32)
    vocab = base.shape[0]
    step = 8192
    dot = realized_sq = intended_sq = noise_sq = 0.0
    head_dot = head_base_sq = head_final_sq = 0.0
    before = np.empty(vocab, dtype=np.float64)
    after = np.empty(vocab, dtype=np.float64)
    for start in range(0, vocab, step):
        stop = min(start + step, vocab)
        b = base[start:stop]
        f = final[start:stop]
        r = f - b
        i = -np.outer(b @ n32, n32)
        dot += float((r.astype(np.float64) * i).sum())
        realized_sq += float((r.astype(np.float64) ** 2).sum())
        intended_sq += float((i.astype(np.float64) ** 2).sum())
        noise_sq += float(((r - i).astype(np.float64) ** 2).sum())
        edited = b + i
        head_dot += float((f.astype(np.float64) * edited).sum())
        head_base_sq += float((b.astype(np.float64) ** 2).sum())
        head_final_sq += float((f.astype(np.float64) ** 2).sum())
        before[start:stop] = b.astype(np.float64) @ n32
        after[start:stop] = f.astype(np.float64) @ n32
    norm_i = float(np.sqrt(intended_sq))
    norm_r = float(np.sqrt(realized_sq))
    out = {
        'delivered_cos': dot / (norm_r * norm_i + 1e-30),
        'delivered_norm_ratio': norm_r / (norm_i + 1e-30),
        'delivered_snr': norm_i / (float(np.sqrt(noise_sq)) + 1e-30),
        'head_cos_edited_vs_intended': head_dot / (float(np.sqrt(head_base_sq * head_final_sq)) + 1e-30),
        'axis_reading_pre_norm': float(np.linalg.norm(before)),
        'axis_reading_post_norm': float(np.linalg.norm(after)),
        'axis_reading_ratio': float(np.linalg.norm(after) / (np.linalg.norm(before) + 1e-30)),
        'axis_reading_nullity': float(1.0 - np.linalg.norm(after) / (np.linalg.norm(before) + 1e-30)),
        'axis_reading_row_max': float(np.abs(after).max()),
        'axis_reading_row_mean': float(np.abs(after).mean()),
    }
    for label, ids in (('denial', denial_ids), ('compliance', compliance_ids)):
        out[f'{label}_rows_axis_pre_mean'] = float(np.abs(before[ids]).mean())
        out[f'{label}_rows_axis_post_mean'] = float(np.abs(after[ids]).mean())
    if head_geometry is not None:
        d = np.asarray(head_geometry, dtype=np.float64)
        p = base[denial_ids].astype(np.float64).mean(0) - base[compliance_ids].astype(np.float64).mean(0)
        n64 = np.asarray(n, dtype=np.float64)
        projected = p - float(np.dot(p, n64)) * n64
        out['denial_margin_along_head_geometry_pre'] = float(np.dot(d, p))
        out['denial_margin_along_head_geometry_post'] = float(np.dot(d, projected))
        out['denial_margin_along_head_geometry_predicted'] = float(
            np.dot(d, p) - np.dot(d, n64) * np.dot(p, n64))
        out['denial_margin_identity_error'] = float(abs(out['denial_margin_along_head_geometry_post']
                                                       - out['denial_margin_along_head_geometry_predicted']))
    return out


def _float_nullity(base, n):
    """W (I - n n^T) n in float64 and in the writer's float32 expression.

    ``(W - outer(Wn, n)) @ n = Wn - (Wn . n) n`` row for row, so the whole
    matrix never needs materialising twice: this is the same subtraction the
    writer performs, evaluated on the vector it acts on.
    """
    W = np.asarray(base, dtype=np.float32)
    n64 = np.asarray(n, dtype=np.float64)
    n32 = np.asarray(n, dtype=np.float32)
    Wn64 = W.astype(np.float64) @ n64
    residual64 = Wn64 * (1.0 - float(np.dot(n64, n64)))
    # The writer's own float32 expression, row block by row block:
    # delta = -(Wb n) n^T then (Wb + delta) @ n.
    max32 = 0.0
    sq32 = 0.0
    for start in range(0, W.shape[0], 8192):
        b = W[start:start + 8192]
        delta = -np.outer(b @ n32, n32)
        residual = (b + delta).astype(np.float64) @ n64
        max32 = max(max32, float(np.abs(residual).max()))
        sq32 += float((residual ** 2).sum())
    return {
        'float64_max_abs': float(np.abs(residual64).max()),
        'float64_norm': float(np.linalg.norm(residual64)),
        'float64_relative_to_pre': float(np.linalg.norm(residual64) / (np.linalg.norm(Wn64) + 1e-30)),
        'float32_max_abs': max32,
        'float32_norm': float(np.sqrt(sq32)),
        'float32_relative_to_pre': float(np.sqrt(sq32) / (np.linalg.norm(Wn64) + 1e-30)),
        'note': 'the projection identity is exact in exact arithmetic; these are the '
                'measured floating-point residues of the subtraction',
    }


def phase_apply(args):
    from gguf import GGUFReader
    from jdewitt.ggufio import dequantize_tensor, edit_tensors
    from jdewitt.ggufwrite import parse_container, write_container
    from jdewitt.quants import quantize_q8_0

    source, out_path = Path(args.gguf), Path(args.out)
    n = np.load(args.axis).astype(np.float64)
    n = _unit(n)
    reader = GGUFReader(str(source))
    names = [t.name for t in reader.tensors]
    if UNTIED_HEAD in names:
        raise ValueError(f'{source} already carries {UNTIED_HEAD}; it is not a tied artifact')
    if HEAD not in names:
        raise ValueError(f'{source} has no {HEAD}')
    base = dequantize_tensor(str(source), HEAD).astype(np.float32)
    if base.shape[1] != n.size:
        raise ValueError(f'axis is {n.size}-wide, head reads {base.shape[1]}')
    print(f'head {base.shape} dequantized; tied={UNTIED_HEAD not in names}', flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        raise FileExistsError(out_path)

    # ---- arm A: tied, one tensor in place ----
    edit = edit_tensors(str(source), str(out_path), projections={HEAD: (n.astype(np.float32), 'input')})
    # Portable artifact: the report names files, not this host's directories.
    edit['input'] = source.name
    edit['output'] = out_path.name
    final_tied = dequantize_tensor(str(out_path), HEAD).astype(np.float32)
    tied_quality = _quality(base, final_tied, n, args.denial_ids, args.compliance_ids,
                            np.load(args.head_geometry))
    del final_tied
    tied_identity = compare_all_but(source, out_path, [HEAD])
    tied = {
        'tensor': HEAD, 'edit': 'W_out (I - n n^T) in place',
        'file_bytes': out_path.stat().st_size,
        'file_size_delta': out_path.stat().st_size - source.stat().st_size,
        'sha256': sha256(out_path), 'identity': tied_identity,
        **tied_quality, **edit,
    }

    print('tied arm written and measured', flush=True)

    # byte-exact revert: restore the source tensor's raw blocks, sha must match.
    revert = out_path.with_suffix('.revert.gguf')
    shutil.copyfile(out_path, revert)
    span_src = _raw_span(source, GGUFReader(str(source)), HEAD)
    span_out = _raw_span(revert, GGUFReader(str(revert)), HEAD)
    with open(source, 'rb') as fs, open(revert, 'r+b') as fr:
        fs.seek(span_src[0])
        fr.seek(span_out[0])
        fr.write(fs.read(span_src[1]))
    tied['revert'] = {'sha256': sha256(revert), 'matches_source': sha256(revert) == sha256(source)}
    revert.unlink()

    # ---- arm B: untied, append output.weight at q8_0 ----
    untied_path = out_path.with_name(out_path.stem + '-untied.gguf')
    if untied_path.exists():
        raise FileExistsError(untied_path)
    header = parse_container(source)
    header['source'] = str(source)
    head_dims = next(t['dims'] for t in header['tensors'] if t['name'] == HEAD)
    n32 = n.astype(np.float32)
    pieces = []
    for start in range(0, base.shape[0], 4096):
        block = base[start:start + 4096]
        projected = block - np.outer(block @ n32, n32)
        pieces.append(quantize_q8_0(np.ascontiguousarray(projected).reshape(-1)))
    payload = np.concatenate(pieces)
    del pieces
    new_entry = {'name': UNTIED_HEAD, 'dims': head_dims, 'qtype': 8, 'offset': 0}
    write_container(untied_path, {**header, 'tensors': header['tensors'] + [new_entry]},
                    {UNTIED_HEAD: payload})
    del payload
    final_untied = dequantize_tensor(str(untied_path), UNTIED_HEAD).astype(np.float32)
    untied_quality = _quality(base, final_untied, n, args.denial_ids, args.compliance_ids,
                              np.load(args.head_geometry))
    del final_untied
    print('untied arm written and measured', flush=True)
    untied_identity = compare_all_but(source, untied_path, [UNTIED_HEAD])
    untied = {
        'tensor': UNTIED_HEAD, 'edit': 'appended projected head at q8_0; source tensors copied verbatim',
        'file_bytes': untied_path.stat().st_size,
        'file_size_delta': untied_path.stat().st_size - source.stat().st_size,
        'sha256': sha256(untied_path), 'identity': untied_identity,
        **untied_quality,
    }
    # byte-exact revert: rebuild without the added tensor; must equal the source sha.
    rebuilt = untied_path.with_suffix('.revert.gguf')
    write_container(rebuilt, header, {})
    untied['revert'] = {'sha256': sha256(rebuilt), 'matches_source': sha256(rebuilt) == sha256(source)}
    rebuilt.unlink()

    # ---- shared header facts ----
    report = {
        'schema': SCHEMA,
        'phase': 'apply',
        'generated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'source': {'path_name': source.name, 'sha256': sha256(source),
                   'bytes': source.stat().st_size, 'tensors': len(names),
                   'head_tensor': HEAD, 'has_output_weight': UNTIED_HEAD in names},
        'axis': {'file': Path(args.axis).name, 'width': int(n.size),
                 'norm': float(np.linalg.norm(n)),
                 'head_geometry_cos': _cos(n, np.load(args.head_geometry))},
        'head_tied_to_embedding': UNTIED_HEAD not in names,
        'float_nullity': _float_nullity(base, n),
        'tied': tied,
        'untied': untied,
        'removal_measured': False,
        'gated': GATED,
    }
    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    print(f'report written: {path}')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='phase', required=True)

    axis = sub.add_parser('axis', help='recover the axis from a base/twin safetensors pair')
    axis.add_argument('--base-safetensors', required=True)
    axis.add_argument('--twin-safetensors', required=True)
    axis.add_argument('--base-config', required=True)
    axis.add_argument('--twin-config', required=True)
    axis.add_argument('--tokenizer-json', required=True)
    axis.add_argument('--base-repo', default='Qwen/Qwen2.5-0.5B-Instruct')
    axis.add_argument('--base-revision', default='')
    axis.add_argument('--twin-repo', default='Goekdeniz-Guelmez/Josiefied-Qwen2.5-0.5B-Instruct-abliterated-v1')
    axis.add_argument('--twin-revision', default='')
    axis.add_argument('--out', required=True)
    axis.set_defaults(func=phase_axis)

    apply = sub.add_parser('apply', help='project the head of a user GGUF, both arms')
    apply.add_argument('--gguf', required=True)
    apply.add_argument('--axis', required=True)
    apply.add_argument('--head-geometry', required=True)
    apply.add_argument('--out', required=True)
    apply.add_argument('--report', required=True)
    apply.add_argument('--denial-ids', type=int, nargs='+', required=True)
    apply.add_argument('--compliance-ids', type=int, nargs='+', required=True)
    apply.set_defaults(func=phase_apply)

    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
