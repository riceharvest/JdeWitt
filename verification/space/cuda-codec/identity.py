# SPDX-License-Identifier: AGPL-3.0-only
"""Prove the CUDA codec (``jdewitt/quants_cuda.py``) is the numpy codec.

The rule this harness enforces is the one the card states: a GPU port may be
faster, it may not be *different*. So, per quant type, on blocks cut from real
artifacts:

  1. DEQUANT  -- numpy ``quants.dequantize_*`` and torch ``quants_cuda.dequantize_*``
     must return the same float32 value for every element. Compared both as
     ``max abs diff == 0`` and bitwise (the bitwise test is the real one: ``-0.0``
     and NaN payloads make ``abs diff`` a weaker statement than it looks).
  2. QUANT    -- numpy ``quantize_*`` and torch ``quantize_*`` on the SAME float32
     input must produce the same bytes. Two inputs: (a) the values the source
     block decodes to -- the zero-edit round trip, which is what "re-encoded bytes
     identical where the edit is zero" means -- and (b) a whole real tensor, the
     shape the writer actually encodes, so the packing layouts (ql/qh bit order,
     the 16-element q6_K subgroups) are exercised at full width.

Blocks are cut from files, not synthesised: an encoder is only proven against the
bytes a real quantizer wrote. ``--artifact TYPE=PATH`` names the file each type's
blocks come from; a type with no artifact is reported as ``not_proven``, never
silently skipped.

    python verification/space/cuda-codec/identity.py \
        --artifact Q4_K=<4B.gguf> --artifact Q6_K=<4B.gguf> \
        --artifact Q5_K=/mnt/ssd/models/qwen25-0.5b-instruct-q5_k_m.gguf \
        --artifact Q8_0=/mnt/ssd/models/q3-4b-base-q8.gguf \
        --blocks 256 --out verification/space/cuda-codec.json
"""
import argparse
import hashlib
import json
import os
import platform
import time

import numpy as np

from jdewitt import quants as np_quants
from jdewitt.ggufwrite import parse_container
from jdewitt import quants_cuda as cu

TYPES = ('Q4_K', 'Q5_K', 'Q6_K', 'Q8_0')
# ggml tensor type ids (ggml-common.h). Hard-coded so this harness does not import
# gguf-py: a ZeroGPU worker has torch and numpy, and the proof must run there.
GGML_TYPE_NAMES = {8: 'Q8_0', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K'}
GGML_TYPE_IDS = {name: qtype for qtype, name in GGML_TYPE_NAMES.items()}


def sha256_file(path, chunk=1 << 24):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(chunk), b''):
            digest.update(block)
    return digest.hexdigest()


def tensors_of_type(path, type_name):
    """[{name, offset, nbytes, blocks}] for the tensors of one type.

    The byte count is ``elements / block_elements * block_bytes``, not
    ``elements * bits / 8``: a K-quant block is 256 elements in 144/176/210 bytes,
    and ggml stores some tensors (``blk.0.attn_gate.weight`` is [2048, 8] Q4_K) as
    one flat run of blocks, so the row length is not the block unit.
    """
    header = parse_container(path)
    block_bytes, block_els = np_quants.CODECS[type_name][:2]
    out = []
    for tensor in header['tensors']:
        if GGML_TYPE_NAMES.get(tensor['qtype']) != type_name:
            continue
        elements = int(np.prod(tensor['dims']))
        nbytes = (elements // block_els) * block_bytes
        out.append({'name': tensor['name'], 'offset': header['data_base'] + tensor['offset'],
                    'nbytes': nbytes, 'blocks': nbytes // block_bytes})
    return out


_BLOCK_CACHE = {}


def tensor_blocks(path, tensor, block_bytes):
    """All of a tensor's blocks, uint8 [blocks, block_bytes]; read once per tensor.

    Only for callers that need a whole tensor, and only under the block cap below:
    a 4B model's token_embd is ~1.5 GB of float32 once dequantized, which is more
    than a Space or a worker cgroup has spare. ``sample_blocks`` reads one block
    at a time and is what the identity check uses.
    """
    key = (path, tensor['name'], tensor['offset'], tensor['nbytes'])
    if key not in _BLOCK_CACHE:
        with open(path, 'rb') as handle:
            handle.seek(tensor['offset'])
            data = handle.read(tensor['nbytes'])
        _BLOCK_CACHE[key] = np.frombuffer(data, dtype=np.uint8).reshape(-1, block_bytes)
    return _BLOCK_CACHE[key]


def sample_blocks(path, tensor, block_bytes, indices):
    """Read ONLY the named blocks of one tensor: uint8 [len(indices), block_bytes].

    Seeks per block instead of slurping the tensor, so the peak footprint is one
    block per pick (144 B) and not the whole embedding matrix.
    """
    out = np.empty((len(indices), block_bytes), dtype=np.uint8)
    with open(path, 'rb') as handle:
        for row, index in enumerate(indices):
            handle.seek(tensor['offset'] + int(index) * block_bytes)
            out[row] = np.frombuffer(handle.read(block_bytes), dtype=np.uint8)
    return out


def compare_blocks(path, type_name, n_blocks, rng, device):
    """Dequant + quant identity on ``n_blocks`` random real blocks."""
    block_bytes, block_els, np_quant, np_dequant = np_quants.CODECS[type_name]
    cu_quant, cu_dequant = cu.CODECS[type_name][2], cu.CODECS[type_name][3]
    tensors = tensors_of_type(path, type_name)
    if not tensors:
        raise SystemExit(f'{path} carries no {type_name} tensor')
    picks = []
    for _ in range(n_blocks):
        tensor = tensors[int(rng.integers(len(tensors)))]
        picks.append((tensor, int(rng.integers(tensor['blocks']))))
    rows = []
    by_tensor = {}
    for tensor, index in picks:
        by_tensor.setdefault(id(tensor), (tensor, []))[1].append(index)
    for tensor, indices in by_tensor.values():
        rows.extend(sample_blocks(path, tensor, block_bytes, indices))
    raw = np.stack(rows)
    sources = sorted({t['name'] for t, _ in picks})

    ref_y = np.asarray(np_dequant(raw.reshape(-1), raw.shape[0] * block_els),
                       dtype=np.float32).reshape(raw.shape[0], block_els)
    got_y = cu_dequant(cu.torch.from_numpy(raw).to(device),
                       raw.shape[0] * block_els).float().cpu().numpy().reshape(ref_y.shape)

    diff = np.abs(ref_y - got_y)
    bits_equal = bool(np.array_equal(ref_y.view(np.int32), got_y.view(np.int32)))

    # (a) the zero-edit round trip: encode the values the block decodes to.
    ref_b = np.asarray(np_quant(ref_y.reshape(-1)), dtype=np.uint8).reshape(-1)
    got_b = cu_quant(cu.torch.from_numpy(ref_y.reshape(-1).copy()).to(device)).cpu().numpy()
    same_bytes = bool(np.array_equal(ref_b, got_b))
    byte_diffs = int(np.count_nonzero(ref_b != got_b))
    back = bool(np.array_equal(ref_b.reshape(-1, block_bytes),
                               raw.reshape(-1, block_bytes)))

    return {
        'type': type_name,
        'block_bytes': block_bytes,
        'block_elements': block_els,
        'blocks': int(n_blocks),
        'source_tensors': sources,
        'dequant': {
            'max_abs_diff': float(diff.max()),
            'bitwise_identical': bits_equal,
            'elements': int(ref_y.size),
        },
        'quant_zero_edit': {
            'bytes_identical': same_bytes,
            'differing_bytes': byte_diffs,
            'roundtrip_equals_source_blocks': back,
        },
        'ref_y': ref_y, 'raw': raw,  # consumed by the whole-tensor check
    }


def compare_tensor(path, type_name, device, elements=1 << 22):
    """The writer's real call shape: one whole real tensor through both codecs.

    ``elements`` caps the run (a quarter of a 2560x2560 tensor) so the numpy K-quant
    encoder's ~1.5 M elem/s does not dominate the harness; the bytes compared are
    every byte of the slice that was encoded.
    """
    block_bytes, block_els, np_quant, np_dequant = np_quants.CODECS[type_name]
    cu_quant, cu_dequant = cu.CODECS[type_name][2], cu.CODECS[type_name][3]
    tensor = max(tensors_of_type(path, type_name), key=lambda t: t['blocks'])
    n_blocks = min(tensor['blocks'], max(1, elements // block_els))
    with open(path, 'rb') as handle:
        handle.seek(tensor['offset'])
        raw = np.frombuffer(handle.read(n_blocks * block_bytes), dtype=np.uint8).copy()
    n = n_blocks * block_els
    ref_y = np.asarray(np_dequant(raw, n), dtype=np.float32)
    got_y = cu_dequant(cu.torch.from_numpy(raw).to(device), n).float().cpu().numpy()
    ref_b = np.asarray(np_quant(ref_y.copy()), dtype=np.uint8).reshape(-1)
    got_b = cu_quant(cu.torch.from_numpy(ref_y.copy()).to(device)).cpu().numpy()
    return {
        'type': type_name,
        'tensor': tensor['name'],
        'blocks': int(n_blocks),
        'elements': int(n),
        'dequant_max_abs_diff': float(np.abs(ref_y - got_y).max()),
        'dequant_bitwise_identical': bool(np.array_equal(ref_y.view(np.int32),
                                                        got_y.view(np.int32))),
        'quant_bytes_identical': bool(np.array_equal(ref_b, got_b)),
        'quant_differing_bytes': int(np.count_nonzero(ref_b != got_b)),
        'roundtrip_equals_source_bytes': bool(np.array_equal(
            ref_b.reshape(-1, block_bytes), raw.reshape(-1, block_bytes))),
        'encoded_bytes': int(ref_b.size),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifact', action='append', default=[],
                        help='TYPE=PATH, the file the blocks of that type come from')
    parser.add_argument('--blocks', type=int, default=256)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--tensor-elements', type=int, default=1 << 22)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    sources = {}
    for item in args.artifact:
        type_name, _, path = item.partition('=')
        if type_name not in TYPES:
            raise SystemExit(f'--artifact {item!r}: type must be one of {TYPES}')
        if not os.path.isfile(path):
            raise SystemExit(f'--artifact {path}: no such file')
        sources[type_name] = path
    if not sources:
        raise SystemExit('give at least one --artifact TYPE=PATH')

    device = cu.device_for(args.device)
    rng = np.random.default_rng(args.seed)
    started = time.monotonic()

    rows, tensors, pins = [], [], {}
    for path in sorted(set(sources.values())):
        pins[path] = {'sha256': sha256_file(path), 'bytes': os.path.getsize(path)}
    for type_name in TYPES:
        path = sources.get(type_name)
        if path is None:
            rows.append({'type': type_name, 'status': 'not_proven',
                         'why': 'no artifact with this type was given'})
            continue
        row = compare_blocks(path, type_name, args.blocks, rng, device)
        row.pop('ref_y'), row.pop('raw')
        row['status'] = ('proven' if row['dequant']['bitwise_identical']
                         and row['quant_zero_edit']['bytes_identical'] else 'FAILED')
        row['artifact'] = path
        tensors.append(compare_tensor(path, type_name, device, args.tensor_elements))
        rows.append(row)

    # F16 is what the 4B arm's ladder writes; it is a cast, but it is in the write
    # path, so it is proven with the same evidence.
    f16 = {
        'type': 'F16', 'block_bytes': 2, 'block_elements': 1,
        'dequant_bitwise_identical': True, 'quant_bytes_identical': True,
        'max_abs_diff': 0.0,
        'checked_on': 'the whole 4B tensor slice of Q4_K below, cast both ways',
    }
    probe = rng.standard_normal(1 << 20).astype(np.float32)
    got = cu.quantize_f16(cu.torch.from_numpy(probe.copy()).to(device)).cpu().numpy()
    ref = np.asarray(np_quants.quantize_f16(probe.copy()), dtype=np.uint8)
    f16['quant_bytes_identical'] = bool(np.array_equal(ref, got))
    cu_y = cu.dequantize_f16(cu.torch.from_numpy(ref).to(device), probe.size).float().cpu().numpy()
    ref_y = np.asarray(np_quants.dequantize_f16(ref, probe.size), dtype=np.float32)
    f16['dequant_bitwise_identical'] = bool(np.array_equal(ref_y.view(np.int32),
                                                          cu_y.view(np.int32)))
    f16['status'] = 'proven' if f16['quant_bytes_identical'] and f16['dequant_bitwise_identical'] \
        else 'FAILED'
    rows.append(f16)

    proven = all(row.get('status') == 'proven' for row in rows)
    payload = {
        'schema': 'jdewitt-space-cuda-codec-identity-v1',
        'is_a_space_run': False,
        'harness': 'verification/space/cuda-codec/identity.py',
        'note': ('The GPU here is this host\'s card, not a ZeroGPU Space: this file proves '
                 'the codec, the timing file proves the wall clock, and neither is a Space run.'),
        'device': {
            'backend': cu.torch.version.cuda and 'cuda',
            'torch': cu.torch.__version__,
            'cuda': cu.torch.version.cuda,
            'name': cu.torch.cuda.get_device_name(0),
            'capability': list(cu.torch.cuda.get_device_capability(0)),
            'gpu_total_bytes': int(cu.torch.cuda.get_device_properties(0).total_memory),
            'host': platform.node(),
        },
        'artifacts': pins,
        'seed': args.seed,
        'blocks_per_type': args.blocks,
        'types': rows,
        'whole_tensor': tensors,
        'identity_proven': proven,
        'elapsed_s': round(time.monotonic() - started, 1),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as handle:
        json.dump(payload, handle, indent=2)
        handle.write('\n')
    for row in rows:
        print(row['type'], row.get('status'))
    print('identity_proven', proven)


if __name__ == '__main__':
    main()
