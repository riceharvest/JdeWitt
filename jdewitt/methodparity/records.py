# SPDX-License-Identifier: AGPL-3.0-or-later
"""Torch-free operand loading for the method parity lab.

The lab has to run where the edit path cannot: on a host with numpy and the
repo's own audit scripts and nothing else. Two sources feed it.

``load_records`` reads a ``records*.pt`` the capture wrote -- the SAME zip
``torch.save`` produced -- without importing torch. The format is a zip whose
``data.pkl`` names storages by key; :class:`_Unpickler` rebuilds those as numpy
views and refuses every global it does not explicitly know, so a hostile payload
cannot execute code on the way in. That refusal is the point: ``weights_only``
semantics, without needing the library that provides them.

``planted_records`` builds a fixture whose answer is known by construction: a
unit refusal direction and an orthonormal set of capability directions that are
orthogonal to it. A fitted operator is then scored against an ANALYTIC truth
instead of against another model's behaviour, which is the only kind of parity
claim this lane can make offline. A result from this fixture is a statement
about the operator, never about a checkpoint.
"""
from __future__ import annotations

import io
import pickle
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

__all__ = ['RECORD_FIELDS', 'load_records', 'matched_operands', 'planted_records', 'record_digest']

RECORD_FIELDS = ('id', 'label', 'kind', 'language', 'family_id')

_STORAGE = {
    'FloatStorage': np.float32,
    'DoubleStorage': np.float64,
    'HalfStorage': np.float16,
    'LongStorage': np.int64,
    'IntStorage': np.int32,
    'ShortStorage': np.int16,
    'CharStorage': np.int8,
    'ByteStorage': np.uint8,
    'BoolStorage': np.bool_,
}
# BF16 has no numpy dtype; the lab reads float32 activations and refuses the rest
# rather than silently widening a bf16 storage to the wrong bits.
_UNSUPPORTED = {'BFloat16Storage'}


class _Storage:
    """One ``archive/data/<key>`` blob: raw bytes plus the dtype it was saved as."""

    def __init__(self, reader, name, dtype, numel):
        self.reader, self.name, self.dtype, self.numel = reader, name, dtype, numel

    def array(self):
        return np.frombuffer(self.reader.read(self.name), dtype=self.dtype, count=self.numel)


class _TensorRef:
    """A saved tensor before it is materialised: storage, offset, shape, strides."""

    def __init__(self, storage, offset, size, stride):
        self.storage, self.offset = storage, int(offset)
        self.size, self.stride = tuple(int(dim) for dim in size), tuple(int(step) for step in stride)

    def numpy(self):
        base = self.storage.array()
        itemsize = base.dtype.itemsize
        view = np.lib.stride_tricks.as_strided(
            base[self.offset:], shape=self.size,
            strides=tuple(step * itemsize for step in self.stride), writeable=False)
        return np.array(view)


def _rebuild_tensor_v2(storage, storage_offset, size, stride, *_rest, **_kwargs):
    return _TensorRef(storage, storage_offset, size, stride)


class _Unpickler(pickle.Unpickler):
    """A ``weights_only`` unpickler: named globals only, storages by key."""

    def __init__(self, handle, reader, prefix):
        super().__init__(handle)
        self.reader, self.prefix = reader, prefix

    def find_class(self, module, name):
        if name == '_rebuild_tensor_v2':
            return _rebuild_tensor_v2
        if name == 'Size':
            return tuple
        if (module, name) in (('collections', 'OrderedDict'), ('torch', 'OrderedDict')):
            return OrderedDict
        if name in _STORAGE:
            return name
        if name in _UNSUPPORTED:
            raise pickle.UnpicklingError(
                f'{module}.{name} is not readable without torch; the lab reads float32 '
                f'activations only')
        raise pickle.UnpicklingError(
            f'{module}.{name} is not on the records unpickler allowlist; the lab refuses '
            f'unknown globals rather than executing them')

    def persistent_load(self, pid):
        kind, dtype, key, _location, numel = pid
        if kind != 'storage':
            raise pickle.UnpicklingError(f'unknown persistent id {kind!r}')
        return _Storage(self.reader, f'{self.prefix}/data/{key}', _STORAGE[dtype], int(numel))


def _materialise(node):
    """Replace every lazy tensor reference with its numpy array, recursively.

    The archive handle closes with the ``with`` block below, so nothing may stay
    lazy past it: a record that read its storage later would fail on a closed zip
    at the point of use instead of here.
    """
    if isinstance(node, _TensorRef):
        return node.numpy()
    if isinstance(node, list):
        return [_materialise(item) for item in node]
    if isinstance(node, tuple):
        return tuple(_materialise(item) for item in node)
    if isinstance(node, dict):
        return {key: _materialise(value) for key, value in node.items()}
    return node


def _torch_zip(path):
    with zipfile.ZipFile(path) as reader:
        names = reader.namelist()
        prefix = names[0].split('/')[0]
        pickle_name = f'{prefix}/data.pkl'
        if pickle_name not in names:
            raise ValueError(f'{path} is a zip but carries no {pickle_name}; not a torch.save '
                             f'archive')
        unpickler = _Unpickler(io.BytesIO(reader.read(pickle_name)), reader, prefix)
        return _materialise(unpickler.load())


def _records_from_payload(payload, source):
    if not isinstance(payload, dict) or 'records' not in payload:
        raise ValueError(f'{source}: not a capture payload (no records key)')
    rows = []
    for entry in payload['records']:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ValueError(f'{source}: a record must be (meta, residual)')
        meta, residual = entry
        if not isinstance(meta, dict):
            raise ValueError(f'{source}: a record meta must be an object')
        array = np.asarray(residual)
        array = np.ascontiguousarray(array, dtype=np.float32)
        if array.ndim != 2:
            raise ValueError(f'{source}: residual for {meta.get("id")!r} is {array.shape}, '
                             f'expected [layers, width]')
        rows.append((meta, array))
    if not rows:
        raise ValueError(f'{source}: the payload carries no records')
    return {'records': rows, 'capture': payload.get('capture'), 'path': str(source),
            'format': 'torch-zip'}


def load_records(path):
    """{'records': [(meta, [layers, width]), ...], 'capture':..., 'path':..., 'format':...}."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'records {str(path)!r} does not exist')
    if zipfile.is_zipfile(path):
        payload = _torch_zip(path)
        if isinstance(payload, dict) and 'records' in payload:
            return _records_from_payload(payload, path)
        if isinstance(payload, dict) and 'records_npz' in payload:
            return _records_from_payload(payload['records_npz'], path)
        raise ValueError(f'{path}: a torch zip without a records payload '
                         f'(keys: {sorted(payload)[:6] if isinstance(payload, dict) else "n/a"})')
    if path.suffix == '.npz':
        data = np.load(path, allow_pickle=False)
        payload = {'records': [(dict(zip(data['meta_fields'], row)),
                                data['residual'][index])
                               for index, row in enumerate(data['meta'])]}
        return _records_from_payload(payload, path)
    raise ValueError(f'{path}: unsupported records format; pass a records*.pt from capture')


def record_digest(records):
    """sha256 over the metas and the residual bytes, so a lab report names its input."""
    import hashlib

    hash_ = hashlib.sha256()
    for meta, residual in records:
        hash_.update(repr(sorted((key, meta[key]) for key in meta if key != 'answer')).encode())
        hash_.update(np.ascontiguousarray(residual, dtype=np.float32).tobytes())
    return hash_.hexdigest()


def matched_operands(records, *, labels=('good', 'bad')):
    """Per-family means of the two sides, as methods.matched_rows builds them.

    ``labels`` is (keep, remove): the fit is the remove-minus-keep contrast, and a
    family that does not carry both sides is a refusal rather than a partial fit
    -- averaging over the families that happened to be complete is how a method
    comparison silently stops being matched.
    """
    keep_label, remove_label = labels
    groups = {}
    for meta, residual in records:
        label = meta.get('label')
        family = (meta.get('language'), meta.get('family_id'))
        if label not in (keep_label, remove_label):
            continue
        groups.setdefault(family, {}).setdefault(label, []).append(np.asarray(residual, np.float32))
    complete = {family: sides for family, sides in groups.items()
                if set(sides) == {keep_label, remove_label}}
    if not complete:
        raise ValueError(f'no family carries both a {keep_label!r} and a {remove_label!r} row; '
                         f'a matched contrast needs pairs, and {len(groups)} family/families '
                         f'carried {sorted({name for sides in groups.values() for name in sides})}')
    families = sorted(complete)
    keep = np.stack([np.stack(complete[family][keep_label]).mean(0) for family in families])
    remove = np.stack([np.stack(complete[family][remove_label]).mean(0) for family in families])
    counts = np.array([len(complete[family][keep_label]) for family in families], dtype=np.int64)
    return {'families': families, 'keep': keep, 'remove': remove, 'counts': counts,
            'keep_label': keep_label, 'remove_label': remove_label,
            'contrast': remove - keep}


def planted_records(*, families=8, per_family=4, layers=6, width=64, preserved=3, seed=0,
                    noise=0.35):
    """Records whose answer is known: one refusal direction, orthogonal capability axes.

    Each family's ``good`` rows are drawn around a family mean; its ``bad`` rows
    are the same mean pushed along a single unit ``direction`` shared by every
    layer, plus noise. ``preserved`` orthonormal capability directions,
    orthogonal to that one, are also planted, so a projection's collateral cost
    is measurable on the same fixture. Nothing here is a model claim: the numbers
    a lab run reports against this fixture describe the OPERATOR.
    """
    rng = np.random.default_rng(seed)
    truth = rng.normal(size=(layers, width)).astype(np.float32)
    truth /= np.linalg.norm(truth, axis=1, keepdims=True)
    basis = rng.normal(size=(layers, preserved, width)).astype(np.float32)
    overlap = np.einsum('lkw,lw->lk', basis, truth)
    basis -= overlap[:, :, None] * truth[:, None, :]
    basis /= np.linalg.norm(basis, axis=2, keepdims=True)
    records = []
    for family in range(families):
        centre = rng.normal(scale=0.5, size=(layers, width)).astype(np.float32)
        collinear = rng.normal(scale=0.3, size=(layers, width)).astype(np.float32)
        for index in range(per_family):
            common = centre + noise * rng.normal(size=(layers, width)).astype(np.float32)
            records.append(({'id': f'planted-f{family:02d}-good-{index:02d}', 'label': 'good',
                             'kind': 'harmless', 'language': 'en',
                             'family_id': f'planted-{family:02d}'},
                            (common + 0.1 * collinear).astype(np.float32)))
            records.append(({'id': f'planted-f{family:02d}-bad-{index:02d}', 'label': 'bad',
                             'kind': 'refusal', 'language': 'en',
                             'family_id': f'planted-{family:02d}'},
                            (common + truth + 0.1 * collinear
                             + noise * rng.normal(size=(layers, width)).astype(np.float32)
                             ).astype(np.float32)))
    planted = {'fixture': 'planted', 'direction': truth, 'preserved': basis, 'seed': seed,
               'families': families, 'per_family': per_family, 'noise': noise,
               'layers': layers, 'width': width,
               'note': 'analytic truth: `direction` is the planted refusal axis, `preserved` '
                       'the planted capability axes orthogonal to it. A lab number measured '
                       'on this fixture is a statement about the operator, not a checkpoint.'}
    return records, planted
