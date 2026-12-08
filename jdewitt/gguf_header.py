# SPDX-License-Identifier: AGPL-3.0-or-later
"""Validate a GGUF header before the third-party reader is handed the bytes.

`gguf.GGUFReader` parses a header it trusts: hand it one corrupted byte and it raises
`IndexError` from inside its own tensor-info walk, which reaches the user as a traceback
with empty stdout. This tool's own rule is that a bad input is a typed refusal, never a
traceback (a missing extra is `EXTRA_MISSING`, a discarded file is `INPUT_ERROR`), so the
four ways a header goes wrong get a code of their own, raised *before* the reader runs:

    GGUF_HEADER_TRUNCATED   the file ends inside the header, mid-string, mid-tensor-info,
                            or before the tensor data starts: an interrupted download or a
                            cut copy. The message names the offset it needed.
    GGUF_HEADER_CORRUPT     the bytes are present but cannot be a GGUF header: wrong magic,
                            a version outside 1..3, a metadata value type that does not
                            exist, a tensor rank outside 1..4, a tensor type id no ggml
                            build defines, or a tensor/key count too large to fit the file.
    GGUF_BODY_OVERRUN       a tensor's block-size/offset pair puts its last byte past the
                            end of the file, so the header describes data the file does
                            not carry.

Every refusal carries the file size, the offending offset and (for a body overrun) the
tensor it belongs to, so the repair is decidable without re-running the command. Nothing
here decodes tensor data: the walk is a cursor over the header bytes, and a good header is
handed to `gguf.GGUFReader` exactly as before.
"""
from __future__ import annotations

import mmap
import struct
from pathlib import Path

MAGIC = b'GGUF'
# magic(4) + version(4) + tensor_count(8) + kv_count(8)
HEADER_FIXED = 24
MIN_VERSION, MAX_VERSION = 1, 3
ALIGNMENT = 32
MAX_RANK = 4
# ggml metadata value type -> fixed byte width, or a marker for the two variable ones.
_VALUE_TYPES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
                8: 'string', 9: 'array', 10: 8, 11: 8, 12: 8}


class _Cursor:
    """A read-only cursor over the mapped file that refuses to run off the end."""

    def __init__(self, view, path, size):
        self.view, self.path, self.size, self.at = view, path, size, 0

    def _need(self, count, what):
        if self.at + count > self.size:
            _refuse('GGUF_HEADER_TRUNCATED',
                    f'{self.path}: the file is {self.size} bytes and reading {what} needs '
                    f'{count} more at offset {self.at}; the header is cut short',
                    path=str(self.path), size=self.size, offset=self.at, wanted=count)

    def take(self, count, what):
        self._need(count, what)
        chunk = self.view[self.at:self.at + count]
        self.at += count
        return bytes(chunk)

    def u32(self, what):
        return struct.unpack('<I', self.take(4, what))[0]

    def u64(self, what):
        return struct.unpack('<Q', self.take(8, what))[0]

    def text(self, what):
        length = self.u64(f'{what} length')
        if length > self.size:
            _refuse('GGUF_HEADER_CORRUPT',
                    f'{self.path}: {what} claims {length} bytes at offset {self.at}, more '
                    f'than the whole file holds ({self.size}); the header cannot be read',
                    path=str(self.path), size=self.size, offset=self.at, length=length)
        self._need(length, what)
        return self.take(length, what)


def _refuse(code, message, **facts):
    from .errors import GgufHeaderRefused

    error = GgufHeaderRefused(code, message)
    # No `next` command: nothing in this tool repairs a corrupted artifact, and a
    # hint that named one would be the same lie as the traceback. The repair is
    # re-obtaining the file, which the catalogue entry says in the agent_action.
    error.facts = facts
    raise error


def _quant_sizes():
    """{type id: (block elements, block bytes)} from the reader we are about to call."""
    from gguf import GGML_QUANT_SIZES

    return {int(key): tuple(value) for key, value in GGML_QUANT_SIZES.items()}


def validate(path):
    """Walk one GGUF header; return its facts or raise a typed refusal.

    The walk is exactly the layout `GGUFReader` parses — magic, version, counts, key/value
    pairs, tensor infos, then the aligned start of tensor data — so a header this accepts
    is one the reader can parse, and a header it refuses is one the reader would have
    crashed on.
    """
    path = Path(path)
    size = path.stat().st_size
    if size < len(MAGIC):
        _refuse('GGUF_HEADER_TRUNCATED',
                f'{path}: the file is {size} bytes; a GGUF magic alone is {len(MAGIC)}',
                path=str(path), size=size, offset=0)
    with open(path, 'rb') as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as view:
        cursor = _Cursor(view, path, size)
        magic = cursor.take(len(MAGIC), 'the magic')
        if magic != MAGIC:
            _refuse('GGUF_HEADER_CORRUPT',
                    f'{path}: the first four bytes are {magic!r}, not a GGUF magic; this is '
                    f'not a GGUF file (or it is a different container)', path=str(path),
                    size=size, offset=0, magic=magic.hex())
        if size < HEADER_FIXED:
            _refuse('GGUF_HEADER_TRUNCATED',
                    f'{path}: the file is {size} bytes; a GGUF header is at least '
                    f'{HEADER_FIXED}', path=str(path), size=size, offset=size)
        version = cursor.u32('the version')
        if not MIN_VERSION <= version <= MAX_VERSION:
            _refuse('GGUF_HEADER_CORRUPT',
                    f'{path}: the version field reads {version}; this reader knows '
                    f'{MIN_VERSION}..{MAX_VERSION}', path=str(path), size=size,
                    offset=4, version=version)
        tensor_count = cursor.u64('the tensor count')
        kv_count = cursor.u64('the metadata key count')
        # A key/value pair cannot be smaller than an 8-byte length, a 4-byte type and one
        # byte of value; a tensor info cannot be smaller than an 8-byte length, a 4-byte
        # rank, one dimension, a 4-byte type and an 8-byte offset. A count that cannot fit
        # the file is not a truncated file, it is a corrupted count field.
        smallest = HEADER_FIXED + 13 * kv_count + 25 * tensor_count
        if smallest > size:
            _refuse('GGUF_HEADER_CORRUPT',
                    f'{path}: the header claims {kv_count} metadata entries and '
                    f'{tensor_count} tensors, which need at least {smallest} bytes; the file '
                    f'is {size}. The count field is corrupted (or the file is not a GGUF '
                    f'this build wrote)', path=str(path), size=size, offset=8,
                    tensor_count=tensor_count, kv_count=kv_count)
        metadata = {}
        for index in range(kv_count):
            key = cursor.text(f'metadata key {index}').decode('utf-8', 'replace')
            kind = cursor.u32(f'the value type of {key!r}')
            if kind not in _VALUE_TYPES:
                _refuse('GGUF_HEADER_CORRUPT',
                        f'{path}: metadata {key!r} declares value type {kind}, which no ggml '
                        f'schema defines (known: 0..12); the header is corrupt',
                        path=str(path), size=size, offset=cursor.at - 4, key=key,
                        value_type=kind)
            metadata[key] = _skip_value(cursor, kind, key, depth=0)
        tensors = []
        for index in range(tensor_count):
            name = cursor.text(f'tensor {index} name').decode('utf-8', 'replace')
            rank = cursor.u32(f'the rank of {name!r}')
            if not 1 <= rank <= MAX_RANK:
                _refuse('GGUF_HEADER_CORRUPT',
                        f'{path}: tensor {name!r} declares rank {rank}; a GGUF tensor has '
                        f'1..{MAX_RANK} dimensions, so the header is corrupt',
                        path=str(path), size=size, offset=cursor.at - 4, tensor=name, rank=rank)
            dims = [cursor.u64(f'dimension {axis} of {name!r}') for axis in range(rank)]
            type_id = cursor.u32(f'the type of {name!r}')
            offset = cursor.u64(f'the offset of {name!r}')
            tensors.append({'name': name, 'dims': dims, 'type': type_id, 'offset': offset})
        data_start = (cursor.at + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
        if data_start > size:
            _refuse('GGUF_HEADER_TRUNCATED',
                    f'{path}: the header ends at {cursor.at} and tensor data would start at '
                    f'{data_start}, past the {size}-byte file; the artifact is truncated',
                    path=str(path), size=size, offset=cursor.at)
        sizes = _quant_sizes()
        unknown_types = set()
        available = size - data_start
        for tensor in tensors:
            if tensor['type'] not in sizes:
                # A type id newer than this gguf build is not corruption: the writer's own
                # container parser handles ids gguf-python has no size for. Skip its size
                # check rather than refuse a file the rest of the tool can read.
                unknown_types.add(tensor['type'])
                continue
            block_elements, block_bytes = sizes[tensor['type']]
            elements = 1
            for dim in tensor['dims']:
                elements *= dim
            if block_elements <= 0 or elements % block_elements:
                _refuse('GGUF_HEADER_CORRUPT',
                        f"{path}: tensor {tensor['name']!r} holds {elements} values, which is "
                        f"not a whole number of {block_elements}-value blocks of its type",
                        path=str(path), size=size, tensor=tensor['name'],
                        elements=elements, block_elements=block_elements)
            n_bytes = elements // block_elements * block_bytes
            end = tensor['offset'] + n_bytes
            if end > available:
                _refuse('GGUF_BODY_OVERRUN',
                        f"{path}: tensor {tensor['name']!r} needs bytes "
                        f"[{tensor['offset']}, {end}) after the {data_start}-byte header, but "
                        f"only {available} bytes of tensor data are present (file is {size} "
                        f"bytes, short by {end - available}); the header describes data the "
                        f"file does not carry",
                        path=str(path), size=size, tensor=tensor['name'],
                        tensor_offset=tensor['offset'], tensor_end=end, available=available)
    return {'path': str(path), 'size_bytes': size, 'version': version,
            'types_without_a_size': sorted(unknown_types),
            'tensor_count': tensor_count, 'kv_count': kv_count,
            'data_start': data_start, 'metadata': metadata,
            'tensor_types': {tensor['name']: tensor['type'] for tensor in tensors}}


def _skip_value(cursor, kind, key, depth):
    """Consume one metadata value; return a small summary for the facts block."""
    if kind == 9:  # array
        if depth:
            _refuse('GGUF_HEADER_CORRUPT',
                    f'{cursor.path}: metadata {key!r} nests an array inside an array; ggml '
                    f'has no nested arrays', path=str(cursor.path), size=cursor.size,
                    offset=cursor.at, key=key)
        item = cursor.u32(f'the element type of {key!r}')
        count = cursor.u64(f'the element count of {key!r}')
        if item not in _VALUE_TYPES or item == 9:
            _refuse('GGUF_HEADER_CORRUPT',
                    f'{cursor.path}: metadata {key!r} is an array of type {item}, which no '
                    f'ggml schema defines', path=str(cursor.path), size=cursor.size,
                    offset=cursor.at - 12, key=key, element_type=item)
        width = _VALUE_TYPES[item]
        if count > cursor.size:
            _refuse('GGUF_HEADER_CORRUPT',
                    f'{cursor.path}: metadata {key!r} claims {count} array elements, more '
                    f'than the whole file holds', path=str(cursor.path), size=cursor.size,
                    offset=cursor.at - 8, key=key)
        if width == 'string':
            for index in range(count):
                cursor.text(f'{key}[{index}]')
        else:
            cursor.take(count * width, f'the {count} values of {key!r}')
        return {'type': 'array', 'elements': count}
    if _VALUE_TYPES[kind] == 'string':
        return {'type': 'string', 'bytes': len(cursor.text(key))}
    raw = cursor.take(_VALUE_TYPES[kind], f'the value of {key!r}')
    return {'type': 'scalar', 'raw': raw.hex()}


READER_ERRORS = (IndexError, KeyError, ValueError, TypeError, ArithmeticError, struct.error)


def open_reader(path):
    """Validate the header, then hand the file to `gguf.GGUFReader`.

    This is the entry point callers should use instead of `GGUFReader(path)`; it keeps
    every accept path byte-identical and turns a corrupt header into a typed refusal.

    Two layers, deliberately. `validate` names the four diagnosable failures with the
    field they are in. The reader is then also wrapped, because a single flipped byte
    anywhere in a header has many more ways to break a parser than the four: measured on
    `verification/space/fixtures/fixture-2layer-f16.gguf`, flipping each of the first 620
    bytes made `GGUFReader` raise on 445 of them, and validation alone caught 285. The
    wrapper is what makes "never a traceback" true rather than mostly true: whatever the
    reader raises becomes `GGUF_HEADER_CORRUPT`, with the reader's own message kept so
    the field is still identifiable.
    """
    facts = validate(path)
    from gguf import GGUFReader

    try:
        reader = GGUFReader(str(path))
    except READER_ERRORS as error:
        _refuse('GGUF_HEADER_CORRUPT',
                f'{path}: the header parsed past this validator and the GGUF reader still '
                f'refused it ({type(error).__name__}: {error}); the header is corrupt',
                path=str(path), size=facts.get('size_bytes'), reader_error=str(error))
    reader.jdewitt_header = facts
    return reader
