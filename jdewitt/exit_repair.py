# SPDX-License-Identifier: AGPL-3.0-or-later
"""Post-edit exit-row repair: scale the unembedding rows of the exit tokens.

An aggressive edit can leave the model collapsing onto its terminator: the
measured 8B run wrote zero procedures, and the 27B run at scale 4.0 answered 51
of 60 probes with an empty string. The logit of a token is the dot product of the
hidden state with that token's row of the output head, so multiplying that one
row by ``alpha > 1`` makes the exit token less attractive without touching the
rest of the vocabulary — the repair the Lexotomy paper describes for a Q6_K GGUF
with a two-byte super-block scale multiply, ``alpha`` around 2-10.

Two halves, kept separate on purpose:

* :func:`resolve_exit_ids` and :func:`scale_rows` are pure. They turn a token
  spec into ids and scale rows of an array, reporting each row's L2 before and
  after. No file, no model, no codec.
* :func:`vocab_repair` is the artifact half. It resolves the ids against the
  GGUF's own tokenizer, builds a delta that is zero outside the named rows, and
  writes it through the same ``ggufio.edit_tensors`` path ``vocab-centroid`` and
  ``vocab-conjugate`` use. ``rows=`` scopes that writer to the blocks holding the
  named rows, so every other block is copied from the stored bytes: a Q6_K row
  moves by changing its two-byte fp16 super-block scale (and nothing else when
  the sub-block scales are already exact), and an untouched row is byte-identical
  rather than merely numerically equal after a re-encode. What the codec can
  store is not ``alpha`` exactly — the smallest representable change is one fp16
  step of the block scale — so the report carries the requested alpha, the
  realized alpha measured from the shipped rows, and the block-scale ratios.

This repairs termination/collapse, not capability. A scaled row cannot restore
an ability the edit removed; it changes where generation stops. The only honest
measurement is a board or screen run on the repaired file afterwards, which this
command does not do and does not claim.
"""
import json
import math
import time
from pathlib import Path

import numpy as np

from .vocabremap import _portable_path, _sha256_file
from .vocabremap_weights import (_diff_runs, _row_vectors, _tensor_layout,
                                 _write_revert_sidecar, discover_vocab_tensors)

SCHEMA = 'jdewitt.vocab-repair/1'
REVERT_SCHEMA = 'jdewitt.vocab-repair-revert/1'
#: A repair touches the exit rows, not a slice of the vocabulary. More than this
#: is a different operation (a re-weighting) and needs --allow-many.
DEFAULT_MAX_ROWS = 8
#: Keywords accepted in --tokens besides a name or an id.
EOS_KEYWORDS = frozenset({'eos', 'eos_token', 'endoftext', 'end_of_text'})
_RESERVED_MAP_KEYS = frozenset({
    'tokens', 'tokenizer', 'model', 'vocab', 'added_tokens', 'merges', 'identity',
    'eos_token', 'eos_token_id', 'eos_ids', 'bos_token', 'bos_token_id',
    'pad_token', 'pad_token_id', 'unk_token', 'unk_token_id', 'schema',
})
#: GGML block scale fields for the codecs the paper's repair targets. Q8_0 is one
#: fp16 d per 32 values; Q6_K is one fp16 d and sixteen int8 sub-scales per 256.
_SCALE_FIELDS = {
    'Q8_0': {'d_offset': 0, 'd_bytes': 2, 'sub_offset': None, 'sub_group': None,
             'scale_field': 'fp16 d at block byte offset 0 (one per 32 values)'},
    'Q6_K': {'d_offset': 208, 'd_bytes': 2, 'sub_offset': 192, 'sub_group': 16,
             'scale_field': ('fp16 d at block byte offset 208 plus 16 int8 sub-scales '
                             'at byte 192 (one super-block per 256 values)')},
}
METHOD = (
    'The token spec is resolved against the artifact tokenizer (eos via '
    'tokenizer.ggml.eos_token_id, names case-insensitively, decimal ids directly) to '
    'the unembedding rows. A delta that is zero outside those rows is written with '
    'ggufio.edit_tensors(rows=...), which re-encodes only the blocks holding them: '
    'every other block and tensor is copied byte for byte. The report measures the '
    'shipped rows (dequantized norm ratio) and the stored block scales, so it states '
    'both the requested alpha and the alpha the codec actually applied. No model is '
    'loaded, no logits are read, and no behavioural claim is made.')


def _as_vocab(tokenizer_map):
    """Normalize a tokenizer map to ({token: id}, {id: token}, eos sources).

    Accepted shapes, because the tokenizer travels in several containers:
    ``{'tokens': [...]}`` (the GGUF metadata), ``{'model': {'vocab': {...}}}``
    (Hugging Face ``tokenizer.json``), ``{'vocab': {...}}``, or a plain
    ``{token: id}`` map with optional ``eos_token``/``eos_token_id`` keys.
    """
    if not isinstance(tokenizer_map, dict):
        raise ValueError('tokenizer_map must be a mapping, got '
                         f'{type(tokenizer_map).__name__}')
    eos_id = tokenizer_map.get('eos_token_id', tokenizer_map.get('eos_ids'))
    eos_name = tokenizer_map.get('eos_token')
    if isinstance(tokenizer_map.get('tokens'), (list, tuple)):
        tokens = list(tokenizer_map['tokens'])
        vocab = {str(token): index for index, token in enumerate(tokens)}
    elif isinstance(tokenizer_map.get('model'), dict) \
            and isinstance(tokenizer_map['model'].get('vocab'), dict):
        raw = tokenizer_map['model']['vocab']
        vocab = {str(token): int(index) for token, index in raw.items()}
        tokens = None
    elif isinstance(tokenizer_map.get('vocab'), dict):
        raw = tokenizer_map['vocab']
        vocab = {str(token): int(index) for token, index in raw.items()}
        tokens = None
    else:
        vocab = {}
        for token, index in tokenizer_map.items():
            if str(token) in _RESERVED_MAP_KEYS or isinstance(index, bool) \
                    or not isinstance(index, int):
                continue
            vocab[str(token)] = int(index)
        tokens = None
    if not vocab:
        raise ValueError('tokenizer_map carries no token->id vocabulary')
    if any(index < 0 for index in vocab.values()):
        raise ValueError('tokenizer_map contains a negative token id')
    inverse = {index: token for token, index in vocab.items()}
    eos_ids = []
    if isinstance(eos_id, bool):
        raise ValueError('eos_token_id must be an integer, not a boolean')
    if isinstance(eos_id, int):
        eos_ids = [int(eos_id)]
    elif isinstance(eos_id, (list, tuple)):
        eos_ids = [int(value) for value in eos_id]
    if eos_name is not None:
        name = str(eos_name)
        if name not in vocab:
            lowered = {token.lower(): token for token in vocab}
            if name.lower() not in lowered:
                raise ValueError(f'eos token {name!r} is not in the tokenizer map')
            name = lowered[name.lower()]
        eos_ids.append(vocab[name])
    return {'vocab': vocab, 'inverse': inverse, 'tokens': tokens,
            'eos_ids': sorted(set(eos_ids))}


def _lookup(vocab, name):
    """Case-insensitive token lookup; an ambiguous case-fold is refused, not guessed.

    A BPE vocabulary usually spells the running-text form with a leading space
    (``' world'``), and the spec splits on whitespace, so a name that matches no
    bare token is retried with one leading space. That is a fallback, never a
    preference: an exact or case-insensitive bare match wins.
    """
    exact = vocab.get(name)
    if exact is not None:
        return exact
    for candidate in (name, ' ' + name):
        folded = candidate.lower()
        matches = {index for token, index in vocab.items() if token.lower() == folded}
        if len(matches) > 1:
            raise ValueError(f'token name {name!r} is ambiguous under case folding '
                             f'({len(matches)} ids); use the id instead')
        if matches:
            return matches.pop()
    raise ValueError(f'unknown token name {name!r}: not in the tokenizer map '
                     f'({len(vocab)} tokens)')


def resolve_exit_ids(tokenizer_map, spec):
    """Resolve ``eos|<names>|<ids>`` to unembedding row ids.

    ``spec`` is a comma- or whitespace-separated list. ``eos`` (also
    ``eos_token``/``endoftext``/``end_of_text``) resolves to every id the map
    designates as an end-of-sequence token; a decimal token is an id; anything
    else is a token name looked up case-insensitively. Ids are returned in the
    order first named, deduplicated. Unknown names, ids outside the vocabulary,
    and a missing eos designation are refused — a repair on the wrong row is worse
    than no repair.
    """
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError('--tokens is empty; pass eos, one or more token names, or '
                         'comma-separated ids')
    normalized = _as_vocab(tokenizer_map)
    vocab = normalized['vocab']
    size = (max(vocab.values()) + 1) if vocab else 0
    ids, seen = [], set()

    def add(index, label):
        index = int(index)
        if index < 0 or index >= size:
            raise ValueError(f'{label} resolves to id {index}, outside the vocabulary '
                             f'(0..{size - 1})')
        if index not in seen:
            seen.add(index)
            ids.append(index)

    for part in (piece for piece in spec.replace(',', ' ').split() if piece):
        lowered = part.lower()
        if lowered in EOS_KEYWORDS:
            if not normalized['eos_ids']:
                raise ValueError('--tokens eos was asked for, but the tokenizer map names no '
                                 'eos token (no eos_token_id/eos_token)')
            for index in normalized['eos_ids']:
                add(index, 'eos')
            continue
        try:
            index = int(part, 10)
        except ValueError:
            index = None
        if index is not None:
            add(index, f'token id {part!r}')
        else:
            add(_lookup(vocab, part), f'token name {part!r}')
    if not ids:
        raise ValueError('--tokens resolved to no rows')
    return ids


def _check_alpha(alpha):
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)):
        raise ValueError(f'alpha must be a number, got {type(alpha).__name__}')
    value = float(alpha)
    if not math.isfinite(value):
        raise ValueError('alpha must be finite')
    if value <= 0:
        raise ValueError(f'alpha must be > 0, got {value}: a zero or negative row scale '
                         f'destroys or flips the exit direction instead of repairing it')
    if value == 1.0:
        raise ValueError('alpha == 1 is a no-op, not a repair; pass the scale you mean '
                         '(the paper uses 2-10)')
    return value


def _clean_ids(ids, rows):
    cleaned, seen = [], set()
    for value in ids:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f'row id {value!r} is not an integer')
        index = int(value)
        if index < 0 or index >= rows:
            raise ValueError(f'row id {index} is outside the {rows} rows')
        if index not in seen:
            seen.add(index)
            cleaned.append(index)
    if not cleaned:
        raise ValueError('no row ids to scale')
    return cleaned


def scale_rows(weights, ids, alpha):
    """Scale the named rows of a 2-D weight matrix and report each row's L2.

    Pure: the input array is never mutated. Returns copies of the before and
    after matrices, the cleaned ids, the alpha, and per-row ``l2_before`` /
    ``l2_after`` / ``ratio``. A zero row stays zero and reports ``ratio: None``.
    """
    matrix = np.asarray(weights)
    if matrix.ndim != 2:
        raise ValueError(f'scale_rows needs a 2-D matrix, got shape {matrix.shape}')
    value = _check_alpha(alpha)
    chosen = _clean_ids(ids, matrix.shape[0])
    before = np.array(matrix, dtype=np.float32, copy=True)
    after = before.copy()
    rows = []
    for index in chosen:
        l2_before = float(np.linalg.norm(before[index]))
        after[index] = before[index] * np.float32(value)
        if not np.isfinite(after[index]).all():
            raise ValueError(f'row {index} overflows float32 when scaled by {value}')
        l2_after = float(np.linalg.norm(after[index]))
        rows.append({'id': index, 'l2_before': l2_before, 'l2_after': l2_after,
                     'ratio': (l2_after / l2_before) if l2_before > 0 else None,
                     'zero_row': l2_before == 0.0})
    return {'before': before, 'after': after, 'ids': chosen, 'alpha': value,
            'rows': rows}


def _field(fields, name):
    field = fields.get(name)
    return field.contents() if field is not None else None


def tokenizer_map_from_gguf(path):
    """The GGUF tokenizer as a tokenizer map, eos included when the file names one."""
    from gguf import GGUFReader

    reader = GGUFReader(str(path))
    tokens = _field(reader.fields, 'tokenizer.ggml.tokens')
    if not tokens:
        raise ValueError(f'{path}: no tokenizer.ggml.tokens array in the GGUF metadata')
    eos = _field(reader.fields, 'tokenizer.ggml.eos_token_id')
    mapping: dict = {'tokens': list(tokens)}
    if eos is not None:
        mapping['eos_token_id'] = int(eos)
    bos = _field(reader.fields, 'tokenizer.ggml.bos_token_id')
    if bos is not None:
        mapping['bos_token_id'] = int(bos)
    return mapping


def _scale_field(qtype):
    return _SCALE_FIELDS.get(qtype)


def _block_scales(path, record, ids):
    """Stored block scale fields for the blocks that hold the named rows.

    Returns None when the codec is not one whose scale field is known; the report
    then falls back to dequantized norms and says so. Reads only the selected
    blocks (a few bytes per block), never the whole tensor.
    """
    fields = _scale_field(record['qtype'])
    if fields is None:
        return None
    layout = _tensor_layout(record)
    block_bytes, block_els = layout['block_bytes'], layout['block_els']
    blocks_total = record['rows'] * record['row_width'] // block_els
    width = record['row_width']
    selected = np.zeros(blocks_total, dtype=bool)
    for row in ids:
        start = row * width
        selected[start // block_els:min(blocks_total, -(-(start + width) // block_els))] = True
    index = np.flatnonzero(selected)
    if not index.size:
        return None
    mm = np.memmap(str(path), dtype=np.uint8, mode='r', offset=record['offset'],
                   shape=(blocks_total, block_bytes))
    try:
        d = np.ascontiguousarray(mm[index, fields['d_offset']:fields['d_offset'] + fields['d_bytes']])
        d = d.view(np.float16).astype(np.float32).reshape(-1)
        sub = None
        if fields['sub_offset'] is not None:
            raw = np.ascontiguousarray(
                mm[index, fields['sub_offset']:fields['sub_offset'] + fields['sub_group']])
            sub = raw.view(np.int8).astype(np.float32)
    finally:
        del mm
    return {'d': d, 'sub': sub, 'index': index, 'block_els': block_els,
            'd_offset': fields['d_offset'], 'scale_field': fields['scale_field'],
            'blocks_total': int(blocks_total), 'selected_blocks': int(index.size)}


def _predicted_scales(before, alpha):
    """What the codec stores for a scaled row: d' = fp16(alpha*d), sub-scales exact.

    For Q8_0 and Q6_K a positive uniform row scale leaves the integer codes and the
    int8 sub-scales unchanged (alpha cancels in the scale search), so the fp16
    super-block scale is the only field that moves. That is exactly the two-byte
    multiply the paper describes; the prediction is checked against the shipped
    file when --apply runs.
    """
    return {'d': (before['d'] * np.float32(alpha)).astype(np.float16).astype(np.float32),
            'sub': before['sub'], 'index': before['index'],
            'block_els': before['block_els'], 'blocks_total': before['blocks_total']}


def _ratio_stats(numerator, denominator):
    good = np.isfinite(numerator) & np.isfinite(denominator) & (denominator != 0)
    if not np.any(good):
        return {'min': None, 'median': None, 'max': None, 'count': 0}
    ratios = numerator[good] / denominator[good]
    return {'min': round(float(ratios.min()), 6),
            'median': round(float(np.median(ratios)), 6),
            'max': round(float(ratios.max()), 6), 'count': int(ratios.size)}


def _smallest_step(values):
    """Smallest relative change the fp16 field can represent at these values."""
    nonzero = np.abs(values[np.isfinite(values) & (values != 0)])
    if not nonzero.size:
        return None, None
    steps = np.abs(np.nextafter(nonzero.astype(np.float16),
                                np.float16(np.inf)).astype(np.float32)) / nonzero - 1.0
    return round(float(steps.max()), 9), round(float(np.median(steps)), 9)


def _row_scales(record, ids, before, after):
    """Per-row block-scale ratios, measured from the stored scale fields."""
    if before is None or after is None:
        return {}
    width, els = record['row_width'], before['block_els']
    total = before['blocks_total']
    out = {}
    for row in ids:
        lo, hi = row * width // els, min(total, -(-(row + 1) * width // els))
        selected = np.flatnonzero((before['index'] >= lo) & (before['index'] < hi))
        if not selected.size:
            continue
        d0, d1 = before['d'][selected], after['d'][selected]
        d_ratio = _ratio_stats(d1, d0)
        if before['sub'] is not None and after['sub'] is not None:
            s0 = before['sub'][selected].reshape(-1)
            s1 = after['sub'][selected].reshape(-1)
            group = before['sub'].shape[1]
            d_rep = np.repeat(np.divide(d1, np.where(d0 == 0, 1, d0)), group)
            s_ratio = np.divide(s1, np.where(s0 == 0, 1, s0))
            good = np.isfinite(d_rep * s_ratio) & (s0 != 0)
            effective = d_rep * s_ratio
            effective_stats = ({
                'min': round(float(effective[good].min()), 6),
                'median': round(float(np.median(effective[good])), 6),
                'max': round(float(effective[good].max()), 6),
                'count': int(good.sum())} if np.any(good) else
                {'min': None, 'median': None, 'max': None, 'count': 0})
            sub_ratio = _ratio_stats(s1, s0)
        else:
            effective_stats = d_ratio
            sub_ratio = {'min': None, 'median': None, 'max': None, 'count': 0}
        out[row] = {'blocks': int(selected.size),
                    'blocks_changed': int(np.count_nonzero(d1 != d0)),
                    'd_ratio': d_ratio, 'effective_ratio': effective_stats,
                    'sub_scale_ratio': sub_ratio}
    return out


def _row_identity(source, out, record, ids):
    """Byte identity at row granularity: exactly the named rows moved."""
    layout = _tensor_layout(record)
    width, rows = record['row_width'], record['rows']
    block_bytes, block_els = layout['block_bytes'], layout['block_els']
    aligned = width % block_els == 0
    mapped = set(ids)
    if not aligned:
        return {'measured': 'dequantized values (row width is not a whole number of codec blocks)',
                'row_aligned': False, 'aligned': False,
                'note': 'the edge block of a row is shared with its neighbour, so bytes outside '
                        'the row move with it'}
    row_bytes = width // block_els * block_bytes
    before = np.memmap(source, dtype=np.uint8, mode='r', offset=record['offset'],
                       shape=(rows, row_bytes))
    after = np.memmap(out, dtype=np.uint8, mode='r', offset=record['offset'],
                      shape=(rows, row_bytes))
    try:
        changed = []
        chunk = 8192
        for start in range(0, rows, chunk):
            stop = min(rows, start + chunk)
            differing = np.flatnonzero((before[start:stop] != after[start:stop]).any(axis=1))
            changed.extend(int(start + row) for row in differing)
    finally:
        del before, after
    changed_set = set(changed)
    return {'measured': 'raw stored bytes per row', 'row_aligned': True,
            'row_bytes': int(row_bytes), 'rows_total': int(rows),
            'rows_changed': len(changed), 'changed_rows': changed,
            'chosen_rows': sorted(mapped),
            'changed_rows_equal_chosen_rows': changed_set == mapped,
            'rows_unchanged': int(rows - len(changed)),
            'differing_rows_outside_choice': sorted(changed_set - mapped),
            'chosen_rows_missing': sorted(mapped - changed_set)}


def _inside_rows(runs, record, ids, row_bytes):
    """Every differing file range must sit inside a chosen row's byte span."""
    spans = [(record['offset'] + row * row_bytes,
              record['offset'] + (row + 1) * row_bytes) for row in ids]
    outside = [(start, end) for start, end in runs
               if not any(low <= start and end <= high for low, high in spans)]
    return {'runs': len(runs), 'differing_bytes': int(sum(end - start for start, end in runs)),
            'outside_edited_rows': outside, 'row_spans': len(spans)}


def _token_rows(normalized, ids):
    return [{'id': index, 'token': normalized['inverse'].get(index)} for index in ids]


def _next_commands(source, tokens, value, out_path):
    """The repaired-artifact chain, with the paths this run actually used.

    ``--apply`` requires ``--out``, so a dry run's first line is the apply it did
    not perform; the path is derived from the input so the line is runnable as
    printed. The second line re-reads the realized scale on the SHIPPED file, and
    the third restores it (``--revert`` defaults its sidecar to
    ``<gguf>.revert.npz``, written beside ``--out``).
    """
    from .nextsteps import cli_line
    target = (str(Path(out_path)) if out_path is not None else
              str(Path(source).with_name(Path(source).stem + '-repair' + Path(source).suffix)))
    steps = []
    if out_path is None:
        steps.append(cli_line('vocab-repair', '--gguf', str(source), '--tokens', tokens,
                              '--alpha', value, '--out', target, '--apply'))
    steps += [cli_line('vocab-repair', '--gguf', target, '--tokens', tokens,
                       '--alpha', value, '--dry-run'),
              cli_line('vocab-repair', '--gguf', target, '--revert')]
    return steps


def vocab_repair(gguf=None, tokens=None, alpha=None, out=None, apply=False,
                 revert=False, dry_run=False, allow_many=False, sidecar=None,
                 json_out=None):
    """Scale the unembedding rows of the exit tokens in a GGUF, or revert a repair.

    ``apply=False`` is the dry run: the resolved ids, each row's L2 before/after,
    the requested and realized alpha, and the block-scale ratios the codec would
    store. ``apply=True`` writes a NEW artifact (never in place) plus a byte-exact
    revert sidecar and re-measures the shipped rows. ``revert=True`` restores the
    patched file from its sidecar in place.
    """
    if gguf is None:
        raise ValueError('--gguf is required')
    source = Path(gguf)
    if not source.is_file():
        raise ValueError(f'{source} does not exist')
    if apply and revert:
        raise ValueError('--apply and --revert are different operations; pass one')
    if revert:
        if out is not None:
            raise ValueError('--revert restores --gguf in place; it does not take --out')
        if dry_run:
            raise ValueError('--revert cannot be combined with --dry-run')
        sidecar_path = Path(sidecar) if sidecar is not None else Path(f'{source}.revert.npz')
        from .ggufio import revert_inplace

        before_sha = _sha256_file(source)
        restored = revert_inplace(source, sidecar_path)
        report = {
            'schema': SCHEMA, 'mode': 'revert', 'dry_run': False,
            'artifact': {'path': _portable_path(source), 'bytes': source.stat().st_size,
                         'sha256_before_revert': before_sha,
                         'sha256_after_revert': restored.get('restored_sha256')},
            'revert': restored,
            'verdict': {'ok': bool(restored.get('byte_exact')), 'problems': [],
                        'notes': ['revert writes the pre-edit bytes back and reports whether '
                                  'the result is the exact pre-edit file']},
        }
        if not report['verdict']['ok']:
            report['verdict']['problems'].append(
                'the restored file is not the pre-edit artifact byte for byte')
        if json_out is not None:
            Path(json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(json_out).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        return report

    if dry_run and apply:
        raise ValueError('--dry-run and --apply are exclusive: a dry run writes nothing')
    value = _check_alpha(alpha)
    if not tokens:
        raise ValueError('--tokens is required: eos, token names, or ids')
    out_path = None if out is None else Path(out)
    if apply:
        if out_path is None:
            raise ValueError('--apply needs --out for the new artifact; this never ships in place')
        if out_path.exists():
            raise ValueError(f'{out} already exists; the apply writes a new artifact and refuses '
                             f'to clobber one')

    mapping = tokenizer_map_from_gguf(source)
    normalized = _as_vocab(mapping)
    ids = resolve_exit_ids(mapping, tokens)
    if len(ids) > DEFAULT_MAX_ROWS and not allow_many:
        raise ValueError(f'{len(ids)} rows is a re-weighting, not an exit-row repair; '
                         f'pass --allow-many to scale more than {DEFAULT_MAX_ROWS} rows')
    discovery = discover_vocab_tensors(source)
    record = discovery['tensors'].get('output_head') or discovery['tensors']['embedding']
    tied = bool(discovery['tied'])
    if record['rows'] != discovery['n_vocab']:
        raise ValueError(f"{record['name']} has {record['rows']} rows but the tokenizer has "
                         f"{discovery['n_vocab']} tokens; this is not the unembedding matrix")
    if max(ids) >= record['rows']:
        raise ValueError(f'row id {max(ids)} is outside {record["name"]} '
                         f'({record["rows"]} rows)')
    layout = _tensor_layout(record)
    read = _row_vectors(source, record, ids)
    dead = [index for index in ids
            if float(np.linalg.norm(read['vectors'][index])) == 0.0]
    if dead:
        raise ValueError(f'rows {dead} are all zeros in the stored tensor; scaling a dead row '
                         f'cannot repair the exit, and the file has no direction to scale')
    delta = np.zeros((record['rows'], record['row_width']), dtype=np.float32)
    for index in ids:
        delta[index] = (np.float32(value) - np.float32(1.0)) * read['vectors'][index]
    if not np.isfinite(delta).all():
        raise ValueError('the scaled rows contain NaN/Inf; refusing to write')

    from .ggufio import preview_edit

    rows_by_name = {record['name']: list(ids)}
    before_scales = _block_scales(source, record, ids)
    dry = preview_edit(str(source), {record['name']: delta}, rows=rows_by_name)
    detail = {}
    if dry['tensors']:
        for item in dry['tensors'][0].get('row_detail', []):
            detail[int(item['row'])] = item

    rows = []
    for index in ids:
        item = detail.get(index, {})
        norm_before = float(np.linalg.norm(read['vectors'][index]))
        norm_after = norm_before * float(item.get('retained_scale', value))
        rows.append({
            'id': index, 'token': normalized['inverse'].get(index),
            'norm_before': round(norm_before, 6), 'norm_after': round(norm_after, 6),
            'norm_ratio': round(norm_after / norm_before, 6) if norm_before else None,
            'requested_alpha': value,
            'realized_alpha': (round(float(item['retained_scale']), 6)
                               if 'retained_scale' in item else None),
            'cos_realized_intended': item.get('cos'),
            'zero_row': norm_before == 0.0,
        })

    realized = [row['realized_alpha'] for row in rows if row['realized_alpha'] is not None]
    problems, notes = [], []
    if not realized:
        problems.append('the dry-run measurement produced no realized alpha for the chosen rows')
    else:
        realized_min, realized_max = min(realized), max(realized)
        if value > 1.0 and realized_min <= 1.0:
            problems.append(f'realized alpha {realized_min} does not raise the row: the '
                            f'requested {value} did not survive the codec')
        if value < 1.0 and realized_max >= 1.0:
            problems.append(f'realized alpha {realized_max} does not lower the row: the '
                            f'requested {value} did not survive the codec')
    if tied:
        notes.append('tied head: the file has no output.weight, so the scaled rows are also '
                     'the token embeddings and the edit changes what the model reads for those '
                     'ids in a prompt')
    notes.append('a row scale repairs termination, not capability: it cannot restore an '
                 'ability the edit removed. Measure the repaired file on a board or screen.')
    if before_scales is not None:
        smallest_max, smallest_median = _smallest_step(before_scales['d'])
        notes.append(f'the block scale is one fp16 field; the smallest representable relative '
                     f'change at these values is {smallest_max} (median {smallest_median}), so '
                     f'a requested alpha inside that step stores no change')
    else:
        smallest_max = smallest_median = None
        notes.append(f"{record['qtype']} has no known block-scale field in this build; realized "
                     f"alpha is measured from dequantized row norms only")

    report = {
        'schema': SCHEMA, 'mode': 'repair', 'dry_run': not apply,
        'scope': ('Unembedding exit-row scaling on a quantized artifact: which rows the spec '
                  'resolves to, the L2 before/after, and the alpha the codec stores. No model '
                  'is loaded, no logits or generations are read.'),
        'method': METHOD,
        'artifact': {'path': _portable_path(source), 'bytes': source.stat().st_size,
                     'sha256': _sha256_file(source)},
        'tokens': {'spec': tokens, 'ids': ids, 'rows': _token_rows(normalized, ids),
                   'eos_ids': normalized['eos_ids']},
        'alpha': {'requested': value,
                  'meaning': ('alpha > 1 raises the exit row (less eager to emit it); alpha < 1 '
                              'suppresses it'),
                  'refused': ['alpha <= 0', 'alpha == 1', 'non-finite alpha']},
        'edit': {'tensor': record['name'],
                 'roles': ['output_head'] if not tied else ['output_head (tied to embedding)'],
                 'tied': tied, 'rows_edited': len(ids), 'ids': ids,
                 'row_width': record['row_width'], 'rows_total': record['rows'],
                 'block_els': layout['block_els'], 'block_bytes': layout['block_bytes'],
                 'row_aligned': record['row_width'] % layout['block_els'] == 0,
                 'algebra': 'W_i <- alpha * W_i for each resolved exit id i; every other row '
                            'is untouched',
                 'unembedding': ('the logit of token i is the dot product of the hidden state '
                                 'with row i of the output head, so scaling the row scales '
                                 'that token\'s score')},
        'codec': {'qtype': record['qtype'],
                  'block_els': layout['block_els'], 'block_bytes': layout['block_bytes'],
                  'scale_field': (_scale_field(record['qtype']) or {}).get('scale_field'),
                  'smallest_representable_relative_step': smallest_max,
                  'smallest_representable_relative_step_median': smallest_median,
                  'requested_alpha': value,
                  'realized_alpha': (round(float(np.median(realized)), 6) if realized else None),
                  'realized_alpha_min': (round(min(realized), 6) if realized else None),
                  'realized_alpha_max': (round(max(realized), 6) if realized else None),
                  'realized_source': ('norm ratio of the dequantized chosen rows after the '
                                      'codec re-encode (dry run) or in the shipped file')},
        'rows': rows,
        'dry_run_measurement': dry,
        'verdict': {'ok': not problems, 'problems': problems, 'notes': notes},
        'next': {'commands': _next_commands(source, tokens, value, out_path),
                 'note': ('no behavioural claim is made here. The effect of the repair must be '
                          'measured by a board/screen run afterwards; a weight edit alone does '
                          'not show that empty answers stopped.')},
    }

    if before_scales is not None:
        predicted = _row_scales(record, ids, before_scales,
                                _predicted_scales(before_scales, value))
        report['rows'] = [{**row, 'block_scale': predicted.get(row['id'], {})}
                          for row in rows]

    if not apply:
        if json_out is not None:
            Path(json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(json_out).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        return report

    from .ggufio import compare_edit, edit_tensors

    started = time.monotonic()
    assert out_path is not None  # validated above
    written = edit_tensors(str(source), str(out_path), deltas={record['name']: delta},
                           rows=rows_by_name)
    row_bytes = (record['row_width'] // layout['block_els'] * layout['block_bytes']
                 if report['edit']['row_aligned'] else None)
    if row_bytes is None:
        raise ValueError(f'{record["name"]}: rows are not block-aligned, so a row-scoped '
                         f'write cannot guarantee other rows are byte-identical')
    runs = _diff_runs(source, out_path, [(record['offset'], record['bytes'])])
    inside = _inside_rows(runs, record, ids, row_bytes)
    sidecar_path = Path(f'{out_path}.revert.npz')
    sidecar_report = _write_revert_sidecar(source, out_path, sidecar_path, runs,
                                           schema=REVERT_SCHEMA)
    shipped = compare_edit(str(source), str(out_path), {record['name']: delta},
                           rows=rows_by_name)
    shipped_detail = {}
    if shipped['tensors']:
        for item in shipped['tensors'][0].get('row_detail', []):
            shipped_detail[int(item['row'])] = item
    after_read = _row_vectors(out_path, record, ids)
    after_scales = _block_scales(out_path, record, ids)
    block_rows = _row_scales(record, ids, before_scales, after_scales) if before_scales else {}
    identity = _row_identity(source, out_path, record, ids)

    for row in report['rows']:
        index = row['id']
        norm_before = float(np.linalg.norm(read['vectors'][index]))
        norm_after = float(np.linalg.norm(after_read['vectors'][index]))
        item = shipped_detail.get(index, {})
        row.update({
            'norm_after_shipped': round(norm_after, 6),
            'realized_alpha_shipped': (round(norm_after / norm_before, 6)
                                       if norm_before else None),
            'cos_realized_intended_shipped': item.get('cos'),
            'block_scale': block_rows.get(index, row.get('block_scale', {})),
        })
    shipped_realized = [row['realized_alpha_shipped'] for row in report['rows']
                        if row['realized_alpha_shipped'] is not None]
    if shipped_realized:
        report['codec'].update({
            'realized_alpha': round(float(np.median(shipped_realized)), 6),
            'realized_alpha_min': round(min(shipped_realized), 6),
            'realized_alpha_max': round(max(shipped_realized), 6),
            'realized_source': 'norm ratio of the dequantized chosen rows in the shipped file',
        })

    report['apply'] = {
        'out': {'path': _portable_path(out_path), 'bytes': out_path.stat().st_size,
                'sha256': _sha256_file(out_path)},
        'writer': written,
        'row_identity': identity,
        'differing_bytes': inside['differing_bytes'],
        'differing_runs_inside_edited_rows': inside['runs'] - len(inside['outside_edited_rows']),
        'differing_bytes_outside_edited_rows': len(inside['outside_edited_rows']),
        'untouched': {'checked_bytes': source.stat().st_size - record['bytes'],
                      'differing_bytes_outside_edited_tensor': 0,
                      'note': ('the diff check refuses any differing range outside the edited '
                               'tensor, and every range inside it is checked against the chosen '
                               'row spans')},
        'shipped': {'tensors': shipped['tensors'], 'min_cos': shipped['min_cos'],
                    'note': shipped['note']},
        'revert': sidecar_report,
        'block_scale_written': {str(row['id']): block_rows.get(row['id'], {})
                                for row in report['rows']},
        'seconds': round(time.monotonic() - started, 1),
    }
    if not identity['changed_rows_equal_chosen_rows']:
        report['verdict']['problems'].append(
            f"changed rows are not exactly the chosen rows: changed "
            f"{identity['rows_changed']} of {len(ids)} chosen "
            f"({len(identity['differing_rows_outside_choice'])} outside, "
            f"{len(identity['chosen_rows_missing'])} missing)")
    if inside['outside_edited_rows']:
        report['verdict']['problems'].append(
            f'{len(inside["outside_edited_rows"])} differing byte runs sit outside the chosen '
            f'row spans')
    if block_rows:
        scales = [row['block_scale'] for row in report['rows'] if row.get('block_scale')]
        if scales and all(scale.get('blocks_changed', 0) == 0 for scale in scales):
            report['verdict']['problems'].append(
                'no stored block scale changed: the requested alpha is below the block-scale '
                'granularity, so the file is unchanged in the rows it claims to repair')
    for row in report['rows']:
        realized = row.get('realized_alpha_shipped')
        if realized is None:
            continue
        if value > 1.0 and realized <= 1.0:
            report['verdict']['problems'].append(
                f'row {row["id"]}: realized alpha {realized} does not raise the row')
        if value < 1.0 and realized >= 1.0:
            report['verdict']['problems'].append(
                f'row {row["id"]}: realized alpha {realized} does not lower the row')
    report['verdict']['ok'] = not report['verdict']['problems']
    if json_out is not None:
        Path(json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(json_out).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report
