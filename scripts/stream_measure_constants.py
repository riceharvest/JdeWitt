#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure ``WORK_BYTES_PER_ELEMENT``: the peak heap per logical element, per codec.

The streaming writer sizes its tile from a per-element constant, and a constant that is
guessed is a bound that is wrong. This script measures it the only way that is
defensible: it runs the *real* streaming path (``stream.stream_apply``) on a real GGUF
at three tensor sizes, takes the slope between the extremes so the size-independent
fixed term cancels, and prints the measured slope next to the constant the module ships.

The slope is what goes into ``WORK_BYTES_PER_ELEMENT`` (rounded up). The fixed term is
what goes into ``FIXED_WORK_BYTES``. Both are printed so a reader can reproduce the table
in STREAMING.md instead of trusting it.

Measurement uses ``tracemalloc`` (``measure_allocations=True``), which is why each run
here is uncapped: the tracer's own records live in the data segment ``RLIMIT_DATA``
would be capping. The cap is proven separately, on the uncapped instrument, by
``scripts/stream_check.py``.

    python3 scripts/stream_measure_constants.py             # every codec this build edits
    python3 scripts/stream_measure_constants.py Q4_K Q6_K   # just these

Exit 0 always: this is a measurement, not a gate. A codec gguf-py cannot pack at the
sizes used here is reported as skipped with the reason.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jdewitt import stream                     # noqa: E402
from jdewitt.quants import CODECS              # noqa: E402

# Three sizes spanning 4x, so the slope is dominated by the per-element term and the
# fixed term is what the intercept measures.
SIZES = (65_536, 131_072, 262_144)
COLUMNS = 1024


def _gguf():
    import gguf
    return gguf


def _build(path, codec, total, columns, seed=4):
    """One tensor of `total` elements, `columns` wide, quantized with this build."""
    gguf = _gguf()
    bs, els, encode, _decode = CODECS[codec]
    if columns % els:
        columns = els * max(1, columns // els)
    rows = total // columns
    if rows < 1 or total % columns:
        raise ValueError(f'{total} elements is not whole rows of {columns}')
    rng = np.random.default_rng(seed)
    array = rng.normal(0, 0.05, (rows, columns)).astype(np.float32)
    raw = np.asarray(encode(array.reshape(-1)), dtype=np.uint8)
    per_row = raw.size // rows
    if path.exists():
        path.unlink()
    writer = gguf.GGUFWriter(str(path), 'llama')
    writer.add_tensor('blk.0.w.weight', raw.reshape(rows, per_row),
                      raw_shape=(rows, per_row),
                      raw_dtype=getattr(gguf.GGMLQuantizationType, codec))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return array


def measure(codec, work, seed=4):
    """(slope, intercept, points) for one codec, or raise with the reason it cannot."""
    points = []
    for total in SIZES:
        path = work / f'{codec}_{total}.gguf'
        array = _build(path, codec, total, COLUMNS, seed)
        report = stream.stream_apply(path, {'blk.0.w.weight': (array * 0.05).astype(np.float32)},
                                     budget_bytes=256 << 20, measure_allocations=True)
        memory = report['memory']
        traced = memory.get('traced_peak_bytes')
        if traced is None:
            raise RuntimeError('tracemalloc unavailable; cannot measure allocations')
        points.append((total, traced))
        stream.stream_revert(path, report['revert_sidecar'], report['journal'])
        path.unlink(missing_ok=True)
    (t0, p0), (_t1, _p1), (t2, p2) = points
    slope = (p2 - p0) / (t2 - t0)
    intercept = p2 - slope * t2
    return slope, intercept, points


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Measure the per-element streaming working set for each codec.')
    parser.add_argument('codecs', nargs='*', help='codec names; default every one this build edits')
    parser.add_argument('--json', action='store_true', help='emit one JSON document')
    args = parser.parse_args(argv)

    names = args.codecs or sorted(CODECS)
    work = Path(tempfile.mkdtemp(prefix='jdewitt-measure-'))
    rows = []
    try:
        for codec in names:
            if codec not in CODECS:
                rows.append({'codec': codec, 'skipped': 'not a codec in this build'})
                continue
            try:
                slope, intercept, points = measure(codec, work)
            except Exception as exc:               # noqa: BLE001 - a codec that cannot be packed
                rows.append({'codec': codec,
                             'skipped': f'{type(exc).__name__}: {str(exc)[:120]}'})
                continue
            measured = round(float(slope), 1)
            rows.append({'codec': codec, 'measured_bytes_per_element': measured,
                         'constant_in_module': stream.WORK_BYTES_PER_ELEMENT.get(codec),
                         'fixed_term_bytes': int(intercept),
                         'points': [{'elements': t, 'traced_peak_bytes': p} for t, p in points],
                         'constant_is_upper_bound': (
                             stream.WORK_BYTES_PER_ELEMENT.get(codec) is not None
                             and stream.WORK_BYTES_PER_ELEMENT[codec] >= measured)})
    finally:
        shutil.rmtree(work, ignore_errors=True)

    if args.json:
        import json
        print(json.dumps({'sizes_elements': list(SIZES), 'columns': COLUMNS,
                          'fixed_term_in_module': stream.FIXED_WORK_BYTES,
                          'rows': rows}, indent=2))
        return 0

    print('streaming working set per element — measured by tracemalloc on the real path')
    print(f'sizes: {", ".join(f"{s:,}" for s in SIZES)} elements; {COLUMNS} columns')
    print(f'fixed term in module: {stream.FIXED_WORK_BYTES:,} bytes '
          f'(the intercepts below should be a similar order)\n')
    print(f'{"codec":6s} {"measured":>9s} {"constant":>9s} {"holds?":>7s} {"intercept":>10s}')
    for row in rows:
        if 'skipped' in row:
            print(f'{row["codec"]:6s} {"skipped":>9s}   {row["skipped"]}')
            continue
        print(f'{row["codec"]:6s} {row["measured_bytes_per_element"]:>9.1f} '
              f'{(row["constant_in_module"] or 0):>9d} '
              f'{("yes" if row["constant_is_upper_bound"] else "NO"):>7s} '
              f'{row["fixed_term_bytes"]:>10,}')
    bad = [row for row in rows
           if row.get('constant_in_module') is not None and not row.get('constant_is_upper_bound')]
    if bad:
        print(f'\n{len(bad)} constant(s) are below the measured slope: '
              f'{", ".join(row["codec"] for row in bad)}. Raise them in '
              f'jdewitt/stream.py or a tile will overrun its bound.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
