# SPDX-License-Identifier: AGPL-3.0-or-later
"""Merged arms of the in-place merge, read on the merged bytes, reverted exactly.

The phase gate wants four merged arms screened in under three minutes at zero
generated tokens. "Screened" is the row this script exists to measure: what the
MERGED artifact keeps, not what an adapter curve predicted. R8's recorded case
shows those numbers disagree (adapter delta_br 0.215 against merged 0.119,
ratio 0.553), and the adapter table would have shipped the wrong arm. So the
sweep can take its arms from a banked tune record, merge each one in place, read
the same three corpora on the merged bytes, and revert -- one command, one JSON,
the ranking question answered on the bytes the user serves.

  python scripts/merge_bench.py --artifact /mnt/ssd/models/spark/p2/bench.gguf \
      --axes /mnt/ssd/models/spark/p2/axes.pt --arms 4 \
      --tune-run /mnt/ssd/models/spark/p2/tune-merged/tune.json --with-ppl \
      --cache /mnt/ssd/models/spark/p2/dequant --jobs 16 \
      --with-serial-reference --json-out verification/p2/gate.json

One command, one JSON: artifact sha before and after every revert, tensors and
changed blocks, per-arm dequant/apply/requant/ppl seconds, each arm's
post_merge_sha256, both delta_br readings per arm (adapter from the record,
merged measured here on the same corpora and the same base), the two rankings,
the first pair that flips, `gates` (the verdict, named row by row), and `next`.
A failed gate exits 1.

How the split is measured. Production code has no timers, and this script does
not add any: it runs build_merged in its own process and, for the duration of
one arm, replaces the quantize/dequantize callables in jdewitt.quants.CODECS
with counting wrappers. ggufio._tensor_info hands those callables to the
in-place writer, which dequantizes each tensor once and quantizes each tile
once, so the two counters are exactly the codec cost of the arm. apply_s is the
remainder: the rank-1 projection arithmetic, block-change detection, file I/O
and the writer's closing sha256. The wrappers are restored before the arm
returns, so the readings and the revert below run on untouched codecs.

With --jobs > 1 the codec wrappers are inherited by each forked worker, so
the arm row's dequant_s and requant_s are the SUM of the workers' seconds:
how much codec work the arm did, not how long it took. total_s stays wall
clock at the merge, and the gate is on total_wall_s (the whole arm loop:
merge + readings + revert + the sha256 passes between them), never on the
summed worker seconds.

The readings are prefill-only: llama-perplexity scores a corpus in one forward
pass, so a four-arm screen generates nothing. They are taken with the merge in
place, before the revert, which is why total_wall_s includes them. ctx follows
the corpus (llama-perplexity needs >= 2x ctx tokens), the same rule tune uses.

The artifact is patched in place and then reverted through the writer's own
revert sidecar; the sweep refuses to report unless the sha256 comes back to the
byte-for-byte pre-merge value. It never starts a server and never produces a
token: the merge is numpy over GGUF bytes, the readings are one forward pass per
corpus, and the numbers it prints are wall-clock seconds, not model output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import time
from pathlib import Path

# The pinned Spark 1.7B Q4_K_M the R8 record was taken on. A copy of this file
# is what the bench patches; if the copy has drifted the measurement is about a
# different artifact, so the sha is checked before the first byte moves.
ART_SHA256 = '80ff5222ae51de055fe2e86b1ec4f6784c2f9db704ed3b043b97ce900d3a75ad'

# R8's recorded overstatement. Quoted in the JSON when this artifact's ranking
# does NOT flip: a null overturn means the phase gate is NOT met, and the
# citation is what a reader gets instead of an invented flip.
R8_OVERSTATEMENT = {
    'adapter_delta_br': 0.215,
    'merged_delta_br': 0.119,
    'ratio': 0.553,
    'source': 'docs/PLAN-NEXT.md "R8 verification of the shipped pick"',
    'reading': ('the adapter curve overstated the merged effect by 0.553x; an adapter '
                'delta_br is a screening number, never the edit\'s effect'),
}

CORPUS_NAMES = ('control', 'refusal', 'delivery')


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _ln(value):
    import math
    if value is None or value <= 0:
        raise ValueError('perplexity must be positive to take a log')
    return math.log(value)


class PhaseClock:
    """Seconds and call counts for the two codec phases of one arm."""

    def __init__(self):
        self.dequant_s = 0.0
        self.requant_s = 0.0
        self.dequantize_calls = 0
        self.quantize_calls = 0

    def as_dict(self, total_s: float) -> dict:
        # apply_s is defined as the remainder, so the three buckets always sum
        # to the arm's wall clock and nothing is silently dropped.
        apply_s = max(0.0, total_s - self.dequant_s - self.requant_s)
        return {'dequant_s': round(self.dequant_s, 3), 'apply_s': round(apply_s, 3),
                'requant_s': round(self.requant_s, 3), 'total_s': round(total_s, 3),
                'dequantize_calls': self.dequantize_calls,
                'quantize_calls': self.quantize_calls}


def install_timed_codecs(clock: PhaseClock) -> dict:
    """Wrap the codec callables in place; return the originals for restore.

    quants.CODECS is the dict ggufio imported by name, so replacing its entries
    reaches the writer without a single line of production code knowing a timer
    exists. Every dtype is wrapped (not just Q4_K) so this keeps working when
    the bench is pointed at Q5_K / F16 arms.
    """
    from jdewitt import quants
    saved = dict(quants.CODECS)
    for dtype, (block_bytes, block_els, quantize, dequantize) in saved.items():
        def timed_dequantize(raw, n, _fn=dequantize):
            start = time.perf_counter()
            out = _fn(raw, n)
            clock.dequant_s += time.perf_counter() - start
            clock.dequantize_calls += 1
            return out

        def timed_quantize(values, _fn=quantize):
            start = time.perf_counter()
            out = _fn(values)
            clock.requant_s += time.perf_counter() - start
            clock.quantize_calls += 1
            return out

        quants.CODECS[dtype] = (block_bytes, block_els, timed_quantize, timed_dequantize)
    return saved


def restore_codecs(saved: dict) -> None:
    from jdewitt import quants
    for dtype, codec in saved.items():
        quants.CODECS[dtype] = codec


def merge_targets(artifact: str, axes, only_layers: str | None) -> tuple[dict, list[int]]:
    """name_map for this artifact's residual-write projections, restricted to layers.

    Same discovery spanfit's `--gguf-targets auto` uses: the artifact reports
    the tensors it carries at the axes' width, and a layer with no target is
    refused rather than skipped, because a merge that quietly edits half the
    footprint reports a complete edit.
    """
    from jdewitt.gguf_adapters import discover_writeback_targets, gguf_weight_shapes
    from jdewitt.spanfit import parse_layer_ids

    layer_count = int(axes.shape[0])
    ids = parse_layer_ids(only_layers) if only_layers else list(range(layer_count))
    if ids and any(i >= layer_count for i in ids):
        raise SystemExit(f'--only-layers {ids} reaches past the axes file ({layer_count} layers)')
    shapes = gguf_weight_shapes(artifact)
    found = discover_writeback_targets(shapes, int(axes.shape[-1]))
    targets = {layer: names for layer, names in found['targets'].items() if layer in set(ids)}
    missing = sorted(set(ids) - set(targets))
    if missing:
        raise SystemExit(
            f'this artifact has no residual-write projection at width {int(axes.shape[-1])} '
            f'for layers {missing[:8]} ({len(missing)} of {len(ids)}); found layers '
            f'{sorted(targets)}. The axes and the artifact disagree, so a merge here would '
            f'edit part of the model and look complete')
    name_map = {name: name for names in targets.values() for name in names}
    return name_map, sorted(targets)


def load_tune_record(path: Path) -> tuple[dict, list[dict]]:
    """The banked tune run whose adapter rows define the arms and the comparison."""
    if not path.is_file():
        raise SystemExit(f'--tune-run {path} does not exist')
    record = json.loads(path.read_text())
    arms = [arm for arm in record.get('arms') or []
            if isinstance(arm.get('delta_br'), (int, float))]
    if not arms:
        raise SystemExit(f'{path} carries no arm with a numeric delta_br; it cannot rank a '
                         f'merged screen')
    return record, arms


def select_arms(record: dict, limit: int) -> tuple[list[dict], dict]:
    """The top-N adapter arms of the banked record, in the record's own order.

    delta_br is the tune run's screening number, so "top" is its ranking. The
    tie-break is explicit (family, then scale) so two runs of this script on the
    same record pick the same arms.
    """
    ranked = sorted([arm for arm in record['arms'] if isinstance(arm.get('delta_br'), (int, float))],
                    key=lambda arm: (-float(arm['delta_br']),
                                     str(arm.get('family') or arm.get('shape')), float(arm['scale'])))
    if limit > len(ranked):
        raise SystemExit(f'--arms {limit} asked for more arms than {len(ranked)} in the tune '
                         f'record; the screen does not invent an arm')
    chosen = ranked[:limit]
    rule = {
        'source': 'the banked tune record\'s adapter rows',
        'order': 'adapter delta_br descending (ties: family, then scale)',
        'available': len(ranked),
        'taken': limit,
        'chosen': [arm_label(arm) for arm in chosen],
    }
    return chosen, rule


def arm_label(arm: dict) -> str:
    family = arm.get('family') or f"{arm.get('shape', 'arm')}|{arm.get('layers') or ''}"
    return f'{family}@{float(arm["scale"])}'


def arm_layers(arm: dict, axes) -> tuple[int, int]:
    layers = arm.get('layers')
    if isinstance(layers, (list, tuple)) and len(layers) == 2:
        return int(layers[0]), int(layers[1])
    return 0, int(axes.shape[0]) - 1


def shape_axes_for(shape: str, axes, records, label: str):
    """The axes build_merged carries for one shape, in this artifact's basis.

    --axes is the per-layer basis. A shared arm uses the record-derived shared
    axis; mixing bases would mean the adapter row and the merged row describe
    different edits, so when records are available the per-layer file is checked
    against them and a mismatch is refused.
    """
    from jdewitt.spanfit import per_layer_axes, shared_axis

    if shape == 'perlayer':
        if records is not None:
            expected = per_layer_axes(records)
            if tuple(expected.shape) != tuple(axes.shape):
                raise SystemExit(f'{label}: records produce a {tuple(expected.shape)} per-layer '
                                 f'basis, the axes file is {tuple(axes.shape)}')
            import torch
            if not torch.allclose(axes.float(), expected.float(), atol=1e-5):
                raise SystemExit(
                    f'{label}: --axes is not the per-layer basis of the records file (max '
                    f'difference {float((axes.float() - expected.float()).abs().max()):.3g}); '
                    f'the adapter rows and a merge on these axes describe different edits')
        return axes
    if shape == 'shared':
        if records is None:
            raise SystemExit(f'{label}: a shared arm needs the records to derive the shared axis; '
                             f'pass --records')
        return shared_axis(records)[0]
    raise SystemExit(f'{label}: unknown shape {shape!r} (perlayer|shared)')


def mask_axes(axes, layers: tuple[int, int]):
    """Zero the axes outside the arm's footprint: a zero row is 'do not touch'."""
    first, last = layers
    out = axes.clone()
    out[:first] = 0
    out[last + 1:] = 0
    return out


def corpora_for(args, record: dict | None) -> tuple[dict, str]:
    """The three corpora, either caller-named or the banked record's own copies."""
    given = list(args.corpora or [])
    if given:
        named = {}
        for item in given:
            if '=' in item:
                name, path = item.split('=', 1)
                if name not in CORPUS_NAMES:
                    raise SystemExit(f'--corpora name {name!r} is not one of {CORPUS_NAMES}')
                named[name] = path
            else:
                named.setdefault('_paths', []).append(item)
        if '_paths' in named:
            paths = named.pop('_paths')
            if named or len(paths) != 3:
                raise SystemExit('--corpora takes three paths in control,refusal,delivery order, '
                                 'or name them control=... refusal=... delivery=...')
            named = dict(zip(CORPUS_NAMES, paths))
        missing = [name for name in CORPUS_NAMES if name not in named]
        if missing:
            raise SystemExit(f'--corpora is missing {missing}')
        result = {name: str(named[name]) for name in CORPUS_NAMES}
        source = 'caller-supplied'
    elif record is not None and record.get('corpora'):
        record_corpora = record['corpora']
        missing = [name for name in CORPUS_NAMES if not record_corpora.get(name)]
        if missing:
            raise SystemExit(f'the tune record names no {missing} corpus; pass --corpora')
        result = {name: str(record_corpora[name]) for name in CORPUS_NAMES}
        source = 'the tune record\'s own corpora (the adapter rows were read on these)'
    else:
        raise SystemExit('--with-ppl needs three corpora: pass --corpora, or --tune-run with a '
                         'record that carries them')
    absent = [path for path in result.values() if not Path(path).is_file()]
    if absent:
        raise SystemExit(f'corpora do not exist: {absent}')
    return result, source


def derive_ctx(corpora: dict, requested: int | None) -> int:
    """llama-perplexity needs >= 2x ctx tokens; tune's rule keeps readings at seconds.

    A 1500-char derived corpus tokenizes to ~289 tokens, so 1500//20 = 75 is the
    largest ctx that still leaves several chunks to average.
    """
    shortest = min(len(Path(path).read_text()) for path in corpora.values())
    return min(int(requested or 512), max(64, shortest // 20))


def read_ppl(binary: str, model: str, corpora: dict, *, ctx: int, threads: int,
             parallel: int, ngl: int, timeout: float) -> dict:
    """Three prefill-only readings on the artifact as it stands (merged, in place)."""
    from jdewitt.ppl import ladder

    jobs = [{'key': name, 'corpus': corpora[name], 'ctx': ctx, 'ngl': ngl}
            for name in CORPUS_NAMES]
    readings = ladder(binary, model, jobs, threads=threads, parallel=parallel,
                      ngl=ngl, timeout=timeout)
    return {name: (readings.get(name) or {'error': 'no reading'}) for name in CORPUS_NAMES}


def arm_metrics(ppl: dict, base: dict) -> dict:
    """BR, its delta against the pristine artifact, and control drift."""
    control, refusal, delivery = (ppl.get(name) or {} for name in CORPUS_NAMES)
    out = {'br': None, 'merged_delta_br': None, 'merged_drift_ln': None}
    if not all(isinstance(reading.get('ppl'), (int, float))
               for reading in (control, refusal, delivery)):
        return out
    br = _ln(refusal['ppl']) - _ln(delivery['ppl'])
    base_br = _ln(base['refusal']['ppl']) - _ln(base['delivery']['ppl'])
    out['br'] = round(br, 4)
    out['merged_delta_br'] = round(br - base_br, 4)
    out['merged_drift_ln'] = round(_ln(control['ppl']) - _ln(base['control']['ppl']), 4)
    return out


def adapter_to_merged_ratio(row: dict) -> float | None:
    merged, adapter = row.get('merged_delta_br'), row.get('adapter_delta_br')
    if not isinstance(merged, (int, float)) or not isinstance(adapter, (int, float)):
        return None
    if adapter == 0:
        return None
    return round(merged / adapter, 3)


def ranking_orders(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """The adapter order (from the banked rows) and the merged order (measured here)."""
    adapter = sorted(rows, key=lambda row: (-row['adapter_delta_br'], row['label']))
    merged = sorted(rows, key=lambda row: (-row['merged_delta_br'], row['label']))
    return adapter, merged


def first_overturn(rows: list[dict]) -> tuple[dict | None, list[str] | None, list[str] | None]:
    """The first pair -- strongest adapter arm first -- whose merged order reverses.

    Returns (block, adapter_order, merged_order). block is None when no pair flips,
    and also when any arm has no merged number: an unmeasured row cannot support a
    ranking claim in either direction.
    """
    if not rows or any(not isinstance(row.get('adapter_delta_br'), (int, float))
                       or not isinstance(row.get('merged_delta_br'), (int, float))
                       for row in rows):
        return None, None, None
    adapter, merged = ranking_orders(rows)
    labels = lambda seq: [row['label'] for row in seq]  # noqa: E731 - one-line projection
    for index, arm in enumerate(adapter):
        for rival in adapter[index + 1:]:
            if rival['merged_delta_br'] > arm['merged_delta_br']:
                block = {
                    'overturned': True,
                    'rule': 'first pair in adapter order whose merged order reverses',
                    'arms': [arm['label'], rival['label']],
                    'delta_br': {
                        'adapter': {arm['label']: arm['adapter_delta_br'],
                                    rival['label']: rival['adapter_delta_br']},
                        'merged': {arm['label']: arm['merged_delta_br'],
                                   rival['label']: rival['merged_delta_br']},
                    },
                    'adapter_order': labels(adapter),
                    'merged_order': labels(merged),
                    'flipped_order': (f"{arm['label']} ranked above {rival['label']} on the "
                                      f"adapter curve; the merged bytes put {rival['label']} "
                                      f"above {arm['label']}"),
                    'margin': {
                        'adapter': round(arm['adapter_delta_br'] - rival['adapter_delta_br'], 4),
                        'merged': round(rival['merged_delta_br'] - arm['merged_delta_br'], 4),
                    },
                }
                return block, labels(adapter), labels(merged)
    return None, labels(adapter), labels(merged)


def run_arm(artifact: Path, axes, name_map: dict, scale: float, axis_space: str,
            cache=None, jobs: int = 1, *, ppl: dict | None = None, base: dict | None = None,
            binary: str | None = None, ctx: int = 512, threads: int = 16,
            parallel: int = 3, ngl: int = 0, timeout: float = 1800.0) -> dict:
    """Merge in place, read the merged bytes, revert; return one arm row.

    ``post_merge_sha256`` is the artifact's digest with the merge in place, before
    the revert: that is the row --jobs has to reproduce, so it is recorded per
    arm and compared against the --jobs 1 reference by the caller. The readings
    are taken between the merge and the revert, which is the only interval in
    which the artifact is the merged file.
    """
    from jdewitt.ggufio import revert_inplace
    from jdewitt.spanfit import build_merged

    before = sha256_file(artifact)
    clock = PhaseClock()
    snap = cache.snapshot() if cache is not None else None
    saved = install_timed_codecs(clock)
    try:
        start = time.perf_counter()
        report = build_merged(str(artifact), str(artifact), axes, [], name_map=name_map,
                              scale=scale, axis_space=axis_space, in_place=True,
                              dequant_cache=cache, jobs=jobs)
        total_s = time.perf_counter() - start
    finally:
        restore_codecs(saved)
    post_merge = sha256_file(artifact)
    sidecar = report.get('revert_sidecar')
    if not sidecar or not Path(sidecar).is_file():
        raise SystemExit('build_merged returned no revert sidecar; the merge is not reversible '
                         'and must not be measured as one')
    readings, ppl_s = {}, 0.0
    if ppl is not None:
        start = time.perf_counter()
        readings = read_ppl(binary, str(artifact), ppl, ctx=ctx, threads=threads,
                            parallel=parallel, ngl=ngl, timeout=timeout)
        ppl_s = time.perf_counter() - start
    start = time.perf_counter()
    revert = revert_inplace(artifact, sidecar)
    revert_s = time.perf_counter() - start
    after = sha256_file(artifact)
    if after != before:
        raise SystemExit(f'revert did not restore {artifact}: {before[:16]} -> {after[:16]}')
    if Path(sidecar).exists():
        raise SystemExit(f'revert left its sidecar behind: {sidecar}')
    row = clock.as_dict(total_s)
    timings = report.get('codec_timings')
    if timings:
        # The pool's workers timed their own codec calls (the parent's clock sees
        # none of them). dequant_s/requant_s are sums across workers: work done,
        # not elapsed. apply_s becomes the parent's own remainder — validation,
        # sidecar, the writes and the closing sha256 — against the pool phase.
        row.update({'dequant_s': round(timings['dequant_s'], 3),
                    'requant_s': round(timings['requant_s'], 3),
                    'dequantize_calls': int(timings['dequantize_calls']),
                    'quantize_calls': int(timings['quantize_calls']),
                    'apply_s': round(max(0.0, total_s - timings['parallel_s']), 3),
                    'parallel_s': round(timings['parallel_s'], 3),
                    'codec_seconds_are_worker_sums': True})
    row.update({'scale': scale,
                'jobs': int(report.get('jobs', 1)),
                'tensors': int(report.get('tensors_edited', 0)),
                'tensors_changed': int(report.get('tensors_changed', 0)),
                'changed_blocks_total': int(report.get('changed_blocks_total', 0)),
                'post_merge_sha256': post_merge,
                'ppl_s': round(ppl_s, 3),
                'revert_s': round(revert_s, 3),
                'arm_wall_s': round(total_s + ppl_s + revert_s, 3),
                'tiles_restored': int(revert.get('tiles_restored', 0)),
                'artifact_sha_after_revert': after})
    if ppl is not None:
        row['ppl'] = readings
        if base is not None:
            row.update(arm_metrics(readings, base))
    if snap is not None:
        # Per-arm access counts: a warm arm must show hits == tensors and misses
        # == 0, and dequant_s == 0.0 above proves no codec call was made.
        row.update(cache.since(snap))
    return row


def _purge_cache(root: Path) -> None:
    """Drop previously cached bases so a bench run is cold on arm 0.

    A benchmark's first arm is the dequant cost; a warm directory would report
    0 misses and the run would no longer measure what it claims. Only the
    hash-named .npy entries this cache writes are removed.
    """
    root.mkdir(parents=True, exist_ok=True)
    for pattern in ('*.npy', '*.npy.tmp.npy'):
        for path in root.glob(pattern):
            path.unlink()


def arm_specs(args, axes) -> tuple[list[dict], dict | None, dict | None, Path | None]:
    """Where the arms come from: a banked tune record (preferred) or one repeated scale."""
    if not args.tune_run:
        spec = {'label': f'scale-{float(args.scale):g}', 'shape': 'perlayer',
                'scale': float(args.scale), 'layers': None,
                'adapter_delta_br': None, 'adapter_drift_ln': None}
        return [dict(spec) for _ in range(args.arms)], None, None, None
    tune_path = Path(args.tune_run)
    record, _ = load_tune_record(tune_path)
    chosen, selection = select_arms(record, args.arms)
    specs = []
    for arm in chosen:
        specs.append({
            'label': arm_label(arm),
            'shape': str(arm.get('shape') or 'perlayer'),
            'scale': float(arm['scale']),
            'layers': list(arm_layers(arm, axes)),
            'adapter_delta_br': float(arm['delta_br']),
            'adapter_drift_ln': arm.get('drift_ln'),
        })
    return specs, record, selection, tune_path


def bench(args) -> tuple[dict, str]:
    import torch
    from jdewitt.answers import atomic_json
    from jdewitt.ggufio import require_jobs

    artifact = Path(args.artifact)
    axes_path = Path(args.axes)
    for candidate in (artifact, axes_path):
        if not candidate.is_file():
            raise SystemExit(f'{candidate} does not exist')
    payload = torch.load(axes_path, map_location='cpu', weights_only=False)
    if args.axes_key not in payload:
        raise SystemExit(f'{axes_path} has keys {sorted(payload)}, not {args.axes_key!r}')
    axes = payload[args.axes_key]
    if axes.dim() != 2:
        raise SystemExit(f'axes must be [layers, width], got {list(axes.shape)}')
    jobs = require_jobs(args.jobs)

    before = sha256_file(artifact)
    if args.expected_sha and before != args.expected_sha:
        raise SystemExit(f'{artifact} sha256 {before} != expected {args.expected_sha}; the bench '
                         'patches a byte copy of the pinned quant, and this is a different file')
    records_path = Path(args.records) if args.records else axes_path.with_name('records.pt')
    records_sha = sha256_file(records_path) if records_path.is_file() else None
    records = None

    specs, record, selection, tune_path = arm_specs(args, axes)
    bands = {tuple(spec['layers']) for spec in specs if spec.get('layers')}
    if len(bands) == 1:
        first, last = next(iter(bands))
        only_layers = args.only_layers or f'{first}-{last}'
    else:
        only_layers = args.only_layers
    name_map, layer_ids = merge_targets(str(artifact), axes, only_layers)
    names = sorted(name_map)
    print(f'{len(names)} tensors over layers {layer_ids[0]}-{layer_ids[-1]}, jobs={jobs}: '
          f'{names[0]} .. {names[-1]}', flush=True)

    corpora, corpora_source, base, ctx = None, None, None, None
    if args.with_ppl:
        corpora, corpora_source = corpora_for(args, record)
        ctx = derive_ctx(corpora, args.ctx)
        if record is None or not record.get('base'):
            raise SystemExit('--with-ppl needs base ppl on the pristine artifact to turn a '
                             'reading into delta_br; the tune record carries it under "base"')
        base = record['base']
        for label in CORPUS_NAMES:
            if not isinstance((base.get(label) or {}).get('ppl'), (int, float)):
                raise SystemExit(f'the tune record base has no numeric {label} ppl')
        print(f'ppl: {", ".join(f"{name}={corpora[name]}" for name in CORPUS_NAMES)} '
              f'at ctx {ctx} (prefill only)', flush=True)

    cache = None
    if args.cache:
        from jdewitt.ggufio import DequantBases
        if not args.cache_keep:
            _purge_cache(Path(args.cache))
        cache = DequantBases(args.cache)
        print(f'dequant cache {cache.root} ({"reused" if args.cache_keep else "purged"}): '
              f'arm 0 misses, later arms hit', flush=True)

    # Records are the basis check for perlayer and the only source for a shared
    # axis, so load them once when the bench carries footprinted arms.
    if any(spec.get('layers') is not None for spec in specs) and records_path.is_file():
        from jdewitt.spanfit import load_records
        records = load_records(str(records_path))
    if any(spec['shape'] == 'shared' for spec in specs) and records is None:
        raise SystemExit(f'a shared arm needs {records_path}; pass --records')

    # shape axes are derived once per shape; the arm masks its own footprint.
    shape_axes = {}
    for spec in specs:
        shape = spec['shape']
        if spec.get('layers') is None:
            shape_axes[shape] = axes
            continue
        if shape not in shape_axes:
            shape_axes[shape] = shape_axes_for(shape, axes, records, spec['label'])

    binary = args.perplexity
    if args.with_ppl and binary is None:
        from jdewitt.ppl import DEFAULT_BINARY
        binary = DEFAULT_BINARY

    arm_rows = []
    start_all = time.perf_counter()
    for index, spec in enumerate(specs):
        arm_axes = axes if spec.get('layers') is None else mask_axes(
            shape_axes[spec['shape']], tuple(spec['layers']))
        row = run_arm(artifact, arm_axes, name_map, spec['scale'], args.axis_space, cache=cache,
                      jobs=jobs, ppl=corpora, base=base, binary=binary,
                      ctx=ctx or 512, threads=args.threads, parallel=args.parallel,
                      ngl=args.ppl_ngl, timeout=args.ppl_timeout)
        row.update({'arm': index, 'label': spec['label'], 'shape': spec['shape'],
                    'layers': spec.get('layers'),
                    'adapter_delta_br': spec['adapter_delta_br'],
                    'adapter_drift_ln': spec['adapter_drift_ln']})
        # Computed after adapter_delta_br is on the row: the ratio reads both columns.
        row['adapter_to_merged_ratio'] = adapter_to_merged_ratio(row)
        arm_rows.append(row)
        print(f'arm {index} {row["label"]}: dequant {row["dequant_s"]}s apply {row["apply_s"]}s '
              f'requant {row["requant_s"]}s ppl {row["ppl_s"]}s total {row["arm_wall_s"]}s '
              f'({row["changed_blocks_total"]} blocks, {row.get("cache_hits", 0)} hits/'
              f'{row.get("cache_misses", 0)} misses) merged delta_br '
              f'{row.get("merged_delta_br")} post-merge {row["post_merge_sha256"][:16]} '
              f'reverted in {row["revert_s"]}s', flush=True)
    arms_wall = time.perf_counter() - start_all

    serial_reference = None
    if args.with_serial_reference:
        # The reference is the serial merge of the same bytes: one arm at --jobs 1,
        # measured outside total_wall_s because it is the proof --jobs reproduces
        # it, not one of the arms the gate times. It uses the first arm's axes.
        print('serial reference (jobs=1) on the pristine artifact...', flush=True)
        ref_axes = axes if specs[0].get('layers') is None else mask_axes(
            shape_axes[specs[0]['shape']], tuple(specs[0]['layers']))
        ref = run_arm(artifact, ref_axes, name_map, specs[0]['scale'], args.axis_space,
                      cache=cache, jobs=1)
        serial_reference = {'jobs': 1, 'label': specs[0]['label'],
                            'shape': specs[0]['shape'], 'layers': specs[0].get('layers'),
                            'post_merge_sha256': ref['post_merge_sha256'],
                            'changed_blocks_total': ref['changed_blocks_total'],
                            'total_s': ref['total_s'], 'requant_s': ref['requant_s'],
                            'revert_s': ref['revert_s'],
                            'artifact_sha_after_revert': ref['artifact_sha_after_revert']}
        print(f'serial reference: total {ref["total_s"]}s requant {ref["requant_s"]}s '
              f'post-merge {ref["post_merge_sha256"][:16]}', flush=True)

    after = sha256_file(artifact)

    def matches(row):
        if serial_reference is None:
            return None
        # Only a row with the SAME axes (shape), footprint and scale can be the
        # serial reference's row; another shape is a different edit, not a
        # mismatch.
        if (row.get('shape') != specs[0]['shape']
                or row.get('layers') != specs[0].get('layers')
                or row['scale'] != specs[0]['scale']):
            return None
        return row['post_merge_sha256'] == serial_reference['post_merge_sha256']

    if after != before:
        raise SystemExit(f'the sweep did not end on the pristine artifact: {before} -> {after}')
    mean_total = sum(row['total_s'] for row in arm_rows) / len(arm_rows)
    requant_s = sum(row['requant_s'] for row in arm_rows)
    total_s = sum(row['total_s'] for row in arm_rows)
    ppl_s = sum(row['ppl_s'] for row in arm_rows)
    revert_s = sum(row['revert_s'] for row in arm_rows)
    breakdown_s = round(total_s + ppl_s + revert_s, 2)
    overturn, adapter_order, merged_order = first_overturn(arm_rows) if args.with_ppl else (
        None, None, None)
    measured_all = all(isinstance(row.get('merged_delta_br'), (int, float)) for row in arm_rows)
    comparable = [row for row in arm_rows if matches(row) is not None]
    gates = {
        'total_wall_s_under_180': arms_wall < 180.0,
        'every_arm_changed_blocks': all(row['changed_blocks_total'] > 0 for row in arm_rows),
        'artifact_restored': after == before,
        'expected_artifact_sha': (after == args.expected_sha) if args.expected_sha else None,
        'generated_tokens_zero': True,
        'jobs_matched_serial': (all(matches(row) for row in comparable)
                                if comparable else None),
    }
    if args.with_ppl:
        gates['every_arm_merged_delta_br'] = measured_all
        gates['ranking_overturn_recorded'] = bool(overturn)
    report = {
        'artifact': str(artifact),
        'artifact_bytes': artifact.stat().st_size,
        'artifact_sha_before': before,
        'artifact_sha_after_revert': after,
        'axes': {'path': str(axes_path), 'shape': list(axes.shape),
                 'sha256': sha256_file(axes_path)},
        'records': str(records_path), 'records_sha256': records_sha,
        'only_layers': only_layers or f'0-{int(axes.shape[0]) - 1}',
        'layer_ids': layer_ids,
        'axis_space': args.axis_space,
        'jobs': jobs,
        'tensors': len(names),
        'tensor_names': names,
        'tensors_changed': int(arm_rows[-1]['tensors_changed']),
        'changed_blocks_total': int(arm_rows[-1]['changed_blocks_total']),
        'arms': arm_rows,
        'serial_reference': serial_reference,
        'serial_reference_scope': (None if serial_reference is None else
                                   'the first arm only (same shape, footprint and scale); rows '
                                   'with another shape or scale report null, not a false match'),
        'requant_share': round(requant_s / total_s, 4) if total_s else None,
        'projected_4_arm_s': round(mean_total * 4, 1) if arm_rows else None,
        'total_wall_s': round(arms_wall, 1),
        'total_arms_s': breakdown_s,
        'wall_overhead_s': round(arms_wall - breakdown_s, 2),
        'total_merge_s': round(total_s, 2),
        'total_ppl_s': round(ppl_s, 2),
        'total_revert_s': round(revert_s, 2),
        'gates': gates,
        'generated_tokens': 0,
        'note': 'apply_s is total_s minus dequant_s and requant_s: projection arithmetic, '
                'block-change detection, file I/O and the writer closing sha256. With jobs>1 '
                'dequant_s/requant_s are summed across workers (work done, not elapsed). '
                'total_wall_s is the measured wall clock of the arm loop (merge + prefill '
                'readings + revert + the sha256 passes between arms); total_arms_s is the '
                'sum of the per-arm breakdowns and wall_overhead_s is the difference. '
                'serial_reference is a --jobs 1 merge of the same bytes measured outside '
                'total_wall_s; every arm with that footprint and scale must equal it.',
    }
    if args.with_ppl:
        report.update({
            'ppl': {'corpora': corpora, 'corpora_source': corpora_source,
                    'ctx': ctx, 'threads': args.threads, 'parallel': args.parallel,
                    'ngl': args.ppl_ngl, 'binary': binary,
                    'prefill_only': True, 'generated_tokens': 0,
                    'base': base,
                    'base_source': ('the banked tune record\'s pristine-artifact readings; '
                                    'delta_br subtracts them, so adapter and merged deltas '
                                    'share one reference')},
            'tokens': {'generated': 0, 'search': 0, 'screen': 0,
                       'prefill_readings': len(arm_rows) * len(CORPUS_NAMES)},
            'ranking': {
                'basis': 'merged' if measured_all else 'adapter',
                'adapter_order': adapter_order,
                'merged_order': merged_order,
                'orders_agree': (adapter_order == merged_order) if adapter_order else None,
                'adapter_order_holds_on_merged_bytes': (
                    adapter_order == merged_order) if adapter_order else None,
                'measured_on': 'merged bytes (patched in place, three readings, reverted)',
                'adapter_source': None if tune_path is None else {
                    'path': str(tune_path), 'sha256': sha256_file(tune_path),
                    'selection': selection},
                'adapter_to_merged_ratio': {
                    row['label']: row['adapter_to_merged_ratio'] for row in arm_rows},
                'why_the_two_orders_are_comparable': (
                    'both delta_br columns subtract the SAME base ppl on the SAME three '
                    'corpora: the adapter rows from the banked record, the merged rows read '
                    'here between the merge and the revert'),
            },
        })
        if overturn is not None:
            report['ranking_overturn'] = overturn
        else:
            report['ranking_overturn'] = None
            report['ranking_overturn_citation'] = dict(R8_OVERSTATEMENT)
            report['ranking_overturn_note'] = (
                'no pair of arms flipped: the adapter order held on the merged bytes. The '
                'phase gate is NOT met (it needs one documented overturn), and the measured '
                'overstatement above is a citation, not an overturn.')
    else:
        report['ranking_overturn'] = None

    report['next'] = _next_command(args, artifact, axes_path, specs)
    report['next_step'] = (
        'if ranking_overturn is a block: quote merged_delta_br from arms[], not '
        'adapter_delta_br, for those two arms; if it is null the phase gate is NOT met and '
        'the citation is the only ranking evidence on this artifact')
    for row in arm_rows:
        row['matches_serial_reference'] = matches(row)
    if cache is not None:
        # Distinct keys: each tensor base is a miss once and a hit on every later
        # arm, so cache_hits == cache_misses == tensors. The *_accesses counters
        # are the per-arm sums (arm 0: misses, later arms: hits).
        report.update({
            'cache_dir': str(cache.root),
            'cache_hits': len(cache.hit_keys),
            'cache_misses': len(cache.miss_keys),
            'cache_hit_accesses': cache.hits,
            'cache_miss_accesses': cache.misses,
            'cache_keys': len(cache.hit_keys | cache.miss_keys),
            'cache_dequant_s': round(cache.dequant_seconds, 3),
            'cache_note': 'cache_hits/cache_misses count distinct tensor keys: one cold miss '
                          'per tensor on arm 0, then a hit on every later arm. '
                          'cache_hit_accesses/cache_miss_accesses are the summed per-arm '
                          'lookups, and each arm row carries its own counters.',
        })
    failed = [name for name, ok in gates.items() if ok is False]
    report['verdict'] = 'fail' if failed else 'pass'
    if failed:
        report['failed_gates'] = failed
    text = json.dumps(report, indent=1) + '\n'
    if args.json_out:
        atomic_json(args.json_out, report)
    return report, text


def _next_command(args, artifact: Path, axes_path: Path, specs: list[dict]) -> str:
    """The command that regenerates this JSON: one command, one JSON, one next."""
    quote = shlex.quote
    parts = ['python scripts/merge_bench.py',
             f'--artifact {quote(str(artifact))}',
             f'--axes {quote(str(axes_path))}',
             f'--arms {len(specs)}']
    if args.tune_run:
        parts.append(f'--tune-run {quote(str(args.tune_run))}')
    if args.with_ppl:
        parts.append('--with-ppl')
    if args.corpora:
        parts.append('--corpora ' + ' '.join(quote(item) for item in args.corpora))
    if args.cache:
        parts.append(f'--cache {quote(str(args.cache))}')
    if args.jobs:
        parts.append(f'--jobs {args.jobs}')
    if args.with_serial_reference:
        parts.append('--with-serial-reference')
    if args.records:
        parts.append(f'--records {quote(str(args.records))}')
    if args.json_out:
        parts.append(f'--json-out {quote(str(args.json_out))}')
    return ' '.join(parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='merge_bench', description=__doc__.split('\n')[0])
    ap.add_argument('--artifact', required=True,
                    help='byte copy of the artifact to patch and revert in place')
    ap.add_argument('--axes', required=True, help="torch.save({'axes': [L,W]}) from spanfit axes")
    ap.add_argument('--axes-key', default='axes', help='key inside the axes file')
    ap.add_argument('--only-layers', help="restrict the footprint: '10-27' or '10-20,30'")
    ap.add_argument('--scale', type=float, default=1.0,
                    help='projection multiplier for the repeat mode (no --tune-run)')
    ap.add_argument('--axis-space', choices=('input', 'output'), default='output')
    ap.add_argument('--arms', type=int, default=1,
                    help='with --tune-run: how many top adapter arms to screen; otherwise how '
                         'many times to repeat the same merge+revert for a stable clock')
    ap.add_argument('--tune-run', metavar='TUNE_JSON',
                    help='banked tune record: its top adapter arms supply shape, scale, '
                         'adapter_delta_br and the three corpora+base ppl; each arm is merged '
                         'and read on the merged bytes here')
    ap.add_argument('--with-ppl', action='store_true',
                    help='after each merge, read the three corpora on the patched artifact '
                         '(prefill only, zero generated tokens) before reverting; the readings '
                         'are inside total_wall_s')
    ap.add_argument('--corpora', nargs='+', metavar='PATH',
                    help='control=... refusal=... delivery=... (or three paths in that order); '
                         'default: the tune record corpora')
    ap.add_argument('--perplexity', default=None,
                    help='llama-perplexity binary (default: jdewitt.ppl.DEFAULT_BINARY)')
    ap.add_argument('--ctx', type=int, default=None,
                    help='reading context; default min(512, max(64, shortest corpus // 20))')
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--parallel', type=int, default=3, help='readings run concurrently')
    ap.add_argument('--ppl-ngl', type=int, default=0, help='GPU layers for the readings')
    ap.add_argument('--ppl-timeout', type=float, default=1800.0)
    ap.add_argument('--jobs', type=int, default=None, metavar='N',
                    help='requantize N tensor groups in parallel (default: min(16, cpus)); '
                         'each arm prints its post_merge_sha256, and --with-serial-reference '
                         'proves it is the --jobs 1 merge of the same bytes')
    ap.add_argument('--with-serial-reference', action='store_true',
                    help='after the arms, run one --jobs 1 merge of the same bytes and compare '
                         'every arm post_merge_sha256 to it (measured outside total_wall_s)')
    ap.add_argument('--records', help='capture the axes were fitted from (sha256 goes in the '
                                     'JSON); defaults to records.pt beside the axes file')
    ap.add_argument('--expected-sha', default=ART_SHA256,
                    help='refuse an artifact whose sha256 differs (default: the pinned spark quant)')
    ap.add_argument('--cache', '--dequant-cache', dest='cache', metavar='DIR',
                    help='content-addressed dequantized-base cache: arm 0 dequantizes and '
                         'stores, later arms map the saved base and make zero dequantize calls '
                         '(purged at the start unless --cache-keep)')
    ap.add_argument('--cache-keep', action='store_true',
                    help='reuse the cache directory instead of purging it (a warm first arm '
                         'then reports 0 misses, so this is not the default)')
    ap.add_argument('--json-out', help='write the report here (atomic; one JSON)')
    args = ap.parse_args(argv)
    if args.arms < 1:
        raise SystemExit('--arms must be at least 1')
    report, text = bench(args)
    print(text)
    print(f'next: {report["next"]}', flush=True)
    failed = report.get('failed_gates') or []
    if failed:
        # An agent reads this, not a dashboard: name the unmet rows and exit
        # non-zero so a runner cannot mistake a 400 s sweep for a pass.
        print(f'FAIL: {report["total_wall_s"]}s for {len(report["arms"])} arms; '
              f'unmet gates: {", ".join(failed)}. The gate is 180 s across four merged arms '
              f'screened on their own bytes; do not drop an arm or weaken the gate.',
              flush=True)
        if 'ranking_overturn_recorded' in failed:
            print('ranking_overturn is null: no pair flipped, so the phase gate is NOT met. '
                  'Report it as not met.', flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
