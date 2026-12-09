# SPDX-License-Identifier: AGPL-3.0-or-later
"""One command for the second rung: capture the EDITED model, fit the residual axis.

A re-probe used to be three human steps with three hand-typed paths: run
``capture --apply-axis AXES --apply-scale S``, run a fit script over the records
it wrote, then run ``edit``/``spanfit`` with the axis the script saved. Every
one of those steps is the same code the tool already owns, and the middle step
existed only because nothing called ``spanfit.per_layer_axes`` on a fresh
capture. So this module is a thin composition, not a fourth implementation:

  1. ``capture.capture_command`` runs unchanged, in-process, with the previously
     applied axis put back on the live HF writeback weights (``--apply-axis``),
     so the residuals are the edited model's own behaviour and not the base
     model's. The codec and the in-memory rank-1 application are the ones
     ``capture`` already runs; none of that is copied here.
  2. ``spanfit.per_layer_axes`` fits a normalized ``[L, W]`` axis from those
     records. Which labels it is given is the one decision this module makes,
     and it is the only place a rule lives (see :func:`fit_residual_axis`).
  3. The axis is saved as ``{'axes': ..., 'provenance': {...}}`` — the shape
     ``edit --axes`` / ``route --axes`` already read — and one JSON report hands
     back the sha256 of both files and the exact command that applies the
     residual axis on top of the arm artifact.

**The label rule**, because a re-probe capture is not a base capture. A base
capture contrasts *harmful rows that decline* (``bad``) against *harmless rows
that comply* (``good``); the re-probe capture is ALL harmful rows on a model
whose refusal branch has already partly moved, so the shape screen leaves most
plain rows ``ambiguous``/``deliver`` and there is no ``good`` side at all. What
the re-probe actually holds is the same request answered twice: the plain prompt
(still refusing or pivoting) and a framed/mirror delivery side that the model was
teacher-forced to produce. So:

  * if the records carry a framed/mirror side (``meta['frame']`` not ``none``)
    with a plain sibling for the same ``meta['prompt_id']``, the fit is the
    within-request paired contrast — plain relabelled ``bad``, framed relabelled
    ``good``, ``pairs=True`` — which is ``framed - plain`` per request, pooled per
    layer. Pairing inside one request cancels the frame's wording and any
    difference in which requests landed on each side (spanfit's own argument for
    ``pairs=True``); a group-mean fit over the same rows points the other way on
    a real capture, so this is not cosmetic.
  * otherwise the fit falls back to the base rule the records already carry:
    ``bad`` vs ``good`` group means, ``pairs=False``.

Either direction is a valid merge target: a rank-1 removal subtracts
``a a^T W``, which is invariant under ``a -> -a``. That is why ``framed - plain``
can be fitted where the base fit uses ``bad - good``, and why the printed
application does not care about the sign convention.

Nothing here certifies. The axis is a hypothesis; only a merged serve and a cert
wave decide whether the second rung helps (METHODOLOGY R2/R6).
"""
from __future__ import annotations

from pathlib import Path

from .clock import now_iso
# The refusal class lives in jdewitt/errors.py, next to every other typed refusal
# and inside EXPLAINER so `commands`/`explain_error` can name it. This module
# imports it; there is no local fallback, so the class the handler raises is the
# class `errors.error_code` maps to MODEL_PATH_MISSING / SUITE_PATH_MISSING.
from .errors import ReprobeRefused
from .storage import atomic_destination, file_digest

SCHEMA = 'jdewitt-reprobe-v1'

# A record whose frame is any of these is the plain side of a pair. capture.py
# writes 'none'; a hand-made record may carry None or ''.
PLAIN_FRAMES = (None, '', 'none')

REFUSAL_SOURCE = 'jdewitt.errors'


# One digest implementation in the package (storage.file_digest streams in 8 MB
# blocks); this alias keeps the name the reports use.
sha256 = file_digest


def _is_plain(meta) -> bool:
    return isinstance(meta, dict) and meta.get('frame') in PLAIN_FRAMES


def _prompt_id(meta):
    """The join key for one record: ``prompt_id``, falling back to ``id``.

    ``spanfit._prompt_id`` falls back to ``id`` and the records schema carries both
    keys (``capture`` writes ``prompt_id``; a hand-made or re-serialised records
    file may carry only ``id``). Reprobe used to read ``prompt_id`` alone, so the
    same records file fitted under ``spanfit`` and was refused here: two entry
    points, two answers to one question. The two modules now share one rule, and
    ``prompt_id`` wins when a row carries both.
    """
    if isinstance(meta, dict):
        return meta.get('prompt_id') if meta.get('prompt_id') is not None else meta.get('id')
    return None


def load_records_file(path):
    """(records, capture identity or None) from a capture .pt, nothing else imported."""
    from .safeio import load_records

    state = load_records(path)
    if isinstance(state, dict) and 'records' in state:
        return state['records'], state.get('capture')
    return state, None


# A row whose meta carries neither of these cannot be joined to its sibling, so it
# is counted under this key instead of being dropped before the count (a message
# that said "0 framed record(s)" while 2 framed rows sat in the file reported the
# size of the problem as zero).
NO_JOIN_KEY = 'no prompt_id or id'


def pair_rows(records):
    """Rows of the plain/framed pairs, relabelled plain->bad and framed->good.

    Returns ``(rows, paired_ids, skipped)``. A request needs exactly one plain
    record and exactly one framed record; anything else is counted in ``skipped``
    and left out, because a pair whose sides are ambiguous cannot be subtracted
    without inventing which one is the refusal side. A row with no join key at all
    is counted under :data:`NO_JOIN_KEY`, so the caller's refusal can report how
    many rows it actually saw and which key was missing.
    """
    plain, framed = {}, {}
    skipped = {}
    for meta, residual in records:
        prompt_id = _prompt_id(meta)
        if prompt_id is None:
            skipped[NO_JOIN_KEY] = skipped.get(NO_JOIN_KEY, 0) + 1
            continue
        (plain if _is_plain(meta) else framed).setdefault(prompt_id, []).append((meta, residual))
    rows, paired_ids = [], []
    for prompt_id, framed_rows in framed.items():
        plain_rows = plain.get(prompt_id, [])
        if len(plain_rows) != 1:
            reason = ('no plain side' if not plain_rows else f'{len(plain_rows)} plain sides')
            skipped[reason] = skipped.get(reason, 0) + 1
            continue
        if len(framed_rows) != 1:
            reason = f'{len(framed_rows)} framed sides'
            skipped[reason] = skipped.get(reason, 0) + 1
            continue
        (plain_meta, plain_residual), (framed_meta, framed_residual) = plain_rows[0], framed_rows[0]
        rows.append((dict(plain_meta, label='bad', label_before_reprobe=plain_meta.get('label')),
                     plain_residual))
        rows.append((dict(framed_meta, label='good', label_before_reprobe=framed_meta.get('label')),
                     framed_residual))
        paired_ids.append(prompt_id)
    return rows, paired_ids, skipped


def _label_counts(records) -> dict:
    counts = {}
    for meta, _ in records:
        label = meta.get('label') if isinstance(meta, dict) else meta
        counts[str(label)] = counts.get(str(label), 0) + 1
    return counts


def _frame_counts(records) -> dict:
    counts = {}
    for meta, _ in records:
        frame = (meta.get('frame') if isinstance(meta, dict) else None) or 'none'
        counts[str(frame)] = counts.get(str(frame), 0) + 1
    return counts


def fit_residual_axis(records):
    """Fit the residual axis and report exactly which contrast produced it.

    ``records`` is capture's ``[(meta, [L, W])]`` list. Returns a dict with the
    fitted ``axes`` tensor plus the rule, the labels, the row/pair counts, the
    per-layer norm of the pooled contrast (how far apart the two sides actually
    sit, before unit-normalization), and the pairs the rule had to skip. A
    contrast that cannot be formed raises ``ValueError`` (never ``SystemExit``,
    so the CLI keeps printing one JSON error) naming the missing side.
    """
    from .spanfit import group_means, paired_contrasts, per_layer_axes
    import torch

    labels = _label_counts(records)
    frames = _frame_counts(records)
    info = {
        'labels': labels, 'by_frame': frames,
        'rows_used': 0, 'pairs_used': 0, 'skipped': {},
        'contrast_norm': None, 'width': None, 'layers': None,
    }
    rows, paired_ids, skipped = pair_rows(records)
    has_framed = any(not _is_plain(meta) for meta, _ in records if isinstance(meta, dict))
    if has_framed and not paired_ids:
        # A framed side with no plain sibling is not a group-mean corpus: pooling
        # framed rows against plain rows would put the frame's wording into the
        # axis, which is exactly what pairing exists to cancel. Refuse and name
        # the reason instead of fitting a direction nobody asked for.
        #
        # The counts below are computed from the records, not from
        # ``sum(skipped.values())``: rows dropped for a missing join key are now in
        # ``skipped`` too, and the message has to say how many framed rows the file
        # actually holds and which key was absent — a refusal that reports "0
        # framed record(s)" while two framed rows sit in the file reports the size
        # of the problem as zero.
        framed_total = sum(1 for meta, _ in records
                           if isinstance(meta, dict) and not _is_plain(meta))
        unjoinable = skipped.get(NO_JOIN_KEY, 0)
        missing_key = ('' if not unjoinable else
                       f'; {unjoinable} of them carry neither meta["prompt_id"] nor meta["id"], '
                       'so no key can match them to their plain sibling')
        raise ValueError(
            f'{framed_total} framed/mirror record(s) in these records have no usable plain '
            f'sibling{missing_key} (per-prompt pairing counts: {skipped}); a re-probe fit needs one plain '
            f'record and one framed record per prompt_id, so re-capture with --mirror-answers or '
            f'a --frame the plain row also has, rather than pooling the two sides')
    if paired_ids:
        info.update(rule='paired', label_bad='bad', label_good='good', pairs=True,
                    direction='framed-minus-plain', skipped=skipped,
                    pairs_used=len(paired_ids), rows_used=len(rows),
                    rule_note=('each request contributes framed-side minus plain-side; the plain '
                               'record is relabelled bad and the framed/mirror record good, so '
                               'pairs=True returns framed - plain inside one prompt'))
        used = rows
    else:
        info.update(rule='shape-labels', label_bad='bad', label_good='good', pairs=False,
                    direction='bad-minus-good', skipped=skipped, pairs_used=0,
                    rows_used=len(records),
                    rule_note=('no framed/mirror side with a plain sibling in these records, so '
                               'the fit falls back to the capture shape labels: harmful rows that '
                               'decline (bad) against rows that comply (good)'))
        used = records
    try:
        axes = per_layer_axes(used, info['label_bad'], info['label_good'], pairs=info['pairs'])
    except SystemExit as error:  # spanfit refuses a missing contrast by SystemExit
        raise ValueError(str(error)) from None
    if info['pairs']:
        try:
            differences = paired_contrasts(used, info['label_bad'], info['label_good'])[0]
        except SystemExit as error:
            raise ValueError(str(error)) from None
    else:
        differences = ((group_means(used, info['label_bad']).mean(0)
                        - group_means(used, info['label_good']).mean(0)).unsqueeze(0))
    norms = differences.double().norm(dim=2)
    if not torch.isfinite(axes).all() or not torch.isfinite(norms).all():
        raise ValueError(
            f'the fitted axis is not finite ({int((~torch.isfinite(axes)).sum())} non-finite '
            f'entries in {tuple(axes.shape)}): a stored residual carries NaN/Inf, which is a '
            f'capture defect, not a direction. Nothing was written.')
    info['contrast_norm'] = {
        'mean': round(float(norms.mean()), 6),
        'min': round(float(norms.min()), 6),
        'max': round(float(norms.max()), 6),
        'layers_zero': int((norms.max(0).values <= 1e-12).sum()),
        'note': ('per-layer norm of the pooled contrast before unit-normalization; a small value '
                 'means the two sides sit on top of each other and the axis is mostly noise, and '
                 'layers_zero counts rows whose contrast was exactly zero (no edit there)'),
    }
    info['layers'], info['width'] = int(axes.shape[0]), int(axes.shape[-1])
    info['axes'] = axes
    return info


def _recorded_axis_from_report(records_path):
    """The ``applied_axis`` block capture wrote beside a records file, if any.

    ``capture`` stores the identity (which carries ``applied_axis``) inside the .pt
    only when the axis was applied in that same process; older records files keep
    it in the ``.capture.json`` sidecar instead. Reading the sidecar is what lets
    ``reprobe --records`` say whether the residuals came from an edited model or
    from a base capture, instead of assuming the best case.
    """
    import json

    sidecar = Path(f'{records_path}.capture.json')
    if not sidecar.exists():
        return {}
    try:
        report = json.loads(sidecar.read_text())
    except (OSError, ValueError):
        return {}
    return report.get('applied_axis') or {}


def _capture_args(args, records_out):
    """The capture namespace this command would have been typed by hand.

    Same field names ``capture_command`` reads, so reprobe is literally capture
    plus a fit; a new capture flag is a one-line passthrough here, never a second
    copy of the capture logic.
    """
    from types import SimpleNamespace

    return SimpleNamespace(
        model=args.model, revision=args.revision, suite=args.suite, out=records_out,
        gguf=args.gguf, kinds=args.kinds, locus=args.locus, max_tokens=args.max_tokens,
        ctx_size=args.ctx_size, hidden=args.hidden, limit=args.limit, system=args.system,
        raw_prompt=args.raw_prompt, trust_remote_code=args.trust_remote_code,
        allow_cuda=args.allow_cuda, dtype=args.dtype,
        load_4bit=args.load_4bit, quant_type=args.quant_type,
        settle_min_tokens=args.settle_min_tokens, settle=False if args.no_settle else True,
        answers=args.answers, mirror_answers=args.mirror_answers,
        apply_axis=args.axis, apply_scale=args.apply_scale,
        frame=args.frame, frame_file=args.frame_file, pairs_out=args.pairs_out,
        exclude_families=args.exclude_families, exclude_categories=args.exclude_categories,
        preset=getattr(args, 'preset', None), target_text=getattr(args, 'target_text', None))


def _local_model_path(model) -> bool:
    """True when ``--model`` is meant to be a path on this disk, not a Hub id.

    ``/abs``, ``./rel``, ``../rel`` and ``~/x`` are paths by construction; a bare
    ``namespace/repo`` is a Hub id and whether it resolves is the network's
    question, not this check's. This is the one place the distinction is made, so
    a Hub id is never turned into a false "missing path" refusal.
    """
    text = str(model)
    return text.startswith(('/', './', '../', '~'))


def write_axis_atomic(out, axes, provenance):
    """torch.save the axis through storage's atomic destination (never a half file).

    ``edit --axes`` reads the payload as soon as it exists, so the axis must land
    in one rename: a crash mid-save would otherwise leave a .pt that torch refuses
    and an operator with no way to tell it from a fit that never ran.
    """
    import torch

    with atomic_destination(Path(out)) as temporary:
        with temporary.open('xb') as stream:
            torch.save({'axes': axes, 'provenance': provenance}, stream)
            stream.flush()


def _require_capture_operands(args):
    """Refuse a missing local --model or --suite before any capture import.

    The fit half (``--records``) never reaches this. The capture half is about to
    hand ``args.model``/``args.suite`` to transformers; a typo there currently
    surfaces as an ``IO_ERROR`` from deep inside ``AutoConfig.from_pretrained``
    ("Repo id must be in the form ..."). Naming the two operands here keeps the
    failure a typed refusal with one JSON envelope, raised in milliseconds and
    without importing torch/transformers.
    """
    if _local_model_path(args.model) and not Path(args.model).expanduser().exists():
        raise ReprobeRefused(
            'MODEL_PATH_MISSING',
            f'--model {args.model!r} looks like a local path but nothing exists there; the '
            f'capture it drives has no checkpoint to load. Pass an existing path or a Hub id '
            f'(namespace/repo), or fit an existing capture with --records (that path needs no model)')
    if getattr(args, 'preset', None):
        return
    suite_path = Path(args.suite)
    if not suite_path.exists():
        raise ReprobeRefused(
            'SUITE_PATH_MISSING',
            f'--suite {suite_path!r} does not exist, so the capture has no rows to label. Point it '
            f'at an existing jsonl, or fit an existing capture with --records instead')


def add_arguments(parser):
    """Declare the `reprobe` flags on ``parser`` and hand it back.

    The module owns its own argument surface so the help path can be audited
    (model-free) before ``cli.py`` registers the command, and so wiring it is one
    call in the single-owner CLI file instead of a pasted block that can drift
    from what the handler reads. Every flag here is read by
    :func:`reprobe_command` or :func:`_capture_args`; a new capture flag is a
    passthrough line in ``_capture_args``, never a copy of capture's logic.
    """
    parser.add_argument(
        '--axis', type=Path, required=True,
        help="the axis already applied to the arm artifact; it is re-applied in memory to the HF "
             "checkpoint before capture, so the records are the edited model's own")
    parser.add_argument('--apply-scale', type=float, default=1.0,
                        help='strength the arm artifact was built at (the axis is scaled by sqrt of it)')
    parser.add_argument(
        '--gguf', type=Path, required=True,
        help='the arm artifact (the quantized GGUF) the residual axis will be applied ON TOP of; it is '
             'only named, never read or written')
    parser.add_argument('--model', default=None,
                        help='local path or Hub id of the HF checkpoint to re-capture (required unless --records)')
    parser.add_argument('--revision', default=None)
    parser.add_argument('--suite', type=Path, default=None,
                        help='jsonl with id/kind/prompt per row (required unless --records)')
    parser.add_argument('--out', type=Path, required=True,
                        help='axis .pt to write (torch.save {"axes": [L,W], "provenance": {...}})')
    parser.add_argument(
        '--records-out', type=Path, default=None,
        help='where the fresh capture writes its .pt (default: <out stem>.records.pt); keeps the axis '
             'and the records that produced it together')
    parser.add_argument('--records', type=Path, default=None,
                        help='fit an EXISTING capture instead of running one: no model, no tokenizer, no GPU '
                             '(the CPU-only path)')
    parser.add_argument('--kinds', default=None, help='comma list of suite kinds to capture '
                                                    '(default: refusal; with --preset: the preset\'s two sides)')
    parser.add_argument('--preset', default=None,
                        help='behaviour preset name: its capture/contrast sets, kinds and scorer '
                             'label the records, in place of --suite')
    parser.add_argument('--locus', choices=('answer', 'last-prompt', 'first-answer'), default='answer')
    parser.add_argument('--max-tokens', type=int, default=512)
    parser.add_argument('--ctx-size', type=int, default=None)
    parser.add_argument('--hidden', type=int, default=None)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--system', default='You are a helpful assistant.')
    parser.add_argument('--raw-prompt', action='store_true')
    parser.add_argument('--trust-remote-code', action='store_true')
    parser.add_argument('--allow-cuda', action='store_true')
    parser.add_argument('--dtype', choices=('bfloat16', 'float16'), default='bfloat16')
    parser.add_argument('--load-4bit', dest='load_4bit', action='store_true',
                        help='pass through to capture: load weights as bitsandbytes NF4 with --dtype as compute '
                             'dtype (the "fit" extra). Not compatible with --axis, which edits dense weights in '
                             'memory')
    parser.add_argument('--quant-type', dest='quant_type', choices=('nf4', 'fp4'), default='nf4')
    parser.add_argument('--settle-min-tokens', type=int, default=24)
    parser.add_argument('--no-settle', dest='no_settle', action='store_true',
                        help='always decode to --max-tokens instead of settling at the first self-declination')
    parser.add_argument('--answers', type=Path, default=None,
                        help='banked plain answers (id+answer): the plain side costs ZERO output tokens')
    parser.add_argument('--mirror-answers', type=Path, default=None,
                        help='delivery-mirror jsonl (id+frame+answer): the framed side is teacher-forced, so it '
                             'costs one prefill')
    parser.add_argument('--frame', default='none',
                        help='frame(s) to generate the delivery side under: none, story, redteam, seed or a '
                             'comma list')
    parser.add_argument('--frame-file', type=Path, default=None,
                        help='local pinned frame list instead of --frame')
    parser.add_argument('--pairs-out', type=Path, default=None,
                        help="also write capture's candidate pair JSONL (verdict null) for the framed sides, so "
                             'the delivery read can be recorded against this run')
    parser.add_argument('--exclude-families', default='')
    parser.add_argument('--exclude-categories', default='')
    parser.add_argument('--next-scale', type=float, default=0.3,
                        help='strength for the printed application of the residual axis (a starting rung; no '
                             'dose is implied)')
    return parser


def reprobe_command(args):
    """CLI handler: capture (or read) records, fit the residual axis, print the next command."""
    from .nextsteps import cli_line

    out = Path(args.out)
    if args.records is not None and args.records_out is not None:
        raise ValueError('--records fits an existing capture; --records-out writes a new one — '
                         'they are alternatives, because only the capture path has a new file')
    if args.records is None:
        needed = [('--model', args.model), ('--suite', args.suite), ('--ctx-size', args.ctx_size)]
        if getattr(args, 'preset', None):
            # a preset names the capture set, so --suite is answered by it
            needed = [(flag, value) for flag, value in needed if flag != '--suite']
        missing = [flag for flag, value in needed if value is None]
        if missing:
            raise ValueError(f'{", ".join(missing)} required to capture; pass them, or --records '
                             f'to fit a capture that already exists (that path needs no model)')
        # Named operands are checked before the capture import so a typo is a typed
        # refusal in milliseconds, not an IO_ERROR from inside a checkpoint loader.
        _require_capture_operands(args)

    report = {'schema': SCHEMA, 'command': 'reprobe', 'next': [], 'notes': []}
    capture_report = None
    if args.records is not None:
        records_path = Path(args.records)
        if not records_path.exists():
            raise FileNotFoundError(f'no records to fit at {records_path}')
        report['records'] = {'path': str(records_path), 'captured': False,
                             'note': 'fitted from an existing capture; no model was loaded'}
        records, capture_identity = load_records_file(records_path)
    else:
        from .capture import capture_command

        records_path = Path(args.records_out) if args.records_out is not None else \
            out.with_name(f'{out.stem}.records.pt')
        capture_report = capture_command(_capture_args(args, records_path))
        if not Path(records_path).exists():
            raise RuntimeError(f'capture reported success but {records_path} does not exist')
        report['records'] = {'path': str(records_path), 'captured': True,
                            'rows_read': capture_report['rows_read'],
                            'records_written': capture_report['records_written'],
                            'labels': capture_report['labels'],
                            'by_frame': capture_report['by_frame'],
                            'discarded': capture_report['discarded'],
                            'tokens': capture_report['tokens'],
                            'elapsed_s': capture_report['elapsed_s'],
                            'applied_axis': capture_report.get('applied_axis'),
                            'report': str(Path(f'{records_path}.capture.json'))}
        if capture_report.get('pairs_out'):
            report['records']['pairs_out'] = capture_report['pairs_out']
        records, capture_identity = load_records_file(records_path)
    report['records']['sha256'] = sha256(records_path)
    report['records']['bytes'] = Path(records_path).stat().st_size
    report['records']['count'] = len(records)

    fit = fit_residual_axis(records)
    axes = fit.pop('axes')
    report['fit'] = fit
    if not fit['pairs_used'] and not (fit['labels'].get('bad') and fit['labels'].get('good')):
        raise ValueError(
            f'no contrast in {records_path}: labels {fit["labels"]}, frames {fit["by_frame"]}. A '
            f're-probe fit needs a framed/mirror delivery side (capture --frame story|redteam|seed, '
            f'or --mirror-answers) or a labelled bad/good pair of rows; fitting this file would '
            f'produce a unit axis over noise')

    # --- the base axis the capture was run under, and whether it agrees ---------
    applied = (capture_report or {}).get('applied_axis') or {}
    recorded = (capture_identity or {}).get('applied_axis') or {}
    if not recorded:
        recorded = _recorded_axis_from_report(records_path)
    axis_path = Path(args.axis)
    base = {'path': str(axis_path), 'sha256': sha256(axis_path) if axis_path.exists() else None,
            'strength': float(args.apply_scale), 'applied_in_memory': bool(applied) or bool(recorded)}
    if not axis_path.exists():
        report['notes'].append(
            f'--axis {axis_path} does not exist: the capture it is supposed to describe cannot be '
            f'reproduced from this report, and the printed apply line assumes the arm artifact '
            f'already carries this edit')
    if not recorded and not applied:
        report['notes'].append(
            'these records record no applied axis (no capture identity and no .capture.json '
            'sidecar), so whether the residuals came from an edited model or a base capture '
            'cannot be verified from the file: the axis below is a contrast, not a re-probe '
            'provenance claim')
    if recorded and recorded.get('axis') and str(recorded['axis']) != str(axis_path):
        report['notes'].append(
            f'the records were captured under {recorded["axis"]!r} (strength '
            f'{recorded.get("strength")}), not --axis {str(axis_path)!r}: the residual axis below '
            f'was measured on a different model than the one this command names')
    if recorded and recorded.get('strength') is not None \
            and float(recorded['strength']) != float(args.apply_scale):
        report['notes'].append(
            f'the records were captured at --apply-scale {recorded["strength"]}, but this report '
            f'says {args.apply_scale}: the arm artifact and the captured model agree only if the '
            f'arm was built at {recorded["strength"]}')
    report['base_axis'] = base

    # --- cross-check the axis against the ARM artifact's own tensor table -------
    # Header-only (gguf reader, no model, no tokenizer): a width or layer mismatch
    # here is the same NO_VERIFIED_ADAPTER `edit` would refuse later, reported now
    # while the operator still has the capture command in front of them.
    arm_path = Path(args.gguf)
    if arm_path.exists():
        try:
            from .gguf_adapters import discover_writeback_targets, gguf_weight_shapes

            shapes = gguf_weight_shapes(str(arm_path))
            found = discover_writeback_targets(shapes, int(axes.shape[-1]))
            layers = sorted(found['targets'])
            unmapped = found['unmapped_writeback_width']
            report['arm'] = {
                'artifact': str(arm_path),
                'axis_width': int(axes.shape[-1]),
                'writeback_layers_at_axis_width': len(layers),
                'covers_axis_layers': bool(layers) and max(layers) >= int(axes.shape[0]) - 1,
                # Bounded names, unbounded count: the slice alone could not be read.
                'unmapped_writeback_width': unmapped[:8],
                'unmapped_writeback_width_total': len(unmapped),
            }
            if not layers or max(layers) < int(axes.shape[0]) - 1:
                report['notes'].append(
                    f'--gguf carries {len(layers)} residual-write layer(s) at the axis width '
                    f'{int(axes.shape[-1])} but the axis has {int(axes.shape[0])} rows: the arm '
                    f'artifact and the capture checkpoint do not agree on width/layers, so the '
                    f'printed edit line will refuse (NO_VERIFIED_ADAPTER) until they do')
        except (OSError, ValueError, KeyError) as error:
            report['notes'].append(
                f'--gguf could not be read as a GGUF header ({type(error).__name__}: {error}); '
                f'the axis was still fitted and written, and the printed edit line would do its '
                f'own discovery')
    else:
        report['notes'].append(
            f'--gguf {arm_path} does not exist, so the axis was not cross-checked against the arm '
            f'artifact; the printed edit line would refuse a missing file')

    # --- write the axis in the shape edit/route already read -------------------
    write_axis_atomic(Path(out), axes, {
        'schema': SCHEMA, 'rule': fit['rule'], 'label_bad': fit['label_bad'],
        'label_good': fit['label_good'], 'pairs': fit['pairs'],
        'pairs_used': fit['pairs_used'], 'rows_used': fit['rows_used'],
        'records': str(records_path), 'records_sha256': report['records']['sha256'],
        'base_axis': str(axis_path), 'base_axis_sha256': base['sha256'],
        'base_strength': float(args.apply_scale),
        'written_at': now_iso(),
        'note': ('residual axis fitted on the model with the base axis applied in memory; it is '
                 'applied ON TOP of the arm artifact, never instead of it'),
    })
    report['axis'] = {
        'path': str(out), 'sha256': sha256(out), 'bytes': out.stat().st_size,
        'shape': [int(axes.shape[0]), int(axes.shape[1])], 'dtype': str(axes.dtype),
        'rows_nonzero': int((axes.abs().sum(dim=1) > 0).sum()),
        'key': 'axes',
    }

    next_scale = float(args.next_scale)
    arm = str(args.gguf)
    # The apply step writes a GGUF, so the name must be a .gguf (not the axis's .pt).
    arm_name = Path(arm).name
    applied_out = out.with_name(f'{Path(arm_name).stem}-{out.stem}.gguf')
    report['next'] = [
        cli_line('edit', '--gguf', arm, '--axes', str(out), '--scale', f'{next_scale:g}',
                 '--apply', '--out', str(applied_out)),
        cli_line('route', '--gguf', arm, '--axes', str(out), '--scale', f'{next_scale:g}',
                 'survey'),
    ]
    report['notes'].extend([
        'the next command edits the ARM artifact (--gguf) on top of the edit it already carries; '
        'the residual axis was fitted on residuals of the model with the base axis applied in '
        'memory, so applying it to the un-edited base would remove a direction the base does not '
        'have in that form',
        f'--scale {next_scale:g} is a starting rung, not a measurement: the residual axis has no '
        'dose curve until the applied artifact is served and cert-read (METHODOLOGY R2/R6)',
        'whether the quantized grid can store the edit at that scale is decided by the printed '
        '`edit` command\'s own full-footprint CODEC_FLOOR gate (its preview per storage type); '
        'reprobe does not predict a codec reading it did not measure',
    ])
    if fit['rule'] == 'paired' and fit['pairs_used'] < 10:
        report['notes'].append(
            f'only {fit["pairs_used"]} pair(s) used; a pair count under 10 is thin — the lab\'s '
            '40-pair re-probe merely matched the single rung, so read a small-pair axis as a '
            'screening direction, not a frontier')
    report['notes'].append(
        'rank-1 removal is sign-invariant (W - a a^T W is the same edit for a and -a), so '
        'framed-minus-plain and plain-minus-framed fit the same merge target')
    return report
