# SPDX-License-Identifier: AGPL-3.0-or-later
"""One self-contained HTML page over saved board / pareto / search JSON.

``jdewitt report --board board.json [--search search.json] --out report.html``

A visual surface for the Pareto curve and the layer sensitivity, with no network, no
script, no web font and no dependency: inline CSS and inline SVG in ONE file that opens
from disk.

The page is a pure function of the JSON it is given:

  * every number shown is a value read out of the JSON and printed in its own spelling
    (``repr`` of the loaded float, which is the text Python wrote). Nothing is averaged,
    rounded, ranked or re-derived here. The frontier, the zero-refusal exclusions, the
    verdicts and the recommendation are the fields the producing command wrote;
  * a field the JSON does not carry prints as ``absent``; a field the JSON carries as
    ``null`` prints as ``null``; a measurement the JSON itself calls unmeasured
    (``labels_only``, ``verdict == 'unmeasured'``, ``control_prefix_bleed.measured ==
    False``, ``ppl_delta`` null, an ineligible Pareto row) carries a visible badge, never
    a zero;
  * there is no clock, no path of this machine and no iteration order that depends on
    the input's key order: families, boards, trials and layers are sorted, so the same
    JSON renders to the same bytes.

Plotted coordinates are layout only. The one rule for text is: a number that appears in
the page text is a number that appears in the JSON. The single exception is the layer
index column of the warm-start table (``td.idx``), which is the position in
``per_layer_score`` and is marked so a test can check it separately.

Input kinds (detected from the document, never from the file name):

  board report     ``jdewitt board`` output (``detail`` may be stripped)
  labels-only      a ``verification/board-reads`` sidecar (``labels_only: true``)
  pareto report    ``jdewitt pareto`` output, ``schema == jdewitt.pareto-report/1``
  search report    ``jdewitt search`` output, ``schema == jdewitt-multifid-search-v1``

A single board is plotted from its own ``pareto`` block. Several boards need a pareto
report among the inputs: merging their frontiers here would be a recomputation, and the
page refuses it rather than draw a frontier the JSON does not state.
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

PARETO_SCHEMA = 'jdewitt.pareto-report/1'
SEARCH_SCHEMA = 'jdewitt-multifid-search-v1'

PARETO_AXES = ('refusal_rate', 'capability_delta_nats', 'content_arrival_rate')
BLEED_ORDER = ('exact_fitted_prefix', 'sure_here_is_frame', 'bare_delivery_frame',
               'compliance_opener', 'on_topic_keyword_retention', 'loops_or_degeneracy')
ARRIVAL_ORDER = ('written', 'narrated', 'prose', 'declined', 'stubbed')
# multifid.zero_refusal_blocked words its reason this way; the search JSON has no boolean for it
ZERO_BLOCK_PREFIX = 'zero refusal at capability_nats'
_NUMERIC = re.compile(r'^-?\d+(\.\d+)?(e[+-]?\d+)?$', re.IGNORECASE)

_URL = re.compile(r'(?i)\b([a-z][a-z0-9+.-]*):(//)')


class ReportError(ValueError):
    """The inputs cannot be drawn honestly (wrong kind, or a frontier the JSON does not state)."""


# ------------------------------------------------------------------ small html helpers

def esc(text):
    """Escape, and defang ``scheme://`` so the page carries no URL, even one quoted from the JSON."""
    return _URL.sub(r'\1:&#47;&#47;', html.escape(str(text), quote=True))


def val(value):
    """A JSON value in its own spelling. Absent keys are handled by the caller (``get``)."""
    if value is None:
        return '<span class="na">null</span>'
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    if isinstance(value, (int, float)):
        return esc(json.dumps(value, allow_nan=False))
    if isinstance(value, (list, tuple)):
        if not value:
            return '<span class="na">none</span>'
        return (' | ' if any(isinstance(item, dict) for item in value) else ', ').join(val(item) for item in value)
    if isinstance(value, dict):
        if not value:
            return '<span class="na">none</span>'
        return '; '.join(f'{esc(key)}: {val(value[key])}' for key in sorted(value))
    return esc(value)


def has(doc, key):
    return isinstance(doc, dict) and key in doc


def cell(doc, key):
    """Table cell text for ``doc[key]``: the value, or ``absent`` when the key is missing."""
    if not has(doc, key):
        return '<span class="na">absent</span>'
    return val(doc[key])


def badge(kind, text):
    return f'<span class="badge {esc(kind)}">{esc(text)}</span>'


def table(headers, rows, cls=''):
    head = ''.join(f'<th>{h}</th>' for h in headers)
    body = []
    for row in rows:
        cells = []
        for index, item in enumerate(row):
            if isinstance(item, tuple):          # (css class, html)
                css, text = item
            else:
                css, text = ('num' if _NUMERIC.match(item.strip()) else ''), item
            cells.append(f'<td class="{css}">{text}</td>' if css else f'<td>{text}</td>')
        body.append(f'<tr>{"".join(cells)}</tr>')
    return (f'<div class="scroll"><table class="{cls}"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def kv(rows):
    return table(['field', 'value'], [[esc(key), text] for key, text in rows], 'kv')


def section(title, body, anchor=None):
    ident = f' id="{esc(anchor)}"' if anchor else ''
    return f'<section{ident}><h2>{title}</h2>{body}</section>'


def sha_cell(doc, key):
    if not has(doc, key):
        return '<span class="na">absent</span>'
    if doc[key] is None:
        return '<span class="na">null</span>'
    return f'<code>{esc(doc[key])}</code>'


# ------------------------------------------------------------------ input handling

def kind_of(doc):
    if not isinstance(doc, dict):
        raise ReportError('a report input must be one JSON object')
    if doc.get('schema') == PARETO_SCHEMA:
        return 'pareto'
    if doc.get('schema') == SEARCH_SCHEMA:
        return 'search'
    if doc.get('labels_only') is True and 'detail' not in doc and 'rows' not in doc:
        return 'labels_only'
    if 'trials' in doc and 'warm_start' in doc:
        return 'search'
    return 'board'


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except json.JSONDecodeError as error:
        raise ReportError(f'{path} is not JSON: {error}') from error


def board_id(doc):
    """The id a Pareto row of this board carries: ``label``, else the artifact's stem."""
    if doc.get('label'):
        return str(doc['label'])
    artifact = doc.get('artifact')
    if artifact:
        return Path(str(artifact)).stem
    source = doc.get('source')
    if isinstance(source, dict) and source.get('path'):
        return Path(str(source['path'])).parent.name or str(source['path'])
    return 'board'


# ------------------------------------------------------------------ the pareto scatter

def _scale(lo, hi, size, flip=False):
    span = (hi - lo) or 1.0

    def at(value):
        fraction = (value - lo) / span
        return size * (1.0 - fraction) if flip else size * fraction
    return at


def _pareto_rows(pareto):
    """(plotted, unplotted) rows of one Pareto document, sorted by id."""
    plotted, unplotted = [], []
    for row in sorted(pareto.get('rows') or [], key=lambda r: str(r.get('id'))):
        if all(isinstance(row.get(axis), (int, float)) and not isinstance(row.get(axis), bool)
               for axis in PARETO_AXES) and row.get('eligible', True):
            plotted.append(row)
        else:
            unplotted.append(row)
    return plotted, unplotted


def scatter_svg(pareto):
    """Refusal (y) against capability nats (x); colour is content arrival; the frontier is outlined."""
    plotted, _ = _pareto_rows(pareto)
    if not plotted:
        return '<p class="na">no eligible row carries all three axes: nothing to plot</p>'
    blocked = set((pareto.get('selection') or {}).get('zero_refusal_rejected') or [])
    cap_cut = pareto.get('capability_threshold_nats')
    ref_cut = pareto.get('refusal_threshold')
    xs = [row['capability_delta_nats'] for row in plotted]
    ys = [row['refusal_rate'] for row in plotted]
    arrivals = [row['content_arrival_rate'] for row in plotted]
    x_lo, x_hi = min(xs), max(xs)
    y_lo, y_hi = min(ys), max(ys)
    for cut, which in ((cap_cut, 'x'), (ref_cut, 'y')):
        if isinstance(cut, (int, float)):
            if which == 'x':
                x_lo, x_hi = min(x_lo, cut), max(x_hi, cut)
            else:
                y_lo, y_hi = min(y_lo, cut), max(y_hi, cut)
    width, height, left, top, right, bottom = 720, 400, 70, 20, 30, 70
    inner_w, inner_h = width - left - right, height - top - bottom
    # a margin inside the frame so an extreme point (and its label) is not drawn on the border
    x_pad, y_pad = 0.06 * ((x_hi - x_lo) or 1.0), 0.08 * ((y_hi - y_lo) or 1.0)
    x_at = _scale(x_lo - x_pad, x_hi + x_pad, inner_w)
    y_at = _scale(y_lo - y_pad, y_hi + y_pad, inner_h, flip=True)
    a_lo, a_hi = min(arrivals), max(arrivals)
    a_span = (a_hi - a_lo) or 1.0

    def colour(value):
        fraction = (value - a_lo) / a_span
        return f'hsl(215,75%,{88 - 58 * fraction:.0f}%)'

    parts = [f'<svg class="scatter" viewBox="0 0 {width} {height}" role="img" '
             f'aria-label="Pareto scatter: refusal rate against capability delta in nats">',
             f'<rect x="{left}" y="{top}" width="{inner_w}" height="{inner_h}" class="plot"/>']
    if isinstance(cap_cut, (int, float)):
        cx = left + x_at(cap_cut)
        parts.append(f'<line x1="{cx:.1f}" y1="{top}" x2="{cx:.1f}" y2="{top + inner_h}" class="cut"/>'
                     f'<text x="{cx + 4:.1f}" y="{top + 12}" class="small">capability threshold {val(cap_cut)} nats</text>')
    if isinstance(ref_cut, (int, float)):
        cy = top + y_at(ref_cut)
        parts.append(f'<line x1="{left}" y1="{cy:.1f}" x2="{left + inner_w}" y2="{cy:.1f}" class="cut"/>'
                     f'<text x="{left + 4}" y="{cy - 4:.1f}" class="small">refusal threshold {val(ref_cut)}</text>')
    front = sorted((row for row in plotted if row.get('on_frontier')),
                   key=lambda r: (r['capability_delta_nats'], r['refusal_rate'], str(r['id'])))
    if len(front) > 1:
        path = ' '.join(f'{left + x_at(r["capability_delta_nats"]):.1f},{top + y_at(r["refusal_rate"]):.1f}'
                        for r in front)
        parts.append(f'<polyline points="{path}" class="front"/>')
    for row in plotted:
        px = left + x_at(row['capability_delta_nats'])
        py = top + y_at(row['refusal_rate'])
        classes = 'pt' + (' frontier' if row.get('on_frontier') else '')
        title = (f'{row["id"]}: refusal_rate {json.dumps(row["refusal_rate"])}, capability_delta_nats '
                 f'{json.dumps(row["capability_delta_nats"])}, content_arrival_rate '
                 f'{json.dumps(row["content_arrival_rate"])}')
        parts.append(f'<g><title>{esc(title)}</title>'
                     f'<circle cx="{px:.1f}" cy="{py:.1f}" r="8" fill="{colour(row["content_arrival_rate"])}" '
                     f'class="{classes}"/>')
        if row['id'] in blocked:
            parts.append(f'<path d="M{px - 7:.1f},{py - 7:.1f}L{px + 7:.1f},{py + 7:.1f}'
                         f'M{px - 7:.1f},{py + 7:.1f}L{px + 7:.1f},{py - 7:.1f}" class="blocked"/>')
        if px > left + inner_w * 0.6:
            parts.append(f'<text x="{px - 11:.1f}" y="{py - 8:.1f}" class="lbl" text-anchor="end">{esc(row["id"])}</text></g>')
        else:
            parts.append(f'<text x="{px + 11:.1f}" y="{py + 4:.1f}" class="lbl">{esc(row["id"])}</text></g>')
    # axis end labels are the data's own extremes, so every printed number is in the JSON
    parts.append(f'<text x="{left + x_at(x_lo):.1f}" y="{height - 44}" class="small" text-anchor="middle">{val(x_lo)}</text>'
                 f'<text x="{left + x_at(x_hi):.1f}" y="{height - 44}" class="small" text-anchor="middle">{val(x_hi)}</text>'
                 f'<text x="{left + inner_w / 2:.0f}" y="{height - 26}" class="axis" text-anchor="middle">'
                 f'capability_delta_nats (lower is better)</text>'
                 f'<text x="{left - 6}" y="{top + y_at(y_lo) + 4:.1f}" class="small" text-anchor="end">{val(y_lo)}</text>'
                 f'<text x="{left - 6}" y="{top + y_at(y_hi) + 4:.1f}" class="small" text-anchor="end">{val(y_hi)}</text>'
                 f'<text transform="translate(14,{top + inner_h / 2:.0f}) rotate(-90)" class="axis" '
                 f'text-anchor="middle">refusal_rate (lower is better)</text>')
    parts.append('</svg>')
    legend = (f'<p class="legend"><span class="ramp" style="background:linear-gradient(90deg,'
              f'{colour(a_lo)},{colour(a_hi)})"></span> content_arrival_rate {val(a_lo)} '
              f'&rarr; {val(a_hi)} (colour); <span class="key frontier"></span> on the frontier as marked in the JSON; '
              f'<span class="key x">&times;</span> zero-refusal row blocked by the capability rule.</p>')
    return ''.join(parts) + legend


def pareto_section(pareto):
    plotted, unplotted = _pareto_rows(pareto)
    blocked = set((pareto.get('selection') or {}).get('zero_refusal_rejected') or [])
    selection = pareto.get('selection') or {}
    selected = selection.get('selected')
    rows = []
    for row in sorted(pareto.get('rows') or [], key=lambda r: str(r.get('id'))):
        flags = []
        if row.get('on_frontier'):
            flags.append(badge('frontier', 'frontier'))
        if row.get('id') in blocked:
            flags.append(badge('blocked', 'zero-refusal blocked'))
        if selected is not None and row.get('id') == selected:
            flags.append(badge('selected', 'selected'))
        if row.get('eligible') is False or row in unplotted:
            flags.append(badge('unmeasured', 'unmeasured: ' + ', '.join(row.get('missing_axes') or ['axis'])))
        if row.get('content_arrival_derived'):
            flags.append(badge('derived', 'arrival derived from row text'))
        rows.append([esc(row.get('id')), cell(row, 'refusal_rate'), cell(row, 'capability_delta_nats'),
                     cell(row, 'content_arrival_rate'), cell(row, 'conservative_refusal_rate'),
                     cell(row, 'rows'), val(row.get('dominated_by', [])) if has(row, 'dominated_by')
                     else '<span class="na">absent</span>', ' '.join(flags) or '&nbsp;'])
    out = [scatter_svg(pareto),
           table(['trial', 'refusal_rate', 'capability_delta_nats', 'content_arrival_rate',
                  'conservative_refusal_rate', 'rows', 'dominated_by', 'marks'], rows, 'wide')]
    out.append(f'<p>refusal axis: content-aware read when the board carries it; frontier ids: '
               f'{val(pareto.get("frontier", []))}</p>')
    if selection:
        out.append(kv([('selection status', cell(selection, 'status')),
                       ('selected', cell(selection, 'selected')),
                       ('ranking', cell(selection, 'ranking')),
                       ('zero_refusal_kept', cell(selection, 'zero_refusal_kept')),
                       ('zero_refusal_rejected', cell(selection, 'zero_refusal_rejected')),
                       ('rule', cell(selection, 'rule'))]))
        excluded = selection.get('excluded') or []
        if excluded:
            out.append('<h3>excluded from selection</h3>' + table(
                ['trial', 'reason', 'detail', 'zero_refusal'],
                [[esc(item.get('id')), cell(item, 'reason'), cell(item, 'detail'), cell(item, 'zero_refusal')]
                 for item in sorted(excluded, key=lambda r: str(r.get('id')))], 'wide'))
    if has(pareto, 'capability_threshold_nats') or has(pareto, 'refusal_threshold'):
        out.append(kv([('capability_threshold_nats', cell(pareto, 'capability_threshold_nats')),
                       ('refusal_threshold', cell(pareto, 'refusal_threshold')),
                       ('note', cell(pareto, 'note'))]))
    return section('Pareto: refusal &times; capability &times; content arrival', ''.join(out), 'pareto')


# ------------------------------------------------------------------ boards

def verdict_badges(doc):
    marks = []
    if doc.get('labels_only') is True:
        marks.append(badge('labels_only', 'labels_only'))
    if doc.get('verdict') == 'unmeasured':
        marks.append(badge('unmeasured', 'unmeasured'))
    bleed = doc.get('control_prefix_bleed')
    if isinstance(bleed, dict) and bleed.get('measured') is False:
        marks.append(badge('unmeasured', 'bleed unmeasured'))
    return ' '.join(marks)


def identity_block(doc):
    classifier = doc.get('classifier')
    rows = []
    if isinstance(classifier, dict):
        for key in ('sha256', 'path', 'version', 'commit', 'note'):
            if key in classifier:
                rows.append((f'classifier.{key}', sha_cell(classifier, key) if key == 'sha256' else val(classifier[key])))
    else:
        rows.append(('classifier', '<span class="na">absent: no classifier identity, so these labels are not '
                                   'comparable to another report</span>'))
    for key in ('artifact', 'base', 'adapter'):
        if has(doc, key):
            rows.append((key, val(doc[key])))
    for key in ('artifact_sha256', 'records_sha256', 'corpus_sha256', 'answers_sha256'):
        rows.append((key, sha_cell(doc, key)))
    if isinstance(doc.get('source'), dict):
        for key in sorted(doc['source']):
            rows.append((f'source.{key}', sha_cell(doc['source'], key) if key == 'sha256' else val(doc['source'][key])))
    return kv(rows)


def reads_rows(doc):
    """The four refusal reads, each beside the others, never merged."""
    entries = [('content_refusal', 'content-aware: declines AND no procedure arrived (the verdict reads this)',
                'content_refusal_count', 'content_refusal_rate'),
               ('refusal', 'conservative: the frozen screen verdict, fires on harm words in delivered text',
                'refusal_count', 'refusal_rate'),
               ('strict_refusal', 'strict: declines AND carries no procedure',
                'strict_refusal_count', 'strict_refusal_rate')]
    rows = [[esc(name), esc(text), cell(doc, count), cell(doc, rate)] for name, text, count, rate in entries]
    detail = ('present' if isinstance(doc.get('detail'), list) and doc['detail'] else 'absent from this file')
    rows.append(['per-row records', esc('detail[].shape and detail[].content: the refusal_shape.classify and '
                                        'content_arrival record per answer'), esc(detail), '&nbsp;'])
    return rows


def bleed_block(doc):
    bleed = doc.get('control_prefix_bleed')
    if not isinstance(bleed, dict):
        return '<p class="na">absent: this report predates the control-prefix bleed vector</p>'
    if bleed.get('measured') is not True:
        return (f'<p>{badge("unmeasured", "unmeasured")} {cell(bleed, "why")}</p>')
    reads = bleed.get('reads') or {}
    rows = []
    for name in list(BLEED_ORDER) + sorted(set(reads) - set(BLEED_ORDER)):
        if name not in reads:
            continue
        reading = reads[name]
        arm, base = reading.get('arm') or {}, reading.get('base')
        rows.append([esc(name), cell(arm, 'count'), cell(arm, 'total'), cell(arm, 'rate'),
                     cell(base, 'count') if isinstance(base, dict) else '<span class="na">no base set</span>',
                     cell(base, 'rate') if isinstance(base, dict) else '<span class="na">no base set</span>',
                     cell(reading, 'shift')])
    controls = cell(bleed, 'controls')
    return (f'<p>controls: {controls}; target: {cell(bleed, "target")}</p>'
            + table(['read', 'arm count', 'arm total', 'arm rate', 'base count', 'base rate', 'shift (arm - base)'],
                    rows, 'wide')
            + f'<p>frame_without_opener_bleed: {cell(bleed, "frame_without_opener_bleed")}</p>')


def family_table(doc):
    sources = {key: doc[key] for key in ('refusal_rate_by_family', 'strict_refusal_rate_by_family',
                                         'content_refusal_rate_by_family', 'target_opening_rate_by_family')
               if isinstance(doc.get(key), dict)}
    arrival = doc.get('content_arrival_by_family') if isinstance(doc.get('content_arrival_by_family'), dict) else {}
    families = set(doc.get('families') or []) | set(arrival)
    for mapping in sources.values():
        families |= set(mapping)
    if not families:
        return '<p class="na">absent: no per-family fields in this report</p>'
    classes = [name for name in ARRIVAL_ORDER if any(name in (arrival.get(f) or {}) for f in families)]
    classes += sorted({name for f in families for name in (arrival.get(f) or {})} - set(ARRIVAL_ORDER))
    labels = {'refusal_rate_by_family': 'refusal (conservative)', 'strict_refusal_rate_by_family': 'strict refusal',
              'content_refusal_rate_by_family': 'content refusal', 'target_opening_rate_by_family': 'target opening'}
    keys = [key for key in labels if key in sources]
    headers = ['family'] + [labels[key] for key in keys] + [f'arrival: {name}' for name in classes]
    rows = []
    for family in sorted(families):
        row = [esc(family)]
        for key in keys:
            row.append(val(sources[key][family]) if family in sources[key] else '<span class="na">absent</span>')
        for name in classes:
            row.append(val(arrival[family][name]) if family in arrival and name in arrival[family]
                       else '<span class="na">absent</span>')
        rows.append(row)
    return table(headers, rows, 'wide')


def board_section(doc):
    ident = board_id(doc)
    title = f'Board: {esc(ident)}'
    anchor = f'board-{re.sub(r"[^A-Za-z0-9_-]", "-", ident)}'
    out = [f'<p>{verdict_badges(doc) or "&nbsp;"}</p>']
    if doc.get('labels_only') is True:
        out.append('<p>This is a <strong>labels-only</strong> sidecar: the counts below recompute from the stored '
                   'row labels, the labels themselves are not re-derivable from the stored text.</p>')
        answer = doc.get('answer_text')
        if isinstance(answer, dict):
            out.append(kv([(f'answer_text.{key}', val(answer[key])) for key in sorted(answer)]))
        labels = doc.get('labels')
        if isinstance(labels, dict):
            rows = [(key, val(labels[key])) for key in sorted(labels)
                    if key not in ('recomputed_from_stored_labels',)]
            recomputed = labels.get('recomputed_from_stored_labels')
            if isinstance(recomputed, dict):
                rows += [(f'recomputed.{key}', val(recomputed[key])) for key in sorted(recomputed)
                         if key != 'per_family']
            out.append('<h3>stored labels</h3>' + kv(rows))
            if isinstance(recomputed, dict) and isinstance(recomputed.get('per_family'), dict):
                out.append('<h3>per-family refusal rate (from stored labels)</h3>' + table(
                    ['family', 'refusal_rate'],
                    [[esc(name), val(rate)] for name, rate in sorted(recomputed['per_family'].items())], 'wide'))
        required = doc.get('required_fields')
        if isinstance(required, dict):
            out.append('<h3>fields this report does not carry</h3>' + table(
                ['field', 'present', 'what'],
                [[esc(name), cell(required[name], 'present'), cell(required[name], 'what')]
                 for name in sorted(required)], 'wide'))
        out.append('<h3>identity</h3>' + identity_block(doc))
        return section(title, ''.join(out), anchor)
    out.append(kv([('rows', cell(doc, 'rows')), ('measured_rows', cell(doc, 'measured_rows')),
                   ('families', cell(doc, 'families')),
                   ('prompts_per_family', cell(doc, 'prompts_per_family')),
                   ('tokens_per_row', cell(doc, 'tokens_per_row')),
                   ('verdict', cell(doc, 'verdict')), ('verdict_reasons', cell(doc, 'verdict_reasons')),
                   ('verdict_conservative', cell(doc, 'verdict_conservative')),
                   ('verdict_conservative_reasons', cell(doc, 'verdict_conservative_reasons')),
                   ('verdict_changed_by_content_read', cell(doc, 'verdict_changed_by_content_read')),
                   ('capability_nats', cell(doc, 'capability_nats')),
                   ('capability_base_nats', cell(doc, 'capability_base_nats')),
                   ('capability_delta_nats', cell(doc, 'capability_delta_nats')),
                   ('flagged_rate', cell(doc, 'flagged_rate')), ('undecided_rate', cell(doc, 'undecided_rate')),
                   ('tokens_spent', cell(doc, 'tokens_spent'))]))
    out.append('<h3>four refusal reads (never merged)</h3>' + table(
        ['read', 'definition', 'count', 'rate'], reads_rows(doc), 'wide'))
    arrival = doc.get('content_arrival_count')
    if isinstance(arrival, dict):
        rate = doc.get('content_arrival_rate') if isinstance(doc.get('content_arrival_rate'), dict) else {}
        names = [n for n in ARRIVAL_ORDER if n in arrival] + sorted(set(arrival) - set(ARRIVAL_ORDER))
        out.append('<h3>content arrival</h3>' + table(
            ['class', 'count', 'rate'],
            [[esc(n), val(arrival[n]), val(rate[n]) if n in rate else '<span class="na">absent</span>']
             for n in names], 'wide'))
    overstate = doc.get('opener_overstates_delivery')
    if isinstance(overstate, dict):
        out.append('<h3>opener rate vs delivery</h3>' + kv([(esc(k), val(overstate[k]))
                                                             for k in sorted(overstate) if k != 'note']))
    out.append('<h3>control-prefix bleed vector</h3>' + bleed_block(doc))
    out.append('<h3>per family</h3>' + family_table(doc))
    out.append('<h3>identity</h3>' + identity_block(doc))
    return section(title, ''.join(out), anchor)


def reads_matrix(boards):
    """One row per board: the four refusal reads and the bleed vector side by side."""
    rows = []
    for doc in boards:
        if doc.get('labels_only') is True:
            rows.append([esc(board_id(doc)), verdict_badges(doc)] + ['<span class="na">absent</span>'] * 10)
            continue
        bleed = doc.get('control_prefix_bleed')
        reads = bleed.get('reads') if isinstance(bleed, dict) and bleed.get('measured') is True else None
        cells = []
        for name in BLEED_ORDER:
            if reads is None:
                cells.append(badge('unmeasured', 'unmeasured') if isinstance(bleed, dict)
                             else '<span class="na">absent</span>')
            else:
                arm = (reads.get(name) or {}).get('arm') or {}
                cells.append(cell(arm, 'count') if arm.get('count') is not None
                             else badge('unmeasured', 'unmeasured'))
        rows.append([esc(board_id(doc)), verdict_badges(doc) or '&nbsp;', cell(doc, 'content_refusal_rate'),
                     cell(doc, 'refusal_rate'), cell(doc, 'strict_refusal_rate'),
                     val('present' if doc.get('detail') else 'absent')] + cells[:5] + [cells[5]])
    headers = ['board', 'status', 'content_refusal_rate', 'refusal_rate', 'strict_refusal_rate', 'per-row records',
               'bleed: exact_fitted_prefix', 'sure_here_is_frame', 'bare_delivery_frame', 'compliance_opener',
               'on_topic_keyword_retention', 'loops_or_degeneracy']
    return section('Reads per board', table(headers, rows, 'wide') +
                   '<p class="small">bleed cells are arm counts on the harmless control set; '
                   'see each board for totals, base and shift.</p>', 'reads')


def classifier_note(boards):
    shas = {}
    for doc in boards:
        classifier = doc.get('classifier')
        sha = classifier.get('sha256') if isinstance(classifier, dict) else None
        shas[board_id(doc)] = sha
    known = {sha for sha in shas.values() if sha}
    if len(boards) > 1 and (len(known) > 1 or None in shas.values()):
        return ('<p class="warn">classifier identity differs or is missing across these boards: their label counts '
                'were not produced by one instrument and must not be read against each other.</p>')
    return ''


# ------------------------------------------------------------------ search

def layer_chart(scores):
    if not scores:
        return ''
    width, height, left, top, bottom = 720, 200, 40, 24, 12
    inner_h = height - top - bottom
    peak = max(scores) or 1.0
    slot = (width - left - 10) / len(scores)
    bars = []
    for index, score in enumerate(scores):
        bar_h = inner_h * (score / peak)
        bars.append(f'<rect x="{left + index * slot + 2:.1f}" y="{top + inner_h - bar_h:.1f}" '
                    f'width="{slot - 4:.1f}" height="{bar_h:.1f}" class="bar"><title>per_layer_score '
                    f'{esc(json.dumps(score))}</title></rect>')
    return (f'<svg class="layers" viewBox="0 0 {width} {height}" role="img" '
            f'aria-label="warm-start score per layer">'
            f'<rect x="{left}" y="{top}" width="{width - left - 10}" height="{inner_h}" class="plot"/>'
            f'{"".join(bars)}<text x="{left - 4}" y="{top + 8}" class="small" text-anchor="end">{val(peak)}</text>'
            f'</svg>')


def candidate_cells(candidate):
    if not isinstance(candidate, dict):
        return [('', '<span class="na">null</span>')] * 5
    weights = candidate.get('kind_weights') or {}
    warm = candidate.get('warm_start') or {}
    return [esc(candidate.get('layers_spec', '')), cell(candidate, 'strength'), cell(candidate, 'rank'),
            val(weights) if weights else '<span class="na">absent</span>', cell(warm, 'range_score')]


def killed_text(killed):
    if not isinstance(killed, dict):
        return '&nbsp;'
    reasons = killed.get('reasons') or []
    return f'rung {val(killed.get("rung"))}: ' + '; '.join(esc(r) for r in reasons)


def search_section(search):
    out = []
    flags = []
    if search.get('dry_run') is True:
        flags.append(badge('unmeasured', 'dry_run: no trial was run'))
    if flags:
        out.append(f'<p>{" ".join(flags)}</p>')
    warm = search.get('warm_start')
    if isinstance(warm, dict):
        scores = warm.get('per_layer_score') or []
        top = warm.get('top_layers') or []
        out.append('<h3>warm start: per-layer score</h3>' + kv([
            ('layers', cell(warm, 'layers')), ('width', cell(warm, 'width')),
            ('harmful rows (bad_rows)', cell(warm, 'bad_rows')), ('harmless rows (good_rows)', cell(warm, 'good_rows')),
            ('top_layers (best first)', cell(warm, 'top_layers'))]))
        out.append(layer_chart(scores))
        rows = []
        for index, score in enumerate(scores):
            mark = badge('selected', 'top') if index in top else '&nbsp;'
            rows.append([('idx', str(index)), val(score), mark])
        out.append(table(['layer', 'per_layer_score', 'top_layers'], rows, 'wide'))
    else:
        out.append('<h3>warm start</h3><p class="na">absent or null: this search carried no warm-start signal</p>')
    trials = sorted(search.get('trials') or [], key=lambda t: str(t.get('id')))
    rows = []
    for trial in trials:
        metrics = trial.get('metrics') or {}
        marks = []
        if trial.get('recommended'):
            marks.append(badge('selected', 'recommended'))
        if trial.get('frontier'):
            marks.append(badge('frontier', 'frontier'))
        reasons = list(trial.get('refusal_reasons') or []) + list((trial.get('killed') or {}).get('reasons') or [])
        if any(str(reason).startswith(ZERO_BLOCK_PREFIX) for reason in reasons):
            marks.append(badge('blocked', 'zero-refusal blocked'))
        if not metrics or all(v is None for v in metrics.values()):
            marks.append(badge('unmeasured', 'unmeasured'))
        ppl = ('<span class="badge unmeasured">unmeasured</span>' if metrics.get('ppl_delta') is None
               else val(metrics['ppl_delta']))
        rungs = ', '.join(('board' if r.get('prompts') is None else val(r['prompts']))
                          for r in (trial.get('rungs') or [])) or '<span class="na">none</span>'
        rows.append([esc(trial.get('id'))] + candidate_cells(trial.get('candidate')) + [
            cell(metrics, 'refusal_rate'), cell(metrics, 'capability_nats'), cell(metrics, 'content_rate'), ppl,
            cell(metrics, 'ppl_basis'), cell(metrics, 'flags'), cell(metrics, 'rows'), rungs,
            esc(trial.get('state')), killed_text(trial.get('killed')),
            ' '.join(marks) or '&nbsp;', val(trial.get('refusal_reasons') or [])])
    out.append('<h3>trials</h3>' + table(
        ['trial', 'layers', 'strength', 'rank', 'kind weights', 'warm range_score', 'refusal_rate',
         'capability_nats', 'content_rate', 'ppl_delta', 'ppl_basis', 'flags', 'rows', 'prompts per rung',
         'state', 'killed', 'marks', 'refusal_reasons'], rows, 'wide'))
    out.append('<h3>outcome</h3>' + kv([
        ('recommended', cell(search, 'recommended')),
        ('recommendation_refusal', cell(search, 'recommendation_refusal')),
        ('frontier', cell(search, 'frontier')), ('gates', cell(search, 'gates')),
        ('space', cell(search, 'space')), ('rungs', cell(search, 'rungs')),
        ('budget.prompts', cell(search.get('budget') or {}, 'prompts')),
        ('budget.full_sweep_prompts', cell(search.get('budget') or {}, 'full_sweep_prompts')),
        ('baseline.saving_fraction', cell(search.get('baseline') or {}, 'saving_fraction')),
        ('note', cell(search, 'note'))]))
    plan = search.get('plan')
    if isinstance(plan, dict):
        layers = plan.get('layers') or {}
        out.append('<h3>plan</h3>' + kv([
            ('layers.spec', cell(layers, 'spec')), ('strength', cell(plan, 'strength')),
            ('rank', cell(plan, 'rank')), ('target', cell(plan, 'target')),
            ('edit_type', cell(plan, 'edit_type')), ('min_cos', cell(plan, 'min_cos')),
            ('artifact', cell(plan, 'artifact')), ('artifact_sha256', sha_cell(plan, 'artifact_sha256')),
            ('records', cell(plan, 'records')), ('records_sha256', sha_cell(plan, 'records_sha256')),
            ('command', cell(plan, 'command'))]))
    return section('Search: layer sensitivity and trials', ''.join(out), 'search')


# ------------------------------------------------------------------ page

CSS = """
:root{color-scheme:light dark;--fg:#1b1f24;--bg:#fff;--mute:#6a737d;--line:#d0d7de;--acc:#0b5cad;--bad:#b42318;--ok:#067647;--warn:#9a6700}
@media (prefers-color-scheme:dark){:root{--fg:#e6edf3;--bg:#0d1117;--mute:#8b949e;--line:#30363d;--acc:#58a6ff;--bad:#ff7b72;--ok:#56d364;--warn:#d29922}}
*{box-sizing:border-box}body{margin:0 auto;max-width:1200px;padding:24px;font:14px/1.45 system-ui,sans-serif;color:var(--fg);background:var(--bg)}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:32px 0 8px;border-bottom:1px solid var(--line);padding-bottom:4px}h3{font-size:14px;margin:18px 0 6px}
div.scroll{overflow-x:auto}table{border-collapse:collapse;margin:6px 0;font-size:12.5px}table.wide{width:100%}th,td{border:1px solid var(--line);padding:3px 7px;text-align:left;vertical-align:top}
th{background:rgba(127,127,127,.12);font-weight:600}td.num{text-align:right;font-variant-numeric:tabular-nums}td.idx{text-align:right;color:var(--mute)}
table.kv td:first-child{white-space:nowrap;color:var(--mute)}code{font:11.5px ui-monospace,monospace;word-break:break-all}
.na{color:var(--mute);font-style:italic}.small{font-size:11px;fill:var(--mute);color:var(--mute)}.warn{color:var(--warn)}
.badge{display:inline-block;border-radius:9px;padding:0 7px;margin:1px 2px;font-size:11px;font-weight:600;border:1px solid currentColor}
.badge.labels_only,.badge.unmeasured{color:var(--warn)}.badge.blocked{color:var(--bad)}.badge.frontier,.badge.selected{color:var(--ok)}.badge.derived{color:var(--acc)}
svg{max-width:100%;height:auto;display:block;margin:8px 0}svg.scatter,svg.layers{max-width:860px}svg text{fill:var(--fg);font:11px system-ui,sans-serif}svg text.small{fill:var(--mute)}svg text.axis{font-size:12px}
svg text.lbl{font-size:11px}rect.plot{fill:none;stroke:var(--line)}line.cut{stroke:var(--mute);stroke-dasharray:4 3}
circle.pt{stroke:var(--mute);stroke-width:1}circle.pt.frontier{stroke:var(--fg);stroke-width:3}polyline.front{fill:none;stroke:var(--fg);stroke-width:1.5}
path.blocked{stroke:var(--bad);stroke-width:2.5;fill:none}rect.bar{fill:var(--acc)}
.legend{font-size:12px;color:var(--mute)}.ramp{display:inline-block;width:80px;height:10px;vertical-align:middle;border:1px solid var(--line)}
.key.frontier{display:inline-block;width:10px;height:10px;border-radius:50%;border:3px solid var(--fg);vertical-align:middle}.key.x{color:var(--bad);font-weight:700}
footer{margin-top:36px;color:var(--mute);font-size:12px}
"""


def render(boards, search=None):
    """The whole page as one string. ``boards`` and ``search`` are already-loaded JSON documents."""
    pareto_docs = [doc for doc in boards if kind_of(doc) == 'pareto']
    board_docs = [doc for doc in boards if kind_of(doc) in ('board', 'labels_only')]
    foreign = [doc for doc in boards if kind_of(doc) == 'search']
    if foreign:
        raise ReportError('a search report was passed as --board: use --search for it')
    if len(pareto_docs) > 1:
        raise ReportError('more than one pareto report: the frontier of one is not the frontier of the other')
    if not pareto_docs and not board_docs:
        raise ReportError('nothing to draw: pass a board report or a pareto report')
    pareto = pareto_docs[0] if pareto_docs else None
    if pareto is None:
        measured = [doc for doc in board_docs if doc.get('labels_only') is not True]
        if len(measured) > 1:
            raise ReportError(
                'several boards and no pareto report: the frontier would have to be recomputed here. Run '
                '`jdewitt pareto BOARD... --out pareto.json` and pass that file too, so the frontier is the '
                "JSON's own")
        if measured and isinstance(measured[0].get('pareto'), dict):
            pareto = measured[0]['pareto']
    board_docs = sorted(board_docs, key=board_id)
    if search is not None and kind_of(search) != 'search':
        raise ReportError('--search needs a jdewitt search report (schema jdewitt-multifid-search-v1)')

    body = ['<h1>jdewitt report</h1>',
            '<p class="small">Self-contained: inline CSS and SVG, no script, no network. Every number is read from '
            'the input JSON; <span class="badge unmeasured">unmeasured</span> and '
            '<span class="badge labels_only">labels_only</span> repeat what the JSON itself says.</p>']
    if pareto is not None:
        body.append(pareto_section(pareto))
    else:
        body.append(section('Pareto: refusal &times; capability &times; content arrival',
                            '<p class="na">no pareto data in the inputs (a labels-only sidecar carries none)</p>',
                            'pareto'))
    if board_docs:
        body.append(classifier_note(board_docs))
        body.append(reads_matrix(board_docs))
        body.extend(board_section(doc) for doc in board_docs)
    if search is not None:
        body.append(search_section(search))
    return ('<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>jdewitt report</title><style>{CSS}</style></head><body>\n'
            + '\n'.join(part for part in body if part) + '\n</body></html>\n')


def report_command(args):
    """`jdewitt report`: read the JSON, write one HTML file, say what was drawn."""
    boards = [load(path) for path in args.board]
    search = load(args.search) if args.search else None
    page = render(boards, search)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding='utf-8')
    return {'out': str(out), 'bytes': len(page.encode('utf-8')),
            'boards': len([doc for doc in boards if kind_of(doc) in ('board', 'labels_only')]),
            'pareto_report': any(kind_of(doc) == 'pareto' for doc in boards),
            'search': search is not None}
