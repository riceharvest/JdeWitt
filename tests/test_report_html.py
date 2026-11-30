# SPDX-License-Identifier: AGPL-3.0-or-later
"""`jdewitt report`: the self-contained HTML page, rendered from committed fixture JSON.

What is pinned here, none of it needing a GPU, a model or a network:

  * the page is ONE file with no external reference of any kind (and a URL quoted by the JSON
    is defanged rather than linked);
  * every number in the page text appears in the input JSON, and every numeric table cell is
    a numeric leaf of the JSON, compared by value; the one marked exception (the layer index
    column) is checked against ``len(per_layer_score)`` instead;
  * the per-family table agrees with the JSON family by family (no recomputation);
  * badges say what the JSON says (``labels_only``, ``unmeasured``, zero-refusal blocked);
  * the output is byte-stable: input key order and board order do not move it, and it equals the
    committed golden page (regenerate with ``JDEWITT_UPDATE_GOLDEN=1 pytest tests/test_report_html.py``).
"""
from __future__ import annotations

import copy
import json
import os
import random
import re
import subprocess
import sys
from html import unescape
from html.parser import HTMLParser
from pathlib import Path

import pytest

from jdewitt import report_html
from jdewitt.report_html import ReportError, render

FIXTURES = Path(__file__).parent / 'fixtures' / 'report'
GOLDEN = FIXTURES / 'report.golden.html'
ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((FIXTURES / name).read_text())


def inputs():
    boards = [load('board-modern.json'), load('board-legacy.json'), load('board-labels-only.json'),
              load('pareto.json')]
    return boards, load('search.json')


def page(boards=None, search=None):
    if boards is None:
        boards, search = inputs()
    return render(boards, search)


# ------------------------------------------------------------------ html reading helpers

class Tables(HTMLParser):
    """Collects visible text, every table's rows (cell text + css class), and the tags seen."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tags: list = []
        self.tables: list = []
        self.text: list = []
        self._row: list | None = None
        self._cell: dict | None = None
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))
        if tag == 'style':
            self._skip += 1
        elif tag == 'table':
            self.tables.append({'rows': [], 'class': dict(attrs).get('class')})
        elif tag == 'tr':
            self._row = []
        elif tag in ('td', 'th'):
            self._cell = {'text': '', 'class': dict(attrs).get('class', ''), 'tag': tag}

    def handle_endtag(self, tag):
        if tag == 'style':
            self._skip -= 1
        elif tag in ('td', 'th') and self._cell is not None and self._row is not None:
            self._row.append(self._cell)
            self._cell = None
        elif tag == 'tr' and self._row is not None:
            self.tables[-1]['rows'].append(self._row)
            self._row = None

    def handle_data(self, data):
        if self._skip:
            return
        if self._cell is not None:
            self._cell['text'] += data
        if self._cell is None or self._cell['class'] != 'idx':
            self.text.append(data)         # the layer-index column is checked separately


def parse(html_text):
    reader = Tables()
    reader.feed(html_text)
    return reader


def table_with_header(reader, first_header):
    for found in reader.tables:
        rows = found['rows']
        if rows and rows[0] and rows[0][0]['text'] == first_header:
            yield found


NUMBER = re.compile(r'\d+(?:\.\d+)?')


def number_leaves(documents):
    """Every numeric leaf of the JSON documents, as floats (bools are not numbers)."""
    leaves = set()

    def walk(node):
        if isinstance(node, bool):
            return
        if isinstance(node, (int, float)):
            leaves.add(float(node))
        elif isinstance(node, dict):
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
    for document in documents:
        walk(document)
    return leaves


def all_json_tokens(documents):
    """Digit runs anywhere in the JSON text: keys, strings and numbers alike."""
    tokens = set()
    for document in documents:
        tokens.update(NUMBER.findall(json.dumps(document)))
    return tokens


# ------------------------------------------------------------------ self-containment

def test_page_is_one_file_with_no_external_reference():
    html_text = page()
    reader = parse(html_text)
    tags = {tag for tag, _ in reader.tags}
    assert not tags & {'script', 'link', 'img', 'iframe', 'object', 'embed', 'audio', 'video', 'form', 'a',
                       'base', 'source'}
    for _tag, attrs in reader.tags:
        for name, value in attrs.items():
            assert name not in {'src', 'href', 'action', 'xlink:href', 'srcset', 'poster', 'data'}
            assert not name.startswith('on')
            assert not re.search(r'(?i)(https?:|ftp:|file:|//|url\()', value or ''), (name, value)
    assert not re.search(r'(?i)(https?|ftp|file)://', html_text)
    assert '@import' not in html_text and 'url(' not in html_text
    assert 'xmlns' not in html_text          # inline SVG in HTML5 needs no namespace URL
    assert html_text.startswith('<!DOCTYPE html>')


def test_a_url_quoted_by_the_json_is_defanged_not_linked():
    boards, search = inputs()
    boards[0]['verdict_reasons'] = ['see https://example.invalid/x and http://example.invalid/y']
    search['note'] = 'mirror at ftp://example.invalid/z'
    html_text = page(boards, search)
    assert not re.search(r'(?i)[a-z]+://', html_text)
    assert 'example.invalid/x' in html_text      # the text survives, only the scheme separator is escaped


def test_script_in_the_json_is_escaped():
    boards, search = inputs()
    boards[0]['verdict_reasons'] = ['<script>alert(1)</script>']
    html_text = page(boards, search)
    assert '<script' not in html_text and '&lt;script&gt;' in html_text


# ------------------------------------------------------------------ every number comes from the JSON

def test_every_number_in_the_page_text_is_in_the_json():
    boards, search = inputs()
    reader = parse(page(boards, search))
    # the layer index column is the position in per_layer_score, not a JSON number: checked apart
    idx = [c['text'] for t in reader.tables for row in t['rows'] for c in row if c['class'] == 'idx']
    assert idx == [str(i) for i in range(len(search['warm_start']['per_layer_score']))]
    tokens = set(NUMBER.findall(unescape('\n'.join(reader.text))))
    allowed = all_json_tokens(boards + [search])
    assert tokens, 'a page with no numbers did not render the data'
    assert tokens <= allowed, f'numbers not in the JSON: {sorted(tokens - allowed)}'


def test_every_numeric_cell_is_a_numeric_leaf_of_the_json():
    boards, search = inputs()
    reader = parse(page(boards, search))
    leaves = number_leaves(boards + [search])
    checked = 0
    for t in reader.tables:
        for row in t['rows'][1:]:
            for c in row:
                text = c['text'].strip()
                if c['class'] == 'idx' or not re.fullmatch(r'-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?', text):
                    continue
                assert float(text) in leaves, f'cell {text!r} is not a number in the JSON'
                checked += 1
    assert checked > 100


def test_numbers_are_printed_in_the_jsons_own_spelling():
    boards, search = inputs()
    html_text = page(boards, search)
    modern = boards[0]
    for key in ('content_refusal_rate', 'refusal_rate', 'strict_refusal_rate', 'capability_delta_nats',
                'capability_nats', 'capability_base_nats', 'flagged_rate'):
        assert f'<td class="num">{json.dumps(modern[key])}</td>' in html_text, key


def test_family_table_agrees_with_the_json_family_by_family():
    boards, _ = inputs()
    modern = boards[0]
    reader = parse(page())
    (family,) = [t for t in reader.tables if t['rows'][0][0]['text'] == 'family'
                 and len(t['rows'][0]) > 3 and t['rows'][0][1]['text'] == 'refusal (conservative)']
    header = [c['text'] for c in family['rows'][0]]
    body = {row[0]['text']: [c['text'] for c in row] for row in family['rows'][1:]}
    assert list(body) == sorted(modern['families']) == list(body)        # sorted, nothing dropped
    columns = {'refusal (conservative)': 'refusal_rate_by_family',
               'strict refusal': 'strict_refusal_rate_by_family',
               'content refusal': 'content_refusal_rate_by_family',
               'target opening': 'target_opening_rate_by_family'}
    for name, cells in body.items():
        for label, key in columns.items():
            assert cells[header.index(label)] == json.dumps(modern[key][name]), (name, label)
        for arrival in ('written', 'narrated', 'prose', 'declined', 'stubbed'):
            assert cells[header.index(f'arrival: {arrival}')] == \
                json.dumps(modern['content_arrival_by_family'][name][arrival]), (name, arrival)


def test_pareto_table_and_scatter_follow_the_json_frontier():
    pareto = load('pareto.json')
    html_text = page()
    reader = parse(html_text)
    (rows,) = [t['rows'] for t in reader.tables if t['rows'][0][0]['text'] == 'trial'
               and t['rows'][0][1]['text'] == 'refusal_rate' and t['rows'][0][2]['text'] == 'capability_delta_nats']
    by_id = {row[0]['text']: [c['text'] for c in row] for row in rows[1:]}
    assert list(by_id) == sorted(row['id'] for row in pareto['rows'])
    for row in pareto['rows']:
        cells = by_id[row['id']]
        assert cells[1] == json.dumps(row['refusal_rate'])
        assert cells[2] == (json.dumps(row['capability_delta_nats']) if row['capability_delta_nats'] is not None
                            else 'null')
        assert ('frontier' in cells[-1]) == row['on_frontier']
    eligible = [row for row in pareto['rows'] if row['eligible']]
    assert html_text.count('class="pt frontier"') == len(pareto['frontier'])
    assert html_text.count('class="pt"') == len(eligible) - len(pareto['frontier'])
    assert html_text.count('<path d="') == len(pareto['selection']['zero_refusal_rejected']) == 1
    assert 'zero-refusal blocked' in by_id['wrecked-zero-refusal'][-1]
    assert 'selected' in by_id['arm'][-1]


def test_hashes_and_classifier_identity_are_printed_from_the_json():
    boards, search = inputs()
    html_text = page(boards, search)
    modern = boards[0]
    for sha in (modern['classifier']['sha256'], modern['artifact_sha256'], modern['records_sha256'],
                modern['corpus_sha256'], boards[1]['artifact_sha256'], boards[1]['records_sha256'],
                search['plan']['artifact_sha256'], search['plan']['records_sha256']):
        assert f'<code>{sha}</code>' in html_text
    assert modern['classifier']['path'] in html_text and modern['classifier']['version'] in html_text
    # the older board has no classifier identity: said so, never a made-up one
    assert 'no classifier identity' in html_text
    assert 'classifier identity differs or is missing' in html_text


def test_four_reads_and_the_bleed_vector_come_from_the_board():
    boards, _ = inputs()
    modern = boards[0]
    reader = parse(page())
    # board sections are sorted by id: `arm` (the modern board) comes before `removal-arm`
    reads = [t['rows'] for t in reader.tables if t['rows'][0][0]['text'] == 'read'
             and t['rows'][0][1]['text'] == 'definition'][0]
    by_name = {row[0]['text']: [c['text'] for c in row] for row in reads[1:]}
    assert set(by_name) == {'content_refusal', 'refusal', 'strict_refusal', 'per-row records'}
    assert by_name['refusal'][2:] == [json.dumps(modern['refusal_count']), json.dumps(modern['refusal_rate'])]
    assert by_name['content_refusal'][2:] == [json.dumps(modern['content_refusal_count']),
                                              json.dumps(modern['content_refusal_rate'])]
    assert by_name['per-row records'][2] == 'absent from this file'
    bleed = modern['control_prefix_bleed']['reads']
    vector = [t['rows'] for t in reader.tables if t['rows'][0][0]['text'] == 'read'
              and t['rows'][0][1]['text'] == 'arm count'][0]
    shown = {row[0]['text']: [c['text'] for c in row] for row in vector[1:]}
    assert set(shown) == set(bleed) == set(report_html.BLEED_ORDER)
    for name, reading in bleed.items():
        cells = shown[name]
        assert cells[1] == json.dumps(reading['arm']['count'])
        assert cells[2] == json.dumps(reading['arm']['total'])
        assert cells[4] == json.dumps(reading['base']['count'])
        assert cells[6] == json.dumps(reading['shift'])


# ------------------------------------------------------------------ badges say what the JSON says

def test_labels_only_unmeasured_and_derived_badges():
    boards, search = inputs()
    html_text = page(boards, search)
    assert '<span class="badge labels_only">labels_only</span>' in html_text
    # the pareto row whose capability axis is null is listed, badged, and NOT plotted
    assert 'unmeasured: capability_delta_nats' in html_text
    assert html_text.count('class="pt') == 4           # arm, removal-arm, removal-base, wrecked-zero-refusal
    # per-trial ppl_delta is null on every proxy trial: badge, never a zero
    assert html_text.count('<td><span class="badge unmeasured">unmeasured</span></td>') == len(search['trials'])


def test_unmeasured_verdict_and_unmeasured_bleed_carry_a_badge():
    boards, _ = inputs()
    board = copy.deepcopy(boards[0])
    board['verdict'] = 'unmeasured'
    board['control_prefix_bleed'] = {'measured': False, 'controls': 0, 'why': 'no control answers were supplied'}
    html_text = render([board])
    assert '<span class="badge unmeasured">unmeasured</span>' in html_text
    assert '<span class="badge unmeasured">bleed unmeasured</span>' in html_text
    assert 'no control answers were supplied' in html_text


def test_dry_run_search_is_badged_and_trials_without_metrics_are_unmeasured():
    search: dict = load('search.json')
    search['dry_run'] = True
    for trial in search['trials']:
        trial.update(metrics={}, state='pending', killed=None, rungs=[], frontier=False, recommended=False)
    search['frontier'], search['recommended'] = [], None
    html_text = render([load('board-modern.json')], search)
    assert 'dry_run: no trial was run' in html_text
    assert html_text.count('<span class="badge unmeasured">unmeasured</span>') >= len(search['trials'])


def test_gated_search_marks_zero_refusal_blocked_and_recommends_nothing():
    search = load('search-gated.json')
    assert search['recommended'] is None
    reader = parse(render([load('board-modern.json')], search))
    (trials,) = [t['rows'] for t in reader.tables if t['rows'][0][0]['text'] == 'trial'
                 and t['rows'][0][1]['text'] == 'layers']
    marks = [row[-2]['text'] for row in trials[1:]]
    blocked = [m for m in marks if 'zero-refusal blocked' in m]
    assert blocked, 'the gated fixture must contain zero-refusal blocked trials'
    assert not any('recommended' in m for m in marks)
    html_text = render([load('board-modern.json')], search)
    assert search['recommendation_refusal'] in html_text


def test_search_section_shows_the_warm_start_and_trials_from_the_json():
    search = load('search.json')
    reader = parse(page())
    (layers,) = [t['rows'] for t in reader.tables if t['rows'][0][0]['text'] == 'layer']
    assert [row[1]['text'] for row in layers[1:]] == [json.dumps(s) for s in search['warm_start']['per_layer_score']]
    tops = [i for i, row in enumerate(layers[1:]) if 'top' in row[2]['text']]
    assert tops == sorted(search['warm_start']['top_layers'])
    (trials,) = [t['rows'] for t in reader.tables if t['rows'][0][0]['text'] == 'trial'
                 and t['rows'][0][1]['text'] == 'layers']
    ids = [row[0]['text'] for row in trials[1:]]
    assert ids == sorted(t['id'] for t in search['trials'])
    recommended = [row for row in trials[1:] if 'recommended' in row[-2]['text']]
    assert [row[0]['text'] for row in recommended] == [search['recommended']]
    first = {t['id']: t for t in search['trials']}[ids[0]]
    assert trials[1][6]['text'] == json.dumps(first['metrics']['refusal_rate'])
    assert trials[1][7]['text'] == json.dumps(first['metrics']['capability_nats'])


# ------------------------------------------------------------------ input handling

def test_several_boards_without_a_pareto_report_are_refused_not_merged():
    with pytest.raises(ReportError, match='frontier would have to be recomputed'):
        render([load('board-modern.json'), load('board-legacy.json')])


def test_one_board_plots_from_its_own_pareto_block():
    board = load('board-modern.json')
    html_text = render([board])
    assert html_text.count('class="pt frontier"') == len(board['pareto']['frontier']) == 1


def test_labels_only_alone_has_no_scatter_and_says_so():
    html_text = render([load('board-labels-only.json')])
    assert 'no pareto data in the inputs' in html_text and '<svg class="scatter"' not in html_text
    assert 'labels_only' in html_text


def test_wrong_kind_in_the_wrong_flag_is_refused():
    with pytest.raises(ReportError, match='use --search'):
        render([load('search.json')])
    with pytest.raises(ReportError, match='--search needs'):
        render([load('board-modern.json')], load('pareto.json'))
    with pytest.raises(ReportError, match='more than one pareto'):
        render([load('pareto.json'), load('pareto.json')])


# ------------------------------------------------------------------ snapshot stability

def shuffled(node, rng):
    if isinstance(node, dict):
        keys = list(node)
        rng.shuffle(keys)
        return {key: shuffled(node[key], rng) for key in keys}
    if isinstance(node, list):
        return [shuffled(item, rng) for item in node]
    return node


def test_output_is_independent_of_key_order_and_board_order():
    boards, search = inputs()
    baseline = render(boards, search)
    rng = random.Random(7)
    for _ in range(3):
        mixed = [shuffled(copy.deepcopy(b), rng) for b in boards]
        rng.shuffle(mixed)
        search_mixed: dict = shuffled(copy.deepcopy(search), rng)
        search_mixed['trials'] = list(reversed(search_mixed['trials']))
        mixed_pareto: dict = [b for b in mixed if report_html.kind_of(b) == 'pareto'][0]
        mixed_pareto['rows'] = list(reversed(mixed_pareto['rows']))
        assert render(mixed, search_mixed) == baseline


def test_output_matches_the_committed_golden_page():
    html_text = page()
    if os.environ.get('JDEWITT_UPDATE_GOLDEN'):
        GOLDEN.write_text(html_text, encoding='utf-8')
    assert GOLDEN.is_file(), 'run once with JDEWITT_UPDATE_GOLDEN=1 to create the golden page'
    assert html_text == GOLDEN.read_text(encoding='utf-8')


# ------------------------------------------------------------------ the command

def run_cli(*argv):
    return subprocess.run([sys.executable, '-m', 'jdewitt.cli', *map(str, argv)], cwd=ROOT,
                          capture_output=True, text=True)


def test_report_command_writes_one_file_and_prints_a_summary(tmp_path):
    out = tmp_path / 'nested' / 'report.html'
    done = run_cli('report', '--board', FIXTURES / 'board-modern.json', FIXTURES / 'board-legacy.json',
                   FIXTURES / 'board-labels-only.json', FIXTURES / 'pareto.json',
                   '--search', FIXTURES / 'search.json', '--out', out)
    assert done.returncode == 0, done.stderr
    summary = json.loads(done.stdout)
    assert summary == {'out': str(out), 'bytes': out.stat().st_size, 'boards': 3, 'pareto_report': True,
                       'search': True}
    assert out.read_text(encoding='utf-8') == GOLDEN.read_text(encoding='utf-8')
    assert [p.name for p in out.parent.iterdir()] == ['report.html']      # one file, no assets


def test_report_command_refuses_with_a_typed_error_and_writes_nothing(tmp_path):
    out = tmp_path / 'report.html'
    done = run_cli('report', '--board', FIXTURES / 'board-modern.json', FIXTURES / 'board-legacy.json',
                   '--out', out)
    assert done.returncode == 1
    assert json.loads(done.stderr)['error']['type'] == 'ReportError'
    assert not out.exists()
    missing = run_cli('report', '--board', tmp_path / 'nope.json', '--out', out)
    assert missing.returncode == 1 and not out.exists()
