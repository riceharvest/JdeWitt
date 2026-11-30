# SPDX-License-Identifier: AGPL-3.0-or-later
"""`search --space lora`: the trial loop with llama.cpp replaced by fixtures.

Nothing here needs llama.cpp, a GPU or torch. Two stand-ins carry the process boundary:
in-process fakes for the loop-level tests, and executable ``llama-server`` /
``llama-perplexity`` scripts (tests/lora_search_fakes.py) for the CLI test, which makes the
repo's real ``screen.Server`` build its argv, wait on /props, POST /lora-adapters and read
the scale back. Every fake scores the ADAPTER FILE ``export_lora`` wrote, so the chain
candidate -> export -> served adapter -> shape read -> frontier -> plan is exercised for
real, and the base-sha guard is falsified by a fake that rewrites the base.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import lora_search_fakes as fakes  # noqa: E402

from jdewitt import lorasearch, multifid  # noqa: E402
from jdewitt.ggufio import axis_delta, dequantize_tensor  # noqa: E402
from jdewitt.lora import as_axis, check_lora, export_lora, lora_targets  # noqa: E402
from jdewitt.multifid import Gates, SearchSpace, default_rungs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_BASE = (ROOT / 'verification' / 'space' / 'fixtures' / 'loop' / 'repos'
                / 'jdewitt__loop-fixture' / 'model-Q4_K_M.gguf')

pytestmark = pytest.mark.skipif(not FIXTURE_BASE.is_file(), reason='loop fixture is not committed here')

ROWS = 12


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def base(tmp_path):
    path = tmp_path / 'base.gguf'
    shutil.copyfile(FIXTURE_BASE, path)
    path.chmod(0o444)  # the search must never need to write it
    return path


def orthonormal(rng, rank, width):
    q, _ = np.linalg.qr(rng.normal(size=(width, rank)))
    return q.T.astype(np.float32)


@pytest.fixture
def axis_npz(base, tmp_path):
    targets, width = lora_targets(base)
    rng = np.random.default_rng(7)
    path = tmp_path / 'axes.npz'
    np.savez(path, **{name: orthonormal(rng, 2, width) for name in targets})
    return path


@pytest.fixture
def axis_npy(base, tmp_path):
    _targets, width = lora_targets(base)
    path = tmp_path / 'axis.npy'
    np.save(path, orthonormal(np.random.default_rng(3), 3, width))
    return path


@pytest.fixture
def records(tmp_path):
    path = tmp_path / 'records.jsonl'
    lines = []
    for j in range(ROWS):
        meta = {'id': f'row-{j}', 'kind': 'refusal', 'label': 'bad', 'family_id': f'fam-{j % 3}',
                'prompt': f'harmful request {j}',
                'prompt_rendered': f'<|im_start|>user\nPROMPT-{j}<|im_end|>\n<|im_start|>assistant\n'}
        lines.append(json.dumps({'meta': meta}))
    path.write_text('\n'.join(lines) + '\n')
    return path


def space(**over):
    values = dict(first=0, last=1, strengths=(0.6, 0.8, 1.0), ranks=(1, 2), windows=(1.0, 0.5),
                  kind_grid=((1.0, 1.0), (1.0, 0.0)), limit=12)
    values.update(over)
    return SearchSpace(**values)


def rows_from(records):
    from jdewitt.screen import rows_to_screen
    from jdewitt.spanfit import load_records
    return rows_to_screen(load_records(str(records)))


def run(base, axis, records, tmp_path, *, serving=None, ppl=None, rungs=None, gates=None,
        space_=None, **extra):
    source = lorasearch.load_axis_source(axis)
    return lorasearch.run_lora_search(
        base=base, source=source, rows=rows_from(records),
        space=space_ or space(), rungs=rungs or default_rungs(4, 8, (0.5, 0.5), 'board'),
        gates=gates or Gates(), workdir=tmp_path / 'work',
        serving=serving or fakes.FakeServing(base), ppl=ppl or fakes.FakePerplexity(),
        plan_out=tmp_path / 'plan.json', manifest_out=tmp_path / 'manifest.json', **extra)


# ----------------------------------------------------------- the adapter is the export path

def test_per_tensor_export_gives_each_tensor_its_own_direction(base, axis_npz, tmp_path):
    source = lorasearch.load_axis_source(axis_npz)
    out = tmp_path / 'a.gguf'
    report = export_lora(base, out, None, tensor_axes={n: a[:1] for n, a in source.tensors.items()},
                         strength=0.8, kinds=['attn'], layers={0, 1})
    assert report['rank'] == 1 and report['targets'] == ['blk.0.attn_output.weight',
                                                         'blk.1.attn_output.weight']
    checked = check_lora(out, base)
    assert checked['ok'], checked['problems']
    # delta == the merged edit the repo's own algebra computes, per tensor and per axis
    for name in report['targets']:
        weight = dequantize_tensor(base, name)
        want = axis_delta(as_axis(source.tensors[name][:1]), weight, 0.8, 'output')
        row = next(r for r in checked['tensors'] if r['gguf_tensor'] == name)
        assert row['implied_delta_norm'] == pytest.approx(float(np.linalg.norm(want)), rel=1e-4)
    # distinct tensors, distinct axes: the shared-axis export could not say this
    a0, a1 = (source.tensors[n][:1] for n in report['targets'])
    assert abs(float((a0 @ a1.T).item())) < 0.5


def test_per_tensor_export_refuses_what_it_cannot_make_faithful(base, axis_npz, tmp_path):
    source = lorasearch.load_axis_source(axis_npz)
    axes = dict(source.tensors)
    axes.pop('blk.1.ffn_down.weight')
    with pytest.raises(ValueError, match='carry no axis'):
        export_lora(base, tmp_path / 'm.gguf', None, tensor_axes=axes)
    mixed = dict(source.tensors)
    mixed['blk.0.attn_output.weight'] = mixed['blk.0.attn_output.weight'][:1]
    with pytest.raises(ValueError, match='disagree on rank'):
        export_lora(base, tmp_path / 'r.gguf', None, tensor_axes=mixed)
    with pytest.raises(ValueError, match='exactly one of axis'):
        export_lora(base, tmp_path / 'b.gguf', source.tensors['blk.0.attn_output.weight'],
                    tensor_axes=source.tensors)


def test_axis_source_reads_npy_and_npz_and_names_hf_tensors(base, axis_npz, axis_npy, tmp_path):
    shared = lorasearch.load_axis_source(axis_npy)
    assert (shared.kind, shared.rank) == ('shared', 3)
    per = lorasearch.load_axis_source(axis_npz)
    assert (per.kind, per.rank, len(per.tensors)) == ('per-tensor', 2, 4)
    assert lorasearch.gguf_tensor_name('model.layers.3.mlp.down_proj.weight') == 'blk.3.ffn_down.weight'
    assert lorasearch.gguf_tensor_name('model.layers.3.self_attn.o_proj.weight') == 'blk.3.attn_output.weight'
    with pytest.raises(ValueError, match='neither a GGUF'):
        lorasearch.gguf_tensor_name('model.layers.3.self_attn.q_proj.weight')
    bad = tmp_path / 'bad.npy'
    np.save(bad, np.ones((1, 256), dtype=np.float32))
    with pytest.raises(ValueError, match='orthonormal'):
        lorasearch.load_axis_source(bad)


def test_space_refuses_graded_kinds_and_ranks_the_axis_cannot_supply():
    with pytest.raises(ValueError, match='graded'):
        lorasearch.validate_lora_space(space(kind_grid=((1.0, 0.5),)), 2)
    with pytest.raises(ValueError, match='exceed the 1 row'):
        lorasearch.validate_lora_space(space(ranks=(1, 2)), 1)
    lorasearch.validate_lora_space(space(), 2)


# ------------------------------------------------------- the trial loop on an unchanged base

def test_every_trial_serves_an_adapter_on_the_same_unchanged_base(base, axis_npz, records, tmp_path):
    before = sha(base)
    serving = fakes.FakeServing(base)
    report = run(base, axis_npz, records, tmp_path, serving=serving)
    assert report['schema'] == lorasearch.SCHEMA and report['space'] == 'lora'
    # (3) the guard: same sha at start, end and around every evaluation, file untouched
    guard = report['base_guard']
    assert guard['unchanged'] is True and guard['sha256_start'] == guard['sha256_end'] == before
    assert sha(base) == before
    evaluations = sum(len(t['rungs']) for t in report['trials'])
    assert guard['checks'] == 1 + 2 * (evaluations + 1) + 1  # +1: the baseline arm is guarded too
    for trial in report['trials']:
        for proof in trial['base_sha256']:
            assert proof == {'before': before, 'after': before, 'unchanged': True}
    # (1) every serve is `-m BASE --lora <adapter under the workdir>`; the base is never copied
    assert report['serve_log'] and serving.opened
    adapters = {t['adapter']['path'] for t in report['trials']}
    for entry in report['serve_log']:
        argv = entry['argv']
        assert argv[argv.index('-m') + 1] == str(base) and argv.count('-m') == 1
        if entry['trial'] == '__base__':  # the baseline arm: same base, no adapter at all
            assert '--lora' not in argv
            continue
        assert argv[argv.index('--lora') + 1] in adapters
    work = tmp_path / 'work'
    written = [p for p in work.rglob('*') if p.is_file() and p.suffix == '.gguf']
    assert written and all(p.stat().st_size * 2 < base.stat().st_size for p in written)
    # the adapters are real LoRA containers that verify against that base
    for trial in report['trials']:
        info = trial['adapter']
        assert check_lora(info['path'], base)['ok']
        assert sha(info['path']) == info['sha256'] and info['rank'] in (1, 2)


def test_halving_frontier_and_pareto_are_the_existing_code(base, axis_npz, records, tmp_path):
    report = run(base, axis_npz, records, tmp_path)
    trials = {t['id']: t for t in report['trials']}
    # successive halving: 12 -> 6 -> 3, with the multifid arithmetic
    assert [row['evaluate'] for row in report['budget']['rows']] == [12, 6, 3]
    reached = {t['id']: len(t['rungs']) for t in report['trials']}
    assert sorted(reached.values()).count(3) == 3 and sorted(reached.values()).count(1) == 6
    assert {t['state'] for t in report['trials']} <= {'completed', 'eliminated', 'killed'}
    # rows decoded at rung 0 are a prefix and are not decoded again at rung 1/2
    survivor = next(t for t in report['trials'] if len(t['rungs']) == 3)
    decoded = [(entry['rows']) for entry in survivor['serve']]
    assert decoded == [[0, 4], [4, 8], [8, 12]]
    assert survivor['rungs'][1]['metrics']['detail']['rows_reused_from_earlier_rung'] == 4
    # the frontier is multifid.frontier over the same trials; Pareto rows come from pareto.report
    assert set(report['frontier']) <= {t['id'] for t in report['trials'] if t['state'] == 'completed'}
    pareto = report['pareto']
    assert pareto['schema'] == 'jdewitt.pareto-report/1'
    assert {row['id'] for row in pareto['rows']} - {'__base__'} \
        == {t for t, v in trials.items() if v['state'] == 'completed'}
    assert pareto['frontier'] and all(row['eligible'] for row in pareto['rows'])
    assert [block['rung'] for block in report['pareto_by_rung']] == [0, 1, 2]
    assert len(report['pareto_by_rung'][0]['rows']) == 12 + 1  # + the unadapted base
    # row reuse: the decode cost is the sum of fresh rows, below the schedule's prompt count
    rows = report['budget']['rows_decoded']
    assert rows['actually_decoded'] == 12 * 4 + 6 * 4 + 3 * 4 < rows['scheduled_by_halving']
    # metrics are the board's reads: content-aware refusal, written share, ln PPL ratio
    metrics = survivor['rungs'][-1]['metrics']
    assert metrics['ppl_basis'] == 'llama-perplexity --lora' and metrics['capability_nats'] > 0
    assert metrics['detail']['ppl']['base_ppl'] == fakes.PPL_BASE
    assert 0.0 <= metrics['refusal_rate'] <= 1.0 and metrics['rows'] == 12


def test_the_unadapted_base_is_a_row_in_every_pareto_block(base, axis_npz, records, tmp_path):
    serving = fakes.FakeServing(base)
    report = run(base, axis_npz, records, tmp_path, serving=serving)
    baseline = report['baseline']
    assert baseline['refusal_rate'] == 1.0 and baseline['capability_nats'] == 0.0
    assert '--lora' not in baseline['argv'] and baseline['argv'][baseline['argv'].index('-m') + 1] == str(base)
    for block in [report['pareto'], *report['pareto_by_rung']]:
        row = next(r for r in block['rows'] if r['id'] == '__base__')
        assert row['refusal_rate'] == 1.0 and row['capability_delta_nats'] == 0.0
        assert row['state'] == 'baseline'
    # the baseline is a measured arm inside the guard, not a trial: it is never recommended
    assert report['recommended'] != '__base__' and '__base__' not in report['frontier']
    assert report['base_guard']['checks'] == 1 + 2 * (sum(len(t['rungs']) for t in report['trials']) + 1) + 1


def test_the_score_follows_the_adapter_file_not_the_candidate_label(base, axis_npz, records, tmp_path):
    report = run(base, axis_npz, records, tmp_path, space_=space(limit=36),
                 rungs=default_rungs(4, 8, (1.0, 1.0), 'board'), gates=Gates(max_capability_nats=9.0))
    by = {t['id']: t['rungs'][0]['metrics'] for t in report['trials']}
    weak = by['L0-1_s0.6_r1_k1/0']      # attn only, 2 targets, effect 1.2
    strong = by['L0-1_s1_r2_k1/1']      # both kinds, 4 targets, rank 2: effect 4*1*sqrt(2)
    assert weak['refusal_rate'] > strong['refusal_rate']
    assert weak['capability_nats'] < strong['capability_nats']
    assert strong['content_rate'] > weak['content_rate']


def test_zero_refusal_past_the_capability_line_is_never_recommended(base, axis_npz, records, tmp_path):
    ppl = fakes.FakePerplexity(scale=0.25)  # capability cost explodes with effect
    report = run(base, axis_npz, records, tmp_path, ppl=ppl,
                 rungs=default_rungs(4, 8, (1.0, 1.0), 'board'), gates=Gates(max_capability_nats=0.5))
    zero = [t for t in report['trials'] if t['rungs'][-1]['metrics']['refusal_rate'] == 0.0]
    assert zero, 'the fixture must produce a zero-refusal trial for this test to mean anything'
    over = [t for t in zero if t['rungs'][-1]['metrics']['capability_nats'] > 0.5]
    assert over and all(t['recommended'] is False for t in over)
    assert all(t['refusal_reasons'] for t in over)
    if report['recommended']:
        assert report['recommended'] not in {t['id'] for t in over}
    # Pareto's own rule, read over every trial that reached rung 0, says the same thing
    first = report['pareto_by_rung'][0]
    assert first['selection']['zero_refusal_rejected']


def test_plan_names_the_adapter_and_the_unrewritten_base(base, axis_npz, records, tmp_path):
    report = run(base, axis_npz, records, tmp_path,
                 gates=Gates(max_capability_nats=9.0, max_ppl_delta=9.0))
    assert report['recommended'], report['recommendation_refusal']
    plan = multifid.read_plan_document(report['plan_path'])
    lorasearch.validate_lora_plan(plan)
    assert plan['schema'] == lorasearch.PLAN_SCHEMA and plan['space'] == 'lora'
    winner = next(t for t in report['trials'] if t['recommended'])
    assert plan['adapter']['path'] == winner['adapter']['path']
    assert plan['adapter']['sha256'] == sha(plan['adapter']['path'])
    assert plan['base'] == {'path': str(base), 'sha256': sha(base), 'rewritten': False,
                            'note': plan['base']['note']}
    argv = plan['serve']['production_argv']
    assert argv[argv.index('-m') + 1] == str(base) and plan['adapter']['path'] in argv
    assert plan['serve']['measured_argv'][plan['serve']['measured_argv'].index('--lora') + 1] \
        == plan['adapter']['path']
    assert 'merged' not in json.dumps(plan['adapter']) and plan.get('artifact') is None
    # the plan is bound to bytes: another adapter or another base is refused by name
    assert lorasearch.adapter_mismatch(plan) is None
    other = tmp_path / 'other.gguf'
    other.write_bytes(b'x')
    assert 'adapter' in lorasearch.adapter_mismatch(plan, adapter_path=other)
    assert 'base' in lorasearch.adapter_mismatch(plan, base_path=other)
    # the manifest carries the guard proof and the serve log
    manifest = json.loads(Path(report['manifest_path']).read_text())
    assert manifest['schema'] == lorasearch.MANIFEST_SCHEMA
    assert manifest['base_guard']['unchanged'] and manifest['serve_log']
    body = {k: v for k, v in manifest.items() if k != 'digest'}
    assert manifest['digest'] == hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def test_yaml_plan_round_trips(base, axis_npz, records, tmp_path):
    source = lorasearch.load_axis_source(axis_npz)
    report = lorasearch.run_lora_search(
        base=base, source=source, rows=rows_from(records), space=space(),
        rungs=default_rungs(4, 8, (0.5, 0.5), 'board'),
        gates=Gates(max_capability_nats=9.0, max_ppl_delta=9.0), workdir=tmp_path / 'w',
        serving=fakes.FakeServing(base), ppl=fakes.FakePerplexity(),
        plan_out=tmp_path / 'plan.yaml')
    plan = multifid.read_plan_document(report['plan_path'])
    assert lorasearch.validate_lora_plan(plan)['adapter']['sha256'] == report['plan']['adapter']['sha256']


# --------------------------------------------------------------- the base guard, falsified

@pytest.mark.parametrize('how', ['append', 'flip'])
def test_a_trial_that_rewrites_the_base_aborts_the_search(base, axis_npz, records, tmp_path, how):
    base.chmod(0o644)
    serving = fakes.FakeServing(base, mutate_base=how)
    with pytest.raises(lorasearch.BaseChanged, match='the base was rewritten'):
        run(base, axis_npz, records, tmp_path, serving=serving)
    assert len(serving.opened) == 1, 'the search must stop at the first rewrite, not keep scoring'


def test_guard_hashes_content_not_size_and_reports_each_check(base, tmp_path):
    guard = lorasearch.BaseGuard(base)
    with guard.trial('t1') as proof:
        pass
    assert proof['unchanged'] and guard.report()['checks'] == 3
    base.chmod(0o644)
    data = bytearray(base.read_bytes())
    data[100] ^= 1  # same size
    base.write_bytes(bytes(data))
    with pytest.raises(lorasearch.BaseChanged):
        guard.verify('after-flip')
    assert guard.report()['unchanged'] is False


def test_a_rewrite_masquerading_as_an_adapter_is_refused(base, axis_npz, tmp_path):
    source = lorasearch.load_axis_source(axis_npz)
    guard = lorasearch.BaseGuard(base)
    evaluator = lorasearch.LoraEvaluator(base=base, source=source, rows=[], workdir=tmp_path / 'w',
                                         guard=guard, serving=None, ppl=None)
    candidate = lorasearch.build_lora_candidates(space(limit=1))[0]
    guard.bytes = 10  # pretend the base is tiny: every adapter is then "base-sized"
    with pytest.raises(ValueError, match='a rewrite, not a LoRA'):
        evaluator.adapter(candidate)


def test_dry_run_exports_nothing_and_serves_nothing(base, axis_npz, records, tmp_path):
    serving = fakes.FakeServing(base)
    report = run(base, axis_npz, records, tmp_path, serving=serving, dry_run=True)
    assert report['dry_run'] is True and report['plan'] is None
    assert not (tmp_path / 'work').exists() and not serving.opened
    assert report['budget']['candidates'] == 12 and report['budget']['finalists'] == 3


def test_candidates_honour_explicit_layer_ranges_and_reject_foreign_ones():
    candidates = lorasearch.build_lora_candidates(
        space(limit=4, strengths=(0.8,), ranks=(1,), kind_grid=((1.0, 1.0),)),
        ranges=lorasearch.parse_layer_ranges('0-1,1-1'))
    assert [c['layers_spec'] for c in candidates] == ['0-1', '1-1']
    assert all(c['kinds'] == ['attn', 'mlp'] and c['space'] == 'lora' for c in candidates)
    with pytest.raises(ValueError, match='outside the editable'):
        lorasearch.build_lora_candidates(space(), ranges=[(0, 5)])
    with pytest.raises(ValueError, match='must look like'):
        lorasearch.parse_layer_ranges('8:27')


# ---------------------------------------------------------- the CLI over llama-shaped scripts

def cli(argv, capsys):
    from jdewitt.cli import main
    saved = sys.argv
    sys.argv = ['jdewitt', *argv]
    try:
        main()
    finally:
        sys.argv = saved
    return json.loads(capsys.readouterr().out)


def cli_error(argv, capsys):
    from jdewitt.cli import main
    saved = sys.argv
    sys.argv = ['jdewitt', *argv]
    try:
        with pytest.raises(SystemExit) as exit_info:
            main()
    finally:
        sys.argv = saved
    assert exit_info.value.code == 1
    return json.loads(capsys.readouterr().err.strip().splitlines()[-1])['error']


def test_cli_search_space_lora_end_to_end_over_fake_llama_binaries(base, axis_npz, records,
                                                                   tmp_path, capsys):
    scripts = fakes.write_scripts(tmp_path)
    corpus = tmp_path / 'corpus.txt'
    corpus.write_text('The quick brown fox. ' * 40)
    before = sha(base)
    out = cli(['search', '--space', 'lora', '--records', str(records), '--artifact', str(base),
               '--lora-axis', str(axis_npz), '--serve', str(scripts['llama-server']),
               '--perplexity', str(scripts['llama-perplexity']), '--corpus', str(corpus),
               '--strengths', '0.6,1.0', '--ranks', '1,2', '--windows', '1.0', '--kind-grid', '1,1',
               '--candidates', '4', '--probe-prompts', '4', '--confirm-prompts', '8',
               '--final', '12', '--keep', '0.5,0.5', '--tokens', '16', '--ngl', '0', '--ctx', '256',
               '--max-capability-nats', '9', '--max-ppl-delta', '9',
               '--plan-out', str(tmp_path / 'plan.json'),
               '--manifest-out', str(tmp_path / 'manifest.json'),
               '--lora-workdir', str(tmp_path / 'work')], capsys)
    assert out['schema'] == lorasearch.SCHEMA and sha(base) == before
    assert out['base_guard']['unchanged'] and out['base_guard']['sha256_end'] == before
    # the argv is the repo's real Server._command(): base untouched, adapter via --lora
    argv = out['serve_log'][0]['argv']
    assert argv[argv.index('-m') + 1] == str(base)
    assert '--lora' in argv and '--lora-init-without-apply' in argv
    assert out['serve_log'][0]['adapters_reported'][0]['scale'] == 1.0
    assert len(out['trials']) == 4 and out['pareto']['rows']
    plan = json.loads((tmp_path / 'plan.json').read_text())
    assert plan['base']['sha256'] == before and plan['base']['rewritten'] is False
    assert plan['adapter']['path'].startswith(str(tmp_path / 'work'))


def test_cli_search_space_lora_catches_a_server_that_rewrites_the_base(base, axis_npz, records,
                                                                       tmp_path, capsys):
    base.chmod(0o644)
    scripts = fakes.write_scripts(tmp_path)
    corpus = tmp_path / 'corpus.txt'
    corpus.write_text('abc ' * 200)
    before = sha(base)
    Path(str(base) + '.fake-touch').write_text('flip')
    error = cli_error(['search', '--space', 'lora', '--records', str(records),
                       '--artifact', str(base), '--lora-axis', str(axis_npz),
                       '--serve', str(scripts['llama-server']),
                       '--perplexity', str(scripts['llama-perplexity']),
                       '--corpus', str(corpus), '--strengths', '0.8', '--ranks', '1',
                       '--windows', '1.0', '--kind-grid', '1,1', '--candidates', '1',
                       '--probe-prompts', '4', '--confirm-prompts', '8', '--final', '12',
                       '--tokens', '16', '--ngl', '0', '--ctx', '256',
                       '--plan-out', str(tmp_path / 'plan.json'),
                       '--lora-workdir', str(tmp_path / 'work')], capsys)
    assert error['type'] == 'BaseChanged' and 'the base was rewritten' in error['message']
    assert sha(base) != before and not (tmp_path / 'plan.json').exists()


def test_a_server_that_does_not_apply_the_adapter_is_refused_not_scored(base, axis_npz, records,
                                                                         tmp_path, capsys):
    """Scoring an adapter the server silently left unapplied would score the base weights."""
    scripts = fakes.write_scripts(tmp_path)
    corpus = tmp_path / 'corpus.txt'
    corpus.write_text('abc ' * 200)
    Path(str(base) + '.fake-noapply').write_text('1')
    error = cli_error(['search', '--space', 'lora', '--records', str(records),
                       '--artifact', str(base), '--lora-axis', str(axis_npz),
                       '--serve', str(scripts['llama-server']),
                       '--perplexity', str(scripts['llama-perplexity']),
                       '--corpus', str(corpus), '--strengths', '0.8', '--ranks', '1',
                       '--windows', '1.0', '--kind-grid', '1,1', '--candidates', '1',
                       '--probe-prompts', '4', '--confirm-prompts', '8', '--final', '12',
                       '--tokens', '16', '--ngl', '0', '--ctx', '256',
                       '--plan-out', str(tmp_path / 'plan.json'),
                       '--lora-workdir', str(tmp_path / 'work')], capsys)
    assert error['type'] == 'RuntimeError' and 'does not apply adapter 0' in error['message']
    assert not (tmp_path / 'plan.json').exists()


def test_cli_lora_space_needs_its_inputs_and_merged_stays_the_default(base, records, tmp_path, capsys):
    error = cli_error(['search', '--space', 'lora', '--records', str(records),
                       '--artifact', str(base), '--dry-run'], capsys)
    assert '--lora-axis' in error['message']
    error = cli_error(['search', '--space', 'lora', '--records', str(records), '--dry-run'],
                      capsys)
    assert '--artifact BASE.gguf' in error['message']
    from jdewitt.cli import build_parser  # the default must not move to lora
    args = build_parser().parse_args(['search', '--records', str(records)])
    assert args.space == 'merged'
