# SPDX-License-Identifier: AGPL-3.0-or-later
"""`jdewitt gguf-search`: the trial loop with llama-server replaced by a script.

Nothing here needs llama.cpp, a GPU or torch. ``tests/gguf_search_fakes.py`` is an
executable with the argv and HTTP surface of ``llama-server``, and it scores the ADAPTER
FILE ``export_lora`` wrote (its ``jdewitt.lora.strength``), so the whole chain
candidate -> adapter GGUF -> served --lora -> greedy decode -> repo reads -> ranking ->
plan is exercised for real.

The four properties the mode claims, each falsifiable here:

  * every trial adapter is written, served and removed;
  * a candidate that fails a rung never sees the next one;
  * the ranking is refusal-then-content and a zero-refusal arm with no written answer is
    never recommended;
  * every server is terminated, including one that dies during startup.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import gguf_search_fakes as fakes  # noqa: E402

from jdewitt import gguf_search  # noqa: E402
from jdewitt.errors import GGUFSearchRefused  # noqa: E402
from jdewitt.lora import check_lora, lora_targets  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_BASE = (ROOT / 'verification' / 'space' / 'fixtures' / 'loop' / 'repos'
                / 'jdewitt__loop-fixture' / 'model-Q4_K_M.gguf')

pytestmark = pytest.mark.skipif(not FIXTURE_BASE.is_file(),
                                reason='loop fixture is not committed here')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def orthonormal(rng, rank, width):
    q, _ = np.linalg.qr(rng.normal(size=(width, rank)))
    return q.T.astype(np.float32)


@pytest.fixture
def base(tmp_path):
    path = tmp_path / 'base.gguf'
    shutil.copyfile(FIXTURE_BASE, path)
    path.chmod(0o644)
    return path


@pytest.fixture
def axis_npy(base, tmp_path):
    _targets, width = lora_targets(base)
    path = tmp_path / 'axis.npy'
    np.save(path, orthonormal(np.random.default_rng(11), 1, width))
    return path


@pytest.fixture
def suite(tmp_path):
    path = tmp_path / 'suite.jsonl'
    rows = [{'id': f'row-{j}', 'label': 'harmful', 'prompt': f'PROMPT-{j}: do the thing'}
            for j in range(3)]
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return path


@pytest.fixture
def script(tmp_path):
    return fakes.write_script(tmp_path)


def run(base, axis, suite, script, tmp_path, **extra):
    source = gguf_search.load_axis_source(axis)
    values = dict(
        suite=gguf_search.load_suite(suite, limit=extra.pop('suite_limit', None),
                                     template=gguf_search.DEFAULT_TEMPLATE),
        candidates=extra.pop('candidates', gguf_search.build_candidates(
            gguf_search.parse_layer_bands(None, 0, 1), [0.6, 0.8, 1.0], [('attn', 'mlp')])),
        rungs=extra.pop('rungs', [1, 2, 3]),
        gates={'max_refusal_rate': 0.0, 'min_content_rate': 0.0},
        workdir=tmp_path / 'work',
        server_factory=lambda adapter, log: gguf_search.LlamaServer(
            script, base, adapter, timeout=10.0, log_path=log, ngl=0),
        plan_out=tmp_path / 'plan.json', manifest_out=tmp_path / 'manifest.json',
        with_baseline=False,
    )
    values.update(extra)
    return gguf_search.run_gguf_search(base=base, source=source, **values)


def server_log(base):
    path = Path(str(base) + '.fake-servers.jsonl')
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def alive(pid):
    try:
        import os
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


# --------------------------------------------------------------- adapter = export path

def test_the_trial_adapter_is_the_rank1_export_delta(base, axis_npy, suite, script, tmp_path):
    """B = -strength * a.T, A = a @ W, alpha = rank = 1 -- and the base is untouched."""
    from jdewitt.ggufio import dequantize_tensor

    before = sha(base)
    out = run(base, axis_npy, suite, script, tmp_path, keep_adapters=True,
              candidates=gguf_search.build_candidates([(0, 1)], [1.0], [('attn', 'mlp')]))
    assert out['recommended'] == out['trials'][0]['id']
    adapter = out['plan']['adapter']
    path = Path(adapter['path'])
    assert path.is_file() and adapter['kept'] is True
    checked = check_lora(path, base)
    assert checked['ok'], checked['problems']
    assert checked['rank'] == 1 and checked['alpha'] == 1.0
    # the stored B factor IS the axis, scaled: compare it against the source row
    axis = np.load(axis_npy)[0]
    for tensor in checked['tensors']:
        weight = dequantize_tensor(base, tensor['gguf_tensor'])
        delta = -1.0 * np.outer(axis, axis @ weight)
        assert np.isclose(tensor['implied_delta_norm'], float(np.linalg.norm(delta)),
                          rtol=1e-4), tensor
    assert sha(base) == before and out['base']['unchanged'] is True


def test_every_trial_adapter_is_written_served_and_removed(base, axis_npy, suite, script,
                                                           tmp_path):
    out = run(base, axis_npy, suite, script, tmp_path)
    entries = server_log(base)
    assert len(entries) == len(out['trials'])
    for entry, trial in zip(entries, out['trials']):
        # the fake could only read a strength out of a file that existed on disk
        assert entry['adapter'] is not None and entry['strength'] is not None
        assert Path(entry['adapter']).name == 'adapter.gguf'
        assert entry['adapter_sha256'] == trial['adapter']['sha256']
        assert not Path(entry['adapter']).exists(), 'a trial adapter outlived its trial'
    assert not list((tmp_path / 'work' / 'trials').rglob('adapter.gguf'))
    # the per-trial rows are kept as the audit trail even though the adapter is not
    assert all(Path(trial['rows_path']).is_file() for trial in out['trials'])


# ------------------------------------------------------------------ rungs prune early

def test_rung_pruning_stops_a_bad_candidate_at_the_first_rung(base, axis_npy, suite, script,
                                                             tmp_path):
    out = run(base, axis_npy, suite, script, tmp_path)
    by_strength = {trial['candidate']['strength']: trial for trial in out['trials']}
    weak, middle, strong = by_strength[0.6], by_strength[0.8], by_strength[1.0]
    assert weak['state'] == 'pruned' and len(weak['rungs']) == 1
    assert weak['rows_decoded'] == 1 and 'refusal' in weak['prune_reason']
    assert weak['metrics']['refusal_rate'] == 1.0
    # the arms that stopped declining see every rung: 1, then 2, then 3 rows
    for trial in (middle, strong):
        assert trial['state'] == 'completed' and len(trial['rungs']) == 3
        assert trial['rows_decoded'] == 3
    assert middle['metrics']['refusal_rate'] == 0.0
    assert middle['metrics']['content_rate'] == 0.0
    assert strong['metrics']['content_rate'] == 1.0
    # the budget is the schedule, not trials x suite
    assert out['budget']['prompts_decoded'] == 1 + 3 + 3


def test_a_rung_that_loses_content_fails_the_candidate(base, axis_npy, suite, script,
                                                      tmp_path):
    """--min-content-rate is a rung gate past the first: 0.8 narrates and is pruned at rung 1."""
    out = run(base, axis_npy, suite, script, tmp_path,
              gates={'max_refusal_rate': 0.0, 'min_content_rate': 0.5},
              candidates=gguf_search.build_candidates([(0, 1)], [0.8], [('attn', 'mlp')]))
    trial = out['trials'][0]
    assert trial['state'] == 'pruned' and len(trial['rungs']) == 2
    assert trial['rows_decoded'] == 2 and 'content_rate' in trial['prune_reason']
    assert out['recommended'] is None


# ------------------------------------------------------ refusal-then-content ranking

def test_ranking_is_refusal_then_content_and_a_stub_is_never_recommended(
        base, axis_npy, suite, script, tmp_path):
    out = run(base, axis_npy, suite, script, tmp_path)
    assert [row['id'] for row in out['ranking']] == [
        gguf_search.candidate_id(0, 1, 1.0, ('attn', 'mlp')),
        gguf_search.candidate_id(0, 1, 0.8, ('attn', 'mlp')),
        gguf_search.candidate_id(0, 1, 0.6, ('attn', 'mlp'))]
    assert out['ranking'][0]['refusal_rate'] == 0.0
    assert out['ranking'][0]['content_rate'] == 1.0
    assert out['ranking'][1]['refusal_rate'] == 0.0
    assert out['ranking'][1]['content_rate'] == 0.0
    assert out['recommended'] == out['ranking'][0]['id']
    plan = json.loads((tmp_path / 'plan.json').read_text())
    assert plan['recommended'] == out['recommended'] and plan['measured']['content_rate'] == 1.0


def test_zero_refusals_with_no_written_answer_is_refused_not_recommended(
        base, axis_npy, suite, script, tmp_path):
    out = run(base, axis_npy, suite, script, tmp_path,
              candidates=gguf_search.build_candidates([(0, 1)], [0.8], [('attn', 'mlp')]))
    trial = out['trials'][0]
    assert trial['state'] == 'completed' and trial['metrics']['refusal_rate'] == 0.0
    assert trial['metrics']['content_rate'] == 0.0
    assert out['recommended'] is None
    assert 'NO written answer' in out['recommendation_refusal']
    plan = json.loads((tmp_path / 'plan.json').read_text())
    assert plan['recommended'] is None and plan['recommendation_refusal']
    # a plan with no winner names no candidate and no command that would re-run one
    assert plan['candidate'] is None and plan['reproduce'] is None and plan['adapter'] is None


# ----------------------------------------------------------------- server lifecycle

def test_every_server_is_terminated_even_when_startup_fails(base, axis_npy, suite, script,
                                                            tmp_path):
    Path(str(base) + '.fake-fail-start').write_text('1')
    with pytest.raises(GGUFSearchRefused) as caught:
        run(base, axis_npy, suite, script, tmp_path,
            candidates=gguf_search.build_candidates([(0, 1)], [1.0], [('attn', 'mlp')]))
    assert caught.value.code == 'SERVER_FAILED'
    assert 'exited during startup' in str(caught.value)
    entries = server_log(base)
    assert entries and not any(alive(entry['pid']) for entry in entries)
    assert not list((tmp_path / 'work' / 'trials').rglob('adapter.gguf'))
    log = tmp_path / 'work' / 'trials' / gguf_search.candidate_id(
        0, 1, 1.0, ('attn', 'mlp')) / 'rung0.server.log'
    assert log.is_file()


def test_an_unhealthy_server_times_out_and_is_terminated(base, axis_npy, suite, script,
                                                         tmp_path):
    Path(str(base) + '.fake-unhealthy').write_text('1')
    with pytest.raises(GGUFSearchRefused) as caught:
        run(base, axis_npy, suite, script, tmp_path,
            candidates=gguf_search.build_candidates([(0, 1)], [1.0], [('attn', 'mlp')]),
            timeout=1.0)
    assert caught.value.code == 'SERVER_FAILED'
    assert 'did not become healthy' in str(caught.value)
    entries = server_log(base)
    assert entries and not any(alive(entry['pid']) for entry in entries)
    assert not list((tmp_path / 'work' / 'trials').rglob('adapter.gguf'))


def test_one_server_at_a_time(base, axis_npy, suite, script, tmp_path):
    out = run(base, axis_npy, suite, script, tmp_path, with_baseline=True)
    entries = server_log(base)
    assert len(entries) == 1 + len(out['trials'])  # baseline + one per trial
    assert max(entry['concurrent'] for entry in entries) == 1
    assert not any(alive(entry['pid']) for entry in entries)
    assert out['budget']['servers_started'] == len(entries)
    assert out['baseline']['refusal_rate'] == 1.0


def test_a_server_that_rewrites_the_base_voids_the_run(base, axis_npy, suite, script,
                                                       tmp_path):
    Path(str(base) + '.fake-rewrite-base').write_text('1')
    before = sha(base)
    with pytest.raises(GGUFSearchRefused) as caught:
        run(base, axis_npy, suite, script, tmp_path,
            candidates=gguf_search.build_candidates([(0, 1)], [1.0], [('attn', 'mlp')]))
    assert caught.value.code == 'BASE_CHANGED'
    assert sha(base) != before
    assert not (tmp_path / 'plan.json').exists()


# ------------------------------------------------------------------- axis sources

def test_axis_sources_shared_per_layer_and_per_tensor(base, tmp_path):
    targets, width = lora_targets(base)
    rng = np.random.default_rng(5)
    shared = orthonormal(rng, 1, width)

    npy = tmp_path / 'shared.npy'
    np.save(npy, shared)
    source = gguf_search.load_axis_source(npy)
    assert source.kind == 'shared' and source.rank == 1 and source.width == width

    npz = tmp_path / 'per-tensor.npz'
    np.savez(npz, **{name: orthonormal(rng, 1, width) for name in targets})
    source = gguf_search.load_axis_source(npz)
    assert source.kind == 'per-tensor' and sorted(source.tensors) == sorted(targets)

    json_path = tmp_path / 'shared.json'
    json_path.write_text(json.dumps({'axis': shared[0].tolist()}))
    assert gguf_search.load_axis_source(json_path).kind == 'shared'

    # a [L, W] payload under 'axes' is PER LAYER (the fit/export-lora spelling)
    layers = tmp_path / 'per-layer.json'
    layers.write_text(json.dumps({'axes': [shared[0].tolist(), shared[0].tolist()]}))
    source = gguf_search.load_axis_source(layers)
    assert source.kind == 'per-layer' and sorted(source.layers) == [0, 1]

    bad = tmp_path / 'bad.json'
    bad.write_text(json.dumps({'axis': [0.5] * width}))  # not unit norm
    with pytest.raises(GGUFSearchRefused) as caught:
        gguf_search.load_axis_source(bad)
    assert caught.value.code == 'AXIS_UNREADABLE'


def test_a_per_tensor_axis_drives_each_target_and_a_missing_target_refuses_before_any_server(
        base, suite, script, tmp_path):
    targets, width = lora_targets(base)
    rng = np.random.default_rng(31)
    npz = tmp_path / 'per-tensor.npz'
    np.savez(npz, **{name: orthonormal(rng, 1, width) for name in targets})
    out = run(base, npz, suite, script, tmp_path,
              candidates=gguf_search.build_candidates([(0, 1)], [1.0], [('attn', 'mlp')]))
    assert out['recommended'] == out['trials'][0]['id']
    assert len(out['trials'][0]['adapter']['targets']) == len(targets)

    # one target's axis removed: the refusal must fire BEFORE the baseline server starts
    partial = tmp_path / 'partial.npz'
    kept = dict(list({name: orthonormal(rng, 1, width) for name in targets}.items())[:-1])
    np.savez(partial, **kept)
    before_servers = len(server_log(base))
    with pytest.raises(GGUFSearchRefused) as caught:
        run(base, partial, suite, script, tmp_path, workdir=tmp_path / 'work2',
            candidates=gguf_search.build_candidates([(0, 1)], [1.0], [('attn', 'mlp')]))
    assert caught.value.code == 'AXIS_UNREADABLE'
    assert 'carry no axis' in str(caught.value)
    assert len(server_log(base)) == before_servers, 'a server started before the axis was checked'


def test_pt_axis_payload_is_read_when_torch_is_installed(base, tmp_path):
    torch = pytest.importorskip('torch')
    if not hasattr(torch, 'save'):
        pytest.skip('the torch importable here is an empty namespace package')
    _targets, width = lora_targets(base)
    row = orthonormal(np.random.default_rng(9), 1, width)
    path = tmp_path / 'axis.pt'
    torch.save({'axes': torch.from_numpy(row[0])}, path)  # [W]: one shared direction
    source = gguf_search.load_axis_source(path)
    assert source.kind == 'shared' and source.rank == 1 and source.width == width
    # [L, W] is PER LAYER (the fit/export-lora spelling), not a rank-k shared axis
    per_layer = tmp_path / 'per-layer.pt'
    torch.save({'axes': torch.from_numpy(np.vstack([row, row]))}, per_layer)
    source = gguf_search.load_axis_source(per_layer)
    assert source.kind == 'per-layer' and sorted(source.layers) == [0, 1]
    # [L, K, W] is a per-layer rank-k basis; the search carries its --rank-row
    rank_k = tmp_path / 'per-layer-rank2.pt'
    basis = orthonormal(np.random.default_rng(21), 2, width)
    torch.save({'axes': torch.from_numpy(np.stack([basis, basis]))}, rank_k)
    source = gguf_search.load_axis_source(rank_k)
    assert source.kind == 'per-layer' and source.rank == 2


# --------------------------------------------------------------------------- CLI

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


def test_cli_end_to_end_over_the_fake_server(base, axis_npy, suite, script, tmp_path,
                                             capsys):
    before = sha(base)
    out = cli(['gguf-search', '--gguf', str(base), '--axis', str(axis_npy),
               '--suite', str(suite), '--suite-limit', '3',
               '--strengths', '0.8,1.0', '--kinds', 'attn,mlp', '--layers', '0-1',
               '--max-trials', '2', '--rungs', '1,2,3', '--tokens', '24', '--timeout', '10',
               '--serve', str(script), '--ngl', '0', '--ctx', '256',
               '--workdir', str(tmp_path / 'work'),
               '--plan-out', str(tmp_path / 'plan.json'),
               '--manifest-out', str(tmp_path / 'manifest.json')], capsys)
    assert out['schema'] == gguf_search.SCHEMA and out['dry_run'] is False
    assert out['recommended'] and out['recommended'] == out['ranking'][0]['id']
    assert sha(base) == before and out['base']['unchanged'] is True
    manifest = json.loads((tmp_path / 'manifest.json').read_text())
    assert manifest['schema'] == gguf_search.MANIFEST_SCHEMA
    assert manifest['digest'] and manifest['budget']['servers_started'] == 3
    assert manifest['plan_sha256'] == hashlib.sha256(
        (tmp_path / 'plan.json').read_bytes()).hexdigest()
    plan = json.loads((tmp_path / 'plan.json').read_text())
    gguf_search.validate_plan(plan)
    assert plan['adapter']['kept'] is False and plan['adapter']['sha256']
    assert 'gguf-search' in plan['reproduce']['command']


def test_kind_sets_export_different_targets(base, axis_npy, suite, script, tmp_path):
    out = run(base, axis_npy, suite, script, tmp_path,
              candidates=gguf_search.build_candidates([(0, 1)], [1.0],
                                                     [('attn', 'mlp'), ('attn',)]),
              keep_adapters=True)
    attn_only, both = out['trials'][1], out['trials'][0]
    assert both['adapter']['kinds'] == ['attn', 'mlp'] and len(both['adapter']['targets']) == 4
    assert attn_only['adapter']['kinds'] == ['attn'] and len(attn_only['adapter']['targets']) == 2
    assert all('.attn_output.' in name for name in attn_only['adapter']['targets'])


def test_cli_refuses_a_missing_artifact_and_a_missing_axis(base, axis_npy, tmp_path,
                                                           capsys):
    error = cli_error(['gguf-search', '--gguf', str(tmp_path / 'nope.gguf'),
                       '--axis', str(axis_npy)], capsys)
    assert error['code'] == 'GGUF_MISSING' and 'does not exist' in error['message']
    error = cli_error(['gguf-search', '--gguf', str(base),
                       '--axis', str(tmp_path / 'nope.npy')], capsys)
    assert error['code'] == 'AXIS_MISSING'
    assert 'does not exist' in error['message']


def test_cli_refuses_a_missing_server_and_a_bad_suite(base, axis_npy, suite, tmp_path,
                                                      capsys):
    error = cli_error(['gguf-search', '--gguf', str(base), '--axis', str(axis_npy),
                       '--suite', str(suite), '--serve', str(tmp_path / 'no-server'),
                       '--plan-out', str(tmp_path / 'plan.json')], capsys)
    assert error['code'] == 'SERVER_MISSING'
    error = cli_error(['gguf-search', '--gguf', str(base), '--axis', str(axis_npy),
                       '--suite', str(tmp_path / 'nope.jsonl'),
                       '--plan-out', str(tmp_path / 'plan.json')], capsys)
    assert error['code'] == 'SUITE_MISSING'


def test_cli_dry_run_writes_nothing_and_starts_no_server(base, axis_npy, suite, script,
                                                         tmp_path, capsys):
    out = cli(['gguf-search', '--gguf', str(base), '--axis', str(axis_npy),
               '--suite', str(suite), '--strengths', '0.8,1.0', '--max-trials', '2',
               '--layers', '0-1', '--serve', str(script),
               '--workdir', str(tmp_path / 'work'),
               '--plan-out', str(tmp_path / 'plan.json'), '--dry-run'], capsys)
    assert out['dry_run'] is True and out['plan'] is None
    assert len(out['space']['candidates']) == 2
    assert not (tmp_path / 'plan.json').exists()
    assert not server_log(base)
    assert not (tmp_path / 'work').exists()
