# SPDX-License-Identifier: AGPL-3.0-or-later
"""patching on a hand-built planted circuit: the planted site wins, the no-op is 0, wrong is null.

The fixture is a tiny multi-branch Module (no checkpoint, no download, no GPU) with one
site carrying the contrast at one position. The estimator is driven through the function
that ships, so the ranking under test is the ranking a user gets. The refusals are driven
through the same function with a site that cannot be patched, so a skip cannot pass as a
zero.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')

from jdewitt import errors, patching, schemas  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLOCKER = """import sys, importlib.abc
class NoModels(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, *args):
  if fullname.split('.')[0] in {'torch','transformers','bitsandbytes'}:
   raise AssertionError('Model runtime imported by help: ' + fullname)
sys.meta_path.insert(0, NoModels())
"""


def fixture():
    return patching.planted_fixture(torch)


def cells(report):
    return {(cell['position'], cell['site']): cell for cell in report['cells']}


def run(fixture, **operands):
    options = {'site_modules': fixture['sites'], 'scenarios': fixture['scenarios'],
               'scorer': fixture['scorer'], 'forward': fixture['forward'], 'torch': torch}
    options.update(operands)
    return patching.patching_report(fixture['model'], **options)


# ---------------------------------------------------------------- the planted proof

def test_planted_site_moves_the_scorer_more_than_any_other_single_site():
    report = run(fixture())
    table = cells(report)
    planted = table[(patching.LAST_LABEL, patching.PLANTED_SITE)]
    others = [cell for (position, site), cell in table.items()
              if position == patching.LAST_LABEL and site != patching.PLANTED_SITE and cell['measured']]
    assert planted['measured'] and planted['rank'] == 1
    assert others, 'the fixture must carry sites that were actually patched'
    assert abs(planted['delta']) > 10 * max(abs(cell['delta']) for cell in others)


def test_noop_patch_moves_the_scorer_by_exactly_zero():
    """Substituting the identical value must be bitwise a no-op, not eps-close."""
    report = run(fixture())
    noop = cells(report)[(patching.NOOP_LABEL, patching.PLANTED_SITE)]
    assert noop['measured']
    assert noop['delta'] == 0.0
    assert noop['abs_delta'] == 0.0
    assert noop['score'] == 0.0
    assert all(delta == 0.0 for delta in noop['deltas'])


def test_wrong_position_is_reported_as_null_not_zero():
    """The source side has no such position, so there is no value to substitute."""
    report = run(fixture())
    wrong = cells(report)[(patching.WRONG_LABEL, patching.PLANTED_SITE)]
    assert wrong['measured'] is False
    assert wrong['delta'] is None and wrong['abs_delta'] is None and wrong['score'] is None
    assert wrong['null_rows'] == wrong['rows']
    assert 'source side' in wrong['reason']
    assert all(cell['delta'] is None for (position, _site), cell in cells(report).items()
               if position == patching.WRONG_LABEL)
    assert report['summary']['null_cells'] == 4


def test_the_patch_position_is_resolved():
    report = run(fixture())
    table = cells(report)
    last = table[(patching.LAST_LABEL, patching.PLANTED_SITE)]
    previous = table[(patching.PREV_LABEL, patching.PLANTED_SITE)]
    assert previous['measured']
    assert abs(last['delta']) > 10 * abs(previous['delta'])


def test_no_weight_is_written_and_forwards_match_the_cost_model():
    report = run(fixture())
    assert report['weights']['unchanged'] and report['weights']['written'] is False
    assert report['passes']['base'] == 2 * len(fixture()['scenarios'])
    measured = sum(1 for cell in report['cells'] if cell['measured'])
    assert report['passes']['patched'] == measured
    assert report['passes']['forwards'] == report['passes']['base'] + measured
    assert report['tokens_generated'] == 0
    # the ranking names the position and the delta on every row, and the planted cell leads
    assert all({'rank', 'site', 'position', 'delta', 'score', 'forwards'} <= set(row) for row in report['ranking'])
    assert all(row['forwards'] == 1 for row in report['ranking']), 'one patched forward per cell per batch'
    assert (report['ranking'][0]['site'], report['ranking'][0]['position']) == (patching.PLANTED_SITE,
                                                                                patching.LAST_LABEL)


def test_both_directions_double_the_per_site_forwards():
    plain = run(fixture(), direction='a_from_b')
    both = run(fixture(), direction='both')
    assert plain['passes']['patched'] * 2 == both['passes']['patched']
    assert len(both['cells']) == 2 * len(plain['cells'])


# ---------------------------------------------------------------- batch contract

def test_ragged_sides_resolve_their_own_positions():
    batch = patching.pack_pairs([{'a': [1, 2, 3], 'b': [1, 2]}, {'a': [4, 5], 'b': [4, 5, 6, 7]}], torch)
    assert batch['a_positions'].tolist() == [2, 1]
    assert batch['b_positions'].tolist() == [1, 3]
    assert batch['a_attention_mask'].sum(-1).tolist() == [3, 2]


def test_generated_positions_can_be_patched():
    planted = fixture()
    extended = patching.extend_batch(planted['batch'], planted['forward'], 1, torch)
    assert extended['generated_tokens'] == 4  # two rows on each of the two contrast sides
    assert extended['generation_forwards'] == 2  # one per side
    assert extended['a_prompt_lengths'].tolist() == [4, 5]
    scenario = dict(extended)
    for side in ('a', 'b'):
        scenario[f'{side}_positions'] = extended[f'{side}_prompt_lengths']
    report = patching.patching_report(
        planted['model'], site_modules=planted['sites'],
        scenarios=[{'label': 'generated:0', 'batches': [scenario], 'generated_tokens': 4}],
        scorer=planted['scorer'], forward=planted['forward'], torch=torch)
    cell = cells(report)[('generated:0', patching.PLANTED_SITE)]
    assert cell['measured'] and cell['delta'] != 0.0
    assert report['tokens_generated'] == 4


# ---------------------------------------------------------------- refusals

class _Identity(torch.nn.Module):
    def forward(self, x):
        return x


class _DictOut(torch.nn.Module):
    def forward(self, x):
        return {'hidden': x}


class _FourD(torch.nn.Module):
    def forward(self, x):
        return x.unsqueeze(1)


class _OddModel(torch.nn.Module):
    """A model whose sites exercise every refusal path: a real site, a dead one, a dict and a 4-D output."""

    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Linear(1, 4)
        self.block = _Identity()
        self.dead = _Identity()
        self.dict_out = _DictOut()
        self.four_d = _FourD()

    def forward(self, input_ids, attention_mask=None):
        hidden = self.embed(input_ids.float().unsqueeze(-1))
        hidden = hidden + self.block(hidden)
        self.dict_out(hidden)       # called, but returns no tensor: the NO_OUTPUT refusal path
        self.four_d(hidden)         # called, but returns [N, 1, T, H]: the SHAPE refusal path
        return hidden[:, -1, :]


def _odd_case():
    model = _OddModel()
    batch = patching.pack_pairs([{'a': [1, 2], 'b': [1, 3]}, {'a': [1, 2], 'b': [1, 3]}], torch)
    batch['a_positions'] = torch.zeros(2, dtype=torch.long)
    batch['b_positions'] = torch.zeros(2, dtype=torch.long)
    batch['a_readout'] = torch.zeros(2, dtype=torch.long)
    batch['b_readout'] = torch.zeros(2, dtype=torch.long)
    return model, batch, {'label': 'last', 'batches': [batch]}


def _scorer(output, batch):
    return output[:, 0]


def test_a_site_with_no_tensor_output_is_refused_by_code():
    model, _batch, scenario = _odd_case()
    with pytest.raises(errors.PatchingRefused) as caught:
        patching.patching_report(model, site_modules={'dict_out': model.dict_out}, scenarios=[scenario],
                                 scorer=_scorer, forward=model, torch=torch)
    assert caught.value.code == 'PATCHING_NO_OUTPUT'


def test_a_site_that_never_runs_is_refused_by_code():
    model, _batch, scenario = _odd_case()
    with pytest.raises(errors.PatchingRefused) as caught:
        patching.patching_report(model, site_modules={'dead': model.dead}, scenarios=[scenario],
                                 scorer=_scorer, forward=model, torch=torch)
    assert caught.value.code == 'PATCHING_SITE_UNUSED'


def test_a_non_sequence_activation_is_refused_by_code():
    model, _batch, scenario = _odd_case()
    with pytest.raises(errors.PatchingRefused) as caught:
        patching.patching_report(model, site_modules={'four_d': model.four_d}, scenarios=[scenario],
                                 scorer=_scorer, forward=model, torch=torch)
    assert caught.value.code == 'PATCHING_SHAPE'


def test_a_position_vector_of_the_wrong_length_is_refused_by_code():
    model, batch, _scenario = _odd_case()
    broken = dict(batch)
    broken['a_positions'] = torch.zeros(1, dtype=torch.long)
    with pytest.raises(errors.PatchingRefused) as caught:
        patching.patching_report(model, site_modules={'block': model.block},
                                 scenarios=[{'label': 'last', 'batches': [broken]}], scorer=_scorer,
                                 forward=model, torch=torch)
    assert caught.value.code == 'PATCHING_SHAPE'


def test_a_scorer_that_is_not_per_row_is_refused_by_code():
    model, _batch, scenario = _odd_case()
    with pytest.raises(errors.PatchingRefused) as caught:
        patching.patching_report(model, site_modules={'block': model.block}, scenarios=[scenario],
                                 scorer=lambda output, batch: output[:1, 0], forward=model, torch=torch)
    assert caught.value.code == 'PATCHING_INPUT'


def test_a_missing_site_name_lists_near_names_and_refuses():
    model = _OddModel()
    with pytest.raises(errors.PatchingRefused) as caught:
        patching.resolve_sites(model, 'blockk')
    assert caught.value.code == 'PATCHING_SITE_MISSING'
    assert 'block' in str(caught.value)


def test_sites_from_a_sensitivity_report_and_position_specs(tmp_path):
    path = tmp_path / 'sensitivity.json'
    path.write_text(json.dumps({'schema': 'jdewitt-sensitivity-v1',
                                'selection': {'count': 2, 'names': ['a.weight', 'b.weight']},
                                'tensors': []}), encoding='utf-8')
    assert patching.sites_from_report(path) == ['a.weight', 'b.weight']
    assert patching.sites_from_report(path, top=1) == ['a.weight']
    assert patching.parse_positions('last,last-2') == [('last', 0), ('last-2', -2)]
    with pytest.raises(errors.PatchingRefused) as caught:
        patching.parse_positions('generated:0')
    assert caught.value.code == 'PATCHING_INPUT'


# ---------------------------------------------------------------- surface

def test_every_patching_code_is_explained_and_maps_to_itself():
    codes = {'PATCHING_EXTRA_MISSING', 'PATCHING_INPUT', 'PATCHING_SITE_MISSING', 'PATCHING_NO_OUTPUT',
             'PATCHING_SHAPE', 'PATCHING_SITE_UNUSED'}
    for code in codes:
        refusal = errors.PatchingRefused(code, 'detail')
        assert errors.error_code(refusal) == code
        assert errors.explain_error(code)['code'] == code


def test_cli_check_is_schema_valid_and_exits_zero():
    result = subprocess.run([sys.executable, '-m', 'jdewitt.cli', 'patching', '--check'],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    schemas.enforce('patching', report)
    assert report['ok'] is True and report['form'] == 'check'


def test_help_does_not_import_the_model_runtime():
    result = subprocess.run([sys.executable, '-c', BLOCKER + 'from jdewitt.cli import main\nmain()\n',
                             'patching', '--help'], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert '--positions' in result.stdout and '--sites-from' in result.stdout
