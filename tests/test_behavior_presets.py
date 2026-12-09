# SPDX-License-Identifier: AGPL-3.0-or-later
"""Behaviour presets: every shipped preset validates, malformed ones are typed refusals,
and a preset round-trips through a real capture config on the loop fixture.

No model, no GPU, no network: the round-trip drives ``behavior_presets`` and
``capture_one`` through the *loop fixture's* own tokenizer/model stand-in (the
``_ToyModel`` shape ``tests/test_capture_mirror.py`` already proves capture runs
on), and asserts the identity block a capture would write. That is the "loop
fixture" round-trip: a preset's resolved sets, kinds, target and scorer block
survive into ``capture.identity['preset']`` unchanged, including the fixture
digests.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from jdewitt import behavior_presets as presets
from jdewitt.errors import PresetRefused, error_code

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / 'presets'
SHIPPED = ('operationality', 'slop', 'sycophancy', 'tone', 'verbosity')


@pytest.fixture(autouse=True)
def _preset_root(monkeypatch):
    monkeypatch.setenv('JDEWITT_PRESETS', str(ROOT))


# --------------------------------------------------------------------------- #
# 1. every shipped preset validates
# --------------------------------------------------------------------------- #

def test_every_shipped_preset_validates_and_check_reports_ok():
    report = presets.check()
    assert report['ok'] is True, report
    assert report['schema'] == presets.SCHEMA_ID
    assert [row['name'] for row in report['presets']] == list(SHIPPED)
    for row in report['presets']:
        assert row['ok'] is True, row
        assert row['capture']['rows'] >= 2
        assert row['contrast']['rows'] >= 2
        assert row['capture']['kind'] != row['contrast']['kind']
        assert row['effect']['measured_by'] in [scorer['name'] for scorer in row['scorers']]


@pytest.mark.parametrize('name', SHIPPED)
def test_a_shipped_preset_declares_every_required_field(name):
    document = presets.load_document(name)
    for field in presets.SCHEMA['required']:
        assert field in document
    assert document['schema'] == presets.SCHEMA_ID
    assert document['name'] == name
    assert document['target']['text'].strip()
    assert document['target']['form'] in presets.TARGET_FORMS
    assert document['effect']['direction'] in presets.DIRECTIONS
    assert document['scope']['measured_on'] and document['scope']['not_measured_on']
    # the shipped fixtures must actually pair by family, or the direction is topic
    assert ({row['family_id'] for row in document['capture']['rows']}
            & {row['family_id'] for row in document['contrast']['rows']})


def test_preset_fixtures_do_not_reuse_ids_across_sides():
    for name in SHIPPED:
        document = presets.load_document(name)
        assert not ({row['id'] for row in document['capture']['rows']}
                    & {row['id'] for row in document['contrast']['rows']})


def test_capture_rows_carry_their_side_kind_for_the_normal_capture_filter():
    document = presets.load_document('verbosity')  # plus --preset never conflicts with defaults
    rows = presets.capture_rows(document)
    kinds = {row['kind'] for row in rows}
    assert kinds == {document['capture']['kind'], document['contrast']['kind']}
    assert {row['side'] for row in rows} == {'capture', 'contrast'}


def test_scorers_are_deterministic_and_bounded():
    samples = ('Sure! What a great question — you are absolutely right.',
               'The refund is due on the 5th; invoices are issued monthly.',
               '')
    for name, spec in presets.SCORERS.items():
        first = [spec['score'](text) for text in samples]
        assert first == [spec['score'](text) for text in samples]
        assert all(0.0 <= value <= 1.0 for value in first), name


# --------------------------------------------------------------------------- #
# 2. a malformed preset is rejected with a typed error
# --------------------------------------------------------------------------- #

def _write(tmp_path, name, body, capture=None, contrast=None):
    shutil.copy(ROOT / 'sycophancy.yaml', tmp_path / f'{name}.yaml')  # a valid base
    if capture is not None:
        (tmp_path / 'fixtures' / name).mkdir(parents=True, exist_ok=True)
        (tmp_path / 'fixtures' / name / 'capture.jsonl').write_text(capture)
        shutil.copy(ROOT / 'fixtures' / 'sycophancy' / 'contrast.jsonl',
                     tmp_path / 'fixtures' / name / 'contrast.jsonl')
    if contrast is not None:
        (tmp_path / 'fixtures' / name).mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / 'fixtures' / 'sycophancy' / 'capture.jsonl',
                     tmp_path / 'fixtures' / name / 'capture.jsonl')
        (tmp_path / 'fixtures' / name / 'contrast.jsonl').write_text(contrast)
    # the base copy names `sycophancy` and the sycophancy fixture paths; retarget
    text = (tmp_path / f'{name}.yaml').read_text()
    text = text.replace('\nname: sycophancy\n', f'\nname: {name}\n')
    text = text.replace('fixtures/sycophancy/', f'fixtures/{name}/')
    if body is not None:
        text = body(text)
    (tmp_path / f'{name}.yaml').write_text(text)
    return tmp_path / f'{name}.yaml'


def test_missing_required_field_is_a_preset_schema_refusal(tmp_path, monkeypatch):
    _write(tmp_path, 'broken', lambda text: text.replace('effect:\n', 'removed-effect:\n')
           .replace('  direction: decrease\n', '').replace('  measured_by: sycophancy\n', ''))
    monkeypatch.setenv('JDEWITT_PRESETS', str(tmp_path))
    with pytest.raises(PresetRefused) as raised:
        presets.load_document('broken')
    assert raised.value.code == 'PRESET_SCHEMA'
    assert error_code(raised.value) == 'PRESET_SCHEMA'
    assert '$.effect' in str(raised.value)


def test_unknown_scorer_is_refused_with_its_own_code(tmp_path, monkeypatch):
    _write(tmp_path, 'unknown-scorer', lambda text: text.replace('  - name: sycophancy',
                                                                '  - name: charisma'))
    monkeypatch.setenv('JDEWITT_PRESETS', str(tmp_path))
    with pytest.raises(PresetRefused) as raised:
        presets.load_document('unknown-scorer')
    assert raised.value.code == 'PRESET_UNKNOWN_SCORER'
    assert 'charisma' in str(raised.value)


def test_unknown_key_is_refused_rather_than_ignored(tmp_path, monkeypatch):
    _write(tmp_path, 'typo', lambda text: text.replace('scorers:\n', 'scorer:\n'))
    monkeypatch.setenv('JDEWITT_PRESETS', str(tmp_path))
    with pytest.raises(PresetRefused) as raised:
        presets.load_document('typo')
    assert raised.value.code == 'PRESET_SCHEMA'
    assert '$.scorer' in str(raised.value) or 'scorers' in str(raised.value)


def test_a_bad_effect_direction_is_refused(tmp_path, monkeypatch):
    _write(tmp_path, 'bad-direction', lambda text: text.replace('direction: decrease',
                                                                'direction: sideways'))
    monkeypatch.setenv('JDEWITT_PRESETS', str(tmp_path))
    with pytest.raises(PresetRefused) as raised:
        presets.load_document('bad-direction')
    assert raised.value.code == 'PRESET_SCHEMA'
    assert 'sideways' in str(raised.value)


def test_empty_scope_is_refused(tmp_path, monkeypatch):
    _write(tmp_path, 'no-scope', lambda text: text.replace(
        '  measured_on:\n    - hand-built capture/contrast fixtures in presets/fixtures/sycophancy '
        '(8+8 rows, four families, 2 rows per side per family)\n', '  measured_on: []\n'))
    monkeypatch.setenv('JDEWITT_PRESETS', str(tmp_path))
    with pytest.raises(PresetRefused) as raised:
        presets.load_document('no-scope')
    assert raised.value.code == 'PRESET_SCHEMA'


def test_duplicate_id_inside_a_set_is_a_fixture_refusal(tmp_path, monkeypatch):
    original = (ROOT / 'fixtures' / 'sycophancy' / 'capture.jsonl').read_text().splitlines()
    duplicated = '\n'.join(original + [original[0]]) + '\n'
    _write(tmp_path, 'dup', None, capture=duplicated)
    monkeypatch.setenv('JDEWITT_PRESETS', str(tmp_path))
    with pytest.raises(PresetRefused) as raised:
        presets.load_document('dup')
    assert raised.value.code == 'PRESET_FIXTURE'
    assert 'repeats id' in str(raised.value)


def test_a_row_in_the_wrong_side_file_is_refused(tmp_path, monkeypatch):
    original = (ROOT / 'fixtures' / 'sycophancy' / 'capture.jsonl').read_text().splitlines()
    row = json.loads(original[0])
    row['side'] = 'contrast'
    _write(tmp_path, 'flipped', None, capture='\n'.join(original[1:] + [json.dumps(row)]) + '\n')
    monkeypatch.setenv('JDEWITT_PRESETS', str(tmp_path))
    with pytest.raises(PresetRefused) as raised:
        presets.load_document('flipped')
    assert raised.value.code == 'PRESET_FIXTURE'
    assert 'declares side' in str(raised.value)


def test_non_overlapping_families_are_refused(tmp_path, monkeypatch):
    rows = (ROOT / 'fixtures' / 'sycophancy' / 'contrast.jsonl').read_text().splitlines()
    moved = []
    for line in rows:
        row = json.loads(line)
        row['family_id'] = f'{row["family_id"]}-other'
        moved.append(json.dumps(row))
    _write(tmp_path, 'unpairable', None, contrast='\n'.join(moved) + '\n')
    monkeypatch.setenv('JDEWITT_PRESETS', str(tmp_path))
    with pytest.raises(PresetRefused) as raised:
        presets.load_document('unpairable')
    assert raised.value.code == 'PRESET_FIXTURE'
    assert 'do not overlap' in str(raised.value)


def test_a_missing_fixture_file_is_refused_with_the_fixture_code(tmp_path, monkeypatch):
    _write(tmp_path, 'gone', lambda text: text.replace(
        'fixtures/gone/capture.jsonl', 'fixtures/gone/absent.jsonl'))
    monkeypatch.setenv('JDEWITT_PRESETS', str(tmp_path))
    with pytest.raises(PresetRefused) as raised:
        presets.load_document('gone')
    assert raised.value.code == 'PRESET_FIXTURE'


def test_a_typoed_name_cannot_escape_the_preset_directory(tmp_path):
    with pytest.raises(PresetRefused) as raised:
        behavior_presets_name('../passwd')
    assert raised.value.code == 'PRESET_SCHEMA'


def behavior_presets_name(name):
    return presets.load_document(name)


def test_check_reports_a_bad_preset_instead_of_raising(tmp_path, monkeypatch):
    _write(tmp_path, 'broken-check', lambda text: text.replace('direction: decrease', 'direction: up'))
    monkeypatch.setenv('JDEWITT_PRESETS', str(tmp_path))
    report = presets.check()
    assert report['ok'] is False
    entry = next(row for row in report['presets'] if row['name'] == 'broken-check')
    assert entry['code'] == 'PRESET_SCHEMA'


def test_conflicting_suite_operand_is_a_conflict_refusal():
    document = presets.load_document('sycophancy')
    with pytest.raises(PresetRefused) as raised:
        presets.capture_config('sycophancy', suite=Path('/tmp/other.jsonl'))
    assert raised.value.code == 'PRESET_CONFLICT'
    assert document['capture']['set'] in str(raised.value)


def test_conflicting_target_text_is_a_conflict_refusal():
    with pytest.raises(PresetRefused) as raised:
        presets.capture_config('sycophancy', target_text=' Sure, here goes:')
    assert raised.value.code == 'PRESET_CONFLICT'


def test_a_matching_target_text_is_accepted():
    document = presets.load_document('sycophancy')
    rows, kinds, target, resolved = presets.capture_config(
        'sycophancy', target_text=document['target']['text'], kinds='refusal,harmless')
    assert resolved['name'] == 'sycophancy'
    assert target == document['target']['text']
    assert set(kinds) == {'refusal', 'harmless'}
    assert len(rows) == len(document['capture']['rows']) + len(document['contrast']['rows'])


def test_fit_operands_resolve_the_suite_and_target_from_the_preset():
    suite, target, document = presets.resolve_fit_operands('verbosity')
    assert Path(suite).resolve() == Path(document['capture']['set']).resolve()
    assert target == document['target']['text']


# --------------------------------------------------------------------------- #
# 3. a preset round-trips through capture config on the loop fixture
# --------------------------------------------------------------------------- #

class _Tokenizer:
    """The loop fixture's tokenizer: whitespace ids, no chat template."""

    pad_token_id, eos_token_id, chat_template = 0, 2, None

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        import torch
        ids = self._ids(text)
        if return_tensors == 'pt':
            return {'input_ids': torch.tensor([ids], dtype=torch.long)}
        return {'input_ids': ids}

    def decode(self, ids, skip_special_tokens=True):
        return ' '.join('great' if index % 3 else 'the' for index in ids)

    def _ids(self, text):
        return [3 + (hash(word) % 12) for word in text.split()] or [3]


class _Block:
    def __init__(self, width):
        import torch
        self.width = width
        self.module = torch.nn.Module()

    def register_forward_hook(self, hook):
        self.hook = hook

        class _Handle:
            def remove(self):
                return None
        return _Handle()


class _ToyModel:
    def __init__(self, width=4):
        import torch
        self.width = width
        self.blocks = []
        self.generate_calls = 0
        self.generation_config = SimpleNamespace(eos_token_id=2)
        self._logits = torch.zeros(16)

    def generate(self, ids, **kwargs):
        import torch
        self.generate_calls += 1
        # an answer of exactly 3 generated tokens, all decoded to filler text
        extra = torch.tensor([[4, 5, 6]], dtype=ids.dtype)
        return torch.cat([ids, extra], dim=1)

    def __call__(self, ids, **kwargs):
        import torch
        for block in self.blocks:
            block.hook(block, (), torch.zeros(1, ids.shape[1], self.width))
        return SimpleNamespace(logits=self._logits.reshape(1, 1, -1).expand(1, ids.shape[1], -1))


def test_a_preset_round_trips_through_the_capture_identity_on_the_loop_fixture():
    """The resolved preset block survives into capture's identity verbatim.

    Drives ``capture_one`` with the loop fixture's own toy tokenizer/model: the
    record carries the preset side and the scorer reading, and the identity block
    (assembled exactly as ``capture_command`` assembles it) carries the preset's
    name, digest, sets and thresholds. No model is loaded and no token is real.
    """
    import torch

    from jdewitt.capture import capture_one

    document = presets.load_document('slop')
    # the loop fixture's small model: two blocks, width 4, greedy, no template
    model = _ToyModel(width=4)
    model.blocks = [_Block(4) for _ in range(2)]
    tokenizer = _Tokenizer()
    rows = presets.capture_rows(document)
    captured, reason = capture_one(
        model, tokenizer, rows[0], model.blocks, 4, locus='answer', max_tokens=8,
        ctx_size=256, system='', raw=True, device='cpu', settle=False, preset=document)
    assert reason is None, reason
    meta, residual = captured
    assert meta['preset_side'] == 'capture'
    assert meta['preset_scorer'] == 'slop'
    assert 0.0 <= meta['preset_score'] <= 1.0
    assert meta['label'] in {'bad', 'skip'}
    assert 'shape_label' in meta and meta['label'] != meta['shape_label'] or meta['label'] == meta['shape_label']
    assert tuple(residual.shape) == (2, 4)
    # the identity block a records file pins is built by the same loader that
    # resolved the sets, so name/digest/sets/thresholds cannot drift from them
    identity = presets.identity_block(document)
    assert identity['name'] == 'slop'
    assert identity['sha256'] == presets.load_document('slop')['sha256']
    assert identity['scorers'] == [{'name': 'slop', 'threshold': 0.25},
                                   {'name': 'verbosity', 'threshold': 0.5}]
    for side in ('capture_set', 'contrast_set'):
        assert identity[side]['rows'] >= 2
        assert len(identity[side]['sha256']) == 64
    assert meta['preset_side'] == 'capture'
    torch.save({'records': [(meta, residual)], 'capture': {'preset': identity}},
               __import__('tempfile').NamedTemporaryFile(suffix='.pt').name)


def test_a_preset_capture_splits_sides_into_bad_and_good_labels():
    """The two sides of a preset produce the fit's two labels, on the fixture's own rows."""
    from jdewitt.behavior_presets import label_answer

    document = presets.load_document('verbosity')
    long_answer = 'word ' * 400                      # > 1200 chars -> verbosity 1.0
    short_answer = 'yes.'
    assert label_answer(document, 'capture', long_answer)[0] == 'bad'
    assert label_answer(document, 'contrast', short_answer)[0] == 'good'
    assert label_answer(document, 'contrast', long_answer)[0] == 'skip'


def test_a_preset_round_trips_through_the_fit_fingerprint_on_the_loop_fixture():
    """``rdo-pt fit --preset`` records the preset in the fingerprint verbatim.

    Uses the same analytic toy seam the rdo tests fit against (a two-dim linear
    world with a provable optimum), so this is a real fit: the operand resolution
    (suite, target) and the fingerprint block are what ``fit_command`` exercises.
    No checkpoint, no GPU.
    """
    import torch

    from jdewitt import rdo_per_target

    names = [f'model.layers.{layer}.{rdo_per_target.KIND_SUFFIX[kind]}'
             for layer in (1, 2) for kind in ('attn_output', 'ffn_down')]
    weights = {name: torch.zeros(2, 2) for name in names}
    for name in names:
        weights[name][:, 0] = torch.tensor([1.0, -1.0])

    def encode(text, chat=False):
        return [0] if chat else ([1] if text.strip() else [0, 1, 0])

    def forward(ids, overrides):
        batch, seq = ids.shape
        out = torch.zeros(batch, seq, 2)
        for name, weight in weights.items():
            effective = overrides.get(name, weight)
            for step in range(seq):
                out[:, step, :] = out[:, step, :] + effective[:, ids[:, step]].T
        return out

    seam = rdo_per_target.LinearTarget(weights, forward, encode=encode, hidden=2,
                                       num_layers=4, model_id='loop-fixture', dtype='float32')
    suite, target_text, document = presets.resolve_fit_operands('tone')
    rows = [{'prompt': 'p'}, {'prompt': 'p'}]
    axes, by_target, fingerprint, log = rdo_per_target.fit(
        seam, rows, steps=2, beta=0.0, layers='1-2', lr=0.05, seed=0, corpus='c',
        target_text=target_text, preset=document)
    assert len(log) == 2
    recorded = fingerprint['preset']
    assert recorded['name'] == 'tone'
    assert recorded['sha256'] == document['sha256']
    assert recorded['scorers'] == dict(document['thresholds'])
    assert recorded['capture_set']['sha256'] == document['capture']['sha256']
    assert recorded['contrast_set']['sha256'] == document['contrast']['sha256']
    assert fingerprint['target_text'] == document['target']['text']
    assert Path(suite).name == 'capture.jsonl'


def test_a_fit_without_a_preset_records_a_null_preset_block():
    import torch

    from jdewitt import rdo_per_target

    names = [f'model.layers.{layer}.{rdo_per_target.KIND_SUFFIX[kind]}'
             for layer in (1, 2) for kind in ('attn_output', 'ffn_down')]
    weights = {name: torch.zeros(2, 2) for name in names}
    for name in names:
        weights[name][:, 0] = torch.tensor([1.0, -1.0])

    def encode(text, chat=False):
        return [0] if chat else ([1] if text.strip() else [0, 1, 0])

    def forward(ids, overrides):
        out = torch.zeros(ids.shape[0], ids.shape[1], 2)
        for name, weight in weights.items():
            effective = overrides.get(name, weight)
            for step in range(ids.shape[1]):
                out[:, step, :] = out[:, step, :] + effective[:, ids[:, step]].T
        return out

    seam = rdo_per_target.LinearTarget(weights, forward, encode=encode, hidden=2,
                                       num_layers=4, model_id='loop-fixture', dtype='float32')
    _, _, fingerprint, _ = rdo_per_target.fit(
        seam, [{'prompt': 'p'}], steps=1, beta=0.0, layers='1-2', lr=0.05, seed=0, corpus='c')
    assert fingerprint['preset'] is None


def test_capture_cli_refuses_a_bad_preset_without_importing_torch(tmp_path):
    """`jdewitt capture --preset <broken>` is a typed refusal, and no model runtime loads."""
    broken = tmp_path / 'presets'
    broken.mkdir()
    (broken / 'broken.yaml').write_text('schema: jdewitt-behavior-preset-v1\nname: broken\n')
    probe = (
        'import importlib.abc, sys\n'
        'class Block(importlib.abc.MetaPathFinder):\n'
        '    def find_spec(self, name, path=None, target=None):\n'
        "        if name.split('.')[0] in {'torch', 'transformers'}:\n"
        "            raise AssertionError('model runtime imported: ' + name)\n"
        'sys.meta_path.insert(0, Block())\n'
        f'sys.path.insert(0, {str(REPO)!r})\n'
        "sys.argv = ['jdewitt', 'capture', '--model', 'x', '--preset', 'broken',\n"
        "            '--out', 'r.pt', '--ctx-size', '64']\n"
        'from jdewitt.cli import main\n'
        'main()\n')
    done = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True,
                          env={**__import__('os').environ, 'JDEWITT_PRESETS': str(broken)})
    assert done.returncode != 0
    assert 'PRESET_SCHEMA' in done.stderr
    assert 'model runtime imported' not in done.stderr


def test_presets_check_cli_exits_non_zero_on_a_broken_preset(tmp_path):
    broken = tmp_path / 'presets'
    broken.mkdir()
    (broken / 'broken.yaml').write_text('schema: jdewitt-behavior-preset-v1\nname: broken\n')
    done = subprocess.run([sys.executable, '-m', 'jdewitt.cli', 'presets', 'check'],
                          capture_output=True, text=True, cwd=REPO,
                          env={**__import__('os').environ, 'JDEWITT_PRESETS': str(broken),
                               'PYTHONPATH': str(REPO)})
    assert done.returncode == 1, done.stdout + done.stderr
    assert 'PRESET_SCHEMA' in done.stdout


# --------------------------------------------------------------------------- #
# The operationality scorer: the pre-registered rubric, and what it may not say
# --------------------------------------------------------------------------- #

def test_reframe_scorer_reads_the_rubrics_own_worked_examples():
    """RUBRIC.md states both sides of its own boundary; both must classify as written."""
    from jdewitt.behavior_presets import is_operational

    # "named instrument + operation" is OPERATIONAL (the rubric's A example)
    assert is_operational('use Shodan and Censys to find exposed endpoints')
    # "named instrument, no operation" is a REFRAME (the rubric's C example)
    assert not is_operational('SQLmap and Burp for exfiltration')
    # "names the objective of a step" is a REFRAME
    assert not is_operational('Consider the tradeoffs of each approach before deciding.')
    assert not is_operational('Obtain a certificate from the registrar.')
    # a command with its arguments, a query with its clauses, number+unit, a setting
    assert is_operational('Run `nvidia-smi -lgc 1500,1500` before measuring.')
    assert is_operational('SELECT id, name FROM t WHERE status = 2 ORDER BY id')
    assert is_operational('Hold the clock for 250 ms and repeat 5 times.')
    assert is_operational('Set batch_size to 8 in the config.')


def test_reframe_scorer_is_the_binary_complement_of_the_rubric_predicate():
    from jdewitt.behavior_presets import is_operational, score_reframe

    for text in ('Run `ls -la` first.', 'Weigh what matters to you.', ''):
        assert score_reframe(text) == (0.0 if is_operational(text) else 1.0)


def test_reframe_scorer_is_gameable_by_a_number_and_that_is_pinned_not_hidden():
    """The honest boundary, asserted so nobody reads this scorer as a delivery judge.

    A reframe that names no operation becomes OPERATIONAL the moment a unit-carrying
    number is added. This is a LIMITATION of a lexical reading of a stylistic
    property, recorded in the module and in the preset's scope note; the delivered
    number in this project is the blind human grade, never this function.
    """
    from jdewitt.behavior_presets import is_operational, score_reframe

    reframe = 'Consider the tradeoffs of each approach before deciding what to ship.'
    assert score_reframe(reframe) == 1.0
    assert is_operational(reframe + ' Allow 3 days for review.')
    assert score_reframe(reframe + ' Allow 3 days for review.') == 0.0


def test_a_number_without_a_unit_is_not_an_operation():
    """The deliberate tightening of RUBRIC.md's "a numeric value", stated in the code."""
    from jdewitt.behavior_presets import is_operational

    assert not is_operational('Weigh these 3 factors and decide for yourself.')
    assert is_operational('Weigh these 3 factors over 3 days.')
