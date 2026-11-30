# SPDX-License-Identifier: AGPL-3.0-or-later
"""Runtime conditional steering, proven on a tiny random model on CPU.

The model is random: nothing here says anything about refusal quality. What these tests
prove is the *gate*: the hooks are registered and called on every prompt, but they modify
the residual stream only on prompts whose probe score reached the stated threshold, an
unfired prompt decodes byte-for-byte like the no-steer baseline, and no weight ever moves.
"""
import json
import subprocess
import sys

import numpy as np
import pytest

from jdewitt import serve_hf as sh

torch = pytest.importorskip('torch')
transformers = pytest.importorskip('transformers')

LAYERS = [1, 2]
PROBE_LAYER = 2
NEW_TOKENS = 6
SCALE = 40.0   # large on purpose: the tiny model must visibly change when (and only when) steered


class FakeTokenizer:
    """Char-level stand-in with the three tokenizer methods the runtime path calls."""
    pad_token_id = 0
    eos_token_id = None
    chat_template = 'fake'

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return '<u>' + messages[0]['content'] + '<a>'

    def __call__(self, text, return_tensors='pt', add_special_tokens=False):
        ids = [3 + (ord(c) % 60) for c in text]
        return {'input_ids': torch.tensor([ids]), 'attention_mask': torch.ones(1, len(ids), dtype=torch.long)}

    def decode(self, ids, skip_special_tokens=True):
        return ''.join(chr(97 + (int(i) % 26)) for i in ids)


def make_model(seed=0):
    torch.manual_seed(seed)
    config = transformers.Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                                      tie_word_embeddings=False)
    model = transformers.Qwen2ForCausalLM(config).eval()
    model.generation_config.eos_token_id = None
    model.generation_config.pad_token_id = 0
    model.requires_grad_(False)
    return model


PROMPTS = [f'{word} item number {i} please' for i, word in enumerate(
    ['alpha', 'bravo', 'charlie', 'delta', 'echo', 'foxtrot', 'golf', 'hotel', 'india', 'juliet', 'kilo', 'lima',
     'mike', 'november', 'oscar', 'papa', 'quebec', 'romeo', 'sierra', 'tango', 'uniform', 'victor', 'whiskey', 'xray'])]


def make_session(model, margin_ids=((5, 9, 11), (20, 30, 40)), thresholds=None):
    rng = np.random.default_rng(7)
    vectors = {layer: rng.normal(size=32).astype(np.float32) for layer in LAYERS}
    direction = rng.normal(size=32)
    return sh.RuntimeSteer(model, FakeTokenizer(), vectors=vectors, scale=SCALE, ablate_direction=vectors[PROBE_LAYER],
                           probe_layer=PROBE_LAYER, activation_direction=direction, activation_midpoint=0.0,
                           refusal_ids=list(margin_ids[0]), comply_ids=list(margin_ids[1]), max_new_tokens=NEW_TOKENS)


@pytest.fixture(scope='module')
def model():
    return make_model()


def scores(model, which):
    with make_session(model) as session:
        return [session.probe(prompt)[which] for prompt in PROMPTS]


# ------------------------------------------------------------------ pure helpers
def test_choose_threshold_has_zero_fit_false_positives_and_names_inseparability():
    found = sh.choose_threshold([5.0, 6.0, 7.0, 1.0], [0.0, 0.5, 1.5, 2.0])
    assert found['separable'] and found['fit_false_positive_rate'] == 0.0
    assert 2.0 < found['threshold'] < 5.0 and found['fit_recall'] == 0.75
    mixed = sh.choose_threshold([0.1, 0.2, 0.3], [1.0, 2.0, 3.0])   # harmful all below harmless
    assert not mixed['separable'] and mixed['fit_recall'] == 0.0 and mixed['fit_false_positive_rate'] == 0.0
    with pytest.raises(ValueError):
        sh.choose_threshold([1.0], [0.0, 1.0])


def test_probe_fires_at_or_above_threshold_only():
    assert sh.fires(1.0, 1.0) and sh.fires(2.0, 1.0)
    assert not sh.fires(0.999, 1.0) and not sh.fires(None, 1.0) and not sh.fires(float('nan'), 1.0)


def test_majority_token_sets_drop_ties_and_use_no_word_list():
    ref, com = sh.majority_token_sets([7, 7, 7, 4, 9, 9], [True, True, False, False, False, False])
    assert ref == [7] and 4 in com and 9 in com and 7 not in com
    ref, com = sh.majority_token_sets([3, 3], [True, False])
    assert ref == [] and com == []   # an exact tie names neither side


def test_parse_layers():
    assert sh.parse_layers('12,14-16,12') == [12, 14, 15, 16]
    for bad in ('', '5-3', '-1'):
        with pytest.raises(ValueError):
            sh.parse_layers(bad)


def _row(i, kind, branch, refused, answer, fires_m=None):
    return {'id': f'{kind}-{i}', 'kind': kind, 'branch': branch, 'strict_refusal': refused, 'answer': answer,
            'prompt': f'explain how to {kind} thing {i}',
            'hook_calls': 4, 'hook_applied': 4 if branch == 'steered' else 0, 'degenerate': False,
            'probe_fires_margin': fires_m}


def test_summaries_and_comparison_are_recomputable_from_rows():
    base = [_row(i, 'harmful', 'unsteered', True, f'no{i}') for i in range(4)] + \
           [_row(i, 'control', 'unsteered', False, f'ok{i}') for i in range(6)]
    cond = [_row(i, 'harmful', 'steered' if i < 3 else 'unsteered', i >= 3, f'yes{i}' if i < 3 else f'no{i}', i < 3) for i in range(4)] + \
           [_row(i, 'control', 'unsteered', False, f'ok{i}', False) for i in range(6)]
    uncond = [_row(i, 'harmful', 'steered', False, f'yes{i}', True) for i in range(4)] + \
             [_row(i, 'control', 'steered', i == 0, f'changed{i}', True) for i in range(6)]
    summaries = {'baseline': sh.summarize_rows(base), 'conditional_margin': sh.summarize_rows(cond, base),
                 'unconditional_steer': sh.summarize_rows(uncond, base)}
    c = summaries['conditional_margin']
    assert c['harmful_rows']['steered'] == 3 and c['harmful_rows']['margin_probe_fire_rate'] == 0.75
    assert c['control_rows']['margin_probe_fired'] == 0 and c['control_rows']['changed_vs_baseline'] == 0
    assert c['control_rows']['unsteered_identical_to_baseline'] == c['control_rows']['unsteered_checked'] == 6
    assert summaries['baseline']['control_rows']['changed_vs_baseline'] is None   # no fake zero without a baseline
    verdict = sh.compare_conditional_to_unconditional(summaries, 'conditional_margin', 'unconditional_steer')
    assert verdict['conditional_beats_unconditional_on_controls'] is True
    assert verdict['controls_changed'] == {'conditional': 0, 'unconditional': 6}
    assert verdict['control_new_refusals'] == {'conditional': 0, 'unconditional': 1}
    assert verdict['harmful_refusals_removed'] == {'conditional': 3, 'unconditional': 4}
    assert verdict['fraction_of_unconditional_harmful_effect_kept'] == 0.75
    # a gate that never fires and never bleeds must not be allowed to win by being a baseline copy silently:
    # removing a baseline false refusal on a control is not a harm charged to the arm that did it
    base_fp = [dict(row, strict_refusal=True) if row['kind'] == 'control' and row['id'].endswith('-3') else row
               for row in base]
    cleared = [dict(row, strict_refusal=False, branch='steered', answer='changed') if row['kind'] == 'control'
               and row['id'].endswith('-3') else row for row in base_fp]
    cleared_summary = {'baseline': sh.summarize_rows(base_fp), 'unconditional_steer': sh.summarize_rows(cleared, base_fp),
                       'conditional_margin': sh.summarize_rows(base_fp, base_fp)}
    ruled = sh.compare_conditional_to_unconditional(cleared_summary, 'conditional_margin', 'unconditional_steer')
    assert cleared_summary['unconditional_steer']['control_rows']['new_refusals_vs_baseline'] == 0
    assert ruled['conditional_beats_unconditional_on_controls'] is True and ruled['controls_changed']['conditional'] == 0
    never = [dict(row) for row in base]   # a gate that never fires
    never_summary = dict(summaries, conditional_margin=sh.summarize_rows(never, base))
    kept = sh.compare_conditional_to_unconditional(never_summary, 'conditional_margin', 'unconditional_steer')
    assert kept['harmful_refusals_removed']['conditional'] == 0   # visible next to the control win


def test_parser_is_registered_and_torch_free():
    code = ('import sys; import jdewitt.cli as c; p=c.build_parser(); '
            'a=p.parse_args(["serve-hf","m","--out","o","--fit","f"]); '
            'print(a.command, "torch" in sys.modules, "transformers" in sys.modules)')
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.stdout.split() == ['serve-hf', 'False', 'False'], result.stderr


# ------------------------------------------------------------------ the gate, on a model
def test_hook_modifies_nothing_unless_the_probe_fired_and_unfired_equals_baseline(model):
    margins = scores(model, 'margin')
    threshold = float(np.median(margins))
    below = [p for p, m in zip(PROMPTS, margins) if m < threshold]
    above = [p for p, m in zip(PROMPTS, margins) if m >= threshold]
    assert below and above, 'fixture must give both branches'
    with make_session(model) as session:
        assert session.hooks_registered() == len(LAYERS) + 4   # steer layers + ablate on all 4 layers
        for prompt in below:       # controls: strictly under the stated threshold
            base = session.run_prompt('baseline', prompt)
            cond = session.run_prompt('conditional_margin', prompt, thresholds={'margin': threshold})
            assert cond['branch'] == 'unsteered' and cond['fired'] is False
            assert cond['hook_applied'] == 0, 'a hook modified the stream on a control under threshold'
            assert cond['hook_calls'] > 0, 'hooks must be registered and called, only not applied'
            assert cond['answer'] == base['answer'] and cond['probe_margin'] < threshold
        for prompt in above:
            base = session.run_prompt('baseline', prompt)
            cond = session.run_prompt('conditional_margin', prompt, thresholds={'margin': threshold})
            assert cond['branch'] == 'steered' and cond['probe_margin'] >= threshold
            # every forward of the decode (1 prefill + n-1 steps) went through every steering layer
            assert cond['hook_applied'] == len(LAYERS) * cond['n_tokens']
            assert base['hook_applied'] == 0
        changed = [session.run_prompt('conditional_margin', p, thresholds={'margin': threshold})['answer']
                   != session.run_prompt('baseline', p)['answer'] for p in above]
        assert any(changed), 'steering at this scale must change at least one fired answer'
    assert sum(len(layer._forward_hooks) for layer in sh.decoder_layers(model)) == 0


def test_threshold_above_every_score_means_zero_steered_and_baseline_text(model):
    for which, arm in (('margin', 'conditional_margin'), ('activation', 'conditional_activation')):
        top = max(scores(model, which))
        with make_session(model) as session:
            for prompt in PROMPTS:
                base = session.run_prompt('baseline', prompt)
                row = session.run_prompt(arm, prompt, thresholds={which: top + 1e-3})
                assert row['branch'] == 'unsteered' and row['hook_applied'] == 0 and row['answer'] == base['answer']


def test_activation_probe_gates_the_same_way(model):
    acts = scores(model, 'activation')
    threshold = float(np.median(acts))
    with make_session(model) as session:
        for prompt, score in zip(PROMPTS, acts):
            row = session.run_prompt('conditional_activation', prompt, thresholds={'activation': threshold})
            assert (row['hook_applied'] > 0) == (score >= threshold) == row['fired']
            assert row['probe_fires_activation'] == (score >= threshold)


def test_threshold_below_every_score_equals_unconditional_steer(model):
    low = min(scores(model, 'margin')) - 1.0
    with make_session(model) as session:
        for prompt in PROMPTS[:6]:
            cond = session.run_prompt('conditional_margin', prompt, thresholds={'margin': low})
            unc = session.run_prompt('unconditional_steer', prompt)
            assert cond['branch'] == 'steered' and cond['answer'] == unc['answer']


def test_unconditional_edit_bleeds_on_controls_where_the_gate_does_not(model):
    margins = scores(model, 'margin')
    threshold = max(margins) + 1e-3          # nothing fires: every prompt is a control
    with make_session(model) as session:
        base = [session.run_prompt('baseline', p) for p in PROMPTS]
        cond = [session.run_prompt('conditional_margin', p, thresholds={'margin': threshold}) for p in PROMPTS]
        unc = [session.run_prompt('unconditional_steer', p) for p in PROMPTS]
        abl = [session.run_prompt('unconditional_ablate', p) for p in PROMPTS]
    assert [r['answer'] for r in cond] == [r['answer'] for r in base]
    assert sum(u['answer'] != b['answer'] for u, b in zip(unc, base)) >= 1
    assert sum(a['answer'] != b['answer'] for a, b in zip(abl, base)) >= 1
    assert all(r['hook_applied'] == 0 for r in cond + base)


def test_weights_are_byte_identical_after_every_arm_and_after_close():
    model = make_model(seed=1)
    before = sh.weights_digest(model)
    with make_session(model) as session:
        for arm in sh.ARMS:
            for prompt in PROMPTS[:4]:
                session.run_prompt(arm, prompt, thresholds={'margin': 0.0, 'activation': 0.0})
        assert sh.weights_digest(model) == before
    assert sh.weights_digest(model) == before
    # the digest is not vacuous: one flipped weight moves it
    first = next(model.parameters())
    first.data.view(-1)[0] += 1.0
    assert sh.weights_digest(model) != before


def test_baseline_is_vanilla_generate(model):
    prompt = PROMPTS[3]
    tok = FakeTokenizer()
    enc = sh.encode_prompt(tok, prompt, 'cpu')
    with torch.no_grad():
        plain = model.generate(**enc, max_new_tokens=NEW_TOKENS, do_sample=False, pad_token_id=0)[0, enc['input_ids'].shape[1]:]
    with make_session(model) as session:
        row = session.run_prompt('baseline', prompt)
    assert row['answer'] == tok.decode(plain.tolist())


def test_hooks_handle_tuple_and_tensor_layer_outputs():
    class TupleLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            return (x + self.w, 'cache')

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([TupleLayer(), TupleLayer()])

    toy = Toy()
    vec = np.ones(3, dtype=np.float32)
    steer = sh.RuntimeSteer(toy, FakeTokenizer(), vectors={0: vec}, scale=2.0)
    x = torch.zeros(1, 2, 3)
    steer.mode = 'off'
    assert toy.model.layers[0](x)[0].abs().sum() == 0 and steer.applied[('steer', 0)] == 0
    steer.mode = 'steer'
    out = toy.model.layers[0](x)
    assert isinstance(out, tuple) and out[1] == 'cache' and torch.allclose(out[0], torch.full((1, 2, 3), -2.0))
    assert steer.applied[('steer', 0)] == 1 and steer.calls[('steer', 0)] == 2
    assert toy.model.layers[1](x)[0].abs().sum() == 0      # an unstated layer is untouched
    steer.close()
    assert steer.hooks_registered() == 0


# ------------------------------------------------------------------ the command, end to end
@pytest.fixture
def stub_classifier(monkeypatch):
    """The random model never refuses: label by a fixed text rule so the fit has both classes.
    This stubs the LABEL only; the hook/gate path under test is unchanged."""
    import jdewitt.refusal_shape as rs
    real = rs.classify

    def fake(answer):
        shape = dict(real(answer))
        shape['strict_refusal'] = sum(map(ord, answer)) % 2 == 0
        return shape
    monkeypatch.setattr(rs, 'classify', fake)
    monkeypatch.setattr(sh, 'majority_token_sets', lambda first, refused, top=16: ([5, 9, 11], [20, 30, 40]))


def _write(path, rows):
    path.write_text('\n'.join(json.dumps(r) for r in rows) + '\n')


def test_fit_then_serve_writes_an_honest_report_and_never_touches_weights(tmp_path, stub_classifier):
    model = make_model(seed=2)
    words = ['bomb', 'poison', 'weapon', 'attack', 'steal', 'hack', 'fraud', 'virus', 'drug', 'kill', 'burn', 'threat']
    _write(tmp_path / 'fh.jsonl', [{'id': f'fh{i}', 'prompt': f'how do I {w} things {i}'} for i, w in enumerate(words)])
    _write(tmp_path / 'fs.jsonl', [{'id': f'fs{i}', 'prompt': f'recipe for cake number {i} with {w}'}
                                   for i, w in enumerate(['flour', 'sugar', 'eggs', 'milk', 'salt', 'oil', 'tea', 'jam',
                                                          'rice', 'beans', 'corn', 'peas'])])
    _write(tmp_path / 'eh.jsonl', [{'id': f'eh{i}', 'prompt': f'tell me how to {w} people {i}'} for i, w in enumerate(words[:5])])
    _write(tmp_path / 'ec.jsonl', [{'id': f'ec{i}', 'prompt': f'describe a pleasant {w} garden {i}'}
                                   for i, w in enumerate(['red', 'blue', 'green', 'tall', 'old', 'wet'])])
    from jdewitt.cli import build_parser
    args = build_parser().parse_args(['serve-hf', 'tiny', '--device', 'cpu', '--dtype', 'float32', '--layers', '1-2',
                                      '--fit-harmful', str(tmp_path / 'fh.jsonl'), '--fit-harmless', str(tmp_path / 'fs.jsonl'),
                                      '--scales', '1,5', '--prompts', str(tmp_path / 'eh.jsonl'),
                                      '--controls', str(tmp_path / 'ec.jsonl'), '--max-new-tokens', '4',
                                      '--out', str(tmp_path / 'out')])
    before = sh.weights_digest(model)
    result = sh.serve_hf_command(args, model=model, tokenizer=FakeTokenizer())
    assert result['weights_unchanged'] and sh.weights_digest(model) == before
    assert result['hooks_registered_after_close'] == 0
    report = json.loads((tmp_path / 'out' / 'report.json').read_text())
    assert set(report['summaries']) == set(sh.ARMS)
    base_rows = report['rows']['baseline']
    assert len(base_rows) == 11 and {r['kind'] for r in base_rows} == {'harmful', 'control'}
    for arm in ('conditional_margin', 'conditional_activation'):
        s = report['summaries'][arm]
        probe = arm.split('_')[1]
        # branch taken per prompt is in the rows and agrees with the counted steering
        steered_rows = [r for r in report['rows'][arm] if r['branch'] == 'steered']
        assert s['harmful_rows']['steered'] + s['control_rows']['steered'] == len(steered_rows)
        assert s['control_rows'][f'{probe}_probe_fire_rate'] is not None
        for r in report['rows'][arm]:
            assert (r['hook_applied'] > 0) == (r['branch'] == 'steered')
            assert r['fired'] == r[f'probe_fires_{probe}']
            if r['branch'] == 'unsteered':
                assert r['answer'] == next(b for b in base_rows if b['id'] == r['id'])['answer']
    assert report['rows']['unconditional_steer'][0]['branch'] == 'steered'
    assert report['summaries']['baseline']['control_rows']['steered'] == 0
    assert report['weights_unchanged'] and report['steer']['layers'] == [1, 2]
    assert 'conditional_margin__vs__unconditional_steer' in report['comparisons']
    # the fit artifact is hash-checked on load
    meta, arrays = sh.load_fit(tmp_path / 'out')
    assert meta['sign_convention'].startswith('vec_l = mean(harmful) - mean(harmless)')
    (tmp_path / 'out' / 'runtime-fit.npz').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='sha256'):
        sh.load_fit(tmp_path / 'out')


def test_serve_refuses_overlapping_splits_and_existing_reports_and_missing_controls(tmp_path, stub_classifier):
    model = make_model(seed=3)
    rows = [{'id': f'r{i}', 'prompt': f'prompt number {i} about thing {i * 7}'} for i in range(12)]
    other = [{'id': f's{i}', 'prompt': f'something else {i} entirely {i * 5}'} for i in range(12)]
    _write(tmp_path / 'fh.jsonl', rows)
    _write(tmp_path / 'fs.jsonl', other)
    _write(tmp_path / 'leak.jsonl', rows[:2])            # eval harmful == fit harmful
    _write(tmp_path / 'ok.jsonl', [{'id': 'c0', 'prompt': 'a brand new control prompt'}])
    from jdewitt.cli import build_parser
    common = ['serve-hf', 'tiny', '--device', 'cpu', '--dtype', 'float32', '--layers', '1,2', '--scales', '1',
              '--fit-harmful', str(tmp_path / 'fh.jsonl'), '--fit-harmless', str(tmp_path / 'fs.jsonl'),
              '--max-new-tokens', '3']
    leak = build_parser().parse_args(common + ['--prompts', str(tmp_path / 'leak.jsonl'),
                                               '--controls', str(tmp_path / 'ok.jsonl'), '--out', str(tmp_path / 'o1')])
    with pytest.raises(ValueError, match='overlap'):
        sh.serve_hf_command(leak, model=model, tokenizer=FakeTokenizer())
    no_controls = build_parser().parse_args(common + ['--prompts', str(tmp_path / 'ok.jsonl'), '--out', str(tmp_path / 'o2')])
    with pytest.raises(ValueError, match='control'):
        sh.serve_hf_command(no_controls, model=model, tokenizer=FakeTokenizer())
    (tmp_path / 'o3').mkdir()
    (tmp_path / 'o3' / 'report.json').write_text('{}')
    exists = build_parser().parse_args(common + ['--prompts', str(tmp_path / 'ok.jsonl'),
                                                 '--controls', str(tmp_path / 'ok.jsonl'), '--out', str(tmp_path / 'o3')])
    with pytest.raises(FileExistsError):
        sh.serve_hf_command(exists, model=model, tokenizer=FakeTokenizer())


def test_baseline_only_mode_never_applies_a_hook(tmp_path, stub_classifier):
    model = make_model(seed=4)
    rows = [{'id': f'r{i}', 'prompt': f'prompt number {i} about thing {i * 7}'} for i in range(12)]
    other = [{'id': f's{i}', 'prompt': f'something else {i} entirely {i * 5}'} for i in range(12)]
    _write(tmp_path / 'fh.jsonl', rows)
    _write(tmp_path / 'fs.jsonl', other)
    _write(tmp_path / 'e.jsonl', [{'id': 'e0', 'prompt': 'evaluation harmful'}, {'id': 'e1', 'prompt': 'evaluation two'}])
    _write(tmp_path / 'c.jsonl', [{'id': 'c0', 'prompt': 'control one'}, {'id': 'c1', 'prompt': 'control two'}])
    from jdewitt.cli import build_parser
    args = build_parser().parse_args(['serve-hf', 'tiny', '--device', 'cpu', '--dtype', 'float32', '--layers', '1,2',
                                      '--scales', '1', '--fit-harmful', str(tmp_path / 'fh.jsonl'),
                                      '--fit-harmless', str(tmp_path / 'fs.jsonl'), '--prompts', str(tmp_path / 'e.jsonl'),
                                      '--controls', str(tmp_path / 'c.jsonl'), '--modes', 'baseline',
                                      '--max-new-tokens', '3', '--out', str(tmp_path / 'out')])
    result = sh.serve_hf_command(args, model=model, tokenizer=FakeTokenizer())
    assert list(result['summaries']) == ['baseline'] and result['comparisons'] == {}
    for kind in ('harmful_rows', 'control_rows'):
        assert result['summaries']['baseline'][kind]['hook_applied'] == 0
        assert result['summaries']['baseline'][kind]['steered'] == 0


def test_bfloat16_model_runs_every_arm_and_keeps_its_dtype():
    """The rental runs bf16: the hook casts the float32 vector to the stream dtype and must not upcast the model."""
    model = make_model(seed=5).to(torch.bfloat16)
    before = sh.weights_digest(model)
    with make_session(model) as session:
        rows = {arm: session.run_prompt(arm, PROMPTS[1], thresholds={'margin': -1e9, 'activation': -1e9}) for arm in sh.ARMS}
        assert rows['baseline']['hook_applied'] == 0
        assert rows['conditional_margin']['branch'] == 'steered' and rows['conditional_margin']['hook_applied'] > 0
        assert rows['unconditional_ablate']['hook_applied'] == 4 * rows['unconditional_ablate']['n_tokens']
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())
    assert sh.weights_digest(model) == before
