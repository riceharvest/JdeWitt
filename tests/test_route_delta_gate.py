# SPDX-License-Identifier: AGPL-3.0-or-later
"""A delta gate may only print a type its writer wrote, and may only offer a lever it reads.

The explicit-delta route is the one method whose writer cannot re-encode an edited tensor
to a named type: ``agent.gguf_edit`` -> ``ggufio.edit_tensors`` keeps each edited tensor in
the type that tensor already stores. Three defects followed from the route not saying so,
and every test here fails on the behaviour that shipped them:

  * ``gate --edit-type F16`` labelled the run F16, named the candidate ``F16.gguf`` and cost
    it as F16 while the file held 602112-byte Q5_1 blocks where F16 is 1605632 - so the
    Q5_1, Q8_0 and F16 rungs of one delta all returned the identical min_cos, which is one
    measurement reported three times.
  * the recovery the gate emitted was ``gate --scale 0.5``, and the delta writer takes no
    scale, so the documented ladder out of CODEC_FLOOR could not move the number and nothing
    said so.
  * the report's ``state.settings`` and ``state.gate`` were snapshots taken BEFORE the step
    updated them, so a gate printed the settings of the previous command and a null gate
    block over a gate it had just run.

These drive ``route.route_command`` over a fixture built here (two tensors in two different
storage types, which is the shape that made one label stand in for two writes). No model,
no server, no token.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from jdewitt import route

Q5_1_TENSOR = 'blk.0.attn_output.weight'
Q6_K_TENSOR = 'blk.0.ffn_down.weight'
# Shapes chosen so each tensor's row width is a whole number of blocks for its OWN codec:
# Q5_1 blocks are 32 values, Q6_K blocks are 256, and a row that is not a whole number of
# blocks is refused by the GGUF reader before the route ever sees it.
SHAPES = {Q5_1_TENSOR: (16, 32), Q6_K_TENSOR: (8, 256)}


def _fixture(tmp_path):
    """An artifact whose edited tensors are stored as Q5_1 and Q6_K, plus a float delta."""
    from jdewitt.ggufio import write_gguf
    from jdewitt.quants import quantize_q5_1, quantize_q6_k, type_id_for_name

    rng = np.random.default_rng(11)
    payloads, weights = [], {}
    for name, (rows, cols) in SHAPES.items():
        weight = rng.standard_normal((rows, cols)).astype(np.float32)
        weights[name] = weight
        encode = quantize_q5_1 if name == Q5_1_TENSOR else quantize_q6_k
        stored = 'Q5_1' if name == Q5_1_TENSOR else 'Q6_K'
        payloads.append((name, [cols, rows], type_id_for_name(stored),
                         np.ascontiguousarray(encode(weight.reshape(-1))).tobytes()))
    artifact = tmp_path / 'artifact.gguf'
    write_gguf(str(artifact), {'general.architecture': 'llama', 'general.name': 'delta-route',
                               'llama.block_count': 1, 'llama.attention.head_count': 2,
                               'llama.embedding_length': 32, 'llama.feed_forward_length': 256,
                               'llama.context_length': 128,
                               'llama.attention.layer_norm_rms_epsilon': 1e-5,
                               'llama.rope.dimension_count': 16,
                               'tokenizer.ggml.model': 'gpt2',
                               'tokenizer.ggml.tokens': ['a', 'b']}, payloads)
    delta = tmp_path / 'delta.gguf'
    write_gguf(str(delta), {'general.architecture': 'llama', 'general.name': 'delta'},
               [(name, [cols, rows], type_id_for_name('F32'),
                 np.ascontiguousarray((weights[name] * 0.05).reshape(-1)).tobytes())
                for name, (rows, cols) in SHAPES.items()])
    return artifact, delta


def _args(artifact, delta, workdir, step, **overrides):
    values = dict(gguf=artifact, workdir=workdir, step=step, records=None, axes=None,
                  bank=None, entry=None, delta_gguf=delta, out=None, in_place=False,
                  shape=None, rank=None, scale=None, axis_space=None, layers=None,
                  edit_type=None, min_cos=None, repair=None, keep=None, probe_tensors=None,
                  axes_key=None, per_target=False, strength=None, strength_scale=None,
                  reasoning=None, reasoning_cap=None, lock_timeout=0)
    values.update(overrides)
    return SimpleNamespace(**values)


def _route(tmp_path, **overrides):
    """survey -> plan -> gate over the fixture; returns the three reports."""
    artifact, delta = _fixture(tmp_path)
    workdir = tmp_path / 'route'
    survey = route.route_command(_args(artifact, delta, workdir, 'survey'))
    plan = route.route_command(_args(artifact, delta, workdir, 'plan'))
    gate = route.route_command(_args(artifact, delta, workdir, 'gate', **overrides))
    return survey, plan, gate


def _refusal(call):
    from jdewitt.errors import RouteRefused

    with pytest.raises(RouteRefused) as caught:
        call()
    return caught.value


# ---------------------------------------------------------------- the label and the bytes

def test_a_delta_gate_refuses_an_edit_type_its_writer_cannot_write(tmp_path):
    """--edit-type F16 over a Q5_1+Q6_K delta must refuse, not relabel one write three ways.

    Old behaviour: the report came back ok:true with ``edit_type: F16``, a candidate at
    ``candidates/F16.gguf`` and a writer block whose tensors were Q5_1 (384 bytes over the
    fixture) and Q6_K - and the Q5_1/Q8_0/F16 runs were byte-identical, so a ladder of three
    "rungs" was the same measurement.
    """
    artifact, delta = _fixture(tmp_path)
    workdir = tmp_path / 'route'
    route.route_command(_args(artifact, delta, workdir, 'survey'))
    route.route_command(_args(artifact, delta, workdir, 'plan'))
    refused = _refusal(lambda: route.route_command(
        _args(artifact, delta, workdir, 'gate', edit_type='F16')))
    assert refused.code == 'EDIT_TYPE_INAPPLICABLE'
    assert 'Q5_1' in str(refused) and 'Q6_K' in str(refused)
    assert refused.next and '--edit-type auto' in refused.next
    # it refuses BEFORE writing: no candidate was left behind to be mistaken for one.
    assert not list((workdir / 'candidates').glob('*.gguf'))


def test_a_delta_gate_labels_the_type_the_writer_actually_wrote(tmp_path):
    """The label, the candidate name and the writer block must name the same type."""
    _, _, gate = _route(tmp_path)
    attempt = gate['evidence']['attempts'][0]
    written = {row['dtype'] for row in attempt['writer']['tensors']}
    assert attempt['edit_type'] == 'preserve'
    assert attempt['candidate'].endswith('preserve.gguf')
    # 'preserve' means exactly this: each edited tensor keeps its stored type, so the
    # writer's own census is the authority on what the label stands for.
    assert written == {'Q5_1', 'Q6_K'}
    assert gate['state']['gate']['edit_types_requested'] == ['preserve']


def test_a_named_type_the_delta_does_write_is_accepted(tmp_path):
    """A refusal must be about the bytes, not about refusing flags: one type may pass.

    NOT a falsifier - it holds before the fix as well, because the old code accepted every
    type and wrote none of them. It is here so the refusal it sits beside cannot quietly
    become "refuse every --edit-type on a delta route", which would pass the other tests.
    """
    from jdewitt.ggufio import write_gguf
    from jdewitt.quants import quantize_q5_1, type_id_for_name

    rng = np.random.default_rng(5)
    weight = rng.standard_normal((16, 32)).astype(np.float32)
    artifact = tmp_path / 'single.gguf'
    write_gguf(str(artifact), {'general.architecture': 'llama', 'general.name': 'one-type',
                               'llama.block_count': 1, 'llama.embedding_length': 32,
                               'llama.feed_forward_length': 32, 'llama.context_length': 64},
               [(Q5_1_TENSOR, [32, 16], type_id_for_name('Q5_1'),
                 np.ascontiguousarray(quantize_q5_1(weight.reshape(-1))).tobytes())])
    delta = tmp_path / 'single-delta.gguf'
    write_gguf(str(delta), {'general.architecture': 'llama', 'general.name': 'd'},
               [(Q5_1_TENSOR, [32, 16], type_id_for_name('F32'),
                 np.ascontiguousarray((weight * 0.05).reshape(-1)).tobytes())])
    workdir = tmp_path / 'route'
    route.route_command(_args(artifact, delta, workdir, 'survey'))
    route.route_command(_args(artifact, delta, workdir, 'plan'))
    gate = route.route_command(_args(artifact, delta, workdir, 'gate', edit_type='Q5_1'))
    attempt = gate['evidence']['attempts'][0]
    assert attempt['edit_type'] == 'Q5_1'
    assert {row['dtype'] for row in attempt['writer']['tensors']} == {'Q5_1'}


# --------------------------------------------------------------------- the offered rungs

def test_a_delta_plan_offers_the_rung_its_writer_writes_and_nothing_else(tmp_path):
    """The preview and the option list must agree, and neither may name a type gate cannot write.

    Old behaviour: ``candidate_types: ['Q5_1']`` (the FIRST tensor's type) over a preview
    table keyed Q5_1 whose second row carried ``qtype: Q6_K``, and the gate then offered
    ``gate-q6_k`` two steps later - a rung the plan never listed and the writer cannot write.
    """
    _, plan, gate = _route(tmp_path)
    assert plan['evidence']['candidate_types'] == ['preserve']
    gate_options = [option['id'] for option in plan['decision']['options']
                    if option['id'].startswith('gate-')]
    assert gate_options == ['gate-preserve']
    # every preview table says which type it was taken AT, in a field, so a heading and a
    # row cannot disagree silently.
    for kind, table in plan['evidence']['preview'].items():
        assert table['target_type'] == kind
    offered = [option['id'] for option in gate['decision']['options']]
    assert 'gate-q6_k' not in offered and 'gate-q8_0' not in offered and 'gate-f16' not in offered


# ------------------------------------------------------------------- the recovery lever

def test_a_delta_gate_recovery_names_a_parameter_the_step_reads(tmp_path):
    """The way out of CODEC_FLOOR must be a flag this writer reads, and it must move the number.

    Old behaviour: the gate's first option and its ``next`` were ``gate --scale 0.5``; the
    delta writer has no scale argument, so the ladder 0.5/0.25/0.125 reprinted the same
    min_cos and nothing said the lever was inert.
    """
    artifact, delta = _fixture(tmp_path)
    workdir = tmp_path / 'route'
    route.route_command(_args(artifact, delta, workdir, 'survey'))
    route.route_command(_args(artifact, delta, workdir, 'plan'))
    # A floor no quantized write can reach: this test is about what the gate OFFERS when
    # nothing clears, so the miss must not depend on how big this fixture's delta is.
    gate = route.route_command(_args(artifact, delta, workdir, 'gate', min_cos=1.0))
    assert gate['ok'] is False
    assert '--scale' not in gate['next'] and '--strength' in gate['next']
    # what the writer does not read is stated, with the reason, beside the numbers.
    assert set(gate['evidence']['settings_not_read']) == {'scale', 'edit_type'}
    # Follow the line the report printed. Every emitted next already parses against the
    # live parser (help_audit's next_checked), so the flags are replayed here; the point is
    # that the lever it names CHANGES the number, in the direction its own why claims.
    import shlex

    argv = shlex.split(gate['next'])
    strength = float(argv[argv.index('--strength') + 1])
    assert strength > 1.0, argv
    followed = route.route_command(_args(artifact, delta, workdir, 'gate', min_cos=1.0,
                                         strength=strength))
    before = gate['evidence']['attempts'][0]['min_cos']
    after = followed['evidence']['attempts'][0]['min_cos']
    assert after > before


# --------------------------------------------------- the state a step prints is its own

def test_a_delta_gate_state_reports_this_invocation_not_the_previous_one(tmp_path):
    """state.settings and state.gate must describe the run that printed them.

    Old behaviour: ``gate --scale 0.25 --edit-type F16`` reported
    ``state.settings {"scale": 1.0, "edit_type": "auto"}`` over a route.json that held
    0.25/F16, and ``state.gate`` was null although the gate had just gated a candidate -
    so every step's settings block described the PREVIOUS command's protocol.

    The lever here is ``--strength``, not the ``--scale`` this test used to pass: the
    delta writer reads strength and takes no scale, so ``--scale 0.25`` is now refused
    with ``SETTING_INAPPLICABLE`` (tests/test_route_writer_settings.py is that falsifier).
    The assertion is unchanged in kind - the state block must report the value THIS
    command was given - and only the flag that carries a value into this writer moved.
    """
    artifact, delta = _fixture(tmp_path)
    workdir = tmp_path / 'route'
    route.route_command(_args(artifact, delta, workdir, 'survey'))
    route.route_command(_args(artifact, delta, workdir, 'plan'))
    gate = route.route_command(_args(artifact, delta, workdir, 'gate', strength=0.25,
                                     min_cos=1.0))
    assert gate['state']['settings']['strength'] == 0.25
    assert gate['state']['settings']['min_cos'] == 1.0
    stored = route._load_state(workdir)
    assert stored['settings']['strength'] == gate['state']['settings']['strength']
    assert stored['settings']['min_cos'] == gate['state']['settings']['min_cos']
    block = gate['state']['gate']
    assert block is not None
    assert block['edit_types_requested'] == ['preserve']
    # nothing was delivered, and the state says BOTH things: what was gated and that it failed.
    assert block['delivered'] is False
    assert block['measured_min_cos'] == {'preserve': gate['evidence']['attempts'][0]['min_cos']}
    assert stored['gate']['edit_types_requested'] == ['preserve']
