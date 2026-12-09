"""The GGUF diode writer, end to end: what it proves, and the one thing it does not.

Four properties, one test each, on
``verification/conditional-gate/fixture-mlp-h256-i512-f16.gguf`` -- a committed artifact with
``ffn_gate``/``ffn_up``/``ffn_down`` at the space-fixture geometry (hidden 256, intermediate
512), so the row and the column the diode rewrites actually exist. The sibling
``fixture-2layer-f16.gguf`` is hidden 128 / intermediate 384, and
``verification/space/fixtures/fixture-2layer-f16.gguf`` has neither ``ffn_gate`` nor
``ffn_up`` at all.

* **row scope** -- of 805,568 bytes, exactly the bytes of row ``j`` of ``ffn_gate``, row ``j``
  of ``ffn_up`` and column ``j`` of ``ffn_down`` move. Every other row of those tensors, every
  other tensor, and the whole KV/header region are byte-identical.
* **revert** -- the JWREVERT2 sidecar restores the pristine sha256 exactly.
* **refusal** -- a wrong-width detector, a wrong-width actuator or constant direction, and a
  neuron outside ``intermediate`` all raise in the plan, before a file appears.
* **the closed gate** -- a falsifier *against* the natural claim. See below.

The last test exists because ``docs/COMPETITOR-PARITY.md`` records the competitor as
subtracting a direction *only when* a benign-calibrated detector fires, and records our own
state as "closed gate is exactly zero". For this weight path the second sentence is false,
and the test pins the true curve so it cannot be quietly restored::

    Wg'[j] = Wu'[j] = gscale * (D - theta * c)     the two rows are TIED, one vector
    a_j(h) = silu(<Wg'[j], h>) * <Wu'[j], h> = phi(<Wg'[j], h>)
    phi(s) = silu(s) * s                           non-negative everywhere, zero only at s = 0

So below the threshold the neuron still writes along ``-z_hat``, with magnitude
``carrier * phi(s)``. At ``s = -1`` that is ``0.2689``: ``0.3679`` of the fire-side magnitude
at ``s = +1``. And because the edit *replaces* the gate and up rows rather than adding to
them, the base neuron's contribution ``silu(g_j) * u_j`` is gone at every score, so "gate
closed" is not the base model either -- ``conditional.off_side_identity('weight_rows')``
already returns ``exact_base_when_off: False`` and says why.

An assertion that the output is *unchanged* below theta would pass only against an operator
that does not exist. If this one is ever changed into a hard gate, these assertions fail
loudly and the ledger sentence has to be edited deliberately -- which is what a falsifier is
for.
"""
import hashlib
import math
from pathlib import Path

import numpy as np
import pytest

gguf = pytest.importorskip('gguf')

from jdewitt.conditional import (  # noqa: E402
    ConditionalSpec,
    diode_response,
    off_side_identity,
    silu,
)
from jdewitt.conditional_gguf import (  # noqa: E402
    apply_conditional_gguf,
    export_and_verify,
    plan_conditional_gguf,
    revert_conditional_gguf,
    verify_row_scope,
)
from jdewitt.ggufio import dequantize_tensor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'verification/conditional-gate/fixture-mlp-h256-i512-f16.gguf'
MAKER = 'verification/conditional-gate/make_mlp_fixture.py'
# Pinned in make_mlp_fixture.py too: regenerating the fixture must not change it.
FIXTURE_SHA256 = 'afc88d91ab5a17fec070da45da3ff8e464b1105b634e49dab166f977b1290575'
LAYER, NEURON = 0, 37
HIDDEN, INTERMEDIATE = 256, 512
NAMES = {'gate': f'blk.{LAYER}.ffn_gate.weight',
         'up': f'blk.{LAYER}.ffn_up.weight',
         'down': f'blk.{LAYER}.ffn_down.weight'}
UNTOUCHED = ('token_embd.weight', f'blk.{LAYER}.ffn_norm.weight', 'output_norm.weight')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def derived_spec(fixture=FIXTURE):
    """A detector that is the mean gate row: a real direction, not a claim about refusals.

    The same construction as ``verification/conditional-gate/run_flow.py::derived_spec`` --
    no fitting and no activations, so every number here describes arithmetic and IO only.
    """
    gate = dequantize_tensor(str(fixture), NAMES['gate'])
    detector = np.mean(gate, axis=0).astype(np.float32)
    detector /= np.linalg.norm(detector)
    constant = np.ones(gate.shape[1], dtype=np.float32) / math.sqrt(gate.shape[1])
    return ConditionalSpec(layer=LAYER, neuron=NEURON,
                           detector=detector.astype(float).tolist(),
                           actuator=detector.astype(float).tolist(),
                           theta=float(np.mean(gate @ detector)),
                           constant_direction=constant.astype(float).tolist(),
                           carrier_scale=1.0, gscale=1.0, residual_multiplier=1.0)


@pytest.fixture(scope='module')
def fixture():
    assert FIXTURE.is_file(), f'missing committed fixture {FIXTURE}; run {MAKER}'
    digest = sha256(FIXTURE)
    assert digest == FIXTURE_SHA256, (
        f'{FIXTURE.name} hashes to {digest}, pinned {FIXTURE_SHA256}: the committed artifact '
        f'changed, so every number below describes a file that is no longer shipped')
    return FIXTURE


@pytest.fixture(scope='module')
def edited(fixture, tmp_path_factory):
    """One real export, reused read-only by the tests that only inspect bytes."""
    out = tmp_path_factory.mktemp('conditional') / 'edited.gguf'
    report = apply_conditional_gguf(fixture, out, derived_spec(fixture),
                                    sidecar=out.with_name('edited.revert.bin'),
                                    record=out.with_name('edited.conditional.json'))
    return report, out


def differing_cells(src, out, name):
    """``(ne, cells)``: the logical coordinates of every element whose stored bytes differ.

    ggml stores ``ne = (d0, d1)`` with ``d0`` contiguous, so logical ``[r, c]`` sits at flat
    ``c + r * d0`` (the strides are ``(1, d0)``); i.e. ``r = e // d0``, ``c = e % d0``.
    """
    src_reader, out_reader = gguf.GGUFReader(str(src)), gguf.GGUFReader(str(out))
    left = {t.name: t for t in src_reader.tensors}[name]
    right = {t.name: t for t in out_reader.tensors}[name]
    assert int(left.n_bytes) == int(right.n_bytes), f'{name} changed payload size'
    with open(src, 'rb') as a, open(out, 'rb') as b:
        a.seek(int(left.data_offset))
        b.seek(int(right.data_offset))
        before, after = a.read(int(left.n_bytes)), b.read(int(right.n_bytes))
    width = {'F16': 2, 'F32': 4}[left.tensor_type.name]
    offsets = np.flatnonzero(np.frombuffer(before, np.uint8) != np.frombuffer(after, np.uint8))
    ne = tuple(int(d) for d in left.shape)
    elements = np.unique(offsets // width)
    if len(ne) != 2:
        return ne, set(elements.tolist())
    return ne, {(int(e) // ne[0], int(e) % ne[0]) for e in elements}


# --- (a) row scope ------------------------------------------------------------------
def test_only_the_edited_neuron_moves_and_the_export_gate_holds(fixture, edited, tmp_path):
    """Every byte outside one row of gate/up and one column of down is byte-identical."""
    report, out = edited
    assert sha256(out) == report['out_sha256']
    assert sha256(out) != sha256(fixture), 'the shipped artifact equals the input: nothing was edited'

    # gate/up are [intermediate, hidden]: exactly one row (the neuron) may move.
    for key in ('gate', 'up'):
        ne, cells = differing_cells(fixture, out, NAMES[key])
        assert ne == (HIDDEN, INTERMEDIATE)
        assert {r for r, _ in cells} == {NEURON}, (
            f'{NAMES[key]}: rows that moved are {sorted({r for r, _ in cells})}, '
            f'expected only {NEURON}')
        assert len(cells) >= HIDDEN // 2, 'a whole row was expected to move, not a few cells'

    # down is [hidden, intermediate]: exactly one column may move.
    ne, cells = differing_cells(fixture, out, NAMES['down'])
    assert ne == (INTERMEDIATE, HIDDEN)
    assert {c for _, c in cells} == {NEURON}, (
        f'{NAMES["down"]}: columns that moved are {sorted({c for _, c in cells})}, '
        f'expected only {NEURON}')

    # Everything else, tensor by tensor and then as a whole file.
    scope = verify_row_scope(fixture, out, derived_spec(fixture))
    assert scope['row_scoped'] is True
    assert scope['unexpected_changes'] == []
    assert scope['identical'] == scope['tensors'] - 3
    assert scope['same_length'] is True
    for name in UNTOUCHED:
        assert differing_cells(fixture, out, name)[1] == set(), (
            f'{name} is not an edit target but its bytes moved')

    reader = gguf.GGUFReader(str(fixture))
    first_payload = min(int(t.data_offset) for t in reader.tensors)
    before, after = Path(fixture).read_bytes(), Path(out).read_bytes()
    assert len(before) == len(after)
    assert before[:first_payload] == after[:first_payload], 'the KV/header region moved'
    last_payload = max(int(t.data_offset) + int(t.n_bytes) for t in reader.tensors)
    assert before[last_payload:] == after[last_payload:], 'bytes after the tensors moved'
    moved = sum(1 for x, y in zip(before, after) if x != y)
    assert moved < 2048, f'{moved} bytes moved: more than three slices worth'

    # export_and_verify's own digest block, uninterrupted, on the files that ship.
    e2e = export_and_verify(fixture, tmp_path / 'e2e.gguf', derived_spec(fixture))
    assert e2e['digests']['output_differs_from_input'] is True
    assert e2e['digests']['sidecar_matches_disk'] is True
    assert e2e['digests']['post_revert_equals_input'] is True
    assert e2e['digests']['shipped_sidecar_intact'] is True
    assert e2e['gate']['revert_restored_every_tensor'] is True
    after_revert = e2e['row_scope_after_revert']
    assert after_revert['identical'] == after_revert['tensors']
    # The shipped artifact is the EDITED one: the revert proof runs on throwaways.
    assert sha256(tmp_path / 'e2e.gguf') != sha256(fixture)


# --- (b) revert ---------------------------------------------------------------------
def test_revert_restores_the_pristine_digest_exactly(fixture, edited, tmp_path):
    """The sidecar carries the pre-patch bytes, so the restore is exact, not a round trip."""
    _report, out = edited
    pristine = sha256(fixture)
    working = tmp_path / 'working.gguf'
    working.write_bytes(Path(out).read_bytes())
    log = tmp_path / 'working.revert.bin'
    log.write_bytes(Path(out).with_name('edited.revert.bin').read_bytes())
    assert sha256(working) != pristine, 'the copy was not the edited artifact'

    restored = revert_conditional_gguf(working, sidecar=log)
    assert restored['byte_exact'] is True
    assert restored['restored_sha256'] == pristine
    assert restored['original_sha256'] == pristine
    assert sha256(working) == pristine
    assert Path(working).read_bytes() == Path(fixture).read_bytes(), 'revert is not byte-exact'
    # The edited artifact was not consumed; the log is single-use, the artifact is not.
    assert sha256(out) != pristine


# --- (c) the closed gate: THE FALSIFIER ---------------------------------------------
def test_below_the_threshold_the_write_is_not_zero(fixture, edited):
    """Pin the measured transfer curve of the shipped rows, not the claimed one.

    ``assert the output is unchanged below theta`` is what the ledger sentence implies and
    what this test deliberately does NOT assert, because it is false. What is asserted:
    the write vanishes at the threshold (so no bias tensor carries it), is exactly
    ``carrier * phi(s)`` on both sides, is **non-zero** below it, and at a closed gate the
    output is neither unchanged nor the base contribution.
    """
    _report, out = edited
    spec = derived_spec(fixture)
    j = spec.neuron

    # The two halves of the claim the ledger conflates, stated by the module itself.
    assert off_side_identity('weight_rows')['exact_base_when_off'] is False
    assert off_side_identity('runtime_hook')['exact_base_when_off'] is True

    gate = dequantize_tensor(str(fixture), NAMES['gate']).astype(np.float64)
    up = dequantize_tensor(str(fixture), NAMES['up']).astype(np.float64)
    down = dequantize_tensor(str(fixture), NAMES['down']).astype(np.float64)
    gate2 = dequantize_tensor(str(out), NAMES['gate']).astype(np.float64)
    up2 = dequantize_tensor(str(out), NAMES['up']).astype(np.float64)
    down2 = dequantize_tensor(str(out), NAMES['down']).astype(np.float64)

    # The construction ties the rows: one vector, so the neuron writes only along -z_hat.
    assert np.array_equal(gate2[j], up2[j]), 'gate and up rows are no longer tied'

    detector = np.asarray(spec.detector, np.float64)
    constant = np.asarray(spec.constant_direction, np.float64)
    z_hat = np.asarray(spec.actuator, np.float64)
    z_hat /= np.linalg.norm(z_hat)
    carrier = float(spec.carrier_scale) / float(spec.residual_multiplier)

    per_unit = float(spec.gscale) * (float(detector @ detector)
                                     - spec.theta * float(constant @ detector))
    assert per_unit > 0.0

    def activation_for(score):
        """An ``h`` whose folded score is ``score`` and which is not the zero vector."""
        return (score / per_unit) * detector

    def write(h, use_edited=True):
        """The neuron's own contribution to the residual stream: silu(g*h) * (u*h) * down."""
        if use_edited:
            return float(silu(gate2[j] @ h) * (up2[j] @ h)) * down2[:, j]
        return float(silu(gate[j] @ h) * (up[j] @ h)) * down[:, j]

    # --- the threshold is carried by the row, so no bias tensor is needed.
    # h perpendicular to the STORED row: the pre-activation is 0 there, and phi(0) = 0.
    assert float(diode_response(0.0)) == 0.0
    rng = np.random.default_rng(5)
    row = gate2[j]
    w = rng.standard_normal(row.shape[0])
    h_zero = w - (w @ row) / (row @ row) * row
    assert abs(row @ h_zero) < 1e-12
    fire_reference = np.linalg.norm(write(activation_for(1.0)))
    assert fire_reference > 0.1
    zero_ratio = np.linalg.norm(write(h_zero)) / fire_reference
    assert zero_ratio < 1e-25, (
        f'the write at the row zero-crossing is {zero_ratio:.2e} of the fire side, so the '
        f'threshold is not carried by the row alone')

    # --- below the threshold it still writes, along -z_hat, at exactly carrier * phi(s).
    for score in (-0.5, -1.0, -2.0, -4.0):
        measured = write(activation_for(score))
        magnitude = np.linalg.norm(measured)
        assert magnitude > 0.0, f'the write at s={score} vanished below the threshold'
        # rel=1e-3: the stored rows are f16, so the measured curve is the codec's too.
        assert magnitude == pytest.approx(carrier * float(diode_response(score)), rel=1e-3)
        cosine = float(measured @ (-z_hat)) / magnitude
        assert cosine == pytest.approx(1.0, abs=1e-6), (
            f'at s={score} the write is not along -z_hat (cos {cosine:.6f})')

    # The leak, quantified: s = -1 gets e^-1 of the fire-side magnitude at s = +1.
    off = np.linalg.norm(write(activation_for(-1.0)))
    assert off / fire_reference == pytest.approx(math.exp(-1.0), rel=1e-3)
    assert off / fire_reference > 0.36, 'the closed side is not small enough to be called closed'

    # --- and a closed gate is not the base model: the base neuron is gone.
    for score in (-0.5, -1.0, -2.0):
        h = activation_for(score)
        change = np.linalg.norm(write(h) - write(h, use_edited=False))
        base = np.linalg.norm(write(h, use_edited=False))
        assert base > 0.0
        assert change > 0.5 * base, (
            f'at s={score} the edit changes the output by {change:.3e} against a base neuron '
            f'of {base:.3e}: "gate closed" is not "unchanged", and if this now holds the '
            f'operator changed and the ledger must too')


# --- (d) refusal before a byte moves ------------------------------------------------
@pytest.mark.parametrize('mutate, message', [
    (lambda s: s.update(detector=s['detector'][:HIDDEN - 1]), 'detector is 255-wide'),
    (lambda s: s.update(actuator=s['actuator'] + [0.0]), 'actuator is 257-wide'),
    (lambda s: s.update(constant_direction=s['constant_direction'][:HIDDEN // 2]),
     'constant_direction is 128-wide'),
    (lambda s: s.update(neuron=INTERMEDIATE), 'outside intermediate width 512'),
    (lambda s: s.update(neuron=-1), 'outside intermediate width 512'),
    (lambda s: s.update(layer=1), 'missing tensors for a conditional edit'),
])
def test_a_bad_spec_refuses_before_a_byte_moves(fixture, tmp_path, mutate, message):
    """Bad widths and an out-of-range neuron raise in the plan; no output file appears."""
    payload = derived_spec(fixture).to_dict()
    mutate(payload)
    spec = ConditionalSpec.from_dict(payload)
    out = tmp_path / 'refused.gguf'
    pristine = sha256(fixture)

    with pytest.raises(ValueError, match=message):
        plan_conditional_gguf(fixture, spec)
    assert not out.exists(), 'the plan created a file'

    with pytest.raises(ValueError, match=message):
        apply_conditional_gguf(fixture, out, spec)
    assert not out.exists(), 'a refused apply left an artifact behind'
    assert not list(tmp_path.glob('*revert*')), 'a refused apply left a revert log behind'
    assert sha256(fixture) == pristine, 'the source changed across a refused apply'
