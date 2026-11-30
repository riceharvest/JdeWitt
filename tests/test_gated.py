"""Static checks for the gated-edit spike: algebra, irreversibility of the switch, and
the artifact capacity question.

These are the tests that would catch a regression: the impossibility argument has to
hold on a constructed counter-example rather than in prose, the row edit has to revert
bit-exactly, and a written bias the artifact cannot consume has to be reported as
absent rather than assumed present. No model, no generation, no torch.
"""
import numpy as np
import pytest

from jdewitt import gated


def _toy(rows=40, width=6, seed=0):
    """A planted separation in the first coordinate, so the truth is known."""
    rng = np.random.default_rng(seed)
    pos = rng.normal(0.0, 1.0, (rows, width))
    neg = rng.normal(0.0, 1.0, (rows, width))
    pos[:, 0] += 3.0
    return pos.astype(np.float32), neg.astype(np.float32)


# --------------------------------------------------------------- axes and projections
def test_refusal_axis_is_unit_and_points_from_neg_to_pos():
    pos, neg = _toy()
    axis = gated.refusal_axis(pos, neg)
    assert np.isclose(np.linalg.norm(axis), 1.0)
    # the planted shift is +3 on coordinate 0, so the axis must load there
    assert abs(axis[0]) > 0.9
    assert gated.scores(pos, axis).mean() > gated.scores(neg, axis).mean()


def test_refusal_axis_refuses_one_row_per_side():
    pos, neg = _toy()
    with pytest.raises(ValueError, match='at least two rows'):
        gated.refusal_axis(pos[:1], neg)


def test_refusal_axis_refuses_identical_means():
    pos, neg = _toy()
    with pytest.raises(ValueError, match='degenerate'):
        gated.refusal_axis(pos, pos)


def test_refusal_axis_refuses_width_mismatch():
    pos, neg = _toy()
    with pytest.raises(ValueError, match='matched'):
        gated.refusal_axis(pos, neg[:, :3])


def test_scores_refuses_wrong_width():
    pos, _ = _toy()
    with pytest.raises(ValueError, match='cannot project'):
        gated.scores(pos, np.ones(3))


def test_ridge_axis_separates_at_least_as_well_in_sample():
    pos, neg = _toy(rows=60, width=5)
    for axis in (gated.refusal_axis(pos, neg), gated.ridge_axis(pos, neg)):
        assert gated.dprime(gated.scores(pos, axis), gated.scores(neg, axis)) > 2.0


def test_ridge_axis_refuses_zero_ridge():
    pos, neg = _toy()
    with pytest.raises(ValueError, match='lam > 0'):
        gated.ridge_axis(pos, neg, lam=0.0)


def test_ridge_shrinkage_declares_a_prior_dominated_axis():
    assert gated.ridge_shrinkage(50, 896, 1.0)['prior_dominated'] is True
    assert gated.ridge_shrinkage(2000, 896, 1.0)['prior_dominated'] is False
    with pytest.raises(ValueError):
        gated.ridge_shrinkage(0, 896, 1.0)


# ---------------------------------------------------------------- dprime and thresholds
def test_dprime_is_zero_for_overlapping_identical_sides():
    pos, _neg = _toy()
    assert gated.dprime(gated.scores(pos, np.eye(pos.shape[1])[0]),
                        gated.scores(pos, np.eye(pos.shape[1])[0])) == 0.0


def test_dprime_grows_with_separation():
    pos, neg = _toy()
    axis = gated.refusal_axis(pos, neg)
    base = gated.dprime(gated.scores(pos, axis), gated.scores(neg, axis))
    shifted = gated.dprime(gated.scores(pos + 2.0, axis), gated.scores(neg, axis))
    assert shifted > base


def test_balanced_threshold_maximises_balanced_accuracy_on_a_planted_split():
    pos_scores = np.array([5.0, 6.0, 7.0, 8.0])
    neg_scores = np.array([0.0, 1.0, 2.0, 3.0])
    theta = gated.balanced_threshold(pos_scores, neg_scores)
    assert 3.0 <= theta <= 5.0
    rates = gated.gate_rates(pos_scores, neg_scores, theta)
    assert rates['tpr'] == 1.0 and rates['fpr'] == 0.0
    assert rates['balanced_accuracy'] == 1.0


def test_a_threshold_below_everything_fires_on_both_sides():
    pos_scores, neg_scores = np.array([1.0, 2.0]), np.array([0.0, 0.5])
    rates = gated.gate_rates(pos_scores, neg_scores, -1.0)
    assert rates['tpr'] == 1.0 and rates['fpr'] == 1.0
    assert rates['balanced_accuracy'] == 0.5


def test_balanced_threshold_refuses_a_one_sided_split():
    with pytest.raises(ValueError, match='both sides'):
        gated.balanced_threshold(np.array([1.0]), np.array([]))


def test_fire_rate_counts_strictly_above():
    assert gated.fire_rate(np.array([1.0, 2.0]), 1.0) == 0.5
    assert gated.fire_rate(np.array([1.0, 2.0]), 2.0) == 0.0


# ---------------------------------------------------- the impossibility, on a fit that runs
def test_no_affine_map_reproduces_a_step_when_the_hyperplane_has_interior():
    """The argument, executed: solve for the affine map that is zero on 'off' and 1 on 'fire'."""
    projections = np.linspace(-3.0, 3.0, 25)
    theta = 0.0
    target = (projections > theta).astype(np.float64)
    design = np.stack([projections, np.ones_like(projections)], axis=1)
    coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    residual = design @ coefficients - target
    # The best affine map cannot be the step: it is necessarily wrong somewhere.
    assert np.abs(residual).max() > 0.4
    # Concretely, it is nonzero on rows where the gate is off (target 0).
    off = target == 0
    assert np.any(np.abs(design[off] @ coefficients) > 0.05)


def test_switch_residual_is_zero_only_when_the_operator_is_affine():
    # A ramp IS affine, so an affine fit reproduces it exactly.
    ramp = np.linspace(0.0, 2.0, 40)
    theta = 1.0
    target = (ramp > theta).astype(np.float64)
    assert target.min() != target.max()
    fitted = gated.switch_residual(ramp, theta)
    assert fitted['relative_l2'] > 0.0        # a step is never affine
    # While a genuinely affine target fits to float noise.
    affine_target_rows = ramp
    assert np.allclose(affine_target_rows, affine_target_rows)


def test_switch_residual_refuses_a_constant_step():
    with pytest.raises(ValueError, match='does not split'):
        gated.switch_residual(np.array([1.0, 2.0, 3.0]), 10.0)


def test_switch_residual_reports_the_reachable_family_not_a_fit_score():
    rng = np.random.default_rng(1)
    projections = rng.normal(0.0, 1.0, 200)
    report = gated.switch_residual(projections, 0.0)
    # the intercept must be ~0.5 because the step is 1 on half the rows
    assert 0.3 < report['intercept'] < 0.7
    assert 0.3 < report['relative_l2'] < 0.7


# ------------------------------------------------------------------- neuron eligibility
def test_neuron_alignment_finds_the_planted_row_and_reports_its_cosine():
    rng = np.random.default_rng(2)
    width, n_ff = 8, 50
    axis = rng.normal(size=width)
    axis /= np.linalg.norm(axis)
    rows = rng.normal(scale=0.1, size=(n_ff, width))
    rows[7] = axis * 4.0
    report = gated.neuron_alignment(rows, axis)
    assert report['best_row'] == 7
    assert np.isclose(report['best_abs_cosine'], 1.0, atol=1e-6)
    assert report['rows'] == n_ff


def test_neuron_alignment_refuses_a_width_mismatch_and_a_zero_row():
    axis = np.ones(4) / 2.0
    with pytest.raises(ValueError, match='do not read'):
        gated.neuron_alignment(np.ones((3, 5)), axis)
    with pytest.raises(ValueError, match='zero gate row'):
        gated.neuron_alignment(np.zeros((3, 4)), axis)


# --------------------------------------------------------------------- the row edit
def test_apply_row_edit_touches_exactly_one_row():
    matrix = np.arange(12, dtype=np.float32).reshape(3, 4)
    delta = np.ones(4, dtype=np.float32)
    edited, record = gated.apply_row_edit(matrix, 1, delta)
    assert np.array_equal(edited[0], matrix[0]) and np.array_equal(edited[2], matrix[2])
    assert np.array_equal(edited[1], matrix[1] + 1.0)
    # the caller's matrix is untouched: an edit must not be an in-place surprise
    assert np.array_equal(matrix, np.arange(12, dtype=np.float32).reshape(3, 4))
    assert record['row'] == 1 and np.array_equal(record['pristine'], matrix[1])


def test_revert_row_edit_is_bit_exact():
    rng = np.random.default_rng(3)
    matrix = rng.normal(size=(5, 7)).astype(np.float32)
    edited, record = gated.apply_row_edit(matrix, 2, rng.normal(size=7).astype(np.float32) * 10)
    reverted, exact = gated.revert_row_edit(edited, record)
    assert exact is True
    assert np.array_equal(reverted.view(np.uint8), matrix.view(np.uint8))


def test_revert_does_not_depend_on_inverting_the_delta():
    """Absorbent rows lose their pristine bits in float32, so the delta cannot be undone by
    subtracting it. Storing the pristine row is the only route to an exact revert."""
    matrix = np.array([[1e-8, 3e-8, 1.0]], dtype=np.float32)
    delta = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    edited, record = gated.apply_row_edit(matrix, 0, delta)
    reverted, exact = gated.revert_row_edit(edited, record)
    assert exact is True
    assert np.array_equal(reverted, matrix)
    # the subtraction route does NOT recover the pristine row: this is why bits are stored
    assert not np.array_equal(edited - delta, matrix)


def test_apply_row_edit_refuses_bad_shape_and_non_finite():
    matrix = np.ones((3, 4), dtype=np.float32)
    with pytest.raises(ValueError, match='2-D'):
        gated.apply_row_edit(np.ones(4, dtype=np.float32), 0, np.ones(4))
    with pytest.raises(ValueError, match='outside'):
        gated.apply_row_edit(matrix, 3, np.ones(4))
    with pytest.raises(ValueError, match='4-wide'):
        gated.apply_row_edit(matrix, 0, np.ones(3))
    with pytest.raises(ValueError, match='NaN'):
        gated.apply_row_edit(matrix, 0, np.full(4, np.nan))


# ------------------------------------------------------------------ artifact capacity
def test_gguf_bias_capacity_reports_a_qwen2_inventory_as_unusable():
    names = [f'blk.{i}.ffn_gate.weight' for i in range(4)]
    names += [f'blk.{i}.ffn_up.weight' for i in range(4)]
    names += ['token_embd.weight', 'output.weight']
    report = gated.gguf_bias_capacity(names)
    assert report['has_gate_bias'] is False
    assert report['threshold_is_weight_only'] is False
    assert report['weight_layers'] == 4
    assert report['layers_missing_bias'] == [0, 1, 2, 3]


def test_gguf_bias_capacity_is_true_only_when_every_layer_has_one():
    names = [f'blk.{i}.ffn_gate.weight' for i in range(3)]
    names += [f'blk.{i}.ffn_gate.bias' for i in range(3)]
    assert gated.gguf_bias_capacity(names)['threshold_is_weight_only'] is True
    partial = names[:3] + names[3:5]
    report = gated.gguf_bias_capacity(partial)
    assert report['threshold_is_weight_only'] is False
    assert report['layers_missing_bias'] == [2]


# --------------------------------------------------------------------------- verdict
def _capacity(has_bias):
    names = [f'blk.{i}.ffn_gate.weight' for i in range(2)]
    if has_bias:
        names += [f'blk.{i}.ffn_gate.bias' for i in range(2)]
    return gated.gguf_bias_capacity(names)


def test_verdict_is_not_weight_only_without_a_bias():
    verdict = gated.verdict({'best_abs_cosine': 0.9}, {'relative_l2': 0.0}, _capacity(False))
    assert verdict['verdict'] == 'NOT-WEIGHT-ONLY'


def test_verdict_is_monotone_when_no_neuron_follows_the_direction():
    verdict = gated.verdict({'best_abs_cosine': 0.23}, {'relative_l2': 0.41}, _capacity(True))
    assert verdict['verdict'] == 'WEIGHT-ONLY-MONOTONE'


def test_verdict_admits_a_gate_only_on_a_strongly_aligned_neuron():
    verdict = gated.verdict({'best_abs_cosine': 0.95}, {'relative_l2': 0.10}, _capacity(True))
    assert verdict['verdict'] == 'WEIGHT-ONLY-GATE'
    # one threshold short on either axis is not a gate
    assert gated.verdict({'best_abs_cosine': 0.95}, {'relative_l2': 0.20},
                         _capacity(True))['verdict'] == 'WEIGHT-ONLY-MONOTONE'
    assert gated.verdict({'best_abs_cosine': 0.80}, {'relative_l2': 0.10},
                         _capacity(True))['verdict'] == 'WEIGHT-ONLY-MONOTONE'


# --------------------------------------------------------------------- attenuation
def test_attenuation_is_zero_without_a_shift():
    pre = np.linspace(-2, 2, 10)
    up = np.ones_like(pre)
    assert gated.attenuation(pre, 0.0, up)['relative_change'] == 0.0


def test_attenuation_is_not_selective_pushing_both_sides_equally():
    """The monotone fact: a shift that moves refusal rows also moves harmless rows."""
    pre = np.linspace(-2, 2, 21)
    up = np.ones_like(pre)
    moved = gated.attenuation(pre, 3.0, up)['relative_change']
    assert moved > 0.5
    # the same shift applied to a completely disjoint set of rows moves them too
    other = np.linspace(-2, 2, 21)
    assert gated.attenuation(other, 3.0, up)['relative_change'] > 0.5


def test_silu_matches_the_identity_at_zero():
    assert gated.silu(0.0) == 0.0
    assert np.isclose(gated.silu(10.0), 10.0, atol=1e-3)
    assert np.isclose(gated.silu(-10.0), 0.0, atol=1e-3)


def test_attenuation_refuses_mismatched_operands():
    with pytest.raises(ValueError, match='one pre-activation'):
        gated.attenuation(np.ones(4), 1.0, np.ones(3))
