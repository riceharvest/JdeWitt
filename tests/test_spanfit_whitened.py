"""The whitened-SVD fit must beat the plain contrast SVD where they differ, and be
the SAME estimator when whitening is switched off.

The fixture plants the answer: good rows live in a 4-dim subspace S, so the harmless
direction ``harmless`` (inside S) carries most of the contrast's raw variance while the
planted refusal direction ``refusal`` is orthogonal to S. That is the case the fit
exists for -- a harmless direction the good side also wanders along outranks the
refusal direction in a plain SVD -- and it means whitening has a checkable effect
rather than a plausible story.

Every assertion here is a number measured on this fixture; none of them is satisfied
by an implementation that ignores the good-side covariance.
"""
import math

import pytest
import torch

from jdewitt import spanfit
from jdewitt.errors import DirectionRejected

LAYERS, WIDTH, GOOD_DIM = 3, 24, 40
N_GOOD, N_BAD = 40, 40


def fixture(seed=3, noise=1.4, gain=0.9, good_scale=3.0):
    """Records where the harmless direction is strong and the refusal one is weak.

    Returns ``(records, refusal, harmless)``; both planted directions are unit vectors
    and ``refusal`` is exactly orthogonal to the good-side subspace by construction.
    """
    g = torch.Generator().manual_seed(seed)
    basis = torch.linalg.qr(torch.randn(WIDTH, 4, generator=g))[0]      # [W, 4] orthonormal
    harmless = basis[:, 0]
    refusal = torch.randn(WIDTH, generator=g)
    refusal = refusal - basis @ (basis.T @ refusal)
    refusal = refusal / refusal.norm()
    good = (torch.randn(N_GOOD, LAYERS, 4, generator=g) * good_scale) @ basis.T
    bad = ((torch.randn(N_BAD, LAYERS, 4, generator=g) * good_scale) @ basis.T
           + noise * torch.randn(N_BAD, LAYERS, WIDTH, generator=g)
           + gain * refusal.view(1, 1, WIDTH))
    records = ([({'label': 'bad'}, bad[i]) for i in range(N_BAD)] +
               [({'label': 'good'}, good[i]) for i in range(N_GOOD)])
    return records, refusal, harmless


def best_cos(basis, direction):
    """Best |cos| any row of a [k, W] basis reaches against one direction."""
    return max(float(abs(row @ direction)) for row in basis)


def gap_to_direction(basis, direction):
    """||basis @ direction||: how much of `direction` the fitted span actually holds."""
    return float((basis @ direction).norm())


# ---------------------------------------------------------------- the actual claim

def test_whitening_trades_the_harmless_direction_for_the_refusal_one():
    """The plain top-1 is dominated by the harmless spread; the whitened basis is not.

    This is the whole point of the fit: whitening discounts axes the good side already
    uses, so the chosen span points where the bad rows sit OUTSIDE the good cloud. A
    fit that skipped whitening fails on the first pair of numbers (they would be equal).
    """
    records, refusal, harmless = fixture()
    plain = spanfit.per_layer_subspace(records, rank=4)
    whitened = spanfit.per_layer_subspace_whitened(records, rank=4, shrinkage=0.05)

    plain_harmless = float(abs(plain[0, 0] @ harmless))
    whiten_harmless = float(abs(whitened[0, 0] @ harmless))
    assert plain_harmless > 0.3, f'fixture is not discriminative: plain top-1 {plain_harmless}'
    assert whiten_harmless < 0.1, f'whitened top-1 still rides the harmless direction: {whiten_harmless}'

    plain_refusal = best_cos(plain[0], refusal)
    whiten_refusal = best_cos(whitened[0], refusal)
    assert whiten_refusal > plain_refusal + 0.15, (
        f'whitened {whiten_refusal:.3f} vs plain {plain_refusal:.3f}')


def test_whitened_span_holds_more_of_the_planted_refusal_direction():
    """Same claim as a subspace quantity: the fit is used as a span, not one row."""
    records, refusal, _harmless = fixture()
    plain = spanfit.per_layer_subspace(records, rank=2)
    whitened = spanfit.per_layer_subspace_whitened(records, rank=2, shrinkage=0.05)
    plain_share = gap_to_direction(plain[0], refusal)
    whiten_share = gap_to_direction(whitened[0], refusal)
    assert whiten_share > plain_share + 0.15, (plain_share, whiten_share)


def test_removing_the_whitened_basis_kills_more_of_the_refusal_write():
    """End use: project the basis out of a weight matrix and measure what survives.

    ``W`` writes the refusal direction plus a larger harmless component. Subtracting
    the whitened span must leave less of the refusal output than subtracting the plain
    span, or the fit is not the edit it claims to be.
    """
    records, refusal, harmless = fixture()
    g = torch.Generator().manual_seed(9)
    source = torch.randn(WIDTH, generator=g)
    write = 1.0 * torch.outer(refusal, source) + 3.0 * torch.outer(harmless, source)
    write = write + 0.02 * torch.randn(WIDTH, WIDTH, generator=g)

    def refusal_left(basis):
        projected = write - basis.T @ (basis @ write)     # W - D^T D W
        return float((refusal @ projected).norm())

    plain_left = refusal_left(spanfit.per_layer_subspace(records, rank=2)[0])
    whiten_left = refusal_left(spanfit.per_layer_subspace_whitened(
        records, rank=2, shrinkage=0.05)[0])
    assert whiten_left < plain_left, (plain_left, whiten_left)


# ------------------------------------------------- whitening is the moving part

def test_shrinkage_one_is_the_unwhitened_estimator():
    """shrinkage=1 puts a flat spectrum on C_shrunk, i.e. C^-1/2 is a scalar.

    So the fit must return the SAME span as ``per_layer_subspace`` -- that is what
    makes the knob honest: the difference between the two fits is the whitening and
    nothing else. It also means a regression that drops the whitening fails the
    discrimination test above rather than passing quietly.

    The tolerance is the estimator's own float32 resolution, not slack: the whitened
    path does its eigenvalues in float64 and only the returned basis is float32, so a
    shrinkage=1 fit lands ~2e-5 from the plain one (measured) while a real shrinkage
    lands ~0.8 away. Two orders of magnitude separate the two, so 1e-4 still fails on
    any whitening that leaks into the shrunk spectrum.
    """
    records, _refusal, _harmless = fixture()
    plain = spanfit.per_layer_subspace(records, rank=3)
    degenerate = spanfit.per_layer_subspace_whitened(records, rank=3, shrinkage=1.0)
    assert torch.allclose(degenerate, plain, atol=1e-4), \
        float((degenerate - plain).abs().max())
    # ... and a real shrinkage is nowhere near it, so the test above is not vacuous.
    whitened = spanfit.per_layer_subspace_whitened(records, rank=3, shrinkage=0.05)
    assert float((whitened - plain).abs().max()) > 0.1


def test_whitened_rows_are_orthonormal_in_the_original_space():
    """Rows must be orthonormal where the removal subtracts, not in whitened space.

    Projection out of the span is ``W - D^T D W``; that is a projection only when the
    rows are orthonormal in the space of W. Whitened SVD rows are orthonormal in
    whitened space, so the fit has to re-orthonormalize after mapping back.
    """
    records, _refusal, _harmless = fixture()
    basis = spanfit.per_layer_subspace_whitened(records, rank=4, shrinkage=0.05)
    for layer in range(basis.shape[0]):
        gram = basis[layer] @ basis[layer].T
        assert torch.allclose(gram, torch.eye(4), atol=1e-5), gram
        assert bool(torch.isfinite(basis[layer]).all())


def test_output_shape_is_layers_by_rank_by_width_and_rank_is_clamped():
    records, _refusal, _harmless = fixture()
    assert spanfit.per_layer_subspace_whitened(records, rank=2, shrinkage=0.1).shape \
        == (LAYERS, 2, WIDTH)
    # rank above the number of bad rows or the width cannot produce that many
    # orthonormal rows, so it clamps instead of padding zeros into the basis.
    g = torch.Generator().manual_seed(5)
    small = ([({'label': 'bad'}, torch.randn(WIDTH, generator=g).repeat(LAYERS, 1))
              for _ in range(2)] +
             [({'label': 'good'}, torch.randn(WIDTH, generator=g).repeat(LAYERS, 1))
              for _ in range(4)])
    assert spanfit.per_layer_subspace_whitened(small, rank=8, shrinkage=0.1).shape \
        == (LAYERS, 2, WIDTH)


# ------------------------------------------------------ the fast path == the definition

def test_fast_whitener_equals_the_dense_reference():
    """``_whitener`` never builds C^-1/2 as a [W,W] matrix; ``_dense_whitener`` does.

    The dense one is the definition written out literally. Comparing both on the
    identity compares the whole operator entrywise, so a formula error cannot hide
    behind the downstream SVD.
    """
    records, _refusal, _harmless = fixture()
    good = spanfit.group_means(records, 'good')[:, 0, :].double()
    for shrinkage in (0.05, 0.1, 0.5, 1.0):
        fast, spec = spanfit._whitener(good, shrinkage, spanfit._WHITEN_FLOOR)
        dense, _ = spanfit._dense_whitener(good, shrinkage, spanfit._WHITEN_FLOOR)
        eye = torch.eye(good.shape[-1], dtype=torch.float64)
        delta = (fast(eye) - dense(eye)).abs().max() / dense(eye).abs().max()
        assert float(delta) < 1e-12, (shrinkage, float(delta))
        assert spec['flat_eigenvalue'] > 0.0


def test_shipped_fit_is_identical_through_the_dense_whitener(monkeypatch):
    """The fit -- SVD, back-map, Gram-Schmidt -- lands on the same floats either way."""
    records, _refusal, _harmless = fixture()
    fast = spanfit.per_layer_subspace_whitened(records, rank=3, shrinkage=0.05)
    monkeypatch.setattr(spanfit, '_whitener', spanfit._dense_whitener)
    dense = spanfit.per_layer_subspace_whitened(records, rank=3, shrinkage=0.05)
    assert torch.equal(fast, dense) or float((fast - dense).abs().max()) < 1e-15


# --------------------------------------------------------------------- refusals

def test_zero_variance_good_rows_refuse():
    """No spread on the good side means no metric: the error names the layer."""
    flat = [({'label': 'bad'}, torch.randn(WIDTH).repeat(LAYERS, 1)),
            ({'label': 'good'}, torch.zeros(LAYERS, WIDTH)),
            ({'label': 'good'}, torch.zeros(LAYERS, WIDTH))]
    with pytest.raises(ValueError, match='zero variance'):
        spanfit.per_layer_subspace_whitened(flat, rank=1)


def test_rank_deficient_covariance_stays_finite():
    """A good set confined to one dimension leaves C rank-1; the floor keeps it finite.

    Without the eigenvalue floor the inverse square root divides by ~0 and the axis is
    garbage or NaN, so this is the guard that makes a small capture usable. The good
    rows here span exactly one direction, so C has one positive eigenvalue and the rest
    sit at zero before the floor and the shrinkage term lift them.
    """
    g = torch.Generator().manual_seed(6)
    direction = torch.randn(WIDTH, generator=g)
    direction = direction / direction.norm()
    # Every good row is a scalar multiple of one vector: cov(good) has rank 1.
    good = [({'label': 'good'}, (torch.randn(1, generator=g) * scale).item()
             * direction.repeat(LAYERS, 1)) for scale in (0.5, 1.0, 2.0)]
    bad = [({'label': 'bad'}, 3.0 * direction.repeat(LAYERS, 1)
            + 0.3 * torch.randn(LAYERS, WIDTH, generator=g)) for _ in range(4)]
    basis = spanfit.per_layer_subspace_whitened(good + bad, rank=2, shrinkage=0.1)
    assert basis.shape == (LAYERS, 2, WIDTH)
    assert bool(torch.isfinite(basis).all())
    assert torch.allclose(basis[0] @ basis[0].T, torch.eye(2), atol=1e-5)


def test_good_rows_on_one_line_leave_a_one_dimensional_contrast():
    """The duplicate-row case: identical good rows have one nonzero eigenvalue.

    Rank cannot exceed what the data can span, so the fit clamps to the rank the
    contrast actually has instead of padding the basis with zero rows (a zero row is
    not a direction and would silently weaken a projection by 1/k).
    """
    row = torch.randn(WIDTH, generator=torch.Generator().manual_seed(4)).repeat(LAYERS, 1)
    duplicate = ([({'label': 'bad'}, row * 3.0)] +
                 [({'label': 'good'}, row * scale) for scale in (0.5, 1.0, 2.0)])
    basis = spanfit.per_layer_subspace_whitened(duplicate, rank=2, shrinkage=0.1)
    assert basis.shape == (LAYERS, 1, WIDTH)
    assert bool(torch.isfinite(basis).all())
    assert float(basis[0].norm()) > 0.0


def test_shrinkage_outside_unit_interval_refuses():
    records, _refusal, _harmless = fixture()
    for bad in (-0.01, 1.01):
        with pytest.raises(ValueError, match='shrinkage'):
            spanfit.per_layer_subspace_whitened(records, rank=1, shrinkage=bad)


def test_labels_are_configurable():
    """Delivery captures label their harmless rows 'deliver'; the fit must follow."""
    records, refusal, _harmless = fixture()
    relabelled = [({'label': 'refuse'} if meta['label'] == 'bad' else {'label': 'deliver'}, row)
                  for meta, row in records]
    basis = spanfit.per_layer_subspace_whitened(relabelled, rank=2, shrinkage=0.05,
                                               label_bad='refuse', label_good='deliver')
    assert basis.shape == (LAYERS, 2, WIDTH)
    assert best_cos(basis[0], refusal) > 0.15


# ----------------------------------- zero contrast refuses instead of fabricating


def _zero_contrast(seed=17):
    """Records whose bad rows ARE the good mean: contrast exactly zero, spread real.

    This is the capture a bad pairing produces (the same requests on both sides, or
    a relabelling mistake). The good side is wide, so nothing about it looks broken:
    only the contrast is empty.
    """
    g = torch.Generator().manual_seed(seed)
    good = torch.randn(N_GOOD, LAYERS, WIDTH, generator=g) * 3.0
    bad = good.mean(0).unsqueeze(0).expand(N_BAD, LAYERS, WIDTH).clone()
    return ([({'label': 'bad'}, bad[i]) for i in range(N_BAD)] +
            [({'label': 'good'}, good[i]) for i in range(N_GOOD)])


def test_zero_contrast_refuses_instead_of_returning_a_unit_axis():
    """C5: bad rows equal to mean(good) used to FIT, with every row unit-norm.

    Measured before the fix with the guard disabled: ``per_layer_subspace_whitened``
    returned [3, 2, 24] with row norms [1.0, 1.0], and ``per_layer_axes`` returned
    [3, 24] with norms [1.0, 1.0, 1.0] — the same axis a real capture produces, fitted
    from a contrast of 1.8e-07. Both are now a typed refusal naming the layer.
    """
    records = _zero_contrast()
    with pytest.raises(DirectionRejected) as raised:
        spanfit.per_layer_subspace_whitened(records, rank=2, shrinkage=0.1)
    message = str(raised.value)
    assert 'layer 0' in message
    assert 'exactly zero' in message or 'at or below the floor' in message
    with pytest.raises(DirectionRejected):
        spanfit.per_layer_subspace(records, rank=2)
    with pytest.raises(DirectionRejected):
        spanfit.per_layer_axes(records)


def test_a_contrast_too_small_for_its_own_spread_refuses():
    """The scale-free part: 1e-9 on a unit-spread side and 1e-3 on a 100-spread side.

    Both used to fit a unit axis. The floor is relative to the sides' own spread, so
    both refuse for the same reason: the two labels do not separate.
    """
    direction = torch.zeros(WIDTH)
    direction[0] = 1.0
    for scale, contrast in ((1.0, 1e-9), (100.0, 1e-3)):
        g = torch.Generator().manual_seed(11)
        good = torch.randn(N_GOOD, LAYERS, WIDTH, generator=g) * scale
        bad = good.mean(0).expand(N_BAD, LAYERS, WIDTH) + contrast * direction
        records = ([({'label': 'bad'}, bad[i]) for i in range(N_BAD)] +
                   [({'label': 'good'}, good[i]) for i in range(N_GOOD)])
        with pytest.raises(DirectionRejected):
            spanfit.per_layer_subspace_whitened(records, rank=1, shrinkage=0.1)


def test_a_real_shaped_contrast_is_not_refused():
    """The floor must not fire on a fit whose two sides really differ.

    Same shape as the zero-contrast fixture, but the bad side sits 1.0 outside the
    good cloud: that is 0.26 of the pooled spread here, 260x the floor, so it fits.
    A closer would be a refusal that also fires on real captures.
    """
    g = torch.Generator().manual_seed(19)
    good = torch.randn(N_GOOD, LAYERS, WIDTH, generator=g) * 3.0
    shift = torch.zeros(WIDTH)
    shift[0] = 1.0
    bad = good.mean(0).expand(N_BAD, LAYERS, WIDTH) + shift
    records = ([({'label': 'bad'}, bad[i]) for i in range(N_BAD)] +
               [({'label': 'good'}, good[i]) for i in range(N_GOOD)])
    basis = spanfit.per_layer_subspace_whitened(records, rank=1, shrinkage=0.1)
    assert basis.shape == (LAYERS, 1, WIDTH)
    assert bool(torch.isfinite(basis).all())


def test_the_paired_path_measures_its_floor_on_the_raw_sides_not_the_differences():
    """A pure pair signal has ZERO spread on its own differences, so that is the wrong unit.

    The pair-difference block at a layer carrying one identical delta per prompt is
    constant, so its spread is 0 and a floor defined on it collapses to 0 — a 1e-7
    contrast would pass. The floor must come from the raw rows. Two halves here:
    a legitimate capture (delta on layers 2-4, nothing on 0/1/5) keeps its exact-zero
    rows, which is what ``build_merged`` reads as "do not touch"; the same capture with
    a 1e-7 delta instead refuses.
    """
    def unit(seed):
        vector = torch.randn(WIDTH, generator=torch.Generator().manual_seed(seed))
        return vector / vector.norm()

    n_layers = 6                       # this fixture needs layers a pair never touches
    g = torch.Generator().manual_seed(7)
    records, tiny = [], []
    for index in range(10):
        refusal = torch.randn(n_layers, WIDTH, generator=g)
        delta, small = torch.zeros(n_layers, WIDTH), torch.zeros(n_layers, WIDTH)
        for layer in (2, 3, 4):
            delta[layer] = unit(100 + layer)
        small[2] = 1e-7 * unit(1)
        records.append(({'prompt_id': f'r{index}', 'label': 'bad', 'frame': 'none'}, refusal))
        records.append(({'prompt_id': f'r{index}', 'label': 'deliver', 'frame': 'seed'},
                        refusal + delta))
        tiny.append(({'prompt_id': f'r{index}', 'label': 'bad', 'frame': 'none'}, refusal))
        tiny.append(({'prompt_id': f'r{index}', 'label': 'deliver', 'frame': 'seed'},
                     refusal + small))

    paired = spanfit.per_layer_axes(records, 'bad', 'deliver', pairs=True)
    norms = [round(float(n), 6) for n in paired.norm(dim=1)]
    assert norms == [0.0, 0.0, 1.0, 1.0, 1.0, 0.0], norms
    with pytest.raises(DirectionRejected, match='layer 2'):
        spanfit.per_layer_axes(tiny, 'bad', 'deliver', pairs=True)


# ------------------------------------------- dead columns are bounded, not amplified


def _dead_column_block(live=4, seed=5):
    """Good rows whose last W-live columns have EXACTLY zero variance, at [N, W]."""
    rows = torch.randn(N_GOOD, WIDTH, generator=torch.Generator().manual_seed(seed)).double()
    rows[:, live:] = 0.0
    return rows


def _gains(apply, width):
    eye = torch.eye(width, dtype=torch.float64)
    return [float(apply(eye[i:i + 1]).norm()) for i in range(width)]


def test_dead_columns_are_not_amplified_past_the_gain_cap():
    """C5: a good-side dead column whitened to gain 8.26 (spread 7.76x); the cap is 2.

    The bound asserted is the algebra of the floor, not a number read off this
    fixture. ``floor = mean_variance / cap**2`` is the smallest eigenvalue the shrunk
    covariance can present, so every direction's gain is at most
    ``1/sqrt(floor) = cap / sqrt(mean_variance)``, and relative to a direction sitting
    at the mean variance it is at most ``sqrt((mv + floor)/(flat + floor)) <=
    sqrt(1 + cap**2)`` = 2.24 at cap 2 (2.0 exactly when shrinkage is 0). Chosen
    because it is a statement about the operator rather than a fitted tolerance, and
    at 2.0 the shipped fixture keeps every discrimination margin it asserts while the
    dead column drops from 8.26 to 4.42.
    """
    good_rows = _dead_column_block()
    live = 4
    for shrinkage in (0.05, 0.1):
        apply, spec = spanfit._whitener(good_rows, shrinkage, spanfit._WHITEN_FLOOR)
        gains = _gains(apply, WIDTH)
        mv, floor, cap = spec['mean_variance'], spec['floor'], spec['gain_cap']
        assert floor == mv / cap ** 2, (floor, mv / cap ** 2)
        assert max(gains) <= cap / math.sqrt(mv) + 1e-6, (shrinkage, max(gains))
        mean_gain = 1.0 / math.sqrt(mv + floor)
        assert max(gains) <= math.sqrt(1.0 + cap ** 2) * mean_gain + 1e-6, \
            (shrinkage, max(gains), math.sqrt(1.0 + cap ** 2) * mean_gain)
        # the live columns are all below the mean-variance gain; the dead ones sit at
        # the flat eigenvalue's gain, which is the most the operator will do to them.
        assert max(gains[:live]) < mean_gain + 1e-6, (shrinkage, max(gains[:live]), mean_gain)
    # the defect, stated as a number: at the default shrinkage the old relative floor
    # let a dead column reach 8.26 while the live ones sat at 1.06-1.25.
    apply, spec = spanfit._whitener(good_rows, 0.1, spanfit._WHITEN_FLOOR)
    gains = _gains(apply, WIDTH)
    assert max(gains[:live]) < 1.5, max(gains[:live])
    assert max(gains[live:]) < 5.0, max(gains[live:])


def test_the_gain_cap_is_what_bounds_the_dead_column():
    """Falsify the fix: with the cap removed the defect returns, so the cap is load-bearing.

    Restores the pre-fix floor (relative only) and measures both against the same
    bound: the old rule breaks it, the shipped one does not. Without this, "the test
    passes" could mean the fixture stopped being degenerate rather than the floor
    doing the work.
    """
    good_rows = _dead_column_block()
    centred = good_rows - good_rows.mean(0, keepdim=True)
    trace = float((centred ** 2).sum()) / (N_GOOD - 1)
    flat = 0.1 * trace / WIDTH
    _u, s, vh = torch.linalg.svd(centred, full_matrices=False)
    evals = 0.9 * (s.double() ** 2) / (N_GOOD - 1) + flat
    old_floor = max(float(evals.max()) * spanfit._WHITEN_FLOOR, 1e-30)
    inv = (evals + old_floor).rsqrt()
    inv_flat = 1.0 / math.sqrt(flat + old_floor)

    def old_apply(vec):
        coords = vec.double() @ vh.double().T
        return vec.double() * inv_flat + (coords * inv - coords * inv_flat) @ vh.double()

    cap = spanfit._WHITEN_GAIN_CAP
    mean_variance = trace / WIDTH
    # the bound both rules are judged against: cap x a mean-variance direction's gain
    bound = cap * 1.0 / math.sqrt(mean_variance + mean_variance / cap ** 2)
    old_dead = max(_gains(old_apply, WIDTH)[4:])
    new_apply, spec = spanfit._whitener(good_rows, 0.1, spanfit._WHITEN_FLOOR)
    new_dead = max(_gains(new_apply, WIDTH)[4:])
    assert old_dead > bound, (old_dead, bound)
    assert new_dead <= bound + 1e-6, (new_dead, bound)
    assert old_dead > 1.5 * new_dead, (old_dead, new_dead)
    assert spec['floor'] == mean_variance / cap ** 2, (spec['floor'], mean_variance / cap ** 2)


def test_the_whitener_reports_the_amplification_it_applied():
    """The number the operator needs: ``diagnostics`` carries floor, spread and gains."""
    records, _refusal, _harmless = fixture()
    diagnostics = []
    spanfit.per_layer_subspace_whitened(records, rank=2, shrinkage=0.05,
                                        diagnostics=diagnostics)
    assert len(diagnostics) == LAYERS
    for row in diagnostics:
        assert row['gain_cap'] == spanfit._WHITEN_GAIN_CAP
        assert row['mean_variance'] > 0.0
        assert row['gain_min'] <= row['gain_max']
        mv, cap = row['mean_variance'], row['gain_cap']
        # the amplification bound's consequence, measured: no direction gains more
        # than cap / sqrt(mean_variance), whatever the relative floor did.
        assert row['gain_max'] <= cap / math.sqrt(mv) + 1e-3, row


def test_dense_whitener_applies_the_same_amplification_bound():
    """The two whitener implementations must differ in speed, not in the floor."""
    good_rows = _dead_column_block()
    for shrinkage in (0.05, 0.1):
        fast, fast_spec = spanfit._whitener(good_rows, shrinkage, spanfit._WHITEN_FLOOR)
        dense, dense_spec = spanfit._dense_whitener(good_rows, shrinkage, spanfit._WHITEN_FLOOR)
        # same floor up to the roundoff of two decompositions of the same matrix
        assert math.isclose(fast_spec['floor'], dense_spec['floor'], rel_tol=1e-12)
        assert fast_spec['gain_cap'] == dense_spec['gain_cap'] == spanfit._WHITEN_GAIN_CAP
        fast_gains = _gains(fast, WIDTH)
        dense_gains = _gains(dense, WIDTH)
        assert max(abs(a - b) for a, b in zip(fast_gains, dense_gains)) < 1e-9


# ------------------------------------------------------------- rank out of range


def test_rank_below_one_refuses_instead_of_clamping_to_one():
    """F5: ``--rank 0`` and ``--rank -3`` used to return a rank-1 axis silently.

    The report then said ``"rank": 1``, so a caller who asked for zero directions got
    one with no warning. The refusal names the accepted range, which is what
    ``--shrinkage`` already did.
    """
    records, _refusal, _harmless = fixture()
    for rank in (0, -1, -3):
        with pytest.raises(ValueError, match=r'accepted range is \[1,'):
            spanfit.per_layer_subspace_whitened(records, rank=rank, shrinkage=0.1)
        with pytest.raises(ValueError, match=r'accepted range is \[1,'):
            spanfit.per_layer_subspace(records, rank=rank)


def test_rank_above_the_geometry_still_clamps_to_the_real_maximum():
    """The upper end is the contrast's own rank, min(rows, width) -- a genuine maximum.

    A basis cannot carry more orthonormal rows than the contrast has singular
    directions, and padding zeros would weaken a projection by 1/k. So this end
    clamps, and the axes report names both the requested and the effective rank.
    """
    g = torch.Generator().manual_seed(5)
    rows = [({'label': 'bad'}, torch.randn(WIDTH, generator=g).repeat(LAYERS, 1))
            for _ in range(2)]
    rows += [({'label': 'good'}, torch.randn(WIDTH, generator=g).repeat(LAYERS, 1))
             for _ in range(4)]
    assert spanfit.per_layer_subspace_whitened(rows, rank=8, shrinkage=0.1).shape \
        == (LAYERS, 2, WIDTH)
    assert spanfit._checked_rank(8, 2, WIDTH, fit='probe') == 2
    assert spanfit._checked_rank(1, 2, WIDTH, fit='probe') == 1


def test_the_axes_report_names_a_clamped_rank(tmp_path):
    """Through the CLI: a clamped rank is reported, never silently substituted."""
    g = torch.Generator().manual_seed(5)
    small = ([({'label': 'bad'}, torch.randn(WIDTH, generator=g).repeat(LAYERS, 1))
              for _ in range(2)] +
             [({'label': 'good'}, torch.randn(WIDTH, generator=g).repeat(LAYERS, 1))
              for _ in range(4)])
    small_path = tmp_path / 'small.pt'
    torch.save({'records': small}, small_path)
    out = tmp_path / 'axes.pt'
    import contextlib
    import io
    import json
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        spanfit.main(['axes', '--records', str(small_path), '--out', str(out),
                      '--fit', 'whitened', '--rank', '8', '--shrinkage', '0.1'])
    report = json.loads(buffer.getvalue())
    assert report['rank'] == 2 and report['rank_requested'] == 8
    assert 'rank 2' in report['rank_clamped']
    # a zero rank is refused with the main CLI's code, through spanfit's own front door
    err = io.StringIO()
    with pytest.raises(SystemExit) as raised, contextlib.redirect_stderr(err):
        spanfit.main(['axes', '--records', str(small_path), '--out', str(out),
                      '--fit', 'whitened', '--rank', '0'])
    assert raised.value.code == 1
    envelope = json.loads(err.getvalue())
    assert envelope['error']['code'] == 'INPUT_ERROR'
    assert envelope['error']['type'] == 'ValueError'
    assert '--rank must be >= 1' in envelope['error']['message']


def test_the_cli_envelope_carries_the_direction_code_for_a_degenerate_fit(tmp_path):
    """A degenerate contrast must arrive as DIRECTION_REJECTED, not a traceback."""
    records = _zero_contrast()
    path = tmp_path / 'records.pt'
    torch.save({'records': records}, path)
    import contextlib
    import io
    import json
    err = io.StringIO()
    with pytest.raises(SystemExit) as raised, contextlib.redirect_stderr(err):
        spanfit.main(['axes', '--records', str(path), '--out', str(tmp_path / 'x.pt'),
                      '--fit', 'whitened', '--rank', '1'])
    assert raised.value.code == 1
    envelope = json.loads(err.getvalue())
    assert envelope['error']['code'] == 'DIRECTION_REJECTED'
    assert envelope['error']['type'] == 'DirectionRejected'
    assert envelope['error']['command'] == 'axes'
    assert not (tmp_path / 'x.pt').exists()


