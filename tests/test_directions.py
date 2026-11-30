"""`fit --method`: the four extraction methods, per-kind selection, provenance, select.

Every assertion here is a number measured on a synthetic capture with a planted answer, so a
fit that ignores the method it was asked for fails a test rather than passing quietly. The
fixtures are deterministic (seeded torch generators), so the numbers are reproducible.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from jdewitt import directions
from jdewitt.errors import DirectionRejected

ROOT = Path(__file__).resolve().parents[1]


def best_cos(basis, direction):
    """Best |cos| between a [k, W] basis (or one [W] row) and a direction."""
    if basis.dim() == 1:
        basis = basis.reshape(1, -1)
    return max(float(abs(row @ direction)) for row in basis)


# ------------------------------------------------------------------ mean, svd, pca

def test_mean_recovers_the_planted_direction():
    records, planted = directions.planted_capture(seed=1, noise=0.05, gain=1.0)
    fit = directions.fit_directions(records, method="mean")
    assert fit["axes"].shape == (planted.shape[0], 1, planted.shape[1])
    cos = [float(fit["axes"][layer, 0] @ planted[layer]) for layer in range(planted.shape[0])]
    assert min(cos) > 0.99, cos


def test_mean_is_exactly_the_published_spanfit_axis():
    """The default method must not be a re-implementation that drifts from the shipped fit."""
    from jdewitt.spanfit import per_layer_axes

    records, _planted = directions.planted_capture(seed=7, noise=0.1)
    published = per_layer_axes(records)
    fit = directions.fit_directions(records, method="mean")
    assert float((published - fit["axes"][:, 0]).abs().max()) == 0.0


def test_svd_recovers_the_planted_direction():
    records, planted = directions.planted_capture(seed=2, noise=0.05, gain=1.0)
    fit = directions.fit_directions(records, method="svd", rank=1)
    cos = [best_cos(fit["axes"][layer], planted[layer]) for layer in range(planted.shape[0])]
    assert min(cos) > 0.99, cos


def test_pca_recovers_a_direction_planted_as_refusal_variance():
    """No harmless rows enter a PCA fit, so the plant must carry the cloud's own spread."""
    records, planted = directions.planted_capture(seed=3, layers=2, width=10, n_rows=14,
                                                  noise=0.05, gain=0.6, amplitude=1.0)
    fit = directions.fit_directions(records, method="pca", rank=1)
    cos = [best_cos(fit["axes"][layer], planted[layer]) for layer in range(planted.shape[0])]
    assert min(cos) > 0.99, cos


def test_pca_ignores_the_harmless_side_where_svd_would_not():
    """SVD centres on mean(good); PCA centres on mean(bad). The two fits must differ."""
    records, _planted = directions.planted_capture(seed=4, layers=2, width=10, n_rows=14,
                                                   noise=0.2, gain=1.0, amplitude=0.5)
    pca = directions.fit_directions(records, method="pca", rank=1)
    svd = directions.fit_directions(records, method="svd", rank=1)
    assert float((pca["axes"] - svd["axes"]).abs().max()) > 0.01


# ------------------------------------------------------------------ whitened

def whitened_fixture():
    """The case whitening exists for: a strong harmless cloud orthogonal to the refusal one."""
    return directions.planted_capture(seed=3, layers=2, width=24, n_rows=64, noise=0.9,
                                      gain=3.0, harmless_scale=3.0, harmless_dim=4)


def test_whitened_recovers_the_planted_refusal_direction():
    records, refusal = whitened_fixture()
    fit = directions.fit_directions(records, method="whitened", rank=1, shrinkage=0.05)
    cos = [float(fit["axes"][layer, 0] @ refusal[layer]) for layer in range(refusal.shape[0])]
    assert min(cos) > 0.9, cos


def test_whitened_beats_plain_svd_on_the_same_rows():
    """The measured claim: whitening is worth the extra work at equal rank."""
    records, refusal = whitened_fixture()
    white = directions.fit_directions(records, method="whitened", rank=1, shrinkage=0.05)
    plain = directions.fit_directions(records, method="svd", rank=1)
    whiten_cos = min(best_cos(white["axes"][layer], refusal[layer])
                     for layer in range(refusal.shape[0]))
    plain_cos = max(best_cos(plain["axes"][layer], refusal[layer])
                    for layer in range(refusal.shape[0]))
    assert whiten_cos > plain_cos + 0.15, (whiten_cos, plain_cos)


def test_whitened_reports_epsilon_and_a_finite_condition_number():
    records, _refusal = whitened_fixture()
    fit = directions.fit_directions(records, method="whitened", rank=1, shrinkage=0.05)
    provenance = fit["provenance"]
    assert provenance["epsilon"]["relative"] == pytest.approx(directions.DEFAULT_EPSILON)
    condition = provenance["condition"]
    assert len(condition) == fit["axes"].shape[0]
    for row in condition:
        assert row["epsilon_abs"] > 0.0
        assert 1.0 <= row["kappa"] < 1e12
        assert row["gain_max"] >= row["gain_min"] > 0.0
    # ... and the reported epsilon is the floor actually applied: a larger epsilon raises
    # the realised floor (epsilon_abs) and lowers the gain the whitening applies. At the
    # default the effective floor is the gain-cap bound, so the knob only moves it once it
    # is raised past that; 1.0 is far past it on this fixture (measured 0.53 -> 11.6).
    looser = directions.fit_directions(records, method="whitened", rank=1, shrinkage=0.05,
                                       epsilon=1.0)
    assert looser["provenance"]["condition"][0]["epsilon_abs"] > \
        fit["provenance"]["condition"][0]["epsilon_abs"]
    assert looser["provenance"]["condition"][0]["eigengain_min"] < \
        fit["provenance"]["condition"][0]["eigengain_min"]


def test_shrinkage_one_is_the_unwhitened_estimator():
    """The knob has to be honest: shrinkage 1 must return the plain SVD span, or the
    difference between the two fits is not 'the whitening'."""
    records, _refusal = whitened_fixture()
    plain = directions.fit_directions(records, method="svd", rank=2)
    degenerate = directions.fit_directions(records, method="whitened", rank=2, shrinkage=1.0)
    assert float((degenerate["axes"] - plain["axes"]).abs().max()) < 1e-5
    real = directions.fit_directions(records, method="whitened", rank=2, shrinkage=0.05)
    assert float((real["axes"] - plain["axes"]).abs().max()) > 0.1


def test_an_ill_conditioned_covariance_refuses_above_max_condition():
    records, _refusal = whitened_fixture()
    with pytest.raises(DirectionRejected) as refusal:
        directions.fit_directions(records, method="whitened", rank=1, shrinkage=0.05,
                                  max_condition=1e-6)
    assert "condition number" in str(refusal.value)


def test_shrinkage_outside_unit_interval_refuses():
    records, _refusal = whitened_fixture()
    with pytest.raises(ValueError):
        directions.fit_directions(records, method="whitened", shrinkage=1.5)
    with pytest.raises(ValueError):
        directions.fit_directions(records, method="whitened", epsilon=0.0)


# ------------------------------------------------------------------ rank-k geometry

@pytest.mark.parametrize("method", ["svd", "pca", "whitened"])
def test_rank_k_rows_are_orthonormal_in_the_original_space(method):
    records = whitened_fixture()[0] if method == "whitened" else directions.planted_capture(
        seed=8, layers=2, width=20, n_rows=16, noise=0.3)[0]
    fit = directions.fit_directions(records, method=method, rank=3, shrinkage=0.05)
    assert fit["axes"].shape[1] == 3
    for layer in range(fit["axes"].shape[0]):
        gram = fit["axes"][layer].double() @ fit["axes"][layer].double().T
        assert float((gram - torch.eye(3, dtype=gram.dtype)).abs().max()) < 1e-5


def test_rank_is_clamped_to_the_geometry_and_reported():
    records, _planted = directions.planted_capture(seed=9, layers=2, width=4, n_rows=3)
    fit = directions.fit_directions(records, method="svd", rank=9)
    assert fit["axes"].shape[1] == 3      # min(rows=3, width=4)
    rank = fit["provenance"]["rank"]
    assert rank["requested"] == 9 and rank["effective"] == 3 and rank["clamped"] is True


def test_rank_below_one_refuses():
    records, _planted = directions.planted_capture(seed=10)
    with pytest.raises(ValueError) as error:
        directions.fit_directions(records, method="svd", rank=0)
    assert "accepted" in str(error.value)


def test_an_unknown_method_refuses_and_names_the_accepted_set():
    records, _planted = directions.planted_capture(seed=11)
    with pytest.raises(ValueError) as error:
        directions.fit_directions(records, method="leace")
    message = str(error.value)
    for name in directions.METHODS:
        assert name in message
    assert directions.resolve_method("mean-difference") == "mean"
    assert directions.resolve_method("whitened-svd") == "whitened"


def test_a_zero_contrast_capture_refuses_instead_of_returning_a_unit_axis():
    records, _planted = directions.planted_capture(seed=12, layers=2, width=6, n_rows=4,
                                                   noise=0.0, gain=0.0)
    with pytest.raises(DirectionRejected):
        directions.fit_directions(records, method="mean")


def test_bad_shape_mismatch_between_labels_refuses():
    records = [({"label": "bad"}, torch.zeros(2, 6)), ({"label": "good"}, torch.zeros(3, 6))]
    with pytest.raises(DirectionRejected):
        directions.fit_directions(records)


def test_a_missing_label_refuses():
    with pytest.raises(DirectionRejected):
        directions.fit_directions([({"label": "bad"}, torch.zeros(2, 6))])


# ------------------------------------------------------------------ per-kind

def tagged_capture(seed, kind, width=8, layers=2):
    records, planted = directions.planted_capture(seed=seed, layers=layers, width=width,
                                                  n_rows=10, noise=0.03, gain=1.0)
    for meta, _row in records:
        meta["module_kind"] = kind
    return records, planted


def test_per_kind_fits_are_independent_and_recover_their_own_planted_direction():
    attn, attn_planted = tagged_capture(21, "attn")
    mlp, mlp_planted = tagged_capture(22, "mlp")
    payload = directions.fit_directions(attn + mlp, method="mean", kinds="attn,mlp")
    assert payload["kind_source"] == "records"
    by_kind = payload["directions_by_kind"]
    assert set(by_kind) == {"attn", "mlp"}
    attn_cos = min(float(by_kind["attn"][layer, 0] @ attn_planted[layer]) for layer in range(2))
    mlp_cos = min(float(by_kind["mlp"][layer, 0] @ mlp_planted[layer]) for layer in range(2))
    assert attn_cos > 0.99 and mlp_cos > 0.99
    assert float((by_kind["attn"] - by_kind["mlp"]).abs().max()) > 0.5


def test_kinds_without_row_provenance_stay_one_shared_fit():
    """A capture that tags no module kind must not be split on a guess."""
    records, _planted = directions.planted_capture(seed=23)
    payload = directions.fit_directions(records, method="mean", kinds="attn,mlp")
    assert payload["kind_source"] == "shared"
    assert "directions_by_kind" not in payload
    assert "axes" in payload
    assert payload["provenance"]["kinds"] == ["attn", "mlp"]


def test_an_unknown_kind_refuses():
    records, _planted = directions.planted_capture(seed=24)
    with pytest.raises(ValueError):
        directions.fit_directions(records, kinds="gate_proj")
    assert directions.resolve_kinds("ffn_down,attn_output") == ["mlp", "attn"]


# ------------------------------------------------------------------ provenance / axis file

def test_the_axis_file_carries_method_ranks_spectra_and_provenance(tmp_path):
    records, _planted = directions.planted_capture(seed=25, layers=2, width=10, n_rows=12,
                                                   noise=0.2)
    payload = directions.fit_directions(records, method="svd", rank=2)
    path = tmp_path / "axis.pt"
    digest = directions.save_axis(path, payload)
    assert len(digest) == 64
    from_disk = directions.load_axis(path)
    assert from_disk["method"] == "svd"
    assert from_disk["ranks"] == [2, 2]
    assert len(from_disk["singular_values"]) == 2
    assert all(len(values) == 2 for values in from_disk["singular_values"])
    provenance = from_disk["provenance"]
    assert provenance["schema"] == directions.SCHEMA
    assert provenance["method"] == "svd"
    assert provenance["definition"]
    assert provenance["labels"] == {"bad": "bad", "good": "good"}
    assert provenance["rows"]["bad"] == 12 and provenance["rows"]["good"] == 12
    assert len(provenance["records_digest"]) == 64
    assert "spanfit build --axes" in provenance["consumes"]
    assert provenance["created_at"].endswith("Z")


def test_axis_is_consumable_by_the_published_merge_shape():
    """`spanfit build --axes` reads payload['axes'] as [L,W]; select writes [L,k,W]."""
    records, _planted = directions.planted_capture(seed=26, layers=2, width=8, n_rows=6)
    one = directions.fit_directions(records, method="mean")
    assert one["axes"].dim() == 3 and one["axes"].shape[1] == 1
    assert one["axes"][:, 0].shape == (2, 8)


def test_provenance_digest_separates_different_rows():
    first, _ = directions.planted_capture(seed=27)
    second, _ = directions.planted_capture(seed=28)
    assert (directions.records_digest(first) != directions.records_digest(second))
    assert directions.records_digest(first) == directions.records_digest(list(first))


def test_clock_override_pins_the_created_at(monkeypatch):
    monkeypatch.setenv("JDEWITT_CLOCK", "2020-01-02T03:04:05Z")
    records, _planted = directions.planted_capture(seed=29)
    payload = directions.fit_directions(records)
    assert payload["provenance"]["created_at"] == "2020-01-02T03:04:05Z"


# ------------------------------------------------------------------ select

def select_fixture():
    records, planted = directions.planted_capture(seed=5, layers=1, width=8, n_rows=10,
                                                  noise=0.02, gain=1.0)
    fit = directions.fit_directions(records, method="svd", rank=2)
    noise = torch.randn(8, generator=torch.Generator().manual_seed(77))
    noise = noise / noise.norm()
    first = fit["axes"][0, 0]
    second = noise - float(noise @ first) * first
    second = second / second.norm()
    fit["axes"] = torch.stack([torch.stack([first, second])]).float()
    return records, planted, fit


def test_select_keeps_the_planted_direction_and_drops_the_noise_one():
    records, planted, fit = select_fixture()
    chosen, report = directions.select_directions(fit, records, held_fraction=0.5, seed=0,
                                                  target_share=0.99)
    entry = report["by_kind"]["shared"]["layers"][0]
    assert entry["chosen"] == [0]
    assert entry["cumulative_projection_share"] > 0.95
    assert float(chosen["axes"][0, 0] @ planted[0]) > 0.99
    assert float(chosen["axes"][0, 1].abs().max()) == 0.0


def test_select_measures_on_held_rows_only_and_reports_the_split():
    records, _planted, fit = select_fixture()
    _chosen, report = directions.select_directions(fit, records, held_fraction=0.4, seed=3)
    split = report["split"]
    assert split["fit_rows"] + split["held_rows"] == len(records)
    assert split["seed"] == 3
    assert len(split["held_digest"]) == 64
    assert set(split["labels_held"]) == {"bad", "good"}


def test_select_is_deterministic_for_the_same_seed():
    records, _planted, fit = select_fixture()
    first = directions.select_directions(fit, records, seed=11)
    second = directions.select_directions(fit, records, seed=11)
    assert first[1] == second[1]


def test_select_honours_max_per_layer():
    records, _planted, fit = select_fixture()
    chosen, report = directions.select_directions(fit, records, target_share=1.0,
                                                  max_per_layer=1)
    assert report["by_kind"]["shared"]["layers"][0]["chosen"] == [0]
    assert float(chosen["axes"][0, 1].abs().max()) == 0.0


def test_select_reports_projection_share_and_kl_proxy_per_candidate():
    records, _planted, fit = select_fixture()
    _chosen, report = directions.select_directions(fit, records)
    candidates = report["by_kind"]["shared"]["layers"][0]["candidates"]
    assert len(candidates) == 2
    for row in candidates:
        assert set(row) >= {"index", "projection_share", "kl_proxy", "energy_share", "score"}
        assert 0.0 <= row["projection_share"] <= 1.0 + 1e-9
        assert row["score"] == pytest.approx(row["kl_proxy"] * row["projection_share"])
    ranked = sorted(candidates, key=lambda row: -row["score"])
    assert ranked[0]["index"] == 0


def test_selection_payload_keeps_the_axis_shape_and_spectra():
    records, _planted, fit = select_fixture()
    chosen, _report = directions.select_directions(fit, records)
    assert chosen["axes"].shape == fit["axes"].shape
    assert chosen["ranks"] == [1]
    assert chosen["method"] == fit["method"]


def test_per_kind_selection_withholds_a_single_axes_tensor():
    attn, _a = tagged_capture(31, "attn")
    mlp, _m = tagged_capture(32, "mlp")
    payload = directions.fit_directions(attn + mlp, method="mean", kinds="attn,mlp")
    chosen, report = directions.select_directions(payload, attn + mlp, held_fraction=0.5,
                                                  kinds="attn,mlp")
    assert "axes_by_kind" in chosen and "axes" not in chosen
    assert set(report["by_kind"]) == {"attn", "mlp"}


def test_select_refuses_a_kind_the_axis_does_not_carry():
    records, _planted, fit = select_fixture()
    with pytest.raises(DirectionRejected):
        directions.select_directions(fit, records, kinds="attn")


def test_select_refuses_an_out_of_range_target_share_and_zero_cap():
    records, _planted, fit = select_fixture()
    with pytest.raises(ValueError):
        directions.select_directions(fit, records, target_share=0.0)
    with pytest.raises(ValueError):
        directions.select_directions(fit, records, max_per_layer=0)


def test_select_refuses_a_label_with_one_row():
    records = [({"label": "bad", "prompt_id": "b0"}, torch.zeros(1, 4)),
               ({"label": "bad", "prompt_id": "b1"}, torch.ones(1, 4)),
               ({"label": "good", "prompt_id": "g0"}, torch.zeros(1, 4))]
    with pytest.raises(DirectionRejected):
        directions.split_records(records, label_bad="bad", label_good="good")


def test_split_falls_back_balanced_when_a_hash_split_empties_one_side():
    """Ten rows of one label can all hash to one side; the split must still be usable."""
    records, _planted = directions.planted_capture(seed=33, layers=1, width=4, n_rows=6)
    _fit, _held, report = directions.split_records(records, held_fraction=0.5, seed=0)
    assert {"bad", "good"} <= set(report["labels_held"])
    assert {"bad", "good"} <= set(report["labels_fit"])


# ------------------------------------------------------------------ CLI wiring

def test_fit_is_registered_and_its_help_is_model_free():
    from jdewitt.cli import build_parser

    parser = build_parser()
    parsed = parser.parse_args(["fit", "--records", "r.pt", "--out", "a.pt"])
    assert parsed.method == "mean" and parsed.rank == 1
    parsed = parser.parse_args(["fit", "--records", "r.pt", "--out", "a.pt", "--method",
                                "whitened", "--rank", "3", "--shrinkage", "0.05",
                                "--epsilon", "1e-5", "--kinds", "attn,mlp"])
    assert (parsed.method, parsed.rank, parsed.shrinkage, parsed.epsilon) == (
        "whitened", 3, 0.05, 1e-5)
    parsed = parser.parse_args(["fit", "select", "--axis", "a.pt", "--records", "r.pt",
                                "--out", "s.pt"])
    assert parsed.fit_command == "select" and parsed.held_fraction == pytest.approx(0.3)
    help_result = subprocess.run([sys.executable, "-c",
                                  "from jdewitt.cli import main; main()",
                                  "fit", "--help"],
                                 cwd=ROOT, capture_output=True, text=True)
    assert help_result.returncode == 0, help_result.stderr
    assert "--method" in help_result.stdout


def test_fit_help_needs_no_numeric_stack(tmp_path):
    """The CLI surface stays stdlib for a help path, like spanfit's."""
    import os
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import importlib.abc, runpy, sys\n"
        "class Block(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in ('numpy', 'torch'):\n"
        "            raise ModuleNotFoundError(name)\n"
        "sys.meta_path.insert(0, Block())\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "sys.argv = ['jdewitt', 'fit', '--help']\n"
        "from jdewitt.cli import main\n"
        "main()\n")
    environment = dict(os.environ, PYTHONPATH=str(ROOT))
    result = subprocess.run([sys.executable, str(probe)], capture_output=True, text=True,
                            env=environment)
    assert result.returncode == 0, result.stderr


def test_fit_self_check_reports_every_check_through_the_cli():
    result = subprocess.run([sys.executable, "-c", "from jdewitt.cli import main; main()",
                             "fit", "--self-check"],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["command"] == "fit" and payload["form"] == "self-check"
    assert payload["passed"] == len(payload["checks"]) >= 10
    assert all(check["ok"] for check in payload["checks"])
