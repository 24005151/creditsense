"""Checks for the learning-curve study on small invented data (no real records). Only the last test needs scikit-learn."""
import math

import numpy as np
import pandas as pd
import pytest

from experiments.learning_curves import run as learning_curves
from experiments.learning_curves.curves import (average_precision, compare_with_saved, curve_summary, doubling_gains,
                                                doubling_steps, extrapolation, fit_power_law, model_differences, nested_subsets,
                                                pooled_metrics, power_law_value, roc_auc, run_curves, subsample_seed,
                                                write_report)


def test_slices_are_stratified_nested_seeded_and_stay_inside_the_fold():
    labels = np.array([1] * 30 + [0] * 70)
    train = np.flatnonzero(np.arange(100) % 5 != 0)  # 80 rows, 24 of them defaults
    slices = nested_subsets(labels, train, (0.25, 0.5, 1.0), seed=7)
    assert set(slices[0.25]) <= set(slices[0.5]) <= set(slices[1.0])
    assert slices[1.0].tolist() == train.tolist()  # the whole fold, in the fold's own order
    assert labels[slices[0.5]].sum() == math.ceil(0.5 * 24) and len(slices[0.25]) == math.ceil(0.25 * 24) + math.ceil(0.25 * 56)
    assert nested_subsets(labels, train, (0.25,), seed=7)[0.25].tolist() == slices[0.25].tolist()
    assert nested_subsets(labels, train, (0.25,), seed=8)[0.25].tolist() != slices[0.25].tolist()
    assert len({subsample_seed(1, 0), subsample_seed(1, 1), subsample_seed(2, 0)}) == 3
    with pytest.raises(ValueError, match="both classes"):
        nested_subsets(np.zeros(10, dtype=int), np.arange(10), (0.5,), seed=1)


def test_average_precision_treats_tied_scores_as_one_threshold():
    # The first two applicants tie: precision 1/2 at recall 1/2, then 2/3 at recall 1.
    assert average_precision([1, 0, 1, 0], [0.9, 0.9, 0.5, 0.1]) == pytest.approx(0.5 * 0.5 + 0.5 * 2 / 3)
    assert average_precision([1, 0, 1], [0.9, 0.8, 0.7]) == pytest.approx((1 + 2 / 3) / 2)
    assert roc_auc(np.array([1, 0, 1, 0]), np.array([0.9, 0.9, 0.5, 0.1])) == pytest.approx(0.625)  # 2.5 of 4 pairs


def test_metrics_match_scikit_learn_when_it_is_installed():
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(3)
    labels = (rng.random(600) < 0.3).astype(int)
    scores = np.round(rng.random(600), 2)  # rounding to two places leaves many ties
    assert average_precision(labels, scores) == pytest.approx(metrics.average_precision_score(labels, scores), abs=1e-12)
    assert roc_auc(labels, scores) == pytest.approx(metrics.roc_auc_score(labels, scores), abs=1e-12)


def test_power_law_recovers_a_known_curve_and_refuses_a_falling_one():
    sizes = np.array([480.0, 960.0, 1920.0, 2880.0, 3840.0])
    fit = fit_power_law(sizes, 0.7 - 3.0 * sizes ** -0.5)
    assert fit["c"] == pytest.approx(0.5) and fit["a"] == pytest.approx(0.7) and fit["b"] == pytest.approx(3.0)
    assert power_law_value(fit, 6000) == pytest.approx(0.7 - 3.0 * 6000 ** -0.5)
    assert fit_power_law(sizes, 0.7 + 3.0 * sizes ** -0.5) is None
    assert doubling_steps((0.125, 0.25, 0.5, 0.75, 1.0)) == [(0.125, 0.25), (0.25, 0.5), (0.5, 1.0)]


def test_saved_scores_must_be_reproduced():
    assert compare_with_saved(np.array([0.1, 0.2]), np.array([0.1, 0.2]), 1e-10, "model") == 0.0
    with pytest.raises(ValueError, match="does not reproduce"):
        compare_with_saved(np.array([0.1, 0.2]), np.array([0.1, 0.3]), 1e-10, "model")
    assert compare_with_saved(np.array([0.1, 0.2]), np.array([0.1, 0.3]), None, "model") == pytest.approx(0.1)
    with pytest.raises(ValueError, match="missing"):
        compare_with_saved(np.array([0.1]), np.array([np.nan]), None, "model")


class FakeModel:
    """Scores a signal plus noise that shrinks as the training slice grows, so larger slices rank better."""
    classes_ = [0, 1]

    def __init__(self, rows, noise):
        self.scale = noise * 10 / np.sqrt(rows)

    def predict_proba(self, X):
        score = 1 / (1 + np.exp(-(X["signal"].to_numpy() + self.scale * X["noise"].to_numpy())))
        return np.column_stack([1 - score, score])


def fake_fit(series, X, y):
    return FakeModel(len(X), 1.0 if series.startswith("good") else 3.0)


def invented(n=500, seed=0):
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    labels = (rng.random(n) < 1 / (1 + np.exp(-2 * signal))).astype(int)
    return pd.DataFrame({"signal": signal, "noise": rng.normal(size=n)}), labels, np.arange(n) % 5 + 1


def test_the_loop_fits_every_slice_and_fills_every_held_out_score():
    X, labels, folds = invented()
    calls, checked = [], []

    def fit(series, fitting_X, fitting_y):
        calls.append((series, len(fitting_X)))
        return fake_fit(series, fitting_X, fitting_y)

    rows, pooled = run_curves(X, labels, folds, {"good": ["good"], "pair": ["good_a", "poor_b"]}, (0.25, 0.5, 1.0), 2, fit,
                              on_full_fold=lambda fold, validation, held_out: checked.append((fold, len(validation), sorted(held_out))),
                              log=lambda message: None)
    assert len(calls) == 5 * (1 + 2 * 2) * 3  # five slices per fold, three series each
    assert len(rows) == 5 * (1 + 2 * 2) * 2 * 2  # two candidates, two partitions
    assert sorted(pooled) == sorted((name, fraction, draw) for name in ("good", "pair")
                                    for fraction, draw in [(1.0, 0), (0.25, 0), (0.25, 1), (0.5, 0), (0.5, 1)])
    assert all(np.isfinite(scores).all() for scores in pooled.values())
    assert checked == [(fold, 100, ["good", "pair"]) for fold in range(1, 6)]
    assert set(rows[rows.fraction.eq(1.0)].fitting_rows) == {400}
    fold_one = folds == 1
    expected = np.mean([fake_fit("good_a", X[~fold_one], None).predict_proba(X[fold_one])[:, 1],
                        fake_fit("poor_b", X[~fold_one], None).predict_proba(X[fold_one])[:, 1]], axis=0)
    assert np.allclose(pooled[("pair", 1.0, 0)][fold_one], expected)  # a candidate with two series averages them


def test_summaries_and_report():
    X, labels, folds = invented(n=1500, seed=1)
    rows, pooled = run_curves(X, labels, folds, {"good": ["good"], "poor": ["poor"]}, (0.25, 0.5, 1.0), 2, fake_fit,
                              log=lambda message: None)
    caps = {"5pct": 40, "1pct": 8}
    table = pooled_metrics(pooled, labels, rows, caps)
    summary = curve_summary(table, rows)
    gains = doubling_gains(summary, rows, (0.25, 0.5, 1.0))
    good = summary[summary.candidate.eq("good")].set_index("fraction")
    last = gains[gains.candidate.eq("good") & gains.to_fraction.eq(1.0)].iloc[0]
    assert last.pooled_ap_change == pytest.approx(good.loc[1.0, "pooled_ap"] - good.loc[0.5, "pooled_ap"])
    assert good.loc[1.0, "pooled_ap"] > good.loc[0.25, "pooled_ap"]  # the invented model improves with rows by construction
    assert good.loc[1.0, "draws"] == 1 and good.loc[0.5, "draws"] == 2
    differences = model_differences(table, rows, "good")
    assert set(differences.candidate) == {"poor"} and (differences.pooled_ap_difference < 0).all()
    beyond = extrapolation(summary, gains, (4800, 6000, 7680))
    same = beyond[beyond.candidate.eq("good") & beyond.metric.eq("pooled_ap")].iloc[0]
    assert same.same_gain_per_doubling_at_6000 == pytest.approx(
        good.loc[1.0, "pooled_ap"] + last.pooled_ap_change * math.log2(6000 / good.loc[1.0, "rows"]))
    metadata = {"run_date": "2026-11-27", "draws": 2, "fits": 40, "elapsed_seconds": 6.0,
                "descriptions": {"good": "invented", "poor": "invented"}, "reproduction": {"mode": "off", "max_differences": {}}}
    report = write_report(summary, gains, differences, beyond, {"good": "Good", "poor": "Poor"}, "good", caps, (4800, 6000, 7680), metadata)
    for heading in ("## Held-out average precision by training rows", "## What each doubling of rows adds",
                    "## Defaults caught within 40 false flags (5%)", "## Training against held-out average precision",
                    "## Difference from the Good at each size", "## Estimates beyond the largest slice", "## What the brief allows"):
        assert heading in report


def test_only_the_development_split_can_be_read(tmp_path):
    with pytest.raises(ValueError, match="development split"):
        learning_curves.main(results_dir=tmp_path / "out", train_path=tmp_path / "test.csv")
    assert not (tmp_path / "out").exists()


def test_existing_results_are_not_overwritten(tmp_path):
    (tmp_path / "report.md").write_text("earlier")
    with pytest.raises(FileExistsError):
        learning_curves.main(results_dir=tmp_path)
    assert (tmp_path / "report.md").read_text() == "earlier"


def test_the_plan_names_real_candidates_and_its_size():
    pytest.importorskip("sklearn")
    from experiments.income_loan_followup.models import BASE_SERIES
    members = [series for _, series in learning_curves.CANDIDATES.values()]
    assert {series for group in members for series in group} <= set(BASE_SERIES)
    assert set(learning_curves.COLOURS) == set(learning_curves.CANDIDATES) == set(learning_curves.DESCRIPTIONS)
    assert learning_curves.planned_fits({name: group for name, (_, group) in learning_curves.CANDIDATES.items()},
                                        learning_curves.FRACTIONS, learning_curves.DRAWS) == 840
