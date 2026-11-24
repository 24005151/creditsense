"""I check learning-curve partitions and predictive losses on fictional records."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from experiments.neural_followup import learning


@pytest.fixture
def fictional_partitions():
    """This gives me sixty made-up records split into three stratified folds."""
    records = pd.DataFrame({"x": np.arange(60)}, index=np.arange(500, 560))
    labels = pd.Series([0, 0, 1] * 20, index=records.index)
    splits = list(StratifiedKFold(3, shuffle=True, random_state=42).split(records, labels))
    return records, labels, splits


class FixedProbabilityEstimator:
    """I expose reversed classes and a dummy penalised loss to catch wrong reads."""

    def fit(self, X, y):
        """This pretends to fit, with deliberately odd class order and loss to catch misuse."""
        self.classes_ = np.array([1, 0])
        self.loss_ = 999.0
        return self

    def predict_proba(self, X):
        """This gives me fixed, known probabilities."""
        positive = 0.2 + 0.6 * (X.x.to_numpy() % 7) / 6
        return np.column_stack((positive, 1 - positive))


@pytest.fixture
def fictional_curves(fictional_partitions):
    """This gives me learning curves run with a stand-in model, recording every fit for checking."""
    records, labels, splits = fictional_partitions
    calls = []

    def checked_fit(estimator, fitting_records, fitting_labels, context, diagnostics):
        """I check the fit uses only outer training rows, record it, then fit the stand-in."""
        outer_train, outer_validation = splits[context["outer_fold"] - 1]
        assert fitting_records.index.equals(fitting_labels.index)
        assert set(fitting_records.index) <= set(records.index[outer_train])
        assert not set(fitting_records.index) & set(records.index[outer_validation])
        call = dict(context, fitting_index=tuple(fitting_records.index))
        calls.append(call)
        diagnostics.append(call)
        return estimator.fit(fitting_records, fitting_labels)

    def make_mlp(config, seed):
        """This gives me the stand-in model for the declared setting and seeds."""
        assert config == "h8_a1" and seed in {42, 43, 44}
        return FixedProbabilityEstimator()

    frame, diagnostics = learning.run_learning_curves(
        records, labels, splits, checked_fit, make_mlp, FixedProbabilityEstimator,
    )
    return frame, diagnostics, calls


def test_learning_subsets_are_nested_reproducible_and_stratified(fictional_partitions):
    """I check each smaller training set sits inside the larger ones, repeats exactly and keeps the default rate."""
    records, labels, splits = fictional_partitions
    for fold, (outer_train, outer_validation) in enumerate(splits, 1):
        subsets = learning.nested_stratified_subsets(labels, outer_train, fold)
        repeated = learning.nested_stratified_subsets(labels, outer_train, fold)
        assert tuple(subsets) == (0.25, 0.5, 1.0)
        assert set(subsets[0.25]) <= set(subsets[0.5]) <= set(subsets[1.0]) == set(outer_train)
        for fraction, positions in subsets.items():
            np.testing.assert_array_equal(positions, repeated[fraction])
            assert len(np.unique(positions)) == len(positions)
            assert not set(positions) & set(outer_validation)
            for label in (0, 1):
                expected = int(np.ceil(fraction * labels.iloc[outer_train].eq(label).sum()))
                assert labels.iloc[positions].eq(label).sum() == expected


def test_models_and_seeds_share_subsets_and_never_fit_validation(fictional_curves):
    """I check every model and seed uses the same subsets and none is fitted on validation rows."""
    frame, diagnostics, calls = fictional_curves
    assert len(calls) == len(diagnostics) == 3 * 3 * 4
    assert len(frame) == 2 * len(calls)
    for fold in (1, 2, 3):
        for fraction in (0.25, 0.5, 1.0):
            matching = [row for row in calls if row["outer_fold"] == fold and row["fraction"] == fraction]
            assert {row["model"] for row in matching} == {
                "logistic_regression", "mlp_seed_42", "mlp_seed_43", "mlp_seed_44",
            }
            assert len({row["fitting_index"] for row in matching}) == 1
            assert {row["seed"] for row in matching} == {None, 42, 43, 44}
            assert all(row["stage"] == "learning" for row in matching)
    assert set(frame.partition) == {"training", "validation"}
    assert frame.loc[frame.partition.eq("training"), "scored_rows"].equals(
        frame.loc[frame.partition.eq("training"), "fitting_rows"]
    )
    assert frame.loc[frame.partition.eq("validation"), "scored_rows"].eq(20).all()


def test_learning_metrics_recount_predictions_and_ignore_penalised_loss(
    fictional_curves, fictional_partitions,
):
    """I check the curve scores are recounted from predictions, not taken from the model's own loss."""
    records, labels, splits = fictional_partitions
    frame, _, calls = fictional_curves
    for row in frame.itertuples(index=False):
        if row.partition == "training":
            call = next(call for call in calls if call["outer_fold"] == row.outer_fold
                        and call["fraction"] == row.fraction and call["model"] == row.model)
            subset = records.loc[list(call["fitting_index"])]
        else:
            subset = records.iloc[splits[row.outer_fold - 1][1]]
        observed = labels.loc[subset.index].to_numpy()
        probabilities = 0.2 + 0.6 * (subset.x.to_numpy() % 7) / 6
        assert row.brier_score == pytest.approx(np.mean((probabilities - observed) ** 2))
        expected_loss = -np.mean(observed * np.log(probabilities)
                                 + (1 - observed) * np.log(1 - probabilities))
        assert row.log_loss == pytest.approx(expected_loss)
        assert row.log_loss != 999.0
        assert row.average_precision == pytest.approx(average_precision_score(observed, probabilities))
        assert row.roc_auc == pytest.approx(roc_auc_score(observed, probabilities))


def test_learning_refuses_overlapping_outer_partitions(fictional_partitions):
    """I check overlapping training and validation rows are refused before any fit."""
    records, labels, splits = fictional_partitions
    train, validation = splits[0]
    overlapping = [(train, np.append(validation, train[0]))]

    def refuse_fit(*args, **kwargs):
        """I make the test fail if overlapping rows reach a fit."""
        pytest.fail("Overlapping validation rows reached a fitting call.")

    with pytest.raises(ValueError, match="disjoint"):
        learning.run_learning_curves(records, labels, overlapping, refuse_fit,
                                     lambda config, seed: FixedProbabilityEstimator(),
                                     FixedProbabilityEstimator)
