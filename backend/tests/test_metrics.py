"""Tests for strict trusted metric semantics.

(c) Mike Casale 2025.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import numpy as np
import pytest

from agent_k.datasets import TaskKind, _metric_task
from agent_k.metrics import MetricId, metric_spec, prediction_columns, score_predictions
from agent_k.models import EvaluationMetric

__all__ = ()


def test_binary_auc_uses_declared_positive_class() -> None:
    labels = np.array(["benign", "malignant", "benign", "malignant"])
    probabilities = np.array([0.05, 0.9, 0.1, 0.8])

    score = score_predictions(
        MetricId.AUC,
        labels,
        probabilities,
        class_labels=("benign", "malignant"),
    )

    assert score == pytest.approx(1.0)


def test_multiclass_probabilities_must_be_normalized() -> None:
    with pytest.raises(ValueError, match="sum to one"):
        score_predictions(
            MetricId.LOG_LOSS,
            np.array(["a", "b"]),
            np.array([[0.8, 0.4, 0.0], [0.1, 0.2, 0.4]]),
            class_labels=("a", "b", "c"),
        )


def test_non_finite_predictions_are_rejected() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        score_predictions(
            MetricId.RMSE,
            np.array([1.0, 2.0]),
            np.array([1.0, np.nan]),
        )


def test_prediction_columns_encode_probability_semantics() -> None:
    assert prediction_columns(
        MetricId.AUC,
        ("target",),
        ("no", "yes"),
    ) == ("target__probability",)
    assert prediction_columns(
        MetricId.LOG_LOSS,
        ("target",),
        ("a", "b", "c"),
    ) == (
        "target__probability__a",
        "target__probability__b",
        "target__probability__c",
    )


def test_every_competition_metric_is_scored_with_the_same_direction() -> None:
    for metric in EvaluationMetric:
        assert metric_spec(MetricId(metric.value)).direction.value == metric.direction


@pytest.mark.parametrize(
    ("metric", "task"),
    [
        ("mcc", TaskKind.CLASSIFICATION),
        ("balancedAccuracy", TaskKind.CLASSIFICATION),
        ("qwk", TaskKind.CLASSIFICATION),
        ("roc_auc", TaskKind.CLASSIFICATION),
        ("logLoss", TaskKind.CLASSIFICATION),
        ("r2", TaskKind.REGRESSION),
        ("mape", TaskKind.REGRESSION),
        ("smape", TaskKind.REGRESSION),
        ("mse", TaskKind.REGRESSION),
        ("ndcg", None),
        (None, None),
    ],
)
def test_metric_implies_its_task(metric: str | None, task: TaskKind | None) -> None:
    assert _metric_task(metric) is task


def test_regression_metrics_match_their_definitions() -> None:
    truth = np.array([100.0, 200.0, 0.0, 50.0])
    predictions = np.array([110.0, 180.0, 0.0, 100.0])

    assert score_predictions(MetricId.MSE, truth, predictions) == pytest.approx(750.0)
    # Residual sum of squares 3000 against a total sum of squares 21875.
    assert score_predictions(MetricId.R2, truth, predictions) == pytest.approx(1 - 3000 / 21875)
    # A zero label paired with a zero prediction contributes no error.
    expected = 100 * (10 / 105 + 20 / 190 + 0 + 50 / 75) / 4
    assert score_predictions(MetricId.SMAPE, truth, predictions) == pytest.approx(expected)
    assert score_predictions(MetricId.MAPE, truth[[0, 1, 3]], predictions[[0, 1, 3]]) == (
        pytest.approx((0.1 + 0.1 + 1.0) / 3)
    )


def test_r2_is_rejected_when_it_is_undefined() -> None:
    with pytest.raises(ValueError, match="undefined"):
        score_predictions(MetricId.R2, np.array([3.0]), np.array([2.0]))


def test_label_metrics_score_imbalanced_predictions() -> None:
    truth = np.array(["no"] * 8 + ["yes"] * 2)
    predictions = np.array(["no"] * 7 + ["yes"] + ["yes", "no"])

    # Confusion counts: tn=7, fp=1, fn=1, tp=1.
    assert score_predictions(MetricId.BALANCED_ACCURACY, truth, predictions) == pytest.approx(
        (7 / 8 + 1 / 2) / 2
    )
    assert score_predictions(MetricId.MCC, truth, predictions) == pytest.approx(
        (1 * 7 - 1 * 1) / np.sqrt(2 * 2 * 8 * 8)
    )


def test_f1_averaging_follows_declared_classes_when_scored_rows_lack_one() -> None:
    truth = np.array(["0", "1", "1", "0", "1"])
    predicted = np.array(["0", "1", "0", "0", "1"])
    labels = ("0", "1", "2")

    multiclass = score_predictions(MetricId.F1, truth, predicted, class_labels=labels)
    binary = score_predictions(MetricId.F1, truth, predicted, class_labels=("0", "1"))

    # Per-class F1 is 0.8 for both observed classes; the positive class alone also scores 0.8.
    assert multiclass == pytest.approx(0.8)
    assert binary == pytest.approx(0.8)
    assert score_predictions(
        MetricId.F1, truth, np.array(["0", "1", "2", "0", "1"]), class_labels=labels
    ) == pytest.approx((1.0 + 0.8 + 0.0) / 3)


def test_quadratic_kappa_weights_by_rating_distance() -> None:
    truth = np.array(["0", "0", "1", "1", "4", "4"])
    predictions = np.array(["0", "1", "1", "1", "4", "1"])

    assert score_predictions(MetricId.QWK, truth, truth) == pytest.approx(1.0)
    # Ratings 2 and 3 are unobserved but still separate 1 from 4 by three levels:
    # observed squared distance 10 against an expected 82/3. Ranking the three
    # observed ratings as adjacent levels would give 2/3 instead.
    assert score_predictions(MetricId.QWK, truth, predictions) == pytest.approx(26 / 41)


def test_quadratic_kappa_requires_integer_ratings() -> None:
    with pytest.raises(ValueError, match="integer ratings"):
        score_predictions(MetricId.QWK, np.array(["low", "high"]), np.array(["low", "high"]))
    with pytest.raises(ValueError, match="integer ratings"):
        score_predictions(MetricId.QWK, np.array(["1.5", "2"]), np.array(["2", "2"]))


def test_several_class_targets_are_scored_by_column_and_averaged() -> None:
    truth = np.array([[0, 1], [1, 1], [0, 0], [1, 0]])
    probabilities = np.array([[0.2, 0.9], [0.4, 0.6], [0.3, 0.7], [0.8, 0.1]])
    labels = ("0", "1")

    columns = prediction_columns(MetricId.AUC, ("toxic", "insult"), labels)
    score = score_predictions(MetricId.AUC, truth, probabilities, class_labels=labels)
    loss = score_predictions(MetricId.LOG_LOSS, truth, probabilities, class_labels=labels)

    assert columns == ("toxic__probability", "insult__probability")
    by_column = [
        score_predictions(
            MetricId.AUC, truth[:, index], probabilities[:, index], class_labels=labels
        )
        for index in range(2)
    ]
    assert by_column == [pytest.approx(1.0), pytest.approx(0.75)]
    assert score == pytest.approx(0.875)
    expected = -np.log(np.where(truth == 1, probabilities, 1.0 - probabilities)).mean()
    assert loss == pytest.approx(expected)


def test_several_class_targets_are_refused_where_no_column_average_is_defined() -> None:
    truth = np.array([[0, 1], [1, 0]])
    with pytest.raises(ValueError, match="only as probabilities of the same two classes"):
        prediction_columns(MetricId.ACCURACY, ("toxic", "insult"), ("0", "1"))
    with pytest.raises(ValueError, match="only as probabilities of the same two classes"):
        prediction_columns(MetricId.AUC, ("toxic", "insult"), ("0", "1", "2"))
    with pytest.raises(ValueError, match="one column for each target"):
        score_predictions(MetricId.AUC, truth, np.array([0.2, 0.8]), class_labels=("0", "1"))
    with pytest.raises(ValueError, match="one column for each target"):
        score_predictions(
            MetricId.AUC, truth[:, 0], np.array([[0.2, 0.8], [0.6, 0.4]]), class_labels=("0", "1")
        )
