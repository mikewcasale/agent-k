"""Trusted metric definitions and prediction validation for AGENT-K.

(c) Mike Casale 2025.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

from enum import StrEnum
from typing import Any, Final, cast
from urllib.parse import quote

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    log_loss,
    matthews_corrcoef,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    mean_squared_log_error,
    ndcg_score,
    r2_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

__all__ = (
    "CUTOFF_METRICS",
    "MetricDirection",
    "MetricId",
    "MetricSpec",
    "PredictionKind",
    "metric_spec",
    "prediction_columns",
    "score_predictions",
    "tune_cutoff",
    "validate_prediction_values",
)


class MetricId(StrEnum):
    """Exact supported competition metric identifiers."""

    ACCURACY = "accuracy"
    AUC = "auc"
    LOG_LOSS = "logLoss"
    F1 = "f1"
    RMSE = "rmse"
    MAE = "mae"
    RMSLE = "rmsle"
    MSE = "mse"
    R2 = "r2"
    MAPE = "mape"
    SMAPE = "smape"
    MCC = "mcc"
    BALANCED_ACCURACY = "balancedAccuracy"
    QWK = "qwk"
    MAP = "map"
    NDCG = "ndcg"


CUTOFF_METRICS: Final[frozenset[MetricId]] = frozenset(
    {MetricId.ACCURACY, MetricId.BALANCED_ACCURACY, MetricId.F1, MetricId.MCC}
)
"""Label metrics a binary decision cutoff can be tuned for from confusion counts."""

_CUTOFF_GRID: Final[int] = 99
_CUTOFF_WINDOW: Final[int] = 9
_CUTOFF_NOISE: Final[float] = 0.5
"""Trial cutoffs, how many neighbors a score is averaged over, and the gain over 0.5,
in units of ``1 / sqrt(rows)``, that a tuned cutoff must exceed."""


class MetricDirection(StrEnum):
    """Optimization direction for a trusted metric."""

    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"


class PredictionKind(StrEnum):
    """Semantic form required from a candidate."""

    LABEL = "label"
    PROBABILITY = "probability"
    CONTINUOUS = "continuous"
    RANKING_SCORE = "ranking_score"


class MetricSpec(BaseModel):
    """Immutable trusted metric behavior."""

    model_config = ConfigDict(frozen=True, strict=True)

    metric_id: MetricId
    direction: MetricDirection
    prediction_kind: PredictionKind


_BEHAVIOR: Final[dict[MetricId, tuple[MetricDirection, PredictionKind]]] = {
    MetricId.ACCURACY: (MetricDirection.MAXIMIZE, PredictionKind.LABEL),
    MetricId.AUC: (MetricDirection.MAXIMIZE, PredictionKind.PROBABILITY),
    MetricId.LOG_LOSS: (MetricDirection.MINIMIZE, PredictionKind.PROBABILITY),
    MetricId.F1: (MetricDirection.MAXIMIZE, PredictionKind.LABEL),
    MetricId.RMSE: (MetricDirection.MINIMIZE, PredictionKind.CONTINUOUS),
    MetricId.MAE: (MetricDirection.MINIMIZE, PredictionKind.CONTINUOUS),
    MetricId.RMSLE: (MetricDirection.MINIMIZE, PredictionKind.CONTINUOUS),
    MetricId.MSE: (MetricDirection.MINIMIZE, PredictionKind.CONTINUOUS),
    MetricId.R2: (MetricDirection.MAXIMIZE, PredictionKind.CONTINUOUS),
    MetricId.MAPE: (MetricDirection.MINIMIZE, PredictionKind.CONTINUOUS),
    MetricId.SMAPE: (MetricDirection.MINIMIZE, PredictionKind.CONTINUOUS),
    MetricId.MCC: (MetricDirection.MAXIMIZE, PredictionKind.LABEL),
    MetricId.BALANCED_ACCURACY: (MetricDirection.MAXIMIZE, PredictionKind.LABEL),
    MetricId.QWK: (MetricDirection.MAXIMIZE, PredictionKind.LABEL),
    MetricId.MAP: (MetricDirection.MAXIMIZE, PredictionKind.PROBABILITY),
    MetricId.NDCG: (MetricDirection.MAXIMIZE, PredictionKind.RANKING_SCORE),
}

_METRICS: Final[dict[MetricId, MetricSpec]] = {
    metric_id: MetricSpec(metric_id=metric_id, direction=direction, prediction_kind=kind)
    for metric_id, (direction, kind) in _BEHAVIOR.items()
}


def metric_spec(metric_id: MetricId) -> MetricSpec:
    """Return trusted behavior for an exact metric identifier."""
    return _METRICS[metric_id]


def prediction_columns(
    metric_id: MetricId,
    target_columns: tuple[str, ...],
    class_labels: tuple[str, ...] = (),
) -> tuple[str, ...]:
    """Return the exact candidate output columns for a metric.

    Args:
        metric_id: Metric the candidate is scored on.
        target_columns: Targets the candidate predicts.
        class_labels: Classes of a classification target; empty for regression.

    Returns:
        The target columns for labels and values; for probabilities, one column
        for two classes and one per class for more. Several class targets that
        share two classes each get one probability column.

    Raises:
        ValueError: Several class targets are scored on labels, or hold more
            than two classes.
    """
    kind = metric_spec(metric_id).prediction_kind
    if class_labels and len(target_columns) > 1:
        if kind is not PredictionKind.PROBABILITY or len(class_labels) != 2:
            raise ValueError(
                "several class targets are scored together only as probabilities of the "
                f"same two classes, not on {metric_id.value} with {len(class_labels)} classes"
            )
        return tuple(f"{target}__probability" for target in target_columns)
    if kind is not PredictionKind.PROBABILITY:
        return target_columns
    if len(target_columns) != 1:
        raise ValueError("probability metrics require exactly one target column")
    target = target_columns[0]
    if len(class_labels) <= 2:
        return (f"{target}__probability",)
    return tuple(f"{target}__probability__{quote(label, safe='')}" for label in class_labels)


def validate_prediction_values(
    predictions: npt.ArrayLike,
    metric_id: MetricId,
    *,
    class_count: int | None = None,
    target_count: int = 1,
) -> npt.NDArray[np.float64] | npt.NDArray[np.object_]:
    """Validate shape, finiteness, and probability invariants.

    Label metrics intentionally permit string arrays. All other metrics require
    finite numeric values. Probability matrices must have one column per class
    and every row must sum to one. Two classes take one column for each of
    ``target_count`` targets, and those columns are independent of each other.
    """
    kind = metric_spec(metric_id).prediction_kind
    raw = np.asarray(predictions)
    if raw.ndim not in {1, 2}:
        raise ValueError("predictions must be a one- or two-dimensional array")
    if raw.shape[0] == 0:
        raise ValueError("predictions cannot be empty")
    if kind is PredictionKind.LABEL:
        labels = np.asarray(raw, dtype=object).reshape(-1)
        if any(
            value is None
            or (isinstance(value, (float, np.floating)) and np.isnan(value))
            or (isinstance(value, str) and not value.strip())
            for value in labels
        ):
            raise ValueError("label predictions contain missing values")
        return np.asarray(raw, dtype=object)

    try:
        numeric = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("predictions must be numeric") from exc
    if not np.isfinite(numeric).all():
        raise ValueError("predictions contain non-finite values")
    if kind is PredictionKind.PROBABILITY:
        if ((numeric < 0.0) | (numeric > 1.0)).any():
            raise ValueError("probabilities must be within [0, 1]")
        if class_count is not None and class_count > 2:
            if numeric.ndim != 2 or numeric.shape[1] != class_count:
                raise ValueError("multiclass probability column count does not match classes")
            if not np.allclose(numeric.sum(axis=1), 1.0, rtol=1e-6, atol=1e-8):
                raise ValueError("multiclass probabilities must sum to one per row")
        elif (numeric.shape[1] if numeric.ndim == 2 else 1) != target_count:
            raise ValueError("binary probabilities require exactly one column for each target")
    return numeric


def score_predictions(
    metric_id: MetricId,
    labels: npt.ArrayLike,
    predictions: npt.ArrayLike,
    *,
    class_labels: tuple[str, ...] = (),
) -> float:
    """Score trusted hidden labels against already ID-aligned predictions.

    Args:
        metric_id: Metric to compute.
        labels: Hidden labels, one column for each target.
        predictions: Candidate outputs in the columns ``prediction_columns`` names.
        class_labels: Classes of a classification target; empty for regression.

    Returns:
        The metric's value. Several class targets are each scored on their own
        probability column and the scores averaged, which is the mean
        column-wise score competitions with several yes/no targets use.

    Raises:
        ValueError: The predictions break the metric's contract, the row counts
            differ, or the metric is undefined for these labels.
    """
    truth = np.asarray(labels)
    if truth.ndim == 2 and truth.shape[1] == 1:
        truth = truth[:, 0]
    kind = metric_spec(metric_id).prediction_kind
    several = bool(class_labels) and truth.ndim == 2
    if several and (kind is not PredictionKind.PROBABILITY or len(class_labels) != 2):
        raise ValueError(
            "several class targets are scored together only as probabilities of the "
            "same two classes"
        )
    checked = validate_prediction_values(
        predictions,
        metric_id,
        class_count=len(class_labels) or None,
        target_count=truth.shape[1] if several else 1,
    )
    if len(truth) != checked.shape[0]:
        raise ValueError("label and prediction row counts differ")

    if kind is PredictionKind.LABEL:
        return _score_labels(metric_id, truth, checked, class_labels)
    numeric = np.asarray(checked, dtype=np.float64)
    if several:
        return float(
            np.mean(
                [
                    _score_probabilities(
                        metric_id, truth[:, index], numeric[:, index], class_labels
                    )
                    for index in range(truth.shape[1])
                ]
            )
        )
    if kind is PredictionKind.PROBABILITY:
        return _score_probabilities(metric_id, truth, numeric, class_labels)
    return _score_values(metric_id, np.asarray(truth, dtype=np.float64), numeric)


def tune_cutoff(
    metric_id: MetricId,
    positive: npt.NDArray[Any],
    probability: npt.NDArray[Any],
) -> float:
    """Choose the positive-class cutoff that scores best on held-out training rows.

    Args:
        metric_id: Label metric the candidate is scored on.
        positive: Whether each training row belongs to the positive class.
        probability: Each row's positive-class probability from models that did
            not fit it.

    Returns:
        The best of ninety-nine evenly spaced cutoffs, or 0.5 when no cutoff
        clearly beats it.

    A label metric moves in steps as the cutoff crosses single rows, so the score
    is averaged over neighboring cutoffs before the best is chosen. The default is
    kept unless the best averaged score exceeds the score at 0.5 by more than
    ``0.5 / sqrt(rows)``, the scale of the metric's sampling noise.
    """
    grid = np.linspace(0.0, 1.0, _CUTOFF_GRID + 2)[1:-1]
    ranked_positive = np.sort(probability[positive])
    ranked_negative = np.sort(probability[~positive])
    true_positive = len(ranked_positive) - np.searchsorted(ranked_positive, grid)
    false_positive = len(ranked_negative) - np.searchsorted(ranked_negative, grid)
    scores = _confusion_score(
        metric_id,
        true_positive.astype(np.float64),
        false_positive.astype(np.float64),
        (len(ranked_positive) - true_positive).astype(np.float64),
        (len(ranked_negative) - false_positive).astype(np.float64),
    )
    margin = _CUTOFF_WINDOW // 2
    smoothed = np.convolve(
        np.pad(scores, margin, mode="edge"),
        np.full(_CUTOFF_WINDOW, 1.0 / _CUTOFF_WINDOW),
        mode="valid",
    )
    default = smoothed[_CUTOFF_GRID // 2]
    if smoothed.max() - default <= _CUTOFF_NOISE / np.sqrt(len(probability)):
        return 0.5
    best = grid[smoothed >= smoothed.max() - 1e-12]
    return float(best[np.argmin(np.abs(best - 0.5))])


def _score_labels(
    metric_id: MetricId,
    truth: npt.NDArray[np.generic],
    predictions: npt.NDArray[np.float64] | npt.NDArray[np.object_],
    class_labels: tuple[str, ...],
) -> float:
    if metric_id is MetricId.QWK:
        return _score_quadratic_kappa(truth, predictions)
    actual, predicted = _label_strings(truth), _label_strings(predictions)
    if metric_id is MetricId.ACCURACY:
        return float(accuracy_score(actual, predicted))
    if metric_id is MetricId.MCC:
        return float(matthews_corrcoef(actual, predicted))
    if metric_id is MetricId.BALANCED_ACCURACY:
        return float(balanced_accuracy_score(actual, predicted))
    if metric_id is MetricId.F1:
        # The declared classes decide the averaging; scored rows can lack a rare class.
        if (len(class_labels) or len(np.unique(truth))) != 2:
            return float(f1_score(actual, predicted, average="macro"))
        positive = class_labels[-1] if class_labels else sorted(set(actual))[-1]
        return float(f1_score(actual, predicted, average="binary", pos_label=positive))
    raise AssertionError(f"unhandled label metric: {metric_id}")


def _score_probabilities(
    metric_id: MetricId,
    truth: npt.NDArray[np.generic],
    predictions: npt.NDArray[np.float64],
    class_labels: tuple[str, ...],
) -> float:
    if metric_id is MetricId.AUC:
        return _score_auc(truth, predictions, class_labels)
    if metric_id is MetricId.LOG_LOSS:
        return _score_log_loss(truth, predictions, class_labels)
    if metric_id is MetricId.MAP:
        return _score_average_precision(truth, predictions, class_labels)
    raise AssertionError(f"unhandled probability metric: {metric_id}")


def _score_values(
    metric_id: MetricId,
    truth: npt.NDArray[np.float64],
    predictions: npt.NDArray[np.float64],
) -> float:
    if metric_id is MetricId.RMSE:
        return float(mean_squared_error(truth, predictions) ** 0.5)
    if metric_id is MetricId.MSE:
        return float(mean_squared_error(truth, predictions))
    if metric_id is MetricId.MAE:
        return float(mean_absolute_error(truth, predictions))
    if metric_id is MetricId.RMSLE:
        if (truth < 0.0).any() or (predictions < 0.0).any():
            raise ValueError("RMSLE requires non-negative labels and predictions")
        return float(mean_squared_log_error(truth, predictions) ** 0.5)
    if metric_id is MetricId.R2:
        return _finite(float(r2_score(truth, predictions)), metric_id)
    if metric_id is MetricId.MAPE:
        return float(mean_absolute_percentage_error(truth, predictions))
    if metric_id is MetricId.SMAPE:
        return _score_smape(truth, predictions)
    if metric_id is MetricId.NDCG:
        return float(ndcg_score(truth.reshape(1, -1), predictions.reshape(1, -1)))
    raise AssertionError(f"unhandled value metric: {metric_id}")


def _finite(score: float, metric_id: MetricId) -> float:
    if not np.isfinite(score):
        raise ValueError(f"{metric_id.value} is undefined for these labels and predictions")
    return score


def _score_smape(
    truth: npt.NDArray[np.float64],
    predictions: npt.NDArray[np.float64],
) -> float:
    """Return symmetric MAPE in percent, counting a zero label and prediction as no error."""
    predicted = predictions.reshape(truth.shape)
    scale = (np.abs(truth) + np.abs(predicted)) / 2.0
    error = np.abs(truth - predicted)
    ratio = np.divide(error, scale, out=np.zeros_like(error), where=scale > 0.0)
    return float(100.0 * ratio.mean())


def _score_quadratic_kappa(
    truth: npt.NDArray[np.generic],
    predictions: npt.NDArray[np.float64] | npt.NDArray[np.object_],
) -> float:
    """Score ordinal ratings, weighting disagreement by squared rating distance.

    Ratings must be integers. Every rating between the smallest and largest one
    observed is treated as a level, so a level absent from these rows still
    counts toward the distance between its neighbors.
    """
    try:
        actual = np.asarray(truth, dtype=np.float64).reshape(-1)
        predicted = np.asarray(predictions, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError("quadratic weighted kappa requires integer ratings") from exc
    values = np.concatenate((actual, predicted))
    if not np.isfinite(values).all() or (values != np.round(values)).any():
        raise ValueError("quadratic weighted kappa requires integer ratings")
    levels = np.arange(int(values.min()), int(values.max()) + 1)
    score = cohen_kappa_score(
        actual.astype(np.int64), predicted.astype(np.int64), labels=levels, weights="quadratic"
    )
    return _finite(float(score), MetricId.QWK)


def _label_strings(values: npt.ArrayLike) -> npt.NDArray[np.str_]:
    return np.asarray(values).reshape(-1).astype(str)


def _score_auc(
    truth: npt.NDArray[np.generic],
    predictions: npt.NDArray[np.float64],
    class_labels: tuple[str, ...],
) -> float:
    labels = class_labels or tuple(sorted(set(_label_strings(truth))))
    truth_strings = _label_strings(truth)
    if len(labels) == 2:
        return float(roc_auc_score(truth_strings == labels[-1], predictions.reshape(-1)))
    return float(
        roc_auc_score(
            truth_strings,
            predictions,
            labels=list(labels),
            multi_class="ovr",
            average="macro",
        )
    )


def _score_log_loss(
    truth: npt.NDArray[np.generic],
    predictions: npt.NDArray[np.float64],
    class_labels: tuple[str, ...],
) -> float:
    labels = class_labels or tuple(sorted(set(_label_strings(truth))))
    truth_strings = _label_strings(truth)
    if len(labels) == 2 and (predictions.ndim == 1 or predictions.shape[1] == 1):
        positive = predictions.reshape(-1)
        predictions = np.column_stack((1.0 - positive, positive))
    return float(log_loss(truth_strings, predictions, labels=list(labels)))


def _score_average_precision(
    truth: npt.NDArray[np.generic],
    predictions: npt.NDArray[np.float64],
    class_labels: tuple[str, ...],
) -> float:
    labels = class_labels or tuple(sorted(set(_label_strings(truth))))
    truth_strings = _label_strings(truth)
    if len(labels) == 2:
        return float(average_precision_score(truth_strings == labels[-1], predictions.reshape(-1)))
    binary = label_binarize(truth_strings, classes=list(labels))
    return float(average_precision_score(binary, predictions, average="macro"))


def _confusion_score(
    metric_id: MetricId,
    true_positive: npt.NDArray[Any],
    false_positive: npt.NDArray[Any],
    false_negative: npt.NDArray[Any],
    true_negative: npt.NDArray[Any],
) -> npt.NDArray[Any]:
    """Score binary confusion counts; an undefined ratio scores zero, as scikit-learn does."""

    def ratio(numerator: npt.NDArray[Any], denominator: npt.NDArray[Any]) -> Any:
        return np.divide(
            numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0.0
        )

    if metric_id is MetricId.ACCURACY:
        total = true_positive + false_positive + false_negative + true_negative
        return cast("npt.NDArray[np.float64]", ratio(true_positive + true_negative, total))
    if metric_id is MetricId.F1:
        return cast(
            "npt.NDArray[Any]",
            ratio(2.0 * true_positive, 2.0 * true_positive + false_positive + false_negative),
        )
    if metric_id is MetricId.BALANCED_ACCURACY:
        recall = ratio(true_positive, true_positive + false_negative)
        specificity = ratio(true_negative, true_negative + false_positive)
        return cast("npt.NDArray[np.float64]", (recall + specificity) / 2.0)
    if metric_id is MetricId.MCC:
        spread = np.sqrt(
            (true_positive + false_positive)
            * (true_positive + false_negative)
            * (true_negative + false_positive)
            * (true_negative + false_negative)
        )
        return cast(
            "npt.NDArray[Any]",
            ratio(true_positive * true_negative - false_positive * false_negative, spread),
        )
    raise ValueError(f"no decision threshold can be tuned for {metric_id.value}")
