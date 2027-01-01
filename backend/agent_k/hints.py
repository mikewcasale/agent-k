"""Training-only dataset summaries and actionable preprocessing guidance.

(c) Mike Casale 2026.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    import pandas as pd

__all__ = (
    "ColumnProfile",
    "DatasetProfile",
    "TargetProfile",
    "describe_features",
    "profile_training_data",
    "summarize_profile",
)

_SMALL_TABLE_ROWS: Final[int] = 5_000
_IMBALANCE_FRACTION: Final[float] = 0.2
_SKEWNESS_LIMIT: Final[float] = 1.0
_DISTINCT_TEXT_FRACTION: Final[float] = 0.5
"""Share of distinct values above which a text column is too sparse to be a category."""

_DISTINCT_TEXT_ROWS: Final[int] = 20
_FEW_IMAGES: Final[int] = 1_000
"""Training images, per class when there are classes, below which cropping is suggested."""
_NAMED_COLUMNS: Final[int] = 3
_NAME_CHARACTERS: Final[int] = 30
_DESCRIBED_NAME_CHARACTERS: Final[int] = 60
_DESCRIPTION_CHARACTERS: Final[int] = 4000
_CUTOFF_METRICS: Final[frozenset[str]] = frozenset({"accuracy", "balancedaccuracy", "f1", "mcc"})
"""Label metrics, in lowercase, for which a binary decision cutoff can be tuned."""

_RELATIVE_METRICS: Final[dict[str, str]] = {"mape": "MAPE", "smape": "SMAPE"}
"""Metrics of percentage error, in lowercase, with the name guidance gives them."""


class ColumnProfile(BaseModel):
    """Observable characteristics of one training column."""

    model_config = ConfigDict(frozen=True)
    name: str
    dtype: str
    missing_fraction: float = Field(ge=0, le=1)
    unique_count: int = Field(ge=0)


class TargetProfile(BaseModel):
    """Aggregate shape of one training target; never individual label values."""

    model_config = ConfigDict(frozen=True)
    name: str
    kind: Literal["classification", "regression"]
    class_count: int | None = Field(default=None, ge=1)
    minority_fraction: float | None = Field(default=None, ge=0, le=1)
    """Share of training rows in the smallest class."""
    skewness: float | None = Field(default=None, allow_inf_nan=False)
    minimum: float | None = Field(default=None, allow_inf_nan=False)
    interquartile_range: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    """Distance between the first and third quartile of a regression target."""
    log_interquartile_range: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    """The same distance after ``log1p``, for targets that transform accepts."""


class DatasetProfile(BaseModel):
    """A compact profile containing no row values or hidden labels."""

    model_config = ConfigDict(frozen=True)
    rows: int = Field(ge=1)
    columns: tuple[ColumnProfile, ...]
    recommendations: tuple[str, ...]
    targets: tuple[TargetProfile, ...] = ()


def profile_training_data(
    frame: pd.DataFrame,
    *,
    target_columns: Sequence[str] = (),
    feature_columns: Sequence[str] = (),
    classification: bool = False,
    metric_id: str | None = None,
    text_column: str | None = None,
    image_column: str | None = None,
) -> DatasetProfile:
    """Summarize training data without examining validation or acceptance rows.

    Args:
        frame: Candidate-visible training rows, including their target columns.
        target_columns: Targets to profile for tabular LightGBM guidance; none
            leaves the profile limited to column characteristics.
        feature_columns: Tabular features to check for text LightGBM cannot use as
            a category; none skips the check.
        classification: Whether the targets are class labels rather than values.
        metric_id: Trusted competition metric, used to match guidance to the objective.
        text_column: Main text column of a text task. When set, the guidance
            names the controls of the text engines instead of LightGBM's.
        image_column: Column that names each row's image in a vision task. When
            set, the guidance names the controls of the ResNet18 engine instead.

    Returns:
        Column and target aggregates with recommendations that name only controls
        the candidate contract accepts.

    Raises:
        ValueError: The table is empty or a named target column is absent.
    """
    if frame.empty:
        raise ValueError("Cannot profile an empty training table")
    missing = [name for name in target_columns if name not in frame.columns]
    if missing:
        raise ValueError(f"Training table lacks target columns: {missing}")
    columns = tuple(
        ColumnProfile(
            name=str(name),
            dtype=str(frame[name].dtype),
            missing_fraction=float(frame[name].isna().mean()),
            unique_count=int(frame[name].nunique()),
        )
        for name in frame.columns
    )
    if text_column is not None:
        if text_column not in frame.columns:
            raise ValueError(f"Training table lacks the text column: {text_column}")
        targets = tuple(
            _profile_target(frame[name], str(name), classification=classification)
            for name in target_columns
        )
        return DatasetProfile(
            rows=len(frame),
            columns=columns,
            recommendations=tuple(
                _text_hints(frame, text_column, feature_columns, targets, metric_id)
            ),
            targets=targets,
        )
    if image_column is not None:
        if image_column not in frame.columns:
            raise ValueError(f"Training table lacks the image column: {image_column}")
        targets = tuple(
            _profile_target(frame[name], str(name), classification=classification)
            for name in target_columns
        )
        return DatasetProfile(
            rows=len(frame),
            columns=columns,
            recommendations=tuple(_image_hints(len(frame), targets)),
            targets=targets,
        )
    hints: list[str] = []
    if any(column.missing_fraction for column in columns):
        hints.append("Fit imputation using training rows; retain missingness indicators.")
    if any(column.unique_count == 1 for column in columns):
        hints.append("Remove constant columns using a training-only variance check.")
    hints.append("Fit categorical vocabularies on training rows and handle unknown categories.")
    targets = tuple(
        _profile_target(frame[name], str(name), classification=classification)
        for name in target_columns
    )
    if targets:
        hints.append("Evaluate a LightGBM custom gradient and Hessian against the fixed baseline.")
        hints.extend(_target_hints(len(frame), targets, metric_id))
    distinct = _distinct_text([column for column in feature_columns if column in frame], frame)
    if distinct:
        hints.append(
            "Text columns hold mostly distinct values: "
            + ", ".join(distinct[:_NAMED_COLUMNS])
            + (f", and {len(distinct) - _NAMED_COLUMNS} more" if distinct[_NAMED_COLUMNS:] else "")
            + ". A near-unique category rarely gives LightGBM a usable split, so rewrite "
            "engineer_features to derive columns from them, such as flags for frequent "
            "tokens, lengths, and counts of repeated values, and keep what improves validation."
        )
    written = _number_text([column for column in feature_columns if column in frame], frame)
    if written:
        hints.append(
            "Text columns hold numbers: "
            + ", ".join(written[:_NAMED_COLUMNS])
            + (f", and {len(written) - _NAMED_COLUMNS} more" if written[_NAMED_COLUMNS:] else "")
            + ". LightGBM is given them as numbers, and any other value in them as missing. "
            "engineer_features receives them as the text the file holds, so convert a "
            "column before doing arithmetic on it."
        )
    return DatasetProfile(
        rows=len(frame), columns=columns, recommendations=tuple(hints), targets=targets
    )


def describe_features(
    profile: DatasetProfile,
    feature_columns: Sequence[str],
    *,
    max_characters: int = _DESCRIPTION_CHARACTERS,
) -> str:
    """List the feature columns a candidate receives, for the mutation prompt.

    Args:
        profile: Training-only profile of the candidate-visible table.
        feature_columns: Feature names in the order the candidate receives them.
        max_characters: Budget for the listed columns; a wide table is cut short.

    Returns:
        Each feature's name, pandas dtype, distinct count, and share of missing
        values, then a count of the columns that did not fit. Empty when the
        profile holds none of the named features.

    Feature engineering is written against column names and types, so the model
    that writes it has to be told them. Only aggregates are stated, never a
    row's values.
    """
    profiles = {column.name: column for column in profile.columns}
    described: list[str] = []
    used = 0
    known = [profiles[name] for name in map(str, feature_columns) if name in profiles]
    for column in known:
        missing = f", {column.missing_fraction:.1%} missing" if column.missing_fraction else ""
        item = (
            f"{column.name[:_DESCRIBED_NAME_CHARACTERS]!r} "
            f"({column.dtype}, {column.unique_count} distinct{missing})"
        )
        if used + len(item) > max_characters:
            break
        described.append(item)
        used += len(item) + 2
    if not described:
        return ""
    omitted = known[len(described) :]
    text = "; ".join(described)
    if omitted:
        kinds = Counter(column.dtype for column in omitted)
        text += (
            f"; and {len(omitted)} more columns ("
            + ", ".join(f"{count} {dtype}" for dtype, count in sorted(kinds.items()))
            + ")"
        )
    return text


def summarize_profile(profile: DatasetProfile, *, max_columns: int = 60) -> dict[str, Any]:
    """Build a prompt-sized view of a profile that stays bounded for wide tables.

    Args:
        profile: Training-only profile of the candidate-visible table.
        max_columns: Largest number of individual columns to describe.

    Returns:
        Aggregate counts for every column and details for the columns most likely
        to need preprocessing: those with missing values first, then low cardinality.
    """
    ranked = sorted(
        profile.columns,
        key=lambda column: (-column.missing_fraction, column.unique_count, column.name),
    )
    return {
        "rows": profile.rows,
        "column_count": len(profile.columns),
        "dtype_counts": dict(Counter(column.dtype for column in profile.columns)),
        "columns_with_missing_values": sum(
            column.missing_fraction > 0 for column in profile.columns
        ),
        "constant_columns": sum(column.unique_count <= 1 for column in profile.columns),
        "columns": [column.model_dump() for column in ranked[:max_columns]],
        "columns_omitted": max(0, len(profile.columns) - max_columns),
        "targets": [target.model_dump(exclude_none=True) for target in profile.targets],
        "recommendations": list(profile.recommendations),
    }


def _distinct_text(columns: Sequence[str], frame: pd.DataFrame) -> list[str]:
    """Describe text features whose values are mostly distinct across training rows.

    Text the tabular engine expands into calendar parts or reads as numbers is
    omitted, because it never becomes a category.
    """
    import pandas as pd

    from .datasets import parse_numbers, parse_timestamps

    described: list[str] = []
    for name in columns:
        series = frame[name]
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue
        observed = series.dropna().astype(str)
        unique = int(observed.nunique())
        if len(observed) < _DISTINCT_TEXT_ROWS or unique <= _DISTINCT_TEXT_FRACTION * len(observed):
            continue
        if parse_timestamps(series) is not None or parse_numbers(series) is not None:
            continue
        label = str(name)[:_NAME_CHARACTERS]
        described.append(f"{label!r} ({unique} distinct in {len(observed)} rows)")
    return described


def _number_text(columns: Sequence[str], frame: pd.DataFrame) -> list[str]:
    """Name the text features the tabular engine reads as numbers."""
    import pandas as pd

    from .datasets import parse_numbers

    return [
        repr(str(name)[:_NAME_CHARACTERS])
        for name in columns
        if (pd.api.types.is_object_dtype(frame[name]) or pd.api.types.is_string_dtype(frame[name]))
        and parse_numbers(frame[name]) is not None
    ]


def _text_hints(
    frame: pd.DataFrame,
    text_column: str,
    feature_columns: Sequence[str],
    targets: tuple[TargetProfile, ...],
    metric_id: str | None,
) -> list[str]:
    """Match guidance for a text task to its measured lengths, columns, and classes.

    Each hint names the engine whose control it describes, because a setting
    the configured engine does not accept fails the candidate.
    """
    import pandas as pd

    words = frame[text_column].dropna().astype(str).str.split().str.len()
    typical, long = (int(value) for value in words.quantile([0.5, 0.95])) if len(words) else (0, 0)
    label = text_column[:_NAME_CHARACTERS]
    hints = [
        f"Texts in {label!r} have a median of {typical} words and 95% have at most {long}. "
        "For the tfidf_linear engine, test char_ngram_max between 3 and 5: character n-grams "
        "match misspellings, inflections, and tags that whole words miss, at several times "
        "the fitting cost. For the transformer engine, a text is cut at max_length tokens, "
        "and a word is usually one to two tokens."
    ]
    others = [
        str(name)[:_NAME_CHARACTERS]
        for name in feature_columns
        if name != text_column
        and name in frame.columns
        and (pd.api.types.is_object_dtype(frame[name]) or pd.api.types.is_string_dtype(frame[name]))
    ]
    if others:
        hints.append(
            "Other feature columns also hold text: "
            + ", ".join(repr(name) for name in others[:_NAMED_COLUMNS])
            + (f", and {len(others) - _NAMED_COLUMNS} more" if others[_NAMED_COLUMNS:] else "")
            + ". The engines read the main text column alone unless told otherwise; for the "
            "tfidf_linear engine, test text_columns='all'."
        )
    metric = (metric_id or "").lower()
    for target in targets:
        share = target.minority_fraction
        if target.kind != "classification" or share is None or share >= _IMBALANCE_FRACTION:
            continue
        hints.append(
            f"Target {target.name!r} is imbalanced: its smallest of {target.class_count} classes "
            f"holds {share:.1%} of training rows. For the tfidf_linear engine, test "
            "class_weight='balanced' for ranking and label metrics; it distorts probabilities, "
            "so expect it to hurt log loss."
        )
        if target.class_count == 2 and metric in _CUTOFF_METRICS:
            hints.append(
                f"The metric scores hard labels and target {target.name!r} is imbalanced: for "
                "the tfidf_linear engine, test decision_threshold='tuned', which moves the 0.5 "
                "cutoff when out-of-fold training rows clearly favor another one."
            )
    return hints


def _image_hints(rows: int, targets: tuple[TargetProfile, ...]) -> list[str]:
    """Match guidance for a vision task to its measured image and class counts.

    Each hint names the resnet18 engine, because a setting another engine does
    not accept fails the candidate.
    """
    classes = [target for target in targets if target.kind == "classification"]
    hints = [
        f"The training table lists {rows} images. For the resnet18 engine, test "
        "learning_rate_schedule='cosine' with warmup_fraction near 0.1: the rate rises over "
        "the first steps and falls to zero by the last, where a constant rate keeps "
        "taking full steps to the end. Compare schedules at the same epochs."
    ]
    if classes:
        hints.append(
            "For the resnet18 engine, test label_smoothing near 0.1 for the class target: "
            "it keeps the model from fitting a few training images with full confidence."
        )
    per_class = min(
        (rows * target.minority_fraction for target in classes if target.minority_fraction),
        default=float(rows),
    )
    if per_class < _FEW_IMAGES:
        subject = "The smallest class has" if classes else "There are"
        hints.append(
            f"{subject} about {per_class:.0f} training images. For the resnet18 engine, test "
            "augmentation='crop', which shows a different part of each image every epoch and "
            "needs more epochs to pay off. Use 'flip', 'crop_flip', and test_time_flip only "
            "where a mirrored image keeps its label; mirrored digits, text, and left-right "
            "anatomy do not."
        )
    return hints


def _profile_target(series: pd.Series, name: str, *, classification: bool) -> TargetProfile:
    if classification:
        shares = series.astype(str).value_counts(normalize=True)
        return TargetProfile(
            name=name,
            kind="classification",
            class_count=len(shares),
            minority_fraction=float(shares.min()),
        )
    import numpy as np
    import pandas as pd

    numeric = pd.to_numeric(series, errors="coerce").dropna()
    values = numeric[numeric.abs() != float("inf")].to_numpy(dtype=float)
    if not len(values):
        return TargetProfile(name=name, kind="regression")
    centered = values - values.mean()
    spread = float(centered.std())
    skewness = float((centered**3).mean()) / spread**3 if spread > 0 else 0.0
    minimum = float(values.min())
    lower, upper = np.percentile(values, [25.0, 75.0])
    log_range: float | None = None
    if minimum > -1.0:
        log_lower, log_upper = np.percentile(np.log1p(values), [25.0, 75.0])
        log_range = float(log_upper - log_lower)
    return TargetProfile(
        name=name,
        kind="regression",
        skewness=skewness,
        minimum=minimum,
        interquartile_range=float(upper - lower),
        log_interquartile_range=log_range,
    )


def _target_hints(
    rows: int, targets: tuple[TargetProfile, ...], metric_id: str | None
) -> list[str]:
    hints: list[str] = []
    if rows < _SMALL_TABLE_ROWS:
        hints.append(
            f"Only {rows} training rows: one fit is noisy, so test folds between 3 and 5 "
            "with early_stopping_rounds."
        )
    metric = (metric_id or "").lower()
    logarithmic_metric = metric == "rmsle"
    for target in targets:
        if target.kind == "classification":
            if metric == "qwk":
                hints.append(
                    "The metric is quadratic weighted kappa, which penalizes a miss by its "
                    f"squared distance: for integer ratings in target {target.name!r}, test "
                    "decision_threshold='tuned' with folds >= 2, which replaces the most "
                    "probable rating with cutoffs on the expected rating when out-of-fold "
                    "training rows clearly favor them."
                )
            share = target.minority_fraction
            if share is not None and share < _IMBALANCE_FRACTION:
                hints.append(
                    f"Target {target.name!r} is imbalanced: its smallest of {target.class_count} "
                    f"classes holds {share:.1%} of training rows. Use folds >= 2 so every "
                    "stratified fold trains on minority rows, tune min_child_samples, and "
                    "test class_weight='balanced' for ranking and label metrics; it distorts "
                    "probabilities, so expect it to hurt log loss."
                )
                if target.class_count == 2 and metric in _CUTOFF_METRICS:
                    hints.append(
                        f"The metric scores hard labels and target {target.name!r} is "
                        "imbalanced: test decision_threshold='tuned' with folds >= 2, which "
                        "moves the 0.5 cutoff when out-of-fold training rows clearly favor "
                        "another one."
                    )
            continue
        transformable = target.minimum is not None and target.minimum > -1.0
        logarithmic = False
        if transformable and logarithmic_metric:
            logarithmic = True
            hints.append(
                f"The metric is RMSLE: test target_transform='log1p' for target {target.name!r}, "
                "which fits the logarithmic error directly."
            )
        elif metric in _RELATIVE_METRICS and target.minimum is not None and target.minimum >= 0:
            logarithmic = True
            hints.append(
                f"The metric is {_RELATIVE_METRICS[metric]}, which scores error relative to "
                f"the value: test target_transform='log1p' for target {target.name!r}, which "
                "fits ratios instead of differences."
            )
        elif target.skewness is not None and target.skewness > _SKEWNESS_LIMIT:
            logarithmic = transformable
            remedy = "target_transform='log1p' and " if transformable else ""
            counted = ""
            if target.minimum is not None and target.minimum >= 0.0:
                counted = (
                    " It is never negative, so also test the tweedie objective with "
                    "target_transform='none': it fits the logarithm of the mean and still "
                    "predicts the mean, which the logarithmic transform does not."
                )
            hints.append(
                f"Target {target.name!r} is right-skewed (skewness {target.skewness:.2f}): test "
                f"{remedy}the pseudo_huber or smooth_l1 objective against squared error.{counted}"
            )
        if target.interquartile_range:
            hints.append(_scale_hint(target, logarithmic=logarithmic))
    return hints


def _scale_hint(target: TargetProfile, *, logarithmic: bool) -> str:
    """State the target's spread, which a custom objective's scale must be matched to."""
    transformed = ""
    if logarithmic and target.log_interquartile_range:
        transformed = (
            " Under the logarithmic transform the units are logarithmic, where that range "
            f"is {target.log_interquartile_range:.3g}."
        )
    return (
        f"The middle half of target {target.name!r} spans {target.interquartile_range:.3g}. "
        "The delta, epsilon, and smoothing of a custom objective are in target units: start "
        "them near that range, because a value far below the typical residual leaves almost "
        f"no curvature and the fit overshoots.{transformed}"
    )
