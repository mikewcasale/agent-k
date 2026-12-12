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
    "describe_columns",
    "profile_training_data",
    "summarize_profile",
)

_SMALL_TABLE_ROWS: Final[int] = 5_000
_IMBALANCE_FRACTION: Final[float] = 0.2
_SKEWNESS_LIMIT: Final[float] = 1.0
_CUTOFF_METRICS: Final[frozenset[str]] = frozenset({"accuracy", "balancedaccuracy", "f1", "mcc"})
"""Label metrics, in lowercase, for which a binary decision cutoff can be tuned."""

_SPARSE_TEXT_FRACTION: Final[float] = 0.05
_SPARSE_TEXT_VALUES: Final[int] = 10
"""Text is profiled by word when it has at least this many distinct values and
they exceed this share of its observed rows, fewer than twenty rows per value."""

_TOKEN_SAMPLE_ROWS: Final[int] = 20_000
_TOKEN_ROW_FRACTION: Final[float] = 0.02
_TOKEN_COUNT: Final[int] = 8
_TOKEN_CHARACTERS: Final[int] = 24
_NAME_CHARACTERS: Final[int] = 60
_COLUMN_NOTE_CHARACTERS: Final[int] = 200


class ColumnProfile(BaseModel):
    """Observable characteristics of one training column."""

    model_config = ConfigDict(frozen=True)
    name: str
    dtype: str
    missing_fraction: float = Field(ge=0, le=1)
    unique_count: int = Field(ge=0)
    median_length: float | None = Field(default=None, ge=0)
    """Median character count of a text column's observed values."""
    frequent_tokens: tuple[str, ...] = ()
    """Words shared by many rows of a mostly distinct text feature, most common first."""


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


class DatasetProfile(BaseModel):
    """A compact profile containing no individual row values or hidden labels."""

    model_config = ConfigDict(frozen=True)
    rows: int = Field(ge=1)
    columns: tuple[ColumnProfile, ...]
    recommendations: tuple[str, ...]
    targets: tuple[TargetProfile, ...] = ()


def profile_training_data(
    frame: pd.DataFrame,
    *,
    target_columns: Sequence[str] = (),
    classification: bool = False,
    metric_id: str | None = None,
) -> DatasetProfile:
    """Summarize training data without examining validation or acceptance rows.

    Args:
        frame: Candidate-visible training rows, including their target columns.
        target_columns: Targets to profile for tabular LightGBM guidance; none
            leaves the profile limited to column characteristics.
        classification: Whether the targets are class labels rather than values.
        metric_id: Trusted competition metric, used to match guidance to the objective.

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
        _profile_column(frame[name], str(name), feature=name not in target_columns)
        for name in frame.columns
    )
    hints: list[str] = []
    if any(column.missing_fraction for column in columns):
        hints.append("Fit imputation using training rows; retain missingness indicators.")
    if any(column.unique_count == 1 for column in columns):
        hints.append("Remove constant columns using a training-only variance check.")
    hints.append("Fit categorical vocabularies on training rows and handle unknown categories.")
    hints.append("Evaluate a LightGBM custom gradient and Hessian against the fixed baseline.")
    targets = tuple(
        _profile_target(frame[name], str(name), classification=classification)
        for name in target_columns
    )
    if targets:
        hints.extend(_target_hints(len(frame), targets, metric_id))
    return DatasetProfile(
        rows=len(frame), columns=columns, recommendations=tuple(hints), targets=targets
    )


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
        "columns": [column.model_dump(exclude_defaults=True) for column in ranked[:max_columns]],
        "columns_omitted": max(0, len(profile.columns) - max_columns),
        "targets": [target.model_dump(exclude_none=True) for target in profile.targets],
        "recommendations": list(profile.recommendations),
    }


def describe_columns(
    profile: DatasetProfile,
    feature_columns: Sequence[str],
    *,
    max_columns: int = 40,
) -> tuple[str, ...]:
    """Describe the feature columns a candidate's feature engineering receives.

    Args:
        profile: Training-only profile of the candidate-visible table.
        feature_columns: Columns passed to feature engineering, in table order.
        max_columns: Largest number of columns to describe.

    Returns:
        One bounded line per column: its type, missing share, distinct count, and
        for mostly distinct text its length and the words many rows share. Such
        text leads, then columns with missing values, because a tree model gets
        the least from those as supplied.
    """
    wanted = set(feature_columns)
    ranked = sorted(
        (column for column in profile.columns if column.name in wanted),
        key=lambda column: (
            not column.frequent_tokens and column.median_length is None,
            -column.missing_fraction,
        ),
    )
    notes: list[str] = []
    for column in ranked[:max_columns]:
        parts = [column.dtype]
        if column.missing_fraction > 0:
            parts.append(f"{column.missing_fraction:.1%} missing")
        parts.append(f"{column.unique_count} distinct of {profile.rows} rows")
        if column.median_length is not None:
            parts.append(f"median {column.median_length:.0f} characters")
        if column.frequent_tokens:
            parts.append("common words " + " ".join(column.frequent_tokens))
        name = " ".join(column.name.split())[:_NAME_CHARACTERS]
        notes.append(f"{name}: {', '.join(parts)}"[:_COLUMN_NOTE_CHARACTERS])
    return tuple(notes)


def _profile_column(series: pd.Series, name: str, *, feature: bool) -> ColumnProfile:
    """Profile one column; only mostly distinct text features are read by token."""
    import pandas as pd

    unique_count = int(series.nunique())
    median_length: float | None = None
    tokens: tuple[str, ...] = ()
    textual = pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)
    observed = series.dropna()
    sparse = unique_count >= max(_SPARSE_TEXT_VALUES, _SPARSE_TEXT_FRACTION * len(observed))
    if feature and textual and sparse:
        sample = observed.iloc[:: max(1, len(observed) // _TOKEN_SAMPLE_ROWS)].astype(str)
        median_length = float(sample.str.len().median())
        tokens = _frequent_tokens(sample)
    return ColumnProfile(
        name=name,
        dtype=str(series.dtype),
        missing_fraction=float(series.isna().mean()),
        unique_count=unique_count,
        median_length=median_length,
        frequent_tokens=tokens,
    )


def _frequent_tokens(text: pd.Series) -> tuple[str, ...]:
    """Return the words that appear in the largest share of rows, when any is common.

    Only alphabetic words are counted, each once per row, so a result describes
    vocabulary shared across rows and never reproduces one row's value.
    """
    words = text.str.lower().str.findall(r"[^\W\d_]{2,}")
    counts = Counter(word for row in words for word in set(row))
    required = max(2, int(_TOKEN_ROW_FRACTION * len(text)))
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return tuple(
        word[:_TOKEN_CHARACTERS] for word, count in ranked[:_TOKEN_COUNT] if count >= required
    )


def _profile_target(series: pd.Series, name: str, *, classification: bool) -> TargetProfile:
    if classification:
        shares = series.astype(str).value_counts(normalize=True)
        return TargetProfile(
            name=name,
            kind="classification",
            class_count=len(shares),
            minority_fraction=float(shares.min()),
        )
    import pandas as pd

    numeric = pd.to_numeric(series, errors="coerce").dropna()
    values = numeric[numeric.abs() != float("inf")].to_numpy(dtype=float)
    if not len(values):
        return TargetProfile(name=name, kind="regression")
    centered = values - values.mean()
    spread = float(centered.std())
    skewness = float((centered**3).mean()) / spread**3 if spread > 0 else 0.0
    return TargetProfile(
        name=name,
        kind="regression",
        skewness=skewness,
        minimum=float(values.min()),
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
    logarithmic_metric = (metric_id or "").lower() == "rmsle"
    for target in targets:
        if target.kind == "classification":
            share = target.minority_fraction
            if share is not None and share < _IMBALANCE_FRACTION:
                hints.append(
                    f"Target {target.name!r} is imbalanced: its smallest of {target.class_count} "
                    f"classes holds {share:.1%} of training rows. Use folds >= 2 so every "
                    "stratified fold trains on minority rows, tune min_child_samples, and "
                    "test class_weight='balanced' for ranking and label metrics; it distorts "
                    "probabilities, so expect it to hurt log loss."
                )
                if target.class_count == 2 and (metric_id or "").lower() in _CUTOFF_METRICS:
                    hints.append(
                        f"The metric scores hard labels and target {target.name!r} is "
                        "imbalanced: test decision_threshold='tuned' with folds >= 2, which "
                        "moves the 0.5 cutoff when out-of-fold training rows clearly favor "
                        "another one."
                    )
            continue
        transformable = target.minimum is not None and target.minimum > -1.0
        if transformable and logarithmic_metric:
            hints.append(
                f"The metric is RMSLE: test target_transform='log1p' for target {target.name!r}, "
                "which fits the logarithmic error directly."
            )
        elif target.skewness is not None and target.skewness > _SKEWNESS_LIMIT:
            remedy = "target_transform='log1p' and " if transformable else ""
            hints.append(
                f"Target {target.name!r} is right-skewed (skewness {target.skewness:.2f}): test "
                f"{remedy}the pseudo_huber or smooth_l1 objective against squared error."
            )
    return hints
