"""Trusted split preparation and host-side candidate evaluation for AGENT-K.

(c) Mike Casale 2025.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import json
import math
import os
import shutil
import time
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Literal, Self, cast

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator
from sklearn.model_selection import train_test_split

from .data import DatasetBundle, load_dataset, read_identified_table
from .datasets import (
    DataAsset,
    DataModality,
    DatasetManifest,
    ProblemType,
    TaskKind,
    file_sha256,
    labeled_rows,
    parse_timestamps,
    read_table,
    sample_spelling,
)
from .metrics import (
    MetricDirection,
    MetricId,
    PredictionKind,
    metric_spec,
    prediction_columns,
    score_predictions,
    validate_prediction_values,
)

__all__ = (
    "CandidateEngine",
    "CandidateResult",
    "CandidateSpec",
    "CandidateStatus",
    "EvaluationRequest",
    "EvaluationResult",
    "LearningRateSchedule",
    "PreparedSplit",
    "PreparedSplitSet",
    "SplitRole",
    "SubmissionArtifact",
    "build_candidate_spec",
    "build_submission_spec",
    "check_submission_template",
    "evaluate_candidate",
    "hyperparameter_schema",
    "learning_rate_factor",
    "load_candidate_dataset",
    "materialize_trusted_splits",
    "write_submission",
    "write_candidate_predictions",
)

_HOLDOUT_CLASS_ROWS: Final[int] = 3
"""Fewest rows a class needs to appear in training and in both trusted holdouts."""

_UNSTRATIFIED_FRACTION: Final[float] = 0.1
"""Share of rows, or of rows per combination, past which several class targets are shuffled."""

_GROUP_COUNT: Final[int] = 10
"""Fewest training groups from which two holdouts of whole groups are drawn."""

_GROUP_ROWS: Final[float] = 2.0
"""Fewest training rows a group holds on average for its column to name groups."""

_EXACT_INTEGER_LIMIT: Final[float] = 2.0**53
"""Magnitude below which every whole number is exactly representable as a float."""

_GROUP_DRAWS: Final[int] = 20
"""Orders of the groups tried before a class target is split at random instead."""

_Rows = np.ndarray[Any, Any]
"""Positions of rows in a table."""

LearningRateSchedule = Literal["constant", "linear", "cosine"]
"""How a gradient-trained candidate changes its learning rate after warmup.

A plain alias keeps the choices inline in each engine's hyperparameter schema.
"""


class CandidateEngine(StrEnum):
    """Supported concrete candidate implementations."""

    LIGHTGBM = "lightgbm"
    KUMO = "kumo"
    RESNET18 = "resnet18"
    TFIDF_LINEAR = "tfidf_linear"
    TRANSFORMER = "transformer"


class CandidateStatus(StrEnum):
    """Terminal candidate execution states."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"


class SplitRole(StrEnum):
    """Trusted holdout purposes."""

    VALIDATION = "validation"
    ACCEPTANCE = "acceptance"


class CandidateSpec(BaseModel):
    """Complete sandbox input contract, intentionally excluding hidden labels."""

    model_config = ConfigDict(frozen=True, strict=True)

    schema_version: str = "1.0"
    candidate_id: str = Field(min_length=1, max_length=200, pattern=r"^[A-Za-z0-9._-]+$")
    problem_type: ProblemType
    engine: CandidateEngine
    metric_id: MetricId
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    train_path: str
    predict_path: str
    train_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    predict_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    train_row_count: int = Field(gt=0)
    predict_row_count: int = Field(gt=0)
    id_columns: tuple[str, ...]
    target_columns: tuple[str, ...]
    feature_columns: tuple[str, ...]
    class_labels: tuple[str, ...] = ()
    image_column: str | None = None
    train_image_root: str | None = None
    predict_image_root: str | None = None
    text_column: str | None = None
    hyperparameters: dict[str, JsonValue] = Field(default_factory=dict)
    offline_assets: dict[str, str] = Field(default_factory=dict)
    row_identifier_start: Literal[0, 1] | None = None
    """First row's number when the tables hold no identifier and rows are numbered instead."""
    image_identifier_suffix: str | None = None
    """Suffix that turns an identifier into its image's file name, when no column names images."""
    identifier_feature: str | None = None
    """Feature column that repeats an identifier which is a date or time."""

    @model_validator(mode="after")
    def validate_engine_and_problem(self) -> Self:
        """Reject engine, modality, and task combinations that cannot execute."""
        engines = {
            DataModality.TABULAR: {CandidateEngine.LIGHTGBM, CandidateEngine.KUMO},
            DataModality.VISION: {CandidateEngine.RESNET18},
            DataModality.TEXT: {
                CandidateEngine.TFIDF_LINEAR,
                CandidateEngine.TRANSFORMER,
            },
        }
        if self.engine not in engines[self.problem_type.modality]:
            raise ValueError(
                f"engine {self.engine.value} does not support {self.problem_type.value}"
            )
        if self.problem_type.task is TaskKind.CLASSIFICATION and not self.class_labels:
            raise ValueError("classification candidates require class_labels")
        if self.engine is CandidateEngine.KUMO and len(self.target_columns) != 1:
            raise ValueError("Kumo supports exactly one target column")
        if Path(self.train_path).is_absolute() or Path(self.predict_path).is_absolute():
            raise ValueError("candidate data paths must be relative to the input root")
        image_roots = (self.train_image_root, self.predict_image_root)
        if any(root is not None and Path(root).is_absolute() for root in image_roots):
            raise ValueError("candidate image roots must be relative to the input root")
        if any(Path(path).is_absolute() for path in self.offline_assets.values()):
            raise ValueError("offline asset paths must be relative to the input root")
        return self


class CandidateResult(BaseModel):
    """Sandbox result metadata; prediction content remains a separate artifact."""

    model_config = ConfigDict(frozen=True, strict=True)

    schema_version: str = "1.0"
    candidate_id: str
    status: CandidateStatus
    predictions_path: str | None = None
    predictions_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    row_count: int | None = Field(default=None, ge=0)
    prediction_columns: tuple[str, ...] = ()
    duration_seconds: float = Field(ge=0.0)
    diagnostics: dict[str, JsonValue] = Field(default_factory=dict)
    error: str | None = None

    @model_validator(mode="after")
    def validate_terminal_payload(self) -> Self:
        """Require complete artifacts on success and an explanation on failure."""
        artifacts = (
            self.predictions_path,
            self.predictions_sha256,
            self.row_count,
        )
        if self.status is CandidateStatus.SUCCEEDED and any(value is None for value in artifacts):
            raise ValueError("successful candidates require a complete prediction artifact")
        if self.status is CandidateStatus.FAILED and not self.error:
            raise ValueError("failed candidates require an error message")
        return self


class EvaluationRequest(BaseModel):
    """Host-only trusted evaluation request."""

    model_config = ConfigDict(frozen=True, strict=True)

    schema_version: str = "1.0"
    candidate_result: CandidateResult
    metric_id: MetricId
    prediction_root: str
    trusted_labels_path: str
    id_columns: tuple[str, ...]
    target_columns: tuple[str, ...]
    class_labels: tuple[str, ...] = ()


class EvaluationResult(BaseModel):
    """Validated trusted score and its immutable evidence."""

    model_config = ConfigDict(frozen=True, strict=True)

    schema_version: str = "1.0"
    candidate_id: str
    metric_id: MetricId
    direction: MetricDirection
    score: float
    row_count: int = Field(gt=0)
    predictions_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    validated_columns: tuple[str, ...]
    duration_seconds: float = Field(ge=0.0)


class PreparedSplit(BaseModel):
    """Materialized candidate input paired with a host-only label location."""

    model_config = ConfigDict(frozen=True, strict=True)

    role: SplitRole
    candidate_input_root: str
    trusted_labels_path: str
    manifest: DatasetManifest


class PreparedSplitSet(BaseModel):
    """Disjoint validation and acceptance split contracts."""

    model_config = ConfigDict(frozen=True, strict=True)

    validation: PreparedSplit
    acceptance: PreparedSplit
    ordered_by: str | None = None
    """Date or time feature in which every prediction row comes after every training row.

    When set, each holdout is the latest rows of its split by this feature
    instead of a random draw, so a candidate is scored as the competition
    scores it: on rows later than any it was fitted on.
    """
    grouped_by: str | None = None
    """Feature whose values no prediction row shares with any training row.

    When set, each holdout is whole groups of training rows that share a value
    of this feature, so a candidate is scored as the competition scores it: on
    groups it was not fitted on.
    """


class SubmissionArtifact(BaseModel):
    """Immutable evidence for a sample-template-compatible submission."""

    model_config = ConfigDict(frozen=True, strict=True)

    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    row_count: int = Field(gt=0)
    columns: tuple[str, ...]


def build_candidate_spec(
    split: PreparedSplit,
    *,
    candidate_id: str,
    engine: CandidateEngine,
    metric_id: MetricId,
    seed: int = 42,
    hyperparameters: dict[str, JsonValue] | None = None,
    offline_assets: dict[str, str] | None = None,
) -> CandidateSpec:
    """Build a sandbox candidate contract from one prepared split."""
    manifest = split.manifest
    return CandidateSpec(
        candidate_id=candidate_id,
        problem_type=manifest.problem_type,
        engine=engine,
        metric_id=metric_id,
        seed=seed,
        train_path=manifest.train.path,
        predict_path=manifest.predict.path,
        train_sha256=manifest.train.sha256,
        predict_sha256=manifest.predict.sha256,
        train_row_count=manifest.train.row_count or 0,
        predict_row_count=manifest.predict.row_count or 0,
        id_columns=manifest.id_columns,
        target_columns=manifest.target_columns,
        feature_columns=manifest.feature_columns,
        class_labels=manifest.class_labels,
        image_column=manifest.image_column,
        train_image_root=manifest.train_image_root,
        predict_image_root=manifest.predict_image_root,
        text_column=manifest.text_column,
        hyperparameters=hyperparameters or {},
        offline_assets=offline_assets or {},
        row_identifier_start=manifest.row_identifier_start,
        image_identifier_suffix=manifest.image_identifier_suffix,
        identifier_feature=manifest.identifier_feature,
    )


def build_submission_spec(
    manifest: DatasetManifest,
    *,
    candidate_id: str,
    engine: CandidateEngine,
    metric_id: MetricId,
    seed: int = 42,
    hyperparameters: dict[str, JsonValue] | None = None,
    offline_assets: dict[str, str] | None = None,
) -> CandidateSpec:
    """Build a final full-training/unlabeled-test candidate contract."""
    if manifest.train.row_count is None or manifest.predict.row_count is None:
        raise ValueError("submission assets require known row counts")
    return CandidateSpec(
        candidate_id=candidate_id,
        problem_type=manifest.problem_type,
        engine=engine,
        metric_id=metric_id,
        seed=seed,
        train_path=manifest.train.path,
        predict_path=manifest.predict.path,
        train_sha256=manifest.train.sha256,
        predict_sha256=manifest.predict.sha256,
        train_row_count=manifest.train.row_count,
        predict_row_count=manifest.predict.row_count,
        id_columns=manifest.id_columns,
        target_columns=manifest.target_columns,
        feature_columns=manifest.feature_columns,
        class_labels=manifest.class_labels,
        image_column=manifest.image_column,
        train_image_root=manifest.train_image_root,
        predict_image_root=manifest.predict_image_root,
        text_column=manifest.text_column,
        hyperparameters=hyperparameters or {},
        offline_assets=offline_assets or {},
        row_identifier_start=manifest.row_identifier_start,
        image_identifier_suffix=manifest.image_identifier_suffix,
        identifier_feature=manifest.identifier_feature,
    )


def hyperparameter_schema(model: type[BaseModel]) -> str:
    """Render a validated configuration model as a compact prompt-ready JSON schema.

    Args:
        model: Pydantic model that validates one engine's hyperparameters.

    Returns:
        Sorted JSON of each field's type, default, and bounds, with enum members
        listed under ``$defs``.
    """
    schema = model.model_json_schema()
    properties: dict[str, Any] = {
        name: {key: value for key, value in field.items() if key != "title"}
        for name, field in schema["properties"].items()
    }
    if "$defs" in schema:
        properties["$defs"] = {
            name: definition.get("enum", definition) for name, definition in schema["$defs"].items()
        }
    return json.dumps(properties, separators=(",", ":"), sort_keys=True)


def learning_rate_factor(
    step: int,
    steps: int,
    *,
    schedule: LearningRateSchedule,
    warmup_fraction: float,
) -> float:
    """Return the share of the configured learning rate one training step uses.

    Args:
        step: Training steps already taken.
        steps: Training steps in the whole run.
        schedule: ``constant`` holds the rate. ``linear`` lowers it evenly to
            zero by the last step. ``cosine`` lowers it there along a half
            cosine, slowly at first and at the end.
        warmup_fraction: Share of the run over which the rate first rises.

    Returns:
        A factor above zero and at most one. The rate rises evenly over the
        warmup steps, so the first step already trains, and reaches the
        configured rate on the step after them.
    """
    warmup = int(steps * warmup_fraction)
    if step < warmup:
        return (step + 1) / (warmup + 1)
    if schedule == "constant":
        return 1.0
    remaining = max(steps - step, 1) / max(steps - warmup, 1)
    if schedule == "linear":
        return remaining
    return 0.5 * (1.0 - math.cos(math.pi * remaining))


def load_candidate_dataset(spec: CandidateSpec, input_root: Path) -> DatasetBundle:
    """Load candidate-visible data and verify it against the sandbox contract."""
    train_path = _safe_artifact_path(input_root, spec.train_path)
    predict_path = _safe_artifact_path(input_root, spec.predict_path)
    manifest = DatasetManifest(
        problem_type=spec.problem_type,
        train=DataAsset(
            path=spec.train_path,
            sha256=spec.train_sha256,
            size_bytes=train_path.stat().st_size,
            row_count=spec.train_row_count,
            columns=(*spec.id_columns, *spec.feature_columns, *spec.target_columns),
        ),
        predict=DataAsset(
            path=spec.predict_path,
            sha256=spec.predict_sha256,
            size_bytes=predict_path.stat().st_size,
            row_count=spec.predict_row_count,
            columns=(*spec.id_columns, *spec.feature_columns),
        ),
        id_columns=spec.id_columns,
        target_columns=spec.target_columns,
        feature_columns=spec.feature_columns,
        image_column=spec.image_column,
        train_image_root=spec.train_image_root,
        predict_image_root=spec.predict_image_root,
        text_column=spec.text_column,
        class_labels=spec.class_labels,
        metric_id=spec.metric_id.value,
        row_identifier_start=spec.row_identifier_start,
        image_identifier_suffix=spec.image_identifier_suffix,
        identifier_feature=spec.identifier_feature,
    )
    bundle = load_dataset(manifest, input_root)
    train_rows = len(bundle.train) + bundle.unlabeled_rows
    if train_rows != spec.train_row_count or len(bundle.predict) != spec.predict_row_count:
        raise ValueError("candidate data row counts do not match the signed specification")
    return bundle


def materialize_trusted_splits(
    manifest: DatasetManifest,
    dataset_root: Path,
    candidate_root: Path,
    trusted_root: Path,
    *,
    validation_fraction: float = 0.2,
    acceptance_fraction: float = 0.2,
    seed: int = 42,
) -> PreparedSplitSet:
    """Create disjoint tuning and acceptance inputs with host-only labels.

    The validation candidate trains on the fit partition. The acceptance
    candidate trains on all non-acceptance rows, including validation rows,
    but neither candidate input contains its own holdout labels.

    Training rows that lack a target are in no partition, because they can be
    neither fitted nor scored.

    Rows of a class with fewer than three rows cannot be stratified across
    training and two holdouts. They are kept in both training partitions, so
    every candidate still sees every class, and neither holdout scores them.

    When every prediction row comes after every training row in a date or time
    feature, the rows are not drawn at random. The acceptance holdout is the
    latest training rows, the validation holdout the rows before them, and each
    candidate is fitted on the rows earlier than its holdout.

    Otherwise, when a feature groups the training rows and no prediction row
    shares a group with any of them, each holdout is whole groups drawn at
    random, and each candidate is fitted on the other groups.
    """
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    if not 0.0 < acceptance_fraction < 1.0:
        raise ValueError("acceptance_fraction must be between zero and one")
    if validation_fraction + acceptance_fraction >= 1.0:
        raise ValueError("validation and acceptance fractions must sum to less than one")
    _validate_separate_roots(candidate_root, trusted_root)
    table = read_identified_table(_safe_artifact_path(dataset_root, manifest.train.path), manifest)
    source = labeled_rows(table, manifest.target_columns)
    notes: tuple[str, ...] = ()
    if len(source) != len(table):
        notes = (f"{len(table) - len(source)} training rows lack a target and are unused",)
    ordered = _latest_row_partitions(
        source, manifest, dataset_root, validation_fraction, acceptance_fraction
    )
    grouped = (
        _unseen_group_partitions(
            source, manifest, dataset_root, validation_fraction, acceptance_fraction, seed
        )
        if ordered is None
        else None
    )
    ordered_by: str | None = None
    grouped_by: str | None = None
    if ordered is not None:
        ordered_by, fit, validation, acceptance = ordered
        development = np.sort(np.concatenate((fit, validation)))
        notes = (
            *notes,
            f"every prediction row comes after every training row in {ordered_by!r}, so each "
            "holdout is the latest rows",
        )
    elif grouped is not None:
        grouped_by, fit, validation, acceptance = grouped
        development = np.sort(np.concatenate((fit, validation)))
        notes = (
            *notes,
            f"no prediction row shares a value of {grouped_by!r} with a training row, so each "
            "holdout is whole groups of it",
        )
    else:
        fit, validation, development, acceptance, retained = _shuffled_partitions(
            source, manifest, validation_fraction, acceptance_fraction, seed
        )
        if retained:
            notes = (
                *notes,
                f"{retained} rows of classes with fewer than three rows are kept in training",
            )
    candidate_root.mkdir(parents=True, exist_ok=True)
    trusted_root.mkdir(parents=True, exist_ok=True)
    validation_split = _materialize_split(
        SplitRole.VALIDATION,
        source.iloc[fit],
        source.iloc[validation],
        manifest,
        dataset_root,
        candidate_root,
        trusted_root,
        notes,
    )
    acceptance_split = _materialize_split(
        SplitRole.ACCEPTANCE,
        source.iloc[development],
        source.iloc[acceptance],
        manifest,
        dataset_root,
        candidate_root,
        trusted_root,
        notes,
    )
    return PreparedSplitSet(
        validation=validation_split,
        acceptance=acceptance_split,
        ordered_by=ordered_by,
        grouped_by=grouped_by,
    )


def evaluate_candidate(request: EvaluationRequest) -> EvaluationResult:
    """Validate and score a candidate artifact against inaccessible labels."""
    started = time.monotonic()
    result = request.candidate_result
    if result.status is not CandidateStatus.SUCCEEDED:
        raise ValueError(f"candidate did not succeed: {result.error}")
    assert result.predictions_path is not None
    assert result.predictions_sha256 is not None
    predictions_path = _safe_artifact_path(
        Path(request.prediction_root),
        result.predictions_path,
    )
    actual_digest = file_sha256(predictions_path)
    if actual_digest != result.predictions_sha256:
        raise ValueError("prediction artifact digest does not match candidate result")

    expected_predictions = prediction_columns(
        request.metric_id,
        request.target_columns,
        request.class_labels,
    )
    expected_columns = (*request.id_columns, *expected_predictions)
    prediction_frame = _read_evaluation_csv(predictions_path)
    if result.row_count != len(prediction_frame):
        raise ValueError("prediction row count differs from candidate result metadata")
    if result.prediction_columns != expected_predictions:
        raise ValueError("prediction columns differ from candidate result metadata")
    trusted_frame = pd.read_csv(
        request.trusted_labels_path,
        dtype={column: str for column in request.id_columns},
        # Only an empty field is missing, so the class ``None`` is read as written.
        keep_default_na=False,
        na_values=[""],
    )
    trusted_columns = (*request.id_columns, *request.target_columns)
    _require_exact_columns(prediction_frame, expected_columns, "prediction")
    _require_exact_columns(trusted_frame, trusted_columns, "trusted label")
    if prediction_frame.loc[:, list(expected_predictions)].isna().any(axis=None):
        raise ValueError("prediction values contain missing values")
    if trusted_frame.loc[:, list(request.target_columns)].isna().any(axis=None):
        raise ValueError("trusted labels contain missing values")
    if request.class_labels:
        trusted_classes = {
            label
            for column in request.target_columns
            for label in trusted_frame[column].astype(str)
        }
        unknown_classes = trusted_classes - set(request.class_labels)
        if unknown_classes:
            raise ValueError(
                f"trusted labels are outside declared classes: {sorted(unknown_classes)}"
            )
    if metric_spec(request.metric_id).prediction_kind is PredictionKind.LABEL:
        observed = set(prediction_frame.loc[:, expected_predictions[0]].astype(str))
        unknown = observed - set(request.class_labels)
        if unknown:
            raise ValueError(f"prediction labels are outside declared classes: {sorted(unknown)}")
    _validate_evaluation_ids(prediction_frame, trusted_frame, request.id_columns)
    aligned = prediction_frame.set_index(list(request.id_columns)).loc[
        trusted_frame.set_index(list(request.id_columns)).index
    ]
    score = score_predictions(
        request.metric_id,
        trusted_frame.loc[:, list(request.target_columns)].to_numpy(),
        aligned.loc[:, list(expected_predictions)].to_numpy(),
        class_labels=request.class_labels,
    )
    if not np.isfinite(score):
        raise ValueError("trusted metric produced a non-finite score")
    return EvaluationResult(
        candidate_id=result.candidate_id,
        metric_id=request.metric_id,
        direction=metric_spec(request.metric_id).direction,
        score=score,
        row_count=len(trusted_frame),
        predictions_sha256=actual_digest,
        validated_columns=expected_columns,
        duration_seconds=time.monotonic() - started,
    )


def write_candidate_predictions(
    spec: CandidateSpec,
    predict_ids: pd.DataFrame,
    predictions: pd.DataFrame,
    output_root: Path,
    *,
    started: float,
    diagnostics: dict[str, JsonValue] | None = None,
) -> CandidateResult:
    """Validate and atomically describe a candidate prediction artifact."""
    expected_values = prediction_columns(
        spec.metric_id,
        spec.target_columns,
        spec.class_labels,
    )
    _require_exact_columns(predict_ids, spec.id_columns, "candidate ID")
    _require_exact_columns(predictions, expected_values, "candidate prediction")
    if len(predict_ids) != spec.predict_row_count or len(predictions) != len(predict_ids):
        raise ValueError("candidate prediction row count does not match the specification")
    if predict_ids.isna().any(axis=None) or predict_ids.duplicated().any():
        raise ValueError("candidate prediction IDs must be non-null and unique")
    values = predictions.to_numpy()
    validate_prediction_values(
        values,
        spec.metric_id,
        class_count=len(spec.class_labels) or None,
        target_count=len(expected_values) if len(spec.class_labels) == 2 else 1,
    )
    if metric_spec(spec.metric_id).prediction_kind is PredictionKind.LABEL:
        observed = set(predictions.iloc[:, 0].astype(str))
        unknown = observed - set(spec.class_labels)
        if unknown:
            raise ValueError(f"prediction labels are outside declared classes: {sorted(unknown)}")
    output_root.mkdir(parents=True, exist_ok=True)
    output_path = output_root / "predictions.csv"
    if output_path.exists():
        raise FileExistsError(f"prediction artifact already exists: {output_path}")
    artifact = pd.concat(
        (predict_ids.reset_index(drop=True), predictions.reset_index(drop=True)),
        axis=1,
    )
    temporary = output_root / ".predictions.csv.tmp"
    artifact.to_csv(temporary, index=False)
    temporary.replace(output_path)
    digest = file_sha256(output_path)
    return CandidateResult(
        candidate_id=spec.candidate_id,
        status=CandidateStatus.SUCCEEDED,
        predictions_path=output_path.relative_to(output_root).as_posix(),
        predictions_sha256=digest,
        row_count=len(artifact),
        prediction_columns=expected_values,
        duration_seconds=time.monotonic() - started,
        diagnostics=diagnostics or {},
    )


def check_submission_template(manifest: DatasetManifest, *, metric_id: MetricId) -> None:
    """Confirm, before any candidate runs, that a submission file can be written.

    Args:
        manifest: Discovered dataset contract, including the sample submission's columns.
        metric_id: Trusted competition metric, which fixes the prediction columns.

    Raises:
        ValueError: The competition ships no sample submission, the sample lacks
            an identifier column, its row count differs from the prediction
            table's, its output columns cannot be matched to the predictions, or
            several class targets are asked of an engine or metric that cannot
            score them together.

    ``write_submission`` enforces the same conditions, but only after the search
    has spent its whole budget. They depend on the competition's files alone, so
    a mission that cannot end in a submission file is stopped when it starts.
    """
    if manifest.sample_submission is None:
        raise ValueError("a sample submission is required for unambiguous final mapping")
    if (
        len(manifest.target_columns) > 1
        and manifest.class_labels
        and manifest.problem_type.modality is DataModality.VISION
    ):
        raise ValueError(
            "several class targets are supported for tabular and text data, not for images"
        )
    sample = manifest.sample_submission
    identifiers = _sample_identifiers(manifest, sample.columns)
    if sample.row_count != manifest.predict.row_count:
        raise ValueError(
            f"sample submission has {sample.row_count} rows but the prediction table has "
            f"{manifest.predict.row_count}"
        )
    outputs = tuple(column for column in sample.columns if column not in identifiers)
    if not outputs:
        raise ValueError("sample submission has no output columns")
    _submission_column_map(
        prediction_columns(metric_id, manifest.target_columns, manifest.class_labels),
        outputs,
        manifest,
        metric_id,
    )


def write_submission(
    prediction_path: Path,
    manifest: DatasetManifest,
    dataset_root: Path,
    destination: Path,
    *,
    metric_id: MetricId | None = None,
) -> SubmissionArtifact:
    """Map internal predictions into the exact sample-submission schema.

    IDs are aligned to the sample template rather than trusted by row position.
    Probability columns are mapped only when class semantics can be proven;
    ambiguous same-width schemas are rejected. A class label that is a whole
    number is written without a decimal point where the sample writes whole
    numbers.
    """
    if manifest.sample_submission is None:
        raise ValueError("a sample submission is required for unambiguous final mapping")
    if destination.exists():
        raise FileExistsError(f"submission destination already exists: {destination}")
    resolved_metric = metric_id or (
        MetricId(manifest.metric_id) if manifest.metric_id is not None else None
    )
    if resolved_metric is None:
        raise ValueError("metric_id is required when the dataset manifest does not define one")
    internal_columns = prediction_columns(
        resolved_metric,
        manifest.target_columns,
        manifest.class_labels,
    )
    predictions = _read_evaluation_csv(prediction_path)
    _require_exact_columns(
        predictions,
        (*manifest.id_columns, *internal_columns),
        "final prediction",
    )
    validate_prediction_values(
        predictions.loc[:, list(internal_columns)].to_numpy(),
        resolved_metric,
        class_count=len(manifest.class_labels) or None,
        target_count=len(internal_columns) if len(manifest.class_labels) == 2 else 1,
    )
    if metric_spec(resolved_metric).prediction_kind is PredictionKind.LABEL:
        observed = set(predictions.loc[:, internal_columns[0]].astype(str))
        unknown = observed - set(manifest.class_labels)
        if unknown:
            raise ValueError(
                f"final prediction labels are outside declared classes: {sorted(unknown)}"
            )
    sample_path = _safe_artifact_path(dataset_root, manifest.sample_submission.path)
    if file_sha256(sample_path) != manifest.sample_submission.sha256:
        raise ValueError("sample submission digest does not match the dataset manifest")
    identifiers = _sample_identifiers(manifest, manifest.sample_submission.columns)
    sample = read_table(sample_path, text_columns=tuple(identifiers))
    sample_columns = tuple(str(column) for column in sample.columns)
    sample_outputs = tuple(column for column in sample_columns if column not in identifiers)
    if not sample_outputs:
        raise ValueError("sample submission has no output columns")
    # Rows are matched under the tables' identifier names and written under the sample's.
    template = sample.rename(columns=identifiers)
    _validate_evaluation_ids(predictions, template, manifest.id_columns)
    aligned = predictions.set_index(list(manifest.id_columns)).loc[
        template.set_index(list(manifest.id_columns)).index
    ]
    mapped = _map_submission_outputs(
        aligned,
        internal_columns,
        sample_outputs,
        manifest,
        resolved_metric,
    )
    if metric_spec(resolved_metric).prediction_kind is PredictionKind.LABEL:
        mapped = _spell_whole_labels(mapped, sample)
    submission = pd.concat(
        (sample.loc[:, list(identifiers)].reset_index(drop=True), mapped),
        axis=1,
    )
    _require_exact_columns(submission, sample_columns, "submission")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    submission.to_csv(temporary, index=False)
    temporary.replace(destination)
    return SubmissionArtifact(
        path=str(destination.resolve()),
        sha256=file_sha256(destination),
        row_count=len(submission),
        columns=tuple(map(str, submission.columns)),
    )


def _shuffled_partitions(
    source: pd.DataFrame,
    manifest: DatasetManifest,
    validation_fraction: float,
    acceptance_fraction: float,
    seed: int,
) -> tuple[_Rows, _Rows, _Rows, _Rows, int]:
    """Draw the fit, validation, development, and acceptance rows at random.

    Returns:
        The four partitions as row positions in ``source``, and the number of
        rows kept in both training partitions because their class is too small
        to stratify.
    """
    row_indices = np.arange(len(source))
    stratify = _stratification_values(source, manifest)
    retained = np.empty(0, dtype=row_indices.dtype)
    if stratify is not None:
        counts = pd.Series(stratify).value_counts()
        rare = np.isin(stratify, counts.index[counts < _HOLDOUT_CLASS_ROWS].to_numpy())
        retained, row_indices = row_indices[rare], row_indices[~rare]
    development, acceptance = train_test_split(
        row_indices,
        test_size=acceptance_fraction,
        random_state=seed,
        shuffle=True,
        stratify=stratify[row_indices] if stratify is not None else None,
    )
    validation_share = validation_fraction / (1.0 - acceptance_fraction)
    development_stratify = stratify[development] if stratify is not None else None
    fit, validation = train_test_split(
        development,
        test_size=validation_share,
        random_state=seed + 1,
        shuffle=True,
        stratify=development_stratify,
    )
    fit = np.concatenate((fit, retained))
    development = np.concatenate((development, retained))
    return fit, validation, development, acceptance, len(retained)


def _latest_row_partitions(
    source: pd.DataFrame,
    manifest: DatasetManifest,
    dataset_root: Path,
    validation_fraction: float,
    acceptance_fraction: float,
) -> tuple[str, _Rows, _Rows, _Rows] | None:
    """Hold out the latest rows when the competition predicts later rows than it trains on.

    A competition that forecasts gives training rows up to some moment and asks
    for the rows after it. A holdout drawn at random then has training rows on
    both sides of each of its rows, which the prediction rows never have, and
    scores a candidate better than the competition will.

    Returns:
        The feature that orders the rows, and the fit, validation, and
        acceptance partitions as row positions in ``source``. Nothing when no
        date or time feature puts every prediction row after every training
        row, when the moments are too few to cut two holdouts from, or when a
        class would be missing from the fitted rows or be alone in a holdout.

    Rows sharing a moment stay on one side of a cut, so a holdout can be larger
    than its fraction. Rows without a moment are fitted on.
    """
    moments = _prediction_order(source, manifest, dataset_root)
    if moments is None:
        return None
    column, keys = moments
    order = np.argsort(keys, kind="stable")
    ranked = keys[order]
    rows = len(ranked)
    acceptance_start = rows - max(1, round(rows * acceptance_fraction))
    acceptance_start = int(np.searchsorted(ranked, ranked[acceptance_start], side="left"))
    validation_start = acceptance_start - max(1, round(rows * validation_fraction))
    if validation_start <= 0:
        return None
    validation_start = int(np.searchsorted(ranked, ranked[validation_start], side="left"))
    if validation_start <= 0:
        return None
    fit = np.sort(order[:validation_start])
    validation = np.sort(order[validation_start:acceptance_start])
    acceptance = np.sort(order[acceptance_start:])
    if manifest.problem_type.task is TaskKind.CLASSIFICATION:
        for target in manifest.target_columns:
            labels = source[target]
            if labels.iloc[fit].nunique() < labels.nunique():
                return None
            if min(labels.iloc[validation].nunique(), labels.iloc[acceptance].nunique()) < 2:
                return None
    return column, fit, validation, acceptance


def _unseen_group_partitions(
    source: pd.DataFrame,
    manifest: DatasetManifest,
    dataset_root: Path,
    validation_fraction: float,
    acceptance_fraction: float,
    seed: int,
) -> tuple[str, _Rows, _Rows, _Rows] | None:
    """Hold out whole groups when the competition predicts groups it gives no training rows of.

    A competition can ask for the rows of patients, sites, or products that
    its training table does not hold. A holdout drawn at random then shares its
    groups with the rows a candidate is fitted on, which the prediction rows
    never do, and scores a candidate better than the competition will: what the
    candidate learned about each group carries over to the holdout and not to
    the prediction rows.

    Returns:
        The feature that groups the rows, and the fit, validation, and
        acceptance partitions as row positions in ``source``. Nothing when no
        feature groups the training rows apart from the prediction rows, or
        when no order of the groups tried leaves every class in the fitted
        rows and two classes in each holdout.

    The groups are put in a random order. The acceptance holdout takes groups
    from its start until it holds its fraction of the rows, and the validation
    holdout takes the groups after them the same way, so a holdout can be
    larger than its fraction. Rows without a group are fitted on.
    """
    found = _prediction_groups(source, manifest, dataset_root)
    if found is None:
        return None
    column, codes = found
    sizes = np.bincount(codes[codes >= 0])
    rows = len(codes)
    generator = np.random.default_rng(seed)
    classes = (
        [source[target].to_numpy() for target in manifest.target_columns]
        if manifest.problem_type.task is TaskKind.CLASSIFICATION
        else []
    )
    for _ in range(_GROUP_DRAWS):
        order = generator.permutation(len(sizes))
        held = np.cumsum(sizes[order])
        acceptance_groups = int(np.searchsorted(held, rows * acceptance_fraction, side="left")) + 1
        target = held[acceptance_groups - 1] + rows * validation_fraction
        validation_groups = int(np.searchsorted(held, target, side="left")) + 1
        if validation_groups >= len(order):
            continue
        part = np.full(len(sizes) + 1, 0)
        part[order[:acceptance_groups]] = 2
        part[order[acceptance_groups:validation_groups]] = 1
        # A row without a group has the code -1, which reads the last entry: fitted on.
        assigned = part[codes]
        fit, validation, acceptance = (np.flatnonzero(assigned == role) for role in range(3))
        if all(
            len(np.unique(labels[fit])) == len(np.unique(labels))
            and min(len(np.unique(labels[validation])), len(np.unique(labels[acceptance]))) >= 2
            for labels in classes
        ):
            return column, fit, validation, acceptance
    return None


def _prediction_groups(
    source: pd.DataFrame, manifest: DatasetManifest, dataset_root: Path
) -> tuple[str, _Rows] | None:
    """Find the feature whose groups of training rows the prediction rows share none of.

    Returns:
        The feature and each training row's group as a number from zero, with
        -1 for a row that has none. Nothing when no feature qualifies.

    A feature names groups when it holds text or whole numbers, at least ten
    distinct values among the training rows, and two training rows for each
    on average. It qualifies when the prediction table holds the feature too
    and none of its values there is a training value. Of several, the one with
    the fewest groups is taken, because the groups of any other lie inside it
    or would be split by it.
    """
    predict: pd.DataFrame | None = None
    chosen: tuple[int, str] | None = None
    for column in manifest.feature_columns:
        groups = _group_keys(source[column]) if column in source.columns else None
        if groups is None or len(groups) < _GROUP_COUNT:
            continue
        if source[column].notna().sum() < _GROUP_ROWS * len(groups):
            continue
        if predict is None:
            predict = read_identified_table(
                _safe_artifact_path(dataset_root, manifest.predict.path), manifest
            )
        asked = _group_keys(predict[column]) if column in predict.columns else None
        if asked is None or asked.empty or asked.isin(groups).any():
            continue
        if chosen is None or len(groups) < chosen[0]:
            chosen = len(groups), column
    if chosen is None:
        return None
    codes, _ = pd.factorize(source[chosen[1]], use_na_sentinel=True)
    return chosen[1], np.asarray(codes, dtype=np.int64)


def _group_keys(series: pd.Series) -> pd.Index | None:
    """Read a column's distinct values as text, or nothing when it cannot name groups.

    Text is read as written and whole numbers as their digits, so ``7`` in one
    table is ``7`` in another that holds it as ``7.0`` beside a missing value.
    Truth values, dates, and numbers with a fraction name no groups.
    """
    if pd.api.types.is_bool_dtype(series):
        return None
    distinct = pd.Series(series.dropna().unique())
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        return pd.Index(distinct.astype(str))
    if not pd.api.types.is_numeric_dtype(series):
        return None
    numbers = distinct.astype("float64")
    if not bool(((numbers % 1 == 0) & (numbers.abs() < _EXACT_INTEGER_LIMIT)).all()):
        return None
    return pd.Index(numbers.astype("int64").astype(str))


def _prediction_order(
    source: pd.DataFrame, manifest: DatasetManifest, dataset_root: Path
) -> tuple[str, _Rows] | None:
    """Find the date or time feature in which the prediction rows follow the training rows.

    Returns:
        The first such feature and each training row's moment in it as
        nanoseconds, with the smallest integer for a row that has none. Nothing
        when no feature holds dates or times in both tables with every
        prediction moment later than the latest training moment.
    """
    dated = {
        column: moments
        for column in manifest.feature_columns
        if column in source.columns and (moments := _moments(source[column])) is not None
    }
    if not dated:
        return None
    predict = read_identified_table(
        _safe_artifact_path(dataset_root, manifest.predict.path), manifest
    )
    for column, moments in dated.items():
        later = _moments(predict[column]) if column in predict.columns else None
        if later is not None and later.min() > moments.max():
            return column, moments.to_numpy(dtype="datetime64[ns]").astype("int64")
    return None


def _moments(series: pd.Series) -> pd.Series | None:
    """Read a column as timezone-free UTC moments, or nothing when it holds no dates or times."""
    if pd.api.types.is_datetime64_any_dtype(series):
        moments = pd.to_datetime(series, utc=True)
    elif pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        parsed = parse_timestamps(series)
        if parsed is None:
            return None
        moments = parsed
    else:
        return None
    if moments.notna().sum() == 0:
        return None
    return moments.dt.tz_localize(None).astype("datetime64[ns]")


def _materialize_split(
    role: SplitRole,
    training: pd.DataFrame,
    holdout: pd.DataFrame,
    source_manifest: DatasetManifest,
    dataset_root: Path,
    candidate_root: Path,
    trusted_root: Path,
    notes: tuple[str, ...] = (),
) -> PreparedSplit:
    split_root = candidate_root / role.value
    split_root.mkdir(parents=True, exist_ok=False)
    train = training.reset_index(drop=True).copy()
    predict = holdout.drop(columns=list(source_manifest.target_columns)).reset_index(drop=True)
    if source_manifest.image_column is not None:
        _copy_image_assets(train, predict, source_manifest, dataset_root, split_root)
    train_path = split_root / "train.csv"
    predict_path = split_root / "predict.csv"
    labels_path = trusted_root / f"{role.value}_labels.csv"
    if labels_path.exists():
        raise FileExistsError(f"trusted labels already exist: {labels_path}")
    train.to_csv(train_path, index=False)
    predict.to_csv(predict_path, index=False)
    holdout.loc[:, [*source_manifest.id_columns, *source_manifest.target_columns]].to_csv(
        labels_path,
        index=False,
    )
    split_manifest = DatasetManifest(
        problem_type=source_manifest.problem_type,
        train=_frame_asset(split_root, train_path, train),
        predict=_frame_asset(split_root, predict_path, predict),
        id_columns=source_manifest.id_columns,
        target_columns=source_manifest.target_columns,
        feature_columns=source_manifest.feature_columns,
        image_column=source_manifest.image_column,
        train_image_root=source_manifest.train_image_root,
        predict_image_root=source_manifest.train_image_root,
        text_column=source_manifest.text_column,
        class_labels=source_manifest.class_labels,
        metric_id=source_manifest.metric_id,
        discovery_notes=(f"trusted {role.value} split", *notes),
    )
    return PreparedSplit(
        role=role,
        candidate_input_root=str(split_root),
        trusted_labels_path=str(labels_path.resolve()),
        manifest=split_manifest,
    )


def _copy_image_assets(
    train: pd.DataFrame,
    predict: pd.DataFrame,
    manifest: DatasetManifest,
    dataset_root: Path,
    split_root: Path,
) -> None:
    """Place the images a split's rows name beneath the split's own root.

    Each image is a hard link to the competition's file where the file system
    allows one, so the two trusted splits add no image bytes to the workspace
    or to the dataset checkpoint, which stores a linked file once. A candidate
    mounts its split read-only and cannot change the file the links share.
    """
    assert manifest.image_column is not None
    relative_paths = pd.concat(
        (train[manifest.image_column], predict[manifest.image_column]),
        ignore_index=True,
    ).drop_duplicates()
    image_root = manifest.train_image_root or ""
    for relative in relative_paths.astype(str):
        rooted_relative = str(Path(image_root) / relative)
        source = _safe_artifact_path(dataset_root, rooted_relative)
        destination = (split_root / rooted_relative).resolve()
        try:
            destination.relative_to(split_root.resolve())
        except ValueError as exc:
            raise ValueError(f"image path escapes split root: {relative}") from exc
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            continue
        try:
            os.link(source, destination)
        except OSError:
            # Another file system, or one without links: the split gets its own copy.
            shutil.copy2(source, destination)


def _read_evaluation_csv(path: Path) -> pd.DataFrame:
    """Read a prediction artifact as text so identifiers and labels keep their spelling.

    Only an empty field is read as missing. A label or identifier spelled like
    a missing value, such as the class ``None``, is read as written.
    """
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])


def _map_submission_outputs(
    aligned: pd.DataFrame,
    internal_columns: tuple[str, ...],
    sample_outputs: tuple[str, ...],
    manifest: DatasetManifest,
    metric_id: MetricId,
) -> pd.DataFrame:
    mapping = _submission_column_map(internal_columns, sample_outputs, manifest, metric_id)
    return (
        aligned.loc[:, list(internal_columns)]
        .rename(columns=mapping)
        .loc[:, list(sample_outputs)]
        .reset_index(drop=True)
    )


def _spell_whole_labels(mapped: pd.DataFrame, sample: pd.DataFrame) -> pd.DataFrame:
    """Write whole-number class labels without a decimal point where the sample does.

    A training file that writes its classes as ``0.0`` and ``1.0`` gives the
    labels those spellings. Where the sample submission holds whole numbers in
    that column, each label is written as the whole number it equals, ``0``
    and ``1``, which is the spelling the competition's own file uses. A column
    with any label that is not a whole number is left as it is.
    """
    spelled = mapped.copy()
    for column in spelled.columns:
        if not pd.api.types.is_integer_dtype(sample[column]):
            continue
        numeric = pd.to_numeric(spelled[column], errors="coerce")
        whole = numeric.notna() & (numeric % 1 == 0) & (numeric.abs() < 2.0**53)
        if bool(whole.all()):
            spelled[column] = numeric.astype("int64").astype(str)
    return spelled


def _submission_column_map(
    internal_columns: tuple[str, ...],
    sample_outputs: tuple[str, ...],
    manifest: DatasetManifest,
    metric_id: MetricId,
) -> dict[str, str]:
    """Match each internal prediction column to the sample column it fills.

    A class's probability column is matched by the names a sample is known to
    use for it: the label, the target and label joined by underscores, or, when
    none of those is present, the one sample column that ends with an underscore
    and the label, as in ``class_0``. Every sample column must be claimed by
    exactly one class, so a schema that leaves any doubt is rejected. Several
    class targets that share two classes each fill the sample column named
    after them with the probability of the second class.
    """
    if sample_outputs == internal_columns:
        return dict(zip(internal_columns, sample_outputs, strict=True))
    if len(sample_outputs) == len(internal_columns) == 1:
        return {internal_columns[0]: sample_outputs[0]}
    if metric_spec(metric_id).prediction_kind is not PredictionKind.PROBABILITY:
        if sample_outputs != manifest.target_columns:
            raise ValueError("sample output columns do not exactly match non-probability targets")
        return dict(zip(internal_columns, sample_outputs, strict=True))
    if len(manifest.target_columns) > 1 and len(manifest.class_labels) == 2:
        # Several yes/no targets: the sample names one probability column after each.
        if set(sample_outputs) != set(manifest.target_columns):
            raise ValueError("sample output columns do not exactly match the class targets")
        return dict(zip(internal_columns, manifest.target_columns, strict=True))
    if len(manifest.target_columns) != 1 or len(manifest.class_labels) <= 2:
        raise ValueError("probability submission schema is ambiguous")
    target = manifest.target_columns[0]
    mapping: dict[str, str] = {}
    for label, internal in zip(manifest.class_labels, internal_columns, strict=True):
        recognized = {
            label,
            internal,
            f"{target}_{label}",
            f"{target}__{label}",
        }
        matches = [column for column in sample_outputs if column in recognized]
        if not matches:
            matches = [column for column in sample_outputs if column.endswith(f"_{label}")]
        if len(matches) != 1:
            raise ValueError(f"cannot prove sample column mapping for class {label!r}: {matches}")
        mapping[internal] = matches[0]
    if len(set(mapping.values())) != len(mapping) or set(mapping.values()) != set(sample_outputs):
        raise ValueError("sample probability columns contain unmapped outputs")
    return mapping


def _sample_identifiers(manifest: DatasetManifest, sample_columns: Sequence[str]) -> dict[str, str]:
    """Map the sample submission's name for each identifier column to the tables' name.

    A sample can spell an identifier differently from the tables, such as ``ID``
    for ``id``. The submission keeps the sample's spelling, which is the one
    the competition scores.

    Raises:
        ValueError: The sample has no column, or more than one, for an identifier.
    """
    spelled = {column: sample_spelling(column, sample_columns) for column in manifest.id_columns}
    missing = [column for column, name in spelled.items() if name is None]
    if missing or len(set(spelled.values())) != len(spelled):
        raise ValueError(f"sample submission lacks identifier columns: {missing}")
    return {name: column for column, name in spelled.items() if name is not None}


def _require_exact_columns(
    frame: pd.DataFrame,
    expected: tuple[str, ...],
    name: str,
) -> None:
    actual = tuple(str(column) for column in frame.columns)
    if actual != expected:
        raise ValueError(f"{name} columns differ: expected {expected}, got {actual}")


def _validate_evaluation_ids(
    predictions: pd.DataFrame,
    trusted: pd.DataFrame,
    id_columns: tuple[str, ...],
) -> None:
    for name, frame in (("prediction", predictions), ("trusted label", trusted)):
        ids = frame.loc[:, list(id_columns)]
        if ids.isna().any(axis=None):
            raise ValueError(f"{name} IDs contain missing values")
        if ids.duplicated().any():
            raise ValueError(f"{name} IDs contain duplicates")
    prediction_ids = pd.MultiIndex.from_frame(predictions.loc[:, list(id_columns)])
    trusted_ids = pd.MultiIndex.from_frame(trusted.loc[:, list(id_columns)])
    missing = trusted_ids.difference(prediction_ids)
    extra = prediction_ids.difference(trusted_ids)
    if len(missing) or len(extra):
        raise ValueError(
            f"prediction IDs are not an exact match: {len(missing)} missing, {len(extra)} extra"
        )


def _stratification_values(
    source: pd.DataFrame,
    manifest: DatasetManifest,
) -> np.ndarray[Any, Any] | None:
    """Return the values a trusted split is stratified on, or nothing for a plain shuffle.

    One class target is stratified on its classes. Several are stratified on
    each row's combination of them, which keeps every target's balance in both
    holdouts. When rows of combinations too small to stratify exceed a tenth of
    the table, when the combinations are too many for a holdout to hold one row
    of each, or when fewer than two are large enough, the rows are shuffled
    instead.
    """
    if manifest.problem_type.task is not TaskKind.CLASSIFICATION:
        return None
    if len(manifest.target_columns) != 1:
        combined = (
            source.loc[:, list(manifest.target_columns)]
            .astype(str)
            .agg("|".join, axis=1)
            .to_numpy()
        )
        sizes = pd.Series(combined).value_counts()
        stratified = sizes[sizes >= _HOLDOUT_CLASS_ROWS]
        if (
            len(stratified) < 2
            or len(stratified) > _UNSTRATIFIED_FRACTION * len(source)
            or stratified.sum() < (1.0 - _UNSTRATIFIED_FRACTION) * len(source)
        ):
            return None
        return cast("np.ndarray[Any, Any]", combined)
    values = source[manifest.target_columns[0]].to_numpy()
    counts = pd.Series(values).value_counts()
    if int((counts >= _HOLDOUT_CLASS_ROWS).sum()) < 2:
        raise ValueError(
            "at least two classes need three rows each for trusted three-way splitting"
        )
    return values


def _validate_separate_roots(candidate_root: Path, trusted_root: Path) -> None:
    candidate = candidate_root.resolve()
    trusted = trusted_root.resolve()
    if candidate == trusted or candidate in trusted.parents or trusted in candidate.parents:
        raise ValueError("candidate and trusted roots must be disjoint directory trees")


def _safe_artifact_path(root: Path, relative_path: str) -> Path:
    candidate = (root.resolve() / relative_path).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"path escapes its root: {relative_path}") from exc
    if not candidate.is_file():
        raise FileNotFoundError(f"artifact does not exist: {relative_path}")
    return candidate


def _frame_asset(root: Path, path: Path, frame: pd.DataFrame) -> DataAsset:
    return DataAsset(
        path=path.relative_to(root).as_posix(),
        sha256=file_sha256(path),
        size_bytes=path.stat().st_size,
        row_count=len(frame),
        columns=tuple(str(column) for column in frame.columns),
    )
