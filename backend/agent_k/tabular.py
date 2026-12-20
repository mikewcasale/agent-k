"""Production tabular candidates using LightGBM and NVIDIA Kumo Tabular.

(c) Mike Casale 2025.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import argparse
import hashlib
import json
import os
import re
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal, TypeAliasType, cast

import lightgbm as lgb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, JsonValue
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from .data import DatasetBundle
from .datasets import TaskKind
from .evaluator import (
    CandidateEngine,
    CandidateResult,
    CandidateSpec,
    hyperparameter_schema,
    load_candidate_dataset,
    write_candidate_predictions,
)
from .losses import LightGBMObjective, LossId, LossSpec, build_lightgbm_objective
from .metrics import MetricId, PredictionKind, metric_spec, prediction_columns

__all__ = (
    "FeatureTransform",
    "KumoAssetManifest",
    "KumoFile",
    "describe_hyperparameters",
    "main",
    "parse_timestamps",
    "provision_kumo_assets",
    "run_candidate",
    "run_kumo_candidate",
    "run_lightgbm_candidate",
    "tuned_decision_supported",
)

_KUMO_REPOSITORY: Final[str] = "nvidia/Kumo-Tabular"
_KUMO_REVISION: Final[str] = "v1.0.1"

_HOLDOUT_FRACTION: Final[float] = 0.15
_REPORTED_FEATURES: Final[int] = 20
"""Most features, by share of split gain, a candidate reports back to the search."""

_THRESHOLD_GRID: Final[int] = 99
_THRESHOLD_WINDOW: Final[int] = 9
_THRESHOLD_NOISE: Final[float] = 0.5
_THRESHOLD_METRICS: Final[frozenset[MetricId]] = frozenset(
    {MetricId.ACCURACY, MetricId.BALANCED_ACCURACY, MetricId.F1, MetricId.MCC}
)
"""Label metrics a binary cutoff can be tuned for from confusion counts."""

_RATING_GRID: Final[int] = 39
_RATING_ROUNDS: Final[int] = 3
"""Trial positions per rating cutoff and passes over the cutoffs when they are tuned."""

_TIMESTAMP_SAMPLE: Final[int] = 500
_TIMESTAMP_FRACTION: Final[float] = 0.95
_TIMESTAMP_PATTERN: Final[str] = (
    r"\s*(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{4})"
    r"(?:[T\s]+\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?\s*(?:Z|[+-]\d{2}:?\d{2})?\s*"
)
"""Numeric dates with a four-digit year and an optional time and offset."""

_UNSAFE_NAME_CHARACTERS: Final[re.Pattern[str]] = re.compile(r"[\s\",:\[\]{}]")
"""Characters LightGBM rejects in a feature name, or rewrites, when it saves a model."""

_LIGHTGBM_PARAMETERS: Final[frozenset[str]] = frozenset(
    {
        "boosting_type",
        "cat_l2",
        "cat_smooth",
        "class_weight",
        "decision_threshold",
        "colsample_bynode",
        "colsample_bytree",
        "early_stopping_rounds",
        "extra_trees",
        "folds",
        "learning_rate",
        "linear_lambda",
        "linear_tree",
        "max_bin",
        "max_cat_to_onehot",
        "max_depth",
        "min_child_samples",
        "min_child_weight",
        "min_data_per_group",
        "min_split_gain",
        "n_estimators",
        "num_leaves",
        "path_smooth",
        "reg_alpha",
        "reg_lambda",
        "seeds",
        "subsample",
        "subsample_freq",
        "target_transform",
    }
)


class KumoFile(BaseModel):
    """Digest evidence for one provisioned Kumo Hub file."""

    model_config = ConfigDict(frozen=True, strict=True)

    filename: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(gt=0)


class KumoAssetManifest(BaseModel):
    """Pinned offline Kumo checkpoint set accepted by candidate workers."""

    model_config = ConfigDict(frozen=True, strict=True)

    schema_version: str = "1.0"
    repository: str = _KUMO_REPOSITORY
    revision: str = _KUMO_REVISION
    size: str
    files: tuple[KumoFile, ...]


class _TrainingPlan(BaseModel):
    """Validated training-only resampling controls for LightGBM candidates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    class_weight: Literal["none", "balanced"] = "none"
    decision_threshold: Literal["half", "tuned"] = "half"
    early_stopping_rounds: int = Field(default=0, ge=0, le=1_000)
    folds: int = Field(default=1, ge=1, le=10)
    seeds: int = Field(default=1, ge=1, le=8)
    target_transform: Literal["none", "log1p"] = "none"


FeatureTransform = TypeAliasType(
    "FeatureTransform",
    Callable[[pd.DataFrame, pd.DataFrame, pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame]],
)
"""Candidate feature engineering: training features, prediction features, and
training targets in; replacement training and prediction features out."""

_Partition = TypeAliasType("_Partition", tuple[np.ndarray[Any, Any], np.ndarray[Any, Any] | None])
"""Rows a model is fitted on and, when any are held out, the rows it stops on."""

_Offset = TypeAliasType("_Offset", float | np.ndarray[Any, Any])
"""Starting score of a custom objective: one value, or one per class."""

_Center = TypeAliasType(
    "_Center", Callable[[np.ndarray[Any, Any], np.ndarray[Any, Any] | None], _Offset]
)
"""Starting score for a custom objective, from training targets and row weights."""

_Predict = TypeAliasType(
    "_Predict", Callable[[lgb.LGBMModel, _Offset, pd.DataFrame], np.ndarray[Any, Any]]
)
"""Model output for the rows of one frame, given the model's starting score."""

_EvalMetric = TypeAliasType(
    "_EvalMetric",
    str | Callable[[np.ndarray[Any, Any], np.ndarray[Any, Any]], tuple[str, float, bool]],
)
"""Held-out metric early stopping reads: a LightGBM name or a scoring function."""


@dataclass
class _FitRecord:
    """Training evidence gathered while an ensemble is fitted, for search feedback."""

    best_iterations: list[int] = field(default_factory=list)
    """Round at which each early-stopped model scored best on its held-out rows."""

    holdout_metric: str | None = None
    """Name of the metric early stopping read; log-space when the target is transformed."""

    holdout_scores: list[float] = field(default_factory=list)
    """Best held-out value of that metric for each early-stopped model."""

    gain: dict[str, float] = field(default_factory=dict)
    """Split gain accumulated per model feature across every predicting model."""

    names: dict[str, str] = field(default_factory=dict)
    """Supplied name of each feature LightGBM was given under a different name."""

    def observe_stopping(self, model: lgb.LGBMModel) -> int:
        """Record where one model stopped and return its best round."""
        best = int(model.best_iteration_ or model.n_estimators_)
        self.best_iterations.append(best)
        for name, score in next(iter(model.best_score_.values()), {}).items():
            self.holdout_metric = str(name)
            self.holdout_scores.append(float(score))
        return best

    def observe_gain(self, model: lgb.LGBMModel) -> None:
        """Add one predicting model's split gain, normalized so models weigh equally."""
        booster = model.booster_
        gains = np.asarray(booster.feature_importance(importance_type="gain"), dtype=np.float64)
        total = float(gains.sum())
        if not np.isfinite(total) or total <= 0.0:
            return
        for alias, gain in zip(booster.feature_name(), gains / total, strict=True):
            name = self.names.get(alias, alias)
            self.gain[name] = self.gain.get(name, 0.0) + float(gain)

    def diagnostics(self) -> dict[str, JsonValue]:
        """Summarize the evidence as bounded, JSON-ready candidate diagnostics."""
        total = sum(self.gain.values())
        ranked = sorted(self.gain.items(), key=lambda item: (-item[1], item[0]))
        return {
            "best_iterations": cast("list[JsonValue]", self.best_iterations),
            "holdout_metric": self.holdout_metric,
            "holdout_scores": [float(f"{score:.6g}") for score in self.holdout_scores],
            "feature_gain_shares": {
                name: round(gain / total, 4) for name, gain in ranked[:_REPORTED_FEATURES]
            },
            "unused_feature_count": sum(gain <= 0.0 for gain in self.gain.values()),
        }


class _KumoConfig(BaseModel):
    """Validated Kumo inference controls."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    context_fraction: float = Field(default=1.0, gt=0.0, le=1.0)
    context_strategy: Literal["auto", "uniform", "stratified"] = "auto"
    cpu_threads: int = Field(default=1, ge=1, le=64)
    device_policy: Literal["cuda_required", "cpu_allowed"] = "cuda_required"
    lightgbm_parameters: dict[str, JsonValue] = Field(default_factory=dict)
    lightgbm_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    max_context_rows: int = Field(default=60_000, ge=2, le=60_000)
    num_estimators: int = Field(default=8, ge=1, le=64)
    size: Literal["small", "medium", "large"] = "small"


def run_candidate(
    spec: CandidateSpec,
    input_root: Path,
    output_root: Path,
    *,
    features: FeatureTransform | None = None,
) -> CandidateResult:
    """Run the selected tabular engine inside an offline candidate sandbox.

    Args:
        spec: Candidate contract naming the engine, data, and hyperparameters.
        input_root: Read-only directory holding candidate-visible data.
        output_root: Directory receiving the prediction artifact.
        features: Optional feature engineering applied to LightGBM inputs. Kumo
            reads the supplied columns directly and ignores it.

    Returns:
        Result metadata describing the written prediction artifact.

    Raises:
        ValueError: The engine is not tabular, or ``features`` returns frames that
            change row counts or disagree on columns.
    """
    if spec.engine is CandidateEngine.LIGHTGBM:
        return run_lightgbm_candidate(spec, input_root, output_root, features=features)
    if spec.engine is CandidateEngine.KUMO:
        return run_kumo_candidate(spec, input_root, output_root)
    raise ValueError(f"unsupported tabular engine: {spec.engine.value}")


def describe_hyperparameters(engine: CandidateEngine) -> str:
    """Describe the hyperparameters a tabular engine accepts, for evolution prompts.

    Args:
        engine: Tabular engine whose ``CandidateSpec.hyperparameters`` are described.

    Returns:
        A compact contract listing accepted names; unknown names fail the candidate.
    """
    if engine is CandidateEngine.KUMO:
        return f"Kumo hyperparameters (JSON schema): {hyperparameter_schema(_KumoConfig)}"
    if engine is not CandidateEngine.LIGHTGBM:
        raise ValueError(f"unsupported tabular engine: {engine.value}")
    estimator = sorted(_LIGHTGBM_PARAMETERS - set(_TrainingPlan.model_fields))
    return (
        f"LightGBM estimator hyperparameters: {', '.join(estimator)}. "
        "linear_tree=true fits a linear model in each leaf, which can help smooth numeric "
        "relationships; set linear_lambda (for example 1.0) with it, because "
        "unregularized leaves overfit small tables. "
        f"Training-only resampling (JSON schema): {hyperparameter_schema(_TrainingPlan)}; "
        "folds >= 2 averages one model per fold, early_stopping_rounds > 0 stops on "
        "held-out training rows, seeds >= 2 repeats the whole fit under that many "
        "random seeds and averages them, which lowers variance at proportional "
        "training cost, class_weight='balanced' weights classification rows inversely "
        "to class frequency, which shifts probabilities toward rare classes, "
        "decision_threshold='tuned' replaces the 0.5 cutoff of a binary accuracy, "
        "balancedAccuracy, f1, or mcc candidate with the cutoff that scores clearly "
        "better on out-of-fold training rows, requires folds >= 2, and matters most "
        "when one class is rare; for a qwk candidate with integer ratings it instead "
        "replaces the most probable rating with cutoffs on the expected rating, tuned "
        "the same way and kept only when they clearly beat it, "
        "and target_transform='log1p' fits regression targets "
        "greater than -1 in log space and inverts predictions, which optimizes RMSLE "
        "directly and steadies right-skewed targets. "
        f"Optional custom objective under the 'loss' key (JSON schema): "
        f"{hyperparameter_schema(LossSpec)}; classification requires binary_log_loss or "
        "multiclass_log_loss to match the class count. Custom objectives start from a "
        "training-target constant: class-prior log-odds for classification and a "
        "location estimate for regression, where delta, epsilon, and smoothing are in "
        "target units. Set them near the spread of the target: the Hessians are exact, so "
        "a value far below the typical residual leaves almost no curvature and the fit "
        "overshoots. "
        "Feature engineering: rewrite engineer_features(train, predict, targets) to return "
        "new (train, predict) frames with identical columns and unchanged row order; "
        "targets holds training labels only, so fit encodings, aggregates, and "
        "out-of-fold target statistics on train. Text columns become LightGBM "
        "categories and date or timestamp text becomes numeric calendar parts "
        "unless the function replaces them."
    )


def run_lightgbm_candidate(
    spec: CandidateSpec,
    input_root: Path,
    output_root: Path,
    *,
    features: FeatureTransform | None = None,
) -> CandidateResult:
    """Train LightGBM models and emit metric-appropriate predictions.

    Args:
        spec: Candidate contract naming the data, metric, and hyperparameters.
        input_root: Read-only directory holding candidate-visible data.
        output_root: Directory receiving the prediction artifact.
        features: Optional feature engineering applied before encoding.

    Returns:
        Result metadata describing the written prediction artifact.
    """
    started = time.monotonic()
    bundle = load_candidate_dataset(spec, input_root)
    prediction_frame, categorical_count, loss, training = _lightgbm_prediction_frame(
        spec, bundle, features=features
    )
    diagnostics: dict[str, JsonValue] = {
        "engine": CandidateEngine.LIGHTGBM.value,
        "custom_loss": loss.loss_id.value if loss is not None else None,
        "categorical_feature_count": categorical_count,
        **training,
    }
    return write_candidate_predictions(
        spec,
        bundle.predict_ids,
        prediction_frame,
        output_root,
        started=started,
        diagnostics=diagnostics,
    )


def _lightgbm_prediction_frame(
    spec: CandidateSpec,
    bundle: DatasetBundle,
    *,
    features: FeatureTransform | None = None,
) -> tuple[pd.DataFrame, int, LossSpec | None, dict[str, JsonValue]]:
    supplied_train, supplied_predict = bundle.train_features, bundle.predict_features
    if features is not None:
        supplied_train, supplied_predict = _engineer_features(features, bundle)
    train_features, predict_features, categorical = _prepare_lightgbm_features(
        supplied_train,
        supplied_predict,
    )
    parameters, loss, plan = _lightgbm_parameters(spec)
    supplied = [str(column) for column in train_features.columns]
    aliases = _model_feature_names(supplied)
    renamed = {alias: name for alias, name in zip(aliases, supplied, strict=True) if alias != name}
    if renamed:
        train_features = train_features.set_axis(aliases, axis=1)
        predict_features = predict_features.set_axis(aliases, axis=1)
        alias_of = dict(zip(supplied, aliases, strict=True))
        categorical = [alias_of[name] for name in categorical]
    record = _FitRecord(names=renamed)
    outputs: dict[str, np.ndarray[Any, Any]] = {}
    decision: dict[str, JsonValue] = {"decision_threshold": None}
    if spec.problem_type.task is TaskKind.CLASSIFICATION:
        if len(spec.target_columns) != 1:
            raise ValueError("classification candidates require exactly one target")
        if plan.target_transform != "none":
            raise ValueError("target_transform applies to regression candidates only")
        target = bundle.train_targets.iloc[:, 0].astype(str)
        outputs, decision = _fit_lightgbm_classifier(
            spec,
            train_features,
            target,
            predict_features,
            categorical,
            parameters,
            loss,
            plan,
            record,
        )
    else:
        if plan.class_weight != "none":
            raise ValueError("class_weight applies to classification candidates only")
        if plan.decision_threshold != "half":
            raise ValueError("decision_threshold applies to classification candidates only")
        outputs = _fit_lightgbm_regressors(
            spec,
            train_features,
            bundle.train_targets,
            predict_features,
            categorical,
            parameters,
            loss,
            plan,
            record,
        )
    columns = prediction_columns(spec.metric_id, spec.target_columns, spec.class_labels)
    prediction_frame = pd.DataFrame({column: outputs[column] for column in columns})
    training: dict[str, JsonValue] = {
        "folds": plan.folds,
        "seeds": plan.seeds,
        "class_weight": plan.class_weight,
        **decision,
        "early_stopping_rounds": plan.early_stopping_rounds,
        "target_transform": plan.target_transform,
        "supplied_feature_count": len(spec.feature_columns),
        "model_feature_count": train_features.shape[1],
        **record.diagnostics(),
    }
    return prediction_frame, len(categorical), loss, training


def run_kumo_candidate(
    spec: CandidateSpec,
    input_root: Path,
    output_root: Path,
) -> CandidateResult:
    """Run offline pretrained Kumo Tabular inference with eight estimators by default."""
    started = time.monotonic()
    bundle = load_candidate_dataset(spec, input_root)
    if len(spec.target_columns) != 1:
        raise ValueError("Kumo Tabular supports exactly one target")
    config = _KumoConfig.model_validate(spec.hyperparameters)
    _configure_offline_huggingface(spec, input_root, config)
    if len(spec.feature_columns) > 500:
        raise ValueError("Kumo candidates support at most 500 feature columns")

    try:
        import sdm
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Kumo requires the 'kumo' worker dependencies structured-data-models and torch"
        ) from exc

    if config.device_policy == "cuda_required" and not torch.cuda.is_available():
        raise RuntimeError("Kumo production candidates require an available CUDA device")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(config.cpu_threads)

    target = spec.target_columns[0]
    context = _sample_kumo_context(bundle.train, spec, config)
    context_frame = context.loc[:, [*spec.feature_columns, target]].copy()
    query_frame = bundle.predict.loc[:, list(spec.feature_columns)].copy()
    if spec.problem_type.task is TaskKind.CLASSIFICATION:
        context_frame[target] = context_frame[target].astype("string")
        query_frame[target] = pd.Series(
            pd.NA,
            index=query_frame.index,
            dtype="string",
        )
    else:
        query_frame[target] = np.nan
    combined = pd.concat(
        (context_frame, query_frame),
        ignore_index=True,
    )
    target_stype = (
        "categorical" if spec.problem_type.task is TaskKind.CLASSIFICATION else "numerical"
    )
    table = sdm.TableTensor.from_pandas(
        df=combined,
        stypes=sdm.infer_stypes(combined, overrides={target: target_stype}),
        device=device,
    )
    context_rows = len(context)
    model = sdm.models.KumoTabular(
        task=spec.problem_type.task.value,
        size=config.size,
        pretrained=True,
        device=device,
    )
    generator = torch.Generator(device=device).manual_seed(spec.seed)
    with torch.autocast(
        device.type,
        dtype=torch.float16,
        enabled=device.type == "cuda",
    ):
        result = model(
            x_context=table[:context_rows].drop_columns(target),
            y_context=table[:context_rows, target],
            x_query=table[context_rows:].drop_columns(target),
            num_estimators=config.num_estimators,
            generator=generator,
        )
    raw = result.to_pandas().reset_index(drop=True)
    inference_spec = spec
    if (
        config.lightgbm_weight > 0.0
        and spec.problem_type.task is TaskKind.CLASSIFICATION
        and metric_spec(spec.metric_id).prediction_kind is PredictionKind.LABEL
    ):
        inference_spec = spec.model_copy(update={"metric_id": MetricId.LOG_LOSS})
    prediction_frame, diagnostics = _kumo_predictions(inference_spec, raw, output_root)
    if config.lightgbm_weight > 0.0:
        lightgbm_spec = inference_spec.model_copy(
            update={
                "engine": CandidateEngine.LIGHTGBM,
                "hyperparameters": _kumo_lightgbm_parameters(spec, config),
            }
        )
        lightgbm_frame, _, _, _ = _lightgbm_prediction_frame(lightgbm_spec, bundle)
        prediction_frame = _blend_prediction_frames(
            prediction_frame,
            lightgbm_frame,
            lightgbm_weight=config.lightgbm_weight,
        )
    if inference_spec.metric_id is not spec.metric_id:
        prediction_frame = _probabilities_to_labels(prediction_frame, spec)
    diagnostics.update(
        {
            "engine": CandidateEngine.KUMO.value,
            "device": device.type,
            "model_size": config.size,
            "num_estimators": config.num_estimators,
            "context_rows": context_rows,
            "context_strategy": config.context_strategy,
            "lightgbm_weight": config.lightgbm_weight,
        }
    )
    return write_candidate_predictions(
        spec,
        bundle.predict_ids,
        prediction_frame,
        output_root,
        started=started,
        diagnostics=diagnostics,
    )


def _engineer_features(
    transform: FeatureTransform,
    bundle: DatasetBundle,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply candidate feature engineering and enforce the row and column contract.

    The transform receives copies, so the verified bundle stays intact. Prediction
    rows carry no labels, and scoring happens on the host, so an overfit transform
    lowers the trusted score instead of inflating it.
    """
    train, predict = bundle.train_features, bundle.predict_features
    produced = transform(train.copy(), predict.copy(), bundle.train_targets.copy())
    if (
        not isinstance(produced, tuple)
        or len(produced) != 2
        or not all(isinstance(frame, pd.DataFrame) for frame in produced)
    ):
        raise ValueError("feature engineering must return (train, predict) data frames")
    engineered_train, engineered_predict = produced
    if len(engineered_train) != len(train) or len(engineered_predict) != len(predict):
        raise ValueError("feature engineering must keep every training and prediction row")
    columns = [str(column) for column in engineered_train.columns]
    if columns != [str(column) for column in engineered_predict.columns]:
        raise ValueError(
            "feature engineering must return identical training and prediction columns"
        )
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("feature engineering must return uniquely named feature columns")
    return (
        engineered_train.set_axis(columns, axis=1).reset_index(drop=True),
        engineered_predict.set_axis(columns, axis=1).reset_index(drop=True),
    )


def _prepare_lightgbm_features(
    train: pd.DataFrame,
    predict: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Encode candidate-visible features into numeric and categorical LightGBM inputs.

    Timestamp columns, including text that consistently parses as dates, become
    numeric calendar parts a tree can split on. Other text stays categorical.
    """
    training: dict[str, pd.Series] = {}
    prediction: dict[str, pd.Series] = {}
    categorical: list[str] = []
    rows = len(train)
    supplied = {str(column) for column in train.columns}
    for column in train.columns:
        name = str(column)
        combined = pd.concat((train[column], predict[column]), ignore_index=True)
        if pd.api.types.is_datetime64_any_dtype(combined):
            parts = _calendar_parts(combined, name)
        elif (
            pd.api.types.is_object_dtype(combined)
            or pd.api.types.is_string_dtype(combined)
            or isinstance(combined.dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(combined)
        ):
            moments = parse_timestamps(combined)
            if moments is not None:
                parts = _calendar_parts(moments, name)
            else:
                categories = pd.Index(pd.unique(combined.dropna().astype(str)))
                parts = {name: pd.Series(pd.Categorical(combined.astype("string"), categories))}
                categorical.append(name)
        elif pd.api.types.is_numeric_dtype(combined):
            parts = {
                name: pd.to_numeric(combined, errors="raise").replace([np.inf, -np.inf], np.nan)
            }
        else:
            raise ValueError(f"LightGBM feature has unsupported dtype: {column}")
        for part, values in parts.items():
            if part != name and part in supplied:
                # A supplied column already owns this name; keep it over the derived part.
                continue
            training[part] = values.iloc[:rows].reset_index(drop=True)
            prediction[part] = values.iloc[rows:].reset_index(drop=True)
    return pd.DataFrame(training), pd.DataFrame(prediction), categorical


def _model_feature_names(columns: Sequence[str]) -> list[str]:
    """Return a distinct name LightGBM accepts for each feature column, in order.

    LightGBM refuses a feature name holding a quote, comma, colon, bracket, or
    brace, and rewrites whitespace to an underscore, after which two columns can
    share a name and it refuses both. Each such character becomes an underscore.
    A column whose name needs no change always keeps it; a rewritten name that
    is already taken gains a numeric suffix.
    """
    taken = {column for column in columns if not _UNSAFE_NAME_CHARACTERS.search(column)}
    names: list[str] = []
    for column in columns:
        name = column
        if column not in taken:
            base = _UNSAFE_NAME_CHARACTERS.sub("_", column)
            name, suffix = base, 2
            while name in taken:
                name, suffix = f"{base}__{suffix}", suffix + 1
            taken.add(name)
        names.append(name)
    return names


def parse_timestamps(series: pd.Series) -> pd.Series | None:
    """Parse text that consistently holds dates or times; otherwise return nothing.

    Args:
        series: Text values, which may include missing entries.

    Returns:
        Timestamps in UTC when a sample matches a numeric date layout and at
        least 95% of the values parse, and nothing for any other text.
    """
    observed = series.dropna().astype(str)
    if observed.empty:
        return None
    sample = observed.iloc[:: max(1, len(observed) // _TIMESTAMP_SAMPLE)]
    if not sample.str.fullmatch(_TIMESTAMP_PATTERN).all():
        return None
    text = series.astype("string")
    required = _TIMESTAMP_FRACTION * len(observed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        # One inferred format is fast; per-value inference covers inconsistent text.
        for layout in (None, "mixed"):
            moments = pd.to_datetime(text, errors="coerce", format=layout, utc=True)
            if moments.notna().sum() >= required:
                return moments
    return None


def _calendar_parts(moments: pd.Series, name: str) -> dict[str, pd.Series]:
    """Expand timestamps into numeric parts, omitting parts that never vary."""
    if moments.dt.tz is not None:
        moments = moments.dt.tz_convert("UTC").dt.tz_localize(None)
    missing = moments.isna()
    elapsed = (moments - pd.Timestamp(0)).dt.total_seconds()
    candidates = {
        "elapsed_days": elapsed / 86_400.0,
        "year": moments.dt.year,
        "month": moments.dt.month,
        "day": moments.dt.day,
        "weekday": moments.dt.dayofweek,
        "hour": moments.dt.hour + moments.dt.minute / 60.0,
    }
    parts: dict[str, pd.Series] = {}
    for suffix, values in candidates.items():
        numeric = values.astype(np.float64).mask(missing)
        if suffix == "elapsed_days" or numeric.nunique(dropna=True) > 1:
            parts[f"{name}__{suffix}"] = numeric
    return parts


def _sample_kumo_context(
    training: pd.DataFrame,
    spec: CandidateSpec,
    config: _KumoConfig,
) -> pd.DataFrame:
    desired = min(
        config.max_context_rows,
        len(training),
        max(2, int(np.ceil(len(training) * config.context_fraction))),
    )
    if desired >= len(training):
        return training.reset_index(drop=True)
    strategy = config.context_strategy
    if strategy == "auto":
        strategy = "stratified" if spec.problem_type.task is TaskKind.CLASSIFICATION else "uniform"
    indices = np.arange(len(training))
    if strategy == "stratified":
        if spec.problem_type.task is not TaskKind.CLASSIFICATION:
            raise ValueError("stratified Kumo context sampling requires classification")
        if desired < len(spec.class_labels):
            raise ValueError("Kumo context is too small to include every class")
        selected, _ = train_test_split(
            indices,
            train_size=desired,
            random_state=spec.seed,
            shuffle=True,
            stratify=training[spec.target_columns[0]].astype(str),
        )
    else:
        generator = np.random.default_rng(spec.seed)
        selected = generator.choice(indices, size=desired, replace=False)
    return cast(pd.DataFrame, training.iloc[np.sort(selected)].reset_index(drop=True))


def _kumo_lightgbm_parameters(
    spec: CandidateSpec,
    config: _KumoConfig,
) -> dict[str, JsonValue]:
    parameters = dict(config.lightgbm_parameters)
    if "loss" not in parameters:
        if spec.problem_type.task is TaskKind.REGRESSION:
            loss_id = LossId.SQUARED_ERROR
        elif len(spec.class_labels) == 2:
            loss_id = LossId.BINARY_LOG_LOSS
        else:
            loss_id = LossId.MULTICLASS_LOG_LOSS
        parameters["loss"] = {"loss_id": loss_id.value}
    return parameters


def _blend_prediction_frames(
    kumo: pd.DataFrame,
    lightgbm: pd.DataFrame,
    *,
    lightgbm_weight: float,
) -> pd.DataFrame:
    if tuple(kumo.columns) != tuple(lightgbm.columns) or len(kumo) != len(lightgbm):
        raise ValueError("Kumo and LightGBM predictions are not schema-compatible")
    kumo_values = kumo.to_numpy(dtype=np.float64)
    lightgbm_values = lightgbm.to_numpy(dtype=np.float64)
    blended = (1.0 - lightgbm_weight) * kumo_values + lightgbm_weight * lightgbm_values
    return pd.DataFrame(blended, columns=kumo.columns)


def _probabilities_to_labels(
    probabilities: pd.DataFrame,
    spec: CandidateSpec,
) -> pd.DataFrame:
    values = probabilities.to_numpy(dtype=np.float64)
    if len(spec.class_labels) == 2:
        indices = (values.reshape(-1) >= 0.5).astype(np.int64)
    else:
        indices = np.argmax(values, axis=1)
    return pd.DataFrame({spec.target_columns[0]: [spec.class_labels[index] for index in indices]})


def _lightgbm_parameters(
    spec: CandidateSpec,
) -> tuple[dict[str, Any], LossSpec | None, _TrainingPlan]:
    unknown = set(spec.hyperparameters) - {*_LIGHTGBM_PARAMETERS, "loss"}
    if unknown:
        raise ValueError(f"unsupported LightGBM hyperparameters: {sorted(unknown)}")
    plan_fields = set(_TrainingPlan.model_fields)
    plan = _TrainingPlan.model_validate(
        {key: value for key, value in spec.hyperparameters.items() if key in plan_fields}
    )
    parameters = {
        key: value
        for key, value in spec.hyperparameters.items()
        if key != "loss" and key not in plan_fields
    }
    defaults: dict[str, Any] = {
        "n_estimators": 100,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "n_jobs": _thread_budget(),
        "random_state": spec.seed,
        "verbosity": -1,
        "deterministic": True,
        "force_col_wise": True,
    }
    defaults.update(parameters)
    raw_loss = spec.hyperparameters.get("loss")
    loss = None
    if raw_loss is not None:
        if not isinstance(raw_loss, dict):
            raise ValueError("LightGBM loss must be an object")
        loss = LossSpec.model_validate(raw_loss, strict=False)
    return defaults, loss, plan


def _thread_budget() -> int:
    """Return the worker threads the sandbox grants, and one when it grants none.

    The sandbox sets ``OMP_NUM_THREADS`` to the container's whole CPU limit. With
    ``deterministic`` and ``force_col_wise`` set, LightGBM produces the same model
    at every thread count, so the budget changes training time and not the score.
    """
    try:
        return max(1, int(os.environ.get("OMP_NUM_THREADS", "1")))
    except ValueError:
        return 1


def _fit_lightgbm_classifier(
    spec: CandidateSpec,
    train: pd.DataFrame,
    target: pd.Series,
    predict: pd.DataFrame,
    categorical: list[str],
    parameters: dict[str, Any],
    loss: LossSpec | None,
    plan: _TrainingPlan,
    record: _FitRecord,
) -> tuple[dict[str, np.ndarray[Any, Any]], dict[str, JsonValue]]:
    """Fit the classifier ensemble and return its outputs beside the decision it used."""
    labels = spec.class_labels
    tuned = plan.decision_threshold == "tuned"
    if tuned and (plan.folds < 2 or not tuned_decision_supported(spec.metric_id, labels)):
        raise ValueError(
            "decision_threshold='tuned' requires folds >= 2 and either binary classification "
            f"scored on one of {sorted(metric.value for metric in _THRESHOLD_METRICS)} or "
            f"integer ratings scored on {MetricId.QWK.value}"
        )
    observed = set(target)
    if observed != set(labels):
        raise ValueError(
            f"training classes differ from candidate classes: {sorted(observed)} != {labels}"
        )
    encoding = {label: index for index, label in enumerate(labels)}
    encoded = target.map(encoding).to_numpy(dtype=np.int64)
    weights: np.ndarray[Any, Any] | None = None
    if plan.class_weight == "balanced":
        weights = (len(encoded) / (len(labels) * np.bincount(encoded)))[encoded]
    custom = loss is not None
    if custom:
        assert loss is not None
        expected_loss = LossId.BINARY_LOG_LOSS if len(labels) == 2 else LossId.MULTICLASS_LOG_LOSS
        if loss.loss_id is not expected_loss:
            raise ValueError(f"{len(labels)}-class classification requires {expected_loss.value}")
        objective = build_lightgbm_objective(loss)
        parameters["objective"] = objective if weights is None else _weighted(objective)
        if len(labels) > 2:
            parameters["num_class"] = len(labels)
    metric: _EvalMetric = "binary_logloss" if len(labels) == 2 else "multi_logloss"
    if custom:
        metric = _log_loss_metric(len(labels))
        # LightGBM would also score its built-in log loss on the raw margins a custom
        # objective returns, and early stopping halts on whichever metric stalls first.
        parameters["metric"] = "None"

    def predict_probabilities(
        model: lgb.LGBMModel, offset: _Offset, rows: pd.DataFrame
    ) -> np.ndarray[Any, Any]:
        classifier = cast("lgb.LGBMClassifier", model)
        if not custom:
            return np.asarray(classifier.predict_proba(rows), dtype=np.float64)
        margins = np.asarray(classifier.predict(rows, raw_score=True), dtype=np.float64)
        return _margins_to_probabilities(margins + offset)

    probabilities, held_out = _fit_lightgbm_ensemble(
        lambda overrides: lgb.LGBMClassifier(**{**parameters, **overrides}),
        train,
        encoded,
        predict,
        categorical,
        plan,
        metric,
        predict_probabilities,
        record,
        seed=spec.seed,
        strata=encoded,
        weights=weights,
        center=_class_prior_margins(len(labels)) if custom else None,
        hold_out=tuned,
    )
    kind = metric_spec(spec.metric_id).prediction_kind
    columns = prediction_columns(spec.metric_id, spec.target_columns, labels)
    decision: dict[str, JsonValue] = {"decision_threshold": None}
    if kind is PredictionKind.PROBABILITY:
        if len(labels) == 2:
            return {columns[0]: probabilities[:, 1]}, decision
        return {column: probabilities[:, index] for index, column in enumerate(columns)}, decision
    hard = np.argmax(probabilities, axis=1)
    if held_out is not None and spec.metric_id is MetricId.QWK:
        ratings = _ratings(labels)
        assert ratings is not None
        scored = np.isfinite(held_out).all(axis=1)
        cutoffs = _tune_rating_cutoffs(encoded[scored], held_out[scored], ratings)
        decision["rating_cutoffs"] = None
        if cutoffs is not None:
            decision["rating_cutoffs"] = [float(f"{cutoff:.6g}") for cutoff in cutoffs]
            hard = _rate(probabilities, ratings, cutoffs)
    elif held_out is not None:
        scored = np.isfinite(held_out[:, 1])
        threshold = _tune_threshold(spec.metric_id, (encoded == 1)[scored], held_out[scored, 1])
        decision["decision_threshold"] = threshold
        hard = (probabilities[:, 1] >= threshold).astype(np.int64)
    return {columns[0]: np.asarray([labels[index] for index in hard], dtype=object)}, decision


def tuned_decision_supported(metric_id: MetricId, class_labels: tuple[str, ...]) -> bool:
    """Report whether ``decision_threshold='tuned'`` applies to a classification candidate.

    Args:
        metric_id: Metric the candidate is scored on.
        class_labels: Classes the candidate contract declares.

    Returns:
        True for two classes scored on accuracy, balanced accuracy, F1, or MCC, and
        for distinct integer ratings scored on quadratic weighted kappa.
    """
    if metric_id is MetricId.QWK:
        return len(class_labels) >= 2 and _ratings(class_labels) is not None
    return len(class_labels) == 2 and metric_id in _THRESHOLD_METRICS


def _ratings(labels: tuple[str, ...]) -> np.ndarray[Any, Any] | None:
    """Return each class label as a number when all are distinct integers, else nothing."""
    try:
        values = np.asarray([float(label) for label in labels], dtype=np.float64)
    except ValueError:
        return None
    if not np.isfinite(values).all() or (values != np.round(values)).any():
        return None
    return values if len(np.unique(values)) == len(values) else None


def _tune_rating_cutoffs(
    encoded: np.ndarray[Any, Any],
    probability: np.ndarray[Any, Any],
    ratings: np.ndarray[Any, Any],
) -> np.ndarray[Any, Any] | None:
    """Choose cutoffs on the expected rating that maximize quadratic weighted kappa.

    Args:
        encoded: Class index of each held-out training row.
        probability: Each row's class probabilities from models that did not fit it.
        ratings: Numeric rating of each class, in class-index order.

    Returns:
        One ascending cutoff between each pair of neighboring ratings, or nothing
        when no cutoffs clearly beat the most probable rating.

    The most probable rating ignores how far apart two ratings are, while kappa
    penalizes a miss by the squared distance. The probability-weighted mean
    rating orders rows along the scale, and the cutoffs that split it start at
    the midpoints between ratings and are improved one at a time. They are kept
    only when their kappa on the held-out rows exceeds that of the most
    probable rating by more than ``0.5 / sqrt(rows)``.
    """
    count = len(ratings)
    order = np.argsort(ratings)
    levels = ratings[order]
    position = np.empty(count, dtype=np.int64)
    position[order] = np.arange(count)
    truth = position[encoded]
    weights = np.square(levels[:, None] - levels[None, :])

    def kappa(predicted: np.ndarray[Any, Any]) -> float:
        counts = np.bincount(truth * count + predicted, minlength=count * count)
        observed = counts.reshape(count, count).astype(np.float64)
        chance = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / observed.sum()
        disagreement = float((weights * chance).sum())
        if disagreement <= 0.0:
            return 0.0
        return 1.0 - float((weights * observed).sum()) / disagreement

    expected = probability @ ratings
    cutoffs: np.ndarray[Any, Any] = (levels[:-1] + levels[1:]) / 2.0
    best = kappa(np.searchsorted(cutoffs, expected, side="right"))
    for _ in range(_RATING_ROUNDS):
        for index in range(count - 1):
            lower = levels[0] if index == 0 else cutoffs[index - 1]
            upper = levels[-1] if index == count - 2 else cutoffs[index + 1]
            for trial in np.linspace(lower, upper, _RATING_GRID + 2)[1:-1]:
                moved = cutoffs.copy()
                moved[index] = trial
                score = kappa(np.searchsorted(moved, expected, side="right"))
                if score > best + 1e-12:
                    best, cutoffs = score, moved
    reference = kappa(position[np.argmax(probability, axis=1)])
    if best - reference <= _THRESHOLD_NOISE / np.sqrt(len(truth)):
        return None
    return cutoffs


def _rate(
    probability: np.ndarray[Any, Any],
    ratings: np.ndarray[Any, Any],
    cutoffs: np.ndarray[Any, Any],
) -> np.ndarray[Any, Any]:
    """Return the class index whose rating interval holds each row's expected rating."""
    order = np.argsort(ratings)
    return cast(
        "np.ndarray[Any, Any]",
        order[np.searchsorted(cutoffs, probability @ ratings, side="right")],
    )


def _fit_lightgbm_regressors(
    spec: CandidateSpec,
    train: pd.DataFrame,
    targets: pd.DataFrame,
    predict: pd.DataFrame,
    categorical: list[str],
    parameters: dict[str, Any],
    loss: LossSpec | None,
    plan: _TrainingPlan,
    record: _FitRecord,
) -> dict[str, np.ndarray[Any, Any]]:
    if loss is not None:
        parameters["objective"] = build_lightgbm_objective(loss)
    metric = _regression_metric(absolute=spec.metric_id is MetricId.MAE)
    # Early stopping follows the supplied metric alone, not LightGBM's default beside it.
    parameters["metric"] = "None"
    outputs: dict[str, np.ndarray[Any, Any]] = {}
    for target in spec.target_columns:
        values = pd.to_numeric(targets[target], errors="raise").to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"training target contains non-finite values: {target}")
        logarithmic = plan.target_transform == "log1p"
        if logarithmic:
            if values.min() <= -1.0:
                raise ValueError(f"log1p target_transform requires targets above -1: {target}")
            values = np.log1p(values)
        prediction, _ = _fit_lightgbm_ensemble(
            lambda overrides: lgb.LGBMRegressor(**{**parameters, **overrides}),
            train,
            values,
            predict,
            categorical,
            plan,
            metric,
            lambda model, offset, rows: np.asarray(model.predict(rows), dtype=np.float64) + offset,
            record,
            seed=spec.seed,
            center=_regression_center(loss),
        )
        if logarithmic:
            # Fold models are averaged in log space before the single inversion.
            prediction = np.expm1(prediction)
        if spec.metric_id is MetricId.RMSLE:
            prediction = np.maximum(prediction, 0.0)
        outputs[target] = prediction
    return outputs


def _partitions(
    rows: int,
    plan: _TrainingPlan,
    seed: int,
    *,
    strata: np.ndarray[Any, Any] | None,
) -> list[_Partition]:
    """Split training rows only; validation and acceptance rows never reach a candidate.

    A class with too few rows to appear on both sides of every split is never
    held out: its rows join each fitted partition, so every model sees every class.
    """
    indices = np.arange(rows)
    if plan.folds == 1 and plan.early_stopping_rounds == 0:
        return [(indices, None)]
    retained = np.empty(0, dtype=indices.dtype)
    if strata is not None:
        small = np.bincount(strata)[strata] < max(2, plan.folds)
        retained, indices, strata = indices[small], indices[~small], strata[~small]
    if plan.folds == 1:
        fit, holdout = train_test_split(
            indices,
            test_size=_HOLDOUT_FRACTION,
            random_state=seed,
            shuffle=True,
            stratify=strata,
        )
        return [(np.sort(np.concatenate((fit, retained))), np.sort(holdout))]
    if len(indices) < plan.folds * 2:
        raise ValueError(
            f"{plan.folds} folds require at least {plan.folds * 2} training rows in classes "
            "large enough to hold out"
        )
    splitter = (
        KFold(n_splits=plan.folds, shuffle=True, random_state=seed)
        if strata is None
        else StratifiedKFold(n_splits=plan.folds, shuffle=True, random_state=seed)
    )
    return [
        (np.sort(np.concatenate((indices[fit], retained))), indices[holdout])
        for fit, holdout in splitter.split(indices, strata)
    ]


def _fit_lightgbm_ensemble(
    build: Callable[[dict[str, Any]], lgb.LGBMModel],
    train: pd.DataFrame,
    target: np.ndarray[Any, Any],
    unlabeled: pd.DataFrame,
    categorical: list[str],
    plan: _TrainingPlan,
    metric: _EvalMetric,
    predict: _Predict,
    record: _FitRecord,
    *,
    seed: int,
    strata: np.ndarray[Any, Any] | None = None,
    weights: np.ndarray[Any, Any] | None = None,
    center: _Center | None = None,
    hold_out: bool = False,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any] | None]:
    """Average fold models over every seed, refitting early-stopped single fits.

    Each seed draws its own training-only partitions and estimator randomness.
    A custom objective starts from ``center`` of the rows it is fitted on, and
    ``predict`` receives that starting score to add back to the raw output.

    With ``hold_out`` and at least two folds, the second value holds each training
    row's output from the fold models that did not fit it, averaged over seeds.
    Early stopping also reads those rows, so the outputs are slightly optimistic.
    A row no fold holds out, because its class is too small, is left as NaN.
    """
    predictions: list[np.ndarray[Any, Any]] = []
    held_out: np.ndarray[Any, Any] | None = None
    covered = np.zeros(len(train), dtype=bool)

    def fit(
        model: lgb.LGBMModel,
        rows: np.ndarray[Any, Any],
        holdout: np.ndarray[Any, Any] | None,
    ) -> _Offset:
        offset: _Offset = 0.0
        options: dict[str, Any] = {}
        if weights is not None:
            options["sample_weight"] = weights[rows]
        if center is not None:
            offset = center(target[rows], None if weights is None else weights[rows])
            options["init_score"] = _repeat(offset, len(rows))
        if holdout is not None:
            options["eval_set"] = [(train.iloc[holdout], target[holdout])]
            options["eval_metric"] = metric
            options["callbacks"] = [lgb.early_stopping(plan.early_stopping_rounds, verbose=False)]
            if center is not None:
                options["eval_init_score"] = [_repeat(offset, len(holdout))]
        model.fit(train.iloc[rows], target[rows], categorical_feature=categorical, **options)
        return offset

    everything = np.arange(len(train))
    for member in range(plan.seeds):
        member_seed = seed + member
        randomness = {"random_state": member_seed}
        for fit_rows, holdout_rows in _partitions(len(train), plan, member_seed, strata=strata):
            model = build(randomness)
            stopping = holdout_rows is not None and plan.early_stopping_rounds > 0
            offset = fit(model, fit_rows, holdout_rows if stopping else None)
            if stopping:
                best = record.observe_stopping(model)
                if plan.folds == 1:
                    model = build({**randomness, "n_estimators": best})
                    offset = fit(model, everything, None)
            record.observe_gain(model)
            predictions.append(predict(model, offset, unlabeled))
            if hold_out and plan.folds > 1 and holdout_rows is not None:
                output = predict(model, offset, train.iloc[holdout_rows])
                if held_out is None:
                    held_out = np.zeros((len(train), *output.shape[1:]), dtype=np.float64)
                held_out[holdout_rows] += output / plan.seeds
                covered[holdout_rows] = True
    if held_out is not None:
        held_out[~covered] = np.nan
    return np.mean(predictions, axis=0), held_out


def _tune_threshold(
    metric_id: MetricId,
    positive: np.ndarray[Any, Any],
    probability: np.ndarray[Any, Any],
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
    grid = np.linspace(0.0, 1.0, _THRESHOLD_GRID + 2)[1:-1]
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
    margin = _THRESHOLD_WINDOW // 2
    smoothed = np.convolve(
        np.pad(scores, margin, mode="edge"),
        np.full(_THRESHOLD_WINDOW, 1.0 / _THRESHOLD_WINDOW),
        mode="valid",
    )
    default = smoothed[_THRESHOLD_GRID // 2]
    if smoothed.max() - default <= _THRESHOLD_NOISE / np.sqrt(len(probability)):
        return 0.5
    best = grid[smoothed >= smoothed.max() - 1e-12]
    return float(best[np.argmin(np.abs(best - 0.5))])


def _confusion_score(
    metric_id: MetricId,
    true_positive: np.ndarray[Any, Any],
    false_positive: np.ndarray[Any, Any],
    false_negative: np.ndarray[Any, Any],
    true_negative: np.ndarray[Any, Any],
) -> np.ndarray[Any, Any]:
    """Score binary confusion counts; an undefined ratio scores zero, as scikit-learn does."""

    def ratio(numerator: np.ndarray[Any, Any], denominator: np.ndarray[Any, Any]) -> Any:
        return np.divide(
            numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0.0
        )

    if metric_id is MetricId.ACCURACY:
        total = true_positive + false_positive + false_negative + true_negative
        return cast("np.ndarray[Any, Any]", ratio(true_positive + true_negative, total))
    if metric_id is MetricId.F1:
        return cast(
            "np.ndarray[Any, Any]",
            ratio(2.0 * true_positive, 2.0 * true_positive + false_positive + false_negative),
        )
    if metric_id is MetricId.BALANCED_ACCURACY:
        recall = ratio(true_positive, true_positive + false_negative)
        specificity = ratio(true_negative, true_negative + false_positive)
        return cast("np.ndarray[Any, Any]", (recall + specificity) / 2.0)
    if metric_id is MetricId.MCC:
        spread = np.sqrt(
            (true_positive + false_positive)
            * (true_positive + false_negative)
            * (true_negative + false_positive)
            * (true_negative + false_negative)
        )
        return cast(
            "np.ndarray[Any, Any]",
            ratio(true_positive * true_negative - false_positive * false_negative, spread),
        )
    raise ValueError(f"no decision threshold can be tuned for {metric_id.value}")


def _repeat(offset: _Offset, rows: int) -> np.ndarray[Any, Any]:
    """Expand one starting score, scalar or per class, to every row."""
    return np.broadcast_to(offset, (rows, *np.shape(offset))).copy()


def _weighted(objective: LightGBMObjective) -> Callable[..., Any]:
    """Scale an objective's gradient and Hessian by LightGBM's per-row weights.

    LightGBM applies sample weights to built-in objectives only; it hands them to
    a three-argument custom objective and uses the returned derivatives unchanged.
    """

    def evaluate(
        labels: np.ndarray[Any, Any],
        predictions: np.ndarray[Any, Any],
        weight: np.ndarray[Any, Any],
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        gradient, hessian = objective(labels, predictions)
        scale = np.asarray(weight, dtype=np.float64).reshape(-1, *([1] * (gradient.ndim - 1)))
        return gradient * scale, hessian * scale

    return evaluate


def _class_prior_margins(class_count: int) -> _Center:
    """Start a custom classification objective at the training class frequencies.

    LightGBM boosts its built-in objectives from the class prior but starts a
    custom objective at zero, which spends early trees relearning the base rate.
    """

    def center(encoded: np.ndarray[Any, Any], weights: np.ndarray[Any, Any] | None) -> _Offset:
        counts = np.bincount(encoded, weights=weights, minlength=class_count)
        priors = np.clip(counts / counts.sum(), 1e-6, 1.0)
        if class_count == 2:
            return float(np.log(priors[1] / priors[0]))
        return np.log(priors)

    return center


def _regression_center(loss: LossSpec | None) -> _Center | None:
    """Choose the constant a custom objective starts from.

    LightGBM boosts built-in objectives from the target average but starts custom
    objectives at zero, which bounded-gradient losses cannot recover from.
    """
    if loss is None:
        return None
    if loss.loss_id is LossId.SMOOTH_QUANTILE:
        return lambda values, _: float(np.quantile(values, loss.quantile))
    if loss.loss_id in {LossId.PSEUDO_HUBER, LossId.SMOOTH_L1}:
        return lambda values, _: float(np.median(values))
    return lambda values, _: float(np.mean(values))


def _margins_to_probabilities(margins: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    if margins.ndim == 1:
        positive = 1.0 / (1.0 + np.exp(-np.clip(margins, -40.0, 40.0)))
        return np.column_stack((1.0 - positive, positive))
    shifted = margins - margins.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return cast("np.ndarray[Any, Any]", exponentials / exponentials.sum(axis=1, keepdims=True))


def _log_loss_metric(class_count: int) -> _EvalMetric:
    """Score raw margins from a custom objective on training-only holdout rows."""

    def evaluate(
        truth: np.ndarray[Any, Any], margins: np.ndarray[Any, Any]
    ) -> tuple[str, float, bool]:
        raw = np.asarray(margins, dtype=np.float64)
        if class_count > 2 and raw.ndim == 1:
            raw = raw.reshape(class_count, -1).T
        probabilities = _margins_to_probabilities(raw)
        chosen = probabilities[np.arange(len(truth)), np.asarray(truth, dtype=np.int64)]
        return "log_loss", float(-np.log(np.clip(chosen, 1e-15, 1.0)).mean()), False

    return evaluate


def _regression_metric(*, absolute: bool) -> _EvalMetric:
    def evaluate(
        truth: np.ndarray[Any, Any], predictions: np.ndarray[Any, Any]
    ) -> tuple[str, float, bool]:
        residual = np.asarray(predictions, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
        if absolute:
            return "mae", float(np.abs(residual).mean()), False
        return "mse", float(np.square(residual).mean()), False

    return evaluate


def _configure_offline_huggingface(
    spec: CandidateSpec,
    input_root: Path,
    config: _KumoConfig,
) -> None:
    cache_relative = spec.offline_assets.get("hf_cache")
    manifest_relative = spec.offline_assets.get("kumo_manifest")
    if cache_relative is None:
        raise ValueError("Kumo requires offline_assets['hf_cache']")
    if manifest_relative is None:
        raise ValueError("Kumo requires offline_assets['kumo_manifest']")
    cache = (input_root.resolve() / cache_relative).resolve()
    try:
        cache.relative_to(input_root.resolve())
    except ValueError as exc:
        raise ValueError("Kumo Hugging Face cache escapes the input root") from exc
    if not cache.is_dir():
        raise FileNotFoundError(f"mounted Kumo cache does not exist: {cache_relative}")
    manifest_path = (input_root.resolve() / manifest_relative).resolve()
    try:
        manifest_path.relative_to(input_root.resolve())
    except ValueError as exc:
        raise ValueError("Kumo asset manifest escapes the input root") from exc
    if not manifest_path.is_file():
        raise FileNotFoundError(f"mounted Kumo asset manifest does not exist: {manifest_relative}")
    manifest = KumoAssetManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    if manifest.repository != _KUMO_REPOSITORY or manifest.revision != _KUMO_REVISION:
        raise ValueError("Kumo assets are not pinned to nvidia/Kumo-Tabular v1.0.1")
    if manifest.size != config.size:
        raise ValueError(
            f"Kumo asset size {manifest.size!r} does not match candidate size {config.size!r}"
        )
    os.environ["HF_HUB_CACHE"] = str(cache)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(cache)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from huggingface_hub import constants as huggingface_constants

    huggingface_constants.HF_HUB_CACHE = str(cache)
    huggingface_constants.HUGGINGFACE_HUB_CACHE = str(cache)
    _verify_kumo_files(cache, manifest)


def _kumo_predictions(
    spec: CandidateSpec,
    raw: pd.DataFrame,
    output_root: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    columns = prediction_columns(spec.metric_id, spec.target_columns, spec.class_labels)
    if spec.problem_type.task is TaskKind.CLASSIFICATION:
        aligned = raw.set_axis(tuple(str(column) for column in raw.columns), axis=1)
        missing = set(spec.class_labels) - set(aligned.columns)
        if missing:
            raise ValueError(f"Kumo output omitted classes: {sorted(missing)}")
        probabilities = aligned.loc[:, list(spec.class_labels)].to_numpy(dtype=np.float64)
        if metric_spec(spec.metric_id).prediction_kind is PredictionKind.PROBABILITY:
            if len(spec.class_labels) == 2:
                frame = pd.DataFrame({columns[0]: probabilities[:, 1]})
            else:
                frame = pd.DataFrame(
                    {column: probabilities[:, index] for index, column in enumerate(columns)}
                )
        else:
            hard = np.argmax(probabilities, axis=1)
            frame = pd.DataFrame({columns[0]: [spec.class_labels[index] for index in hard]})
        return frame, {"raw_output_columns": list(map(str, raw.columns))}

    expected_quantiles = [f"q{index:03d}" for index in range(1, 1000)]
    if list(map(str, raw.columns)) != expected_quantiles:
        raise ValueError("Kumo regression output did not contain q001 through q999")
    quantiles = raw.to_numpy(dtype=np.float64)
    if not np.isfinite(quantiles).all():
        raise ValueError("Kumo returned non-finite quantiles")
    if spec.metric_id is MetricId.MAE:
        point = quantiles[:, 499]
    elif spec.metric_id is MetricId.RMSLE:
        point = np.expm1(np.log1p(np.maximum(quantiles, 0.0)).mean(axis=1))
    else:
        point = quantiles.mean(axis=1)
    output_root.mkdir(parents=True, exist_ok=True)
    quantile_path = output_root / "quantiles.csv"
    if quantile_path.exists():
        raise FileExistsError(f"Kumo quantile artifact already exists: {quantile_path}")
    raw.to_csv(quantile_path, index=False)
    return (
        pd.DataFrame({columns[0]: point}),
        {
            "quantiles_path": quantile_path.relative_to(output_root).as_posix(),
            "quantiles_sha256": _sha256(quantile_path),
            "point_reduction": (
                "median"
                if spec.metric_id is MetricId.MAE
                else "log_quantile_mean"
                if spec.metric_id is MetricId.RMSLE
                else "quantile_mean"
            ),
        },
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def provision_kumo_assets(output: Path, *, size: str = "small") -> KumoAssetManifest:
    """Download the pinned Kumo files for a manually approved offline worker gate.

    This provisioning function is deliberately separate from candidate execution.
    Candidate sandboxes remain network-disabled and accept only the resulting
    cache plus its digest manifest.
    """
    if size not in {"small", "medium", "large"}:
        raise ValueError("Kumo size must be small, medium, or large")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError("huggingface-hub is required to provision Kumo assets") from exc
    destination = output.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    cache = destination / "hf-cache"
    cache.mkdir(exist_ok=True)
    filenames = ("config.json", f"{size}/classifier.pt", f"{size}/regressor.pt")
    files: list[KumoFile] = []
    for filename in filenames:
        resolved = Path(
            hf_hub_download(
                repo_id=_KUMO_REPOSITORY,
                filename=filename,
                revision=_KUMO_REVISION,
                cache_dir=cache,
                local_files_only=False,
            )
        ).resolve()
        files.append(
            KumoFile(
                filename=filename,
                sha256=_sha256(resolved),
                size_bytes=resolved.stat().st_size,
            )
        )
    manifest = KumoAssetManifest(size=size, files=tuple(files))
    manifest_path = destination / "manifest.json"
    if manifest_path.exists():
        existing = KumoAssetManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        if existing != manifest:
            raise FileExistsError("existing Kumo manifest does not match provisioned files")
    else:
        temporary = destination / ".manifest.json.tmp"
        temporary.write_text(
            manifest.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(manifest_path)
    return manifest


def _verify_kumo_files(cache: Path, manifest: KumoAssetManifest) -> None:
    from huggingface_hub import hf_hub_download

    for expected in manifest.files:
        resolved = Path(
            hf_hub_download(
                repo_id=manifest.repository,
                filename=expected.filename,
                revision=manifest.revision,
                cache_dir=cache,
                local_files_only=True,
            )
        ).resolve()
        if resolved.stat().st_size != expected.size_bytes or _sha256(resolved) != expected.sha256:
            raise ValueError(f"Kumo asset failed digest verification: {expected.filename}")


def main(argv: list[str] | None = None) -> int:
    """Run explicit asset provisioning commands; candidate execution uses the runner."""
    parser = argparse.ArgumentParser(description="AGENT-K tabular worker utilities")
    subparsers = parser.add_subparsers(dest="command", required=True)
    provision = subparsers.add_parser(
        "provision-kumo",
        help="download pinned Kumo assets for later offline candidate execution",
    )
    provision.add_argument("--output", type=Path, required=True)
    provision.add_argument(
        "--size",
        choices=("small", "medium", "large"),
        default="small",
    )
    arguments = parser.parse_args(argv)
    if arguments.command == "provision-kumo":
        manifest = provision_kumo_assets(arguments.output, size=arguments.size)
        print(json.dumps(manifest.model_dump(mode="json"), indent=2))
        return 0
    parser.error(f"unsupported command: {arguments.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
