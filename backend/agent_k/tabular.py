"""Production tabular candidates using LightGBM and NVIDIA Kumo Tabular.

(c) Mike Casale 2025.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import argparse
import hashlib
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final, Literal, cast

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
from .losses import LossId, LossSpec, build_lightgbm_objective
from .metrics import MetricId, PredictionKind, metric_spec, prediction_columns

__all__ = (
    "FeatureTransform",
    "KumoAssetManifest",
    "KumoFile",
    "describe_hyperparameters",
    "main",
    "provision_kumo_assets",
    "run_candidate",
    "run_kumo_candidate",
    "run_lightgbm_candidate",
)

_KUMO_REPOSITORY: Final[str] = "nvidia/Kumo-Tabular"
_KUMO_REVISION: Final[str] = "v1.0.1"

_HOLDOUT_FRACTION: Final[float] = 0.15
_MAX_ENGINEERED_FEATURES: Final[int] = 5_000

_LIGHTGBM_PARAMETERS: Final[frozenset[str]] = frozenset(
    {
        "boosting_type",
        "cat_l2",
        "cat_smooth",
        "class_weight",
        "colsample_bynode",
        "colsample_bytree",
        "early_stopping_rounds",
        "extra_trees",
        "folds",
        "learning_rate",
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
        "scale_pos_weight",
        "seeds",
        "subsample",
        "subsample_freq",
        "target_transform",
    }
)

type FeatureTransform = Callable[
    [pd.DataFrame, pd.DataFrame, pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame]
]
"""Candidate feature engineering over ``(train_features, predict_features, train_targets)``.

Returns the engineered training and prediction features. Both frames keep their
row order and count and share identical columns. Targets are training labels only.
"""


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

    early_stopping_rounds: int = Field(default=0, ge=0, le=1_000)
    folds: int = Field(default=1, ge=1, le=10)
    seeds: int = Field(default=1, ge=1, le=8)
    target_transform: Literal["auto", "identity", "log1p"] = "auto"


type _Partition = tuple[np.ndarray[Any, Any], np.ndarray[Any, Any] | None]
type _EvalMetric = (
    str | Callable[[np.ndarray[Any, Any], np.ndarray[Any, Any]], tuple[str, float, bool]]
)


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
    transform: FeatureTransform | None = None,
) -> CandidateResult:
    """Run the selected tabular engine inside an offline candidate sandbox.

    Args:
        spec: Candidate contract naming the engine, metric, and hyperparameters.
        input_root: Mounted candidate inputs; hidden labels are never present.
        output_root: Directory receiving the prediction artifact.
        transform: Optional feature engineering applied before the engine trains.

    Returns:
        Metadata describing the written prediction artifact.

    Raises:
        ValueError: The engine is unsupported or the transform breaks its contract.
    """
    if spec.engine is CandidateEngine.LIGHTGBM:
        return run_lightgbm_candidate(spec, input_root, output_root, transform=transform)
    if spec.engine is CandidateEngine.KUMO:
        return run_kumo_candidate(spec, input_root, output_root, transform=transform)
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
        f"Training plan (JSON schema): {hyperparameter_schema(_TrainingPlan)}; "
        "folds >= 2 averages one model per fold, early_stopping_rounds > 0 stops on "
        "held-out training rows, and seeds >= 2 averages models that differ only in "
        "random_state, which helps once subsample or colsample_bytree is below 1. "
        "target_transform applies to regression: log1p trains on log1p(target) and "
        "inverts predictions, and auto selects it for rmsle only. "
        "Feature engineering: engineer_features(train, predict, targets) may add, replace, "
        "or drop feature columns; it must return both frames with identical columns and "
        "unchanged row order, fit every statistic on train only, and treat targets as "
        "training labels. "
        f"Optional custom objective under the 'loss' key (JSON schema): "
        f"{hyperparameter_schema(LossSpec)}; classification requires binary_log_loss or "
        "multiclass_log_loss to match the class count. Regression objectives start from a "
        "training-target constant, and delta, epsilon, and smoothing are in target units."
    )


def run_lightgbm_candidate(
    spec: CandidateSpec,
    input_root: Path,
    output_root: Path,
    *,
    transform: FeatureTransform | None = None,
) -> CandidateResult:
    """Train LightGBM models and emit metric-appropriate predictions."""
    started = time.monotonic()
    bundle = load_candidate_dataset(spec, input_root)
    prediction_frame, categorical_count, loss, training = _lightgbm_prediction_frame(
        spec, bundle, transform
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
    transform: FeatureTransform | None = None,
) -> tuple[pd.DataFrame, int, LossSpec | None, dict[str, JsonValue]]:
    train_features, predict_features, categorical = _prepare_lightgbm_features(
        *_engineer_features(bundle, transform)
    )
    parameters, loss, plan = _lightgbm_parameters(spec)
    best_iterations: list[int] = []
    outputs: dict[str, np.ndarray[Any, Any]] = {}
    if spec.problem_type.task is TaskKind.CLASSIFICATION:
        if len(spec.target_columns) != 1:
            raise ValueError("classification candidates require exactly one target")
        target = bundle.train_targets.iloc[:, 0].astype(str)
        outputs = _fit_lightgbm_classifier(
            spec,
            train_features,
            target,
            predict_features,
            categorical,
            parameters,
            loss,
            plan,
            best_iterations,
        )
    else:
        outputs = _fit_lightgbm_regressors(
            spec,
            train_features,
            bundle.train_targets,
            predict_features,
            categorical,
            parameters,
            loss,
            plan,
            best_iterations,
        )
    columns = prediction_columns(spec.metric_id, spec.target_columns, spec.class_labels)
    prediction_frame = pd.DataFrame({column: outputs[column] for column in columns})
    training: dict[str, JsonValue] = {
        "folds": plan.folds,
        "seeds": plan.seeds,
        "early_stopping_rounds": plan.early_stopping_rounds,
        "best_iterations": cast("list[JsonValue]", best_iterations),
        "feature_count": len(train_features.columns),
        "engineered_features": transform is not None,
    }
    if spec.problem_type.task is TaskKind.REGRESSION:
        training["target_transform"] = _target_transform(spec, plan)
    return prediction_frame, len(categorical), loss, training


def run_kumo_candidate(
    spec: CandidateSpec,
    input_root: Path,
    output_root: Path,
    *,
    transform: FeatureTransform | None = None,
) -> CandidateResult:
    """Run offline pretrained Kumo Tabular inference with eight estimators by default."""
    started = time.monotonic()
    bundle = load_candidate_dataset(spec, input_root)
    if len(spec.target_columns) != 1:
        raise ValueError("Kumo Tabular supports exactly one target")
    config = _KumoConfig.model_validate(spec.hyperparameters)
    _configure_offline_huggingface(spec, input_root, config)
    train_features, predict_features = _engineer_features(bundle, transform)
    features = [str(column) for column in train_features.columns]
    if len(features) > 500:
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
    training = pd.concat(
        (train_features.reset_index(drop=True), bundle.train[[target]].reset_index(drop=True)),
        axis=1,
    )
    context = _sample_kumo_context(training, spec, config)
    context_frame = context.loc[:, [*features, target]].copy()
    query_frame = predict_features.loc[:, features].reset_index(drop=True)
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
        lightgbm_frame, _, _, _ = _lightgbm_prediction_frame(lightgbm_spec, bundle, transform)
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
    bundle: DatasetBundle,
    transform: FeatureTransform | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply candidate feature engineering and enforce its row and column contract."""
    train, predict = bundle.train_features, bundle.predict_features
    if transform is None:
        return train, predict
    engineered = transform(train.copy(), predict.copy(), bundle.train_targets.copy())
    if (
        not isinstance(engineered, tuple)
        or len(engineered) != 2
        or not all(isinstance(frame, pd.DataFrame) for frame in engineered)
    ):
        raise ValueError("engineer_features must return (train, predict) data frames")
    engineered_train, engineered_predict = engineered
    if len(engineered_train) != len(train) or len(engineered_predict) != len(predict):
        raise ValueError("engineer_features must keep every training and prediction row")
    columns = [str(column) for column in engineered_train.columns]
    if columns != [str(column) for column in engineered_predict.columns]:
        raise ValueError("engineer_features must return identical train and predict columns")
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("engineer_features must return uniquely named feature columns")
    if len(columns) > _MAX_ENGINEERED_FEATURES:
        raise ValueError(f"engineer_features returned over {_MAX_ENGINEERED_FEATURES} columns")
    return (
        engineered_train.set_axis(columns, axis=1).reset_index(drop=True),
        engineered_predict.set_axis(columns, axis=1).reset_index(drop=True),
    )


def _prepare_lightgbm_features(
    train: pd.DataFrame,
    predict: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    training = train.copy()
    prediction = predict.copy()
    categorical: list[str] = []
    for column in training.columns:
        combined = pd.concat((training[column], prediction[column]), ignore_index=True)
        if (
            pd.api.types.is_object_dtype(combined)
            or pd.api.types.is_string_dtype(combined)
            or isinstance(combined.dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(combined)
        ):
            categories = pd.Index(pd.unique(combined.dropna().astype(str)))
            training[column] = pd.Categorical(
                training[column].astype("string"),
                categories=categories,
            )
            prediction[column] = pd.Categorical(
                prediction[column].astype("string"),
                categories=categories,
            )
            categorical.append(str(column))
            continue
        if not pd.api.types.is_numeric_dtype(combined):
            raise ValueError(f"LightGBM feature has unsupported dtype: {column}")
        training[column] = pd.to_numeric(training[column], errors="raise").replace(
            [np.inf, -np.inf],
            np.nan,
        )
        prediction[column] = pd.to_numeric(prediction[column], errors="raise").replace(
            [np.inf, -np.inf],
            np.nan,
        )
    return training, prediction, categorical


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
        "n_jobs": 1,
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


def _fit_lightgbm_classifier(
    spec: CandidateSpec,
    train: pd.DataFrame,
    target: pd.Series,
    predict: pd.DataFrame,
    categorical: list[str],
    parameters: dict[str, Any],
    loss: LossSpec | None,
    plan: _TrainingPlan,
    best_iterations: list[int],
) -> dict[str, np.ndarray[Any, Any]]:
    labels = spec.class_labels
    observed = set(target)
    if observed != set(labels):
        raise ValueError(
            f"training classes differ from candidate classes: {sorted(observed)} != {labels}"
        )
    encoding = {label: index for index, label in enumerate(labels)}
    encoded = target.map(encoding).to_numpy(dtype=np.int64)
    custom = loss is not None
    if custom:
        assert loss is not None
        expected_loss = LossId.BINARY_LOG_LOSS if len(labels) == 2 else LossId.MULTICLASS_LOG_LOSS
        if loss.loss_id is not expected_loss:
            raise ValueError(f"{len(labels)}-class classification requires {expected_loss.value}")
        parameters["objective"] = build_lightgbm_objective(loss)
        if len(labels) > 2:
            parameters["num_class"] = len(labels)
    metric: _EvalMetric = "binary_logloss" if len(labels) == 2 else "multi_logloss"
    if custom:
        metric = _log_loss_metric(len(labels))

    def predict_probabilities(model: lgb.LGBMModel) -> np.ndarray[Any, Any]:
        return _classifier_probabilities(cast("lgb.LGBMClassifier", model), predict, custom)

    probabilities = _fit_lightgbm_ensemble(
        lambda overrides: lgb.LGBMClassifier(**{**parameters, **overrides}),
        train,
        encoded,
        categorical,
        _partitions(len(train), plan, spec.seed, strata=encoded),
        plan,
        metric,
        predict_probabilities,
        best_iterations,
        seed=spec.seed,
    )
    kind = metric_spec(spec.metric_id).prediction_kind
    columns = prediction_columns(spec.metric_id, spec.target_columns, labels)
    if kind is PredictionKind.PROBABILITY:
        if len(labels) == 2:
            return {columns[0]: probabilities[:, 1]}
        return {column: probabilities[:, index] for index, column in enumerate(columns)}
    hard = np.argmax(probabilities, axis=1)
    return {columns[0]: np.asarray([labels[index] for index in hard], dtype=object)}


def _fit_lightgbm_regressors(
    spec: CandidateSpec,
    train: pd.DataFrame,
    targets: pd.DataFrame,
    predict: pd.DataFrame,
    categorical: list[str],
    parameters: dict[str, Any],
    loss: LossSpec | None,
    plan: _TrainingPlan,
    best_iterations: list[int],
) -> dict[str, np.ndarray[Any, Any]]:
    if loss is not None:
        parameters["objective"] = build_lightgbm_objective(loss)
    metric = _regression_metric(absolute=spec.metric_id is MetricId.MAE)
    partitions = _partitions(len(train), plan, spec.seed, strata=None)
    logarithmic = _target_transform(spec, plan) == "log1p"
    outputs: dict[str, np.ndarray[Any, Any]] = {}
    for target in spec.target_columns:
        values = pd.to_numeric(targets[target], errors="raise").to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"training target contains non-finite values: {target}")
        if logarithmic:
            if values.min() <= -1.0:
                raise ValueError(f"log1p target transform requires targets above -1: {target}")
            values = np.log1p(values)
        prediction = _fit_lightgbm_ensemble(
            lambda overrides: lgb.LGBMRegressor(**{**parameters, **overrides}),
            train,
            values,
            categorical,
            partitions,
            plan,
            metric,
            lambda model: np.asarray(model.predict(predict), dtype=np.float64),
            best_iterations,
            seed=spec.seed,
            center=_regression_center(loss),
        )
        if logarithmic:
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
    """Split training rows only; validation and acceptance rows never reach a candidate."""
    indices = np.arange(rows)
    if plan.folds == 1 and plan.early_stopping_rounds == 0:
        return [(indices, None)]
    if plan.folds == 1:
        fit, holdout = train_test_split(
            indices,
            test_size=_HOLDOUT_FRACTION,
            random_state=seed,
            shuffle=True,
            stratify=strata,
        )
        return [(np.sort(fit), np.sort(holdout))]
    if rows < plan.folds * 2:
        raise ValueError(f"{plan.folds} folds require at least {plan.folds * 2} training rows")
    if strata is None:
        splitter = KFold(n_splits=plan.folds, shuffle=True, random_state=seed)
        return [(fit, holdout) for fit, holdout in splitter.split(indices)]
    if np.bincount(strata).min() < plan.folds:
        raise ValueError("folds exceeds the number of training rows in the smallest class")
    stratified = StratifiedKFold(n_splits=plan.folds, shuffle=True, random_state=seed)
    return [(fit, holdout) for fit, holdout in stratified.split(indices, strata)]


def _fit_lightgbm_ensemble(
    build: Callable[[dict[str, Any]], lgb.LGBMModel],
    train: pd.DataFrame,
    target: np.ndarray[Any, Any],
    categorical: list[str],
    partitions: list[_Partition],
    plan: _TrainingPlan,
    metric: _EvalMetric,
    predict: Callable[[lgb.LGBMModel], np.ndarray[Any, Any]],
    best_iterations: list[int],
    *,
    seed: int,
    center: Callable[[np.ndarray[Any, Any]], float] | None = None,
) -> np.ndarray[Any, Any]:
    """Average fold and seed models, or refit on every row at the early-stopped iteration."""
    predictions: list[np.ndarray[Any, Any]] = []

    def fit(
        model: lgb.LGBMModel,
        rows: np.ndarray[Any, Any],
        holdout: np.ndarray[Any, Any] | None,
    ) -> float:
        offset = 0.0
        options: dict[str, Any] = {}
        if center is not None:
            offset = center(target[rows])
            options["init_score"] = np.full(len(rows), offset)
        if holdout is not None:
            options["eval_set"] = [(train.iloc[holdout], target[holdout])]
            options["eval_metric"] = metric
            options["callbacks"] = [lgb.early_stopping(plan.early_stopping_rounds, verbose=False)]
            if center is not None:
                options["eval_init_score"] = [np.full(len(holdout), offset)]
        model.fit(train.iloc[rows], target[rows], categorical_feature=categorical, **options)
        return offset

    everything = np.arange(len(train))
    for member in range(plan.seeds):
        seeded = {"random_state": seed + member} if member else {}
        for fit_rows, holdout_rows in partitions:
            model = build(seeded)
            stopping = holdout_rows is not None and plan.early_stopping_rounds > 0
            offset = fit(model, fit_rows, holdout_rows if stopping else None)
            if stopping:
                best = int(model.best_iteration_ or model.n_estimators_)
                best_iterations.append(best)
                if plan.folds == 1:
                    model = build({**seeded, "n_estimators": best})
                    offset = fit(model, everything, None)
            predictions.append(predict(model) + offset)
    return np.mean(predictions, axis=0)


def _target_transform(spec: CandidateSpec, plan: _TrainingPlan) -> Literal["identity", "log1p"]:
    """Resolve the regression target scale; RMSLE is squared error on log1p targets."""
    if plan.target_transform == "auto":
        return "log1p" if spec.metric_id is MetricId.RMSLE else "identity"
    return plan.target_transform


def _regression_center(loss: LossSpec | None) -> Callable[[np.ndarray[Any, Any]], float] | None:
    """Choose the constant a custom objective starts from.

    LightGBM boosts built-in objectives from the target average but starts custom
    objectives at zero, which bounded-gradient losses cannot recover from.
    """
    if loss is None:
        return None
    if loss.loss_id is LossId.SMOOTH_QUANTILE:
        return lambda values: float(np.quantile(values, loss.quantile))
    if loss.loss_id in {LossId.PSEUDO_HUBER, LossId.SMOOTH_L1}:
        return lambda values: float(np.median(values))
    return lambda values: float(np.mean(values))


def _classifier_probabilities(
    model: lgb.LGBMClassifier,
    predict: pd.DataFrame,
    custom: bool,
) -> np.ndarray[Any, Any]:
    if not custom:
        return np.asarray(model.predict_proba(predict), dtype=np.float64)
    return _margins_to_probabilities(
        np.asarray(model.predict(predict, raw_score=True), dtype=np.float64)
    )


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
