"""TF-IDF linear and offline transformer candidates for AGENT-K text tasks.

(c) Mike Casale 2025.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import math
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, ConfigDict, Field, JsonValue
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion

from .datasets import TaskKind
from .evaluator import (
    CandidateEngine,
    CandidateResult,
    CandidateSpec,
    LearningRateSchedule,
    hyperparameter_schema,
    learning_rate_factor,
    load_candidate_dataset,
    write_candidate_predictions,
)
from .metrics import (
    CUTOFF_METRICS,
    MetricId,
    PredictionKind,
    metric_spec,
    prediction_columns,
    tune_cutoff,
)

__all__ = (
    "batches_by_length",
    "describe_hyperparameters",
    "run_candidate",
    "run_tfidf_candidate",
    "run_transformer_candidate",
)


class _TfidfConfig(BaseModel):
    """Validated TF-IDF and linear estimator controls."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    alpha: float = Field(default=1.0, gt=0.0, le=1e6)
    c: float = Field(default=1.0, gt=0.0, le=1e6)
    char_ngram_max: int = Field(
        default=0,
        ge=0,
        le=6,
        description=(
            "longest character n-gram, counted inside words, added beside the word n-grams; "
            "0 adds none, 5 often helps short or misspelled text at several times the cost"
        ),
    )
    class_weight: Literal["balanced"] | None = None
    decision_threshold: Literal["half", "tuned"] = Field(
        default="half",
        description=(
            "tuned replaces the 0.5 cutoff of a two-class accuracy, balancedAccuracy, f1, or "
            "mcc candidate with the cutoff that scores clearly better on out-of-fold training "
            "rows; it matters most when one class is rare"
        ),
    )
    folds: int = Field(
        default=5,
        ge=2,
        le=10,
        description="folds whose held-out probabilities a tuned decision_threshold reads",
    )
    max_features: int = Field(default=100_000, ge=100, le=1_000_000)
    max_iter: int = Field(default=1_000, ge=1, le=100_000)
    min_df: int = Field(default=2, ge=1, le=1_000)
    ngram_max: int = Field(default=2, ge=1, le=5)
    text_columns: Literal["primary", "all"] = Field(
        default="primary",
        description=(
            "all reads every text feature column as one document, such as a title beside "
            "its body, instead of the main text column alone"
        ),
    )


class _TransformerConfig(BaseModel):
    """Validated offline transformer fine-tuning controls."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    batch_size: int = Field(default=16, ge=1, le=256)
    cpu_threads: int = Field(default=1, ge=1, le=64)
    device_policy: Literal["auto", "cuda_required", "cpu"] = "auto"
    epochs: int = Field(default=3, ge=1, le=20)
    learning_rate: float = Field(default=2e-5, gt=0.0, le=1e-2)
    learning_rate_schedule: LearningRateSchedule = Field(
        default="constant",
        description=(
            "linear lowers the rate to zero by the last training step; cosine lowers it "
            "there along a half cosine, slowly at first and at the end"
        ),
    )
    max_length: int = Field(default=256, ge=8, le=4_096)
    warmup_fraction: float = Field(
        default=0.0,
        ge=0.0,
        le=0.5,
        description="share of training steps over which the rate rises to learning_rate",
    )
    weight_decay: float = Field(default=0.01, ge=0.0, le=1.0)


def describe_hyperparameters(engine: CandidateEngine) -> str:
    """Describe the hyperparameters a text engine accepts, for evolution prompts.

    Args:
        engine: Text engine whose ``CandidateSpec.hyperparameters`` are described.

    Returns:
        A compact JSON-schema contract; unknown names fail the candidate.
    """
    if engine is CandidateEngine.TFIDF_LINEAR:
        config: type[BaseModel] = _TfidfConfig
    elif engine is CandidateEngine.TRANSFORMER:
        config = _TransformerConfig
    else:
        raise ValueError(f"unsupported text engine: {engine.value}")
    return f"{engine.value} hyperparameters (JSON schema): {hyperparameter_schema(config)}"


def run_candidate(
    spec: CandidateSpec,
    input_root: Path,
    output_root: Path,
) -> CandidateResult:
    """Run the selected production text engine."""
    if spec.engine is CandidateEngine.TFIDF_LINEAR:
        return run_tfidf_candidate(spec, input_root, output_root)
    if spec.engine is CandidateEngine.TRANSFORMER:
        return run_transformer_candidate(spec, input_root, output_root)
    raise ValueError(f"unsupported text engine: {spec.engine.value}")


def run_tfidf_candidate(
    spec: CandidateSpec,
    input_root: Path,
    output_root: Path,
) -> CandidateResult:
    """Fit a word n-gram TF-IDF representation and a regularized linear model."""
    started = time.monotonic()
    _validate_text_spec(spec, _TfidfConfig, class_targets=True)
    config = _TfidfConfig.model_validate(spec.hyperparameters)
    bundle = load_candidate_dataset(spec, input_root)
    assert spec.text_column is not None
    tuned = config.decision_threshold == "tuned"
    if tuned and not (len(spec.class_labels) == 2 and spec.metric_id in CUTOFF_METRICS):
        raise ValueError(
            "decision_threshold='tuned' requires two classes scored on one of "
            f"{sorted(metric.value for metric in CUTOFF_METRICS)}"
        )
    read = [spec.text_column]
    if config.text_columns == "all":
        read = [*_other_text_columns(spec, bundle.train), spec.text_column]
    train_text = _documents(bundle.train, read)
    predict_text = _documents(bundle.predict, read)
    train_matrix, predict_matrix, vocabulary = _tfidf_features(config, train_text, predict_text)
    target = bundle.train_targets.iloc[:, 0]
    columns = prediction_columns(spec.metric_id, spec.target_columns, spec.class_labels)
    cutoff: float | None = None
    if spec.problem_type.task is TaskKind.CLASSIFICATION:

        def classifier() -> LogisticRegression:
            return LogisticRegression(
                C=config.c,
                max_iter=config.max_iter,
                class_weight=config.class_weight,
                random_state=spec.seed,
            )

        def fit_probabilities(labels: pd.Series) -> np.ndarray[Any, Any]:
            """Fit one target and return its class probabilities in declared order."""
            if set(labels) != set(spec.class_labels):
                raise ValueError("text training classes differ from CandidateSpec.class_labels")
            model = classifier().fit(train_matrix, labels)
            model_classes = tuple(str(label) for label in model.classes_)
            order = [model_classes.index(label) for label in spec.class_labels]
            return np.asarray(model.predict_proba(predict_matrix), dtype=np.float64)[:, order]

        if len(spec.target_columns) > 1:
            # Several yes/no targets are fitted one at a time on the same features.
            predictions = pd.DataFrame(
                {
                    column: fit_probabilities(bundle.train_targets[name].astype(str))[:, 1]
                    for name, column in zip(spec.target_columns, columns, strict=True)
                }
            )
        else:
            labels = target.astype(str)
            probabilities = fit_probabilities(labels)
            if tuned:
                positive = (labels == spec.class_labels[1]).to_numpy()
                cutoff = _tuned_cutoff(
                    spec.metric_id, classifier, train_matrix, positive, config.folds, spec.seed
                )
            predictions = _classification_frame(spec, columns, probabilities, cutoff=cutoff)
    else:
        values = pd.to_numeric(target, errors="raise").to_numpy(dtype=np.float64)
        model = Ridge(alpha=config.alpha)
        model.fit(train_matrix, values)
        prediction = np.asarray(model.predict(predict_matrix), dtype=np.float64)
        if spec.metric_id is MetricId.RMSLE:
            prediction = np.maximum(prediction, 0.0)
        predictions = pd.DataFrame({columns[0]: prediction})
    return write_candidate_predictions(
        spec,
        bundle.predict_ids,
        predictions,
        output_root,
        started=started,
        diagnostics={
            "engine": CandidateEngine.TFIDF_LINEAR.value,
            **vocabulary,
            "text_columns_read": len(read),
            "decision_threshold": cutoff,
        },
    )


def run_transformer_candidate(
    spec: CandidateSpec,
    input_root: Path,
    output_root: Path,
) -> CandidateResult:
    """Fine-tune a locally mounted Hugging Face sequence model without network access."""
    started = time.monotonic()
    _validate_text_spec(spec, _TransformerConfig)
    config = _TransformerConfig.model_validate(spec.hyperparameters)
    bundle = load_candidate_dataset(spec, input_root)
    model_relative = spec.offline_assets.get("transformer_model")
    if model_relative is None:
        raise ValueError("transformer candidates require offline_assets['transformer_model']")
    model_path = _safe_asset_directory(input_root, model_relative)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("transformer worker dependencies are not installed") from exc

    assert spec.text_column is not None
    train_text = bundle.train[spec.text_column].fillna("").astype(str).tolist()
    predict_text = bundle.predict[spec.text_column].fillna("").astype(str).tolist()
    device = _select_device(config.device_policy)
    if device.type == "cpu":
        torch.set_num_threads(config.cpu_threads)
    torch.manual_seed(spec.seed)
    np.random.seed(spec.seed)
    output_count = (
        len(spec.class_labels) if spec.problem_type.task is TaskKind.CLASSIFICATION else 1
    )
    tokenizer = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
        model_path,
        local_files_only=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        local_files_only=True,
        num_labels=output_count,
        ignore_mismatched_sizes=True,
        problem_type=(
            "single_label_classification"
            if spec.problem_type.task is TaskKind.CLASSIFICATION
            else "regression"
        ),
    ).to(device)
    train_encoding = tokenizer(train_text, truncation=True, max_length=config.max_length)
    predict_encoding = tokenizer(predict_text, truncation=True, max_length=config.max_length)

    def batch_of(encoding: Any, rows: Sequence[int]) -> dict[str, torch.Tensor]:
        """Pad the chosen rows to the longest of them and move them to the device."""
        padded = tokenizer.pad(
            {name: [values[row] for row in rows] for name, values in encoding.items()},
            return_tensors="pt",
        )
        return {name: tensor.to(device) for name, tensor in padded.items()}

    labels = _transformer_labels(spec, bundle.train_targets.iloc[:, 0])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    steps = config.epochs * math.ceil(len(train_text) / config.batch_size)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: learning_rate_factor(
            step,
            steps,
            schedule=config.learning_rate_schedule,
            warmup_fraction=config.warmup_fraction,
        ),
    )
    order_generator = torch.Generator().manual_seed(spec.seed)
    model.train()
    for _ in range(config.epochs):
        order = torch.randperm(len(train_text), generator=order_generator)
        for start in range(0, len(order), config.batch_size):
            indices = order[start : start + config.batch_size]
            batch = batch_of(train_encoding, indices.tolist())
            batch["labels"] = labels[indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(**batch)
            if output.loss is None or not torch.isfinite(output.loss):
                raise ValueError("transformer training produced a non-finite loss")
            output.loss.backward()
            optimizer.step()
            scheduler.step()

    raw = np.empty((len(predict_text), output_count), dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for rows in batches_by_length(
            [len(tokens) for tokens in predict_encoding["input_ids"]], config.batch_size
        ):
            raw[rows] = model(**batch_of(predict_encoding, rows)).logits.float().cpu().numpy()
    columns = prediction_columns(spec.metric_id, spec.target_columns, spec.class_labels)
    if spec.problem_type.task is TaskKind.CLASSIFICATION:
        shifted = raw - raw.max(axis=1, keepdims=True)
        exponentials = np.exp(shifted)
        probabilities = exponentials / exponentials.sum(axis=1, keepdims=True)
        predictions = _classification_frame(spec, columns, probabilities)
    else:
        prediction = raw.reshape(-1).astype(np.float64)
        if spec.metric_id is MetricId.RMSLE:
            prediction = np.maximum(prediction, 0.0)
        predictions = pd.DataFrame({columns[0]: prediction})
    return write_candidate_predictions(
        spec,
        bundle.predict_ids,
        predictions,
        output_root,
        started=started,
        diagnostics={
            "engine": CandidateEngine.TRANSFORMER.value,
            "device": device.type,
            "epochs": config.epochs,
            "max_length": config.max_length,
            "training_steps": steps,
        },
    )


def batches_by_length(lengths: Sequence[int], batch_size: int) -> list[list[int]]:
    """Group row positions into batches of texts with similar token counts.

    Args:
        lengths: Token count of each text, in row order.
        batch_size: Most rows one batch holds.

    Returns:
        Batches that together hold every row position once, longest texts
        first, so the first batch is the one that needs the most memory.

    A batch is padded to its longest text. Batching rows in table order pads
    most texts to the length of an unrelated long one; batching by length pads
    each text only to the length of its neighbors.
    """
    ordered = sorted(range(len(lengths)), key=lambda row: (-lengths[row], row))
    return [ordered[start : start + batch_size] for start in range(0, len(ordered), batch_size)]


def _other_text_columns(spec: CandidateSpec, train: pd.DataFrame) -> list[str]:
    """Name the feature columns, besides the main text column, that hold text in training."""
    return [
        column
        for column in spec.feature_columns
        if column != spec.text_column
        and (
            pd.api.types.is_object_dtype(train[column])
            or pd.api.types.is_string_dtype(train[column])
        )
    ]


def _documents(frame: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    """Join the named columns of each row into one document, a line per column."""
    parts = [frame[column].fillna("").astype(str) for column in columns]
    documents = parts[0]
    for part in parts[1:]:
        documents = documents + "\n" + part
    return documents


def _tuned_cutoff(
    metric_id: MetricId,
    classifier: Callable[[], LogisticRegression],
    features: Any,
    positive: np.ndarray[Any, Any],
    folds: int,
    seed: int,
) -> float:
    """Choose a decision cutoff from probabilities of models that did not fit each row.

    Returns:
        The cutoff ``tune_cutoff`` selects on out-of-fold training rows, or 0.5
        when either class has fewer rows than folds.

    The vocabulary and its weights are fitted on every training text, labels
    unseen, before the folds are drawn; only the classifier is refitted per fold.
    """
    if min(int(positive.sum()), int((~positive).sum())) < folds:
        return 0.5
    held_out = np.empty(len(positive), dtype=np.float64)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fit, held in splitter.split(features, positive):
        model = classifier().fit(features[fit], positive[fit])
        held_out[held] = model.predict_proba(features[held])[:, 1]
    return tune_cutoff(metric_id, positive, held_out)


def _tfidf_features(
    config: _TfidfConfig, train_text: pd.Series, predict_text: pd.Series
) -> tuple[Any, Any, dict[str, JsonValue]]:
    """Weigh word n-grams, and character n-grams when configured, fitted on training text.

    Returns:
        Sparse training and prediction features with one row per text, and the
        size of each vocabulary for the candidate's diagnostics.

    Character n-grams are counted inside word boundaries. They match a word
    to its misspellings and inflections, which whole-word counts treat as
    unrelated, and cost several times the memory and fitting time.
    """
    analyzers: dict[str, tuple[str, tuple[int, int]]] = {
        "vocabulary_size": ("word", (1, config.ngram_max))
    }
    if config.char_ngram_max:
        analyzers["character_vocabulary_size"] = (
            "char_wb",
            (min(2, config.char_ngram_max), config.char_ngram_max),
        )
    vectorizers = {
        name: TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            analyzer=analyzer,
            ngram_range=ngram_range,
            min_df=config.min_df,
            max_features=config.max_features,
            sublinear_tf=True,
            dtype=np.float64,
        )
        for name, (analyzer, ngram_range) in analyzers.items()
    }
    union = FeatureUnion(list(vectorizers.items()))
    train_matrix = union.fit_transform(train_text)
    if train_matrix.shape[1] == 0:
        raise ValueError("TF-IDF produced no usable text features")
    sizes: dict[str, JsonValue] = {
        name: len(vectorizer.vocabulary_) for name, vectorizer in vectorizers.items()
    }
    return train_matrix, union.transform(predict_text), sizes


def _classification_frame(
    spec: CandidateSpec,
    columns: tuple[str, ...],
    probabilities: np.ndarray[Any, Any],
    *,
    cutoff: float | None = None,
) -> pd.DataFrame:
    """Shape class probabilities as the metric scores them.

    A label metric takes the most probable class, or the second of two classes
    when its probability reaches ``cutoff``.
    """
    if metric_spec(spec.metric_id).prediction_kind is PredictionKind.PROBABILITY:
        if len(spec.class_labels) == 2:
            return pd.DataFrame({columns[0]: probabilities[:, 1]})
        return pd.DataFrame(
            {column: probabilities[:, index] for index, column in enumerate(columns)}
        )
    hard = np.argmax(probabilities, axis=1)
    if cutoff is not None:
        hard = (probabilities[:, 1] >= cutoff).astype(np.int64)
    return pd.DataFrame({columns[0]: [spec.class_labels[index] for index in hard]})


def _transformer_labels(spec: CandidateSpec, target: pd.Series) -> torch.Tensor:
    if spec.problem_type.task is TaskKind.REGRESSION:
        values = pd.to_numeric(target, errors="raise").to_numpy(dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("text regression target contains non-finite values")
        return torch.from_numpy(values)
    labels = target.astype(str)
    if set(labels) != set(spec.class_labels):
        raise ValueError("text training classes differ from CandidateSpec.class_labels")
    encoding = {label: index for index, label in enumerate(spec.class_labels)}
    return torch.from_numpy(labels.map(encoding).to_numpy(dtype=np.int64))


def _validate_text_spec(
    spec: CandidateSpec, config: type[BaseModel], *, class_targets: bool = False
) -> None:
    """Reject a candidate contract a text engine cannot run.

    Args:
        spec: Candidate contract to check.
        config: Hyperparameter model of the engine, which names what it accepts.
        class_targets: Whether the engine fits several class targets one at a time.
    """
    if spec.text_column is None:
        raise ValueError("text candidates require text_column")
    several = class_targets and spec.problem_type.task is TaskKind.CLASSIFICATION
    if len(spec.target_columns) != 1 and not several:
        raise ValueError("text candidates require exactly one target")
    unknown = set(spec.hyperparameters) - set(config.model_fields)
    if unknown:
        raise ValueError(f"unsupported text hyperparameters: {sorted(unknown)}")


def _select_device(policy: str) -> torch.device:
    if policy not in {"auto", "cuda_required", "cpu"}:
        raise ValueError("device_policy must be auto, cuda_required, or cpu")
    if policy == "cuda_required" and not torch.cuda.is_available():
        raise RuntimeError("transformer requires CUDA but no CUDA device is available")
    if policy == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _safe_asset_directory(root: Path, relative_path: str) -> Path:
    path = (root.resolve() / relative_path).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"transformer asset escapes input root: {relative_path}") from exc
    if not path.is_dir():
        raise FileNotFoundError(f"transformer asset directory does not exist: {relative_path}")
    return path
