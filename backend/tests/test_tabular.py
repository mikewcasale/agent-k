"""End-to-end tests for real tabular candidate engines.

(c) Mike Casale 2025.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import os
import shutil
from pathlib import Path

import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine

from agent_k.datasets import DatasetManifest, discover_dataset
from agent_k.evaluator import (
    CandidateEngine,
    EvaluationRequest,
    build_submission_spec,
    evaluate_candidate,
)
from agent_k.evolution import write_seed_program
from agent_k.metrics import MetricId
from agent_k.tabular import FeatureTransform, describe_hyperparameters, run_candidate

__all__ = ()


def _write_data(
    root: Path, frame: pd.DataFrame, metric: str | None = None
) -> tuple[DatasetManifest, Path]:
    root.mkdir()
    data = frame.copy()
    data.insert(0, "row_id", [f"row-{index}" for index in range(len(data))])
    split = int(len(data) * 0.8)
    train = data.iloc[:split]
    predict = data.iloc[split:].drop(columns="target")
    labels = data.iloc[split:][["row_id", "target"]]
    train.to_csv(root / "train.csv", index=False)
    predict.to_csv(root / "test.csv", index=False)
    labels.to_csv(root / "sample_submission.csv", index=False)
    labels_path = root.parent / f"{root.name}-hidden.csv"
    labels.to_csv(labels_path, index=False)
    metric = metric or ("auc" if frame["target"].nunique() == 2 else "rmse")
    return discover_dataset(root, metric_id=metric), labels_path


def test_lightgbm_binary_custom_loss_scores_real_breast_cancer(tmp_path: Path) -> None:
    input_root = tmp_path / "classification"
    manifest, labels_path = _write_data(
        input_root,
        load_breast_cancer(as_frame=True).frame,
    )
    spec = build_submission_spec(
        manifest,
        candidate_id="lightgbm-binary",
        engine=CandidateEngine.LIGHTGBM,
        metric_id=MetricId.AUC,
        hyperparameters={
            "n_estimators": 30,
            "loss": {"loss_id": "binary_log_loss"},
        },
    )

    result = run_candidate(spec, input_root, tmp_path / "classification-output")
    evaluation = evaluate_candidate(
        EvaluationRequest(
            candidate_result=result,
            metric_id=MetricId.AUC,
            prediction_root=str(tmp_path / "classification-output"),
            trusted_labels_path=str(labels_path),
            id_columns=manifest.id_columns,
            target_columns=manifest.target_columns,
            class_labels=manifest.class_labels,
        )
    )

    assert evaluation.row_count == manifest.predict.row_count
    assert 0.5 <= evaluation.score <= 1.0


def test_lightgbm_regression_custom_loss_scores_real_diabetes(tmp_path: Path) -> None:
    input_root = tmp_path / "regression"
    manifest, labels_path = _write_data(
        input_root,
        load_diabetes(as_frame=True).frame,
    )
    spec = build_submission_spec(
        manifest,
        candidate_id="lightgbm-regression",
        engine=CandidateEngine.LIGHTGBM,
        metric_id=MetricId.RMSE,
        hyperparameters={
            "n_estimators": 30,
            "loss": {"loss_id": "squared_error"},
        },
    )

    result = run_candidate(spec, input_root, tmp_path / "regression-output")
    evaluation = evaluate_candidate(
        EvaluationRequest(
            candidate_result=result,
            metric_id=MetricId.RMSE,
            prediction_root=str(tmp_path / "regression-output"),
            trusted_labels_path=str(labels_path),
            id_columns=manifest.id_columns,
            target_columns=manifest.target_columns,
        )
    )

    assert 0.0 < evaluation.score < 100.0


def test_kumo_small_runs_on_cpu_with_real_breast_cancer_when_assets_available(
    tmp_path: Path,
) -> None:
    asset_source = os.environ.get("AGENT_K_KUMO_ASSETS")
    if asset_source is None:
        pytest.skip("set AGENT_K_KUMO_ASSETS to the provisioned small asset directory")
    input_root = tmp_path / "kumo"
    manifest, _ = _write_data(
        input_root,
        load_breast_cancer(as_frame=True).frame,
    )
    shutil.copytree(asset_source, input_root / "assets" / "kumo", symlinks=False)
    spec = build_submission_spec(
        manifest,
        candidate_id="kumo-cpu",
        engine=CandidateEngine.KUMO,
        metric_id=MetricId.AUC,
        hyperparameters={
            "context_fraction": 0.5,
            "lightgbm_parameters": {"n_estimators": 10},
            "lightgbm_weight": 0.25,
            "device_policy": "cpu_allowed",
            "num_estimators": 1,
            "size": "small",
        },
        offline_assets={
            "hf_cache": "assets/kumo/hf-cache",
            "kumo_manifest": "assets/kumo/manifest.json",
        },
    )

    result = run_candidate(spec, input_root, tmp_path / "kumo-output")

    assert result.row_count == manifest.predict.row_count


def _score(
    tmp_path: Path,
    name: str,
    frame: pd.DataFrame,
    metric_id: MetricId,
    hyperparameters: dict[str, object],
    *,
    transform: FeatureTransform | None = None,
) -> tuple[float, dict[str, object], pd.DataFrame]:
    input_root = tmp_path / name
    manifest, labels_path = _write_data(input_root, frame, metric_id.value)
    spec = build_submission_spec(
        manifest,
        candidate_id=name,
        engine=CandidateEngine.LIGHTGBM,
        metric_id=metric_id,
        hyperparameters=hyperparameters,  # type: ignore[arg-type]
    )
    output_root = tmp_path / f"{name}-output"
    result = run_candidate(spec, input_root, output_root, transform=transform)
    evaluation = evaluate_candidate(
        EvaluationRequest(
            candidate_result=result,
            metric_id=metric_id,
            prediction_root=str(output_root),
            trusted_labels_path=str(labels_path),
            id_columns=manifest.id_columns,
            target_columns=manifest.target_columns,
            class_labels=manifest.class_labels,
        )
    )
    assert result.predictions_path is not None
    predictions = pd.read_csv(output_root / result.predictions_path)
    return evaluation.score, dict(result.diagnostics), predictions


def test_custom_squared_error_matches_builtin_objective_on_real_diabetes(tmp_path: Path) -> None:
    frame = load_diabetes(as_frame=True).frame
    _, _, builtin = _score(tmp_path, "builtin", frame, MetricId.RMSE, {"n_estimators": 30})
    _, _, custom = _score(
        tmp_path,
        "custom",
        frame,
        MetricId.RMSE,
        {"n_estimators": 30, "loss": {"loss_id": "squared_error"}},
    )

    pd.testing.assert_frame_equal(builtin, custom, rtol=1e-6)


def test_bounded_gradient_objective_starts_from_training_quantile(tmp_path: Path) -> None:
    frame = load_diabetes(as_frame=True).frame
    score, _, _ = _score(
        tmp_path,
        "quantile",
        frame,
        MetricId.RMSE,
        {"n_estimators": 60, "loss": {"loss_id": "smooth_quantile", "smoothing": 20.0}},
    )

    # Predicting the training mean scores about 75; starting from zero scored above 150.
    assert score < 75.0


@pytest.mark.parametrize("loss", [None, {"loss_id": "multiclass_log_loss"}])
def test_fold_bagging_with_early_stopping_scores_real_wine(
    tmp_path: Path, loss: dict[str, str] | None
) -> None:
    frame = load_wine(as_frame=True).frame.sample(frac=1.0, random_state=3)
    hyperparameters: dict[str, object] = {
        "n_estimators": 200,
        "folds": 3,
        "early_stopping_rounds": 10,
        "min_child_samples": 5,
    }
    if loss is not None:
        hyperparameters["loss"] = loss
    frame["target"] = frame["target"].map({0: "a", 1: "b", 2: "c"})

    score, diagnostics, predictions = _score(
        tmp_path, "wine", frame, MetricId.LOG_LOSS, hyperparameters
    )

    best_iterations = diagnostics["best_iterations"]
    assert isinstance(best_iterations, list) and len(best_iterations) == 3
    assert all(1 <= int(iteration) <= 200 for iteration in best_iterations)
    assert score < 0.5
    probabilities = predictions.drop(columns="row_id").sum(axis=1)
    assert ((probabilities - 1.0).abs() < 1e-6).all()


def test_early_stopping_refits_on_all_training_rows(tmp_path: Path) -> None:
    frame = load_breast_cancer(as_frame=True).frame.sample(frac=1.0, random_state=3)
    score, diagnostics, _ = _score(
        tmp_path,
        "stopped",
        frame,
        MetricId.AUC,
        {
            "n_estimators": 300,
            "early_stopping_rounds": 15,
            "loss": {"loss_id": "binary_log_loss"},
        },
    )

    assert diagnostics["folds"] == 1
    assert len(diagnostics["best_iterations"]) == 1  # type: ignore[arg-type]
    assert score > 0.95


def test_fold_count_cannot_exceed_smallest_class(tmp_path: Path) -> None:
    frame = load_breast_cancer(as_frame=True).frame
    rare = pd.concat((frame[frame["target"] == 0].head(3), frame[frame["target"] == 1].head(60)))
    with pytest.raises(ValueError, match="smallest class"):
        _score(
            tmp_path,
            "rare",
            rare.sample(frac=1.0, random_state=1),
            MetricId.AUC,
            {"folds": 5},
        )


def test_lightgbm_contract_names_every_accepted_hyperparameter() -> None:
    contract = describe_hyperparameters(CandidateEngine.LIGHTGBM)

    for name in (
        "num_leaves",
        "folds",
        "early_stopping_rounds",
        "seeds",
        "target_transform",
        "scale_pos_weight",
        "engineer_features",
        "smooth_quantile",
        "min_hessian",
    ):
        assert name in contract


def test_rmsle_trains_on_log_targets_by_default_on_real_diabetes(tmp_path: Path) -> None:
    frame = load_diabetes(as_frame=True).frame
    raw, _, _ = _score(tmp_path, "raw", frame, MetricId.RMSLE, {"target_transform": "identity"})
    logarithmic, diagnostics, predictions = _score(tmp_path, "log", frame, MetricId.RMSLE, {})
    _, unchanged, _ = _score(tmp_path, "rmse", frame, MetricId.RMSE, {})

    assert diagnostics["target_transform"] == "log1p"
    assert unchanged["target_transform"] == "identity"
    # Measured on this split: 0.4421 on raw targets, 0.4300 on log1p targets.
    assert logarithmic < raw
    assert (predictions["target"] >= 0.0).all()


def test_log_target_transform_rejects_targets_at_or_below_minus_one(tmp_path: Path) -> None:
    frame = load_diabetes(as_frame=True).frame
    frame["target"] = frame["target"] - 200.0

    with pytest.raises(ValueError, match="above -1"):
        _score(tmp_path, "negative", frame, MetricId.RMSE, {"target_transform": "log1p"})


def test_seed_averaging_fits_distinct_models_on_real_diabetes(tmp_path: Path) -> None:
    frame = load_diabetes(as_frame=True).frame
    sampling = {"n_estimators": 40, "subsample": 0.7, "subsample_freq": 1}
    _, _, single = _score(tmp_path, "single", frame, MetricId.RMSE, sampling)
    score, diagnostics, averaged = _score(
        tmp_path, "averaged", frame, MetricId.RMSE, {**sampling, "seeds": 3}
    )

    assert diagnostics["seeds"] == 3
    assert not single["target"].equals(averaged["target"])
    assert 0.0 < score < 75.0


def test_seed_program_feature_hook_reproduces_the_unengineered_baseline(tmp_path: Path) -> None:
    program = tmp_path / "seed.py"
    write_seed_program(program)
    namespace: dict[str, object] = {"__name__": "seed"}
    exec(compile(program.read_text(encoding="utf-8"), str(program), "exec"), namespace)
    hook = namespace["engineer_features"]
    frame = load_diabetes(as_frame=True).frame

    _, _, plain = _score(tmp_path, "plain", frame, MetricId.RMSE, {"n_estimators": 30})
    _, diagnostics, hooked = _score(
        tmp_path,
        "hooked",
        frame,
        MetricId.RMSE,
        {"n_estimators": 30},
        transform=hook,  # type: ignore[arg-type]
    )

    assert diagnostics["engineered_features"] is True
    pd.testing.assert_frame_equal(plain, hooked)


def test_engineered_features_train_on_real_breast_cancer(tmp_path: Path) -> None:
    def engineer(
        train: pd.DataFrame, predict: pd.DataFrame, targets: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        assert list(targets.columns) == ["target"] and len(targets) == len(train)
        center = train["mean radius"].mean()
        frames = []
        for frame in (train, predict):
            frame = frame.drop(columns=["mean perimeter"])
            frame["radius_ratio"] = frame["worst radius"] / frame["mean radius"]
            frame["radius_centered"] = frame["mean radius"] - center
            frames.append(frame)
        return frames[0], frames[1]

    score, diagnostics, _ = _score(
        tmp_path,
        "engineered",
        load_breast_cancer(as_frame=True).frame.sample(frac=1.0, random_state=3),
        MetricId.AUC,
        {"n_estimators": 50},
        transform=engineer,
    )

    assert diagnostics["feature_count"] == 31
    assert score > 0.95


@pytest.mark.parametrize(
    ("engineer", "message"),
    [
        (lambda train, predict, targets: (train.head(10), predict), "keep every"),
        (lambda train, predict, targets: (train, predict.iloc[:, :3]), "identical"),
        (lambda train, predict, targets: (train.iloc[:, :0], predict.iloc[:, :0]), "uniquely"),
        (lambda train, predict, targets: train, "data frames"),
    ],
)
def test_feature_hook_contract_violations_fail_the_candidate(
    tmp_path: Path, engineer: FeatureTransform, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _score(
            tmp_path,
            "broken",
            load_diabetes(as_frame=True).frame,
            MetricId.RMSE,
            {"n_estimators": 5},
            transform=engineer,
        )
