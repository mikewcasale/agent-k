"""End-to-end tests for real tabular candidate engines.

(c) Mike Casale 2025.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import io
import os
import shutil
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_wine

from agent_k.datasets import DatasetManifest, ProblemType, discover_dataset
from agent_k.evaluator import (
    CandidateEngine,
    EvaluationRequest,
    _group_keys,
    build_candidate_spec,
    build_submission_spec,
    check_submission_template,
    evaluate_candidate,
    materialize_trusted_splits,
    write_submission,
)
from agent_k.evolution import write_seed_program
from agent_k.metrics import MetricId, _confusion_score, score_predictions, tune_cutoff
from agent_k.mission import _RESAMPLED_LIGHTGBM, _order_hints
from agent_k.tabular import (
    FeatureTransform,
    _model_feature_names,
    _partitions,
    _prepare_lightgbm_features,
    _rate,
    _TrainingPlan,
    _tune_rating_cutoffs,
    describe_hyperparameters,
    run_candidate,
    tuned_decision_supported,
)

from .test_datasets import BIRD_STRIKES, COUNTY_LABOR

__all__ = ()


_SEATTLE_WEATHER = """date,precipitation,temp_max,wind
2012-01-01,0.0,12.8,4.7
2012-01-21,3.0,8.3,8.2
2012-02-10,2.5,12.8,3.0
2012-03-01,0.0,6.1,3.1
2012-03-21,1.3,8.9,2.5
2012-04-10,0.0,17.8,3.2
2012-04-30,4.3,12.8,8.0
2012-05-20,6.4,14.4,1.3
2012-06-09,0.0,17.2,4.7
2012-06-29,0.3,21.7,1.9
2012-07-19,0.0,25.0,2.2
2012-08-08,0.0,22.2,3.1
2012-08-28,0.0,22.8,3.2
2012-09-17,0.0,27.8,2.2
2012-10-07,0.0,23.9,1.3
2012-10-27,23.1,14.4,5.1
2012-11-16,5.6,9.4,1.6
2012-12-06,1.5,7.2,5.1
2012-12-26,4.6,6.7,4.9
2013-01-15,0.0,6.7,2.3
2013-02-04,0.0,10.6,2.6
2013-02-24,0.0,8.9,5.5
2013-03-16,4.3,10.6,6.4
2013-04-05,18.5,13.9,5.6
2013-04-25,0.0,21.7,1.1
2013-05-15,1.0,17.2,2.3
2013-06-04,0.0,26.1,3.4
2013-06-24,4.8,21.1,3.7
2013-07-14,0.0,27.8,3.0
2013-08-03,0.0,25.0,2.4
2013-08-23,0.0,25.0,4.1
2013-09-12,0.0,25.6,1.7
2013-10-02,5.3,12.8,2.4
2013-10-22,0.0,14.4,1.9
2013-11-11,0.0,16.1,2.6
2013-12-01,3.0,13.3,8.8
2013-12-21,5.6,8.9,2.3
2014-01-10,4.3,12.8,7.0
2014-01-30,0.0,8.3,6.4
2014-02-19,1.0,8.3,6.0
2014-03-11,0.0,14.4,2.3
2014-03-31,0.0,15.6,3.8
2014-04-20,0.0,15.6,2.7
2014-05-10,0.5,15.6,2.1
2014-05-30,0.0,20.6,4.5
2014-06-19,0.8,25.6,3.7
2014-07-09,0.0,26.7,2.3
2014-07-29,0.0,30.0,2.8
2014-08-18,0.0,29.4,3.3
2014-09-07,0.0,28.3,2.1
2014-09-27,0.0,20.6,3.2
2014-10-17,3.3,16.7,3.0
2014-11-06,4.1,16.7,6.7
2014-11-26,0.3,15.0,3.9
2014-12-16,0.0,10.0,4.0
2015-01-05,8.1,12.2,6.4
2015-01-25,0.0,17.2,1.4
2015-02-14,0.3,14.4,2.9
2015-03-06,0.0,15.0,1.4
2015-03-26,0.0,20.6,2.2
2015-04-15,0.0,13.9,2.4
2015-05-05,6.1,14.4,5.1
2015-05-25,0.0,15.6,2.7
2015-06-14,0.0,27.8,3.7
2015-07-04,0.0,33.3,2.9
2015-07-24,0.3,22.8,3.8
2015-08-13,0.0,28.3,2.2
2015-09-02,0.0,19.4,3.8
2015-09-22,0.0,18.9,2.0
2015-10-12,4.6,18.3,2.8
2015-11-01,26.2,12.2,6.0
2015-11-21,0.0,8.9,4.7
2015-12-11,0.3,9.4,2.8
2015-12-31,0.0,5.6,3.5
"""
# Real observations: every twentieth day of Seattle weather from 2012 to 2015, as the
# vega-datasets project publishes NOAA's daily records. Columns are the date, precipitation
# in millimetres, the day's highest temperature in degrees Celsius, and wind in metres a second.


_STOCK_PRICES = """symbol,date,price
MSFT,Jan 1 2000,39.81
MSFT,Jul 1 2000,28.4
MSFT,Jan 1 2001,24.84
MSFT,Jul 1 2001,26.93
MSFT,Jan 1 2002,25.92
MSFT,Jul 1 2002,19.52
MSFT,Jan 1 2003,19.31
MSFT,Jul 1 2003,21.56
MSFT,Jan 1 2004,22.69
MSFT,Jul 1 2004,23.38
MSFT,Jan 1 2005,24.11
MSFT,Jul 1 2005,23.64
MSFT,Jan 1 2006,26.14
MSFT,Jul 1 2006,22.51
MSFT,Jan 1 2007,29.07
MSFT,Jul 1 2007,27.5
MSFT,Jan 1 2008,31.13
MSFT,Jul 1 2008,24.75
MSFT,Jan 1 2009,16.63
MSFT,Jul 1 2009,23.18
MSFT,Jan 1 2010,28.05
AAPL,Apr 1 2000,31.01
AAPL,Oct 1 2000,9.78
AAPL,Apr 1 2001,12.74
AAPL,Oct 1 2001,8.78
AAPL,Apr 1 2002,12.14
AAPL,Oct 1 2002,8.03
AAPL,Apr 1 2003,7.11
AAPL,Oct 1 2003,11.44
AAPL,Apr 1 2004,12.89
AAPL,Oct 1 2004,26.2
AAPL,Apr 1 2005,36.06
AAPL,Oct 1 2005,57.59
AAPL,Apr 1 2006,70.39
AAPL,Oct 1 2006,81.08
AAPL,Apr 1 2007,99.8
AAPL,Oct 1 2007,189.95
AAPL,Apr 1 2008,173.95
AAPL,Oct 1 2008,107.59
AAPL,Apr 1 2009,125.83
AAPL,Oct 1 2009,188.5
"""
# Real prices: Microsoft's in each January and July and Apple's in each April and October
# from 2000 to 2010, as the vega-datasets project publishes them. The file writes each month
# by name.


_LIFE_EXPECTANCY = """country,year,fertility,pop,life_expect
Afghanistan,1955,7.42,7971931,43.88
Afghanistan,1965,7.35,9565147,46.13
Afghanistan,1975,7.54,12157386,47.55
Afghanistan,1985,7.52,10512221,42.03
Afghanistan,1995,7.71,16418912,54.33
Afghanistan,2005,6.91,24411191,57.63
Bahamas,1955,4.50,92444,60.03
Bahamas,1965,4.48,144849,63.28
Bahamas,1975,3.26,201881,68.21
Bahamas,1985,2.63,245935,70.21
Bahamas,1995,2.50,299554,70.77
Bahamas,2005,2.05,347804,73.18
Bolivia,1955,6.47,3357923,40.53
Bolivia,1965,6.26,4115511,46.17
Bolivia,1975,5.79,5127776,53.66
Bolivia,1985,5.19,6385630,59.14
Bolivia,1995,4.41,7841471,64.02
Bolivia,2005,3.56,9377388,68.97
China,1955,6.16,603320147,53.92
China,1965,6.53,723846349,58.47
China,1975,3.57,915124661,62.81
China,1985,2.63,1060239979,66.59
China,1995,1.59,1218144426,69.75
China,2005,1.62,1304887562,72.98
Cuba,1955,3.82,6559586,67.12
Cuba,1965,4.48,8067651,69.81
Cuba,1975,2.85,9514305,73.15
Cuba,1985,1.76,10149044,74.15
Cuba,1995,1.47,10926703,75.39
Cuba,2005,1.47,11246114,77.68
El Salvador,1955,6.47,2448633,48.83
El Salvador,1965,6.65,3179506,56.44
El Salvador,1975,5.68,4076751,62.42
El Salvador,1985,4.35,4876757,65.59
El Salvador,1995,3.58,5748195,71.59
El Salvador,2005,2.46,6037817,73.58
Germany,1955,2.18,71222628,68.53
Germany,1965,2.49,76037469,70.68
Germany,1975,1.48,78513511,71.67
Germany,1985,1.39,77638808,74.83
Germany,1995,1.25,81123262,76.87
Germany,2005,1.34,81212168,79.64
"Hong Kong, China",1955,4.50,2490487,62.97
"Hong Kong, China",1965,4.87,3602029,69.63
"Hong Kong, China",1975,2.70,4451220,73.61
"Hong Kong, China",1985,1.50,5411680,76.60
"Hong Kong, China",1995,1.30,6243859,79.15
"Hong Kong, China",2005,0.96,6936874,81.77
Iran,1955,6.99,18873864,41.21
Iran,1965,7.07,24667026,48.71
Iran,1975,6.01,32856976,61.47
Iran,1985,6.26,47266160,66.31
Iran,1995,2.89,60794809,70.37
Iran,2005,1.78,70182594,73.55
Italy,1955,2.31,48130728,68.43
Italy,1965,2.59,51452854,70.87
Italy,1975,2.17,55093989,72.86
Italy,1985,1.42,56636465,75.79
Italy,1995,1.19,56885126,78.22
Italy,2005,1.34,58199876,80.99
Lebanon,1955,5.78,1556327,62.08
Lebanon,1965,5.63,2087445,66.56
Lebanon,1975,4.56,2691586,62.04
Lebanon,1985,3.59,3226750,65.13
Lebanon,1995,2.78,3959640,73.15
Lebanon,2005,2.20,4643044,75.44
Nigeria,1955,6.38,40839223,45.86
Nigeria,1965,6.36,49925799,48.15
Nigeria,1975,6.77,62851312,52.01
Nigeria,1985,6.62,83585251,54.91
Nigeria,1995,6.27,108187610,54.63
Nigeria,2005,6.07,140490722,56.63
Peru,1955,6.92,8825897,43.67
Peru,1965,6.75,11781581,54.12
Peru,1975,5.71,15441497,63.40
Peru,1985,4.46,19746610,65.94
Peru,1995,3.32,24449055,71.49
Peru,2005,2.69,28147267,77.16
Rwanda,1955,8.09,2537919,38.94
Rwanda,1965,8.20,3348631,42.85
Rwanda,1975,8.22,4515756,45.02
Rwanda,1985,7.73,6266752,51.49
Rwanda,1995,6.32,5686897,46.41
Rwanda,2005,5.44,9026299,58.22
Spain,1955,2.56,29095374,66.66
Spain,1965,2.88,32112015,70.94
Spain,1975,2.77,35760431,73.59
Spain,1985,1.64,38471920,76.45
Spain,1995,1.16,39814573,78.09
Spain,2005,1.33,43685374,80.58
United States,1955,3.47,161136449,69.86
United States,1965,2.87,189703283,70.37
United States,1975,1.77,211274535,72.73
United States,1985,1.84,235146182,74.91
United States,1995,1.97,265660556,76.08
United States,2005,2.06,296842670,77.73
"""
# Real figures: every fourth country of the Gapminder table the vega-datasets project
# publishes, in every second of its years. Columns are the children born to each woman, the
# population, and the years a newborn is expected to live.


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
    features: FeatureTransform | None = None,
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
    result = run_candidate(spec, input_root, output_root, features=features)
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


@pytest.mark.parametrize(
    ("classes", "loss"),
    [(2, "binary_log_loss"), (3, "multiclass_log_loss")],
)
def test_custom_log_loss_starts_from_training_class_priors(
    tmp_path: Path, classes: int, loss: str
) -> None:
    if classes == 2:
        frame = load_breast_cancer(as_frame=True).frame.sample(frac=1.0, random_state=3)
    else:
        frame = load_wine(as_frame=True).frame.sample(frac=1.0, random_state=3)
        frame["target"] = frame["target"].map({0: "a", 1: "b", 2: "c"})
    training = frame.iloc[: int(len(frame) * 0.8)]
    shares = training["target"].astype(str).value_counts(normalize=True).sort_index()

    # One negligible tree leaves every prediction at the objective's starting score.
    _, _, predictions = _score(
        tmp_path,
        "prior",
        frame,
        MetricId.LOG_LOSS,
        {"n_estimators": 1, "learning_rate": 1e-6, "loss": {"loss_id": loss}},
    )

    probabilities = predictions.drop(columns="row_id")
    expected = [shares.iloc[1]] if classes == 2 else shares.tolist()
    assert probabilities.shape[1] == len(expected)
    for column, share in zip(probabilities.columns, expected, strict=True):
        assert probabilities[column].to_numpy() == pytest.approx(share, abs=1e-4)


def test_seed_averaging_fits_one_model_per_seed_on_real_diabetes(tmp_path: Path) -> None:
    frame = load_diabetes(as_frame=True).frame
    sampled: dict[str, object] = {"n_estimators": 40, "subsample": 0.7, "subsample_freq": 1}

    single, _, first = _score(tmp_path, "single", frame, MetricId.RMSE, sampled)
    averaged, diagnostics, mean = _score(
        tmp_path, "averaged", frame, MetricId.RMSE, {**sampled, "seeds": 4}
    )
    stopped, stopping, _ = _score(
        tmp_path,
        "stopped",
        frame,
        MetricId.RMSE,
        {**sampled, "seeds": 2, "folds": 3, "early_stopping_rounds": 10},
    )

    assert diagnostics["seeds"] == 4
    assert not first["target"].equals(mean["target"])
    assert 0.0 < averaged < single * 1.05
    assert len(stopping["best_iterations"]) == 6  # type: ignore[arg-type]
    assert 0.0 < stopped < 75.0


@pytest.mark.parametrize("loss", [None, {"loss_id": "binary_log_loss"}])
def test_balanced_class_weight_raises_rare_class_probabilities(
    tmp_path: Path, loss: dict[str, str] | None
) -> None:
    frame = load_breast_cancer(as_frame=True).frame
    rare = pd.concat((frame[frame["target"] == 1].head(40), frame[frame["target"] == 0]))
    rare = rare.sample(frac=1.0, random_state=5)
    parameters: dict[str, object] = {"n_estimators": 20}
    if loss is not None:
        parameters["loss"] = loss

    _, _, plain = _score(tmp_path, "plain", rare, MetricId.AUC, parameters)
    score, diagnostics, balanced = _score(
        tmp_path, "balanced", rare, MetricId.AUC, {**parameters, "class_weight": "balanced"}
    )

    assert diagnostics["class_weight"] == "balanced"
    column = "target__probability"
    assert balanced[column].mean() > plain[column].mean()
    assert score > 0.9


def test_tuned_decision_threshold_moves_the_cutoff_for_a_rare_class(tmp_path: Path) -> None:
    frame = load_breast_cancer(as_frame=True).frame
    rare = pd.concat((frame[frame["target"] == 1].head(40), frame[frame["target"] == 0]))
    rare = rare.sample(frac=1.0, random_state=0)
    parameters: dict[str, object] = {"folds": 5}

    default, plain, half = _score(tmp_path, "half", rare, MetricId.BALANCED_ACCURACY, parameters)
    score, diagnostics, tuned = _score(
        tmp_path,
        "tuned",
        rare,
        MetricId.BALANCED_ACCURACY,
        {**parameters, "decision_threshold": "tuned"},
    )

    assert plain["decision_threshold"] is None
    threshold = cast("float", diagnostics["decision_threshold"])
    assert 0.0 < threshold < 0.5
    # The fold models are identical, so a lower cutoff can only add positive labels.
    assert set(half.index[half["target"] == 1]) <= set(tuned.index[tuned["target"] == 1])
    assert score >= default


@pytest.mark.parametrize("metric", ["accuracy", "balancedAccuracy", "f1", "mcc"])
def test_cutoff_scores_match_the_trusted_scorer_on_real_breast_cancer(metric: str) -> None:
    frame = load_breast_cancer(as_frame=True).frame
    positive = frame["target"].to_numpy() == 1
    # A single real feature, rescaled to the unit interval, stands in for a probability.
    feature = frame["mean concavity"].to_numpy()
    probability = 1.0 - feature / feature.max()
    predicted = probability >= 0.75
    counts = [
        np.array([float((predicted & positive).sum())]),
        np.array([float((predicted & ~positive).sum())]),
        np.array([float((~predicted & positive).sum())]),
        np.array([float((~predicted & ~positive).sum())]),
    ]

    expected = score_predictions(
        MetricId(metric),
        positive.astype(int).astype(str),
        predicted.astype(int).astype(str),
        class_labels=("0", "1"),
    )

    assert _confusion_score(MetricId(metric), *counts)[0] == pytest.approx(expected)


def test_cutoff_stays_at_one_half_without_clear_held_out_evidence() -> None:
    frame = load_breast_cancer(as_frame=True).frame
    positive = frame["target"].to_numpy() == 1
    feature = frame["mean concavity"].to_numpy()
    informative = 1.0 - feature / feature.max()

    # Probabilities that already separate the classes at 0.5 leave nothing to gain.
    assert tune_cutoff(MetricId.F1, positive, np.where(positive, 0.9, 0.1)) == 0.5
    # This feature separates the classes far above 0.5, so the cutoff has to move.
    assert tune_cutoff(MetricId.F1, positive, informative) > 0.5


@pytest.mark.parametrize(
    ("frame_name", "metric", "parameters", "message"),
    [
        ("wine", MetricId.ACCURACY, {"folds": 3}, "either binary classification"),
        ("cancer", MetricId.AUC, {"folds": 3}, "either binary classification"),
        ("cancer", MetricId.F1, {}, "requires folds >= 2"),
        ("wine", MetricId.QWK, {}, "requires folds >= 2"),
        ("diabetes", MetricId.RMSE, {"folds": 3}, "classification candidates only"),
    ],
)
def test_tuned_decision_threshold_rejects_unsupported_candidates(
    tmp_path: Path,
    frame_name: str,
    metric: MetricId,
    parameters: dict[str, object],
    message: str,
) -> None:
    frames = {
        "wine": load_wine(as_frame=True).frame.sample(frac=1.0, random_state=3),
        "cancer": load_breast_cancer(as_frame=True).frame,
        "diabetes": load_diabetes(as_frame=True).frame,
    }

    with pytest.raises(ValueError, match=message):
        _score(
            tmp_path,
            "rejected",
            frames[frame_name],
            metric,
            {**parameters, "decision_threshold": "tuned"},
        )


def _disease_quartiles() -> pd.DataFrame:
    """Real diabetes rows with disease progression reduced to its quartile, 1 to 4."""
    frame = load_diabetes(as_frame=True).frame
    frame["target"] = pd.qcut(frame["target"], 4, labels=False) + 1
    return frame


def test_tuned_rating_cutoffs_replace_the_most_probable_rating_on_real_diabetes(
    tmp_path: Path,
) -> None:
    frame = _disease_quartiles()
    parameters: dict[str, object] = {"folds": 5}

    default, plain, _ = _score(tmp_path, "argmax", frame, MetricId.QWK, parameters)
    score, diagnostics, tuned = _score(
        tmp_path, "tuned", frame, MetricId.QWK, {**parameters, "decision_threshold": "tuned"}
    )

    assert "rating_cutoffs" not in plain
    cutoffs = cast("list[float]", diagnostics["rating_cutoffs"])
    assert len(cutoffs) == 3
    assert cutoffs == sorted(cutoffs)
    assert 1.0 < cutoffs[0] and cutoffs[-1] < 4.0
    assert diagnostics["decision_threshold"] is None
    assert set(tuned["target"]) <= {1, 2, 3, 4}
    assert score > default


def test_rating_cutoffs_are_kept_only_with_clear_held_out_evidence() -> None:
    frame = _disease_quartiles()
    ratings = np.array([1.0, 2.0, 3.0, 4.0])
    encoded = frame["target"].to_numpy() - 1

    # Probabilities that already name each row's rating leave nothing to gain.
    assert _tune_rating_cutoffs(encoded, np.eye(4)[encoded], ratings) is None
    # A real feature that orders the ratings, spread evenly over two neighbors, never
    # makes the upper one most probable, so only cutoffs on the mean can separate them.
    body_mass = frame["bmi"].rank(pct=True).to_numpy()
    scale = 1.0 + 3.0 * body_mass
    lower = np.minimum(np.floor(scale), 3.0)
    share = np.clip(scale - lower, 0.0, 1.0) * 0.5
    probability = np.zeros((len(frame), 4))
    probability[np.arange(len(frame)), (lower - 1).astype(int)] = 1.0 - share
    probability[np.arange(len(frame)), lower.astype(int)] = share
    cutoffs = _tune_rating_cutoffs(encoded, probability, ratings)
    assert cutoffs is not None

    tuned = score_predictions(
        MetricId.QWK, encoded + 1, ratings[_rate(probability, ratings, cutoffs)].astype(int)
    )
    most_probable = score_predictions(MetricId.QWK, encoded + 1, probability.argmax(axis=1) + 1)
    assert tuned > most_probable


def test_ratings_are_ordered_by_value_not_by_label_text() -> None:
    # Class labels sort as text, so "10" precedes "8" in the candidate contract.
    ratings = np.array([10.0, 8.0, 9.0])
    probability = np.array([[0.9, 0.0, 0.1], [0.0, 0.9, 0.1], [0.4, 0.4, 0.2]])

    assert _rate(probability, ratings, np.array([8.5, 9.5])).tolist() == [0, 1, 2]
    assert tuned_decision_supported(MetricId.QWK, ("10", "8", "9"))
    assert tuned_decision_supported(MetricId.QWK, ("0", "1"))
    assert not tuned_decision_supported(MetricId.QWK, ("high", "low", "medium"))
    assert not tuned_decision_supported(MetricId.QWK, ("1.5", "2.5"))
    assert tuned_decision_supported(MetricId.F1, ("0", "1"))
    assert not tuned_decision_supported(MetricId.F1, ("0", "1", "2"))
    assert not tuned_decision_supported(MetricId.AUC, ("0", "1"))


def test_lightgbm_threads_follow_the_sandbox_budget_without_changing_predictions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = load_breast_cancer(as_frame=True).frame
    parameters: dict[str, object] = {"subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.7}
    predictions = []
    for threads in ("1", "3", "not-a-number"):
        monkeypatch.setenv("OMP_NUM_THREADS", threads)
        _, _, frame_predictions = _score(
            tmp_path, f"threads-{threads}", frame, MetricId.AUC, parameters
        )
        predictions.append(frame_predictions)

    pd.testing.assert_frame_equal(predictions[0], predictions[1], check_exact=True)
    pd.testing.assert_frame_equal(predictions[0], predictions[2], check_exact=True)


def test_class_weight_rejects_regression_candidates(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="classification candidates only"):
        _score(
            tmp_path,
            "weighted",
            load_diabetes(as_frame=True).frame,
            MetricId.RMSE,
            {"class_weight": "balanced"},
        )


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


def test_log_target_transform_fits_real_diabetes_in_log_space(tmp_path: Path) -> None:
    frame = load_diabetes(as_frame=True).frame

    builtin, diagnostics, predictions = _score(
        tmp_path, "log", frame, MetricId.RMSLE, {"target_transform": "log1p"}
    )
    custom, _, _ = _score(
        tmp_path,
        "log-custom",
        frame,
        MetricId.RMSLE,
        {"target_transform": "log1p", "loss": {"loss_id": "squared_error"}},
    )

    assert diagnostics["target_transform"] == "log1p"
    assert builtin == pytest.approx(custom, rel=1e-6)
    assert 0.0 < builtin < 0.5
    assert (predictions["target"] > 0).all()


def test_log_target_transform_rejects_unsupported_targets(tmp_path: Path) -> None:
    shifted = load_diabetes(as_frame=True).frame
    shifted["target"] -= 400.0
    with pytest.raises(ValueError, match="targets above -1"):
        _score(tmp_path, "shifted", shifted, MetricId.RMSE, {"target_transform": "log1p"})
    with pytest.raises(ValueError, match="regression candidates only"):
        _score(
            tmp_path,
            "classes",
            load_breast_cancer(as_frame=True).frame,
            MetricId.AUC,
            {"target_transform": "log1p"},
        )


def test_classes_too_small_to_hold_out_train_in_every_fold(tmp_path: Path) -> None:
    frame = load_wine(as_frame=True).frame
    rare = pd.concat((frame[frame["target"] != 2], frame[frame["target"] == 2].head(4)))
    shuffled = rare.sample(frac=1.0, random_state=1)
    training = shuffled.iloc[: int(len(shuffled) * 0.8)]
    encoded = training["target"].to_numpy()
    small = np.flatnonzero(encoded == 2)

    partitions = _partitions(
        len(training), _TrainingPlan(folds=5, early_stopping_rounds=10), 42, strata=encoded
    )
    lone = np.delete(encoded, small[1:])
    ((stopped_fit, stopped_holdout),) = _partitions(
        len(lone), _TrainingPlan(early_stopping_rounds=10), 42, strata=lone
    )
    score, diagnostics, predictions = _score(
        tmp_path,
        "rare",
        shuffled,
        MetricId.LOG_LOSS,
        {"folds": 5, "early_stopping_rounds": 10, "n_estimators": 60},
    )

    assert 1 <= len(small) < 5
    held = np.concatenate([holdout for _, holdout in partitions if holdout is not None])
    assert sorted(held) == sorted(set(range(len(training))) - set(small))
    assert all(set(small) <= set(fit) for fit, _ in partitions)
    assert stopped_holdout is not None and len(stopped_holdout) > 0
    assert int(np.flatnonzero(lone == 2)[0]) in set(stopped_fit)
    assert len(diagnostics["best_iterations"]) == 5  # type: ignore[arg-type]
    assert predictions.shape[1] == 4 and score < 0.5
    with pytest.raises(ValueError, match="large enough to hold out"):
        _partitions(9, _TrainingPlan(folds=5), 42, strata=np.array([0, 0, 0, 1, 1, 1, 2, 2, 2]))


def test_seed_feature_engineering_leaves_the_real_diabetes_baseline_unchanged(
    tmp_path: Path,
) -> None:
    frame = load_diabetes(as_frame=True).frame
    program = tmp_path / "seed.py"
    write_seed_program(program)
    namespace: dict[str, object] = {"__name__": "seed"}
    exec(compile(program.read_text(encoding="utf-8"), str(program), "exec"), namespace)
    identity = cast("FeatureTransform", namespace["engineer_features"])

    plain_score, _, plain = _score(tmp_path, "plain", frame, MetricId.RMSE, {})
    seeded_score, diagnostics, seeded = _score(
        tmp_path, "seeded", frame, MetricId.RMSE, {}, features=identity
    )

    assert seeded_score == plain_score
    pd.testing.assert_frame_equal(plain, seeded)
    assert diagnostics["supplied_feature_count"] == diagnostics["model_feature_count"] == 10


def test_engineered_features_train_lightgbm_on_real_diabetes(tmp_path: Path) -> None:
    frame = load_diabetes(as_frame=True).frame

    def engineer(
        train: pd.DataFrame, predict: pd.DataFrame, targets: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        assert len(targets) == len(train) and list(targets.columns) == ["target"]
        by_sex = targets["target"].groupby(train["sex"]).mean()
        engineered = []
        for part in (train, predict):
            part = part.drop(columns="s2")
            part["bmi_bp"] = part["bmi"] * part["bp"]
            part["sex_target_mean"] = part["sex"].map(by_sex)
            engineered.append(part)
        return engineered[0], engineered[1]

    score, diagnostics, predictions = _score(
        tmp_path, "engineered", frame, MetricId.RMSE, {}, features=engineer
    )

    assert 0.0 < score < frame["target"].std()
    assert diagnostics["supplied_feature_count"] == 10
    assert diagnostics["model_feature_count"] == 11
    assert len(predictions) == len(frame) - int(len(frame) * 0.8)


@pytest.mark.parametrize(
    ("transform", "message"),
    [
        (lambda train, predict, targets: (train.iloc[1:], predict), "keep every"),
        (lambda train, predict, targets: (train, predict.drop(columns="bmi")), "identical"),
        (lambda train, predict, targets: (train.iloc[:, :0], predict.iloc[:, :0]), "uniquely"),
        (lambda train, predict, targets: train, "data frames"),
    ],
)
def test_feature_engineering_contract_violations_fail_the_candidate(
    tmp_path: Path, transform: FeatureTransform, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _score(
            tmp_path,
            "broken",
            load_diabetes(as_frame=True).frame,
            MetricId.RMSE,
            {},
            features=transform,
        )


def test_timestamp_text_becomes_calendar_parts_and_other_text_stays_categorical() -> None:
    # Real observations: Melbourne daily minimum temperatures (Bureau of Meteorology),
    # NYC taxi pickups (TLC trip records), and Titanic passenger tickets.
    frame = pd.DataFrame(
        {
            "Date": [
                "1981-01-01",
                "1982-02-05",
                "1983-03-12",
                "1984-04-15",
                "1985-05-21",
                "1986-06-25",
            ],
            "pickup": [
                "2019-03-23 20:21:09",
                "2019-03-04 16:11:55",
                "2019-03-27 17:53:01",
                "2019-03-10 01:23:59",
                None,
                "2019-03-23 20:21:09",
            ],
            "Ticket": ["A/5 21171", "PC 17599", "STON/O2. 3101282", "113803", "373450", "330877"],
            "Fare": [7.25, 71.2833, 7.925, 53.1, 8.05, 8.4583],
        }
    )

    train, predict, categorical = _prepare_lightgbm_features(frame.iloc[:4], frame.iloc[4:])

    assert categorical == ["Ticket"]
    assert list(train.columns) == [
        "Date__elapsed_days",
        "Date__year",
        "Date__month",
        "Date__day",
        "Date__weekday",
        "pickup__elapsed_days",
        "pickup__day",
        "pickup__weekday",
        "pickup__hour",
        "Ticket",
        "Fare",
    ]
    assert list(predict.columns) == list(train.columns)
    assert train["Date__elapsed_days"].tolist() == [4018.0, 4418.0, 4818.0, 5218.0]
    assert train["Date__weekday"].tolist() == [3.0, 4.0, 5.0, 6.0]
    assert train["pickup__hour"].iloc[0] == pytest.approx(20.35)
    assert predict["pickup__elapsed_days"].isna().tolist() == [True, False]
    assert predict["Date__month"].tolist() == [5.0, 6.0]


def test_lightgbm_contract_names_every_accepted_hyperparameter() -> None:
    contract = describe_hyperparameters(CandidateEngine.LIGHTGBM)

    for name in (
        "num_leaves",
        "folds",
        "early_stopping_rounds",
        "seeds",
        "class_weight",
        "decision_threshold",
        "colsample_bynode",
        "linear_tree",
        "linear_lambda",
        "target_transform",
        "smooth_quantile",
        "min_hessian",
        "tweedie_power",
        "engineer_features",
    ):
        assert name in contract


def test_early_stopping_follows_the_candidate_metric_under_a_custom_objective(
    tmp_path: Path,
) -> None:
    frame = load_breast_cancer(as_frame=True).frame.sample(frac=1.0, random_state=0)
    resampling: dict[str, object] = {"n_estimators": 1000, "folds": 5, "early_stopping_rounds": 50}

    builtin_score, builtin, _ = _score(tmp_path, "builtin", frame, MetricId.LOG_LOSS, resampling)
    custom_score, custom, _ = _score(
        tmp_path,
        "custom",
        frame,
        MetricId.LOG_LOSS,
        {**resampling, "loss": {"loss_id": "binary_log_loss"}},
    )

    # LightGBM's own log loss, read off raw margins, used to stop three folds by round five.
    assert custom["best_iterations"] == builtin["best_iterations"]
    assert custom_score == pytest.approx(builtin_score, abs=1e-3)


def test_resampled_challenger_runs_and_beats_the_plain_baseline_on_real_wine(
    tmp_path: Path,
) -> None:
    frame = load_wine(as_frame=True).frame.sample(frac=1.0, random_state=0)
    loss = {"loss": {"loss_id": "multiclass_log_loss"}}

    plain, _, _ = _score(tmp_path, "plain", frame, MetricId.LOG_LOSS, dict(loss))
    resampled, diagnostics, _ = _score(
        tmp_path, "resampled", frame, MetricId.LOG_LOSS, {**loss, **_RESAMPLED_LIGHTGBM}
    )

    best_iterations = diagnostics["best_iterations"]
    assert isinstance(best_iterations, list) and len(best_iterations) == 5
    assert all(50 < int(iteration) < 1000 for iteration in best_iterations)
    assert resampled < plain


def test_candidates_report_where_training_stopped_and_which_features_carried_gain(
    tmp_path: Path,
) -> None:
    frame = load_wine(as_frame=True).frame.sample(frac=1.0, random_state=0)
    features = set(frame.columns) - {"target"}

    _, plain, _ = _score(tmp_path, "plain", frame, MetricId.LOG_LOSS, {})
    _, resampled, _ = _score(
        tmp_path,
        "resampled",
        frame,
        MetricId.LOG_LOSS,
        {"loss": {"loss_id": "multiclass_log_loss"}, **_RESAMPLED_LIGHTGBM},
    )

    # A single fixed-length fit holds nothing out, so it reports gain shares only.
    assert plain["holdout_metric"] is None and plain["holdout_scores"] == []
    for diagnostics in (plain, resampled):
        shares = cast("dict[str, float]", diagnostics["feature_gain_shares"])
        assert set(shares) <= features
        assert list(shares.values()) == sorted(shares.values(), reverse=True)
        assert sum(shares.values()) == pytest.approx(1.0, abs=1e-2)
        assert diagnostics["unused_feature_count"] == len(features) - len(
            [share for share in shares.values() if share > 0.0]
        )
    scores = cast("list[float]", resampled["holdout_scores"])
    assert resampled["holdout_metric"] == "log_loss"
    assert len(scores) == len(cast("list[int]", resampled["best_iterations"])) == 5
    assert all(0.0 <= score < 1.0 for score in scores)


def test_linear_leaves_train_under_a_custom_objective_on_real_diabetes(tmp_path: Path) -> None:
    frame = load_diabetes(as_frame=True).frame.sample(frac=1.0, random_state=0)
    resampled: dict[str, object] = {"loss": {"loss_id": "squared_error"}, **_RESAMPLED_LIGHTGBM}

    constant, _, constant_predictions = _score(
        tmp_path, "constant", frame, MetricId.RMSE, resampled
    )
    linear, _, linear_predictions = _score(
        tmp_path,
        "linear",
        frame,
        MetricId.RMSE,
        {**resampled, "linear_tree": True, "linear_lambda": 1.0},
    )

    # Linear leaves are an option to test, not a default: the gain here is within noise.
    assert not np.allclose(constant_predictions["target"], linear_predictions["target"])
    assert linear == pytest.approx(constant, rel=0.05)


def test_robust_objectives_scaled_to_the_target_spread_fit_real_diabetes(tmp_path: Path) -> None:
    frame = load_diabetes(as_frame=True).frame
    lower, upper = np.percentile(frame["target"].iloc[: int(len(frame) * 0.8)], [25.0, 75.0])
    spread = float(upper - lower)

    def score(name: str, loss: dict[str, object]) -> float:
        return _score(tmp_path, name, frame, MetricId.MAE, {"loss": loss})[0]

    squared = score("squared", {"loss_id": "squared_error"})
    scaled = {
        "huber": score("huber", {"loss_id": "pseudo_huber", "delta": spread}),
        "absolute": score(
            "absolute", {"loss_id": "smooth_l1", "squared_weight": 0.0, "epsilon": spread}
        ),
        "quantile": score("quantile", {"loss_id": "smooth_quantile", "smoothing": spread}),
    }
    unscaled = score("unscaled", {"loss_id": "pseudo_huber"})

    # The scale parameters are in target units, and this target's middle half spans 124.
    assert spread == pytest.approx(124.0, abs=10.0)
    assert all(value < squared * 1.05 for value in scaled.values()), (squared, scaled)
    assert unscaled > squared * 1.5


def test_zero_padded_identifiers_survive_trusted_splits_and_submission(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    data = load_breast_cancer(as_frame=True).frame
    data.insert(0, "row_id", [f"{index:06d}" for index in range(len(data))])
    train, held = data.iloc[:450], data.iloc[450:]
    train.to_csv(root / "train.csv", index=False)
    held.drop(columns="target").to_csv(root / "test.csv", index=False)
    held[["row_id", "target"]].to_csv(root / "sample_submission.csv", index=False)
    manifest = discover_dataset(root, metric_id="auc")
    splits = materialize_trusted_splits(manifest, root, tmp_path / "inputs", tmp_path / "trusted")
    validation_root = Path(splits.validation.candidate_input_root)
    validation = build_candidate_spec(
        splits.validation,
        candidate_id="padded-validation",
        engine=CandidateEngine.LIGHTGBM,
        metric_id=MetricId.AUC,
        hyperparameters={"n_estimators": 20},
    )
    submission = build_submission_spec(
        manifest,
        candidate_id="padded-submission",
        engine=CandidateEngine.LIGHTGBM,
        metric_id=MetricId.AUC,
        hyperparameters={"n_estimators": 20},
    )

    scored = evaluate_candidate(
        EvaluationRequest(
            candidate_result=run_candidate(validation, validation_root, tmp_path / "validation"),
            metric_id=MetricId.AUC,
            prediction_root=str(tmp_path / "validation"),
            trusted_labels_path=splits.validation.trusted_labels_path,
            id_columns=manifest.id_columns,
            target_columns=manifest.target_columns,
            class_labels=manifest.class_labels,
        )
    )
    run_candidate(submission, root, tmp_path / "final")
    write_submission(
        tmp_path / "final" / "predictions.csv",
        manifest,
        root,
        tmp_path / "submission.csv",
        metric_id=MetricId.AUC,
    )

    split_ids = pd.read_csv(validation_root / "predict.csv", dtype=str)["row_id"]
    written = pd.read_csv(tmp_path / "submission.csv", dtype=str)["row_id"]
    assert scored.row_count == len(split_ids)
    assert split_ids.str.fullmatch(r"\d{6}").all()
    assert written.tolist() == [f"{index:06d}" for index in range(450, len(data))]


def test_feature_names_lightgbm_rejects_train_and_report_under_their_supplied_names(
    tmp_path: Path,
) -> None:
    frame = load_diabetes(as_frame=True).frame.rename(
        columns={"bmi": "body[mass]: index", "s1": "serum one", "s2": "serum_one"}
    )
    input_root = tmp_path / "named"
    manifest, _ = _write_data(input_root, frame)
    spec = build_submission_spec(
        manifest,
        candidate_id="lightgbm-names",
        engine=CandidateEngine.LIGHTGBM,
        metric_id=MetricId.RMSE,
        hyperparameters={"n_estimators": 30},
    )

    result = run_candidate(spec, input_root, tmp_path / "named-output")

    shares = cast("dict[str, float]", result.diagnostics["feature_gain_shares"])
    assert {"body[mass]: index", "serum one", "serum_one"} <= set(shares)
    assert _model_feature_names(["serum one", "serum_one", "a,b", "a:b", "plain"]) == [
        "serum_one__2",
        "serum_one",
        "a_b",
        "a_b__2",
        "plain",
    ]


def test_class_probabilities_fill_sample_columns_named_by_a_shared_prefix(tmp_path: Path) -> None:
    input_root = tmp_path / "prefixed"
    manifest, _ = _write_data(input_root, load_wine(as_frame=True).frame, metric="logLoss")
    sample_path = input_root / "sample_submission.csv"
    ids = pd.read_csv(sample_path, dtype=str)["row_id"]
    pd.DataFrame({"row_id": ids, "class_0": 0.3, "class_1": 0.3, "class_2": 0.4}).to_csv(
        sample_path, index=False
    )
    manifest = discover_dataset(input_root, metric_id="logLoss")
    spec = build_submission_spec(
        manifest,
        candidate_id="lightgbm-prefixed",
        engine=CandidateEngine.LIGHTGBM,
        metric_id=MetricId.LOG_LOSS,
        hyperparameters={"n_estimators": 20},
    )
    run_candidate(spec, input_root, tmp_path / "prefixed-output")
    predictions = pd.read_csv(tmp_path / "prefixed-output" / "predictions.csv")

    write_submission(
        tmp_path / "prefixed-output" / "predictions.csv",
        manifest,
        input_root,
        tmp_path / "submission.csv",
    )

    written = pd.read_csv(tmp_path / "submission.csv")
    assert list(written.columns) == ["row_id", "class_0", "class_1", "class_2"]
    for label in manifest.class_labels:
        internal = next(column for column in predictions.columns if column.endswith(label))
        assert written[f"class_{label}"].tolist() == predictions[internal].tolist()

    pd.DataFrame({"row_id": ids, "class_0": 0.3, "odds_0": 0.3, "class_2": 0.4}).to_csv(
        sample_path, index=False
    )
    with pytest.raises(ValueError, match="cannot prove sample column mapping"):
        write_submission(
            tmp_path / "prefixed-output" / "predictions.csv",
            discover_dataset(input_root, metric_id="logLoss"),
            input_root,
            tmp_path / "ambiguous.csv",
        )


def test_training_rows_without_a_target_are_left_out_of_every_fit(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    data = load_breast_cancer(as_frame=True).frame
    data.insert(0, "row_id", range(len(data)))
    train, held = data.iloc[:450].copy(), data.iloc[450:]
    # A whole-number column with gaps is read back as floating point.
    train["target"] = train["target"].astype("Int64")
    train.loc[train.index[::15], "target"] = pd.NA
    labeled = int(train["target"].notna().sum())
    train.to_csv(root / "train.csv", index=False)
    held.drop(columns="target").to_csv(root / "test.csv", index=False)
    held[["row_id", "target"]].to_csv(root / "sample_submission.csv", index=False)

    manifest = discover_dataset(root, metric_id="accuracy")
    splits = materialize_trusted_splits(manifest, root, tmp_path / "inputs", tmp_path / "trusted")
    validation_root = Path(splits.validation.candidate_input_root)
    validation = build_candidate_spec(
        splits.validation,
        candidate_id="unlabeled-validation",
        engine=CandidateEngine.LIGHTGBM,
        metric_id=MetricId.ACCURACY,
        hyperparameters={"n_estimators": 20},
    )
    submission = build_submission_spec(
        manifest,
        candidate_id="unlabeled-submission",
        engine=CandidateEngine.LIGHTGBM,
        metric_id=MetricId.ACCURACY,
        hyperparameters={"n_estimators": 20},
    )
    scored = evaluate_candidate(
        EvaluationRequest(
            candidate_result=run_candidate(validation, validation_root, tmp_path / "validation"),
            metric_id=MetricId.ACCURACY,
            prediction_root=str(tmp_path / "validation"),
            trusted_labels_path=splits.validation.trusted_labels_path,
            id_columns=manifest.id_columns,
            target_columns=manifest.target_columns,
            class_labels=manifest.class_labels,
        )
    )
    run_candidate(submission, root, tmp_path / "final")
    write_submission(
        tmp_path / "final" / "predictions.csv",
        manifest,
        root,
        tmp_path / "submission.csv",
        metric_id=MetricId.ACCURACY,
    )

    fitted = pd.read_csv(validation_root / "train.csv")
    acceptance = pd.read_csv(splits.acceptance.trusted_labels_path)
    written = pd.read_csv(tmp_path / "submission.csv", dtype=str)
    assert manifest.class_labels == ("0", "1")
    assert manifest.train.row_count == 450
    assert f"{450 - labeled} training rows lack a target and are unused" in manifest.discovery_notes
    assert fitted["target"].notna().all()
    assert len(fitted) + scored.row_count + len(acceptance) == labeled
    assert scored.score > 0.9
    assert set(written["target"]) <= {"0", "1"}
    assert len(written) == len(held)


def test_classes_written_as_floats_are_submitted_as_the_whole_numbers_the_sample_writes(
    tmp_path: Path,
) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    data = load_breast_cancer(as_frame=True).frame
    data.insert(0, "row_id", range(len(data)))
    train, held = data.iloc[:450].copy(), data.iloc[450:]
    # The training file spells its two classes 0.0 and 1.0; the sample writes 0.
    train.astype({"target": "float64"}).to_csv(root / "train.csv", index=False)
    held.drop(columns="target").to_csv(root / "test.csv", index=False)
    held[["row_id"]].assign(target=0).to_csv(root / "sample_submission.csv", index=False)

    manifest = discover_dataset(root, metric_id="accuracy")
    spec = build_submission_spec(
        manifest,
        candidate_id="float-classes",
        engine=CandidateEngine.LIGHTGBM,
        metric_id=MetricId.ACCURACY,
        hyperparameters={"n_estimators": 20},
    )
    run_candidate(spec, root, tmp_path / "final")
    write_submission(
        tmp_path / "final" / "predictions.csv",
        manifest,
        root,
        tmp_path / "submission.csv",
        metric_id=MetricId.ACCURACY,
    )
    # A sample that writes the classes with a decimal point keeps the labels as trained.
    held[["row_id"]].assign(target=0.0).to_csv(root / "sample_submission.csv", index=False)
    write_submission(
        tmp_path / "final" / "predictions.csv",
        discover_dataset(root, metric_id="accuracy"),
        root,
        tmp_path / "decimal.csv",
        metric_id=MetricId.ACCURACY,
    )

    predicted = pd.read_csv(tmp_path / "final" / "predictions.csv", dtype=str)["target"]
    written = pd.read_csv(tmp_path / "submission.csv", dtype=str)["target"]
    decimal = pd.read_csv(tmp_path / "decimal.csv", dtype=str)["target"]
    assert manifest.class_labels == ("0.0", "1.0")
    assert set(written) == {"0", "1"}
    assert written.astype(float).tolist() == predicted.astype(float).tolist()
    assert decimal.tolist() == predicted.tolist()
    assert (written.astype(int) == held["target"].to_numpy()).mean() > 0.9


def test_a_training_table_with_no_target_value_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    data = load_diabetes(as_frame=True).frame
    data.insert(0, "row_id", range(len(data)))
    data.iloc[:350].assign(target=np.nan).to_csv(root / "train.csv", index=False)
    data.iloc[350:].drop(columns="target").to_csv(root / "test.csv", index=False)

    with pytest.raises(ValueError, match="no row with a value for every target"):
        discover_dataset(root, metric_id="rmse")


def test_rows_numbered_only_by_the_sample_submission_are_scored_and_submitted_in_order(
    tmp_path: Path,
) -> None:
    # The layout of Kaggle's Digit Recognizer: no identifier in either table, a
    # sample that counts the test rows from one, and a target spelled differently.
    root = tmp_path / "dataset"
    root.mkdir()
    digits = load_digits(as_frame=True).frame.rename(columns={"target": "label"})
    train, held = digits.iloc[:1400], digits.iloc[1400:]
    train.to_csv(root / "train.csv", index=False)
    held.drop(columns="label").to_csv(root / "test.csv", index=False)
    sample = pd.DataFrame({"ImageId": range(1, len(held) + 1), "Label": 0})
    sample.to_csv(root / "sample_submission.csv", index=False)

    manifest = discover_dataset(root, metric_id="accuracy")
    check_submission_template(manifest, metric_id=MetricId.ACCURACY)
    splits = materialize_trusted_splits(manifest, root, tmp_path / "inputs", tmp_path / "trusted")
    validation_root = Path(splits.validation.candidate_input_root)
    validation = build_candidate_spec(
        splits.validation,
        candidate_id="numbered-validation",
        engine=CandidateEngine.LIGHTGBM,
        metric_id=MetricId.ACCURACY,
        hyperparameters={"n_estimators": 30},
    )
    scored = evaluate_candidate(
        EvaluationRequest(
            candidate_result=run_candidate(validation, validation_root, tmp_path / "validation"),
            metric_id=MetricId.ACCURACY,
            prediction_root=str(tmp_path / "validation"),
            trusted_labels_path=splits.validation.trusted_labels_path,
            id_columns=manifest.id_columns,
            target_columns=manifest.target_columns,
            class_labels=manifest.class_labels,
        )
    )
    submission = build_submission_spec(
        manifest,
        candidate_id="numbered-submission",
        engine=CandidateEngine.LIGHTGBM,
        metric_id=MetricId.ACCURACY,
        hyperparameters={"n_estimators": 30},
    )
    run_candidate(submission, root, tmp_path / "final")
    write_submission(
        tmp_path / "final" / "predictions.csv",
        manifest,
        root,
        tmp_path / "submission.csv",
        metric_id=MetricId.ACCURACY,
    )

    assert manifest.id_columns == ("ImageId",) and manifest.row_identifier_start == 1
    assert manifest.target_columns == ("label",) and len(manifest.feature_columns) == 64
    assert splits.validation.manifest.row_identifier_start is None
    assert "ImageId" in pd.read_csv(validation_root / "train.csv").columns
    assert scored.score > 0.9
    written = pd.read_csv(tmp_path / "submission.csv")
    assert list(written.columns) == ["ImageId", "Label"]
    assert written["ImageId"].tolist() == sample["ImageId"].tolist()
    # Row k of the submission answers row k of the test table, or accuracy would be chance.
    assert (written["Label"].to_numpy() == held["label"].to_numpy()).mean() > 0.8


@pytest.mark.parametrize("numbers", ["shuffled", "from_two", "text"])
def test_a_sample_that_does_not_count_the_prediction_rows_identifies_nothing(
    tmp_path: Path, numbers: str
) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    digits = load_digits(as_frame=True).frame.rename(columns={"target": "label"})
    train, held = digits.iloc[:1400], digits.iloc[1400:]
    train.to_csv(root / "train.csv", index=False)
    held.drop(columns="label").to_csv(root / "test.csv", index=False)
    identifiers: list[object] = {
        "shuffled": list(range(len(held), 0, -1)),
        "from_two": list(range(2, len(held) + 2)),
        "text": [f"image-{index}" for index in range(len(held))],
    }[numbers]
    pd.DataFrame({"ImageId": identifiers, "Label": 0}).to_csv(
        root / "sample_submission.csv", index=False
    )

    with pytest.raises(ValueError, match="could not infer a stable ID column"):
        discover_dataset(root, metric_id="accuracy")


def test_a_sample_submission_spelling_the_identifier_differently_is_filled_under_its_spelling(
    tmp_path: Path,
) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    data = load_breast_cancer(as_frame=True).frame
    data.insert(0, "id", [f"{index:06d}" for index in range(len(data))])
    train, held = data.iloc[:450], data.iloc[450:]
    train.to_csv(root / "train.csv", index=False)
    held.drop(columns="target").to_csv(root / "test.csv", index=False)
    sample = held[["id", "target"]].rename(columns={"id": "ID"}).iloc[::-1]
    sample.to_csv(root / "sample_submission.csv", index=False)

    manifest = discover_dataset(root, metric_id="auc")
    check_submission_template(manifest, metric_id=MetricId.AUC)
    spec = build_submission_spec(
        manifest,
        candidate_id="spelled-submission",
        engine=CandidateEngine.LIGHTGBM,
        metric_id=MetricId.AUC,
        hyperparameters={"n_estimators": 20},
    )
    run_candidate(spec, root, tmp_path / "final")
    write_submission(
        tmp_path / "final" / "predictions.csv",
        manifest,
        root,
        tmp_path / "submission.csv",
        metric_id=MetricId.AUC,
    )

    written = pd.read_csv(tmp_path / "submission.csv", dtype={"ID": str})
    assert manifest.id_columns == ("id",)
    assert list(written.columns) == ["ID", "target"]
    assert written["ID"].tolist() == sample["ID"].tolist()
    # Each row carries its own prediction although the sample lists the rows in reverse.
    assert score_predictions(MetricId.AUC, sample["target"], written["target"]) > 0.95


def test_a_sample_submission_without_any_spelling_of_the_identifier_is_rejected(
    tmp_path: Path,
) -> None:
    manifest, _ = _write_data(tmp_path / "dataset", load_breast_cancer(as_frame=True).frame)
    sample = manifest.sample_submission
    assert sample is not None
    renamed = manifest.model_copy(
        update={"sample_submission": sample.model_copy(update={"columns": ("key", "target")})}
    )

    with pytest.raises(
        ValueError, match=r"sample submission lacks identifier columns: \['row_id'\]"
    ):
        check_submission_template(renamed, metric_id=MetricId.AUC)


def test_a_training_table_without_the_prediction_identifier_is_scored_and_submitted(
    tmp_path: Path,
) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    data = load_breast_cancer(as_frame=True).frame
    train, held = data.iloc[:450], data.iloc[450:].copy()
    held.insert(0, "Id", [f"case-{index}" for index in range(len(held))])
    train.to_csv(root / "train.csv", index=False)
    held.drop(columns="target").to_csv(root / "test.csv", index=False)
    held[["Id", "target"]].to_csv(root / "sample_submission.csv", index=False)

    manifest = discover_dataset(root, metric_id="auc")
    check_submission_template(manifest, metric_id=MetricId.AUC)
    splits = materialize_trusted_splits(manifest, root, tmp_path / "inputs", tmp_path / "trusted")
    validation_root = Path(splits.validation.candidate_input_root)
    validation = build_candidate_spec(
        splits.validation,
        candidate_id="unidentified-validation",
        engine=CandidateEngine.LIGHTGBM,
        metric_id=MetricId.AUC,
        hyperparameters={"n_estimators": 20},
    )
    scored = evaluate_candidate(
        EvaluationRequest(
            candidate_result=run_candidate(validation, validation_root, tmp_path / "validation"),
            metric_id=MetricId.AUC,
            prediction_root=str(tmp_path / "validation"),
            trusted_labels_path=splits.validation.trusted_labels_path,
            id_columns=manifest.id_columns,
            target_columns=manifest.target_columns,
            class_labels=manifest.class_labels,
        )
    )
    submission = build_submission_spec(
        manifest,
        candidate_id="unidentified-submission",
        engine=CandidateEngine.LIGHTGBM,
        metric_id=MetricId.AUC,
        hyperparameters={"n_estimators": 20},
    )
    run_candidate(submission, root, tmp_path / "final")
    write_submission(
        tmp_path / "final" / "predictions.csv",
        manifest,
        root,
        tmp_path / "submission.csv",
        metric_id=MetricId.AUC,
    )

    assert manifest.id_columns == ("Id",) and manifest.row_identifier_start == 0
    assert len(manifest.feature_columns) == 30 and "Id" not in manifest.train.columns
    assert manifest.discovery_notes[-1] == (
        "training rows are identified by position, because only the prediction table holds 'Id'"
    )
    # Training rows carry their position in the file; prediction rows keep their own identifier.
    split_ids = pd.read_csv(validation_root / "train.csv", dtype=str)["Id"]
    assert split_ids.str.fullmatch(r"\d+").all() and split_ids.is_unique
    assert scored.score > 0.95
    written = pd.read_csv(tmp_path / "submission.csv")
    assert written["Id"].tolist() == held["Id"].tolist()
    assert score_predictions(MetricId.AUC, held["target"], written["target"]) > 0.95


def test_a_prediction_identifier_that_repeats_is_not_taken_for_one(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    data = load_breast_cancer(as_frame=True).frame
    train, held = data.iloc[:450], data.iloc[450:].copy()
    held.insert(0, "Id", ["case"] * len(held))
    train.to_csv(root / "train.csv", index=False)
    held.drop(columns="target").to_csv(root / "test.csv", index=False)
    held[["Id", "target"]].to_csv(root / "sample_submission.csv", index=False)

    with pytest.raises(ValueError, match="could not infer a stable ID column"):
        discover_dataset(root, metric_id="auc")


def _cultivar_indicators() -> pd.DataFrame:
    """Return the real wine table with its cultivar written as three yes/no columns."""
    frame = load_wine(as_frame=True).frame
    for cultivar in range(3):
        frame[f"cultivar_{cultivar}"] = (frame["target"] == cultivar).astype(int)
    return frame.drop(columns="target").sample(frac=1.0, random_state=0).reset_index(drop=True)


def _write_indicators(root: Path, frame: pd.DataFrame, targets: list[str]) -> pd.DataFrame:
    """Write a competition whose sample submission names several targets; return its answers."""
    root.mkdir()
    data = frame.copy()
    data.insert(0, "row_id", [f"row-{index}" for index in range(len(data))])
    cut = int(len(data) * 0.75)
    data.iloc[:cut].to_csv(root / "train.csv", index=False)
    data.iloc[cut:].drop(columns=targets).to_csv(root / "test.csv", index=False)
    data.iloc[cut:][["row_id"]].assign(**dict.fromkeys(targets, 0.5)).to_csv(
        root / "sample_submission.csv", index=False
    )
    return data.iloc[cut:].reset_index(drop=True)


def test_several_yes_no_targets_are_fitted_scored_and_submitted_together(tmp_path: Path) -> None:
    targets = ["cultivar_0", "cultivar_1", "cultivar_2"]
    root = tmp_path / "indicators"
    held = _write_indicators(root, _cultivar_indicators(), targets)
    manifest = discover_dataset(root, metric_id="auc")
    assert manifest.target_columns == tuple(targets) and manifest.class_labels == ("0", "1")
    check_submission_template(manifest, metric_id=MetricId.AUC)

    splits = materialize_trusted_splits(manifest, root, tmp_path / "inputs", tmp_path / "trusted")
    validation = splits.validation
    labels = pd.read_csv(validation.trusted_labels_path)
    # Each row's combination of targets is stratified, so every target has both classes.
    assert all(labels[target].nunique() == 2 for target in targets)
    spec = build_candidate_spec(
        validation,
        candidate_id="indicators",
        engine=CandidateEngine.LIGHTGBM,
        metric_id=MetricId.AUC,
        hyperparameters={"loss": {"loss_id": "binary_log_loss"}, **_RESAMPLED_LIGHTGBM},
    )
    output = tmp_path / "validation-output"
    result = run_candidate(spec, Path(validation.candidate_input_root), output)
    evaluation = evaluate_candidate(
        EvaluationRequest(
            candidate_result=result,
            metric_id=MetricId.AUC,
            prediction_root=str(output),
            trusted_labels_path=validation.trusted_labels_path,
            id_columns=manifest.id_columns,
            target_columns=manifest.target_columns,
            class_labels=manifest.class_labels,
        )
    )

    assert result.prediction_columns == tuple(f"{target}__probability" for target in targets)
    assert evaluation.score > 0.95
    # One early-stopped model per fold and target reports where it stopped.
    assert len(cast("list[int]", result.diagnostics["best_iterations"])) == 5 * len(targets)

    final = build_submission_spec(
        manifest, candidate_id="final", engine=CandidateEngine.LIGHTGBM, metric_id=MetricId.AUC
    )
    run_candidate(final, root, tmp_path / "final-output")
    write_submission(
        tmp_path / "final-output" / "predictions.csv",
        manifest,
        root,
        tmp_path / "submission.csv",
    )
    written = pd.read_csv(tmp_path / "submission.csv")
    assert list(written.columns) == ["row_id", *targets]
    assert written["row_id"].tolist() == held["row_id"].tolist()
    score = score_predictions(
        MetricId.AUC,
        held[targets].to_numpy(),
        written[targets].to_numpy(),
        class_labels=manifest.class_labels,
    )
    assert score > 0.95


def test_several_class_targets_that_cannot_be_scored_together_are_rejected(
    tmp_path: Path,
) -> None:
    targets = ["cultivar_0", "cultivar_1", "cultivar_2"]
    frame = _cultivar_indicators()
    _write_indicators(tmp_path / "labels", frame, targets)
    with pytest.raises(ValueError, match="only as probabilities of the same two classes"):
        check_submission_template(
            discover_dataset(tmp_path / "labels", metric_id="accuracy"), metric_id=MetricId.ACCURACY
        )

    # An image mission is stopped before it trains; its engine reads one target.
    pictured = discover_dataset(tmp_path / "labels", metric_id="auc").model_copy(
        update={"problem_type": ProblemType.VISION_CLASSIFICATION, "image_column": "row_id"}
    )
    with pytest.raises(ValueError, match="not for images"):
        check_submission_template(pictured, metric_id=MetricId.AUC)

    # A target that holds a third class cannot share a probability column's meaning.
    uneven = frame.assign(cultivar_2=frame["cultivar_2"] + frame["cultivar_1"] * 2)
    _write_indicators(tmp_path / "uneven", uneven, targets)
    with pytest.raises(ValueError, match="must each hold the same two classes"):
        discover_dataset(tmp_path / "uneven", metric_id="auc")


def test_tweedie_objective_fits_a_real_right_skewed_target_and_predicts_its_mean(
    tmp_path: Path,
) -> None:
    # The area error of each real tumour measurement is positive and right-skewed.
    frame = load_breast_cancer(as_frame=True).frame.drop(columns="target")
    frame = frame.rename(columns={"area error": "target"})
    resampled = {"n_estimators": 400, "folds": 5, "early_stopping_rounds": 30}

    def score(name: str, parameters: dict[str, object]) -> tuple[float, pd.DataFrame]:
        value, _, predictions = _score(tmp_path, name, frame, MetricId.RMSE, parameters)
        return value, predictions

    squared, _ = score("squared", {"loss": {"loss_id": "squared_error"}, **resampled})
    poisson, predicted = score("poisson", {"loss": {"loss_id": "tweedie"}, **resampled})
    compound, _ = score(
        "compound", {"loss": {"loss_id": "tweedie", "tweedie_power": 1.5}, **resampled}
    )
    _, transformed = score(
        "transformed",
        {"loss": {"loss_id": "squared_error"}, "target_transform": "log1p", **resampled},
    )

    training_mean = float(frame["target"].iloc[: int(len(frame) * 0.8)].mean())
    assert frame["target"].skew() > 1.0 and (predicted["target"] > 0.0).all()
    assert poisson < squared * 1.1 and compound < squared * 1.1, (squared, poisson, compound)
    # A logarithmic link still predicts the mean; a model of the logarithm predicts less.
    assert predicted["target"].mean() == pytest.approx(training_mean, rel=0.15)
    assert transformed["target"].mean() < predicted["target"].mean()


def test_tweedie_objective_rejects_targets_and_settings_it_cannot_fit(tmp_path: Path) -> None:
    measured = load_diabetes(as_frame=True).frame
    # The table's body mass index is centred on zero, so half of its values are negative.
    centred = measured.drop(columns="target").rename(columns={"bmi": "target"})

    with pytest.raises(ValueError, match="non-negative targets"):
        _score(tmp_path, "centred", centred, MetricId.RMSE, {"loss": {"loss_id": "tweedie"}})
    with pytest.raises(ValueError, match="already fits a logarithm"):
        _score(
            tmp_path,
            "twice",
            measured,
            MetricId.RMSE,
            {"loss": {"loss_id": "tweedie"}, "target_transform": "log1p"},
        )
    with pytest.raises(ValueError, match="requires binary_log_loss"):
        _score(
            tmp_path,
            "classes",
            load_breast_cancer(as_frame=True).frame,
            MetricId.AUC,
            {"loss": {"loss_id": "tweedie"}},
        )


def test_a_date_that_identifies_each_row_is_also_read_as_a_feature(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    weather = pd.read_csv(io.StringIO(_SEATTLE_WEATHER))
    held = weather.iloc[::4]
    weather.drop(index=held.index).to_csv(root / "train.csv", index=False)
    held.drop(columns="temp_max").to_csv(root / "test.csv", index=False)
    held[["date"]].assign(temp_max=0.0).to_csv(root / "sample_submission.csv", index=False)
    settings: dict[str, object] = {"n_estimators": 60, "min_child_samples": 5}

    manifest = discover_dataset(root, metric_id="mae")
    check_submission_template(manifest, metric_id=MetricId.MAE)
    splits = materialize_trusted_splits(manifest, root, tmp_path / "inputs", tmp_path / "trusted")
    spec = build_submission_spec(
        manifest,
        candidate_id="dated",
        engine=CandidateEngine.LIGHTGBM,
        metric_id=MetricId.MAE,
        hyperparameters=settings,  # type: ignore[arg-type]
    )
    result = run_candidate(spec, root, tmp_path / "final")
    write_submission(
        tmp_path / "final" / "predictions.csv",
        manifest,
        root,
        tmp_path / "submission.csv",
        metric_id=MetricId.MAE,
    )
    # The same table with a row number as its identifier leaves the date out of the model.
    numbered = tmp_path / "numbered"
    numbered.mkdir()
    for name in ("train.csv", "test.csv", "sample_submission.csv"):
        table = pd.read_csv(root / name).drop(columns="date")
        table.insert(0, "id", pd.read_csv(root / name).index)
        table.to_csv(numbered / name, index=False)
    undated = discover_dataset(numbered, metric_id="mae")
    run_candidate(
        build_submission_spec(
            undated,
            candidate_id="undated",
            engine=CandidateEngine.LIGHTGBM,
            metric_id=MetricId.MAE,
            hyperparameters=settings,  # type: ignore[arg-type]
        ),
        numbered,
        tmp_path / "undated",
    )

    assert manifest.id_columns == ("date",) and manifest.identifier_feature == "date_time"
    assert manifest.feature_columns == ("precipitation", "wind", "date_time")
    assert manifest.discovery_notes[-1] == (
        "the identifier 'date' is a date or time, which candidates also read as the "
        "feature 'date_time'"
    )
    assert undated.identifier_feature is None
    # A trusted split holds the feature the competition's own tables lack.
    split_rows = pd.read_csv(Path(splits.validation.candidate_input_root) / "train.csv")
    assert (split_rows["date_time"] == split_rows["date"]).all()
    assert "date_time" not in pd.read_csv(root / "train.csv").columns
    gains = cast("dict[str, float]", result.diagnostics["feature_gain_shares"])
    assert sum(share for name, share in gains.items() if name.startswith("date_time__")) > 0.5
    written = pd.read_csv(tmp_path / "submission.csv")
    assert written["date"].tolist() == held["date"].tolist()
    dated_error = score_predictions(MetricId.MAE, held["temp_max"], written["temp_max"])
    undated_error = score_predictions(
        MetricId.MAE,
        held["temp_max"],
        pd.read_csv(tmp_path / "undated" / "predictions.csv")["temp_max"],
    )
    assert dated_error < 0.75 * undated_error


def _write_forecast(root: Path, weather: pd.DataFrame, later: pd.DataFrame) -> DatasetManifest:
    root.mkdir()
    weather.drop(index=later.index).to_csv(root / "train.csv", index=False)
    later.drop(columns="temp_max").to_csv(root / "test.csv", index=False)
    later[["date"]].assign(temp_max=0.0).to_csv(root / "sample_submission.csv", index=False)
    return discover_dataset(root, metric_id="mae")


def test_rows_to_predict_that_come_later_are_validated_on_the_latest_rows(tmp_path: Path) -> None:
    weather = pd.read_csv(io.StringIO(_SEATTLE_WEATHER))
    # The file lists its days in order; a competition's training table need not.
    shuffled = weather.sample(frac=1.0, random_state=7)
    forecast = tmp_path / "forecast"
    manifest = _write_forecast(forecast, shuffled, shuffled[shuffled["date"] >= "2015-01-01"])
    # Every fourth day is asked for instead: the days to predict lie among the training days.
    interleaved = tmp_path / "interleaved"
    among = _write_forecast(interleaved, weather, weather.iloc[::4])

    splits = materialize_trusted_splits(
        manifest, forecast, tmp_path / "inputs", tmp_path / "labels"
    )
    drawn = materialize_trusted_splits(among, interleaved, tmp_path / "drawn", tmp_path / "drawn-l")

    assert splits.ordered_by == "date_time" and drawn.ordered_by is None
    fitted = pd.read_csv(Path(splits.validation.candidate_input_root) / "train.csv")
    validation = pd.read_csv(splits.validation.trusted_labels_path)
    developed = pd.read_csv(Path(splits.acceptance.candidate_input_root) / "train.csv")
    acceptance = pd.read_csv(splits.acceptance.trusted_labels_path)
    training = pd.read_csv(forecast / "train.csv")
    assert fitted["date"].max() < validation["date"].min()
    assert validation["date"].max() < acceptance["date"].min()
    assert acceptance["date"].max() == training["date"].max()
    assert sorted(developed["date"]) == sorted([*fitted["date"], *validation["date"]])
    assert len(fitted) + len(validation) + len(acceptance) == len(training)
    assert len(validation) == len(acceptance) == round(0.2 * len(training))
    for split in (splits.validation, splits.acceptance):
        assert split.manifest.discovery_notes[-1] == (
            "every prediction row comes after every training row in 'date_time', so each "
            "holdout is the latest rows"
        )
    shuffled_labels = pd.read_csv(drawn.validation.trusted_labels_path)
    shuffled_fit = pd.read_csv(Path(drawn.validation.candidate_input_root) / "train.csv")
    assert shuffled_labels["date"].min() < shuffled_fit["date"].max()


def test_dates_that_name_their_month_are_read_as_dates(tmp_path: Path) -> None:
    prices = pd.read_csv(io.StringIO(_STOCK_PRICES))
    prices.insert(0, "id", range(len(prices)))
    later = prices["date"].str[-4:].astype(int) >= 2008
    root = tmp_path / "prices"
    root.mkdir()
    # The file lists each company's months in order; a competition's table need not.
    prices[~later].sample(frac=1.0, random_state=3).to_csv(root / "train.csv", index=False)
    prices[later].drop(columns="price").to_csv(root / "test.csv", index=False)
    prices.loc[later, ["id"]].assign(price=0.0).to_csv(root / "sample_submission.csv", index=False)
    manifest = discover_dataset(root, metric_id="mae")

    train, predict, categorical = _prepare_lightgbm_features(
        prices.loc[~later, ["symbol", "date"]], prices.loc[later, ["symbol", "date"]]
    )
    splits = materialize_trusted_splits(manifest, root, tmp_path / "inputs", tmp_path / "labels")

    assert categorical == ["symbol"]
    assert list(train.columns) == [
        "symbol",
        "date__elapsed_days",
        "date__year",
        "date__month",
        "date__weekday",
    ]
    # Microsoft's first price is dated ``Jan 1 2000``, a Saturday 10,957 days after 1970.
    assert train.iloc[0].tolist()[1:] == [10957.0, 2000.0, 1.0, 5.0]
    assert predict["date__year"].min() == 2008.0
    assert splits.ordered_by == "date"
    fitted = pd.read_csv(Path(splits.validation.candidate_input_root) / "train.csv")
    validation = pd.read_csv(Path(splits.validation.candidate_input_root) / "predict.csv")
    assert fitted["date"].str[-4:].max() < validation["date"].str[-4:].min()


@pytest.mark.parametrize(("first_year", "ordered"), [(2012, True), (2013, False)])
def test_rows_that_share_a_moment_stay_on_one_side_of_a_time_ordered_split(
    tmp_path: Path, first_year: int, ordered: bool
) -> None:
    weather = pd.read_csv(io.StringIO(_SEATTLE_WEATHER))
    # The same days dated only by the first day of their year: one moment for each year.
    yearly = weather.assign(day=weather["date"].str[:4] + "-01-01")
    yearly = yearly[yearly["day"] >= f"{first_year}-01-01"]
    root = tmp_path / "dataset"
    root.mkdir()
    later = yearly[yearly["day"] == "2015-01-01"]
    yearly.drop(index=later.index).to_csv(root / "train.csv", index=False)
    later.drop(columns="temp_max").to_csv(root / "test.csv", index=False)
    later[["date"]].assign(temp_max=0.0).to_csv(root / "sample_submission.csv", index=False)
    manifest = discover_dataset(root, metric_id="mae")

    splits = materialize_trusted_splits(manifest, root, tmp_path / "inputs", tmp_path / "labels")

    assert manifest.id_columns == ("date",) and "day" in manifest.feature_columns
    fitted = pd.read_csv(Path(splits.validation.candidate_input_root) / "train.csv")
    validation = pd.read_csv(Path(splits.validation.candidate_input_root) / "predict.csv")
    accepted = pd.read_csv(Path(splits.acceptance.candidate_input_root) / "predict.csv")
    if ordered:
        # Three years of training rows: one fitted, one validated, one accepted.
        assert splits.ordered_by == "day"
        assert set(fitted["day"]) == {"2012-01-01"}
        assert set(validation["day"]) == {"2013-01-01"}
        assert set(accepted["day"]) == {"2014-01-01"}
    else:
        # Two years cannot give a fit and two holdouts, so the rows are drawn at random.
        assert splits.ordered_by is None
        assert set(validation["day"]) == {"2013-01-01", "2014-01-01"}


def test_a_class_spelled_none_is_fitted_scored_and_submitted(tmp_path: Path) -> None:
    root = tmp_path / "strikes"
    root.mkdir()
    data = pd.read_csv(io.StringIO(BIRD_STRIKES), dtype=str, keep_default_na=False)
    data.insert(0, "strike_id", [f"strike-{index}" for index in range(len(data))])
    hidden = data.iloc[::5]
    data.drop(index=hidden.index).to_csv(root / "train.csv", index=False)
    hidden.drop(columns="damage").to_csv(root / "test.csv", index=False)
    hidden[["strike_id"]].assign(damage="Minor").to_csv(root / "sample_submission.csv", index=False)

    manifest = discover_dataset(root, metric_id="accuracy")
    split = materialize_trusted_splits(
        manifest, root, tmp_path / "inputs", tmp_path / "trusted"
    ).validation
    spec = build_candidate_spec(
        split,
        candidate_id="none-class",
        engine=CandidateEngine.LIGHTGBM,
        metric_id=MetricId.ACCURACY,
        hyperparameters={"n_estimators": 20},
    )
    result = run_candidate(spec, Path(split.candidate_input_root), tmp_path / "validation")
    evaluation = evaluate_candidate(
        EvaluationRequest(
            candidate_result=result,
            metric_id=MetricId.ACCURACY,
            prediction_root=str(tmp_path / "validation"),
            trusted_labels_path=split.trusted_labels_path,
            id_columns=manifest.id_columns,
            target_columns=manifest.target_columns,
            class_labels=manifest.class_labels,
        )
    )
    final = build_submission_spec(
        manifest,
        candidate_id="none-class-final",
        engine=CandidateEngine.LIGHTGBM,
        metric_id=MetricId.ACCURACY,
        hyperparameters={"n_estimators": 20},
    )
    run_candidate(final, root, tmp_path / "final")
    write_submission(
        tmp_path / "final" / "predictions.csv",
        manifest,
        root,
        tmp_path / "submission.csv",
        metric_id=MetricId.ACCURACY,
    )

    written = pd.read_csv(tmp_path / "submission.csv", dtype=str, keep_default_na=False)
    # Nine strikes in ten did no damage, and the candidate has to be able to say so.
    assert evaluation.score > 0.7
    assert written["strike_id"].tolist() == hidden["strike_id"].tolist()
    assert (written["damage"] == "None").sum() >= 10
    assert (written["damage"] == hidden["damage"].to_numpy()).mean() > 0.7


def test_numbers_written_as_text_train_as_numbers(tmp_path: Path) -> None:
    written = pd.read_csv(io.StringIO(COUNTY_LABOR)).rename(columns={"unemployment_rate": "target"})
    numeric = pd.read_csv(io.StringIO(COUNTY_LABOR), thousands=",").rename(
        columns={"unemployment_rate": "target"}
    )
    features = ["county", "labor_force", "employed"]

    train, predict, categorical = _prepare_lightgbm_features(
        written.loc[:71, features], written.loc[72:, features]
    )
    score, diagnostics, predictions = _score(tmp_path, "written", written, MetricId.MAE, {})
    _, _, expected = _score(tmp_path, "numeric", numeric, MetricId.MAE, {})

    assert written["labor_force"].dtype == object and numeric["labor_force"].dtype == "int64"
    assert categorical == ["county"]
    assert train["labor_force"].tolist()[:2] == [25649.0, 310908.0]
    # Quitman County, Georgia: its figures hold no comma, and are numbers all the same.
    assert (train["labor_force"][14], train["employed"][14]) == (801.0, 742.0)
    assert predict["employed"].tolist()[-1] == 8880.0
    assert diagnostics["categorical_feature_count"] == 1
    # The file's own numbers and the same numbers read from text fit the same model.
    assert predictions["target"].tolist() == expected["target"].tolist()
    assert score < 3.0


def test_numbers_written_with_a_unit_train_as_numbers() -> None:
    # Real observations: six horror films with the rating and running time IMDb lists.
    films = pd.DataFrame(
        {
            "movie_rating": ["NOT RATED", "R", "NOT RATED", "R", "PG-13", "R"],
            "movie_run_time": ["91 min", "82 min", "80 min", "93 min", "90 min", "104 min"],
        }
    )

    train, predict, categorical = _prepare_lightgbm_features(films.iloc[:4], films.iloc[4:])

    assert categorical == ["movie_rating"]
    assert train["movie_run_time"].tolist() == [91.0, 82.0, 80.0, 93.0]
    assert predict["movie_run_time"].tolist() == [90.0, 104.0]


def test_times_of_day_train_as_numbers() -> None:
    # Real observations: six quarter hours of 1 May 2021 at one counting site on
    # the A64, from National Highways' traffic flow reports, and kick-off times
    # of the National Football League's 2000 season.
    counted = pd.DataFrame(
        {
            "Time Period Ending": [
                "00:14:00",
                "00:29:00",
                "08:59:00",
                "12:14:00",
                "17:44:00",
                "23:59:00",
            ],
            "time": ["1:00PM", "1:01PM", "4:05PM", "4:15PM", "8:35PM", "9:00PM"],
        }
    )

    train, predict, categorical = _prepare_lightgbm_features(counted.iloc[:4], counted.iloc[4:])

    assert categorical == []
    assert list(train.columns) == ["Time Period Ending", "time"]
    assert train["Time Period Ending"].tolist() == [840.0, 1740.0, 32340.0, 44040.0]
    assert train["time"].tolist() == [46800.0, 46860.0, 57900.0, 58500.0]
    # The evening comes after the afternoon, which no category could say.
    assert predict["time"].tolist() == [74100.0, 75600.0]


def test_a_date_written_without_separators_becomes_calendar_parts() -> None:
    # Real sale dates: six homes from King County's 2014 to 2015 sales records,
    # which write each date as ISO 8601 allows, without separators and with its time.
    sold = pd.DataFrame(
        {
            "Date": [
                "20140916T000000",
                "20150422T000000",
                "20140508T000000",
                "20140811T000000",
                "20150401T000000",
                "20150319T000000",
            ]
        }
    )

    train, predict, categorical = _prepare_lightgbm_features(sold.iloc[:4], sold.iloc[4:])

    assert categorical == []
    assert list(train.columns) == [
        "Date__elapsed_days",
        "Date__year",
        "Date__month",
        "Date__day",
        "Date__weekday",
    ]
    # 16 September 2014 was a Tuesday, 16,329 days after 1970.
    assert train.iloc[0].tolist() == [16329.0, 2014.0, 9.0, 16.0, 1.0]
    assert predict["Date__month"].tolist() == [4.0, 3.0]


def test_dates_with_a_counted_day_or_a_two_digit_year_become_calendar_parts() -> None:
    # Real values: the days six coffees were graded, from the Coffee Quality
    # Institute's reviews, and the days six horror films were released, from IMDb.
    coffees = pd.DataFrame(
        {
            "grading_date": [
                "April 4th, 2015",
                "May 31st, 2010",
                "March 26th, 2015",
                "September 3rd, 2013",
                "September 17th, 2012",
                "September 2nd, 2010",
            ],
            "release_date": [
                "26-Oct-12",
                "13-Jan-17",
                "21-Oct-17",
                "23-Apr-13",
                "10-Apr-15",
                "2017",
            ],
        }
    )

    train, predict, categorical = _prepare_lightgbm_features(coffees.iloc[:4], coffees.iloc[4:])

    assert categorical == []
    assert list(train.columns) == [
        f"{name}__{part}"
        for name in ("grading_date", "release_date")
        for part in ("elapsed_days", "year", "month", "day", "weekday")
    ]
    # 4 April 2015 was a Saturday, 16,529 days after 1970, and 26 October 2012 a Friday.
    assert train.iloc[0].tolist() == [
        16529.0,
        2015.0,
        4.0,
        4.0,
        5.0,
        15639.0,
        2012.0,
        10.0,
        26.0,
        4.0,
    ]
    assert predict["grading_date__day"].tolist() == [17.0, 2.0]
    # A film dated by its year alone is placed on the year's first day.
    assert predict.iloc[1, 5:].tolist() == [17167.0, 2017.0, 1.0, 1.0, 6.0]


def _write_countries(root: Path, table: pd.DataFrame, asked: pd.Series) -> DatasetManifest:
    root.mkdir()
    table[~asked].to_csv(root / "train.csv", index=False)
    table[asked].drop(columns="life_expect").to_csv(root / "test.csv", index=False)
    table.loc[asked, ["id"]].assign(life_expect=0.0).to_csv(
        root / "sample_submission.csv", index=False
    )
    return discover_dataset(root, metric_id="rmse")


def test_groups_the_training_rows_hold_none_of_are_validated_on_whole_groups(
    tmp_path: Path,
) -> None:
    table = pd.read_csv(io.StringIO(_LIFE_EXPECTANCY))
    table.insert(0, "id", range(len(table)))
    unseen = table["country"].isin(["Cuba", "Iran", "Peru", "Spain"])
    apart = tmp_path / "apart"
    manifest = _write_countries(apart, table, unseen)
    # The latest year of every country is asked for instead: each is also trained on.
    shared = tmp_path / "shared"
    among = _write_countries(shared, table, table["year"] == 2005)

    splits = materialize_trusted_splits(manifest, apart, tmp_path / "inputs", tmp_path / "labels")
    drawn = materialize_trusted_splits(among, shared, tmp_path / "drawn", tmp_path / "drawn-l")

    assert splits.grouped_by == "country" and splits.ordered_by is None
    assert drawn.grouped_by is None
    fitted = pd.read_csv(Path(splits.validation.candidate_input_root) / "train.csv")
    validation = pd.read_csv(Path(splits.validation.candidate_input_root) / "predict.csv")
    developed = pd.read_csv(Path(splits.acceptance.candidate_input_root) / "train.csv")
    acceptance = pd.read_csv(Path(splits.acceptance.candidate_input_root) / "predict.csv")
    held = [set(validation["country"]), set(acceptance["country"])]
    assert not held[0] & held[1] and not (held[0] | held[1]) & set(fitted["country"])
    assert set(developed["country"]) == set(fitted["country"]) | held[0]
    # Twelve countries of six rows are trained on; a holdout of a fifth is three of them.
    assert [len(countries) for countries in held] == [3, 3]
    assert len(fitted) + len(validation) + len(acceptance) == 72
    for split in (splits.validation, splits.acceptance):
        assert split.manifest.discovery_notes[-1] == (
            "no prediction row shares a value of 'country' with a training row, so each "
            "holdout is whole groups of it"
        )
    shuffled = pd.read_csv(Path(drawn.validation.candidate_input_root) / "predict.csv")
    shuffled_fit = pd.read_csv(Path(drawn.validation.candidate_input_root) / "train.csv")
    assert set(shuffled["country"]) <= set(shuffled_fit["country"])
    (hint,) = _order_hints(splits)
    assert "'country'" in hint and "groups it was not fitted on" in hint
    assert _order_hints(drawn) == ()


def test_groups_are_compared_as_text_and_as_whole_numbers() -> None:
    table = pd.read_csv(io.StringIO(_LIFE_EXPECTANCY))
    years = table["year"]
    # A column of whole numbers that lacks a value is read as floating point.
    lacking = years.astype("float64").mask(years.index == 0)

    assert sorted(_group_keys(years)) == ["1955", "1965", "1975", "1985", "1995", "2005"]
    assert sorted(_group_keys(lacking)) == sorted(_group_keys(years))
    assert len(_group_keys(table["country"])) == 16
    # A number with a fraction measures something, and a truth value names no group.
    assert _group_keys(table["fertility"]) is None
    assert _group_keys(table["year"] > 1980) is None
