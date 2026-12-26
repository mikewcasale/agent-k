"""Real-data and explicit contract tests for vision and text candidates.

(c) Mike Casale 2025.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import csv
import hashlib
import inspect
import json
import os
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.stats
from PIL import Image
from sklearn.datasets import load_digits, load_wine

from agent_k.datasets import DatasetManifest, ProblemType, discover_dataset
from agent_k.evaluator import (
    CandidateEngine,
    EvaluationRequest,
    build_candidate_spec,
    build_submission_spec,
    check_submission_template,
    evaluate_candidate,
    learning_rate_factor,
    materialize_trusted_splits,
    write_submission,
)
from agent_k.hints import profile_training_data
from agent_k.metrics import MetricId, score_predictions
from agent_k.mission import (
    _archive_paths,
    _extract_checkpoint,
    text_challenger_parameters,
    vision_challenger_parameters,
)
from agent_k.text import (
    batches_by_length,
    describe_hyperparameters as describe_text_hyperparameters,
    run_candidate as run_text_candidate,
)
from agent_k.vision import (
    describe_hyperparameters as describe_vision_hyperparameters,
    run_candidate as run_vision_candidate,
)

__all__ = ()

_GLUE_SHA256 = {
    "SST-2/train.tsv": "48eac26399f8456935f81dd9e3a745c1430adb6c62e233ccfe22db4a0d15d1d1",
    "SST-2/dev.tsv": "54a9c12c77e402fc14d6a66a506f24d999f596b0176eb777c972cccc2f9cc4b0",
    "STS-B/train.tsv": "41c4d978b6162abdcada7e49a982211954cca5459c228db478af333124b257a2",
    "STS-B/dev.tsv": "fe7dc0632a5033562f3cadff991f6e8d9b9b6311861660e78c3c82eb7db67f59",
}
_TRANSFORMER_REPOSITORY = "google/bert_uncased_L-2_H-128_A-2"
_TRANSFORMER_REVISION = "30b0a37ccaaa32f332884b96992754e246e48c5f"
_TRANSFORMER_SHA256 = {
    "README.md": "d13a54d652a2a54fbbc50e063b465fb273295870867821e1b06baba1d49d68a9",
    "config.json": "508e1f01aae55d73355cbdd82609be2f43ba5a0d3428837adbe56cf8391f8b39",
    "model.safetensors": "7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}


def _write_image_data(root: Path, *, metric_id: str) -> DatasetManifest:
    root.mkdir()
    train_image_root = root / "train_images"
    predict_image_root = root / "test_images"
    train_image_root.mkdir()
    predict_image_root.mkdir()
    digits = load_digits()
    rows: list[dict[str, object]] = []
    for index, (pixels, target) in enumerate(zip(digits.images[:70], digits.target[:70])):
        relative = f"digit-{index}.png"
        image = Image.fromarray(np.asarray(pixels / 16.0 * 255.0, dtype=np.uint8))
        image_root = train_image_root if index < 50 else predict_image_root
        image.save(image_root / relative)
        rows.append({"row_id": f"digit-{index}", "image": relative, "target": int(target)})
    frame = pd.DataFrame(rows)
    frame.iloc[:50].to_csv(root / "train.csv", index=False)
    frame.iloc[50:].drop(columns="target").to_csv(root / "test.csv", index=False)
    frame.iloc[50:][["row_id", "target"]].to_csv(
        root / "sample_submission.csv",
        index=False,
    )
    return discover_dataset(root, metric_id=metric_id)


def _write_identified_images(
    root: Path,
    *,
    prediction_table: bool,
    suffix_in_identifier: bool,
    training_table: str = "train.csv",
    training_directory: str = "train",
    suffix: str = ".png",
    identifier: str = "id",
    target: str = "label",
    rows: int = 100,
) -> pd.DataFrame:
    """Write real digit images the way image competitions lay them out.

    Each image is named after its row's identifier, no column lists the image
    files, and the prediction rows may be listed only in the sample submission.

    Returns:
        The prediction rows with their true digits.
    """
    (root / training_directory).mkdir(parents=True)
    (root / "test").mkdir()
    digits = load_digits()
    training_rows = rows * 7 // 10
    records: list[dict[str, object]] = []
    for index, (pixels, digit) in enumerate(zip(digits.images[:rows], digits.target[:rows])):
        stem = f"{index:05d}"
        directory = training_directory if index < training_rows else "test"
        image = Image.fromarray(np.asarray(pixels / 16.0 * 255.0, dtype=np.uint8))
        image.save(root / directory / f"{stem}{suffix}")
        name = stem + suffix if suffix_in_identifier else stem
        records.append({identifier: name, target: int(digit)})
    frame = pd.DataFrame(records)
    frame.iloc[:training_rows].to_csv(root / training_table, index=False)
    held = frame.iloc[training_rows:]
    if prediction_table:
        held[[identifier]].to_csv(root / "test.csv", index=False)
    held.assign(**{target: 0}).to_csv(root / "sample_submission.csv", index=False)
    return held


def _write_text_data(
    root: Path,
    train_text: pd.Series,
    train_target: pd.Series,
    predict_text: pd.Series,
    predict_target: pd.Series,
    *,
    metric_id: str,
) -> DatasetManifest:
    root.mkdir()
    train = pd.DataFrame(
        {
            "row_id": [f"train-{index}" for index in range(len(train_text))],
            "text": train_text.reset_index(drop=True),
            "target": train_target.reset_index(drop=True),
        }
    )
    predict = pd.DataFrame(
        {
            "row_id": [f"dev-{index}" for index in range(len(predict_text))],
            "text": predict_text.reset_index(drop=True),
            "target": predict_target.reset_index(drop=True),
        }
    )
    train.to_csv(root / "train.csv", index=False)
    predict.drop(columns="target").to_csv(root / "test.csv", index=False)
    predict[["row_id", "target"]].to_csv(
        root / "sample_submission.csv",
        index=False,
    )
    return discover_dataset(root, metric_id=metric_id)


def _glue_root() -> Path:
    value = os.environ.get("AGENT_K_GLUE_FIXTURES")
    if value is None:
        pytest.skip("set AGENT_K_GLUE_FIXTURES to extracted official GLUE data")
    root = Path(value)
    for relative, expected in _GLUE_SHA256.items():
        path = root / relative
        if not path.is_file():
            pytest.fail(f"official GLUE fixture is missing {relative}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            pytest.fail(f"official GLUE fixture checksum differs for {relative}")
    return root


def _sst2_manifest(
    root: Path,
    fixture_root: Path,
    *,
    training_rows: int = 5_000,
    development_rows: int | None = None,
) -> DatasetManifest:
    training = pd.read_csv(fixture_root / "SST-2/train.tsv", sep="\t").iloc[:training_rows]
    development = pd.read_csv(fixture_root / "SST-2/dev.tsv", sep="\t").iloc[:development_rows]
    return _write_text_data(
        root,
        training["sentence"],
        training["label"],
        development["sentence"],
        development["label"],
        metric_id=MetricId.ACCURACY.value,
    )


def _stsb_manifest(root: Path, fixture_root: Path) -> DatasetManifest:
    training = pd.read_csv(
        fixture_root / "STS-B/train.tsv",
        sep="\t",
        quoting=csv.QUOTE_NONE,
    )
    development = pd.read_csv(
        fixture_root / "STS-B/dev.tsv",
        sep="\t",
        quoting=csv.QUOTE_NONE,
    )
    train_text = training["sentence1"] + " [SEP] " + training["sentence2"]
    development_text = development["sentence1"] + " [SEP] " + development["sentence2"]
    return _write_text_data(
        root,
        train_text,
        training["score"],
        development_text,
        development["score"],
        metric_id=MetricId.RMSE.value,
    )


def test_resnet18_executes_real_digit_classification(tmp_path: Path) -> None:
    input_root = tmp_path / "digit-classification"
    manifest = _write_image_data(input_root, metric_id=MetricId.ACCURACY.value)
    spec = build_submission_spec(
        manifest,
        candidate_id="resnet-digit-classification",
        engine=CandidateEngine.RESNET18,
        metric_id=MetricId.ACCURACY,
        hyperparameters={
            "batch_size": 10,
            "device_policy": "cpu",
            "epochs": 1,
            "freeze_backbone": True,
            "image_size": 32,
        },
    )

    result = run_vision_candidate(spec, input_root, tmp_path / "out-digit-classification")

    assert manifest.problem_type is ProblemType.VISION_CLASSIFICATION
    assert manifest.train_image_root == "train_images"
    assert manifest.predict_image_root == "test_images"
    assert result.row_count == 20


def test_resnet18_regression_output_contract(tmp_path: Path) -> None:
    """Cover continuous-output mechanics only; the MOS fixture gate is authoritative."""
    input_root = tmp_path / "regression-contract"
    manifest = _write_image_data(input_root, metric_id=MetricId.RMSE.value)
    spec = build_submission_spec(
        manifest,
        candidate_id="resnet-regression-contract",
        engine=CandidateEngine.RESNET18,
        metric_id=MetricId.RMSE,
        hyperparameters={
            "batch_size": 10,
            "device_policy": "cpu",
            "epochs": 2,
            "freeze_backbone": True,
            "image_size": 32,
        },
    )

    result = run_vision_candidate(spec, input_root, tmp_path / "out-regression-contract")

    assert manifest.problem_type is ProblemType.VISION_REGRESSION
    assert result.row_count == 20
    assert result.diagnostics["batch_norm_calibrated"] is True
    assert result.diagnostics["batch_norm_calibration_batches"] == 5


def test_resnet18_executes_real_mos_regression_when_fixture_is_available(
    tmp_path: Path,
) -> None:
    fixture_value = os.environ.get("AGENT_K_IMAGE_REGRESSION_FIXTURE")
    if fixture_value is None:
        pytest.skip("set AGENT_K_IMAGE_REGRESSION_FIXTURE to a verified MOS corpus subset")
    input_root = Path(fixture_value)
    provenance_path = input_root / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    assert provenance["task"] == "image_regression"
    assert provenance["dataset"]
    assert provenance["dataset_doi"]
    assert provenance["dataset_version"]
    assert provenance["source_url"].startswith("https://")
    assert provenance["license"]
    assert provenance["label_provenance"]
    for relative, expected in provenance["files"].items():
        assert hashlib.sha256((input_root / relative).read_bytes()).hexdigest() == expected
    manifest = discover_dataset(input_root, metric_id=MetricId.RMSE.value)
    train = pd.read_csv(input_root / manifest.train.path)
    predict = pd.read_csv(input_root / manifest.predict.path)
    assert manifest.image_column is not None
    referenced = {
        str(Path(manifest.train_image_root or "") / value)
        for value in train[manifest.image_column].astype(str)
    } | {
        str(Path(manifest.predict_image_root or "") / value)
        for value in predict[manifest.image_column].astype(str)
    }
    assert referenced <= set(provenance["files"])
    candidate_root = tmp_path / "candidate-real-mos"
    candidate_root.mkdir()
    shutil.copy2(input_root / manifest.train.path, candidate_root / manifest.train.path)
    shutil.copy2(input_root / manifest.predict.path, candidate_root / manifest.predict.path)
    assert manifest.train_image_root is not None
    assert manifest.predict_image_root is not None
    shutil.copytree(
        input_root / manifest.train_image_root,
        candidate_root / manifest.train_image_root,
    )
    shutil.copytree(
        input_root / manifest.predict_image_root,
        candidate_root / manifest.predict_image_root,
    )
    assert not (candidate_root / "sample_submission.csv").exists()
    assert not (candidate_root / "source").exists()
    spec = build_submission_spec(
        manifest,
        candidate_id="resnet-real-mos",
        engine=CandidateEngine.RESNET18,
        metric_id=MetricId.RMSE,
        hyperparameters={
            "batch_size": 16,
            "device_policy": "cpu",
            "epochs": 1,
            "image_size": 64,
        },
    )

    output_root = tmp_path / "out-real-mos"
    result = run_vision_candidate(spec, candidate_root, output_root)
    evaluation = evaluate_candidate(
        EvaluationRequest(
            candidate_result=result,
            metric_id=MetricId.RMSE,
            prediction_root=str(output_root),
            trusted_labels_path=str(input_root / "sample_submission.csv"),
            id_columns=manifest.id_columns,
            target_columns=manifest.target_columns,
        )
    )

    assert manifest.problem_type is ProblemType.VISION_REGRESSION
    assert result.row_count == manifest.predict.row_count
    assert evaluation.row_count == manifest.predict.row_count
    assert np.isfinite(evaluation.score)


def test_tfidf_executes_real_sst2_classification(tmp_path: Path) -> None:
    input_root = tmp_path / "sst2"
    manifest = _sst2_manifest(input_root, _glue_root())
    spec = build_submission_spec(
        manifest,
        candidate_id="tfidf-sst2",
        engine=CandidateEngine.TFIDF_LINEAR,
        metric_id=MetricId.ACCURACY,
        hyperparameters={"min_df": 2, "max_features": 20_000},
    )

    result = run_text_candidate(spec, input_root, tmp_path / "out-sst2")

    assert manifest.problem_type is ProblemType.TEXT_CLASSIFICATION
    assert result.row_count == 872


def test_tfidf_executes_real_stsb_regression(tmp_path: Path) -> None:
    input_root = tmp_path / "stsb"
    manifest = _stsb_manifest(input_root, _glue_root())
    spec = build_submission_spec(
        manifest,
        candidate_id="tfidf-stsb",
        engine=CandidateEngine.TFIDF_LINEAR,
        metric_id=MetricId.RMSE,
        hyperparameters={"min_df": 2, "max_features": 20_000},
    )

    result = run_text_candidate(spec, input_root, tmp_path / "out-stsb")

    assert manifest.problem_type is ProblemType.TEXT_REGRESSION
    assert result.row_count == 1_500


def test_transformer_executes_offline_when_assets_are_available(tmp_path: Path) -> None:
    asset_source = os.environ.get("AGENT_K_TRANSFORMER_ASSETS")
    if asset_source is None:
        pytest.skip("set AGENT_K_TRANSFORMER_ASSETS to a local sequence model")
    asset_root = Path(asset_source)
    provenance = json.loads((asset_root / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["repository"] == _TRANSFORMER_REPOSITORY
    assert provenance["revision"] == _TRANSFORMER_REVISION
    assert provenance["files"] == _TRANSFORMER_SHA256
    for relative, expected in _TRANSFORMER_SHA256.items():
        actual = hashlib.sha256((asset_root / relative).read_bytes()).hexdigest()
        assert actual == expected
    input_root = tmp_path / "transformer"
    manifest = _sst2_manifest(
        input_root,
        _glue_root(),
        training_rows=512,
        development_rows=128,
    )
    shutil.copytree(asset_root, input_root / "assets" / "transformer")
    spec = build_submission_spec(
        manifest,
        candidate_id="offline-transformer",
        engine=CandidateEngine.TRANSFORMER,
        metric_id=MetricId.ACCURACY,
        hyperparameters={
            "batch_size": 16,
            "device_policy": "cpu",
            "epochs": 1,
            "max_length": 64,
        },
        offline_assets={"transformer_model": "assets/transformer"},
    )

    result = run_text_candidate(spec, input_root, tmp_path / "out-transformer")

    assert result.row_count == 128


def test_length_batches_hold_every_row_once_beside_texts_of_similar_length() -> None:
    lengths = [len(line.split()) for line in load_wine().DESCR.splitlines()]

    batches = batches_by_length(lengths, 8)

    table_order = [lengths[start : start + 8] for start in range(0, len(lengths), 8)]
    grouped = [[lengths[row] for row in batch] for batch in batches]
    assert sorted(row for batch in batches for row in batch) == list(range(len(lengths)))
    assert all(len(batch) == 8 for batch in batches[:-1])
    assert max(grouped[0]) == max(lengths)
    # Padding is the gap between each text and the longest text in its batch.
    assert sum(max(batch) * len(batch) for batch in grouped) < 0.6 * sum(
        max(batch) * len(batch) for batch in table_order
    )


def test_resnet18_rejects_a_hyperparameter_its_configuration_does_not_declare(
    tmp_path: Path,
) -> None:
    input_root = tmp_path / "digit-unknown"
    manifest = _write_image_data(input_root, metric_id=MetricId.ACCURACY.value)
    spec = build_submission_spec(
        manifest,
        candidate_id="resnet-unknown",
        engine=CandidateEngine.RESNET18,
        metric_id=MetricId.ACCURACY,
        hyperparameters={"epochs": 1, "momentum": 0.9},
    )

    with pytest.raises(ValueError, match=r"unsupported ResNet18 hyperparameters: \['momentum'\]"):
        run_vision_candidate(spec, input_root, tmp_path / "out-unknown")


def test_learning_rate_rises_over_warmup_then_holds_or_falls_to_the_last_step() -> None:
    linear = [
        learning_rate_factor(step, 20, schedule="linear", warmup_fraction=0.2) for step in range(20)
    ]
    constant = [
        learning_rate_factor(step, 20, schedule="constant", warmup_fraction=0.2)
        for step in range(20)
    ]

    assert linear[:5] == pytest.approx([0.2, 0.4, 0.6, 0.8, 1.0])
    assert linear[5:] == sorted(linear[5:], reverse=True)
    assert linear[-1] == pytest.approx(1 / 16)
    assert constant[:4] == linear[:4]
    assert constant[4:] == [1.0] * 16
    assert learning_rate_factor(0, 20, schedule="constant", warmup_fraction=0.0) == 1.0


def test_cosine_learning_rate_falls_slowly_at_first_and_at_the_end() -> None:
    cosine = [
        learning_rate_factor(step, 20, schedule="cosine", warmup_fraction=0.2) for step in range(20)
    ]
    linear = [
        learning_rate_factor(step, 20, schedule="linear", warmup_fraction=0.2) for step in range(20)
    ]

    assert cosine[:5] == pytest.approx([0.2, 0.4, 0.6, 0.8, 1.0])
    assert cosine[5:] == sorted(cosine[5:], reverse=True)
    assert cosine[12] == pytest.approx(0.5)
    # Above the straight line in the first half of the fall, below it in the second.
    assert all(high > low for high, low in zip(cosine[5:12], linear[5:12]))
    assert all(0.0 < low < high for low, high in zip(cosine[13:], linear[13:]))


def test_resnet18_trains_real_digits_on_a_schedule_with_cropping_and_smoothing(
    tmp_path: Path,
) -> None:
    input_root = tmp_path / "digit-scheduled"
    manifest = _write_image_data(input_root, metric_id=MetricId.LOG_LOSS.value)
    settings = {
        "batch_size": 10,
        "device_policy": "cpu",
        "epochs": 2,
        "image_size": 32,
        "augmentation": "crop_flip",
        "label_smoothing": 0.1,
        "learning_rate_schedule": "cosine",
        "warmup_fraction": 0.1,
    }

    def run(name: str, **extra: object) -> tuple[pd.DataFrame, dict[str, object]]:
        spec = build_submission_spec(
            manifest,
            candidate_id=name,
            engine=CandidateEngine.RESNET18,
            metric_id=MetricId.LOG_LOSS,
            hyperparameters={**settings, **extra},
        )
        result = run_vision_candidate(spec, input_root, tmp_path / name)
        frame = pd.read_csv(tmp_path / name / "predictions.csv").set_index("row_id")
        return frame, dict(result.diagnostics)

    plain, diagnostics = run("scheduled")
    repeated, _ = run("scheduled-again")
    mirrored, mirrored_diagnostics = run("scheduled-mirrored", test_time_flip=True)

    assert diagnostics["augmentation"] == "crop_flip"
    assert diagnostics["learning_rate_schedule"] == "cosine"
    # Batch statistics are measured on every training image, unaugmented.
    assert diagnostics["batch_norm_calibration_batches"] == 5
    assert mirrored_diagnostics["test_time_flip"] is True
    # Random crops and flips are drawn from the candidate's seed.
    assert np.allclose(plain.to_numpy(), repeated.to_numpy())
    assert not np.allclose(plain.to_numpy(), mirrored.to_numpy())
    for frame in (plain, mirrored):
        assert frame.shape == (20, len(manifest.class_labels))
        assert np.allclose(frame.sum(axis=1), 1.0)


def test_resnet18_refuses_label_smoothing_for_a_regression_target(tmp_path: Path) -> None:
    input_root = tmp_path / "digit-smoothed-regression"
    manifest = _write_image_data(input_root, metric_id=MetricId.RMSE.value)
    spec = build_submission_spec(
        manifest,
        candidate_id="resnet-smoothed-regression",
        engine=CandidateEngine.RESNET18,
        metric_id=MetricId.RMSE,
        hyperparameters={"epochs": 1, "image_size": 32, "label_smoothing": 0.1},
    )

    with pytest.raises(ValueError, match="label_smoothing applies to classification only"):
        run_vision_candidate(spec, input_root, tmp_path / "out-smoothed-regression")


def test_vision_challenger_smooths_labels_only_for_a_class_target() -> None:
    scheduled = {"learning_rate_schedule": "cosine", "warmup_fraction": 0.1}

    assert vision_challenger_parameters(("0", "1", "2")) == {**scheduled, "label_smoothing": 0.1}
    assert vision_challenger_parameters(()) == scheduled


def test_vision_profile_names_resnet18_controls_and_counts_real_digit_images(
    tmp_path: Path,
) -> None:
    input_root = tmp_path / "digit-profile"
    manifest = _write_image_data(input_root, metric_id=MetricId.ACCURACY.value)
    table = pd.read_csv(input_root / "train.csv")
    smallest = int(table["target"].value_counts().min())

    classes = profile_training_data(
        table, target_columns=("target",), classification=True, image_column="image"
    )
    values = profile_training_data(table, target_columns=("target",), image_column="image")

    schedule, smoothing, cropping = classes.recommendations
    assert manifest.image_column == "image"
    assert "lists 50 images" in schedule and "learning_rate_schedule='cosine'" in schedule
    assert "label_smoothing" in smoothing
    assert f"smallest class has about {smallest} training images" in cropping
    assert "augmentation='crop'" in cropping and "mirrored image keeps its label" in cropping
    assert classes.targets[0].class_count == 10
    # A regression target takes no label smoothing, and nothing names a LightGBM control.
    assert [hint.split(".")[0] for hint in values.recommendations] == [
        "The training table lists 50 images",
        "There are about 50 training images",
    ]
    assert not any("LightGBM" in hint or "categorical" in hint for hint in classes.recommendations)
    with pytest.raises(ValueError, match="lacks the image column: picture"):
        profile_training_data(table, image_column="picture")


def test_resnet18_contract_describes_every_accepted_hyperparameter() -> None:
    contract = describe_vision_hyperparameters()

    for name in (
        "augmentation",
        "label_smoothing",
        "learning_rate_schedule",
        "test_time_flip",
        "warmup_fraction",
        "epochs",
    ):
        assert f'"{name}"' in contract
    assert '"cosine"' in contract


def _documentation(*libraries: object) -> pd.DataFrame:
    """Return real text: the summary line of each public callable a library documents.

    Each row names the callable, the library that documents it, and the first
    paragraph of its documentation as the installed library ships it.
    """
    rows: list[dict[str, str]] = []
    for library in libraries:
        label = str(getattr(library, "__name__", "")).split(".")[0]
        for member in sorted(dir(library)):
            documented = getattr(library, member)
            if member.startswith("_") or not callable(documented):
                continue
            summary = " ".join((inspect.getdoc(documented) or "").split("\n\n")[0].split())
            if len(summary) >= 20:
                rows.append({"name": f"{label}.{member}", "library": label, "summary": summary})
    table = pd.DataFrame(rows).drop_duplicates("summary")
    return table.sample(frac=1.0, random_state=0).reset_index(drop=True)


def _write_documentation(root: Path, table: pd.DataFrame, metric: MetricId) -> DatasetManifest:
    root.mkdir()
    cut = int(len(table) * 0.75)
    table.iloc[:cut].to_csv(root / "train.csv", index=False)
    table.iloc[cut:].drop(columns="library").to_csv(root / "test.csv", index=False)
    table.iloc[cut:][["name", "library"]].to_csv(root / "sample_submission.csv", index=False)
    return discover_dataset(root, metric_id=metric.value)


def _documentation_score(
    root: Path,
    manifest: DatasetManifest,
    table: pd.DataFrame,
    metric: MetricId,
    hyperparameters: dict[str, object],
) -> tuple[float, dict[str, object]]:
    """Fit the TF-IDF candidate and score its predictions for the held-out summaries."""
    name = "-".join(f"{key}-{value}" for key, value in hyperparameters.items()) or "default"
    spec = build_submission_spec(
        manifest,
        candidate_id=name,
        engine=CandidateEngine.TFIDF_LINEAR,
        metric_id=metric,
        hyperparameters=json.loads(json.dumps(hyperparameters)),
    )
    output = root.parent / f"out-{name}"
    result = run_text_candidate(spec, root, output)
    predicted = pd.read_csv(output / "predictions.csv").set_index("name")["library"]
    held = table.iloc[int(len(table) * 0.75) :].set_index("name")["library"]
    score = score_predictions(
        metric,
        held.to_numpy(),
        predicted.loc[held.index].to_numpy(),
        class_labels=manifest.class_labels,
    )
    return score, dict(result.diagnostics)


def test_character_ngrams_are_weighed_beside_words_on_real_documentation(tmp_path: Path) -> None:
    table = _documentation(np, pd, scipy.stats)
    root = tmp_path / "documentation"
    manifest = _write_documentation(root, table, MetricId.ACCURACY)

    words, word_evidence = _documentation_score(root, manifest, table, MetricId.ACCURACY, {})
    both, evidence = _documentation_score(
        root, manifest, table, MetricId.ACCURACY, {"char_ngram_max": 5}
    )

    assert manifest.problem_type is ProblemType.TEXT_CLASSIFICATION
    assert manifest.text_column == "summary" and len(manifest.class_labels) == 3
    assert "character_vocabulary_size" not in word_evidence
    assert evidence["vocabulary_size"] == word_evidence["vocabulary_size"]
    assert int(str(evidence["character_vocabulary_size"])) > int(str(evidence["vocabulary_size"]))
    # Three libraries of unequal size: the largest holds about half of the summaries.
    assert words > 0.75 and both >= words


def test_a_tuned_cutoff_raises_f1_for_a_rare_class_of_real_documentation(tmp_path: Path) -> None:
    table = _documentation(np, pd)
    root = tmp_path / "documentation"
    manifest = _write_documentation(root, table, MetricId.F1)

    half, untuned = _documentation_score(root, manifest, table, MetricId.F1, {})
    tuned, evidence = _documentation_score(
        root, manifest, table, MetricId.F1, {"decision_threshold": "tuned"}
    )

    assert manifest.class_labels == ("numpy", "pandas")
    assert (table["library"] == "pandas").mean() < 0.25
    assert untuned["decision_threshold"] is None
    assert 0.05 < float(str(evidence["decision_threshold"])) < 0.5
    assert tuned > half + 0.05


def test_a_tuned_cutoff_is_refused_where_no_single_cutoff_decides(tmp_path: Path) -> None:
    table = _documentation(np, pd, scipy.stats)
    root = tmp_path / "documentation"
    manifest = _write_documentation(root, table, MetricId.ACCURACY)

    with pytest.raises(ValueError, match="decision_threshold='tuned' requires two classes"):
        _documentation_score(
            root, manifest, table, MetricId.ACCURACY, {"decision_threshold": "tuned"}
        )


def test_every_text_column_is_read_as_one_document_when_configured(tmp_path: Path) -> None:
    table = _documentation(np, pd, scipy.stats)
    # The callable's own name is a second, shorter text column beside its summary.
    table.insert(1, "member", table["name"].str.split(".").str[1].str.replace("_", " "))
    root = tmp_path / "documentation"
    manifest = _write_documentation(root, table, MetricId.ACCURACY)

    _, primary = _documentation_score(root, manifest, table, MetricId.ACCURACY, {})
    _, every = _documentation_score(
        root, manifest, table, MetricId.ACCURACY, {"text_columns": "all"}
    )

    assert manifest.text_column == "summary" and "member" in manifest.feature_columns
    assert (primary["text_columns_read"], every["text_columns_read"]) == (1, 2)
    assert int(str(every["vocabulary_size"])) > int(str(primary["vocabulary_size"]))


def test_tfidf_contract_describes_every_accepted_hyperparameter() -> None:
    contract = describe_text_hyperparameters(CandidateEngine.TFIDF_LINEAR)

    for name in ("char_ngram_max", "decision_threshold", "folds", "text_columns", "ngram_max"):
        assert f'"{name}"' in contract


def test_character_challenger_beats_the_plain_text_baseline_on_real_documentation(
    tmp_path: Path,
) -> None:
    table = _documentation(np, pd)
    root = tmp_path / "documentation"
    manifest = _write_documentation(root, table, MetricId.F1)
    settings = text_challenger_parameters(MetricId.F1, manifest.class_labels)

    plain, _ = _documentation_score(root, manifest, table, MetricId.F1, {})
    challenger, evidence = _documentation_score(root, manifest, table, MetricId.F1, dict(settings))

    assert settings == {"char_ngram_max": 5, "decision_threshold": "tuned"}
    assert evidence["decision_threshold"] is not None
    assert challenger > plain + 0.05


def test_text_profile_matches_guidance_to_measured_lengths_columns_and_classes() -> None:
    table = _documentation(np, pd)
    table.insert(1, "member", table["name"].str.split(".").str[1])
    described = {
        "target_columns": ("library",),
        "feature_columns": ("member", "summary"),
        "classification": True,
        "text_column": "summary",
    }

    scored_on_labels = profile_training_data(table, metric_id="f1", **described)
    scored_on_ranking = profile_training_data(table, metric_id="auc", **described)
    words = table["summary"].str.split().str.len()

    lengths, columns, balance, cutoff = scored_on_labels.recommendations
    assert f"median of {int(words.median())} words" in lengths and "char_ngram_max" in lengths
    assert "'member'" in columns and "text_columns='all'" in columns
    assert "class_weight='balanced'" in balance and "decision_threshold='tuned'" in cutoff
    assert scored_on_labels.targets[0].class_count == 2
    # A ranking metric has no cutoff to tune, and nothing here names a LightGBM control.
    assert scored_on_ranking.recommendations == (lengths, columns, balance)
    assert not any("LightGBM" in hint for hint in scored_on_labels.recommendations)
    with pytest.raises(ValueError, match="lacks the text column: body"):
        profile_training_data(table, text_column="body")


def test_tfidf_fits_and_scores_several_yes_no_targets_on_real_documentation(
    tmp_path: Path,
) -> None:
    table = _documentation(np, pd, scipy.stats)
    targets = [f"documents_{library}" for library in ("numpy", "pandas", "scipy")]
    for target in targets:
        table[target] = (table["library"] == target.removeprefix("documents_")).astype(int)
    table = table.drop(columns="library")
    root = tmp_path / "documentation"
    root.mkdir()
    cut = int(len(table) * 0.75)
    table.iloc[:cut].to_csv(root / "train.csv", index=False)
    table.iloc[cut:].drop(columns=targets).to_csv(root / "test.csv", index=False)
    table.iloc[cut:][["name", *targets]].to_csv(root / "sample_submission.csv", index=False)
    manifest = discover_dataset(root, metric_id="auc")
    check_submission_template(manifest, metric_id=MetricId.AUC)
    spec = build_submission_spec(
        manifest,
        candidate_id="several",
        engine=CandidateEngine.TFIDF_LINEAR,
        metric_id=MetricId.AUC,
        hyperparameters={"char_ngram_max": 5},
    )

    result = run_text_candidate(spec, root, tmp_path / "output")

    predicted = pd.read_csv(tmp_path / "output" / "predictions.csv").set_index("name")
    held = table.iloc[cut:].set_index("name")
    score = score_predictions(
        MetricId.AUC,
        held[targets].to_numpy(),
        predicted.loc[held.index].to_numpy(),
        class_labels=manifest.class_labels,
    )
    assert manifest.problem_type is ProblemType.TEXT_CLASSIFICATION
    assert manifest.target_columns == tuple(targets) and manifest.class_labels == ("0", "1")
    assert result.prediction_columns == tuple(f"{target}__probability" for target in targets)
    assert score > 0.9

    # The transformer reads one target.
    with pytest.raises(ValueError, match="exactly one target"):
        run_text_candidate(
            spec.model_copy(update={"engine": CandidateEngine.TRANSFORMER, "hyperparameters": {}}),
            root,
            tmp_path / "transformer-output",
        )


def test_images_named_by_the_identifier_are_scored_and_submitted_without_a_prediction_table(
    tmp_path: Path,
) -> None:
    root = tmp_path / "dataset"
    held = _write_identified_images(root, prediction_table=False, suffix_in_identifier=False)
    settings: dict[str, object] = {
        "batch_size": 10,
        "device_policy": "cpu",
        "epochs": 1,
        "freeze_backbone": True,
        "image_size": 32,
    }

    manifest = discover_dataset(root, metric_id="accuracy")
    check_submission_template(manifest, metric_id=MetricId.ACCURACY)
    splits = materialize_trusted_splits(manifest, root, tmp_path / "inputs", tmp_path / "trusted")
    validation_root = Path(splits.validation.candidate_input_root)
    validation = build_candidate_spec(
        splits.validation,
        candidate_id="identified-validation",
        engine=CandidateEngine.RESNET18,
        metric_id=MetricId.ACCURACY,
        hyperparameters=settings,  # type: ignore[arg-type]
    )
    scored = evaluate_candidate(
        EvaluationRequest(
            candidate_result=run_vision_candidate(
                validation, validation_root, tmp_path / "validation"
            ),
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
        candidate_id="identified-submission",
        engine=CandidateEngine.RESNET18,
        metric_id=MetricId.ACCURACY,
        hyperparameters=settings,  # type: ignore[arg-type]
    )
    result = run_vision_candidate(submission, root, tmp_path / "final")
    write_submission(
        tmp_path / "final" / "predictions.csv",
        manifest,
        root,
        tmp_path / "submission.csv",
        metric_id=MetricId.ACCURACY,
    )

    assert manifest.problem_type is ProblemType.VISION_CLASSIFICATION
    assert manifest.id_columns == ("id",) and manifest.target_columns == ("label",)
    assert manifest.feature_columns == ("image",) and manifest.image_column == "image"
    assert manifest.image_identifier_suffix == ".png"
    assert (manifest.train_image_root, manifest.predict_image_root) == ("train", "test")
    assert manifest.predict.path == "prediction_rows.csv"
    assert manifest.discovery_notes[-2:] == (
        "the competition ships no prediction table, so the rows to predict are those "
        "its sample submission lists",
        "each row's image is named by 'id' followed by '.png'",
    )
    # The written table lists the sample's rows as text and none of its placeholder outputs.
    listed = pd.read_csv(root / "prediction_rows.csv", dtype=str)
    assert list(listed.columns) == ["id"] and listed["id"].tolist() == held["id"].tolist()
    # A trusted split holds the image column the competition's own tables lack.
    split_rows = pd.read_csv(validation_root / "train.csv", dtype=str)
    assert (split_rows["image"] == split_rows["id"] + ".png").all()
    assert "image" not in pd.read_csv(root / "train.csv").columns
    assert 0.0 <= scored.score <= 1.0 and scored.row_count == 14
    assert result.row_count == 30
    written = pd.read_csv(tmp_path / "submission.csv", dtype=str)
    assert written["id"].tolist() == held["id"].tolist()
    assert set(written["label"]) <= set(manifest.class_labels)
    # Discovering again finds the written table and changes nothing.
    assert discover_dataset(root, metric_id="accuracy") == manifest


@pytest.mark.parametrize(
    ("layout", "suffix", "image_root", "prediction_path"),
    [
        (
            {
                "prediction_table": True,
                "suffix_in_identifier": False,
                "identifier": "id_code",
                "target": "diagnosis",
            },
            ".png",
            "train",
            "test.csv",
        ),
        ({"prediction_table": False, "suffix_in_identifier": True}, "", "train", None),
        (
            {
                "prediction_table": False,
                "suffix_in_identifier": False,
                "training_table": "labels.csv",
                "training_directory": "train/train",
                "suffix": ".jpg",
            },
            ".jpg",
            "train/train",
            None,
        ),
    ],
)
def test_image_competition_layouts_without_a_column_of_image_files_are_discovered(
    tmp_path: Path,
    layout: dict[str, object],
    suffix: str,
    image_root: str,
    prediction_path: str | None,
) -> None:
    root = tmp_path / "dataset"
    _write_identified_images(root, rows=40, **layout)  # type: ignore[arg-type]

    manifest = discover_dataset(root, metric_id="accuracy")
    check_submission_template(manifest, metric_id=MetricId.ACCURACY)

    assert manifest.problem_type is ProblemType.VISION_CLASSIFICATION
    assert manifest.feature_columns == ("image",) and manifest.image_column == "image"
    assert manifest.image_identifier_suffix == suffix
    assert (manifest.train_image_root, manifest.predict_image_root) == (image_root, "test")
    assert manifest.predict.path == (prediction_path or "prediction_rows.csv")
    assert manifest.predict.row_count == 12 and manifest.train.row_count == 28


def test_identifiers_that_name_no_image_leave_a_table_without_features_rejected(
    tmp_path: Path,
) -> None:
    root = tmp_path / "dataset"
    _write_identified_images(root, prediction_table=True, suffix_in_identifier=False, rows=40)
    for path in (root / "test").iterdir():
        path.rename(path.with_name(f"scan-{path.name}"))

    with pytest.raises(ValueError, match="no feature columns remain"):
        discover_dataset(root, metric_id="accuracy")


def test_a_sample_submission_that_repeats_its_first_column_lists_no_prediction_rows(
    tmp_path: Path,
) -> None:
    root = tmp_path / "dataset"
    _write_identified_images(root, prediction_table=False, suffix_in_identifier=False, rows=40)
    sample = pd.read_csv(root / "sample_submission.csv", dtype=str)
    sample.loc[1, "id"] = sample.loc[0, "id"]
    sample.to_csv(root / "sample_submission.csv", index=False)

    with pytest.raises(ValueError, match="could not distinguish training and prediction tables"):
        discover_dataset(root, metric_id="accuracy")
    assert not (root / "prediction_rows.csv").exists()


def test_trusted_splits_link_their_images_and_a_checkpoint_stores_each_once(
    tmp_path: Path,
) -> None:
    root = tmp_path / "work" / "dataset"
    root.parent.mkdir()
    manifest = _write_image_data(root, metric_id=MetricId.ACCURACY.value)
    work = root.parent

    splits = materialize_trusted_splits(manifest, root, work / "inputs", work / "trusted")
    _archive_paths(tmp_path / "data.tar.gz", work, ("dataset", "inputs", "trusted"))
    with tarfile.open(tmp_path / "data.tar.gz") as archive:
        members = archive.getmembers()
    _extract_checkpoint(tmp_path / "data.tar.gz", tmp_path / "restored")

    split_images = sorted((work / "inputs").rglob("*.png"))
    # Fifty training images reach both splits: 30 fitted and 10 held in one, 40 and 10 in the other.
    assert len(split_images) == 90
    assert all(image.samefile(root / "train_images" / image.name) for image in split_images)
    stored = [member for member in members if member.name.endswith(".png")]
    assert sum(member.isfile() for member in stored) == 70
    assert sum(member.islnk() for member in stored) == 90
    for split in (splits.validation, splits.acceptance):
        for image in Path(split.candidate_input_root).rglob("*.png"):
            restored = tmp_path / "restored" / image.relative_to(work)
            assert restored.read_bytes() == image.read_bytes()
