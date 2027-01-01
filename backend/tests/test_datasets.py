"""Tests for autonomous dataset discovery and trusted split preparation.

(c) Mike Casale 2025.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import io
import shutil
import tarfile
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine

from agent_k.data import load_dataset
from agent_k.datasets import (
    ProblemType,
    discover_dataset,
    parse_timestamps,
    read_table,
    table_format,
)
from agent_k.evaluator import check_submission_template, materialize_trusted_splits
from agent_k.metrics import MetricId
from agent_k.mission import _extract_archives

__all__ = ()

BIRD_STRIKES = """phase,wildlife_size,speed_knots,cost_total,damage
Climb,Large,300,0,None
Landing Roll,Small,,0,None
Approach,Small,135,0,None
Approach,Small,130,0,None
Landing Roll,Small,,0,None
Take-off run,Small,117,0,Substantial
Approach,Medium,170,0,Minor
Approach,Small,160,0,None
Climb,Medium,215,0,None
Approach,Medium,150,0,None
Take-off run,Medium,130,0,None
Approach,Small,160,0,None
Landing Roll,Medium,,0,None
Landing Roll,Small,120,0,None
Landing Roll,Medium,,0,None
Approach,Medium,120,0,None
Take-off run,Medium,,0,None
Take-off run,Medium,120,0,Minor
Landing Roll,Small,100,0,None
Climb,Medium,150,0,None
Landing Roll,Medium,,0,None
Climb,Medium,150,0,None
Approach,Medium,160,0,None
Approach,Medium,140,0,None
Landing Roll,Medium,,0,None
Climb,Medium,,0,None
Climb,Small,160,0,None
Landing Roll,Small,,0,None
Take-off run,Medium,100,0,None
Approach,Small,140,0,None
Take-off run,Medium,,0,Medium
Approach,Medium,160,0,None
Approach,Medium,130,0,None
Approach,Medium,135,0,Medium
Approach,Small,130,0,None
Approach,Medium,140,0,None
Approach,Medium,220,0,None
Take-off run,Small,135,0,None
Approach,Small,150,0,None
Approach,Small,135,0,None
Approach,Medium,130,0,None
Approach,Small,140,0,None
Approach,Medium,,0,None
Climb,Medium,210,0,Minor
Climb,Small,130,0,None
Approach,Medium,,0,None
Climb,Small,170,0,None
Descent,Small,210,0,None
Landing Roll,Small,100,0,None
Take-off run,Medium,,0,None
Descent,Medium,230,0,None
Approach,Small,160,0,None
Approach,Small,,0,None
Approach,Small,,0,None
Landing Roll,Large,,0,None
Landing Roll,Small,125,0,None
Climb,Medium,150,0,None
Approach,Small,140,0,None
Climb,Medium,,0,Minor
Climb,Medium,,0,Substantial
Approach,Medium,,0,None
Take-off run,Small,130,0,None
Landing Roll,Large,50,23244,Substantial
Landing Roll,Small,135,0,None
Approach,Medium,135,0,None
Approach,Medium,240,0,None
Approach,Small,140,137,None
Take-off run,Small,152,0,None
Take-off run,Medium,130,0,None
Approach,Small,130,0,None
Approach,Small,160,0,None
Approach,Medium,,0,None
Climb,Medium,150,0,None
Climb,Small,,0,None
Climb,Large,250,0,Minor
Climb,Medium,160,0,None
Climb,Medium,250,0,None
Landing Roll,Small,,0,None
Climb,Medium,160,0,None
Approach,Small,125,0,None
Approach,Small,,0,None
Take-off run,Small,90,0,None
Climb,Small,150,0,None
Approach,Medium,145,0,None
Landing Roll,Medium,125,0,None
Take-off run,Medium,,0,None
Landing Roll,Small,100,0,None
Climb,Medium,,0,None
Climb,Medium,,0,None
Take-off run,Small,130,0,None
Approach,Small,145,0,None
Take-off run,Medium,,0,None
Approach,Small,200,0,None
Approach,Small,150,0,None
Take-off run,Small,,0,None
Approach,Medium,120,0,None
Descent,Small,210,0,None
Approach,Small,,0,None
Approach,Small,150,0,None
Landing Roll,Medium,140,0,None
"""
# Real records: every hundredth row of the bird strike table the vega-datasets project
# publishes from the FAA wildlife strike database. Columns are the phase of flight, the size
# of the animal, the indicated airspeed in knots where it was recorded, the total cost in
# dollars, and the damage to the aircraft, which the table spells ``None`` for 90 of the rows.


def _write_competition(root: Path, frame: pd.DataFrame, target: str) -> None:
    root.mkdir()
    data = frame.copy()
    data.insert(0, "row_id", [f"row-{index}" for index in range(len(data))])
    split = int(len(data) * 0.8)
    data.iloc[:split].to_csv(root / "train.csv", index=False)
    data.iloc[split:].drop(columns=target).to_csv(root / "test.csv", index=False)
    data.iloc[split:][["row_id", target]].to_csv(
        root / "sample_submission.csv",
        index=False,
    )


def test_discovers_real_classification_data_and_separates_hidden_labels(
    tmp_path: Path,
) -> None:
    dataset_root = tmp_path / "competition"
    _write_competition(
        dataset_root,
        load_breast_cancer(as_frame=True).frame,
        "target",
    )

    manifest = discover_dataset(dataset_root, metric_id="auc")

    assert manifest.problem_type is ProblemType.TABULAR_CLASSIFICATION
    assert manifest.id_columns == ("row_id",)
    assert manifest.target_columns == ("target",)
    assert manifest.class_labels == ("0", "1")

    splits = materialize_trusted_splits(
        manifest,
        dataset_root,
        tmp_path / "candidate-inputs",
        tmp_path / "trusted-labels",
        validation_fraction=0.2,
        acceptance_fraction=0.2,
    )
    validation_predict = pd.read_csv(Path(splits.validation.candidate_input_root) / "predict.csv")
    acceptance_predict = pd.read_csv(Path(splits.acceptance.candidate_input_root) / "predict.csv")
    validation_labels = pd.read_csv(splits.validation.trusted_labels_path)
    acceptance_labels = pd.read_csv(splits.acceptance.trusted_labels_path)

    assert "target" not in validation_predict
    assert "target" not in acceptance_predict
    assert set(validation_predict["row_id"]) == set(validation_labels["row_id"])
    assert set(acceptance_predict["row_id"]) == set(acceptance_labels["row_id"])
    assert set(validation_predict["row_id"]).isdisjoint(acceptance_predict["row_id"])


def test_discovers_real_regression_data(tmp_path: Path) -> None:
    dataset_root = tmp_path / "competition"
    _write_competition(
        dataset_root,
        load_diabetes(as_frame=True).frame,
        "target",
    )

    manifest = discover_dataset(dataset_root, metric_id="rmse")

    assert manifest.problem_type is ProblemType.TABULAR_REGRESSION
    assert manifest.target_columns == ("target",)
    assert manifest.class_labels == ()


def test_discovery_reads_only_the_tables_its_file_names_identify(tmp_path: Path) -> None:
    dataset_root = tmp_path / "competition"
    frame = load_wine(as_frame=True).frame
    _write_competition(dataset_root, frame, "target")
    # Not a readable Parquet file: discovery must leave a table it does not need unopened.
    (dataset_root / "supplement.parquet").write_bytes(b"not a parquet file")

    manifest = discover_dataset(dataset_root, metric_id="accuracy")

    assert (manifest.train.path, manifest.predict.path) == ("train.csv", "test.csv")
    assert manifest.sample_submission is not None
    assert manifest.sample_submission.path == "sample_submission.csv"
    assert manifest.train.row_count == int(len(frame) * 0.8)

    unnamed = tmp_path / "unnamed"
    unnamed.mkdir()
    (dataset_root / "train.csv").rename(unnamed / "labeled.csv")
    (dataset_root / "test.csv").rename(unnamed / "unlabeled.csv")
    inferred = discover_dataset(unnamed, metric_id="accuracy")
    assert (inferred.train.path, inferred.predict.path) == ("labeled.csv", "unlabeled.csv")


@pytest.mark.parametrize(
    ("train_name", "test_name", "sample_name"),
    [
        ("train.csv", "test.csv", "sampleSubmission.csv"),
        ("train.csv", "test.csv", "SampleSubmission.csv"),
        ("trainSet.csv", "testSet.csv", "sample-submission.csv"),
    ],
)
def test_discovery_recognizes_role_files_named_in_camel_case(
    tmp_path: Path, train_name: str, test_name: str, sample_name: str
) -> None:
    dataset_root = tmp_path / "competition"
    _write_competition(dataset_root, load_wine(as_frame=True).frame, "target")
    (dataset_root / "train.csv").rename(dataset_root / train_name)
    (dataset_root / "test.csv").rename(dataset_root / test_name)
    (dataset_root / "sample_submission.csv").rename(dataset_root / sample_name)

    manifest = discover_dataset(dataset_root, metric_id="accuracy")

    assert (manifest.train.path, manifest.predict.path) == (train_name, test_name)
    assert manifest.sample_submission is not None
    assert manifest.sample_submission.path == sample_name
    check_submission_template(manifest, metric_id=MetricId.ACCURACY)


def test_archives_repeating_an_extracted_file_expand_once(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    table = load_diabetes(as_frame=True).frame.to_csv(index=False)
    (root / "train.csv").write_text(table, encoding="utf-8")
    with zipfile.ZipFile(root / "train.csv.zip", "w") as archive:
        archive.writestr("train.csv", table)
        archive.writestr("__MACOSX/._train.csv", "resource fork")
    with zipfile.ZipFile(root / "test.zip", "w") as archive:
        archive.writestr("nested/test.csv", table)
        archive.writestr(".DS_Store", "finder metadata")

    _extract_archives(root)
    _extract_archives(root)

    assert (root / "train.csv").read_text(encoding="utf-8") == table
    assert (root / "nested" / "test.csv").read_text(encoding="utf-8") == table
    assert not (root / "__MACOSX").exists() and not (root / ".DS_Store").exists()
    # Each archive is removed once expanded, so the dataset is stored once.
    assert sorted(path.name for path in root.rglob("*") if path.is_file()) == [
        "test.csv",
        "train.csv",
    ]


def test_an_archive_inside_the_competition_archive_is_expanded_in_turn(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    frame = load_diabetes(as_frame=True).frame
    inner = tmp_path / "train.csv.zip"
    with zipfile.ZipFile(inner, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("train.csv", frame.iloc[:300].to_csv(index=False))
    with zipfile.ZipFile(root / "competition.zip", "w") as archive:
        archive.write(inner, "train.csv.zip")
        archive.writestr("test.csv", frame.iloc[300:].to_csv(index=False))

    _extract_archives(root)

    assert sorted(path.name for path in root.iterdir()) == ["test.csv", "train.csv"]
    assert len(pd.read_csv(root / "train.csv")) == 300


def test_tar_archives_are_expanded_and_removed_like_zip_archives(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    frame = load_diabetes(as_frame=True).frame
    source = tmp_path / "source"
    (source / "data").mkdir(parents=True)
    (source / "data" / "train.csv").write_text(frame.iloc[:300].to_csv(index=False), "utf-8")
    (source / "test.csv").write_text(frame.iloc[300:].to_csv(index=False), encoding="utf-8")
    with tarfile.open(root / "train.tar.gz", "w:gz") as archive:
        archive.add(source / "data", arcname="data")
    with tarfile.open(root / "test.tar", "w") as archive:
        archive.add(source / "test.csv", arcname="test.csv")
    # A file already in place with the same bytes is not a conflict.
    shutil.copy(source / "test.csv", root / "test.csv")

    _extract_archives(root)

    assert sorted(path.name for path in root.rglob("*") if path.is_file()) == [
        "test.csv",
        "train.csv",
    ]
    assert len(pd.read_csv(root / "data" / "train.csv")) == 300
    assert (root / "test.csv").read_bytes() == (source / "test.csv").read_bytes()


def test_tar_archive_links_escapes_and_differing_files_are_rejected(tmp_path: Path) -> None:
    frame = load_diabetes(as_frame=True).frame
    table = tmp_path / "train.csv"
    table.write_text(frame.to_csv(index=False), encoding="utf-8")

    def archive_root(name: str) -> Path:
        root = tmp_path / name
        root.mkdir()
        return root

    linked = archive_root("linked")
    with tarfile.open(linked / "data.tar", "w") as archive:
        link = tarfile.TarInfo("train.csv")
        link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
        archive.addfile(link)
    escaping = archive_root("escaping")
    with tarfile.open(escaping / "data.tgz", "w:gz") as archive:
        archive.add(table, arcname="../outside.csv")
    differing = archive_root("differing")
    (differing / "train.csv").write_text(frame.iloc[:100].to_csv(index=False), encoding="utf-8")
    with tarfile.open(differing / "data.tar.xz", "w:xz") as archive:
        archive.add(table, arcname="train.csv")
    truncated = archive_root("truncated")
    (truncated / "data.tar.gz").write_bytes(b"\x1f\x8b not an archive")

    for root, message in (
        (linked, "unsafe path"),
        (escaping, "unsafe path"),
        (differing, "conflicts with existing file train.csv"),
        (truncated, "cannot be read"),
    ):
        with pytest.raises(ValueError, match=message):
            _extract_archives(root)
    assert not (tmp_path / "outside.csv").exists()
    assert len(pd.read_csv(differing / "train.csv")) == 100


def test_archive_entry_conflicting_with_an_existing_file_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    frame = load_diabetes(as_frame=True).frame
    (root / "train.csv").write_text(frame.to_csv(index=False), encoding="utf-8")
    with zipfile.ZipFile(root / "other.zip", "w") as archive:
        archive.writestr("train.csv", frame.iloc[:100].to_csv(index=False))

    with pytest.raises(ValueError, match="conflicts with existing file train.csv"):
        _extract_archives(root)
    assert len(pd.read_csv(root / "train.csv")) == len(frame)


def test_classes_too_small_to_stratify_stay_in_training_partitions(tmp_path: Path) -> None:
    frame = load_wine(as_frame=True).frame
    rare = pd.concat((frame[frame["target"] != 2], frame[frame["target"] == 2].head(3)))
    dataset_root = tmp_path / "competition"
    _write_competition(dataset_root, rare.sample(frac=1.0, random_state=3), "target")
    manifest = discover_dataset(dataset_root, metric_id="logLoss")
    training = pd.read_csv(dataset_root / "train.csv")
    scarce = set(training.loc[training["target"] == 2, "row_id"])

    splits = materialize_trusted_splits(
        manifest, dataset_root, tmp_path / "candidate-inputs", tmp_path / "trusted-labels"
    )

    assert manifest.class_labels == ("0", "1", "2") and 1 <= len(scarce) < 3
    for split in (splits.validation, splits.acceptance):
        fitted = pd.read_csv(Path(split.candidate_input_root) / "train.csv")
        labels = pd.read_csv(split.trusted_labels_path)
        assert scarce <= set(fitted["row_id"])
        assert scarce.isdisjoint(labels["row_id"])
        assert set(labels["target"]) == {0, 1}
        assert split.manifest.discovery_notes[-1] == (
            f"{len(scarce)} rows of classes with fewer than three rows are kept in training"
        )
    binary = training[training["target"] != 0]
    binary.to_csv(dataset_root / "train.csv", index=False)
    with pytest.raises(ValueError, match="at least two classes need three rows"):
        materialize_trusted_splits(
            discover_dataset(dataset_root, metric_id="logLoss"),
            dataset_root,
            tmp_path / "second-inputs",
            tmp_path / "second-labels",
        )


def test_a_prediction_column_the_training_table_lacks_is_not_a_feature(tmp_path: Path) -> None:
    dataset_root = tmp_path / "competition"
    _write_competition(dataset_root, load_breast_cancer(as_frame=True).frame, "target")
    train = pd.read_csv(dataset_root / "train.csv")
    train.drop(columns="mean radius").to_csv(dataset_root / "train.csv", index=False)

    manifest = discover_dataset(dataset_root, metric_id="auc")

    assert "mean radius" not in manifest.feature_columns
    assert len(manifest.feature_columns) == 29
    assert manifest.discovery_notes[-1] == (
        "prediction columns absent from training data are unused: 1"
    )
    splits = materialize_trusted_splits(
        manifest, dataset_root, tmp_path / "candidate-inputs", tmp_path / "trusted-labels"
    )
    assert "mean radius" not in splits.validation.manifest.feature_columns


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("train.csv", "csv"),
        ("Train.CSV", "csv"),
        ("train.csv.gz", "csv"),
        ("train.tsv", "tsv"),
        ("train.tsv.gz", "tsv"),
        ("train.parquet", "parquet"),
        ("train.parquet.gz", None),
        ("train.csv.zip", None),
        ("train.json", None),
        ("train", None),
    ],
)
def test_table_format_is_read_from_the_file_name(name: str, expected: str | None) -> None:
    assert table_format(Path("data") / name) == expected


def test_compressed_tab_separated_tables_in_a_legacy_encoding_are_discovered(
    tmp_path: Path,
) -> None:
    # Real observations: the first eight Titanic passengers, whose fares are in pounds.
    root = tmp_path / "competition"
    root.mkdir()
    passengers = pd.DataFrame(
        {
            "PassengerId": [1, 2, 3, 4, 5, 6, 7, 8],
            "Survived": [0, 1, 1, 1, 0, 0, 0, 0],
            "Sex": ["male", "female", "female", "female", "male", "male", "male", "male"],
            "Age": [22.0, 38.0, 26.0, 35.0, 35.0, None, 54.0, 2.0],
            "Fare (£)": [7.25, 71.2833, 7.925, 53.1, 8.05, 8.4583, 51.8625, 21.075],
        }
    )
    written = {"sep": "\t", "index": False, "encoding": "latin-1"}
    passengers.iloc[:6].to_csv(root / "train.tsv.gz", **written)
    passengers.iloc[6:].drop(columns="Survived").to_csv(root / "test.tsv.gz", **written)
    passengers.iloc[6:][["PassengerId", "Survived"]].to_csv(
        root / "sampleSubmission.csv", index=False
    )

    manifest = discover_dataset(root, metric_id="accuracy")
    bundle = load_dataset(manifest, root)

    assert (manifest.train.path, manifest.predict.path) == ("train.tsv.gz", "test.tsv.gz")
    assert manifest.id_columns == ("PassengerId",) and manifest.target_columns == ("Survived",)
    assert manifest.feature_columns == ("Sex", "Age", "Fare (£)")
    assert bundle.train["Fare (£)"].tolist() == passengers["Fare (£)"].iloc[:6].tolist()
    assert bundle.predict["PassengerId"].tolist() == ["7", "8"]
    # The pound sign is one byte in Latin-1, which is not valid UTF-8.
    assert list(read_table(root / "test.tsv.gz").columns)[-1] == "Fare (£)"
    with pytest.raises(ValueError, match="unsupported table format: train.json"):
        read_table(root / "train.json")


def _first_passengers() -> pd.DataFrame:
    # Real observations: the first eight Titanic passengers.
    return pd.DataFrame(
        {
            "PassengerId": ["001", "002", "003", "004", "005", "006", "007", "008"],
            "Survived": [0, 1, 1, 1, 0, 0, 0, 0],
            "Name": [
                "Braund, Mr. Owen Harris",
                "Cumings, Mrs. John Bradley (Florence Briggs Thayer)",
                "Heikkinen, Miss. Laina",
                "Futrelle, Mrs. Jacques Heath (Lily May Peel)",
                "Allen, Mr. William Henry",
                "Moran, Mr. James",
                "McCarthy, Mr. Timothy J",
                "Palsson, Master. Gosta Leonard",
            ],
            "Age": [22.0, 38.0, 26.0, 35.0, 35.0, None, 54.0, 2.0],
            "SibSp": [1, 1, 0, 1, 0, 0, 0, 3],
            "Fare": [7.25, 71.2833, 7.925, 53.1, 8.05, 8.4583, 51.8625, 21.075],
        }
    )


def test_semicolon_separated_tables_with_decimal_commas_are_read_as_numbers(
    tmp_path: Path,
) -> None:
    root = tmp_path / "competition"
    root.mkdir()
    passengers = _first_passengers()
    written = {"sep": ";", "decimal": ",", "index": False}
    passengers.iloc[:6].to_csv(root / "train.csv", **written)
    passengers.iloc[6:].drop(columns="Survived").to_csv(root / "test.csv", **written)
    passengers.iloc[6:][["PassengerId", "Survived"]].to_csv(
        root / "sample_submission.csv", index=False
    )
    assert (root / "train.csv").read_text(encoding="utf-8").splitlines()[1].endswith(";1;7,25")

    manifest = discover_dataset(root, metric_id="accuracy")
    bundle = load_dataset(manifest, root)

    assert manifest.id_columns == ("PassengerId",) and manifest.target_columns == ("Survived",)
    assert manifest.feature_columns == ("Name", "Age", "SibSp", "Fare")
    assert bundle.train["Fare"].tolist() == passengers["Fare"].iloc[:6].tolist()
    assert bundle.train["Age"].iloc[:5].tolist() == [22.0, 38.0, 26.0, 35.0, 35.0]
    assert pd.isna(bundle.train["Age"].iloc[5])
    assert bundle.train["SibSp"].tolist() == [1, 1, 0, 1, 0, 0]
    # A name holds a comma without being a number, and an identifier stays as written.
    assert bundle.train["Name"].iloc[0] == "Braund, Mr. Owen Harris"
    assert bundle.predict["PassengerId"].tolist() == ["007", "008"]
    assert bundle.predict["Fare"].tolist() == [51.8625, 21.075]


def test_a_comma_separated_table_keeps_text_that_looks_like_a_decimal_comma(
    tmp_path: Path,
) -> None:
    # A comma file can quote "7,25" as text; only a semicolon file writes numbers that way.
    table = tmp_path / "train.csv"
    table.write_text('PassengerId,Fare\n001,"7,25"\n002,"71,2833"\n', encoding="utf-8")

    assert read_table(table)["Fare"].tolist() == ["7,25", "71,2833"]


def test_spaces_around_a_column_name_do_not_separate_it_from_the_same_column(
    tmp_path: Path,
) -> None:
    root = tmp_path / "competition"
    root.mkdir()
    passengers = _first_passengers()
    padded = passengers.rename(columns=lambda name: f" {name}")
    padded.iloc[:6].to_csv(root / "train.csv", index=False)
    padded.iloc[6:].drop(columns=" Survived").to_csv(root / "test.csv", index=False)
    passengers.iloc[6:][["PassengerId", "Survived"]].to_csv(
        root / "sample_submission.csv", index=False
    )

    manifest = discover_dataset(root, metric_id="accuracy")
    bundle = load_dataset(manifest, root)

    assert manifest.id_columns == ("PassengerId",) and manifest.target_columns == ("Survived",)
    assert manifest.feature_columns == ("Name", "Age", "SibSp", "Fare")
    # The identifier is still read as text although the file pads its name.
    assert bundle.predict["PassengerId"].tolist() == ["007", "008"]


def test_column_names_that_differ_only_by_spaces_are_kept_as_written(tmp_path: Path) -> None:
    table = tmp_path / "train.csv"
    _first_passengers()[["Age", "Fare"]].rename(columns={"Fare": " Age"}).to_csv(table, index=False)

    assert list(read_table(table).columns) == ["Age", " Age"]


def test_an_unnamed_column_that_counts_the_rows_is_not_a_feature(tmp_path: Path) -> None:
    root = tmp_path / "competition"
    _write_competition(root, load_breast_cancer(as_frame=True).frame, "target")
    # Saving a table with its row index writes a first column whose header is blank.
    pd.read_csv(root / "train.csv").to_csv(root / "train.csv")
    pd.read_csv(root / "test.csv").to_csv(root / "test.csv")
    assert (root / "train.csv").read_text(encoding="utf-8").startswith(",row_id,")

    manifest = discover_dataset(root, metric_id="auc")

    assert manifest.id_columns == ("row_id",)
    assert "Unnamed: 0" in manifest.train.columns
    assert "Unnamed: 0" not in manifest.feature_columns and len(manifest.feature_columns) == 30
    assert manifest.discovery_notes[-1] == "unnamed columns that count the rows are unused: 1"


def test_an_unnamed_column_of_measurements_stays_a_feature(tmp_path: Path) -> None:
    root = tmp_path / "competition"
    frame = load_breast_cancer(as_frame=True).frame
    _write_competition(root, frame.rename(columns={"mean radius": "Unnamed: 0"}), "target")

    assert "Unnamed: 0" in discover_dataset(root, metric_id="auc").feature_columns


def _write_bird_strikes(root: Path, table: str = BIRD_STRIKES) -> pd.DataFrame:
    """Write the bird strike rows as a competition and return the rows it hides."""
    root.mkdir()
    data = pd.read_csv(io.StringIO(table), dtype=str, keep_default_na=False)
    data.insert(0, "strike_id", [f"strike-{index}" for index in range(len(data))])
    hidden = data.iloc[::5]
    data.drop(index=hidden.index).to_csv(root / "train.csv", index=False)
    hidden.drop(columns="damage").to_csv(root / "test.csv", index=False)
    hidden[["strike_id"]].assign(damage="Minor").to_csv(root / "sample_submission.csv", index=False)
    return hidden


def test_a_class_spelled_none_is_a_class_and_its_rows_are_trained_on(tmp_path: Path) -> None:
    root = tmp_path / "strikes"
    hidden = _write_bird_strikes(root)

    manifest = discover_dataset(root, metric_id="accuracy")
    bundle = load_dataset(manifest, root)
    splits = materialize_trusted_splits(manifest, root, tmp_path / "inputs", tmp_path / "trusted")
    split = splits.validation
    fitted = load_dataset(split.manifest, Path(split.candidate_input_root)).train

    assert manifest.class_labels == ("Medium", "Minor", "None", "Substantial")
    assert manifest.class_columns == ("damage",)
    assert not any("lack a target" in note for note in manifest.discovery_notes)
    assert len(bundle.train) == 100 - len(hidden) and bundle.unlabeled_rows == 0
    assert (bundle.train["damage"] == "None").sum() == 90 - (hidden["damage"] == "None").sum()
    # The rows of the class reach the candidate's split and the trusted labels as well.
    assert (fitted["damage"] == "None").sum() > 30
    assert split.manifest.class_columns == ("damage",)
    assert "None" in Path(split.trusted_labels_path).read_text(encoding="utf-8")
    # A feature keeps the reading it had: a strike without a recorded speed has none.
    unrecorded = BIRD_STRIKES.count(",,") - int((hidden["speed_knots"] == "").sum())
    assert bundle.train["speed_knots"].isna().sum() == unrecorded > 0


def test_other_spellings_of_a_missing_target_stay_missing(tmp_path: Path) -> None:
    root = tmp_path / "strikes"
    # R writes a missing value as NA, so a target spelled that way is still unlabeled.
    hidden = _write_bird_strikes(root, BIRD_STRIKES.replace(",Minor\n", ",NA\n"))
    unlabeled = 5 - int((hidden["damage"] == "NA").sum())

    manifest = discover_dataset(root, metric_id="accuracy")
    bundle = load_dataset(manifest, root)

    assert manifest.class_labels == ("Medium", "None", "Substantial")
    assert bundle.unlabeled_rows == unlabeled > 0
    assert f"{unlabeled} training rows lack a target and are unused" in manifest.discovery_notes


def test_none_in_a_column_of_numbers_is_a_missing_number(tmp_path: Path) -> None:
    path = tmp_path / "strikes.csv"
    path.write_text(BIRD_STRIKES.replace(",,", ",None,"), encoding="utf-8")

    table = read_table(path, class_columns=("speed_knots", "damage", "absent"))

    assert pd.api.types.is_float_dtype(table["speed_knots"])
    assert table["speed_knots"].isna().sum() == BIRD_STRIKES.count(",,") > 0
    assert (table["damage"] == "None").sum() == 90
    assert read_table(path)["damage"].isna().sum() == 90


@pytest.mark.parametrize(
    "written",
    [
        "Jun 12 1998",
        "June 12, 1998",
        "12 Jun 1998",
        "12-Jun-1998",
        "JUN 12 1998",
        "Jun. 12, 1998",
        "Jun 12 1998 14:30:05",
        "1998-06-12",
        "1998/06/12 14:30",
        "19980612T143005",
        "19980612T1430",
        "19980612T143005Z",
    ],
)
def test_a_date_is_read_with_its_month_as_a_number_or_a_name(written: str) -> None:
    moments = parse_timestamps(pd.Series([written, None, written]))

    assert moments is not None
    assert (moments.dt.year[0], moments.dt.month[0], moments.dt.day[0]) == (1998, 6, 12)
    assert moments.isna().tolist() == [False, True, False]


@pytest.mark.parametrize(
    "written",
    # A two-digit year, no day, a weekday, titles and tickets that hold a month or a year,
    # and digits that are a number or name no month.
    [
        "12-Jun-98",
        "Jun 1998",
        "Friday, June 12, 1998",
        "12 Monkeys 1995",
        "Mayhem 12 1998",
        "June",
        "19980612",
        "19981312T143005",
    ],
)
def test_text_that_only_resembles_a_date_stays_text(written: str) -> None:
    assert parse_timestamps(pd.Series([written, written])) is None


def _write_separate_targets(
    root: Path,
    frame: pd.DataFrame,
    targets: list[str],
    names: tuple[str, str, str] = ("train_features.csv", "train_labels.csv", "test_features.csv"),
) -> pd.DataFrame:
    """Lay a table out with its training targets in a file of their own; return those rows."""
    root.mkdir()
    data = frame.copy()
    data.insert(0, "sample", [f"{index:05d}" for index in range(len(data))])
    split = int(len(data) * 0.8)
    training, later = data.iloc[:split], data.iloc[split:]
    features, labels, predict = names
    training.drop(columns=targets).to_csv(root / features, index=False)
    # The targets list the training rows in another order than the features do.
    training[["sample", *targets]].sample(frac=1.0, random_state=5).to_csv(
        root / labels, index=False
    )
    later.drop(columns=targets).to_csv(root / predict, index=False)
    later[["sample", *targets]].to_csv(root / "sample_submission.csv", index=False)
    return training


@pytest.mark.parametrize(
    "names",
    [
        ("train_features.csv", "train_labels.csv", "test_features.csv"),
        # Here the name of the targets sorts before the name of the features.
        ("train_values.csv", "train_labels.csv", "test_values.csv"),
        ("training_set_values.csv", "training_set_labels.csv", "test_set_values.csv"),
    ],
)
def test_training_targets_in_a_table_of_their_own_are_joined_to_their_rows(
    tmp_path: Path, names: tuple[str, str, str]
) -> None:
    root = tmp_path / "competition"
    cancer = load_breast_cancer(as_frame=True).frame
    training = _write_separate_targets(root, cancer, ["target"], names)

    manifest = discover_dataset(root, metric_id="auc")
    bundle = load_dataset(manifest, root)

    assert manifest.train.path == "training_rows.csv"
    assert manifest.predict.path == names[2]
    assert manifest.id_columns == ("sample",) and manifest.target_columns == ("target",)
    assert len(manifest.feature_columns) == cancer.shape[1] - 1
    assert manifest.class_labels == ("0", "1")
    assert manifest.discovery_notes[-1] == (
        "the competition ships its training targets in a table of their own, so each "
        "training row was given the targets of the row it matches there"
    )
    # Each row keeps its own target and its identifier as written, zeros included.
    assert bundle.train["sample"].tolist() == training["sample"].tolist()
    assert bundle.train["target"].tolist() == training["target"].tolist()
    assert bundle.train["mean radius"].tolist() == training["mean radius"].tolist()
    check_submission_template(manifest, metric_id=MetricId.AUC)
    # Discovering again, as a resumed mission does, describes the same files.
    assert discover_dataset(root, metric_id="auc") == manifest


def test_only_the_scored_targets_are_joined_and_unmatched_rows_stay_unlabeled(
    tmp_path: Path,
) -> None:
    root = tmp_path / "competition"
    wine = load_wine(as_frame=True).frame
    indicators = wine.drop(columns="target").assign(
        first=(wine["target"] == 0).astype(int), second=(wine["target"] == 1).astype(int)
    )
    indicators = indicators.sample(frac=1.0, random_state=11).reset_index(drop=True)
    training = _write_separate_targets(root, indicators, ["first", "second"])
    labels = pd.read_csv(root / "train_labels.csv", dtype={"sample": str})
    # A second table of targets the sample submission does not ask for, and three
    # training rows the scored targets leave out.
    labels[["sample"]].assign(third=1).to_csv(root / "train_labels_unscored.csv", index=False)
    labels.iloc[3:].to_csv(root / "train_labels.csv", index=False)

    manifest = discover_dataset(root, metric_id="auc")
    bundle = load_dataset(manifest, root)

    assert manifest.train.path == "training_rows.csv"
    assert manifest.target_columns == ("first", "second")
    assert "third" not in manifest.train.columns
    assert bundle.unlabeled_rows == 3 and len(bundle.train) == len(training) - 3
    assert "3 training rows lack a target and are unused" in manifest.discovery_notes
    expected = training.set_index("sample").loc[bundle.train["sample"], "first"]
    assert bundle.train["first"].tolist() == expected.tolist()


def test_a_training_table_that_holds_its_targets_is_not_joined_to_another(tmp_path: Path) -> None:
    root = tmp_path / "competition"
    wine = load_wine(as_frame=True).frame
    _write_competition(root, wine, "target")
    # More rows of the same features, without a target, in a file also named for training.
    extra = pd.read_csv(root / "test.csv").assign(row_id=lambda rows: "extra-" + rows["row_id"])
    extra.to_csv(root / "train_extra.csv", index=False)

    manifest = discover_dataset(root, metric_id="accuracy")

    assert manifest.train.path == "train.csv"
    assert not (root / "training_rows.csv").exists()


def test_targets_that_two_tables_hold_are_not_joined(tmp_path: Path) -> None:
    root = tmp_path / "competition"
    _write_separate_targets(root, load_breast_cancer(as_frame=True).frame, ["target"])
    shutil.copy(root / "train_labels.csv", root / "train_labels_corrected.csv")

    with pytest.raises(ValueError, match="no target column absent from prediction data"):
        discover_dataset(root, metric_id="auc")
    assert not (root / "training_rows.csv").exists()
