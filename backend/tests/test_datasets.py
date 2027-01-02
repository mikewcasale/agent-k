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
    parse_numbers,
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

COUNTY_LABOR = """county,labor_force,employed,unemployment_rate
"Autauga County, AL","25,649","24,297",5.3
"Jefferson County, AL","310,908","292,697",5.9
"Denali Borough, AK","1,107","1,012",8.6
"Santa Cruz County, AZ","19,288","17,377",9.9
"Jackson County, AR","6,099","5,718",6.2
"Union County, AR","16,407","15,501",5.5
"Placer County, CA","179,819","171,836",4.4
"Chaffee County, CO","8,779","8,542",2.7
"Morgan County, CO","14,975","14,445",3.5
"Brevard County, FL","262,026","248,452",5.2
"Marion County, FL","132,670","124,939",5.8
"Berrien County, GA","7,176","6,730",6.2
"Dooly County, GA","5,010","4,718",5.8
"Jenkins County, GA","3,161","2,921",7.6
"Quitman County, GA",801,742,7.4
"White County, GA","14,467","13,801",4.6
"Jerome County, ID","11,581","11,220",3.1
"DeKalb County, IL","54,759","51,828",5.4
"McDonough County, IL","13,955","13,078",6.3
"Union County, IL","7,498","6,942",7.4
"Fulton County, IN","9,814","9,350",4.7
"Parke County, IN","7,241","6,860",5.3
"Audubon County, IA","3,319","3,209",3.3
"Hancock County, IA","6,460","6,283",2.7
"Polk County, IA","258,529","249,472",3.5
"Clay County, KS","3,998","3,818",4.5
"Labette County, KS","10,747","10,138",5.7
"Scott County, KS","2,879","2,805",2.6
"Caldwell County, KY","5,397","5,112",5.3
"Hickman County, KY","2,010","1,898",5.6
"Muhlenberg County, KY","11,581","10,770",7.0
"Avoyelles Parish, LA","15,720","14,610",7.1
"Red River Parish, LA","3,800","3,567",6.1
"Somerset County, ME","23,574","22,201",5.8
"Middlesex County, MA","866,322","840,255",3.0
"Houghton County, MI","16,447","15,478",5.9
"Osceola County, MI","10,490","9,911",5.5
"Dodge County, MN","11,474","11,043",3.8
"Otter Tail County, MN","31,146","29,778",4.4
"Benton County, MS","3,027","2,824",6.7
"Lee County, MS","41,100","39,117",4.8
"Wayne County, MS","7,561","7,006",7.3
"Daviess County, MO","4,176","4,017",3.8
"Mississippi County, MO","6,285","5,872",6.6
"Stoddard County, MO","13,513","12,649",6.4
"Lake County, MT","13,161","12,538",4.7
"Banner County, NE",418,402,3.8
"Hall County, NE","31,498","30,292",3.8
"Saline County, NE","7,325","7,087",3.2
"Carroll County, NH","23,586","22,879",3.0
"De Baca County, NM",816,776,4.9
"Clinton County, NY","35,784","33,870",5.3
"Saratoga County, NY","117,060","112,619",3.8
"Cherokee County, NC","11,134","10,506",5.6
"McDowell County, NC","21,161","20,148",4.8
"Wake County, NC","558,950","535,269",4.2
"McLean County, ND","5,044","4,862",3.6
"Champaign County, OH","19,833","18,950",4.5
"Lorain County, OH","150,470","141,573",5.9
"Warren County, OH","113,310","108,686",4.1
"Haskell County, OK","4,499","4,119",8.4
"Seminole County, OK","9,401","8,735",7.1
"Multnomah County, OR","446,379","427,251",4.3
"Fayette County, PA","58,805","53,997",8.2
"Warren County, PA","19,767","18,671",5.5
"Horry County, SC","139,212","131,442",5.6
"Custer County, SD","3,952","3,800",3.8
"Pennington County, SD","54,724","53,136",2.9
"Dickson County, TN","24,885","23,784",4.4
"Marion County, TN","12,033","11,267",6.4
"Williamson County, TN","111,585","107,712",3.5
"Castro County, TX","3,502","3,394",3.1
"El Paso County, TX","349,468","332,216",4.9
"Henderson County, TX","35,199","33,540",4.7
"Lavaca County, TX","8,699","8,325",4.3
"Ochiltree County, TX","4,680","4,429",5.4
"Stephens County, TX","3,979","3,770",5.3
"Yoakum County, TX","3,739","3,562",4.7
"Chittenden County, VT","95,198","92,845",2.5
"Dickenson County, VA","4,535","4,084",9.9
"New Kent County, VA","11,325","10,942",3.4
"Buena Vista city, VA","3,262","3,095",5.1
"Adams County, WA","8,699","8,107",6.8
"Whatcom County, WA","107,690","101,212",6.0
"Nicholas County, WV","9,507","8,671",8.8
"Door County, WI","15,494","14,700",5.1
"Price County, WI","6,961","6,654",4.4
"Park County, WY","16,027","15,276",4.7
"Florida Municipio, PR","3,375","2,887",14.5
"San German Municipio, PR","10,464","8,880",15.1
"""
# Real figures: every thirty-sixth county of the Bureau of Labor Statistics' local area
# unemployment statistics for 2016, as the plotly datasets project publishes them. The file
# writes the labor force and the employed with a comma between their thousands, so a reader
# of comma-separated text takes both columns for text. The rate is in percent.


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


def test_a_csv_file_separated_by_vertical_bars_is_read_by_its_columns(tmp_path: Path) -> None:
    # Real observations: the first guest appearances in the TidyTuesday table of
    # Simpsons guest stars, which is named `.csv` and separated by vertical bars.
    table = tmp_path / "simpsons-guests.csv"
    table.write_text(
        "season|number|production_code|episode_title|guest_star|role\n"
        "1|002–102|7G02|Bart the Genius|Marcia Wallace|Edna Krabappel;  Ms. Melon\n"
        "1|003–103|7G03|Homer's Odyssey|Sam McMurray|Worker\n"
        "1|003–103|7G03|Homer's Odyssey|Marcia Wallace|Edna Krabappel\n",
        encoding="utf-8",
    )

    guests = read_table(table)

    assert list(guests.columns) == [
        "season",
        "number",
        "production_code",
        "episode_title",
        "guest_star",
        "role",
    ]
    assert guests["season"].tolist() == [1, 1, 1]
    # A semicolon inside a field does not make the file a semicolon file.
    assert guests["role"].iloc[0] == "Edna Krabappel;  Ms. Melon"


def test_a_semicolon_file_whose_header_names_hold_commas_is_read_by_its_columns(
    tmp_path: Path,
) -> None:
    # Real observations: two routes for September 2017 from SNCF's monthly TGV
    # punctuality table, with six of its columns. One name lists causes between commas.
    table = tmp_path / "regularite-mensuelle-tgv-aqst.csv"
    table.write_text(
        "Année;Mois;Gare de départ;Gare d'arrivée;Durée moyenne du trajet (min);"
        "% trains en retard pour causes externes (météo, obstacles, colis suspects)\n"
        "2017;9.0;PARIS EST;METZ;85,1337792642;0,25\n"
        "2017;9.0;REIMS;PARIS EST;47,064516129;0,25\n",
        encoding="utf-8",
    )

    routes = read_table(table)

    assert routes.shape == (2, 6)
    assert routes["Gare de départ"].tolist() == ["PARIS EST", "REIMS"]
    assert routes["Durée moyenne du trajet (min)"].tolist() == [85.1337792642, 47.064516129]
    assert routes.iloc[:, -1].tolist() == [0.25, 0.25]


def test_a_csv_file_separated_by_tabs_is_read_by_its_columns(tmp_path: Path) -> None:
    table = tmp_path / "train.csv"
    _first_passengers().to_csv(table, sep="\t", index=False)

    passengers = read_table(table, text_columns=("PassengerId",))

    assert passengers.shape == (8, 6)
    assert passengers["PassengerId"].iloc[0] == "001"
    assert passengers["Name"].iloc[0] == "Braund, Mr. Owen Harris"


def test_a_comma_file_stays_one_when_its_names_or_values_hold_another_separator(
    tmp_path: Path,
) -> None:
    passengers = _first_passengers().rename(columns={"Name": "Last;First|Title"})
    table = tmp_path / "train.csv"
    passengers.to_csv(table, index=False)
    single = tmp_path / "names.csv"
    single.write_text("name\nBraund; Mr. Owen Harris\nHeikkinen; Miss. Laina\n", encoding="utf-8")

    assert list(read_table(table).columns) == list(passengers.columns)
    # One column that holds a semicolon in every row is still one column under the comma.
    assert read_table(single).shape == (2, 1)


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


@pytest.mark.parametrize(
    ("written", "value"),
    [
        ("25,649", 25649.0),
        ("25,649     ", 25649.0),
        ("1,310,908", 1310908.0),
        ("$1,200.50", 1200.5),
        ("-$85", -85.0),
        ("45%", 45.0),
        ("3.5 %", 3.5),
        ("1e5", 100000.0),
        (".5", 0.5),
    ],
)
def test_a_number_written_with_decoration_is_read_as_its_value(written: str, value: float) -> None:
    numbers = parse_numbers(pd.Series([written, None, written]))

    assert numbers is not None
    assert numbers.tolist()[::2] == [value, value]
    assert numbers.isna().tolist() == [False, True, False]


def test_a_word_for_an_unknown_value_is_a_missing_number() -> None:
    # The Guardian's count of people killed by police in 2015, as FiveThirtyEight publishes
    # it: the ages of its first thirty rows, and the share of white residents in the census
    # tract of rows 161 to 190. The file writes ``Unknown`` for an age and ``-`` for a share.
    ages = pd.Series(
        "16 27 26 25 29 29 22 35 44 31 76 40 Unknown 31 23 39 25 54 24 57 21 42 21 36 26 49 "
        "54 26 48 33".split()
    )
    shares = pd.Series(
        "63.1 46.4 66.2 70.2 39.3 21.2 34.2 0.1 56.7 66.2 90 86.9 69.1 80.6 96.3 82.8 57.8 "
        "74.2 61.4 84.3 89 99.6 - 4 33.1 97.3 94.2 44.1 4.6 33.2".split()
    )

    read_ages, read_shares = parse_numbers(ages), parse_numbers(shares)

    assert read_ages is not None and read_shares is not None
    assert str(read_ages.dtype) == "float64"
    assert read_ages.isna().tolist() == [index == 12 for index in range(30)]
    assert (read_ages[11], read_ages[13]) == (40.0, 31.0)
    assert read_shares.isna().tolist() == [index == 22 for index in range(30)]
    assert (read_shares[21], read_shares[23]) == (99.6, 4.0)


@pytest.mark.parametrize(
    "values",
    [
        # Decimal commas, a comma that groups no thousands, and thousands only sometimes grouped.
        ["12,5", "7,4", "1,234"],
        ["1,23,456", "2,34,567"],
        ["1,234", "12345"],
        # Tickets, grades, and ranges that hold digits; words; and more words than numbers.
        ["A/5 21171", "113803", "PC 17599"],
        ["5+", "4", "3"],
        ["10-20", "20-30", "30-40"],
        ["Yes", "No", "Yes"],
        ["16", "Unknown", "27", "Unknown"],
        [None, None],
    ],
)
def test_text_that_is_not_consistently_numbers_stays_text(values: list[str | None]) -> None:
    assert parse_numbers(pd.Series(values, dtype=object)) is None


@pytest.mark.parametrize(
    ("written", "seconds"),
    [
        ("14:30", 52200.0),
        ("00:14:00", 840.0),
        ("17:05:23", 61523.0),
        ("1:02PM", 46920.0),
        ("8:36 pm", 74160.0),
        ("12:00AM", 0.0),
        ("12:30 p.m.", 45000.0),
        ("2:09:50", 7790.0),
        ("102:30:00", 369000.0),
    ],
)
def test_a_time_of_day_is_read_as_its_seconds(written: str, seconds: float) -> None:
    times = parse_numbers(pd.Series([written, None, written]))

    assert times is not None
    assert times.tolist()[::2] == [seconds, seconds]
    assert times.isna().tolist() == [False, True, False]


def test_lap_times_are_read_as_the_seconds_the_table_also_counts() -> None:
    # Real observations: the first laps of the 2011 Australian Grand Prix from the
    # Ergast Formula 1 tables, which write each lap as text and in milliseconds.
    laps = pd.DataFrame(
        {
            "time": ["1:38.109", "1:33.006", "1:32.713", "1:32.803", "1:32.342", "1:32.605"],
            "milliseconds": [98109, 93006, 92713, 92803, 92342, 92605],
        }
    )

    seconds = parse_numbers(laps["time"])

    assert seconds is not None
    assert (seconds * 1000).round().astype(int).tolist() == laps["milliseconds"].tolist()


@pytest.mark.parametrize(
    "values",
    # Ratios and scores, a time among words, and text around a time.
    [["16:9", "4:3"], ["2:1", "0:0"], ["14:30", "noon", "late"], ["at 14:30", "14:30 sharp"]],
)
def test_text_that_only_resembles_a_time_stays_text(values: list[str]) -> None:
    assert parse_numbers(pd.Series(values, dtype=object)) is None


@pytest.mark.parametrize(
    ("written", "value"),
    [
        ("91 min", 91.0),
        ("91min", 91.0),
        ("91 Min.", 91.0),
        ("91 mins", 91.0),
        ("1,200 sq ft", 1200.0),
        ("4.5 lbs", 4.5),
        ("-3 °C", -3.0),
    ],
)
def test_a_number_followed_by_its_unit_is_read_as_the_number(written: str, value: float) -> None:
    numbers = parse_numbers(pd.Series([written, None, written]))

    assert numbers is not None
    assert numbers.tolist()[::2] == [value, value]
    assert numbers.isna().tolist() == [False, True, False]


def test_units_are_compared_without_their_case_or_plural_and_positions_as_one_unit() -> None:
    # Real values: running times of horror films as IMDb lists them, and places in
    # the Eurovision Song Contest as its results table counts them.
    running = parse_numbers(pd.Series(["91 min", "82 Min", "80 mins", "93 min"]))
    places = parse_numbers(pd.Series(["1st", "2nd", "3rd", "12th", "21st"]))

    assert running is not None and places is not None
    assert running.tolist() == [91.0, 82.0, 80.0, 93.0]
    assert places.tolist() == [1.0, 2.0, 3.0, 12.0, 21.0]


def test_a_value_in_another_unit_is_a_missing_number() -> None:
    # Real values: bag weights from the Coffee Quality Institute's reviews, which
    # are in kilograms for most coffees and in pounds, or in no unit, for a few.
    weights = pd.Series(["60 kg"] * 30 + ["69 kg"] * 10 + ["2 lbs", "1"])

    kilograms = parse_numbers(weights)

    assert kilograms is not None
    assert kilograms.tolist()[:40] == [60.0] * 30 + [69.0] * 10
    assert kilograms.isna().tolist()[40:] == [True, True]
    # With one bag in six weighed in pounds, the column counts no one thing.
    assert parse_numbers(pd.Series(["60 kg"] * 5 + ["100 lbs"])) is None


@pytest.mark.parametrize(
    "values",
    # Two units, codes that end in different letters, codes that begin with letters,
    # and a unit that holds digits.
    [
        ["97 min", "1 Season", "86 min", "2 Seasons"],
        ["1490 AM", "104.5 FM"],
        ["39A", "24A", "37B", "13E"],
        ["tt1183865", "tt2191671"],
        ["E3", "SW10", "BR5"],
        ["50 m2", "75 m2"],
    ],
)
def test_text_that_counts_no_one_unit_stays_text(values: list[str]) -> None:
    assert parse_numbers(pd.Series(values, dtype=object)) is None


def test_thousands_written_with_commas_are_read_from_a_real_table() -> None:
    table = pd.read_csv(io.StringIO(COUNTY_LABOR))

    labor_force, employed = parse_numbers(table["labor_force"]), parse_numbers(table["employed"])

    assert table["labor_force"].dtype == object
    assert labor_force is not None and employed is not None
    # Autauga County, Alabama, and Quitman County, Georgia, whose figures hold no comma.
    assert (labor_force[0], employed[0]) == (25649.0, 24297.0)
    assert (labor_force[14], employed[14]) == (801.0, 742.0)
    assert labor_force.max() == 866322.0
    assert bool((employed < labor_force).all())
    assert parse_numbers(table["county"]) is None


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
        "June 12th, 1998",
        "12th June 1998",
        "12-Jun-98",
        "6/12/1998 2:30:05 PM",
        "6/12/1998 12:00:00 AM",
        "1998-06-12 14:30:05 UTC",
    ],
)
def test_a_date_is_read_with_its_month_as_a_number_or_a_name(written: str) -> None:
    moments = parse_timestamps(pd.Series([written, None, written]))

    assert moments is not None
    assert (moments.dt.year[0], moments.dt.month[0], moments.dt.day[0]) == (1998, 6, 12)
    assert moments.isna().tolist() == [False, True, False]


@pytest.mark.parametrize(
    "written",
    # A two-digit year without a month name, a weekday, titles and tickets that hold a
    # month or a year, a season, and digits that are a number or name no month.
    [
        "6/12/98",
        "Jun 12 98",
        "Friday, June 12, 1998",
        "1998-99",
        "1998-06",
        "1998",
        "12 Monkeys 1995",
        "Mayhem 12 1998",
        "June",
        "19980612",
        "19981312T143005",
    ],
)
def test_text_that_only_resembles_a_date_stays_text(written: str) -> None:
    assert parse_timestamps(pd.Series([written, written])) is None


def test_a_month_and_its_year_are_read_as_the_first_day_of_the_month() -> None:
    # Real values: the months Townsville City Council dates its animal complaints by.
    moments = parse_timestamps(pd.Series(["June 2020", "April 2018", "July 2016", "Feb. 2014"]))

    assert moments is not None
    assert moments.dt.strftime("%Y-%m-%d").tolist() == [
        "2020-06-01",
        "2018-04-01",
        "2016-07-01",
        "2014-02-01",
    ]


def test_a_time_after_noon_is_read_from_a_twelve_hour_clock() -> None:
    moments = parse_timestamps(pd.Series(["1/1/1994 12:00:00 AM", "7/4/1971 1:30:00 PM"]))

    assert moments is not None
    assert moments.dt.hour.tolist() == [0, 13]
    assert moments.dt.minute.tolist() == [0, 30]


def test_a_few_values_that_are_not_dates_do_not_make_a_column_of_dates_text() -> None:
    # Real values: match dates of one-day internationals, a few of which took two days.
    played = ["Jan 1, 1996", "Jan 3, 1996", "Jan 5, 1996", "Jan 6, 1996", "Jan 7, 1996"] * 8
    column = pd.Series([*played, "May 23-24, 1996", None])

    moments = parse_timestamps(column)

    assert moments is not None
    assert moments.isna().tolist() == [False] * 40 + [True, True]
    assert moments.dt.day[:5].tolist() == [1, 3, 5, 6, 7]
    # One value in eight is more than a column of dates leaves unread.
    assert parse_timestamps(pd.Series([*played[:7], "May 23-24, 1996"])) is None


def test_a_year_or_month_among_whole_dates_is_read_as_its_first_moment() -> None:
    # Real values: album release dates as Spotify reports them, to the day, month, or year.
    released = pd.Series(["2019-06-14", "2019-12-13", "2012", "1998", "2019-07-05", "2001-05"])

    moments = parse_timestamps(released)

    assert moments is not None
    assert moments.dt.strftime("%Y-%m-%d").tolist() == [
        "2019-06-14",
        "2019-12-13",
        "2012-01-01",
        "1998-01-01",
        "2019-07-05",
        "2001-05-01",
    ]
    # Where most values are years, the column holds numbers, not dates.
    assert parse_timestamps(pd.Series(["2012", "1998", "2019-06-14", "1996"])) is None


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
