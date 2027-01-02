"""Dataset discovery and immutable dataset contracts for AGENT-K.

(c) Mike Casale 2025.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import csv
import gzip
import hashlib
import itertools
import math
import re
import warnings
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Final, Literal, Self

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .metrics import MetricId, PredictionKind, metric_spec

__all__ = (
    "DataAsset",
    "DataModality",
    "DatasetManifest",
    "ProblemType",
    "TaskKind",
    "discover_dataset",
    "file_sha256",
    "labeled_rows",
    "parse_numbers",
    "parse_timestamps",
    "read_table",
    "sample_spelling",
    "table_format",
)

_SEPARATORS: Final[dict[str, str]] = {"csv": ",", "tsv": "\t"}
"""Field separator of each delimited-text table format."""

_WRITTEN_SEPARATORS: Final[tuple[str, ...]] = (",", ";", "\t", "|")
"""Separators a ``.csv`` file is written with, whatever its name says."""

_IMAGE_SUFFIXES: Final[frozenset[str]] = frozenset(
    {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
)
_TRAIN_NAMES: Final[tuple[str, ...]] = ("train", "training", "development", "dev")
_PREDICT_NAMES: Final[tuple[str, ...]] = ("test", "testing", "predict", "inference")
_SAMPLE_NAMES: Final[tuple[str, ...]] = ("sample_submission", "submission", "sample")
_DECIMAL_COMMA: Final[str] = r"[+-]?\d+(?:,\d+)?(?:[eE][+-]?\d+)?"
"""A number as a spreadsheet writes it where the comma is the decimal mark."""

_LITERAL_CLASSES: Final[frozenset[str]] = frozenset({"None"})
"""Class spellings a table reader takes for a missing value and no common writer uses for one.

Spreadsheets, R, NumPy, and SQL exports write a missing value as an empty
field or as ``NA``, ``NaN``, ``NULL``, or ``N/A``, so those stay missing.
"""

_UNNAMED_COLUMN: Final[re.Pattern[str]] = re.compile(r"Unnamed: \d+")
"""Name pandas gives a column whose header is blank."""

_WORD_START: Final[re.Pattern[str]] = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
"""Position inside a camel-case name where a lowercase letter or digit meets a capital."""

_EXACT_INTEGER_LIMIT: Final[float] = 2.0**53
"""Magnitude below which every whole number is exactly representable as a float."""

_LISTED_ROWS_NAME: Final[str] = "prediction_rows.csv"
"""Prediction table written for a competition that lists its prediction rows only
in the sample submission."""

_JOINED_ROWS_NAME: Final[str] = "training_rows.csv"
"""Training table written for a competition that ships its training targets in a
table of their own, apart from the training features."""

_IMAGE_COLUMN_NAMES: Final[tuple[str, ...]] = ("image", "image_file", "image_path")
"""Names tried, in order, for the image column added to tables that hold none."""

_TIMESTAMP_SAMPLE: Final[int] = 500
_TIMESTAMP_FRACTION: Final[float] = 0.95
_MONTH_NAME: Final[str] = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
    r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"
)
"""An English month, whole or shortened to three letters, in either letter case."""

_DAY_OF_MONTH: Final[str] = r"\d{1,2}(?:st|nd|rd|th)?"
"""A day of the month, alone or counted, as in ``8`` and ``8th``."""

_TIME_OF_DAY: Final[str] = r"\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:\s*[ap]\.?m\.?)?"
"""Hours and minutes, with optional seconds and an optional ``AM`` or ``PM``."""

_TIMESTAMP_PATTERN: Final[str] = (
    r"(?i)\s*(?:(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{4}"
    rf"|{_MONTH_NAME}[-\s]+{_DAY_OF_MONTH},?[-\s]+\d{{4}}"
    rf"|{_DAY_OF_MONTH}[-\s]+{_MONTH_NAME},?[-\s]+(?:\d{{4}}|\d{{2}})"
    rf"|{_MONTH_NAME},?[-\s]+\d{{4}})"
    rf"(?:[T\s]+{_TIME_OF_DAY})?"
    r"|(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])T[0-2]\d[0-5]\d(?:[0-5]\d)?)"
    r"\s*(?:Z|UTC|GMT|[+-]\d{2}:?\d{2})?\s*"
)
"""Dates with an optional time and offset.

The month is a number, as in ``2015-06-12`` and ``12/06/2015``, or an English
name, as in ``Jun 12 2015``, ``June 12th, 2015``, ``12-Jun-2015``, and
``June 2015`` for the month as a whole. The year has four digits, except after
a day and a month name, as in ``12-Jun-15``, where two cannot be taken for a
day or a month. A time may end in ``AM`` or ``PM``, and the offset may be
``UTC``. A date written without separators is recognized only with its time
after a ``T``, as in ``20150612T143000``, because eight digits alone are a
number.
"""

_PARTIAL_DATE: Final[str] = r"\s*(?:1[6-9]|2[01])\d{2}(?:-(?:0[1-9]|1[0-2]))?\s*"
"""A year alone or with its month, as in ``2015`` and ``2015-06``.

It is a date only beside whole dates in the same column, where it gives the
precision a date was known to. Alone it is a number or a season such as
``2015-16``.
"""

_WHOLE_DATE_FRACTION: Final[float] = 0.5
"""Share of a column's values that must be whole dates for its partial dates to count."""

_NUMBER_FRACTION: Final[float] = 0.95
"""Share of a text column's values that must be numbers for it to be read as numbers."""

_NUMBER_SAMPLE_FRACTION: Final[float] = 0.5
"""Share of a sample of a text column below which the column is not matched in full."""

_NUMBER_PATTERN: Final[str] = (
    r"\s*[-+]?[$€£¥]?\s*(?:\d{1,3}(?:,\d{3})+(?:\.\d*)?|\d+(?:\.\d*)?|\.\d+)"
    r"(?:[eE][-+]?\d+)?\s*%?\s*"
)
"""A number as text: plain, or with commas between its thousands, a currency
symbol before it, or a percent sign after it."""

_UNGROUPED_THOUSANDS: Final[str] = r"^[^.\d]*\d{4}"
"""A written number whose whole part has four digits or more and no comma."""

_NUMBER_DECORATION: Final[str] = r"[$€£¥,%\s]"
"""Characters of a written number that are not part of its value."""

_CLOCK_TIME: Final[str] = (
    r"(?i)^\s*(\d{1,3}):([0-5]\d)(?::([0-5]\d))?(\.\d+)?(?:\s*([ap])\.?m\.?)?\s*$"
)
"""A time of day or a duration counted in sixties, as in ``14:30``, ``2:05:09 PM``,
and ``1:18.133``. Its groups are the first count, the second, an optional third, an
optional fraction, and the first letter of ``AM`` or ``PM``."""

_MEASURE: Final[str] = (
    r"^\s*([-+]?(?:\d{1,3}(?:,\d{3})+(?:\.\d*)?|\d+(?:\.\d*)?|\.\d+))"
    r"\s*([^\W\d_°]|°)([^\d,;:|]{0,11}?)\s*$"
)
"""A number followed by its unit, as in ``91 min``, ``60 kg``, ``4.5 lbs``, and ``3rd``.
Its groups are the number, the first character of the unit, and the rest of it."""

_ORDINAL_UNITS: Final[frozenset[str]] = frozenset({"st", "nd", "rd", "th"})
"""Endings of a counted position, which are one unit however the number ends."""

_ID_NAMES: Final[frozenset[str]] = frozenset(
    {"id", "index", "row_id", "image_id", "text_id", "record_id", "sample_id"}
)
_TEXT_NAMES: Final[frozenset[str]] = frozenset(
    {
        "body",
        "comment",
        "content",
        "description",
        "document",
        "message",
        "review",
        "sentence",
        "text",
        "title",
    }
)


class DataModality(StrEnum):
    """Supported input modalities."""

    TABULAR = "tabular"
    VISION = "vision"
    TEXT = "text"


class TaskKind(StrEnum):
    """Supported supervised-learning task kinds."""

    CLASSIFICATION = "classification"
    REGRESSION = "regression"


class ProblemType(StrEnum):
    """Complete supported problem taxonomy."""

    TABULAR_CLASSIFICATION = "tabular_classification"
    TABULAR_REGRESSION = "tabular_regression"
    VISION_CLASSIFICATION = "vision_classification"
    VISION_REGRESSION = "vision_regression"
    TEXT_CLASSIFICATION = "text_classification"
    TEXT_REGRESSION = "text_regression"

    @property
    def modality(self) -> DataModality:
        """Return the input modality encoded by the problem type."""
        return DataModality(self.value.split("_", maxsplit=1)[0])

    @property
    def task(self) -> TaskKind:
        """Return the task kind encoded by the problem type."""
        return TaskKind(self.value.rsplit("_", maxsplit=1)[1])

    @classmethod
    def from_parts(cls, modality: DataModality, task: TaskKind) -> ProblemType:
        """Build a problem type from its orthogonal dimensions."""
        return cls(f"{modality.value}_{task.value}")


class DataAsset(BaseModel):
    """A discovered immutable input asset."""

    model_config = ConfigDict(frozen=True, strict=True)

    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(ge=0)
    row_count: int | None = Field(default=None, ge=0)
    columns: tuple[str, ...] = ()


class DatasetManifest(BaseModel):
    """Authoritative description inferred from competition data."""

    model_config = ConfigDict(frozen=True, strict=True)

    schema_version: str = "1.0"
    problem_type: ProblemType
    train: DataAsset
    predict: DataAsset
    sample_submission: DataAsset | None = None
    id_columns: tuple[str, ...]
    target_columns: tuple[str, ...]
    feature_columns: tuple[str, ...]
    image_column: str | None = None
    train_image_root: str | None = None
    predict_image_root: str | None = None
    text_column: str | None = None
    class_labels: tuple[str, ...] = ()
    metric_id: str | None = None
    discovery_notes: tuple[str, ...] = ()
    row_identifier_start: Literal[0, 1] | None = None
    """Number of the first row of a table that holds no identifier column.

    When neither table holds one, the single identifier column exists only in
    the sample submission, which numbers its rows in prediction-table order.
    When only the training table lacks it, the prediction table's own column
    identifies its rows. A table without the column is given it when it is
    loaded, counting from this number.
    """
    image_identifier_suffix: str | None = None
    """File suffix that turns a row's identifier into the name of its image.

    Set when the tables hold no column of image names and each image is named
    after its row's identifier: ``.png`` when the identifier ``0a1b`` names
    ``0a1b.png``, and empty when the identifier already ends in the suffix.
    ``image_column`` is then a column the files do not hold. A table without
    it is given it when it is loaded.
    """
    identifier_feature: str | None = None
    """Feature column that repeats an identifier which is a date or time.

    A competition can identify each row by its moment, such as the hour a count
    was taken. An identifier is never a feature, yet the month, weekday, and
    hour of that moment are what a model learns from. The moment is therefore
    also read under this name, as a column the files do not hold. A table
    without it is given it when it is loaded.
    """

    @property
    def class_columns(self) -> tuple[str, ...]:
        """Target columns in which ``None`` is read as the class it spells.

        They are the target columns when a class of the manifest is spelled
        ``None``, and no column otherwise. Every reader of the manifest's
        tables passes them to ``read_table``, so the training rows of that
        class are not taken for rows that lack a target.
        """
        return self.target_columns if _LITERAL_CLASSES & set(self.class_labels) else ()

    @model_validator(mode="after")
    def validate_contract(self) -> Self:
        """Reject ambiguous or internally inconsistent manifests."""
        if not self.id_columns:
            raise ValueError("at least one ID column is required")
        if not self.target_columns:
            raise ValueError("at least one target column is required")
        if not self.feature_columns:
            raise ValueError("at least one feature column is required")
        roles = [set(self.id_columns), set(self.target_columns), set(self.feature_columns)]
        if roles[0] & roles[1] or roles[0] & roles[2] or roles[1] & roles[2]:
            raise ValueError("ID, target, and feature columns must be disjoint")
        if self.problem_type.modality is DataModality.VISION and self.image_column is None:
            raise ValueError("vision manifests require image_column")
        image_roots = (self.train_image_root, self.predict_image_root)
        if any(root is not None and Path(root).is_absolute() for root in image_roots):
            raise ValueError("image roots must be relative to the dataset root")
        if self.problem_type.modality is DataModality.TEXT and self.text_column is None:
            raise ValueError("text manifests require text_column")
        if self.problem_type.task is TaskKind.CLASSIFICATION and not self.class_labels:
            raise ValueError("classification manifests require class_labels")
        if self.row_identifier_start is not None and len(self.id_columns) != 1:
            raise ValueError("numbered rows are identified by exactly one column")
        if self.image_identifier_suffix is not None and (
            self.image_column is None
            or len(self.id_columns) != 1
            or self.row_identifier_start is not None
        ):
            raise ValueError("images are named after exactly one identifier the tables hold")
        if self.identifier_feature is not None and (
            self.identifier_feature not in self.feature_columns
            or len(self.id_columns) != 1
            or self.row_identifier_start is not None
        ):
            raise ValueError("a feature repeats exactly one identifier the tables hold")
        return self


def discover_dataset(root: Path, *, metric_id: str | None = None) -> DatasetManifest:
    """Discover train, prediction, target, ID, modality, and task metadata.

    Args:
        root: Directory containing downloaded competition data.
        metric_id: Optional trusted competition metric identifier.

    Returns:
        A validated manifest with paths relative to ``root``.

    Raises:
        FileNotFoundError: If the root or required data files do not exist.
        ValueError: If the data roles cannot be inferred without ambiguity.
    """
    dataset_root = root.resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"dataset root does not exist: {root}")

    table_paths = sorted(
        path
        for path in dataset_root.rglob("*")
        if path.is_file() and table_format(path) is not None
    )
    if not table_paths:
        return _discover_image_directories(dataset_root, metric_id=metric_id)

    frames, train_path, predict_path, sample_path = _load_role_tables(table_paths)
    table = frames[train_path]
    predict = frames[predict_path]
    sample = frames[sample_path] if sample_path is not None else None

    target_columns = _infer_targets(table, predict, sample)
    if table.loc[:, list(target_columns)].isna().any(axis=None):
        # A class spelled ``None`` was read as a missing target; read it as written.
        table = read_table(train_path, class_columns=target_columns)
    train = labeled_rows(table, target_columns)
    if train.empty:
        raise ValueError("training data has no row with a value for every target")
    numbering = _row_numbering(train, predict, sample, target_columns)
    row_identifier_start: Literal[0, 1] | None = None
    id_columns: tuple[str, ...]
    prediction_identifier = _prediction_identifier(train, predict, sample, target_columns)
    if numbering is not None:
        id_columns, row_identifier_start = (numbering[0],), numbering[1]
    elif prediction_identifier is not None:
        id_columns, row_identifier_start = (prediction_identifier,), 0
    else:
        id_columns = _infer_ids(train, predict, sample, target_columns)
    assigned = {*id_columns, *target_columns}
    shared = [
        column for column in predict.columns if column in train.columns and column not in assigned
    ]
    counters = [column for column in shared if _counts_rows(str(column), table, predict)]
    feature_columns = tuple(column for column in shared if column not in counters)
    untrained = [
        column
        for column in predict.columns
        if column not in train.columns and column not in assigned
    ]

    image_column, image_identifier_suffix, train_image_root, predict_image_root = _infer_images(
        dataset_root,
        (train_path, predict_path),
        (train, predict),
        feature_columns,
        id_columns if row_identifier_start is None else (),
    )
    if image_identifier_suffix is not None and image_column is not None:
        feature_columns = (*feature_columns, image_column)
    text_column = None if image_column is not None else _infer_text_column(train, feature_columns)
    tabular = image_column is None and text_column is None and row_identifier_start is None
    identifier_feature = _timestamp_identifier(table, predict, id_columns if tabular else ())
    if identifier_feature is not None:
        feature_columns = (*feature_columns, identifier_feature)
    if not feature_columns:
        raise ValueError("no feature columns remain after identifying IDs and targets")
    modality = (
        DataModality.VISION
        if image_column is not None
        else DataModality.TEXT
        if text_column is not None
        else DataModality.TABULAR
    )
    task = _infer_task(train.loc[:, list(target_columns)], metric_id)
    labels = (
        _class_labels(train.loc[:, list(target_columns)]) if task is TaskKind.CLASSIFICATION else ()
    )
    problem_type = ProblemType.from_parts(modality, task)
    notes: tuple[str, ...] = (
        f"inferred train table from {train_path.name}",
        f"inferred prediction table from {predict_path.name}",
        f"inferred {problem_type.value} from data values",
    )
    if len(train) != len(table):
        notes = (*notes, f"{len(table) - len(train)} training rows lack a target and are unused")
    if numbering is not None:
        notes = (
            *notes,
            f"rows are identified by position, as the sample submission numbers them in "
            f"{id_columns[0]!r} from {row_identifier_start}",
        )
    elif row_identifier_start is not None:
        notes = (
            *notes,
            f"training rows are identified by position, because only the prediction table "
            f"holds {id_columns[0]!r}",
        )
    notes = (
        *notes,
        *_layout_notes(
            id_columns[0], train_path, predict_path, image_identifier_suffix, identifier_feature
        ),
    )
    if counters:
        notes = (*notes, f"unnamed columns that count the rows are unused: {len(counters)}")
    if untrained:
        # A model cannot be fitted on a column the training table does not have.
        notes = (
            *notes,
            f"prediction columns absent from training data are unused: {len(untrained)}",
        )
    return DatasetManifest(
        problem_type=problem_type,
        train=_asset(dataset_root, train_path, table),
        predict=_asset(dataset_root, predict_path, predict),
        sample_submission=(
            _asset(dataset_root, sample_path, sample)
            if sample_path is not None and sample is not None
            else None
        ),
        id_columns=id_columns,
        target_columns=target_columns,
        feature_columns=feature_columns,
        image_column=image_column,
        train_image_root=train_image_root,
        predict_image_root=predict_image_root,
        text_column=text_column,
        class_labels=labels,
        metric_id=metric_id,
        discovery_notes=notes,
        row_identifier_start=row_identifier_start,
        image_identifier_suffix=image_identifier_suffix,
        identifier_feature=identifier_feature,
    )


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file's bytes as lowercase hexadecimal.

    Args:
        path: File to read. It is read in pieces, so its size does not matter.

    Returns:
        The digest that manifests, candidate contracts, and results record.
    """
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def labeled_rows(frame: pd.DataFrame, target_columns: Sequence[str]) -> pd.DataFrame:
    """Return the training rows that have a value for every target.

    Args:
        frame: Training table as read from the competition's file.
        target_columns: Columns a row must have a value in to be trained on.

    Returns:
        The same frame when no target value is missing. Otherwise a new frame
        without the rows that lack one, numbered from zero.

    A row without a target cannot be fitted or scored. A column of whole numbers
    with a missing entry is read as floating point, which would spell the class
    ``1`` as ``1.0``, so such a target column is integer again once the
    incomplete rows are gone.
    """
    targets = list(target_columns)
    incomplete = frame.loc[:, targets].isna().any(axis=1)
    if not incomplete.any():
        return frame
    labeled = frame.loc[~incomplete].reset_index(drop=True)
    for column in targets:
        values = labeled[column]
        if (
            pd.api.types.is_float_dtype(values)
            and bool((values % 1 == 0).all())
            and bool((values.abs() < _EXACT_INTEGER_LIMIT).all())
        ):
            labeled[column] = values.astype("int64")
    return labeled


def parse_timestamps(series: pd.Series) -> pd.Series | None:
    """Parse text that consistently holds dates or times; otherwise return nothing.

    Args:
        series: Text values, which may include missing entries.

    Returns:
        Timestamps in UTC when at least 95% of the values are written as dates
        and parse, with every other value missing, and nothing for any other text.

    A date is recognized with its month as a number or as an English name. Its
    year has four digits, because two do not say which century they are in,
    except after a day and a month name, as in ``12-Jun-15``: there the two
    digits can be nothing else, and the years 69 to 99 are read as 1969 to
    1999 and the rest as 2000 to 2068. ISO 8601 also writes a date and its
    time without separators, as in ``20150612T143000``, and that is
    recognized too.

    A column is judged by the share of its values that are dates, so a few
    that are not, such as ``TBA`` or ``March 18, 2008[34]``, are missing
    moments and do not make every other value a category. Where most values
    are whole dates, a year alone or with its month, as in ``2015`` and
    ``2015-06``, is the first moment of that year or month.
    """
    observed = series.dropna().astype(str)
    if observed.empty:
        return None
    sample = observed.iloc[:: max(1, len(observed) // _TIMESTAMP_SAMPLE)]
    dated = sample.str.fullmatch(_TIMESTAMP_PATTERN) | sample.str.fullmatch(_PARTIAL_DATE)
    if dated.mean() < _NUMBER_SAMPLE_FRACTION:
        # Ordinary text is told apart from a sample, without matching every value.
        return None
    written = observed.str.fullmatch(_TIMESTAMP_PATTERN)
    if written.mean() >= _WHOLE_DATE_FRACTION:
        written |= observed.str.fullmatch(_PARTIAL_DATE)
    required = _TIMESTAMP_FRACTION * len(observed)
    if written.sum() < required:
        return None
    # Each distinct spelling is parsed once; a column of dates repeats most of them.
    spellings = pd.Series(pd.unique(observed[written]), dtype="string")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        # One inferred format is fast; per-value inference covers inconsistent text.
        for layout in (None, "mixed"):
            parsed = pd.to_datetime(spellings, errors="coerce", format=layout, utc=True)
            moments = series.astype("string").map(dict(zip(spellings, parsed, strict=True)))
            moments = pd.to_datetime(moments, utc=True)
            if moments.notna().sum() >= required:
                return moments
    return None


def parse_numbers(series: pd.Series) -> pd.Series | None:
    """Read text that consistently holds numbers as numbers; otherwise return nothing.

    Args:
        series: Text values, which may include missing entries.

    Returns:
        The values as floating point when at least 95% of them are numbers,
        with every other value missing, and nothing for any other text.

    A file can write a number in a way type inference leaves as text: with
    commas between its thousands, as ``25,649``, with a currency symbol or a
    percent sign, as ``$1,200.50`` and ``45%``, or in a column where a word
    such as ``Unknown`` or a dash stands for a value that is not known. Read
    as a category, such a column has about one level for each row, and a model
    cannot order them.

    A comma is read as separating thousands only when three digits follow each
    one and no value of four digits or more goes without, so a column of
    decimal commas, as in ``12,5``, stays text.

    A number followed by its unit, as in ``91 min``, ``60 kg``, and ``3rd``,
    is read as the number when at least 95% of the column's values carry that
    one unit, whatever its letter case and whether or not it ends in ``s``.
    A value in another unit, or in none, is missing, because it is not known
    to count the same thing.

    A time of day or a duration counted in sixties, as in ``14:30``,
    ``2:05:09 PM``, and ``1:18.133``, is read as its number of seconds, so the
    afternoon comes after the morning and a longer lap after a shorter one.
    Three counts are hours, minutes, and seconds. Two are hours and minutes,
    or minutes and seconds when a fraction follows them.
    """
    observed = series.dropna().astype(str)
    if observed.empty:
        return None
    sample = observed.iloc[:: max(1, len(observed) // _TIMESTAMP_SAMPLE)]
    for read in (_written_numbers, _clock_seconds, _measured_numbers):
        values = read(series, observed, sample)
        if values is not None:
            return values
    return None


def _written_numbers(series: pd.Series, observed: pd.Series, sample: pd.Series) -> pd.Series | None:
    """Read numbers written with thousands commas, a currency symbol, or a percent sign."""
    if sample.str.fullmatch(_NUMBER_PATTERN).mean() < _NUMBER_SAMPLE_FRACTION:
        # Ordinary text is told apart from a sample, without matching every value.
        return None
    written = observed.str.fullmatch(_NUMBER_PATTERN)
    if written.sum() < _NUMBER_FRACTION * len(observed):
        return None
    numbers = observed[written]
    grouped = numbers.str.contains(",", regex=False)
    if grouped.any() and numbers[~grouped].str.contains(_UNGROUPED_THOUSANDS).any():
        return None
    text = series.astype("string").str.replace(_NUMBER_DECORATION, "", regex=True)
    parsed = pd.to_numeric(text, errors="coerce").astype("float64")
    return parsed.where(written.reindex(series.index, fill_value=False))


def _clock_seconds(series: pd.Series, observed: pd.Series, sample: pd.Series) -> pd.Series | None:
    """Read times of day and durations counted in sixties as seconds."""
    if sample.str.fullmatch(_CLOCK_TIME).mean() < _NUMBER_SAMPLE_FRACTION:
        return None
    fields = observed.str.extract(_CLOCK_TIME)
    written = fields[0].notna()
    if written.sum() < _NUMBER_FRACTION * len(observed):
        return None
    first, second, third = (pd.to_numeric(fields[index]) for index in range(3))
    fraction = pd.to_numeric(fields[3]).fillna(0.0)
    meridiem = fields[4].str.lower()
    # Twelve on a twelve-hour clock is the hour before one.
    first = first.where(meridiem.isna(), first % 12 + 12 * (meridiem == "p"))
    sixtieths = fields[3].notna() & meridiem.isna()
    seconds = (first * 3600 + second * 60 + third).where(
        third.notna(), (first * 60 + second).where(sixtieths, first * 3600 + second * 60)
    )
    return (seconds + fraction).astype("float64").reindex(series.index)


def _measured_numbers(
    series: pd.Series, observed: pd.Series, sample: pd.Series
) -> pd.Series | None:
    """Read numbers that are each followed by the same unit as those numbers."""
    if sample.str.fullmatch(_MEASURE).mean() < _NUMBER_SAMPLE_FRACTION:
        return None
    fields = observed.str.extract(_MEASURE)
    units = (fields[1] + fields[2]).str.casefold().str.strip().str.rstrip(".")
    units = units.where(units.str.len() < 2, units.str.removesuffix("s"))
    units = units.where(~units.isin(_ORDINAL_UNITS), "th")
    counts = units.value_counts()
    if counts.empty or counts.iloc[0] < _NUMBER_FRACTION * len(observed):
        return None
    numbers = fields[0].where(units == counts.index[0]).str.replace(",", "", regex=False)
    return pd.to_numeric(numbers).astype("float64").reindex(series.index)


def table_format(path: Path) -> Literal["csv", "tsv", "parquet"] | None:
    """Name the table format a file's suffixes declare, or nothing for any other file.

    Args:
        path: File whose name ends in a format suffix, optionally followed by ``.gz``.

    Returns:
        ``csv`` or ``tsv`` for delimited text, compressed or not, ``parquet``
        for an uncompressed Parquet file, and nothing otherwise.
    """
    name = path.name.lower()
    suffix = Path(name.removesuffix(".gz")).suffix
    if suffix == ".parquet":
        return None if name.endswith(".gz") else "parquet"
    if suffix == ".csv":
        return "csv"
    return "tsv" if suffix == ".tsv" else None


def read_table(
    path: Path, *, text_columns: Sequence[str] = (), class_columns: Sequence[str] = ()
) -> pd.DataFrame:
    """Read a supported tabular asset without guessing its format.

    Args:
        path: Table file whose suffix names its format.
        text_columns: Delimited-text columns to keep exactly as written instead
            of inferring a type; names the file lacks are ignored.
        class_columns: Delimited-text columns of class labels in which ``None``
            is a class; names the file lacks are ignored.

    Returns:
        The table, with the named delimited-text columns as text.

    Raises:
        ValueError: The suffix is not a supported table format.

    Identifier columns are read as text. Type inference turns the identifier
    ``00042`` into the number 42, which no longer matches the same row in a
    sample submission. Parquet stores each column's type, so it is read unchanged.

    Comma- and tab-separated files are read, gzip-compressed or not. A file
    that is not UTF-8 is read as Latin-1, which gives every byte a character.
    The same rule applies wherever the file is read, so a training value and
    the same prediction value stay equal.

    A ``.csv`` file is not always separated by commas: spreadsheets write
    semicolons where the comma is the decimal mark, and exports write tabs or
    vertical bars. The separator is the one that divides the header and the
    first row into the same number of fields, two or more, and into the most
    of them; the comma when none does. Columns of numbers a semicolon file
    writes with a decimal comma, such as ``7,4``, are read as numbers. Spaces
    around a column name are removed when the names stay distinct, so
    ``" Age"`` in one file is ``Age`` in another.

    A delimited-text field that holds ``None`` is read as missing, like an
    empty field. In a class column that holds text it is read as the class
    ``None`` instead, the way a table writes "no damage" or "no disease". A
    column of numbers keeps it missing, as do the other spellings of a missing
    value, such as ``NA``.
    """
    kind = table_format(path)
    if kind is None:
        raise ValueError(f"unsupported table format: {path.name}")
    if kind == "parquet":
        return pd.read_parquet(path)
    try:
        return _read_delimited(path, _SEPARATORS[kind], text_columns, class_columns, "utf-8")
    except UnicodeDecodeError:
        return _read_delimited(path, _SEPARATORS[kind], text_columns, class_columns, "latin-1")


def _read_delimited(
    path: Path,
    separator: str,
    text_columns: Sequence[str],
    class_columns: Sequence[str],
    encoding: str,
) -> pd.DataFrame:
    """Read one delimited-text table, settling its separator and names from its header."""
    if separator == ",":
        separator = _written_separator(path, encoding)
    semicolons = separator == ";"
    header = pd.read_csv(path, sep=separator, nrows=0, encoding=encoding)
    written = [str(column) for column in header.columns]
    names = [name.strip() for name in written]
    if len(set(names)) != len(names):
        names = written
    kept = set(text_columns)
    frame = pd.read_csv(
        path,
        sep=separator,
        low_memory=False,
        dtype={column: str for column, name in zip(written, names, strict=True) if name in kept},
        encoding=encoding,
    )
    frame.columns = pd.Index(names)
    if semicolons:
        _parse_decimal_commas(frame, exclude=kept)
    positions = [
        position
        for position, name in enumerate(names)
        if name in class_columns and _holds_text(frame[name]) and frame[name].isna().any()
    ]
    if positions:
        written_classes = pd.read_csv(
            path,
            sep=separator,
            usecols=positions,
            dtype=str,
            keep_default_na=False,
            encoding=encoding,
        )
        for position, column in zip(positions, written_classes.columns, strict=True):
            classes = written_classes[column]
            name = names[position]
            frame[name] = frame[name].where(~classes.isin(_LITERAL_CLASSES), classes)
    return frame


def _written_separator(path: Path, encoding: str) -> str:
    """Find the separator a ``.csv`` file is written with from its first two rows.

    Args:
        path: Delimited-text file, gzip-compressed or not.
        encoding: Encoding to read it in.

    Returns:
        The separator that divides the header and the first row into the same
        number of fields, at least two, and into more fields than any other
        does. The comma when no separator divides both alike, as in a table of
        one column.

    Raises:
        UnicodeDecodeError: The first rows are not text in ``encoding``.

    A separator inside double quotes divides nothing. Counting the fields of
    the first row as well keeps a comma file whose header names hold another
    separator, such as ``id,first;last``, a comma file.
    """
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    best, most = ",", 1
    for separator in _WRITTEN_SEPARATORS:
        with opener(path, "rt", encoding=encoding, newline="") as stream:
            rows = csv.reader(stream, delimiter=separator)
            try:
                leading = list(itertools.islice((row for row in rows if row), 2))
            except csv.Error:
                continue
        if len(leading) == 2 and len(leading[0]) == len(leading[1]) > most:
            best, most = separator, len(leading[0])
    return best


def _holds_text(values: pd.Series) -> bool:
    """Tell whether a column was read as text instead of as numbers, dates, or truth values."""
    return pd.api.types.is_object_dtype(values) or pd.api.types.is_string_dtype(values)


def _parse_decimal_commas(frame: pd.DataFrame, *, exclude: set[str]) -> None:
    """Turn text columns of numbers written with a decimal comma into numbers, in place.

    A column is converted only when every value it holds is a number, at least
    one of them with a decimal comma, so text that merely contains a comma stays
    text. Columns named in ``exclude`` are kept exactly as written.
    """
    for column in frame.columns:
        values = frame[column]
        if column in exclude or not _holds_text(values):
            continue
        observed = values.dropna().astype(str).str.strip()
        if (
            observed.empty
            or not observed.str.fullmatch(_DECIMAL_COMMA).all()
            or not observed.str.contains(",", regex=False).any()
        ):
            continue
        frame[column] = pd.to_numeric(
            values.astype("string").str.strip().str.replace(",", ".", regex=False)
        ).astype("float64")


def _load_role_tables(
    paths: list[Path],
) -> tuple[dict[Path, pd.DataFrame], Path, Path, Path | None]:
    """Read the training, prediction, and sample tables, choosing them by name when possible.

    Args:
        paths: Every table file found beneath the dataset root.

    Returns:
        The tables that were read, then the training, prediction, and sample paths.

    Raises:
        ValueError: Neither file names nor columns distinguish training from
            prediction tables.

    A competition can ship many tables beside the ones a mission trains on.
    When file names identify the roles, only those tables are read, so the
    others cost no memory and a damaged one cannot fail discovery. Otherwise
    every table is read and the roles are inferred from shared columns.

    A competition can also ship no prediction table at all and list the rows
    to predict only in its sample submission, as image competitions do when
    each row is one image. The prediction table is then written from the
    sample's identifier column, beside the sample.

    A competition can ship its training targets in a table of their own, such
    as ``train_labels.csv`` beside ``train_features.csv``. The training table
    is then written from the two, beside the features.
    """
    sample_path = _best_named_path(paths, _SAMPLE_NAMES)
    train_path = _best_named_path(paths, _TRAIN_NAMES)
    predict_path = _best_named_path(paths, _PREDICT_NAMES)
    if train_path is not None and predict_path is not None and train_path != predict_path:
        roles = dict.fromkeys(
            path for path in (train_path, predict_path, sample_path) if path is not None
        )
        frames = {path: read_table(path) for path in roles}
        joined = _join_training_targets(paths, frames, train_path, predict_path, sample_path)
        return frames, joined or train_path, predict_path, sample_path

    frames = {path: read_table(path) for path in paths}
    eligible = [path for path in frames if path != sample_path]
    pairs: list[tuple[int, int, Path, Path]] = []
    for left in eligible:
        for right in eligible:
            if left == right:
                continue
            left_columns = set(frames[left].columns)
            right_columns = set(frames[right].columns)
            extra = len(left_columns - right_columns)
            shared = len(left_columns & right_columns)
            if extra > 0 and shared > 0:
                pairs.append((extra, shared, left, right))
    if not pairs:
        listed = _list_sample_rows(frames, eligible, train_path, sample_path)
        if listed is None:
            raise ValueError("could not distinguish training and prediction tables")
        return frames, listed[0], listed[1], sample_path
    _, _, train_path, predict_path = max(
        pairs,
        key=lambda item: (item[1], -item[0], len(frames[item[2]])),
    )
    return frames, train_path, predict_path, sample_path


def _join_training_targets(
    paths: list[Path],
    frames: dict[Path, pd.DataFrame],
    train_path: Path,
    predict_path: Path,
    sample_path: Path | None,
) -> Path | None:
    """Write the training table of a competition that ships its targets apart from its features.

    Args:
        paths: Every table file found beneath the dataset root.
        frames: The tables that were read, by path; those read here and the
            written table are added.
        train_path: Training table chosen by its file name.
        predict_path: Prediction table chosen by its file name.
        sample_path: Sample submission, when the competition ships one.

    Returns:
        The written training table, or nothing when the competition ships its
        targets in the table that holds its training features.

    Raises:
        ValueError: A file named like the written table already holds other rows.

    The layout is accepted only when nothing else can be meant. The table
    chosen by its name must be unusable alone: it holds no column the
    prediction table lacks, or at most one column of the prediction table.
    Among the tables whose file names state the training role, one holds the features:
    the one with the most columns of the prediction table, at least two, and
    no column of its own. Exactly one other holds the targets: every output
    column of the sample submission, or with no sample a column the
    prediction table lacks, beside one or more columns of the features table
    that give each of its rows a distinct value. Those shared columns are
    compared as text, and each training row is given the targets of the row
    they match. A training row that matches none has no target and is left
    out of training like any other unlabeled row.
    """
    predicted = [str(column) for column in frames[predict_path].columns]

    def shared(path: Path) -> int:
        return sum(str(column) in predicted for column in frames[path].columns)

    if 2 <= shared(train_path) < frames[train_path].shape[1]:
        return None
    # A table this function wrote on an earlier discovery is written again, not read.
    named = [
        path
        for path in paths
        if path not in {predict_path, sample_path}
        and path.name != _JOINED_ROWS_NAME
        and _states_role(path, _TRAIN_NAMES) is not None
    ]
    if len(named) < 2:
        return None
    for path in named:
        if path not in frames:
            frames[path] = read_table(path)
    features_path = max(named, key=lambda path: (shared(path), -len(path.parts), str(path)))
    features = frames[features_path]
    if shared(features_path) < 2 or shared(features_path) != features.shape[1]:
        return None
    outputs: list[str] = []
    if sample_path is not None:
        outputs = [str(column) for column in frames[sample_path] if str(column) not in predicted]
    labeled: list[tuple[Path, list[str], list[str]]] = []
    for path in named:
        if path == features_path:
            continue
        columns = [str(column) for column in frames[path].columns]
        keys = [column for column in columns if column in features.columns]
        targets = outputs or [column for column in columns if column not in predicted]
        if keys and targets and set(targets) <= set(columns) and not set(targets) & set(keys):
            labeled.append((path, keys, targets))
    if len(labeled) != 1:
        return None
    labels_path, keys, targets = labeled[0]
    labels = read_table(labels_path, text_columns=keys, class_columns=targets)
    labels = labels.loc[:, [*keys, *targets]]
    if labels[keys].isna().any(axis=None) or labels.duplicated(subset=keys).any():
        return None
    rows = read_table(features_path, text_columns=keys).merge(labels, on=keys, how="left")
    path = features_path.with_name(_JOINED_ROWS_NAME)
    temporary = path.with_name(f".{path.name}.tmp")
    rows.to_csv(temporary, index=False)
    if path.exists() and file_sha256(path) != file_sha256(temporary):
        temporary.unlink()
        raise ValueError(f"{path.name} already exists and is not the joined training table")
    temporary.replace(path)
    frames[path] = read_table(path)
    return path


def _list_sample_rows(
    frames: dict[Path, pd.DataFrame],
    eligible: list[Path],
    train_path: Path | None,
    sample_path: Path | None,
) -> tuple[Path, Path] | None:
    """Write the prediction table a competition leaves out, from its sample submission.

    Args:
        frames: Every table that was read, by path; the written table is added.
        eligible: Tables other than the sample submission.
        train_path: Training table chosen by its file name, when one was.
        sample_path: Sample submission, when the competition ships one.

    Returns:
        The training and prediction paths, or nothing when the sample does not
        list rows of the training table's kind.

    The layout is accepted only when one table can be the training table: the
    one its file name states, or the only table beside the sample. The sample's
    first column must be a column of that table and give every sample row a
    distinct value. The written table holds that column alone, as text, so the
    placeholder outputs of the sample never reach a candidate.
    """
    if sample_path is None:
        return None
    if train_path is None or train_path == sample_path:
        if len(eligible) != 1:
            return None
        train_path = eligible[0]
    sample = frames[sample_path]
    if sample.empty or sample.shape[1] < 2:
        return None
    identifier = str(sample.columns[0])
    if identifier not in frames[train_path].columns:
        return None
    rows = read_table(sample_path, text_columns=(identifier,)).loc[:, [identifier]]
    if rows[identifier].isna().any() or not rows[identifier].is_unique:
        return None
    path = sample_path.with_name(_LISTED_ROWS_NAME)
    if path.exists():
        return None
    temporary = path.with_name(f".{path.name}.tmp")
    rows.to_csv(temporary, index=False)
    temporary.replace(path)
    frames[path] = read_table(path)
    return train_path, path


def _best_named_path(paths: list[Path], names: tuple[str, ...]) -> Path | None:
    """Return the table whose file name states a role, preferring earlier names.

    A stem is compared as lowercase words joined by underscores, so
    ``sampleSubmission``, ``Sample-Submission``, and ``sample_submission`` all
    name the same role. The stem excludes the format and compression suffixes,
    so ``train.csv.gz`` names the training role as ``train.csv`` does.
    """
    ranked = [
        (position, len(path.parts), path)
        for path in paths
        if (position := _states_role(path, names)) is not None
    ]
    return min(ranked)[2] if ranked else None


def _states_role(path: Path, names: tuple[str, ...]) -> int | None:
    """Return the position of the first role name a table's file name states, or nothing."""
    stem = _WORD_START.sub("_", _table_stem(path)).lower().replace("-", "_")
    for position, name in enumerate(names):
        if stem == name or stem.startswith(f"{name}_") or stem.endswith(f"_{name}"):
            return position
    return None


def _table_stem(path: Path) -> str:
    """Return a table's file name without its format and compression suffixes."""
    name = path.name
    return Path(name[:-3] if name.lower().endswith(".gz") else name).stem


def _infer_targets(
    train: pd.DataFrame,
    predict: pd.DataFrame,
    sample: pd.DataFrame | None,
) -> tuple[str, ...]:
    train_only = [column for column in train.columns if column not in predict.columns]
    if sample is not None:
        sample_targets = [
            column
            for column in sample.columns
            if column in train.columns and column not in predict.columns
        ]
        if sample_targets:
            return tuple(sample_targets)
    named = [
        column
        for column in train_only
        if column.lower() in {"target", "label", "labels", "class", "score", "y"}
    ]
    if named:
        return tuple(named)
    if len(train_only) == 1:
        return (train_only[0],)
    if not train_only:
        raise ValueError("training data has no target column absent from prediction data")
    raise ValueError(f"ambiguous target columns: {train_only}")


def _infer_ids(
    train: pd.DataFrame,
    predict: pd.DataFrame,
    sample: pd.DataFrame | None,
    targets: tuple[str, ...],
) -> tuple[str, ...]:
    common = [
        column for column in predict.columns if column in train.columns and column not in targets
    ]
    if sample is not None:
        spelled = [str(column) for column in sample.columns]
        sample_ids = [column for column in common if sample_spelling(column, spelled) is not None]
        named_sample_ids = [column for column in sample_ids if _looks_like_id(column)]
        if named_sample_ids:
            return tuple(named_sample_ids)
        unique_sample_ids = [
            column for column in sample_ids if sample[sample_spelling(column, spelled)].is_unique
        ]
        if len(unique_sample_ids) == 1:
            return (unique_sample_ids[0],)
    named = [column for column in common if _looks_like_id(column)]
    if named:
        return tuple(named)
    unique = [column for column in common if train[column].is_unique and predict[column].is_unique]
    if len(unique) == 1:
        return (unique[0],)
    raise ValueError("could not infer a stable ID column")


def _prediction_identifier(
    train: pd.DataFrame,
    predict: pd.DataFrame,
    sample: pd.DataFrame | None,
    targets: tuple[str, ...],
) -> str | None:
    """Recognize an identifier the prediction table and sample hold but training rows lack.

    Args:
        train: Labeled training rows.
        predict: Prediction table.
        sample: Sample submission, when the competition ships one.
        targets: Inferred target columns.

    Returns:
        The prediction table's identifier column, or nothing when the training
        table shares an identifier with the sample.

    Some competitions number only the rows to be predicted. The layout is
    accepted when exactly one prediction column is named by the sample, the
    training table lacks it, and it gives every prediction row a distinct
    value. Training rows are then identified by their position in the file,
    which no submission ever reports.
    """
    if sample is None:
        return None
    spelled = [str(column) for column in sample.columns]
    named = [
        column
        for column in predict.columns
        if column not in targets and sample_spelling(column, spelled) is not None
    ]
    if len(named) != 1 or named[0] in train.columns:
        return None
    values = predict[named[0]]
    if values.isna().any() or not values.is_unique:
        return None
    return str(named[0])


def sample_spelling(column: str, sample_columns: Sequence[str]) -> str | None:
    """Find the sample submission's name for a column of the competition's tables.

    Args:
        column: Column name as the training and prediction tables write it.
        sample_columns: Column names of the sample submission.

    Returns:
        The same name when the sample holds it. Otherwise the one sample
        column that differs only in letter case or punctuation, such as ``ID``
        for ``id`` or ``passenger_id`` for ``PassengerId``. Nothing when no
        sample column, or more than one, is spelled that way.
    """
    if column in sample_columns:
        return column
    key = _name_key(column)
    matches = [name for name in sample_columns if key and _name_key(name) == key]
    return matches[0] if len(matches) == 1 else None


def _name_key(column: str) -> str:
    """Reduce a column name to its letters and digits in one case."""
    return "".join(character for character in column.casefold() if character.isalnum())


def _row_numbering(
    train: pd.DataFrame,
    predict: pd.DataFrame,
    sample: pd.DataFrame | None,
    targets: tuple[str, ...],
) -> tuple[str, Literal[0, 1]] | None:
    """Recognize a sample submission that numbers rows the tables do not identify.

    Args:
        train: Labeled training rows.
        predict: Prediction table.
        sample: Sample submission, when the competition ships one.
        targets: Inferred target columns.

    Returns:
        The sample's identifier column and the number of its first row, or
        nothing when the tables carry an identifier of their own.

    Some competitions ship training and prediction tables with no identifier
    and a sample submission whose first column counts the prediction rows. The
    layout is accepted only when nothing else can be meant: no sample column is
    in the prediction table, the first one is in neither table and is not a
    target under another spelling, and it holds one whole number per
    prediction row, ascending by one from zero or one.
    """
    if sample is None or sample.empty or len(sample) != len(predict):
        return None
    if any(column in predict.columns for column in sample.columns):
        return None
    column = str(sample.columns[0])
    spelled = {str(name).lower() for name in (*train.columns, *targets)}
    if column.lower() in spelled:
        return None
    values = sample[column]
    if not pd.api.types.is_integer_dtype(values):
        return None
    first = int(values.iloc[0])
    if first not in (0, 1) or not np.array_equal(
        values.to_numpy(), np.arange(first, first + len(values))
    ):
        return None
    return column, (0 if first == 0 else 1)


def _counts_rows(column: str, train: pd.DataFrame, predict: pd.DataFrame) -> bool:
    """Report whether a column with a blank header only counts the rows of each table.

    A table saved with its row index has a first column with no name, which is
    read as ``Unnamed: 0`` and rises by one from row to row. It records where a
    row sits in its file, and it continues past every training value in the
    prediction table, so it is not a measurement a model can learn from.
    """
    if _UNNAMED_COLUMN.fullmatch(column) is None:
        return False
    for frame in (train, predict):
        values = frame[column]
        if not pd.api.types.is_integer_dtype(values) or len(values) < 2:
            return False
        if not bool((np.diff(values.to_numpy()) == 1).all()):
            return False
    return True


def _layout_notes(
    identifier: str,
    train_path: Path,
    predict_path: Path,
    image_identifier_suffix: str | None,
    identifier_feature: str | None,
) -> tuple[str, ...]:
    """Describe the tables discovery wrote and what it derived from the identifier."""
    notes: tuple[str, ...] = ()
    if train_path.name == _JOINED_ROWS_NAME:
        notes = (
            "the competition ships its training targets in a table of their own, so each "
            "training row was given the targets of the row it matches there",
        )
    if predict_path.name == _LISTED_ROWS_NAME:
        notes = (
            *notes,
            "the competition ships no prediction table, so the rows to predict are those "
            "its sample submission lists",
        )
    if image_identifier_suffix is not None:
        notes = (
            *notes,
            f"each row's image is named by {identifier!r}"
            + (f" followed by {image_identifier_suffix!r}" if image_identifier_suffix else ""),
        )
    if identifier_feature is not None:
        notes = (
            *notes,
            f"the identifier {identifier!r} is a date or time, which candidates also read "
            f"as the feature {identifier_feature!r}",
        )
    return notes


def _timestamp_identifier(
    train: pd.DataFrame, predict: pd.DataFrame, id_columns: tuple[str, ...]
) -> str | None:
    """Name the feature that repeats an identifier holding dates or times.

    Args:
        train: Training table as it was read.
        predict: Prediction table as it was read.
        id_columns: Identifier columns of a tabular task; none for any other.

    Returns:
        The identifier's name followed by ``_time``, or nothing when the rows
        have more than one identifier, it is not a date or time in both
        tables, or a column already has that name.
    """
    if len(id_columns) != 1:
        return None
    identifier = id_columns[0]
    for frame in (train, predict):
        if identifier not in frame.columns or parse_timestamps(frame[identifier]) is None:
            return None
    name = f"{identifier}_time"
    return None if name in train.columns or name in predict.columns else name


def _looks_like_id(column: str) -> bool:
    normalized = column.lower().replace("-", "_").replace(" ", "_")
    return normalized in _ID_NAMES or normalized.endswith("_id")


def _image_directories(root: Path) -> dict[Path, frozenset[str]]:
    """Return each directory that holds images, with the suffixes its images are written with.

    Directories are relative to ``root``, which is the empty path for itself.
    """
    found: dict[Path, set[str]] = {}
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES:
            found.setdefault(path.parent.relative_to(root), set()).add(path.suffix)
    return {directory: frozenset(suffixes) for directory, suffixes in found.items()}


def _infer_images(
    root: Path,
    paths: tuple[Path, Path],
    frames: tuple[pd.DataFrame, pd.DataFrame],
    features: tuple[str, ...],
    id_columns: tuple[str, ...],
) -> tuple[str | None, str | None, str | None, str | None]:
    """Find the images of the training and prediction rows, however they are named.

    Args:
        root: Dataset root the image directories are relative to.
        paths: Training and prediction tables.
        frames: The same two tables as they were read.
        features: Feature columns, any of which may list image files.
        id_columns: Identifier columns the tables hold; none when rows are numbered.

    Returns:
        The image column, the suffix that turns an identifier into an image's
        file name when no column lists the files, and the training and
        prediction image directories. Every value is nothing for a dataset
        without images. With a suffix, the image column is a name neither table
        uses, for the column added when a table is loaded.
    """
    directories = _image_directories(root)
    column, train_root, predict_root = _infer_image_layout(root, *frames, features, directories)
    if column is not None or not directories:
        return column, None, train_root, predict_root
    named = _infer_identifier_images(root, *paths, id_columns, directories)
    if named is None:
        return None, None, None, None
    taken = {str(name) for frame in frames for name in frame.columns}
    column = next((name for name in _IMAGE_COLUMN_NAMES if name not in taken), None)
    if column is None:
        return None, None, None, None
    return column, *named


def _infer_image_layout(
    root: Path,
    train: pd.DataFrame,
    predict: pd.DataFrame,
    features: tuple[str, ...],
    directories: dict[Path, frozenset[str]],
) -> tuple[str | None, str | None, str | None]:
    for column in features:
        train_root = _infer_image_root(root, train[column], directories)
        predict_root = _infer_image_root(root, predict[column], directories)
        if train_root is not None and predict_root is not None:
            return column, train_root, predict_root
    return None, None, None


def _infer_identifier_images(
    root: Path,
    train_path: Path,
    predict_path: Path,
    id_columns: tuple[str, ...],
    directories: dict[Path, frozenset[str]],
) -> tuple[str, str, str] | None:
    """Recognize images named after the row identifier instead of listed in a column.

    Args:
        root: Dataset root the image directories are relative to.
        train_path: Training table.
        predict_path: Prediction table.
        id_columns: Inferred identifier columns.
        directories: Directories that hold images, with their images' suffixes.

    Returns:
        The suffix that turns an identifier into its image's file name, then the
        training and prediction image directories. Nothing when the rows have
        more than one identifier column or their identifiers name no images.

    An image competition usually identifies each row by its image: ``0a1b`` for
    ``train/0a1b.png``, or ``0a1b.png`` itself. The identifiers are read as
    text, because a name such as ``00042`` read as a number names no file. The
    empty suffix is tried first, then each suffix the images are written with.
    """
    if len(id_columns) != 1:
        return None
    identifier = id_columns[0]
    names = [
        read_table(path, text_columns=(identifier,))[identifier].dropna().astype(str)
        for path in (train_path, predict_path)
    ]
    suffixes = sorted({suffix for found in directories.values() for suffix in found})
    for suffix in ("", *suffixes):
        train_root = _infer_image_root(root, names[0] + suffix, directories)
        predict_root = _infer_image_root(root, names[1] + suffix, directories)
        if train_root is not None and predict_root is not None:
            return suffix, train_root, predict_root
    return None


def _infer_image_root(
    root: Path, series: pd.Series, directories: dict[Path, frozenset[str]]
) -> str | None:
    values = series.dropna().astype(str).head(32)
    if values.empty or not all(value.lower().endswith(tuple(_IMAGE_SUFFIXES)) for value in values):
        return None
    matches = [
        directory
        for directory in sorted({Path(""), *directories})
        if sum((root / directory / value).is_file() for value in values) / len(values) >= 0.8
    ]
    if len(matches) != 1:
        return None
    return matches[0].as_posix() if matches[0] != Path("") else ""


def _infer_text_column(train: pd.DataFrame, features: tuple[str, ...]) -> str | None:
    candidates: list[tuple[float, float, str]] = []
    for column in features:
        series = train[column].dropna()
        if series.empty or not (pd.api.types.is_string_dtype(series) or series.dtype == object):
            continue
        text = series.astype(str)
        median_length = float(text.str.len().median())
        median_words = float(text.str.split().str.len().median())
        unique_ratio = float(text.nunique(dropna=True) / len(text))
        normalized = column.lower().replace("-", "_").replace(" ", "_")
        named_text = normalized in _TEXT_NAMES or any(
            normalized.endswith(f"_{suffix}") for suffix in _TEXT_NAMES
        )
        if median_length >= 20.0 and unique_ratio >= 0.2 and (named_text or median_words >= 5.0):
            candidates.append((median_length, unique_ratio, column))
    return max(candidates)[2] if candidates else None


def _infer_task(targets: pd.DataFrame, metric_id: str | None) -> TaskKind:
    declared = _metric_task(metric_id)
    if declared is not None:
        return declared
    if targets.shape[1] != 1:
        numeric = all(pd.api.types.is_numeric_dtype(targets[column]) for column in targets)
        return TaskKind.REGRESSION if numeric else TaskKind.CLASSIFICATION
    target = targets.iloc[:, 0].dropna()
    if not pd.api.types.is_numeric_dtype(target):
        return TaskKind.CLASSIFICATION
    unique_count = int(target.nunique(dropna=True))
    classification_limit = max(20, math.ceil(math.sqrt(max(len(target), 1))))
    if unique_count <= classification_limit and unique_count / max(len(target), 1) <= 0.2:
        return TaskKind.CLASSIFICATION
    return TaskKind.REGRESSION


def _metric_task(metric_id: str | None) -> TaskKind | None:
    """Return the task a trusted metric implies, or nothing when it implies none."""
    normalized = (metric_id or "").lower().replace("_", "").replace("-", "")
    normalized = {"rocauc": "auc"}.get(normalized, normalized)
    for metric in MetricId:
        if metric.value.lower() != normalized:
            continue
        kind = metric_spec(metric).prediction_kind
        if kind is PredictionKind.CONTINUOUS:
            return TaskKind.REGRESSION
        if kind in {PredictionKind.LABEL, PredictionKind.PROBABILITY}:
            return TaskKind.CLASSIFICATION
    return None


def _class_labels(targets: pd.DataFrame) -> tuple[str, ...]:
    """Return the classes of the targets, in sorted order.

    Raises:
        ValueError: Several class targets do not each hold the same two classes,
            which is the only form in which they can be scored together.
    """
    columns = [sorted(set(targets[column].dropna().astype(str))) for column in targets]
    if len(columns) > 1 and (len(columns[0]) != 2 or any(other != columns[0] for other in columns)):
        raise ValueError(
            "several class targets must each hold the same two classes; found "
            + ", ".join(
                f"{name!r}: {len(labels)} classes"
                for name, labels in zip(targets.columns, columns, strict=True)
            )[:500]
        )
    return tuple(sorted({label for labels in columns for label in labels}))


def _asset(root: Path, path: Path, frame: pd.DataFrame) -> DataAsset:
    return DataAsset(
        path=path.relative_to(root).as_posix(),
        sha256=file_sha256(path),
        size_bytes=path.stat().st_size,
        row_count=len(frame),
        columns=tuple(str(column) for column in frame.columns),
    )


def _discover_image_directories(root: Path, *, metric_id: str | None) -> DatasetManifest:
    image_paths = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
    )
    if not image_paths:
        raise FileNotFoundError("no CSV, Parquet, or image data found")
    raise ValueError(
        "image directory datasets require a label table; class-folder labels are not accepted "
        "because no unlabeled prediction-row ID contract can be proven"
    )
