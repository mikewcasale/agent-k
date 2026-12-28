"""Secure loading and validation for discovered AGENT-K datasets.

(c) Mike Casale 2025.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .datasets import DatasetManifest, file_sha256, labeled_rows, read_table

__all__ = (
    "DatasetBundle",
    "load_dataset",
    "read_identified_table",
    "read_table",
    "resolve_input_path",
)


@dataclass(frozen=True, slots=True)
class DatasetBundle:
    """Validated training and unlabeled prediction frames."""

    manifest: DatasetManifest
    train: pd.DataFrame
    predict: pd.DataFrame
    unlabeled_rows: int = 0
    """Rows of the training table left out of ``train`` because they lack a target."""

    @property
    def train_features(self) -> pd.DataFrame:
        """Return training features in manifest order."""
        return self.train.loc[:, list(self.manifest.feature_columns)]

    @property
    def train_targets(self) -> pd.DataFrame:
        """Return training targets in manifest order."""
        return self.train.loc[:, list(self.manifest.target_columns)]

    @property
    def predict_features(self) -> pd.DataFrame:
        """Return prediction features in manifest order."""
        return self.predict.loc[:, list(self.manifest.feature_columns)]

    @property
    def predict_ids(self) -> pd.DataFrame:
        """Return prediction IDs in manifest order."""
        return self.predict.loc[:, list(self.manifest.id_columns)]


def load_dataset(
    manifest: DatasetManifest,
    input_root: Path,
    *,
    verify_hashes: bool = True,
) -> DatasetBundle:
    """Load a manifest and enforce the train/predict trust boundary.

    Args:
        manifest: Discovered dataset contract.
        input_root: Root containing manifest-relative assets.
        verify_hashes: Whether to verify immutable asset digests.

    Returns:
        Validated frames ready for candidate training and prediction. Training
        rows that lack a target are left out and counted in ``unlabeled_rows``.
    """
    train_path = resolve_input_path(input_root, manifest.train.path)
    predict_path = resolve_input_path(input_root, manifest.predict.path)
    if verify_hashes:
        _verify_hash(train_path, manifest.train.sha256)
        _verify_hash(predict_path, manifest.predict.sha256)
    table = read_identified_table(train_path, manifest)
    predict = read_identified_table(predict_path, manifest)
    _validate_columns(manifest, table, predict)
    train = labeled_rows(table, manifest.target_columns)
    _validate_ids(manifest, train, predict)
    _validate_targets(manifest, train, predict)
    return DatasetBundle(
        manifest=manifest,
        train=train,
        predict=predict,
        unlabeled_rows=len(table) - len(train),
    )


def read_identified_table(path: Path, manifest: DatasetManifest) -> pd.DataFrame:
    """Read one of a manifest's tables with its identifier columns present as text.

    Args:
        path: Training or prediction table the manifest describes.
        manifest: Dataset contract naming the identifier columns.

    Returns:
        The table as ``read_table`` returns it. When the manifest numbers rows
        and the table holds no identifier column, the column is added first:
        the row's number in the file, counted from ``row_identifier_start``
        and written as text like every other identifier.

    Rows are numbered as the file lists them, before any are left out, so a
    prediction row's number is the one the sample submission gives it. A table
    that holds the identifier column keeps it, which is how a prediction table
    is read when only the training table lacks an identifier.

    When the manifest names each row's image after its identifier, a table
    without the image column is given it: the identifier followed by
    ``image_identifier_suffix``. When the manifest repeats an identifier
    that is a date or time as a feature, a table without that feature is given
    it too. A table that holds either column keeps it, as the tables of a
    trusted split do.
    """
    frame = read_table(path, text_columns=manifest.id_columns, class_columns=manifest.class_columns)
    column = manifest.id_columns[0]
    if manifest.row_identifier_start is not None and column not in frame.columns:
        start = manifest.row_identifier_start
        frame.insert(0, column, pd.RangeIndex(start, start + len(frame)).astype(str))
    image = manifest.image_column
    suffix = manifest.image_identifier_suffix
    if suffix is not None and image is not None and image not in frame.columns:
        frame[image] = frame[column].astype(str) + suffix
    repeated = manifest.identifier_feature
    if repeated is not None and repeated not in frame.columns:
        frame[repeated] = frame[column].astype(str)
    return frame


def resolve_input_path(root: Path, relative_path: str) -> Path:
    """Resolve a relative asset path while preventing directory traversal."""
    candidate = (root.resolve() / relative_path).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"asset escapes input root: {relative_path}") from exc
    if not candidate.is_file():
        raise FileNotFoundError(f"input asset does not exist: {relative_path}")
    return candidate


def _verify_hash(path: Path, expected: str) -> None:
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(
            f"asset digest mismatch for {path.name}: expected {expected}, got {actual}"
        )


def _validate_columns(
    manifest: DatasetManifest,
    train: pd.DataFrame,
    predict: pd.DataFrame,
) -> None:
    required_train = {
        *manifest.id_columns,
        *manifest.feature_columns,
        *manifest.target_columns,
    }
    required_predict = {*manifest.id_columns, *manifest.feature_columns}
    missing_train = required_train - set(train.columns)
    missing_predict = required_predict - set(predict.columns)
    if missing_train:
        raise ValueError(f"training data is missing columns: {sorted(missing_train)}")
    if missing_predict:
        raise ValueError(f"prediction data is missing columns: {sorted(missing_predict)}")


def _validate_ids(
    manifest: DatasetManifest,
    train: pd.DataFrame,
    predict: pd.DataFrame,
) -> None:
    for name, frame in (("training", train), ("prediction", predict)):
        ids = frame.loc[:, list(manifest.id_columns)]
        if ids.isna().any(axis=None):
            raise ValueError(f"{name} IDs contain missing values")
        if ids.duplicated().any():
            raise ValueError(f"{name} IDs are not unique")


def _validate_targets(
    manifest: DatasetManifest,
    train: pd.DataFrame,
    predict: pd.DataFrame,
) -> None:
    if train.empty:
        raise ValueError("training data has no row with a value for every target")
    exposed = [column for column in manifest.target_columns if column in predict.columns]
    if exposed:
        raise ValueError(f"prediction input exposes target columns: {exposed}")
