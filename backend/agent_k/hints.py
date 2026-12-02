"""Training-only dataset summaries and actionable preprocessing guidance.

(c) Mike Casale 2026.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    import pandas as pd

__all__ = ("ColumnProfile", "DatasetProfile", "profile_training_data")


class ColumnProfile(BaseModel):
    """Observable characteristics of one training column."""

    model_config = ConfigDict(frozen=True)
    name: str
    dtype: str
    missing_fraction: float = Field(ge=0, le=1)
    unique_count: int = Field(ge=0)


class DatasetProfile(BaseModel):
    """A compact profile containing no row values or hidden labels."""

    model_config = ConfigDict(frozen=True)
    rows: int = Field(ge=1)
    columns: tuple[ColumnProfile, ...]
    recommendations: tuple[str, ...]

    def describe(self, *, max_columns: int = 40) -> str:
        """Summarize the profile in bounded prompt text.

        Args:
            max_columns: Largest number of individual columns to list; the columns
                with the most missing values and distinct values are listed first.

        Returns:
            Row and column counts, dtype frequencies, and the listed columns.
        """
        dtypes: dict[str, int] = {}
        for column in self.columns:
            dtypes[column.dtype] = dtypes.get(column.dtype, 0) + 1
        ranked = sorted(
            self.columns,
            key=lambda column: (-column.missing_fraction, -column.unique_count, column.name),
        )
        listed = "; ".join(
            f"{column.name[:60]} [{column.dtype}, missing={column.missing_fraction:.3f}, "
            f"unique={column.unique_count}]"
            for column in ranked[:max_columns]
        )
        omitted = max(0, len(self.columns) - max_columns)
        return (
            f"{self.rows} rows; {len(self.columns)} columns; dtypes: "
            + ", ".join(f"{name}={count}" for name, count in sorted(dtypes.items()))
            + f". Columns: {listed}"
            + (f"; {omitted} more columns omitted." if omitted else ".")
        )


def profile_training_data(frame: pd.DataFrame) -> DatasetProfile:
    """Summarize training data without examining validation or acceptance rows."""
    if frame.empty:
        raise ValueError("Cannot profile an empty training table")
    columns = tuple(
        ColumnProfile(
            name=str(name),
            dtype=str(frame[name].dtype),
            missing_fraction=float(frame[name].isna().mean()),
            unique_count=int(frame[name].nunique()),
        )
        for name in frame.columns
    )
    hints: list[str] = []
    if any(column.missing_fraction for column in columns):
        hints.append("Fit imputation using training rows; retain missingness indicators.")
    if any(column.unique_count == 1 for column in columns):
        hints.append("Remove constant columns using a training-only variance check.")
    hints.append("Fit categorical vocabularies on training rows and handle unknown categories.")
    hints.append("Evaluate a LightGBM custom gradient and Hessian against the fixed baseline.")
    return DatasetProfile(rows=len(frame), columns=columns, recommendations=tuple(hints))
