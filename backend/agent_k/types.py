"""Shared lightweight domain types used by API and worker modules.

(c) Mike Casale 2026.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

from typing import Literal, TypeAliasType

__all__ = ("CompetitionId", "ErrorCategory", "MetricDirection", "RecoveryStrategy")

CompetitionId = TypeAliasType("CompetitionId", str)
"""Kaggle competition slug."""

MetricDirection = TypeAliasType("MetricDirection", Literal["maximize", "minimize"])
"""Whether a larger or a smaller metric value is better."""

ErrorCategory = TypeAliasType("ErrorCategory", Literal["transient", "recoverable", "fatal"])
"""How far an error can be recovered from."""

RecoveryStrategy = TypeAliasType(
    "RecoveryStrategy", Literal["retry", "fallback", "skip", "replan", "abort"]
)
"""Action taken in response to a classified error."""
