"""Validate Kaggle boundary normalization without simulated service responses.

(c) Mike Casale 2026.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import base64

import httpx
import pytest
from pydantic import SecretStr

from agent_k.kaggle import (
    KaggleAuth,
    KaggleSettings,
    _plain_text,
    _SubmissionPayload,
    parse_metric,
    validate_slug,
)
from agent_k.models import EvaluationMetric, MissionCriteria

__all__ = ()


@pytest.mark.parametrize("metric", ["MAP", "NDCG", "Root Mean Squared Percentage Error", ""])
def test_unknown_metrics_cannot_become_accuracy(metric: str) -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        parse_metric(metric)


@pytest.mark.parametrize(
    "value", ["../dataset", "https://example.com/competitions/a", "a/b", "a?b"]
)
def test_slug_rejects_paths_and_other_domains(value: str) -> None:
    with pytest.raises(ValueError):
        validate_slug(value)


def test_metric_distinguishes_log_loss_and_logarithmic_regression() -> None:
    assert parse_metric("Logarithmic Loss") is EvaluationMetric.LOG_LOSS
    assert parse_metric("Root Mean Squared Logarithmic Error") is EvaluationMetric.RMSLE


def test_metric_accepts_kaggle_categorization_accuracy_name() -> None:
    assert parse_metric("Categorization Accuracy") is EvaluationMetric.ACCURACY


def test_mission_rejects_conflicting_constraints() -> None:
    with pytest.raises(ValueError, match="both targeted and excluded"):
        MissionCriteria(
            target_domains=frozenset({"tabular"}), exclude_domains=frozenset({"tabular"})
        )


def test_settings_require_one_complete_credential_form(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("KAGGLE_API_TOKEN", "KAGGLE_KEY", "KAGGLE_API_KEY", "KAGGLE_USERNAME"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match="KAGGLE_API_TOKEN"):
        KaggleSettings(_env_file=None, username="competitor")  # type: ignore[call-arg]


def test_access_token_is_sent_as_bearer_only_to_the_kaggle_host() -> None:
    auth = KaggleAuth(
        KaggleSettings(_env_file=None, api_token=SecretStr("KGAT_example"))  # type: ignore[call-arg]
    )
    api_request = httpx.Request("GET", "https://www.kaggle.com/api/v1/competitions/list")
    storage_request = httpx.Request("GET", "https://storage.googleapis.com/kaggle/train.csv")

    next(auth.auth_flow(api_request))
    next(auth.auth_flow(storage_request))

    assert api_request.headers["Authorization"] == "Bearer KGAT_example"
    assert "Authorization" not in storage_request.headers


def test_legacy_credentials_use_basic_authentication() -> None:
    auth = KaggleAuth(
        KaggleSettings(  # type: ignore[call-arg]
            _env_file=None, username="competitor", api_key=SecretStr("legacy-key")
        )
    )
    request = httpx.Request("GET", "https://www.kaggle.com/api/v1/competitions/list")

    next(auth.auth_flow(request))

    expected = base64.b64encode(b"competitor:legacy-key").decode()
    assert request.headers["Authorization"] == f"Basic {expected}"


@pytest.mark.parametrize(
    ("fields", "state", "score"),
    [
        ({"status": "PENDING", "publicScore": ""}, "pending", None),
        ({"status": "COMPLETE", "publicScore": "0.78229"}, "complete", 0.78229),
        ({"status": "SubmissionStatus.COMPLETE", "publicScore": "0.5"}, "complete", 0.5),
        ({"status": "SUBMISSION_STATUS_ERROR"}, "error", None),
        ({"status": 1, "publicScore": 0.5}, "complete", 0.5),
        ({"hasPublicScore": True, "publicScore": 0.91}, "complete", 0.91),
        ({"errorDescription": "Wrong number of rows"}, "error", None),
        ({"publicScore": "nan"}, "pending", None),
        ({}, "pending", None),
    ],
)
def test_submission_state_follows_current_and_legacy_response_fields(
    fields: dict[str, object], state: str, score: float | None
) -> None:
    payload = _SubmissionPayload.model_validate({"ref": 41, "fileName": "submission.csv", **fields})

    assert payload.state() == state
    assert payload.publicScore == score


def test_page_markup_reduces_to_bounded_visible_text() -> None:
    text = _plain_text(
        "<h2>Rules</h2><script>track()</script><p>External data:&nbsp;<b>not</b> allowed.</p>"
        + "<p>filler</p>" * 5_000
    )

    assert text.startswith("Rules External data: not allowed.")
    assert "track()" not in text
    assert len(text) <= 6_003
