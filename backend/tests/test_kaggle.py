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
    _CompetitionPayload,
    _parse_file_listing,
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


@pytest.mark.parametrize(
    ("name", "metric"),
    [
        ("Area Under Receiver Operating Characteristic Curve", EvaluationMetric.AUC),
        ("MulticlassLoss", EvaluationMetric.LOG_LOSS),
        ("Root Mean Square Error", EvaluationMetric.RMSE),
        ("Root Mean Square Logarithmic Error", EvaluationMetric.RMSLE),
        ("Matthews Correlation Coefficient", EvaluationMetric.MCC),
        ("Balanced Accuracy", EvaluationMetric.BALANCED_ACCURACY),
        ("Quadratic Weighted Kappa", EvaluationMetric.QWK),
        ("Mean Squared Error", EvaluationMetric.MSE),
        ("R2 Score", EvaluationMetric.R2),
        ("Coefficient of Determination", EvaluationMetric.R2),
        ("Mean Absolute Percentage Error", EvaluationMetric.MAPE),
        ("Symmetric Mean Absolute Percentage Error", EvaluationMetric.SMAPE),
    ],
)
def test_metric_aliases_cover_kaggle_display_names(name: str, metric: EvaluationMetric) -> None:
    assert parse_metric(name) is metric


def test_parsed_competition_takes_its_direction_from_the_metric() -> None:
    assert EvaluationMetric.R2.direction == "maximize"
    assert EvaluationMetric.MCC.direction == "maximize"
    assert EvaluationMetric.SMAPE.direction == "minimize"
    assert EvaluationMetric.LOG_LOSS.direction == "minimize"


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


def test_listing_payloads_accept_camel_and_snake_case_fields() -> None:
    camel = _CompetitionPayload.model_validate(
        {
            "ref": "real-slug",
            "title": "Title",
            "evaluationMetric": "AUC",
            "deadline": "2027-01-01T00:00:00Z",
            "maxTeamSize": 3,
        }
    )
    snake = _CompetitionPayload.model_validate(
        {
            "ref": "real-slug",
            "title": "Title",
            "evaluation_metric": "AUC",
            "deadline": "2027-01-01T00:00:00Z",
            "max_team_size": 3,
        }
    )
    submission = _SubmissionPayload.model_validate(
        {"ref": 7, "fileName": "submission.csv", "hasPublicScore": True, "publicScore": "0.91"}
    )

    assert camel == snake and camel.max_team_size == 3
    assert submission.has_public_score and submission.public_score == 0.91


def test_file_listings_expose_the_next_page_token_in_either_shape() -> None:
    paged = _parse_file_listing(
        {"files": [{"name": "train.csv"}, {"nameNullable": "test.csv"}], "nextPageToken": "abc"}
    )
    last = _parse_file_listing({"files": [{"name": "sample_submission.csv"}], "nextPageToken": ""})
    bare = _parse_file_listing([{"name": "train.csv"}])

    assert [item.name for item in paged.files] == ["train.csv", "test.csv"]
    assert paged.next_page_token == "abc"
    assert not last.next_page_token and bare.next_page_token is None
