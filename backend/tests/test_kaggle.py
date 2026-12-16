"""Validate Kaggle boundary normalization without simulated service responses.

(c) Mike Casale 2026.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import base64
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from agent_k.exceptions import SubmissionError, SubmissionNotCreatedError
from agent_k.kaggle import (
    KaggleAdapter,
    KaggleAuth,
    KaggleSettings,
    _CompetitionPayload,
    _PageListing,
    _parse_competition,
    _parse_file_listing,
    _SubmissionLimits,
    _SubmissionPayload,
    page_text,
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


@pytest.mark.parametrize(
    ("payload", "outcome", "score"),
    [
        (
            {"ref": 7, "fileName": "s.csv", "status": "COMPLETE", "publicScore": "0.91"},
            "complete",
            0.91,
        ),
        ({"ref": 7, "status": "SubmissionStatus.COMPLETE", "publicScore": "0.5"}, "complete", 0.5),
        ({"ref": 7, "status": "PENDING", "publicScore": "", "privateScore": ""}, "pending", None),
        ({"ref": 7, "status": "pending", "publicScore": None}, "pending", None),
        ({"ref": 7, "status": "ERROR", "errorDescription": "Bad columns"}, "error", None),
        ({"ref": 7, "status": "COMPLETE", "errorDescription": "Scoring failed"}, "error", None),
        (
            {"ref": 7, "fileName": "s.csv", "hasPublicScore": True, "publicScore": 0.3},
            "complete",
            0.3,
        ),
        ({"ref": 7, "fileName": "s.csv"}, "pending", None),
    ],
)
def test_submission_state_follows_each_form_of_kaggle_status_evidence(
    payload: dict[str, object], outcome: str, score: float | None
) -> None:
    submission = _SubmissionPayload.model_validate(payload)

    assert submission.outcome == outcome
    assert submission.public_score == score and submission.private_score is None


def test_submission_scores_must_be_finite_numbers() -> None:
    for score in ("nan", "inf", "not-a-score"):
        with pytest.raises(ValidationError):
            _SubmissionPayload.model_validate({"ref": 7, "publicScore": score})


def test_competition_limits_kaggle_does_not_report_keep_model_defaults() -> None:
    base = {
        "ref": "https://www.kaggle.com/competitions/real-slug",
        "evaluationMetric": "AUC",
        "deadline": "2027-01-01T00:00:00Z",
    }
    unreported = _parse_competition(
        _CompetitionPayload.model_validate(
            {**base, "title": None, "maxTeamSize": None, "maxDailySubmissions": 0}
        )
    )
    reported = _parse_competition(
        _CompetitionPayload.model_validate(
            {**base, "title": "Real", "maxTeamSize": 4, "maxDailySubmissions": 10}
        )
    )

    assert (unreported.id, unreported.title) == ("real-slug", "real-slug")
    assert (unreported.max_team_size, unreported.max_daily_submissions) == (1, 5)
    assert (reported.title, reported.max_team_size, reported.max_daily_submissions) == (
        "Real",
        4,
        10,
    )


@pytest.mark.parametrize(
    ("flags", "accepted"),
    [
        ({}, True),
        ({"isKernelsSubmissionsOnly": False, "submissionsDisabled": False}, True),
        ({"isKernelsSubmissionsOnly": True}, False),
        ({"submissionsDisabled": True}, False),
    ],
)
def test_only_competitions_that_take_a_prediction_file_are_discoverable(
    flags: dict[str, bool], accepted: bool
) -> None:
    payload = _CompetitionPayload.model_validate(
        {
            "ref": "real-slug",
            "title": "Title",
            "evaluationMetric": "AUC",
            "deadline": "2027-01-01T00:00:00Z",
            **flags,
        }
    )

    assert payload.accepts_file_submissions is accepted


def test_submission_allowance_reads_the_remaining_count_in_either_case() -> None:
    camel = _SubmissionLimits.model_validate(
        {"numToday": 5, "numTotal": 40, "numAllowedNow": 0, "limitedByTotal": True}
    )
    snake = _SubmissionLimits.model_validate({"num_allowed_now": 3})

    assert camel.num_allowed_now == 0 and camel.limited_by_total
    assert snake.num_allowed_now == 3 and not snake.limited_by_total
    with pytest.raises(ValidationError):
        _SubmissionLimits.model_validate({"numToday": 5})


async def test_submission_that_never_reaches_kaggle_is_reported_as_not_created(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "submission.csv"
    artifact.write_text("id,target\n1,0.5\n", encoding="utf-8")
    # Nothing listens on this port: the allowance cannot be read, so the attempt
    # proceeds, and reserving the upload then fails before any submission exists.
    settings = KaggleSettings(  # type: ignore[call-arg]
        _env_file=None,
        api_token=SecretStr("KGAT_example"),
        base_url="http://127.0.0.1:9/api/v1",
        max_retries=0,
    )

    async with httpx.AsyncClient() as client:
        with pytest.raises(SubmissionNotCreatedError, match="could not be uploaded") as refused:
            await KaggleAdapter(settings, client).submit("real-slug", str(artifact))

    assert isinstance(refused.value, SubmissionError)
    assert isinstance(refused.value.__cause__, httpx.TransportError)


def test_competition_page_text_drops_markup_scripts_and_excess_length() -> None:
    listing = _PageListing.model_validate(
        {
            "pages": [
                {"name": "rules", "content": None, "isPublished": True},
                {
                    "name": "evaluation",
                    "content": "<h2>Evaluation</h2><p>Scored on <b>RMSE</b> &amp; ties.</p>"
                    "<script>ignore()</script><ul><li>id -   row</li><li>price - target</li></ul>",
                },
            ]
        }
    )

    assert listing.pages[0].content is None
    assert page_text(listing.pages[1].content or "") == (
        "Evaluation\nScored on RMSE & ties.\nid - row\nprice - target"
    )
    assert page_text("## Goal\n\nPredict `y`.") == "## Goal\nPredict `y`."
    bounded = page_text("<p>" + "word " * 5_000 + "</p>", limit=100)
    assert len(bounded) <= 103 and bounded.endswith("...")
    assert _PageListing.model_validate({}).pages == []


async def test_competition_page_names_are_validated_before_any_request() -> None:
    settings = KaggleSettings(  # type: ignore[call-arg]
        _env_file=None,
        api_token=SecretStr("KGAT_example"),
        base_url="http://127.0.0.1:9/api/v1",
        max_retries=0,
    )

    async with httpx.AsyncClient() as client:
        adapter = KaggleAdapter(settings, client)
        with pytest.raises(ValueError, match="page name"):
            await adapter.get_competition_page("real-slug", "../rules")
        with pytest.raises(httpx.TransportError):
            await adapter.get_competition_page("real-slug", "rules")
