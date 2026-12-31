"""Validate Kaggle boundary normalization without simulated service responses.

(c) Mike Casale 2026.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import base64
import zipfile
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr, ValidationError
from sklearn.datasets import load_diabetes

from agent_k.kaggle import (
    KaggleAuth,
    KaggleSettings,
    _CompetitionPayload,
    _PagePayload,
    _parse_competition,
    _parse_file_listing,
    _SubmissionListing,
    _SubmissionPayload,
    page_text,
    parse_metric,
    served_compressed,
    validate_slug,
)
from agent_k.models import EvaluationMetric, MissionCriteria

__all__ = ()


@pytest.mark.parametrize("metric", ["MAP", "NDCG", "Root Mean Squared Percentage Error", ""])
def test_unknown_metrics_cannot_become_accuracy(metric: str) -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        parse_metric(metric)


@pytest.mark.parametrize(
    "value",
    [
        "../dataset",
        "https://example.com/competitions/a",
        "http://www.kaggle.com/competitions/a",
        "https://www.kaggle.com/datasets/a",
        "https://www.kaggle.com/competitions/",
        "https://www.kaggle.com/competitions/a_b/data",
        "a/b",
        "a?b",
    ],
)
def test_slug_rejects_paths_and_other_domains(value: str) -> None:
    with pytest.raises(ValueError):
        validate_slug(value)


@pytest.mark.parametrize(
    "value",
    [
        "real-slug",
        "https://www.kaggle.com/competitions/real-slug",
        "https://www.kaggle.com/competitions/real-slug/",
        "https://www.kaggle.com/competitions/real-slug/overview",
        "https://www.kaggle.com/competitions/real-slug/data?select=train.csv",
        "https://kaggle.com/competitions/real-slug/leaderboard#team",
        "https://www.kaggle.com/c/real-slug",
    ],
)
def test_slug_is_read_from_the_address_of_any_competition_page(value: str) -> None:
    assert validate_slug(value) == "real-slug"


def test_metric_distinguishes_log_loss_and_logarithmic_regression() -> None:
    assert parse_metric("Logarithmic Loss") is EvaluationMetric.LOG_LOSS
    assert parse_metric("Root Mean Squared Logarithmic Error") is EvaluationMetric.RMSLE


def test_metric_accepts_kaggle_categorization_accuracy_name() -> None:
    assert parse_metric("Categorization Accuracy") is EvaluationMetric.ACCURACY


@pytest.mark.parametrize(
    ("name", "metric"),
    [
        ("Area Under Receiver Operating Characteristic Curve", EvaluationMetric.AUC),
        (
            "Mean Columnwise Area Under Receiver Operating Characteristic Curve",
            EvaluationMetric.AUC,
        ),
        ("Mean Column-wise ROC AUC", EvaluationMetric.AUC),
        ("MCAUC", EvaluationMetric.AUC),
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
    # Kaggle omits the flag for a competition the account has not joined.
    assert not _parse_competition(camel).user_has_entered
    for name in ("userHasEntered", "user_has_entered"):
        joined = _CompetitionPayload.model_validate({**camel.model_dump(), name: True})
        assert _parse_competition(joined).user_has_entered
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
    assert _parse_competition(payload).accepts_file_submissions is accepted


def test_competition_pages_are_reduced_to_the_text_a_reader_sees() -> None:
    page = _PagePayload.model_validate(
        {
            "name": "evaluation",
            "postTitle": "Evaluation",
            "isPublished": True,
            "mimeType": "text/html",
            "content": (
                "<h2>Metric</h2><p>Submissions are scored on the <b>root mean squared "
                "error</b> between the predicted &amp; observed value.</p>"
                "<script>track('view')</script><style>p { color: red }</style>"
                "<ul><li>id</li><li>target</li></ul>"
            ),
        }
    )

    assert page.name == "evaluation" and page.post_title == "Evaluation" and page.is_published
    assert page_text(page.content) == (
        "Metric\n"
        "Submissions are scored on the root mean squared error between the predicted & "
        "observed value.\n"
        "id\n"
        "target"
    )
    # Markdown has no markup to remove; only its spacing is collapsed.
    assert page_text("## Files\n\n\n- train.csv   the training set\n") == (
        "## Files\n- train.csv the training set"
    )
    assert page_text("<div>  </div>") == ""
    assert len(page_text("word " * 20_000)) == 50_000
    with pytest.raises(ValidationError):
        _PagePayload.model_validate({"content": "<p>unnamed</p>"})


def test_submission_listings_expose_the_next_page_token_in_either_shape() -> None:
    paged = _SubmissionListing.model_validate(
        {"submissions": [{"ref": 7}, {"ref": 8}], "nextPageToken": "abc"}
    )
    snake = _SubmissionListing.model_validate({"submissions": [], "next_page_token": "abc"})
    last = _SubmissionListing.model_validate({"submissions": [{"ref": 9}]})

    assert [item["ref"] for item in paged.submissions] == [7, 8]
    assert paged.next_page_token == snake.next_page_token == "abc"
    assert last.next_page_token is None
    with pytest.raises(ValidationError):
        _SubmissionListing.model_validate({"submissions": "none", "nextPageToken": "abc"})


def test_a_file_kaggle_serves_compressed_is_recognized_from_its_address_and_bytes(
    tmp_path: Path,
) -> None:
    table = load_diabetes(as_frame=True).frame.to_csv(index=False).encode()
    archive = tmp_path / "train.csv.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("train.csv", table)
    compressed = archive.read_bytes()[:4]
    storage = "https://storage.googleapis.com/kaggle-competitions-data/kaggle-v2/1/2"

    # The redirect address names the requested file with ".zip" added.
    assert served_compressed("train.csv", f"{storage}/train.csv.zip?X-Goog-Signature=a", compressed)
    assert served_compressed("my data.json", f"{storage}/my%20data.json.zip", compressed)
    # A text table that starts as a zip archive was compressed, whatever the address says.
    assert served_compressed("train.csv", f"{storage}/train.csv?X-Goog-Signature=a", compressed)
    # A file served as it is listed keeps its name.
    assert not served_compressed("train.csv", f"{storage}/train.csv", table[:4])
    assert not served_compressed("train.csv", f"{storage}/train.csv.zip", table[:4])
    # A file that is itself a zip container is not renamed.
    assert not served_compressed("images.zip", f"{storage}/images.zip", compressed)
    assert not served_compressed("weights.npz", f"{storage}/weights.npz", compressed)
    assert not served_compressed("", f"{storage}/.zip", compressed)
