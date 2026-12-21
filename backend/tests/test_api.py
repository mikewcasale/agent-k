"""Verify the authenticated API surface without substituting service dependencies.

(c) Mike Casale 2026.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import os

import pytest
from fastapi.testclient import TestClient

from agent_k.api import create_app
from agent_k.config import MAX_MISSION_EVOLUTION_ROUNDS
from agent_k.intent import parse_mission_intent

__all__ = ()

REQUIRED_ROUTES = {
    "/health",
    "/ready",
    "/agentic_generative_ui/",
    "/api/competitions/fetch",
    "/api/competitions/search",
    "/api/mission/best-results",
    "/api/mission/start",
    "/api/mission/{mission_id}/abort",
    "/api/mission/{mission_id}/pause",
    "/api/mission/{mission_id}/resume",
    "/api/mission/{mission_id}/status",
    "/api/mission/{mission_id}/stream",
    "/api/worker/v1/jobs/claim",
    "/api/worker/v1/jobs/{job_id}/artifacts/upload-url",
    "/api/worker/v1/jobs/{job_id}/artifacts/{artifact_id}/complete",
    "/api/worker/v1/jobs/{job_id}/artifacts/{artifact_id}/download-url",
    "/api/worker/v1/jobs/{job_id}/complete",
    "/api/worker/v1/jobs/{job_id}/control",
    "/api/worker/v1/jobs/{job_id}/events",
    "/api/worker/v1/jobs/{job_id}/fail",
    "/api/worker/v1/jobs/{job_id}/heartbeat",
    "/api/worker/v1/jobs/{job_id}/snapshots",
    "/api/worker/v1/jobs/{job_id}/snapshots/{snapshot_id}",
    "/api/worker/v1/migrations",
    "/api/worker/v1/migrations/{migration_id}",
    "/api/worker/v1/migrations/{migration_id}/complete",
}


def test_openapi_exposes_the_versioned_authenticated_contract() -> None:
    """Keep browser and worker route names stable across the flat migration."""
    schema = create_app().openapi()
    paths = schema["paths"]
    assert REQUIRED_ROUTES <= paths.keys()
    assert paths["/api/mission/start"]["post"]["responses"].get("202") is not None
    assert paths["/api/worker/v1/migrations"]["post"]["responses"].get("201") is not None
    assert (
        paths["/api/worker/v1/migrations/{migration_id}/complete"]["post"]["responses"].get("202")
        is not None
    )


def test_openapi_uses_camel_case_wire_fields() -> None:
    """Protect the existing frontend and worker JSON field contract."""
    schemas = create_app().openapi()["components"]["schemas"]
    assert "missionId" in schemas["MissionStartResponse"]["properties"]
    assert "leaseId" in schemas["HeartbeatRequest"]["properties"]
    assert "finalEventSequence" in schemas["CompleteJobRequest"]["properties"]
    assert "evolutionIterations" in schemas["MissionResultPayload"]["properties"]
    criteria_fields = schemas["MissionCriteria"]["properties"]
    assert {
        "allowSubmission",
        "enableKumo",
        "evolutionModels",
        "maxEvolutionRounds",
        "minEvolutionIterations",
        "targetCompetitionTypes",
    } <= criteria_fields.keys()


def _chat(text: str) -> list[dict[str, object]]:
    return [{"role": "user", "parts": [{"type": "text", "text": text}]}]


@pytest.mark.parametrize(
    ("text", "field", "expected"),
    [
        (
            "start a kaggle mission with 500 iterations",
            "max_evolution_rounds",
            MAX_MISSION_EVOLUTION_ROUNDS,
        ),
        ("find a kaggle competition with at least 0 days left", "min_days_remaining", 1),
        ("join a kaggle competition and reach the top 150%", "target_leaderboard_percentile", 1.0),
        ("find a kaggle competition with 3 weeks left", "min_days_remaining", 21),
    ],
)
def test_chat_numbers_outside_the_criteria_limits_start_a_mission_at_the_limit(
    text: str, field: str, expected: float
) -> None:
    intent = parse_mission_intent(_chat(text))

    assert intent.is_mission
    assert intent.criteria is not None
    assert getattr(intent.criteria, field) == expected
    assert intent.competition_id is None


@pytest.mark.parametrize(
    ("text", "slug"),
    [
        (
            "Run a mission on https://www.kaggle.com/competitions/playground-series-s5e3/overview",
            "playground-series-s5e3",
        ),
        ("enter kaggle.com/c/Titanic for 30 rounds", "titanic"),
        ("start https://www.kaggle.com/competitions/30-days-of-ml", "30-days-of-ml"),
    ],
)
def test_chat_mission_keeps_the_linked_competition_and_ignores_the_words_of_its_link(
    text: str, slug: str
) -> None:
    intent = parse_mission_intent(_chat(text))
    unlinked = parse_mission_intent(_chat("start a kaggle mission"))

    assert intent.competition_id == slug
    assert intent.criteria is not None and unlinked.criteria is not None
    assert intent.criteria.target_competition_types == unlinked.criteria.target_competition_types
    assert intent.criteria.min_days_remaining == unlinked.criteria.min_days_remaining
    assert intent.criteria.max_evolution_rounds == (30 if "30 rounds" in text else 100)
    assert not parse_mission_intent(_chat("what is kaggle.com/c/titanic")).is_mission


@pytest.mark.skipif(
    not all(
        os.getenv(name)
        for name in (
            "AGENT_K_DATABASE_URL",
            "AGENT_K_GATEWAY_SECRET",
            "AGENT_K_WORKER_TOKEN",
        )
    ),
    reason="requires the configured real PostgreSQL API runtime",
)
def test_configured_runtime_starts_against_real_postgresql() -> None:
    """Exercise the actual lifespan and database migrations when configured."""
    with TestClient(create_app()) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}
