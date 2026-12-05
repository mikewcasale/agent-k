"""Validate agent wiring, evidence bounds, and prompt assembly without model calls.

(c) Mike Casale 2026.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.openai import OpenAIChatModel
from sklearn.datasets import load_breast_cancer, load_diabetes

from agent_k.config import Settings
from agent_k.datasets import discover_dataset
from agent_k.evaluator import CandidateEngine, EvaluationResult, build_submission_spec
from agent_k.evolution import (
    EvolutionSettings,
    _fitness,
    _rescale_checkpoint,
    build_system_message,
    validate_model_specs,
)
from agent_k.hints import profile_training_data, summarize_profile
from agent_k.lobbyist import CompetitionSummary, _summarize, default_candidate, lobbyist_agent
from agent_k.metrics import MetricDirection, MetricId
from agent_k.models import Competition, CompetitionType, EvaluationMetric
from agent_k.providers import resolve_model
from agent_k.scientist import _normalize_url, _quotes_observed_page, profile_report, scientist_agent

__all__ = ()


def test_single_model_resolves_without_a_fallback_wrapper() -> None:
    model = resolve_model("devstral:http://127.0.0.1:1/v1")

    assert isinstance(model, OpenAIChatModel)
    assert resolve_model("openai:gpt-5.2", "", "openai:gpt-5.2") == "openai:gpt-5.2"


def test_distinct_models_resolve_to_an_ordered_fallback_chain() -> None:
    model = resolve_model(
        "devstral:http://127.0.0.1:1/v1",
        "devstral:http://127.0.0.1:2/v1",
        "devstral:http://127.0.0.1:1/v1",
    )

    assert isinstance(model, FallbackModel)
    assert [str(item.base_url) for item in model.models] == [
        "http://127.0.0.1:1/v1/",
        "http://127.0.0.1:2/v1/",
    ]


def test_primary_model_is_required() -> None:
    with pytest.raises(ValueError, match="primary model"):
        resolve_model("")


def test_agent_run_budgets_are_validated_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_K_FALLBACK_MODELS", '["openrouter:a/b", "openai:gpt-5.2"]')
    monkeypatch.setenv("AGENT_K_AGENT_REQUEST_LIMIT", "7")

    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.fallback_models == ("openrouter:a/b", "openai:gpt-5.2")
    assert settings.agent_request_limit == 7
    with pytest.raises(ValueError):
        Settings(_env_file=None, agent_request_limit=0)  # type: ignore[call-arg]


def test_agents_defer_model_resolution_to_execution() -> None:
    for agent in (lobbyist_agent, scientist_agent):
        assert agent.model is None


def test_competition_summary_bounds_description_for_model_context() -> None:
    competition = Competition(
        id="real-slug",
        title="Title",
        description="word " * 1_500,
        competition_type=CompetitionType.FEATURED,
        metric=EvaluationMetric.AUC,
        deadline=datetime.now(UTC) + timedelta(days=30, hours=1),
        tags=frozenset({"tabular", "finance"}),
    )

    summary = _summarize(competition)

    assert isinstance(summary, CompetitionSummary)
    assert summary.description is not None and len(summary.description) <= 403
    assert summary.tags == ("finance", "tabular")
    assert summary.days_remaining == 30


def test_default_candidate_prefers_time_then_prize_then_identifier() -> None:
    def competition(slug: str, days: int, prize: int | None) -> Competition:
        return Competition(
            id=slug,
            title=slug,
            competition_type=CompetitionType.FEATURED,
            metric=EvaluationMetric.AUC,
            deadline=datetime.now(UTC) + timedelta(days=days, hours=1),
            prize_pool=prize,
        )

    candidates = [
        competition("short", 10, 100_000),
        competition("long-small", 40, None),
        competition("long-b", 40, 50_000),
        competition("long-a", 40, 50_000),
    ]

    assert default_candidate(candidates).id == "long-a"
    assert default_candidate(candidates[:2]).id == "long-small"
    with pytest.raises(ValueError, match="No eligible"):
        default_candidate([])


def test_citation_matching_ignores_scheme_case_and_trailing_slash() -> None:
    assert _normalize_url("http://arxiv.org/abs/2301.00001v1") == _normalize_url(
        "https://ArXiv.org/abs/2301.00001v1/"
    )
    assert _normalize_url("https://arxiv.org/abs/1") != _normalize_url("https://arxiv.org/abs/2")


def test_external_data_claim_requires_a_verbatim_observed_rule() -> None:
    pages = {"rules": "You may use external data\n that is publicly   available at no cost."}

    assert _quotes_observed_page("external data that is PUBLICLY available", pages)
    assert not _quotes_observed_page("External data is permitted by the host.", pages)
    assert not _quotes_observed_page("external data", pages)
    assert not _quotes_observed_page(None, pages)
    assert not _quotes_observed_page("external data that is publicly available", {})


def test_profile_summary_stays_bounded_for_real_training_tables() -> None:
    frame = load_breast_cancer(as_frame=True).frame
    frame.loc[frame.index[:25], "mean radius"] = None
    profile = profile_training_data(frame)

    summary = summarize_profile(profile, max_columns=5)

    assert summary["column_count"] == len(frame.columns)
    assert summary["columns_omitted"] == len(frame.columns) - 5
    assert summary["columns_with_missing_values"] == 1
    assert summary["columns"][0]["name"] == "mean radius"
    assert len(summary["columns"]) == 5


def test_profile_report_claims_no_external_evidence() -> None:
    profile = profile_training_data(load_diabetes(as_frame=True).frame)

    report = profile_report(profile, reason="UsageLimitExceeded")

    assert "UsageLimitExceeded" in report.summary
    assert report.findings == ()
    assert report.recommendations == profile.recommendations
    assert report.external_data_allowed is False


def test_evolution_prompt_states_objective_contract_and_labeled_guidance(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    frame = load_diabetes(as_frame=True).frame
    frame.insert(0, "row_id", [f"row-{index}" for index in range(len(frame))])
    frame.iloc[:350].to_csv(root / "train.csv", index=False)
    frame.iloc[350:].drop(columns="target").to_csv(root / "test.csv", index=False)
    pd.DataFrame(frame.iloc[350:][["row_id", "target"]]).to_csv(
        root / "sample_submission.csv", index=False
    )
    spec = build_submission_spec(
        discover_dataset(root, metric_id="rmse"),
        candidate_id="baseline",
        engine=CandidateEngine.LIGHTGBM,
        metric_id=MetricId.RMSE,
    )
    baseline = EvaluationResult(
        candidate_id="baseline",
        metric_id=MetricId.RMSE,
        direction=MetricDirection.MINIMIZE,
        score=53.25,
        row_count=92,
        predictions_sha256="0" * 64,
        validated_columns=("row_id", "target"),
        duration_seconds=1.0,
    )
    settings = EvolutionSettings(
        model_specs=("devstral:local",),
        guidance=("Try   monotone\nconstraints.", " ", *(f"idea {index}" for index in range(40))),
    )

    message = build_system_message(spec, baseline, settings)

    assert "rmse; lower is better" in message
    assert "53.25" in message
    assert "early_stopping_rounds" in message and "smooth_quantile" in message
    assert "Unverified research suggestions" in message
    assert "(1) Try monotone constraints." in message
    assert "idea 10" not in message
    assert "Unverified" not in build_system_message(
        spec, baseline, EvolutionSettings(model_specs=("devstral:local",))
    )


def test_fitness_resolves_relative_improvement_at_any_metric_scale() -> None:
    minimize, maximize = MetricDirection.MINIMIZE, MetricDirection.MAXIMIZE

    assert _fitness(30_000.0, minimize, 30_000.0) == pytest.approx(0.65)
    # A 3% lower error is visible at OpenEvolve's four reported decimals at every scale.
    for baseline in (0.08, 53.25, 30_000.0):
        gain = _fitness(baseline * 0.97, minimize, baseline) - _fitness(
            baseline, minimize, baseline
        )
        assert gain == pytest.approx(0.00533, abs=1e-5)
    assert _fitness(29_000.0, minimize, None) - _fitness(30_000.0, minimize, None) < 1e-6
    assert _fitness(0.0, minimize, 0.0) == pytest.approx(1.0)
    assert _fitness(0.9, maximize, 0.5) == pytest.approx(0.93)
    assert 0.3 <= _fitness(-0.2, maximize, None) <= _fitness(1e12, minimize, 5.0) + 1e-9
    assert _fitness(1e12, minimize, 5.0) > 0.05


def test_resumed_checkpoint_fitness_is_restated_from_recorded_metrics(tmp_path: Path) -> None:
    programs = tmp_path / "programs"
    programs.mkdir()
    scored = {"combined_score": 0.30002, "metric_value": 26.625, "full_evaluation": 1.0}
    (programs / "scored.json").write_text(json.dumps({"id": "scored", "metrics": scored}))
    partial = {"combined_score": 0.05, "valid": 0.0, "full_evaluation": 0.0}
    (programs / "partial.json").write_text(json.dumps({"id": "partial", "metrics": partial}))
    (programs / "torn.json").write_text("{")
    baseline = EvaluationResult(
        candidate_id="baseline",
        metric_id=MetricId.RMSE,
        direction=MetricDirection.MINIMIZE,
        score=53.25,
        row_count=92,
        predictions_sha256="0" * 64,
        validated_columns=("row_id", "target"),
        duration_seconds=1.0,
    )

    _rescale_checkpoint(tmp_path, baseline)

    restated = json.loads((programs / "scored.json").read_text())["metrics"]
    assert restated["combined_score"] == pytest.approx(0.3 + 0.7 * (2 / 3))
    assert restated["metric_value"] == 26.625
    assert json.loads((programs / "partial.json").read_text())["metrics"] == partial
    assert not list(programs.glob(".*.tmp"))


def test_unreachable_evolution_models_fail_before_the_mission_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    validate_model_specs(("devstral:local",))
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        validate_model_specs(("devstral:local", "openrouter:vendor/model"))
    with pytest.raises(ValueError, match="OpenAI-compatible"):
        validate_model_specs(("anthropic:claude-sonnet-4-6",))
    with pytest.raises(ValueError, match="At least one"):
        validate_model_specs(())
