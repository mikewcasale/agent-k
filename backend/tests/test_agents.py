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
from pydantic import BaseModel
from pydantic_ai import ModelResponse, ToolCallPart
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.openai import OpenAIChatModel
from sklearn.datasets import load_breast_cancer, load_diabetes

from agent_k.config import Settings
from agent_k.datasets import discover_dataset
from agent_k.evaluator import CandidateEngine, EvaluationResult, build_submission_spec
from agent_k.evolution import (
    EvolutionSettings,
    _fitness,
    build_system_message,
    validate_model_specs,
)
from agent_k.hints import profile_training_data, summarize_profile
from agent_k.lobbyist import (
    CompetitionSummary,
    DiscoveryResult,
    LobbyistDeps,
    _summarize,
    fallback_selection,
    lobbyist_agent,
    selection_prompt,
)
from agent_k.metrics import MetricDirection, MetricId
from agent_k.models import Competition, CompetitionType, EvaluationMetric, MissionCriteria
from agent_k.providers import resolve_model
from agent_k.scientist import (
    ResearchFinding,
    ResearchReport,
    _normalize_url,
    profile_report,
    scientist_agent,
)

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


def test_citation_matching_ignores_scheme_case_and_trailing_slash() -> None:
    assert _normalize_url("http://arxiv.org/abs/2301.00001v1") == _normalize_url(
        "https://ArXiv.org/abs/2301.00001v1/"
    )
    assert _normalize_url("https://arxiv.org/abs/1") != _normalize_url("https://arxiv.org/abs/2")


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


def _score(metric_id: MetricId, direction: MetricDirection, score: float) -> EvaluationResult:
    return EvaluationResult(
        candidate_id="candidate",
        metric_id=metric_id,
        direction=direction,
        score=score,
        row_count=92,
        predictions_sha256="0" * 64,
        validated_columns=("row_id", "target"),
        duration_seconds=1.0,
    )


def test_minimized_fitness_is_anchored_to_the_baseline_at_any_scale() -> None:
    def rmse(score: float, baseline: float | None) -> float:
        return _fitness(_score(MetricId.RMSE, MetricDirection.MINIMIZE, score), baseline)

    assert rmse(30_000.0, 30_000.0) == pytest.approx(0.65)
    assert rmse(0.02, 0.02) == pytest.approx(0.65)
    # A 3% error reduction on a large-unit target is visible at four decimals.
    assert rmse(29_100.0, 30_000.0) - rmse(30_000.0, 30_000.0) > 5e-3
    assert rmse(29_100.0, None) - rmse(30_000.0, None) < 1e-6
    assert rmse(0.0, 30_000.0) == pytest.approx(1.0)
    assert rmse(31_000.0, 30_000.0) < rmse(30_000.0, 30_000.0)
    assert 0.3 < rmse(1e12, 30_000.0) < 0.31


def test_maximized_fitness_tracks_the_bounded_metric() -> None:
    def auc(score: float) -> float:
        return _fitness(_score(MetricId.AUC, MetricDirection.MAXIMIZE, score), 0.9)

    assert auc(0.5) == pytest.approx(0.65)
    assert auc(0.91) > auc(0.9)
    assert auc(1.0) == pytest.approx(1.0)


def _competition(slug: str, *, days: int) -> Competition:
    return Competition(
        id=slug,
        title=slug.title(),
        competition_type=CompetitionType.FEATURED,
        metric=EvaluationMetric.AUC,
        deadline=datetime(2030, 1, 1, tzinfo=UTC) + timedelta(days=days),
    )


def test_selection_prompt_carries_bounded_candidates_and_criteria() -> None:
    candidates = [_competition("alpha", days=10), _competition("beta", days=40)]

    payload = json.loads(selection_prompt(MissionCriteria(min_days_remaining=9), candidates))

    assert [item["id"] for item in payload["candidates"]] == ["alpha", "beta"]
    assert payload["criteria"]["min_days_remaining"] == 9
    assert set(payload["candidates"][0]) == set(CompetitionSummary.model_fields)


def test_fallback_selection_is_deterministic_and_requires_evidence() -> None:
    candidates = [
        _competition("alpha", days=10),
        _competition("gamma", days=40),
        _competition("beta", days=40),
    ]

    assert fallback_selection(candidates).id == "gamma"
    assert fallback_selection(list(reversed(candidates))).id == "gamma"
    with pytest.raises(ValueError, match="No observed competition"):
        fallback_selection([])


async def test_selection_needs_no_tool_call_and_rejects_unobserved_ids() -> None:
    candidates = [_competition("alpha", days=10), _competition("beta", days=40)]
    answers = iter(("invented", "beta"))

    def select(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        arguments = {"competition_id": next(answers), "rationale": "Most time remaining."}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, arguments)])

    deps = LobbyistDeps(
        platform_adapter=None,  # type: ignore[arg-type]
        criteria=MissionCriteria(),
        observed={item.id: item for item in candidates},
    )
    result = await lobbyist_agent.run(
        selection_prompt(deps.criteria, candidates), deps=deps, model=FunctionModel(select)
    )

    assert result.output.competition_id == "beta"
    assert result.usage().requests == 2
    assert result.usage().tool_calls == 0


@pytest.mark.parametrize("output", [DiscoveryResult, ResearchFinding, ResearchReport])
def test_agent_output_schemas_describe_every_field(output: type[BaseModel]) -> None:
    properties = output.model_json_schema()["properties"]

    assert set(properties) == set(output.model_fields)
    assert all(field.get("description") for field in properties.values())
