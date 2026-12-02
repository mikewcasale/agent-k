"""Validate agent guidance, model resolution, and evolution briefing contracts.

(c) Mike Casale 2026.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import json
import uuid

import pytest
from pydantic import ValidationError
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.openai import OpenAIChatModel
from sklearn.datasets import load_breast_cancer

from agent_k.datasets import ProblemType
from agent_k.evaluator import CandidateEngine, CandidateSpec
from agent_k.evolution import EvolutionSettings, describe_candidate_contract
from agent_k.hints import profile_training_data
from agent_k.losses import LossId
from agent_k.metrics import MetricId
from agent_k.mission import MissionState, _guidance
from agent_k.providers import get_model, openai_compatible_endpoint, resolve_model
from agent_k.scientist import ResearchFinding, ResearchReport, _citation_key
from agent_k.tabular import _lightgbm_parameters, hyperparameter_schema

__all__ = ()


def _spec(engine: CandidateEngine, problem_type: ProblemType) -> CandidateSpec:
    return CandidateSpec(
        candidate_id="contract",
        problem_type=problem_type,
        engine=engine,
        metric_id=MetricId.AUC,
        train_path="train.csv",
        predict_path="predict.csv",
        train_sha256="0" * 64,
        predict_sha256="1" * 64,
        train_row_count=450,
        predict_row_count=119,
        id_columns=("row_id",),
        target_columns=("target",),
        feature_columns=("mean radius", "mean texture"),
        class_labels=("0", "1"),
    )


@pytest.mark.parametrize(
    ("observed", "cited"),
    [
        ("http://arxiv.org/abs/2106.03253v1", "https://arxiv.org/abs/2106.03253"),
        ("http://arxiv.org/abs/2106.03253v2", "https://www.arxiv.org/abs/2106.03253v1/"),
        ("http://export.arxiv.org/abs/2106.03253", "https://arxiv.org/abs/2106.03253"),
    ],
)
def test_citations_match_across_scheme_host_alias_and_version(observed: str, cited: str) -> None:
    assert _citation_key(observed) == _citation_key(cited)


def test_citations_distinguish_different_papers() -> None:
    assert _citation_key("http://arxiv.org/abs/2106.03253") != _citation_key(
        "http://arxiv.org/abs/2106.03254"
    )


def test_profile_description_is_bounded_and_ranks_informative_columns() -> None:
    frame = load_breast_cancer(as_frame=True).frame
    frame.loc[frame.index[:57], "mean area"] = None
    profile = profile_training_data(frame)

    description = profile.describe(max_columns=3)

    assert description.startswith(f"{len(frame)} rows; {len(frame.columns)} columns")
    assert description.index("mean area") < description.index("missing=0.000")
    assert f"{len(frame.columns) - 3} more columns omitted" in description
    assert "Fit imputation using training rows" in profile.recommendations[0]


def test_lightgbm_contract_exposes_every_accepted_search_dimension() -> None:
    spec = _spec(CandidateEngine.LIGHTGBM, ProblemType.TABULAR_CLASSIFICATION)
    schema = hyperparameter_schema(CandidateEngine.LIGHTGBM)
    properties = schema["properties"]
    assert isinstance(properties, dict)

    accepted = spec.model_copy(
        update={"hyperparameters": {name: 1 for name in properties if name != "loss"}}
    )
    parameters, loss = _lightgbm_parameters(accepted)

    assert set(properties) - {"loss"} <= set(parameters)
    assert loss is None
    contract = describe_candidate_contract(spec)
    assert "metric: auc (maximize)" in contract
    assert "target__probability" in contract
    assert all(loss_id.value in contract for loss_id in LossId)


@pytest.mark.parametrize(
    ("engine", "problem_type", "parameter"),
    [
        (CandidateEngine.KUMO, ProblemType.TABULAR_CLASSIFICATION, "num_estimators"),
        (CandidateEngine.RESNET18, ProblemType.VISION_CLASSIFICATION, "freeze_backbone"),
        (CandidateEngine.TFIDF_LINEAR, ProblemType.TEXT_CLASSIFICATION, "ngram_max"),
        (CandidateEngine.TRANSFORMER, ProblemType.TEXT_CLASSIFICATION, "max_length"),
    ],
)
def test_every_engine_contract_embeds_its_validated_schema(
    engine: CandidateEngine, problem_type: ProblemType, parameter: str
) -> None:
    contract = describe_candidate_contract(_spec(engine, problem_type))
    schema = json.loads(contract.split("fail the evaluation: ", 1)[1].splitlines()[0])

    assert schema["additionalProperties"] is False
    assert parameter in schema["properties"]


def test_device_policy_is_rejected_by_schema_validation() -> None:
    from agent_k.text import _TransformerConfig
    from agent_k.vision import _VisionConfig

    for config in (_TransformerConfig, _VisionConfig):
        with pytest.raises(ValidationError, match="device_policy"):
            config.model_validate({"device_policy": "gpu"})


def test_evolution_guidance_is_normalized_and_bounded() -> None:
    settings = EvolutionSettings(model_specs=("devstral:local",), guidance=("  target encode  ",))
    assert settings.guidance == ("target encode",)
    with pytest.raises(ValidationError):
        EvolutionSettings(model_specs=("devstral:local",), guidance=("x" * 601,))
    with pytest.raises(ValidationError):
        EvolutionSettings(model_specs=("devstral:local",), guidance=("hint",) * 17)


def test_mission_guidance_merges_profile_and_research_within_bounds() -> None:
    report = ResearchReport(
        summary="Observed sources.",
        findings=(
            ResearchFinding.model_validate(
                {
                    "recommendation": "Tune tree depth",
                    "source": "http://arxiv.org/abs/2106.03253",
                    "validation": "Compare validation AUC",
                }
            ),
        ),
        recommendations=("Tune tree depth", "long " * 400, *(f"idea {n}" for n in range(30))),
    )
    state = MissionState(
        mission_id=uuid.uuid4(),
        research=report,
        profile_recommendations=("Fit imputation on training rows.",),
    )

    guidance = _guidance(state)

    assert guidance[0] == "Fit imputation on training rows."
    assert guidance[1] == "Tune tree depth"
    assert len(guidance) == 16
    assert max(map(len, guidance)) <= 600
    EvolutionSettings(model_specs=("devstral:local",), guidance=guidance)
    assert "Tune tree depth (validate: Compare validation AUC)" in report.guidance()


def test_model_resolution_adds_fallbacks_only_when_distinct() -> None:
    assert resolve_model("openai:example") == "openai:example"
    assert resolve_model("openai:example", ("openai:example", "")) == "openai:example"
    primary = get_model("devstral:local")
    chained = resolve_model("devstral:local", ("devstral:another-model",))

    assert isinstance(primary, OpenAIChatModel)
    assert isinstance(chained, FallbackModel)
    assert [model.model_name for model in chained.models] == [
        "mistralai/devstral-small-2-2512",
        "another-model",
    ]


def test_openai_compatible_endpoints_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("DEVSTRAL_BASE_URL", raising=False)
    monkeypatch.setenv("DEVSTRAL_API_KEY", "local-only-key")

    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY must be set"):
        openai_compatible_endpoint("anthropic:example")
    with pytest.raises(ValueError, match="no OpenAI-compatible endpoint"):
        openai_compatible_endpoint("bedrock:example")
    with pytest.raises(ValueError, match="provider:model"):
        openai_compatible_endpoint("example")
    assert openai_compatible_endpoint("devstral:local").api_key == "local-only-key"
    external = openai_compatible_endpoint("devstral:https://example.invalid/v1")
    assert external.api_key == "not-required"
    assert "local-only-key" not in repr(openai_compatible_endpoint("devstral:local"))
