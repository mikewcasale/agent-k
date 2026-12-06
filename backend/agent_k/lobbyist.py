"""Competition discovery with runtime dependency injection.

(c) Mike Casale 2026.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.toolsets import FunctionToolset

from .interfaces import PlatformAdapter
from .models import Competition, MissionCriteria

__all__ = (
    "MAX_CANDIDATES",
    "CompetitionSummary",
    "DiscoveryResult",
    "LobbyistDeps",
    "discover",
    "fallback_selection",
    "lobbyist_agent",
    "lobbyist_toolset",
    "search_candidates",
    "selection_prompt",
)

MAX_CANDIDATES: Final[int] = 50
_DESCRIPTION_LIMIT: Final[int] = 400

LOBBYIST_SYSTEM_PROMPT = """Select one real, active competition for the mission.
Candidates listed in the request were already observed; call the search tool only
when the request lists none. Respect the supplied mission criteria. Select only an
observed competition ID. Explain the choice using observed metadata. Subject tags do not establish
support for an ML task; dataset discovery later verifies the problem type.
Never invent competitions, scores, accepted rules, or download permissions.
"""


@dataclass
class LobbyistDeps:
    """Services and evidence scoped to one discovery run."""

    platform_adapter: PlatformAdapter
    criteria: MissionCriteria
    observed: dict[str, Competition] = field(default_factory=dict)


class DiscoveryResult(BaseModel):
    """Selection constrained to an observed competition identifier."""

    model_config = ConfigDict(frozen=True, use_attribute_docstrings=True)

    competition_id: str
    """Identifier of one observed competition, copied exactly as listed."""

    rationale: str = Field(min_length=1)
    """Why this candidate fits the criteria, citing only observed metadata."""


class CompetitionSummary(BaseModel):
    """Bounded competition evidence shown to the selecting model."""

    model_config = ConfigDict(frozen=True)
    id: str
    title: str
    competition_type: str
    metric: str
    days_remaining: int
    prize_pool: int | None
    max_team_size: int
    tags: tuple[str, ...]
    description: str | None


lobbyist_toolset: FunctionToolset[LobbyistDeps] = FunctionToolset(id="lobbyist")


async def search_candidates(deps: LobbyistDeps) -> list[Competition]:
    """Collect observed competitions satisfying the mission's hard constraints.

    Args:
        deps: Platform adapter, criteria, and the evidence map to populate.

    Returns:
        At most ``MAX_CANDIDATES`` competitions, each recorded in ``deps.observed``.
    """
    criteria = deps.criteria
    found: list[Competition] = []
    async for competition in deps.platform_adapter.search_competitions(
        categories=[category.value for category in criteria.target_competition_types],
        min_prize=criteria.min_prize_pool,
    ):
        if competition.days_remaining < criteria.min_days_remaining:
            continue
        if criteria.max_team_size and competition.max_team_size > criteria.max_team_size:
            continue
        if criteria.exclude_domains & competition.tags:
            continue
        if criteria.target_domains and not criteria.target_domains & competition.tags:
            continue
        found.append(competition)
        deps.observed[competition.id] = competition
        if len(found) >= MAX_CANDIDATES:
            break
    return found


def selection_prompt(criteria: MissionCriteria, candidates: Sequence[Competition]) -> str:
    """Compose a selection request that already carries the observed candidates.

    Args:
        criteria: Mission constraints the candidates were filtered by.
        candidates: Observed competitions, bounded by ``MAX_CANDIDATES``.

    Returns:
        JSON holding the criteria and bounded candidate summaries, so selection
        needs no tool call and works with models that call tools unreliably.
    """
    return json.dumps(
        {
            "criteria": criteria.model_dump(mode="json"),
            "candidates": [_summarize(item).model_dump(mode="json") for item in candidates],
        }
    )


def fallback_selection(candidates: Sequence[Competition]) -> Competition:
    """Choose deterministically when no model selection is available.

    Args:
        candidates: Observed competitions that already satisfy the hard constraints.

    Returns:
        The candidate with the latest deadline, ties broken by identifier.

    Raises:
        ValueError: No candidate was observed.
    """
    if not candidates:
        raise ValueError("No observed competition is available to select")
    return max(candidates, key=lambda competition: (competition.deadline, competition.id))


@lobbyist_toolset.tool
async def discover(ctx: RunContext[LobbyistDeps]) -> list[CompetitionSummary]:
    """Find real competitions satisfying the user's hard constraints."""
    candidates = list(ctx.deps.observed.values()) or await search_candidates(ctx.deps)
    return [_summarize(competition) for competition in candidates]


lobbyist_agent: Agent[LobbyistDeps, DiscoveryResult] = Agent(
    model=None,
    deps_type=LobbyistDeps,
    output_type=DiscoveryResult,
    instructions=LOBBYIST_SYSTEM_PROMPT,
    toolsets=[lobbyist_toolset],
    name="lobbyist",
    retries=2,
    output_retries=4,
)


@lobbyist_agent.instructions
def _selection_constraints(ctx: RunContext[LobbyistDeps]) -> str:
    criteria = ctx.deps.criteria
    constraints = [f"at least {criteria.min_days_remaining} days before the deadline"]
    if criteria.min_prize_pool is not None:
        constraints.append(f"a prize pool of at least ${criteria.min_prize_pool:,}")
    if criteria.max_team_size is not None:
        constraints.append(f"a team size limit no larger than {criteria.max_team_size}")
    if criteria.target_domains:
        constraints.append(f"a tag among {sorted(criteria.target_domains)}")
    return (
        "The discovery tool already enforces: "
        + "; ".join(constraints)
        + ". Prefer supported metrics with the most time remaining when candidates tie."
    )


@lobbyist_agent.output_validator
def _validate_selection(ctx: RunContext[LobbyistDeps], output: DiscoveryResult) -> DiscoveryResult:
    if not ctx.deps.observed:
        raise ModelRetry("Call the discovery tool before selecting a competition")
    if output.competition_id not in ctx.deps.observed:
        observed = ", ".join(sorted(ctx.deps.observed)[:20])
        raise ModelRetry(f"Select one of the observed competition IDs: {observed}")
    return output


def _summarize(competition: Competition) -> CompetitionSummary:
    description = competition.description
    if description is not None and len(description) > _DESCRIPTION_LIMIT:
        description = description[:_DESCRIPTION_LIMIT].rstrip() + "..."
    return CompetitionSummary(
        id=competition.id,
        title=competition.title,
        competition_type=competition.competition_type.value,
        metric=competition.metric.value,
        days_remaining=competition.days_remaining,
        prize_pool=competition.prize_pool,
        max_team_size=competition.max_team_size,
        tags=tuple(sorted(competition.tags)),
        description=description,
    )
