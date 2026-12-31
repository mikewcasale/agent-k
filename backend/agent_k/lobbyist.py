"""Competition discovery with runtime dependency injection.

(c) Mike Casale 2026.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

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
    "lobbyist_agent",
    "lobbyist_toolset",
    "search_candidates",
)

MAX_CANDIDATES: Final[int] = 50
_DESCRIPTION_LIMIT: Final[int] = 400
_TOOL_RETRIES: Final[int] = 2
"""Retries per tool; a toolset built outside its agent does not inherit the agent's."""

LOBBYIST_SYSTEM_PROMPT = """Discover real, active competitions using the search tool.
Respect the supplied mission criteria. Select only competition IDs returned by the
tool. Explain the choice using observed metadata. Subject tags do not establish
support for an ML task; dataset discovery later verifies the problem type.
The account has already joined a competition whose `entered` is true, so its
data can be downloaded. Any other needs its rules accepted on Kaggle by hand
before a mission can read its data, so prefer an entered competition that fits.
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

    # Each attribute docstring is the field's description in the schema the model fills.
    model_config = ConfigDict(frozen=True, use_attribute_docstrings=True)
    competition_id: str
    """The id of one competition the discovery tool returned, copied exactly."""
    rationale: str = Field(min_length=1)
    """Why this competition was chosen, citing only metadata the discovery tool returned."""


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
    entered: bool
    """Whether Kaggle reports that the account has joined the competition."""
    tags: tuple[str, ...]
    description: str | None


lobbyist_toolset: FunctionToolset[LobbyistDeps] = FunctionToolset(
    id="lobbyist", max_retries=_TOOL_RETRIES
)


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
    retries=_TOOL_RETRIES,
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
        raise ModelRetry(f"Select an ID returned by the discovery tool: {observed}")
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
        entered=competition.user_has_entered,
        tags=tuple(sorted(competition.tags)),
        description=description,
    )
