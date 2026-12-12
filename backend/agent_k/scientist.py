"""Evidence-bound research for an already discovered dataset.

(c) Mike Casale 2026.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import asyncio
import time
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Annotated, Final

import httpx
import logfire
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, StringConstraints
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.toolsets import FunctionToolset

from .exceptions import AgentKError
from .hints import DatasetProfile
from .interfaces import PlatformAdapter
from .models import Competition, LeaderboardEntry

__all__ = (
    "PaperQuery",
    "RankedScore",
    "ResearchFinding",
    "ResearchReport",
    "ScientistDeps",
    "profile_report",
    "rank_scores",
    "request_delay",
    "scientist_agent",
    "scientist_toolset",
)

_LEADERBOARD_LIMIT: Final[int] = 50
_PAPER_LIMIT: Final[int] = 5
_PAPER_REQUESTS: Final[int] = 8
"""Most arXiv requests one research run may make; repeated queries cost none."""

_PAPER_INTERVAL_SECONDS: Final[float] = 3.0
"""Spacing between arXiv requests, the rate its API terms ask of a client."""

_SUMMARY_LIMIT: Final[int] = 1200
_TOOL_RETRIES: Final[int] = 2
"""Retries per tool; a toolset built outside its agent does not inherit the agent's."""

SCIENTIST_SYSTEM_PROMPT = """Research the supplied competition and training-only profile.
Use leaderboard and paper tools for evidence. Cite only observed URLs. Recommend
generic techniques appropriate to the six supported classification/regression
problem types. Prefer LightGBM and test a real custom gradient/Hessian objective.
For tabular data, consider fixed pretrained NVIDIA Kumo beside LightGBM, subject
to external-data rules and resource limits. Do not claim measured improvement
before independent evaluation. Never use acceptance labels or infer a public rank
from local fitness. External data is disallowed unless rules explicitly permit it.
"""


PaperQuery = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=200)]
"""Paper search keywords; a violation is returned to the model as a retry prompt.

A plain alias keeps the bounds inline in the tool schema instead of behind a ``$ref``.
"""


class RankedScore(BaseModel):
    """One public leaderboard position, without the team's self-chosen name."""

    model_config = ConfigDict(frozen=True)
    rank: int = Field(ge=1)
    score: float


class ResearchFinding(BaseModel):
    """A recommendation with an observed source and a measurable validation step."""

    model_config = ConfigDict(frozen=True)
    recommendation: str
    source: HttpUrl
    validation: str


class ResearchReport(BaseModel):
    """Research output, separate from measured evaluation results."""

    model_config = ConfigDict(frozen=True)
    summary: str
    findings: tuple[ResearchFinding, ...] = ()
    recommendations: tuple[str, ...] = Field(min_length=1)
    external_data_allowed: bool = False
    external_data_evidence: str | None = None


@dataclass
class ScientistDeps:
    """Research services and training-only evidence for one mission."""

    http_client: httpx.AsyncClient
    platform_adapter: PlatformAdapter
    competition: Competition
    profile: DatasetProfile
    observed_urls: set[str] = field(default_factory=set)
    leaderboard_scores: list[RankedScore] | None = None
    """Leaderboard read once per run; a failed read is retried on the next call."""
    papers: dict[str, list[_Paper]] = field(default_factory=dict)
    """Paper results keyed by normalized query, so a repeated search costs no request."""
    paper_requests: int = 0
    """arXiv requests made in this run, whether or not they succeeded."""
    paper_requested_at: float | None = None
    """Monotonic time of the latest arXiv request, for spacing the next one."""


class _Paper(BaseModel):
    title: str
    url: str
    summary: str


scientist_toolset: FunctionToolset[ScientistDeps] = FunctionToolset(
    id="scientist", max_retries=_TOOL_RETRIES
)


@scientist_toolset.tool
async def leaderboard(ctx: RunContext[ScientistDeps]) -> list[RankedScore] | str:
    """Inspect actual public leaderboard scores by rank without estimating missing values."""
    if ctx.deps.leaderboard_scores is None:
        try:
            entries = await ctx.deps.platform_adapter.get_leaderboard(
                ctx.deps.competition.id, limit=_LEADERBOARD_LIMIT
            )
        except (httpx.HTTPError, AgentKError, ValueError) as exc:
            logfire.warn("leaderboard_unavailable", error_type=type(exc).__name__)
            return "The leaderboard is unavailable; do not estimate scores or ranks."
        ctx.deps.leaderboard_scores = rank_scores(entries)
    return ctx.deps.leaderboard_scores


@scientist_toolset.tool(sequential=True)
async def search_papers(ctx: RunContext[ScientistDeps], query: PaperQuery) -> list[_Paper] | str:
    """Search arXiv for a bounded set of relevant primary research sources.

    Args:
        ctx: Research dependencies for the current mission.
        query: Plain keywords describing the technique or problem to look up.
    """
    # The tool is sequential, so searches the model requests together run one at
    # a time and the spacing below holds between them.
    key = " ".join(query.lower().split())
    if key in ctx.deps.papers:
        return ctx.deps.papers[key]
    if ctx.deps.paper_requests >= _PAPER_REQUESTS:
        return (
            f"The budget of {_PAPER_REQUESTS} paper searches is spent; write the report "
            "from the papers already returned."
        )
    await asyncio.sleep(request_delay(ctx.deps.paper_requested_at, time.monotonic()))
    ctx.deps.paper_requests += 1
    ctx.deps.paper_requested_at = time.monotonic()
    try:
        response = await ctx.deps.http_client.get(
            "https://export.arxiv.org/api/query",
            params={"search_query": f"all:{query}", "max_results": str(_PAPER_LIMIT)},
            timeout=30,
        )
        response.raise_for_status()
        if len(response.content) > 2_000_000:
            raise ValueError("Paper response exceeds byte limit")
        root = ET.fromstring(response.content)
    except (httpx.HTTPError, ET.ParseError, ValueError) as exc:
        logfire.warn("paper_search_unavailable", error_type=type(exc).__name__)
        return "Paper search is unavailable; continue without citing papers."
    namespace = {"atom": "http://www.w3.org/2005/Atom"}
    papers: list[_Paper] = []
    for entry in root.findall("atom:entry", namespace):
        url = entry.findtext("atom:id", namespaces=namespace)
        title = entry.findtext("atom:title", namespaces=namespace)
        summary = entry.findtext("atom:summary", namespaces=namespace)
        if not url or not title or not summary:
            continue
        papers.append(
            _Paper(
                title=" ".join(title.split()),
                url=url,
                summary=" ".join(summary.split())[:_SUMMARY_LIMIT],
            )
        )
        ctx.deps.observed_urls.add(url)
    ctx.deps.papers[key] = papers
    return papers


scientist_agent: Agent[ScientistDeps, ResearchReport] = Agent(
    model=None,
    deps_type=ScientistDeps,
    output_type=ResearchReport,
    instructions=SCIENTIST_SYSTEM_PROMPT,
    toolsets=[scientist_toolset],
    name="scientist",
    retries=_TOOL_RETRIES,
    output_retries=4,
)


@scientist_agent.instructions
def _problem_context(ctx: RunContext[ScientistDeps]) -> str:
    competition = ctx.deps.competition
    profile = ctx.deps.profile
    return (
        f"The competition metric is {competition.metric.value}; {competition.metric_direction} it. "
        f"The training split has {profile.rows} rows and {len(profile.columns)} columns. "
        f"{competition.days_remaining} days remain before the deadline. "
        "Order recommendations by expected validation impact, most valuable first."
    )


@scientist_agent.output_validator
def _validate_evidence(ctx: RunContext[ScientistDeps], report: ResearchReport) -> ResearchReport:
    observed = {_normalize_url(url) for url in ctx.deps.observed_urls}
    if any(_normalize_url(str(finding.source)) not in observed for finding in report.findings):
        raise ModelRetry(
            "Every research citation must be a URL returned by the paper search tool; "
            "omit findings that have no observed source"
        )
    if report.external_data_allowed:
        raise ModelRetry("No external-data rules have been verified by this research toolset")
    return report


def request_delay(
    previous: float | None, now: float, *, interval: float = _PAPER_INTERVAL_SECONDS
) -> float:
    """Return how long to wait before the next request to a rate-limited source.

    Args:
        previous: Monotonic time of the latest request, or nothing before the first.
        now: Current monotonic time.
        interval: Least spacing the source asks for between requests.

    Returns:
        Seconds still to wait, and zero once the interval has passed.
    """
    if previous is None:
        return 0.0
    return min(interval, max(0.0, previous + interval - now))


def rank_scores(entries: Sequence[LeaderboardEntry]) -> list[RankedScore]:
    """Reduce leaderboard entries to the rank and score the research model needs.

    Args:
        entries: Public leaderboard entries as reported by the platform.

    Returns:
        One rank and score per entry. Team names are chosen by competitors, so
        they are withheld from the prompt as untrusted text that carries no evidence.
    """
    return [RankedScore(rank=entry.rank, score=entry.score) for entry in entries]


def profile_report(profile: DatasetProfile, *, reason: str) -> ResearchReport:
    """Build a citation-free report from measured training-profile guidance.

    Args:
        profile: Training-only profile whose recommendations were derived from data.
        reason: Why model-authored research is unavailable for this mission.

    Returns:
        A report that states its provenance and claims no external evidence.
    """
    return ResearchReport(
        summary=f"Model-authored research is unavailable ({reason}); using profile guidance only.",
        recommendations=profile.recommendations,
    )


def _normalize_url(url: str) -> str:
    return url.strip().removeprefix("https://").removeprefix("http://").rstrip("/").lower()
