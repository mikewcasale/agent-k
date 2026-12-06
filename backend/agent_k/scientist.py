"""Evidence-bound research for an already discovered dataset.

(c) Mike Casale 2026.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Final

import httpx
import logfire
from pydantic import BaseModel, ConfigDict, Field, HttpUrl
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.toolsets import FunctionToolset

from .exceptions import AgentKError
from .hints import DatasetProfile
from .interfaces import PlatformAdapter
from .models import Competition, LeaderboardEntry

__all__ = (
    "ResearchFinding",
    "ResearchReport",
    "ScientistDeps",
    "profile_report",
    "scientist_agent",
    "scientist_toolset",
)

_LEADERBOARD_LIMIT: Final[int] = 50
_PAPER_LIMIT: Final[int] = 5
_SUMMARY_LIMIT: Final[int] = 1200

SCIENTIST_SYSTEM_PROMPT = """Research the supplied competition and training-only profile.
Use leaderboard and paper tools for evidence. Cite only observed URLs. Recommend
generic techniques appropriate to the six supported classification/regression
problem types. Prefer LightGBM and test a real custom gradient/Hessian objective.
For tabular data, consider fixed pretrained NVIDIA Kumo beside LightGBM, subject
to external-data rules and resource limits. Do not claim measured improvement
before independent evaluation. Never use acceptance labels or infer a public rank
from local fitness. External data is disallowed unless rules explicitly permit it.
"""


class ResearchFinding(BaseModel):
    """A recommendation with an observed source and a measurable validation step."""

    model_config = ConfigDict(frozen=True, use_attribute_docstrings=True)

    recommendation: str
    """One generic technique to try, stated so it can be implemented directly."""

    source: HttpUrl
    """URL returned by the paper search tool that supports the recommendation."""

    validation: str
    """How to confirm the technique helps using the trusted validation metric."""


class ResearchReport(BaseModel):
    """Research output, separate from measured evaluation results."""

    model_config = ConfigDict(frozen=True, use_attribute_docstrings=True)

    summary: str
    """Short account of the problem and the evidence that was actually observed."""

    findings: tuple[ResearchFinding, ...] = ()
    """Cited recommendations; leave empty when no source was observed."""

    recommendations: tuple[str, ...] = Field(min_length=1)
    """Techniques to test, most valuable first, each usable without further context."""

    external_data_allowed: bool = False
    """Keep false; this toolset cannot verify competition rules on external data."""

    external_data_evidence: str | None = None
    """Quoted rule text permitting external data, when one was observed."""


@dataclass
class ScientistDeps:
    """Research services and training-only evidence for one mission."""

    http_client: httpx.AsyncClient
    platform_adapter: PlatformAdapter
    competition: Competition
    profile: DatasetProfile
    observed_urls: set[str] = field(default_factory=set)


class _Paper(BaseModel):
    title: str
    url: str
    summary: str


scientist_toolset: FunctionToolset[ScientistDeps] = FunctionToolset(id="scientist")


@scientist_toolset.tool
async def leaderboard(ctx: RunContext[ScientistDeps]) -> list[LeaderboardEntry] | str:
    """Inspect actual public leaderboard values without estimating missing values."""
    try:
        return await ctx.deps.platform_adapter.get_leaderboard(
            ctx.deps.competition.id, limit=_LEADERBOARD_LIMIT
        )
    except (httpx.HTTPError, AgentKError, ValueError) as exc:
        logfire.warn("leaderboard_unavailable", error_type=type(exc).__name__)
        return "The leaderboard is unavailable; do not estimate scores or ranks."


@scientist_toolset.tool
async def search_papers(ctx: RunContext[ScientistDeps], query: str) -> list[_Paper] | str:
    """Search arXiv for a bounded set of relevant primary research sources.

    Args:
        ctx: Research dependencies for the current mission.
        query: Plain keywords describing the technique or problem to look up.
    """
    if not query.strip():
        raise ModelRetry("Provide non-empty search keywords")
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
    return papers


scientist_agent: Agent[ScientistDeps, ResearchReport] = Agent(
    model=None,
    deps_type=ScientistDeps,
    output_type=ResearchReport,
    instructions=SCIENTIST_SYSTEM_PROMPT,
    toolsets=[scientist_toolset],
    name="scientist",
    retries=2,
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
