"""Evidence-bound research for an already discovered dataset.

(c) Mike Casale 2026.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Annotated, Final
from urllib.parse import urlsplit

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
    "scientist_agent",
    "scientist_toolset",
)

_ARXIV_API: Final[str] = "https://export.arxiv.org/api/query"
_ATOM: Final[dict[str, str]] = {"atom": "http://www.w3.org/2005/Atom"}
_MAX_PAPER_BYTES: Final[int] = 2_000_000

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

    def guidance(self) -> tuple[str, ...]:
        """Return recommendations and cited findings as unverified search hints."""
        cited = tuple(
            f"{finding.recommendation} (validate: {finding.validation})"
            for finding in self.findings
        )
        return tuple(dict.fromkeys((*self.recommendations, *cited)))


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
async def leaderboard(ctx: RunContext[ScientistDeps]) -> list[LeaderboardEntry]:
    """Inspect actual public leaderboard values without estimating missing values.

    An empty list means the leaderboard could not be read; do not estimate its values.
    """
    try:
        return await ctx.deps.platform_adapter.get_leaderboard(ctx.deps.competition.id, limit=100)
    except (httpx.HTTPError, AgentKError, ValueError) as exc:
        logfire.warn("Leaderboard unavailable for research: {error}", error=repr(exc))
        return []


@scientist_toolset.tool
async def search_papers(
    ctx: RunContext[ScientistDeps],
    query: Annotated[str, Field(min_length=3, max_length=200)],
) -> list[_Paper]:
    """Search arXiv for a bounded set of relevant primary research sources.

    An empty list means no source was observed; cite nothing for that query.

    Args:
        ctx: Research dependencies for the current mission.
        query: Plain keywords describing one technique or problem.
    """
    try:
        response = await ctx.deps.http_client.get(
            _ARXIV_API,
            params={"search_query": f"all:{query}", "max_results": "5"},
            timeout=30,
        )
        response.raise_for_status()
        if len(response.content) > _MAX_PAPER_BYTES:
            raise ValueError("Paper response exceeds byte limit")
        root = ET.fromstring(response.content)
    except (httpx.HTTPError, ET.ParseError, ValueError) as exc:
        logfire.warn("Paper search unavailable for research: {error}", error=repr(exc))
        return []
    papers: list[_Paper] = []
    for entry in root.findall("atom:entry", _ATOM):
        url = entry.findtext("atom:id", namespaces=_ATOM)
        title = entry.findtext("atom:title", namespaces=_ATOM)
        summary = entry.findtext("atom:summary", namespaces=_ATOM)
        if not url or not title or not summary:
            continue
        papers.append(_Paper(title=title.strip(), url=url, summary=summary.strip()[:2000]))
        ctx.deps.observed_urls.add(_citation_key(url))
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
def _mission_evidence(ctx: RunContext[ScientistDeps]) -> str:
    competition = ctx.deps.competition
    description = " ".join((competition.description or "not provided").split())[:2000]
    return (
        f"Competition: {competition.id} ({competition.title}). "
        f"Metric: {competition.metric.value}, {competition.metric_direction}. "
        f"Tags: {', '.join(sorted(competition.tags)) or 'none'}. "
        f"Description: {description}\n"
        f"Training-only profile: {ctx.deps.profile.describe()}"
    )


@scientist_agent.output_validator
def _validate_evidence(ctx: RunContext[ScientistDeps], report: ResearchReport) -> ResearchReport:
    if any(
        _citation_key(str(finding.source)) not in ctx.deps.observed_urls
        for finding in report.findings
    ):
        raise ModelRetry("Every research citation must come from the paper search tool")
    if report.external_data_allowed:
        raise ModelRetry("No external-data rules have been verified by this research toolset")
    return report


def _citation_key(url: str) -> str:
    """Identify a source independently of scheme, ``www``, trailing slash, and arXiv version."""
    parts = urlsplit(url.strip())
    host = (parts.hostname or "").removeprefix("www.").removeprefix("export.")
    return f"{host}{re.sub(r'v\d+$', '', parts.path.rstrip('/'))}".lower()
