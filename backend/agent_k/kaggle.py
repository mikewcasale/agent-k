"""Kaggle HTTP integration with explicit authentication and bounded downloads.

(c) Mike Casale 2026.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import asyncio
import base64
import csv
import io
import math
import re
import zipfile
from collections.abc import AsyncIterator, Generator
from dataclasses import dataclass, field
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Annotated, Any, Final, Literal, Self
from urllib.parse import quote, urlparse

import httpx
from pydantic import (
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    SecretStr,
    TypeAdapter,
    ValidationError,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from .exceptions import (
    AuthenticationError,
    CompetitionNotFoundError,
    CompetitionRulesNotAcceptedError,
    RateLimitError,
    SubmissionError,
)
from .models import (
    Competition,
    CompetitionPage,
    CompetitionType,
    EvaluationMetric,
    LeaderboardEntry,
    Submission,
)

__all__ = ("KaggleAdapter", "KaggleAuth", "KaggleSettings", "parse_metric", "validate_slug")

_TITLE_LIMIT: Final[int] = 500
_DESCRIPTION_LIMIT: Final[int] = 10_000
_PAGE_LIMIT: Final[int] = 20
_PAGE_CHARACTERS: Final[int] = 6_000
_RETRYABLE_STATUSES: Final[frozenset[int]] = frozenset({429, 500, 502, 503, 504})
_LISTING: Final[TypeAdapter[list[dict[str, Any]]]] = TypeAdapter(list[dict[str, Any]])


class KaggleSettings(BaseSettings):
    """Credentials read only when constructing a worker adapter.

    A ``KAGGLE_API_TOKEN`` access token is preferred. The legacy
    ``KAGGLE_USERNAME`` and ``KAGGLE_KEY`` pair remains supported.
    """

    model_config = SettingsConfigDict(env_prefix="KAGGLE_", extra="ignore", populate_by_name=True)
    api_token: SecretStr | None = None
    username: str | None = None
    api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("KAGGLE_KEY", "KAGGLE_API_KEY")
    )
    base_url: str = "https://www.kaggle.com/api/v1"
    timeout: int = Field(default=60, ge=1)
    max_retries: int = Field(default=3, ge=0, le=10)
    max_download_bytes: int = Field(default=20_000_000_000, ge=1)
    max_listing_pages: int = Field(default=10, ge=1, le=100)

    @model_validator(mode="after")
    def validate_credentials(self) -> Self:
        """Require one complete credential form before any request is attempted."""
        if self.api_token is None and (self.username is None or self.api_key is None):
            raise ValueError(
                "Set KAGGLE_API_TOKEN, or both KAGGLE_USERNAME and KAGGLE_KEY, for Kaggle access"
            )
        return self


class KaggleAuth(httpx.Auth):
    """Attach Kaggle credentials only to requests addressed to the Kaggle API host.

    Downloads redirect to signed object-storage URLs. Scoping credentials by host
    keeps them out of those requests, including after a followed redirect.
    """

    def __init__(self, settings: KaggleSettings) -> None:
        self._host = urlparse(settings.base_url).hostname
        if settings.api_token is not None:
            self._header = f"Bearer {settings.api_token.get_secret_value()}"
        else:
            assert settings.username is not None and settings.api_key is not None
            pair = f"{settings.username}:{settings.api_key.get_secret_value()}"
            self._header = f"Basic {base64.b64encode(pair.encode()).decode()}"

    def auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, httpx.Response]:
        """Authorize a request when, and only when, it targets the Kaggle API host."""
        if request.url.host == self._host:
            request.headers["Authorization"] = self._header
        yield request


def _parse_score(value: Any) -> Any:
    """Read a score Kaggle sends as a number or a string that is empty when unscored."""
    if isinstance(value, str):
        value = value.strip() or None
    if value is None:
        return None
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    return score if math.isfinite(score) else None


type _Score = Annotated[float | None, BeforeValidator(_parse_score)]


class _CompetitionPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")
    ref: str
    title: str
    description: str | None = None
    category: str = "Community"
    evaluationMetric: str
    deadline: datetime
    reward: str | int | None = None
    maxTeamSize: int = 1
    maxDailySubmissions: int = 5
    tags: list[str | _TagPayload] = Field(default_factory=list)
    url: str | None = None
    isKernelsSubmissionsOnly: bool = False
    submissionsDisabled: bool = False
    userHasEntered: bool | None = None


class _TagPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str


class _FilePayload(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str = Field(validation_alias=AliasChoices("name", "nameNullable"))


class _FileListing(BaseModel):
    model_config = ConfigDict(extra="ignore")
    files: list[_FilePayload]


class _UploadPayload(BaseModel):
    token: str
    create_url: str = Field(validation_alias=AliasChoices("createUrl", "create_url"))


class _SubmissionReceipt(BaseModel):
    ref: str | int


class _SubmissionPayload(BaseModel):
    """One submission as Kaggle reports it, across current and legacy response shapes.

    Current responses carry a ``status`` name and scores as strings that are empty
    until evaluation finishes. Legacy responses flag a score with ``hasPublicScore``.
    """

    model_config = ConfigDict(extra="ignore")
    ref: str | int
    fileName: str = ""
    status: str | int | None = None
    hasPublicScore: bool = False
    publicScore: _Score = None
    privateScore: _Score = None
    errorDescription: str | None = None

    def state(self) -> Literal["pending", "complete", "error"]:
        """Report a terminal state only when Kaggle states one."""
        if isinstance(self.status, int):
            name = {1: "complete", 2: "error"}.get(self.status, "pending")
        else:
            name = (self.status or "").replace(".", "_").rsplit("_", maxsplit=1)[-1].lower()
        if self.errorDescription or name == "error":
            return "error"
        if name == "complete" or self.hasPublicScore or self.publicScore is not None:
            return "complete"
        return "pending"


class _SubmissionLimits(BaseModel):
    model_config = ConfigDict(extra="ignore")
    numAllowedNow: int = Field(ge=0)


class _PagePayload(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str = Field(min_length=1, max_length=200)
    content: str = ""
    isPublished: bool = True


class _PageListing(BaseModel):
    model_config = ConfigDict(extra="ignore")
    pages: list[_PagePayload] = Field(default_factory=list)


class _LeaderboardRow(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)
    rank: int = Field(ge=1, validation_alias="Rank")
    team_name: str = Field(min_length=1, validation_alias="TeamName")
    score: float = Field(allow_inf_nan=False, validation_alias="Score")

    def to_entry(self) -> LeaderboardEntry:
        return LeaderboardEntry(rank=self.rank, team_name=self.team_name, score=self.score)


@dataclass
class KaggleAdapter:
    """Mission-scoped adapter using an injected HTTP client.

    The caller owns and closes the client. Non-idempotent submission requests are
    never retried automatically; an uncertain receipt requires reconciliation.
    """

    config: KaggleSettings
    client: httpx.AsyncClient
    _auth: KaggleAuth = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._auth = KaggleAuth(self.config)

    @property
    def platform_name(self) -> str:
        """Return the external platform identifier."""
        return "kaggle"

    async def authenticate(self) -> bool:
        """Check credentials and fail immediately on rejected authentication."""
        response = await self._request("GET", "/competitions/list")
        if response.status_code in {401, 403}:
            raise AuthenticationError("kaggle")
        response.raise_for_status()
        return True

    async def search_competitions(
        self,
        categories: list[str] | None = None,
        keywords: list[str] | None = None,
        min_prize: int | None = None,
        active_only: bool = True,
    ) -> AsyncIterator[Competition]:
        """Yield supported competitions matching explicit discovery criteria.

        Listing pages are read until one is empty, repeats earlier results, or the
        configured page limit is reached. Entries with unsupported metrics or
        malformed metadata are skipped rather than guessed.
        """
        seen: set[str] = set()
        for page in range(1, self.config.max_listing_pages + 1):
            response = await self._request("GET", "/competitions/list", params={"page": str(page)})
            response.raise_for_status()
            items = _listing_items(response, "competitions")
            fresh = 0
            for item in items:
                try:
                    competition = _parse_competition(_CompetitionPayload.model_validate(item))
                except ValueError:
                    continue
                if competition.id in seen:
                    continue
                seen.add(competition.id)
                fresh += 1
                if active_only and not competition.is_active:
                    continue
                if categories and competition.competition_type.value not in categories:
                    continue
                if min_prize is not None and (competition.prize_pool or 0) < min_prize:
                    continue
                if keywords and not any(
                    word.lower() in competition.title.lower() for word in keywords
                ):
                    continue
                yield competition
            if not items or not fresh:
                return

    async def get_competition(self, competition_id: str) -> Competition:
        """Fetch exact metadata; unsupported or unknown metrics fail closed.

        The direct lookup is tried first. A listing search remains the fallback for
        accounts or deployments where the lookup is unavailable.
        """
        slug = validate_slug(competition_id)
        direct = await self._request("GET", f"/competitions/get/{slug}")
        if direct.status_code == 200:
            try:
                payload = _CompetitionPayload.model_validate(direct.json())
            except ValueError:
                payload = None
            if payload is not None and validate_slug(payload.ref) == slug:
                return _parse_competition(payload)
        response = await self._request("GET", "/competitions/list", params={"search": slug})
        response.raise_for_status()
        for item in _listing_items(response, "competitions"):
            try:
                payload = _CompetitionPayload.model_validate(item)
                matches = validate_slug(payload.ref) == slug
            except ValueError:
                # Unrelated malformed search results must not hide the requested entry.
                continue
            if matches:
                return _parse_competition(payload)
        raise CompetitionNotFoundError(slug)

    async def get_competition_by_url(self, url: str) -> Competition:
        """Resolve an exact Kaggle competition URL."""
        return await self.get_competition(validate_slug(url))

    async def get_leaderboard(
        self,
        competition_id: str,
        *,
        limit: int = 100,
    ) -> list[LeaderboardEntry]:
        """Read leaderboard values without inventing missing scores or ranks."""
        slug = validate_slug(competition_id)
        response = await self._request("GET", f"/competitions/{slug}/leaderboard/download")
        self._check_rules(response, slug)
        response.raise_for_status()
        content = response.content
        if zipfile.is_zipfile(io.BytesIO(content)):
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                names = [name for name in archive.namelist() if name.endswith(".csv")]
                if len(names) != 1:
                    raise ValueError("Leaderboard archive must contain exactly one CSV")
                info = archive.getinfo(names[0])
                if info.file_size > 50_000_000:
                    raise ValueError("Leaderboard archive exceeds size limit")
                content = archive.read(info)
        rows = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
        entries: list[LeaderboardEntry] = []
        for row in rows:
            if len(entries) >= limit:
                break
            try:
                entries.append(_LeaderboardRow.model_validate(row).to_entry())
            except ValidationError:
                # Teams without a parseable public score are omitted, never estimated.
                continue
        return entries

    async def get_competition_pages(self, competition_id: str) -> list[CompetitionPage]:
        """Read the published rules, evaluation, and data pages as bounded plain text.

        Args:
            competition_id: Competition slug or canonical URL.

        Returns:
            Published pages with markup removed, each truncated for model context.

        Raises:
            CompetitionRulesNotAcceptedError: Kaggle requires accepting the rules first.
            httpx.HTTPStatusError: Kaggle rejects the request.
        """
        slug = validate_slug(competition_id)
        response = await self._request("GET", f"/competitions/{slug}/pages")
        self._check_rules(response, slug)
        response.raise_for_status()
        body = response.json()
        listing = _PageListing.model_validate({"pages": body} if isinstance(body, list) else body)
        return [
            CompetitionPage(name=page.name, content=_plain_text(page.content))
            for page in listing.pages[:_PAGE_LIMIT]
            if page.isPublished and page.content.strip()
        ]

    async def get_submission_allowance(self, competition_id: str) -> int | None:
        """Report how many more submissions Kaggle accepts today, when it says so.

        Args:
            competition_id: Competition slug or canonical URL.

        Returns:
            The remaining allowance, or ``None`` when Kaggle does not report one.
            An unknown allowance is never treated as exhausted.
        """
        slug = validate_slug(competition_id)
        response = await self._request("GET", f"/competitions/{slug}/submissions/limits")
        if response.status_code != 200:
            return None
        try:
            return _SubmissionLimits.model_validate(response.json()).numAllowedNow
        except ValueError:
            return None

    async def download_data(self, competition_id: str, destination: str) -> list[str]:
        """Download files beneath a private destination using atomic replacement."""
        slug = validate_slug(competition_id)
        root = Path(destination).resolve()
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        response = await self._request("GET", f"/competitions/data/list/{slug}")
        self._check_rules(response, slug)
        response.raise_for_status()
        raw = response.json()
        listing = _FileListing.model_validate({"files": raw} if isinstance(raw, list) else raw)
        downloaded: list[str] = []
        total_bytes = 0
        limit = self.config.max_download_bytes
        for item in listing.files:
            path = (root / item.name).resolve()
            if not path.is_relative_to(root) or path == root or Path(item.name).is_absolute():
                raise ValueError("Download name escapes dataset directory")
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            url = f"{self.config.base_url}/competitions/data/download/{slug}/{quote(item.name)}"
            total_bytes += await self._download(url, path, budget=limit - total_bytes)
            downloaded.append(str(path))
        return downloaded

    async def submit(
        self,
        competition_id: str,
        file_path: str,
        message: str = "",
    ) -> Submission:
        """Upload one explicitly authorized submission, without automatic retries."""
        slug = validate_slug(competition_id)
        path = Path(file_path)
        response = await self._request(
            "POST",
            "/competitions/submission-url",
            fields={
                "competitionName": slug,
                "contentLength": str(path.stat().st_size),
                "lastModifiedEpochSeconds": str(int(path.stat().st_mtime)),
                "fileName": path.name,
            },
        )
        response.raise_for_status()
        upload = _UploadPayload.model_validate(response.json())
        parsed = urlparse(upload.create_url)
        if parsed.scheme != "https" or parsed.hostname != "storage.googleapis.com":
            raise SubmissionError(slug, "Untrusted submission upload endpoint")
        uploaded = await self.client.put(
            upload.create_url,
            content=path.read_bytes(),
            auth=httpx.Auth(),
            timeout=self.config.timeout,
        )
        uploaded.raise_for_status()
        receipt = await self._request(
            "POST",
            f"/competitions/submissions/submit/{slug}",
            fields={
                "competitionName": slug,
                "blobFileTokens": upload.token,
                "submissionDescription": message,
            },
        )
        receipt.raise_for_status()
        reference = _SubmissionReceipt.model_validate(receipt.json())
        return Submission(id=str(reference.ref), competition_id=slug, file_name=path.name)

    async def get_submission_status(self, competition_id: str, submission_id: str) -> Submission:
        """Return only scores actually reported by Kaggle."""
        slug = validate_slug(competition_id)
        response = await self._request("GET", f"/competitions/submissions/list/{slug}")
        response.raise_for_status()
        for raw in _listing_items(response, "submissions"):
            try:
                item = _SubmissionPayload.model_validate(raw)
            except ValidationError:
                # One malformed row must not hide the receipt being reconciled.
                continue
            if str(item.ref) != submission_id:
                continue
            return Submission(
                id=submission_id,
                competition_id=slug,
                file_name=item.fileName,
                status=item.state(),
                public_score=item.publicScore,
                private_score=item.privateScore,
                error_message=item.errorDescription,
            )
        raise SubmissionError(slug, "Submission receipt not found", submission_id=submission_id)

    async def _download(self, url: str, path: Path, *, budget: int) -> int:
        """Stream one file to ``path`` atomically, retrying interrupted transfers.

        Args:
            url: Kaggle download URL; redirects to signed storage are followed.
            path: Final destination, replaced only after a complete transfer.
            budget: Remaining bytes permitted for this dataset download.

        Returns:
            The number of bytes written for this file.

        Raises:
            ValueError: The file would exceed the remaining byte budget.
            httpx.HTTPError: The transfer still fails after the configured retries.
        """
        temporary = path.with_suffix(path.suffix + ".partial")
        attempts = self.config.max_retries + 1
        for attempt in range(attempts):
            written = 0
            try:
                async with self.client.stream(
                    "GET",
                    url,
                    auth=self._auth,
                    timeout=self.config.timeout,
                    follow_redirects=True,
                ) as stream:
                    if stream.status_code in _RETRYABLE_STATUSES and attempt + 1 < attempts:
                        await asyncio.sleep(_retry_delay(stream, attempt))
                        continue
                    stream.raise_for_status()
                    with temporary.open("xb") as handle:
                        temporary.chmod(0o600)
                        async for chunk in stream.aiter_bytes():
                            written += len(chunk)
                            if written > budget:
                                raise ValueError("Download exceeds configured byte limit")
                            handle.write(chunk)
                temporary.replace(path)
                return written
            except httpx.TransportError:
                if attempt + 1 == attempts:
                    raise
                await asyncio.sleep(min(2**attempt, 30))
            finally:
                temporary.unlink(missing_ok=True)
        raise RuntimeError("Download retry loop terminated without a result")

    async def _request(
        self,
        method: str,
        path: str,
        *,
        fields: dict[str, str] | None = None,
        params: dict[str, str] | None = None,
    ) -> httpx.Response:
        attempts = self.config.max_retries + 1 if method == "GET" else 1
        for attempt in range(attempts):
            try:
                response = await self.client.request(
                    method,
                    self.config.base_url + path,
                    auth=self._auth,
                    params=params,
                    files={key: (None, value) for key, value in fields.items()} if fields else None,
                    timeout=self.config.timeout,
                )
            except httpx.TransportError:
                if attempt + 1 == attempts:
                    raise
                await asyncio.sleep(min(2**attempt, 30))
                continue
            if response.status_code not in _RETRYABLE_STATUSES:
                return response
            if attempt + 1 == attempts:
                if response.status_code == 429:
                    raise RateLimitError("kaggle", "Kaggle rate limit exhausted")
                return response
            await asyncio.sleep(_retry_delay(response, attempt))
        raise RuntimeError("HTTP retry loop terminated without a response")

    @staticmethod
    def _check_rules(response: httpx.Response, slug: str) -> None:
        if response.status_code == 403 and "rules" in response.text.lower():
            raise CompetitionRulesNotAcceptedError(slug)


def _listing_items(response: httpx.Response, key: str) -> list[dict[str, Any]]:
    """Validate a listing body that is either a bare array or wrapped under ``key``."""
    body = response.json()
    if isinstance(body, dict):
        body = body.get(key, [])
    return _LISTING.validate_python(body)


class _TextExtractor(HTMLParser):
    """Collect visible text, dropping script and style content."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._hidden = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self._hidden += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self._hidden:
            self._hidden -= 1

    def handle_data(self, data: str) -> None:
        if not self._hidden:
            self.parts.append(data)


def _plain_text(content: str) -> str:
    """Reduce page markup to whitespace-normalized text bounded for model context."""
    extractor = _TextExtractor()
    extractor.feed(content)
    extractor.close()
    text = " ".join(" ".join(extractor.parts).split())
    if len(text) > _PAGE_CHARACTERS:
        return text[:_PAGE_CHARACTERS].rstrip() + "..."
    return text


def _retry_delay(response: httpx.Response, attempt: int) -> float:
    """Honor a numeric ``Retry-After`` up to one minute, else back off exponentially."""
    raw = response.headers.get("Retry-After", "")
    if raw.isdigit():
        return float(min(int(raw), 60))
    return float(min(2**attempt, 30))


def validate_slug(value: str) -> str:
    """Accept a competition slug or canonical Kaggle URL, rejecting other paths."""
    if "://" in value:
        parsed = urlparse(value)
        if parsed.scheme != "https" or parsed.hostname not in {"kaggle.com", "www.kaggle.com"}:
            raise ValueError("Expected a Kaggle competition URL")
        match = re.fullmatch(r"/competitions/([A-Za-z0-9-]+)/?", parsed.path)
        if match is None:
            raise ValueError("Invalid Kaggle competition URL")
        value = match.group(1)
    if not re.fullmatch(r"[A-Za-z0-9-]{1,100}", value):
        raise ValueError("Invalid competition slug")
    return value


def parse_metric(value: str) -> EvaluationMetric:
    """Normalize known metric names without an accuracy fallback."""
    key = re.sub(r"[^a-z0-9]", "", value.lower())
    aliases = {
        "accuracy": EvaluationMetric.ACCURACY,
        "categorizationaccuracy": EvaluationMetric.ACCURACY,
        "auc": EvaluationMetric.AUC,
        "rocauc": EvaluationMetric.AUC,
        "logloss": EvaluationMetric.LOG_LOSS,
        "logarithmicloss": EvaluationMetric.LOG_LOSS,
        "f1": EvaluationMetric.F1,
        "f1score": EvaluationMetric.F1,
        "rmse": EvaluationMetric.RMSE,
        "rootmeansquarederror": EvaluationMetric.RMSE,
        "mae": EvaluationMetric.MAE,
        "meanabsoluteerror": EvaluationMetric.MAE,
        "rmsle": EvaluationMetric.RMSLE,
        "rootmeansquaredlogarithmicerror": EvaluationMetric.RMSLE,
    }
    if key not in aliases:
        raise ValueError(f"Unsupported competition metric: {value}")
    return aliases[key]


def _parse_competition(payload: _CompetitionPayload) -> Competition:
    metric = parse_metric(payload.evaluationMetric)
    category = payload.category.lower().replace(" ", "_")
    reward = str(payload.reward or "")
    prize = int(re.sub(r"[^0-9]", "", reward)) if re.search(r"\d", reward) else None
    tags = frozenset(tag if isinstance(tag, str) else tag.name for tag in payload.tags)
    return Competition(
        id=validate_slug(payload.ref),
        title=payload.title[:_TITLE_LIMIT],
        description=payload.description[:_DESCRIPTION_LIMIT] if payload.description else None,
        competition_type=CompetitionType(category),
        metric=metric,
        metric_direction="maximize"
        if metric
        in {
            EvaluationMetric.ACCURACY,
            EvaluationMetric.AUC,
            EvaluationMetric.F1,
        }
        else "minimize",
        deadline=payload.deadline,
        prize_pool=prize,
        max_team_size=payload.maxTeamSize,
        max_daily_submissions=payload.maxDailySubmissions,
        tags=tags,
        url=payload.url,
        code_submission_only=payload.isKernelsSubmissionsOnly,
        submissions_disabled=payload.submissionsDisabled,
        entered=payload.userHasEntered,
    )
