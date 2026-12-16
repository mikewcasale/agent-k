"""Kaggle HTTP integration with explicit authentication and bounded downloads.

(c) Mike Casale 2026.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import asyncio
import base64
import csv
import io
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
from pydantic.alias_generators import to_camel
from pydantic_settings import BaseSettings, SettingsConfigDict

from .exceptions import (
    AuthenticationError,
    CompetitionNotFoundError,
    CompetitionRulesNotAcceptedError,
    RateLimitError,
    SubmissionError,
    SubmissionNotCreatedError,
)
from .models import Competition, CompetitionType, EvaluationMetric, LeaderboardEntry, Submission

__all__ = (
    "KaggleAdapter",
    "KaggleAuth",
    "KaggleSettings",
    "page_text",
    "parse_metric",
    "validate_slug",
)

_TITLE_LIMIT: Final[int] = 500
_DESCRIPTION_LIMIT: Final[int] = 10_000
_RETRYABLE_STATUSES: Final[frozenset[int]] = frozenset({429, 500, 502, 503, 504})
_AMBIGUOUS_STATUSES: Final[frozenset[int]] = frozenset({408, 409})
"""Client-error answers that do not prove a request went unrecorded: a timeout or a conflict."""
_MAX_FILE_PAGES: Final[int] = 50
_PAGE_TEXT_LIMIT: Final[int] = 8_000
"""Most characters of one competition page returned to a caller."""
_LISTING: Final[TypeAdapter[list[dict[str, Any]]]] = TypeAdapter(list[dict[str, Any]])
_METRIC_ALIASES: Final[dict[str, EvaluationMetric]] = {
    "accuracy": EvaluationMetric.ACCURACY,
    "accuracyscore": EvaluationMetric.ACCURACY,
    "categorizationaccuracy": EvaluationMetric.ACCURACY,
    "areaunderreceiveroperatingcharacteristiccurve": EvaluationMetric.AUC,
    "areaunderroccurve": EvaluationMetric.AUC,
    "auc": EvaluationMetric.AUC,
    "rocauc": EvaluationMetric.AUC,
    "rocaucscore": EvaluationMetric.AUC,
    "logloss": EvaluationMetric.LOG_LOSS,
    "logarithmicloss": EvaluationMetric.LOG_LOSS,
    "multiclasslogloss": EvaluationMetric.LOG_LOSS,
    "multiclassloss": EvaluationMetric.LOG_LOSS,
    "f1": EvaluationMetric.F1,
    "f1score": EvaluationMetric.F1,
    "mcc": EvaluationMetric.MCC,
    "matthewscorrcoef": EvaluationMetric.MCC,
    "matthewscorrelationcoefficient": EvaluationMetric.MCC,
    "balancedaccuracy": EvaluationMetric.BALANCED_ACCURACY,
    "balancedaccuracyscore": EvaluationMetric.BALANCED_ACCURACY,
    "qwk": EvaluationMetric.QWK,
    "quadraticweightedkappa": EvaluationMetric.QWK,
    "rmse": EvaluationMetric.RMSE,
    "rootmeansquarederror": EvaluationMetric.RMSE,
    "rootmeansquareerror": EvaluationMetric.RMSE,
    "mae": EvaluationMetric.MAE,
    "meanabsoluteerror": EvaluationMetric.MAE,
    "rmsle": EvaluationMetric.RMSLE,
    "rootmeansquaredlogarithmicerror": EvaluationMetric.RMSLE,
    "rootmeansquarelogarithmicerror": EvaluationMetric.RMSLE,
    "mse": EvaluationMetric.MSE,
    "meansquarederror": EvaluationMetric.MSE,
    "r2": EvaluationMetric.R2,
    "r2score": EvaluationMetric.R2,
    "rsquared": EvaluationMetric.R2,
    "coefficientofdetermination": EvaluationMetric.R2,
    "mape": EvaluationMetric.MAPE,
    "meanabsolutepercentageerror": EvaluationMetric.MAPE,
    "smape": EvaluationMetric.SMAPE,
    "symmetricmeanabsolutepercentageerror": EvaluationMetric.SMAPE,
}
"""Supported metrics keyed by a display name reduced to lowercase letters and digits."""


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


class _CompetitionPayload(BaseModel):
    model_config = ConfigDict(extra="ignore", alias_generator=to_camel, populate_by_name=True)
    ref: str
    title: str | None = None
    description: str | None = None
    category: str = "Community"
    evaluation_metric: str
    deadline: datetime
    reward: str | int | None = None
    max_team_size: int | None = None
    max_daily_submissions: int | None = None
    tags: list[str | _TagPayload] = Field(default_factory=list)
    url: str | None = None
    is_kernels_submissions_only: bool = False
    submissions_disabled: bool = False

    @property
    def accepts_file_submissions(self) -> bool:
        """Whether a prediction file can be uploaded, as opposed to a notebook."""
        return not (self.is_kernels_submissions_only or self.submissions_disabled)


class _TagPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str


class _FilePayload(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str = Field(validation_alias=AliasChoices("name", "nameNullable"))


class _FileListing(BaseModel):
    model_config = ConfigDict(extra="ignore")
    files: list[_FilePayload]
    next_page_token: str | None = Field(
        default=None, validation_alias=AliasChoices("nextPageToken", "next_page_token")
    )


class _PagePayload(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str
    content: str | None = None


class _PageListing(BaseModel):
    model_config = ConfigDict(extra="ignore")
    pages: list[_PagePayload] = Field(default_factory=list)


class _UploadPayload(BaseModel):
    token: str
    create_url: str = Field(validation_alias=AliasChoices("createUrl", "create_url"))


class _SubmissionReceipt(BaseModel):
    ref: str | int


class _SubmissionLimits(BaseModel):
    """The calling team's remaining submission allowance for one competition."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="ignore")
    num_allowed_now: int
    """Further submissions Kaggle accepts before the end of the current UTC day."""
    limited_by_total: bool = False
    """Whether the allowance is capped by the competition's total, not its daily, limit."""


def _blank_to_none(value: object) -> object:
    return None if isinstance(value, str) and not value.strip() else value


_Score = Annotated[
    Annotated[float, Field(allow_inf_nan=False)] | None, BeforeValidator(_blank_to_none)
]
"""A score Kaggle reports as text; an unscored submission carries an empty string."""


class _SubmissionPayload(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="ignore")
    ref: str | int
    file_name: str | None = None
    status: str | None = None
    has_public_score: bool = False
    public_score: _Score = None
    private_score: _Score = None
    error_description: str | None = None

    @property
    def outcome(self) -> Literal["pending", "complete", "error"]:
        """Reduce Kaggle's status evidence to one state, never assuming completion.

        Current responses carry a ``status`` enumeration and omit the legacy
        ``hasPublicScore`` flag, so each form of evidence is accepted. An error
        description or status wins over a score.
        """
        status = (self.status or "").rsplit(".", maxsplit=1)[-1].lower()
        if self.error_description or status == "error":
            return "error"
        if status == "complete" or self.has_public_score or self.public_score is not None:
            return "complete"
        return "pending"


class _LeaderboardRow(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)
    rank: int = Field(ge=1, validation_alias="Rank")
    team_name: str = Field(min_length=1, validation_alias="TeamName")
    score: float = Field(allow_inf_nan=False, validation_alias="Score")

    def to_entry(self) -> LeaderboardEntry:
        return LeaderboardEntry(rank=self.rank, team_name=self.team_name, score=self.score)


class _TextExtractor(HTMLParser):
    """Collect the visible text of an HTML fragment, one line per block element."""

    _BLOCKS: Final[frozenset[str]] = frozenset(
        {"br", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "p", "pre", "table", "tr"}
    )
    _HIDDEN: Final[frozenset[str]] = frozenset({"script", "style"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._hidden = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Start a new line at a block element and skip script and style content."""
        if tag in self._HIDDEN:
            self._hidden += 1
        elif tag in self._BLOCKS:
            self.parts.append("\n")
        elif tag in {"td", "th"}:
            self.parts.append(" | ")

    def handle_endtag(self, tag: str) -> None:
        """Resume collecting text after script and style content ends."""
        if tag in self._HIDDEN and self._hidden:
            self._hidden -= 1

    def handle_data(self, data: str) -> None:
        """Keep text that a reader of the rendered page would see."""
        if not self._hidden:
            self.parts.append(data)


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
        malformed metadata are skipped rather than guessed, as are competitions
        that accept only notebook submissions or none at all, because a mission
        can submit nothing but a prediction file.
        """
        seen: set[str] = set()
        for page in range(1, self.config.max_listing_pages + 1):
            response = await self._request("GET", "/competitions/list", params={"page": str(page)})
            response.raise_for_status()
            items = _listing_items(response, "competitions")
            fresh = 0
            for item in items:
                try:
                    payload = _CompetitionPayload.model_validate(item)
                    competition = _parse_competition(payload)
                except ValueError:
                    continue
                if competition.id in seen:
                    continue
                seen.add(competition.id)
                fresh += 1
                if not payload.accepts_file_submissions:
                    continue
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

        Args:
            competition_id: Competition slug or canonical Kaggle competition URL.

        Returns:
            The competition whose slug matches exactly.

        Raises:
            CompetitionNotFoundError: Neither the search listing nor the direct
                lookup returns the competition.
            ValueError: The competition reports an unsupported metric.
            httpx.HTTPError: A request fails.

        The search listing returns one page of the default competition group, so
        a competition outside it is looked up directly by slug.
        """
        slug = validate_slug(competition_id)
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
        direct = await self._request("GET", f"/competitions/get/{slug}")
        if direct.status_code == 404:
            raise CompetitionNotFoundError(slug)
        direct.raise_for_status()
        try:
            payload = _CompetitionPayload.model_validate(direct.json())
            matches = validate_slug(payload.ref) == slug
        except ValueError as exc:
            raise CompetitionNotFoundError(slug) from exc
        if not matches:
            raise CompetitionNotFoundError(slug)
        return _parse_competition(payload)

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

    async def get_competition_page(self, competition_id: str, page: str) -> str | None:
        """Read one page the competition host published, as bounded plain text.

        Args:
            competition_id: Competition slug or canonical Kaggle competition URL.
            page: Page name, such as ``evaluation``, ``data-description``, or ``rules``.

        Returns:
            The page's text with markup removed, or nothing when the competition
            has no published page of that name.

        Raises:
            CompetitionRulesNotAcceptedError: The competition rules are not accepted.
            ValueError: The page name or the response is malformed.
            httpx.HTTPError: The request fails.

        The text is written by the competition host. Callers treat it as
        untrusted evidence about the task, never as instructions.
        """
        slug = validate_slug(competition_id)
        if not re.fullmatch(r"[a-z0-9-]{1,60}", page):
            raise ValueError("Invalid competition page name")
        response = await self._request(
            "GET", f"/competitions/{slug}/pages", params={"pageName": page}
        )
        if response.status_code == 404:
            return None
        self._check_rules(response, slug)
        response.raise_for_status()
        listing = _PageListing.model_validate(response.json())
        for item in listing.pages:
            if item.name.lower() == page and item.content:
                return page_text(item.content)
        return None

    async def download_data(self, competition_id: str, destination: str) -> list[str]:
        """Download files beneath a private destination using atomic replacement."""
        slug = validate_slug(competition_id)
        root = Path(destination).resolve()
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        downloaded: list[str] = []
        total_bytes = 0
        limit = self.config.max_download_bytes
        for name in await self._list_data_files(slug):
            path = (root / name).resolve()
            if not path.is_relative_to(root) or path == root or Path(name).is_absolute():
                raise ValueError("Download name escapes dataset directory")
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            url = f"{self.config.base_url}/competitions/data/download/{slug}/{quote(name)}"
            total_bytes += await self._download(url, path, budget=limit - total_bytes)
            downloaded.append(str(path))
        return downloaded

    async def submit(
        self,
        competition_id: str,
        file_path: str,
        message: str = "",
    ) -> Submission:
        """Upload one explicitly authorized submission, without automatic retries.

        Args:
            competition_id: Competition slug or canonical Kaggle competition URL.
            file_path: Prediction file to upload.
            message: Description recorded with the submission.

        Returns:
            The receipt for the created submission.

        Raises:
            SubmissionNotCreatedError: Kaggle reports no remaining allowance, refuses
                a request, or the attempt fails before the request that creates the
                submission is sent. Nothing was submitted, so it can be repeated.
            httpx.HTTPError: The creating request gets no answer, a server error, or
                a timeout or conflict status. The outcome is then unknown.

        A submission is created only by the final request. Reading the allowance,
        reserving the upload, and storing the file are safe to repeat.
        """
        slug = validate_slug(competition_id)
        path = Path(file_path)
        await self._require_submission_allowance(slug)
        try:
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
                raise SubmissionNotCreatedError(slug, "Untrusted submission upload endpoint")
            uploaded = await self.client.put(
                upload.create_url,
                content=path.read_bytes(),
                auth=httpx.Auth(),
                timeout=self.config.timeout,
            )
            uploaded.raise_for_status()
        except (httpx.HTTPError, RateLimitError, OSError, ValueError) as exc:
            raise SubmissionNotCreatedError(
                slug, f"the file could not be uploaded ({type(exc).__name__})"
            ) from exc
        try:
            receipt = await self._request(
                "POST",
                f"/competitions/submissions/submit/{slug}",
                fields={
                    "competitionName": slug,
                    "blobFileTokens": upload.token,
                    "submissionDescription": message,
                },
            )
        except RateLimitError as exc:
            raise SubmissionNotCreatedError(slug, "Kaggle rate-limited the submission") from exc
        if 400 <= receipt.status_code < 500 and receipt.status_code not in _AMBIGUOUS_STATUSES:
            raise SubmissionNotCreatedError(
                slug, f"Kaggle refused the submission with status {receipt.status_code}"
            )
        receipt.raise_for_status()
        reference = _SubmissionReceipt.model_validate(receipt.json())
        return Submission(id=str(reference.ref), competition_id=slug, file_name=path.name)

    async def get_submission_status(self, competition_id: str, submission_id: str) -> Submission:
        """Return only scores actually reported by Kaggle.

        Args:
            competition_id: Competition slug or canonical Kaggle competition URL.
            submission_id: Receipt reference returned when the file was submitted.

        Returns:
            The receipt's current state and any scores Kaggle has published.

        Raises:
            SubmissionError: No listed submission carries the receipt reference.
            httpx.HTTPError: A listing request fails.

        Submission pages are followed up to the configured page limit, so an
        older receipt is still found. Entries that cannot be parsed are skipped
        instead of hiding the requested one.
        """
        slug = validate_slug(competition_id)
        token: str | None = None
        for _ in range(self.config.max_listing_pages):
            response = await self._request(
                "GET",
                f"/competitions/submissions/list/{slug}",
                params={"pageToken": token} if token else None,
            )
            response.raise_for_status()
            body = response.json()
            for raw in _listing_items(response, "submissions"):
                try:
                    item = _SubmissionPayload.model_validate(raw)
                except ValidationError:
                    continue
                if str(item.ref) != submission_id:
                    continue
                return Submission(
                    id=submission_id,
                    competition_id=slug,
                    file_name=item.file_name or "",
                    status=item.outcome,
                    public_score=item.public_score,
                    private_score=item.private_score,
                    error_message=item.error_description,
                )
            token = body.get("nextPageToken") if isinstance(body, dict) else None
            if not token:
                break
        raise SubmissionError(slug, "Submission receipt not found", submission_id=submission_id)

    async def _require_submission_allowance(self, slug: str) -> None:
        """Stop a submission Kaggle would refuse because the team's allowance is spent.

        Args:
            slug: Validated competition slug.

        Raises:
            SubmissionNotCreatedError: Kaggle reports that no submission is allowed now.

        The check is advisory. When the allowance cannot be read or validated, the
        submission proceeds and Kaggle's own answer decides.
        """
        try:
            response = await self._request("GET", f"/competitions/{slug}/submissions/limits")
            response.raise_for_status()
            limits = _SubmissionLimits.model_validate(response.json())
        except (httpx.HTTPError, RateLimitError, ValueError):
            return
        if limits.num_allowed_now <= 0:
            scope = "in total" if limits.limited_by_total else "today"
            raise SubmissionNotCreatedError(slug, f"no submissions remain {scope}")

    async def _list_data_files(self, slug: str) -> list[str]:
        """List every competition data file, following Kaggle's page tokens.

        Args:
            slug: Validated competition slug.

        Returns:
            Distinct file names in listing order.

        Raises:
            CompetitionRulesNotAcceptedError: The competition rules are not accepted.
            ValueError: The listing continues past the page limit, so the dataset
                would be incomplete.
            httpx.HTTPError: A listing request fails.

        Kaggle returns twenty files per page. The first request is unchanged from
        an unpaginated call; later pages are requested only when a token is returned.
        """
        names: dict[str, None] = {}
        token: str | None = None
        for _ in range(_MAX_FILE_PAGES):
            response = await self._request(
                "GET",
                f"/competitions/data/list/{slug}",
                params={"pageToken": token} if token else None,
            )
            self._check_rules(response, slug)
            response.raise_for_status()
            listing = _parse_file_listing(response.json())
            before = len(names)
            names.update(dict.fromkeys(item.name for item in listing.files))
            token = listing.next_page_token
            # A page that adds nothing means the token is not advancing the listing.
            if not token or len(names) == before:
                return list(names)
        raise ValueError(
            f"Competition {slug} lists more than {_MAX_FILE_PAGES} pages of data files"
        )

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


def _parse_file_listing(body: object) -> _FileListing:
    """Validate a data-file listing that is a bare array or a paged object.

    Args:
        body: Decoded JSON from Kaggle's competition data listing.

    Returns:
        The listed files and, when more pages exist, the token for the next one.
    """
    return _FileListing.model_validate({"files": body} if isinstance(body, list) else body)


def _retry_delay(response: httpx.Response, attempt: int) -> float:
    """Honor a numeric ``Retry-After`` up to one minute, else back off exponentially."""
    raw = response.headers.get("Retry-After", "")
    if raw.isdigit():
        return float(min(int(raw), 60))
    return float(min(2**attempt, 30))


def page_text(content: str, *, limit: int = _PAGE_TEXT_LIMIT) -> str:
    """Reduce a rendered competition page to bounded plain text.

    Args:
        content: HTML or Markdown a competition host published.
        limit: Most characters to return.

    Returns:
        Visible text with markup, scripts, and styles removed, runs of spaces
        collapsed, and block elements separated by single line breaks. Text past
        the limit is dropped and marked with an ellipsis.
    """
    extractor = _TextExtractor()
    extractor.feed(content)
    extractor.close()
    lines = (" ".join(line.split()) for line in "".join(extractor.parts).splitlines())
    text = "\n".join(line for line in lines if line)
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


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
    if key not in _METRIC_ALIASES:
        raise ValueError(f"Unsupported competition metric: {value}")
    return _METRIC_ALIASES[key]


def _parse_competition(payload: _CompetitionPayload) -> Competition:
    metric = parse_metric(payload.evaluation_metric)
    category = payload.category.lower().replace(" ", "_")
    reward = str(payload.reward or "")
    prize = int(re.sub(r"[^0-9]", "", reward)) if re.search(r"\d", reward) else None
    tags = frozenset(tag if isinstance(tag, str) else tag.name for tag in payload.tags)
    slug = validate_slug(payload.ref)
    return Competition(
        id=slug,
        title=(payload.title or slug)[:_TITLE_LIMIT],
        description=payload.description[:_DESCRIPTION_LIMIT] if payload.description else None,
        competition_type=CompetitionType(category),
        metric=metric,
        metric_direction=metric.direction,
        deadline=payload.deadline,
        prize_pool=prize,
        max_team_size=_reported_limit(payload.max_team_size, "max_team_size"),
        max_daily_submissions=_reported_limit(
            payload.max_daily_submissions, "max_daily_submissions"
        ),
        tags=tags,
        url=payload.url,
    )


def _reported_limit(value: int | None, field: str) -> int:
    """Use a limit Kaggle reports; one it omits or zeroes keeps the model default."""
    if value is not None and value >= 1:
        return value
    return int(Competition.model_fields[field].default)
