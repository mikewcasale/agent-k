"""Worker API client and isolated process entrypoints.

(c) Mike Casale 2025.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import argparse
import asyncio
import hashlib
import inspect
import json
import os
import sys
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any, Final, Literal, Self

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .datasets import DataModality
from .evaluator import CandidateResult, CandidateSpec, CandidateStatus
from .observability import configure_observability
from .stores import (
    AppendEventsReceipt,
    ArtifactCompleteResponse,
    ArtifactReference,
    ArtifactUploadSpec,
    ClaimJobsRequest,
    ClaimJobsResponse,
    ControlDirective,
    HeartbeatRequest,
    HeartbeatResponse,
    JobCompletionRequest,
    JobCompletionResponse,
    JobFailureRequest,
    JobFailureResponse,
    JobLease,
    MigrationCreateRequest,
    MigrationCreateResponse,
    MigrationRecord,
    MissionInterruptedError,
    MissionRunResult,
    MissionSnapshot,
    MissionSnapshotRecord,
    SignedArtifactURL,
    SnapshotReceipt,
    WorkerEvent,
)

__all__ = (
    "MissionProcessOutcome",
    "WorkerApiClient",
    "WorkerApiError",
    "main",
    "retry_delay",
)

_CHUNK_SIZE = 1024 * 1024
_RETRYABLE_STATUSES: Final[frozenset[int]] = frozenset({502, 503, 504})
"""Gateway and availability statuses returned while the API restarts or is overloaded."""

_TRANSFER_RETRYABLE_STATUSES: Final[frozenset[int]] = frozenset({500, 502, 503, 504})
"""Object-storage statuses that ask the client to send the same request again."""

_RETRY_CEILING_SECONDS: Final[float] = 30.0


class WorkerApiError(RuntimeError):
    """Structured failure returned by the authenticated worker API."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool,
        status_code: int,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.status_code = status_code
        self.details = details


class _ErrorBody(BaseModel):
    """The fields of an API error a worker acts on; any it lacks take a default."""

    model_config = ConfigDict(extra="ignore")

    code: str = "worker_api_error"
    message: str = "Worker API request failed"
    retryable: bool | None = None
    """Whether the API says to retry; decided by the status code when unstated."""
    details: dict[str, Any] | None = None


class _ErrorEnvelope(BaseModel):
    """An API error response, read leniently so a newer API's additions are ignored."""

    model_config = ConfigDict(extra="ignore")

    error: _ErrorBody = Field(default_factory=_ErrorBody)


class MissionProcessOutcome(BaseModel):
    """Envelope a mission process writes for its worker: a result or a checkpointed control.

    The mission process writes it and the worker validates it with the same model,
    so an envelope that is incomplete for its status is rejected on either side.
    """

    model_config = ConfigDict(extra="forbid")

    status: Literal["completed", "interrupted"]
    result: MissionRunResult | None = None
    action: Literal["pause", "cancel"] | None = None
    reason: str | None = None
    final_event_sequence: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_status_payload(self) -> Self:
        """Require the result of a completion and the control a pause or cancel acknowledged."""
        if self.status == "completed" and self.result is None:
            raise ValueError("a completed mission must carry its result")
        if self.status == "interrupted" and (
            self.action is None or self.final_event_sequence is None
        ):
            raise ValueError("an interrupted mission must carry its action and event sequence")
        return self


class WorkerApiClient:
    """Authenticated async client for fenced worker operations."""

    def __init__(
        self,
        base_url: str,
        worker_id: str,
        token: str,
        *,
        timeout_seconds: float = 30.0,
        request_attempts: int = 4,
        retry_seconds: float = 0.5,
    ) -> None:
        """Bind a client to one worker identity.

        Args:
            base_url: HTTP or HTTPS origin of the worker API.
            worker_id: Identity sent with every request.
            token: Bearer token issued to that identity.
            timeout_seconds: Deadline for one API request.
            request_attempts: Times a repeatable request is sent before its failure
                is reported; one disables retries.
            retry_seconds: Wait before the first retry, doubled for each later one.

        Raises:
            ValueError: The URL, identity, token, or retry settings are invalid.
        """
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must be HTTP or HTTPS")
        if not worker_id or not token:
            raise ValueError("worker_id and token are required")
        if request_attempts < 1 or retry_seconds < 0:
            raise ValueError("request_attempts must be positive and retry_seconds non-negative")
        self._worker_id = worker_id
        self._request_attempts = request_attempts
        self._retry_seconds = retry_seconds
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={
                "Authorization": f"Bearer {token}",
                "X-Worker-Id": worker_id,
                "User-Agent": "agent-k-worker/1.0",
            },
            timeout=httpx.Timeout(timeout_seconds),
        )
        self._transfer_client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=30.0, read=3600.0, write=3600.0, pool=30.0)
        )

    @property
    def worker_id(self) -> str:
        """Return the identity bound to this client and its bearer token."""
        return self._worker_id

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_args: object) -> None:
        await self.close()

    async def close(self) -> None:
        """Release network connections held by the worker client."""
        await self._client.aclose()
        await self._transfer_client.aclose()

    async def claim_jobs(
        self,
        capabilities: tuple[str, ...],
        *,
        lease_seconds: int = 60,
        max_jobs: int = 1,
    ) -> ClaimJobsResponse:
        """Atomically claim available work from the runtime queue."""
        request = ClaimJobsRequest(
            worker_id=self.worker_id,
            capabilities=capabilities,
            lease_seconds=lease_seconds,
            max_jobs=max_jobs,
        )
        # A claim whose response is lost leaves a lease this worker never learns of, so
        # the polling loop asks again at its own pace instead of repeating it here.
        payload = await self._request_json(
            "POST",
            "/api/worker/v1/jobs/claim",
            retry=False,
            json=request.model_dump(mode="json", by_alias=True),
        )
        return ClaimJobsResponse.model_validate(payload)

    async def heartbeat(
        self,
        lease: JobLease,
        *,
        progress: float | None = None,
        current_phase: str | None = None,
        current_task_id: str | None = None,
    ) -> HeartbeatResponse:
        """Renew a lease and read its current control directive."""
        request = HeartbeatRequest(
            worker_id=self.worker_id,
            lease_id=lease.lease_id,
            progress=progress,
            current_phase=current_phase,
            current_task_id=current_task_id,
        )
        # The heartbeat loop repeats on its own interval, which the lease is sized to.
        payload = await self._request_json(
            "POST",
            f"/api/worker/v1/jobs/{lease.job_id}/heartbeat",
            retry=False,
            json=request.model_dump(mode="json", by_alias=True, exclude_none=True),
        )
        return HeartbeatResponse.model_validate(payload)

    async def append_events(
        self,
        lease: JobLease,
        events: tuple[WorkerEvent, ...],
    ) -> AppendEventsReceipt:
        """Append a contiguous, idempotent event batch."""
        payload = await self._request_json(
            "POST",
            f"/api/worker/v1/jobs/{lease.job_id}/events",
            json={
                "workerId": self.worker_id,
                "leaseId": str(lease.lease_id),
                "events": [event.model_dump(mode="json", by_alias=True) for event in events],
            },
        )
        return AppendEventsReceipt.model_validate(payload)

    async def save_snapshot(
        self,
        lease: JobLease,
        snapshot: MissionSnapshot,
    ) -> SnapshotReceipt:
        """Save an immutable checkpoint under the current lease."""
        payload = await self._request_json(
            "POST",
            f"/api/worker/v1/jobs/{lease.job_id}/snapshots",
            json={
                "workerId": self.worker_id,
                "leaseId": str(lease.lease_id),
                "snapshot": snapshot.model_dump(mode="json", by_alias=True),
            },
        )
        return SnapshotReceipt.model_validate(payload)

    async def get_snapshot(
        self,
        lease: JobLease,
        snapshot_id: uuid.UUID,
    ) -> MissionSnapshotRecord:
        """Fetch a checkpoint and artifact references through the fenced lease."""
        payload = await self._request_json(
            "GET",
            f"/api/worker/v1/jobs/{lease.job_id}/snapshots/{snapshot_id}",
            params={"leaseId": str(lease.lease_id)},
        )
        return MissionSnapshotRecord.model_validate(payload)

    async def get_control(self, lease: JobLease) -> ControlDirective:
        """Read a pause or cancellation request without renewing the lease."""
        payload = await self._request_json(
            "GET",
            f"/api/worker/v1/jobs/{lease.job_id}/control",
            params={"leaseId": str(lease.lease_id)},
        )
        return ControlDirective.model_validate(payload)

    async def complete_job(
        self,
        lease: JobLease,
        result: MissionRunResult,
        *,
        idempotency_key: str,
    ) -> JobCompletionResponse:
        """Commit a successful mission after its durable terminal event."""
        request = JobCompletionRequest(
            worker_id=self.worker_id,
            lease_id=lease.lease_id,
            idempotency_key=idempotency_key,
            result=result,
            final_event_sequence=result.final_event_sequence,
            artifacts=result.artifacts,
        )
        payload = await self._request_json(
            "POST",
            f"/api/worker/v1/jobs/{lease.job_id}/complete",
            json=request.model_dump(mode="json", by_alias=True),
        )
        return JobCompletionResponse.model_validate(payload)

    async def fail_job(
        self,
        lease: JobLease,
        request: JobFailureRequest,
    ) -> JobFailureResponse:
        """Commit a structured failure or server-authorized retry."""
        payload = await self._request_json(
            "POST",
            f"/api/worker/v1/jobs/{lease.job_id}/fail",
            json=request.model_dump(mode="json", by_alias=True),
        )
        return JobFailureResponse.model_validate(payload)

    async def request_upload(
        self,
        lease: JobLease,
        path: Path,
        *,
        content_type: str,
        role: str,
    ) -> SignedArtifactURL:
        """Reserve an immutable object and obtain a checksum-bound S3 PUT URL."""
        size_bytes, sha256 = await asyncio.to_thread(_file_metadata, path)
        request = ArtifactUploadSpec(
            worker_id=self.worker_id,
            lease_id=lease.lease_id,
            name=path.name,
            content_type=content_type,
            size_bytes=size_bytes,
            sha256=sha256,
            role=role,
        )
        payload = await self._request_json(
            "POST",
            f"/api/worker/v1/jobs/{lease.job_id}/artifacts/upload-url",
            json=request.model_dump(mode="json", by_alias=True),
        )
        return SignedArtifactURL.model_validate(payload)

    async def upload_file(
        self,
        lease: JobLease,
        signed: SignedArtifactURL,
        path: Path,
        *,
        role: str,
    ) -> ArtifactReference:
        """Upload and server-verify a file without exposing S3 credentials."""
        size_bytes, sha256 = await asyncio.to_thread(_file_metadata, path)
        await self._put_file(signed, path)
        payload = await self._request_json(
            "POST",
            (f"/api/worker/v1/jobs/{lease.job_id}/artifacts/{signed.artifact_id}/complete"),
            json={
                "workerId": self.worker_id,
                "leaseId": str(lease.lease_id),
                "sha256": sha256,
                "sizeBytes": size_bytes,
            },
        )
        response_id = ArtifactCompleteResponse.model_validate(payload).artifact_id
        if response_id != signed.artifact_id:
            raise WorkerApiError(
                "artifact_id_mismatch",
                "Artifact completion returned a different identifier",
                retryable=False,
                status_code=502,
            )
        return ArtifactReference(artifact_id=response_id, role=role)

    async def upload_signed_file(self, signed: SignedArtifactURL, path: Path) -> None:
        """Upload a checksum-bound source whose completion uses a separate endpoint."""
        await self._put_file(signed, path)

    async def request_download(
        self,
        lease: JobLease,
        artifact_id: uuid.UUID,
    ) -> SignedArtifactURL:
        """Obtain a short-lived GET URL for an available mission artifact."""
        payload = await self._request_json(
            "POST",
            f"/api/worker/v1/jobs/{lease.job_id}/artifacts/{artifact_id}/download-url",
            json={"workerId": self.worker_id, "leaseId": str(lease.lease_id)},
        )
        return SignedArtifactURL.model_validate(payload)

    async def download_file(
        self,
        signed: SignedArtifactURL,
        destination: Path,
        *,
        expected_sha256: str,
        expected_size: int,
    ) -> None:
        """Download an artifact atomically and verify its immutable metadata.

        Args:
            signed: Short-lived GET URL for the artifact.
            destination: Final path, replaced only by a verified download.
            expected_sha256: Digest recorded when the artifact was stored.
            expected_size: Size in bytes recorded when the artifact was stored.

        Raises:
            WorkerApiError: The bytes received do not match the recorded size or digest.
            httpx.HTTPError: The transfer still fails after the configured attempts.

        An interrupted transfer, or one object storage asks to be repeated, starts
        again from the first byte. A completed transfer that fails verification is
        never repeated.
        """
        for attempt in range(self._request_attempts):
            final = attempt + 1 == self._request_attempts
            try:
                if await self._download_once(
                    signed,
                    destination,
                    expected_sha256=expected_sha256,
                    expected_size=expected_size,
                    final=final,
                ):
                    return
            except httpx.TransportError:
                if final:
                    raise
            await asyncio.sleep(retry_delay(attempt, self._retry_seconds))
        raise RuntimeError("Download retry loop terminated without a result")

    async def create_migration_upload(
        self,
        request: MigrationCreateRequest,
    ) -> MigrationCreateResponse:
        """Create a content-addressed legacy migration upload."""
        payload = await self._request_json(
            "POST",
            "/api/worker/v1/migrations",
            json=request.model_dump(mode="json", by_alias=True),
        )
        return MigrationCreateResponse.model_validate(payload)

    async def complete_migration_upload(
        self,
        migration_id: uuid.UUID,
        *,
        idempotency_key: str,
        sha256: str,
        size_bytes: int,
    ) -> MigrationRecord:
        """Confirm an uploaded migration source for asynchronous import."""
        payload = await self._request_json(
            "POST",
            f"/api/worker/v1/migrations/{migration_id}/complete",
            json={
                "workerId": self.worker_id,
                "idempotencyKey": idempotency_key,
                "sha256": sha256,
                "sizeBytes": size_bytes,
            },
        )
        return MigrationRecord.model_validate(payload)

    async def get_migration(self, migration_id: uuid.UUID) -> MigrationRecord:
        """Read one migration's asynchronous processing status."""
        payload = await self._request_json(
            "GET",
            f"/api/worker/v1/migrations/{migration_id}",
        )
        return MigrationRecord.model_validate(payload)

    async def _download_once(
        self,
        signed: SignedArtifactURL,
        destination: Path,
        *,
        expected_sha256: str,
        expected_size: int,
        final: bool,
    ) -> bool:
        """Attempt one verified download; report False when storage asks for a retry."""
        temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
        digest = hashlib.sha256()
        size = 0
        try:
            async with self._transfer_client.stream(
                "GET",
                signed.url,
                headers=signed.headers,
            ) as response:
                if response.status_code in _TRANSFER_RETRYABLE_STATUSES and not final:
                    return False
                response.raise_for_status()
                with temporary.open("xb") as target:
                    os.chmod(temporary, 0o600)
                    async for chunk in response.aiter_bytes(_CHUNK_SIZE):
                        size += len(chunk)
                        if size > expected_size:
                            raise WorkerApiError(
                                "artifact_size_mismatch",
                                "Downloaded artifact exceeded its expected size",
                                retryable=False,
                                status_code=502,
                            )
                        digest.update(chunk)
                        target.write(chunk)
            if size != expected_size or digest.hexdigest() != expected_sha256:
                raise WorkerApiError(
                    "artifact_integrity_mismatch",
                    "Downloaded artifact failed size or checksum validation",
                    retryable=False,
                    status_code=502,
                )
            temporary.replace(destination)
            return True
        finally:
            temporary.unlink(missing_ok=True)

    async def _put_file(self, signed: SignedArtifactURL, path: Path) -> None:
        """Send a file to its checksum-bound URL, repeating interrupted transfers.

        The signed URL fixes the object key and checksum, so sending the same
        bytes again can only store the same object.
        """
        for attempt in range(self._request_attempts):
            final = attempt + 1 == self._request_attempts
            try:
                response = await self._transfer_client.put(
                    signed.url,
                    headers=signed.headers,
                    content=_iter_file(path),
                )
            except httpx.TransportError:
                if final:
                    raise
            else:
                if final or response.status_code not in _TRANSFER_RETRYABLE_STATUSES:
                    response.raise_for_status()
                    return
            await asyncio.sleep(retry_delay(attempt, self._retry_seconds))
        raise RuntimeError("Upload retry loop terminated without a response")

    async def _request_json(
        self,
        method: str,
        path: str,
        *,
        retry: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Send one API request and return its JSON object.

        Args:
            method: HTTP method.
            path: Path beneath the worker API origin.
            retry: Whether the request may be sent again after a transport failure
                or a gateway status. Every fenced write is deduplicated by the
                server, through an event identifier, a snapshot sequence, or an
                idempotency key, so repeating one cannot apply it twice.
            **kwargs: Request options passed to the HTTP client.

        Raises:
            WorkerApiError: The API reports an error, returns an invalid body, or
                stays unreachable after the permitted attempts. An unreachable API
                is reported as retryable with code ``worker_api_unreachable``.
        """
        attempts = self._request_attempts if retry else 1
        for attempt in range(attempts):
            final = attempt + 1 == attempts
            try:
                response = await self._client.request(method, path, **kwargs)
            except httpx.TransportError as error:
                if final:
                    raise WorkerApiError(
                        "worker_api_unreachable",
                        f"Worker API request failed in transit: {type(error).__name__}",
                        retryable=True,
                        status_code=503,
                    ) from error
            else:
                if final or response.status_code not in _RETRYABLE_STATUSES:
                    return _decode_response(response)
            await asyncio.sleep(retry_delay(attempt, self._retry_seconds))
        raise RuntimeError("Request retry loop terminated without a response")


def retry_delay(attempt: int, base_seconds: float) -> float:
    """Return the wait before the retry that follows a failed attempt.

    Args:
        attempt: Zero-based index of the attempt that just failed.
        base_seconds: Wait after the first failure.

    Returns:
        The base doubled for each earlier failure, at most thirty seconds.
    """
    return float(min(base_seconds * 2**attempt, _RETRY_CEILING_SECONDS))


def _decode_response(response: httpx.Response) -> dict[str, Any]:
    """Return a successful response's JSON object or raise its structured error.

    An error response that is not the API's envelope, such as one a gateway
    writes while the API restarts, raises the same error type with a generic
    code and is retryable when its status is a server error.
    """
    try:
        payload = response.json()
    except ValueError as error:
        raise WorkerApiError(
            "invalid_worker_response",
            "Worker API returned a non-JSON response",
            retryable=response.status_code >= 500,
            status_code=response.status_code,
        ) from error
    if response.is_error:
        try:
            detail = _ErrorEnvelope.model_validate(payload).error
        except ValidationError:
            # A gateway in front of the API answers in its own shape, not the envelope.
            detail = _ErrorBody()
        retryable = response.status_code >= 500 if detail.retryable is None else detail.retryable
        raise WorkerApiError(
            detail.code,
            detail.message,
            retryable=retryable,
            status_code=response.status_code,
            details=detail.details,
        )
    if not isinstance(payload, dict):
        raise WorkerApiError(
            "invalid_worker_response",
            "Worker API returned an invalid JSON envelope",
            retryable=False,
            status_code=response.status_code,
        )
    return payload


async def _run_candidate(spec_path: Path, output_path: Path) -> int:
    spec = CandidateSpec.model_validate_json(spec_path.read_text(encoding="utf-8"))
    input_root = spec_path.resolve().parent
    output_root = output_path.resolve().parent
    started = asyncio.get_running_loop().time()
    try:
        modality = spec.problem_type.modality
        run_candidate: Callable[..., CandidateResult | Awaitable[CandidateResult]]
        if modality is DataModality.TABULAR:
            from .tabular import run_candidate as run_tabular

            run_candidate = run_tabular
        elif modality is DataModality.VISION:
            from .vision import run_candidate as run_vision

            run_candidate = run_vision
        else:
            from .text import run_candidate as run_text

            run_candidate = run_text
        outcome = run_candidate(spec, input_root=input_root, output_root=output_root)
        result = await outcome if inspect.isawaitable(outcome) else outcome
    except Exception as error:
        result = CandidateResult(
            candidate_id=spec.candidate_id,
            status=CandidateStatus.FAILED,
            duration_seconds=asyncio.get_running_loop().time() - started,
            error=f"{type(error).__name__}: {error}",
        )
    _write_private_json(output_path, result.model_dump(mode="json"))
    return 0 if result.status is CandidateStatus.SUCCEEDED else 1


async def _run_mission(job_path: Path, output_path: Path) -> int:
    configure_observability(
        service_name="agent-k-mission",
        environment=os.environ.get("AGENT_K_ENVIRONMENT", "production"),
    )
    lease = JobLease.model_validate_json(job_path.read_text(encoding="utf-8"))
    base_url = os.environ["AGENT_K_API_URL"]
    worker_id = os.environ["AGENT_K_WORKER_ID"]
    token = os.environ["AGENT_K_WORKER_TOKEN"]
    workdir = output_path.resolve().parent
    async with WorkerApiClient(base_url, worker_id, token) as client:
        try:
            from .mission import run_mission

            result = await run_mission(lease, client, workdir)
            outcome = MissionProcessOutcome(status="completed", result=result)
            code = 0
        except MissionInterruptedError as error:
            outcome = MissionProcessOutcome(
                status="interrupted",
                action=error.action,
                reason=error.reason,
                final_event_sequence=error.final_event_sequence,
            )
            code = 3
    _write_private_json(output_path, outcome.model_dump(mode="json", by_alias=True))
    return code


def _file_metadata(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as source:
        while chunk := source.read(_CHUNK_SIZE):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


async def _iter_file(path: Path) -> AsyncIterator[bytes]:
    with path.open("rb") as source:
        while chunk := await asyncio.to_thread(source.read, _CHUNK_SIZE):
            yield chunk


def _write_private_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("x", encoding="utf-8") as target:
        os.chmod(temporary, 0o600)
        json.dump(payload, target, sort_keys=True, separators=(",", ":"))
        target.write("\n")
        target.flush()
        os.fsync(target.fileno())
    temporary.replace(path)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m agent_k.runner")
    commands = parser.add_subparsers(dest="command", required=True)
    candidate = commands.add_parser("candidate")
    candidate.add_argument("--spec", type=Path, required=True)
    candidate.add_argument("--output", type=Path, required=True)
    mission = commands.add_parser("mission")
    mission.add_argument("--job", type=Path, required=True)
    mission.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the candidate or mission child-process entrypoint."""
    arguments = _parser().parse_args(argv)
    if arguments.command == "candidate":
        return asyncio.run(_run_candidate(arguments.spec, arguments.output))
    return asyncio.run(_run_mission(arguments.job, arguments.output))


if __name__ == "__main__":
    sys.exit(main())
