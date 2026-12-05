"""Bridge mission events, tool activity, and artifacts to the fenced worker API.

(c) Mike Casale 2026.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import asyncio
import time
from collections.abc import Awaitable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol, TypeVar
from uuid import NAMESPACE_URL, uuid4, uuid5

import logfire
from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.toolsets import ToolsetTool, WrapperToolset

from .events import AgentKEvent, EventData, EventEmitter, EventType
from .stores import ArtifactReference, JobLease, WorkerEvent

if TYPE_CHECKING:
    from .runner import WorkerApiClient

__all__ = ("EmitsEvents", "MissionTracker", "ReportedToolset", "ToolKind", "ToolTask")

_PREVIEW_CHARACTERS: Final[int] = 500

ToolKind = Literal["web_search", "kaggle_mcp", "code_executor", "memory", "browser"]
"""Tool categories the browser renders."""


class EmitsEvents(Protocol):
    """Agent dependencies that may carry the mission's event emitter."""

    emitter: EventEmitter | None


EmitsEventsT = TypeVar("EmitsEventsT", bound=EmitsEvents)
"""Type variable for agent dependencies that can report tool activity."""


@dataclass(frozen=True, slots=True)
class ToolTask:
    """Browser task and tool category that one tool's activity is reported against."""

    task_id: str
    tool_type: ToolKind


@dataclass
class ReportedToolset(WrapperToolset[EmitsEventsT]):
    """Report each wrapped tool call to the mission event stream.

    Reporting is advisory. A tool runs and returns normally when the run carries
    no emitter, the tool has no task, or an event cannot be delivered. Events hold
    bounded previews, never full tool results.

    Example:
        ```python
        toolset = ReportedToolset(
            research_toolset,
            tasks={"search_papers": ToolTask("research-techniques", "web_search")},
        )
        ```
    """

    tasks: Mapping[str, ToolTask] = field(default_factory=dict)
    """Reported tools by name; calls to other tools pass through silently."""

    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: RunContext[EmitsEventsT],
        tool: ToolsetTool[EmitsEventsT],
    ) -> Any:
        """Run the wrapped tool, emitting its start and its result or error."""
        emitter, task = ctx.deps.emitter, self.tasks.get(name)
        if emitter is None or task is None:
            return await super().call_tool(name, tool_args, ctx, tool)
        call_id = ctx.tool_call_id or uuid4().hex
        started = time.monotonic()
        await _report(
            emitter.emit_tool_start(
                task.task_id,
                call_id,
                task.tool_type,
                name,
                {key: _preview(value) for key, value in tool_args.items()},
            )
        )
        try:
            result = await super().call_tool(name, tool_args, ctx, tool)
        except ModelRetry as exc:
            await _report(emitter.emit_tool_error(task.task_id, call_id, _clip(exc.message)))
            raise
        except Exception as exc:
            await _report(emitter.emit_tool_error(task.task_id, call_id, type(exc).__name__))
            raise
        duration_ms = int((time.monotonic() - started) * 1000)
        await _report(
            emitter.emit_tool_result(task.task_id, call_id, _preview(result), duration_ms)
        )
        return result


@dataclass
class MissionTracker:
    """Serialize worker writes with deterministic event identities."""

    lease: JobLease
    client: WorkerApiClient
    sequence: int = 0
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)

    async def append_event(
        self,
        mission_id: str,
        event_type: EventType,
        data: EventData,
        *,
        timestamp: datetime,
    ) -> AgentKEvent:
        """Persist an event before returning its browser representation."""
        if mission_id != str(self.lease.mission_id):
            raise ValueError("Event mission does not match the fenced lease")
        async with self._lock:
            sequence = self.sequence + 1
            event_id = uuid5(NAMESPACE_URL, f"agent-k:{self.lease.job_id}:{sequence}")
            event = WorkerEvent(
                event_id=event_id,
                sequence=sequence,
                type=event_type,
                timestamp=timestamp,
                data=data,
            )
            await self.client.append_events(self.lease, (event,))
            self.sequence = sequence
        return AgentKEvent(
            event_id=str(event_id),
            sequence=sequence,
            mission_id=mission_id,
            type=event_type,
            timestamp=timestamp,
            data=data,
        )

    async def upload(self, path: Path, *, role: str) -> ArtifactReference:
        """Upload an immutable artifact through a scoped, expiring URL."""
        signed = await self.client.request_upload(
            self.lease,
            path,
            content_type="application/octet-stream",
            role=role,
        )
        return await self.client.upload_file(self.lease, signed, path, role=role)


async def _report(emission: Awaitable[AgentKEvent]) -> None:
    """Deliver one advisory event without letting its failure reach the agent."""
    try:
        await emission
    except Exception as exc:
        logfire.warn("tool_activity_unreported", error_type=type(exc).__name__)


def _preview(value: Any) -> EventData:
    """Reduce a tool argument or result to a small JSON-compatible preview."""
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, str):
        return _clip(value)
    if isinstance(value, Sequence | Mapping | set | frozenset):
        return {"count": len(value)}
    return _clip(type(value).__name__)


def _clip(text: str) -> str:
    if len(text) > _PREVIEW_CHARACTERS:
        return text[:_PREVIEW_CHARACTERS].rstrip() + "..."
    return text
