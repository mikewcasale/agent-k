"""Protect browser event names and resumable stream cursors.

(c) Mike Casale 2026.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, get_args

import pytest
from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.usage import RunUsage

from agent_k.events import (
    AGENT_K_EVENT_TYPES,
    AgentKEvent,
    EventData,
    EventEmitter,
    EventType,
    parse_last_event_id,
)
from agent_k.providers import resolve_model
from agent_k.tracking import ReportedToolset, ToolTask

__all__ = ()

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"


def test_event_literal_and_runtime_registry_are_identical() -> None:
    """Prevent accepted worker events from diverging from the public registry."""
    assert set(get_args(EventType)) == AGENT_K_EVENT_TYPES


def test_frontend_event_union_matches_backend_event_names() -> None:
    """Verify the checked-in browser contract rather than a duplicated fixture."""
    source = (FRONTEND / "lib/types/events.ts").read_text(encoding="utf-8")
    union = source.split("export type AgentKEventType =", 1)[1].split(
        "export type AgentKEvent<", 1
    )[0]
    assert set(re.findall(r'"([a-z-]+)"', union)) == AGENT_K_EVENT_TYPES


def test_chat_transform_forwards_terminal_events() -> None:
    """Prevent the terminal event from being dropped by the chat stream adapter."""
    source = (FRONTEND / "app/(chat)/api/chat/route.ts").read_text(encoding="utf-8")
    registry = source.split("const agentKEventTypes = new Set([", 1)[1].split("]);", 1)[0]
    assert '"mission-complete"' in registry


@pytest.mark.parametrize(("value", "expected"), [(None, 0), ("", 0), ("0", 0), ("19", 19)])
def test_last_event_id_accepts_only_resumable_cursors(value: str | None, expected: int) -> None:
    """Parse valid SSE cursors without changing their durable sequence."""
    assert parse_last_event_id(value) == expected


@pytest.mark.parametrize("value", ["-1", "1.5", "not-a-sequence"])
def test_last_event_id_rejects_invalid_cursors(value: str) -> None:
    """Reject cursors that could cause skipped or ambiguous replay."""
    with pytest.raises(ValueError, match="non-negative integer"):
        parse_last_event_id(value)


@dataclass
class _Journal:
    """In-memory event sink recording what a mission would persist."""

    events: list[AgentKEvent] = field(default_factory=list)
    available: bool = True

    async def append_event(
        self, mission_id: str, event_type: EventType, data: EventData, *, timestamp: datetime
    ) -> AgentKEvent:
        if not self.available:
            raise ConnectionError("event store unreachable")
        event = AgentKEvent(
            event_id=f"event-{len(self.events) + 1}",
            sequence=len(self.events) + 1,
            mission_id=mission_id,
            type=event_type,
            timestamp=timestamp,
            data=data,
        )
        self.events.append(event)
        return event


@dataclass
class _Deps:
    emitter: EventEmitter | None


async def _call(deps: _Deps, name: str, arguments: dict[str, Any]) -> Any:
    tools: FunctionToolset[_Deps] = FunctionToolset()

    @tools.tool
    def lookup(query: str) -> list[str]:
        """Return one entry per query word."""
        return query.split()

    @tools.tool
    def refuse(query: str) -> str:
        """Always ask the model to try again."""
        raise ModelRetry(f"No results for {query}")

    @tools.tool
    def quiet() -> str:
        """Return without a reported task."""
        return "done"

    toolset = ReportedToolset(
        tools,
        tasks={
            "lookup": ToolTask("research-techniques", "web_search"),
            "refuse": ToolTask("research-leaderboard", "kaggle_mcp"),
        },
    )
    model = resolve_model("devstral:http://127.0.0.1:1/v1")
    assert not isinstance(model, str)
    context = RunContext(
        deps=deps, model=model, usage=RunUsage(), tool_call_id="call-1", tool_name=name
    )
    available = await toolset.get_tools(context)
    return await toolset.call_tool(name, arguments, context, available[name])


async def test_reported_tool_calls_emit_bounded_start_and_result_events() -> None:
    journal = _Journal()
    deps = _Deps(EventEmitter("mission", journal))

    result = await _call(deps, "lookup", {"query": "gradient boosting " + "x" * 2_000})

    assert result[:2] == ["gradient", "boosting"]
    start, finish = journal.events
    assert (start.type, finish.type) == ("tool-start", "tool-result")
    assert isinstance(start.data, dict) and isinstance(finish.data, dict)
    assert start.data["taskId"] == finish.data["taskId"] == "research-techniques"
    assert start.data["toolCallId"] == finish.data["toolCallId"] == "call-1"
    assert (start.data["toolType"], start.data["operation"]) == ("web_search", "lookup")
    assert isinstance(start.data["params"], dict)
    assert len(str(start.data["params"]["query"])) <= 503
    assert finish.data["result"] == {"count": 3}


async def test_tool_retry_is_reported_and_still_reaches_the_agent() -> None:
    journal = _Journal()

    with pytest.raises(ModelRetry, match="No results"):
        await _call(_Deps(EventEmitter("mission", journal)), "refuse", {"query": "auc"})

    assert [event.type for event in journal.events] == ["tool-start", "tool-error"]
    assert isinstance(journal.events[1].data, dict)
    assert journal.events[1].data["error"] == "No results for auc"


async def test_tools_run_without_an_emitter_a_task_or_a_reachable_event_store() -> None:
    journal = _Journal()

    assert await _call(_Deps(None), "lookup", {"query": "a b"}) == ["a", "b"]
    assert await _call(_Deps(EventEmitter("mission", journal)), "quiet", {}) == "done"
    assert journal.events == []
    journal.available = False
    assert await _call(_Deps(EventEmitter("mission", journal)), "lookup", {"query": "a"}) == ["a"]
