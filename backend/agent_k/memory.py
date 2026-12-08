"""Public Pydantic AI tools for mission-scoped, durable memory records.

(c) Mike Casale 2026.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final

from pydantic import StringConstraints
from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.toolsets import FunctionToolset

__all__ = ("MemoryDeps", "NoteName", "memory_toolset", "read_memory", "write_memory")

_NOTE_LIMIT_BYTES: Final[int] = 65_536
_TOOL_RETRIES: Final[int] = 2

NoteName = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9-]{1,100}$")]
"""Note identifier; a violation is returned to the model as a retry prompt.

The pattern is published in the tool schema and confines every note to one file
directly beneath the mission's memory directory.
"""


@dataclass
class MemoryDeps:
    """Directory owned by the current mission process."""

    memory_root: Path


memory_toolset: FunctionToolset[MemoryDeps] = FunctionToolset(
    id="memory", max_retries=_TOOL_RETRIES
)


@memory_toolset.tool
def read_memory(ctx: RunContext[MemoryDeps], name: NoteName) -> str:
    """Read an existing mission note.

    Args:
        ctx: Current mission dependencies.
        name: A simple note identifier using letters, numbers, or hyphens.
    """
    path = _note_path(ctx.deps.memory_root, name)
    if not path.is_file():
        raise ModelRetry(f"No memory note named {name!r} exists; write it before reading it")
    return path.read_text(encoding="utf-8")


@memory_toolset.tool
def write_memory(ctx: RunContext[MemoryDeps], name: NoteName, content: str) -> str:
    """Atomically write a bounded mission note.

    Args:
        ctx: Current mission dependencies.
        name: A simple note identifier using letters, numbers, or hyphens.
        content: Evidence or reasoning to retain for this mission.
    """
    size = len(content.encode("utf-8"))
    if size > _NOTE_LIMIT_BYTES:
        raise ModelRetry(
            f"Memory notes are limited to {_NOTE_LIMIT_BYTES} bytes; this one is {size}. "
            "Shorten it or split it across notes"
        )
    path = _note_path(ctx.deps.memory_root, name)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    return name


def _note_path(root: Path, name: str) -> Path:
    path = root / f"{name}.md"
    if path.is_symlink():
        raise ValueError("Memory notes may not be symbolic links")
    return path
