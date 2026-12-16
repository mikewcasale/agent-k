"""Mission graph declaration for the durable five-phase orchestration.

(c) Mike Casale 2026.
Licensed under the MIT License.
"""

from __future__ import annotations as _annotations

from pydantic_graph import GraphBuilder

from .mission import DiscoveryNode, MissionContext, MissionState
from .stores import MissionRunResult

__all__ = ("mission_graph",)

_builder = GraphBuilder(
    name="lycurgus",
    state_type=MissionState,
    deps_type=MissionContext,
    input_type=DiscoveryNode,
    output_type=MissionRunResult,
)
_builder.add(
    _builder.edge_from(_builder.start_node).to(
        _builder.decision().branch(_builder.match_node(DiscoveryNode))
    )
)
_builder.add_reachable(DiscoveryNode)

mission_graph = _builder.build()
"""Runs discovery, research, prototype, evolution, and submission in order.

Every run enters at discovery, which skips phases a restored mission has already
completed and moves straight to submission when a receipt is left to reconcile.
"""
