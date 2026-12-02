"use client";

import { useCallback, useEffect, useRef } from "react";
import { useAgentKState } from "@/hooks/use-agent-k-state";
import { initialArtifactData, useArtifact } from "@/hooks/use-artifact";
import type { AgentKPatchOp } from "@/lib/types/agent-k";
import type { AgentKEvent, AgentKEventType } from "@/lib/types/events";
import { artifactDefinitions } from "./artifact";
import { useDataStream } from "./data-stream-provider";

const AGENT_K_EVENT_TYPES: Set<AgentKEventType> = new Set([
  "state-snapshot",
  "state-delta",
  "phase-start",
  "phase-complete",
  "phase-error",
  "task-start",
  "task-progress",
  "task-complete",
  "task-error",
  "tool-start",
  "tool-thinking",
  "tool-result",
  "tool-error",
  "generation-start",
  "generation-complete",
  "fitness-update",
  "submission-result",
  "convergence-detected",
  "memory-store",
  "memory-retrieve",
  "checkpoint-created",
  "error-occurred",
  "recovery-attempt",
  "recovery-complete",
  "mission-complete",
]);

function isAgentKEvent(part: { type: string }): part is AgentKEvent {
  return AGENT_K_EVENT_TYPES.has(part.type as AgentKEventType);
}

function extractPatches(data: unknown): AgentKPatchOp[] {
  if (Array.isArray(data)) {
    return data;
  }
  const patches = (data as { patches?: unknown } | null)?.patches;
  return Array.isArray(patches) ? patches : [];
}

export function DataStreamHandler() {
  const { dataStream, setDataStream } = useDataStream();
  const { artifact, setArtifact, setMetadata } = useArtifact();
  const { dispatch, appendToolThinking } = useAgentKState();

  const thinkingBuffer = useRef<Map<string, string>>(new Map());

  const handleEvent = useCallback(
    (event: AgentKEvent) => {
      const timestamp = event.timestamp ?? new Date().toISOString();
      switch (event.type) {
        case "state-snapshot":
          dispatch({ type: "SET_STATE", payload: event.data });
          break;

        case "state-delta":
          dispatch({
            type: "APPLY_PATCH",
            payload: extractPatches(event.data),
          });
          break;

        case "phase-start":
          dispatch({
            type: "PHASE_START",
            payload: { ...event.data, timestamp },
          });
          break;

        case "phase-complete":
          dispatch({
            type: "PHASE_COMPLETE",
            payload: { ...event.data, timestamp },
          });
          break;

        case "phase-error":
          dispatch({
            type: "PHASE_COMPLETE",
            payload: {
              phase: event.data.phase,
              success: false,
              durationMs: 0,
              timestamp,
            },
          });
          break;

        case "task-start":
          dispatch({
            type: "TASK_START",
            payload: { ...event.data, timestamp },
          });
          break;

        case "task-progress":
          dispatch({ type: "TASK_PROGRESS", payload: event.data });
          break;

        case "task-complete":
          dispatch({
            type: "TASK_COMPLETE",
            payload: { ...event.data, timestamp },
          });
          break;

        case "task-error":
          dispatch({
            type: "TASK_COMPLETE",
            payload: {
              taskId: event.data.taskId,
              success: false,
              result: { error: event.data.error, message: event.data.message },
              timestamp,
            },
          });
          break;

        case "tool-start":
          dispatch({
            type: "TOOL_START",
            payload: {
              taskId: event.data.taskId,
              toolCall: {
                id: event.data.toolCallId,
                type: event.data.toolType,
                operation: event.data.operation,
                params: event.data.params,
                startedAt: timestamp,
                thinking: "",
              },
            },
          });
          break;

        case "tool-thinking": {
          const { taskId, toolCallId, chunk } = event.data;
          const key = `${taskId}:${toolCallId}`;
          const thinking = (thinkingBuffer.current.get(key) ?? "") + chunk;
          thinkingBuffer.current.set(key, thinking);
          appendToolThinking(taskId, toolCallId, thinking);
          break;
        }

        case "tool-result":
          thinkingBuffer.current.delete(
            `${event.data.taskId}:${event.data.toolCallId}`
          );
          dispatch({
            type: "TOOL_RESULT",
            payload: { ...event.data, timestamp },
          });
          break;

        case "tool-error":
          thinkingBuffer.current.delete(
            `${event.data.taskId}:${event.data.toolCallId}`
          );
          dispatch({
            type: "TOOL_ERROR",
            payload: { ...event.data, timestamp },
          });
          break;

        case "generation-complete":
          dispatch({ type: "GENERATION_COMPLETE", payload: event.data });
          break;

        case "submission-result":
          dispatch({ type: "SUBMISSION_RESULT", payload: event.data });
          break;

        case "convergence-detected":
          dispatch({ type: "CONVERGENCE_DETECTED", payload: event.data });
          break;

        case "memory-store":
        case "memory-retrieve":
          dispatch({
            type: "MEMORY_OPERATION",
            payload: { ...event.data, operation: event.type },
          });
          break;

        case "checkpoint-created":
          dispatch({
            type: "CHECKPOINT_CREATED",
            payload: { ...event.data, timestamp },
          });
          break;

        case "error-occurred":
          dispatch({ type: "ERROR_OCCURRED", payload: event.data });
          break;

        case "recovery-complete":
          dispatch({ type: "RECOVERY_COMPLETE", payload: event.data });
          break;

        case "mission-complete":
          dispatch({ type: "MISSION_COMPLETE", payload: event.data });
          break;

        case "generation-start":
        case "fitness-update":
        case "recovery-attempt":
          // Progress is rendered from the matching completion events.
          break;

        default:
          console.warn("Unknown Agent K event:", event satisfies never);
      }
    },
    [dispatch, appendToolThinking]
  );

  useEffect(() => {
    if (!dataStream?.length) {
      return;
    }

    const newDeltas = dataStream.slice();
    setDataStream([]);

    for (const delta of newDeltas) {
      if (isAgentKEvent(delta)) {
        handleEvent(delta);
        continue;
      }

      const artifactDefinition = artifactDefinitions.find(
        (currentArtifactDefinition) =>
          currentArtifactDefinition.kind === artifact.kind
      );

      if (artifactDefinition?.onStreamPart) {
        artifactDefinition.onStreamPart({
          streamPart: delta,
          setArtifact,
          setMetadata,
        });
      }

      setArtifact((draftArtifact) => {
        if (!draftArtifact) {
          return { ...initialArtifactData, status: "streaming" };
        }

        switch (delta.type) {
          case "data-id":
            return {
              ...draftArtifact,
              documentId: String(delta.data ?? ""),
              status: "streaming",
            };

          case "data-title":
            return {
              ...draftArtifact,
              title: delta.data as string,
              status: "streaming",
            };

          case "data-kind":
            return {
              ...draftArtifact,
              kind: delta.data,
              status: "streaming",
            };

          case "data-clear":
            return {
              ...draftArtifact,
              content: "",
              status: "streaming",
            };

          case "data-finish":
            return {
              ...draftArtifact,
              status: "idle",
            };

          default:
            return draftArtifact;
        }
      });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    artifact,
    dataStream,
    setArtifact,
    setDataStream,
    setMetadata,
    handleEvent,
  ]);

  return null;
}
