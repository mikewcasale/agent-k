"use client";

import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Info,
  RefreshCcw,
} from "lucide-react";
import { useAgentKState } from "@/hooks/use-agent-k-state";
import type { ErrorEvent, MissionNotice } from "@/lib/types/agent-k";
import { taskLabel } from "@/lib/utils/tasks";
import { formatDateTime } from "@/lib/utils/time";

type LogEntry =
  | { kind: "notice"; timestamp: string; notice: MissionNotice }
  | { kind: "error"; timestamp: string; error: ErrorEvent };

/** Reports and errors in the order they happened, oldest first. */
function logEntries(notices: MissionNotice[], errors: ErrorEvent[]) {
  const entries: LogEntry[] = [
    ...notices.map(
      (notice): LogEntry => ({
        kind: "notice",
        timestamp: notice.timestamp,
        notice,
      })
    ),
    ...errors.map(
      (error): LogEntry => ({
        kind: "error",
        timestamp: error.timestamp,
        error,
      })
    ),
  ];
  // Timestamps are ISO 8601 in UTC, which sort as text; ties keep their order.
  return entries.sort((a, b) => a.timestamp.localeCompare(b.timestamp));
}

export function LogsView() {
  const { state } = useAgentKState();
  const errors = state.mission.errors;
  const notices = state.mission.notices ?? [];

  if (!(errors.length || notices.length)) {
    return (
      <div className="rounded-lg border border-zinc-300 border-dashed bg-white px-4 py-6 text-sm text-zinc-600 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-300">
        Nothing reported yet. Progress reports and errors will appear here as
        the mission runs.
      </div>
    );
  }

  return (
    <div className="space-y-3">
      {logEntries(notices, errors).map((entry) =>
        entry.kind === "notice" ? (
          <NoticeCard key={entry.notice.id} notice={entry.notice} />
        ) : (
          <ErrorCard error={entry.error} key={entry.error.id} />
        )
      )}
    </div>
  );
}

function NoticeCard({ notice }: { notice: MissionNotice }) {
  return (
    <div className="rounded-xl border border-zinc-200 bg-white p-4 shadow-sm dark:border-zinc-800 dark:bg-zinc-900">
      <div className="flex items-start gap-3">
        <div className="mt-0.5">
          <Info className="size-4 text-blue-500" />
        </div>
        <div className="flex-1 space-y-1">
          <p className="text-sm text-zinc-800 dark:text-zinc-100">
            {notice.message}
          </p>
          <div className="flex flex-wrap items-center gap-3 text-xs text-zinc-500">
            <span title={notice.taskId}>{taskLabel(notice.taskId)}</span>
            <span className="inline-flex items-center gap-1">
              <Clock className="size-3" />
              {formatDateTime(notice.timestamp)}
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}

function ErrorCard({ error }: { error: ErrorEvent }) {
  return (
    <div className="rounded-xl border border-zinc-200 bg-white p-4 shadow-sm dark:border-zinc-800 dark:bg-zinc-900">
      <div className="flex items-start gap-3">
        <div className="mt-0.5">
          {error.resolved ? (
            <CheckCircle2 className="size-4 text-emerald-500" />
          ) : (
            <AlertTriangle className="size-4 text-amber-500" />
          )}
        </div>
        <div className="min-w-0 flex-1 space-y-1">
          <div className="flex flex-wrap items-center gap-2 font-semibold text-sm text-zinc-900 dark:text-white">
            <span>{error.errorType}</span>
            <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[11px] text-amber-700 dark:bg-amber-900/40 dark:text-amber-200">
              {error.category}
            </span>
            <span className="rounded-full bg-blue-100 px-2 py-0.5 text-[11px] text-blue-700 dark:bg-blue-900/40 dark:text-blue-200">
              Strategy {error.recoveryStrategy}
            </span>
          </div>
          <p className="text-sm text-zinc-600 dark:text-zinc-300">
            {error.message}
          </p>
          {error.detail && (
            <pre className="whitespace-pre-wrap break-words rounded-md bg-zinc-100 px-2 py-1 font-mono text-xs text-zinc-600 dark:bg-zinc-800 dark:text-zinc-300">
              {error.detail}
            </pre>
          )}
          {error.context && (
            <p className="text-xs text-zinc-500">Context: {error.context}</p>
          )}
          <div className="flex flex-wrap items-center gap-3 text-xs text-zinc-500">
            <span className="inline-flex items-center gap-1">
              <Clock className="size-3" />
              {formatDateTime(error.timestamp)}
            </span>
            <span className="inline-flex items-center gap-1">
              <RefreshCcw className="size-3" />
              Attempts {error.recoveryAttempts}
            </span>
            {error.resolution && (
              <span className="inline-flex items-center gap-1 text-emerald-600 dark:text-emerald-300">
                Resolved: {error.resolution}
              </span>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
