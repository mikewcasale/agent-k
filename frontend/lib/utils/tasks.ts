/** What each task the backend reports on is called in the browser. */
const TASK_LABELS: Record<string, string> = {
  "acceptance-seed": "Acceptance of the search's starting candidate",
  "acceptance-selected": "Acceptance of the selected candidate",
  "discovery-score": "Competition choice",
  "discovery-search": "Competition search",
  "evolution-budget": "Search time budget",
  kumo: "Kumo challenger",
  "legacy-validation": "Imported candidate",
  "prototype-baseline": "Baseline and challengers",
  "research-agent": "Research agent",
  "research-competition": "Competition pages",
  "research-leaderboard": "Leaderboard",
  "research-techniques": "Paper search",
  "submission-selected": "Submission file",
};

/**
 * Name a reported task for a reader.
 *
 * A task the table does not list is named by its identifier with the hyphens
 * read as spaces, so a task added to the backend still reads as words.
 */
export function taskLabel(taskId: string): string {
  const known = TASK_LABELS[taskId];
  if (known) {
    return known;
  }
  const words = taskId.replaceAll("-", " ").trim();
  return words ? words.charAt(0).toUpperCase() + words.slice(1) : "Task";
}
