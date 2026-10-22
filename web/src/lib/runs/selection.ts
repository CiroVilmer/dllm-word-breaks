import type { GroupSummary } from "../api/client.ts";
import { MAX_COMPARE_RUNS, MIN_COMPARE_RUNS, compareHref } from "../routes.ts";

type Selectable = { runId: string; groupKey: string };

/** Whether the selected runs can open the comparator, and why not when they cannot. The API
 * compares two to four runs of one group (same model, revision and prompt). */
export type CompareState =
  | { kind: "empty" }
  | { kind: "too-few" }
  | { kind: "too-many" }
  | { kind: "mixed-groups" }
  | { kind: "ready"; href: string };

export function compareState(selected: readonly Selectable[]): CompareState {
  if (selected.length === 0) return { kind: "empty" };
  if (new Set(selected.map((run) => run.groupKey)).size > 1) return { kind: "mixed-groups" };
  if (selected.length < MIN_COMPARE_RUNS) return { kind: "too-few" };
  if (selected.length > MAX_COMPARE_RUNS) return { kind: "too-many" };
  return { kind: "ready", href: compareHref(selected.map((run) => run.runId)) };
}

/** A copy of the selection with `runId` added or removed. */
export function toggleSelection(selection: readonly string[], runId: string): string[] {
  return selection.includes(runId)
    ? selection.filter((id) => id !== runId)
    : [...selection, runId];
}

/** Groups the comparator accepts whole (two to four runs), newest run first. */
export function comparableGroups(groups: readonly GroupSummary[]): GroupSummary[] {
  return groups
    .filter((group) => group.runs.length >= MIN_COMPARE_RUNS && group.runs.length <= MAX_COMPARE_RUNS)
    .map((group) => ({ group, newest: group.runs.reduce((a, run) => (run.created_at > a ? run.created_at : a), "") }))
    .sort((a, b) => b.newest.localeCompare(a.newest, "en"))
    .map(({ group }) => group);
}
