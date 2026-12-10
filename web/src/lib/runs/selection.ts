import type { GroupSummary } from "../api/client.ts";
import { MAX_COMPARE_RUNS, MIN_COMPARE_RUNS, compareHref } from "../routes.ts";
import { describePlanner } from "../trace/planner.ts";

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

type GroupRun = GroupSummary["runs"][number];

const plannerOf = (run: GroupRun) => describePlanner(run.planner_name, run.planner_params);

/** The runs of a group worth opening side by side: one per planner (the newest), all with the same
 * token limit, so that only the planner changes. The limit is the one with most planners, the
 * newest on a tie. A group that cannot give two planners is returned whole. */
export function runsToCompare(runs: readonly GroupRun[]): GroupRun[] {
  const byLimit = new Map<unknown, Map<string, GroupRun>>();
  for (const run of runs) {
    const limit = run.regime.max_new_tokens;
    const planners = byLimit.get(limit) ?? new Map<string, GroupRun>();
    // The API lists a group's runs newest first, so the first one seen is the one to keep.
    if (!planners.has(plannerOf(run))) planners.set(plannerOf(run), run);
    byLimit.set(limit, planners);
  }
  const best = [...byLimit.values()].reduce((a, b) => (b.size > a.size ? b : a), new Map());
  return best.size >= MIN_COMPARE_RUNS ? [...best.values()] : [...runs];
}

/** Groups whose runs to compare (runsToCompare) are two to four runs with at least two planners,
 * newest run first. A group may hold more runs than that (repeats of a planner, other token
 * limits): only the picked runs count. Runs of a single planner can still be marked by hand in the
 * runs table. */
export function comparableGroups(groups: readonly GroupSummary[]): GroupSummary[] {
  return groups
    .filter((group) => {
      const picked = runsToCompare(group.runs);
      return (
        picked.length >= MIN_COMPARE_RUNS &&
        picked.length <= MAX_COMPARE_RUNS &&
        new Set(picked.map(plannerOf)).size > 1
      );
    })
    .map((group) => ({ group, newest: group.runs.reduce((a, run) => (run.created_at > a ? run.created_at : a), "") }))
    .sort((a, b) => b.newest.localeCompare(a.newest, "en"))
    .map(({ group }) => group);
}
