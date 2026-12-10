import { test } from "node:test";
import assert from "node:assert/strict";
import type { GroupSummary, RunSummary } from "../api/client.ts";
import { comparableGroups, compareState, runsToCompare, toggleSelection } from "./selection.ts";

const run = (runId: string, groupKey = "g1") => ({ runId, groupKey });

test("nothing selected is the empty state", () => {
  assert.deepEqual(compareState([]), { kind: "empty" });
});

test("one run is too few to compare", () => {
  assert.deepEqual(compareState([run("a")]), { kind: "too-few" });
});

test("two to four runs of one group link to the comparator in selection order", () => {
  assert.deepEqual(compareState([run("b"), run("a")]), {
    kind: "ready",
    href: "/compare?runs=b%2Ca",
  });
  assert.equal(compareState([run("a"), run("b"), run("c"), run("d")]).kind, "ready");
});

test("five runs are too many", () => {
  assert.equal(compareState(["a", "b", "c", "d", "e"].map((id) => run(id))).kind, "too-many");
});

test("runs from different groups cannot be compared, whatever the count", () => {
  assert.deepEqual(compareState([run("a", "g1"), run("b", "g2")]), { kind: "mixed-groups" });
});

test("toggling adds a missing run and removes a present one, without mutating", () => {
  const selection = ["a"];
  assert.deepEqual(toggleSelection(selection, "b"), ["a", "b"]);
  assert.deepEqual(toggleSelection(selection, "a"), []);
  assert.deepEqual(selection, ["a"]);
});

/** A PARD run as the API lists it: its threshold, its token limit and when it ran. */
const pard = (run_id: string, tau: number, max_new_tokens: number, created_at = "") =>
  ({
    run_id,
    created_at,
    planner_name: "threshold-prefix x co-reveal",
    planner_params: { tau },
    regime: { max_new_tokens },
  }) as unknown as RunSummary;

function group(key: string, createdAts: string[]): GroupSummary {
  return {
    group_key: key,
    model_key: "m",
    revision: "r",
    prompt_preview: key,
    prompt_sha256: key,
    runs: createdAts.map((created_at, index) => pard(`${key}-${index}`, 0.9 - index / 10, 256, created_at)),
  };
}

test("comparable groups have two to four runs and come newest first", () => {
  const groups = [
    group("one", ["2026-10-21T00:00:00Z"]),
    group("old", ["2026-10-19T00:00:00Z", "2026-10-18T00:00:00Z"]),
    group("new", ["2026-10-20T00:00:00Z", "2026-10-21T05:00:00Z"]),
    group("five", Array(5).fill("2026-10-21T00:00:00Z")),
  ];
  assert.deepEqual(comparableGroups(groups).map((g) => g.group_key), ["new", "old"]);
});

test("a group with more than four runs is offered when its picked runs are two to four", () => {
  const runs = [
    pard("new-fast", 0.7, 256),
    pard("new-safe", 0.9, 256),
    pard("old-safe", 0.9, 256),
    pard("long-fast", 0.7, 512),
    pard("long-safe", 0.9, 512),
  ];
  const big = { ...group("big", []), runs };
  assert.deepEqual(comparableGroups([big]).map((g) => g.group_key), ["big"]);
});

test("a group with a single planner is not offered", () => {
  const single = { ...group("single", []), runs: [pard("a", 0.9, 512), pard("b", 0.9, 256)] };
  assert.deepEqual(comparableGroups([single]), []);
});

test("the runs to compare have one run per planner, at the same token limit", () => {
  const runs = [pard("long", 0.9, 512), pard("fast", 0.7, 256), pard("safe", 0.9, 256), pard("old", 0.9, 256)];
  assert.deepEqual(runsToCompare(runs).map((r) => r.run_id), ["fast", "safe"]);
});

test("a group that cannot give two planners at one limit is compared whole", () => {
  const ids = (runs: RunSummary[]) => runsToCompare(runs).map((r) => r.run_id);
  assert.deepEqual(ids([pard("a", 0.9, 512), pard("b", 0.9, 256)]), ["a", "b"]);
  assert.deepEqual(ids([pard("a", 0.9, 512), pard("b", 0.7, 256)]), ["a", "b"]);
});
