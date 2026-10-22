import { test } from "node:test";
import assert from "node:assert/strict";
import type { GroupSummary, RunSummary } from "../api/client.ts";
import { comparableGroups, compareState, toggleSelection } from "./selection.ts";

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

function group(key: string, createdAts: string[]): GroupSummary {
  return {
    group_key: key,
    model_key: "m",
    revision: "r",
    prompt_preview: key,
    prompt_sha256: key,
    runs: createdAts.map((created_at, index) => ({ run_id: `${key}-${index}`, created_at }) as RunSummary),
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
