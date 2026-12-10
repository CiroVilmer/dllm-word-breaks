import { test } from "node:test";
import assert from "node:assert/strict";
import { groupByPlanner } from "./groups.ts";

const conv = (id: string, planner_name: string | null, planner_params: Record<string, unknown> = {}) => ({
  id,
  planner_name,
  planner_params,
});

test("conversations are grouped by the planner label, in label order", () => {
  const groups = groupByPlanner([
    conv("a", "threshold-prefix x co-reveal", { tau: 0.9 }),
    conv("b", "top-k x one-per-word", { k: 4 }),
    conv("c", "threshold-prefix x co-reveal", { tau: 0.7 }),
    conv("d", "threshold-prefix x co-reveal", { tau: 0.9 }),
    conv("e", "top-k x co-reveal", { k: 4 }),
  ]);
  assert.deepEqual(
    groups.map((g) => [g.label, g.conversations.map((c) => c.id)]),
    [
      ["PARD τ = 0,7", ["c"]],
      ["PARD τ = 0,9", ["a", "d"]],
      ["top-k k=4", ["e"]],
      ["top-k k=4 · one-per-word", ["b"]],
    ],
  );
});

test("conversations without a reply go last, and keys are id-safe and distinct", () => {
  const groups = groupByPlanner([conv("x", null), conv("y", "top-k x co-reveal", { k: 4 })]);
  assert.deepEqual(groups.map((g) => g.label), ["top-k k=4", "Sin respuesta generada"]);
  assert.match(groups[0].key, /^planner-[a-z0-9-]+$/);
  assert.notEqual(groups[0].key, groups[1].key);
});

test("a numeric parameter sorts naturally", () => {
  const groups = groupByPlanner([conv("a", "top-k x co-reveal", { k: 10 }), conv("b", "top-k x co-reveal", { k: 4 })]);
  assert.deepEqual(groups.map((g) => g.label), ["top-k k=4", "top-k k=10"]);
});
