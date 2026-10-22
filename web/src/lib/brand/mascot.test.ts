import { test } from "node:test";
import assert from "node:assert/strict";
import { buildMascotCells, GRID_H, GRID_W } from "./mascot.ts";

test("cells are deterministic for a seed", () => {
  assert.deepEqual(buildMascotCells(), buildMascotCells());
});

test("reveal order is a permutation and not left-to-right", () => {
  const cells = buildMascotCells();
  const orders = cells.map((c) => c.order).sort((a, b) => a - b);
  assert.deepEqual(
    orders,
    cells.map((_, i) => i),
  );
  assert.ok(cells.some((c, i) => i > 0 && c.order < cells[i - 1]!.order));
});

test("cells stay inside the grid and there are two eyes", () => {
  const cells = buildMascotCells();
  assert.ok(
    cells.every((c) => c.x >= 0 && c.x < GRID_W && c.y >= 0 && c.y < GRID_H),
  );
  assert.equal(cells.filter((c) => c.eye).length, 2);
});
