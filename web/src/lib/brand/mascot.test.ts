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

test("cells stay inside the grid, eye slots span two rows", () => {
  const cells = buildMascotCells();
  assert.ok(
    cells.every(
      (c) =>
        c.x >= 0 &&
        c.x < GRID_W &&
        c.y >= 0 &&
        c.y + (c.kind === "eye" ? 1 : 0) < GRID_H,
    ),
  );
});

test("two eyes and two masked cells, wider than tall", () => {
  const cells = buildMascotCells();
  assert.equal(cells.filter((c) => c.kind === "eye").length, 2);
  assert.equal(cells.filter((c) => c.kind === "masked").length, 2);
  assert.ok(GRID_W > GRID_H);
});

test("no two body cells share a position", () => {
  const body = buildMascotCells().filter((c) => c.kind !== "eye");
  assert.equal(new Set(body.map((c) => `${c.x},${c.y}`)).size, body.length);
});
