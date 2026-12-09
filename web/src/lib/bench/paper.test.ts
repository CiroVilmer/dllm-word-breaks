import { test } from "node:test";
import assert from "node:assert/strict";
import type { ChartPanel } from "../api/client.ts";
import { bestShown, cellNumber, cellText, decimalsNote, figureAxis, nRange, rowN, seriesOrder } from "./paper.ts";

const pt = (series: string, value: number | null, n: number | null = 200) => ({
  series,
  value,
  lo: value === null ? null : value - 0.05,
  hi: value === null ? null : value + 0.05,
  n,
  note: null,
});

const mgsm: ChartPanel = {
  key: "mgsm",
  unit: "proportion",
  metric: "m",
  rows: [
    { label: "k1-b16", points: [pt("en", 0.765), pt("es", 0.615)] },
    { label: "k4-b16", points: [pt("en", 0.415), pt("es", 0.12)] },
  ],
};

test("cells: fixed decimals, proportions as %, signs, missing glyph", () => {
  assert.equal(cellNumber(0.615, "proportion"), "61,5");
  assert.equal(cellNumber(52.37039, "points"), "52,4");
  assert.equal(cellNumber(2.2688, "ratio"), "2,27");
  assert.equal(cellNumber(7.7475, "per100"), "+7,75");
  assert.equal(cellNumber(-0.5, "per100"), "−0,50");
  assert.equal(cellNumber(-0.0001, "points"), "0,0");
  assert.equal(cellNumber(null, "points"), "—");
  assert.equal(cellText({ value: 0.615, lo: 0.55, hi: 0.68 }, "proportion"), "61,5 [55,0; 68,0]");
  assert.equal(cellText({ value: 0.615, lo: null, hi: 0.68 }, "proportion"), "61,5");
});

test("best per column only where higher is better", () => {
  assert.equal(bestShown(mgsm, "es"), "61,5");
  assert.equal(bestShown(mgsm, "en"), "76,5");
  assert.equal(bestShown({ ...mgsm, key: "tpf", unit: "ratio" }, "es"), null);
  assert.equal(bestShown({ ...mgsm, key: "word_break", unit: "per100" }, "es"), null);
});

test("series order, n per row and over the chart, decimals note", () => {
  assert.deepEqual(seriesOrder({ panels: [mgsm] }), ["en", "es"]);
  assert.equal(rowN([pt("en", 1), pt("es", 1)]), "200");
  assert.equal(rowN([pt("en", 1, 200), pt("es", 1, 199)]), "200/199");
  assert.equal(nRange({ panels: [mgsm] }), "n = 200");
  assert.equal(
    nRange({ panels: [{ ...mgsm, rows: [{ label: "a", points: [pt("en", 1, 200), pt("es", 1, 962)] }] }] }),
    "n = 200–962",
  );
  assert.match(decimalsNote({ panels: [mgsm] }), /como % con 1 decimal/);
});

test("figure axis: ticks inside the scale, proportions labelled as %", () => {
  const axis = figureAxis(mgsm);
  assert.deepEqual(axis.scale, { min: 0, max: 1 });
  assert.equal(axis.ticks[0].label, "0");
  assert.equal(axis.ticks[axis.ticks.length - 1].label, "100");
});
