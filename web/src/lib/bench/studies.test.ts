import { test } from "node:test";
import assert from "node:assert/strict";
import type { ChartPanel, StudyChart } from "../api/client.ts";
import {
  belongsTo,
  CHART_COPY,
  folderTitle,
  formatValue,
  hasResults,
  plannedNote,
  panelScale,
  position,
  reviewLabel,
  reviewState,
  rowLabel,
  seriesHues,
  settingLabel,
} from "./studies.ts";

const plain = (text: string) => text.replace(/[   ]/g, "");

test("setting codes read in Spanish; unknown codes give null", () => {
  assert.equal(settingLabel("k4-b16"), "k = 4 · lote 16");
  assert.equal(settingLabel("k4-gopw-b16"), "k = 4 · una por palabra · lote 16");
  assert.equal(settingLabel("ptau0.9-b16"), "PARD τ = 0,9 · lote 16");
  assert.equal(settingLabel("ptau1.0-b32"), "L2R (PARD τ = 1,0) · lote 32");
  assert.equal(settingLabel("tau0.9-b16"), "umbral τ = 0,9 · lote 16");
  assert.equal(settingLabel("ar-gen-b16"), "autorregresivo · lote 16");
  assert.equal(settingLabel("steps128"), "128 pasos");
  assert.equal(settingLabel("weird-x"), null);
});

test("row labels: model · setting, scopes and languages", () => {
  assert.equal(rowLabel("fast-dllm-v2-7b · k8-grp-b16"), "fast-dllm-v2-7b · k = 8 · ritmo aleatorio · lote 16");
  assert.equal(rowLabel("pooled"), "Todos juntos (decisión)");
  assert.equal(rowLabel("sw"), "Suajili");
  assert.equal(rowLabel("M0"), null);
});

test("values in their unit; missing values never print zero", () => {
  assert.equal(plain(formatValue(0.615, "proportion")), "61,5%");
  assert.equal(plain(formatValue(90.5, "pp")), "90,5%");
  assert.equal(formatValue(52.37, "points"), "52,4");
  assert.equal(formatValue(2.2688, "ratio"), "2,27");
  assert.equal(formatValue(7.7475, "per100"), "+7,75");
  assert.equal(formatValue(null, "points"), "—");
});

function panel(unit: ChartPanel["unit"], values: number[]): ChartPanel {
  return {
    key: "p",
    unit,
    metric: null,
    rows: [
      {
        label: "r",
        points: values.map((value) => ({ series: "es", value, lo: value - 1, hi: value + 1, n: 1, note: null })),
      },
    ],
  };
}

test("panel scales: fixed for proportions and pp, rounded up otherwise, zero included", () => {
  assert.deepEqual(panelScale(panel("proportion", [0.5])), { min: 0, max: 1 });
  assert.deepEqual(panelScale(panel("pp", [50])), { min: 0, max: 100 });
  assert.deepEqual(panelScale(panel("points", [44])), { min: 0, max: 50 });
  assert.deepEqual(panelScale(panel("ratio", [3.1])), { min: 0, max: 5 });
  assert.deepEqual(panelScale(panel("per100", [-0.5])), { min: -1.5, max: 0.5 });
  assert.equal(position(0.25, { min: 0, max: 1 }), 25);
  assert.equal(position(2, { min: 0, max: 1 }), 100);
});

test("Spanish and English keep one hue; other series take the remaining slots", () => {
  const chart: StudyChart = {
    id: "x",
    folder: "f",
    source: "s",
    error: null,
    panels: [
      {
        key: "p",
        unit: null,
        metric: null,
        rows: [
          {
            label: "r",
            points: ["AR", "es", "PARD", "en"].map((series) => ({
              series,
              value: 1,
              lo: null,
              hi: null,
              n: null,
              note: null,
            })),
          },
        ],
      },
    ],
  };
  assert.deepEqual([...seriesHues(chart)], [
    ["AR", 3],
    ["es", 2],
    ["PARD", 4],
    ["en", 1],
  ]);
});

test("folders, review states and study membership", () => {
  assert.equal(folderTitle({ name: "checkpoint-2", checkpoint: 2 }), "Checkpoint 2");
  assert.equal(folderTitle({ name: "smoke", checkpoint: null }), "smoke");
  assert.equal(reviewState({ approved: true, done: true }), "approved");
  assert.equal(reviewState({ approved: false, done: true }), "done");
  assert.equal(reviewState({ approved: false, done: false }), "open");
  const web = { approved_by: "Franco", date: "2026-12-09", scope: "all", statement: null, source: "x.yaml" };
  assert.equal(reviewState({ approved: false, done: true, web_approval: web }), "web");
  assert.equal(reviewState({ approved: true, done: true, web_approval: web }), "approved");
  assert.equal(reviewLabel({ approved: false, done: true, web_approval: web }), "Aprobado por Franco (2026-12-09)");
  assert.equal(reviewLabel({ approved: true, done: true, web_approval: web }), "Aprobado por una persona");
  assert.equal(reviewLabel({ approved: false, done: true }), "Terminado, sin aprobación humana");
  assert.ok(belongsTo("cp3-ar-mgsm", ["cp0-", "cp3-"]));
  assert.ok(!belongsTo("nemo-a-mgsm", ["cp0-"]));
});

test("every chart of the API catalogue has copy", () => {
  for (const id of [
    "exp1-k-sweep",
    "exp1-table37",
    "exp1-ar-anchor",
    "exp1-l2r-pard",
    "nemo-languages",
    "nemo-decoders",
    "ftes-mgsm-es",
    "ftes-flores-es",
  ]) {
    assert.ok(CHART_COPY[id], id);
  }
});

test("a spec has results when it has a report or scored rows", () => {
  assert.equal(hasResults({ report_available: true, scored: 0 }), true);
  assert.equal(hasResults({ report_available: false, scored: 3 }), true);
  assert.equal(hasResults({ report_available: false, scored: 0 }), false);
});

test("planned notes match by prefix, the longer ft-es-gen-pilot first", () => {
  assert.match(plannedNote("ft-es-gen-pilot") ?? "", /piloto/);
  assert.match(plannedNote("ft-es-gen") ?? "", /2026-12-04-ft-es-data/);
  assert.match(plannedNote("gap-h3-mgsm") ?? "", /paper-gap-runs-plan/);
  assert.equal(plannedNote("cp1-main-mgsm"), null);
});
