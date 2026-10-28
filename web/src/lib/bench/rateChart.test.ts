import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import type { CellProgress, RateDefinitions, ReportCell, SummaryRow } from "../api/client.ts";
import { buildRateChart, experimentHues, seriesLabel, type RateChartInput } from "./rateChart.ts";

const definitions = {
  chart_x_axis: "kept_tokens_per_reveal_fwd",
  chart_x_axis_note: "",
  columns: { summary: {}, paired: {}, per_sample: {} },
} satisfies RateDefinitions;

function row(fields: Partial<SummaryRow>): SummaryRow {
  return {
    cell_id: "c0",
    model: "m",
    seed: 0,
    setting: null,
    run_id: null,
    n_samples: 10,
    kept_tokens_per_reveal_fwd: null,
    oov_rate: null,
    oov_rate_lo: null,
    oov_rate_hi: null,
    oov_type_rate: null,
    oov_type_rate_lo: null,
    oov_type_rate_hi: null,
    ...fields,
  } as SummaryRow;
}

function cell(cellId: string, tag: string | null, model = "m"): CellProgress {
  return { cell_id: cellId, tag, model } as CellProgress;
}

/** Without explicit progress, every summary row's cell is a cell of the spec (untagged). */
function input(
  summary: SummaryRow[],
  progress?: CellProgress[],
  cells: ReportCell[] = [],
): RateChartInput {
  const derived = summary.flatMap((entry) =>
    entry.cell_id === null ? [] : [cell(entry.cell_id, null, entry.model ?? "m")],
  );
  return { summary, progress: progress ?? derived, cells, definitions };
}

let next = 0;
/** A summary row with a cell id of its own. */
function own(fields: Partial<SummaryRow>): SummaryRow {
  next += 1;
  return row({ cell_id: `c${next}`, ...fields });
}

test("no summary rows give no series and no domains", () => {
  const chart = buildRateChart(input([]), "oov_rate");
  assert.deepEqual(chart.series, []);
  assert.equal(chart.skipped, 0);
  assert.equal(chart.xDomain, null);
  assert.equal(chart.yDomain, null);
});

test("seeds of one model are separate series, never averaged", () => {
  const chart = buildRateChart(
    input([
      row({ model: "dream", seed: 0, setting: "s64", kept_tokens_per_reveal_fwd: 4, oov_rate: 0.3 }),
      row({ model: "dream", seed: 1, setting: "s64", kept_tokens_per_reveal_fwd: 4, oov_rate: 0.5 }),
      row({ model: "dream", seed: 0, setting: "s256", kept_tokens_per_reveal_fwd: 1, oov_rate: 0.2 }),
      row({ model: "dream", seed: 1, setting: "s256", kept_tokens_per_reveal_fwd: 1, oov_rate: 0.25 }),
    ]),
    "oov_rate",
  );
  assert.deepEqual(
    chart.series.map((series) => [series.seed, series.points.map((point) => point.y)]),
    [
      [0, [0.2, 0.3]],
      [1, [0.25, 0.5]],
    ],
  );
});

test("the tag comes from the cells by cell id (progress first) and splits series of one model", () => {
  const chart = buildRateChart(
    input(
      [
        row({ cell_id: "c1", kept_tokens_per_reveal_fwd: 1, oov_rate: 0.1 }),
        row({ cell_id: "c2", kept_tokens_per_reveal_fwd: 2, oov_rate: 0.2 }),
        row({ cell_id: "c3", kept_tokens_per_reveal_fwd: 3, oov_rate: 0.3 }),
      ],
      [cell("c1", null), cell("c2", "es")],
      [{ cell_id: "c2", tag: "stale", model: "m" } as ReportCell, { cell_id: "c3", tag: "es", model: "m" } as ReportCell],
    ),
    "oov_rate",
  );
  assert.deepEqual(
    chart.series.map((series) => [series.tag, series.points.map((point) => point.x)]),
    [
      [null, [1]],
      ["es", [2, 3]],
    ],
  );
  assert.equal(chart.outsideSpec, 0);
});

test("rows whose cell is not in the experiment are skipped and counted, not merged", () => {
  const chart = buildRateChart(
    input(
      [
        row({ cell_id: "c1", kept_tokens_per_reveal_fwd: 1, oov_rate: 0.1 }),
        row({ cell_id: "unknown", kept_tokens_per_reveal_fwd: 4, oov_rate: 0.4 }),
        row({ cell_id: null, kept_tokens_per_reveal_fwd: 5, oov_rate: 0.5 }),
      ],
      [cell("c1", null)],
    ),
    "oov_rate",
  );
  assert.deepEqual(
    chart.series.map((series) => series.points.map((point) => point.x)),
    [[1]],
  );
  assert.equal(chart.outsideSpec, 2);
  assert.equal(chart.skipped, 0);
});

test("points are sorted by x, ties by setting", () => {
  const chart = buildRateChart(
    input([
      row({ setting: "steps64", kept_tokens_per_reveal_fwd: 3.9, oov_rate: 0.3 }),
      row({ setting: "steps256", kept_tokens_per_reveal_fwd: 1, oov_rate: 0.2 }),
      row({ setting: "b", kept_tokens_per_reveal_fwd: 2, oov_rate: 0.2 }),
      row({ setting: "a", kept_tokens_per_reveal_fwd: 2, oov_rate: 0.2 }),
    ]),
    "oov_rate",
  );
  assert.deepEqual(
    chart.series[0].points.map((point) => point.setting),
    ["steps256", "a", "b", "steps64"],
  );
});

test("rows with a null x or a null rate are skipped and counted", () => {
  const chart = buildRateChart(
    input([
      row({ kept_tokens_per_reveal_fwd: null, oov_rate: 0.3 }),
      row({ kept_tokens_per_reveal_fwd: 1, oov_rate: null }),
      row({ kept_tokens_per_reveal_fwd: 2, oov_rate: 0.1 }),
    ]),
    "oov_rate",
  );
  assert.equal(chart.skipped, 2);
  assert.equal(chart.series[0].points.length, 1);
});

test("only rows without x or rate are dropped: every row null gives no series", () => {
  const chart = buildRateChart(input([row({}), row({ seed: 1 })]), "oov_rate");
  assert.deepEqual(chart.series, []);
  assert.equal(chart.skipped, 2);
  assert.equal(chart.yDomain, null);
});

test("whiskers only when both CI bounds are defined", () => {
  const chart = buildRateChart(
    input([
      row({ setting: "a", kept_tokens_per_reveal_fwd: 1, oov_rate: 0.3, oov_rate_lo: 0.2, oov_rate_hi: 0.4 }),
      row({ setting: "b", kept_tokens_per_reveal_fwd: 2, oov_rate: 0.3, oov_rate_lo: 0.2, oov_rate_hi: null }),
    ]),
    "oov_rate",
  );
  const [withCi, without] = chart.series[0].points;
  assert.deepEqual([withCi.lo, withCi.hi], [0.2, 0.4]);
  assert.deepEqual([without.lo, without.hi], [null, null]);
});

test("the y domain covers the whiskers and zero; the chosen rate picks its own columns", () => {
  const rows = [
    row({
      kept_tokens_per_reveal_fwd: 1,
      oov_rate: 0.3,
      oov_rate_lo: 0.2,
      oov_rate_hi: 0.45,
      oov_type_rate: 0.6,
    }),
    row({ kept_tokens_per_reveal_fwd: 3, oov_rate: 0.35 }),
  ];
  const token = buildRateChart(input(rows), "oov_rate");
  assert.deepEqual(token.xDomain, [1, 3]);
  assert.deepEqual(token.yDomain, [0, 0.45]);
  const type = buildRateChart(input(rows), "oov_type_rate");
  assert.equal(type.skipped, 1);
  assert.deepEqual(type.yDomain, [0, 0.6]);
});

test("the x axis is the column named by definitions.chart_x_axis", () => {
  const rows = [
    row({ kept_tokens_per_reveal_fwd: 1, generated_tokens_per_decode_nfe: 7, oov_rate: 0.1 }),
  ];
  const other = { ...definitions, chart_x_axis: "generated_tokens_per_decode_nfe" };
  const chart = buildRateChart({ ...input(rows), definitions: other }, "oov_rate");
  assert.equal(chart.series[0].points[0].x, 7);
  const missing = { ...definitions, chart_x_axis: "no_such_column" };
  const none = buildRateChart({ ...input(rows), definitions: missing }, "oov_rate");
  assert.equal(none.skipped, 1);
});

test("series take the hue slot of their model in the experiment, or the slots the page passes", () => {
  const rows = [
    own({ model: "qwen", kept_tokens_per_reveal_fwd: 1, oov_rate: 0.1 }),
    own({ model: "fast", kept_tokens_per_reveal_fwd: 1, oov_rate: 0.1 }),
  ];
  assert.deepEqual(
    buildRateChart(input(rows), "oov_rate").series.map((series) => [series.model, series.hue]),
    [
      ["fast", 0],
      ["qwen", 1],
    ],
  );
  const given = new Map([["qwen", 3]]);
  assert.deepEqual(
    buildRateChart(input(rows), "oov_rate", given).series.map((series) => series.hue),
    [0, 3],
  );
});

test("switching rates keeps every model's colour, even when a model has no value for a rate", () => {
  const rows = [
    own({ model: "a", kept_tokens_per_reveal_fwd: 1, oov_rate: 0.1, oov_type_rate: null }),
    own({ model: "b", kept_tokens_per_reveal_fwd: 1, oov_rate: 0.2, oov_type_rate: 0.3 }),
    own({ model: "c", kept_tokens_per_reveal_fwd: 1, oov_rate: 0.3, oov_type_rate: 0.4 }),
  ];
  const data = input(rows);
  const hue = (rate: "oov_rate" | "oov_type_rate") =>
    Object.fromEntries(buildRateChart(data, rate).series.map((series) => [series.model, series.hue]));
  assert.deepEqual(hue("oov_rate"), { a: 0, b: 1, c: 2 });
  assert.deepEqual(hue("oov_type_rate"), { b: 1, c: 2 });
});

test("experiment hues come from every cell model, sorted, whatever the summary holds", () => {
  const hues = experimentHues({
    progress: [cell("c1", null, "zeta"), cell("c2", null, "alpha")],
    cells: [{ cell_id: "c3", tag: null, model: "mid" } as ReportCell],
  });
  assert.deepEqual([...hues], [
    ["alpha", 0],
    ["mid", 1],
    ["zeta", 2],
  ]);
  assert.equal(experimentHues({ progress: [], cells: [] }).size, 0);
});

test("series labels name the model, the tag and the seed", () => {
  assert.equal(seriesLabel({ model: "dream", tag: null, seed: 1 }), "dream · semilla 1");
  assert.equal(seriesLabel({ model: "dream", tag: "es", seed: 0 }), "dream · es · semilla 0");
  assert.equal(seriesLabel({ model: null, tag: null, seed: null }), "sin modelo · semilla ?");
});

test("the committed h001-smoke report gives one series per model, sorted by x", () => {
  const path = fileURLToPath(new URL("../../../../results/h001-smoke/report.json", import.meta.url));
  const report = JSON.parse(readFileSync(path, "utf8"));
  const chart = buildRateChart({ ...report, progress: [] }, "oov_rate");
  assert.equal(chart.skipped, 0);
  assert.equal(chart.outsideSpec, 0);
  assert.deepEqual(
    chart.series.map((series) => series.model),
    ["fast-dllm-v2-1.5b", "qwen3-0.6b-mdlm"],
  );
  for (const series of chart.series) {
    const xs = series.points.map((point) => point.x);
    assert.deepEqual(xs, [...xs].sort((a, b) => a - b));
    assert.equal(series.points.length, 3);
  }
});

test("a series carries its model's paradigm and the legend label marks an AR series", () => {
  const rows = [
    own({ model: "dllm", kept_tokens_per_reveal_fwd: 1, oov_rate: 0.1 }),
    own({ model: "ar", kept_tokens_per_reveal_fwd: 1, oov_rate: 0.2 }),
  ];
  const progress = rows.map((entry) => ({
    ...cell(entry.cell_id as string, null, entry.model as string),
    paradigm: entry.model === "ar" ? "autoregressive" : "full-diffusion",
  })) as CellProgress[];
  const chart = buildRateChart(input(rows, progress), "oov_rate");
  const byModel = Object.fromEntries(chart.series.map((series) => [series.model, series]));
  assert.equal(byModel.ar.paradigm, "autoregressive");
  assert.equal(byModel.dllm.paradigm, "full-diffusion");
  assert.equal(seriesLabel(byModel.ar), "ar · AR · semilla 0");
  assert.equal(seriesLabel(byModel.dllm), "dllm · semilla 0");
  assert.equal(seriesLabel({ model: "x", tag: "t", seed: 1 }), "x · t · semilla 1");
});
