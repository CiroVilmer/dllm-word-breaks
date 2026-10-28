// Series of the rate chart: one per (model, tag, seed), x = definitions.chart_x_axis (realized
// tokens per revealing forward), y = one rate of summary.csv with its CI. Seeds are separate
// series and are never averaged here (decision of the Benchmarks plan).
import type { ExperimentReport, SummaryRow } from "../api/client.ts";
import { hueSlots } from "../theme/hues.ts";
import { markedText, modelParadigms } from "../theme/label.ts";
import { compareGroup, compareText, finiteOrNull, groupKey, type RateKey } from "./rates.ts";
import { extent, includeValue, type Domain } from "./scale.ts";

export type RatePoint = {
  x: number;
  y: number;
  /** Both CI bounds, or both null (no whisker) when either is undefined. */
  lo: number | null;
  hi: number | null;
  setting: string | null;
  cellId: string | null;
  runId: string | null;
  nSamples: number | null;
};

export type RateSeries = {
  key: string;
  model: string | null;
  tag: string | null;
  seed: number | null;
  /** Hue slot of the model (`--run-N`). */
  hue: number;
  /** Registry paradigm of the model (from the progress cells); null when unknown. */
  paradigm: string | null;
  /** Sorted by x, then by setting. */
  points: RatePoint[];
};

export type RateChart = {
  series: RateSeries[];
  /** Summary rows left out because their x or their rate is undefined (null). */
  skipped: number;
  /** Summary rows left out because their cell_id is null or is not a cell of the experiment
   * (progress or report.json cells): the page says "N filas fuera del spec". */
  outsideSpec: number;
  xDomain: Domain | null;
  /** Covers every point and whisker, and 0 (a rate starts at zero). Null without points. */
  yDomain: Domain | null;
};

export type RateChartInput = Pick<ExperimentReport, "summary" | "progress" | "cells" | "definitions">;

/** Tag of every cell id. summary.csv has no tag column, so it comes from the live progress, else
 * from the cells report.json recorded. */
export function tagsByCell(input: Pick<ExperimentReport, "progress" | "cells">): Map<string, string | null> {
  const tags = new Map<string, string | null>();
  for (const cell of [...input.progress, ...input.cells]) {
    if (!tags.has(cell.cell_id)) tags.set(cell.cell_id, cell.tag);
  }
  return tags;
}

/** Hue slot of every model of the experiment's cells (progress and report.json cells), sorted.
 * It does not depend on the chosen rate, so switching rates or views never recolours a model. */
export function experimentHues(input: Pick<ExperimentReport, "progress" | "cells">): Map<string, number> {
  return hueSlots([...input.progress, ...input.cells].map((cell) => cell.model));
}

export function buildRateChart(
  input: RateChartInput,
  rate: RateKey,
  hues?: ReadonlyMap<string, number>,
): RateChart {
  const xKey = input.definitions.chart_x_axis;
  const tags = tagsByCell(input);
  const groups = new Map<string, RateSeries>();
  const paradigms = modelParadigms(input.progress);
  let skipped = 0;
  let outsideSpec = 0;

  for (const row of input.summary) {
    if (row.cell_id === null || !tags.has(row.cell_id)) {
      outsideSpec += 1;
      continue;
    }
    const x = finiteOrNull((row as Record<string, unknown>)[xKey]);
    const y = finiteOrNull(row[rate]);
    if (x === null || y === null) {
      skipped += 1;
      continue;
    }
    const lo = finiteOrNull(row[`${rate}_lo` as keyof SummaryRow]);
    const hi = finiteOrNull(row[`${rate}_hi` as keyof SummaryRow]);
    const tag = tags.get(row.cell_id) ?? null;
    const key = groupKey(row.model, tag, row.seed);
    let series = groups.get(key);
    if (!series) {
      series = {
        key,
        model: row.model,
        tag,
        seed: row.seed,
        hue: 0,
        paradigm: row.model === null ? null : (paradigms.get(row.model) ?? null),
        points: [],
      };
      groups.set(key, series);
    }
    const whisker = lo !== null && hi !== null;
    series.points.push({
      x,
      y,
      lo: whisker ? lo : null,
      hi: whisker ? hi : null,
      setting: row.setting,
      cellId: row.cell_id,
      runId: row.run_id,
      nSamples: row.n_samples,
    });
  }

  const series = [...groups.values()].sort(compareGroup);
  const slots = hues ?? experimentHues(input);
  for (const entry of series) {
    entry.hue = entry.model === null ? 0 : (slots.get(entry.model) ?? 0);
    entry.points.sort((a, b) => a.x - b.x || compareText(a.setting, b.setting));
  }

  const points = series.flatMap((entry) => entry.points);
  const xDomain = extent(points.map((point) => point.x));
  const yExtent = extent(points.flatMap((point) => [point.y, point.lo, point.hi]));
  return {
    series,
    skipped,
    outsideSpec,
    xDomain,
    yDomain: yExtent ? includeValue(yExtent, 0) : null,
  };
}

/** Spanish legend label of a series: model (with the AR mark of an autoregressive one), tag when
 * present, seed. */
export function seriesLabel(
  series: Pick<RateSeries, "model" | "tag" | "seed"> & { paradigm?: string | null },
): string {
  const parts = [markedText(series.model ?? "sin modelo", series.paradigm)];
  if (series.tag !== null) parts.push(series.tag);
  parts.push(series.seed === null ? "semilla ?" : `semilla ${series.seed}`);
  return parts.join(" · ");
}
