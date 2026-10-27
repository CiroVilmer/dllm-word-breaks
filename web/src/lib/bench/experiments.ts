// Page logic of the Benchmarks list and experiment view: Spanish labels, the rate chosen in the
// URL, the rows of the summary table, the notices a report needs, and axis ticks. No statistic is
// computed here: rates, CIs and differences come from the API (analysis/aggregate.py, paired.py).
import type {
  ExperimentReport,
  ExperimentSummary,
  PairedRow,
  Provisional,
  SummaryRow,
} from "../api/client.ts";
import { formatRate, formatRateDelta } from "./format.ts";
import { compareGroup, compareText, finiteOrNull, RATES, type RateKey } from "./rates.ts";
import { niceTicks, stepDecimals, tickStep } from "./scale.ts";

export type ExperimentStatus = ExperimentSummary["status"];
export type DoneSource = ExperimentSummary["done_source"];

export const DEFAULT_RATE: RateKey = "oov_rate";

/** The rate of `?rate=`: one of the five keys, else the default (a list keeps its first value). */
export function parseRate(value: string | string[] | undefined): RateKey {
  const raw = Array.isArray(value) ? value[0] : value;
  return RATES.find((rate) => rate.key === raw)?.key ?? DEFAULT_RATE;
}

const STATUS_LABELS: Record<ExperimentStatus, string> = {
  not_started: "Sin empezar",
  in_progress: "En curso",
  complete: "Completo",
  invalid_spec: "Spec inválido",
  orphan: "Sin spec",
  error: "Error al leer",
};

export function statusLabel(status: ExperimentStatus): string {
  return STATUS_LABELS[status] ?? status;
}

/** "error" for the states that block the experiment, "done" when complete, else "neutral". The
 * chip never takes a run hue or amber (DESIGN.md, Data-Only Hue Rule). */
export function statusTone(status: ExperimentStatus): "error" | "done" | "neutral" {
  if (status === "invalid_spec" || status === "error") return "error";
  if (status === "complete") return "done";
  return "neutral";
}

/** Where the done counts come from, when it is not runs/ (null for "runs": nothing to say). */
export function doneSourceLabel(source: DoneSource | "runs" | "report" | "none"): string | null {
  switch (source) {
    case "runs":
      return null;
    case "report":
      return "conteo de results/ (runs/ no está en esta máquina)";
    case "mixed":
      return "conteo mixto: parte de runs/, parte de results/";
    case "none":
      return "sin datos en runs/ ni en results/";
    default:
      return null;
  }
}

/** Done over total as a percentage in [0, 100]; 0 when there is no total. */
export function progressPercent(done: number, total: number): number {
  if (!(total > 0) || !Number.isFinite(done)) return 0;
  return Math.min(100, Math.max(0, (done / total) * 100));
}

/** The badge every metric carries. Exact wording of the Benchmarks plan; a missing block or a
 * missing metric is treated as unreviewed. */
export function provisionalBadgeText(provisional: Provisional | null | undefined): string {
  const metric = provisional?.metric?.trim() || null;
  if (provisional?.reviewed === true) {
    return metric ? `métrica ${metric} · revisada por una persona` : "métrica revisada por una persona";
  }
  return metric
    ? `métrica provisoria ${metric} · sin revisión humana`
    : "métrica provisoria · sin revisión humana";
}

/** Cell id -> tag, from the live progress, else from report.json's cells (summary.csv has no tag). */
function tagsByCell(report: Pick<ExperimentReport, "progress" | "cells">): Map<string, string | null> {
  const tags = new Map<string, string | null>();
  for (const cell of [...report.progress, ...report.cells]) {
    if (!tags.has(cell.cell_id)) tags.set(cell.cell_id, cell.tag);
  }
  return tags;
}

export type SummaryTableRow = {
  key: string;
  model: string | null;
  /** Hue slot of the model, or null without a model. */
  hue: number | null;
  tag: string | null;
  seed: number | null;
  setting: string | null;
  cellId: string | null;
  runId: string | null;
  value: number | null;
  lo: number | null;
  hi: number | null;
  /** Scored samples of the cell (n_samples). */
  n: number | null;
  /** The chart's x column (definitions.chart_x_axis). */
  x: number | null;
  /** The row's cell_id is missing or not a cell of the experiment. */
  outsideSpec: boolean;
};

/** One row per summary.csv row (model x setting x seed), the chosen rate with its CI, ordered by
 * model, tag, seed, then realized parallelism (missing last) and setting. */
export function summaryTableRows(
  report: Pick<ExperimentReport, "summary" | "progress" | "cells" | "definitions">,
  rate: RateKey,
  hues: ReadonlyMap<string, number>,
): SummaryTableRow[] {
  const tags = tagsByCell(report);
  const xKey = report.definitions.chart_x_axis;
  const rows = report.summary.map((row: SummaryRow, index): SummaryTableRow => {
    const known = row.cell_id !== null && tags.has(row.cell_id);
    const lo = finiteOrNull(row[`${rate}_lo` as keyof SummaryRow]);
    const hi = finiteOrNull(row[`${rate}_hi` as keyof SummaryRow]);
    const whisker = lo !== null && hi !== null;
    return {
      key: `${row.cell_id ?? "?"}|${index}`,
      model: row.model,
      hue: row.model === null ? null : (hues.get(row.model) ?? null),
      tag: known ? (tags.get(row.cell_id as string) ?? null) : null,
      seed: row.seed,
      setting: row.setting,
      cellId: row.cell_id,
      runId: row.run_id,
      value: finiteOrNull(row[rate]),
      lo: whisker ? lo : null,
      hi: whisker ? hi : null,
      n: finiteOrNull(row.n_samples),
      x: finiteOrNull((row as Record<string, unknown>)[xKey]),
      outsideSpec: !known,
    };
  });
  return rows.sort((a, b) => {
    const group = compareGroup(a, b);
    if (group !== 0) return group;
    if (a.x !== b.x) {
      if (a.x === null) return 1;
      if (b.x === null) return -1;
      return a.x - b.x;
    }
    return compareText(a.setting, b.setting);
  });
}

export type PairedState = "ok" | "none_ok" | "empty";

/** "empty": no paired rows at all; "none_ok": rows, none with status ok; "ok": some are paired. */
export function pairedState(paired: readonly Pick<PairedRow, "status">[]): PairedState {
  if (paired.length === 0) return "empty";
  return paired.some((row) => row.status === "ok") ? "ok" : "none_ok";
}

export type ReportNotice = {
  kind:
    | "invalid_spec"
    | "read_error"
    | "orphan"
    | "stale"
    | "not_started"
    | "in_progress"
    | "unscored"
    | "partly_scored"
    | "csv_only";
  tone: "error" | "info";
  title: string;
  body: string;
  /** Lines shown as a list (stale reasons). */
  items?: string[];
  /** A command to run, shown in mono. */
  command?: string;
};

type NoticeInput = Pick<
  ExperimentReport,
  | "name"
  | "status"
  | "spec_error"
  | "stale"
  | "stale_reasons"
  | "report_available"
  | "summary"
  | "progress"
  | "experiment"
>;

function specPath(report: NoticeInput): string {
  return report.experiment?.spec_path ?? `configs/experiments/${report.name}.yaml`;
}

/** The banners a report needs, in page order. Several can apply at once (stale and scored, in
 * progress with a partial summary). Nothing here hides the numbers: the page still shows them. */
export function experimentNotices(report: NoticeInput): ReportNotice[] {
  const notices: ReportNotice[] = [];
  const spec = specPath(report);
  const done = report.progress.reduce((sum, cell) => sum + cell.done, 0);
  const total = report.progress.reduce((sum, cell) => sum + cell.total, 0);
  const scored = report.progress.reduce((sum, cell) => sum + cell.n_scored, 0);
  const hasSummary = report.summary.length > 0;

  if (report.status === "invalid_spec") {
    notices.push({
      kind: "invalid_spec",
      tone: "error",
      title: "El spec no se puede leer",
      body: "Las celdas y el progreso salen del spec; hasta corregirlo no hay progreso en vivo.",
      items: report.spec_error ? [report.spec_error] : undefined,
    });
  } else if (report.status === "error") {
    notices.push({
      kind: "read_error",
      tone: "error",
      title: "No se pudo leer el experimento",
      body: report.spec_error ?? "La API no pudo leer el experimento.",
    });
  } else if (report.status === "orphan") {
    notices.push({
      kind: "orphan",
      tone: "info",
      title: "Resultados sin spec",
      body: `results/${report.name}/ existe pero no hay un spec con ese nombre en configs/experiments/: no hay progreso en vivo ni chequeo de vigencia completo.`,
    });
  }

  if (report.stale) {
    notices.push({
      kind: "stale",
      tone: "error",
      title: "Los números pueden estar desactualizados",
      body: "El reporte no coincide con el spec actual. Se muestran igual; regeneralo antes de usarlos.",
      items: report.stale_reasons.length > 0 ? report.stale_reasons : undefined,
      command: `uv run python scripts/bench.py report ${spec}`,
    });
  }

  if (report.status === "not_started") {
    notices.push({
      kind: "not_started",
      tone: "info",
      title: "Todavía no hay muestras",
      body: "Ninguna celda tiene resultados. La corrida usa la GPU compartida: la lanza una persona.",
      command: `uv run python scripts/bench.py run ${spec}`,
    });
  } else if (report.status === "in_progress") {
    notices.push({
      kind: "in_progress",
      tone: "info",
      title: "Experimento en curso",
      body: hasSummary
        ? `${done} de ${total} muestras decodificadas. Los números cubren solo lo puntuado hasta ahora.`
        : `${done} de ${total} muestras decodificadas.`,
    });
  }

  if (!hasSummary && done > 0) {
    notices.push({
      kind: "unscored",
      tone: "info",
      title: "Sin puntuar",
      body: "Hay muestras decodificadas pero no hay métricas (ni report.json ni summary.csv). Puntuá y agregá (sin GPU):",
      command: `uv run python scripts/bench.py report ${spec}`,
    });
  } else if (hasSummary && scored < done) {
    notices.push({
      kind: "partly_scored",
      tone: "info",
      title: "Puntuación parcial",
      body: `${scored} de ${done} muestras decodificadas tienen métricas.`,
      command: `uv run python scripts/bench.py report ${spec}`,
    });
  }

  if (hasSummary && !report.report_available) {
    notices.push({
      kind: "csv_only",
      tone: "info",
      title: "Sin report.json",
      body: "Los números salen de summary.csv y paired.csv; la vigencia solo se chequea por cell_id.",
      command: `uv run python scripts/bench.py report ${spec}`,
    });
  }
  return notices;
}

export type Tick = { value: number; label: string };

/** Ticks of a rate axis, labelled as percentages with the decimals the step needs ("12,5%"). */
export function rateTicks(min: number, max: number, count = 5): Tick[] {
  const ticks = niceTicks(min, max, count);
  const step = ticks.length > 1 ? ticks[1] - ticks[0] : tickStep(Math.abs(max - min), count);
  const decimals = Math.max(0, stepDecimals(step) - 2);
  return ticks.map((value) => ({ value, label: formatRate(value, decimals) }));
}

/** Ticks of a difference axis, in percentage points ("+1,5 pp"). */
export function deltaTicks(min: number, max: number, count = 5): Tick[] {
  const ticks = niceTicks(min, max, count);
  const step = ticks.length > 1 ? ticks[1] - ticks[0] : tickStep(Math.abs(max - min), count);
  const decimals = Math.max(0, stepDecimals(step) - 2);
  return ticks.map((value) => ({ value, label: formatRateDelta(value, decimals) }));
}

/** Ticks of a plain axis (tokens per forward), with the step's decimals and a decimal comma. */
export function plainTicks(min: number, max: number, count = 5): Tick[] {
  const ticks = niceTicks(min, max, count);
  const step = ticks.length > 1 ? ticks[1] - ticks[0] : tickStep(Math.abs(max - min), count);
  const decimals = stepDecimals(step);
  const format = new Intl.NumberFormat("es-AR", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
  return ticks.map((value) => ({ value, label: format.format(value) }));
}
