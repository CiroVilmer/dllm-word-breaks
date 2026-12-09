// Page logic of the Benchmarks list and experiment view: Spanish labels, the rate chosen in the
// URL, the rows of the summary table, the notices a report needs, and axis ticks. No statistic is
// computed here: rates, CIs and differences come from the API (analysis/aggregate.py, paired.py).
import type {
  CellProgress,
  ExperimentReport,
  ExperimentSummary,
  PairedRow,
  Provisional,
  SummaryRow,
  WebApproval,
} from "../api/client.ts";
import { formatRate, formatRateDelta } from "./format.ts";
import { compareGroup, compareText, finiteOrNull, RATES, type RateKey } from "./rates.ts";
import { tagsByCell } from "./rateChart.ts";
import { modelParadigms } from "../theme/label.ts";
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
  dataset_missing: "Dataset no disponible aquí",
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

/** The badge every metric carries. A missing block or a missing metric is treated as unreviewed:
 * the page must never imply a review that the data does not record. */
export function provisionalBadgeText(
  provisional: Provisional | null | undefined,
  approval?: Pick<WebApproval, "approved_by" | "date"> | null,
): string {
  const metric = provisional?.metric?.trim() || null;
  if (provisional?.reviewed === true) {
    return metric ? `métrica ${metric} · revisada por una persona` : "métrica revisada por una persona";
  }
  if (approval) {
    // The approval covers the results; the metric version stays marked provisional (a method caveat).
    const by = `resultados aprobados por ${approval.approved_by} (${approval.date})`;
    return metric ? `métrica ${metric}, versión provisoria · ${by}` : `métrica, versión provisoria · ${by}`;
  }
  return metric
    ? `métrica provisoria ${metric} · sin revisión humana`
    : "métrica provisoria · sin revisión humana";
}

export type SummaryTableRow = {
  key: string;
  model: string | null;
  /** Hue slot of the model, or null without a model. */
  hue: number | null;
  /** Registry paradigm of the model (from the progress cells); null when unknown. */
  paradigm: string | null;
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
  const paradigms = modelParadigms(report.progress);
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
      paradigm: row.model === null ? null : (paradigms.get(row.model) ?? null),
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
    | "dataset_missing"
    | "read_error"
    | "orphan"
    | "stale"
    | "not_started"
    | "in_progress"
    | "unscored"
    | "partly_scored"
    | "csv_only"
    | "unverified";
  tone: "error" | "info";
  title: string;
  body: string;
  /** Lines shown as a list (stale reasons). */
  items?: string[];
  /** The list comes from the API, which words it in English. */
  itemsLang?: "en";
  /** The body is an API string in English. */
  bodyLang?: "en";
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
  | "stale_checks"
  | "report_available"
  | "summary"
  | "progress"
  | "experiment"
>;

/** Every freshness check the API can run (api/bench.py REPORT_CHECKS), in its order. */
const FRESHNESS_CHECKS = ["report_version", "spec_sha", "cell_ids", "csv_mtime"];

/** The checks that can run without report.json (api/bench.py CSV_CHECKS) plus spec_sha, the gap
 * that matters there: the CSVs carry no spec hash. report_version and csv_mtime compare
 * report.json with the CSVs, so without it they do not apply and are not listed as missing. */
const CSV_ONLY_CHECKS = ["spec_sha", "cell_ids"];

/** What the freshness checks covered. `stale: false` only means "no check that ran failed", so
 * a page that shows numbers says which checks ran, or that none did. Only the checks that apply
 * (all of them with report.json, else CSV_ONLY_CHECKS) are listed as not run. */
export function freshnessSentence(ran: readonly string[], reportAvailable = true): string {
  if (ran.length === 0) {
    return "Los números no se pudieron verificar contra el spec: no corrió ningún chequeo de vigencia.";
  }
  const applicable = reportAvailable ? FRESHNESS_CHECKS : CSV_ONLY_CHECKS;
  const done = [...FRESHNESS_CHECKS.filter((c) => ran.includes(c)), ...ran.filter((c) => !FRESHNESS_CHECKS.includes(c))];
  const missing = applicable.filter((c) => !ran.includes(c));
  if (missing.length === 0) return `Vigencia verificada. Corrieron: ${done.join(", ")}.`;
  return `Vigencia verificada solo en parte. Corrieron: ${done.join(", ")}. No corrieron: ${missing.join(", ")}.`;
}

/** The count line under the rate chart: summary rows that are not drawn, and why. */
export function chartNote(skipped: number, outsideSpec: number): string {
  const parts: string[] = [];
  if (skipped > 0) {
    parts.push(
      skipped === 1
        ? "1 fila sin tasa o sin tokens por forward no se dibuja."
        : `${skipped} filas sin tasa o sin tokens por forward no se dibujan.`,
    );
  }
  if (outsideSpec > 0) {
    parts.push(
      outsideSpec === 1 ? "1 fila fuera del spec no se dibuja." : `${outsideSpec} filas fuera del spec no se dibujan.`,
    );
  }
  return parts.join(" ");
}

/** A sample id that every cell with a run link has, for the link to the run viewer; null when
 * there is none (the link would not open a sample that cell lacks). A prompt's n_cells_done
 * counts the cells whose run has its result, so one that reaches the number of linkable cells
 * is held by all of them. */
export function sharedSample(
  progress: readonly Pick<CellProgress, "done" | "run_present" | "run_mismatch">[],
  prompts: readonly { sample_id: string; n_cells_done: number }[],
): string | null {
  const linkable = progress.filter((cell) => cell.run_present && !cell.run_mismatch && cell.done > 0).length;
  if (linkable === 0) return null;
  return prompts.find((entry) => entry.n_cells_done >= linkable)?.sample_id ?? null;
}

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
      itemsLang: "en",
    });
  } else if (report.status === "dataset_missing") {
    notices.push({
      kind: "dataset_missing",
      tone: "info",
      title: hasSummary
        ? "Dataset no disponible en esta máquina; resultados del report.json commiteado"
        : "Dataset no disponible en esta máquina, y no hay resultados commiteados",
      body: hasSummary
        ? `El spec nombra un dataset que no está en este equipo (por ejemplo, uno gated que se arma con scripts/build_benchmarks.py). Las celdas y los números salen de results/${report.name}/ tal como se commitearon; no hay progreso en vivo ni vista por prompt.`
        : "El spec nombra un dataset que no está en este equipo, y results/ no tiene report.json ni CSV de este experimento.",
      items: report.spec_error ? [report.spec_error] : undefined,
      itemsLang: "en",
    });
  } else if (report.status === "error") {
    notices.push({
      kind: "read_error",
      tone: "error",
      title: "No se pudo leer el experimento",
      body: report.spec_error ?? "La API no pudo leer el experimento.",
      bodyLang: report.spec_error ? "en" : undefined,
    });
  } else if (report.status === "orphan") {
    // With report.json the partial-freshness sentence joins this notice instead of a second one.
    const freshness = hasSummary && report.report_available ? ` ${freshnessSentence(report.stale_checks)}` : "";
    notices.push({
      kind: "orphan",
      tone: "info",
      title: "Resultados sin spec",
      body: `results/${report.name}/ existe pero no hay un spec con ese nombre en configs/experiments/: no hay progreso en vivo.${freshness}`,
    });
  }

  if (report.stale) {
    notices.push({
      kind: "stale",
      tone: "error",
      title: "Los números pueden estar desactualizados",
      body: "El reporte puede no corresponder a los datos o al spec actuales. Se muestran igual; regeneralo antes de usarlos.",
      items: report.stale_reasons.length > 0 ? report.stale_reasons : undefined,
      itemsLang: "en",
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

  const checksComplete = FRESHNESS_CHECKS.every((check) => report.stale_checks.includes(check));
  if (hasSummary && !report.report_available) {
    notices.push({
      kind: "csv_only",
      tone: "info",
      title: "Sin report.json",
      body: `Los números salen de summary.csv y paired.csv. ${freshnessSentence(report.stale_checks, false)}`,
      command: `uv run python scripts/bench.py report ${spec}`,
    });
  } else if (hasSummary && !checksComplete && report.status !== "orphan") {
    notices.push({
      kind: "unverified",
      tone: "info",
      title: "Vigencia sin verificar por completo",
      body: freshnessSentence(report.stale_checks),
      command: `uv run python scripts/bench.py report ${spec}`,
    });
  }
  return notices;
}

export type Tick = { value: number; label: string };

/** Ticks of a rate axis, labelled as percentages with the decimals the step needs ("12,5%"). */
export function rateTicks(min: number, max: number, count = 5): Tick[] {
  // A degenerate domain (every rate is 0) pads upward only: a rate has no negative side.
  const ticks = niceTicks(min, max > min ? max : min + 0.01, count);
  const step = ticks.length > 1 ? ticks[1] - ticks[0] : tickStep(Math.abs(max - min), count);
  const decimals = Math.max(0, stepDecimals(step) - 2);
  return ticks.map((value) => ({ value, label: formatRate(value, decimals) }));
}

/** Ticks of a difference axis, in percentage points ("+1,5 pp"). */
export function deltaTicks(min: number, max: number, count = 5): Tick[] {
  // A degenerate domain (every difference is 0) is a window of one point either side of zero.
  const flat = !(max > min);
  const ticks = niceTicks(flat ? min - 0.01 : min, flat ? max + 0.01 : max, count);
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
