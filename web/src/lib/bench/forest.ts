// Rows of the forest plot: one per paired.csv row, the paired difference d_<rate> (parallel minus
// reference, computed in analysis/paired.py) with its 95% CI. A row that is not paired, or whose
// difference is undefined, becomes a text row with the reason in Spanish.
import type { ExperimentReport, PairedRow } from "../api/client.ts";
import { isAutoregressive, markedText, modelParadigms } from "../theme/label.ts";
import { tagsByCell } from "./rateChart.ts";
import { compareGroup, compareText, finiteOrNull, groupKey, type RateKey } from "./rates.ts";
import { extent, includeValue, type Domain } from "./scale.ts";

type RowBase = {
  key: string;
  model: string | null;
  /** Registry paradigm of the model (from the progress cells); null when unknown or without spec. */
  paradigm: string | null;
  tag: string | null;
  seed: number | null;
  parallelSetting: string | null;
  referenceSetting: string | null;
  parallelRunId: string | null;
  referenceRunId: string | null;
  /** The parallel cell is not a cell of the experiment (a CSV row left from an older spec). */
  outsideSpec: boolean;
};

export type ForestPoint = RowBase & {
  kind: "point";
  estimate: number;
  /** Both CI bounds, or both null (point only) when either is undefined. */
  lo: number | null;
  hi: number | null;
  /** Prompts the difference was computed over (d_<rate>_n). */
  n: number | null;
  nPrompts: number | null;
  /** n < n_prompts: some common prompts have no value for this rate. */
  partial: boolean;
  /** Spanish note for a partial row, else null. */
  note: string | null;
  ref: number | null;
  par: number | null;
  xRef: number | null;
  xPar: number | null;
  identicalOutputs: number | null;
};

export type ForestText = RowBase & {
  kind: "text";
  status: string | null;
  reason: string;
};

export type ForestRow = ForestPoint | ForestText;

export type Forest = {
  rows: ForestRow[];
  /** Covers every estimate and whisker, and 0 (no difference). Null without point rows. */
  domain: Domain | null;
};

/** Why a paired.csv row is not paired (statuses of analysis/paired.py), in Spanish. */
export function statusReason(
  status: string | null,
  referenceSetting: string | null = null,
  paradigm: string | null = null,
): string {
  switch (status) {
    case "no_reference":
      // An autoregressive cell is a control: never a reference, never paired against one.
      if (isAutoregressive(paradigm)) {
        return "Autoregresivo: nunca es celda de referencia ni se parea contra una (es un control, un token por forward).";
      }
      return "Sin celda de referencia en el grupo: no hay contra qué comparar.";
    case "ambiguous_reference":
      return referenceSetting
        ? `Referencia ambigua: hay más de una celda de referencia (${referenceSetting}).`
        : "Referencia ambigua: hay más de una celda de referencia.";
    case "no_pairing_fields":
      return "Puntuada antes de que existieran los campos de pareo: volver a correr score.";
    case "reference_missing_fields":
      return "Sin referencia en el grupo, pero una celda del mismo modelo y semilla no tiene los campos de pareo: volver a correr score.";
    case "no_common_prompts":
      return "Sin prompts en común con la referencia.";
    case null:
      return "Sin estado: la fila no dice si está pareada.";
    default:
      return `No pareada (estado: ${status}).`;
  }
}

/** Label of a forest row: model (with the AR mark of an autoregressive one), tag when present,
 * seed. */
export function rowLabel(row: Pick<RowBase, "model" | "paradigm" | "tag" | "seed">): string {
  const parts = [markedText(row.model ?? "sin modelo", row.paradigm)];
  if (row.tag !== null) parts.push(row.tag);
  parts.push(`s${row.seed ?? "?"}`);
  return parts.join(" · ");
}

export const UNDEFINED_DIFFERENCE = "Diferencia no definida para esta tasa.";

/** What a paired row is checked against: summary.csv rows (they carry both run_id and cell_id,
 * and come from the same aggregate as paired.csv) and the experiment's cells (progress and
 * report.json cells), the same cell_id rule the rate chart uses. */
export type ForestSpec = Pick<ExperimentReport, "summary" | "progress" | "cells">;

type SpecIndex = {
  cellByRun: Map<string, string | null>;
  cellIds: Set<string>;
  models: Set<string>;
  paradigms: Map<string, string | null>;
};

function specIndex(spec: ForestSpec): SpecIndex {
  const cellByRun = new Map<string, string | null>();
  for (const row of spec.summary) {
    if (row.run_id !== null && !cellByRun.has(row.run_id)) cellByRun.set(row.run_id, row.cell_id);
  }
  const cells = [...spec.progress, ...spec.cells];
  return {
    cellByRun,
    cellIds: new Set(tagsByCell(spec).keys()),
    models: new Set(cells.map((cell) => cell.model)),
    paradigms: modelParadigms(spec.progress),
  };
}

/** A run is in the spec when its summary row's cell_id is a cell of the experiment. A run id
 * with no summary row, or a summary row without a cell_id, is outside. */
function runOutside(runId: string, index: SpecIndex): boolean {
  const cellId = index.cellByRun.get(runId);
  return cellId === undefined || cellId === null || !index.cellIds.has(cellId);
}

/** paired.csv has no cell_id: its parallel and reference run ids are mapped to cell ids through
 * summary.csv, so a revision or block_size change (same run id, new cell id) flags the same cells
 * here as in the rate chart. A row without a parallel run id falls back to its model. */
function isOutsideSpec(row: PairedRow, index: SpecIndex | undefined): boolean {
  if (index === undefined) return false;
  if (row.parallel_run_id === null) return row.model === null || !index.models.has(row.model);
  if (runOutside(row.parallel_run_id, index)) return true;
  return row.reference_run_id !== null && runOutside(row.reference_run_id, index);
}

function base(row: PairedRow, index: SpecIndex | undefined): RowBase {
  return {
    key: `${groupKey(row.model, row.tag, row.seed)}|${row.parallel_setting ?? ""}|${row.reference_setting ?? ""}`,
    model: row.model,
    paradigm: row.model === null ? null : (index?.paradigms.get(row.model) ?? null),
    tag: row.tag,
    seed: row.seed,
    parallelSetting: row.parallel_setting,
    referenceSetting: row.reference_setting,
    parallelRunId: row.parallel_run_id,
    referenceRunId: row.reference_run_id,
    outsideSpec: isOutsideSpec(row, index),
  };
}

function column(row: PairedRow, name: string): number | null {
  return finiteOrNull((row as Record<string, unknown>)[name]);
}

function toRow(row: PairedRow, rate: RateKey, index: SpecIndex | undefined): ForestRow {
  if (row.status !== "ok") {
    return {
      ...base(row, index),
      kind: "text",
      status: row.status,
      reason: statusReason(
        row.status,
        row.reference_setting,
        row.model === null ? null : (index?.paradigms.get(row.model) ?? null),
      ),
    };
  }
  const estimate = column(row, `d_${rate}`);
  if (estimate === null) {
    return { ...base(row, index), kind: "text", status: row.status, reason: UNDEFINED_DIFFERENCE };
  }
  const lo = column(row, `d_${rate}_lo`);
  const hi = column(row, `d_${rate}_hi`);
  const n = column(row, `d_${rate}_n`);
  const nPrompts = finiteOrNull(row.n_prompts);
  const partial = n !== null && nPrompts !== null && n < nPrompts;
  const whisker = lo !== null && hi !== null;
  return {
    ...base(row, index),
    kind: "point",
    estimate,
    lo: whisker ? lo : null,
    hi: whisker ? hi : null,
    n,
    nPrompts,
    partial,
    note: partial ? `Calculada sobre ${n} de ${nPrompts} prompts en común.` : null,
    ref: column(row, `${rate}_ref`),
    par: column(row, `${rate}_par`),
    xRef: finiteOrNull(row.kept_tokens_per_reveal_fwd_ref),
    xPar: finiteOrNull(row.kept_tokens_per_reveal_fwd_par),
    identicalOutputs: finiteOrNull(row.identical_outputs),
  };
}

/** Rows ordered by model, tag, seed, then by realized parallelism of the parallel cell (missing
 * last) and its setting. With `spec`, rows outside the spec are flagged; without it nothing is. */
export function buildForest(
  paired: readonly PairedRow[],
  rate: RateKey,
  spec?: ForestSpec,
): Forest {
  const index = spec ? specIndex(spec) : undefined;
  const sorted = [...paired].sort((a, b) => {
    const group = compareGroup(a, b);
    if (group !== 0) return group;
    const ax = finiteOrNull(a.kept_tokens_per_reveal_fwd_par);
    const bx = finiteOrNull(b.kept_tokens_per_reveal_fwd_par);
    if (ax !== bx) {
      if (ax === null) return 1;
      if (bx === null) return -1;
      return ax - bx;
    }
    return compareText(a.parallel_setting, b.parallel_setting);
  });
  const rows = sorted.map((row) => toRow(row, rate, index));
  const values = rows.flatMap((row) => (row.kind === "point" ? [row.estimate, row.lo, row.hi] : []));
  const found = extent(values);
  return { rows, domain: found ? includeValue(found, 0) : null };
}
