// The prompt view of an experiment: one dataset item across every cell of the spec. The kept text,
// the totals and the scorer's word rows come from the API (PROVISIONAL metric); this file only
// orders the cells, names each one's state and wires the highlight spans.
import type { PromptCell, PromptCellTotals, PromptEntry } from "../api/client.ts";
import { coRevealApplies, segmentText, type FlagKind, type Segmentation } from "./highlight.ts";
import { compareGroup, compareText } from "./rates.ts";
import { MAX_COMPARE_RUNS } from "../routes.ts";

export type PromptNav = {
  /** 1-based position among the navigable prompts. */
  position: number;
  total: number;
  prev: string | null;
  next: string | null;
};

/** Previous and next prompt in the prompts endpoint order. Only prompts with at least one cell
 * done are stepped through (the experiment page lists the same set), plus the current one so a
 * direct link to an empty prompt still knows where it sits. Null when the current id is unknown
 * to the list. */
export function promptNav(entries: readonly PromptEntry[] | null | undefined, current: string): PromptNav | null {
  const ids = (entries ?? [])
    .filter((entry) => entry.n_cells_done > 0 || entry.sample_id === current)
    .map((entry) => entry.sample_id);
  const index = ids.indexOf(current);
  if (index < 0) return null;
  return {
    position: index + 1,
    total: ids.length,
    prev: index > 0 ? ids[index - 1] : null,
    next: index < ids.length - 1 ? ids[index + 1] : null,
  };
}

/** What a column can show:
 * - excluded: the cell's limit leaves this item out;
 * - error: result.json or the metric rows could not be read (`error` is set; the text stays when
 *   only the metric rows failed, so the cell shows plain text and the reason, never "sin puntuar");
 * - pending: not decoded yet;
 * - scored: text with highlights;
 * - unscored: text, no metric rows for it ("sin puntuar"; metrics/ is gitignored, so a clone has
 *   none until `bench.py score` runs);
 * - stale: rows exist but for another cell, scorer or kept_text (re-run score). */
export type ColumnState = "excluded" | "error" | "pending" | "scored" | "unscored" | "stale";

export type PromptColumn = {
  cellId: string;
  /** Position of the cell in the API's `cells` (spec order); the columns themselves are shown
   * sorted by model. */
  specIndex: number;
  runId: string;
  model: string;
  hue: number;
  /** Registry paradigm of the model; null when the registry does not list it. */
  paradigm: string | null;
  /** False for an autoregressive cell: no co-reveal fill (0 por construcción). */
  coReveal: boolean;
  setting: string;
  seed: number;
  tag: string | null;
  state: ColumnState;
  error: string | null;
  keptText: string | null;
  totals: PromptCellTotals | null;
  /** Spans of the kept text; highlights only when state is scored, plain text otherwise. */
  segmentation: Segmentation | null;
  /** Highlighted spans in all (OOV, duplicated, both). Spans, not distinct words. */
  highlighted: number;
  /** The run viewer link is offered only when the sample was read: done, with a kept text. */
  linkable: boolean;
};

export type ModelGroup = { model: string; hue: number; paradigm: string | null; columns: PromptColumn[] };

function stateOf(cell: PromptCell): ColumnState {
  if (cell.error !== null && cell.error !== undefined) return "error";
  if (!cell.included) return "excluded";
  if (!cell.done) return "pending";
  if (cell.words_status === "scored") return "scored";
  if (cell.words_status === "stale") return "stale";
  return "unscored";
}

const total = (counts: Record<FlagKind, number>) => counts.oov + counts.dup + counts.both;

/** One column per cell, ordered like the experiment page's progress table (model, tag, seed,
 * then setting). The word rows are used only when the API marks them scored for this very
 * kept_text; a stale cell shows plain text even if rows came along. */
export function promptColumns(
  cells: readonly PromptCell[],
  hues: ReadonlyMap<string, number>,
): PromptColumn[] {
  return cells
    .map((cell, specIndex) => ({ cell, specIndex }))
    .sort((a, b) => compareGroup(a.cell, b.cell) || compareText(a.cell.setting, b.cell.setting))
    .map(({ cell, specIndex }) => {
      const state = stateOf(cell);
      const text = cell.kept_text;
      const segmentation =
        text === null ? null : segmentText(text, state === "scored" ? cell.words : null);
      return {
        cellId: cell.cell_id,
        specIndex,
        runId: cell.run_id,
        model: cell.model,
        hue: hues.get(cell.model) ?? 0,
        paradigm: cell.paradigm,
        coReveal: coRevealApplies(cell.paradigm),
        setting: cell.setting,
        seed: cell.seed,
        tag: cell.tag,
        state,
        error: cell.error ?? null,
        keptText: text,
        totals: cell.totals,
        segmentation,
        highlighted: segmentation ? total(segmentation.counts) : 0,
        linkable: cell.done && text !== null,
      };
    });
}

/** How many columns have an output to show (a read text, whether or not it could be scored). */
export const outputCount = (columns: readonly PromptColumn[]): number =>
  columns.filter((column) => column.linkable).length;

/** Run ids of the columns with an output (the `outputCount` rule), in spec order (not the
 * model-sorted display order, which would fill the slots with one model's cells), at most
 * `max` (the comparator takes up to four runs). Whether the API accepts the set (one base model)
 * is its call; the comparator shows its refusal. */
export function compareRunIds(columns: readonly PromptColumn[], max = MAX_COMPARE_RUNS): string[] {
  return columns
    .filter((column) => column.linkable)
    .sort((a, b) => a.specIndex - b.specIndex)
    .slice(0, max)
    .map((column) => column.runId);
}

/** Columns grouped by model, keeping the column order. The comparisons a reader makes here are
 * mostly within one model across settings (the paired contrast is against that model's
 * reference), so each model gets its own wrapping row of columns. */
export function groupByModel(columns: readonly PromptColumn[]): ModelGroup[] {
  const groups: ModelGroup[] = [];
  for (const column of columns) {
    const last = groups[groups.length - 1];
    if (last && last.model === column.model) last.columns.push(column);
    else groups.push({ model: column.model, hue: column.hue, paradigm: column.paradigm, columns: [column] });
  }
  return groups;
}

/** Spanish label of a column's state, for the column head; null for a scored column. */
export function columnStateLabel(state: ColumnState): string | null {
  switch (state) {
    case "excluded":
      return "fuera del límite de la celda";
    case "error":
      return "no se pudo leer";
    case "pending":
      return "sin decodificar";
    case "unscored":
      return "sin puntuar";
    case "stale":
      return "puntuación desactualizada";
    case "scored":
      return null;
  }
}

/** What to run (or why there is nothing to show) under a column's text. */
export function columnStateNote(state: ColumnState): string | null {
  switch (state) {
    case "excluded":
      return "El límite (--limit) de esta celda no incluye este prompt.";
    case "pending":
      return "Esta celda todavía no tiene la salida de este prompt.";
    case "unscored":
      return "No hay filas de métricas para esta salida (results/<exp>/metrics/ no está o no la incluye). Corré bench.py score para resaltar palabras.";
    case "stale":
      return "Las filas de métricas son de otra celda, otro scorer u otro texto. Corré bench.py score de nuevo.";
    case "error":
    case "scored":
      return null;
  }
}

/** Short Spanish summary of a scored column's highlights ("3 OOV · 1 dup · 0 ambas"). Counts are
 * highlighted spans, not distinct words. */
export function highlightSummary(counts: Record<FlagKind, number>): string {
  return `${counts.oov} OOV · ${counts.dup} dup · ${counts.both} ambas`;
}

type RevealFields = { flag: FlagKind; coRevealed: boolean | null; pairCoRevealed: boolean | null };

/** The co-reveal exposure that goes with a span's flag (metrics/broken_words.py): an OOV word is
 * co-revealed when two of its own pieces share a forward (`co_revealed`, null for a one-piece
 * word); a duplicate counts the pair with the previous word (`pair_co_revealed`, the
 * `dup_co_revealed` split); a word that is both is exposed when either is true. Null: no data. */
export function revealedOf(span: RevealFields): boolean | null {
  if (span.flag === "oov") return span.coRevealed;
  if (span.flag === "dup") return span.pairCoRevealed;
  if (span.coRevealed === true || span.pairCoRevealed === true) return true;
  if (span.coRevealed === false || span.pairCoRevealed === false) return false;
  return null;
}

const yesNo = (value: boolean | null, yes: string, no: string, none: string) =>
  value === true ? yes : value === false ? no : none;

/** Spanish title of a highlighted span: its flag and both co-reveal fields, spelled out. */
export function highlightTitle(span: RevealFields & { clipped?: boolean }): string {
  const kind =
    span.flag === "both" ? "fuera de vocabulario y duplicada" : span.flag === "oov" ? "fuera de vocabulario" : "duplicada";
  const own = yesNo(span.coRevealed, "piezas co-reveladas", "piezas no co-reveladas", "sin dato de piezas (una sola pieza)");
  const pair = yesNo(
    span.pairCoRevealed,
    "par con la anterior co-revelado",
    "par con la anterior no co-revelado",
    "sin dato del par",
  );
  const parts = span.flag === "oov" ? [own] : span.flag === "dup" ? [pair] : [own, pair];
  const clipped = span.clipped ? " (recortada: se superpone con la anterior)" : "";
  return `Palabra ${kind}: ${parts.join("; ")}${clipped}`;
}
