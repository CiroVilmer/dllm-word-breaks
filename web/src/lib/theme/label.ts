// Paradigm labels. The registry says how a model decodes (configs/models.yaml, `paradigm`); the
// UI marks the autoregressive ones with "AR" next to the model key. The hue slot logic
// (hues.ts) does not look at the paradigm: an AR model takes a slot by sorted order.

export const AUTOREGRESSIVE = "autoregressive";

export const AR_LABEL = "AR";

export const isAutoregressive = (paradigm: string | null | undefined): boolean => paradigm === AUTOREGRESSIVE;

/** "AR" for an autoregressive model, null for any other paradigm or an unknown one (the model key
 * is shown either way; this is the extra mark). */
export function paradigmLabel(paradigm: string | null | undefined): string | null {
  return isAutoregressive(paradigm) ? AR_LABEL : null;
}

/** The hover title of the AR mark. */
export const AR_TITLE =
  "Autoregresivo: un token por forward, sin enmascarado; la co-revelación no aplica (es 0 por construcción).";

/** Registry paradigm of every model of a list of cells (a model's first non-null paradigm). A
 * model whose cells carry none maps to null. Works on `report.progress`, which carries the
 * paradigm the API read from the registry. */
export function modelParadigms(
  cells: readonly { model: string; paradigm?: string | null }[],
): Map<string, string | null> {
  const found = new Map<string, string | null>();
  for (const cell of cells) {
    const paradigm = cell.paradigm ?? null;
    if (!found.has(cell.model) || (found.get(cell.model) === null && paradigm !== null)) {
      found.set(cell.model, paradigm);
    }
  }
  return found;
}

/** `text` with the paradigm mark after it ("qwen3-0.6b-ar · AR") for a text-only place (SVG text,
 * a chart legend, a tooltip); `text` unchanged for any other paradigm. */
export function markedText(text: string, paradigm: string | null | undefined): string {
  const mark = paradigmLabel(paradigm);
  return mark === null ? text : `${text} · ${mark}`;
}
