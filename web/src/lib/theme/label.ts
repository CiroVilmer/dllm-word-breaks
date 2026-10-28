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
