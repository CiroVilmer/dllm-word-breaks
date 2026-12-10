import type { StepRow } from "../api/client.ts";

export type CandidateRow = {
  index: number;
  pos: number;
  conf: number;
  /** The ranking score of the step (`StepRow.score`), or null when the step ranks by conf. */
  score: number | null;
  /** Top-1 id of the candidate's top-k list (the argmax the adapter reports). */
  topId: number;
  /** The token shown for the candidate: the revealed token when it was chosen, else topId. */
  tokenId: number;
  chosen: boolean;
  /** Chosen with a token other than the argmax (a sampling run). Only set on steps with
   * `score`; without it the row is as before (false). */
  sampled: boolean;
};
export type TopChoice = { id: number; text: string; p: number };
export type ChosenReason = { pos: number; reason: string; label: string; forced: boolean };
type Candidates = Pick<StepRow, "cand" | "conf" | "top_ids" | "chosen"> &
  Partial<Pick<StepRow, "tok" | "score">>;

// Labels for the `why` reasons (trace/0). Reasons come from the planners and the adapters
// (src/dllm_planners/decoding/planners/count.py, decoding/types.py).
const LABELS: Readonly<Record<string, string>> = {
  topk: "top-k",
  gt_tau: "confianza > τ",
  forced_min: "mínimo forzado (ninguna supera τ)",
  forced_leftmost: "mínimo forzado (la primera no supera τ)",
  "forced:commit_argmax": "argmax forzado al cerrar bloque",
  "forced:prefill_argmax": "argmax forzado en prefill",
};

export function whyLabel(reason: string): string {
  return LABELS[reason] ?? reason;
}

/** Mirrors decoding.types.is_forced: adapter-forced reveals only (the `forced:` prefix). */
export function isForcedReason(reason: string): boolean {
  return reason.startsWith("forced:");
}

/** Candidates of one forward in the planner's order. Without `score`: most confident first. With
 * `score` (a model that ranks positions by something other than conf, for example Dream's `alg`
 * confidence): highest score first. Ties by position. A chosen candidate shows the token it got
 * (`tok`); when that differs from its argmax on a step with `score`, it is flagged as sampled. */
export function candidateRows(step: Candidates): CandidateRow[] {
  const score = step.score ?? null;
  const rows = step.cand.map((pos, index) => {
    const topId = step.top_ids[index][0];
    const j = step.chosen.indexOf(pos);
    const tok = j >= 0 && step.tok !== undefined ? step.tok[j] : undefined;
    const sampled = score !== null && tok !== undefined && tok !== topId;
    return {
      index,
      pos,
      conf: step.conf[index],
      score: score !== null ? score[index] : null,
      topId,
      tokenId: sampled && tok !== undefined ? tok : topId,
      chosen: j >= 0,
      sampled,
    };
  });
  const key = (row: CandidateRow) => (row.score !== null ? row.score : row.conf);
  return rows.sort((a, b) => key(b) - key(a) || a.pos - b.pos);
}

/** True when the step ranks candidates by `score` instead of conf. */
export function ranksByScore(step: Partial<Pick<StepRow, "score">>): boolean {
  return step.score !== undefined && step.score !== null;
}

/** The text of the reasons card when a forward revealed nothing (Dream's schedule has steps
 * whose count is zero), or null when it revealed something. */
export function emptyStepText(step: Pick<StepRow, "chosen">): string | null {
  return step.chosen.length === 0 ? "Paso sin revelados: este forward no reveló ninguna posición." : null;
}

/** Top-k of the candidate at `index` (its position in `cand`), with display text per id. */
export function topChoices(
  step: Pick<StepRow, "top_ids" | "top_p">,
  index: number,
  idDisplay: Readonly<Record<string, string>>,
): TopChoice[] {
  return step.top_ids[index].map((id, k) => ({
    id,
    text: idDisplay[String(id)] ?? "",
    p: step.top_p[index][k],
  }));
}

export function chosenReasons(step: Pick<StepRow, "chosen" | "why">): ChosenReason[] {
  return step.chosen.map((pos, j) => {
    const reason = step.why[j];
    return { pos, reason, label: whyLabel(reason), forced: isForcedReason(reason) };
  });
}

const TAU = new Intl.NumberFormat("es-AR", { minimumFractionDigits: 2, maximumFractionDigits: 3 });

/** The threshold as shown in a card title, for example "τ = 0,30". */
export function thresholdLabel(tau: number): string {
  return `τ = ${TAU.format(tau)}`;
}
