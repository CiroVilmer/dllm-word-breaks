/** How one stored reply was generated, for the "Ver cómo se generó" panel: the forwards that
 * revealed tokens, in trace order, with the text of each revealed token, plus the totals the
 * trace already carries (`result.totals`, computed in Python). Pure: it only lists and counts what
 * the bundle serves (`steps[].chosen`, `steps[].tok`, `result.tokens`, `id_display`); no metric is
 * derived here beyond counting tokens per step. Token text comes from `tokenText` (the output
 * slice of the token's char span, else its `id_display`), as on the viewer's canvas. */

import type { SampleBundle } from "../api/client.ts";
import { normalizedHeights } from "../trace/canvas.ts";
import { tokenText } from "../trace/segments.ts";

export type GenToken = { pos: number; text: string; stop: boolean };

export type GenStep = {
  /** 1-based number among the steps that revealed something */
  n: number;
  /** the forward of the trace (0-based, as stored) */
  fwd: number;
  tokens: GenToken[];
  /** more than one token in this forward: a co-reveal */
  multi: boolean;
};

export type GenSummary = {
  steps: GenStep[];
  /** bar heights in [0, 1], one per revealing step (tokens over the step with the most) */
  heights: number[];
  /** steps with two or more tokens */
  multiSteps: number;
  /** tokens revealed by those steps */
  multiTokens: number;
  /** most tokens revealed by one step */
  maxPerStep: number;
  /** tokens revealed in all (the length of `output_ids`) */
  tokens: number;
  /** forward passes of the model (`totals.nfe_total`), or null when the trace has none */
  nfe: number | null;
};

type Bundle = Pick<SampleBundle, "manifest" | "result" | "steps">;

const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

export function generationSummary(bundle: Bundle): GenSummary {
  const { result, steps, manifest } = bundle;
  const byPos = new Map(result.tokens.map((t) => [t.pos, t]));
  const stops = new Set(manifest.model.stop_ids);
  const input = { outputText: result.output_text, idDisplay: result.id_display ?? {} };
  const out: GenStep[] = [];
  for (const row of steps) {
    if (row.chosen.length === 0) continue; // prefill and forwards that reveal nothing
    const tokens = row.chosen.map((pos, j): GenToken => {
      const id = row.tok[j];
      const stop = stops.has(id);
      const token = byPos.get(pos);
      const text =
        stop || token === undefined
          ? (input.idDisplay[String(id)] ?? "")
          : tokenText({ id, char_span: token.char_span }, input);
      return { pos, text, stop };
    });
    tokens.sort((a, b) => a.pos - b.pos);
    out.push({ n: out.length + 1, fwd: row.fwd, tokens, multi: tokens.length > 1 });
  }
  const counts = out.map((s) => s.tokens.length);
  const multi = out.filter((s) => s.multi);
  const totals = result.totals as Record<string, unknown> | undefined;
  return {
    steps: out,
    heights: normalizedHeights(counts),
    multiSteps: multi.length,
    multiTokens: multi.reduce((n, s) => n + s.tokens.length, 0),
    maxPerStep: Math.max(0, ...counts),
    tokens: result.output_ids.length,
    nfe: num(totals?.nfe_total),
  };
}

/** A token as a reader sees it in a pill: spaces and line breaks made visible. */
export function visibleToken(text: string): string {
  if (text === "") return "∅";
  return text.replace(/\n/g, "↵").replace(/ /g, "·");
}
