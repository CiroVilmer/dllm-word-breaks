// Highlight spans of a cell's kept_text from the broken-word scorer's word rows (PROVISIONAL
// metric). The offsets come from Python, so they count code points, not UTF-16 units: the text is
// split with Array.from before slicing, or every word after an emoji would shift.
import type { PromptWord } from "../api/client.ts";

export type FlagKind = "oov" | "dup" | "both";

export type PlainSpan = { flag: null; text: string; start: number; end: number };

export type FlaggedSpan = {
  flag: FlagKind;
  text: string;
  /** Code-point offsets into the text, end exclusive. */
  start: number;
  end: number;
  coRevealed: boolean | null;
  pairCoRevealed: boolean | null;
  /** Index of the word row in the served list. */
  wordIndex: number;
  /** The start was moved past an earlier overlapping word. */
  clipped: boolean;
};

export type TextSpan = PlainSpan | FlaggedSpan;

export type Segmentation = {
  /** Cover the whole text in order; adjacent flagged words stay separate spans. */
  spans: TextSpan[];
  counts: Record<FlagKind, number>;
  /** Flagged rows not shown: offsets out of range, empty, not matching `word`, or inside an
   * earlier flagged word. */
  skipped: number;
  /** Of `skipped`: rows whose offsets do not slice their own `word` out of the text (the text
   * and the word rows disagree, e.g. rows scored on another kept_text). */
  mismatched: number;
};

function flagOf(word: PromptWord): FlagKind | null {
  if (word.excluded) return null;
  if (word.oov === true && word.dup === true) return "both";
  if (word.oov === true) return "oov";
  if (word.dup === true) return "dup";
  return null;
}

/** Splits `text` into plain and flagged spans. Excluded rows and rows that are neither OOV nor
 * duplicated stay plain. A flagged row is shown only when its offsets lie inside the text and
 * slice exactly its `word` out of it (checked at runtime); otherwise it is skipped. On an overlap the word that starts
 * first keeps its characters and a later one shows only what lies past it (`clipped`), or is
 * skipped when nothing is left. */
export function segmentText(text: string, words: readonly PromptWord[] | null | undefined): Segmentation {
  const chars = Array.from(text);
  const length = chars.length;
  const counts: Record<FlagKind, number> = { oov: 0, dup: 0, both: 0 };
  let skipped = 0;
  let mismatched = 0;
  const slice = (start: number, end: number) => chars.slice(start, end).join("");

  const candidates: { flag: FlagKind; start: number; end: number; index: number; word: PromptWord }[] = [];
  (words ?? []).forEach((word, index) => {
    const flag = flagOf(word);
    if (flag === null) return;
    if (!Number.isFinite(word.char_start) || !Number.isFinite(word.char_end)) {
      skipped += 1;
      return;
    }
    const start = Math.min(length, Math.max(0, Math.trunc(word.char_start)));
    const end = Math.min(length, Math.max(0, Math.trunc(word.char_end)));
    if (start >= end) {
      skipped += 1;
      return;
    }
    if (start !== word.char_start || end !== word.char_end || slice(start, end) !== word.word) {
      skipped += 1;
      mismatched += 1;
      return;
    }
    candidates.push({ flag, start, end, index, word });
  });
  candidates.sort((a, b) => a.start - b.start || b.end - a.end || a.index - b.index);

  const spans: TextSpan[] = [];
  let cursor = 0;
  for (const candidate of candidates) {
    const start = Math.max(candidate.start, cursor);
    if (start >= candidate.end) {
      skipped += 1;
      continue;
    }
    if (start > cursor) spans.push({ flag: null, text: slice(cursor, start), start: cursor, end: start });
    spans.push({
      flag: candidate.flag,
      text: slice(start, candidate.end),
      start,
      end: candidate.end,
      coRevealed: candidate.word.co_revealed,
      pairCoRevealed: candidate.word.pair_co_revealed,
      wordIndex: candidate.index,
      clipped: start > candidate.start,
    });
    counts[candidate.flag] += 1;
    cursor = candidate.end;
  }
  if (cursor < length) spans.push({ flag: null, text: slice(cursor, length), start: cursor, end: length });
  return { spans, counts, skipped, mismatched };
}

/** Spanish label of a flagged span, for a title or a screen reader. */
export function flagLabel(span: Pick<FlaggedSpan, "flag" | "coRevealed">): string {
  const kind =
    span.flag === "both" ? "fuera de vocabulario y duplicada" : span.flag === "oov" ? "fuera de vocabulario" : "duplicada";
  const reveal =
    span.coRevealed === true ? "co-revelada" : span.coRevealed === false ? "no co-revelada" : "co-revelado desconocido";
  return `Palabra ${kind}, ${reveal}`;
}
