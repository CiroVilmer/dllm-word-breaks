import type { TokenRow } from "../api/client.ts";
import type { Reveal } from "./canvas.ts";

export type Piece = { pos: number; text: string; fresh: boolean };
export type Segment =
  | { kind: "mask"; pos: number }
  | { kind: "text"; pos: number; text: string; fresh: boolean }
  | { kind: "special"; pos: number; text: string; fresh: boolean }
  | { kind: "co-run"; runId: number; pieces: Piece[] };

export type RenderInput = {
  tokens: readonly TokenRow[];
  reveals: ReadonlyMap<number, Reveal>;
  fwd: number;
  outputText: string;
  idDisplay: Readonly<Record<string, string>>;
  /** manifest.model.stop_ids: their tokens render as special pills, not as raw text. */
  stopIds?: readonly number[];
};

type Visible = {
  pos: number;
  wordId: number | null;
  revealFwd: number | null;
  text: string;
  isStop: boolean;
};

/**
 * Text of one output token: the slice of output_text given by its char span. Without a span, the
 * display text of its id. The raw piece is never shown as text (web/AGENTS.md: piece logic lives
 * in Python, and byte-level pieces such as "Ġ" are not text).
 */
export function tokenText(
  token: Pick<TokenRow, "id" | "char_span">,
  input: Pick<RenderInput, "outputText" | "idDisplay">,
): string {
  const span = token.char_span ?? null;
  if (span !== null) return input.outputText.slice(span[0], span[1]);
  return input.idDisplay[String(token.id)] ?? "";
}

/** What a stop token shows: its display text, or its id when the trace has none. */
function stopText(token: Pick<TokenRow, "id">, input: Pick<RenderInput, "idDisplay">): string {
  return input.idDisplay[String(token.id)] || `id ${token.id}`;
}

function visibleAt(token: TokenRow, index: number, input: RenderInput): Visible {
  const reveal = input.reveals.get(token.pos);
  const revealFwd = reveal !== undefined && reveal.fwd <= input.fwd ? reveal.fwd : null;
  const isStop = input.stopIds?.includes(token.id) ?? false;
  let text = "";
  if (revealFwd !== null) {
    text = isStop ? stopText(token, input) : tokenText(token, input);
    // The output usually starts with the space of its first word: an indent, not content.
    if (index === 0 && !isStop) text = text.trimStart();
  }
  return { pos: token.pos, wordId: token.word_id_true ?? null, revealFwd, text, isStop };
}

/** Two adjacent visible pieces are one co-run when they belong to the same true word and were
 * revealed by the same forward (the H-001 measurement, not a definition of a broken word). */
function coRevealed(a: Visible, b: Visible): boolean {
  return (
    !a.isStop &&
    !b.isStop &&
    a.revealFwd !== null &&
    b.revealFwd !== null &&
    a.revealFwd === b.revealFwd &&
    a.wordId !== null &&
    a.wordId === b.wordId
  );
}

/**
 * The canvas at forward `fwd`, in output order. Tokens come from the result (they carry the
 * text and word ids); reveals come from the steps. Output tokens not revealed yet are masks.
 */
export function renderSegments(input: RenderInput): Segment[] {
  const visible = input.tokens.map((token, index) => visibleAt(token, index, input));
  const segments: Segment[] = [];
  let runId = 0;
  let i = 0;
  while (i < visible.length) {
    const head = visible[i];
    if (head.revealFwd === null) {
      segments.push({ kind: "mask", pos: head.pos });
      i += 1;
      continue;
    }
    if (head.isStop) {
      segments.push({
        kind: "special",
        pos: head.pos,
        text: head.text,
        fresh: head.revealFwd === input.fwd,
      });
      i += 1;
      continue;
    }
    let end = i + 1;
    while (end < visible.length && coRevealed(visible[end - 1], visible[end])) end += 1;
    const group = visible.slice(i, end);
    if (group.length === 1) {
      segments.push({
        kind: "text",
        pos: head.pos,
        text: head.text,
        fresh: head.revealFwd === input.fwd,
      });
    } else {
      segments.push({
        kind: "co-run",
        runId,
        pieces: group.map((piece) => ({
          pos: piece.pos,
          text: piece.text,
          fresh: piece.revealFwd === input.fwd,
        })),
      });
      runId += 1;
    }
    i = end;
  }
  return segments;
}
