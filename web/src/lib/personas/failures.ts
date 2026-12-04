/** The automatic failure flags of a persona session (`personas.py failures`, failures.json), as
 * marks for the replay and counts for the session page. Python computes every flag; this only
 * reads and labels them. Automatic detectors, never a human judgement (design 2026-12-04). */

export type FlagWord = { word: string; context: string | null; subtype: string | null };
export type Flag = { kind: string; label: string; words?: FlagWord[] };
export type DetectorMark = { kind: "detector"; flag: string; label: string; detail: string[] };

export type KindCount = { kind: string; name: string; count: number };
export type FailureSummary = {
  replies: number;
  scored: number;
  flagged: number;
  byKind: KindCount[];
  byLang: { lang: string; replies: number; flagged: number; byKind: KindCount[] }[];
  personaMessages: number;
  personaFlagged: number;
  note: string | null;
};

/** Spanish names of the flag kinds, in the order the page lists them. */
export const KIND_NAMES: Record<string, string> = {
  limit: "cortada en el límite de tokens",
  broken_word: "palabras rotas o repetidas",
  wrong_language: "líneas en otro idioma",
  loop: "bucle (frase repetida)",
  empty: "respuesta vacía",
  persona_echo: "la persona copia al modelo",
};

const SUBTYPES: Record<string, string> = {
  duplicate: "repetida",
  splice: "pegada a otra",
  non_word: "no es palabra",
};

type Raw = Record<string, unknown>;
const obj = (v: unknown): Raw | null => (v && typeof v === "object" && !Array.isArray(v) ? (v as Raw) : null);
const int = (v: unknown): number => (typeof v === "number" && Number.isFinite(v) ? v : 0);
const str = (v: unknown): string | null => (typeof v === "string" ? v : null);

function flagsOf(entry: unknown): Flag[] {
  const flags = obj(entry)?.flags;
  if (!Array.isArray(flags)) return [];
  return flags.flatMap((f) => {
    const o = obj(f);
    const kind = str(o?.kind);
    if (!o || !kind) return [];
    const words = Array.isArray(o.words)
      ? o.words.flatMap((w) => {
          const ow = obj(w);
          const word = str(ow?.word);
          return ow && word ? [{ word, context: str(ow.context), subtype: str(ow.subtype) }] : [];
        })
      : undefined;
    return [{ kind, label: str(o.label) ?? KIND_NAMES[kind] ?? kind, words }];
  });
}

function toMark(flag: Flag): DetectorMark {
  const detail = (flag.words ?? []).map(
    (w) => `«${w.word}» (${SUBTYPES[w.subtype ?? ""] ?? w.subtype ?? "?"}): ${w.context ?? ""}`.trim(),
  );
  return { kind: "detector", flag: flag.kind, label: flag.label, detail };
}

/** Detector marks of one reply. `limit` is left out: the replay already marks a reply that hit
 * the token limit from its record and trace. */
export function replyMarks(failures: unknown, requestId: string | null): DetectorMark[] {
  if (requestId === null) return [];
  const entry = obj(obj(failures)?.replies)?.[requestId];
  return flagsOf(entry)
    .filter((f) => f.kind !== "limit")
    .map(toMark);
}

/** Detector marks of one persona message, by its event index in the session. */
export function personaMarks(failures: unknown, eventIndex: number | null): DetectorMark[] {
  if (eventIndex === null) return [];
  return flagsOf(obj(obj(failures)?.persona_messages)?.[String(eventIndex)]).map(toMark);
}

function kindCounts(v: unknown): KindCount[] {
  const o = obj(v) ?? {};
  const order = Object.keys(KIND_NAMES);
  return Object.entries(o)
    .map(([kind, n]) => ({ kind, name: KIND_NAMES[kind] ?? kind, count: int(n) }))
    .sort((a, b) => {
      const ia = order.indexOf(a.kind);
      const ib = order.indexOf(b.kind);
      return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib);
    });
}

/** The counts of a session, or null when `personas.py failures` has not run on it. */
export function summarize(failures: unknown): FailureSummary | null {
  const f = obj(failures);
  const counts = obj(f?.counts);
  if (!f || !counts) return null;
  const persona = obj(f.persona_counts) ?? {};
  const byLang = Object.entries(obj(counts.by_lang) ?? {}).map(([lang, v]) => {
    const o = obj(v) ?? {};
    return { lang, replies: int(o.replies), flagged: int(o.flagged), byKind: kindCounts(o.by_kind) };
  });
  return {
    replies: int(counts.replies),
    scored: int(counts.scored),
    flagged: int(counts.flagged),
    byKind: kindCounts(counts.by_kind),
    byLang,
    personaMessages: int(persona.messages),
    personaFlagged: int(persona.flagged),
    note: str(f.note),
  };
}

/** Replies of one persona with at least one detector flag (limit included). */
export function flaggedReplies(failures: unknown, personaId: string): number {
  const replies = obj(obj(failures)?.replies) ?? {};
  return Object.values(replies).filter((r) => obj(r)?.persona === personaId && flagsOf(r).length > 0).length;
}

/** Only one persona's entries of failures.json, so a replay page ships no other thread's flags. */
export function forPersona(failures: unknown, personaId: string): unknown {
  const f = obj(failures);
  if (!f) return null;
  const pick = (v: unknown) =>
    Object.fromEntries(Object.entries(obj(v) ?? {}).filter(([, e]) => obj(e)?.persona === personaId));
  return { note: f.note, replies: pick(f.replies), persona_messages: pick(f.persona_messages) };
}

/** A stretch of text to highlight, with the flag kind and a tooltip. Positions come from Python
 * (failures.json): character offsets into the stored text, end exclusive. */
export type Range = { start: number; end: number; kind: string; label: string };
export type Segment = { text: string; kinds: string[]; labels: string[] };

function rangesOf(flags: unknown): Range[] {
  if (!Array.isArray(flags)) return [];
  const out: Range[] = [];
  for (const f of flags) {
    const o = obj(f);
    const kind = str(o?.kind);
    if (!o || !kind) continue;
    if (Array.isArray(o.words)) {
      for (const w of o.words) {
        const ow = obj(w);
        const start = ow?.start;
        const end = ow?.end;
        if (typeof start === "number" && typeof end === "number" && end > start) {
          const sub = SUBTYPES[str(ow?.subtype) ?? ""] ?? str(ow?.subtype) ?? "rota";
          out.push({ start, end, kind, label: `Palabra ${sub}` });
        }
      }
    }
    if (Array.isArray(o.spans)) {
      for (const sp of o.spans) {
        if (Array.isArray(sp) && typeof sp[0] === "number" && typeof sp[1] === "number" && sp[1] > sp[0]) {
          out.push({ start: sp[0], end: sp[1], kind, label: KIND_NAMES[kind] ?? kind });
        }
      }
    }
  }
  return out;
}

/** The stored text of a reply and where its flags fall in it, or null without failures.json. */
export function replyHighlight(
  failures: unknown,
  requestId: string | null,
): { text: string; ranges: Range[]; cut: boolean } | null {
  if (requestId === null) return null;
  const entry = obj(obj(obj(failures)?.replies)?.[requestId]);
  const text = str(entry?.text);
  if (!entry || text === null) return null;
  const cut = flagsOf(entry).some((f) => f.kind === "limit");
  return { text, ranges: rangesOf(entry.flags), cut };
}

/** Where a persona message's flags fall in its text (the session event's text). */
export function personaRanges(failures: unknown, eventIndex: number | null): Range[] {
  if (eventIndex === null) return [];
  return rangesOf(obj(obj(obj(failures)?.persona_messages)?.[String(eventIndex)])?.flags);
}

/** `text` cut at every range boundary; overlapping ranges stack their kinds. Ranges outside the
 * text are clipped. */
export function segments(text: string, ranges: Range[]): Segment[] {
  const clipped = ranges
    .map((r) => ({ ...r, start: Math.max(0, r.start), end: Math.min(text.length, r.end) }))
    .filter((r) => r.end > r.start);
  const cuts = new Set<number>([0, text.length]);
  for (const r of clipped) {
    cuts.add(r.start);
    cuts.add(r.end);
  }
  const points = [...cuts].sort((a, b) => a - b);
  const out: Segment[] = [];
  for (let i = 0; i < points.length - 1; i++) {
    const [a, b] = [points[i], points[i + 1]];
    const on = clipped.filter((r) => r.start <= a && r.end >= b);
    const kinds = [...new Set(on.map((r) => r.kind))];
    const labels = [...new Set(on.map((r) => r.label))];
    const prev = out[out.length - 1];
    if (prev && prev.kinds.join() === kinds.join() && prev.labels.join() === labels.join()) {
      prev.text += text.slice(a, b);
    } else {
      out.push({ text: text.slice(a, b), kinds, labels });
    }
  }
  return out;
}
