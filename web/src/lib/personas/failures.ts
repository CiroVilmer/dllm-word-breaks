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
