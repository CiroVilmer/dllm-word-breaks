// The five rates a report serves, shared by the rate chart and the forest plot. The values, CIs
// and differences are computed in Python (analysis/aggregate.py, analysis/paired.py); this file
// only names the columns.

export type RateKey = "oov_rate" | "oov_type_rate" | "dup_rate" | "combined_rate" | "combined_type_rate";
export type RateFamily = "oov" | "dup" | "combined";
/** token: pooled over word occurrences; type: over distinct word types. */
export type RateLevel = "token" | "type";

export type RateInfo = { key: RateKey; family: RateFamily; level: RateLevel; label: string };

export const RATES: readonly RateInfo[] = [
  { key: "oov_rate", family: "oov", level: "token", label: "OOV (ocurrencias)" },
  { key: "oov_type_rate", family: "oov", level: "type", label: "OOV (tipos)" },
  { key: "dup_rate", family: "dup", level: "token", label: "Duplicación (ocurrencias)" },
  { key: "combined_rate", family: "combined", level: "token", label: "Combinada (ocurrencias)" },
  { key: "combined_type_rate", family: "combined", level: "type", label: "Combinada (tipos)" },
];

export function rateInfo(key: RateKey): RateInfo {
  return RATES.find((rate) => rate.key === key)!;
}

/** The rate of a family at a level; null when it does not exist (dup has no type level). */
export function rateFor(family: RateFamily, level: RateLevel): RateKey | null {
  return RATES.find((rate) => rate.family === family && rate.level === level)?.key ?? null;
}

const COLLATOR = new Intl.Collator("es", { sensitivity: "base", numeric: true });

/** Orders rows by model, then tag (untagged first), then seed (missing last). */
export function compareGroup(
  a: { model: string | null; tag: string | null; seed: number | null },
  b: { model: string | null; tag: string | null; seed: number | null },
): number {
  const model = COLLATOR.compare(a.model ?? "", b.model ?? "");
  if (model !== 0) return model;
  if (a.tag !== b.tag) {
    if (a.tag === null) return -1;
    if (b.tag === null) return 1;
    const tag = COLLATOR.compare(a.tag, b.tag);
    if (tag !== 0) return tag;
  }
  if (a.seed === b.seed) return 0;
  if (a.seed === null) return 1;
  if (b.seed === null) return -1;
  return a.seed - b.seed;
}

/** Stable identity of a (model, tag, seed) group. */
export function groupKey(model: string | null, tag: string | null, seed: number | null): string {
  return JSON.stringify([model, tag, seed]);
}

export function compareText(a: string | null, b: string | null): number {
  return COLLATOR.compare(a ?? "", b ?? "");
}

export function finiteOrNull(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}
