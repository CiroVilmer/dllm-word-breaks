// Spanish (Argentina) number formats. Interface copy is Spanish (PRODUCT.md, Brand Commitments).
const INTEGER = new Intl.NumberFormat("es-AR", { maximumFractionDigits: 0 });
const SECONDS = new Intl.NumberFormat("es-AR", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const PERCENT = new Intl.NumberFormat("es-AR", {
  style: "percent",
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
});
const DECIMAL = new Intl.NumberFormat("es-AR", { minimumFractionDigits: 3, maximumFractionDigits: 3 });

export function formatInt(value: number): string {
  return INTEGER.format(value);
}

export function formatSeconds(value: number): string {
  return `${SECONDS.format(value)} s`;
}

/** `value` is a fraction in [0, 1]. */
export function formatPercent(value: number): string {
  return PERCENT.format(value);
}

export function formatDecimal(value: number): string {
  return DECIMAL.format(value);
}

export function shortRevision(revision: string): string {
  return revision.slice(0, 8);
}

/** Newlines and tabs inside a token text, shown as glyphs where the text sits in a pill or a
 * one-line list. The canvas keeps real whitespace (it is the answer itself). */
export function showWhitespace(text: string): string {
  return text.replace(/\n/g, "↵").replace(/\t/g, "⇥");
}
