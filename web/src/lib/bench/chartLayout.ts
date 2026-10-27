// Layout helpers of the hand-written SVG charts: where a point's label goes, how a reason text
// wraps, and how tall each forest row is. Pure geometry; no statistic is computed here.

/** Minimum horizontal room (px) between two setting labels on the same row. */
export const LABEL_ROOM = 48;

/** Where each point's label goes: above, below when the previous label above is too close, or
 * nowhere when both rows are taken (the table and the tooltip still name it). `xs` are the
 * points of ONE series in ascending x; labels of other series are not considered. */
export function labelPlacement(xs: readonly number[], room = LABEL_ROOM): ("above" | "below" | null)[] {
  let lastAbove = -Infinity;
  let lastBelow = -Infinity;
  return xs.map((cx) => {
    if (cx - lastAbove >= room) {
      lastAbove = cx;
      return "above";
    }
    if (cx - lastBelow >= room) {
      lastBelow = cx;
      return "below";
    }
    return null;
  });
}

/** Greedy word wrap at `width` characters. A word longer than `width` is cut into pieces of
 * `width`; an empty or blank text has no lines. */
export function wrapText(text: string, width: number): string[] {
  const size = Math.max(1, Math.floor(width));
  const lines: string[] = [];
  let line = "";
  for (const word of text.split(/\s+/)) {
    if (!word) continue;
    let rest = word;
    while (rest.length > size) {
      if (line) {
        lines.push(line);
        line = "";
      }
      lines.push(rest.slice(0, size));
      rest = rest.slice(size);
    }
    if (line && line.length + 1 + rest.length > size) {
      lines.push(line);
      line = rest;
    } else {
      line = line ? `${line} ${rest}` : rest;
    }
  }
  if (line) lines.push(line);
  return lines;
}

export type RowLayoutOptions = {
  /** Height of the column-heading band above the first row. */
  head: number;
  /** Height of a one-line row. */
  row: number;
  /** Line height of wrapped text. */
  line: number;
  /** Characters per wrapped line. */
  wrap: number;
};

export type RowLayout<T> = { row: T; lines: string[]; top: number; height: number };

/** Vertical position of every row: a row with text grows with its wrapped lines. `textOf`
 * returns the text of a row, or null for a row that has none. */
export function layoutRows<T>(
  rows: readonly T[],
  textOf: (row: T) => string | null,
  { head, row: rowHeight, line, wrap }: RowLayoutOptions,
): { layout: RowLayout<T>[]; height: number } {
  const layout: RowLayout<T>[] = [];
  let offset = head;
  for (const row of rows) {
    const text = textOf(row);
    const lines = text === null ? [] : wrapText(text, wrap);
    const height = text === null ? rowHeight : Math.max(rowHeight, 12 + lines.length * line + 6);
    layout.push({ row, lines, top: offset, height });
    offset += height;
  }
  return { layout, height: offset + 8 };
}
