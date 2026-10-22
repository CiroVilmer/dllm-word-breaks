// Pure geometry for the mascot: a squat creature drawn on a cell grid, like
// the token cells of the viewer. Deterministic, no randomness at render time.

export type Tone = "base" | "light";
export type CellKind = "body" | "masked" | "eye";
export type MascotCell = {
  x: number;
  y: number;
  kind: CellKind;
  tone: Tone;
  /** Position in the diffusion-like reveal order, 0..n-1. */
  order: number;
  /** Distance from the centre, used for the hover ripple. */
  ring: number;
};

export const GRID_W = 11;
export const GRID_H = 7;

// "#" body, "m" masked body cell (stays frosted, briefly unmasks), "." empty.
// Two antenna nubs on top, a flat light-topped body, two stubby feet.
const SHAPE = [
  "..#.....#..",
  ".####m####.",
  "###########",
  "###########",
  "#########m#",
  ".#########.",
  ".##.....##.",
] as const;

/** Top-left cell of each eye slot; a slot spans two rows. */
const EYE_SLOTS = [
  { x: 3, y: 2 },
  { x: 7, y: 2 },
] as const;

/** Rows at or above this index take the lighter "top-light" tone. */
const LIGHT_ROWS = 1;
const CENTER_X = (GRID_W - 1) / 2;
const CENTER_Y = 3;
const SEED = 0x51ed;

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function ringOf(x: number, y: number): number {
  return Math.round(Math.max(Math.abs(x - CENTER_X), Math.abs(y - CENTER_Y)));
}

export function buildMascotCells(seed: number = SEED): MascotCell[] {
  const rand = mulberry32(seed);
  const raw: Omit<MascotCell, "order">[] = [];
  SHAPE.forEach((row, y) => {
    [...row].forEach((ch, x) => {
      if (ch === ".") return;
      raw.push({
        x,
        y,
        kind: ch === "m" ? "masked" : "body",
        tone: y <= LIGHT_ROWS ? "light" : "base",
        ring: ringOf(x, y),
      });
    });
  });
  for (const { x, y } of EYE_SLOTS) {
    raw.push({ x, y, kind: "eye", tone: "base", ring: ringOf(x, y) });
  }
  // Non-sequential order: seeded Fisher-Yates over cell indices.
  const idx = raw.map((_, i) => i);
  for (let i = idx.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [idx[i], idx[j]] = [idx[j]!, idx[i]!];
  }
  const orderOf = new Map(idx.map((cell, order) => [cell, order]));
  return raw.map((c, i) => ({ ...c, order: orderOf.get(i)! }));
}

export const MASCOT_CELLS: readonly MascotCell[] = buildMascotCells();
