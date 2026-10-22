// Pure geometry for the mascot: a creature drawn on a cell grid, like the
// token cells of the viewer. Deterministic, no randomness at render time.

export type Tone = "a" | "b" | "c";
export type MascotCell = {
  x: number;
  y: number;
  tone: Tone;
  eye: boolean;
  /** Position in the diffusion-like reveal order, 0..n-1. */
  order: number;
  /** Distance from the centre row/column, used for the hover ripple. */
  ring: number;
};

export const GRID_W = 8;
export const GRID_H = 7;

// "#" body, "e" eye, "." empty. Ears on top, feet at the bottom.
const SHAPE = [
  ".#....#.",
  ".######.",
  "########",
  "##e##e##",
  "########",
  ".######.",
  ".#.##.#.",
] as const;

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

export function buildMascotCells(seed: number = SEED): MascotCell[] {
  const rand = mulberry32(seed);
  const raw: Omit<MascotCell, "order">[] = [];
  SHAPE.forEach((row, y) => {
    [...row].forEach((ch, x) => {
      if (ch === ".") return;
      const r = rand();
      const tone: Tone = r < 0.55 ? "a" : r < 0.85 ? "b" : "c";
      const ring = Math.round(
        Math.max(Math.abs(x - (GRID_W - 1) / 2), Math.abs(y - 3)),
      );
      raw.push({ x, y, tone, eye: ch === "e", ring });
    });
  });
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
