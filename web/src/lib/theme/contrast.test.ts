import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const css = readFileSync(fileURLToPath(new URL("../../app/globals.css", import.meta.url)), "utf8");

type Oklch = { l: number; c: number; h: number };

/** A solid `--name: oklch(L% C H);` token from globals.css. */
function token(name: string): Oklch {
  const match = css.match(new RegExp(`--${name}:\\s*oklch\\(([\\d.]+)% ([\\d.]+) ([\\d.]+)\\);`));
  assert.ok(match, `--${name} must be a solid oklch() token in globals.css`);
  return { l: Number(match[1]) / 100, c: Number(match[2]), h: Number(match[3]) };
}

/** OKLCH -> linear sRGB, clipped to [0, 1]. Matrices from Björn Ottosson's OKLab reference. */
function linearSrgb({ l, c, h }: Oklch): [number, number, number] {
  const a = c * Math.cos((h * Math.PI) / 180);
  const b = c * Math.sin((h * Math.PI) / 180);
  const lp = l + 0.3963377774 * a + 0.2158037573 * b;
  const mp = l - 0.1055613458 * a - 0.0638541728 * b;
  const sp = l - 0.0894841775 * a - 1.291485548 * b;
  const L = lp ** 3;
  const M = mp ** 3;
  const S = sp ** 3;
  const clip = (v: number) => Math.min(1, Math.max(0, v));
  return [
    clip(4.0767416621 * L - 3.3077115913 * M + 0.2309699292 * S),
    clip(-1.2684380046 * L + 2.6097574011 * M - 0.3413193965 * S),
    clip(-0.0041960863 * L - 0.7034186147 * M + 1.707614701 * S),
  ];
}

function luminance(color: Oklch): number {
  const [r, g, b] = linearSrgb(color);
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/** WCAG 2 contrast ratio. */
function contrast(foreground: Oklch, background: Oklch): number {
  const a = luminance(foreground);
  const b = luminance(background);
  const [light, dark] = a > b ? [a, b] : [b, a];
  return (light + 0.05) / (dark + 0.05);
}

test("body, muted and subtle text meet WCAG AA (4.5:1) on the ground and the stage", () => {
  // ground: the sidebar; ground-deep: the phone drawer; stage: the main panel (solid base, before
  // its translucent nebula).
  for (const text of ["text", "text-muted", "text-subtle"]) {
    for (const ground of ["ground", "ground-deep", "stage"]) {
      const ratio = contrast(token(text), token(ground));
      assert.ok(ratio >= 4.5, `--${text} on --${ground} is ${ratio.toFixed(2)}:1`);
    }
  }
});

test("the five run hues meet WCAG AA (4.5:1) on the ground and the stage", () => {
  // Run hues are data colours (swatches, run titles, chart marks) and also colour text labels.
  for (const run of ["run-0", "run-1", "run-2", "run-3", "run-4"]) {
    for (const ground of ["ground", "ground-deep", "stage"]) {
      const ratio = contrast(token(run), token(ground));
      assert.ok(ratio >= 4.5, `--${run} on --${ground} is ${ratio.toFixed(2)}:1`);
    }
  }
});
