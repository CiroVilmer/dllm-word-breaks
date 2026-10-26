// Linear scales and "nice" ticks for the hand-written SVG charts of the Benchmarks pages. Pure
// geometry: no statistic is computed here (the rates and their CIs come from the API).

export type Domain = readonly [number, number];
export type Range = readonly [number, number];

export type LinearScale = {
  (value: number): number;
  domain: Domain;
  range: Range;
};

/** Maps `domain` linearly onto `range`. A degenerate domain (both ends equal) maps every value to
 * the middle of the range, so a single point still lands inside the plot. */
export function linearScale(domain: Domain, range: Range): LinearScale {
  const [d0, d1] = domain;
  const [r0, r1] = range;
  const span = d1 - d0;
  const scale = ((value: number) =>
    span === 0 || !Number.isFinite(span)
      ? (r0 + r1) / 2
      : r0 + ((value - d0) / span) * (r1 - r0)) as LinearScale;
  scale.domain = domain;
  scale.range = range;
  return scale;
}

/** Smallest and largest finite value; null when there is none. */
export function extent(values: Iterable<number | null | undefined>): Domain | null {
  let min = Infinity;
  let max = -Infinity;
  for (const value of values) {
    if (typeof value !== "number" || !Number.isFinite(value)) continue;
    if (value < min) min = value;
    if (value > max) max = value;
  }
  return min <= max ? [min, max] : null;
}

/** The domain widened to contain `value` (the forest plot keeps 0, the line of no difference). */
export function includeValue(domain: Domain | null, value: number): Domain {
  if (!domain) return [value, value];
  return [Math.min(domain[0], value), Math.max(domain[1], value)];
}

/** A step of 1, 2 or 5 times a power of ten close to span / count. */
export function tickStep(span: number, count: number): number {
  if (!(span > 0) || !Number.isFinite(span) || !(count >= 1)) return 0;
  const raw = span / count;
  const power = 10 ** Math.floor(Math.log10(raw));
  const error = raw / power;
  const factor = error >= Math.sqrt(50) ? 10 : error >= Math.sqrt(10) ? 5 : error >= Math.SQRT2 ? 2 : 1;
  return factor * power;
}

/** Decimals needed to print a tick step exactly (0.05 -> 2, 20 -> 0). */
export function stepDecimals(step: number): number {
  if (!(step > 0) || !Number.isFinite(step)) return 0;
  return Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
}

/** Rounds away binary noise from step multiples (0.30000000000000004 -> 0.3). */
function clean(value: number, decimals: number): number {
  const rounded = Number(value.toFixed(Math.min(20, decimals + 2)));
  return Object.is(rounded, -0) ? 0 : rounded;
}

/** About `count` round ticks that cover [min, max]: the first is <= min and the last >= max.
 * Equal ends are padded (by half their magnitude, or 1 around zero) so there is still an axis.
 * Non-finite input gives no ticks. */
export function niceTicks(min: number, max: number, count = 5): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [];
  let lo = Math.min(min, max);
  let hi = Math.max(min, max);
  if (lo === hi) {
    const pad = lo === 0 ? 1 : Math.abs(lo) / 2;
    lo -= pad;
    hi += pad;
  }
  const step = tickStep(hi - lo, Math.max(1, Math.round(count)));
  if (step === 0) return [];
  const decimals = stepDecimals(step);
  const first = Math.floor(lo / step + 1e-9);
  const last = Math.ceil(hi / step - 1e-9);
  const ticks: number[] = [];
  for (let index = first; index <= last; index += 1) ticks.push(clean(index * step, decimals));
  return ticks;
}

/** The domain spanned by niceTicks(min, max, count); null when there are no ticks. */
export function niceDomain(min: number, max: number, count = 5): Domain | null {
  const ticks = niceTicks(min, max, count);
  return ticks.length ? [ticks[0], ticks[ticks.length - 1]] : null;
}
