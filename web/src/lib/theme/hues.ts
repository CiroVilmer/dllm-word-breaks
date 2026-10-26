// Run hue slots: `--run-0` to `--run-4` in globals.css (DESIGN.md, Colors > Run hues).

/** The run hues are five; a sixth model reuses the first (the legend names every model). */
export const RUN_HUES = 5;

const MODEL_COLLATOR = new Intl.Collator("es", { sensitivity: "base", numeric: true });

/** Hue slot of each model, by its position in the sorted, de-duplicated model list (slot = index
 * mod RUN_HUES). Every page that colours models goes through this, so a model keeps one colour
 * across the home and the Benchmarks pages. */
export function hueSlots(models: Iterable<string>): Map<string, number> {
  const sorted = [...new Set(models)].sort(MODEL_COLLATOR.compare);
  return new Map(sorted.map((name, index) => [name, index % RUN_HUES]));
}

/** The CSS custom property of a hue slot, e.g. `var(--run-2)`. */
export function runHueVar(slot: number): string {
  const safe = Number.isInteger(slot) ? ((slot % RUN_HUES) + RUN_HUES) % RUN_HUES : 0;
  return `var(--run-${safe})`;
}
