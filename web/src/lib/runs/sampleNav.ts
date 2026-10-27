// The run viewer's sample selector: where the current sample sits among a run's finished samples
// (`SampleBundle.sample_ids`, already sorted by the API) and its neighbours. Pure, so it is tested
// without React.

export type SampleNav = {
  /** The ids the dropdown lists, in the served order (plus the current one when it is missing). */
  options: string[];
  /** 0-based position of the current sample in `options`. */
  index: number;
  prev: string | null;
  next: string | null;
};

/** The selector of a run, or null when there is nothing to choose: a run with one finished
 * sample (every CLI run so far) keeps the viewer exactly as before. The served order is kept; an
 * id not in the list (a sample finished after the list was read cannot happen in one bundle, but
 * a malformed bundle could) is put first rather than dropped, so the dropdown always shows the
 * page's own sample. */
export function sampleNav(sampleIds: readonly string[] | null | undefined, current: string): SampleNav | null {
  const ids = [...new Set(sampleIds ?? [])];
  const options = ids.includes(current) ? ids : [current, ...ids];
  if (options.length <= 1) return null;
  const index = options.indexOf(current);
  return {
    options,
    index,
    prev: index > 0 ? options[index - 1] : null,
    next: index < options.length - 1 ? options[index + 1] : null,
  };
}

/** Keys of the selector: plain letters, so they never meet the timeline's arrows, Home, End and
 * Space (useTimelineKeys), nor Shift+arrow (the timeline ignores Shift and would step too), nor
 * brackets (AltGr on Spanish layouts, reported as Ctrl+Alt). */
export const SAMPLE_KEYS = { prev: "p", next: "n" } as const;

/** Which way a key moves the selector, or null when the key is not one of its own. Modifiers
 * (Ctrl, Alt, Meta) leave the key to the browser. */
export function sampleKeyDirection(event: {
  key: string;
  altKey: boolean;
  ctrlKey: boolean;
  metaKey: boolean;
}): "prev" | "next" | null {
  if (event.altKey || event.ctrlKey || event.metaKey) return null;
  const key = event.key.toLowerCase();
  if (key === SAMPLE_KEYS.prev) return "prev";
  if (key === SAMPLE_KEYS.next) return "next";
  return null;
}

/** Where the dropdown's "Ir" action goes: the chosen id, or null when it is the current sample,
 * not one of the run's, or missing (a FormData entry can be a File or absent). Moving the
 * dropdown itself navigates nowhere: a keyboard user steps through the list with the arrows and
 * only the explicit action commits. */
export function sampleCommitTarget(
  chosen: FormDataEntryValue | null,
  options: readonly string[],
  current: string,
): string | null {
  if (typeof chosen !== "string" || chosen === current || !options.includes(chosen)) return null;
  return chosen;
}
