/** Text-entry targets and the dropdown keep their keys: typing in a field must not start playback
 * or move the sample. One guard for useTimelineKeys and SampleSelector so they cannot drift. */
export function isEditable(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable) return true;
  return target.matches("textarea, select, input:not([type='range'], [type='button'], [type='checkbox'], [type='radio'])");
}
