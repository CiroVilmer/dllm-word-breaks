const MINUTE = 60_000;
const HOUR = 60 * MINUTE;
const DAY = 24 * HOUR;
const RELATIVE_DAYS = 7;

const EXACT = new Intl.DateTimeFormat("es-AR", {
  dateStyle: "medium",
  timeStyle: "medium",
  hourCycle: "h23",
  timeZone: "America/Argentina/Buenos_Aires",
});
const SHORT_DATE = new Intl.DateTimeFormat("es-AR", {
  day: "numeric",
  month: "short",
  timeZone: "America/Argentina/Buenos_Aires",
});

/** "recién", "hace 5 min", "hace 3 h", "hace 2 d" up to a week, then a short date ("20 oct").
 * `now` comes from the server render so server and browser print the same text. An unparsable
 * date is returned as is. */
export function relativeTime(iso: string, now: number): string {
  const then = Date.parse(iso);
  if (Number.isNaN(then)) return iso;
  const elapsed = now - then;
  if (elapsed < MINUTE) return "recién";
  if (elapsed < HOUR) return `hace ${Math.floor(elapsed / MINUTE)} min`;
  if (elapsed < DAY) return `hace ${Math.floor(elapsed / HOUR)} h`;
  if (elapsed < RELATIVE_DAYS * DAY) return `hace ${Math.floor(elapsed / DAY)} d`;
  return SHORT_DATE.format(then);
}

/** The full date and time in Buenos Aires time, for a title tooltip. */
export function exactTime(iso: string): string {
  const then = Date.parse(iso);
  return Number.isNaN(then) ? iso : EXACT.format(then);
}
