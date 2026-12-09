import type { ReactNode } from "react";

/** Line icons drawn for the shell: a 20-unit grid rendered at 16px with a 1.5 stroke (about 1.2px
 * on screen), round caps and joins. Decorative: every use sits next to a visible or hidden label. */
function Icon({ children, size = 16 }: { children: ReactNode; size?: number }) {
  return (
    <svg
      className="icon"
      viewBox="0 0 20 20"
      width={size}
      height={size}
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      {children}
    </svg>
  );
}

/** Runs: stacked rows. */
export function IconRuns() {
  return (
    <Icon>
      <rect x="3" y="3.5" width="14" height="4" rx="1.5" />
      <rect x="3" y="12.5" width="14" height="4" rx="1.5" />
    </Icon>
  );
}

/** Compare: two columns side by side. */
export function IconCompare() {
  return (
    <Icon>
      <rect x="3" y="3.5" width="5.5" height="13" rx="1.5" />
      <rect x="11.5" y="3.5" width="5.5" height="13" rx="1.5" />
    </Icon>
  );
}

/** Benchmarks: a baseline with three bars of different heights. */
export function IconBenchmarks() {
  return (
    <Icon>
      <path d="M3.5 16.5h13" />
      <rect x="4.5" y="9.5" width="2.75" height="7" rx="1" />
      <rect x="8.75" y="4" width="2.75" height="12.5" rx="1" />
      <rect x="13" y="7" width="2.75" height="9.5" rx="1" />
    </Icon>
  );
}

/** Chat: a speech bubble. */
export function IconChat() {
  return (
    <Icon>
      <path d="M4 5.5A2.5 2.5 0 0 1 6.5 3h7A2.5 2.5 0 0 1 16 5.5v5a2.5 2.5 0 0 1-2.5 2.5H9l-3.5 3v-3A2.5 2.5 0 0 1 4 10.5z" />
    </Icon>
  );
}

/** Agents: a loop (an arrow coming back to its start). */
export function IconAgents() {
  return (
    <Icon>
      <path d="M15.5 10a5.5 5.5 0 1 1-1.6-3.9" />
      <path d="M14.5 3v3.5H11" />
    </Icon>
  );
}

/** Personas: two heads. */
export function IconPersonas() {
  return (
    <Icon>
      <circle cx="7" cy="7" r="2.5" />
      <circle cx="13.5" cy="8" r="2" />
      <path d="M2.5 16c.6-2.6 2.3-4 4.5-4s3.9 1.4 4.5 4" />
      <path d="M12 12.3c2.2-.4 4.1.8 5 3.7" />
    </Icon>
  );
}

/** Concepts: an open book. */
export function IconConcepts() {
  return (
    <Icon>
      <path d="M10 5.5C8.5 4.3 6.3 4 3.5 4.5v10c2.8-.5 5-.2 6.5 1 1.5-1.2 3.7-1.5 6.5-1v-10c-2.8-.5-5-.2-6.5 1z" />
      <path d="M10 5.5v10" />
    </Icon>
  );
}

/** A new request: a plus inside a rounded square. */
export function IconNewRequest() {
  return (
    <Icon>
      <rect x="3" y="3" width="14" height="14" rx="4" />
      <path d="M10 7v6M7 10h6" />
    </Icon>
  );
}

/** The sidebar collapse toggle: a panel with its left rail. */
export function IconSidebar() {
  return (
    <Icon>
      <rect x="3" y="3.5" width="14" height="13" rx="2.5" />
      <path d="M8 3.5v13" />
    </Icon>
  );
}

export function IconMenu() {
  return (
    <Icon>
      <path d="M3.5 6h13M3.5 10h13M3.5 14h13" />
    </Icon>
  );
}

export function IconClose() {
  return (
    <Icon>
      <path d="M5 5l10 10M15 5L5 15" />
    </Icon>
  );
}

export function IconArrowLeft() {
  return (
    <Icon>
      <path d="M16 10H4.5M9 5.5L4.5 10 9 14.5" />
    </Icon>
  );
}

export function IconArrowRight() {
  return (
    <Icon>
      <path d="M4 10h11.5M11 5.5l4.5 4.5-4.5 4.5" />
    </Icon>
  );
}

/** Playback: play (a filled triangle). */
export function IconPlay() {
  return (
    <Icon>
      <path d="M6.5 4.5l9 5.5-9 5.5z" fill="currentColor" />
    </Icon>
  );
}

/** Playback: pause (two filled bars). */
export function IconPause() {
  return (
    <Icon>
      <rect x="5" y="4.5" width="3.25" height="11" rx="1" fill="currentColor" />
      <rect x="11.75" y="4.5" width="3.25" height="11" rx="1" fill="currentColor" />
    </Icon>
  );
}

/** Playback: start over (a circular arrow). */
export function IconRestart() {
  return (
    <Icon>
      <path d="M4.5 10a5.5 5.5 0 1 0 1.7-4" />
      <path d="M4.5 3.5V7H8" />
    </Icon>
  );
}

/** Playback: jump to the end (a triangle against a bar). */
export function IconSkipEnd() {
  return (
    <Icon>
      <path d="M5 4.5l7.5 5.5L5 15.5z" fill="currentColor" />
      <path d="M15 4.5v11" />
    </Icon>
  );
}

/** A new item: plus. */
export function IconPlus() {
  return (
    <Icon>
      <path d="M10 4v12M4 10h12" />
    </Icon>
  );
}

/** Opens in a new tab. */
export function IconExternal() {
  return (
    <Icon>
      <path d="M11.5 3.5h5v5M16.5 3.5l-7 7M14 11.5v3.5a1.5 1.5 0 0 1-1.5 1.5h-7.5A1.5 1.5 0 0 1 3.5 15V7.5A1.5 1.5 0 0 1 5 6h3.5" />
    </Icon>
  );
}

/** Read only: an open eye. */
export function IconEye() {
  return (
    <Icon>
      <path d="M2.5 10s2.8-5 7.5-5 7.5 5 7.5 5-2.8 5-7.5 5-7.5-5-7.5-5z" />
      <circle cx="10" cy="10" r="2.25" />
    </Icon>
  );
}

/** How it works: three nodes joined by a flow line. */
export function IconFlow() {
  return (
    <Icon>
      <rect x="2.5" y="3" width="5" height="4" rx="1.2" />
      <rect x="12.5" y="13" width="5" height="4" rx="1.2" />
      <path d="M7.5 5h3.5a2 2 0 0 1 2 2v1.5" />
      <path d="M12.5 15H9a2 2 0 0 1-2-2v-1.5" />
      <circle cx="10" cy="10" r="1.2" />
    </Icon>
  );
}
