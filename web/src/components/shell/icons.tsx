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
