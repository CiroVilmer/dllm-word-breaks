"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";

type Props = {
  href: string;
  label: string;
  icon: ReactNode;
  /** The link is also current on every path that starts with one of these prefixes (a run page
   * belongs to "Corridas"). */
  activePrefixes?: readonly string[];
};

/** A sidebar row: a line icon and a label. It marks the current place (aria-current + style), and
 * `data-tip` feeds the tooltip shown when the sidebar is a rail. */
export function NavLink({ href, label, icon, activePrefixes = [] }: Props) {
  const pathname = usePathname();
  const isCurrent =
    pathname === href || activePrefixes.some((prefix) => pathname.startsWith(prefix));
  return (
    <Link
      href={href}
      prefetch={false}
      className="side-link"
      data-tip={label}
      aria-current={isCurrent ? "page" : undefined}
    >
      {icon}
      <span className="side-label">{label}</span>
    </Link>
  );
}
