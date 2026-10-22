"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";

type Props = {
  href: string;
  /** The link is current on every path that starts with this prefix (other samples of a run). */
  activePrefix?: string;
  children: ReactNode;
};

/** A sidebar link that marks the current page (aria-current + style). */
export function NavLink({ href, activePrefix, children }: Props) {
  const pathname = usePathname();
  const isCurrent = pathname === href || (activePrefix ? pathname.startsWith(activePrefix) : false);
  return (
    <Link
      href={href}
      prefetch={false}
      className="side-link"
      aria-current={isCurrent ? "page" : undefined}
    >
      {children}
    </Link>
  );
}
