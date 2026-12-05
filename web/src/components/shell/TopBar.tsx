import Link from "next/link";
import type { ReactNode } from "react";
import { IconArrowLeft } from "./icons";

export type Crumb = { label: string; href?: string };

type Props = {
  /** The way back (a pill with an arrow). Omit it on the home page. */
  back?: { href: string; label: string; ariaLabel?: string };
  /** Where the page sits; the last crumb is the current page. */
  crumbs?: readonly Crumb[];
  /** Page actions, shown at the right (pills). */
  children?: ReactNode;
};

/** The bar at the top of the main panel: back and location at the left, page actions at the
 * right. Once inside a run the sidebar may be folded or gone (phones), so the way back lives here. */
export function TopBar({ back, crumbs = [], children }: Props) {
  return (
    <div className="topbar">
      <div className="topbar-start">
        {back ? (
          <Link className="pill pill-back" href={back.href} aria-label={back.ariaLabel ?? `Volver a ${back.label}`}>
            <IconArrowLeft />
            {back.label}
          </Link>
        ) : null}
        {crumbs.length > 0 ? (
          <nav className="crumbs" aria-label="Ubicación">
            <ol>
              {crumbs.map((crumb, index) => {
                const isLast = index === crumbs.length - 1;
                return (
                  <li key={`${index}-${crumb.label}`} aria-current={isLast ? "page" : undefined}>
                    {crumb.href && !isLast ? (
                      <Link href={crumb.href}>{crumb.label}</Link>
                    ) : (
                      <span title={crumb.label}>{crumb.label}</span>
                    )}
                  </li>
                );
              })}
            </ol>
          </nav>
        ) : null}
      </div>
      {children ? <div className="topbar-actions">{children}</div> : null}
    </div>
  );
}
