"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState, type ReactNode } from "react";

const BODY_ID = "sidebar-body";

/** The brand and the run navigation. Wide screens show everything; under 760px the body folds
 * behind a disclosure so the content starts near the top, and it closes after a navigation. */
export function SidebarFrame({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const [isOpen, setIsOpen] = useState(false);
  const [seenPath, setSeenPath] = useState(pathname);
  if (seenPath !== pathname) {
    setSeenPath(pathname);
    setIsOpen(false);
  }
  return (
    <div className="sidebar" data-open={isOpen ? "true" : "false"}>
      <div className="sidebar-bar">
        <Link href="/" className="brand">
          <span className="orb" aria-hidden="true" />
          dllm-planners
        </Link>
        <button
          type="button"
          className="pill sidebar-toggle"
          aria-expanded={isOpen}
          aria-controls={BODY_ID}
          onClick={() => setIsOpen((open) => !open)}
        >
          Corridas
          <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true" className="chevron">
            <path
              d="M4 6l4 4 4-4"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
        </button>
      </div>
      <div id={BODY_ID} className="sidebar-body">
        {children}
      </div>
    </div>
  );
}
