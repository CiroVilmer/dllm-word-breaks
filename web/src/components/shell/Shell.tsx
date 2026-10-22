"use client";

import Link from "next/link";
import { Mascot } from "@/components/brand/Mascot";
import { usePathname } from "next/navigation";
import { useEffect, useRef, useState, useSyncExternalStore, type ReactNode } from "react";
import { IconMenu } from "./icons";
import { SIDEBAR_ID, Sidebar } from "./Sidebar";
import { isSidebarCollapsed, setSidebarCollapsed, subscribeSidebar } from "./sidebarState";

/** The app frame: the sidebar on the dark ground and the floating main panel. Wide screens can
 * fold the sidebar into a rail (remembered); under 760px it is a drawer opened from the bar at
 * the top of the panel, closed by Escape, the scrim, the close button or a navigation. */
export function Shell({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const [isDrawerOpen, setIsDrawerOpen] = useState(false);
  const [seenPath, setSeenPath] = useState(pathname);
  if (seenPath !== pathname) {
    setSeenPath(pathname);
    setIsDrawerOpen(false);
  }
  const isCollapsed = useSyncExternalStore(subscribeSidebar, isSidebarCollapsed, () => false);
  const sidebarRef = useRef<HTMLElement>(null);
  const menuRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!isDrawerOpen) return;
    sidebarRef.current?.querySelector<HTMLElement>("a[href]")?.focus();
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      setIsDrawerOpen(false);
      menuRef.current?.focus();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [isDrawerOpen]);

  const closeDrawer = () => {
    setIsDrawerOpen(false);
    menuRef.current?.focus();
  };

  return (
    <div className="shell" data-drawer={isDrawerOpen ? "open" : "closed"}>
      <Sidebar
        ref={sidebarRef}
        isCollapsed={isCollapsed}
        onToggleCollapsed={() => setSidebarCollapsed(!isCollapsed)}
        onClose={closeDrawer}
      />
      <button
        type="button"
        className="shell-scrim"
        tabIndex={-1}
        aria-hidden="true"
        onClick={closeDrawer}
      />
      <main className="stage">
        <div className="stage-mobilebar">
          <button
            ref={menuRef}
            type="button"
            className="icon-button"
            aria-label="Abrir el menú"
            aria-controls={SIDEBAR_ID}
            aria-expanded={isDrawerOpen}
            onClick={() => setIsDrawerOpen(true)}
          >
            <IconMenu />
          </button>
          <Link href="/" className="brand" aria-label="dllm-planners, inicio">
            <span className="brand-mark brand-mark-small" aria-hidden="true">
              <Mascot size={22} decorative />
            </span>
            <span className="brand-name">dllm-planners</span>
          </Link>
        </div>
        {children}
      </main>
    </div>
  );
}
