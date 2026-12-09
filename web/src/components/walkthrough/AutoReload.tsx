"use client";

import { useEffect } from "react";

/** Booth mode: reloads the page every `everyMs` (the API was down, or no stand scenario could be
 * read), so the stand recovers by itself once the API or the config is back. Draws nothing. */
export function AutoReload({ everyMs = 30000 }: { everyMs?: number }) {
  useEffect(() => {
    const timer = setTimeout(() => window.location.reload(), everyMs);
    return () => clearTimeout(timer);
  }, [everyMs]);
  return null;
}
