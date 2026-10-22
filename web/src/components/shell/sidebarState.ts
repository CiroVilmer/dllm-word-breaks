/** The collapsed sidebar lives as `data-sidebar="collapsed"` on <html>, so the CSS can lay out the
 * rail before React hydrates. The boot script below sets it from localStorage during HTML parsing
 * (Next guide: preventing-flash-before-hydration.md), and the store keeps React in step. */
export const SIDEBAR_STORAGE_KEY = "dllm-planners.sidebar";
const COLLAPSED = "collapsed";

export const SIDEBAR_BOOT_SCRIPT = `try{if(localStorage.getItem(${JSON.stringify(
  SIDEBAR_STORAGE_KEY,
)})===${JSON.stringify(COLLAPSED)})document.documentElement.dataset.sidebar=${JSON.stringify(
  COLLAPSED,
)}}catch(e){}`;

const listeners = new Set<() => void>();

export function subscribeSidebar(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function isSidebarCollapsed(): boolean {
  return document.documentElement.dataset.sidebar === COLLAPSED;
}

/** Applies and remembers the state. Storage can be missing or blocked: the state still applies
 * for this page, it is just not remembered. */
export function setSidebarCollapsed(collapsed: boolean): void {
  if (collapsed) {
    document.documentElement.dataset.sidebar = COLLAPSED;
  } else {
    delete document.documentElement.dataset.sidebar;
  }
  try {
    if (collapsed) {
      localStorage.setItem(SIDEBAR_STORAGE_KEY, COLLAPSED);
    } else {
      localStorage.removeItem(SIDEBAR_STORAGE_KEY);
    }
  } catch {
    // Not remembered; nothing else to do.
  }
  listeners.forEach((listener) => listener());
}
