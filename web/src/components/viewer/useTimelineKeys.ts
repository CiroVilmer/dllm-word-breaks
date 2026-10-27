import { useEffect } from "react";
import { isEditable } from "./isEditable";

type Handlers = {
  onStep: (delta: number) => void;
  onJump: (where: "start" | "end") => void;
  onPlayToggle: () => void;
};

const SLIDER_KEYS = new Set([
  "ArrowRight",
  "ArrowLeft",
  "ArrowUp",
  "ArrowDown",
  "Home",
  "End",
  "PageUp",
  "PageDown",
]);

/** A focused slider handles its own navigation keys (its change reason says "keyboard"), and a
 * focused button takes Space itself. Everything else goes to the timeline. */
function leavesKeyToTheTarget(target: EventTarget | null, key: string): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.matches("input[type='range'], [role='slider']")) return SLIDER_KEYS.has(key);
  return key === " " && target instanceof HTMLButtonElement;
}

export function useTimelineKeys({ onStep, onJump, onPlayToggle }: Handlers): void {
  useEffect(() => {
    function handle(event: KeyboardEvent) {
      if (event.altKey || event.ctrlKey || event.metaKey) return;
      if (isEditable(event.target)) return;
      if (leavesKeyToTheTarget(event.target, event.key)) return;
      switch (event.key) {
        case "ArrowRight":
          event.preventDefault();
          onStep(1);
          return;
        case "ArrowLeft":
          event.preventDefault();
          onStep(-1);
          return;
        case "Home":
          event.preventDefault();
          onJump("start");
          return;
        case "End":
          event.preventDefault();
          onJump("end");
          return;
        case " ":
          event.preventDefault();
          // A held Space repeats keydown: one press is one toggle.
          if (!event.repeat) onPlayToggle();
          return;
        default:
          return;
      }
    }
    window.addEventListener("keydown", handle);
    return () => window.removeEventListener("keydown", handle);
  }, [onStep, onJump, onPlayToggle]);
}
