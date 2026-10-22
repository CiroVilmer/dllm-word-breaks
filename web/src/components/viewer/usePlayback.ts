import { useCallback, useEffect, useState } from "react";
import { moveTo, type Position } from "@/lib/trace/canvas";
import { useTimelineKeys } from "./useTimelineKeys";

export const PLAY_INTERVAL_MS = 180;

/**
 * The shared forward index of a viewer or a comparator, with playback and the keyboard.
 * `last` is the largest forward of the longest run. `animate` says whether the last change came
 * from a step (arrows, play, Home/End) or from scrubbing; the canvas plays the "desempañar"
 * reveal only for steps, so dragging the timeline stays state-driven. Dragging also pauses
 * playback (the hand wins over the timer). A move that lands on the forward already shown keeps
 * the current state, so a clamped step does not replay the reveal. Playback steps with a timer
 * callback; the effect body only schedules it (the set-state-in-effect rule allows this).
 */
export function usePlayback(last: number) {
  const [position, setPosition] = useState<Position>({ fwd: 0, animate: false });
  const [playing, setPlaying] = useState(false);
  const { fwd } = position;

  const seek = useCallback(
    (target: number, animate: boolean) => {
      if (!animate) setPlaying(false);
      setPosition((current) => moveTo(current, target, last, animate));
    },
    [last],
  );
  const stepBy = useCallback(
    (delta: number) => setPosition((current) => moveTo(current, current.fwd + delta, last, true)),
    [last],
  );
  const jump = useCallback(
    (where: "start" | "end") =>
      setPosition((current) => moveTo(current, where === "start" ? 0 : last, last, true)),
    [last],
  );
  const togglePlay = useCallback(() => {
    if (!playing && fwd >= last && last > 0) setPosition((current) => moveTo(current, 0, last, true));
    setPlaying((current) => !current);
  }, [playing, fwd, last]);

  useEffect(() => {
    if (!playing) return undefined;
    const id = window.setTimeout(() => {
      if (fwd >= last) {
        setPlaying(false);
        return;
      }
      setPosition((current) => moveTo(current, current.fwd + 1, last, true));
    }, PLAY_INTERVAL_MS);
    return () => window.clearTimeout(id);
  }, [playing, fwd, last]);

  useTimelineKeys({ onStep: stepBy, onJump: jump, onPlayToggle: togglePlay });

  return { fwd, animate: position.animate, seek, playing, togglePlay };
}
