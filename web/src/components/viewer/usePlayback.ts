import { useCallback, useEffect, useState } from "react";
import { clampFwd } from "@/lib/trace/canvas";
import { useTimelineKeys } from "./useTimelineKeys";

export const PLAY_INTERVAL_MS = 180;

type Position = { fwd: number; animate: boolean };

/**
 * The shared forward index of a viewer or a comparator, with playback and the keyboard.
 * `last` is the largest forward of the longest run. `animate` says whether the last change came
 * from a step (arrows, play, Home/End) or from scrubbing; the canvas plays the "desempañar"
 * reveal only for steps, so dragging the timeline stays state-driven. Playback steps with a timer
 * callback; the effect body only schedules it (the set-state-in-effect rule allows this).
 */
export function usePlayback(last: number) {
  const [position, setPosition] = useState<Position>({ fwd: 0, animate: false });
  const [playing, setPlaying] = useState(false);
  const { fwd } = position;

  const seek = useCallback(
    (target: number, animate: boolean) =>
      setPosition({ fwd: clampFwd(target, last), animate }),
    [last],
  );
  const stepBy = useCallback(
    (delta: number) =>
      setPosition((current) => ({ fwd: clampFwd(current.fwd + delta, last), animate: true })),
    [last],
  );
  const jump = useCallback(
    (where: "start" | "end") =>
      setPosition({ fwd: where === "start" ? 0 : last, animate: true }),
    [last],
  );
  const togglePlay = useCallback(() => {
    if (!playing && fwd >= last && last > 0) setPosition({ fwd: 0, animate: true });
    setPlaying((current) => !current);
  }, [playing, fwd, last]);

  useEffect(() => {
    if (!playing) return undefined;
    const id = window.setTimeout(() => {
      if (fwd >= last) {
        setPlaying(false);
        return;
      }
      setPosition({ fwd: fwd + 1, animate: true });
    }, PLAY_INTERVAL_MS);
    return () => window.clearTimeout(id);
  }, [playing, fwd, last]);

  useTimelineKeys({ onStep: stepBy, onJump: jump, onPlayToggle: togglePlay });

  return { fwd, animate: position.animate, seek, playing, togglePlay };
}
