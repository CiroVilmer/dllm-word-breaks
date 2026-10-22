"use client";

import { Slider } from "@base-ui/react/slider";
import type { CSSProperties } from "react";
import { forwardLabel } from "@/lib/trace/canvas";

type Props = {
  fwd: number;
  last: number;
  /** One height in [0, 1] per forward, indexed by forward (see tickHeights): the share of the
   * busiest forward revealed there. */
  ticks: number[];
  playing: boolean;
  /** `animate` is true for keyboard steps and false for dragging or pressing the track. */
  onSeek: (fwd: number, animate: boolean) => void;
  onPlayToggle: () => void;
};

const MIN_TICK_HEIGHT = 0.08;

/** Glass track with one tick per forward (height = tokens revealed there), a circular play
 * button, and a Base UI slider for the forward index. Arrows, Home, End and Space are handled by
 * the window (useTimelineKeys); a focused slider thumb handles its own navigation keys. */
export function Timeline({ fwd, last, ticks, playing, onSeek, onPlayToggle }: Props) {
  const span = Math.max(1, last);
  const tickStyle = { "--tick-count": Math.max(1, ticks.length) } as CSSProperties;
  return (
    <section className="timeline" aria-label="Línea de tiempo de forwards">
      <button type="button" className="play-orb" onClick={onPlayToggle} disabled={last === 0}>
        <span className="sr-only">{playing ? "Pausar" : "Reproducir"}</span>
        <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">
          {playing ? (
            <path d="M7 5h4v14H7zM13 5h4v14h-4z" fill="currentColor" />
          ) : (
            <path d="M8 5l11 7-11 7z" fill="currentColor" />
          )}
        </svg>
      </button>
      <div className="timeline-track">
        <Slider.Root
          value={fwd}
          min={0}
          max={span}
          step={1}
          thumbAlignment="edge"
          disabled={last === 0}
          onValueChange={(value, details) => onSeek(value, details.reason === "keyboard")}
        >
          <Slider.Control className="slider-control">
            <Slider.Track className="slider-track">
              <div className="ticks" aria-hidden="true" style={tickStyle}>
                {ticks.map((height, tickFwd) => (
                  <span
                    key={tickFwd}
                    className="tick"
                    data-current={tickFwd === fwd ? "true" : "false"}
                    style={{
                      left: `${(tickFwd / span) * 100}%`,
                      height: `${Math.round(Math.max(height, MIN_TICK_HEIGHT) * 100)}%`,
                    }}
                  />
                ))}
              </div>
              <Slider.Indicator className="slider-indicator" />
              <Slider.Thumb
                className="slider-thumb"
                aria-label="Forward actual"
                getAriaValueText={(_formatted, value) => forwardLabel(value, last)}
              />
            </Slider.Track>
          </Slider.Control>
        </Slider.Root>
      </div>
      <span className="timeline-readout">{forwardLabel(fwd, last)}</span>
    </section>
  );
}
