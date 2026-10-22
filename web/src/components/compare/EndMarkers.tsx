"use client";

import { useEffect, useState, type CSSProperties, type RefObject } from "react";

export type EndMarker = { end: number; color: number };
type Box = { left: number; top: number; width: number; height: number };

// The slider thumb is 6px wide and aligned to the edge, so the thumb centre (and every tick)
// moves between 3px and width - 3px.
const THUMB_INSET = 3;

type Props = {
  /** The element that wraps the timeline; the markers are positioned inside it. */
  containerRef: RefObject<HTMLElement | null>;
  last: number;
  markers: EndMarker[];
};

/** Thin marks over the timeline track at the forward where each shorter run ends. The track is
 * measured from the DOM (`.slider-track`), so the marks follow the timeline whatever its layout.
 * Decorative: the same fact is written next to each canvas ("terminó en forward N"). */
export function EndMarkers({ containerRef, last, markers }: Props) {
  const [box, setBox] = useState<Box | null>(null);

  useEffect(() => {
    const container = containerRef.current;
    const track = container?.querySelector<HTMLElement>(".slider-track");
    if (!container || !track) return;
    const measure = () => {
      const outer = container.getBoundingClientRect();
      const inner = track.getBoundingClientRect();
      setBox({
        left: inner.left - outer.left,
        top: inner.top - outer.top,
        width: inner.width,
        height: inner.height,
      });
    };
    const observer = new ResizeObserver(measure);
    observer.observe(container);
    observer.observe(track);
    return () => observer.disconnect();
  }, [containerRef]);

  if (!box || last <= 0) return null;
  return (
    <div className="end-markers" aria-hidden="true">
      {markers.map((marker) => {
        const x = box.left + THUMB_INSET + (marker.end / last) * (box.width - 2 * THUMB_INSET);
        const style = {
          left: `${x}px`,
          top: `${box.top}px`,
          height: `${box.height}px`,
          "--run-color": `var(--run-${marker.color})`,
        } as CSSProperties;
        return <span key={`${marker.color}-${marker.end}`} className="end-marker" style={style} />;
      })}
    </div>
  );
}
