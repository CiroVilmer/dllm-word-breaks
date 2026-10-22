import type { Segment } from "@/lib/trace/segments";

type Props = {
  segments: Segment[];
  /** False while the forward came from scrubbing: the defrost animation is off (state wins). */
  animate: boolean;
  label: string;
  compact?: boolean;
};

/** The canvas of revealed tokens at one forward. Masked positions are frosted cells. Tokens
 * revealed at this forward carry `.cell-fresh`, a lasting violet mark that stays while that
 * forward is selected (also when scrubbing); the defrost animation (blur to sharp) plays on top of
 * it only when `animate` is true. Stop tokens are special-token pills. */
export function TokenCanvas({ segments, animate, label, compact = false }: Props) {
  return (
    <article
      className={compact ? "canvas canvas-compact" : "canvas"}
      data-animate={animate ? "true" : "false"}
      aria-label={label}
    >
      <p className="canvas-text">{segments.map(renderSegment)}</p>
    </article>
  );
}

function cellClass(fresh: boolean, base = "cell-text"): string {
  return fresh ? `${base} cell-fresh` : base;
}

function renderSegment(segment: Segment) {
  switch (segment.kind) {
    case "mask":
      return <span key={`mask-${segment.pos}`} className="mask-cell" aria-hidden="true" />;
    case "text":
      return (
        <span key={`text-${segment.pos}`} className={cellClass(segment.fresh)}>
          {segment.text}
        </span>
      );
    case "special":
      return (
        <span key={`special-${segment.pos}`} className={cellClass(segment.fresh, "cell-special")}>
          {segment.text}
        </span>
      );
    case "co-run":
      return (
        <span key={`run-${segment.pieces[0].pos}`} className="co-run">
          {segment.pieces.map((piece) => (
            <span key={piece.pos} className={cellClass(piece.fresh)}>
              {piece.text}
            </span>
          ))}
        </span>
      );
  }
}
