"use client";

import type { CSSProperties } from "react";
import { useMemo } from "react";
import type { CompareRow, SampleBundle } from "@/lib/api/client";
import { clampFwd, lastFwd, normalizedHeights, revealIndex } from "@/lib/trace/canvas";
import { describeRegime } from "@/lib/trace/planner";
import { renderSegments } from "@/lib/trace/segments";
import { Timeline } from "@/components/viewer/Timeline";
import { TokenCanvas } from "@/components/viewer/TokenCanvas";
import { usePlayback } from "@/components/viewer/usePlayback";
import { TelemetryTable } from "./TelemetryTable";

export type CompareEntry = { row: CompareRow; bundle: SampleBundle };
type Props = { entries: CompareEntry[]; differing: string[] };

/** The runs side by side on one forward index. Each run is clamped to its own last forward, so a
 * shorter run stops at its end while the others keep playing. The page checks every run's steps
 * (revealIndex) before rendering this. */
export function CompareView({ entries, differing }: Props) {
  const last = Math.max(0, ...entries.map((entry) => lastFwd(entry.bundle.steps)));
  const { fwd, animate, seek, playing, togglePlay } = usePlayback(last);
  const longest = entries.reduce((best, entry) =>
    lastFwd(entry.bundle.steps) > lastFwd(best.bundle.steps) ? entry : best,
  );
  const ticks = useMemo(
    () => normalizedHeights(longest.bundle.steps.map((step) => step.chosen.length)),
    [longest],
  );

  return (
    <section className="compare" aria-label="Comparación de corridas">
      <header className="viewer-head">
        <h1 className="page-title">Comparación</h1>
        <p className="chip">
          {differing.length > 0 ? `Difiere: ${differing.join(", ")}` : "Misma configuración"}
        </p>
      </header>
      <div className="compare-canvases">
        {entries.map((entry, index) => (
          <CompareCanvas
            key={entry.row.run_id}
            entry={entry}
            fwd={clampFwd(fwd, lastFwd(entry.bundle.steps))}
            animate={animate}
            color={index}
          />
        ))}
      </div>
      <Timeline
        fwd={fwd}
        last={last}
        ticks={ticks}
        playing={playing}
        onSeek={seek}
        onPlayToggle={togglePlay}
      />
      <TelemetryTable rows={entries.map((entry) => entry.row)} />
    </section>
  );
}

type CanvasProps = { entry: CompareEntry; fwd: number; animate: boolean; color: number };

function CompareCanvas({ entry, fwd, animate, color }: CanvasProps) {
  const { bundle, row } = entry;
  const reveals = useMemo(() => revealIndex(bundle.steps), [bundle]);
  const idDisplay = useMemo(() => bundle.result.id_display ?? {}, [bundle]);
  const segments = useMemo(
    () =>
      renderSegments({
        tokens: bundle.result.tokens,
        reveals,
        fwd,
        outputText: bundle.result.output_text,
        idDisplay,
      }),
    [bundle, reveals, fwd, idDisplay],
  );
  const style = { "--run-color": `var(--run-${color})` } as CSSProperties;
  return (
    <div className="compare-run" style={style}>
      <p className="compare-run-title">
        <span className="swatch" aria-hidden="true" />
        {row.planner_name} · {describeRegime(row.regime)}
      </p>
      <TokenCanvas
        segments={segments}
        animate={animate}
        compact
        label={`${row.planner_name} en el forward ${fwd}`}
      />
    </div>
  );
}
