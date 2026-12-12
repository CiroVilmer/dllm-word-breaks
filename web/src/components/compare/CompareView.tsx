"use client";

import type { CSSProperties } from "react";
import { useMemo, useRef } from "react";
import { TopBar } from "@/components/shell/TopBar";
import type { CompareRow, SampleBundle } from "@/lib/api/client";
import { batchAxisNote, differingLabel } from "@/lib/compare/metrics";
import { clampFwd, forwardNumber, lastFwd, revealIndex, tickHeights } from "@/lib/trace/canvas";
import { describeRegime, runLabelParts } from "@/lib/trace/planner";
import { renderSegments } from "@/lib/trace/segments";
import { Timeline } from "@/components/viewer/Timeline";
import { TokenCanvas } from "@/components/viewer/TokenCanvas";
import { usePlayback } from "@/components/viewer/usePlayback";
import { EndMarkers, type EndMarker } from "./EndMarkers";
import { TelemetryTable } from "./TelemetryTable";

export type CompareEntry = { row: CompareRow; bundle: SampleBundle };
type Props = { entries: CompareEntry[]; differing: string[]; prompt: string };

/** The runs side by side on one forward index. Each run is clamped to its own last forward, so a
 * shorter run stops at its end (with a badge and a mark on the timeline) while the others keep
 * playing. The page checks every run's steps (revealIndex) before rendering this. */
export function CompareView({ entries, differing, prompt }: Props) {
  const ends = entries.map((entry) => lastFwd(entry.bundle.steps));
  const last = Math.max(0, ...ends);
  const { fwd, animate, seek, playing, togglePlay } = usePlayback(last);
  const timelineRef = useRef<HTMLDivElement>(null);
  const longest = entries[ends.indexOf(last)] ?? entries[0];
  const ticks = useMemo(() => tickHeights(longest.bundle.steps, last), [longest, last]);
  const rows = entries.map((entry) => entry.row);
  const parts = runLabelParts(rows);
  const axisNote = batchAxisNote(rows);
  const markers: EndMarker[] = ends.flatMap((end, color) => (end < last ? [{ end, color }] : []));

  return (
    <section className="compare" aria-label="Comparación de corridas">
      <TopBar
        back={{ href: "/", label: "Corridas" }}
        crumbs={[{ label: "Comparar" }, { label: `${entries.length} corridas` }]}
      />
      <header className="viewer-head">
        <h1 className="page-title">Comparación</h1>
        <p className="compare-prompt">{prompt}</p>
        <p className="chip">
          {differing.length > 0
            ? `Difiere: ${differing.map(differingLabel).join(", ")}`
            : "Misma configuración"}
        </p>
      </header>
      <div className="compare-canvases">
        {entries.map((entry, index) => (
          <CompareCanvas
            key={entry.row.run_id}
            entry={entry}
            label={parts[index].label}
            model={parts[index].model}
            fwd={clampFwd(fwd, ends[index])}
            end={ends[index]}
            hasEnded={fwd > ends[index]}
            animate={animate && fwd <= ends[index]}
            color={index}
          />
        ))}
      </div>
      <div className="compare-timeline" ref={timelineRef}>
        <Timeline
          fwd={fwd}
          last={last}
          ticks={ticks}
          playing={playing}
          onSeek={seek}
          onPlayToggle={togglePlay}
        />
        <EndMarkers containerRef={timelineRef} last={last} markers={markers} />
      </div>
      {axisNote ? <p className="compare-axis-note">{axisNote}</p> : null}
      <TelemetryTable rows={rows} />
    </section>
  );
}

type CanvasProps = {
  entry: CompareEntry;
  label: string;
  /** Model key on its own line, set when the compared runs use different models. */
  model: string | null;
  fwd: number;
  end: number;
  hasEnded: boolean;
  animate: boolean;
  color: number;
};

function CompareCanvas({ entry, label, model, fwd, end, hasEnded, animate, color }: CanvasProps) {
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
        stopIds: bundle.manifest.model.stop_ids,
      }),
    [bundle, reveals, fwd, idDisplay],
  );
  const style = { "--run-color": `var(--run-${color})` } as CSSProperties;
  const title = `${label} · ${describeRegime(row.regime)}`;
  return (
    <div className="compare-run" style={style}>
      <div className="compare-run-head">
        <div className="compare-run-id">
          {model ? <p className="compare-run-model">{model}</p> : null}
          <p className="compare-run-title" title={title}>
            <span className="swatch" aria-hidden="true" />
            <span className="compare-run-name">{title}</span>
          </p>
        </div>
        {hasEnded ? <span className="end-badge">terminó en forward {forwardNumber(end)}</span> : null}
      </div>
      <TokenCanvas
        segments={segments}
        animate={animate}
        compact
        label={`${model ? `${model} · ` : ""}${label} en el forward ${forwardNumber(fwd)}`}
      />
    </div>
  );
}
