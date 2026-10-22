"use client";

import Link from "next/link";
import { useMemo } from "react";
import type { SampleBundle } from "@/lib/api/client";
import { forwardNumber, lastFwd, revealIndex, tickHeights } from "@/lib/trace/canvas";
import { describeRegime, thresholdOf } from "@/lib/trace/planner";
import { renderSegments } from "@/lib/trace/segments";
import { DecisionPanel } from "./DecisionPanel";
import { PromptStrip } from "./PromptStrip";
import { Timeline } from "./Timeline";
import { TokenCanvas } from "./TokenCanvas";
import { usePlayback } from "./usePlayback";

type Props = {
  bundle: SampleBundle;
  /** The comparator link for this run's group, or null when the group has fewer than two or more
   * than four runs. */
  compareHref: string | null;
};

/** One sample of one run: the prompt, the canvas at the chosen forward, the timeline and the
 * decision panel. The canvas is the hero; numbers and reasons stay visible next to it. The page
 * checks the steps (revealIndex) before rendering this, so the memo below cannot throw. */
export function RunViewer({ bundle, compareHref }: Props) {
  const { manifest, result, steps } = bundle;
  const last = lastFwd(steps);
  const { fwd, animate, seek, playing, togglePlay } = usePlayback(last);

  const reveals = useMemo(() => revealIndex(steps), [steps]);
  const ticks = useMemo(() => tickHeights(steps, last), [steps, last]);
  const idDisplay = useMemo(() => result.id_display ?? {}, [result]);
  const segments = useMemo(
    () =>
      renderSegments({
        tokens: result.tokens,
        reveals,
        fwd,
        outputText: result.output_text,
        idDisplay,
        stopIds: manifest.model.stop_ids,
      }),
    [result, reveals, fwd, idDisplay, manifest.model.stop_ids],
  );
  const step = steps.find((candidate) => candidate.fwd === fwd);

  return (
    <section className="viewer" aria-label="Visor de corrida">
      <header className="viewer-head">
        <div className="viewer-id">
          <h1 className="viewer-title">{manifest.planner.name}</h1>
          <div className="chips">
            <span className="chip">{manifest.model.key}</span>
            <span className="chip">{describeRegime(manifest.regime)}</span>
            <span className="chip chip-mono">{manifest.run_id}</span>
          </div>
        </div>
        <div className="viewer-actions">
          {compareHref !== null ? (
            <Link className="pill" href={compareHref}>
              Comparar
            </Link>
          ) : null}
          <a
            className="pill"
            href={`/api/runs/${encodeURIComponent(manifest.run_id)}`}
            target="_blank"
            rel="noopener"
          >
            Manifiesto
          </a>
        </div>
      </header>
      <PromptStrip prompt={bundle.prompt} />
      <TokenCanvas
        segments={segments}
        animate={animate}
        label={`Respuesta en el forward ${forwardNumber(fwd)}`}
      />
      <Timeline
        fwd={fwd}
        last={last}
        ticks={ticks}
        playing={playing}
        onSeek={seek}
        onPlayToggle={togglePlay}
      />
      {step ? (
        <DecisionPanel
          step={step}
          threshold={thresholdOf(manifest.planner.count.params)}
          idDisplay={idDisplay}
          animate={animate && !playing}
        />
      ) : (
        <p className="empty">No hay registro de este forward.</p>
      )}
    </section>
  );
}
