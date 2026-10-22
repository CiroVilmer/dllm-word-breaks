"use client";

import { useMemo } from "react";
import type { SampleBundle } from "@/lib/api/client";
import { lastFwd, normalizedHeights, revealIndex } from "@/lib/trace/canvas";
import { describeRegime, thresholdOf } from "@/lib/trace/planner";
import { renderSegments } from "@/lib/trace/segments";
import { DecisionPanel } from "./DecisionPanel";
import { PromptStrip } from "./PromptStrip";
import { Timeline } from "./Timeline";
import { TokenCanvas } from "./TokenCanvas";
import { usePlayback } from "./usePlayback";

/** One sample of one run: the prompt, the canvas at the chosen forward, the timeline and the
 * decision panel. The canvas is the hero; numbers and reasons stay visible next to it. The page
 * checks the steps (revealIndex) before rendering this, so the memo below cannot throw. */
export function RunViewer({ bundle }: { bundle: SampleBundle }) {
  const { manifest, result, steps } = bundle;
  const last = lastFwd(steps);
  const { fwd, animate, seek, playing, togglePlay } = usePlayback(last);

  const reveals = useMemo(() => revealIndex(steps), [steps]);
  const ticks = useMemo(() => normalizedHeights(steps.map((s) => s.chosen.length)), [steps]);
  const idDisplay = useMemo(() => result.id_display ?? {}, [result]);
  const segments = useMemo(
    () =>
      renderSegments({
        tokens: result.tokens,
        reveals,
        fwd,
        outputText: result.output_text,
        idDisplay,
      }),
    [result, reveals, fwd, idDisplay],
  );
  const step = steps.find((candidate) => candidate.fwd === fwd);

  return (
    <section className="viewer" aria-label="Visor de corrida">
      <header className="viewer-head">
        <div className="chips">
          <span className="chip">{manifest.model.key}</span>
          <span className="chip">{manifest.planner.name}</span>
          <span className="chip">{describeRegime(manifest.regime)}</span>
          <span className="chip chip-mono">{manifest.run_id}</span>
        </div>
        <a className="pill" href={`/api/runs/${encodeURIComponent(manifest.run_id)}`}>
          Manifiesto
        </a>
      </header>
      <PromptStrip prompt={bundle.prompt} />
      <TokenCanvas
        segments={segments}
        animate={animate}
        label={`Respuesta en el forward ${fwd}`}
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
          key={fwd}
          step={step}
          threshold={thresholdOf(manifest.planner.count.params)}
          idDisplay={idDisplay}
          animate={animate}
        />
      ) : (
        <p className="empty">No hay registro de este forward.</p>
      )}
    </section>
  );
}
