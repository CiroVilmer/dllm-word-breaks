"use client";

import { useAnimate, useReducedMotion } from "motion/react";
import { useEffect, useRef, useState } from "react";
import type { StepRow } from "@/lib/api/client";
import { formatDecimal, formatPercent, showWhitespace } from "@/lib/format";
import {
  candidateRows,
  chosenReasons,
  emptyStepText,
  ranksByScore,
  thresholdLabel,
  topChoices,
} from "@/lib/trace/decision";

type Props = {
  step: StepRow;
  threshold: number | null;
  idDisplay: Readonly<Record<string, string>>;
  /** False while scrubbing or playing: the panel swaps without motion. */
  animate: boolean;
};

const EASE_OUT = [0.23, 1, 0.32, 1] as const;
const SWAP_SECONDS = 0.18;

/** The display text of an id, or its number when the trace has no text for it. */
function tokenLabel(text: string | undefined, id: number): string {
  return text ? showWhitespace(text) : `id ${id}`;
}

/** What the planner saw at one forward: candidates with their confidence (and the threshold),
 * the top-5 of the selected candidate, and the reason each token was revealed. The panel is not
 * remounted per forward (that would drop keyboard focus): the selection resets while rendering
 * when the forward changes, and the swap animation runs from an effect. */
export function DecisionPanel({ step, threshold, idDisplay, animate }: Props) {
  const reduceMotion = useReducedMotion();
  const [scope, play] = useAnimate<HTMLDivElement>();
  const shownFwd = useRef(step.fwd);
  const [selected, setSelected] = useState(0);
  const [selectedFwd, setSelectedFwd] = useState(step.fwd);
  if (selectedFwd !== step.fwd) {
    setSelectedFwd(step.fwd);
    setSelected(0);
  }

  useEffect(() => {
    if (shownFwd.current === step.fwd) return;
    shownFwd.current = step.fwd;
    if (!animate) return;
    const keyframes = reduceMotion ? { opacity: [0, 1] } : { opacity: [0, 1], y: [6, 0] };
    play(scope.current, keyframes, { duration: SWAP_SECONDS, ease: EASE_OUT });
  }, [step.fwd, animate, reduceMotion, play, scope]);

  const rows = candidateRows(step);
  const current = rows[selected] ?? rows[0];
  const tops = current ? topChoices(step, current.index, idDisplay) : [];
  const reasons = chosenReasons(step);
  const byScore = ranksByScore(step);
  const buttonClass = byScore ? "cand-button cand-scored" : "cand-button";

  return (
    <div ref={scope} className="decision-grid">
      <article className="card" aria-labelledby="card-candidates">
        <h2 id="card-candidates" className="card-title">
          Candidatas · {rows.length}
          {threshold !== null ? ` · ${thresholdLabel(threshold)}` : ""}
          {byScore ? " · orden por puntaje" : ""}
        </h2>
        {rows.length === 0 ? (
          <p className="empty">Este forward no tuvo candidatas.</p>
        ) : (
          <ul className="cand-list">
            {rows.map((row, position) => (
              <li key={row.pos}>
                <button
                  type="button"
                  className={row.chosen ? `${buttonClass} cand-chosen` : buttonClass}
                  aria-pressed={position === selected}
                  onClick={() => setSelected(position)}
                >
                  <span className="cand-text">
                    {row.chosen ? <ChosenMark /> : null}
                    {tokenLabel(idDisplay[String(row.tokenId)], row.tokenId)}
                  </span>
                  <span className="num">pos {row.pos}</span>
                  {row.score !== null ? (
                    <>
                      <span className="num">prob. {formatPercent(row.conf)}</span>
                      <span className="num">puntaje {formatDecimal(row.score)}</span>
                    </>
                  ) : (
                    <span className="num">{formatPercent(row.conf)}</span>
                  )}
                  {row.sampled ? (
                    <span className="cand-sampled">
                      <span className="cand-sampled-tag">muestreado</span>
                      argmax{" "}
                      <span className="cand-sampled-argmax">
                        {tokenLabel(idDisplay[String(row.topId)], row.topId)}
                      </span>
                    </span>
                  ) : null}
                  <span className="cand-bar" aria-hidden="true">
                    <span className="cand-bar-fill" style={{ width: `${row.conf * 100}%` }} />
                    {threshold !== null ? (
                      <span
                        className="cand-bar-threshold"
                        style={{ left: `${threshold * 100}%` }}
                      />
                    ) : null}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        )}
      </article>

      <article className="card" aria-labelledby="card-top">
        <h2 id="card-top" className="card-title">
          Top-5{current ? ` · pos ${current.pos}` : ""}
        </h2>
        <ol className="top-list">
          {tops.map((choice, index) => (
            <li key={`${choice.id}-${index}`} className="top-row">
              <span className="token-pill" title={`id ${choice.id}`}>
                {tokenLabel(choice.text, choice.id)}
              </span>
              <span className="num">{formatPercent(choice.p)}</span>
            </li>
          ))}
        </ol>
      </article>

      <article className="card" aria-labelledby="card-why">
        <h2 id="card-why" className="card-title">
          Motivo
        </h2>
        {reasons.length === 0 ? (
          <p className="empty">{emptyStepText(step) ?? "Ningún reveal en este forward."}</p>
        ) : (
          <ul className="reason-list">
            {reasons.map((reason) => (
              <li
                key={reason.pos}
                className={reason.forced ? "reason-tag reason-forced" : "reason-tag"}
              >
                <span className="num">pos {reason.pos}</span> {reason.label}
              </li>
            ))}
          </ul>
        )}
      </article>
    </div>
  );
}

/** A check for a candidate the planner revealed at this forward (the text says it too). */
function ChosenMark() {
  return (
    <>
      <svg className="cand-check" viewBox="0 0 16 16" width="12" height="12" aria-hidden="true">
        <path
          d="M3 8.5l3.2 3.2L13 4.8"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>
      <span className="sr-only">revelada: </span>
    </>
  );
}
