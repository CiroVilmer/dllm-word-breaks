"use client";

import { motion, useReducedMotion } from "motion/react";
import { useState } from "react";
import type { StepRow } from "@/lib/api/client";
import { formatPercent, showWhitespace } from "@/lib/format";
import { candidateRows, chosenReasons, topChoices } from "@/lib/trace/decision";

type Props = {
  step: StepRow;
  threshold: number | null;
  idDisplay: Readonly<Record<string, string>>;
  /** False while scrubbing: the panel swaps without motion. */
  animate: boolean;
};

const EASE_OUT = [0.23, 1, 0.32, 1] as const;

/** The display text of an id, or its number when the trace has no text for it. */
function tokenLabel(text: string | undefined, id: number): string {
  return text ? showWhitespace(text) : `id ${id}`;
}

/** What the planner saw at one forward: candidates with their confidence (and the threshold),
 * the top-5 of the selected candidate, and the reason each token was revealed. Remounted per
 * forward by the caller (key), so the selection resets when the forward changes. */
export function DecisionPanel({ step, threshold, idDisplay, animate }: Props) {
  const reduceMotion = useReducedMotion();
  const rows = candidateRows(step);
  const [selected, setSelected] = useState(0);
  const current = rows[selected] ?? rows[0];
  const tops = current ? topChoices(step, current.index, idDisplay) : [];
  const reasons = chosenReasons(step);
  const initial = !animate ? false : reduceMotion ? { opacity: 0 } : { opacity: 0, y: 6 };

  return (
    <motion.div
      className="decision-grid"
      initial={initial}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.18, ease: EASE_OUT }}
    >
      <article className="card" aria-labelledby="card-candidates">
        <h3 id="card-candidates" className="card-title">
          Candidatas · {rows.length}
        </h3>
        {rows.length === 0 ? (
          <p className="empty">Este forward no tuvo candidatas.</p>
        ) : (
          <ul className="cand-list">
            {rows.map((row, position) => (
              <li key={row.pos}>
                <button
                  type="button"
                  className={row.chosen ? "cand-button cand-chosen" : "cand-button"}
                  aria-pressed={position === selected}
                  onClick={() => setSelected(position)}
                >
                  <span className="cand-text">
                    {tokenLabel(idDisplay[String(row.topId)], row.topId)}
                  </span>
                  <span className="num">pos {row.pos}</span>
                  <span className="num">{formatPercent(row.conf)}</span>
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
        <h3 id="card-top" className="card-title">
          Top-5{current ? ` · pos ${current.pos}` : ""}
        </h3>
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
        <h3 id="card-why" className="card-title">
          Motivo
        </h3>
        {reasons.length === 0 ? (
          <p className="empty">Ningún reveal en este forward.</p>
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
    </motion.div>
  );
}
