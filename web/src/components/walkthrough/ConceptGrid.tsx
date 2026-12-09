"use client";

import type { ConceptStops, Scenario, ScenarioId } from "@/lib/api/client";
import s from "./Walkthrough.module.css";

type Props = {
  concepts: ConceptStops[];
  scenarios: Scenario[];
  onJump: (scenario: ScenarioId, step: number) => void;
  /** Ids of the concepts of the current step: their cards are highlighted. */
  active?: string[];
};

/** One card per concept: name, definition and a button per recorded step where it appears. */
export function ConceptGrid({ concepts, scenarios, onJump, active = [] }: Props) {
  const titles = new Map(scenarios.map((x) => [x.id, x.title_es]));
  return (
    <section className={s.concepts} aria-labelledby="concepts-title">
      <h2 id="concepts-title" className={s.conceptsTitle}>
        Conceptos
      </h2>
      <ul className={s.conceptGrid}>
        {concepts.map((cp) => (
          <li
            key={cp.id}
            className={s.conceptCard}
            data-active={active.includes(cp.id) ? "true" : undefined}
          >
            <h3 className={s.conceptName}>{cp.name_es}</h3>
            <p className={s.conceptDef}>{cp.definition_es}</p>
            {cp.stops.length === 0 ? (
              <p className={s.conceptNone}>Todavía no hay una sesión grabada que lo muestre.</p>
            ) : (
              <ul className={s.conceptStops}>
                {cp.stops.map((st) => (
                  <li key={`${st.scenario}:${st.step}`}>
                    <button
                      type="button"
                      className={s.conceptJump}
                      onClick={() => onJump(st.scenario, st.step)}
                    >
                      {titles.get(st.scenario) ?? st.scenario}, paso {st.step + 1}
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </li>
        ))}
      </ul>
    </section>
  );
}
