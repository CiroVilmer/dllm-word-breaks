"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useState } from "react";
import c from "@/components/chat/Conversation.module.css";
import { IconArrowLeft, IconArrowRight, IconPause, IconPlay, IconRestart } from "@/components/shell/icons";
import { isEditable } from "@/components/viewer/isEditable";
import type { NodeId, Scenario, ScenarioId, Walkthrough } from "@/lib/api/client";
import {
  SPEEDS,
  activeGraph,
  initialState,
  jumpTo,
  next,
  prev,
  stepDelayMs,
  usedNodes,
  type PlayerState,
} from "@/lib/walkthrough/player";
import { ChatColumn, useReducedMotion } from "./ChatColumn";
import { SystemDiagram } from "./SystemDiagram";
import s from "./Walkthrough.module.css";

/** Pill labels of the three scenarios (fixed copy of the page). */
const PILL: Record<ScenarioId, string> = {
  agent: "Agente con aprobación",
  personas: "Chat con personas",
  mcp: "Claude por MCP",
};

const MONTHS = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"];

/** "4 dic 2026, 19:10 UTC": formatted in UTC so the server and the browser print the same. */
function formatRecorded(iso: string | null): string | null {
  if (!iso) return null;
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const hh = String(d.getUTCHours()).padStart(2, "0");
  const mm = String(d.getUTCMinutes()).padStart(2, "0");
  return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}, ${hh}:${mm} UTC`;
}

/** Every edge some scenario's steps travel (so the diagram draws only real paths). */
function allEdges(w: Walkthrough): [NodeId, NodeId][] {
  const out: [NodeId, NodeId][] = [];
  for (const sc of w.scenarios) {
    for (const step of sc.steps) {
      const e = activeGraph(step).edge;
      if (e) out.push(e);
    }
  }
  return out;
}

function SourceLine({ scenario }: { scenario: Scenario }) {
  const src = scenario.source;
  const when = formatRecorded(src.recorded_at);
  return (
    <div className={s.source}>
      <p className={s.blurb}>{scenario.blurb_es}</p>
      <p className={s.sourceLine}>
        <span>Sesión grabada{when ? ` el ${when}` : ""}</span>
        {src.models.length > 0 ? (
          <>
            <span aria-hidden="true"> · </span>
            <span className={s.models}>{src.models.join(" + ")}</span>
          </>
        ) : null}
        {src.href ? (
          <>
            <span aria-hidden="true"> · </span>
            <Link href={src.href} prefetch={false} className={s.sourceLink}>
              Ver sesión completa →
            </Link>
          </>
        ) : null}
      </p>
      {src.note_es ? (
        <p className={s.note} role="note">
          <span className={s.noteLabel}>Nota:</span>
          {src.note_es}
        </p>
      ) : null}
    </div>
  );
}

type Props = {
  walkthrough: Walkthrough;
  /** Booth mode (`?auto=1`): starts playing and loops over the stand scenarios. */
  stand: boolean;
  initial?: { scenario?: ScenarioId; step?: number };
};

/** The interactive walkthrough: scenario pills, the system diagram next to the recorded chat,
 * the playback controls and the current step with its concepts. The state rules live in
 * `lib/walkthrough/player.ts`; this component only wires them to time, keys and clicks. */
export function WalkthroughPlayer({ walkthrough: w, stand, initial }: Props) {
  const [state, setState] = useState<PlayerState>(() => ({
    ...initialState(w, { stand, scenario: initial?.scenario, step: initial?.step }),
    playing: stand,
  }));
  const reduced = useReducedMotion();

  const scenario = w.scenarios.find((x) => x.id === state.scenario) ?? w.scenarios[0];
  const steps = scenario?.steps ?? [];
  const step = steps[state.step] ?? null;
  const len = steps.length;
  const atEnd = len > 0 && state.step >= len - 1;
  const edges = useMemo(() => allEdges(w), [w]);
  const used = useMemo(() => (scenario ? usedNodes(scenario) : []), [scenario]);
  const names = useMemo(() => new Map(w.concepts.map((x) => [x.id, x.name_es])), [w]);

  // Auto-advance: one timer per shown step; the delay grows with the step's text.
  useEffect(() => {
    if (!state.playing || !step) return;
    const delay = stepDelayMs(step, { speed: state.speed, revealMs: 0, reduced });
    const timer = setTimeout(() => setState((st) => next(st, w)), delay);
    return () => clearTimeout(timer);
  }, [state.playing, state.speed, step, reduced, w]);

  const goPrev = useCallback(() => setState((st) => ({ ...prev(st, w), playing: false })), [w]);
  const goNext = useCallback(() => setState((st) => ({ ...next(st, w), playing: false })), [w]);
  const toggle = useCallback(() => {
    setState((st) => {
      if (st.playing) return { ...st, playing: false };
      const n = w.scenarios.find((x) => x.id === st.scenario)?.steps.length ?? 0;
      if (n === 0) return st;
      // At the last step, play means "see it again".
      if (st.step >= n - 1) return { ...jumpTo(st, st.scenario, 0, w), playing: true };
      return { ...st, playing: true };
    });
  }, [w]);

  // Keys: ← / → move one step, space plays or pauses (not while typing or on a focused button).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey || isEditable(e.target)) return;
      if (e.key === "ArrowLeft") goPrev();
      else if (e.key === "ArrowRight") goNext();
      else if (e.key === " " && !(e.target instanceof HTMLButtonElement || e.target instanceof HTMLAnchorElement)) {
        e.preventDefault();
        toggle();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [goPrev, goNext, toggle]);

  const choose = (id: ScenarioId) => setState((st) => ({ ...jumpTo(st, id, 0, w), playing: false }));
  const jump = (i: number) => setState((st) => ({ ...jumpTo(st, st.scenario, i, w), playing: false }));

  if (!scenario) return null;
  const playable = len > 0 && !scenario.missing;

  return (
    <div className={s.player}>
      <div className={s.pills} role="group" aria-label="Escenarios">
        {w.scenarios.map((sc) => (
          <button
            key={sc.id}
            type="button"
            className={s.pill}
            aria-pressed={sc.id === scenario.id}
            onClick={() => choose(sc.id)}
          >
            {PILL[sc.id]}
            {sc.steps.length === 0 ? <span className={s.pillTag}>sin grabar</span> : null}
          </button>
        ))}
      </div>

      {!playable ? (
        <div className={s.missing}>
          <p className={s.missingTitle}>{scenario.title_es}</p>
          {scenario.blurb_es ? <p className={s.blurb}>{scenario.blurb_es}</p> : null}
          <p className={s.missingText}>{scenario.missing ?? "Este escenario no tiene pasos grabados."}</p>
        </div>
      ) : (
        <>
          <SourceLine scenario={scenario} />

          <div className={s.stage}>
            <section className={s.diagramCard} aria-label="Diagrama del sistema">
              <SystemDiagram
                used={used}
                active={step ? activeGraph(step) : { nodes: [], edge: null }}
                batch={step?.batch ?? null}
                edges={edges}
              />
              <p className={s.legend}>
                <span>
                  <span className={s.swatch} data-tone="active" aria-hidden="true" />
                  paso actual
                </span>
                <span>
                  <span className={s.swatch} data-tone="dim" aria-hidden="true" />
                  no participa en este escenario
                </span>
              </p>
            </section>
            <section className={s.chatCard} aria-label="Conversación">
              <ChatColumn scenario={scenario} upTo={state.step} />
            </section>
          </div>

          <div className={s.bar}>
            <div className={s.barRow} role="group" aria-label="Controles del recorrido">
              <button type="button" className={c.secondary} onClick={goPrev} disabled={state.step === 0}>
                <IconArrowLeft />
                Anterior
              </button>
              <button type="button" className={c.primary} onClick={toggle}>
                {state.playing ? <IconPause /> : atEnd ? <IconRestart /> : <IconPlay />}
                {state.playing ? "Pausa" : atEnd ? "Ver de nuevo" : "Reproducir"}
              </button>
              <button type="button" className={c.secondary} onClick={goNext} disabled={atEnd && !state.stand}>
                Siguiente
                <IconArrowRight />
              </button>
              <span className={s.counter} role="status">
                Paso {state.step + 1} de {len}
              </span>
              <div className={c.speed} role="group" aria-label="Velocidad">
                <span className={c.speedLabel} aria-hidden="true">
                  Velocidad
                </span>
                {SPEEDS.map((v) => (
                  <button
                    key={v}
                    type="button"
                    className={c.speedOption}
                    aria-pressed={state.speed === v}
                    aria-label={`Velocidad ${String(v).replace(".", ",")}×`}
                    onClick={() => setState((st) => ({ ...st, speed: v }))}
                  >
                    {String(v).replace(".", ",")}×
                  </button>
                ))}
              </div>
            </div>
            <ol className={s.strip} aria-label="Pasos">
              {steps.map((st, i) => (
                <li key={st.index} className={s.stripItem}>
                  <button
                    type="button"
                    className={s.stripStep}
                    data-state={i === state.step ? "current" : i < state.step ? "past" : "future"}
                    data-ok={st.ok ? undefined : "false"}
                    aria-current={i === state.step ? "step" : undefined}
                    aria-label={`Paso ${i + 1}: ${st.label_es}${st.ok ? "" : " (error)"}`}
                    title={`${i + 1}. ${st.label_es}${st.count > 1 ? ` ×${st.count}` : ""}`}
                    onClick={() => jump(i)}
                  >
                    <span className={s.stripBar} />
                  </button>
                </li>
              ))}
            </ol>
          </div>

          {step ? (
            <section className={s.detail} data-ok={step.ok ? undefined : "false"} aria-label="Paso actual">
              <p className={s.detailEyebrow}>
                Paso {state.step + 1} de {len}
                {!step.ok ? <span className={s.errorTag}>error</span> : null}
              </p>
              <h2 className={s.detailTitle}>
                {step.label_es}
                {step.count > 1 ? <span className={s.count}>×{step.count}</span> : null}
              </h2>
              {step.text ? <p className={s.detailText}>{step.text}</p> : null}
              {step.concepts.length > 0 ? (
                <ul className={s.chips} aria-label="Conceptos de este paso">
                  {step.concepts.map((id) => (
                    <li key={id} className={s.chip}>
                      {names.get(id) ?? id}
                    </li>
                  ))}
                </ul>
              ) : null}
            </section>
          ) : null}
        </>
      )}
    </div>
  );
}
