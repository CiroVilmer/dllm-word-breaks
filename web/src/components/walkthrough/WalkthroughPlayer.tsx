"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { TokenCanvas } from "@/components/viewer/TokenCanvas";
import c from "@/components/chat/Conversation.module.css";
import {
  IconArrowLeft,
  IconArrowRight,
  IconPause,
  IconPlay,
  IconRestart,
} from "@/components/shell/icons";
import { isEditable } from "@/components/viewer/isEditable";
import {
  apiForBrowser,
  type NodeId,
  type Scenario,
  type ScenarioId,
  type Walkthrough,
} from "@/lib/api/client";
import {
  initialLive,
  liveReduce,
  liveSegments,
  type LiveEvent,
  type LiveState,
} from "@/lib/chat/live";
import {
  SPEEDS,
  activeGraph,
  generationId,
  initialState,
  jumpTo,
  needsFetch,
  next,
  prev,
  stepDelayMs,
  usedNodes,
  type Fetched,
  type PlayerState,
} from "@/lib/walkthrough/player";
import { revealPlan } from "@/lib/walkthrough/reveal";
import { ChatColumn, useReducedMotion } from "./ChatColumn";
import { ConceptGrid } from "./ConceptGrid";
import { SystemDiagram } from "./SystemDiagram";
import s from "./Walkthrough.module.css";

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

/** Pace of the reveal: ms per forward pass at 1x, and the cap for a whole generation at 1x. */
const REVEAL_STEP_MS = 60;
const REVEAL_MAX_MS = 8000;
/** A bundle that has not arrived by then counts as failed: the step shows its recorded text. */
const FETCH_TIMEOUT_MS = 5000;
/** Stand mode: how long the controls stay visible without pointer movement. */
const IDLE_MS = 5000;
/** A failed bundle is fetched again when its step comes back after this long. */
const RETRY_MS = 30000;
/** Stand mode: a visitor's pause ends after this long without pointer or key input. */
const RESUME_MS = 60000;

const failed = (): Fetched => ({ failedAt: Date.now() });

type Shown = { key: string; state: LiveState; forward: number; tokens: number };

/** The reveal after its first `upTo` events. */
function foldReveal(events: LiveEvent[], upTo: number, key: string): Shown {
  let state = initialLive();
  let forward = 0;
  let tokens = 0;
  for (const ev of events.slice(0, upTo)) {
    state = liveReduce(state, ev);
    if (ev.type === "step") {
      forward = ev.step + 1;
      tokens = ev.positions.length;
    }
  }
  return { key, state, forward, tokens };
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
    ...initialState(w, {
      stand,
      scenario: initial?.scenario,
      step: initial?.step,
    }),
    playing: stand,
  }));
  const reduced = useReducedMotion();
  // Counts auto-advances so the timer below re-arms even when `next` returns an equal state
  // (stand mode, a one-step scenario wraps onto itself).
  const [advances, setAdvances] = useState(0);
  // Stand mode: the controls fade out after IDLE_MS without pointer movement while playing.
  const [idle, setIdle] = useState(false);

  const scenario = w.scenarios.find((x) => x.id === state.scenario) ?? w.scenarios[0];
  const steps = useMemo(() => scenario?.steps ?? [], [scenario]);
  const step = steps[state.step] ?? null;
  const len = steps.length;
  const atEnd = len > 0 && state.step >= len - 1;
  const edges = useMemo(() => allEdges(w), [w]);
  const used = useMemo(() => (scenario ? usedNodes(scenario) : []), [scenario]);
  const names = useMemo(() => new Map(w.concepts.map((x) => [x.id, x.name_es])), [w]);

  // Bundles of the generation steps (the current one and the next one, prefetched), keyed by
  // "scenario/request id". Fetched from the browser; a failure or a timeout is stored with its
  // time and fetched again once it is older than RETRY_MS (when the step comes back).
  const [bundles, setBundles] = useState<Record<string, Fetched>>({});
  const rid = generationId(step);
  const nextRid = useMemo(() => {
    for (let i = state.step + 1; i < steps.length; i++) {
      const id = generationId(steps[i]);
      if (id) return id;
    }
    return null;
  }, [steps, state.step]);
  const scenarioId = scenario?.id;
  const wanted = reduced ? [] : [rid, nextRid];
  const wantKey = `${scenarioId}|${wanted.join("|")}`;
  useEffect(() => {
    if (!scenarioId || reduced) return;
    let cancelled = false;
    const timers: ReturnType<typeof setTimeout>[] = [];
    for (const id of [rid, nextRid]) {
      if (!id) continue;
      const key = `${scenarioId}/${id}`;
      const before = bundles[key];
      if (!needsFetch(before, Date.now(), RETRY_MS)) continue;
      // Stores the outcome unless a newer one is already there (a late success still replaces
      // the timeout's failure).
      const put = (v: Fetched) => {
        if (cancelled) return;
        setBundles((b) => {
          const cur = b[key];
          const replaceable =
            cur === undefined || cur === before || ("failedAt" in cur && !("failedAt" in v));
          return replaceable ? { ...b, [key]: v } : b;
        });
      };
      timers.push(setTimeout(() => put(failed()), FETCH_TIMEOUT_MS));
      apiForBrowser()
        .getWalkthroughBundle(scenarioId, id)
        .then(put, () => put(failed()));
    }
    return () => {
      cancelled = true;
      timers.forEach(clearTimeout);
    };
    // `bundles` is read only to skip what is already stored; `wantKey` stands for rid/nextRid.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [wantKey, scenarioId, reduced]);

  const fetched = rid && scenarioId ? bundles[`${scenarioId}/${rid}`] : undefined;
  const loading = rid !== null && !reduced && fetched === undefined;
  const plan = useMemo(
    () =>
      fetched && !("failedAt" in fetched)
        ? revealPlan(fetched, { stepMs: REVEAL_STEP_MS, maxMs: REVEAL_MAX_MS })
        : null,
    [fetched],
  );
  const stepKey = `${scenarioId}:${state.step}`;

  // The reveal: one event per tick while playing; paused (or stepped by hand) it shows the
  // finished reply. Timers are cleared on pause, step change and unmount.
  const [live, setLive] = useState<Shown | null>(null);
  const finished = useMemo(
    () => (plan ? foldReveal(plan.events, plan.events.length, stepKey) : null),
    [plan, stepKey],
  );
  useEffect(() => {
    if (!plan || plan.events.length === 0 || reduced || !state.playing) return;
    let index = 0;
    let acc = foldReveal(plan.events, 0, stepKey);
    const timer = setInterval(() => {
      const ev = plan.events[index++];
      if (ev === undefined) {
        clearInterval(timer);
        return;
      }
      acc = { ...acc, state: liveReduce(acc.state, ev) };
      if (ev.type === "step") acc = { ...acc, forward: ev.step + 1, tokens: ev.positions.length };
      setLive(acc);
    }, plan.tickMs / state.speed);
    return () => clearInterval(timer);
  }, [plan, stepKey, state.playing, state.speed, reduced]);
  const shown: Shown | null = state.playing
    ? live && live.key === stepKey
      ? live
      : null
    : finished;

  // Auto-advance: one timer per shown step; the delay grows with the step's text or reveal.
  // While a generation's bundle is still loading the step waits (a failure frees it).
  useEffect(() => {
    if (!state.playing || !step || loading) return;
    const revealMs = plan ? plan.totalMs : 0;
    const delay = stepDelayMs(step, { speed: state.speed, revealMs, reduced });
    const timer = setTimeout(() => {
      setState((st) => next(st, w));
      setAdvances((n) => n + 1);
    }, delay);
    return () => clearTimeout(timer);
  }, [state.playing, state.speed, step, reduced, w, plan, loading, advances]);

  const hideControls = stand && state.playing;
  useEffect(() => {
    if (!hideControls) return;
    let timer = setTimeout(() => setIdle(true), IDLE_MS);
    const wake = () => {
      setIdle(false);
      clearTimeout(timer);
      timer = setTimeout(() => setIdle(true), IDLE_MS);
    };
    window.addEventListener("pointermove", wake);
    window.addEventListener("pointerdown", wake);
    window.addEventListener("keydown", wake);
    return () => {
      clearTimeout(timer);
      setIdle(false);
      window.removeEventListener("pointermove", wake);
      window.removeEventListener("pointerdown", wake);
      window.removeEventListener("keydown", wake);
    };
  }, [hideControls]);

  // Stand mode: a visitor's click pauses the loop; after RESUME_MS without pointer or key input
  // it plays again (the "Reanudar recorrido automático" button resumes it at once).
  const paused = stand && !state.playing;
  useEffect(() => {
    if (!paused) return;
    const resume = () =>
      setState((st) => {
        if (st.playing) return st;
        const n = w.scenarios.find((x) => x.id === st.scenario)?.steps.length ?? 0;
        if (n === 0) return st;
        if (st.step >= n - 1) return { ...next(st, w), playing: true };
        return { ...st, playing: true };
      });
    let timer = setTimeout(resume, RESUME_MS);
    const wake = () => {
      clearTimeout(timer);
      timer = setTimeout(resume, RESUME_MS);
    };
    window.addEventListener("pointermove", wake);
    window.addEventListener("pointerdown", wake);
    window.addEventListener("keydown", wake);
    return () => {
      clearTimeout(timer);
      window.removeEventListener("pointermove", wake);
      window.removeEventListener("pointerdown", wake);
      window.removeEventListener("keydown", wake);
    };
  }, [paused, w]);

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
      else if (
        e.key === " " &&
        !(e.target instanceof HTMLButtonElement || e.target instanceof HTMLAnchorElement)
      ) {
        e.preventDefault();
        toggle();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [goPrev, goNext, toggle]);

  const choose = (id: ScenarioId) =>
    setState((st) => ({ ...jumpTo(st, id, 0, w), playing: false }));
  const jump = (i: number) =>
    setState((st) => ({ ...jumpTo(st, st.scenario, i, w), playing: false }));
  // From a concept card: pause on that step and bring the player into view.
  const playerRef = useRef<HTMLDivElement>(null);
  const jumpFromConcept = (id: ScenarioId, i: number) => {
    setState((st) => ({ ...jumpTo(st, id, i, w), playing: false }));
    playerRef.current?.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "start" });
  };

  if (!scenario) return null;
  const playable = len > 0 && !scenario.missing;

  return (
    <div
      className={s.player}
      ref={playerRef}
      // Stand mode: any click inside the player, controls included, stops the loop (state at click
      // time decides, so the play and resume buttons still start it again).
      onClick={() => {
        if (stand && state.playing) setState((st) => ({ ...st, playing: false }));
      }}
    >
      {stand && !state.playing ? (
        <button
          type="button"
          className={`${c.secondary} ${s.resume}`}
          onClick={toggle}
        >
          <IconPlay />
          Reanudar recorrido automático
        </button>
      ) : null}
      <div className={s.pills} role="group" aria-label="Escenarios">
        {w.scenarios.map((sc) => (
          <button
            key={sc.id}
            type="button"
            className={s.pill}
            aria-pressed={sc.id === scenario.id}
            onClick={() => choose(sc.id)}
          >
            {sc.pill_es}
            {sc.steps.length === 0 ? <span className={s.pillTag}>sin grabar</span> : null}
          </button>
        ))}
      </div>

      {!playable ? (
        <div className={s.missing}>
          <p className={s.missingTitle}>{scenario.title_es}</p>
          {scenario.blurb_es ? <p className={s.blurb}>{scenario.blurb_es}</p> : null}
          <p className={s.missingText}>
            {scenario.missing ?? "Este escenario no tiene pasos grabados."}
          </p>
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
              <ChatColumn
                scenario={scenario}
                upTo={state.step}
                reveal={
                  plan && !reduced ? (
                    <div className={s.reveal}>
                      <p
                        className={s.revealMeta}
                        // Announced only when paused: while playing it changes every forward pass.
                        role={state.playing ? undefined : "status"}
                      >
                        {shown && shown.forward > 0
                          ? `forward pass ${shown.forward} · ${shown.tokens} tokens en este paso`
                          : "forward pass 0"}
                      </p>
                      <TokenCanvas
                        segments={shown ? liveSegments(shown.state) : []}
                        animate
                        label="Respuesta revelándose paso a paso"
                      />
                    </div>
                  ) : undefined
                }
              />
            </section>
          </div>

          <div className={s.bar} data-idle={hideControls && idle ? "true" : undefined}>
            <div className={s.barRow} role="group" aria-label="Controles del recorrido">
              <button
                type="button"
                className={c.secondary}
                onClick={goPrev}
                disabled={state.step === 0}
              >
                <IconArrowLeft />
                Anterior
              </button>
              <button type="button" className={c.primary} onClick={toggle}>
                {state.playing ? <IconPause /> : atEnd ? <IconRestart /> : <IconPlay />}
                {state.playing ? "Pausa" : atEnd ? "Ver de nuevo" : "Reproducir"}
              </button>
              <button
                type="button"
                className={c.secondary}
                onClick={goNext}
                disabled={atEnd && !state.stand}
              >
                Siguiente
                <IconArrowRight />
              </button>
              <span className={s.counter} role={state.playing ? undefined : "status"}>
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
            <section
              className={s.detail}
              data-ok={step.ok ? undefined : "false"}
              aria-label="Paso actual"
            >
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

      <ConceptGrid
        concepts={w.concepts}
        scenarios={w.scenarios}
        onJump={jumpFromConcept}
        active={playable && step ? step.concepts : []}
      />
    </div>
  );
}
