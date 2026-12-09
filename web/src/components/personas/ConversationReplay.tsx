"use client";

import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Mascot } from "@/components/brand/Mascot";
import { ForwardExplainer, GenerationPanel } from "@/components/chat/GenerationPanel";
import c from "@/components/chat/Conversation.module.css";
import { IconPause, IconPersonas, IconPlay, IconRestart, IconSkipEnd } from "@/components/shell/icons";
import { TokenCanvas } from "@/components/viewer/TokenCanvas";
import type { SampleBundle } from "@/lib/api/client";
import { initialLive, liveReduce, liveSegments, replayEvents, type LiveState } from "@/lib/chat/live";
import { personaMarks, personaRanges, replyHighlight, replyMarks, type DetectorMark } from "@/lib/personas/failures";
import { HighlightLegend, HighlightedText } from "./HighlightedText";
import { truncated, type Mark, type ModelTurn, type ReplayTurn } from "@/lib/personas/replay";
import styles from "./Replay.module.css";

/** Pause after a persona message, and after a finished reply, at speed 1. */
const PERSONA_MS = 900;
const AFTER_REPLY_MS = 1200;
/** One revealing step per frame of this length, at speed 1 (the chat page uses the same). */
const STEP_MS = 60;
const SPEEDS = [0.5, 1, 2, 4, 8] as const;

type Props = {
  turns: ReplayTurn[];
  bundles: Record<string, SampleBundle | null>;
  endMark: Mark | null;
  personaLabel: string;
  /** the server's model key, shown next to each reply */
  modelLabel?: string | null;
  /** who and where (title, chips), drawn at the top of the sticky header */
  header?: ReactNode;
  /** open with every turn shown and no animation (`?vista=completa`) */
  startComplete?: boolean;
  /** failures.json of the session (`personas.py failures`), or null when it was not run */
  failures: unknown;
};

function marksOf(turn: ModelTurn, bundle: SampleBundle | null | undefined): Mark[] {
  const marks = [...turn.marks];
  if (turn.status === "ok" && bundle && truncated(bundle) && !marks.some((m) => m.kind === "limit")) {
    marks.push({ kind: "truncated", label: "Sin token de fin: el decodificador no terminó la respuesta" });
  }
  if (turn.status === "ok" && turn.requestId && bundle === null) {
    marks.push({ kind: "missing", label: "La traza no está en el chat store local: no se puede animar" });
  }
  return marks;
}

const fmt = (v: number | null | undefined, digits = 1) =>
  v === null || v === undefined ? "–" : v.toFixed(digits);

const revealingSteps = (bundle: SampleBundle) => bundle.steps.filter((s) => s.chosen.length > 0).length;

function DetectorMarks({ marks }: { marks: DetectorMark[] }) {
  if (marks.length === 0) return null;
  return (
    <ul className={styles.marks}>
      {marks.map((m, j) => (
        <li key={`${m.flag}-${j}`} className={styles.mark} data-kind="detector" title="Detector automático, sin revisión humana">
          <span className={styles.detectorTag}>detector</span> {m.label}
          {m.detail.length > 0 ? (
            <ul className={styles.detail}>
              {m.detail.slice(0, 8).map((d, k) => (
                <li key={k}>{d}</li>
              ))}
              {m.detail.length > 8 ? <li>… y {m.detail.length - 8} más</li> : null}
            </ul>
          ) : null}
        </li>
      ))}
    </ul>
  );
}

/** A whole persona conversation replayed turn by turn, laid out as a chat: each persona message
 * at the right, then the dLLM reply at the left revealed step by step from its stored trace (a
 * replay, not live decoding), with its latency, NFE, failure marks and a "how it was generated"
 * panel. The header with the playback controls stays at the top while the thread grows. */
export function ConversationReplay({
  turns,
  bundles,
  endMark,
  personaLabel,
  modelLabel = null,
  header = null,
  failures,
  startComplete = false,
}: Props) {
  const [shown, setShown] = useState(startComplete ? turns.length : 0); // turns fully shown
  const [playing, setPlaying] = useState(!startComplete);
  const [speed, setSpeed] = useState<number>(1);
  // the reveal of the reply at turn index `turn` (always `shown` while it plays)
  const [live, setLive] = useState<{ turn: number; state: LiveState } | null>(null);
  const newest = useRef<HTMLLIElement>(null);

  const finished = shown >= turns.length;
  const revealing = live !== null && live.turn === shown && !finished ? shown : null;
  const lastVisible = revealing !== null ? revealing : shown - 1;

  // The sequencer: one effect per turn. Persona turns and replies with no trace wait a beat;
  // replies with a trace replay their reveal, one step per STEP_MS / speed.
  useEffect(() => {
    if (!playing || finished) return;
    const turn = turns[shown];
    const bundle = turn.role === "model" && turn.requestId ? bundles[turn.requestId] : null;
    if (turn.role === "persona" || !bundle) {
      const timer = setTimeout(
        () => setShown((n) => n + 1),
        (turn.role === "persona" ? PERSONA_MS : AFTER_REPLY_MS) / speed,
      );
      return () => clearTimeout(timer);
    }
    const events = replayEvents(bundle);
    const turnIndex = shown;
    let index = 0;
    let state = initialLive();
    let pause: ReturnType<typeof setTimeout> | undefined;
    const timer = setInterval(() => {
      const event = events[index++];
      if (event === undefined) {
        clearInterval(timer);
        pause = setTimeout(() => {
          setLive(null);
          setShown((n) => n + 1);
        }, AFTER_REPLY_MS / speed);
        return;
      }
      state = liveReduce(state, event);
      setLive({ turn: turnIndex, state });
    }, STEP_MS / speed);
    return () => {
      clearInterval(timer);
      if (pause) clearTimeout(pause);
    };
  }, [playing, finished, shown, speed, turns, bundles]);

  // While playing, keep the newest turn in view, as a chat does. Never while paused, so a reader
  // who scrolls back is left alone.
  useEffect(() => {
    if (!playing || lastVisible < 0) return;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    newest.current?.scrollIntoView({ block: "nearest", behavior: reduce ? "auto" : "smooth" });
  }, [playing, lastVisible]);

  const restart = () => {
    setLive(null);
    setShown(0);
    setPlaying(true);
  };
  const showAll = () => {
    setLive(null);
    setShown(turns.length);
    setPlaying(false);
  };
  const togglePlay = () => {
    if (finished) restart();
    else setPlaying((p) => !p);
  };

  const marked = useMemo(
    () =>
      turns.reduce(
        (n, t) =>
          n +
          (t.role === "model" &&
          (marksOf(t, t.requestId ? bundles[t.requestId] : null).length > 0 ||
            replyMarks(failures, t.requestId).length > 0)
            ? 1
            : 0),
        0,
      ),
    [turns, bundles, failures],
  );
  const replies = turns.filter((t) => t.role === "model").length;
  const progress = turns.length === 0 ? 1 : Math.min(shown, turns.length) / turns.length;
  const isPlaying = playing && !finished;

  return (
    <section aria-label="Repetición de la conversación" className={c.column}>
      <div className={c.head}>
        {header}
        <div className={c.controls} role="group" aria-label="Controles de la repetición">
          <button type="button" className={c.primary} onClick={togglePlay}>
            {isPlaying ? <IconPause /> : finished ? <IconRestart /> : <IconPlay />}
            {isPlaying ? "Pausar" : finished ? "Ver de nuevo" : shown === 0 && !live ? "Reproducir" : "Seguir"}
          </button>
          <button type="button" className={c.secondary} onClick={restart} disabled={shown === 0 && !live && playing}>
            <IconRestart />
            Reiniciar
          </button>
          <button type="button" className={c.secondary} onClick={showAll} disabled={finished}>
            <IconSkipEnd />
            Ver completa
          </button>
          <div className={c.speed} role="group" aria-label="Velocidad de la repetición">
            <span className={c.speedLabel} aria-hidden="true">
              Velocidad
            </span>
            {SPEEDS.map((s) => (
              <button
                key={s}
                type="button"
                className={c.speedOption}
                aria-pressed={speed === s}
                aria-label={`Velocidad ${s}×`}
                onClick={() => setSpeed(s)}
              >
                {s}×
              </button>
            ))}
          </div>
        </div>
        <div className={c.progressRow}>
          <span role="status">
            {finished ? `${turns.length} turnos` : `turno ${Math.min(shown + 1, turns.length)} de ${turns.length}`} ·{" "}
            {replies} respuestas · {marked} con marcas
          </span>
          <span className={c.progressTrack} aria-hidden="true">
            <span className={c.progressFill} style={{ transform: `scaleX(${progress})` }} />
          </span>
        </div>
      </div>

      <ForwardExplainer />
      <p className={c.note}>
        Repetición de trazas guardadas: el revelado se anima desde lo que el servidor grabó, no se
        decodifica en vivo. Los tiempos son los de la corrida original.
        {failures
          ? " Las marcas «detector» salen de detectores automáticos (palabras rotas, idioma, bucles, persona que copia): sin revisión humana, no ven errores de contenido."
          : ""}
      </p>
      {failures ? <HighlightLegend /> : null}

      <ol className={c.thread}>
        {turns.slice(0, revealing !== null ? revealing + 1 : shown).map((turn, i) => {
          const ref = i === lastVisible ? newest : undefined;
          if (turn.role === "persona") {
            return (
              <li key={i} ref={ref} className={c.msg} data-role="user">
                <span className={c.avatar} aria-hidden="true">
                  <IconPersonas />
                </span>
                <div className={c.body}>
                  <span className={c.who}>
                    <strong>{personaLabel}</strong>
                  </span>
                  <div className={c.bubble}>
                    <HighlightedText text={turn.text} ranges={personaRanges(failures, turn.index)} />
                  </div>
                  <DetectorMarks marks={personaMarks(failures, turn.index)} />
                </div>
              </li>
            );
          }
          const bundle = turn.requestId ? bundles[turn.requestId] : null;
          const marks = marksOf(turn, bundle);
          const animating = i === revealing;
          const detected = animating ? [] : replyMarks(failures, turn.requestId);
          const nfe = bundle?.result.totals.nfe_total;
          const h = animating ? null : replyHighlight(failures, turn.requestId);
          return (
            <li key={i} ref={ref} className={c.msg} data-role="model" data-tone={marks.length ? "fail" : undefined}>
              <span className={c.avatar} aria-hidden="true">
                <Mascot size={26} decorative state={animating ? "busy" : "idle"} />
              </span>
              <div className={c.body}>
                <span className={c.who}>
                  <strong>dLLM</strong>
                  {modelLabel ? <span>{modelLabel}</span> : null}
                  {animating && live && bundle ? (
                    <span className={c.revealing}>
                      <span className={c.dot} aria-hidden="true" />
                      revelando · paso {live.state.steps} de {revealingSteps(bundle)}
                    </span>
                  ) : null}
                </span>
                <div className={c.bubble}>
                  {animating ? (
                    <TokenCanvas
                      segments={live ? liveSegments(live.state) : []}
                      animate
                      label="Respuesta revelándose paso a paso"
                    />
                  ) : h ? (
                    <HighlightedText text={h.text} ranges={h.ranges} cut={h.cut} />
                  ) : (
                    <p className={styles.content}>{turn.text ?? "(sin respuesta)"}</p>
                  )}
                  {marks.length > 0 ? (
                    <ul className={styles.marks}>
                      {marks.map((m) => (
                        <li key={m.kind} className={styles.mark} data-kind={m.kind}>
                          {m.label}
                        </li>
                      ))}
                    </ul>
                  ) : null}
                  <DetectorMarks marks={detected} />
                  {turn.stats ? (
                    <p className={c.stats}>
                      <span>
                        cola <strong>{fmt(turn.stats.queueS)} s</strong>
                      </span>
                      <span>
                        decodificación <strong>{fmt(turn.stats.runS)} s</strong> (batch de {turn.stats.batchSize})
                      </span>
                      <span>
                        <strong>{turn.stats.tokens ?? "–"}</strong> tokens
                      </span>
                      <span>
                        NFE <strong>{nfe ?? "–"}</strong>
                      </span>
                    </p>
                  ) : null}
                  {!animating ? (
                    <GenerationPanel
                      bundle={bundle}
                      requestId={turn.requestId}
                      latency={turn.stats}
                    />
                  ) : null}
                </div>
              </div>
            </li>
          );
        })}
      </ol>
      {finished && endMark ? (
        <p className={`${styles.mark} ${c.ended}`} data-kind="ended">
          {endMark.label}
        </p>
      ) : null}
    </section>
  );
}
