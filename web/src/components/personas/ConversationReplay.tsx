"use client";

import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { TokenCanvas } from "@/components/viewer/TokenCanvas";
import type { SampleBundle } from "@/lib/api/client";
import { initialLive, liveReduce, liveSegments, replayEvents, type LiveState } from "@/lib/chat/live";
import { personaMarks, personaRanges, replyHighlight, replyMarks, type DetectorMark } from "@/lib/personas/failures";
import { HighlightLegend, HighlightedText } from "./HighlightedText";
import { truncated, type Mark, type ModelTurn, type ReplayTurn } from "@/lib/personas/replay";
import { chatRequestHref } from "@/lib/routes";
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

/** A whole persona conversation replayed turn by turn: each persona message, then the dLLM reply
 * revealed step by step from its stored trace (a replay, not live decoding), with its latency,
 * NFE and failure marks. */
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

export function ConversationReplay({ turns, bundles, endMark, personaLabel, failures, startComplete = false }: Props) {
  const [shown, setShown] = useState(startComplete ? turns.length : 0); // turns fully shown
  const [playing, setPlaying] = useState(!startComplete);
  const [speed, setSpeed] = useState<number>(1);
  // the reveal of the reply at turn index `turn` (always `shown` while it plays)
  const [live, setLive] = useState<{ turn: number; state: LiveState } | null>(null);

  const finished = shown >= turns.length;
  const revealing = live !== null && live.turn === shown && !finished ? shown : null;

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

  const restart = () => {
    setLive(null);
    setShown(0);
    setPlaying(true);
  };
  const showAll = () => {
    setLive(null);
    setShown(turns.length);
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

  return (
    <section aria-label="Repetición de la conversación">
      <div className={styles.controls}>
        <button type="button" className={styles.button} onClick={() => setPlaying((p) => !p)} disabled={finished}>
          {playing && !finished ? "Pausa" : "Reproducir"}
        </button>
        <button type="button" className={styles.button} onClick={restart}>
          Desde el principio
        </button>
        <button type="button" className={styles.button} onClick={showAll} disabled={finished}>
          Mostrar todo
        </button>
        <label className={styles.speed}>
          Velocidad
          <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))} className={styles.select}>
            {SPEEDS.map((s) => (
              <option key={s} value={s}>
                {s}×
              </option>
            ))}
          </select>
        </label>
        <span className={styles.progress} role="status">
          turno {Math.min(shown + 1, turns.length)} de {turns.length} · {replies} respuestas · {marked} con
          marcas
        </span>
      </div>
      <p className={styles.note}>
        Repetición de trazas guardadas: el revelado se anima desde lo que el servidor grabó, no se
        decodifica en vivo. Los tiempos son los de la corrida original.
        {failures
          ? " Las marcas «detector» salen de detectores automáticos (palabras rotas, idioma, bucles, persona que copia): sin revisión humana, no ven errores de contenido."
          : ""}
      </p>
      {failures ? <HighlightLegend /> : null}

      <ol className={styles.turns}>
        {turns.slice(0, revealing !== null ? revealing + 1 : shown).map((turn, i) => {
          if (turn.role === "persona") {
            return (
              <li key={i} className={styles.turn} data-role="persona">
                <span className={styles.role}>{personaLabel}</span>
                <HighlightedText text={turn.text} ranges={personaRanges(failures, turn.index)} />
                <DetectorMarks marks={personaMarks(failures, turn.index)} />
              </li>
            );
          }
          const bundle = turn.requestId ? bundles[turn.requestId] : null;
          const marks = marksOf(turn, bundle);
          const animating = i === revealing;
          const detected = animating ? [] : replyMarks(failures, turn.requestId);
          const nfe = bundle?.result.totals.nfe_total;
          return (
            <li key={i} className={styles.turn} data-role="model" data-tone={marks.length ? "fail" : undefined}>
              <span className={styles.role}>
                dLLM
                {animating && live ? ` · revelando, paso ${live.state.steps}` : ""}
              </span>
              {animating ? (
                <TokenCanvas segments={live ? liveSegments(live.state) : []} animate label="Respuesta revelándose paso a paso" />
              ) : (
                (() => {
                  const h = replyHighlight(failures, turn.requestId);
                  return h ? (
                    <HighlightedText text={h.text} ranges={h.ranges} cut={h.cut} />
                  ) : (
                    <p className={styles.content}>{turn.text ?? "(sin respuesta)"}</p>
                  );
                })()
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
                <p className={styles.stats}>
                  cola {fmt(turn.stats.queueS)} s · decodificación {fmt(turn.stats.runS)} s (batch de{" "}
                  {turn.stats.batchSize}) · {turn.stats.tokens ?? "–"} tokens · NFE {nfe ?? "–"}
                </p>
              ) : null}
              {turn.requestId && bundle ? (
                <Link href={chatRequestHref(turn.requestId)} prefetch={false} className={styles.link}>
                  Abrir la traza en el visor
                </Link>
              ) : null}
            </li>
          );
        })}
      </ol>
      {finished && endMark ? (
        <p className={styles.mark} data-kind="ended">
          {endMark.label}
        </p>
      ) : null}
    </section>
  );
}
