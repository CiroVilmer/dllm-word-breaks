"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";
import { Mascot } from "@/components/brand/Mascot";
import { IconArrowRight, IconPlay } from "@/components/shell/icons";
import { RunViewer } from "@/components/viewer/RunViewer";
import { TokenCanvas } from "@/components/viewer/TokenCanvas";
import {
  ApiError,
  apiForBrowser,
  type ChatTurn,
  type PlannersOut,
  type SampleBundle,
} from "@/lib/api/client";
import { initialLive, liveReduce, liveSegments, replayEvents, type LiveState } from "@/lib/chat/live";
import {
  pendingRequestId,
  postErrorMessage,
  requestState,
  settingsFromForm,
  type Planner,
  type SettingsForm,
} from "@/lib/chat/turns";
import { chatRequestHref } from "@/lib/routes";
import { revealIndex } from "@/lib/trace/canvas";
import { ruleName } from "@/lib/trace/planner";
import styles from "./Chat.module.css";
import c from "./Conversation.module.css";
import { ForwardExplainer, GenerationPanel } from "./GenerationPanel";

const POLL_MS = 1000;
/** A reply that takes longer than this stops being watched (the server keeps working; reloading
 * the page attaches again). */
const WAIT_CAP_MS = 15 * 60 * 1000;
/** Pace of the animated reveal: one revealing step per frame of this length. */
const STEP_MS = 60;
const DEFAULT_FORM: SettingsForm = {
  planner: "threshold-prefix",
  tau: "0.9",
  k: "",
  grouping: "co-reveal",
  maxNewTokens: "128",
  seed: "0",
};

type Props = {
  conversationId: string;
  initialTurns: ChatTurn[];
  /** False when /api/chat/info did not answer: the conversation is read from the store only. */
  serverReady: boolean;
  /** Who wrote the user turns: "Vos" by default, a persona or the agent for their chats. */
  userLabel?: string;
};

class Stopped extends Error {}

function sleep(ms: number, signal: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    const timer = setTimeout(resolve, ms);
    signal.addEventListener("abort", () => {
      clearTimeout(timer);
      reject(new Stopped());
    });
  });
}

/** One conversation: its turns, a form to post the next one with planner settings, a status
 * while the server works, then the finished reply revealed step by step (an animation of its
 * stored trace, not live decoding) above the trace viewer. */
export function ChatView({ conversationId, initialTurns, serverReady, userLabel = "Vos" }: Props) {
  const [turns, setTurns] = useState(initialTurns);
  const [form, setForm] = useState(DEFAULT_FORM);
  const [content, setContent] = useState("");
  const [planners, setPlanners] = useState<PlannersOut | null>(null);
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pending, setPending] = useState(false);
  const [bundle, setBundle] = useState<SampleBundle | null>(null);
  const [live, setLive] = useState<LiveState>(initialLive);
  const [animation, setAnimation] = useState<ReturnType<typeof replayEvents> | null>(null);
  const watch = useRef<AbortController | null>(null);
  const replayRef = useRef<HTMLElement>(null);

  // Leaving the page stops watching (the polling); the server keeps working.
  useEffect(() => () => watch.current?.abort(), []);

  // The finished reply's reveal, one revealing step per STEP_MS.
  useEffect(() => {
    if (animation === null) return;
    let index = 0;
    const timer = setInterval(() => {
      const event = animation[index++];
      if (event === undefined) {
        clearInterval(timer);
        return;
      }
      setLive((state) => liveReduce(state, event));
    }, STEP_MS);
    return () => clearInterval(timer);
  }, [animation]);

  // When a reveal starts, bring it into view, as a chat shows its newest message.
  const revealStarted = live.phase === "live";
  useEffect(() => {
    if (!revealStarted) return;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    replayRef.current?.scrollIntoView({ block: "nearest", behavior: reduce ? "auto" : "smooth" });
  }, [revealStarted]);

  useEffect(() => {
    if (!serverReady) return;
    apiForBrowser()
      .chatPlanners()
      .then(setPlanners)
      .catch(() => setPlanners(null));
  }, [serverReady]);

  const showReply = useCallback(async (requestId: string) => {
    try {
      const next = await apiForBrowser().getChatBundle(requestId);
      revealIndex(next.steps);
      setBundle(next);
      setLive(initialLive());
      setAnimation(replayEvents(next));
    } catch (e) {
      setError(`no se pudo abrir la respuesta: ${e instanceof Error ? e.message : String(e)}`);
    }
  }, []);

  /** Poll a request until it finishes, never longer than WAIT_CAP_MS. Then reload the turns and
   * show the stored reply. */
  const watchRequest = useCallback(
    async (requestId: string) => {
      watch.current?.abort();
      const controller = new AbortController();
      watch.current = controller;
      const { signal } = controller;
      let timedOut = false;
      const cap = setTimeout(() => {
        timedOut = true;
        controller.abort();
      }, WAIT_CAP_MS);
      const api = apiForBrowser();
      setPending(true);
      setBundle(null);
      setAnimation(null);
      setLive(initialLive());
      setStatus("en cola o generando…");
      try {
        let record = await api.getRequest(requestId);
        while (requestState(record) === "queued-or-running") {
          await sleep(POLL_MS, signal);
          record = await api.getRequest(requestId);
        }
        const detail = await api.getChatConversation(conversationId);
        setTurns(detail.turns);
        setStatus(null);
        if (requestState(record) === "ok") {
          await showReply(requestId);
        } else if (requestState(record) === "error") {
          const message = record !== "pending" ? record.error : null;
          setError(`la generación falló: ${message ?? "sin detalle"}`);
        }
      } catch (e) {
        setStatus(null);
        if (e instanceof Stopped) {
          if (!timedOut) return; // left the page, or a newer request replaced this watch
          setError(
            "la respuesta tarda más de lo que esta página espera; el servidor sigue: recargá para volver a mirarla",
          );
          return;
        }
        setError(e instanceof Error ? e.message : String(e));
      } finally {
        clearTimeout(cap);
        if (watch.current === controller) setPending(false);
      }
    },
    [conversationId, showReply],
  );

  // A reloaded page attaches again to a turn that is still being answered.
  useEffect(() => {
    if (!serverReady) return;
    const rid = pendingRequestId(initialTurns);
    if (rid === null) return;
    apiForBrowser()
      .getRequest(rid)
      .then((record) => {
        if (record === "pending") void watchRequest(rid);
      })
      .catch(() => undefined);
    // Only on mount: later turns are watched by submit.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    const settings = settingsFromForm(form);
    if ("error" in settings) {
      setError(settings.error);
      return;
    }
    if (content.trim() === "") {
      setError("escribí un mensaje");
      return;
    }
    setError(null);
    let requestId: string;
    try {
      ({ request_id: requestId } = await apiForBrowser().postTurn(
        conversationId,
        content,
        settings,
      ));
    } catch (e) {
      const status = e instanceof ApiError ? e.status : null;
      setError(postErrorMessage(status, e instanceof Error ? e.message : String(e)));
      return;
    }
    setContent("");
    setTurns((current) => [
      ...current,
      { role: "user", content, request_id: requestId, status: null, error: null },
    ]);
    await watchRequest(requestId);
  }

  const settingsSummary = [
    ruleName(form.planner),
    form.planner.startsWith("threshold") ? `tau ${form.tau || "–"}` : `k ${form.k || "–"}`,
    form.grouping,
    `${form.maxNewTokens || "–"} tokens`,
    `semilla ${form.seed || "–"}`,
  ].join(" · ");

  return (
    <>
    <div className={c.column}>
      <ForwardExplainer />
      {turns.length === 0 && !pending ? (
        <p className={c.note}>
          {serverReady
            ? "Todavía no hay turnos en esta conversación. Escribí el primer mensaje abajo."
            : "Todavía no hay turnos en esta conversación."}
        </p>
      ) : (
        <ol className={c.thread} aria-label="Turnos de la conversación">
          {turns.map((turn, index) => {
            const isUser = turn.role === "user";
            return (
              <li
                key={`${index}-${turn.request_id ?? "none"}`}
                className={c.msg}
                data-role={isUser ? "user" : "model"}
                data-tone={turn.status === "error" ? "fail" : undefined}
              >
                <span className={c.avatar} aria-hidden="true">
                  {isUser ? userLabel.slice(0, 1).toUpperCase() : <Mascot size={26} decorative />}
                </span>
                <div className={c.body}>
                  <span className={c.who}>
                    <strong>{isUser ? userLabel : "dLLM"}</strong>
                    {turn.status === "error" ? <span>falló: {turn.error ?? "sin detalle"}</span> : null}
                  </span>
                  <div className={c.bubble}>
                    <p className={c.text}>{turn.content}</p>
                    {turn.role === "assistant" && turn.request_id ? (
                      <span className={c.actions}>
                        <button
                          type="button"
                          className={c.secondary}
                          onClick={() => showReply(turn.request_id as string)}
                        >
                          <IconPlay />
                          Ver cómo se generó
                        </button>
                        <Link href={chatRequestHref(turn.request_id)} prefetch={false} className={c.link}>
                          Abrir en el visor
                        </Link>
                      </span>
                    ) : null}
                  </div>
                </div>
              </li>
            );
          })}
          {pending ? (
            <li className={c.msg} data-role="model">
              <span className={c.avatar} aria-hidden="true">
                <Mascot size={26} decorative state="busy" />
              </span>
              <div className={c.body}>
                <span className={c.who}>
                  <strong>dLLM</strong>
                  {status ? <span role="status">{status}</span> : null}
                </span>
                <div className={c.bubble}>
                  <span className={c.typing} aria-label="El servidor está trabajando">
                    <span />
                    <span />
                    <span />
                  </span>
                </div>
              </div>
            </li>
          ) : null}
        </ol>
      )}

      {live.phase === "live" || live.phase === "done" ? (
        <section ref={replayRef} className={c.msg} data-role="model" aria-label="Revelado de la respuesta paso a paso">
          <span className={c.avatar} aria-hidden="true">
            <Mascot size={26} decorative state={live.phase === "live" ? "busy" : "idle"} />
          </span>
          <div className={c.body}>
            <span className={c.who}>
              <strong>Cómo se generó</strong>
              {live.phase === "live" ? (
                <span className={c.revealing}>
                  <span className={c.dot} aria-hidden="true" />
                  revelando · paso {live.steps}
                </span>
              ) : (
                <span>listo · {live.steps} pasos</span>
              )}
              <span>repetición de la traza guardada</span>
            </span>
            <div className={c.bubble}>
              <TokenCanvas segments={liveSegments(live)} animate label="Respuesta revelándose paso a paso" />
              {bundle && live.phase === "done" ? <GenerationPanel bundle={bundle} /> : null}
            </div>
          </div>
        </section>
      ) : null}

      {serverReady ? (
        <form className={styles.form} onSubmit={submit} aria-label="Enviar un mensaje">
          <label className={styles.field}>
            <span className="sr-only">Mensaje</span>
            <textarea
              className={styles.textarea}
              value={content}
              placeholder="Escribí un mensaje… (Enter envía, Shift+Enter hace un salto de línea)"
              onChange={(e) => setContent(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                  e.preventDefault();
                  if (!pending) e.currentTarget.form?.requestSubmit();
                }
              }}
            />
          </label>
          <div className={styles.row}>
            <button type="submit" className={c.primary} disabled={pending}>
              <IconArrowRight />
              {pending ? "Esperando la respuesta…" : "Enviar"}
            </button>
            {status ? (
              <span className={styles.status} role="status">
                {status}
              </span>
            ) : null}
          </div>
          <details className={styles.settings}>
            <summary className={c.summary}>
              Ajustes del planner <span className={c.genHint}>{settingsSummary}</span>
            </summary>
            <div className={styles.row}>
              <label className={styles.field}>
                Planner
                <select
                  className={styles.select}
                  value={form.planner}
                  onChange={(e) => setForm({ ...form, planner: e.target.value as Planner })}
                >
                  {(planners?.planners ?? ["threshold-prefix", "threshold", "topk"]).map((p) => (
                    <option key={p} value={p}>
                      {ruleName(p)}
                    </option>
                  ))}
                </select>
              </label>
              <label className={styles.field}>
                tau
                <input
                  className={styles.input}
                  inputMode="decimal"
                  value={form.tau}
                  onChange={(e) => setForm({ ...form, tau: e.target.value })}
                />
              </label>
              <label className={styles.field}>
                k
                <input
                  className={styles.input}
                  inputMode="numeric"
                  value={form.k}
                  onChange={(e) => setForm({ ...form, k: e.target.value })}
                />
              </label>
              <label className={styles.field}>
                Agrupamiento
                <select
                  className={styles.select}
                  value={form.grouping}
                  onChange={(e) => setForm({ ...form, grouping: e.target.value })}
                >
                  {(planners?.groupings ?? ["co-reveal"]).map((g) => (
                    <option key={g} value={g}>
                      {g}
                    </option>
                  ))}
                </select>
              </label>
              <label className={styles.field}>
                Tokens nuevos
                <input
                  className={styles.input}
                  inputMode="numeric"
                  value={form.maxNewTokens}
                  onChange={(e) => setForm({ ...form, maxNewTokens: e.target.value })}
                />
              </label>
              <label className={styles.field}>
                Semilla
                <input
                  className={styles.input}
                  inputMode="numeric"
                  value={form.seed}
                  onChange={(e) => setForm({ ...form, seed: e.target.value })}
                />
              </label>
            </div>
          </details>
        </form>
      ) : null}

      {/* Outside the form: a failed reply load must show even when no model is loaded. */}
      {error ? (
        <p className={styles.error} role="alert">
          {error}
        </p>
      ) : null}
    </div>

      {bundle ? (
        <section className={styles.replay} aria-label="Visor completo de la respuesta">
          <RunViewer key={bundle.result.sample_id} bundle={bundle} compareHref={null} />
        </section>
      ) : null}
    </>
  );
}
