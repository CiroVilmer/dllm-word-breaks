"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { RunViewer } from "@/components/viewer/RunViewer";
import {
  apiForBrowser,
  type ChatTurn,
  type PlannersOut,
  type SampleBundle,
} from "@/lib/api/client";
import { requestState, settingsFromForm, type Planner, type SettingsForm } from "@/lib/chat/turns";
import { chatRequestHref } from "@/lib/routes";
import { revealIndex } from "@/lib/trace/canvas";
import styles from "./Chat.module.css";

const POLL_MS = 1000;
const DEFAULT_FORM: SettingsForm = {
  planner: "threshold-prefix",
  tau: 0.9,
  k: null,
  grouping: "co-reveal",
  maxNewTokens: 128,
  seed: 0,
};

type Props = {
  conversationId: string;
  initialTurns: ChatTurn[];
  /** False when /api/chat/info did not answer: the conversation is read from the store only. */
  serverReady: boolean;
};

function sleep(ms: number) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function numberOrNull(value: string): number | null {
  if (value.trim() === "") return null;
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

/** One conversation: its turns, a form to post the next one with planner settings, a status
 * while the server works, then the reply replayed in the trace viewer (replay, not live). */
export function ChatView({ conversationId, initialTurns, serverReady }: Props) {
  const [turns, setTurns] = useState(initialTurns);
  const [form, setForm] = useState(DEFAULT_FORM);
  const [content, setContent] = useState("");
  const [planners, setPlanners] = useState<PlannersOut | null>(null);
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pending, setPending] = useState(false);
  const [bundle, setBundle] = useState<SampleBundle | null>(null);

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
    } catch (e) {
      setError(`no se pudo abrir la respuesta: ${e instanceof Error ? e.message : String(e)}`);
    }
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
    const api = apiForBrowser();
    setError(null);
    setPending(true);
    setBundle(null);
    try {
      const { request_id } = await api.postTurn(conversationId, content, settings);
      setContent("");
      setStatus("en cola o generando…");
      let record = await api.getRequest(request_id);
      while (requestState(record) === "queued-or-running") {
        await sleep(POLL_MS);
        record = await api.getRequest(request_id);
      }
      const detail = await api.getChatConversation(conversationId);
      setTurns(detail.turns);
      if (requestState(record) === "ok") {
        setStatus(null);
        await showReply(request_id);
      } else {
        setStatus(null);
        const message = record !== "pending" ? record.error : null;
        setError(`la generación falló: ${message ?? "sin detalle"}`);
      }
    } catch (e) {
      setStatus(null);
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setPending(false);
    }
  }

  return (
    <>
      {turns.length === 0 ? (
        <p className={styles.status}>Todavía no hay turnos en esta conversación.</p>
      ) : (
        <ol className={styles.turns}>
          {turns.map((turn, index) => (
            <li
              key={`${index}-${turn.request_id ?? "none"}`}
              className={styles.turn}
              data-role={turn.role}
              data-tone={turn.status === "error" ? "error" : undefined}
            >
              <span className={styles.role}>
                {turn.role === "user" ? "Vos" : "dLLM"}
                {turn.status === "error" ? ` · falló: ${turn.error ?? "sin detalle"}` : ""}
              </span>
              <p className={styles.content}>{turn.content}</p>
              {turn.role === "assistant" && turn.request_id ? (
                <span className={styles.row}>
                  <button
                    type="button"
                    className={styles.link}
                    onClick={() => showReply(turn.request_id as string)}
                  >
                    Ver cómo se reveló acá
                  </button>
                  <Link href={chatRequestHref(turn.request_id)} prefetch={false} className={styles.link}>
                    Abrir en el visor
                  </Link>
                </span>
              ) : null}
            </li>
          ))}
        </ol>
      )}

      {serverReady ? (
        <form className={styles.form} onSubmit={submit}>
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
                    {p}
                  </option>
                ))}
              </select>
            </label>
            <label className={styles.field}>
              tau
              <input
                className={styles.input}
                inputMode="decimal"
                value={form.tau ?? ""}
                onChange={(e) => setForm({ ...form, tau: numberOrNull(e.target.value) })}
              />
            </label>
            <label className={styles.field}>
              k
              <input
                className={styles.input}
                inputMode="numeric"
                value={form.k ?? ""}
                onChange={(e) => setForm({ ...form, k: numberOrNull(e.target.value) })}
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
                onChange={(e) => setForm({ ...form, maxNewTokens: Number(e.target.value) })}
              />
            </label>
            <label className={styles.field}>
              Semilla
              <input
                className={styles.input}
                inputMode="numeric"
                value={form.seed}
                onChange={(e) => setForm({ ...form, seed: Number(e.target.value) })}
              />
            </label>
          </div>
          <label className={styles.field}>
            Mensaje
            <textarea
              className={styles.textarea}
              value={content}
              onChange={(e) => setContent(e.target.value)}
            />
          </label>
          <div className={styles.row}>
            <button type="submit" className={styles.button} disabled={pending}>
              Enviar
            </button>
            {status ? (
              <span className={styles.status} role="status">
                {status}
              </span>
            ) : null}
          </div>
          {error ? (
            <p className={styles.error} role="alert">
              {error}
            </p>
          ) : null}
        </form>
      ) : null}

      {bundle ? (
        <section className={styles.replay} aria-label="Revelado de la respuesta">
          <RunViewer key={bundle.result.sample_id} bundle={bundle} compareHref={null} />
        </section>
      ) : null}
    </>
  );
}
