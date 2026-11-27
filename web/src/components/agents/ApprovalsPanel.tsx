"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import chat from "@/components/chat/Chat.module.css";
import { apiForBrowser, type ApprovalOut } from "@/lib/api/client";
import { secondsLeft, timeLeftLabel } from "@/lib/agents/approvals";
import { agentSessionHref } from "@/lib/routes";
import styles from "./Sessions.module.css";

const POLL_MS = 2000;

/** Human in the loop from the page (spec phase 4): the generations an agent run with
 * `--approve-via web` is waiting on. Polls the chat server's approval queue; renders nothing when
 * no chat server answers (the agent then cannot ask here either). The server decides expiry and
 * refuses a late decision, so a click after the deadline never runs anything. */
export function ApprovalsPanel() {
  const [items, setItems] = useState<ApprovalOut[] | null>(null);
  const [now, setNow] = useState(() => Date.now());
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      setItems(await apiForBrowser().listApprovals("pending"));
    } catch {
      setItems(null); // no chat server: nothing can be asked here
    }
    setNow(Date.now());
  }, []);

  useEffect(() => {
    const first = setTimeout(() => void refresh(), 0);
    const timer = setInterval(() => void refresh(), POLL_MS);
    return () => {
      clearTimeout(first);
      clearInterval(timer);
    };
  }, [refresh]);

  async function decide(id: string, approved: boolean) {
    setBusy(id);
    setError(null);
    try {
      await apiForBrowser().decideApproval(id, approved);
    } catch (e) {
      setError(
        `no se pudo registrar la decisión (quizás ya venció): ${e instanceof Error ? e.message : String(e)}`,
      );
    } finally {
      setBusy(null);
      await refresh();
    }
  }

  if (items === null) return null;
  return (
    <section aria-label="Aprobaciones pendientes" className={styles.list}>
      <h2 className={styles.title}>
        Aprobaciones pendientes {items.length > 0 ? `(${items.length})` : ""}
      </h2>
      {items.length === 0 ? (
        <p className={chat.status}>
          Ningún agente espera una aprobación. Un agente corrido con{" "}
          <code>--approve-via web</code> pide acá cada <code>generate</code> que pasa su cuota
          gratis.
        </p>
      ) : (
        items.map((item) => {
          const left = secondsLeft(item.expires_at, now);
          return (
            <article key={item.id} className={styles.card}>
              <div className={styles.head}>
                <span className={styles.title}>
                  {item.tool} · generación {item.number}
                </span>
                <span className={styles.flag}>{timeLeftLabel(left)}</span>
                <Link
                  href={agentSessionHref(item.session)}
                  prefetch={false}
                  className={`${styles.id} ${styles.link}`}
                >
                  {item.session}
                </Link>
              </div>
              <pre className={styles.text}>{JSON.stringify(item.arguments, null, 2)}</pre>
              <div className={chat.row}>
                <button
                  type="button"
                  className={chat.button}
                  disabled={busy !== null || left <= 0}
                  onClick={() => decide(item.id, true)}
                >
                  Aprobar
                </button>
                <button
                  type="button"
                  className={chat.button}
                  disabled={busy !== null || left <= 0}
                  onClick={() => decide(item.id, false)}
                >
                  Rechazar
                </button>
              </div>
            </article>
          );
        })
      )}
      {error ? (
        <p className={chat.error} role="alert">
          {error}
        </p>
      ) : null}
    </section>
  );
}
