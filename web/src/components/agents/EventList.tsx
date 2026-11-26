import Link from "next/link";
import type { ConceptOut, SessionEvent } from "@/lib/api/client";
import { eventHeadline, isFailure } from "@/lib/agents/format";
import { chatRequestHref } from "@/lib/routes";
import { ConceptChips } from "./ConceptChips";
import styles from "./Sessions.module.css";

function json(value: unknown): string {
  return JSON.stringify(value, null, 2);
}

function str(value: unknown): string | null {
  return typeof value === "string" && value.length > 0 ? value : null;
}

/** The body of one event: the text a reader needs first, raw JSON folded below it. */
function EventBody({ event }: { event: SessionEvent }) {
  const data = event.data;
  const lead =
    str(data.text) ?? str(data.message) ?? str(data.malformed) ?? str((data.record as { error?: unknown } | undefined)?.error);
  const requestId = event.kind === "reply" ? str(data.request_id) : null;
  return (
    <>
      {lead ? <p className={styles.text}>{lead}</p> : null}
      {requestId ? (
        <p className={styles.meta}>
          <Link href={chatRequestHref(requestId)} prefetch={false} className={styles.link}>
            Ver cómo se reveló esta respuesta
          </Link>
          {typeof data.n_generated === "number" ? <span>{data.n_generated} tokens generados</span> : null}
        </p>
      ) : null}
      <details className={styles.details}>
        <summary>Datos del evento</summary>
        <pre className={styles.pre}>{json(data)}</pre>
      </details>
    </>
  );
}

/** Every event of a session in file order, each with its concepts; failures are styled, never
 * filtered out. Server Component. */
export function EventList({
  events,
  concepts,
}: {
  events: readonly SessionEvent[];
  concepts: readonly ConceptOut[];
}) {
  if (events.length === 0) return <p className={styles.meta}>Sin eventos.</p>;
  return (
    <ol className={styles.list}>
      {events.map((event) => {
        const failed = isFailure(event.kind, event.data);
        return (
          <li key={event.index} className={styles.card} data-tone={failed ? "error" : undefined}>
            <div className={styles.head}>
              <span className={styles.title}>{eventHeadline(event.kind, event.data)}</span>
              {failed ? (
                <span className={styles.flag} data-tone="error">
                  atención
                </span>
              ) : null}
            </div>
            <ConceptChips ids={event.concepts} concepts={concepts} />
            <EventBody event={event} />
          </li>
        );
      })}
    </ol>
  );
}
