import { notFound } from "next/navigation";
import { EventList } from "@/components/agents/EventList";
import { Stat } from "@/components/agents/Stat";
import styles from "@/components/agents/Sessions.module.css";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { Notice } from "@/components/shell/Notice";
import { TopBar } from "@/components/shell/TopBar";
import { apiForServer, load } from "@/lib/api/client";
import { decodeSegment } from "@/lib/routes";

export default async function AgentSessionPage(props: PageProps<"/agents/[...id]">) {
  // Catch-all params arrive as still-encoded segments (lib/routes.ts); the client re-encodes.
  const params = await props.params;
  const sessionId = params.id.map(decodeSegment).join("/");
  const api = apiForServer();
  const [session, concepts] = await Promise.all([
    load(() => api.getAgentSession(sessionId)),
    load(() => api.listConcepts()),
  ]);
  if (!session.ok) {
    if (session.status === 404) notFound();
    return <LoadFailure failure={session} level={1} />;
  }
  const s = session.data;
  const summary = s.summary;
  const grade = s.grade as Record<string, unknown> | null;
  const notes = Array.isArray(grade?.notes) ? (grade.notes as unknown[]).map(String) : [];
  return (
    <div className="page page-wide">
      <TopBar
        back={{ href: "/agents", label: "Todas las sesiones", ariaLabel: "Volver a todas las sesiones de agente" }}
        crumbs={[{ label: "Agentes", href: "/agents" }, { label: summary.task ?? summary.id }]}
      />
      <header className="page-head">
        <h1 className="page-title">Sesión de agente</h1>
        <p className="page-sub">
          <span className={styles.id}>{summary.id}</span>
        </p>
      </header>
      {summary.task ? <p className={styles.text}>{summary.task}</p> : null}
      {s.corrupt_lines > 0 ? (
        <Notice title="Hay líneas ilegibles en el transcript" tone="info">
          <p>
            {s.corrupt_lines} línea(s) no se pudieron leer (por ejemplo, una sesión cortada mientras
            escribía) y se saltearon.
          </p>
        </Notice>
      ) : null}
      <div className={styles.grid}>
        <Stat label="Fin" value={summary.stop_reason} />
        <Stat label="Turnos" value={summary.turns} />
        <Stat label="Tokens del agente" value={summary.agent_tokens} />
        <Stat label="Generaciones en GPU" value={summary.generations} />
        <Stat label="Llamadas al modelo" value={s.model_inputs} />
        <Stat label="Tamaño del último prompt (tokens)" value={s.last_prompt_tokens} />
      </div>
      {grade ? (
        <section className={styles.section}>
          <h2 className={styles.sectionTitle}>Evaluación</h2>
          <div className={styles.grid}>
            <Stat label="Conclusión" value={grade.conclusion ? "ok" : "falla"} />
            <Stat label="Trazabilidad" value={grade.traceable ? "ok" : "falla"} />
            <Stat label="Presupuesto" value={grade.budget ? "ok" : "falla"} />
            <Stat label="Resultado" value={grade.passed ? "aprobó" : "no aprobó"} />
          </div>
          {notes.length > 0 ? (
            <ul className={styles.list}>
              {notes.map((note) => (
                <li key={note} className={styles.meta}>
                  {note}
                </li>
              ))}
            </ul>
          ) : null}
        </section>
      ) : null}
      {s.plan ? (
        <section className={styles.section}>
          <h2 className={styles.sectionTitle}>Plan</h2>
          <p className={styles.text}>{s.plan}</p>
        </section>
      ) : null}
      {s.answer_md ? (
        <section className={styles.section}>
          <h2 className={styles.sectionTitle}>Respuesta</h2>
          <pre className={styles.pre}>{s.answer_md}</pre>
        </section>
      ) : null}
      <section className={styles.section}>
        <h2 className={styles.sectionTitle}>Eventos</h2>
        <EventList events={s.events} concepts={concepts.ok ? concepts.data : []} />
      </section>
    </div>
  );
}
