import Link from "next/link";
import { ApprovalsPanel } from "@/components/agents/ApprovalsPanel";
import styles from "@/components/agents/Sessions.module.css";
import empty from "@/components/runs/RunsPage.module.css";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { apiForServer, load } from "@/lib/api/client";
import { agentSessionHref } from "@/lib/routes";

export default async function AgentsPage() {
  const sessions = await load(() => apiForServer().listAgentSessions());
  return (
    <div className="page page-wide">
      <header className="page-head">
        <h1 className="page-title">Agentes</h1>
        <p className="page-sub">
          Sesiones de nuestro agente de investigación (fase 4): un modelo local en un loop explícito
          sobre las tools del servidor. Cada sesión muestra el plan, las llamadas a tools, los
          guardrails y la respuesta. Los números de los agentes son exploratorios.
        </p>
      </header>
      <ApprovalsPanel />
      {!sessions.ok ? (
        <LoadFailure failure={sessions} />
      ) : sessions.data.length === 0 ? (
        <div className={empty.empty}>
          <p className={empty.emptyTitle}>Todavía no hay sesiones de agente.</p>
          <p className={empty.emptyBody}>
            Se crean con <code>uv run python scripts/agent.py run --task ...</code> o{" "}
            <code>eval</code> (cargan el modelo en la GPU: preguntá al grupo antes).
          </p>
        </div>
      ) : (
        <ul className={styles.list}>
          {sessions.data.map((s) => {
            const failed = s.stop_reason !== "answered" || s.passed === false;
            return (
              <li key={s.id} className={styles.card} data-tone={failed ? "error" : undefined}>
                <div className={styles.head}>
                  <Link href={agentSessionHref(s.id)} prefetch={false} className={`${styles.id} ${styles.link}`}>
                    {s.id}
                  </Link>
                  <span className={styles.flag}>{s.kind === "eval" ? "evaluación" : "tarea libre"}</span>
                  {s.passed !== null ? (
                    <span className={styles.flag} data-tone={s.passed ? "ok" : "error"}>
                      {s.passed ? "aprobó" : "no aprobó"}
                    </span>
                  ) : null}
                </div>
                {s.task ? <p className={styles.text}>{s.task}</p> : null}
                <p className={styles.meta}>
                  <span>fin: {s.stop_reason ?? "sin fin registrado"}</span>
                  <span>turnos: {s.turns ?? "—"}</span>
                  <span>tokens del agente: {s.agent_tokens ?? "—"}</span>
                  <span>generaciones: {s.generations ?? "—"}</span>
                </p>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
