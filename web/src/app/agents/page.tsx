import Link from "next/link";
import { ApprovalsPanel } from "@/components/agents/ApprovalsPanel";
import styles from "@/components/agents/Sessions.module.css";
import c from "@/components/chat/Conversation.module.css";
import { IconArrowRight } from "@/components/shell/icons";
import empty from "@/components/runs/RunsPage.module.css";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { formatStamp, stopInfo } from "@/lib/agents/stops";
import { apiForServer, load } from "@/lib/api/client";
import { agentSessionHref } from "@/lib/routes";

export default async function AgentsPage() {
  const sessions = await load(() => apiForServer().listAgentSessions());
  return (
    <div className="page page-wide">
      <header className="page-head">
        <h1 className="page-title">Agentes</h1>
        <p className="page-sub">
          Sesiones de nuestro agente de investigación: un modelo local que recibe una tarea, arma un
          plan y llama a las tools del servidor (generar, leer trazas, comparar planners) dentro de
          un loop con límites. Las generaciones que pasan la cuota gratis esperan tu aprobación acá
          abajo. Entrá a una sesión para ver el plan, cada llamada y la respuesta. Los números son
          exploratorios.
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
            const stop = stopInfo("agent", s.stop_reason);
            const when = formatStamp(s.id);
            const failed = stop.tone === "error" || s.passed === false;
            return (
              <li key={s.id} className={styles.card} data-tone={failed ? "error" : undefined}>
                <div className={styles.head}>
                  <Link href={agentSessionHref(s.id)} prefetch={false} className={`${styles.title} ${styles.link}`}>
                    {s.task ?? s.id}
                  </Link>
                  <span className={styles.flag} data-tone={stop.tone}>
                    {stop.label}
                  </span>
                  <span className={styles.flag}>{s.kind === "eval" ? "evaluación" : "tarea libre"}</span>
                  {s.passed !== null ? (
                    <span className={styles.flag} data-tone={s.passed ? "ok" : "error"}>
                      {s.passed ? "aprobó la evaluación" : "no aprobó la evaluación"}
                    </span>
                  ) : null}
                  {s.model === "ScriptedChatModel" ? (
                    <span className={styles.flag} data-tone="stub" title="sin modelo: respuestas guionadas">
                      demo guionada
                    </span>
                  ) : null}
                </div>
                <p className={styles.help}>{stop.help}</p>
                <p className={styles.meta}>
                  {when ? <span>{when}</span> : null}
                  <span>modelo: {s.model ?? "—"}</span>
                  <span>{s.turns ?? "—"} turnos</span>
                  <span>{s.generations ?? "—"} generaciones</span>
                  <span>{s.agent_tokens ?? "—"} tokens del agente</span>
                </p>
                <div className={c.cardActions}>
                  <Link
                    href={agentSessionHref(s.id)}
                    prefetch={false}
                    className={c.primary}
                    aria-label={`Abrir la sesión: ${s.task ?? s.id}`}
                  >
                    Abrir
                    <IconArrowRight />
                  </Link>
                  <span className={styles.sub}>{s.id}</span>
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
