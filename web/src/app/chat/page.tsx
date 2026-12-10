import Link from "next/link";
import styles from "@/components/agents/Sessions.module.css";
import c from "@/components/chat/Conversation.module.css";
import { ForwardExplainer } from "@/components/chat/GenerationPanel";
import { NewConversationButton } from "@/components/chat/NewConversationButton";
import { PlannerStatsTable } from "@/components/chat/PlannerStatsTable";
import empty from "@/components/runs/RunsPage.module.css";
import { IconArrowRight, IconPersonas, IconPlus } from "@/components/shell/icons";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { apiForServer, load, type ConversationSummary } from "@/lib/api/client";
import { groupByPlanner } from "@/lib/chat/groups";
import { agentSessionHref, chatConversationHref, personaSessionHref } from "@/lib/routes";
import { StubNotice } from "./ServerNotice";

export default async function ChatPage() {
  const api = apiForServer();
  const [conversations, info, stats] = await Promise.all([
    load(() => api.listChatConversations()),
    load(() => api.chatInfo()),
    load(() => api.chatPlannerStats()),
  ]);
  const groups = conversations.ok ? groupByPlanner(conversations.data) : [];
  return (
    <div className="page page-wide">
      <header className="page-head">
        <h1 className="page-title">Chat</h1>
        <p className="page-sub">
          Conversaciones con el servidor de dLLMs. Cada respuesta se puede ver revelándose paso a
          paso (replay: se genera completa y después se reproduce).
          {info.ok ? ` Modelo cargado: ${info.data.model_key}.` : ""}
        </p>
      </header>
      {info.ok && info.data.stub ? <StubNotice /> : null}

      <section className={c.cta} aria-label="Empezar">
        <div className={c.ctaCard} data-tone={info.ok ? "primary" : undefined}>
          <h2 className={c.ctaTitle}>Chatear con el dLLM</h2>
          {info.ok ? (
            <>
              <p>
                Escribí un mensaje, elegí el planner y mirá cómo el modelo{" "}
                <strong>{info.data.model_key}</strong> revela su respuesta, forward pass por forward pass.
              </p>
              <NewConversationButton />
            </>
          ) : (
            <>
              <p>
                No hay un modelo de chat cargado, así que desde acá no se puede chatear. Las
                conversaciones guardadas se pueden leer igual (abajo).
              </p>
              <p>
                Para chatear, alguien del grupo arranca el servidor con un modelo:{" "}
                <code>uv run python scripts/serve.py --chat-model fast-dllm-v2-1.5b</code>. Carga el
                modelo en la GPU compartida: preguntá antes.
              </p>
              <button type="button" className={c.primary} disabled aria-describedby="chat-off">
                <IconPlus />
                Nueva conversación
              </button>
              <span id="chat-off" className={c.cardText}>
                Se habilita cuando el servidor tiene un modelo cargado.
              </span>
            </>
          )}
        </div>
        <div className={c.ctaCard}>
          <h2 className={c.ctaTitle}>Simular conversaciones con personas</h2>
          <p>
            Usuarios simulados (otro modelo con un idioma, un tema y un estilo) charlan con el dLLM
            por rondas. Las corridas ya grabadas se reproducen como un chat, sin GPU.
          </p>
          <Link href="/personas" prefetch={false} className={c.primary}>
            <IconPersonas />
            Ver conversaciones simuladas
            <IconArrowRight />
          </Link>
          <p>
            Una corrida nueva no se lanza desde la web: corre en la GPU con{" "}
            <code>uv run python scripts/personas.py run</code> (preguntá al grupo antes).
          </p>
        </div>
      </section>

      <ForwardExplainer />

      {stats.ok && stats.data.length > 0 ? (
        <section className={styles.section} aria-labelledby="desempeno">
          <h2 className={styles.sectionTitle} id="desempeno">
            Desempeño por planner
          </h2>
          <p className={styles.help}>
            Todas las respuestas guardadas, agrupadas por planner. <strong>tok/fwd</strong>: tokens
            que el modelo fija por forward (más es más rápido). <strong>rotas/100</strong>: palabras
            rotas cada 100 palabras (<code>broken_words@2</code>, la métrica del paper), en el
            idioma de la persona. Entre corchetes, intervalo de 95% por bootstrap sobre
            conversaciones. Exploratorio: usuarios simulados, sin revisión humana; no es dato del
            paper.
          </p>
          <PlannerStatsTable stats={stats.data} />
        </section>
      ) : null}

      <section className={styles.section} aria-labelledby="guardadas">
        <h2 className={styles.sectionTitle} id="guardadas">
          Conversaciones guardadas{conversations.ok ? ` (${conversations.data.length})` : ""}
        </h2>
        {!conversations.ok ? (
          <LoadFailure failure={conversations} />
        ) : conversations.data.length === 0 ? (
          <div className={empty.empty}>
            <p className={empty.emptyTitle}>Todavía no hay conversaciones en el chat store.</p>
          </div>
        ) : (
          <>
            <p className={styles.help}>
              Agrupadas por el planner de la primera respuesta. Una misma pregunta aparece bajo
              varios planners: con top-k a k alto se rompen palabras; PARD revela solo lo que supera
              τ de izquierda a derecha.
            </p>
            <nav className={styles.chips} aria-label="Planners">
              {groups.map((group) => (
                <a key={group.key} href={`#${group.key}`} className={styles.chip}>
                  {group.label} · {group.conversations.length}
                </a>
              ))}
            </nav>
            {groups.map((group) => (
              <section key={group.key} className={styles.section} aria-labelledby={group.key}>
                <h3 className={styles.sectionTitle} id={group.key}>
                  {group.label} ({group.conversations.length})
                </h3>
                <ConversationCards conversations={group.conversations} />
              </section>
            ))}
          </>
        )}
      </section>
    </div>
  );
}

function ConversationCards({ conversations }: { conversations: readonly ConversationSummary[] }) {
  return (
    <ul className={c.cards}>
      {conversations.map((conv) => (
        <li key={conv.conversation_id} className={c.card}>
          <div className={c.body}>
            <h4 className={c.cardTitle}>{conv.title}</h4>
            {conv.last_content ? (
              <p className={c.cardText}>Último: {conv.last_content.slice(0, 160)}</p>
            ) : null}
          </div>
          <div className={c.chips}>
            {conv.origin ? (
              <Link
                href={
                  conv.origin.kind === "persona"
                    ? personaSessionHref(conv.origin.session)
                    : agentSessionHref(conv.origin.session)
                }
                prefetch={false}
                className={styles.chip}
              >
                {conv.origin.kind === "persona" ? "de una corrida de personas" : "de una sesión de agente"}
              </Link>
            ) : (
              <span className={styles.flag}>chat manual</span>
            )}
          </div>
          <dl className={c.counts}>
            <div className={c.count}>
              <dt>turnos</dt>
              <dd>{conv.n_turns}</dd>
            </div>
          </dl>
          <div className={c.cardActions}>
            <Link
              href={chatConversationHref(conv.conversation_id)}
              prefetch={false}
              className={c.primary}
              aria-label={`Abrir la conversación ${conv.title}`}
            >
              Abrir
              <IconArrowRight />
            </Link>
            <span className={c.sub}>{conv.conversation_id}</span>
          </div>
        </li>
      ))}
    </ul>
  );
}
