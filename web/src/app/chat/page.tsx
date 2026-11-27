import Link from "next/link";
import styles from "@/components/agents/Sessions.module.css";
import { NewConversationButton } from "@/components/chat/NewConversationButton";
import empty from "@/components/runs/RunsPage.module.css";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { apiForServer, load } from "@/lib/api/client";
import { chatConversationHref } from "@/lib/routes";
import { ServerNotice, StubNotice } from "./ServerNotice";

export default async function ChatPage() {
  const api = apiForServer();
  const [conversations, info] = await Promise.all([
    load(() => api.listChatConversations()),
    load(() => api.chatInfo()),
  ]);
  return (
    <div className="page page-wide">
      <header className="page-head">
        <h1 className="page-title">Chat</h1>
        <p className="page-sub">
          Conversaciones con el servidor de dLLMs. Cada respuesta se puede ver revelándose paso a
          paso en el visor (replay: se genera completa y después se reproduce).
          {info.ok ? ` Modelo cargado: ${info.data.model_key}.` : ""}
        </p>
      </header>
      {info.ok && info.data.stub ? <StubNotice /> : null}
      {info.ok ? <NewConversationButton /> : <ServerNotice />}
      {!conversations.ok ? (
        <LoadFailure failure={conversations} />
      ) : conversations.data.length === 0 ? (
        <div className={empty.empty}>
          <p className={empty.emptyTitle}>Todavía no hay conversaciones en el chat store.</p>
        </div>
      ) : (
        <ul className={`${styles.list} ${styles.section}`}>
          {conversations.data.map((c) => (
            <li key={c.conversation_id} className={styles.card}>
              <div className={styles.head}>
                <Link
                  href={chatConversationHref(c.conversation_id)}
                  prefetch={false}
                  className={`${styles.id} ${styles.link}`}
                >
                  {c.conversation_id}
                </Link>
                <span className={styles.meta}>{c.n_turns} turnos</span>
              </div>
              {c.last_content ? <p className={styles.text}>{c.last_content}</p> : null}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
