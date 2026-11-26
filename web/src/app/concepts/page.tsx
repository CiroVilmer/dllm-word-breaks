import Link from "next/link";
import styles from "@/components/agents/Sessions.module.css";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { apiForServer, load } from "@/lib/api/client";
import { agentSessionHref, personaSessionHref } from "@/lib/routes";

export default async function ConceptsPage() {
  const concepts = await load(() => apiForServer().listConcepts());
  return (
    <div className="page page-wide">
      <header className="page-head">
        <h1 className="page-title">Conceptos</h1>
        <p className="page-sub">
          Los conceptos de agentic AI que muestra el proyecto: qué es cada uno, dónde vive en el
          código y sesiones guardadas donde se lo ve en acción. La lista la escribimos nosotros a
          partir del diseño del proyecto; falta contrastarla con el programa de la materia.
        </p>
      </header>
      {!concepts.ok ? (
        <LoadFailure failure={concepts} />
      ) : (
        <ul className={styles.list}>
          {concepts.data.map((c) => (
            <li key={c.id} id={c.id} className={styles.card}>
              <div className={styles.head}>
                <h2 className={styles.title}>{c.name_es}</h2>
                {c.name_en !== c.name_es ? <span className={styles.meta}>{c.name_en}</span> : null}
              </div>
              <p className={styles.text}>{c.definition_es}</p>
              <p className={styles.meta}>
                Dónde está:{" "}
                {c.code.map((path) => (
                  <code key={path} className={styles.code}>
                    {path}
                  </code>
                ))}
              </p>
              {c.examples.length === 0 ? (
                <p className={styles.meta}>Todavía no hay sesiones guardadas que lo muestren.</p>
              ) : (
                <p className={styles.meta}>
                  Se ve en:{" "}
                  {c.examples.map((ex) => (
                    <Link
                      key={`${ex.source}/${ex.session_id}`}
                      href={ex.source === "agent" ? agentSessionHref(ex.session_id) : personaSessionHref(ex.session_id)}
                      prefetch={false}
                      className={styles.link}
                    >
                      {ex.session_id} ({ex.n_events} eventos)
                    </Link>
                  ))}
                </p>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
