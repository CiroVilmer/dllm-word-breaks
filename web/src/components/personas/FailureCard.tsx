import { Stat } from "@/components/agents/Stat";
import styles from "@/components/agents/Sessions.module.css";
import type { FailureSummary } from "@/lib/personas/failures";

const pct = (n: number, d: number) => (d > 0 ? ` (${Math.round((100 * n) / d)} %)` : "");

/** The automatic failure counts of a persona session (`personas.py failures`, computed in Python),
 * with the caveat that no human reviewed them. */
export function FailureCard({ summary }: { summary: FailureSummary }) {
  return (
    <div className={styles.section}>
      <h2 className={styles.sectionTitle}>Fallas detectadas</h2>
      <p className={styles.meta}>
        {summary.note ??
          "detectores automáticos, sin revisión humana: no ven errores de contenido (datos falsos, incoherencias)"}
        . Una respuesta puede tener varias marcas.
      </p>
      <div className={styles.grid}>
        <Stat
          label={`Respuestas con alguna marca (n = ${summary.scored} con traza)`}
          value={`${summary.flagged}${pct(summary.flagged, summary.scored)}`}
        />
        {summary.byKind.map((k) => (
          <Stat key={k.kind} label={k.name} value={`${k.count}${pct(k.count, summary.scored)}`} />
        ))}
        <Stat
          label={`Mensajes de persona que copian al modelo (n = ${summary.personaMessages})`}
          value={summary.personaFlagged}
        />
      </div>
      {summary.byLang.length > 0 ? (
        <p className={styles.meta}>
          Por idioma:{" "}
          {summary.byLang
            .map(
              (l) =>
                `${l.lang}: ${l.flagged} de ${l.replies} marcadas (${l.byKind.map((k) => `${k.name} ${k.count}`).join(", ") || "ninguna"})`,
            )
            .join(" · ")}
        </p>
      ) : null}
      {summary.replies > summary.scored ? (
        <p className={styles.meta}>
          {summary.replies - summary.scored} respuesta(s) sin traza en el chat store: no se pudieron revisar.
        </p>
      ) : null}
    </div>
  );
}
