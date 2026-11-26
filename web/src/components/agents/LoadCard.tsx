import { Stat } from "./Stat";
import styles from "./Sessions.module.css";

type Block = Record<string, unknown>;

function block(load: Block, key: string): Block {
  const value = load[key];
  return value && typeof value === "object" ? (value as Block) : {};
}

/** The load metrics of a simulated-users run, as `load.json` holds them (computed in Python),
 * with their n and the exploratory note. */
export function LoadCard({ load }: { load: Block }) {
  const requests = block(load, "requests");
  const wait = block(load, "queue_wait_s");
  const batch = block(load, "batch_size");
  const throughput = block(load, "throughput");
  const server = block(load, "server");
  const views: [string, string][] = [
    ["orchestrator_wall", "toda la corrida"],
    ["server_span", "del primer pedido a la última respuesta"],
    ["server_busy", "tiempo ocupado del servidor"],
  ];
  return (
    <div className={styles.section}>
      <h2 className={styles.sectionTitle}>Carga del servidor</h2>
      <p className={styles.meta}>{String(load.note ?? "")}</p>
      {server.batched_warning ? (
        <p className={styles.flag} data-tone="error">
          el modelo del servidor no hace batching: estos números dicen poco
        </p>
      ) : null}
      <div className={styles.grid}>
        <Stat label="Pedidos enviados" value={requests.posted} />
        <Stat label="Respondidos (ok / error)" value={`${requests.ok ?? "—"} / ${requests.error ?? "—"}`} />
        <Stat label="Sin respuesta" value={requests.missing} />
        <Stat label={`Espera en cola p50 / p90 / max (s, n = ${wait.n ?? 0})`} value={`${fmt(wait.p50)} / ${fmt(wait.p90)} / ${fmt(wait.max)}`} />
        <Stat label={`Tamaño de batch medio / max (n = ${batch.n_batches ?? 0} batches)`} value={`${fmt(batch.mean)} / ${fmt(batch.max)}`} />
        {views.map(([key, label]) => {
          const view = block(throughput, key);
          return (
            <Stat
              key={key}
              label={`Tokens por segundo, ${label} (n = ${view.n ?? 0})`}
              value={view.tokens_per_s}
            />
          );
        })}
      </div>
    </div>
  );
}

function fmt(value: unknown): string {
  return typeof value === "number" ? (Number.isInteger(value) ? String(value) : value.toFixed(2)) : "—";
}
