"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import type { SampleBundle } from "@/lib/api/client";
import { generationSummary, visibleToken } from "@/lib/chat/generation";
import { chatRequestHref } from "@/lib/routes";
import styles from "./Conversation.module.css";

export type Latency = { queueS: number; runS: number; batchSize: number };

const fmt = (v: number, digits = 1) => v.toFixed(digits);

/** The body of the panel, built only once the panel is opened (a reply can have hundreds of
 * steps, and a conversation tens of replies). */
function GenerationBody({ bundle, latency, requestId }: Props & { bundle: SampleBundle }) {
  const g = useMemo(() => generationSummary(bundle), [bundle]);
  const [onlyMulti, setOnlyMulti] = useState(g.multiSteps > 0);
  const listed = onlyMulti ? g.steps.filter((s) => s.multi) : g.steps;
  return (
    <div className={styles.genBody}>
      <div className={styles.genStats}>
        <div className={styles.genStat}>
          <span className={styles.genLabel}>Tokens generados</span>
          <span className={styles.genValue}>{g.tokens}</span>
        </div>
        <div className={styles.genStat}>
          <span className={styles.genLabel}>Forward passes (NFE)</span>
          <span className={styles.genValue}>{g.nfe ?? "–"}</span>
        </div>
        <div className={styles.genStat}>
          <span className={styles.genLabel}>Pasos que revelaron tokens</span>
          <span className={styles.genValue}>{g.steps.length}</span>
        </div>
        <div className={styles.genStat} data-tone="co">
          <span className={styles.genLabel}>Pasos con 2 o más tokens (co-reveal)</span>
          <span className={styles.genValue}>
            {g.multiSteps} <span className={styles.genLabel}>({g.multiTokens} tokens)</span>
          </span>
        </div>
        <div className={styles.genStat}>
          <span className={styles.genLabel}>Máximo en un paso</span>
          <span className={styles.genValue}>{g.maxPerStep} tokens</span>
        </div>
        {latency ? (
          <div className={styles.genStat}>
            <span className={styles.genLabel}>Latencia: cola + decodificación</span>
            <span className={styles.genValue}>
              {fmt(latency.queueS)} s + {fmt(latency.runS)} s
            </span>
            <span className={styles.genLabel}>batch de {latency.batchSize} pedidos</span>
          </div>
        ) : null}
      </div>

      <div className={styles.barsWrap}>
        <div
          className={styles.bars}
          role="img"
          aria-label={`Tokens revelados en cada uno de los ${g.steps.length} pasos; ${g.multiSteps} pasos revelaron más de uno`}
        >
          {g.steps.map((s, i) => (
            <span
              key={s.n}
              className={styles.bar}
              data-multi={s.multi ? "true" : undefined}
              style={{ height: `${Math.max(4, g.heights[i] * 100)}%` }}
            />
          ))}
        </div>
        <div className={styles.barsAxis} aria-hidden="true">
          <span>paso 1</span>
          <span>tokens por paso, en orden</span>
          <span>paso {g.steps.length}</span>
        </div>
        <div className={styles.legendRow}>
          <span>
            <span className={styles.swatch} />1 token en el paso
          </span>
          <span>
            <span className={styles.swatch} data-multi="true" />
            2 o más tokens en el mismo paso (co-reveal)
          </span>
        </div>
      </div>

      {g.steps.length > 0 ? (
        <>
          <label className={styles.toggle}>
            <input type="checkbox" checked={onlyMulti} onChange={(e) => setOnlyMulti(e.target.checked)} />
            Mostrar solo los pasos con co-reveal
          </label>
          <ol className={styles.steps} aria-label="Tokens revelados en cada paso" tabIndex={0}>
            {listed.map((s) => (
              <li key={s.n} className={styles.step} data-multi={s.multi ? "true" : undefined}>
                <span className={styles.stepNo}>paso {s.n}</span>
                <span className={styles.stepTokens}>
                  {s.tokens.map((t) => (
                    <span key={t.pos} className={styles.tok} data-stop={t.stop ? "true" : undefined} title={`posición ${t.pos}`}>
                      {visibleToken(t.text)}
                    </span>
                  ))}
                  {s.multi ? <span className={styles.coTag}>· {s.tokens.length} juntos</span> : null}
                </span>
              </li>
            ))}
          </ol>
          <p className={styles.note}>
            «·» marca un espacio y «↵» un salto de línea dentro del token. Los pasos se numeran entre los
            forwards que revelaron algo; el visor muestra además la confianza de cada candidato y por qué se
            eligió.
          </p>
        </>
      ) : null}
      {requestId ? (
        <Link href={chatRequestHref(requestId)} prefetch={false} className={styles.link}>
          Abrir esta respuesta en el visor, forward por forward
        </Link>
      ) : null}
    </div>
  );
}

type Props = {
  bundle: SampleBundle | null | undefined;
  latency?: Latency | null;
  requestId?: string | null;
};

/** "Ver cómo se generó": the forward passes of one reply, from its stored trace. Folded by
 * default; nothing is computed until it is opened. */
export function GenerationPanel({ bundle, latency = null, requestId = null }: Props) {
  const [open, setOpen] = useState(false);
  if (!bundle) return null;
  const nfe = (bundle.result.totals as { nfe_total?: unknown } | undefined)?.nfe_total;
  return (
    <details className={styles.gen} onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary className={styles.summary}>
        Ver cómo se generó
        <span className={styles.genHint}>
          {typeof nfe === "number" ? `${nfe} forward passes · ` : ""}
          {bundle.result.output_ids.length} tokens
        </span>
      </summary>
      {open ? <GenerationBody bundle={bundle} latency={latency} requestId={requestId} /> : null}
    </details>
  );
}

/** A plain-language explainer of forward passes and co-reveals, for people outside the project. */
export function ForwardExplainer({ open = false }: { open?: boolean }) {
  return (
    <details className={styles.explainer} open={open}>
      <summary className={styles.summary}>¿Qué estoy viendo? Forward passes y co-reveal</summary>
      <div className={styles.explainerBody}>
        <p>
          Un modelo de lenguaje <strong>autoregresivo</strong> escribe un token por vez, de izquierda a derecha: hace una pasada completa por la red, un <strong>forward pass</strong>, por
          cada token.
        </p>
        <p>
          Un modelo de <strong>difusión</strong> (dLLM) arranca con la respuesta tapada: cada lugar es una
          máscara (las celdas vacías de la animación). En cada forward pass el modelo predice las posiciones tapadas y un{" "}
          <strong>planner</strong> decide cuáles destapar. Cuando destapa dos o más tokens en el mismo paso, eso
          es un <strong>co-reveal</strong>: es lo que puede ahorrar forward passes frente a un token por pasada.
        </p>
        <p>
          <strong>NFE</strong> es la cantidad de forward passes que costó la respuesta. En la animación, lo que
          acaba de aparecer queda resaltado en violeta; en «Ver cómo se generó» están todos los pasos.
        </p>
        <p>
          Es una repetición de trazas guardadas, no decodificación en vivo. Si destapar varios tokens a la vez
          cambia la calidad del texto (por ejemplo, palabras rotas en español) es justamente lo que estudia el
          proyecto: no está medido en estas conversaciones.
        </p>
      </div>
    </details>
  );
}
