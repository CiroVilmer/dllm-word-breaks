import Link from "next/link";
import type { TextSpan } from "@/lib/bench/highlight";
import {
  formatCount,
  formatTokensPerStep,
  NFE_DECODE_LABEL,
  NFE_DECODE_TITLE,
  TOK_PER_FWD_LABEL,
} from "@/lib/bench/format";
import {
  columnStateLabel,
  columnStateNote,
  highlightSummary,
  highlightTitle,
  revealedOf,
  type ModelGroup,
  type PromptColumn,
} from "@/lib/bench/prompt";
import { runHref } from "@/lib/routes";
import { runHueVar } from "@/lib/theme/hues";
import { AR_CO_REVEAL_NOTE } from "@/lib/bench/highlight";
import { AR_TITLE, paradigmLabel } from "@/lib/theme/label";
import styles from "./PromptCompare.module.css";

const coValue = (value: boolean | null) => (value === true ? "yes" : value === false ? "no" : "unknown");

function Spans({ spans, coReveal }: { spans: readonly TextSpan[]; coReveal: boolean }) {
  return spans.map((span) =>
    span.flag === null ? (
      <span key={span.start}>{span.text}</span>
    ) : (
      <mark
        key={span.start}
        className={styles.word}
        data-flag={span.flag}
        data-co={coReveal ? coValue(revealedOf(span)) : "no"}
        title={coReveal ? highlightTitle(span) : `${highlightTitle(span)} · AR: co-revelación ${AR_CO_REVEAL_NOTE}`}
      >
        {span.text}
      </mark>
    ),
  );
}

function Column({ column, sampleId }: { column: PromptColumn; sampleId: string }) {
  const stateLabel = columnStateLabel(column.state);
  const note = columnStateNote(column.state);
  const seg = column.segmentation;
  return (
    <article className={styles.column} data-state={column.state} aria-label={`${column.model} ${column.setting} semilla ${column.seed}`}>
      <header className={styles.columnHead}>
        <span className={styles.setting}>
          <span className={styles.swatch} style={{ background: runHueVar(column.hue) }} aria-hidden="true" />
          {column.setting}
        </span>
        <span className="chip">semilla {column.seed}</span>
        {paradigmLabel(column.paradigm) !== null ? (
          <span className="chip" title={AR_TITLE}>
            {paradigmLabel(column.paradigm)}
          </span>
        ) : null}
        {column.tag !== null ? <span className="chip">{column.tag}</span> : null}
        {stateLabel !== null ? (
          <span className={styles.state} data-state={column.state}>
            {stateLabel}
          </span>
        ) : null}
      </header>
      {column.totals ? (
        <p className={styles.totals}>
          {formatCount(column.totals.n_kept)} tokens conservados de {formatCount(column.totals.n_generated)} ·{" "}
          <span title={NFE_DECODE_TITLE}>
            {formatCount(column.totals.nfe_decode)} {NFE_DECODE_LABEL}
          </span>{" "}
          · <span title={TOK_PER_FWD_LABEL}>{formatTokensPerStep(column.totals.kept_tokens_per_reveal_fwd)}</span>
        </p>
      ) : null}
      {column.state === "scored" && seg ? (
        <p className={styles.counts}>
          Resaltados: {highlightSummary(seg.counts)}
          {seg.skipped > 0 ? (
            <span className={styles.subtle}>
              {" "}
              · {seg.skipped} filas sin dibujar
              {seg.mismatched > 0 ? ` (${seg.mismatched} no coinciden con el texto)` : ""}
            </span>
          ) : null}
        </p>
      ) : null}
      {seg ? (
        <div className={styles.text}>
          {seg.spans.length > 0 ? <Spans spans={seg.spans} coReveal={column.coReveal} /> : <span className={styles.subtle}>(texto vacío)</span>}
        </div>
      ) : null}
      {note ? <p className={styles.note}>{note}</p> : null}
      {column.error ? (
        <p className={styles.error} lang="en">
          {column.error}
        </p>
      ) : null}
      <footer className={styles.columnFoot}>
        {column.linkable ? (
          <Link href={runHref(column.runId, sampleId)} prefetch={false} className={styles.runLink}>
            Abrir en el visor
            <span className={styles.runId}>{column.runId}</span>
          </Link>
        ) : (
          <span className={`${styles.runId} ${styles.subtle}`}>{column.runId}</span>
        )}
      </footer>
    </article>
  );
}

/** The legend of the highlights: the underline says which flag, the fill says whether the exposure
 * that goes with that flag was co-revealed (lib/bench/prompt.ts, revealedOf). */
export function HighlightLegend() {
  return (
    <ul className={styles.legend} aria-label="Leyenda">
      <li>
        <mark className={styles.word} data-flag="oov" data-co="no">
          subrayado ámbar
        </mark>{" "}
        fuera de vocabulario (OOV)
      </li>
      <li>
        <mark className={styles.word} data-flag="dup" data-co="no">
          subrayado a trazos
        </mark>{" "}
        duplicada (igual a la palabra anterior)
      </li>
      <li>
        <mark className={styles.word} data-flag="both" data-co="no">
          subrayado doble
        </mark>{" "}
        OOV y duplicada
      </li>
      <li>
        <span className={styles.subtle}>solo las palabras de varias piezas pueden ser OOV; en OOV y duplicada, el fondo
        aparece si cualquiera de las dos co-revelaciones se cumple</span>
      </li>
      <li>
        <mark className={styles.word} data-flag="oov" data-co="yes">
          fondo violeta
        </mark>{" "}
        co-revelada: en OOV, dos piezas de la palabra en el mismo forward; en duplicada, el par con la
        anterior comparte un forward
      </li>
      <li>
        <span className={styles.subtle}>
          celdas AR: nunca hay fondo; la co-revelación es {AR_CO_REVEAL_NOTE} (un token por forward), no un efecto
          medido
        </span>
      </li>
      <li>
        <span className={styles.subtle}>sin fondo</span>: no co-revelada, o sin dato (el título de cada
        palabra lo dice)
      </li>
      <li>
        <span className={styles.subtle}>
          {NFE_DECODE_LABEL}: forwards del bucle de decode; tok/fwd: {TOK_PER_FWD_LABEL.toLowerCase()} (tokens
          conservados sobre forwards distintos que revelan alguno, por eso no es tokens sobre {NFE_DECODE_LABEL}). La
          tabla de corridas muestra nfe_total (con prefill y commit).
        </span>
      </li>
    </ul>
  );
}

/** Every cell's output for one prompt, one wrapping row of columns per model. Server Component. */
export function PromptCompare({ groups, sampleId }: { groups: readonly ModelGroup[]; sampleId: string }) {
  return (
    <div className={styles.groups}>
      {groups.map((group, index) => (
        <section key={group.model} className={styles.group} aria-labelledby={`model-${index}`}>
          <h2 id={`model-${index}`} className={styles.groupTitle}>
            <span className={styles.swatch} style={{ background: runHueVar(group.hue) }} aria-hidden="true" />
            {group.model}
            {paradigmLabel(group.paradigm) !== null ? (
              <span className="chip" title={AR_TITLE}>
                {paradigmLabel(group.paradigm)}
              </span>
            ) : null}
            <span className={styles.subtle}> · {group.columns.length} celdas</span>
          </h2>
          <div className={styles.grid}>
            {group.columns.map((column) => (
              <Column key={column.cellId} column={column} sampleId={sampleId} />
            ))}
          </div>
        </section>
      ))}
    </div>
  );
}
