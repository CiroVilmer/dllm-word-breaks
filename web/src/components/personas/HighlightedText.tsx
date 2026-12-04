import { KIND_NAMES, segments, type Range } from "@/lib/personas/failures";
import styles from "./Replay.module.css";

/** A reply or persona message with each automatic flag highlighted in place (positions computed in
 * Python, failures.json). `cut`: the reply hit the token limit, shown with ✂ at the end. */
export function HighlightedText({ text, ranges, cut = false }: { text: string; ranges: Range[]; cut?: boolean }) {
  return (
    <p className={styles.content}>
      {segments(text, ranges).map((seg, i) =>
        seg.kinds.length === 0 ? (
          <span key={i}>{seg.text}</span>
        ) : (
          <mark
            key={i}
            className={styles.hl}
            data-kind={seg.kinds[seg.kinds.length - 1]}
            data-stack={seg.kinds.length > 1 ? "yes" : undefined}
            title={`${seg.labels.join(" · ")} (detector automático, sin revisión humana)`}
          >
            {seg.text}
          </mark>
        ),
      )}
      {cut ? (
        <mark className={styles.hl} data-kind="limit" title="Cortada en el límite de tokens: el modelo no terminó">
          {" "}✂ cortada
        </mark>
      ) : null}
    </p>
  );
}

const LEGEND = ["broken_word", "loop", "wrong_language", "persona_echo", "limit"] as const;

/** What each highlight colour means. */
export function HighlightLegend() {
  return (
    <p className={styles.legend} aria-label="Leyenda de los resaltados">
      Resaltados de los detectores:{" "}
      {LEGEND.map((k) => (
        <mark key={k} className={styles.hl} data-kind={k}>
          {KIND_NAMES[k]}
        </mark>
      ))}
    </p>
  );
}
