"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect } from "react";
import { runHref } from "@/lib/routes";
import { sampleKeyDirection, SAMPLE_KEYS, type SampleNav } from "@/lib/runs/sampleNav";
import styles from "./SampleSelector.module.css";

type Props = { runId: string; nav: SampleNav };

/** Text-entry targets and the dropdown keep their keys (same guard as useTimelineKeys). */
function isEditable(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable) return true;
  return target.matches("textarea, select, input:not([type='range'], [type='button'], [type='checkbox'], [type='radio'])");
}

/** Previous / next and a dropdown over the run's finished samples. The caller renders it only
 * when `sampleNav` returned a value, so a one-sample run shows nothing new. Each choice is a
 * navigation to `/runs/[runId]/[sampleId]`; the page keys the viewer by sample, so the forward
 * starts again at 1. Keys: P and N (letters, so they never meet the timeline's arrows, Home, End
 * and Space). */
export function SampleSelector({ runId, nav }: Props) {
  const router = useRouter();
  const { options, index, prev, next } = nav;

  useEffect(() => {
    function handle(event: KeyboardEvent) {
      if (isEditable(event.target)) return;
      const direction = sampleKeyDirection(event);
      const target = direction === "prev" ? prev : direction === "next" ? next : null;
      if (target === null) return;
      event.preventDefault();
      router.push(runHref(runId, target));
    }
    window.addEventListener("keydown", handle);
    return () => window.removeEventListener("keydown", handle);
  }, [router, runId, prev, next]);

  return (
    <nav className={styles.selector} aria-label="Muestras de la corrida">
      {prev !== null ? (
        <Link
          className="pill"
          href={runHref(runId, prev)}
          prefetch={false}
          aria-keyshortcuts={SAMPLE_KEYS.prev}
          title={`Muestra anterior (${SAMPLE_KEYS.prev.toUpperCase()})`}
        >
          ‹ Anterior
        </Link>
      ) : (
        <span className={`pill ${styles.off}`} aria-disabled="true">
          ‹ Anterior
        </span>
      )}
      <label className={styles.pick}>
        <span className={styles.label}>Muestra</span>
        <select
          className={styles.select}
          value={options[index]}
          onChange={(event) => router.push(runHref(runId, event.target.value))}
        >
          {options.map((id) => (
            <option key={id} value={id}>
              {id}
            </option>
          ))}
        </select>
        <span className={styles.count}>
          {index + 1} de {options.length}
        </span>
      </label>
      {next !== null ? (
        <Link
          className="pill"
          href={runHref(runId, next)}
          prefetch={false}
          aria-keyshortcuts={SAMPLE_KEYS.next}
          title={`Muestra siguiente (${SAMPLE_KEYS.next.toUpperCase()})`}
        >
          Siguiente ›
        </Link>
      ) : (
        <span className={`pill ${styles.off}`} aria-disabled="true">
          Siguiente ›
        </span>
      )}
    </nav>
  );
}
