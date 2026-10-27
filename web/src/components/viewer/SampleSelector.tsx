"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useRef, type FormEvent } from "react";
import { runHref } from "@/lib/routes";
import { sampleCommitTarget, sampleKeyDirection, SAMPLE_KEYS, type SampleNav } from "@/lib/runs/sampleNav";
import { isEditable } from "./isEditable";
import styles from "./SampleSelector.module.css";

type Props = { runId: string; nav: SampleNav };

/** Set by the dropdown's commit and read by the next selector to mount: the page keys the viewer
 * by sample, so the whole selector (and the focus in it) is replaced on a navigation. */
let restoreFocus = false;

/** Previous / next and a dropdown over the run's finished samples. The caller renders it only
 * when `sampleNav` returned a value, so a one-sample run shows nothing new. Each choice is a
 * navigation to `/runs/[runId]/[sampleId]`; the page keys the viewer by sample, so the forward
 * starts again at 1.
 *
 * The dropdown is a native select with an explicit "Ir" button (a form submit), not an
 * onChange navigation: Chrome on Windows fires `change` on each ArrowDown of a closed select
 * (measured by the final review, n = 1), so navigating on change would push a route per key and
 * remount the viewer under the user's hands (WCAG 3.2.2, change on input). Pills and P / N stay
 * one-step shortcuts. After a commit, focus returns to the new page's dropdown. Keys: P and N (letters, so they never meet the timeline's arrows, Home, End
 * and Space). */
export function SampleSelector({ runId, nav }: Props) {
  const router = useRouter();
  const { options, index, prev, next } = nav;
  const current = options[index];
  const selectRef = useRef<HTMLSelectElement>(null);

  useEffect(() => {
    if (!restoreFocus) return;
    restoreFocus = false;
    selectRef.current?.focus();
  }, []);

  function commit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const target = sampleCommitTarget(new FormData(event.currentTarget).get("sample"), options, current);
    if (target === null) return;
    restoreFocus = true;
    router.push(runHref(runId, target));
  }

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
      <form className={styles.pick} onSubmit={commit}>
        <label className={styles.pickLabel}>
          <span className={styles.label}>Muestra</span>
          <select
            ref={selectRef}
            name="sample"
            key={current}
            className={styles.select}
            defaultValue={current}
          >
            {options.map((id) => (
              <option key={id} value={id}>
                {id}
              </option>
            ))}
          </select>
        </label>
        <button type="submit" className="pill" title="Ir a la muestra elegida">
          Ir
        </button>
        <span className={styles.count}>
          {index + 1} de {options.length}
        </span>
      </form>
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
