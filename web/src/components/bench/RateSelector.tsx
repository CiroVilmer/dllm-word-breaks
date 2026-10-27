import Link from "next/link";
import { RATES, type RateKey } from "@/lib/bench/rates";
import { benchmarkHref } from "@/lib/routes";
import styles from "./RateSelector.module.css";

/** The five rates as links (`?rate=`), so a chosen rate survives a reload and can be shared.
 * Token-level (ocurrencias) and type-level (tipos) rates are both offered. Server Component. */
export function RateSelector({ exp, rate }: { exp: string; rate: RateKey }) {
  return (
    <nav className={styles.selector} aria-label="Tasa">
      <ul>
        {RATES.map((entry) => (
          <li key={entry.key}>
            <Link
              href={benchmarkHref(exp, entry.key)}
              prefetch={false}
              scroll={false}
              replace
              className={styles.option}
              aria-current={entry.key === rate ? "true" : undefined}
            >
              {entry.label}
            </Link>
          </li>
        ))}
      </ul>
    </nav>
  );
}
