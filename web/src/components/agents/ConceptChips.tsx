import Link from "next/link";
import type { ConceptOut } from "@/lib/api/client";
import { conceptLabel } from "@/lib/agents/format";
import styles from "./Sessions.module.css";

/** The agentic-AI concepts an event shows (tagged by the API), each linking to the concept map. */
export function ConceptChips({ ids, concepts }: { ids: readonly string[]; concepts: readonly ConceptOut[] }) {
  if (ids.length === 0) return null;
  return (
    <ul className={styles.chips} aria-label="Conceptos">
      {ids.map((id) => (
        <li key={id}>
          <Link href={`/concepts#${id}`} prefetch={false} className={styles.chip}>
            {conceptLabel(id, concepts)}
          </Link>
        </li>
      ))}
    </ul>
  );
}
