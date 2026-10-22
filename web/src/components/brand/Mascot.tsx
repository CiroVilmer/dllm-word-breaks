import type { CSSProperties } from "react";
import { GRID_H, GRID_W, MASCOT_CELLS } from "@/lib/brand/mascot";
import styles from "./Mascot.module.css";

type Props = {
  size?: number;
  state?: "idle" | "busy";
  className?: string;
  /** Accessible name; ignored when `decorative`. */
  "aria-label"?: string;
  /** Hide from assistive tech (e.g. next to a visible wordmark). */
  decorative?: boolean;
};

const STEP_MS = 38;
const RIPPLE_MS = 70;
const GAP = 0.09;

const BODY = MASCOT_CELLS.filter((c) => !c.eye);
const EYES = MASCOT_CELLS.filter((c) => c.eye);

/**
 * Original cell creature: its body is made of cells that unmask in a seeded,
 * non-sequential order. Pure CSS motion (transform and opacity), no JS state.
 */
export function Mascot({
  size = 28,
  state = "idle",
  className,
  "aria-label": label = "dllm-planners",
  decorative = false,
}: Props) {
  const a11y = decorative
    ? ({ "aria-hidden": true } as const)
    : ({ role: "img", "aria-label": label } as const);
  const root = [styles.root, state === "busy" ? styles.busy : "", className]
    .filter(Boolean)
    .join(" ");
  return (
    <svg
      {...a11y}
      className={root}
      width={size}
      height={(size * GRID_H) / GRID_W}
      viewBox={`0 0 ${GRID_W} ${GRID_H}`}
      focusable="false"
    >
      <g className={styles.body}>
        {BODY.map((c) => (
          <rect
            key={`${c.x}-${c.y}`}
            className={`${styles.cell} ${styles[`tone-${c.tone}`]}`}
            x={c.x + GAP}
            y={c.y + GAP}
            width={1 - 2 * GAP}
            height={1 - 2 * GAP}
            rx={0.2}
            style={
              {
                "--d": `${c.order * STEP_MS}ms`,
                "--rd": `${c.ring * RIPPLE_MS}ms`,
              } as CSSProperties
            }
          />
        ))}
        {EYES.map((c) => (
          <rect
            key={`e${c.x}-${c.y}`}
            className={styles.eye}
            x={c.x + 0.27}
            y={c.y + 0.14}
            width={0.46}
            height={0.72}
            rx={0.23}
            style={{ "--d": `${c.order * STEP_MS}ms` } as CSSProperties}
          />
        ))}
      </g>
    </svg>
  );
}
