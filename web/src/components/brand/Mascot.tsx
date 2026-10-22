import type { CSSProperties } from "react";
import {
  GRID_H,
  GRID_W,
  MASCOT_CELLS,
  type MascotCell,
} from "@/lib/brand/mascot";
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
const UNMASK_START_MS = 3200;
const UNMASK_STAGGER_MS = 3600;
/** Half the gap between neighbouring cells, in cell units (gap = 8%). */
const INSET = 0.04;
const CELL = 1 - 2 * INSET;
const MASK_STROKE = 0.1;

const BODY = MASCOT_CELLS.filter((c) => c.kind === "body");
const MASKED = MASCOT_CELLS.filter((c) => c.kind === "masked");
const EYES = MASCOT_CELLS.filter((c) => c.kind === "eye");

function cellVars(c: MascotCell): CSSProperties {
  return {
    "--d": `${c.order * STEP_MS}ms`,
    "--rd": `${c.ring * RIPPLE_MS}ms`,
  } as CSSProperties;
}

/**
 * Original cell creature: its body is made of cells that unmask in a seeded,
 * non-sequential order. Two cells stay frosted ("masked") and are revealed
 * now and then. Pure CSS motion (transform and opacity), no JS state.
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
            x={c.x + INSET}
            y={c.y + INSET}
            width={CELL}
            height={CELL}
            rx={0.12}
            style={cellVars(c)}
          />
        ))}
        {MASKED.map((c, i) => (
          <g
            key={`m${c.x}-${c.y}`}
            className={styles.cell}
            style={
              {
                ...cellVars(c),
                "--ud": `${UNMASK_START_MS + i * UNMASK_STAGGER_MS}ms`,
              } as CSSProperties
            }
          >
            <rect
              className={styles.maskBase}
              x={c.x + INSET + MASK_STROKE / 2}
              y={c.y + INSET + MASK_STROKE / 2}
              width={CELL - MASK_STROKE}
              height={CELL - MASK_STROKE}
              rx={0.1}
              strokeWidth={MASK_STROKE}
            />
            <rect
              className={`${styles.maskFill} ${styles[`tone-${c.tone}`]}`}
              x={c.x + INSET}
              y={c.y + INSET}
              width={CELL}
              height={CELL}
              rx={0.12}
            />
          </g>
        ))}
        {EYES.map((c) => (
          <rect
            key={`e${c.x}-${c.y}`}
            className={styles.eye}
            x={c.x + 0.2}
            y={c.y + 0.16}
            width={0.6}
            height={1.68}
            rx={0.1}
            style={{ "--d": `${c.order * STEP_MS}ms` } as CSSProperties}
          />
        ))}
      </g>
    </svg>
  );
}
