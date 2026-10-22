"use client";

import { useEffect, useRef } from "react";
import type { SampleBundle } from "@/lib/api/client";
import { showWhitespace } from "@/lib/format";

type Prompt = SampleBundle["prompt"];

/** Marks the strip with data-scrollable / data-at-end for the CSS fade at the cut. Set on the
 * element directly (no React state), so a scroll does not re-render the prompt. */
function syncScrollMarks(element: HTMLElement): void {
  const overflow = element.scrollHeight - element.clientHeight;
  element.dataset.scrollable = overflow > 1 ? "true" : "false";
  element.dataset.atEnd = element.scrollTop >= overflow - 1 ? "true" : "false";
}

/** A newline token keeps its line break and also shows a glyph, so it is not invisible. */
function markNewlines(text: string): string {
  return text.replace(/\n/g, "↵\n");
}

/** The full prompt that entered the model, as mono running text with a thin separator between
 * tokens. Only added tokens (special or not, such as <think>) are pills; the raw piece is in the
 * tooltip. A long prompt scrolls inside its own region (focusable, so the keyboard reaches it) and
 * fades at the cut while there is more below. */
export function PromptStrip({ prompt }: { prompt: Prompt }) {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const element = ref.current;
    if (!element) return undefined;
    syncScrollMarks(element);
    const observer = new ResizeObserver(() => syncScrollMarks(element));
    observer.observe(element);
    return () => observer.disconnect();
  }, [prompt]);

  return (
    <div
      ref={ref}
      className="prompt-strip"
      role="region"
      tabIndex={0}
      aria-label={`Prompt completo que entró al modelo, ${prompt.display.length} tokens`}
      onScroll={(event) => syncScrollMarks(event.currentTarget)}
    >
      {prompt.display.map((text, index) => (
        <span
          key={index}
          className={prompt.is_special[index] ? "token-pill token-pill-special" : "prompt-token"}
          title={`pieza cruda: ${prompt.pieces[index]}`}
        >
          {prompt.is_special[index] ? showWhitespace(text) : markNewlines(text)}
        </span>
      ))}
    </div>
  );
}
