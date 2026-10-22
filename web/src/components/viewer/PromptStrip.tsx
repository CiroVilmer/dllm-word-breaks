import type { SampleBundle } from "@/lib/api/client";
import { showWhitespace } from "@/lib/format";

type Prompt = SampleBundle["prompt"];

/** The full prompt that entered the model, token by token. Added tokens (special or not, such as
 * <think>) are pills; the raw piece is only in the tooltip. A long prompt scrolls inside its own
 * region, which is focusable so the keyboard can reach it. */
export function PromptStrip({ prompt }: { prompt: Prompt }) {
  return (
    <div
      className="prompt-strip"
      role="region"
      tabIndex={0}
      aria-label={`Prompt completo que entró al modelo, ${prompt.display.length} tokens`}
    >
      {prompt.display.map((text, index) => (
        <span
          key={index}
          className={prompt.is_special[index] ? "token-pill token-pill-special" : "token-pill"}
          title={`pieza cruda: ${prompt.pieces[index]}`}
        >
          {showWhitespace(text)}
        </span>
      ))}
    </div>
  );
}
