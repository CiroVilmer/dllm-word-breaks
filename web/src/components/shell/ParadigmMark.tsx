import { AR_TITLE, paradigmLabel } from "@/lib/theme/label";

/** The "AR" chip after a model name, for an autoregressive model; nothing for any other paradigm
 * or an unknown one. Neutral chip: the hue stays with the model (Data-Only Hue Rule). */
export function ParadigmMark({ paradigm }: { paradigm: string | null | undefined }) {
  const mark = paradigmLabel(paradigm);
  if (mark === null) return null;
  return (
    <span className="chip" title={AR_TITLE}>
      {mark}
    </span>
  );
}
