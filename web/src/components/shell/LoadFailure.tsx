import type { Loaded } from "@/lib/api/client";
import { Notice } from "./Notice";

type Failure = Extract<Loaded<unknown>, { ok: false }>;

/** What a failed API request shows: "no connection" when the API is not running at all, or the
 * API's own status and detail otherwise. `level` is the title's heading level (2 under a page
 * title, 1 when the failure is the whole page). */
export function LoadFailure({ failure, level = 2 }: { failure: Failure; level?: 1 | 2 | 3 }) {
  if (failure.status === null) {
    return (
      <Notice level={level} title="No hay conexión con la API local" detail={failure.message}>
        <p>
          Iniciala con <code>uv run python scripts/serve.py</code> (127.0.0.1:8000).
        </p>
      </Notice>
    );
  }
  return (
    <Notice level={level} title={`La API respondió ${failure.status}`} detail={failure.message} />
  );
}
