import type { Loaded } from "@/lib/api/client";
import { Notice } from "./Notice";

type Failure = Extract<Loaded<unknown>, { ok: false }>;

/** What a failed API request shows: "no connection" when the API is not running at all, or the
 * API's own status and detail otherwise. */
export function LoadFailure({ failure }: { failure: Failure }) {
  if (failure.status === null) {
    return (
      <Notice title="No hay conexión con la API local" detail={failure.message}>
        <p>
          Iniciala con <code>uv run python scripts/serve.py</code> (127.0.0.1:8000).
        </p>
      </Notice>
    );
  }
  return <Notice title={`La API respondió ${failure.status}`} detail={failure.message} />;
}
