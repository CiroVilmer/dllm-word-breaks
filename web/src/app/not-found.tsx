import type { Metadata } from "next";
import Link from "next/link";

export const metadata: Metadata = {
  title: "No encontrado · dllm-planners",
};

/** Shown for unknown paths and for notFound() (a run or sample the API does not have). */
export default function NotFound() {
  return (
    <div className="page not-found">
      <span className="orb orb-large" aria-hidden="true" />
      <h1 className="page-title">No encontramos esa página</h1>
      <p className="not-found-copy">
        Puede que la corrida ya no esté en <code>runs/</code>, o que el enlace tenga un error. Las
        corridas que sí existen están en la lista.
      </p>
      <Link className="pill" href="/">
        Volver a las corridas
      </Link>
    </div>
  );
}
