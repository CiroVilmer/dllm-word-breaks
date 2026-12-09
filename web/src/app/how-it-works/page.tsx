import { LoadFailure } from "@/components/shell/LoadFailure";
import { AutoReload } from "@/components/walkthrough/AutoReload";
import { WalkthroughPlayer } from "@/components/walkthrough/WalkthroughPlayer";
import { apiForServer, load, type ScenarioId } from "@/lib/api/client";
import { standOrder } from "@/lib/walkthrough/player";

const SCENARIOS: readonly ScenarioId[] = ["agent", "personas", "mcp"];

const first = (v: string | string[] | undefined) => (Array.isArray(v) ? v[0] : v);

export default async function HowItWorksPage(props: {
  searchParams: Promise<{ [key: string]: string | string[] | undefined }>;
}) {
  const search = await props.searchParams;
  // `?auto=1`: booth mode (autoplay, loop). `?scenario=agent|personas|mcp`: the one to open.
  const stand = first(search.auto) === "1";
  const asked = first(search.scenario);
  const scenario = SCENARIOS.find((id) => id === asked);
  const walkthrough = await load(() => apiForServer().getWalkthrough());
  // Booth mode must recover without anyone at the laptop: with the API down or nothing to loop
  // over, the page reloads itself every 30 s.
  const stuck = !walkthrough.ok || standOrder(walkthrough.data).length === 0;
  return (
    <div className="page page-wide">
      <header className="page-head">
        <h1 className="page-title">Cómo funciona</h1>
        <p className="page-sub">
          Sesiones grabadas de nuestro sistema, repetidas paso a paso sobre el diagrama: quién habla
          con quién, qué herramienta se usa y qué concepto aparece en cada momento.
        </p>
      </header>
      {walkthrough.ok ? (
        <WalkthroughPlayer walkthrough={walkthrough.data} stand={stand} initial={{ scenario }} />
      ) : (
        <LoadFailure failure={walkthrough} />
      )}
      {stand && stuck ? <AutoReload everyMs={30000} /> : null}
    </div>
  );
}
