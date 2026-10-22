import { notFound } from "next/navigation";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { Notice } from "@/components/shell/Notice";
import { RunViewer } from "@/components/viewer/RunViewer";
import { apiForServer, load } from "@/lib/api/client";
import { decodeSegment } from "@/lib/routes";
import { revealIndex } from "@/lib/trace/canvas";

export default async function RunPage(props: PageProps<"/runs/[runId]/[sampleId]">) {
  // params is a Promise in this Next version (docs: 03-layouts-and-pages.md, PageProps helper) and
  // arrives still percent-encoded (see lib/routes.ts), while the API client encodes ids itself.
  const params = await props.params;
  const runId = decodeSegment(params.runId);
  const sampleId = decodeSegment(params.sampleId);
  const bundle = await load(() => apiForServer().getSample(runId, sampleId));
  if (!bundle.ok) {
    if (bundle.status === 404) notFound();
    return <LoadFailure failure={bundle} />;
  }
  try {
    revealIndex(bundle.data.steps);
  } catch (error) {
    return (
      <div className="page">
        <Notice
          title="La traza es inconsistente"
          detail={error instanceof Error ? error.message : String(error)}
        >
          <p>Una posición figura revelada más de una vez, así que no se puede armar el canvas.</p>
        </Notice>
      </div>
    );
  }
  return <RunViewer bundle={bundle.data} />;
}
