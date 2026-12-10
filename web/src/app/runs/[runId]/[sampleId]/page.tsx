import { notFound } from "next/navigation";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { Notice } from "@/components/shell/Notice";
import { RunViewer } from "@/components/viewer/RunViewer";
import { apiForServer, load } from "@/lib/api/client";
import { compareHrefForGroup, decodeSegment } from "@/lib/routes";
import { runsToCompare } from "@/lib/runs/selection";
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
    return <LoadFailure failure={bundle} level={1} />;
  }
  try {
    revealIndex(bundle.data.steps);
  } catch (error) {
    return (
      <div className="page">
        <Notice
          level={1}
          title="La traza es inconsistente"
          detail={error instanceof Error ? error.message : String(error)}
        >
          <p>Una posición figura revelada más de una vez, así que no se puede armar el canvas.</p>
        </Notice>
      </div>
    );
  }
  // The comparator link is a convenience: when the groups cannot be read, the viewer still opens.
  const groups = await load(() => apiForServer().listGroups());
  const isThisRun = (run: { run_id: string }) => run.run_id === runId;
  const group = groups.ok ? groups.data.find((candidate) => candidate.runs.some(isThisRun)) : undefined;
  // Without repeated planners, as in /compare, unless that would leave this run out.
  const picked = runsToCompare(group?.runs ?? []);
  const compared = picked.some(isThisRun) ? picked : (group?.runs ?? []);
  const compareHref = compareHrefForGroup(compared.map((run) => run.run_id));
  // Keyed by sample: moving to another sample of the run starts the forward at 1 again.
  return <RunViewer key={`${runId}/${sampleId}`} bundle={bundle.data} compareHref={compareHref} />;
}
