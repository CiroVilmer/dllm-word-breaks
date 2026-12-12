import { CompareView, type CompareEntry } from "@/components/compare/CompareView";
import { GroupChooser } from "@/components/runs/GroupChooser";
import { LoadFailure } from "@/components/shell/LoadFailure";
import { Notice } from "@/components/shell/Notice";
import { apiForServer, load } from "@/lib/api/client";
import { revealIndex } from "@/lib/trace/canvas";

export default async function ComparePage(props: PageProps<"/compare">) {
  const { runs, sample } = await props.searchParams;
  // Only a non-empty string is a sample; the API answers 400 to an empty one.
  const sampleId = typeof sample === "string" && sample.length > 0 ? sample : undefined;
  const ids = (typeof runs === "string" ? runs : "")
    .split(",")
    .map((id) => id.trim())
    .filter((id) => id.length > 0);
  if (ids.length < 2) {
    // No (or a single) run id: offer the groups that can be compared instead of an error.
    const groups = await load(() => apiForServer().listGroups());
    return (
      <div className="page">
        <h1 className="page-title">Comparar</h1>
        {groups.ok ? <GroupChooser groups={groups.data} /> : <LoadFailure failure={groups} />}
      </div>
    );
  }
  const comparison = await load(() => apiForServer().compare(ids, sampleId));
  if (!comparison.ok) {
    if (comparison.status === null) {
      return (
        <div className="page">
          <LoadFailure level={1} failure={comparison} />
        </div>
      );
    }
    return (
      <div className="page">
        <Notice level={1} title="No se puede comparar" detail={comparison.message} />
      </div>
    );
  }
  const bundles = await Promise.all(
    comparison.data.runs.map((row) =>
      load(() => apiForServer().getSample(row.run_id, row.sample_id)),
    ),
  );
  const failure = bundles.find((item) => !item.ok);
  if (failure && !failure.ok) {
    return (
      <div className="page">
        <LoadFailure level={1} failure={failure} />
      </div>
    );
  }
  const entries: CompareEntry[] = comparison.data.runs.flatMap((row, index) => {
    const bundle = bundles[index];
    return bundle.ok ? [{ row, bundle: bundle.data }] : [];
  });
  for (const entry of entries) {
    try {
      revealIndex(entry.bundle.steps);
    } catch (error) {
      return (
        <div className="page">
          <Notice
            level={1}
            title="Una traza es inconsistente"
            detail={error instanceof Error ? error.message : String(error)}
          >
            <p>
              La corrida <code>{entry.row.run_id}</code> revela una posición más de una vez; no se
              puede armar su canvas.
            </p>
          </Notice>
        </div>
      );
    }
  }
  const { differing, prompt_preview: prompt } = comparison.data;
  return <CompareView entries={entries} differing={differing} prompt={prompt} />;
}
