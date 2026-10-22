import Link from "next/link";
import type { GroupSummary } from "@/lib/api/client";
import { apiForServer, load } from "@/lib/api/client";

// Run ids and sample ids can contain "#" and "@" (group keys do), so they are encoded in paths.
function runHref(runId: string, sampleId: string): string {
  return `/runs/${encodeURIComponent(runId)}/${encodeURIComponent(sampleId)}`;
}

export async function Sidebar() {
  const groups = await load(() => apiForServer().listGroups());
  return (
    <aside className="sidebar" aria-label="Grupos de corridas">
      <Link href="/" className="brand">
        <span className="orb" aria-hidden="true" />
        dllm-planners
      </Link>
      <button type="button" className="pill" disabled>
        Nuevo pedido · etapa 2
      </button>
      {groups.ok ? (
        <GroupNav groups={groups.data} />
      ) : (
        <p className="sidebar-note">Sin conexión con la API local.</p>
      )}
    </aside>
  );
}

function GroupNav({ groups }: { groups: GroupSummary[] }) {
  if (groups.length === 0) {
    return <p className="sidebar-note">Todavía no hay corridas.</p>;
  }
  return (
    <nav aria-label="Corridas por grupo">
      <ul>
        {groups.map((group) => (
          <li key={group.group_key}>
            <span className="side-group">{group.prompt_preview}</span>
            <ul>
              {group.runs.map((run) => (
                <li key={run.run_id}>
                  {run.sample_ids.length > 0 ? (
                    <Link href={runHref(run.run_id, run.sample_ids[0])} prefetch={false}>
                      {run.planner_name}
                    </Link>
                  ) : (
                    <span>{run.planner_name}</span>
                  )}
                </li>
              ))}
            </ul>
          </li>
        ))}
      </ul>
    </nav>
  );
}
