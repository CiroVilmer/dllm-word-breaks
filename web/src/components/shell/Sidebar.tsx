import { runHref, runPrefix } from "@/components/runs/links";
import type { GroupSummary, Loaded } from "@/lib/api/client";
import { apiForServer, load } from "@/lib/api/client";
import { runLabels } from "@/lib/trace/planner";
import { NavLink } from "./NavLink";
import { SidebarFrame } from "./SidebarFrame";

export async function Sidebar() {
  const groups = await load(() => apiForServer().listGroups());
  return (
    <SidebarFrame>
      <button type="button" className="pill" disabled>
        Nuevo pedido · etapa 2
      </button>
      {groups.ok ? <GroupNav groups={groups.data} /> : <SidebarFailure failure={groups} />}
    </SidebarFrame>
  );
}

function SidebarFailure({ failure }: { failure: Extract<Loaded<unknown>, { ok: false }> }) {
  return (
    <p className="sidebar-note" role="status">
      {failure.status === null
        ? "Sin conexión con la API local."
        : `La API respondió ${failure.status}.`}
    </p>
  );
}

function GroupNav({ groups }: { groups: GroupSummary[] }) {
  if (groups.length === 0) {
    return <p className="sidebar-note">Todavía no hay corridas.</p>;
  }
  return (
    <nav aria-label="Corridas por grupo">
      <ul>
        {groups.map((group, index) => (
          <li key={group.group_key}>
            <span id={`side-group-${index}`} className="side-group" title={group.prompt_preview}>
              {group.prompt_preview}
            </span>
            <GroupRuns group={group} labelId={`side-group-${index}`} />
          </li>
        ))}
      </ul>
    </nav>
  );
}

function GroupRuns({ group, labelId }: { group: GroupSummary; labelId: string }) {
  const labels = runLabels(group.runs);
  return (
    <ul aria-labelledby={labelId}>
      {group.runs.map((run, index) => (
        <li key={run.run_id}>
          {run.sample_ids.length > 0 ? (
            <NavLink href={runHref(run.run_id, run.sample_ids[0])} activePrefix={runPrefix(run.run_id)}>
              {labels[index]}
            </NavLink>
          ) : (
            <span className="side-link">{labels[index]}</span>
          )}
        </li>
      ))}
    </ul>
  );
}
