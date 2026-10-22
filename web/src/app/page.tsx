import { LoadFailure } from "@/components/shell/LoadFailure";
import { GroupList } from "@/components/runs/GroupList";
import { apiForServer, load } from "@/lib/api/client";

export default async function Home() {
  const groups = await load(() => apiForServer().listGroups());
  return (
    <div className="page">
      <h1 className="page-title">Corridas</h1>
      {groups.ok ? <GroupList groups={groups.data} /> : <LoadFailure failure={groups} />}
    </div>
  );
}
