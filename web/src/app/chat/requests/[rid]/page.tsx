import { LoadFailure } from "@/components/shell/LoadFailure";
import { Notice } from "@/components/shell/Notice";
import { RunViewer } from "@/components/viewer/RunViewer";
import { apiForServer, load } from "@/lib/api/client";
import { decodeSegment } from "@/lib/routes";
import { revealIndex } from "@/lib/trace/canvas";

/** One chat reply replayed from the local chat store: works with no chat model loaded. */
export default async function ChatRequestPage(props: PageProps<"/chat/requests/[rid]">) {
  const params = await props.params;
  const requestId = decodeSegment(params.rid);
  const bundle = await load(() => apiForServer().getChatBundle(requestId));
  if (!bundle.ok) {
    if (bundle.status === 404) {
      return (
        <div className="page">
          <Notice level={1} tone="info" title="Esta respuesta no está en el chat store local">
            <p>
              El pedido <code>{requestId}</code> no figura en el chat store que lee esta API. Puede
              venir de otra máquina (por ejemplo la VM) o de otro <code>--chat-dir</code>.
            </p>
          </Notice>
        </div>
      );
    }
    if (bundle.status === 409) {
      return (
        <div className="page">
          <Notice level={1} title="Este pedido falló y no tiene generación" detail={bundle.message} />
        </div>
      );
    }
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
        />
      </div>
    );
  }
  return <RunViewer key={requestId} bundle={bundle.data} compareHref={null} />;
}
