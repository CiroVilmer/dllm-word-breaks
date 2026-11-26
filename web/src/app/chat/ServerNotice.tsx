import { Notice } from "@/components/shell/Notice";

/** Shown when /api/chat/info does not answer: no chat model is loaded. */
export function ServerNotice() {
  return (
    <Notice title="No hay un modelo de chat cargado" tone="info">
      <p>
        Las conversaciones guardadas se pueden leer igual. Para chatear, arrancá el servidor con un
        modelo: <code>uv run python scripts/serve.py --chat-model fast-dllm-v2-1.5b</code>. Eso
        carga el modelo en la GPU (compartida): preguntá al grupo antes.
      </p>
    </Notice>
  );
}
