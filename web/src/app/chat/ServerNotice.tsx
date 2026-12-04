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

/** Shown when the server runs `serve.py --chat-stub`: no model, the replies are noise. */
export function StubNotice() {
  return (
    <Notice title="Modo stub: no hay modelo" tone="info">
      <p>
        El servidor corre con <code>--chat-stub</code>: el loop de decodificación y los planners son
        los reales, pero las respuestas son ruido hecho de pedazos de palabras, sin GPU y sin pesos.
        Sirve para probar la página; nada de lo que sale es un dato.
      </p>
    </Notice>
  );
}
