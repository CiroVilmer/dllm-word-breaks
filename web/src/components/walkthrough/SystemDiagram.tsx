import type { NodeId, StepBatch } from "@/lib/api/client";
import s from "./Walkthrough.module.css";

/** The fixed system diagram of the "Cómo funciona" page: one SVG (viewBox 960×420) with three
 * columns of nodes (who asks; the servers and tools; the model and what measures it). It only
 * draws: which nodes a scenario uses and which edge a step travels come from the API's steps. */

const W = 236;
const H = 72;
const COL_X = [140, 480, 820] as const;

type NodeDef = { col: 0 | 1 | 2; y: number; title: string; sub: string | null; label: string };

const node = (col: 0 | 1 | 2, y: number, title: string, sub: string | null, label: string): NodeDef => ({
  col,
  y,
  title,
  sub,
  label,
});

/** Labels as the plan fixes them (`label`); `title`/`sub` only split them over two lines. The
 * model names stay generic (every recorded scenario's exact models are in its source line): the
 * agent's model changes with the session, the dLLM is the 1.5B or the 7B Fast-dLLM v2. */
export const NODES: Record<NodeId, NodeDef> = {
  persona: node(0, 80, "Persona simulada", null, "Persona simulada"),
  agent: node(0, 210, "Nuestro agente", "modelo local", "Nuestro agente (modelo local)"),
  claude: node(0, 340, "Claude", "cliente MCP", "Claude (cliente MCP)"),
  mcp_server: node(1, 58, "Servidor MCP", null, "Servidor MCP"),
  tools: node(1, 162, "Herramientas", "+ presupuesto", "Herramientas + presupuesto"),
  human: node(1, 266, "Aprobación humana", "web", "Aprobación humana (web)"),
  chat_server: node(1, 370, "Servidor de chat", "cola y batches", "Servidor de chat (cola y batches)"),
  dllm: node(2, 80, "dLLM", "Fast-dLLM v2", "dLLM (Fast-dLLM v2)"),
  traces: node(2, 210, "Trazas", null, "Trazas"),
  evaluation: node(2, 340, "Evaluación", null, "Evaluación"),
};

const ORDER = Object.keys(NODES) as NodeId[];

function center(id: NodeId): { x: number; y: number } {
  const n = NODES[id];
  return { x: COL_X[n.col], y: n.y };
}

/** A path from the border of `a` to the border of `b`: a horizontal S-curve between columns, a
 * straight drop between neighbours of one column, and an arc around the right side otherwise. */
export function edgePath(a: NodeId, b: NodeId): string {
  const p = center(a);
  const q = center(b);
  if (NODES[a].col !== NODES[b].col) {
    const dir = q.x > p.x ? 1 : -1;
    const x1 = p.x + (dir * W) / 2;
    const x2 = q.x - (dir * W) / 2;
    const mid = (x2 - x1) / 2;
    return `M ${x1} ${p.y} C ${x1 + mid} ${p.y}, ${x2 - mid} ${q.y}, ${x2} ${q.y}`;
  }
  const dy = q.y - p.y;
  if (Math.abs(dy) <= 110) {
    const dir = dy > 0 ? 1 : -1;
    return `M ${p.x} ${p.y + (dir * H) / 2} L ${q.x} ${q.y - (dir * H) / 2}`;
  }
  const x = p.x + W / 2;
  return `M ${x} ${p.y} C ${x + 70} ${p.y}, ${x + 70} ${q.y}, ${x} ${q.y}`;
}

const pairKey = (a: NodeId, b: NodeId) => (ORDER.indexOf(a) <= ORDER.indexOf(b) ? `${a}|${b}` : `${b}|${a}`);

type Props = {
  /** Nodes the current scenario uses; the others are dimmed. */
  used: NodeId[];
  /** The current step: its lit nodes and the edge it travels (from → to), if any. */
  active: { nodes: NodeId[]; edge: [NodeId, NodeId] | null };
  /** The batch of the current step's generation, shown on the chat server. */
  batch?: StepBatch | null;
  /** Edges to draw (direction ignored): those some scenario's steps use. Default: only the
   * active one. */
  edges?: readonly (readonly [NodeId, NodeId])[];
};

export function SystemDiagram({ used, active, batch = null, edges = [] }: Props) {
  const usedSet = new Set(used);
  const activeSet = new Set(active.nodes);
  const pairs = new Map<string, [NodeId, NodeId]>();
  for (const [a, b] of [...edges, ...(active.edge ? [active.edge] : [])]) {
    const key = pairKey(a, b);
    if (!pairs.has(key)) pairs.set(key, [a, b]);
  }
  const travel = active.edge;
  const describe = travel
    ? `Paso actual: de ${NODES[travel[0]].label} a ${NODES[travel[1]].label}.`
    : active.nodes.length > 0
      ? `Paso actual en ${active.nodes.map((n) => NODES[n].label).join(", ")}.`
      : "";
  const chat = center("chat_server");

  return (
    <svg
      className={s.diagram}
      viewBox="0 0 960 420"
      role="img"
      aria-label={`Diagrama del sistema. ${describe}`}
    >
      <defs>
        <marker
          id="wt-arrow"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="7"
          markerHeight="7"
          orient="auto-start-reverse"
        >
          <path d="M 0 0 L 10 5 L 0 10 z" className={s.arrowHead} />
        </marker>
      </defs>

      <g>
        {[...pairs.entries()].map(([key, [a, b]]) => (
          <path
            key={key}
            d={edgePath(a, b)}
            className={s.edge}
            data-dim={!usedSet.has(a) || !usedSet.has(b) ? "true" : undefined}
          />
        ))}
      </g>

      {travel ? (
        // keyed by the edge so the travelling dash restarts on every new step
        <g key={`${travel[0]}-${travel[1]}`}>
          <path d={edgePath(travel[0], travel[1])} className={s.edgeGlow} />
          <path d={edgePath(travel[0], travel[1])} className={s.edgeActive} markerEnd="url(#wt-arrow)" />
        </g>
      ) : null}

      {ORDER.map((id) => {
        const n = NODES[id];
        const { x, y } = center(id);
        const isActive = activeSet.has(id);
        return (
          <g
            key={id}
            className={s.node}
            data-dim={!usedSet.has(id) ? "true" : undefined}
            data-active={isActive ? "true" : undefined}
          >
            <title>{n.label}</title>
            {isActive ? (
              <rect
                className={s.nodePulse}
                x={x - W / 2 - 5}
                y={y - H / 2 - 5}
                width={W + 10}
                height={H + 10}
                rx={19}
              />
            ) : null}
            <rect className={s.nodeBox} x={x - W / 2} y={y - H / 2} width={W} height={H} rx={14} />
            <text className={s.nodeTitle} x={x} y={n.sub ? y - 4 : y + 6} textAnchor="middle">
              {n.title}
            </text>
            {n.sub ? (
              <text className={s.nodeSub} x={x} y={y + 18} textAnchor="middle">
                {n.sub}
              </text>
            ) : null}
          </g>
        );
      })}

      {batch ? (
        <g className={s.batch}>
          <title>
            {batch.peers.length > 0 ? `Junto con: ${batch.peers.join(", ")}` : "Sin otros pedidos en el batch"}
          </title>
          <rect x={chat.x + W / 2 - 112} y={chat.y - H / 2 - 13} width={104} height={24} rx={12} />
          <text x={chat.x + W / 2 - 60} y={chat.y - H / 2 + 3.5} textAnchor="middle">
            batch de {batch.size}
          </text>
        </g>
      ) : null}
    </svg>
  );
}
