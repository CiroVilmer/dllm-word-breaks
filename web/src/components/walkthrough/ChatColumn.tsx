"use client";

import Link from "next/link";
import { useEffect, useRef, useSyncExternalStore, type ReactNode } from "react";
import { Mascot } from "@/components/brand/Mascot";
import c from "@/components/chat/Conversation.module.css";
import { IconAgents, IconChat, IconPersonas } from "@/components/shell/icons";
import type { NodeId, Scenario, WalkStep } from "@/lib/api/client";
import s from "./Walkthrough.module.css";

/** How a step is drawn in the chat: who asks at the right (persona, human approval), the agents
 * at the left, the dLLM's generation at the left with its avatar, the rest as a narrow tool line. */
type Kind = "user" | "agent" | "model" | "tool";

function kindOf(step: WalkStep): Kind {
  if (step.node === "human" || step.actor === "persona" || step.actor === "human") return "user";
  if (step.node === "dllm" || step.actor === "dllm") return "model";
  if (step.actor === "agent" || step.actor === "claude") return "agent";
  return "tool";
}

const WHO: Record<NodeId, string> = {
  persona: "Persona simulada",
  agent: "Nuestro agente",
  claude: "Claude",
  mcp_server: "Servidor MCP",
  tools: "Herramientas",
  human: "Aprobación humana",
  chat_server: "Servidor de chat",
  dllm: "dLLM",
  traces: "Trazas",
  evaluation: "Evaluación",
};

function whoOf(step: WalkStep, kind: Kind): string {
  if (kind === "user" && step.node === "human") return WHO.human;
  if (kind === "model") return WHO.dllm;
  return WHO[step.actor];
}

function Avatar({ step, kind, current }: { step: WalkStep; kind: Kind; current: boolean }) {
  if (kind === "model") return <Mascot size={26} decorative state={current ? "busy" : "idle"} />;
  if (kind === "user") return <IconPersonas />;
  if (kind === "tool") return <span className={s.toolGlyph}>{"{}"}</span>;
  return step.actor === "claude" ? <IconChat /> : <IconAgents />;
}

const subscribeMotion = (onChange: () => void) => {
  const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
  mq.addEventListener("change", onChange);
  return () => mq.removeEventListener("change", onChange);
};

/** Whether the reader asked for reduced motion (false while rendering on the server). */
export function useReducedMotion(): boolean {
  return useSyncExternalStore(
    subscribeMotion,
    () => window.matchMedia("(prefers-reduced-motion: reduce)").matches,
    () => false,
  );
}

type Props = {
  scenario: Scenario;
  /** Index of the current step: steps 0..upTo are shown, the last one marked as current. */
  upTo: number;
  /** Shown in place of the current step's text when it is a generation (Task 5: the token
   * reveal). Omitted: the step's recorded text. */
  reveal?: ReactNode;
};

/** The recorded session as a chat, growing one step at a time. Text is the API's (cut to 280
 * characters there, with `truncated`); failed steps keep a red edge and are never hidden. */
export function ChatColumn({ scenario, upTo, reveal }: Props) {
  const box = useRef<HTMLOListElement>(null);
  const reduced = useReducedMotion();
  const shown = scenario.steps.slice(0, upTo + 1);
  const href = scenario.source.href;

  // Keep the current (last) step in view inside the column, never scrolling the page itself.
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    el.scrollTo({ top: el.scrollHeight, behavior: reduced ? "auto" : "smooth" });
  }, [upTo, scenario.id, reduced]);

  return (
    <ol ref={box} className={s.thread} aria-label="Conversación grabada">
      {shown.map((step, i) => {
        const kind = kindOf(step);
        const current = i === shown.length - 1;
        const label = (
          <>
            {step.label_es}
            {step.count > 1 ? <span className={s.count}>×{step.count}</span> : null}
          </>
        );
        const body =
          current && kind === "model" && reveal !== undefined ? (
            reveal
          ) : step.text ? (
            <p className={kind === "tool" ? s.toolText : c.text}>{step.text}</p>
          ) : null;
        return (
          <li
            key={`${scenario.id}-${step.index}`}
            className={`${c.msg} ${s.msg}`}
            data-role={kind === "user" ? "user" : "model"}
            data-kind={kind}
            data-ok={step.ok ? undefined : "false"}
            data-current={current ? "true" : undefined}
          >
            <span className={c.avatar} aria-hidden="true">
              <Avatar step={step} kind={kind} current={current} />
            </span>
            <div className={c.body}>
              <span className={c.who}>
                <strong>{whoOf(step, kind)}</strong>
                {body !== null ? <span>{label}</span> : null}
                {!step.ok ? <span className={s.errorTag}>error</span> : null}
              </span>
              <div className={`${c.bubble} ${s.bubble}`}>
                {body ?? <p className={kind === "tool" ? s.toolText : `${c.text} ${s.labelOnly}`}>{label}</p>}
                {step.truncated ? (
                  <p className={s.truncated}>
                    Texto recortado.{" "}
                    {href ? (
                      <Link href={href} prefetch={false} className={c.link}>
                        Ver completo en la sesión →
                      </Link>
                    ) : null}
                  </p>
                ) : null}
              </div>
            </div>
          </li>
        );
      })}
    </ol>
  );
}
