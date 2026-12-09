"use client";

import Link from "next/link";
import { Mascot } from "@/components/brand/Mascot";
import type { Ref } from "react";
import {
  IconAgents,
  IconBenchmarks,
  IconChat,
  IconClose,
  IconCompare,
  IconEye,
  IconFlow,
  IconPersonas,
  IconRuns,
  IconSidebar,
} from "./icons";
import { NavLink } from "./NavLink";

export const SIDEBAR_ID = "app-sidebar";

type Props = {
  ref?: Ref<HTMLElement>;
  isCollapsed: boolean;
  onToggleCollapsed: () => void;
  /** Closes the drawer (phones only; the button is hidden on wide screens). */
  onClose: () => void;
};

/** The places of the app, on the dark ground: brand, sections with line icons, and a note on what
 * this stage can do. Wide screens can fold it into an icon rail; phones open it as a drawer. */
export function Sidebar({ ref, isCollapsed, onToggleCollapsed, onClose }: Props) {
  return (
    <aside id={SIDEBAR_ID} ref={ref} className="sidebar" aria-label="Navegación principal">
      <div className="sidebar-brand-row">
        <Link href="/" className="brand" aria-label="dllm-planners, inicio">
          <span className="brand-mark" aria-hidden="true">
            <Mascot size={40} decorative />
          </span>
          <span className="brand-name">dllm-planners</span>
        </Link>
        <button
          type="button"
          className="icon-button sidebar-collapse"
          aria-controls={SIDEBAR_ID}
          aria-expanded={!isCollapsed}
          aria-label={isCollapsed ? "Expandir la barra lateral" : "Contraer la barra lateral"}
          data-tip={isCollapsed ? "Expandir" : undefined}
          onClick={onToggleCollapsed}
        >
          <IconSidebar />
        </button>
        <button
          type="button"
          className="icon-button drawer-close"
          aria-label="Cerrar el menú"
          onClick={onClose}
        >
          <IconClose />
        </button>
      </div>

      <nav className="sidebar-nav" aria-label="Secciones">
        <p className="side-section" id="side-section-project">
          Proyecto
        </p>
        <ul aria-labelledby="side-section-project">
          <li>
            <NavLink
              href="/how-it-works"
              label="Cómo funciona"
              icon={<IconFlow />}
              activePrefixes={["/how-it-works"]}
            />
          </li>
        </ul>
        <hr className="side-divider" />
        <p className="side-section" id="side-section-explore">
          Explorar
        </p>
        <ul aria-labelledby="side-section-explore">
          <li>
            <NavLink href="/" label="Corridas" icon={<IconRuns />} activePrefixes={["/runs/"]} />
          </li>
          <li>
            <NavLink href="/compare" label="Comparar" icon={<IconCompare />} />
          </li>
          <li>
            <NavLink
              href="/benchmarks"
              label="Benchmarks"
              icon={<IconBenchmarks />}
              activePrefixes={["/benchmarks/"]}
            />
          </li>
        </ul>
        <hr className="side-divider" />
        <p className="side-section" id="side-section-lab">
          Laboratorio
        </p>
        <ul aria-labelledby="side-section-lab">
          <li>
            <NavLink href="/chat" label="Chat" icon={<IconChat />} activePrefixes={["/chat/"]} />
          </li>
          <li>
            <NavLink href="/agents" label="Agentes" icon={<IconAgents />} activePrefixes={["/agents/"]} />
          </li>
          <li>
            <NavLink
              href="/personas"
              label="Personas"
              icon={<IconPersonas />}
              activePrefixes={["/personas/"]}
            />
          </li>
        </ul>
      </nav>

      <div className="sidebar-card">
        <span className="sidebar-card-icon">
          <IconEye />
        </span>
        <p className="sidebar-card-title">Etapa 1 · solo lectura</p>
        <p className="sidebar-card-text">
          Lee <code>runs/</code> y <code>results/</code> a través de la API local.
        </p>
      </div>
    </aside>
  );
}
