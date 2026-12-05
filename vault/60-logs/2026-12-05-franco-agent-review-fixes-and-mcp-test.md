---
type: log
status: active
created: 2026-12-05
updated: 2026-12-05
author: franco
written_by: claude-code
tags: [log, engineering-project, agents, mcp, inspection, web, gpu]
stage: both
branch: "fs/fix-agent-review-bugs (mergeada a main), fs/feat-chat-like-ui (sin mergear)"
prompt: ""
related: ["[[engineering-project]]", "[[2026-12-05-mcp-real-model]]", "[[2026-12-04-s004-demo-run]]", "[[2026-12-04-franco-demo-selection-and-review]]"]
---

# 2026-12-05 Inspección del proyecto agéntico, corrección de sus hallazgos y prueba del MCP con un modelo real

## Objetivo de la sesión

Pedidos de Franco:
1. Lanzar un subagente inspector que evalúe el proyecto de ingeniería y si los conceptos de IA agéntica están bien implementados.
2. Lanzar otro subagente que haga la interfaz más parecida a un chat de IA, con botones para salir y para simular conversaciones, y con los forward passes más fáciles de ver.
3. Corregir todos los bugs del inspector y probar el MCP, que estaba parcial, con un modelo real.
4. Dejar constancia de todo y cerrar el proyecto agéntico.

## Qué se hizo

- **Inspector** (subagente de solo lectura). Veredicto: casi todo lo que el proyecto dice tener está implementado, con los límites en código, y se respetó la frontera con el código de investigación. Encontró:
  - 7 bugs;
  - conceptos sobrevendidos: "memoria entre sesiones", "ReAct" y una planificación mínima;
  - que la aprobación humana nunca aparece en una sesión real grabada;
  - que el "2/3" del agente estaba inflado.
  Tests: 3260 passed en unit + integration; web 302/302 con `--pm-on-fail=ignore` (el repo pide pnpm 10.33.0 y hay instalado el 12.23.0).
- **Interfaz tipo chat** (subagente en un worktree, rama `fs/feat-chat-like-ui`, commits `830a4ab` y `18a27b5`, sin mergear):
  - burbujas, cabecera fija, «Salir de la conversación», migas, persona anterior y siguiente;
  - controles grandes de reproducción y velocidad;
  - un panel «Ver cómo se generó» con forward passes, pasos de co-reveal y un gráfico de tokens por paso;
  - una explicación de forward pass para el público;
  - tarjetas en las listas;
  - en Chat, dos llamadas a la acción, que no inventan funciones: simular personas se lanza por CLI.
  Web 307/307, lint y tipos limpios, páginas en 200 por curl. **Nadie la vio en un navegador.**
- **Corrección de los 7 bugs** (rama `fs/fix-agent-review-bugs`, commit `8d927a2`; detalle en [[engineering-project]]):
  - evaluación con `must_call` y con el chequeo de herramientas acreditadas;
  - `run_id` aceptado en las herramientas de lectura;
  - timeouts con cobro provisorio y reconciliación;
  - `mcp_server.py --reset-budget`;
  - carrera de la aprobación web;
  - etiqueta de bucles;
  - estado de la GPU al cortar una corrida con `--swap-models`, más el «hold» del servidor (`POST /api/chat/model/release?hold=`).
  Se regeneraron `web/openapi.json`, los tipos y los `failures.json` de las 4 sesiones de s004: los conteos y etiquetas no cambiaron.
- **Prueba del MCP con un modelo real** ([[2026-12-05-mcp-real-model]], commit `2a3a06f`): `serve.py --chat-model fast-dllm-v2-1.5b` en la RTX 4060 de la laptop (puerto 8001, chat store aparte en `runs/mcp-test/`).
  - **Cliente MCP scriptado por stdio:** probó las 7 herramientas, el esquema estricto, los ids, el presupuesto y el reset. Encontró un bug y se corrigió: los errores llegaban al cliente como éxito.
  - **Claude Code headless como agente** (`claude -p --mcp-config`, sin registrar el servidor en la configuración de Franco): resolvió `new-run-tau`, y el evaluador corregido lo aprueba.
- **Documentación:**
  - mapa de cierre [[engineering-project]];
  - `ARCHITECTURE.md` (estado del MCP, del agente y del swap);
  - definiciones de `/concepts` corregidas (memoria solo dentro de la sesión, loop "de la familia ReAct", planificación mínima, MCP probado, evaluación con chequeo de herramientas);
  - nota de s004 actualizada (el agente pasa a 1 de 3);
  - pregunta abierta sobre el cobro de la carga del modelo.

## Decisiones

- Bug 3: cobro provisorio con reconciliación en vez de un cobro fijo menor. Lo provisorio queda en el log y se corrige con el tiempo real; un servidor colgado sigue cobrando todo, que es lo conservador.
- Bug 4: un reset explícito (`--reset-budget`, una línea en el log) en vez de presupuestos por día o por sesión. El reset es decisión de una persona y el log no se borra.
- Bug 6: se mantiene la detección y se corrigen etiqueta y tramos (unidad repetida, repeticiones solapadas unidas). Así los conteos de s004 no cambian.
- Bug 7: al terminar, la corrida libera los dos modelos sin «hold», como pedía el diseño original (el test ya lo esperaba), en vez de dejar cargado el del servidor.
- En el MCP, los errores pasan a ser `is_error`: es lo que leen los clientes MCP, y un `{"error"}` con éxito engaña al agente.
- La prueba con Claude Code se hizo con `--mcp-config` por corrida, para no cambiar la configuración de Claude Code de Franco.
- Conceptos: se corrigieron las definiciones sin cambiar ids ni agregar conceptos nuevos. "Detección de fallas" como concepto queda para cuando se compare con el programa de la materia.
- La rama de la interfaz no se mergea hasta que Franco la mire en el navegador.

## Hallazgos

- MCP con modelo real: funciona de punta a punta `[medido: [[2026-12-05-mcp-real-model]]]`.
- Con 64 tokens, el 1.5B revela un token por paso a τ 0,9 (confianza media 0,67) `[medido, n = 1]`.
- La primera generación se cobra 69 s de GPU porque incluye la carga diferida del modelo `[medido]`.
- Con el evaluador corregido, la sesión de agente de s004 pasa 1 de 3, no 2 de 3 `[medido: regrade en memoria; grades.json de runs/ no se reescribió]`.
- **Sin revisión humana:**
  - los hallazgos del inspector;
  - el código de las correcciones;
  - las definiciones nuevas de conceptos;
  - el mapa de cierre;
  - la nota del MCP;
  - toda la rama de la interfaz.

## Archivos y ramas tocados

- `fs/fix-agent-review-bugs`: `8d927a2` (bugs), `2a3a06f` (MCP `is_error` y notas), más el commit de documentación de este cierre. Se mergea a main tras la suite completa.
- `fs/feat-chat-like-ui`: `830a4ab`, `18a27b5` (worktree `.claude/worktrees/agent-ac948c94b98bf883e`), sin mergear.
- `fs/docs-vault-s004-session` (`d2535d1`, log del 2026-12-04): se mergea junto con este cierre.
- Datos (gitignored): `runs/mcp-test/` (chat store y logs de las pruebas MCP).
- PR: ninguno.

## Problemas / bloqueos

- `pnpm test` falla sin `--pm-on-fail=ignore` por la versión de pnpm. No se tocó `package.json`.
- Un `ruff format` sobre carpetas enteras fue bloqueado por el clasificador de permisos, con razón: hubiera reformateado código de investigación. Se formatearon solo los archivos cambiados.

## Próximos pasos

- Franco mira `fs/feat-chat-like-ui` en el navegador (`pnpm dev --port 3100` desde el worktree) y decide si se mergea.
- Grabar una sesión de agente con aprobación por la web y con un evento `plan` (GPU).
- Comparar `/concepts` con el programa de la materia.
- Elegir con Ciro las conversaciones de la demo (prompt abierto [[2026-12-04-franco-demo-selection-and-review]]).
- Respaldar `runs/s004/`.
