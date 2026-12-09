"use client";

import { useState } from "react";
import { apiForBrowser, load, type CsvTable, type Loaded, type StudyFile, type TextFile } from "@/lib/api/client";
import { formatSize } from "@/lib/bench/studies";
import { Markdown } from "./Markdown";
import styles from "./FolderFiles.module.css";

/** A cell that holds one number (right-aligned on the paper sheet). */
const NUMERIC = /^[-+]?(\d+([.,]\d*)?|[.,]\d+)([eE][-+]?\d+)?%?$/;

type Props = { study: string; folder: string; files: readonly StudyFile[] };

/** The tables (CSV) and text files (markdown) of a result folder. Each opens in place and is
 * fetched only then; a CSV shows its cells as text, exactly as the file holds them. */
export function FolderFiles({ study, folder, files }: Props) {
  if (files.length === 0) return <p className={styles.empty}>No hay tablas ni textos en esta carpeta.</p>;
  return (
    <ul className={styles.list}>
      {files.map((file) => (
        <li key={file.path}>
          <FileItem study={study} folder={folder} file={file} />
        </li>
      ))}
    </ul>
  );
}

function FileItem({ study, folder, file }: { study: string; folder: string; file: StudyFile }) {
  const [state, setState] = useState<"closed" | "loading" | Loaded<CsvTable | TextFile>>("closed");
  const open = state !== "closed";

  async function toggle() {
    if (open) {
      setState("closed");
      return;
    }
    setState("loading");
    const api = apiForBrowser();
    const loaded =
      file.kind === "table"
        ? await load(() => api.getStudyTable(study, folder, file.path))
        : await load(() => api.getStudyText(study, folder, file.path));
    setState(loaded);
  }

  return (
    <div className={styles.item}>
      <button type="button" className={styles.toggle} aria-expanded={open} onClick={toggle}>
        <span className={styles.chevron} aria-hidden="true" data-open={open} />
        <code className={styles.path}>{file.path}</code>
        <span className={styles.meta}>
          {file.kind === "table" ? "tabla" : /\.json$/i.test(file.path) ? "JSON" : "texto"} · {formatSize(file.size)}
        </span>
      </button>
      {state === "loading" ? <p className={styles.status}>Cargando…</p> : null}
      {typeof state === "object" && !state.ok ? (
        <p className={styles.error}>No se pudo abrir: {state.message}</p>
      ) : null}
      {typeof state === "object" && state.ok ? (
        "columns" in state.data ? (
          <TableView table={state.data} />
        ) : (
          <div className={styles.text}>
            {/\.md$/i.test(file.path) ? (
              <Markdown source={state.data.text} headingBase={4} />
            ) : (
              <pre className={styles.pre}>{state.data.text}</pre>
            )}
          </div>
        )
      ) : null}
    </div>
  );
}

function TableView({ table }: { table: CsvTable }) {
  return (
    <div className={styles.tableBox}>
      <div className={styles.tableWrap} tabIndex={0} role="region" aria-label={`Tabla ${table.path}`}>
        <table className={styles.table}>
          <thead>
            <tr>
              {table.columns.map((column, index) => (
                <th key={index} scope="col">
                  {column}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {table.rows.map((row, r) => (
              <tr key={r}>
                {row.map((cell, c) => (
                  <td key={c} data-num={NUMERIC.test(cell.trim())}>
                    {cell}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className={styles.status}>
        {table.total_rows === 0
          ? "0 filas: el archivo solo tiene la fila de encabezado"
          : `${table.total_rows} ${table.total_rows === 1 ? "fila" : "filas"}`}
        {table.truncated ? ` · se muestran las primeras ${table.rows.length}` : ""} · valores tal como están en el
        archivo
      </p>
    </div>
  );
}
