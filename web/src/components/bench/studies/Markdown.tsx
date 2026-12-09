import { parseInline, parseMarkdown, type Inline } from "@/lib/bench/markdown";
import styles from "./Markdown.module.css";

function Spans({ inline }: { inline: Inline[] }) {
  return (
    <>
      {inline.map((span, index) =>
        span.kind === "code" ? (
          <code key={index}>{span.text}</code>
        ) : span.kind === "strong" ? (
          <strong key={index}>
            <Spans inline={span.children} />
          </strong>
        ) : (
          <span key={index}>{span.text}</span>
        ),
      )}
    </>
  );
}

/** One line of markdown (a RESULT.md headline): inline code and bold only. */
export function InlineMarkdown({ source }: { source: string }) {
  return <Spans inline={parseInline(source)} />;
}

/** A result document (RESULT.md and the like), rendered as it is written. `lang` is the
 * document's language (the worker writes English). Headings are shifted so the document's top
 * level sits under the page's own headings. */
export function Markdown({ source, lang = "en", headingBase = 3 }: { source: string; lang?: string; headingBase?: number }) {
  const blocks = parseMarkdown(source);
  return (
    <div className={styles.doc} lang={lang}>
      {blocks.map((block, index) => {
        switch (block.kind) {
          case "heading": {
            const level = Math.min(6, headingBase + block.level - 1);
            const Heading = `h${level}` as "h3";
            return (
              <Heading key={index} className={styles.heading} data-level={block.level}>
                <Spans inline={block.inline} />
              </Heading>
            );
          }
          case "paragraph":
            return (
              <p key={index}>
                <Spans inline={block.inline} />
              </p>
            );
          case "quote":
            return (
              <blockquote key={index} className={styles.quote}>
                <Spans inline={block.inline} />
              </blockquote>
            );
          case "code":
            return (
              <pre key={index} className={styles.pre}>
                {block.text}
              </pre>
            );
          case "list": {
            const List = block.ordered ? "ol" : "ul";
            return (
              <List key={index} className={styles.list}>
                {block.items.map((item, i) => (
                  <li key={i}>
                    <Spans inline={item} />
                  </li>
                ))}
              </List>
            );
          }
          case "table":
            return (
              <div key={index} className={styles.tableWrap} tabIndex={0} role="region" aria-label="Tabla">
                <table className={styles.table}>
                  <thead>
                    <tr>
                      {block.header.map((cell, i) => (
                        <th key={i} scope="col">
                          <Spans inline={cell} />
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {block.rows.map((row, r) => (
                      <tr key={r}>
                        {row.map((cell, c) => (
                          <td key={c}>
                            <Spans inline={cell} />
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            );
        }
      })}
    </div>
  );
}
