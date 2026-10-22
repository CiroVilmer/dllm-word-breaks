import type { ReactNode } from "react";

type Props = {
  title: string;
  detail?: string;
  children?: ReactNode;
  /** Heading level of the title. Use 1 only when the page has no other h1. */
  level?: 1 | 2 | 3;
  /** "error" blocks the page and is announced at once (role alert); "info" is announced politely
   * (role status), for a page that is waiting on the reader rather than broken. */
  tone?: "error" | "info";
};

export function Notice({ title, detail, children, level = 2, tone = "error" }: Props) {
  const Heading = `h${level}` as const;
  return (
    <section
      className="notice"
      data-tone={tone}
      role={tone === "error" ? "alert" : "status"}
    >
      <Heading className="notice-title">{title}</Heading>
      {children ? <div className="notice-body">{children}</div> : null}
      {detail ? <p className="notice-detail">{detail}</p> : null}
    </section>
  );
}
