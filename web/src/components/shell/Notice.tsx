import type { ReactNode } from "react";

type Props = { title: string; detail?: string; children?: ReactNode };

export function Notice({ title, detail, children }: Props) {
  return (
    <section className="notice" role="alert">
      <h1 className="notice-title">{title}</h1>
      {children ? <div className="notice-body">{children}</div> : null}
      {detail ? <p className="notice-detail">{detail}</p> : null}
    </section>
  );
}
