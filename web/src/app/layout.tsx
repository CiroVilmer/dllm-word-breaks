import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";
import { Shell } from "@/components/shell/Shell";
import { SIDEBAR_BOOT_SCRIPT } from "@/components/shell/sidebarState";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "dllm-planners · visor de trazas",
  description: "Visor de trazas de dllm-planners (etapa 1, solo lectura)",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="es"
      className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}
      // The boot script below may set data-sidebar before hydration (a remembered collapsed rail).
      suppressHydrationWarning
    >
      <head>
        <script dangerouslySetInnerHTML={{ __html: SIDEBAR_BOOT_SCRIPT }} />
      </head>
      <body className="app-ground">
        {/*
        THESIS: The trace viewer shows the decision behind every forward pass of a dLLM, not only the final text. The canvas of revealed tokens is the hero; numbers never hide behind expression.

        OWN-WORLD: A dark aubergine ground with a soft violet nebula. Frosted panels with hairline borders, pill controls and one glowing orb as the focal object. Neutrals carry the violet hue at different lightness (OKLCH). Violet is the only saturated primary action.

        STORY: Open a run, read the prompt in mono with special tokens as pills, then scrub the timeline. Each revealed token defrosts from blur to sharp with a brief violet glow. Pieces revealed together inside one word share an underline. The decision panel shows what the planner saw.

        FIRST VIEWPORT: A navigation sidebar on the darkest ground, beside one floating main panel (lighter, more opaque, the nebula inside) with a top bar for the way back and the page actions. In the viewer: a floating canvas with the answer at the chosen forward. A glass timeline with one tick per forward below it. Three cards with candidates, top-5 and the reason tags.

        FORM: brief-pinned by Ciro's reference, no roll. Glass for the canvas and the timeline only; cells and cards use translucent fills. Motion moves opacity and transform only; reduced motion keeps opacity.

        FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, and DESIGN.md
        */}
        <Shell>{children}</Shell>
      </body>
    </html>
  );
}
