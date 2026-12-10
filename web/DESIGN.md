---
name: dllm-planners trace viewer
description: Dark violet, read-only viewer for dLLM decode traces. The canvas of revealed tokens is the hero, with the decision behind each forward pass beside it.
colors:
  ground: "oklch(15% 0.03 300)"
  ground-deep: "oklch(11% 0.028 300)"
  stage: "oklch(22% 0.045 300)"
  surface: "oklch(27% 0.05 300 / 0.5)"
  surface-strong: "oklch(26% 0.05 300 / 0.86)"
  hairline: "oklch(80% 0.06 300 / 0.14)"
  text: "oklch(95% 0.012 300)"
  text-muted: "oklch(80% 0.035 300)"
  text-subtle: "oklch(70% 0.035 300)"
  accent: "oklch(72% 0.2 295)"
  accent-deep: "oklch(60% 0.24 292)"
  amber: "oklch(84% 0.16 80)"
  run-0: "oklch(72% 0.2 295)"
  run-1: "oklch(72% 0.2 215)"
  run-2: "oklch(72% 0.2 10)"
  run-3: "oklch(72% 0.2 130)"
  run-4: "oklch(72% 0.2 175)"
typography:
  headline:
    fontFamily: "Geist, ui-sans-serif, system-ui, sans-serif"
    fontSize: "clamp(1.25rem, 1.12rem + 0.35vw, 1.5rem)"
    fontWeight: 500
    lineHeight: 1.25
    letterSpacing: "-0.015em"
  title:
    fontFamily: "Geist, ui-sans-serif, system-ui, sans-serif"
    fontSize: "1rem"
    fontWeight: 500
    lineHeight: 1.35
  body:
    fontFamily: "Geist, ui-sans-serif, system-ui, sans-serif"
    fontSize: "0.875rem"
    lineHeight: 1.5
  label:
    fontFamily: "Geist, ui-sans-serif, system-ui, sans-serif"
    fontSize: "0.75rem"
  canvas:
    fontFamily: "Geist, ui-sans-serif, system-ui, sans-serif"
    fontSize: "clamp(1.0625rem, 0.96rem + 0.45vw, 1.25rem)"
    lineHeight: 1.75
  mono:
    fontFamily: "Geist Mono, ui-monospace, monospace"
    fontSize: "0.75rem"
    lineHeight: 1.75
rounded:
  stage: "22px"
  panel: "18px"
  card: "14px"
  control: "10px"
  cell: "6px"
  pill: "999px"
components:
  pill:
    backgroundColor: "oklch(100% 0 0 / 0.04)"
    textColor: "{colors.text}"
    rounded: "{rounded.pill}"
    height: "30px"
    padding: "0 12px"
  pill-hover:
    backgroundColor: "oklch(100% 0 0 / 0.07)"
  pill-disabled:
    textColor: "{colors.text-muted}"
  chip:
    backgroundColor: "oklch(100% 0 0 / 0.03)"
    textColor: "{colors.text-muted}"
    typography: "{typography.label}"
    rounded: "{rounded.pill}"
    height: "22px"
    padding: "0 8px"
  card:
    backgroundColor: "oklch(100% 0 0 / 0.035)"
    textColor: "{colors.text}"
    rounded: "{rounded.card}"
    padding: "14px"
  timeline:
    backgroundColor: "{colors.surface-strong}"
    textColor: "{colors.text}"
    rounded: "{rounded.pill}"
    padding: "6px 16px 6px 6px"
  canvas:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.text}"
    typography: "{typography.canvas}"
    rounded: "{rounded.panel}"
    padding: "clamp(18px, 2.4vw, 32px)"
  play-orb:
    backgroundColor: "{colors.accent}"
    textColor: "oklch(99% 0 0)"
    rounded: "50%"
    width: "34px"
    height: "34px"
  stage:
    backgroundColor: "{colors.stage}"
    rounded: "{rounded.stage}"
    padding: "12px clamp(16px, 2.4vw, 32px) 56px"
  side-link:
    textColor: "{colors.text-muted}"
    rounded: "{rounded.control}"
    height: "32px"
    padding: "0 10px"
  side-link-current:
    backgroundColor: "oklch(100% 0 0 / 0.07)"
    textColor: "{colors.text}"
  notice:
    backgroundColor: "oklch(30% 0.06 25 / 0.35)"
    textColor: "{colors.text}"
    rounded: "{rounded.card}"
    padding: "16px 18px"
  token-pill:
    backgroundColor: "oklch(100% 0 0 / 0.03)"
    rounded: "{rounded.pill}"
    padding: "3px 8px"
---

# Design System: dllm-planners trace viewer

## Overview

**Creative North Star: not named.** Neither the build nor the vault names one. Choosing it is a human decision and is still open.

The viewer is a dark, violet, read-only instrument for one job: show the decision behind every forward pass of a masked diffusion language model, not only the final text. The canvas of revealed tokens is the hero, a large frosted surface at the centre of the viewer. The timeline, the decision cards and the numbers sit around it and never cover it. The density is operational: four researchers use it daily. A possible conference demo would show it to people outside the project; PRODUCT.md leaves that undecided.

The ground is a dark aubergine with a fixed violet nebula and a faint grain. Depth comes from translucent violet fills, hairline borders and blur on three large surfaces, not from shadows on cards. The glow is reserved for a few luminous objects: the brand orb, the play orb, the timeline thumb and the run swatches. Cards and cells do not glow. Violet is the only saturated colour used for actions and for the current state. Amber and the five run hues appear only as data.

The motion is quiet and state-driven. A token revealed by a step defrosts from blur to sharp. Scrubbing the timeline never animates, and under reduced motion the reveal becomes an opacity fade. The interface copy is Spanish; code and identifiers are English.

**Key Characteristics:**
- Dark only: one theme, `color-scheme: dark`. No light theme exists.
- Violet-tinted neutrals (hue 300) that differ in lightness and alpha, not in hue.
- The canvas is the largest surface; numbers and reasons sit beside it.
- Translucent fills with 1px hairlines; blur on three surfaces only.
- Pill controls, one luminous orb, soft radii from 2px to 999px.
- Geist for text, Geist Mono for data.

**Shell redesign (2026-10-21, commits ffc50aa and a76bf98, after Ciro's feedback on the first shell):** the sidebar is navigation on the darkest ground, the main area is one floating panel (the stage) with the nebula inside, a TopBar carries the way back, and the type scale, spacing and radii are denser. The sections Colors (neutrals), Typography, Layout, Shapes and the Sidebar, TopBar, Pill and Side link components describe the redesign; other component values were scaled down with it and are listed where they changed. Not reviewed by a human yet.

**Home pass (2026-10-21, after Ciro's feedback on the home):** the home column is 1320px (`.page-wide`), centred by the stage grid's `1fr` side tracks; the title is `--text-h1-lg` (28-30px, 600); a summary band (counts, model legend, an NFE/token strip) sits above the table; the table is 14px with 44px rows in a flat card; the sidebar mascot is 40px (32px in the rail), 28px in the phone bar. Not reviewed by a human yet.

**Status:** Scan mode, read from the built code at commit 8abe07b on branch cv/feat-trace-viewer. Commits up to 02ec3d5 change component labels and the 1-based forward numbering only: no styles, tokens or PRODUCT.md changes. The Creative North Star, the descriptive colour names and the synthesized tonal ramps in `.impeccable/design.json` are the documenter's wording and have not been reviewed by a human.

## Colors

Violet-tinted neutrals (one hue, 300 degrees) with one violet accent for actions and the current state. Saturated colours beyond the accent carry data only.

Values are the `:root` tokens in `web/src/app/globals.css`, written as OKLCH and kept in OKLCH.

### Primary
- **Electric Violet** (`accent`, oklch(72% 0.2 295)): the only saturated action colour. Used on the play orb (gradient stop at 50%), the current sidebar link (16% fill and a 1px inset ring at 35%), the chosen candidate bar (gradient from oklch(55% 0.2 295) to oklch(82% 0.14 295)), fresh tokens (16% fill and a 2px bottom line), the co-reveal underline, the special prompt token border, the timeline indicator (18% fill), the timeline thumb glow, focus rings, and the best telemetry value.
- **Deep Violet** (`accent-deep`, oklch(60% 0.24 292)): the far stop of the play orb and brand orb gradients. Not used as text. Computed at 4.6:1 on the ground, which is borderline.

### Secondary
- **Run hues** (`run-0` to `run-4`, oklch(72% 0.2 H)): H = 295 (violet, the same value as `accent`), 215 (azure), 10 (rose), 130 (lime), 175 (teal). They share lightness and chroma so no run looks more important. Used in the comparator (swatches, run titles, end markers, the end badge border (55%) and the telemetry column swatch), and as model identity on the home and on the Benchmarks pages. A model takes its slot by its position in the sorted model list of the page's data, slot = index mod 5 (`lib/theme/hues.ts`). On the home the list is the models of the runs; on a Benchmarks page it is the models of the experiment's cells, so within an experiment a model keeps its colour across rates and views. The two lists can differ, so the same model may take different hues on the home and on a Benchmarks page.
- **`run-4` (2026-10-26, Benchmarks work):** added so five models get distinct hues. H = 175 sits in the widest gap of the hue circle when `amber` (80) is counted with the run hues (the gap 130 to 215); among the four older run hues alone the widest gap is 10 to 130, which `amber` occupies. In the clipped sRGB the documenter computed (OKLab distance, not perceptual testing), teal is the closest pair in the set (0.13 from lime, 0.14 from azure, while the four older hues are at least 0.19 apart); not checked for colour-vision deficiencies and not reviewed by a human.

### Tertiary
- **Signal Amber** (`amber`, oklch(84% 0.16 80)): the threshold line on candidate bars (1px, overhanging the bar by 3px), forced-reveal reason tags (60% border, amber text) and, in the Benchmarks prompt view, the underline of an out-of-vocabulary (OOV) word (2px solid, 3px double for OOV and duplicated). Never a fill.

### Neutral
Depth from the back: ground (sidebar) < stage (main panel) < surfaces on the stage (canvas, timeline).
- **Aubergine Ground** (`ground`, oklch(15% 0.03 300)): the near-black ground the sidebar sits on, with only a faint glow at the left edge.
- **Night Aubergine** (`ground-deep`, oklch(11% 0.028 300)): the body background and the phone drawer.
- **Stage** (`stage`, oklch(22% 0.045 300); painted as `stage-fill` at 94% alpha): the main panel, lighter and more opaque than the ground. The violet nebula lives inside it.
- **Violet Glass** (`surface`, oklch(27% 0.05 300 / 0.5)): the viewer canvas.
- **Deep Violet Glass** (`surface-strong`, oklch(26% 0.05 300 / 0.86)): the timeline and the compact comparator canvases.
- **Violet Hairline** (`hairline`, oklch(80% 0.06 300 / 0.14)): default 1px borders and dividers, including the stage border.
- **Violet-White Text** (`text`, oklch(95% 0.012 300)): primary text, the current tick and the thumb.
- **Lilac Muted Text** (`text-muted`, oklch(80% 0.035 300)): secondary text, inactive nav labels, the current breadcrumb.
- **Lilac Subtle Text** (`text-subtle`, oklch(70% 0.035 300)): the quietest text: sidebar section labels, nav icons, breadcrumb ancestors, the "pronto" tag, the sidebar card copy.

**Fill ladder (tokens):** `fill-1` white 4% (pills, nav hover, sidebar card), `fill-2` 7% (current nav row, pill hover, icon-button hover, candidate bar track), `fill-3` 10% (hover on the current nav row). Literals remain for chips and token pills (3%), cards and info notices (3.5%) and the masked cell gradient.

**Off-token colours (gaps):** the error notice uses a red hue, oklch(72% 0.16 25 / 0.5) for the border and oklch(30% 0.06 25 / 0.35) for the fill, and neither is in `:root`. The accent tints at 14%, 16%, 18%, 20% and 22% are literals. So is the telemetry table fill, oklch(24% 0.05 300 / 0.55), and the co-reveal fill of a highlighted word in the prompt view, oklch(72% 0.2 295 / 0.24) (`PromptCompare.module.css`).

**Contrast.** `web/src/lib/theme/contrast.test.ts` asserts that `text`, `text-muted` and `text-subtle` reach 4.5:1 on `ground`, `ground-deep` and `stage` (the stage's solid base, before the translucent nebula). The ratios below were computed for the previous ground values and were not recomputed. The documenter computed the other pairs with the same formula on the two solid grounds, and these are not in the suite: `text` 17.6 and 17.9; `text-muted` 10.8 and 11.0; `accent` 7.4 and 7.5; `amber` 12.2 and 12.4; `run-1` 9.5 and 9.7; `run-2` 7.2 and 7.3; `run-3` 8.7 and 8.8; `accent-deep` 4.6 and 4.7; the error red 7.7 and 7.8. Since 2026-10-26 the suite also asserts 4.5:1 for `run-0` to `run-4` on `ground`, `ground-deep` and `stage`; `run-4` measured 9.4, 9.7 and 8.3 with the test's formula. Composited surfaces (translucent fills over the nebula) and the projector are not measured.

### Named Rules
**The Violet Means State Rule.** Violet marks what is selected, revealed or best at the current forward: the play orb, the current link, the chosen candidate, fresh tokens, co-reveal underlines and the best telemetry value. Violet is also the color of run 0, so in the comparator a violet swatch and a violet "best" value share one hue, and in the Benchmarks prompt view the co-reveal fill of a word and the swatch of the model in slot 0 share it too (not separated; a non-hue fill such as white at about 12% would).

**The Data-Only Hue Rule.** Amber and the five run hues encode data: a threshold, a forced reveal, an out-of-vocabulary word in the prompt view (amber as a 2px line), a run's identity in the comparator, or a model's identity on the home and the Benchmarks pages. Nothing decorative takes them.

## Typography

**Display Font:** Geist (fallbacks: ui-sans-serif, system-ui, sans-serif), loaded with `next/font/google` as `--font-geist-sans`.
**Body Font:** Geist, the same stack.
**Label/Mono Font:** Geist Mono (fallbacks: ui-monospace, monospace), loaded as `--font-geist-mono`.

**Character:** One grotesque carries the titles, prose and labels. Its mono marks identifiers, prompt pieces, candidate tokens and the timeline readout. There is no display face: the largest type is the answer on the canvas. The vault's reference note found Geist a good fit.

### Hierarchy
Small and quiet, after the reference: hierarchy comes from contrast, weight and space, not size. Tokens: `--text-2xs` 11px, `--text-xs` 12px, `--text-sm` 13px, `--text-base` 14px, `--text-lg` 16px, `--text-h1`, `--text-h1-lg` (the home title only: clamp(1.625rem, 1.5rem + 0.25vw, 1.875rem)), `--text-canvas`.
- **Headline** (500, `--text-h1` = clamp(1.25rem, 1.12rem + 0.35vw, 1.5rem), line-height 1.25, letter-spacing -0.015em): page titles ("Comparación", not-found) and the planner name in the viewer header. Not bold.
- **Title** (500, 1rem): group titles and notice titles (600).
- **Canvas** (400, `--text-canvas` = clamp(1.0625rem, 0.96rem + 0.45vw, 1.25rem), line-height 1.75): the answer at the chosen forward. Still the largest running text on the page, but cut from up to 36px to at most 20px. Compact comparator canvases use 13px at line-height 1.6.
- **Body** (400, 14px, line-height 1.5, set on `body`): running text, sidebar nav labels.
- **Label** (400, 12-13px): pills and breadcrumbs 13px; chips, card titles, reason tags, the timeline readout, sidebar section labels 12px; the "pronto" tag, end badges and the sidebar card copy 11px.
- **Mono** (400, 12px): the prompt strip (line-height 1.75), candidate tokens, notice detail, the timeline readout. Run ids in chips are 12px mono.
- **Brand** (600, 17px, letter-spacing -0.01em; 15px in the phone bar).

### Named Rules
**The Mono Is For Data Rule.** Mono marks identifiers, planner names, prompt and candidate tokens, and the timeline readout. Running text and titles stay in the sans. Numbers in tables use the sans with tabular figures (`.num`).

## Layout

**Spatial model.** One shell grid: the sidebar (`--sidebar-w` 240px, or `--rail-w` 56px folded) beside a `minmax(0, 1fr)` stage. The sidebar has no panel: it sits on the ground, sticky at full viewport height, padding 14px 12px. The stage is a floating panel inset 8px from the top, right and bottom (none on the sidebar side), radius 22px, hairline border, an inner top highlight (white 7%) and a soft drop shadow. Its fill is `stage-fill` with two fixed-size radial glows (900 by 560px at 20% -10%, 720 by 480px at 64% 0%) so the nebula keeps its shape however tall the page is. The page scrolls as a document; the stage grows with it.

**Stage columns.** `.page`, `.viewer` and `.compare` use one grid: `[full] 1fr [content] minmax(0, --content-max) 1fr [full]`, row gap 20px. The TopBar spans `full`; everything else sits in `content`. `--content-max` is 960px for the viewer (1216px from a 1200px viewport, where the decision panel stands beside the canvas), 1200px for the comparator, 1320px for `.page-wide` (the home) and 760px for a plain `.page`. Both side tracks are `1fr`, so the column is centred in the stage at every width; the stage padding (`clamp(16px, 2.4vw, 32px)`) is the side gutter the TopBar shares. The home has no TopBar. Its rhythm: top padding `clamp(24px, 5vh, 56px)`, 24px between bands. Order: header (h1 at 28-30px/600, one 14px guidance line), summary band, toolbar, table. The table's Prompt column flexes (min 220px, ellipsis) and the others stay narrow. Inside a table card narrower than 1060px (a 1280px window) the inline cost bar is hidden, cell padding drops to 10px and the Prompt minimum to 150px, so the table fits without a sideways scroll and keeps its sticky header. `.page` is no longer a glass panel: it is a plain column inside the stage (no fill, border or blur), so nothing nests a panel inside the stage.

**Viewer.** The header is a grid (h1, then chips, 10px gap). The decision cards use the columns `minmax(0, 1.4fr) repeat(2, minmax(0, 1fr))` with a 14px gap. From a 1200px viewport they stack in a 320px column beside the canvas (2026-12-10, not reviewed by a human), except in the chat, where the viewer sits inside `.page`. The comparator canvases use `repeat(auto-fit, minmax(min(100%, 340px), 1fr))` with a `10px 14px` gap. Each run spans a title row and a canvas row through subgrid, so titles line up across runs. The shared question is a 16px line under the title, and with two runs the canvas text is 16px instead of 13px.

**Responsive behaviour.**
- At 960px and below, the decision cards stack into one column.
- At 760px and below, the shell is one column and the stage is inset 6px (radius 18px). A 40px bar at the top of the stage holds the menu button and the brand; the sidebar becomes an off-canvas drawer (min(280px, 86vw), `ground-deep`, a scrim at 60%) that slides in from the left over 200ms.
- At 520px and below, the breadcrumb is hidden; the back pill and the actions stay.
- At 640px and below, the timeline wraps and its track takes a full row.

**The Canvas Leads Rule.** The canvas is the widest surface in the viewer and sits above the timeline and the decision cards. Numbers and reasons go beside it or below it, never on top of it.

**The Timeline Anchor Rule.** In the single-run viewer, at 760px and below and from 1200px up, the timeline sticks to the bottom of the viewport, with an 8px inset (plus the safe-area inset on phones, where it is the last item). Scrubbing stays reachable while the canvas and the cards scroll. The comparator's timeline (`.compare-timeline`) also sticks from 1200px up; gap: not at 760px and below.

**Spacing rhythm.** Tokens on a 4px base: `--space-1` 4 to `--space-8` 32px, plus `--control-h` 30px (pills) and `--row-h` 32px (nav rows). Inside controls and lists the rhythm is 4 to 10px; inside cards and the timeline 6 to 14px; between regions 20px; above a sidebar section label 24px. Some component values remain literals.

## Elevation & Depth

The system is hybrid. Tonal layering (translucent violet fills and hairlines) carries most of the depth. Shadows and glows are reserved for the canvas and for luminous objects. Blur is reserved for three large surfaces.

**Layering, from the back:**
- Body background: `ground-deep`.
- `.app-ground::before`: fixed to the viewport at z-index -2. Three stacked radial gradients on `ground`: 60% by 55% at 14% 6% in oklch(44% 0.2 296 / 0.55); 45% by 40% at 58% 0% in oklch(36% 0.16 300 / 0.45); 70% by 60% at 100% 100% in oklch(24% 0.09 280 / 0.6). This is the nebula. Gradients are used rather than blurred blobs.
- `.app-ground::after`: fixed at z-index -1, opacity 0.07, a 160px SVG `feTurbulence` tile (fractalNoise, base frequency 0.9, two octaves). This is the grain. It sits under the content and takes no pointer events.
- Content: the shell and everything in it.

**The Glass Budget Rule.** `backdrop-filter: blur(24px) saturate(140%)` appears on three selectors only:
- `.canvas`: 18px radius, `surface` fill, accent border at 26%.
- `.timeline`: pill radius, `surface-strong` fill, hairline border.
- (`.page` lost its blur in the shell redesign; the stage itself does not blur either. The budget is now two selectors.)

Blur is never nested. `RunViewer` and `CompareView` are not rendered inside `.page`, and the comparator's compact canvases set `backdrop-filter: none` and use `surface-strong`. Cards, cells, chips, pills, the telemetry table and the mobile sidebar body are translucent fills with a hairline and no blur. The cards are not glass.

Divergence: the direction contract in `web/src/app/layout.tsx` says glass for "the canvas and the timeline only". The build also blurs `.page`. This is recorded as built. The build enforces "never nested" by structure and by one override, not by a test. The stylesheet's own comment gives the reason: a nested blur "only blurs the panel itself and costs a pass".

**Shadow Vocabulary**
- **Canvas lift** (`box-shadow: 0 30px 80px oklch(10% 0.05 300 / 0.55), inset 0 1px 0 oklch(100% 0 0 / 0.06)`): the viewer and page canvas only.
- **Mobile timeline rise** (`box-shadow: 0 -14px 40px oklch(10% 0.05 300 / 0.6)`): the sticky timeline at 760px and below.
- **Play glow** (`box-shadow: 0 8px 28px oklch(62% 0.24 292 / 0.55)`): the 44px play orb.
- **Brand orb glow** (`box-shadow: 0 6px 20px oklch(62% 0.24 292 / 0.6), inset 0 -3px 6px oklch(40% 0.2 292 / 0.5)`): the 22px orb in the sidebar.
- **Large orb glow** (`box-shadow: 0 22px 60px oklch(62% 0.24 292 / 0.6), inset 0 -10px 20px oklch(40% 0.2 292 / 0.5)`): the 88px orb on the not-found page.
- **Thumb glow** (`box-shadow: 0 0 14px oklch(72% 0.2 295 / 0.8)`): the timeline thumb.
- **Masked cell highlight** (`box-shadow: inset 0 1px 0 oklch(100% 0 0 / 0.08)`): inset only, no outer shadow.
- Run swatches and end markers use a `color-mix(in oklch, var(--run-color) 60 to 70%, transparent)` glow.

### Named Rules
**The Flat Cells Rule.** Cards, token cells, chips and pills carry no outer shadow. Their depth comes from a translucent fill and a hairline.

**The Luminous Object Rule.** A glow belongs to a luminous object (the orbs, the play button, the timeline thumb, the run swatches) or to the canvas. The one other glow is the defrost drop-shadow, which lasts one reveal.

## Shapes

Soft and round, tighter than before. Tokens: `--radius-stage` 22px (the main panel), `--radius-panel` 18px (the canvas), `--radius-card` 14px (cards, the telemetry table, notices, compact canvases, the sidebar card), `--radius-control` 10px (nav rows, the prompt strip), `--radius-cell` 6px (masked cells), `--radius-pill` 999px (pills, chips, the timeline). Literals: icon buttons, candidate buttons, reason tags and tooltips 8px, the slider track 8px, fresh marks 6px, bars 2-3px, ticks 2px.

**Borders** are 1px throughout. The default is the hairline. Other border colours carry meaning: accent at 28% on the canvas; accent at 55% on prompt special tokens; accent at 45% on in-answer special tokens; amber at 60% on forced reasons; the red error tone at 50% on error notices; the run colour at 45% on comparator canvases and 55% on end badges. A masked cell uses white at 10%.

**Geometry:** circles for orbs, the play button and swatches. The timeline thumb is a 6 by 36px bar with a 3px radius. There are no sharp corners in the interface.

## Components

Quiet controls around one luminous object, and content in translucent cells.

### Pill (button and link)
- **Shape:** pill radius (999px), height 30px, padding 0 12px, 1px hairline border, 13px text, no wrap. An optional 14px line icon sits after the label in `text-muted` (before it on the back pill).
- **Fill:** `fill-1`. On hover (fine pointer only) `fill-2`.
- **Focus:** 2px accent outline, 2px offset.
- **Disabled:** muted text, `cursor: not-allowed`, no hover change.
- **Transition:** background-color 180ms ease-out-quint.
- **Used for:** the TopBar back pill and actions (Comparar, Manifiesto), Comparar grupo, "Volver a las corridas".

### Play orb
- **Shape:** 34px circle, with an 18px SVG play or pause glyph in white (99%).
- **Fill:** radial gradient at 35% 30%: oklch(88% 0.1 295), then accent at 50%, then accent-deep.
- **Shadow:** play glow.
- **Hover (fine pointer):** scale 1.06. **Active:** scale 0.94. Transition on transform, 160ms.
- **Disabled** (no forwards): opacity 0.4.
- **Focus:** 2px outline in the text colour, 3px offset. This is the one exception to the accent ring, because the orb is accent.
- **Label:** a visually hidden "Reproducir" or "Pausar".

### Card (translucent, not glass)
- **Shape:** 22px radius, 18px padding, 10px gap, content top-aligned.
- **Fill:** white at 3.5%, 1px hairline border. No shadow, no blur.
- **Title:** 0.875rem, weight 500, muted.
- **Used in the decision panel:** candidates (the list scrolls inside a max-height of 22rem), top-5 and reasons.
- **Empty copy:** muted 0.875rem.

### Timeline
- **Shape:** pill radius, 14px by 18px padding, 16px gap, `surface-strong` fill, hairline border, backdrop blur (see The Glass Budget Rule).
- **Order:** play orb, then the track (flex 1), then the readout.
- **Track:** 36px tall, 12px radius, white at 5%. The indicator is accent at 18%. The thumb is 6 by 36px with a 3px radius, in the text colour, with the thumb glow.
- **Ticks:** one per forward. Width is `max(1.5px, 100% / count - 2px)`, capped at 6px, with a 2px radius and colour oklch(80% 0.1 295 / 0.45). Height is the share of the busiest forward revealed, with a floor of 8%. The current tick uses the text colour.
- **Readout:** mono 0.8125rem, tabular, muted, no wrap.
- **Focus:** the thumb takes a 2px accent outline at 3px offset. The timeline is disabled when there are no forwards.
- **Behaviour:** see Accessibility. Dragging does not animate.
- **Narrow:** at 640px and below it wraps, with the track on its own row and a 28px radius. In the single-run viewer, at 760px and below, it sticks to the bottom (see Layout).

### Token canvas
- **Shape:** 28px radius, padding clamp(20px, 3vw, 40px), 1px accent border at 28%, `surface` fill, backdrop blur, canvas lift.
- **Compact (comparator):** 22px radius, padding 16px by 18px, `surface-strong` fill, no blur, a run-coloured border at 45%.
- **Text:** the canvas type, pre-wrap, with long pieces allowed to break anywhere.
- **Label:** an aria-label names the run or the forward.

#### Token cells
- **Masked position** (`.mask-cell`): an empty frosted cell. Inline-block, minimum width 2.4ch, height 1em, 10px radius, a 135-degree gradient from white at 11% to white at 4%, 1px border at white 10%, and an inset top highlight. It is `aria-hidden`. It has no blur because hundreds can be on screen at once.
- **Revealed at this forward** (`.cell-fresh`): 6px radius, accent at 16% fill, and a 2px accent line on the bottom edge. It stays for as long as the forward is selected, including while scrubbing. That is state, not motion.
- **Defrost:** only on steps (`data-animate="true"`). The fresh cell goes from opacity 0.25 with `blur(6px)` and a 10px accent drop-shadow to sharp, over 180ms with ease-out-quint. It runs once on top of the lasting mark.
- **Co-reveal underline** (`.co-run`): wraps pieces revealed together inside one word, with a 2px accent underline offset 0.22em. Gap: a fresh piece inside a co-run also carries the 2px bottom line, so two accent marks can stack. This has not been checked visually.
- **Special token pill** (`.cell-special`): an inline pill for stop tokens in the answer. Mono, 0.5em of the canvas text, line-height 2, 1px accent border at 45%, accent at 14% fill, muted text. When fresh it takes a full accent border and the text colour. Gap: at 0.5em it is about 7.5px in compact canvases and about 10px at the smallest single canvas, which is too small.
- **Prompt tokens:** plain prompt tokens are not pills. A 1px hairline tick separates them. Special prompt tokens are `.token-pill-special`: accent at 55% border, accent at 18% fill, text colour.

### Decision panel
- **Structure:** three cards (see Card and Layout). The panel is not remounted per forward, so keyboard focus survives a change of forward.
- **Candidates** (`.cand-button`): a full-width button in a grid of token, position, confidence and a 6px bar. The selected row has `aria-pressed="true"`, with an accent fill at 14%. Hover (fine pointer) adds white at 5%. Unchosen bars use oklch(62% 0.04 295 / 0.45). Chosen bars use the violet gradient. The threshold is a 1px amber line that overhangs the bar by 3px.
- **Chosen mark:** a 12px accent check before the token, with a hidden "revelada:" label.
- **Top-5:** token pills with their probabilities. The card title shows the selected position.
- **Reasons** (`.reason-tag`): hairline tags with a 14px radius. Forced reveals take an amber border (60%) and amber text.
- **Swap:** on a change of forward, opacity 0 to 1 and y 6px to 0 over 180ms (see Motion). No swap while scrubbing or playing.

### Telemetry table
- **Container:** `.glass-table`: 22px radius, oklch(24% 0.05 300 / 0.55) fill, hairline border, horizontal scroll when narrow. No blur.
- **Table:** 0.875rem, cell padding 10px by 14px, hairline row dividers (none under the last row). Headers are weight 500 and muted. Row headers are weight 400 and muted. Values are right-aligned with tabular figures.
- **Best value:** accent, weight 600, only on ranked rows. No value is highlighted when the metric has no agreed direction.
- **Column header:** a 10px run swatch and the run label. Missing values show an em dash.

### Prompt view (Benchmarks, 2026-10-26)
- **Layout:** one wrapping grid per model (`repeat(auto-fill, minmax(min(100%, 320px), 1fr))`), each cell a flat card (14px radius, white 3.5%, hairline, no blur); not-decoded and out-of-limit cells use a dashed border and no fill. Chosen over a horizontal strip so a model's settings sit together and the text keeps a readable measure; checked with 6 cells, not with the pilot's 21 (untested at that size).
- **Word highlights** (`.word`, a `<mark>` with no fill of its own): the underline is the flag, 2px at 0.22em offset: `amber` solid for OOV, `text-muted` dashed for a duplicate, `amber` double (3px) for both. The fill is the co-reveal that goes with the flag (the word's own pieces for OOV, the pair with the previous word for a duplicate): accent at 24% when co-revealed, none otherwise. Amber stays a line, never a fill. Each mark has a title that spells out the flag and both co-reveal fields. Not checked for colour-vision deficiencies; not reviewed by a human.

### Sidebar (navigation)
- **Places, not runs.** The sidebar lists where to go; the run list lives on the home page. Brand row, then the sections "Explorar" (Corridas `/`, current also on `/runs/*`; Comparar `/compare`; Benchmarks `/benchmarks`, current also on `/benchmarks/*`) and "Laboratorio" (Nuevo pedido, disabled with a "pronto" tag: stage 2), a hairline divider between sections, and a small card pinned at the bottom ("Etapa 1 · solo lectura").
- **Brand row:** the `.brand-mark` slot (a 40px square holding the 40px mascot, centred on the name), "dllm-planners" at 17px/600, and the collapse icon button (28px, 16px icon, `text-subtle`) at the right. In the rail the mascot is 32px. The phone bar uses a 28px mark.
- **Section label** (`.side-section`): 12px, `text-subtle`, 24px above and 6px below.
- **Nav row** (`.side-link`): 32px tall, 0 10px padding, radius 10px, a 16px line icon (`text-subtle`) and a 14px label (`text-muted`). Hover (fine pointer): `fill-1`, text colour. **Current** (`aria-current="page"`): text colour, `fill-2`, a 1px inset hairline ring, and the icon in accent (the Violet Means State rule). Disabled rows (`aria-disabled`) are spans, not links, in `text-subtle`.
- **Bottom card:** radius 14px, `fill-1`, hairline; a 28px round icon, a 13px/500 title and 11px `text-subtle` copy. No button: there is no action to offer in stage 1.
- **Rail** (wide screens): the collapse button folds the sidebar to 56px. Labels, section labels, the tag and the card hide; labels stay in the DOM as accessible names and show as a tooltip (12px, radius 8px) on hover and on keyboard focus. The column width transitions over 180ms (the one layout property animated, by request); the tooltip moves 4px and fades in 140ms. The state is `data-sidebar="collapsed"` on `<html>`, set before paint by an inline script from localStorage (`dllm-planners.sidebar`, read and written in try/catch) and kept in React with `useSyncExternalStore`.
- **Drawer** (760px and below): opened from the menu button in the stage bar; closes with Escape, the scrim, the close button or a navigation. Focus goes to the first link on open and back to the menu button on close. Off screen it is `visibility: hidden`, so its links leave the tab order.
- **Icons:** authored inline SVG on a 20-unit grid drawn at 16px with a 1.5 stroke (about 1.2px), round caps (`components/shell/icons.tsx`). No icon library.

### TopBar
- **Place:** the first row of the stage on the viewer and the comparator, spanning the panel (`full` column). Min height 30px, 12px below it.
- **Left:** a back pill (arrow and "Corridas", href `/`, accessible name "Volver a Corridas"), then a breadcrumb (`nav` "Ubicación", 13px, `text-subtle` ancestors, `text-muted` current with `aria-current="page"`, "/" separators at 35% that screen readers skip). Viewer: model / planner. Comparator: Comparar / N corridas. Home shows no back pill.
- **Right:** page actions as children (pills): Comparar and Manifiesto in the viewer (Manifiesto says it opens a new tab).
- **Narrow:** wraps at 760px; the breadcrumb hides at 520px.

### Notice
- **Shape:** 14px radius, 16px by 18px padding, 8px gap, 1px border.
- **Error tone** (default): red-hued border and fill (see Colors). `role="alert"`, announced at once. Blocks the page.
- **Info tone** (`data-tone="info"`): hairline border, white at 3.5% fill. `role="status"`, announced politely. For a page that waits on the reader, not one that is broken.
- **Title:** 1rem, weight 600. The page sets the heading level, and uses level 1 only when the notice is the page's only h1.
- **Detail:** mono 0.8125rem, muted, may break anywhere.
- **API failures** go through `LoadFailure`: "No hay conexión con la API local" with the start command, or "La API respondió N".

### Runs summary band (home)
- **Four flat cards** (`RunsSummary`): 14px radius, white 3.5% fill, hairline, 16px by 18px padding, no blur and no shadow. Columns `repeat(3, 1fr) 2.2fr`; at 1100px and below the strip takes its own row.
- **Count tiles:** label 12px/500 uppercase with tracking, value 32px/500 tabular. Corridas (note: age of the newest), Modelos (legend: a dot per model plus its name), Prompts (note: the largest group that can be compared, same model, revision and prompt).
- **Strip:** the NFE/token of every run, oldest first, one bar per run on a baseline hairline, coloured by model (`run-0` to `run-4`, by position in the sorted model list; a sixth model reuses a hue and the legend names every model). Bars share the width up to 44px each; height is the share of the largest value (min 2px). The strip is `aria-hidden`: the table carries the same numbers. Each bar has a title with planner, model and value.
- **Derived data only:** everything comes from the rows the page already has (`lib/runs/summary.ts`, tested). Nothing is invented or fetched.
- **Model dot:** the table's Modelo cell shows the same hue as an 8px dot, so a model keeps one colour on the page.
- **Divergences, recorded as built:** the Data-Only Hue rule said run hues appear in the comparator; the home now uses them as model identity. The "no panel inside the stage" rule is read as "no nested panels": these cards sit directly on the stage.

### Run groups and rows
Removed from `globals.css` in the shell redesign: the home page is a runs table built separately (its own CSS module, documented with that work). Home table: 14px body, 44px rows, 40px header at 12px/500 uppercase with 0.05em tracking, 14px cell padding, hairline row dividers, in a flat card (14px radius, white 3% fill, hairline). Toolbar: pills 32px, search 34px (280px wide), 14px text.

### Motion
The build has no motion section of its own, so these rules are recorded with the components they affect. The library is CSS transitions and keyframes, plus `motion/react` (`useAnimate`) for the decision panel swap only.

- **Curve:** `cubic-bezier(0.23, 1, 0.32, 1)` (ease-out-quint) for every transition and animation. The same curve is repeated in JavaScript in `DecisionPanel`. There is no token.
- **160ms:** side link colours and the play orb transform.
- **180ms:** pill background, the sidebar chevron rotation, the defrost, the end badge entrance (opacity, y 2px), and the decision swap. The playback step interval (`PLAY_INTERVAL_MS`) is also 180ms, so at play speed each defrost ends as the next forward starts. This is observed, not documented as intent.
- **200ms:** the phone drawer (transform x -100% to 0) and its scrim (opacity).
- **180ms / 140ms:** the rail (grid column width) and its tooltips (opacity, x -4px to 0).
- Durations and curves are literals. Gap: there are no duration or easing tokens.

**The Still Scrub Rule.** Scrubbing the timeline (drag or press on the track) never animates; the state changes at once. Only steps (arrow keys, play, Home and End) animate. The flag is `animate` in `usePlayback`.

**The State Stays Rule.** The fresh mark stays for as long as its forward is selected. The defrost plays once on top of it.

**Motion moves opacity and transform, with one exception.** The defrost also animates `filter` (blur and drop-shadow). The direction contract in `layout.tsx` says "opacity and transform only", so the defrost is a divergence, recorded as built. Width and position are not animated: candidate bars and the timeline indicator change instantly.

**Reduced motion** (`prefers-reduced-motion: reduce`): transitions are removed for side links, icon buttons, pills, the play orb, the rail and the drawer (it appears without sliding); rail tooltips keep only a linear opacity fade. The defrost and the end badge become opacity fades. The decision swap keeps only the opacity. The play orb's hover scale is not disabled under reduced motion, but without a transition it jumps.

### Accessibility
- **Contrast:** `text`, `text-muted` and `text-subtle` are tested at 4.5:1 on `ground`, `ground-deep` and `stage`, and so are the five run hues. Other pairs are computed, not tested. Composited surfaces are not measured (see Colors).
- **Focus:** every interactive element has a 2px outline with a 2px offset in accent. The play orb uses the text colour at 3px offset. The timeline thumb uses accent at 3px offset through `:has(input:focus-visible)`.
- **Keyboard:** the timeline is fully keyboard operable. Arrow keys step (a window handler, skipped when a slider or a text field has focus). Home and End jump to the start and end. Space plays or pauses, except when a button has focus, where the button keeps Space. A focused slider handles its own keys, including PageUp and PageDown. A held Space triggers one toggle.
- **Names:** the thumb is labelled "Forward actual" and announces its value through `getAriaValueText`. The play button has a visually hidden label. The prompt strip is a focusable region with a label that gives its token count. Masked cells are `aria-hidden`. Candidates use `aria-pressed`, and the current link uses `aria-current`.
- **Colour is not the only identifier:** every run in the comparator is labelled by its planner name, and the swatches are `aria-hidden`.
- **Hover:** hover effects are gated by `(hover: hover) and (pointer: fine)`, so touch screens do not keep a pressed-looking state.
- **Projector:** the vault marks projector legibility as a hypothesis. It has not been tested.

## Do's and Don'ts

### Do:
- **Do** show the number, the state and the reason next to the canvas. No panel may hide a token, a number or a state (product principle 1).
- **Do** take surfaces and text from the `:root` tokens. A new colour becomes a token and gets its pair added to `contrast.test.ts`.
- **Do** mark a state with a violet fill or a 2px accent line, and mark data with amber or a run hue.
- **Do** give every new interactive element a 2px accent focus ring with a 2px offset.
- **Do** make new steppers go through the same `moveTo` and `animate` flag as the timeline.
- **Do** keep reduced motion to opacity.

### Don't:
- **Don't** add `backdrop-filter` outside `.canvas` and `.timeline`, and never inside one of them.
- **Don't** nest panels inside the stage: content and flat cards sit directly on it, never a card in a card.
- **Don't** grow the type back: new UI takes the type tokens (`--text-*`); hierarchy comes from contrast and space.
- **Don't** set `backdrop-filter` on the compact comparator canvases; they keep `none`.
- **Don't** animate width, height or position for a state change.
- **Don't** animate while scrubbing. The state wins.
- **Don't** signal an error in violet. Errors use the red-hued Notice tone. Violet is the info tone.
- **Don't** use amber or the run hues decoratively.
- **Don't** add drop shadows to cards, cells or chips. They are flat.
- **Don't** rely on hover for anything a touch user needs.
- **Don't** read violet in the comparator as a run identity by itself. Run 0 and the best value share it, so the label and the position carry the identity.

## Mascot

`components/brand/Mascot.tsx` is the brand mark: an original squat creature on an 11x7 cell grid, echoing the token cells of the viewer. It is not derived from any Anthropic artwork.

- **Drawing:** wider than tall, flat top, two small antenna nubs, two stubby feet, eyes as dark two-cell-tall slots (negative space). Cell gap is 8% so it reads as a solid shape at 28px. Two body tones only: `accent` and a lighter top-light row (`oklch(88% 0.1 295)`, also the nubs).
- **Signature:** two cells (forehead and right cheek) stay "masked" (frosted outline, faint fill) and are revealed now and then, nodding to masked diffusion. Each unmasks for about 0.9s every 7.2s, staggered. Reduced motion: they stay masked.
- **Build:** inline SVG, motion in CSS keyframes (no JS state, no new dependency). WAAPI or `motion` would add hydration and cleanup work for loops that CSS already covers; Lottie or Rive would add a runtime for a 50-rect shape. Geometry and the seeded reveal order live in `lib/brand/mascot.ts` (pure, tested).
- **Props:** `size` (default 28; height follows the 11:7 ratio, so no layout shift), `state` (`idle` or `busy`), `className`, `aria-label` (default "dllm-planners") or `decorative` for `aria-hidden`.
- **Motion:** on mount the cells resolve from faint to solid in a seeded, non-sequential order. Idle: the eyes blink every 5.6s (scaleY) and the body breathes (scale 1 to 1.025, 6s). Hover or focus on the svg: a ripple from the centre outwards (fine pointer only). `busy`: a looping shimmer in the same diffusion order. Only opacity and transform are animated.
- **Reduced motion:** all animation is removed; the final pose is shown.
- **Colour:** `accent`, the lighter violet, and `ground-deep` for the eye slots. Checked by eye on `ground` at 28, 48 and 96px; not contrast-tested.
