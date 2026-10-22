---
name: dllm-planners trace viewer
description: Dark violet, read-only viewer for dLLM decode traces. The canvas of revealed tokens is the hero, with the decision behind each forward pass beside it.
colors:
  ground: "oklch(12% 0.035 300)"
  ground-deep: "oklch(9% 0.03 300)"
  surface: "oklch(20% 0.045 300 / 0.5)"
  surface-strong: "oklch(24% 0.05 300 / 0.82)"
  hairline: "oklch(80% 0.06 300 / 0.16)"
  text: "oklch(95% 0.012 300)"
  text-muted: "oklch(80% 0.035 300)"
  accent: "oklch(72% 0.2 295)"
  accent-deep: "oklch(60% 0.24 292)"
  amber: "oklch(84% 0.16 80)"
  run-0: "oklch(72% 0.2 295)"
  run-1: "oklch(72% 0.2 215)"
  run-2: "oklch(72% 0.2 10)"
  run-3: "oklch(72% 0.2 130)"
typography:
  display:
    fontFamily: "Geist, ui-sans-serif, system-ui, sans-serif"
    fontSize: "clamp(1.75rem, 1.3rem + 1.6vw, 2.75rem)"
    fontWeight: 600
    letterSpacing: "-0.02em"
  headline:
    fontFamily: "Geist, ui-sans-serif, system-ui, sans-serif"
    fontSize: "clamp(1.25rem, 1.05rem + 0.8vw, 1.75rem)"
    fontWeight: 600
    lineHeight: 1.2
    letterSpacing: "-0.015em"
  title:
    fontFamily: "Geist, ui-sans-serif, system-ui, sans-serif"
    fontSize: "clamp(1.25rem, 1rem + 0.8vw, 1.75rem)"
    fontWeight: 500
    lineHeight: 1.3
  body:
    fontFamily: "Geist, ui-sans-serif, system-ui, sans-serif"
  label:
    fontFamily: "Geist, ui-sans-serif, system-ui, sans-serif"
    fontSize: "0.8125rem"
  canvas:
    fontFamily: "Geist, ui-sans-serif, system-ui, sans-serif"
    fontSize: "clamp(1.25rem, 1rem + 1.4vw, 2.25rem)"
    lineHeight: 1.7
  mono:
    fontFamily: "Geist Mono, ui-monospace, monospace"
    fontSize: "0.8125rem"
    lineHeight: 1.75
rounded:
  panel: "28px"
  cell: "10px"
  pill: "999px"
components:
  pill:
    backgroundColor: "oklch(100% 0 0 / 0.04)"
    textColor: "{colors.text}"
    rounded: "{rounded.pill}"
    padding: "8px 14px"
  pill-hover:
    backgroundColor: "oklch(100% 0 0 / 0.08)"
  pill-disabled:
    textColor: "{colors.text-muted}"
  chip:
    backgroundColor: "oklch(100% 0 0 / 0.03)"
    textColor: "{colors.text-muted}"
    typography: "{typography.label}"
    rounded: "{rounded.pill}"
    padding: "4px 10px"
  card:
    backgroundColor: "oklch(100% 0 0 / 0.035)"
    textColor: "{colors.text}"
    rounded: "22px"
    padding: "18px"
  timeline:
    backgroundColor: "{colors.surface-strong}"
    textColor: "{colors.text}"
    rounded: "{rounded.pill}"
    padding: "14px 18px"
  canvas:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.text}"
    typography: "{typography.canvas}"
    rounded: "{rounded.panel}"
    padding: "clamp(20px, 3vw, 40px)"
  play-orb:
    backgroundColor: "{colors.accent}"
    textColor: "oklch(99% 0 0)"
    rounded: "50%"
    width: "44px"
    height: "44px"
  side-link:
    textColor: "{colors.text-muted}"
    rounded: "12px"
    padding: "6px 10px"
  side-link-current:
    backgroundColor: "oklch(72% 0.2 295 / 0.16)"
    textColor: "{colors.text}"
  notice:
    backgroundColor: "oklch(30% 0.06 25 / 0.35)"
    textColor: "{colors.text}"
    rounded: "20px"
    padding: "20px"
  token-pill:
    backgroundColor: "oklch(100% 0 0 / 0.03)"
    rounded: "{rounded.pill}"
    padding: "3px 8px"
---

# Design System: dllm-planners trace viewer

## Overview

**Creative North Star: not named.** Neither the build nor the vault names one. Choosing it is a human decision and is still open.

The viewer is a dark, violet, read-only instrument for one job: show the decision behind every forward pass of a masked diffusion language model, not only the final text. The canvas of revealed tokens is the hero, a large frosted surface at the centre of the viewer. The timeline, the decision cards and the numbers sit around it and never cover it. The density is operational: four researchers use it daily. A possible conference demo would show it to people outside the project; PRODUCT.md leaves that undecided.

The ground is a dark aubergine with a fixed violet nebula and a faint grain. Depth comes from translucent violet fills, hairline borders and blur on three large surfaces, not from shadows on cards. The glow is reserved for a few luminous objects: the brand orb, the play orb, the timeline thumb and the run swatches. Cards and cells do not glow. Violet is the only saturated colour used for actions and for the current state. Amber and the four run hues appear only as data.

The motion is quiet and state-driven. A token revealed by a step defrosts from blur to sharp. Scrubbing the timeline never animates, and under reduced motion the reveal becomes an opacity fade. The interface copy is Spanish; code and identifiers are English.

**Key Characteristics:**
- Dark only: one theme, `color-scheme: dark`. No light theme exists.
- Violet-tinted neutrals (hue 300) that differ in lightness and alpha, not in hue.
- The canvas is the largest surface; numbers and reasons sit beside it.
- Translucent fills with 1px hairlines; blur on three surfaces only.
- Pill controls, one luminous orb, soft radii from 2px to 999px.
- Geist for text, Geist Mono for data.

**Status:** Scan mode, read from the built code at commit 8abe07b on branch cv/feat-trace-viewer. Commits up to 02ec3d5 change component labels and the 1-based forward numbering only: no styles, tokens or PRODUCT.md changes. The Creative North Star, the descriptive colour names and the synthesized tonal ramps in `.impeccable/design.json` are the documenter's wording and have not been reviewed by a human.

## Colors

Violet-tinted neutrals (one hue, 300 degrees) with one violet accent for actions and the current state. Saturated colours beyond the accent carry data only.

Values are the `:root` tokens in `web/src/app/globals.css`, written as OKLCH and kept in OKLCH.

### Primary
- **Electric Violet** (`accent`, oklch(72% 0.2 295)): the only saturated action colour. Used on the play orb (gradient stop at 50%), the current sidebar link (16% fill and a 1px inset ring at 35%), the chosen candidate bar (gradient from oklch(55% 0.2 295) to oklch(82% 0.14 295)), fresh tokens (16% fill and a 2px bottom line), the co-reveal underline, the special prompt token border, the timeline indicator (18% fill), the timeline thumb glow, focus rings, and the best telemetry value.
- **Deep Violet** (`accent-deep`, oklch(60% 0.24 292)): the far stop of the play orb and brand orb gradients. Not used as text. Computed at 4.6:1 on the ground, which is borderline.

### Secondary
- **Run hues** (`run-0` to `run-3`, oklch(72% 0.2 H)): H = 295 (violet, the same value as `accent`), 215 (azure), 10 (rose), 130 (lime). They share lightness and chroma so no run looks more important. Used only in the comparator: swatches, run titles, end markers, the end badge border (55%) and the telemetry column swatch.

### Tertiary
- **Signal Amber** (`amber`, oklch(84% 0.16 80)): the threshold line on candidate bars (1px, overhanging the bar by 3px) and forced-reveal reason tags (60% border, amber text). Never a fill.

### Neutral
- **Aubergine Ground** (`ground`, oklch(12% 0.035 300)): the base under the nebula.
- **Night Aubergine** (`ground-deep`, oklch(9% 0.03 300)): the body background.
- **Violet Glass** (`surface`, oklch(20% 0.045 300 / 0.5)): fill of the page panel and the viewer canvas.
- **Deep Violet Glass** (`surface-strong`, oklch(24% 0.05 300 / 0.82)): fill of the timeline, the compact comparator canvases and the mobile sidebar body.
- **Violet Hairline** (`hairline`, oklch(80% 0.06 300 / 0.16)): default 1px borders and dividers.
- **Violet-White Text** (`text`, oklch(95% 0.012 300)): primary text, the current tick and the thumb.
- **Lilac Muted Text** (`text-muted`, oklch(80% 0.035 300)): secondary text, labels and inactive links.

**Literal fills (not tokens):** white at 3% (chips, token pills), 3.5% (cards), 4% (pills), 5% (timeline track, hover on candidates and side links), 7% (candidate bar track), 8% (pill hover), 4% to 11% (masked cell gradient). Gap: this translucent white ladder has no tokens.

**Off-token colours (gaps):** the error notice uses a red hue, oklch(72% 0.16 25 / 0.5) for the border and oklch(30% 0.06 25 / 0.35) for the fill, and neither is in `:root`. The accent tints at 14%, 16%, 18%, 20% and 22% are literals. So is the telemetry table fill, oklch(24% 0.05 300 / 0.55).

**Contrast.** `web/src/lib/theme/contrast.test.ts` asserts that `text` and `text-muted` reach 4.5:1 on `ground` and `ground-deep`. That is the only pair in the suite. The documenter computed the other pairs with the same formula on the two solid grounds, and these are not in the suite: `text` 17.6 and 17.9; `text-muted` 10.8 and 11.0; `accent` 7.4 and 7.5; `amber` 12.2 and 12.4; `run-1` 9.5 and 9.7; `run-2` 7.2 and 7.3; `run-3` 8.7 and 8.8; `accent-deep` 4.6 and 4.7; the error red 7.7 and 7.8. Composited surfaces (translucent fills over the nebula) and the projector are not measured.

### Named Rules
**The Violet Means State Rule.** Violet marks what is selected, revealed or best at the current forward: the play orb, the current link, the chosen candidate, fresh tokens, co-reveal underlines and the best telemetry value. Violet is also the color of run 0, so in the comparator a violet swatch and a violet "best" value share one hue.

**The Data-Only Hue Rule.** Amber and the four run hues encode data: a threshold, a forced reveal, or a run's identity in the comparator. Nothing decorative takes them.

## Typography

**Display Font:** Geist (fallbacks: ui-sans-serif, system-ui, sans-serif), loaded with `next/font/google` as `--font-geist-sans`.
**Body Font:** Geist, the same stack.
**Label/Mono Font:** Geist Mono (fallbacks: ui-monospace, monospace), loaded as `--font-geist-mono`.

**Character:** One grotesque carries the titles, prose and labels. Its mono marks identifiers, prompt pieces, candidate tokens and the timeline readout. There is no display face: the largest type is the answer on the canvas. The vault's reference note found Geist a good fit.

### Hierarchy
- **Display** (600, clamp(1.75rem, 1.3rem + 1.6vw, 2.75rem), letter-spacing -0.02em): page titles "Corridas" and "Comparación", and the not-found heading.
- **Headline** (600, clamp(1.25rem, 1.05rem + 0.8vw, 1.75rem), line-height 1.2, letter-spacing -0.015em): the planner name in the viewer header. It stays quiet next to the canvas on purpose.
- **Title** (500, clamp(1.25rem, 1rem + 0.8vw, 1.75rem), line-height 1.3, balanced wrapping): group titles (the prompt preview).
- **Canvas** (400, clamp(1.25rem, 1rem + 1.4vw, 2.25rem), line-height 1.7, pre-wrap): the answer at the chosen forward. Compact comparator canvases use 0.9375rem at line-height 1.6.
- **Body** (400, inherited 16px): running text and notices. The build sets no maximum line length; only the not-found copy has one (52ch).
- **Label** (400, 0.8125rem to 0.875rem): chips, pills, side links, table headers, reason tags and readouts. Card titles are 0.875rem at weight 500. End badges are 0.75rem.
- **Mono** (400, 0.8125rem, line-height 1.75 in the prompt): the prompt strip, candidate tokens, run ids, notice detail and the timeline readout. Planner names in run rows are 0.9375rem.

Weights in use: 400 by default, 500 for titles and table headers, 600 for the brand, display, headline, notice titles and the best value.

### Named Rules
**The Mono Is For Data Rule.** Mono marks identifiers, planner names, prompt and candidate tokens, and the timeline readout. Running text and titles stay in the sans. Numbers in tables use the sans with tabular figures (`.num`).

## Layout

**Spatial model.** One shell grid: a sidebar of `minmax(220px, 280px)` beside a `minmax(0, 1fr)` stage. The gap and padding are 20px, and the shell is at least `100dvh` tall. The sidebar is sticky (top 20px, `max-height: calc(100dvh - 40px)`). The stage has `min-width: 0`.

**Page and viewer.** A page is one panel with a 24px gap and 28px padding. The viewer is a column with a 22px gap; its header wraps with 12px and 16px gaps. The decision cards use the columns `minmax(0, 1.4fr) repeat(2, minmax(0, 1fr))` with a 14px gap. The comparator canvases use `repeat(auto-fit, minmax(min(100%, 340px), 1fr))` with a `10px 14px` gap. Each run spans a title row and a canvas row through subgrid, so titles line up across runs.

**Responsive behaviour.**
- At 960px and below, the decision cards stack into one column.
- At 760px and below, the shell becomes one column with a 12px gap and 12px padding. The sidebar becomes static and folds into a "Corridas" pill whose body opens below it (max-height 60dvh, 20px radius, surface-strong fill). The page padding drops to 20px and run rows become one column.
- At 640px and below, the timeline wraps and its track takes a full row.

**The Canvas Leads Rule.** The canvas is the widest surface in the viewer and sits above the timeline and the decision cards. Numbers and reasons go beside it or below it, never on top of it.

**The Timeline Anchor Rule.** In the single-run viewer, at 760px and below, the timeline is the last item and sticks to the bottom of the viewport, with an 8px inset plus the safe-area inset. Scrubbing stays reachable while the canvas and the cards scroll. Gap: the comparator's timeline does not stick (its wrapper is `.compare-timeline`, outside `.viewer`), so this rule is not in the comparator.

**Spacing rhythm (observed, not tokenized).** Values in use: 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 28 and 40px. Inside controls and lists the rhythm is 6 to 10px; inside cards and the timeline it is 14 to 18px; between regions it is 20 to 28px. Gap: the build has no spacing tokens.

## Elevation & Depth

The system is hybrid. Tonal layering (translucent violet fills and hairlines) carries most of the depth. Shadows and glows are reserved for the canvas and for luminous objects. Blur is reserved for three large surfaces.

**Layering, from the back:**
- Body background: `ground-deep`.
- `.app-ground::before`: fixed to the viewport at z-index -2. Three stacked radial gradients on `ground`: 60% by 55% at 14% 6% in oklch(44% 0.2 296 / 0.55); 45% by 40% at 58% 0% in oklch(36% 0.16 300 / 0.45); 70% by 60% at 100% 100% in oklch(24% 0.09 280 / 0.6). This is the nebula. Gradients are used rather than blurred blobs.
- `.app-ground::after`: fixed at z-index -1, opacity 0.07, a 160px SVG `feTurbulence` tile (fractalNoise, base frequency 0.9, two octaves). This is the grain. It sits under the content and takes no pointer events.
- Content: the shell and everything in it.

**The Glass Budget Rule.** `backdrop-filter: blur(24px) saturate(140%)` appears on three selectors only:
- `.page`: 28px radius, `surface` fill, hairline border.
- `.canvas`: 28px radius, `surface` fill, accent border at 28%.
- `.timeline`: pill radius, `surface-strong` fill, hairline border.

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

Soft and round. Controls are pills (999px). Large surfaces use 28px. Cards and the telemetry table use 22px, notices and the mobile sidebar body 20px, run rows 16px, the prompt strip, candidate buttons and reason tags 14px, side links 12px, masked cells 10px, fresh marks 6px, bars 3px, ticks 2px.

Only 28px, 10px and 999px are tokens (`--radius-panel`, `--radius-cell`, `--radius-pill`). The other radii are literals. Gap: the radius scale is three tokens and about eight literal values.

**Borders** are 1px throughout. The default is the hairline. Other border colours carry meaning: accent at 28% on the canvas; accent at 55% on prompt special tokens; accent at 45% on in-answer special tokens; amber at 60% on forced reasons; the red error tone at 50% on error notices; the run colour at 45% on comparator canvases and 55% on end badges. A masked cell uses white at 10%.

**Geometry:** circles for orbs, the play button and swatches. The timeline thumb is a 6 by 36px bar with a 3px radius. There are no sharp corners in the interface.

## Components

Quiet controls around one luminous object, and content in translucent cells.

### Pill (button and link)
- **Shape:** pill radius (999px), padding 8px 14px, 1px hairline border, 0.875rem text.
- **Fill:** white at 4%. On hover (fine pointer only) white at 8%.
- **Focus:** 2px accent outline, 2px offset.
- **Disabled:** muted text, `cursor: not-allowed`, no hover change.
- **Transition:** background-color 180ms ease-out-quint.
- **Used for:** Comparar, Manifiesto, Comparar grupo, "Volver a las corridas", the mobile "Corridas" toggle, and the disabled "Nuevo pedido · etapa 2" placeholder.

### Play orb
- **Shape:** 44px circle, with an 18px SVG play or pause glyph in white (99%).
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

### Side link (sidebar navigation)
- **Shape:** 12px radius, 6px by 10px padding, muted text.
- **Hover (fine pointer):** white at 5%, text colour.
- **Current** (`aria-current="page"`): text colour, accent at 16% fill, 1px inset accent ring at 35%. Hover on the current link raises the fill to 22%.
- **Focus:** 2px accent outline, 2px offset.
- **Group heading** (`.side-group`): 0.875rem, two-line clamp, text colour, not a link.
- **Brand:** a 22px orb and "dllm-planners" at weight 600.
- **Transition:** background-color and colour, 160ms.

### Notice
- **Shape:** 20px radius, 20px padding, 8px gap, 1px border.
- **Error tone** (default): red-hued border and fill (see Colors). `role="alert"`, announced at once. Blocks the page.
- **Info tone** (`data-tone="info"`): hairline border, white at 3.5% fill. `role="status"`, announced politely. For a page that waits on the reader, not one that is broken.
- **Title:** 1.125rem, weight 600. The page sets the heading level, and uses level 1 only when the notice is the page's only h1.
- **Detail:** mono 0.8125rem, muted, may break anywhere.
- **API failures** go through `LoadFailure`: "No hay conexión con la API local" with the start command, or "La API respondió N".

### Run groups and rows
- **Group:** a block with an 18px top padding and a 1px hairline top border. It holds a title (Title role), a muted 0.875rem meta line, an optional "Comparar grupo" pill, and the rows. Groups are separated by 28px.
- **Run row:** a 16px radius, 12px by 14px padding, a transparent 1px border, and a four-column grid (planner in mono, regime, numbers, and a muted date). Hover (fine pointer) gives a hairline border and white at 4%. Focus gives the accent outline.

### Motion
The build has no motion section of its own, so these rules are recorded with the components they affect. The library is CSS transitions and keyframes, plus `motion/react` (`useAnimate`) for the decision panel swap only.

- **Curve:** `cubic-bezier(0.23, 1, 0.32, 1)` (ease-out-quint) for every transition and animation. The same curve is repeated in JavaScript in `DecisionPanel`. There is no token.
- **160ms:** side link colours, run row colours and borders, and the play orb transform.
- **180ms:** pill background, the sidebar chevron rotation, the defrost, the end badge entrance (opacity, y 2px), and the decision swap. The playback step interval (`PLAY_INTERVAL_MS`) is also 180ms, so at play speed each defrost ends as the next forward starts. This is observed, not documented as intent.
- **200ms:** the mobile sidebar opening (opacity, y -6px to 0).
- Durations and curves are literals. Gap: there are no duration or easing tokens.

**The Still Scrub Rule.** Scrubbing the timeline (drag or press on the track) never animates; the state changes at once. Only steps (arrow keys, play, Home and End) animate. The flag is `animate` in `usePlayback`.

**The State Stays Rule.** The fresh mark stays for as long as its forward is selected. The defrost plays once on top of it.

**Motion moves opacity and transform, with one exception.** The defrost also animates `filter` (blur and drop-shadow). The direction contract in `layout.tsx` says "opacity and transform only", so the defrost is a divergence, recorded as built. Width and position are not animated: candidate bars and the timeline indicator change instantly.

**Reduced motion** (`prefers-reduced-motion: reduce`): transitions are removed for side links, pills, run rows, the play orb and the chevron. The defrost, the end badge and the sidebar opening become opacity fades. The decision swap keeps only the opacity. The play orb's hover scale is not disabled under reduced motion, but without a transition it jumps.

### Accessibility
- **Contrast:** `text` and `text-muted` are tested at 4.5:1 on both grounds. Other pairs are computed, not tested. Composited surfaces are not measured (see Colors).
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
- **Don't** add `backdrop-filter` outside `.page`, `.canvas` and `.timeline`, and never inside one of them.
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
