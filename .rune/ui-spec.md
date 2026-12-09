# UI specifications
Locked: 2026-12-09

The dashboard and the public site each keep their own layout contract.

# UI Specification: Neural Memory Dashboard
Locked: 2026-12-09 | Mood: Confident

## Layout Decisions

- Page content is full width of the main column. No centered marketing max-width.
- Sidebar: yes. 224px expanded, 64px collapsed, off-canvas below 768px.
- Content density: balanced. 24px between sections, 16px inside cards.
- Cards are equal in a KPI row. The neuron count is the hero metric at 48px. Other KPIs are 32px.

## Visual Hierarchy Rules

- Primary action: teal fill, one per card (Run recall, Preview maintenance, Retry).
- Secondary action: outline. Limit chips and the neighborhood toggle are outline until selected.
- Data emphasis: JetBrains Mono for counts, latency, activation, and ids.
- Section separation: 24px gap plus a 1px border on cards. Do not also change the page background per section.

## Component Decisions

- Cards: bordered surface (`--nm-surface`), 12px radius. Not glass.
- Tables: minimal row borders, not striped. The brain list is the only table.
- Forms: stacked label above control, 16px text, 44px control height.
- Navigation: left sidebar grouped into Overview, Visualize, Data, Analyze, System. Recall sits in Overview because it is a primary task.

## Locked screens

- Overview: hero neuron count, three supporting counts, project cards when projects exist, brain table with grade.
- Recall: query, depth, answer with confidence and latency, activation bars.
- Graph: search, type filters, neighborhood, sigma canvas, detail panel (content, tier, trust, provenance, neighbors).
- Insights health: radar, warnings, maintenance preview that does not delete.
- Below 768px: drawer navigation, stacked graph detail under the canvas.

## Locked Anti-Decisions

- No purple accent.
- No permanent sidebar on a 375px viewport.
- No apply-consolidation button. Preview only.
- No second chart library.

## Unwired Elements

| Element | Location | Why unwired | Owner of wiring |
| --- | --- | --- | --- |
| Apply consolidation | Health maintenance card | Preview is safe; applying deletes synapses and needs a second confirm | future maintenance task |
| Project filter on the graph | Overview project cards | Projects are listed; filtering the sigma graph by project id is not wired | future graph task |
| Import file button | not on Recall | Import already lives on Brain Store | store page |

# UI Specification: NeuralMemory
Locked: 2026-12-09 | Mood: Confident

## Layout Decisions

- Marketing max-width: 1120px, horizontal padding 24px (20px under 768px).
- Docs: Starlight sidebar, 280px, collapsible to a top drawer under 50rem. Content density balanced.
- Landing hero: 1.15fr / 0.85fr from 960px up. Below 960px the recall flow stacks under the lede, after the install command, not beside a clipped column.
- Pro: the hero copy sits on an opaque panel over the galaxy. Feature sections are full width. A static still replaces the canvas under 760px and when motion is reduced.
- Card sizing: varied. The landing bento has one 2×2 cell and three smaller cells. Nowhere else uses a uniform 3-up card row.

## Visual Hierarchy Rules

- Primary action: accent fill, 48px height, Space Grotesk 600, 16px. One per viewport. Landing: the install command’s Copy plus “Start in 2 minutes” are the same action (install). Pro: “Get Pro — $9/mo”.
- Secondary action: 1.5px border, transparent fill, same height. Max two per section (“See how it works”, “Pay by bank transfer”).
- Data emphasis: JetBrains Mono 500 for prices, version, star count, timings (47ms, 134ms).
- Section separation: background shift (base / surface / base) plus 64px padding. Not a card border on every section.

## Component Decisions

- Header: 64px, sticky, opaque `--bg-base`, bottom hairline. Logo mark 32px, wordmark Space Grotesk 600 18px. Docs link, Pro link, theme, GitHub. Mobile: a 48px menu button opens a `<dialog>`.
- Docs header: Starlight’s, restyled to the same mark, type, and tokens. One banner, not two.
- Command block: surface panel, mono 15px, Copy as a real `<button>` at the end of the row.
- Tables: minimal, hairline rows, no zebra. Header row meta 14px, uppercase, tracking 0.06em.
- FAQ: native `<details>`. Summary is 18px, min-height 48px.
- Pricing on Pro: three columns from 800px, stacked under that. Pro column uses a 1.5px accent border. Free is not visually punished.
- Checkout: `<dialog>` with labelled email and GitHub fields, error paragraph, and a disabled-while-pending submit button.
- Navigation: top bar on marketing, sidebar on docs. Same destination names.

## Locked Anti-Decisions

- No centered hero.
- No purple accent and no gradient mesh.
- No three equal “feature cards” as the feature section.
- No neuron labels positioned over the canvas.
- No tab UI that hides install snippets.
- No second banner.
- No Polar.js CDN embed. Checkout is a POST to `https://pay.theio.vn/checkout/polar` and a redirect to the returned URL, which is what the current page does after the modal.
- No `neural-memory-pro` package name. Current docs install `neural-memory` and activate a key.

## Unwired Elements

| Element | Location | Why unwired | Owner of wiring |
|---|---|---|---|
| None | — | Checkout, copy, theme, menu, and terminal replay are wired. | — |

## Page recipes

### Landing (`/`)

1. Header.
2. Asymmetric hero: eyebrow, h1, lede, primary install command, two alternate commands, “Start in 2 minutes” and “See how it works”. Right: recall flow (same six labels as `.rune/diagrams/recall-flow.html`). The dashboard pipeline diagram is `.rune/diagrams/dashboard-recall.html`.
3. Trust strip: 246 stars, Glama rated A, MCP Registry id, 17 clients, Python 3.11+, MIT.
4. Client names, all 17, wrapping. Link to `/guides/clients/`.
5. How it works, three numbered steps.
6. Bento: recall (large), remember, recap, and the 63-vs-10 tool note.
7. Comparison, two columns then the table from `docs/index.md`.
8. Three use cases as numbered bands.
9. Free vs Pro table, link to `/landing/pro/` and `/landing/pricing/`.
10. Four FAQ answers taken from `docs/FAQ.md`.
11. Footer.

### Pro (`/landing/pro/`)

1. Same header. No footer. The page is one viewport on desktop.
2. Full-bleed galaxy on the left. Cluster buttons sit in that field. The right dock is the only text column.
3. Horizontal tabs inside the dock: Free, Cone, Merge, Compress, Tiers, Engine, Pricing. Each tab panel holds that cluster’s facts. Checkout lives in Pricing (`#checkout`).
4. Tabs advance every 7 seconds with a progress bar. Hover, focus, or a click pauses. A cluster button and its tab stay in sync, and the galaxy view eases toward that knot.
5. Reduced motion: no auto-advance, static galaxy still. Mobile stacks the galaxy, then the cluster row, then the dock.
6. “Get Pro — $9/mo” stays pinned in the dock.

`/landing/pro-landing.html` is a noindex refresh page pointing at `/landing/pro/`.

### Docs

Starlight sidebar matches the MkDocs nav. Generated markdown keeps titles, descriptions, and heading anchors (`{#id}`). Admonitions become Starlight asides. Material tabs become stacked headings so every client snippet is visible.
