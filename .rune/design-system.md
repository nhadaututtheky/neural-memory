# Design System: Neural Memory Dashboard
Last Updated: 2026-12-09
Platform: web
Domain: Developer Tools
Style: Warm minimal dashboard
Mood: Confident

The product already shipped a warm-cream surface and a teal accent. This contract keeps that identity so the parallel Astro site can share the same `--nm-*` variables. Dark mode is a first-class theme, not an afterthought. Purple is not the accent: this is a developer tool, and indigo was the previous generic default.

## Mood

Confident. Cool-neutral structure on a warm paper background. Medium-heavy display type (600). Spacing on an 8px grid. Motion is a short ease-out, never a decorative delay. Shadows are the tokens below, not a blur stack.

Resolved constraints:

- Color temperature: warm neutrals, teal accent at hue 186
- Type weight: display 600, body 400, numbers 600 mono
- Whitespace: 16px page padding on mobile, 24px from 640px
- Motion: 160ms press, 250ms sidebar, ease-out `cubic-bezier(0.16, 1, 0.3, 1)`
- Shadow: `--shadow-sm` 0 1px 2px, `--shadow-md` 0 4px 8px

## Color Tokens

### Primitive

- `--nm-accent` light: `oklch(51% 0.096 186)` (teal, replaces the old indigo button)
- `--nm-accent` dark: `oklch(80% 0.12 180)`
- Chart series are separate hues (teal, violet, cyan, amber, green, rose). They are data colors, not the brand accent.

### Semantic

| Token | Light | Dark | Use |
| --- | --- | --- | --- |
| `--nm-bg` | `oklch(97.8% 0.008 95)` | `oklch(17% 0.012 80)` | page background |
| `--nm-surface` | `oklch(95.4% 0.012 92)` | `oklch(21% 0.014 80)` | cards |
| `--nm-elevated` | `oklch(96.6% 0.01 95)` | `oklch(25% 0.014 78)` | popovers |
| `--nm-text` | `oklch(24% 0.015 70)` | `oklch(95% 0.012 90)` | primary text |
| `--nm-text-muted` | `oklch(48% 0.02 70)` | `oklch(78% 0.016 85)` | secondary text |
| `--nm-border` | `oklch(86% 0.016 85)` | `oklch(32% 0.014 80)` | borders |
| `--nm-accent` | see primitive | see primitive | actions, focus, active nav |
| `--nm-accent-hover` | `oklch(from var(--nm-accent) calc(l - 0.06) c h)` | `oklch(from var(--nm-accent) calc(l + 0.05) c h)` | hover |
| `--nm-accent-subtle` | `oklch(from var(--nm-accent) calc(l + 0.4) calc(c * 0.28) h)` | `oklch(from var(--nm-accent) calc(l - 0.48) calc(c * 0.45) h)` | chips, muted fills |
| `--nm-on-accent` | `oklch(99% 0.004 95)` | `oklch(20% 0.02 180)` | text on accent |
| `--nm-success` | `oklch(52% 0.13 160)` | `oklch(78% 0.14 162)` | healthy grade |
| `--nm-warning` | `oklch(72% 0.15 75)` | `oklch(82% 0.14 85)` | caution |
| `--nm-danger` | `oklch(55% 0.2 27)` | `oklch(72% 0.16 25)` | errors |

Tailwind `--color-*` aliases point at these variables. Do not introduce a second palette.

Contrast target: text on `--nm-bg` and `--nm-surface` is at least 4.5:1. Accent text on `--nm-accent` uses `--nm-on-accent`.

## Typography

| Role | Font | Weight | Size |
| --- | --- | --- | --- |
| Hero metric | JetBrains Mono | 700 | 48px (neuron count on Overview) |
| H1 | Space Grotesk | 600 | 32px |
| H2 / card title | Space Grotesk | 600 | 16–20px |
| Body | Inter | 400 | 16px |
| Meta | Inter | 400 | 14px minimum |
| Numbers, ids | JetBrains Mono | 600 | 14–16px |

Numbers rule: JetBrains Mono for counts, grades, latency, and activation levels.

## Scale Minimums

| Element | Minimum |
| --- | --- |
| Hero metric | 48px |
| H1 | 32px |
| Body | 16px |
| Meta | 14px |
| Touch target, viewport under 768px | 44×44px |
| Touch gap | 8px |
| Focus ring | 2px, offset 2px, color `--nm-accent` |

## Spacing (8px base)

4, 8, 16, 24, 32, 48, 64.

Page padding is 16px below 640px and 24px from 640px. Section gap is 24px.

## Border Radius

6 / 8 / 12 / 16. Pills use 9999px.

## Effects

- Press: `transform: scale(0.98)` for 160ms `--ease-out`. Role: communicative (the control accepted the press). Reduced motion: no scale.
- Sidebar: 250ms translate, `--ease-out`. Role: communicative (where the navigation went). Reduced motion: 0.01ms snap to the end position.
- No looping decoration. Charts do not animate on load beyond the library default, and the reduced-motion rule zeros animation duration.

## Anti-Patterns

- No indigo or purple brand accent. The old `#6366f1` button failed WCAG and read as a generic AI dashboard.
- No light-mode-only developer tool. Dark tokens are required.
- No decorative motion before the data is on screen.
- No monospace omitted on counts, ids, or latency.
- No pure `#000` or `#fff` as a semantic background or text color.
- No lorem ipsum. Empty states name the missing data and the next action.
- No hand-shaded accent hex. Hover and subtle fills use `oklch(from var(--nm-accent) ...)`.
- No custom SVG for standard icons. Phosphor only.
- No secret-bearing memory text in an API payload the dashboard renders. Use ``redact_payload`` through ``_mask_sensitive``, which honours ``[safety] redact_output`` and ``auto_redact_min_severity``. The same helper covers ``/memory/show`` and ``/memory/fiber``.

## Platform Notes

Web. Breakpoints checked at 375, 768, 1024, and 1440. Below 768px the sidebar is an off-canvas drawer (`translate`), not a permanent 224px column. `prefers-reduced-motion` is a live media query in CSS and `matchMedia` stays subscribed in `useMediaQuery`.

## Component Library

shadcn-style primitives on Radix Slot + Tailwind 4. Phosphor icons. Recharts for time series and radar. Sigma for the neuron graph.

## UX Writing

Tone: direct, technical, no jokes.

- Error: "Could not load this data" + why the retry exists + "Retry".
- Empty graph: "No neurons found in this brain." plus a link to the quickstart.
- Empty recall: "No query yet. Run one to see confidence, latency, and which neurons activated."
- Confirm delete: names the brain and says the delete cannot be undone.
- Buttons: "Run recall", "Preview maintenance", "Retry". Not "Submit".
- Loading recall: "Spreading activation…"

## Pre-Delivery Checklist

- [ ] Color contrast at least 4.5:1 for text (verified by render, not by token name)
- [ ] Focus-visible ring on interactive elements
- [ ] Touch targets at least 44px under 768px, 8px gap
- [ ] Icon-only buttons have aria-label
- [ ] Inputs have a label
- [ ] Empty, error, and loading states for async data
- [ ] cursor-pointer on clickable elements
- [ ] Motion has a role and a reduced-motion path that snaps to the end state
- [ ] Reduced motion is a live media query
- [ ] Dark and light both render
- [ ] Layout checked at 375 / 768 / 1024 / 1440
- [ ] No pure #000 or #fff semantic background
- [ ] No lorem ipsum
- [ ] Vietnamese uses Latin fonts (Inter). CJK-first rule does not apply

## Accessibility audit (source pass)

- Contrast: semantic pairs are oklch neutrals plus teal. Render check still required.
- Focus: global `:focus-visible` outline. Help links also set a ring.
- Touch: buttons and nav links get `min-height: 44px` under 768px.
- Labels: recall query, depth, graph search, and the brain switcher have labels.
- Landmarks: `nav`, `header`, `main#main`, skip link.
- Motion: `@media (prefers-reduced-motion: reduce)` snaps duration and removes press scale.

## Visual Audit Score: 20/24

| Pillar | Score | Notes |
| --- | --- | --- |
| Copy | 3 | Domain voice on recall, errors, and empty states. Older pages still mix tones. |
| Visuals | 3 | Phosphor throughout, one graph language, no stock art. No custom illustration. |
| Color | 4 | Semantic oklch tokens, dark mode, chart series separated from the accent. |
| Typography | 3 | Space Grotesk / Inter / JetBrains Mono. 48px hero metric, 32px titles, 14px floor. |
| Spacing | 3 | 8px grid. Mobile drawer instead of a crushed column. |
| UX | 4 | Loading, empty, and error on the data pages. Recall shows activation, not only an answer. |
| **Total** | **20/24** | Pass. |

## Improvement Backlog

- Share the `--nm-*` block with the Astro site when that redesign lands.
- Apply consolidation from the dashboard only behind a second confirm. Preview is the shipped action.
