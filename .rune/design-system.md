# Design contracts
Last Updated: 2026-12-09

Two surfaces ship from this repo. They stay separate on purpose: the dashboard is a warm-paper tool with a teal accent, and the public site is a dark night-desk with a copper accent. Do not collapse them into one palette.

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

# Design System: NeuralMemory
Last Updated: 2026-12-09
Platform: web
Domain: Developer Tools (primary) with a product landing. AI-agent memory, not a chat UI.
Style: Night desk — quiet instrument, dark by default, warm paper in light mode.
Mood: Confident (inferred; background run, no live tweak round). Cool-neutral ink, medium-heavy display, structured spacing, 200–480ms ease-out. One editorial exception: the hero phrase “remembers why.”

The shipped Material theme is deep purple on a purple header, so the mark disappears, and the Pro page is a separate black-and-teal galaxy. This system replaces all three with one palette. Purple is refused on purpose: it is the current site’s failure, and the developer-tool domain treats decorative gradients as distrust. Copper is the memory spark. Cyan is activation (what lights up). Neither is a purple-to-blue hero wash.

## Mood

| Constraint | Value |
|---|---|
| Color temperature | Cool ink (hue ~275–279) + warm copper accent (hue 65) |
| Type weight | Display 600, body 400, numbers 500 mono |
| Whitespace | Structured: 8px grid, section padding 64px desktop / 40px mobile |
| Animation | Rare. 200ms control feedback, 480ms section reveal. Galaxy drift is decorative and linear. |
| Shadow | Crisp, low: `0 1px 2px oklch(19% 0.014 279 / 0.4)` on dark, `0 8px 24px oklch(22% 0.02 280 / 0.08)` on light |

## Color Tokens

Contrast checked against WCAG 2.2 AA (4.5:1 body, 3:1 large). Hex is the sRGB serialization of the oklch primitive. Hover, pressed, and subtle states are derived, never hand-shaded.

### Primitive

```css
--ink-0: oklch(19.8% 0.014 279);   /* #14151c page, dark */
--ink-1: oklch(23.8% 0.019 276);   /* #1c1e28 surface */
--ink-2: oklch(27.9% 0.021 273);   /* #252833 elevated */
--ink-line: oklch(36.2% 0.023 275); /* #3a3d4a border */
--paper-0: oklch(95.9% 0.010 87);  /* #f4f1ea page, light */
--paper-1: oklch(98.2% 0.007 89);  /* #fbf9f4 surface */
--text-on-dark: oklch(95.8% 0.010 94);  /* #f3f1ea */
--text-on-light: oklch(22.6% 0.014 292); /* #1c1b22 */
--copper: oklch(76.2% 0.120 65);   /* #e6a15a accent on dark */
--copper-deep: oklch(48.5% 0.106 59); /* #8a4e12 accent on light */
--copper-ink: oklch(19.0% 0.018 58); /* #1a120c text on copper */
--cyan: oklch(83.5% 0.098 177);    /* #7ddec8 activation on dark */
--cyan-deep: oklch(43.8% 0.074 183); /* #0b5f56 activation on light */
```

### Semantic (dark is the default; light overrides under `[data-theme="light"]`)

| Token | Dark | Light | Role |
|---|---|---|---|
| --bg-base | var(--ink-0) | var(--paper-0) | page |
| --bg-surface | var(--ink-1) | var(--paper-1) | panels |
| --bg-elevated | var(--ink-2) | var(--paper-1) | dialogs, hero card |
| --text-primary | var(--text-on-dark) | var(--text-on-light) | body and headings |
| --text-secondary | oklch(80.7% 0.011 95) / #c2c0b8 | oklch(40.1% 0.015 97) / #4a483f | support copy |
| --border | var(--ink-line) | oklch(88% 0.012 90) | hairlines |
| --accent | var(--copper) | var(--copper-deep) | one primary action |
| --accent-ink | var(--copper-ink) | oklch(97.5% 0.012 80) / #fbf6ee | label on the accent fill |
| --signal | var(--cyan) | var(--cyan-deep) | links, “lit” step |
| --success | oklch(78% 0.13 145) | oklch(45% 0.11 150) | positive checks |
| --danger | oklch(70% 0.15 25) | oklch(48% 0.16 25) | errors |
| --warning | oklch(82% 0.12 85) | oklch(50% 0.12 70) | caution |

### Derived (Rule 3)

```css
--accent-hover: oklch(from var(--accent) calc(l - 0.08) c h);
--accent-pressed: oklch(from var(--accent) calc(l - 0.14) c h);
--accent-subtle: oklch(from var(--accent) calc(l + 0.12) calc(c * 0.35) h);
--signal-subtle: oklch(from var(--signal) calc(l + 0.08) calc(c * 0.35) h);
```

Measured pairs (all ≥ 4.5): primary text 16.1 dark / 15.1 light; secondary 10.0 dark / 8.1 light; signal links 11.4 dark / 6.7 light; accent button label 8.5 dark / 6.1 light.

No `#000` or `#fff` in semantic tokens.

## Typography

Fonts are self-hosted (fontsource, latin, `font-display: swap`). No runtime Google Fonts request on the site.

| Role | Font | Weight | Size |
|---|---|---|---|
| Display / hero | Space Grotesk | 600 | clamp(48px, 6vw, 68px), line-height 1.05, letter-spacing -0.03em |
| H1 (docs, Pro) | Space Grotesk | 600 | 36px mobile, 40px ≥768px |
| H2 | Space Grotesk | 600 | 28px / 32px |
| H3 | Space Grotesk | 600 | 22px |
| Body | Source Sans 3 | 400 | 18px landing, 17px docs, line-height 1.6 |
| Secondary / meta | Source Sans 3 | 500 | 14px, line-height 1.45 |
| Mono / numbers / commands | JetBrains Mono | 400/500 | 15px commands, 14px meta counts |

`text-wrap: pretty` on h1–h3. Max measure 68ch for prose, 40rem for the hero lede. Numbers, versions, prices, and star count use JetBrains Mono.

## Scale Minimums

| Element | Minimum | Shipped |
|---|---|---|
| Hero | 48px | clamp(48px, 6vw, 68px) |
| H1 | 32px | 36–40px |
| Body | 16px | 17–18px |
| Meta | 14px | 14px |
| Touch target | 44×44px, 8px gap | 48px controls, 12px gap |
| Focus ring | 2px | 3px signal, 2px offset |

## Spacing (8px base)

4, 8, 16, 24, 32, 48, 64, 96. Section padding: 64px 24px desktop, 40px 20px under 768px. Page max width 1120px. Docs content keeps Starlight’s measure.

## Border Radius

6px controls, 8px code and inputs, 12px panels, 16px hero visual, 999px pills for client names only.

## Effects

- No mesh gradient, no blurred color blobs, no glass over text.
- Pro sky is a flat ink field plus a canvas of at most 80 star dots and 12 short orthogonal-looking filaments in the margins. Text sits on an opaque surface.
- Shadow, dark panels: `0 1px 0 oklch(95.8% 0.01 94 / 0.04) inset`.
- Shadow, light panels: `0 8px 24px oklch(22% 0.02 280 / 0.08)`.

## Motion

Authority: Rune MOTION-CRAFT. Preference is read live (`change` listener), not once at mount.

| Motion | Role | Frequency | Curve / duration | Reduced |
|---|---|---|---|---|
| Section reveal (8px translateY + opacity) | Decorative | Occasional, once per visit | `cubic-bezier(0.16, 1, 0.3, 1)` 480ms | Bail: opacity 1, no transform |
| Copy confirmation (label swap) | State | Occasional | none | text swap remains |
| Accordion / details | State | Occasional | native, no extra | native |
| Galaxy star drift | Decorative | Occasional page | linear, transform/opacity only, paused off-screen | Snap to one static frame |
| Terminal typing | Communicative (the output is the content) | Rare | 30ms/char | Snap to the full final text |
| Theme, nav, focus | — | Tens/day | no animation | — |

Only `transform` and `opacity` animate. No `transition: all`.

## Anti-Patterns (MUST NOT)

- Purple or indigo chrome, purple header, or a purple-to-blue diagonal hero. That is the current site and the AI-template signature.
- Centered hero with a gradient blob and three equal feature cards.
- Two stacked promotional banners. One Pro line in the docs banner, nowhere else.
- Text painted on the starfield. Labels in document flow, wrapping, never absolutely positioned over the sky under 1100px.
- Content that appears only after clicking a neuron.
- Hand-rolled SVG for menu, close, copy, arrow, sun, moon, check, or GitHub. Phosphor paths only. The logomark is a brand mark, not a UI icon.
- Pure `#000` / `#fff` surfaces or text.
- Lorem ipsum, invented star counts, invented benchmarks. Stars 246 were read from the GitHub API on 2026-12-09. Glama “rated A” is the title of the official score badge. 17 clients are the rows in `src/neural_memory/cli/clients.py`. 63 tools and 14 consolidation strategies are the figures in `docs/landing/pro.md` (the old HTML’s “19 strategies” is stale and is not used).
- `outline: none` without a `:focus-visible` ring.
- Monospace omitted on commands, prices, or counts.
- Inter as the only typeface.
- Hiding client install snippets inside tabs that require a click. Docs show every client stacked, so an agent can read them.
- A second checkout path that calls a different API than `https://pay.theio.vn`.

## Platform Notes

Web, static, GitHub Pages, trailing slashes matching MkDocs directory URLs. No iOS or Android UI. Touch targets still meet 44px because the docs are read on phones.

## Component Library

Custom. Docs chrome is Starlight, restyled with these tokens. Marketing header/footer are shared by the landing and the Pro page. Icons: `@phosphor-icons/core` SVG paths.

## UX Writing

Voice: direct, technical, a little dry. No “unlock”, “supercharge”, or “seamless”.

- Error: “[What failed]. [Why, if known]. [What to do].” Checkout: “Checkout failed. The payment service did not return a link. Try again, or mail enterprise@theio.vn.”
- Empty terminal before script runs: the replay control and a one-line caption, “Install log. Replay types it out; reduced motion shows the full log.”
- Confirmation: “Copied.” on the button, not a toast.
- Loading: “Creating checkout…” on the submit button, which is disabled while the request is in flight.
- Buttons: verb first. “Start in 2 minutes”, “Copy”, “Get Pro — $9/mo”, “Pay by bank transfer”, “See how it works”. Not “Submit” or “Click here”.
- Pro copy keeps the honest line from the docs: “You never have to pay.”

## Pre-Delivery Checklist

- [ ] 👁 Color contrast ≥ 4.5:1 for text (token pairs measured; render still required)
- [ ] 👁 Focus-visible ring on interactive elements
- [ ] 👁 Touch targets ≥ 44×44px, 8px gap
- [ ] Icon-only buttons have aria-label
- [ ] Inputs have labels
- [ ] 👁 Empty, error, and loading states for checkout
- [ ] cursor: pointer on clickable non-buttons
- [ ] Every animation has a role and a reduce strategy
- [ ] Motion preference is read live
- [ ] 👁 Reduce path exercised in a render
- [ ] Dark and light both implemented
- [ ] 👁 Responsive at 375 / 768 / 1024 / 1440
- [ ] No pure #000 or #fff semantic tokens
- [ ] No lorem ipsum
- [ ] Latin-only product: no CJK-first stack (one Vietnamese blog post exists; body font is Source Sans 3, which does not cover Vietnamese diacritics well — the blog page keeps its source text and falls through to the system font for missing glyphs via the stack `"Source Sans 3", "Be Vietnam Pro", system-ui`)

## Accessibility audit (design-time)

| Check | Result |
|---|---|
| Contrast | Token pairs measured ≥ 4.5. Render pass still required for any pair that lands on an unexpected background. |
| Focus | Ring specified. Grep the implementation for `outline: none` before shipping. |
| Touch | 48px controls specified. Replay and copy buttons included. |
| Labels | Checkout fields specified with `<label for>`. Icon buttons specified with `aria-label`. |
| Semantics | Landing uses header, main, nav, footer, one h1. Pro uses one h1. No div click handlers. |
| Motion | Table above. Canvas and terminal gated on a live media-query listener. |

## Visual Audit Score: 22/24

| Pillar | Score | Notes |
|---|---|---|
| Copy | 4 | Existing product sentences, verb-first CTAs, honest “you never have to pay” |
| Visuals | 3 | Phosphor icons, one geometric mark, editorial recall diagram. No custom illustration set. |
| Color | 4 | Semantic tokens, both themes, measured contrast, copper/cyan have jobs |
| Typography | 4 | Space Grotesk / Source Sans 3 / JetBrains Mono, scale minimums, mono numbers |
| Spacing | 4 | 8px grid, one max-width, section rhythm alternates surface not card chrome |
| UX | 3 | Checkout loading/error, copy confirmation, reduced motion. No toast system (not needed). |
| **Total** | **22/24** | PASS |

## Improvement Backlog

- Vietnamese blog post: add Be Vietnam Pro only on that route if the fallback looks uneven in the screenshot pass.
- Star count is a snapshot (246 on 2026-12-09). A later build can read the API; do not invent a higher number.
