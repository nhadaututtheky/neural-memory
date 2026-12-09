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
