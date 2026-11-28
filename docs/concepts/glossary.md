---
description: "NeuralMemory glossary: brain, neuron, synapse, fiber, anchor, spreading activation, consolidation, decay, compression tiers and the Pro terms, each in one or two sentences."
---

# Glossary

Every NeuralMemory term in one or two sentences, with the page that explains
it properly. Use the search box to jump to a term.

## The brain and what it is made of

:material-brain: **Brain**
:   One self-contained memory, stored as one SQLite file. Use one brain for
    everything, or one per project or agent.
    → [Multi-brain setup](../guides/multi-brain-setup.md)

:material-circle-medium: **Neuron**
:   The smallest unit: an entity ("Alice"), a concept ("rate limiting"), a
    time ("Tuesday 3pm"), an action or a state.
    → [Neurons & synapses](neurons-synapses.md)

:material-vector-line: **Synapse**
:   A typed, weighted link between two neurons, such as `CAUSED_BY`,
    `LEADS_TO`, `BEFORE`, `RELATED_TO`. Weights grow when a link is used.
    → [Neurons & synapses](neurons-synapses.md)

:material-transit-connection-variant: **Fiber**
:   One stored memory: the bundle of neurons and synapses created from a
    single `nmem_remember`, with a summary.

:material-signal: **Conductivity**
:   How easily signal travels along a fiber (0 to 1). Fibers you recall often
    conduct better, so they surface more easily next time.

:material-shape: **Memory type**
:   What kind of memory a fiber is: fact, decision, error, insight,
    preference, workflow, instruction, todo and more. Types decay at
    different speeds. → [Memory types](memory-types.md)

## Recall

:material-anchor: **Anchor**
:   The neurons a query starts from: the times, entities and actions found in
    your question.

:material-lightning-bolt: **Spreading activation**
:   The recall mechanism. Anchors are lit up, activation flows along synapses
    and fibers and fades with distance, and the most activated cluster is the
    answer. → [Spreading activation](spreading-activation.md)

:material-layers-triple: **Depth**
:   How far activation may travel: 0 instant (direct facts), 1 context,
    2 habits and patterns, 3 deep causal chains.

:material-link-variant: **Co-activation**
:   A neuron reached from several anchors at once. It gets a boost, because
    it sits where your question's parts meet.

## How memories change over time

:material-weight-lifter: **Hebbian learning**
:   "Neurons that fire together wire together": links used together in a
    recall get stronger.

:material-chart-bell-curve-cumulative: **Decay**
:   Unused memories fade along a forgetting curve, so old noise stops
    competing with what matters.

:material-sleep: **Consolidation**
:   Background maintenance that merges duplicates, prunes dead links and
    turns repeated episodes into lasting semantic knowledge.

:material-archive-arrow-down: **Compression tiers**
:   Old memories are compressed step by step (full → summary → essence →
    ghost → metadata) to save space while keeping their meaning and links.

:material-pin: **Pinned memory**
:   A memory that never decays or gets pruned, such as knowledge trained from
    your documents with `nmem_train`.

:material-timer-sand: **Ephemeral memory**
:   A scratch memory (`ephemeral=true`) that expires after 24 hours and is
    never synced or consolidated.

## Tools around the brain

:material-heart-pulse: **Health grade**
:   An A–F score for how well connected, diverse and active the brain is,
    with concrete fixes. → [Brain health](../guides/brain-health.md)

:material-hook: **Auto-capture**
:   Hooks that store decisions, errors and todos from your agent's session
    without being asked, with filters that keep tool output and secrets out.

:material-cloud-sync: **Sync hub**
:   A small Cloudflare Worker you deploy to your own account to sync a brain
    across machines. → [Cloud sync](../guides/cloud-sync.md)

:material-monitor-dashboard: **Dashboard**
:   The local web UI (`nmem serve`, then `/ui`): graph, health, timeline,
    tool stats and settings.

## Pro terms

:material-database-search: **InfinityDB**
:   The Pro storage engine that replaces SQLite for large brains, with vector
    search built in.

:material-graph: **HNSW**
:   The vector index InfinityDB uses, so recall can match by meaning and stay
    fast at millions of neurons.

:material-cone: **Cone query**
:   Pro's adjustable semantic recall: a narrow cone for precision, a wide one
    for exploration.

:material-call-merge: **Smart Merge**
:   Pro's consolidation that clusters neighbours with HNSW, so it scales
    where pairwise comparison does not.

[See what Pro adds](../landing/pro.md){ .md-button }
