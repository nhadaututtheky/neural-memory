"""Causal fast path only answers when the chain reaches a stored memory.

Regression: "why did the outage happen" traced outage -> CAUSED_BY ->
"caused jwt" (an extracted keyword concept) and returned that fragment as
the answer with no fibers, instead of the memory stating the cause.
"""

from __future__ import annotations

from neural_memory.core.brain import Brain
from neural_memory.core.fiber import Fiber
from neural_memory.core.neuron import Neuron, NeuronType
from neural_memory.core.synapse import SynapseType
from neural_memory.engine.causal_traversal import CausalChain, CausalStep
from neural_memory.engine.retrieval import ReflexPipeline
from neural_memory.storage.memory_store import InMemoryStorage


def _chain(*neuron_ids: str) -> CausalChain:
    steps = tuple(
        CausalStep(
            neuron_id=nid,
            content=nid,
            synapse_type=SynapseType.CAUSED_BY,
            weight=0.85,
            depth=i,
        )
        for i, nid in enumerate(neuron_ids)
    )
    return CausalChain(seed_neuron_id="seed", direction="causes", steps=steps, total_weight=0.85)


async def _store_memory(storage: InMemoryStorage) -> tuple[Neuron, Neuron]:
    anchor = Neuron.create(
        type=NeuronType.CONCEPT,
        content="The outage on Tuesday was caused by JWT expiry",
    )
    concept = Neuron.create(type=NeuronType.CONCEPT, content="caused jwt")
    await storage.add_neuron(anchor)
    await storage.add_neuron(concept)
    await storage.add_fiber(
        Fiber.create(
            neuron_ids={anchor.id, concept.id},
            synapse_ids=set(),
            anchor_neuron_id=anchor.id,
        )
    )
    return anchor, concept


async def test_concept_only_chain_falls_through(storage: InMemoryStorage, brain: Brain) -> None:
    _, concept = await _store_memory(storage)
    pipeline = ReflexPipeline(storage, brain.config)

    assert await pipeline._chain_reaches_memory_anchor(_chain(concept.id)) is False


async def test_chain_reaching_anchor_takes_fast_path(
    storage: InMemoryStorage, brain: Brain
) -> None:
    anchor, concept = await _store_memory(storage)
    pipeline = ReflexPipeline(storage, brain.config)

    assert await pipeline._chain_reaches_memory_anchor(_chain(concept.id, anchor.id)) is True
