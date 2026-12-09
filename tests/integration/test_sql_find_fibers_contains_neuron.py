"""Regression: ``find_fibers(contains_neuron=...)`` on SQLStorage + SQLiteDialect.

SQLite uses positional ``?`` placeholders, so a placeholder index that is
re-used (``$1`` on Postgres) must not be emitted twice with only one bound
value. Previously the contains_neuron sub-select re-used ``ph(1)`` for the
brain id, leaving the statement with one more placeholder than values.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pytest

from neural_memory.core.brain import Brain
from neural_memory.core.fiber import Fiber
from neural_memory.core.neuron import Neuron, NeuronType
from neural_memory.storage.sql.sql_storage import SQLStorage
from neural_memory.storage.sql.sqlite_dialect import SQLiteDialect


@pytest.fixture
async def store(tmp_path: Path):
    s = SQLStorage(SQLiteDialect(tmp_path / "find_fibers.db"))
    await s.initialize()
    brain = Brain.create(name="find-fibers")
    await s.save_brain(brain)
    s.set_brain(brain.id)
    yield s
    await s.close()


async def _fiber(
    store: SQLStorage, content: str, *, tags: set[str] | None = None
) -> tuple[Neuron, Fiber]:
    n = Neuron.create(type=NeuronType.CONCEPT, content=content)
    await store.add_neuron(n)
    f = Fiber.create(
        neuron_ids={n.id},
        synapse_ids=set(),
        anchor_neuron_id=n.id,
        summary=content,
        tags=tags or set(),
    )
    await store.add_fiber(f)
    return n, f


@pytest.mark.asyncio
async def test_contains_neuron_returns_matching_fiber(store: SQLStorage) -> None:
    n1, f1 = await _fiber(store, "first anchor")
    _n2, f2 = await _fiber(store, "second anchor")

    found = await store.find_fibers(contains_neuron=n1.id)
    assert [f.id for f in found] == [f1.id]
    assert f2.id not in {f.id for f in found}


@pytest.mark.asyncio
async def test_contains_neuron_with_limit_and_other_filters(store: SQLStorage) -> None:
    n1, f1 = await _fiber(store, "tagged anchor", tags={"alpha"})

    assert [f.id for f in await store.find_fibers(contains_neuron=n1.id, limit=1)] == [f1.id]
    assert [f.id for f in await store.find_fibers(contains_neuron=n1.id, tags={"alpha"})] == [f1.id]
    assert await store.find_fibers(contains_neuron=n1.id, tags={"missing"}) == []
    assert await store.find_fibers(contains_neuron=n1.id, min_salience=2.0) == []

    now = datetime.now()
    window = (now - timedelta(days=1), now + timedelta(days=1))
    # Must not raise even though the fiber has no time range.
    assert len(await store.find_fibers(contains_neuron=n1.id, time_overlaps=window)) == 1


@pytest.mark.asyncio
async def test_contains_neuron_unknown_neuron_returns_empty(store: SQLStorage) -> None:
    await _fiber(store, "some anchor")
    assert await store.find_fibers(contains_neuron="does-not-exist") == []
