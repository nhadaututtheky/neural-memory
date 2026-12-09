"""Hop order for the neurons a recall fired."""

from neural_memory.engine.recall_trail import build_recall_trail


def test_trail_orders_by_hop_then_activation() -> None:
    trail = build_recall_trail(
        {"late": 0.95, "anchor": 0.4, "mid": 0.7, "other-mid": 0.2},
        {
            "anchor": ["anchor"],
            "mid": ["anchor", "mid"],
            "other-mid": ["anchor", "other-mid"],
            "late": ["anchor", "mid", "late"],
        },
    )
    assert [(row["id"], row["hop"]) for row in trail] == [
        ("anchor", 0),
        ("mid", 1),
        ("other-mid", 1),
        ("late", 2),
    ]


def test_trail_without_paths_stays_one_hop_by_strength() -> None:
    trail = build_recall_trail({"weak": 0.1, "strong": 0.8})
    assert [row["id"] for row in trail] == ["strong", "weak"]
    assert {row["hop"] for row in trail} == {0}


def test_trail_caps_the_list() -> None:
    levels = {f"n{i:03d}": 1 - i / 100 for i in range(60)}
    trail = build_recall_trail(levels)
    assert len(trail) == 40
