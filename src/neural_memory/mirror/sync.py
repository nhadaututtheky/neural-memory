"""Write the mirror. Reads the database. Never reads the Markdown back."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from neural_memory.mirror.okf import (
    bundle_path,
    render_okf_memory,
    render_okf_root_index,
    render_okf_topic_index,
)
from neural_memory.mirror.render import (
    MIRROR_NOTICE,
    _heading,
    assign_topic_dirs,
    memory_path,
    memory_stem,
    render_memory,
    render_readme,
    render_topic_index,
)
from neural_memory.storage.base import NeuralStorage

_PAGE = 5_000
_MANIFEST = ".neuralmemory-mirror.json"


@dataclass(frozen=True)
class MirrorResult:
    """What one sync did. ``files`` counts Markdown files, including indexes."""

    brain: str
    memories: int
    synapses: int
    files: int
    written: int
    skipped: int
    removed: int


def _json_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, str) and value:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return []
        return parsed if isinstance(parsed, list) else []
    return []


def _as_str(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _topic(metadata: dict[str, Any]) -> str | None:
    topic = metadata.get("topic")
    if isinstance(topic, str) and topic.strip():
        return topic.strip()
    return None


def _tier(metadata: dict[str, Any]) -> str:
    tier = metadata.get("tier")
    if isinstance(tier, str) and tier.strip():
        return tier.strip()
    return ""


def _metadata(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _under(dest: Path, relative: str) -> Path:
    path = (dest / relative).resolve()
    if not path.is_relative_to(dest.resolve()):
        raise ValueError(f"Mirror path escapes the destination: {relative}")
    return path


async def _load_sql(
    storage: Any,
) -> tuple[list[dict[str, Any]], list[tuple[str, str, str]], dict[str, set[str]]]:
    """Page neurons, synapse ends, and fiber tags. No export cap."""
    dialect = storage._dialect
    brain_id = storage._get_brain_id()
    neurons: list[dict[str, Any]] = []
    offset = 0
    while True:
        rows = await dialect.fetch_all(
            f"""SELECT id, type, content, metadata, created_at,
                       COALESCE(lifecycle_state, 'active') AS lifecycle_state
                FROM neurons
                WHERE brain_id = {dialect.ph(1)}
                  AND (ephemeral IS NULL OR ephemeral = 0)
                ORDER BY id
                LIMIT {dialect.ph(2)} OFFSET {dialect.ph(3)}""",
            [brain_id, _PAGE, offset],
        )
        if not rows:
            break
        for row in rows:
            created = dialect.normalize_dt(row["created_at"])
            neurons.append(
                {
                    "id": str(row["id"]),
                    "type": str(row["type"]),
                    "content": str(row["content"] or ""),
                    "metadata": _metadata(row["metadata"]),
                    "created_at": created.isoformat() if created else "",
                    "lifecycle": str(row["lifecycle_state"] or "active"),
                }
            )
        if len(rows) < _PAGE:
            break
        offset += _PAGE

    edges: list[tuple[str, str, str]] = []
    offset = 0
    while True:
        rows = await dialect.fetch_all(
            f"""SELECT source_id, target_id, type FROM synapses
                WHERE brain_id = {dialect.ph(1)}
                ORDER BY id
                LIMIT {dialect.ph(2)} OFFSET {dialect.ph(3)}""",
            [brain_id, _PAGE, offset],
        )
        if not rows:
            break
        for row in rows:
            edges.append((str(row["source_id"]), str(row["target_id"]), str(row["type"])))
        if len(rows) < _PAGE:
            break
        offset += _PAGE

    tags: dict[str, set[str]] = {}
    offset = 0
    while True:
        rows = await dialect.fetch_all(
            f"""SELECT neuron_ids, auto_tags, agent_tags, tags FROM fibers
                WHERE brain_id = {dialect.ph(1)}
                ORDER BY id
                LIMIT {dialect.ph(2)} OFFSET {dialect.ph(3)}""",
            [brain_id, _PAGE, offset],
        )
        if not rows:
            break
        for row in rows:
            fiber_tags = {
                item
                for column in ("auto_tags", "agent_tags", "tags")
                for item in _json_list(row[column])
                if isinstance(item, str) and item
            }
            if not fiber_tags:
                continue
            for neuron_id in _json_list(row["neuron_ids"]):
                if isinstance(neuron_id, str):
                    tags.setdefault(neuron_id, set()).update(fiber_tags)
        if len(rows) < _PAGE:
            break
        offset += _PAGE
    return neurons, edges, tags


async def _load_objects(
    storage: NeuralStorage,
) -> tuple[list[dict[str, Any]], list[tuple[str, str, str]], dict[str, set[str]]]:
    """In-memory and any backend without a SQL dialect."""
    neurons: list[dict[str, Any]] = []
    offset = 0
    while True:
        page = await storage.find_neurons(limit=_PAGE, offset=offset, ephemeral=False)
        if not page:
            break
        ids = [neuron.id for neuron in page]
        states = await storage.get_neuron_lifecycle_states(ids)
        for neuron in page:
            neurons.append(
                {
                    "id": neuron.id,
                    "type": neuron.type.value,
                    "content": neuron.content,
                    "metadata": dict(neuron.metadata),
                    "created_at": neuron.created_at.isoformat() if neuron.created_at else "",
                    "lifecycle": states.get(neuron.id) or neuron.status.value,
                }
            )
        if len(page) < _PAGE:
            break
        offset += _PAGE

    edges = [
        (
            synapse.source_id,
            synapse.target_id,
            synapse.type.value if hasattr(synapse.type, "value") else str(synapse.type),
        )
        for synapse in await storage.get_all_synapses()
    ]

    tags: dict[str, set[str]] = {}
    offset = 0
    while True:
        fibers = await storage.get_fibers(
            limit=1000, order_by="created_at", descending=False, offset=offset
        )
        if not fibers:
            break
        for fiber in fibers:
            if not fiber.tags:
                continue
            for neuron_id in fiber.neuron_ids:
                tags.setdefault(neuron_id, set()).update(fiber.tags)
        if len(fibers) < 1000:
            break
        offset += 1000
    return neurons, edges, tags


def _links_for(
    edges: list[tuple[str, str, str]],
) -> dict[str, tuple[tuple[str, str], ...]]:
    grouped: dict[str, set[tuple[str, str]]] = {}
    for source_id, target_id, synapse_type in edges:
        grouped.setdefault(source_id, set()).add((synapse_type, target_id))
        if target_id != source_id:
            grouped.setdefault(target_id, set()).add((synapse_type, source_id))
    return {neuron_id: tuple(sorted(pairs)) for neuron_id, pairs in grouped.items()}


def _superseded_by(edges: list[tuple[str, str, str]]) -> dict[str, str]:
    """Map a closed neuron to the neuron that supersedes it.

    SUPERSEDES is stored new -> old. When several newer neurons point at the
    same old neuron, the lexicographically first source wins so the mirror
    stays stable.
    """
    chosen: dict[str, str] = {}
    for source_id, target_id, synapse_type in edges:
        if synapse_type != "supersedes" or source_id == target_id:
            continue
        previous = chosen.get(target_id)
        if previous is None or source_id < previous:
            chosen[target_id] = source_id
    return chosen


def _stale_after(metadata: dict[str, Any]) -> str:
    """OKF stale_after needs an offset. Naive validity bounds are stored as UTC."""
    value = metadata.get("_valid_until")
    if not isinstance(value, str) or not value.strip():
        return ""
    text = value.strip()
    if text.endswith(("Z", "z")):
        return text
    if len(text) >= 6 and (text[-6] in "+-" and text[-3] == ":"):
        return text
    if "T" in text:
        return text + "Z"
    return ""


def _extra_tags(metadata: dict[str, Any]) -> set[str]:
    raw = metadata.get("tags")
    if not isinstance(raw, list):
        return set()
    return {item for item in raw if isinstance(item, str) and item}


async def write_mirror(
    storage: NeuralStorage,
    dest: Path,
    *,
    brain_name: str,
    incremental: bool = True,
    output_format: str = "obsidian",
) -> MirrorResult:
    """Write the mirror into ``dest``. Overwrites local edits. Does not read them."""
    if dest.exists() and not dest.is_dir():
        raise NotADirectoryError(f"Mirror destination is not a directory: {dest}")
    if output_format not in {"obsidian", "okf"}:
        raise ValueError(f"Unknown mirror format: {output_format}")
    dest.mkdir(parents=True, exist_ok=True)

    if getattr(storage, "_dialect", None) is not None:
        neurons, edges, fiber_tags = await _load_sql(storage)
    else:
        neurons, edges, fiber_tags = await _load_objects(storage)

    neurons.sort(key=lambda item: item["id"])
    links = _links_for(edges)
    topics = {_topic(item["metadata"]) for item in neurons}
    folders = assign_topic_dirs(topics)
    stems = {item["id"]: memory_stem(item["id"]) for item in neurons}

    documents: dict[str, str] = {}
    by_folder: dict[str, list[str]] = {}
    path_of = {
        item["id"]: bundle_path(folders[_topic(item["metadata"])], item["id"]) for item in neurons
    }
    replacements = _superseded_by(edges)
    for item in neurons:
        topic = _topic(item["metadata"])
        folder = folders[topic]
        tags = tuple(sorted(fiber_tags.get(item["id"], set()) | _extra_tags(item["metadata"])))
        relative = memory_path(folder, item["id"])
        lifecycle = item["lifecycle"] or "active"
        if output_format == "okf":
            replacement = replacements.get(item["id"], "")
            documents[relative] = render_okf_memory(
                neuron_id=item["id"],
                neuron_type=item["type"],
                content=item["content"],
                created_at=item["created_at"],
                lifecycle=lifecycle,
                tier=_tier(item["metadata"]),
                topic=topic or "",
                tags=tags,
                links=links.get(item["id"], ()),
                path_of=path_of,
                deprecated=bool(replacement) or lifecycle in {"superseded", "expired"},
                superseded_by=path_of.get(replacement, ""),
                stale_after=_stale_after(item["metadata"]),
            )
        else:
            documents[relative] = render_memory(
                neuron_id=item["id"],
                neuron_type=item["type"],
                content=item["content"],
                created_at=item["created_at"],
                lifecycle=lifecycle,
                tier=_tier(item["metadata"]),
                topic=topic or "",
                tags=tags,
                links=links.get(item["id"], ()),
                stem_of=stems,
            )
        by_folder.setdefault(folder, []).append(item["id"])

    topic_rows: list[tuple[str, int]] = []
    by_id = {item["id"]: item for item in neurons}
    for folder in sorted(by_folder):
        ordered_ids = sorted(by_folder[folder])
        if output_format == "okf":
            entries = tuple(
                (_heading(by_id[neuron_id]["content"], neuron_id), f"{stems[neuron_id]}.md")
                for neuron_id in ordered_ids
            )
            documents[f"{folder}/index.md"] = render_okf_topic_index(folder, entries)
        else:
            ordered_stems = tuple(stems[neuron_id] for neuron_id in ordered_ids)
            documents[f"{folder}/_index.md"] = render_topic_index(folder, ordered_stems)
        topic_rows.append((folder, len(ordered_ids)))

    if output_format == "okf":
        documents["index.md"] = render_okf_root_index(
            brain_name=brain_name,
            memory_count=len(neurons),
            topics=tuple(topic_rows),
        )
    else:
        documents["README.md"] = render_readme(
            brain_name=brain_name,
            memory_count=len(neurons),
            synapse_count=len(edges),
            topics=tuple(topic_rows),
        )

    manifest_path = _under(dest, _MANIFEST)
    previous: dict[str, str] = {}
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            loaded = {}
        if isinstance(loaded, dict) and isinstance(loaded.get("files"), dict):
            previous = {str(key): str(value) for key, value in loaded["files"].items()}

    written = 0
    skipped = 0
    current: dict[str, str] = {}
    for relative in sorted(documents):
        text = documents[relative]
        digest = _digest(text)
        current[relative] = digest
        path = _under(dest, relative)
        if incremental and path.is_file() and _same(path, text, digest):
            skipped += 1
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))
        written += 1

    removed = 0
    for relative in sorted(previous):
        if relative in current or not relative.endswith(".md"):
            continue
        path = _under(dest, relative)
        if path.is_file() and MIRROR_NOTICE.encode("utf-8") in path.read_bytes():
            path.unlink()
            removed += 1
            _drop_empty(dest, path.parent)

    manifest = {
        "kind": "neuralmemory-mirror",
        "version": 1,
        "format": output_format,
        "brain": brain_name,
        "note": "Sync cache only. Not memories. Edits to the Markdown are never imported.",
        "files": current,
    }
    manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if (
        not incremental
        or not manifest_path.is_file()
        or manifest_path.read_text(encoding="utf-8") != manifest_text
    ):
        manifest_path.write_text(manifest_text, encoding="utf-8")

    return MirrorResult(
        brain=brain_name,
        memories=len(neurons),
        synapses=len(edges),
        files=len(documents),
        written=written,
        skipped=skipped,
        removed=removed,
    )


def _same(path: Path, text: str, digest: str) -> bool:
    data = path.read_bytes()
    if len(data) != len(text.encode("utf-8")):
        return False
    return hashlib.sha256(data).hexdigest() == digest


def _drop_empty(dest: Path, folder: Path) -> None:
    resolved = folder.resolve()
    if resolved == dest.resolve() or not resolved.is_relative_to(dest.resolve()):
        return
    try:
        resolved.rmdir()
    except OSError:
        return
