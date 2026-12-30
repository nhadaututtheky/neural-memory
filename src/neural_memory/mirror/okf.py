"""Open Knowledge Format v0.3 rendering for the Markdown mirror.

Concept files start with YAML frontmatter. Links are relative Markdown
links. The bundle root index is a compact catalog of topic folders.
"""

from __future__ import annotations

from neural_memory.mirror.render import MIRROR_NOTICE, _heading, _yaml, memory_path

OKF_VERSION = "0.3"


def bundle_path(topic_dir: str, neuron_id: str) -> str:
    """Bundle-root path for one concept, including the leading slash."""
    return "/" + memory_path(topic_dir, neuron_id)


def _description(content: str, neuron_id: str) -> str:
    text = " ".join(content.replace("\r\n", "\n").replace("\r", "\n").split())
    if not text:
        return neuron_id
    for stop in (". ", "? ", "! "):
        cut = text.find(stop)
        if 0 < cut < 180:
            return text[: cut + 1]
    if len(text) > 180:
        return text[:177].rstrip() + "..."
    return text


def render_okf_memory(
    *,
    neuron_id: str,
    neuron_type: str,
    content: str,
    created_at: str,
    lifecycle: str,
    tier: str,
    topic: str,
    tags: tuple[str, ...],
    links: tuple[tuple[str, str], ...],
    path_of: dict[str, str],
    deprecated: bool,
    superseded_by: str,
    stale_after: str,
) -> str:
    """Render one concept. The file starts with frontmatter, as OKF requires."""
    tags = tuple(sorted(tags))
    links = tuple(sorted(links))
    contradicts = tuple(
        sorted(
            {
                path_of[target]
                for kind, target in links
                if kind == "contradicts" and target in path_of
            }
        )
    )
    corroborates = tuple(
        sorted(
            {
                path_of[target]
                for kind, target in links
                if kind == "evidence_for" and target in path_of
            }
        )
    )
    lines = [
        "---",
        f"type: {_yaml(neuron_type or 'concept')}",
        f"title: {_yaml(_heading(content, neuron_id))}",
        f"description: {_yaml(_description(content, neuron_id))}",
        "tags:",
    ]
    if tags:
        lines.extend(f"  - {_yaml(tag)}" for tag in tags)
    else:
        lines[-1] = "tags: []"
    lines.append(f"status: {'deprecated' if deprecated else 'stable'}")
    if deprecated and superseded_by:
        lines.append(f"superseded_by: {_yaml(superseded_by)}")
    if stale_after:
        lines.append(f"stale_after: {_yaml(stale_after)}")
    if contradicts:
        lines.append("x-nm-contradicts:")
        lines.extend(f"  - {_yaml(path)}" for path in contradicts)
    if corroborates:
        lines.append("x-nm-corroborates:")
        lines.extend(f"  - {_yaml(path)}" for path in corroborates)
    lines.extend(
        [
            f"x-nm-id: {_yaml(neuron_id)}",
            f"x-nm-created-at: {_yaml(created_at)}",
            f"x-nm-lifecycle: {_yaml(lifecycle)}",
            f"x-nm-tier: {_yaml(tier)}",
            f"x-nm-topic: {_yaml(topic)}",
            "---",
            "",
            MIRROR_NOTICE,
            "",
            f"# {_heading(content, neuron_id)}",
            "",
            content.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", ""),
            "",
            "## Links",
            "",
        ]
    )
    wrote = False
    for synapse_type, target_id in links:
        target = path_of.get(target_id)
        if not target:
            continue
        lines.append(f"- {synapse_type} [{target_id}]({target})")
        wrote = True
    if not wrote:
        lines.append("_No links._")
    lines.append("")
    return "\n".join(lines)


def render_okf_topic_index(topic_dir: str, entries: tuple[tuple[str, str], ...]) -> str:
    """Subdirectory index. OKF forbids frontmatter below the bundle root."""
    lines = [MIRROR_NOTICE, "", f"# {topic_dir}", ""]
    if entries:
        for title, filename in entries:
            lines.append(f"* [{title}]({filename})")
    else:
        lines.append("_No memories._")
    lines.append("")
    return "\n".join(lines)


def render_okf_root_index(
    *,
    brain_name: str,
    memory_count: int,
    topics: tuple[tuple[str, int], ...],
) -> str:
    """Compact bundle catalog. No timestamp, so an unchanged brain stays clean."""
    lines = [
        "---",
        f'okf_version: "{OKF_VERSION}"',
        f"title: {_yaml(brain_name)}",
        f"description: {_yaml(f'Neural Memory mirror of {brain_name}.')}",
        "---",
        "",
        MIRROR_NOTICE,
        "",
        f"# {brain_name}",
        "",
        f"{memory_count} memories. SQLite stays the source of truth.",
        "",
        "# Topics",
        "",
    ]
    if topics:
        for folder, count in topics:
            lines.append(f"* [{folder}]({folder}/) - {count} memories")
    else:
        lines.append("_No memories._")
    lines.append("")
    return "\n".join(lines)
