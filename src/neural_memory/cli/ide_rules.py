"""IDE rules generator — writes agent instruction files for Neural Memory.

Rules tell an agent *when* to recall and remember. They matter most for
clients without lifecycle hooks (Grok Bot, Claude Desktop, VS Code Copilot,
Zed, Goose…), where nothing else triggers memory automatically.

Shared instruction files (``AGENTS.md``, ``CLAUDE.md``, ``GEMINI.md``,
``.github/copilot-instructions.md``) usually already exist, so NM appends a
marked section instead of replacing them; dedicated files (Cursor, Devin /
Windsurf, Cline, Kiro rules directories) are created whole.

Usage:
    nmem setup rules              # Interactive: choose targets
    nmem setup rules --all        # Every target
    nmem setup rules --ide cursor # Single target
"""

from __future__ import annotations

from pathlib import Path

import typer

SECTION_START = "<!-- neural-memory:start -->"
SECTION_END = "<!-- neural-memory:end -->"

# -- Supported targets and their rules file paths ------------------------------
#
# "shared" files get an appended, marker-delimited section; the rest are
# NM-owned files. "frontmatter" is prepended to NM-owned files.

IDE_TARGETS: dict[str, dict[str, str]] = {
    "agents": {
        "file": "AGENTS.md",
        "name": "AGENTS.md (cross-agent standard)",
        "description": "Read by Codex, Copilot, OpenCode, Cursor, Devin, Kiro, Goose, Zed, Amp…",
        "shared": "1",
    },
    "claude": {
        "file": "CLAUDE.md",
        "name": "Claude Code",
        "description": "Claude Code project memory file",
        "shared": "1",
    },
    "codex": {
        "file": "AGENTS.md",
        "name": "Codex CLI (OpenAI)",
        "description": "Codex reads AGENTS.md (codex.md is no longer read)",
        "shared": "1",
    },
    "gemini": {
        "file": "GEMINI.md",
        "name": "Gemini CLI / Antigravity",
        "description": "Gemini context file",
        "shared": "1",
    },
    "copilot": {
        "file": ".github/copilot-instructions.md",
        "name": "GitHub Copilot (VS Code, CLI, cloud agent)",
        "description": "Repository custom instructions",
        "shared": "1",
    },
    "cursor": {
        "file": ".cursor/rules/neural-memory.mdc",
        "name": "Cursor",
        "description": "Project rule (always applied)",
        "frontmatter": (
            "---\ndescription: Neural Memory — when to recall and remember\n"
            "alwaysApply: true\n---\n\n"
        ),
    },
    "windsurf": {
        "file": ".windsurf/rules/neural-memory.md",
        "name": "Devin Desktop / Windsurf",
        "description": "Workspace rule (always on; Devin also reads .windsurf/rules)",
        "frontmatter": "---\ntrigger: always_on\n---\n\n",
    },
    "cline": {
        "file": ".clinerules/neural-memory.md",
        "name": "Cline",
        "description": "Rules folder entry (appended when .clinerules is a single file)",
    },
    "kiro": {
        "file": ".kiro/steering/neural-memory.md",
        "name": "Kiro",
        "description": "Steering file (always included)",
        "frontmatter": "---\ninclusion: always\n---\n\n",
    },
}


def get_agent_instructions() -> str:
    """Short, client-agnostic memory protocol (also used for Grok Bot)."""
    return """\
## Neural Memory (persistent memory via MCP)

Neural Memory keeps decisions, fixes and preferences across sessions. If this \
client runs no Neural Memory hooks, follow these steps yourself:

1. **Start of a task** that touches this project or earlier work: call \
`nmem_recap()` (or `nmem_situation()`), then `nmem_recall("<project> <topic>")`. \
Skip for self-contained one-off questions.
2. **After finishing a task**, save only durable knowledge with `nmem_remember`: \
decisions with the reason and the alternatives, bug root cause + fix, user \
preferences, workflows, verified facts. Set `type`, `priority` and \
`tags=["<project>", "<topic>"]`. One fact per memory, causal wording \
("chose X over Y because Z").
3. **Before a long session ends** (or before compaction): \
`nmem_auto(action="process", text="<2-3 sentence summary>")`.
4. Never store secrets, tokens, passwords or temporary debug state, and don't \
save what is already in the code, the docs or `git log`.
5. Pass `compact=true` to save tokens. If recall finds nothing useful, carry on.
"""


def _get_rules_content() -> str:
    """Full NM rules content for agent instruction files."""
    return (
        "# Neural Memory Integration\n\n"
        "This project uses [Neural Memory](https://neuralmemory.theio.vn) "
        "for persistent AI memory across sessions.\n\n"
        + get_agent_instructions()
        + """
### Memory Types
| Type | When to Use | Example |
|------|------------|---------|
| decision | Chose X over Y | "Chose React Query over SWR because..." |
| error | Bug root cause + fix | "Auth broke because new cookie format, fixed by..." |
| insight | Pattern or learning | "This codebase uses repository pattern for..." |
| workflow | Process or steps | "Deploy: build → test → push to staging" |
| preference | User/team preference | "User prefers dark mode on all dashboards" |
| instruction | Rule to follow | "Always run linter before commit because..." |
| fact | Verified information | "API endpoint is /v2/users, rate limit 100/min" |

### Quality Tips
- ALWAYS include WHY: `"because..."`, `"after..."`, `"over X instead of Y"`
- Use the `context` dict for structured data — NM merges it into rich content:
  `nmem_remember(content="Auth middleware broke", type="error", \
context={"root_cause": "...", "fix": "...", "prevention": "..."})`
- The response includes a `quality` score (0-10) and `hints` — aim for >= 7

### Maintenance
| Action | When | Tool |
|--------|------|------|
| Check brain health | Weekly | `nmem_health()` (full tool tier) |
| Review queue | Monthly | `nmem_review(action="queue")` (full tool tier) |
"""
    )


def _get_codex_rules_content() -> str:
    """Codex reads AGENTS.md like every other agent — same content."""
    return _get_rules_content()


def _section(content: str) -> str:
    return f"{SECTION_START}\n{content.rstrip()}\n{SECTION_END}\n"


def _replace_section(existing: str, content: str) -> str:
    start = existing.index(SECTION_START)
    end = existing.index(SECTION_END, start) + len(SECTION_END)
    tail = existing[end:].lstrip("\n")
    return existing[:start] + _section(content) + ("\n" + tail if tail else "")


def generate_rules_file(
    target_dir: Path,
    ide: str,
    *,
    force: bool = False,
) -> str:
    """Generate (or append to) the rules file for one target.

    Returns:
        ``"created"``, ``"appended"`` (NM section added to an existing shared
        file), ``"updated"`` (NM section replaced with ``force``), ``"exists"``,
        or ``"unknown"``.
    """
    if ide not in IDE_TARGETS:
        return "unknown"

    target = IDE_TARGETS[ide]
    file_path = target_dir / target["file"]
    content = _get_rules_content()
    shared = bool(target.get("shared"))

    # Legacy single-file .clinerules: append instead of creating a folder.
    if ide == "cline" and (target_dir / ".clinerules").is_file():
        file_path = target_dir / ".clinerules"
        shared = True

    if shared:
        existing = file_path.read_text(encoding="utf-8") if file_path.exists() else ""
        if SECTION_START in existing and SECTION_END in existing:
            if not force:
                return "exists"
            file_path.write_text(_replace_section(existing, content), encoding="utf-8")
            return "updated"
        if existing.strip():
            sep = "" if existing.endswith("\n\n") else ("\n" if existing.endswith("\n") else "\n\n")
            file_path.write_text(existing + sep + _section(content), encoding="utf-8")
            return "appended"
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(_section(content), encoding="utf-8")
        return "created"

    if file_path.exists() and not force:
        return "exists"
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(target.get("frontmatter", "") + content, encoding="utf-8")
    return "created"


def run_ide_rules_setup(
    *,
    ide: str | None = None,
    all_ides: bool = False,
    force: bool = False,
) -> None:
    """Run the rules file generator for one, several, or all targets."""
    target_dir = Path.cwd()

    if ide:
        if ide not in IDE_TARGETS:
            typer.secho(
                f"Unknown target: {ide}. Available: {', '.join(IDE_TARGETS)}",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(1)
        targets = [ide]
    elif all_ides:
        targets = list(IDE_TARGETS.keys())
    else:
        typer.echo("Select targets to generate rules for:\n")
        for i, (_key, info) in enumerate(IDE_TARGETS.items(), 1):
            typer.echo(f"  {i}. {info['name']:42s} -> {info['file']}")
        typer.echo(f"  {len(IDE_TARGETS) + 1}. All of the above")
        typer.echo()

        choice = typer.prompt("Enter numbers (comma-separated)", default="1")
        selected: list[str] = []
        keys = list(IDE_TARGETS.keys())

        for part in choice.split(","):
            part = part.strip()
            if not part.isdigit():
                continue
            idx = int(part)
            if idx == len(IDE_TARGETS) + 1:
                selected = keys[:]
                break
            if 1 <= idx <= len(keys):
                selected.append(keys[idx - 1])

        if not selected:
            typer.secho("No targets selected.", fg=typer.colors.YELLOW)
            return

        targets = selected

    typer.echo()
    seen_files: set[str] = set()
    for target_ide in targets:
        info = IDE_TARGETS[target_ide]
        if info["file"] in seen_files:
            continue  # e.g. "codex" and "agents" both write AGENTS.md
        seen_files.add(info["file"])
        status = generate_rules_file(target_dir, target_ide, force=force)
        label = f"{info['file']:34s}"
        if status in ("created", "appended", "updated"):
            typer.secho(f"  [+] {label} -- {status}", fg=typer.colors.GREEN)
        elif status == "exists":
            typer.secho(
                f"  [=] {label} -- already has Neural Memory rules (use --force to refresh)",
                fg=typer.colors.YELLOW,
            )
        else:
            typer.secho(f"  [x] {label} -- unknown target", fg=typer.colors.RED)

    typer.echo()
    typer.echo("  Rules tell your agent when to recall and remember.")
    typer.echo("  Restart the agent (or open a new chat) to pick them up.\n")
