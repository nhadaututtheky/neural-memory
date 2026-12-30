"""Write a one-way Markdown mirror of a brain."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Annotated

import typer

from neural_memory.cli._helpers import get_brain_path_auto, get_config, get_storage, run_async
from neural_memory.mirror.sync import write_mirror


def mirror_cmd(
    directory: Annotated[str, typer.Argument(help="Folder to write. Created if missing.")],
    name: Annotated[
        str | None,
        typer.Option("--name", "-n", help="Brain name (default: current)"),
    ] = None,
    full: Annotated[
        bool,
        typer.Option("--full", help="Rewrite every file. Default is incremental."),
    ] = False,
    json_output: Annotated[bool, typer.Option("--json", "-j", help="Print counts as JSON")] = False,
    output_format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="obsidian (default, wikilinks) or okf (Open Knowledge Format v0.3).",
        ),
    ] = "obsidian",
) -> None:
    """Write a read-only Markdown mirror of a brain.

    SQLite stays the source of truth. One file per memory, grouped by topic,
    with YAML frontmatter and [[wikilinks]]. Edits to the Markdown are never
    read back and are overwritten on the next sync.

    Examples:
        nmem mirror ./vault
        nmem mirror ./vault --name viz50k
        nmem mirror ./vault --full
        nmem mirror ./vault --format okf
    """

    async def _mirror() -> None:
        config = get_config()
        brain_name = name or config.current_brain
        brain_path = get_brain_path_auto(config, brain_name)
        if not brain_path.exists():
            typer.secho(f"Brain '{brain_name}' not found.", fg=typer.colors.RED)
            raise typer.Exit(1)

        dest = Path(directory)
        if dest.exists() and not dest.is_dir():
            typer.secho(f"Not a directory: {dest}", fg=typer.colors.RED)
            raise typer.Exit(1)

        if output_format not in {"obsidian", "okf"}:
            typer.secho("Format must be obsidian or okf.", fg=typer.colors.RED)
            raise typer.Exit(1)

        storage = await get_storage(config, brain_name=brain_name)
        started = time.perf_counter()
        result = await write_mirror(
            storage,
            dest,
            brain_name=brain_name,
            incremental=not full,
            output_format=output_format,
        )
        elapsed = time.perf_counter() - started
        if json_output:
            typer.echo(
                json.dumps(
                    {
                        "brain": result.brain,
                        "memories": result.memories,
                        "synapses": result.synapses,
                        "files": result.files,
                        "written": result.written,
                        "skipped": result.skipped,
                        "removed": result.removed,
                        "seconds": round(elapsed, 3),
                    }
                )
            )
            return
        typer.secho(
            f"Mirrored {result.brain}: {result.memories} memories, "
            f"{result.files} files, {elapsed:.2f}s",
            fg=typer.colors.GREEN,
        )
        typer.echo(f"wrote {result.written}, skipped {result.skipped}, removed {result.removed}")
        typer.echo("Edits to these files are never read back.")

    run_async(_mirror())


def register(app: typer.Typer) -> None:
    """Register the mirror command."""
    app.command("mirror")(mirror_cmd)
