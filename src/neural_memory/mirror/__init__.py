"""One-way Markdown mirror of a brain.

SQLite stays the source of truth. The folder is an export for editors
such as Obsidian. Nothing in this package reads those files back.
"""

from neural_memory.mirror.render import MIRROR_NOTICE, render_memory
from neural_memory.mirror.sync import MirrorResult, write_mirror

__all__ = ["MIRROR_NOTICE", "MirrorResult", "render_memory", "write_mirror"]
