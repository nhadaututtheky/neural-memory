"""Project scoping for read paths (recall / context).

A brain can hold memories for several projects (``nmem project create`` +
``nmem remember --project`` or ``nmem_remember(project=...)``). Before this
module, recall and context ignored that association entirely, so asking about
"Stripe webhook" in one repo surfaced fixes from another.

Resolution order for the *current* project:

1. explicit ``project`` argument (``"*"`` / ``"all"`` disables scoping)
2. ``NMEM_PROJECT`` environment variable
3. name of the git repository the server runs in

Implicit names (2, 3) only take effect when a project with that name exists
in the brain, so brains that never used projects behave exactly as before.

Filtering is conservative for backward compatibility: a memory is hidden only
when it is positively known to belong to a *different* project — either via
``typed_memories.project_id`` or, for memories without one, a tag equal to
another project's name. Untagged / project-less memories always stay visible.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

PROJECT_ENV_VAR = "NMEM_PROJECT"
ALL_PROJECTS = frozenset({"*", "all"})

_git_repo_name_cache: dict[str, str | None] = {}


def _git_repo_name() -> str | None:
    cwd = os.getcwd()
    if cwd in _git_repo_name_cache:
        return _git_repo_name_cache[cwd]
    name: str | None = None
    try:
        from neural_memory.git_context import detect_git_context

        ctx = detect_git_context()
        name = ctx.repo_name if ctx and ctx.repo_name else None
    except Exception:
        logger.debug("git context detection failed", exc_info=True)
    _git_repo_name_cache[cwd] = name
    return name


def resolve_project_name(explicit: Any = None) -> tuple[str | None, str]:
    """Return ``(name, source)`` for the project a read should be scoped to.

    ``name`` is None when scoping is disabled. ``source`` is one of
    ``"argument"``, ``"all"``, ``"env"``, ``"git"`` or ``"none"``.
    """
    if explicit is not None:
        value = str(explicit).strip()
        if value.lower() in ALL_PROJECTS:
            return None, "all"
        if value:
            return value[:200], "argument"
    env_value = os.environ.get(PROJECT_ENV_VAR, "").strip()
    if env_value:
        if env_value.lower() in ALL_PROJECTS:
            return None, "all"
        return env_value[:200], "env"
    repo = _git_repo_name()
    if repo:
        return repo, "git"
    return None, "none"


class ProjectNotFoundError(ValueError):
    """Raised when an explicitly requested project does not exist."""


@dataclass
class ProjectScope:
    """Decides which fibers are visible for the current project."""

    project_id: str
    project_name: str
    source: str
    other_project_names: frozenset[str]
    storage: Any
    _cache: dict[str, bool] = field(default_factory=dict)
    hidden: set[str] = field(default_factory=set)

    @classmethod
    async def build(cls, storage: Any, explicit: Any = None) -> ProjectScope | None:
        """Build a scope, or return None when no scoping applies.

        Raises:
            ProjectNotFoundError: an explicit project name does not exist.
        """
        name, source = resolve_project_name(explicit)
        if name is None:
            return None
        getter = getattr(storage, "get_project_by_name", None)
        if getter is None:
            return None
        try:
            project = await getter(name)
        except Exception:
            logger.debug("Project lookup failed", exc_info=True)
            project = None
        project_id = getattr(project, "id", None) if project is not None else None
        if not isinstance(project_id, str) or not project_id:
            if source == "argument":
                raise ProjectNotFoundError(name)
            return None

        others: set[str] = set()
        try:
            for proj in await storage.list_projects(limit=1000):
                proj_name = getattr(proj, "name", None)
                if getattr(proj, "id", None) != project_id and isinstance(proj_name, str):
                    others.add(proj_name.strip().lower())
        except Exception:
            logger.debug("list_projects failed", exc_info=True)

        return cls(
            project_id=project_id,
            project_name=str(getattr(project, "name", "") or name),
            source=source,
            other_project_names=frozenset(others),
            storage=storage,
        )

    async def allows(self, fiber_id: str, fiber: Any = None) -> bool:
        """True when the fiber belongs to this project or to no project."""
        cached = self._cache.get(fiber_id)
        if cached is not None:
            return cached

        allowed = True
        tm = await self._typed_memory(fiber_id)
        if fiber is None:
            try:
                fiber = await self.storage.get_fiber(fiber_id)
            except Exception:
                fiber = None
        if (tm is None or not tm.project_id) and fiber is not None:
            tm = await self._twin_typed_memory(fiber) or tm

        project_id = tm.project_id if tm is not None and tm.project_id else None
        if project_id is None and fiber is not None:
            meta_pid = (getattr(fiber, "metadata", None) or {}).get("_project_id")
            project_id = str(meta_pid) if meta_pid else None

        if project_id:
            allowed = project_id == self.project_id
        elif self.other_project_names:
            tags: set[str] = set()
            if tm is not None and tm.tags:
                tags |= {str(t).lower() for t in tm.tags}
            if fiber is not None:
                tags |= {str(t).lower() for t in getattr(fiber, "tags", ()) or ()}
            own = self.project_name.strip().lower()
            if own not in tags and tags & self.other_project_names:
                allowed = False

        self._cache[fiber_id] = allowed
        if not allowed:
            self.hidden.add(fiber_id)
        return allowed

    async def _typed_memory(self, fiber_id: str) -> Any:
        try:
            return await self.storage.get_typed_memory(fiber_id)
        except Exception:
            logger.debug("typed memory lookup failed for %s", fiber_id, exc_info=True)
            return None

    async def _twin_typed_memory(self, fiber: Any) -> Any:
        """Typed memory of the primary fiber behind a session-column fiber.

        Each encode writes a primary fiber (with the typed_memories row) and a
        ``_column`` twin sharing its anchor neuron. Recall boosts the twin, so
        without this hop older memories would never resolve to a project.
        """
        meta = getattr(fiber, "metadata", None) or {}
        anchor = getattr(fiber, "anchor_neuron_id", None)
        finder = getattr(self.storage, "find_fibers_batch", None)
        if not meta.get("_column") or not anchor or finder is None:
            return None
        try:
            candidates = await finder([anchor], limit_per_neuron=20)
        except Exception:
            logger.debug("column twin lookup failed", exc_info=True)
            return None
        for cand in candidates:
            if cand.id == fiber.id or cand.anchor_neuron_id != anchor:
                continue
            if (cand.metadata or {}).get("_column"):
                continue
            tm = await self._typed_memory(cand.id)
            if tm is not None:
                return tm
        return None

    async def filter_ids(self, fiber_ids: list[str]) -> list[str]:
        return [fid for fid in fiber_ids if await self.allows(fid)]

    async def filter_fibers(self, fibers: list[Any]) -> list[Any]:
        return [f for f in fibers if await self.allows(f.id, f)]

    def summary(self) -> dict[str, Any]:
        return {
            "project": self.project_name,
            "source": self.source,
            "hidden_other_projects": len(self.hidden),
        }
