"""MCP handler mixin for the GC (garbage collection) tool."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from neural_memory.engine.gc import (
    DEFAULT_GC_APPLY_CAP,
    MAX_GC_APPLY,
    GarbageClass,
    run_gc,
)

if TYPE_CHECKING:
    from neural_memory.storage.base import NeuralStorage

logger = logging.getLogger(__name__)

MAX_REPORT_ITEMS = 50


class GCHandler:
    """Mixin providing ``nmem_gc``: classify garbage, optionally archive it."""

    _micro_gc_running: bool = False

    if TYPE_CHECKING:

        async def get_storage(self) -> NeuralStorage:
            raise NotImplementedError

    async def _run_micro_gc(self, maintenance: Any) -> None:
        """Event-driven micro-GC: opt-in, capped, archive-only, locked.

        The maintenance flag is the explicit opt-in. The shared consolidation
        lock keeps this from overlapping a sleep pass or a manual GC; the lock
        is released only when it was actually acquired.
        """
        if not getattr(maintenance, "micro_gc_enabled", False) or self._micro_gc_running:
            return
        self._micro_gc_running = True
        acquired = False
        brain_id = ""
        try:
            from neural_memory.engine.gc import run_gc
            from neural_memory.mcp.tool_handler_utils import _require_brain_id
            from neural_memory.utils.consolidation_lock import (
                acquire_consolidation_lock,
                release_consolidation_lock,
            )

            storage = await self.get_storage()
            brain_id = _require_brain_id(storage)
            if not acquire_consolidation_lock(brain_id):
                logger.debug("Micro-GC skipped: another consolidation pass is running")
                return
            acquired = True
            cap = max(0, min(int(getattr(maintenance, "micro_gc_apply_cap", 10)), 50))
            await run_gc(storage, apply=True, cap=cap)
        except Exception:
            logger.debug("Micro-GC tick failed", exc_info=True)
        finally:
            if acquired:
                release_consolidation_lock(brain_id)
            self._micro_gc_running = False

    async def _gc(self, args: dict[str, Any]) -> dict[str, Any]:
        action = args.get("action", "report")
        if action not in ("report", "apply"):
            return {"error": f"Invalid action: {action}. Must be 'report' or 'apply'."}

        raw_classes = args.get("classes")
        classes: list[GarbageClass] | None = None
        if raw_classes is not None:
            if isinstance(raw_classes, str):
                raw_classes = [raw_classes]
            if not isinstance(raw_classes, list):
                return {"error": "classes must be a list of garbage class names"}
            try:
                classes = [GarbageClass(str(raw)) for raw in raw_classes]
            except ValueError:
                valid = ", ".join(sorted(c.value for c in GarbageClass))
                return {"error": f"Invalid classes. Use any of: {valid}"}

        cap = DEFAULT_GC_APPLY_CAP
        raw_cap = args.get("cap")
        if raw_cap is not None:
            if isinstance(raw_cap, bool) or not isinstance(raw_cap, (int, float)):
                return {"error": "cap must be an integer"}
            cap = max(0, min(int(raw_cap), MAX_GC_APPLY))

        storage = await self.get_storage()
        from neural_memory.mcp.tool_handler_utils import _require_brain_id
        from neural_memory.utils.consolidation_lock import (
            acquire_consolidation_lock,
            release_consolidation_lock,
        )

        brain_id = ""
        try:
            brain_id = _require_brain_id(storage)
        except ValueError:
            brain_id = ""
        if brain_id and not acquire_consolidation_lock(brain_id):
            return {
                "status": "busy",
                "message": "Another consolidation or GC pass is running for this brain",
            }
        try:
            report = await run_gc(
                storage,
                apply=action == "apply",
                cap=cap,
                classes=classes,
            )
        except Exception:
            logger.error("GC run failed", exc_info=True)
            return {"error": "GC failed; see server logs"}
        finally:
            if brain_id:
                release_consolidation_lock(brain_id)

        response: dict[str, Any] = {
            "action": action,
            "scanned": report.scanned,
            "counts": report.counts,
            "support_coverage": round(report.support_coverage, 3),
            "scan_truncated": report.scan_truncated,
            "apply_requested": report.apply_requested,
            "cap": report.cap,
        }
        if action == "apply":
            response["applied"] = len(report.applied_ids)
            response["skipped"] = len(report.skipped_ids)
            response["applied_ids"] = report.applied_ids[:MAX_REPORT_ITEMS]
            response["skipped_ids"] = report.skipped_ids[:MAX_REPORT_ITEMS]
        if not bool(args.get("compact", False)):
            response["items"] = [
                {
                    "fiber_id": item.fiber_id,
                    "class": item.garbage_class.value,
                    "structural": item.structural,
                    "reason": item.reason,
                    "value": round(item.value, 3),
                    "support": item.support,
                }
                for item in report.items[:MAX_REPORT_ITEMS]
            ]
        return response
