"""Garbage collection classification for memory economics (Phase 5).

The GC pass classifies garbage instead of deleting blindly:

- structural classes (expired, superseded, duplicate, tombstoned) may be
  applied up to a hard cap;
- semantic suspects (outdated decision, paraphrase, never used) are always
  report-only;
- support and tombstone metadata lives in fiber metadata, so no schema
  change is needed.

Apply is archive-only: the anchor neuron's lifecycle status is flipped and the
fiber metadata records why. Nothing is deleted here; deletion stays with
``nmem_forget`` and the expiry cleanup.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from neural_memory.core.memory_types import MemoryType
from neural_memory.core.neuron import NeuronStatus
from neural_memory.engine.memory_value import fiber_value
from neural_memory.utils.simhash import DEFAULT_THRESHOLD, hamming_distance, simhash
from neural_memory.utils.timeutils import ensure_naive_utc, utcnow

if TYPE_CHECKING:
    from neural_memory.core.fiber import Fiber
    from neural_memory.core.memory_types import TypedMemory
    from neural_memory.core.neuron import Neuron
    from neural_memory.storage.base import NeuralStorage

logger = logging.getLogger(__name__)

# Bounds: the pass is paginated and every decision is capped.
MAX_GC_SCAN = 5_000
MAX_GC_APPLY = 500
DEFAULT_GC_APPLY_CAP = 50
MAX_DUPLICATE_CANDIDATES = 500
MAX_PARAPHRASE_HAMMING = 20
NEVER_USED_DAYS = 90.0
NEVER_USED_VALUE = 0.25
VALUE_PROTECTION_THRESHOLD = 0.75
SALIENCE_PROTECTION_THRESHOLD = 0.8
MAX_SUPPORT_KEYS = 12
MAX_SUPPORT_ITEMS = 20
MAX_SUPPORT_STRING = 200
_PAGE_SIZE = 500

_SUPPORT_KEY = "_gc_support"


class GarbageClass(StrEnum):
    """Why a fiber is considered garbage."""

    TOMBSTONED = "tombstoned"
    SUPERSEDED = "superseded"
    EXPIRED = "expired"
    DUPLICATE = "duplicate"
    OUTDATED_DECISION = "outdated_decision"
    PARAPHRASE = "paraphrase"
    NEVER_USED = "never_used"


# Declaration order is precedence: the first matching class wins.
STRUCTURAL_CLASSES: frozenset[GarbageClass] = frozenset(
    {
        GarbageClass.TOMBSTONED,
        GarbageClass.SUPERSEDED,
        GarbageClass.EXPIRED,
        GarbageClass.DUPLICATE,
    }
)
SEMANTIC_CLASSES: frozenset[GarbageClass] = frozenset(
    {
        GarbageClass.OUTDATED_DECISION,
        GarbageClass.PARAPHRASE,
        GarbageClass.NEVER_USED,
    }
)
ALL_CLASSES: frozenset[GarbageClass] = STRUCTURAL_CLASSES | SEMANTIC_CLASSES

_PRECEDENCE: dict[GarbageClass, int] = {
    GarbageClass.TOMBSTONED: 0,
    GarbageClass.SUPERSEDED: 1,
    GarbageClass.EXPIRED: 2,
    GarbageClass.DUPLICATE: 3,
    GarbageClass.OUTDATED_DECISION: 4,
    GarbageClass.PARAPHRASE: 5,
    GarbageClass.NEVER_USED: 6,
}


@dataclass(frozen=True)
class GarbageItem:
    """One classified fiber."""

    fiber_id: str
    garbage_class: GarbageClass
    structural: bool
    reason: str
    value: float
    support: dict[str, Any] = field(default_factory=dict)


@dataclass
class GCReport:
    """Result of one GC pass."""

    scanned: int = 0
    items: list[GarbageItem] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    applied_ids: list[str] = field(default_factory=list)
    skipped_ids: list[str] = field(default_factory=list)
    apply_requested: bool = False
    cap: int = 0
    support_coverage: float = 0.0
    scan_truncated: bool = False

    def items_for(self, garbage_class: GarbageClass, limit: int) -> list[GarbageItem]:
        """First *limit* items of one class, in report order."""
        return [i for i in self.items if i.garbage_class is garbage_class][: max(0, limit)]


# ---------------------------------------------------------------------------
# Support metadata (experiment, no schema change)
# ---------------------------------------------------------------------------


def _clean_scalar(value: Any) -> Any:
    """One bounded, JSON-safe scalar. Non-finite floats are dropped."""
    if isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value[:MAX_SUPPORT_STRING]
    return None


def _sanitize_support(raw: Any) -> dict[str, Any]:
    """Bound and type-check support metadata from user-editable fiber metadata."""
    if not isinstance(raw, dict):
        return {}
    cleaned: dict[str, Any] = {}
    for key, value in raw.items():
        if len(cleaned) >= MAX_SUPPORT_KEYS or not isinstance(key, str):
            continue
        bound_key = key[:MAX_SUPPORT_STRING]
        if isinstance(value, (list, tuple, set, frozenset)):
            items = [v[:MAX_SUPPORT_STRING] for v in value if isinstance(v, str)][
                :MAX_SUPPORT_ITEMS
            ]
            if items:
                cleaned[bound_key] = tuple(items)
        elif isinstance(value, dict):
            nested: dict[str, Any] = {}
            for nested_key, nested_value in list(value.items())[:MAX_SUPPORT_ITEMS]:
                if not isinstance(nested_key, str):
                    continue
                scalar = _clean_scalar(nested_value)
                if scalar is not None:
                    nested[nested_key[:MAX_SUPPORT_STRING]] = scalar
            if nested:
                cleaned[bound_key] = nested
        else:
            scalar = _clean_scalar(value)
            if scalar is not None:
                cleaned[bound_key] = scalar
    return cleaned


def support_metadata(fiber: Fiber) -> dict[str, Any]:
    """Return the bounded support metadata stored on *fiber* (empty when absent)."""
    metadata = fiber.metadata if isinstance(fiber.metadata, dict) else {}
    return _sanitize_support(metadata.get(_SUPPORT_KEY))


def with_support_metadata(fiber: Fiber, support: dict[str, Any]) -> Fiber:
    """Return a new fiber carrying *support* under ``_gc_support``.

    The input fiber and its metadata dict are never mutated.
    """
    from dataclasses import replace

    cleaned = _sanitize_support(support)
    metadata = dict(fiber.metadata) if isinstance(fiber.metadata, dict) else {}
    if cleaned:
        metadata[_SUPPORT_KEY] = cleaned
    else:
        metadata.pop(_SUPPORT_KEY, None)
    return replace(fiber, metadata=metadata)


def _flag(metadata: dict[str, Any], key: str) -> bool:
    """Read a boolean-ish metadata flag without trusting its type."""
    value = metadata.get(key)
    if value is True:
        return True
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    if isinstance(value, int) and not isinstance(value, bool):
        return value != 0
    return False


def _as_datetime(value: Any) -> datetime | None:
    """Parse a datetime or ISO string to naive UTC; garbage becomes None."""
    if isinstance(value, datetime):
        return ensure_naive_utc(value)
    if isinstance(value, str) and value:
        try:
            return ensure_naive_utc(datetime.fromisoformat(value))
        except ValueError:
            return None
    return None


def _already_archived(fiber: Fiber) -> bool:
    metadata = fiber.metadata if isinstance(fiber.metadata, dict) else {}
    return _flag(metadata, "_gc_archived")


def is_archived(fiber: Fiber) -> bool:
    """True when GC or budget eviction already archived this fiber."""
    return _already_archived(fiber)


def is_protected(
    fiber: Fiber,
    *,
    typed: TypedMemory | None = None,
    anchor: Neuron | None = None,
) -> bool:
    """Pinned, HOT/BOUNDARY, reflex, rule, high-salience or high-value fibers are protected."""
    if bool(fiber.pinned):
        return True
    metadata = fiber.metadata if isinstance(fiber.metadata, dict) else {}
    if isinstance(metadata.get("_rule"), dict):
        # Distilled rules are live policy: never GC or budget them away.
        return True
    salience = getattr(fiber, "salience", 0.0)
    if (
        isinstance(salience, (int, float))
        and not isinstance(salience, bool)
        and float(salience) > SALIENCE_PROTECTION_THRESHOLD
    ):
        return True
    if typed is not None and (typed.tier == "hot" or typed.memory_type is MemoryType.BOUNDARY):
        return True
    if anchor is not None and bool(anchor.reflex):
        return True
    try:
        return fiber_value(fiber) >= VALUE_PROTECTION_THRESHOLD
    except Exception:
        logger.debug("Value scoring failed for fiber %s; treating as protected", fiber.id)
        return True


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def classify_fiber(
    fiber: Fiber,
    *,
    typed: TypedMemory | None = None,
    anchor: Neuron | None = None,
    reference_time: datetime | None = None,
    duplicate_of: str | None = None,
    paraphrase_of: str | None = None,
    outdated_of: str | None = None,
) -> GarbageItem | None:
    """Classify one fiber, or return None when it is not garbage.

    Precedence: tombstoned > superseded > expired > duplicate >
    outdated decision > paraphrase > never used.
    """
    ref = ensure_naive_utc(reference_time) if reference_time else utcnow()
    metadata = fiber.metadata if isinstance(fiber.metadata, dict) else {}
    value = _safe_value(fiber)
    support = support_metadata(fiber)

    def item(garbage_class: GarbageClass, reason: str, extra: dict[str, Any]) -> GarbageItem:
        return GarbageItem(
            fiber_id=fiber.id,
            garbage_class=garbage_class,
            structural=garbage_class in STRUCTURAL_CLASSES,
            reason=reason,
            value=value,
            support={**support, **extra},
        )

    if _flag(metadata, "_tombstone") or _flag(metadata, "_deleted"):
        return item(GarbageClass.TOMBSTONED, "fiber is tombstoned", {})

    anchor_status = anchor.status if anchor is not None else NeuronStatus.ACTIVE
    if _flag(metadata, "_superseded") or anchor_status is NeuronStatus.SUPERSEDED:
        winner = metadata.get("_superseded_by")
        if not isinstance(winner, str) and anchor is not None:
            anchor_winner = anchor.metadata.get("_superseded_by")
            winner = anchor_winner if isinstance(anchor_winner, str) else None
        extra = {"superseded_by": winner} if isinstance(winner, str) and winner else {}
        return item(GarbageClass.SUPERSEDED, "fiber was superseded", extra)

    expires_at = _as_datetime(typed.expires_at) if typed is not None else None
    valid_until = anchor.valid_until if anchor is not None else None
    if (
        anchor_status is NeuronStatus.EXPIRED
        or (expires_at is not None and expires_at <= ref)
        or (valid_until is not None and valid_until <= ref)
    ):
        expiry_support: dict[str, Any] = {}
        if expires_at is not None:
            expiry_support["expires_at"] = expires_at.isoformat()
        if valid_until is not None:
            expiry_support["valid_until"] = valid_until.isoformat()
        return item(GarbageClass.EXPIRED, "memory is past its validity window", expiry_support)

    if duplicate_of:
        return item(
            GarbageClass.DUPLICATE,
            "near-duplicate of a higher-value fiber",
            {"canonical_id": duplicate_of},
        )

    if outdated_of:
        return item(
            GarbageClass.OUTDATED_DECISION,
            "newer decision covers the same topic",
            {"superseded_by": outdated_of},
        )

    if paraphrase_of:
        return item(
            GarbageClass.PARAPHRASE,
            "similar to a higher-value fiber but not a near-duplicate",
            {"canonical_id": paraphrase_of},
        )

    age_days = max(0.0, (ref - _fiber_time(fiber)).total_seconds() / 86400.0)
    if fiber.frequency == 0 and age_days > NEVER_USED_DAYS and value < NEVER_USED_VALUE:
        return item(GarbageClass.NEVER_USED, "never used and low value", {})

    return None


def _fiber_time(fiber: Fiber) -> datetime:
    """Naive-UTC creation time; aware or garbage timestamps never raise."""
    created = getattr(fiber, "created_at", None)
    if isinstance(created, datetime):
        try:
            return ensure_naive_utc(created)
        except (TypeError, ValueError):
            return utcnow()
    return utcnow()


def _safe_value(fiber: Fiber) -> float:
    try:
        return float(fiber_value(fiber))
    except Exception:
        logger.debug("Value scoring failed for fiber %s", fiber.id)
        return 0.0


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def _normalize_classes(classes: Any) -> frozenset[GarbageClass]:
    if classes is None:
        return ALL_CLASSES
    selected: set[GarbageClass] = set()
    for raw in classes if isinstance(classes, (list, tuple, set, frozenset)) else [classes]:
        selected.add(GarbageClass(str(raw)))
    return frozenset(selected) & ALL_CLASSES


async def _load_fibers(storage: NeuralStorage, limit: int) -> tuple[list[Fiber], bool]:
    fibers: list[Fiber] = []
    offset = 0
    while len(fibers) < limit:
        batch = await storage.get_fibers(limit=min(_PAGE_SIZE, limit - len(fibers)), offset=offset)
        if not batch:
            break
        fibers.extend(batch)
        offset += len(batch)
        if len(batch) < _PAGE_SIZE:
            break
    return fibers, len(fibers) >= limit


async def _load_typed(storage: NeuralStorage, limit: int) -> dict[str, TypedMemory]:
    try:
        typed = await storage.find_typed_memories(include_expired=True, limit=limit)
    except NotImplementedError:
        return {}
    typed_by_fiber = {tm.fiber_id: tm for tm in typed}
    # The general scan is capped by storage; dedicated queries keep the
    # protection-relevant rows (expired, HOT, BOUNDARY) visible past that cap.
    for query in (
        {"tier": "hot"},
        {"memory_type": MemoryType.BOUNDARY},
    ):
        try:
            targeted = await storage.find_typed_memories(limit=1000, **query)
        except NotImplementedError:
            break
        except Exception:
            logger.debug("Targeted typed scan failed", exc_info=True)
            continue
        for tm in targeted:
            typed_by_fiber[tm.fiber_id] = tm
    try:
        expired = await storage.get_expired_memories(limit=limit)
    except NotImplementedError:
        expired = []
    for tm in expired:
        typed_by_fiber.setdefault(tm.fiber_id, tm)
    return typed_by_fiber


async def _load_anchors(storage: NeuralStorage, fibers: list[Fiber]) -> dict[str, Neuron]:
    anchor_ids = [f.anchor_neuron_id for f in fibers if f.anchor_neuron_id]
    if not anchor_ids:
        return {}
    try:
        return await storage.get_neurons_batch(anchor_ids)
    except NotImplementedError:
        anchors: dict[str, Neuron] = {}
        for neuron_id in anchor_ids:
            neuron = await storage.get_neuron(neuron_id)
            if neuron is not None:
                anchors[neuron_id] = neuron
        return anchors


def _similarity_maps(
    fibers: list[Fiber], anchors: dict[str, Neuron]
) -> tuple[dict[str, str], dict[str, str]]:
    """Return (near-duplicate loser -> canonical, paraphrase suspect -> canonical)."""
    candidates: list[tuple[Fiber, int]] = []
    for fiber in fibers:
        anchor = anchors.get(fiber.anchor_neuron_id)
        content = (
            (anchor.content if anchor is not None else "") or fiber.summary or fiber.essence or ""
        )
        content = content.strip()
        if not content or content == "[graph-only]":
            continue
        fingerprint = simhash(content)
        if fingerprint == 0:
            continue
        candidates.append((fiber, fingerprint))

    candidates.sort(key=lambda pair: (-_safe_value(pair[0]), _fiber_time(pair[0]), pair[0].id))
    candidates = candidates[:MAX_DUPLICATE_CANDIDATES]

    duplicates: dict[str, str] = {}
    paraphrases: dict[str, str] = {}
    for index, (canonical, canonical_hash) in enumerate(candidates):
        if canonical.id in duplicates:
            continue
        for other, other_hash in candidates[index + 1 :]:
            if other.id in duplicates or other.id in paraphrases:
                continue
            distance = hamming_distance(canonical_hash, other_hash)
            if distance <= DEFAULT_THRESHOLD:
                duplicates[other.id] = canonical.id
            elif distance <= MAX_PARAPHRASE_HAMMING:
                paraphrases[other.id] = canonical.id
    return duplicates, paraphrases


def _outdated_decisions(
    fibers: list[Fiber], typed_by_fiber: dict[str, TypedMemory]
) -> dict[str, str]:
    """Return older decision fiber -> newer decision fiber sharing tags."""
    decisions: list[Fiber] = [
        fiber
        for fiber in fibers
        if fiber.id in typed_by_fiber
        and typed_by_fiber[fiber.id].memory_type is MemoryType.DECISION
    ]
    decisions.sort(key=lambda f: (_fiber_time(f), f.id), reverse=True)
    decisions = decisions[:MAX_DUPLICATE_CANDIDATES]

    outdated: dict[str, str] = {}
    for index, older in enumerate(decisions):
        older_tags = older.tags
        if not older_tags:
            continue
        for newer in decisions[:index]:
            if older_tags & newer.tags:
                outdated[older.id] = newer.id
                break
    return outdated


async def run_gc(
    storage: NeuralStorage,
    *,
    apply: bool = False,
    cap: int = DEFAULT_GC_APPLY_CAP,
    classes: Any = None,
    reference_time: datetime | None = None,
) -> GCReport:
    """Classify garbage, optionally archiving structural items up to *cap*.

    Dry-run is the default. Apply never touches semantic suspects, protected
    fibers, or storage deletion: it flips the anchor's lifecycle status and
    records ``_gc`` metadata on the fiber.
    """
    ref = ensure_naive_utc(reference_time) if reference_time else utcnow()
    selected = _normalize_classes(classes)
    bounded_cap = max(0, min(int(cap), MAX_GC_APPLY))

    fibers, scan_truncated = await _load_fibers(storage, MAX_GC_SCAN)
    typed_by_fiber = await _load_typed(storage, MAX_GC_SCAN)
    anchors = await _load_anchors(storage, fibers)
    supported = sum(1 for fiber in fibers if support_metadata(fiber))
    active = [fiber for fiber in fibers if not _already_archived(fiber)]

    # First pass: objective classes. Already-garbage fibers are excluded from
    # the similarity pool so a tombstoned/expired fiber can never become the
    # canonical copy of a healthy duplicate group.
    primary: dict[str, GarbageItem] = {}
    eligible: list[Fiber] = []
    for fiber in active:
        classified = classify_fiber(
            fiber,
            typed=typed_by_fiber.get(fiber.id),
            anchor=anchors.get(fiber.anchor_neuron_id),
            reference_time=ref,
        )
        if classified is not None:
            primary[fiber.id] = classified
        else:
            eligible.append(fiber)

    duplicates, paraphrases = _similarity_maps(eligible, anchors)
    outdated = _outdated_decisions(eligible, typed_by_fiber)

    items: list[GarbageItem] = [
        classified for classified in primary.values() if classified.garbage_class in selected
    ]
    for fiber in eligible:
        classified = classify_fiber(
            fiber,
            typed=typed_by_fiber.get(fiber.id),
            anchor=anchors.get(fiber.anchor_neuron_id),
            reference_time=ref,
            duplicate_of=duplicates.get(fiber.id),
            paraphrase_of=paraphrases.get(fiber.id),
            outdated_of=outdated.get(fiber.id),
        )
        if classified is not None and classified.garbage_class in selected:
            items.append(classified)

    items.sort(key=lambda i: (_PRECEDENCE[i.garbage_class], i.value, i.fiber_id))
    counts = {garbage_class.value: 0 for garbage_class in selected}
    for classified in items:
        counts[classified.garbage_class.value] += 1

    report = GCReport(
        scanned=len(fibers),
        items=items,
        counts=counts,
        apply_requested=apply,
        cap=bounded_cap,
        support_coverage=(supported / len(fibers)) if fibers else 0.0,
        scan_truncated=scan_truncated,
    )

    if apply:
        fibers_by_id = {fiber.id: fiber for fiber in fibers}
        await _apply_items(
            storage,
            report,
            fibers_by_id,
            bounded_cap,
            typed_by_fiber=typed_by_fiber,
            anchors=anchors,
        )

    return report


async def _apply_items(
    storage: NeuralStorage,
    report: GCReport,
    fibers_by_id: dict[str, Fiber],
    cap: int,
    *,
    typed_by_fiber: dict[str, TypedMemory],
    anchors: dict[str, Neuron],
) -> None:
    remaining = cap
    for classified in report.items:
        if remaining <= 0:
            break
        if not classified.structural:
            continue
        fiber = fibers_by_id.get(classified.fiber_id)
        if fiber is None:
            report.skipped_ids.append(classified.fiber_id)
            continue
        if is_protected(
            fiber,
            typed=typed_by_fiber.get(fiber.id),
            anchor=anchors.get(fiber.anchor_neuron_id),
        ):
            report.skipped_ids.append(classified.fiber_id)
            continue
        try:
            await _archive_fiber(storage, fiber, classified)
        except Exception:
            logger.error("GC apply failed for fiber %s", classified.fiber_id, exc_info=True)
            report.skipped_ids.append(classified.fiber_id)
            continue
        report.applied_ids.append(classified.fiber_id)
        remaining -= 1


async def _archive_fiber(storage: NeuralStorage, fiber: Fiber, classified: GarbageItem) -> None:
    """Archive one classified fiber, keeping its winner reference."""
    status = (
        NeuronStatus.EXPIRED
        if classified.garbage_class is GarbageClass.EXPIRED
        else NeuronStatus.SUPERSEDED
    )
    winner = classified.support.get("canonical_id") or classified.support.get("superseded_by")
    await archive_fiber(
        storage,
        fiber,
        reason_class=classified.garbage_class.value,
        reason=classified.reason,
        support=classified.support,
        status=status,
        superseded_by=winner if isinstance(winner, str) else None,
    )


async def archive_fiber(
    storage: NeuralStorage,
    fiber: Fiber,
    *,
    reason_class: str,
    reason: str,
    support: dict[str, Any] | None = None,
    status: NeuronStatus = NeuronStatus.SUPERSEDED,
    superseded_by: str | None = None,
) -> None:
    """Archive one fiber: anchor status flip + metadata record. No deletion.

    The fiber itself is kept (metadata only) and the anchor's lifecycle status
    is what removes it from default recall. Shared by GC and budget eviction.
    """
    if fiber.anchor_neuron_id:
        anchor = await storage.get_neuron(fiber.anchor_neuron_id)
        if anchor is not None:
            await storage.update_neuron(anchor.with_status(status, superseded_by=superseded_by))

    metadata = {
        **support_metadata(fiber),
        **(support or {}),
        "class": reason_class,
        "reason": reason,
        "archived_at": utcnow().isoformat(),
    }
    await storage.update_fiber_metadata(
        fiber.id,
        {
            _SUPPORT_KEY: _sanitize_support(metadata),
            "_gc_archived": True,
        },
    )
