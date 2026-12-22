"""Tiered memory compression engine — age-based, zero-LLM, entity-density scoring.

Compression is applied to fibers based on their age. Five tiers exist:

  Tier 0 (FULL)        < 7d    No compression; content is unchanged.
  Tier 1 (EXTRACTIVE)  7-30d   Keep the top-N sentences by entity density.
  Tier 2 (ENTITY_ONLY) 30-90d  Keep only sentences that contain an entity ref.
  Tier 3 (TEMPLATE)    90-180d Render "{entity} {relation} {entity}" triples.
  Tier 4 (GRAPH_ONLY)  180d+   Delete content entirely; keep graph structure.

Tiers 1-2 are reversible (original content saved in compression_backups).
Tiers 3-4 are destructive but recoverable via neuron_snapshots if snapshot was saved.

Heat score: access frequency + recency + priority weighted combination.
Hot memories (heat > threshold) resist compression by 1 tier.
Frozen memories (frozen=True) are never compressed.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import IntEnum, StrEnum
from typing import TYPE_CHECKING, Any

from neural_memory.utils.timeutils import ensure_naive_utc, utcnow

if TYPE_CHECKING:
    from neural_memory.core.fiber import Fiber
    from neural_memory.core.synapse import Synapse
    from neural_memory.storage.base import NeuralStorage

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Sentence splitting helpers
# ---------------------------------------------------------------------------

# Abbreviations that should NOT be treated as sentence boundaries.
_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "jr",
        "vs",
        "etc",
        "e.g",
        "i.e",
        "fig",
        "approx",
        "est",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "oct",
        "nov",
        "dec",
    }
)

# Sentence-boundary pattern: punctuation followed by whitespace + capital letter.
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"])")


# ---------------------------------------------------------------------------
# Evidence atoms
# ---------------------------------------------------------------------------


class AtomKind(StrEnum):
    """Kinds of evidence that compression must not silently drop."""

    TIME = "time"
    NUMBER = "number"
    IDENTIFIER = "identifier"
    NEGATION = "negation"
    DECISION = "decision"
    CAUSAL = "causal"


@dataclass(frozen=True)
class Atom:
    """One evidence atom found in text."""

    kind: AtomKind
    text: str


_TIME_ATOM_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2})?|\d{4}/\d{1,2}/\d{1,2}|\d{1,2}/\d{1,2}/\d{2,4}"
    r"|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]* \d{1,2},? \d{4}"
    r"|\d+\s*(?:days?|hours?|minutes?|weeks?|months?|years?)\b"
    r"|yesterday|today|tomorrow|last week|next week|last month"
    r"|hôm nay|ngày mai|tuần trước)\b",
    re.IGNORECASE,
)
_NUMBER_ATOM_RE = re.compile(r"\b(?:\d{1,3}(?:[,.]\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)%?")
_IDENTIFIER_ATOM_RE = re.compile(
    r"(?:[A-Za-z]:\\[^\s]+|/(?=[\w./-]*[A-Za-z])[\w./-]+"
    r"|\b(?=[\w-]*[A-Za-z])[\w-]+\.\w{1,6}\b|\b[A-Z]{2,}[_-]\w+|\b[a-z]+_[a-z_]+\b)"
)
_NEGATION_ATOM_RE = re.compile(r"\b(?:not|never|no|without|không|chưa|đừng)\b", re.IGNORECASE)
_DECISION_ATOM_RE = re.compile(
    r"\b(?:chose|chosen|decided|rejected|preferred|instead of|quyết định|chọn|thay vì)\b",
    re.IGNORECASE,
)
_CAUSAL_ATOM_RE = re.compile(
    r"\b(?:because|since|caused|root cause|fixed by|leads to|vì|nguyên nhân)\b",
    re.IGNORECASE,
)
_ATOM_PATTERNS: tuple[tuple[AtomKind, re.Pattern[str]], ...] = (
    (AtomKind.TIME, _TIME_ATOM_RE),
    (AtomKind.IDENTIFIER, _IDENTIFIER_ATOM_RE),
    (AtomKind.NEGATION, _NEGATION_ATOM_RE),
    (AtomKind.DECISION, _DECISION_ATOM_RE),
    (AtomKind.CAUSAL, _CAUSAL_ATOM_RE),
    (AtomKind.NUMBER, _NUMBER_ATOM_RE),
)
_PROTECTED_ATOM_KINDS = frozenset(
    {AtomKind.TIME, AtomKind.IDENTIFIER, AtomKind.DECISION, AtomKind.CAUSAL}
)
_MIN_ATOM_PRESERVATION = 0.5


def extract_atoms(text: str) -> tuple[Atom, ...]:
    """Extract evidence atoms, de-duplicated case-insensitively per kind."""
    if not text:
        return ()
    found: list[Atom] = []
    seen: set[tuple[AtomKind, str]] = set()
    for kind, pattern in _ATOM_PATTERNS:
        for match in pattern.finditer(text):
            key = (kind, match.group(0).lower())
            if key in seen:
                continue
            seen.add(key)
            found.append(Atom(kind=kind, text=match.group(0)))
    return tuple(found)


def has_protected_atom(text: str) -> bool:
    """True when the sentence carries time, identifier, negation, decision or causal evidence."""
    return any(atom.kind in _PROTECTED_ATOM_KINDS for atom in extract_atoms(text))


def _contains_atom(haystack: str, needle: str) -> bool:
    """Token-bounded, case-insensitive atom match (``no`` must not match ``node``)."""
    if not needle:
        return False
    pattern = r"(?<!\w)" + re.escape(needle) + r"(?!\w)"
    return re.search(pattern, haystack, re.IGNORECASE) is not None


def atom_preservation(original: str, compressed: str) -> float:
    """Fraction of evidence atoms that survived, protected atoms first.

    Matching is token-bounded. When the original has protected atoms the score
    is their survival rate; otherwise it is the survival rate of all atoms.
    Returns 1.0 when the original has no atoms.
    """
    atoms = extract_atoms(original)
    if not atoms:
        return 1.0
    protected = tuple(atom for atom in atoms if atom.kind in _PROTECTED_ATOM_KINDS)
    tracked = protected or atoms
    kept = sum(1 for atom in tracked if _contains_atom(compressed, atom.text))
    return kept / len(tracked)


def gate_compression(
    target_tier: CompressionTier,
    preservation: float,
    *,
    min_preservation: float = _MIN_ATOM_PRESERVATION,
) -> CompressionTier:
    """Downgrade a destructive template if it would drop too much evidence.

    GRAPH_ONLY keeps its tier: the anchor content survives and neuron
    snapshots are the recovery path. TEMPLATE has no such guarantee.
    """
    if target_tier == CompressionTier.TEMPLATE and preservation < min_preservation:
        return CompressionTier.ENTITY_ONLY
    return target_tier


def graph_only_anchor_content(essence: str | None, original: str) -> str:
    """Matchable content kept on the anchor at the archive tier.

    Never empty: the anchor is the retrieval entry point, and clearing it
    makes deep recall unable to spread back into the graph.
    """
    if essence:
        return essence[:160]
    return (original or "[graph-only]")[:160]


# ---------------------------------------------------------------------------
# Enums & dataclasses
# ---------------------------------------------------------------------------


class CompressionTier(IntEnum):
    """Age-based compression tier for a fiber."""

    FULL = 0
    EXTRACTIVE = 1
    ENTITY_ONLY = 2
    TEMPLATE = 3
    GRAPH_ONLY = 4


class LifecycleState(StrEnum):
    """Lifecycle state of a neuron, driven by heat score and age."""

    ACTIVE = "active"
    WARM = "warm"
    COOL = "cool"
    COMPRESSED = "compressed"
    ARCHIVED = "archived"


@dataclass(frozen=True)
class CompressionConfig:
    """Configuration for the compression engine."""

    # Age thresholds (days) for each tier boundary.
    tier1_days: float = 7.0
    tier2_days: float = 30.0
    tier3_days: float = 90.0
    tier4_days: float = 180.0

    # Tier 1: how many top sentences to keep.
    tier1_max_sentences: int = 5

    # Tier 1/2: always preserve the first sentence regardless of score.
    preserve_first_sentence: bool = True

    # Minimum entity density score to keep a sentence in tier-2.
    tier2_min_density: float = 0.0

    # Heat score weights (must sum to ~1.0).
    heat_access_weight: float = 0.4
    heat_recency_weight: float = 0.4
    heat_priority_weight: float = 0.2

    # Heat threshold: memories above this resist compression by 1 tier.
    heat_resistance_threshold: float = 0.5

    # Recency window: accessed within this many days counts as ACTIVE.
    recency_active_days: float = 3.0


@dataclass(frozen=True)
class CompressionResult:
    """Result of compressing a single fiber."""

    fiber_id: str
    original_tier: int
    new_tier: int
    original_token_count: int
    compressed_token_count: int
    entities_preserved: int
    backup_created: bool
    skipped: bool = False
    skip_reason: str = ""

    @property
    def tokens_saved(self) -> int:
        """Tokens removed by this compression."""
        return max(0, self.original_token_count - self.compressed_token_count)


@dataclass
class CompressionReport:
    """Aggregate report for a full compression run."""

    started_at: datetime = field(default_factory=utcnow)
    duration_ms: float = 0.0
    fibers_compressed: int = 0
    fibers_skipped: int = 0
    tokens_saved: int = 0
    backups_created: int = 0
    dry_run: bool = False
    results: list[CompressionResult] = field(default_factory=list)

    def summary(self) -> str:
        """Human-readable summary of the compression run."""
        mode = " (dry run)" if self.dry_run else ""
        lines = [
            f"Compression Report{mode} ({self.started_at.strftime('%Y-%m-%d %H:%M')})",
            f"  Fibers compressed: {self.fibers_compressed}",
            f"  Fibers skipped: {self.fibers_skipped}",
            f"  Tokens saved: {self.tokens_saved}",
            f"  Backups created: {self.backups_created}",
            f"  Duration: {self.duration_ms:.1f}ms",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Pure helper functions
# ---------------------------------------------------------------------------


def split_sentences(text: str) -> list[str]:
    """Split *text* into sentences, handling common abbreviations.

    The function avoids splitting on abbreviation-terminated periods by
    checking the token immediately before the boundary.

    Args:
        text: The text to split.

    Returns:
        A list of non-empty sentences (stripped).
    """
    # Normalise whitespace first.
    text = text.strip()
    if not text:
        return []

    # Candidate split positions from regex.
    candidates = list(_SENTENCE_RE.finditer(text))
    if not candidates:
        return [text] if text else []

    sentences: list[str] = []
    start = 0
    for match in candidates:
        fragment = text[start : match.start() + 1].strip()
        # Check if the word before the period is an abbreviation.
        words = fragment.split()
        if words:
            last_word = words[-1].rstrip(".!?").lower()
            if last_word in _ABBREVIATIONS:
                # Not a real sentence boundary — skip.
                continue
        if fragment:
            sentences.append(fragment)
        start = match.end()

    # Remainder after last boundary.
    remainder = text[start:].strip()
    if remainder:
        sentences.append(remainder)

    return sentences if sentences else [text]


def _token_count(text: str) -> int:
    """Approximate token count as whitespace-split word count."""
    return len(text.split())


def compute_entity_density(sentence: str, neuron_contents: list[str]) -> float:
    """Score a sentence by how many neuron contents it references per word.

    The score is *count_of_matching_neurons / word_count*, clamped to [0, 1].
    Matching is case-insensitive substring search.

    Args:
        sentence: The sentence to score.
        neuron_contents: Content strings of neurons in the same fiber.

    Returns:
        Entity density in [0.0, 1.0].
    """
    if not sentence:
        return 0.0

    words = sentence.split()
    word_count = len(words)
    if word_count == 0:
        return 0.0

    sentence_lower = sentence.lower()
    matches = sum(1 for nc in neuron_contents if nc and nc.lower() in sentence_lower)
    return min(1.0, matches / word_count)


def compress_tier1_extractive(
    content: str,
    neuron_contents: list[str],
    config: CompressionConfig,
) -> tuple[str, int]:
    """Keep the top-N sentences ranked by entity density (Tier 1).

    When *preserve_first_sentence* is set in config, the first sentence is
    always included regardless of its density score.

    Args:
        content: The original fiber content.
        neuron_contents: Content strings of neurons in the fiber.
        config: Compression configuration.

    Returns:
        A tuple of (compressed_text, entities_preserved_count).
    """
    sentences = split_sentences(content)
    if not sentences:
        return content, 0

    scored: list[tuple[float, int, str]] = [
        (
            compute_entity_density(s, neuron_contents)
            + 0.25 * len(extract_atoms(s))
            + (1.0 if has_protected_atom(s) else 0.0),
            idx,
            s,
        )
        for idx, s in enumerate(sentences)
    ]

    # Always preserve the first sentence if configured.
    first_idx: int | None = 0 if config.preserve_first_sentence else None

    # Sort by descending density, then keep top-N.
    ranked = sorted(scored, key=lambda t: t[0], reverse=True)
    top = ranked[: config.tier1_max_sentences]

    # Add first sentence if not already included.
    selected_indices: set[int] = {idx for _, idx, _ in top}
    if first_idx is not None and first_idx not in selected_indices:
        # Replace the lowest-ranked entry with the first sentence.
        if len(top) >= config.tier1_max_sentences and ranked:
            top = top[:-1]
        first_entry = scored[first_idx]
        top.append(first_entry)

    # Guarantee one entity-bearing sentence survives the protected bonus when
    # there is more than one slot: otherwise code-heavy text (versions, paths)
    # can fill every slot with protected sentences. Never evict the first
    # sentence that preserve_first_sentence just re-added.
    if config.tier1_max_sentences >= 2:
        best_entity = max(scored, key=lambda t: compute_entity_density(t[2], neuron_contents))
        if compute_entity_density(best_entity[2], neuron_contents) > 0 and best_entity not in top:
            if len(top) < config.tier1_max_sentences:
                top.append(best_entity)
            else:
                droppable = [t for t in top if first_idx is None or t[1] != first_idx]
                if droppable:
                    drop_idx = droppable[-1][1]
                    top = [t for t in top if t[1] != drop_idx]
                    top.append(best_entity)

    # Reconstruct in original order.
    keep_indices: set[int] = {idx for _, idx, _ in top}
    result_sentences = [s for idx, s in enumerate(sentences) if idx in keep_indices]

    entities_found = sum(1 for _, _, s in top if compute_entity_density(s, neuron_contents) > 0)
    return " ".join(result_sentences), entities_found


def compress_tier2_entity_preserving(
    content: str,
    neuron_contents: list[str],
    relations: list[str],
    config: CompressionConfig,
) -> tuple[str, int]:
    """Keep only sentences that reference at least one entity (Tier 2).

    A sentence qualifies if its entity density exceeds
    *config.tier2_min_density* (default 0.0, meaning at least one match).

    Args:
        content: The original fiber content.
        neuron_contents: Content strings of neurons in the fiber.
        relations: Relation labels from synapses (currently unused but
                   available for future scoring).
        config: Compression configuration.

    Returns:
        A tuple of (compressed_text, entities_preserved_count).
    """
    sentences = split_sentences(content)
    if not sentences:
        return content, 0

    first_idx: int | None = 0 if config.preserve_first_sentence else None
    kept_sentences: list[str] = []
    entities_preserved = 0

    for idx, sentence in enumerate(sentences):
        density = compute_entity_density(sentence, neuron_contents)
        keep = (
            density > config.tier2_min_density
            or (first_idx is not None and idx == first_idx)
            or has_protected_atom(sentence)
        )
        if keep:
            kept_sentences.append(sentence)
            if density > 0:
                entities_preserved += 1

    if not kept_sentences:
        # Fall back to original if nothing survives.
        return content, 0

    return " ".join(kept_sentences), entities_preserved


def calculate_heat_score(
    last_accessed_at: datetime | None,
    access_count: int,
    priority: int,
    reference_time: datetime,
    config: CompressionConfig,
    value_score: float | None = None,
) -> float:
    """Calculate a heat score for a neuron based on access recency, frequency and priority.

    Heat score combines three signals:
    - recency_score: exponential decay since last access (1.0 = accessed today, decays over 7 days)
    - access_score: normalised access frequency (saturates at 20 accesses = 1.0)
    - priority_score: normalised priority (priority / 10, clamped 0-1)

    Args:
        last_accessed_at: UTC datetime of last access, or None if never accessed.
        access_count: Number of times the neuron has been accessed.
        priority: Neuron priority (0-10 scale).
        reference_time: UTC reference time for recency calculation.
        config: Compression configuration with heat weight fields.

    Returns:
        Heat score in [0.0, 1.0].
    """
    if last_accessed_at is not None:
        days_since_access = max(0.0, (reference_time - last_accessed_at).total_seconds() / 86400.0)
        recency_score = math.exp(-days_since_access / 7.0)
    else:
        recency_score = 0.0

    access_score = min(1.0, access_count / 20.0)
    priority_score = min(1.0, max(0.0, priority / 10.0))

    heat = (
        recency_score * config.heat_recency_weight
        + access_score * config.heat_access_weight
        + priority_score * config.heat_priority_weight
    )
    if value_score is not None and math.isfinite(value_score):
        bounded = max(0.0, min(1.0, value_score))
        # The unified value is the primary signal; heat keeps the recency
        # shape but no longer decides alone.
        heat = 0.5 * heat + 0.5 * bounded
    return min(1.0, max(0.0, heat))


def determine_lifecycle_state(
    age_days: float,
    heat_score: float,
    config: CompressionConfig,
) -> LifecycleState:
    """Determine the lifecycle state based on age and heat score.

    Access recency OVERRIDES age: a 60-day-old memory with high heat stays WARM.

    Args:
        age_days: Age of the neuron/fiber in days.
        heat_score: Pre-computed heat score in [0.0, 1.0].
        config: Compression configuration.

    Returns:
        The LifecycleState for this neuron.
    """
    # High heat: keep at most WARM regardless of age
    if heat_score >= config.heat_resistance_threshold:
        if age_days < config.tier1_days:
            return LifecycleState.ACTIVE
        return LifecycleState.WARM

    if age_days < config.tier1_days:
        return LifecycleState.ACTIVE
    if age_days < config.tier2_days:
        return LifecycleState.WARM
    if age_days < config.tier3_days:
        return LifecycleState.COOL
    if age_days < config.tier4_days:
        return LifecycleState.COMPRESSED
    return LifecycleState.ARCHIVED


def compress_tier3_template(
    neuron_contents: list[str],
    relations: list[str],
) -> tuple[str, int]:
    """Render entity-relation-entity triples as a template string (Tier 3).

    Each triple takes the form ``"{entity_a} {relation} {entity_b}"``.
    If fewer than two entities exist, returns a simple entity list.

    Args:
        neuron_contents: Content strings of neurons in the fiber.
        relations: Relation type labels from synapses.

    Returns:
        A tuple of (template_text, entities_preserved_count).
    """
    entities = [nc for nc in neuron_contents if nc]
    if not entities:
        return "", 0

    if len(entities) < 2:
        return entities[0], 1

    parts: list[str] = []
    relation = relations[0] if relations else "related_to"

    # Pair consecutive entities with the primary relation.
    for i in range(len(entities) - 1):
        rel = relations[i] if i < len(relations) else relation
        parts.append(f"{entities[i]} {rel} {entities[i + 1]}")

    return "; ".join(parts), len(entities)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class CompressionEngine:
    """Engine for tiered memory compression.

    Reads fibers from storage, determines their target compression tier
    based on age, and applies the appropriate compression strategy.

    Usage::

        engine = CompressionEngine(storage)
        report = await engine.run()
    """

    def __init__(
        self,
        storage: NeuralStorage,
        config: CompressionConfig | None = None,
    ) -> None:
        self._storage = storage
        self._config = config or CompressionConfig()

    def determine_target_tier(
        self,
        fiber: Fiber,
        reference_time: datetime,
        heat_score: float = 0.0,
        frozen: bool = False,
    ) -> CompressionTier:
        """Return the target CompressionTier for *fiber* given *reference_time*.

        The tier is determined from the fiber's age (in days since *created_at*),
        optionally modified by heat score and frozen flag:
        - If frozen=True, always return FULL (never compress).
        - If heat_score > threshold, resist compression by 1 tier (e.g. ENTITY_ONLY → EXTRACTIVE).
        - If priority >= 8 (encoded in heat_score > 0.8 from priority_weight), never below EXTRACTIVE.

        The current *compression_tier* is not taken into account — callers should
        compare this value against ``fiber.compression_tier`` to decide whether
        compression is needed.

        Args:
            fiber: The fiber to evaluate.
            reference_time: The reference UTC datetime for age calculation.
            heat_score: Pre-computed heat score in [0.0, 1.0] (default 0.0 = no resistance).
            frozen: If True, memory is frozen and should never be compressed.

        Returns:
            The target CompressionTier.
        """
        if frozen:
            return CompressionTier.FULL

        age_seconds = (reference_time - fiber.created_at).total_seconds()
        age_days = age_seconds / 86400.0

        if age_days < self._config.tier1_days:
            base_tier = CompressionTier.FULL
        elif age_days < self._config.tier2_days:
            base_tier = CompressionTier.EXTRACTIVE
        elif age_days < self._config.tier3_days:
            base_tier = CompressionTier.ENTITY_ONLY
        elif age_days < self._config.tier4_days:
            base_tier = CompressionTier.TEMPLATE
        else:
            base_tier = CompressionTier.GRAPH_ONLY

        # Hot memories resist compression by 1 tier
        if heat_score > self._config.heat_resistance_threshold and base_tier > CompressionTier.FULL:
            base_tier = CompressionTier(int(base_tier) - 1)

        # High-priority memories (priority >= 8 → pure priority contribution >= 0.8*0.2=0.16)
        # never compress below EXTRACTIVE. We approximate: heat from priority alone at max
        # is 0.2; but to detect "priority >= 8" via heat we check the priority portion.
        # Since we don't have raw priority here, we use a heuristic: if heat > 0.8, never below EXTRACTIVE.
        if heat_score > 0.8 and base_tier > CompressionTier.EXTRACTIVE:
            base_tier = CompressionTier.EXTRACTIVE

        return base_tier

    async def compress_fiber(
        self,
        fiber: Fiber,
        target_tier: CompressionTier,
        *,
        dry_run: bool = False,
    ) -> CompressionResult:
        """Compress a single fiber to *target_tier*.

        For reversible tiers (1-2) a backup of the original content is saved
        before modification.  For tier 4 (GRAPH_ONLY) all neuron contents are
        cleared in storage.

        Args:
            fiber: The fiber to compress.
            target_tier: The tier to compress to.
            dry_run: If True, calculate but do not apply changes.

        Returns:
            A CompressionResult describing what happened.
        """
        current_tier = CompressionTier(fiber.compression_tier)

        if target_tier <= current_tier:
            return CompressionResult(
                fiber_id=fiber.id,
                original_tier=fiber.compression_tier,
                new_tier=fiber.compression_tier,
                original_token_count=0,
                compressed_token_count=0,
                entities_preserved=0,
                backup_created=False,
                skipped=True,
                skip_reason="already_at_or_beyond_target_tier",
            )

        # Fetch neurons in this fiber.
        neurons = await self._storage.get_neurons_batch(list(fiber.neuron_ids))
        neuron_contents = [n.content for n in neurons.values()]

        # Fetch synapses for entity-level relation labels.
        all_synapses: list[Synapse] = []
        if fiber.synapse_ids:
            for syn_id in fiber.synapse_ids:
                syn = await self._storage.get_synapse(syn_id)
                if syn is not None:
                    all_synapses.append(syn)
        relations = [str(s.type) for s in all_synapses]

        # Build a representative "content" string from neuron contents for
        # tiers that operate on text (1-2).
        original_content = "\n".join(nc for nc in neuron_contents if nc)
        original_token_count = _token_count(original_content)

        backup_created = False
        entities_preserved = 0

        # Pro directional compression: multi-axis semantic preservation
        _pro_compressed = False
        if target_tier in (CompressionTier.EXTRACTIVE, CompressionTier.ENTITY_ONLY):
            pro_compress = None
            try:
                from neural_memory.pro.hyperspace.directional_compress import directional_compress

                pro_compress = directional_compress
            except ImportError:
                from neural_memory.plugins import get_compression_fn

                pro_compress = get_compression_fn()
            if pro_compress is not None:
                try:
                    level_map = {
                        CompressionTier.EXTRACTIVE: "summary",
                        CompressionTier.ENTITY_ONLY: "essence",
                    }
                    compressed_content = await pro_compress(
                        original_content,
                        level_map[target_tier],
                        None,  # embed_fn — Pro uses internal embedding
                    )
                    compressed_token_count = _token_count(compressed_content)
                    entities_preserved = len(neuron_contents)
                    _pro_compressed = True
                except Exception:
                    logger.debug("Pro compression failed, falling back to free", exc_info=True)

        if not _pro_compressed and target_tier == CompressionTier.GRAPH_ONLY:
            compressed_content = ""
            compressed_token_count = 0
            entities_preserved = 0
        elif not _pro_compressed and target_tier == CompressionTier.TEMPLATE:
            compressed_content, entities_preserved = compress_tier3_template(
                neuron_contents, relations
            )
            compressed_token_count = _token_count(compressed_content)
        elif not _pro_compressed and target_tier == CompressionTier.ENTITY_ONLY:
            compressed_content, entities_preserved = compress_tier2_entity_preserving(
                original_content, neuron_contents, relations, self._config
            )
            compressed_token_count = _token_count(compressed_content)
        elif not _pro_compressed and target_tier == CompressionTier.EXTRACTIVE:
            compressed_content, entities_preserved = compress_tier1_extractive(
                original_content, neuron_contents, self._config
            )
            compressed_token_count = _token_count(compressed_content)
        elif not _pro_compressed:
            # FULL — no compression needed (should be filtered before here).
            return CompressionResult(
                fiber_id=fiber.id,
                original_tier=fiber.compression_tier,
                new_tier=fiber.compression_tier,
                original_token_count=original_token_count,
                compressed_token_count=original_token_count,
                entities_preserved=len(neuron_contents),
                backup_created=False,
                skipped=True,
                skip_reason="full_tier_no_compression",
            )

        if target_tier == CompressionTier.TEMPLATE:
            preservation = atom_preservation(original_content, compressed_content)
            gated = gate_compression(target_tier, preservation)
            if gated != target_tier:
                logger.info(
                    "Atom preservation %.2f below threshold; downgrading fiber %s to ENTITY_ONLY",
                    preservation,
                    fiber.id,
                )
                target_tier = gated
                compressed_content, entities_preserved = compress_tier2_entity_preserving(
                    original_content, neuron_contents, relations, self._config
                )
                compressed_token_count = _token_count(compressed_content)

        # A downgrade can land on the tier the fiber already has. Never upsert a
        # backup (or write a tier) in that case: the true original would be lost.
        if target_tier <= current_tier:
            return CompressionResult(
                fiber_id=fiber.id,
                original_tier=fiber.compression_tier,
                new_tier=fiber.compression_tier,
                original_token_count=original_token_count,
                compressed_token_count=original_token_count,
                entities_preserved=0,
                backup_created=False,
                skipped=True,
                skip_reason="gate_downgraded_to_current_tier",
            )

        # Size guard: skip if compressed content is not smaller than original.
        if (
            target_tier != CompressionTier.GRAPH_ONLY
            and compressed_token_count >= original_token_count
        ):
            logger.info(
                "Skipping compression for fiber %s — summary (%d tokens) "
                "not smaller than original (%d tokens)",
                fiber.id,
                compressed_token_count,
                original_token_count,
            )
            return CompressionResult(
                fiber_id=fiber.id,
                original_tier=fiber.compression_tier,
                new_tier=fiber.compression_tier,
                original_token_count=original_token_count,
                compressed_token_count=original_token_count,
                entities_preserved=len(neuron_contents),
                backup_created=False,
                skipped=True,
                skip_reason="summary_not_smaller",
            )

        if dry_run:
            return CompressionResult(
                fiber_id=fiber.id,
                original_tier=fiber.compression_tier,
                new_tier=int(target_tier),
                original_token_count=original_token_count,
                compressed_token_count=compressed_token_count,
                entities_preserved=entities_preserved,
                backup_created=False,
            )

        # Persist backup for reversible tiers (1-2). The first backup holds the
        # true original: a later 1->2 upgrade must extend the tier, not
        # overwrite the original with already-compressed tier-1 content.
        reversible = target_tier in (CompressionTier.EXTRACTIVE, CompressionTier.ENTITY_ONLY)
        if reversible:
            backup_content = original_content
            backup_original_tokens = original_token_count
            try:
                existing_backup = await self._storage.get_compression_backup(fiber.id)
            except NotImplementedError:
                existing_backup = None
            except Exception:
                logger.error(
                    "Failed to read existing compression backup for fiber %s",
                    fiber.id,
                    exc_info=True,
                )
                existing_backup = None
            if existing_backup is not None and existing_backup.get("original_content"):
                backup_content = str(existing_backup["original_content"])
                stored_tokens = existing_backup.get("original_token_count")
                if isinstance(stored_tokens, int) and not isinstance(stored_tokens, bool):
                    backup_original_tokens = stored_tokens
            try:
                await self._storage.save_compression_backup(
                    fiber_id=fiber.id,
                    original_content=backup_content,
                    compression_tier=int(target_tier),
                    original_token_count=backup_original_tokens,
                    compressed_token_count=compressed_token_count,
                )
                backup_created = True
            except Exception:
                logger.error(
                    "Failed to save compression backup for fiber %s", fiber.id, exc_info=True
                )

        # Save neuron-level snapshots before destructive tiers (3-4).
        failed_snapshot_ids: set[str] = set()
        destructive = target_tier in (CompressionTier.TEMPLATE, CompressionTier.GRAPH_ONLY)
        if destructive:
            brain_id = self._storage.current_brain_id or ""
            now_iso = utcnow().isoformat()
            for neuron in neurons.values():
                if neuron.content and neuron.content != "[graph-only]":
                    try:
                        await self._storage.save_neuron_snapshot(
                            neuron_id=neuron.id,
                            brain_id=brain_id,
                            original_content=neuron.content,
                            compressed_at=now_iso,
                            tier=int(target_tier),
                        )
                    except Exception:
                        failed_snapshot_ids.add(neuron.id)
                        logger.error(
                            "Failed to save neuron snapshot for neuron %s", neuron.id, exc_info=True
                        )

        # Apply compression: update each neuron's content if tier < GRAPH_ONLY,
        # or clear all content for GRAPH_ONLY.
        anchor_write_failed = False
        if target_tier == CompressionTier.GRAPH_ONLY:
            anchor_keep = graph_only_anchor_content(fiber.essence, original_content)
            if fiber.anchor_neuron_id in failed_snapshot_ids:
                # No recovery copy for the anchor: clear nothing at all so the
                # fiber is not left half-archived at an unchanged tier.
                anchor_write_failed = True
            else:
                for neuron in neurons.values():
                    from dataclasses import replace as dc_replace

                    if neuron.id in failed_snapshot_ids:
                        # No recovery copy: never clear content.
                        continue
                    content = anchor_keep if neuron.id == fiber.anchor_neuron_id else "[graph-only]"
                    cleared = dc_replace(neuron, content=content)
                    try:
                        await self._storage.update_neuron(cleared)
                    except Exception:
                        logger.error(
                            "Failed to clear neuron %s content for fiber %s",
                            neuron.id,
                            fiber.id,
                            exc_info=True,
                        )
        elif target_tier in (
            CompressionTier.TEMPLATE,
            CompressionTier.ENTITY_ONLY,
            CompressionTier.EXTRACTIVE,
        ):
            # For tier 1-3, we store the compressed content in the fiber's
            # anchor neuron and truncate non-anchor neurons.
            anchor_id = fiber.anchor_neuron_id
            anchor_neuron = neurons.get(anchor_id)
            if anchor_neuron is not None and anchor_neuron.id in failed_snapshot_ids:
                anchor_write_failed = True
            elif anchor_neuron is not None:
                from dataclasses import replace as dc_replace

                updated_anchor = dc_replace(anchor_neuron, content=compressed_content)
                try:
                    await self._storage.update_neuron(updated_anchor)
                except Exception:
                    logger.error(
                        "Failed to update anchor neuron %s for fiber %s",
                        anchor_id,
                        fiber.id,
                        exc_info=True,
                    )

        # A failed anchor snapshot means no recovery copy: leave the fiber tier
        # untouched so a later pass retries instead of hiding the failure.
        if anchor_write_failed:
            return CompressionResult(
                fiber_id=fiber.id,
                original_tier=fiber.compression_tier,
                new_tier=fiber.compression_tier,
                original_token_count=original_token_count,
                compressed_token_count=compressed_token_count,
                entities_preserved=entities_preserved,
                backup_created=backup_created,
                skipped=True,
                skip_reason="anchor_snapshot_failed",
            )

        # Update fiber's compression_tier in storage.
        from dataclasses import replace as dc_replace

        updated_fiber = dc_replace(fiber, compression_tier=int(target_tier))
        try:
            await self._storage.update_fiber(updated_fiber)
        except Exception:
            logger.error("Failed to update compression_tier for fiber %s", fiber.id, exc_info=True)

        return CompressionResult(
            fiber_id=fiber.id,
            original_tier=fiber.compression_tier,
            new_tier=int(target_tier),
            original_token_count=original_token_count,
            compressed_token_count=compressed_token_count,
            entities_preserved=entities_preserved,
            backup_created=backup_created,
        )

    async def get_recovered_content(self, fiber_id: str) -> str | None:
        """Return the original content of a compressed fiber without mutating storage.

        Backups (tiers 1-2) win; otherwise neuron snapshots (tiers 3-4) are
        concatenated. Used for lazy rehydration on recall.
        """
        try:
            backup: dict[str, Any] | None = await self._storage.get_compression_backup(fiber_id)
        except NotImplementedError:
            backup = None
        if backup is not None and backup.get("original_content"):
            return str(backup["original_content"])

        fiber = await self._storage.get_fiber(fiber_id)
        if fiber is None:
            return None
        parts: list[str] = []
        for neuron_id in fiber.neuron_ids:
            try:
                snapshot: dict[str, Any] | None = await self._storage.get_neuron_snapshot(neuron_id)
            except NotImplementedError:
                continue
            if snapshot is not None and snapshot.get("original_content"):
                parts.append(str(snapshot["original_content"]))
        return "\n".join(parts) if parts else None

    async def decompress_fiber(self, fiber_id: str) -> bool:
        """Restore a fiber's original content from its compression backup.

        Only works for tiers 1-2 (reversible). Returns False if no backup
        exists or if the fiber is at tier 3-4 (irreversible).

        Args:
            fiber_id: ID of the fiber to decompress.

        Returns:
            True if decompression succeeded, False otherwise.
        """
        backup: dict[str, Any] | None = await self._storage.get_compression_backup(fiber_id)
        if backup is None:
            logger.warning("No compression backup found for fiber %s", fiber_id)
            return False

        fiber = await self._storage.get_fiber(fiber_id)
        if fiber is None:
            logger.warning("Fiber %s not found for decompression", fiber_id)
            return False

        original_content: str = backup.get("original_content", "")
        if not original_content:
            logger.warning("Backup for fiber %s has no original content", fiber_id)
            return False

        # Restore content to the anchor neuron.
        anchor_id = fiber.anchor_neuron_id
        anchor_neuron = await self._storage.get_neuron(anchor_id)
        if anchor_neuron is None:
            logger.error("Anchor neuron %s missing for fiber %s", anchor_id, fiber_id)
            return False

        from dataclasses import replace as dc_replace

        restored_neuron = dc_replace(anchor_neuron, content=original_content)
        try:
            await self._storage.update_neuron(restored_neuron)
        except Exception:
            logger.error("Failed to restore neuron content for fiber %s", fiber_id, exc_info=True)
            return False

        # Reset fiber compression tier to 0 (FULL).
        updated_fiber = dc_replace(fiber, compression_tier=int(CompressionTier.FULL))
        try:
            await self._storage.update_fiber(updated_fiber)
        except Exception:
            logger.error("Failed to reset compression_tier for fiber %s", fiber_id, exc_info=True)
            return False

        # Remove the backup.
        try:
            await self._storage.delete_compression_backup(fiber_id)
        except Exception:
            logger.warning(
                "Failed to delete compression backup for fiber %s", fiber_id, exc_info=True
            )

        return True

    async def recover_fiber(self, fiber_id: str) -> bool:
        """Restore a fiber's content from neuron snapshots (Tier 3-4) or compression backup (Tier 1-2).

        For Tier 3-4 (destructive compression), restores each neuron from the
        ``neuron_snapshots`` table. Falls back to ``decompress_fiber()`` for
        Tier 1-2 (reversible backups).

        Args:
            fiber_id: ID of the fiber to recover.

        Returns:
            True if recovery succeeded, False otherwise.
        """
        fiber = await self._storage.get_fiber(fiber_id)
        if fiber is None:
            logger.warning("Fiber %s not found for recovery", fiber_id)
            return False

        current_tier = CompressionTier(fiber.compression_tier)

        # For Tier 3-4, try neuron snapshots first.
        if current_tier in (CompressionTier.TEMPLATE, CompressionTier.GRAPH_ONLY):
            neurons = await self._storage.get_neurons_batch(list(fiber.neuron_ids))
            restored_count = 0
            for neuron in neurons.values():
                snapshot: dict[str, Any] | None = await self._storage.get_neuron_snapshot(neuron.id)
                if snapshot is None:
                    continue
                original_content: str = snapshot.get("original_content", "")
                if not original_content:
                    continue
                from dataclasses import replace as dc_replace

                restored_neuron = dc_replace(neuron, content=original_content)
                try:
                    await self._storage.update_neuron(restored_neuron)
                    await self._storage.delete_neuron_snapshot(neuron.id)
                    restored_count += 1
                except Exception:
                    logger.error(
                        "Failed to restore neuron %s from snapshot", neuron.id, exc_info=True
                    )

            if restored_count > 0:
                from dataclasses import replace as dc_replace

                updated_fiber = dc_replace(fiber, compression_tier=int(CompressionTier.FULL))
                try:
                    await self._storage.update_fiber(updated_fiber)
                except Exception:
                    logger.error(
                        "Failed to reset compression_tier after recovery for fiber %s",
                        fiber_id,
                        exc_info=True,
                    )
                logger.info(
                    "Recovered fiber %s from neuron snapshots (%d neurons)",
                    fiber_id,
                    restored_count,
                )
                return True
            logger.warning(
                "No neuron snapshots found for fiber %s (tier %d)", fiber_id, current_tier
            )
            return False

        # For Tier 1-2, fall back to decompress_fiber().
        return await self.decompress_fiber(fiber_id)

    async def run(
        self,
        *,
        reference_time: datetime | None = None,
        dry_run: bool = False,
    ) -> CompressionReport:
        """Compress all eligible fibers in the current brain.

        A fiber is eligible when its target tier is higher than its current
        ``compression_tier`` value.  Fibers already at the correct tier are
        skipped.

        Args:
            reference_time: UTC reference time for age calculation (default: now).
            dry_run: If True, compute but do not apply changes.

        Returns:
            A CompressionReport with aggregate statistics.
        """
        import time

        reference_time = ensure_naive_utc(reference_time) if reference_time else utcnow()
        report = CompressionReport(started_at=reference_time, dry_run=dry_run)
        start = time.perf_counter()

        if not self._storage.current_brain_id:
            logger.warning("CompressionEngine.run() called with no brain context")
            report.duration_ms = (time.perf_counter() - start) * 1000
            return report

        fibers = await self._storage.get_fibers(limit=10000)

        for fiber in fibers:
            # Pinned (KB) fibers stay at tier 0 forever
            if fiber.pinned:
                report.fibers_skipped += 1
                continue

            # Verbatim fibers (structured data cells) must not be compressed
            if fiber.metadata.get("_verbatim"):
                report.fibers_skipped += 1
                continue

            # Arousal-based compression resistance: high-arousal memories
            # (production incidents, breakthroughs) resist compression
            arousal = fiber.metadata.get("_arousal", 0.0) if fiber.metadata else 0.0
            arousal_heat = float(arousal) * 0.3 if isinstance(arousal, (int, float)) else 0.0
            target_tier = self.determine_target_tier(
                fiber,
                reference_time,
                heat_score=arousal_heat,
            )

            if int(target_tier) <= fiber.compression_tier:
                report.fibers_skipped += 1
                continue

            try:
                result = await self.compress_fiber(fiber, target_tier, dry_run=dry_run)
            except Exception:
                logger.error("Compression failed for fiber %s", fiber.id, exc_info=True)
                report.fibers_skipped += 1
                continue

            report.results.append(result)

            if result.skipped:
                report.fibers_skipped += 1
            else:
                report.fibers_compressed += 1
                report.tokens_saved += result.tokens_saved
                if result.backup_created:
                    report.backups_created += 1

        report.duration_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "Compression run complete: %d compressed, %d skipped, %d tokens saved",
            report.fibers_compressed,
            report.fibers_skipped,
            report.tokens_saved,
        )
        return report
