"""Unified configuration for NeuralMemory across all tools.

This module provides a single configuration system that works across:
- CLI (nmem command)
- MCP server (Claude Code, Cursor, AntiGravity)
- REST API server
- Any future integrations

Configuration is stored in ~/.neuralmemory/config.toml
Brain data is stored in ~/.neuralmemory/brains/<name>.db (SQLite)
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import re
import shutil
import tomllib
from dataclasses import dataclass, field
from datetime import UTC
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from neural_memory.core.brain_mode import StorageAdapter, normalize_storage_adapter

if TYPE_CHECKING:
    from neural_memory.storage.base import NeuralStorage

logger = logging.getLogger(__name__)

# Valid brain name: alphanumeric, hyphens, underscores, dots (no path separators)
_BRAIN_NAME_PATTERN = re.compile(r"^[a-zA-Z0-9_\-\.]+$")

# Valid sync identifier: alphanumeric, hyphens, underscores, dots, @ (for emails)
_SYNC_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_\-\.@]*$")
_SYNC_ID_MAX_LEN = 128

# Valid TOML string value: alphanumeric, hyphens, underscores, dots, slashes, spaces
_TOML_SAFE_STRING = re.compile(r"^[a-zA-Z0-9_\-\./ ]*$")
_TOML_STR_MAX_LEN = 128
# http(s) URL with no quotes, backslashes, whitespace or control chars, so it is
# safe to embed in a TOML basic string without escaping.
_BASE_URL_PATTERN = re.compile(
    r"^https?://[A-Za-z0-9._~:/?#\[\]@!$&()*+,;=%-]{1,500}$", re.IGNORECASE
)

# Global brain: cross-project preferences/instructions stored here
GLOBAL_BRAIN_NAME = "_global"


def get_neuralmemory_dir() -> Path:
    """Get NeuralMemory data directory.

    Priority:
    1. NEURALMEMORY_DIR environment variable
    2. ~/.neuralmemory/
    """
    env_dir = os.environ.get("NEURALMEMORY_DIR")
    if env_dir:
        return Path(env_dir).resolve()
    return Path.home() / ".neuralmemory"


def get_default_brain() -> str:
    """Get default brain name.

    Priority:
    1. NEURALMEMORY_BRAIN environment variable (validated)
    2. "default"
    """
    name = os.environ.get("NEURALMEMORY_BRAIN", "default")
    if not _BRAIN_NAME_PATTERN.match(name):
        return "default"
    return name


@dataclass
class AutoConfig:
    """Auto-capture configuration for MCP server."""

    enabled: bool = True
    capture_decisions: bool = True
    capture_errors: bool = True
    capture_todos: bool = True
    capture_facts: bool = True
    capture_insights: bool = True
    capture_preferences: bool = True
    min_confidence: float = 0.7

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "capture_decisions": self.capture_decisions,
            "capture_errors": self.capture_errors,
            "capture_todos": self.capture_todos,
            "capture_facts": self.capture_facts,
            "capture_insights": self.capture_insights,
            "capture_preferences": self.capture_preferences,
            "min_confidence": self.min_confidence,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AutoConfig:
        return cls(
            enabled=data.get("enabled", True),
            capture_decisions=data.get("capture_decisions", True),
            capture_errors=data.get("capture_errors", True),
            capture_todos=data.get("capture_todos", True),
            capture_facts=data.get("capture_facts", True),
            capture_insights=data.get("capture_insights", True),
            capture_preferences=data.get("capture_preferences", True),
            min_confidence=data.get("min_confidence", 0.7),
        )


@dataclass(frozen=True)
class ProactiveConfig:
    """Proactive memory hints configuration.

    Controls auto-injection of primed memories into tool responses.
    When enabled, recall/recap/context responses include proactive_hints
    with related memories the agent didn't explicitly ask for.
    """

    enabled: bool = True
    max_hints: int = 3
    max_hint_chars: int = 500
    min_activation: float = 0.3
    skip_high_confidence: float = 0.9
    # Significance weighting (amygdala boost)
    significance_enabled: bool = True
    correction_boost: float = 2.0
    contradiction_boost: float = 2.5
    novelty_boost: float = 1.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "max_hints": self.max_hints,
            "max_hint_chars": self.max_hint_chars,
            "min_activation": self.min_activation,
            "skip_high_confidence": self.skip_high_confidence,
            "significance_enabled": self.significance_enabled,
            "correction_boost": self.correction_boost,
            "contradiction_boost": self.contradiction_boost,
            "novelty_boost": self.novelty_boost,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProactiveConfig:
        return cls(
            enabled=data.get("enabled", True),
            max_hints=data.get("max_hints", 3),
            max_hint_chars=data.get("max_hint_chars", 500),
            min_activation=data.get("min_activation", 0.3),
            skip_high_confidence=data.get("skip_high_confidence", 0.9),
            significance_enabled=data.get("significance_enabled", True),
            correction_boost=data.get("correction_boost", 2.0),
            contradiction_boost=data.get("contradiction_boost", 2.5),
            novelty_boost=data.get("novelty_boost", 1.5),
        )


@dataclass(frozen=True)
class EmbeddingSettings:
    """Settings for embedding-based cross-language recall."""

    enabled: bool = False
    provider: str = "sentence_transformer"
    model: str = "all-MiniLM-L6-v2"
    similarity_threshold: float = 0.7
    # Optional endpoint override for OpenAI-compatible servers (openai, openrouter)
    # and remote Ollama. Empty string keeps each provider's default endpoint.
    base_url: str = ""

    _VALID_PROVIDERS: ClassVar[tuple[str, ...]] = (
        "sentence_transformer",
        "openai",
        "openrouter",
        "gemini",
        "ollama",
        "auto",
        "",
    )

    def __post_init__(self) -> None:
        if self.provider not in self._VALID_PROVIDERS:
            import logging

            logging.getLogger(__name__).warning(
                "Invalid embedding provider %r, falling back to disabled. Valid: %s",
                self.provider,
                self._VALID_PROVIDERS,
            )
            object.__setattr__(self, "provider", "")
            object.__setattr__(self, "enabled", False)
        if self.base_url and not _BASE_URL_PATTERN.match(self.base_url):
            import logging

            logging.getLogger(__name__).warning(
                "Ignoring embedding base_url: must be a plain http:// or https:// URL"
            )
            object.__setattr__(self, "base_url", "")

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "provider": self.provider,
            "model": self.model,
            "similarity_threshold": self.similarity_threshold,
            "base_url": self.base_url,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EmbeddingSettings:
        return cls(
            enabled=bool(data.get("enabled", False)),
            provider=str(data.get("provider", "sentence_transformer")),
            model=str(data.get("model", "all-MiniLM-L6-v2")),
            similarity_threshold=float(data.get("similarity_threshold", 0.7)),
            base_url=str(data.get("base_url", "") or "").strip(),
        )


@dataclass
class BrainSettings:
    """Settings for brain behavior.

    Explicit fields are the historical 7 keys that have always been exposed via
    ``[brain]`` in ``config.toml``. ``extras`` captures any additional ``[brain]``
    keys (e.g. ``bm25_enabled``, ``high_signal_memory_boost``, ``creation_recency_boost``,
    ``goal_proximity_boost``, …) that map onto ``core.brain.BrainConfig`` fields added
    after this class was first defined.

    This pass-through lets new BrainConfig knobs become config-toml-controllable
    without growing a parallel field for each one (issue #168). Unknown keys are
    filtered against BrainConfig's field set at construction time, so typos in
    ``config.toml`` do not crash brain creation.
    """

    decay_rate: float = 0.1
    reinforcement_delta: float = 0.05
    activation_threshold: float = 0.3
    max_spread_hops: int = 4
    max_context_tokens: int = 1500
    freshness_weight: float = 0.15
    simhash_prefilter_threshold: int = 0  # 0=disabled, 1-64=Hamming distance cutoff
    extras: dict[str, Any] = field(default_factory=dict)

    _EXPLICIT_KEYS: ClassVar[frozenset[str]] = frozenset(
        {
            "decay_rate",
            "reinforcement_delta",
            "activation_threshold",
            "max_spread_hops",
            "max_context_tokens",
            "freshness_weight",
            "simhash_prefilter_threshold",
        }
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "decay_rate": self.decay_rate,
            "reinforcement_delta": self.reinforcement_delta,
            "activation_threshold": self.activation_threshold,
            "max_spread_hops": self.max_spread_hops,
            "max_context_tokens": self.max_context_tokens,
            "freshness_weight": self.freshness_weight,
            "simhash_prefilter_threshold": self.simhash_prefilter_threshold,
            **self.extras,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BrainSettings:
        extras = {k: v for k, v in data.items() if k not in cls._EXPLICIT_KEYS}
        return cls(
            decay_rate=data.get("decay_rate", 0.1),
            reinforcement_delta=data.get("reinforcement_delta", 0.05),
            activation_threshold=data.get("activation_threshold", 0.3),
            max_spread_hops=data.get("max_spread_hops", 4),
            max_context_tokens=data.get("max_context_tokens", 1500),
            freshness_weight=data.get("freshness_weight", 0.15),
            simhash_prefilter_threshold=int(data.get("simhash_prefilter_threshold", 0)),
            extras=extras,
        )

    def to_brain_config_kwargs(self, embedding: EmbeddingSettings | None = None) -> dict[str, Any]:
        """Build kwargs for ``core.brain.BrainConfig`` from this settings instance.

        Combines (1) the 7 explicit BrainSettings fields, (2) embedding-derived
        fields, and (3) any ``extras`` keys that match a real BrainConfig field
        name. Unknown extras are dropped so ``BrainConfig(**kwargs)`` is safe.
        """
        from neural_memory.core.brain import BrainConfig

        valid_fields = {f.name for f in dataclasses.fields(BrainConfig)}
        kwargs: dict[str, Any] = {
            "decay_rate": self.decay_rate,
            "reinforcement_delta": self.reinforcement_delta,
            "activation_threshold": self.activation_threshold,
            "max_spread_hops": self.max_spread_hops,
            "max_context_tokens": self.max_context_tokens,
            "freshness_weight": self.freshness_weight,
            "simhash_prefilter_threshold": self.simhash_prefilter_threshold,
        }
        if embedding is not None:
            kwargs.update(
                {
                    "embedding_enabled": embedding.enabled,
                    "embedding_provider": embedding.provider,
                    "embedding_model": embedding.model,
                    "embedding_similarity_threshold": embedding.similarity_threshold,
                    "embedding_base_url": embedding.base_url,
                }
            )
        for k, v in self.extras.items():
            if k in valid_fields and k not in kwargs:
                kwargs[k] = v
        return kwargs

    def runtime_overrides(self) -> dict[str, Any]:
        """Return only the ``extras`` keys that match real BrainConfig fields.

        Used by storage init to layer ``config.toml [brain]`` over previously-stored
        brain config on upgrade (issue #168). Explicit 7 fields are excluded because
        legacy brains may have had them customized; only the newer ``extras`` keys
        treat ``config.toml`` as the source of truth.
        """
        from neural_memory.core.brain import BrainConfig

        valid_fields = {f.name for f in dataclasses.fields(BrainConfig)}
        return {k: v for k, v in self.extras.items() if k in valid_fields}


@dataclass
class EternalConfig:
    """Eternal context auto-save configuration."""

    enabled: bool = True
    notifications: bool = True
    snapshot_retention_days: int = 7
    auto_save_interval: int = 15
    context_warning_threshold: float = 0.8
    max_context_tokens: int = 128_000

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "notifications": self.notifications,
            "snapshot_retention_days": self.snapshot_retention_days,
            "auto_save_interval": self.auto_save_interval,
            "context_warning_threshold": self.context_warning_threshold,
            "max_context_tokens": self.max_context_tokens,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EternalConfig:
        return cls(
            enabled=data.get("enabled", True),
            notifications=data.get("notifications", True),
            snapshot_retention_days=data.get("snapshot_retention_days", 7),
            auto_save_interval=data.get("auto_save_interval", 15),
            context_warning_threshold=data.get("context_warning_threshold", 0.8),
            max_context_tokens=data.get("max_context_tokens", 128_000),
        )


@dataclass(frozen=True)
class WriteGateConfig:
    """Write-gate configuration for memory quality enforcement.

    When enabled, memories that fail quality checks are rejected before storage.
    This prevents low-quality content from degrading brain purity.

    Addresses GitHub Issue #95: write-gate to improve brain purity.
    """

    enabled: bool = False  # opt-in, backward compat
    min_length: int = 30  # reject content shorter than this
    min_quality_score: int = 3  # reject score below this (0-10 scale)
    auto_capture_min_score: int = 5  # stricter threshold for passive captures
    max_content_length: int = 2000  # reject wall-of-text above this
    reject_generic_filler: bool = True  # reject "done", "ok", "completed" etc.
    # Write-time admission: weak content becomes ephemeral instead of permanent.
    # off = no assessment, advise = report only, enforce = set ephemeral=true.
    admission_mode: str = "enforce"
    admission_min_score: float = 0.35

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "min_length": self.min_length,
            "min_quality_score": self.min_quality_score,
            "auto_capture_min_score": self.auto_capture_min_score,
            "max_content_length": self.max_content_length,
            "reject_generic_filler": self.reject_generic_filler,
            "admission_mode": self.admission_mode,
            "admission_min_score": self.admission_min_score,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WriteGateConfig:
        raw_mode = str(data.get("admission_mode", "enforce")).lower().strip()
        mode = raw_mode if raw_mode in ("off", "advise", "enforce") else "advise"
        raw_min = data.get("admission_min_score", 0.35)
        try:
            min_score = max(0.0, min(1.0, float(raw_min)))
        except (TypeError, ValueError):
            min_score = 0.35
        return cls(
            enabled=bool(data.get("enabled", False)),
            min_length=int(data.get("min_length", 30)),
            min_quality_score=int(data.get("min_quality_score", 3)),
            auto_capture_min_score=int(data.get("auto_capture_min_score", 5)),
            max_content_length=int(data.get("max_content_length", 2000)),
            reject_generic_filler=bool(data.get("reject_generic_filler", True)),
            admission_mode=mode,
            admission_min_score=min_score,
        )


@dataclass(frozen=True)
class MaintenanceConfig:
    """Proactive brain maintenance configuration.

    Controls the health pulse system that piggybacks on remember/recall
    operations to detect brain degradation and surface maintenance hints.
    """

    enabled: bool = True
    check_interval: int = 25
    fiber_warn_threshold: int = 500
    neuron_warn_threshold: int = 2000
    synapse_warn_threshold: int = 5000
    orphan_ratio_threshold: float = 0.25
    expired_memory_warn_threshold: int = 10
    stale_fiber_ratio_threshold: float = 0.3
    stale_fiber_days: int = 90
    consolidation_ratio_threshold: float = 0.1
    auto_consolidate: bool = True
    auto_consolidate_strategies: tuple[str, ...] = ("prune", "merge", "mature", "infer")
    consolidate_cooldown_minutes: int = 30
    dream_cooldown_hours: int = 24
    expiry_cleanup_enabled: bool = True
    expiry_cleanup_interval_hours: int = 12
    expiry_cleanup_max_per_run: int = 100
    # Event-driven micro-GC (opt-in, runs on op counter)
    micro_gc_enabled: bool = False
    micro_gc_op_threshold: int = 100
    micro_gc_apply_cap: int = 10
    scheduled_consolidation_enabled: bool = True
    scheduled_consolidation_interval_hours: int = 24
    scheduled_consolidation_strategies: tuple[str, ...] = ("prune", "merge", "enrich")
    version_check_enabled: bool = True
    version_check_interval_hours: int = 24
    # Lifecycle engine configuration
    lifecycle_enabled: bool = True
    lifecycle_heat_threshold: float = 0.5
    lifecycle_recency_active_days: float = 3.0
    # Auto-decay in serve daemon
    decay_enabled: bool = True
    decay_interval_hours: int = 12
    # Scheduled re-index
    reindex_enabled: bool = False
    reindex_paths: tuple[str, ...] = ()
    reindex_interval_hours: int = 168  # weekly
    reindex_extensions: tuple[str, ...] = (
        ".md",
        ".txt",
        ".py",
        ".js",
        ".ts",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".rst",
        ".html",
        ".css",
    )
    # Notifications (webhook + health alerts)
    notifications_enabled: bool = False
    notifications_webhook_url: str = ""
    notifications_health_threshold: str = "D"  # alert at D or F
    notifications_daily_summary: bool = False
    notifications_zero_activity_alert: bool = True
    # Durable enrichment outbox worker (Phase 5)
    enrichment_worker_enabled: bool = True
    enrichment_interval_seconds: int = 2  # poll interval when enabled
    # Incremental consolidation (Phase 6)
    # Incremental is safe once SQL mixins feed change_log on local writes.
    consolidation_mode: str = "incremental"  # incremental | full
    consolidation_max_changes: int = 5000
    consolidation_max_candidates: int = 10000
    consolidation_bootstrap_full: bool = True  # first run full-bootstrap when no checkpoints

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "check_interval": self.check_interval,
            "fiber_warn_threshold": self.fiber_warn_threshold,
            "neuron_warn_threshold": self.neuron_warn_threshold,
            "synapse_warn_threshold": self.synapse_warn_threshold,
            "orphan_ratio_threshold": self.orphan_ratio_threshold,
            "expired_memory_warn_threshold": self.expired_memory_warn_threshold,
            "stale_fiber_ratio_threshold": self.stale_fiber_ratio_threshold,
            "stale_fiber_days": self.stale_fiber_days,
            "consolidation_ratio_threshold": self.consolidation_ratio_threshold,
            "auto_consolidate": self.auto_consolidate,
            "auto_consolidate_strategies": list(self.auto_consolidate_strategies),
            "consolidate_cooldown_minutes": self.consolidate_cooldown_minutes,
            "dream_cooldown_hours": self.dream_cooldown_hours,
            "expiry_cleanup_enabled": self.expiry_cleanup_enabled,
            "expiry_cleanup_interval_hours": self.expiry_cleanup_interval_hours,
            "expiry_cleanup_max_per_run": self.expiry_cleanup_max_per_run,
            "micro_gc_enabled": self.micro_gc_enabled,
            "micro_gc_op_threshold": self.micro_gc_op_threshold,
            "micro_gc_apply_cap": self.micro_gc_apply_cap,
            "scheduled_consolidation_enabled": self.scheduled_consolidation_enabled,
            "scheduled_consolidation_interval_hours": self.scheduled_consolidation_interval_hours,
            "scheduled_consolidation_strategies": list(self.scheduled_consolidation_strategies),
            "version_check_enabled": self.version_check_enabled,
            "version_check_interval_hours": self.version_check_interval_hours,
            "lifecycle_enabled": self.lifecycle_enabled,
            "lifecycle_heat_threshold": self.lifecycle_heat_threshold,
            "lifecycle_recency_active_days": self.lifecycle_recency_active_days,
            "decay_enabled": self.decay_enabled,
            "decay_interval_hours": self.decay_interval_hours,
            "reindex_enabled": self.reindex_enabled,
            "reindex_paths": list(self.reindex_paths),
            "reindex_interval_hours": self.reindex_interval_hours,
            "reindex_extensions": list(self.reindex_extensions),
            "notifications_enabled": self.notifications_enabled,
            "notifications_webhook_url": self.notifications_webhook_url,
            "notifications_health_threshold": self.notifications_health_threshold,
            "notifications_daily_summary": self.notifications_daily_summary,
            "notifications_zero_activity_alert": self.notifications_zero_activity_alert,
            "enrichment_worker_enabled": self.enrichment_worker_enabled,
            "enrichment_interval_seconds": self.enrichment_interval_seconds,
            "consolidation_mode": self.consolidation_mode,
            "consolidation_max_changes": self.consolidation_max_changes,
            "consolidation_max_candidates": self.consolidation_max_candidates,
            "consolidation_bootstrap_full": self.consolidation_bootstrap_full,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MaintenanceConfig:
        strategies = data.get("auto_consolidate_strategies", ("prune", "merge", "mature", "infer"))
        if isinstance(strategies, list):
            strategies = tuple(strategies)
        sched_strategies = data.get(
            "scheduled_consolidation_strategies", ("prune", "merge", "enrich")
        )
        if isinstance(sched_strategies, list):
            sched_strategies = tuple(sched_strategies)
        return cls(
            enabled=data.get("enabled", True),
            check_interval=data.get("check_interval", 25),
            fiber_warn_threshold=data.get("fiber_warn_threshold", 500),
            neuron_warn_threshold=data.get("neuron_warn_threshold", 2000),
            synapse_warn_threshold=data.get("synapse_warn_threshold", 5000),
            orphan_ratio_threshold=data.get("orphan_ratio_threshold", 0.25),
            expired_memory_warn_threshold=data.get("expired_memory_warn_threshold", 10),
            stale_fiber_ratio_threshold=data.get("stale_fiber_ratio_threshold", 0.3),
            stale_fiber_days=data.get("stale_fiber_days", 90),
            consolidation_ratio_threshold=data.get("consolidation_ratio_threshold", 0.1),
            auto_consolidate=data.get("auto_consolidate", True),
            auto_consolidate_strategies=strategies,
            consolidate_cooldown_minutes=data.get("consolidate_cooldown_minutes", 30),
            dream_cooldown_hours=data.get("dream_cooldown_hours", 24),
            expiry_cleanup_enabled=data.get("expiry_cleanup_enabled", True),
            expiry_cleanup_interval_hours=data.get("expiry_cleanup_interval_hours", 12),
            expiry_cleanup_max_per_run=data.get("expiry_cleanup_max_per_run", 100),
            micro_gc_enabled=data.get("micro_gc_enabled", False),
            micro_gc_op_threshold=data.get("micro_gc_op_threshold", 100),
            micro_gc_apply_cap=data.get("micro_gc_apply_cap", 10),
            scheduled_consolidation_enabled=data.get("scheduled_consolidation_enabled", True),
            scheduled_consolidation_interval_hours=data.get(
                "scheduled_consolidation_interval_hours", 24
            ),
            scheduled_consolidation_strategies=sched_strategies,
            version_check_enabled=data.get("version_check_enabled", True),
            version_check_interval_hours=data.get("version_check_interval_hours", 24),
            lifecycle_enabled=data.get("lifecycle_enabled", True),
            lifecycle_heat_threshold=data.get("lifecycle_heat_threshold", 0.5),
            lifecycle_recency_active_days=data.get("lifecycle_recency_active_days", 3.0),
            decay_enabled=data.get("decay_enabled", True),
            decay_interval_hours=data.get("decay_interval_hours", 12),
            reindex_enabled=data.get("reindex_enabled", False),
            reindex_paths=tuple(data.get("reindex_paths", ())),
            reindex_interval_hours=data.get("reindex_interval_hours", 168),
            reindex_extensions=tuple(
                data.get(
                    "reindex_extensions",
                    (
                        ".md",
                        ".txt",
                        ".py",
                        ".js",
                        ".ts",
                        ".json",
                        ".yaml",
                        ".yml",
                        ".toml",
                        ".rst",
                        ".html",
                        ".css",
                    ),
                )
            ),
            notifications_enabled=data.get("notifications_enabled", False),
            notifications_webhook_url=data.get("notifications_webhook_url", ""),
            notifications_health_threshold=data.get("notifications_health_threshold", "D"),
            notifications_daily_summary=data.get("notifications_daily_summary", False),
            notifications_zero_activity_alert=data.get("notifications_zero_activity_alert", True),
            enrichment_worker_enabled=data.get("enrichment_worker_enabled", True),
            enrichment_interval_seconds=int(data.get("enrichment_interval_seconds", 2)),
            consolidation_mode=str(data.get("consolidation_mode", "incremental")),
            consolidation_max_changes=int(data.get("consolidation_max_changes", 5000)),
            consolidation_max_candidates=int(data.get("consolidation_max_candidates", 10000)),
            consolidation_bootstrap_full=bool(data.get("consolidation_bootstrap_full", True)),
        )


_VALID_TOOL_TIERS = frozenset({"minimal", "standard", "full"})
_VALID_PARAMETERS_ALIAS = frozenset({"auto", "always", "never"})


@dataclass(frozen=True)
class ToolTierConfig:
    """MCP tool tier configuration.

    Controls which tools are exposed via tools/list to reduce token overhead.
    Hidden tools remain callable via dispatch — only schema exposure changes.

    Fresh installs / new UnifiedConfig() default to **standard** (10 tools).
    Existing configs that omit ``[tool_tier]`` or the ``tier`` key load as
    **full** for backward compatibility (Phase 7 REQ-31).

    ``parameters_alias`` controls the ``parameters`` copy of ``inputSchema``
    emitted for OpenAI-compatible bridges. JSON has no references, so the
    copy duplicates every schema on the wire:

    - ``auto`` (default): on for Streamable HTTP, off for stdio.
    - ``always``: keep it on every transport (pre-5.0 behaviour).
    - ``never``: MCP-native only; smallest ``tools/list`` payload.
    """

    tier: str = "standard"
    parameters_alias: str = "auto"

    def to_dict(self) -> dict[str, Any]:
        return {"tier": self.tier, "parameters_alias": self.parameters_alias}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolTierConfig:
        alias = str(data.get("parameters_alias", "auto")).lower().strip()
        if alias not in _VALID_PARAMETERS_ALIAS:
            alias = "auto"
        # Missing key on disk → preserve full discovery for existing installs
        if not data or "tier" not in data:
            return cls(tier="full", parameters_alias=alias)
        raw = str(data.get("tier", "standard")).lower().strip()
        if raw not in _VALID_TOOL_TIERS:
            # Unknown tier: safe fallback to full (max surface, warn via caller)
            raw = "full"
        return cls(tier=raw, parameters_alias=alias)


@dataclass(frozen=True)
class ConflictConfig:
    """Auto-conflict resolution configuration.

    Controls whether trivial conflicts are automatically resolved
    instead of requiring manual intervention.
    """

    auto_resolve_trivial: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "auto_resolve_trivial": self.auto_resolve_trivial,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConflictConfig:
        return cls(
            auto_resolve_trivial=data.get("auto_resolve_trivial", True),
        )


@dataclass(frozen=True)
class SafetyConfig:
    """Safety and auto-redaction configuration.

    Controls automatic redaction of high-severity sensitive content
    instead of blocking the entire operation.
    """

    auto_redact_min_severity: int = 3  # Auto-redact severity 3+ by default
    # Mask secrets in MCP tool output / session-start injection (read paths).
    redact_output: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "auto_redact_min_severity": self.auto_redact_min_severity,
            "redact_output": self.redact_output,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SafetyConfig:
        severity = data.get("auto_redact_min_severity", 3)
        try:
            severity = max(1, min(int(severity), 3))
        except (ValueError, TypeError):
            severity = 3
        return cls(
            auto_redact_min_severity=severity,
            redact_output=bool(data.get("redact_output", True)),
        )


@dataclass(frozen=True)
class EncryptionConfig:
    """Encryption configuration for sensitive memory content.

    When enabled, neuron content detected as sensitive (or explicitly flagged)
    is encrypted using Fernet symmetric encryption with per-brain keys.
    """

    enabled: bool = True
    auto_encrypt_sensitive: bool = True
    keys_dir: str = ""  # empty = use {data_dir}/keys/

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "auto_encrypt_sensitive": self.auto_encrypt_sensitive,
            "keys_dir": self.keys_dir,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EncryptionConfig:
        keys_dir = str(data.get("keys_dir", ""))[:256]
        return cls(
            enabled=bool(data.get("enabled", True)),
            auto_encrypt_sensitive=bool(data.get("auto_encrypt_sensitive", True)),
            keys_dir=keys_dir,
        )


@dataclass(frozen=True)
class SyncConfig:
    """Multi-device sync configuration."""

    enabled: bool = False
    hub_url: str = ""
    api_key: str = ""
    auto_sync: bool = False
    sync_interval_seconds: int = 300
    conflict_strategy: str = "prefer_recent"

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "hub_url": self.hub_url,
            "api_key": self.api_key,
            "auto_sync": self.auto_sync,
            "sync_interval_seconds": self.sync_interval_seconds,
            "conflict_strategy": self.conflict_strategy,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SyncConfig:
        strategy = str(data.get("conflict_strategy", "prefer_recent"))
        valid_strategies = {"prefer_recent", "prefer_local", "prefer_remote", "prefer_stronger"}
        if strategy not in valid_strategies:
            strategy = "prefer_recent"
        try:
            interval = max(10, min(int(data.get("sync_interval_seconds", 300)), 86400))
        except (ValueError, TypeError):
            interval = 300
        hub_url = str(data.get("hub_url", ""))
        # Sanitize hub_url - only allow http/https URLs
        if hub_url and not hub_url.startswith(("http://", "https://")):
            hub_url = ""
        # Truncate URL to reasonable length
        hub_url = hub_url[:256]
        api_key = str(data.get("api_key", ""))
        # Validate api_key format: must start with nmk_ or be empty
        if api_key and not api_key.startswith("nmk_"):
            api_key = ""
        return cls(
            enabled=bool(data.get("enabled", False)),
            hub_url=hub_url,
            api_key=api_key,
            auto_sync=bool(data.get("auto_sync", False)),
            sync_interval_seconds=interval,
            conflict_strategy=strategy,
        )


@dataclass(frozen=True)
class DedupSettings:
    """LLM-powered deduplication settings.

    Controls the 3-tier dedup pipeline: SimHash -> Embedding -> LLM.
    All off by default to preserve zero-LLM core.
    """

    enabled: bool = False
    simhash_threshold: int = 7  # tighter: ~89% similarity (was 10 / ~85%)
    embedding_threshold: float = 0.85
    embedding_ambiguous_low: float = 0.75
    llm_enabled: bool = False
    llm_provider: str = "none"
    llm_model: str = ""
    llm_max_pairs_per_encode: int = 3
    merge_strategy: str = "keep_newer"
    max_candidates: int = 30  # wider search (was 10)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "simhash_threshold": self.simhash_threshold,
            "embedding_threshold": self.embedding_threshold,
            "embedding_ambiguous_low": self.embedding_ambiguous_low,
            "llm_enabled": self.llm_enabled,
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "llm_max_pairs_per_encode": self.llm_max_pairs_per_encode,
            "merge_strategy": self.merge_strategy,
            "max_candidates": self.max_candidates,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DedupSettings:
        return cls(
            enabled=bool(data.get("enabled", False)),
            simhash_threshold=int(data.get("simhash_threshold", 7)),
            embedding_threshold=float(data.get("embedding_threshold", 0.85)),
            embedding_ambiguous_low=float(data.get("embedding_ambiguous_low", 0.75)),
            llm_enabled=bool(data.get("llm_enabled", False)),
            llm_provider=str(data.get("llm_provider", "none")),
            llm_model=str(data.get("llm_model", "")),
            llm_max_pairs_per_encode=int(data.get("llm_max_pairs_per_encode", 3)),
            merge_strategy=str(data.get("merge_strategy", "keep_newer")),
            max_candidates=int(data.get("max_candidates", 30)),
        )


@dataclass(frozen=True)
class Mem0SyncConfig:
    """Auto-sync configuration for Mem0 integration.

    When enabled, the MCP server auto-detects Mem0 (via MEM0_API_KEY env var
    or self_hosted flag) and syncs memories in background on startup.
    """

    enabled: bool = True
    self_hosted: bool = False
    user_id: str = ""
    agent_id: str = ""
    cooldown_minutes: int = 60
    sync_on_startup: bool = True
    limit: int | None = None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "enabled": self.enabled,
            "self_hosted": self.self_hosted,
            "user_id": self.user_id,
            "agent_id": self.agent_id,
            "cooldown_minutes": self.cooldown_minutes,
            "sync_on_startup": self.sync_on_startup,
        }
        if self.limit is not None:
            result["limit"] = self.limit
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Mem0SyncConfig:
        user_id = _sanitize_sync_id(data.get("user_id", ""))
        agent_id = _sanitize_sync_id(data.get("agent_id", ""))
        try:
            cooldown = max(1, min(int(data.get("cooldown_minutes", 60)), 1440))
        except (ValueError, TypeError):
            cooldown = 60
        raw_limit = data.get("limit")
        try:
            limit = max(1, min(int(raw_limit), 100_000)) if raw_limit is not None else None
        except (ValueError, TypeError):
            limit = None
        return cls(
            enabled=bool(data.get("enabled", True)),
            self_hosted=bool(data.get("self_hosted", False)),
            user_id=user_id,
            agent_id=agent_id,
            cooldown_minutes=cooldown,
            sync_on_startup=bool(data.get("sync_on_startup", True)),
            limit=limit,
        )


def _sanitize_toml_str(value: str) -> str:
    """Sanitize a string value for safe TOML serialization.

    Prevents TOML injection by stripping control chars and quotes.
    Returns empty string if value contains unsafe characters.
    """
    if not isinstance(value, str):
        return ""
    cleaned = value.strip()[:_TOML_STR_MAX_LEN]
    if not _TOML_SAFE_STRING.match(cleaned):
        return ""
    return cleaned


def _toml_literal(value: Any) -> str | None:
    """Serialize a validated scalar/list value for TOML. Returns None if unsupported."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):  # NaN/Inf
            return None
        return repr(value)
    if isinstance(value, str):
        safe = _sanitize_toml_str(value)
        return f'"{safe}"' if safe or value == "" else None
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            lit = _toml_literal(item)
            if lit is None:
                return None
            parts.append(lit)
        return f"[{', '.join(parts)}]"
    return None


def _embedding_base_url_lines(base_url: str) -> list[str]:
    """TOML lines for ``[embedding] base_url`` (commented hint when unset)."""
    if not base_url or not _BASE_URL_PATTERN.match(base_url):
        return ['# base_url = ""  # OpenAI-compatible / Ollama endpoint override']
    return [f'base_url = "{base_url}"']


_ISO_DATETIME_PATTERN = re.compile(r"^[0-9T:\-\+Z\. ]*$")


def _sanitize_iso_datetime(value: str) -> str:
    """Sanitize an ISO datetime string for TOML. Returns empty on invalid."""
    if not isinstance(value, str):
        return ""
    cleaned = value.strip()[:64]
    if not _ISO_DATETIME_PATTERN.match(cleaned):
        return ""
    return cleaned


def _sanitize_sync_id(value: str) -> str:
    """Sanitize a sync identifier (user_id, agent_id).

    Strips whitespace, truncates to max length, and validates against
    allowed characters to prevent TOML injection and log injection.
    Returns empty string if invalid.
    """
    if not isinstance(value, str):
        return ""
    cleaned = value.strip()[:_SYNC_ID_MAX_LEN]
    if not _SYNC_ID_PATTERN.match(cleaned):
        return ""
    return cleaned


_VALID_STORAGE_BACKENDS = {"sqlite", "postgres", "infinitydb"}


def _validate_storage_backend(value: str) -> str:
    """Validate and return storage backend, defaulting to sqlite."""
    if value in _VALID_STORAGE_BACKENDS:
        return value
    logger.warning("Unknown storage_backend '%s', falling back to 'sqlite'", value)
    return "sqlite"


@dataclass(frozen=True)
class PostgresConfig:
    """PostgreSQL + pgvector storage backend configuration."""

    host: str = "localhost"
    port: int = 5432
    database: str = "neuralmemory"
    user: str = "postgres"
    password: str = ""
    embedding_dim: int = 384

    def to_dict(self) -> dict[str, Any]:
        return {
            "host": self.host,
            "port": self.port,
            "database": self.database,
            "user": self.user,
            "password": "***" if self.password else "",
            "embedding_dim": self.embedding_dim,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PostgresConfig:
        host = str(os.environ.get("NEURAL_MEMORY_POSTGRES_HOST") or data.get("host", "localhost"))[
            :256
        ]
        try:
            port_raw = os.environ.get("NEURAL_MEMORY_POSTGRES_PORT") or data.get("port", 5432)
            port = max(1, min(int(port_raw), 65535))
        except (ValueError, TypeError):
            port = 5432
        database = str(
            os.environ.get("NEURAL_MEMORY_POSTGRES_DATABASE")
            or data.get("database", "neuralmemory")
        )[:128]
        user = str(os.environ.get("NEURAL_MEMORY_POSTGRES_USER") or data.get("user", "postgres"))[
            :128
        ]
        password_env = os.environ.get("NEURAL_MEMORY_POSTGRES_PASSWORD")
        password_file = data.get("password", "")
        if not password_env and password_file:
            logger.warning(
                "PostgreSQL password read from config.toml — prefer NEURAL_MEMORY_POSTGRES_PASSWORD env var"
            )
        password = str(password_env or password_file)[:256]
        try:
            embedding_dim = max(1, int(data.get("embedding_dim", 384)))
        except (ValueError, TypeError):
            embedding_dim = 384
        return cls(
            host=host,
            port=port,
            database=database,
            user=user,
            password=password,
            embedding_dim=embedding_dim,
        )


@dataclass(frozen=True)
class ToolMemoryConfig:
    """Tool memory auto-capture configuration.

    When enabled, a PostToolUse Claude Code hook captures lightweight
    metadata about every MCP tool call into a JSONL buffer. A deferred
    processing step (during consolidation) promotes patterns to neurons
    and synapses (EFFECTIVE_FOR, USED_WITH).
    """

    enabled: bool = True
    min_duration_ms: int = 0  # Ignore tool calls faster than this
    blacklist: tuple[str, ...] = ()  # Tool name prefixes to skip
    cooccurrence_window_s: int = 60  # Seconds for USED_WITH detection
    min_frequency: int = 3  # Min calls before creating a tool neuron
    max_buffer_lines: int = 10000  # Truncate JSONL buffer beyond this
    process_batch_size: int = 200  # Max events per processing cycle

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "min_duration_ms": self.min_duration_ms,
            "blacklist": list(self.blacklist),
            "cooccurrence_window_s": self.cooccurrence_window_s,
            "min_frequency": self.min_frequency,
            "max_buffer_lines": self.max_buffer_lines,
            "process_batch_size": self.process_batch_size,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolMemoryConfig:
        blacklist_raw = data.get("blacklist", [])
        if isinstance(blacklist_raw, (list, tuple)):
            blacklist = tuple(str(b)[:128] for b in blacklist_raw[:50])
        else:
            blacklist = ()
        try:
            min_dur = max(0, min(int(data.get("min_duration_ms", 0)), 60_000))
        except (ValueError, TypeError):
            min_dur = 0
        try:
            window = max(1, min(int(data.get("cooccurrence_window_s", 60)), 3600))
        except (ValueError, TypeError):
            window = 60
        try:
            min_freq = max(1, min(int(data.get("min_frequency", 3)), 100))
        except (ValueError, TypeError):
            min_freq = 3
        try:
            max_buf = max(100, min(int(data.get("max_buffer_lines", 10000)), 1_000_000))
        except (ValueError, TypeError):
            max_buf = 10000
        try:
            batch = max(10, min(int(data.get("process_batch_size", 200)), 10000))
        except (ValueError, TypeError):
            batch = 200
        return cls(
            enabled=bool(data.get("enabled", False)),
            min_duration_ms=min_dur,
            blacklist=blacklist,
            cooccurrence_window_s=window,
            min_frequency=min_freq,
            max_buffer_lines=max_buf,
            process_batch_size=batch,
        )


@dataclass(frozen=True)
class TelegramConfig:
    """Telegram backup integration configuration.

    Bot token is read from NMEM_TELEGRAM_BOT_TOKEN env var (never in config file).
    Chat IDs are stored in config.toml [telegram] section.
    """

    enabled: bool = False
    chat_ids: tuple[str, ...] = ()
    max_file_size_mb: int = 50
    backup_on_consolidation: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "chat_ids": list(self.chat_ids),
            "max_file_size_mb": self.max_file_size_mb,
            "backup_on_consolidation": self.backup_on_consolidation,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TelegramConfig:
        raw_ids = data.get("chat_ids", [])
        if isinstance(raw_ids, (list, tuple)):
            chat_ids = tuple(str(cid).strip() for cid in raw_ids if str(cid).strip())
        else:
            chat_ids = ()
        try:
            max_size = max(1, min(int(data.get("max_file_size_mb", 50)), 2000))
        except (ValueError, TypeError):
            max_size = 50
        return cls(
            enabled=bool(data.get("enabled", False)),
            chat_ids=chat_ids,
            max_file_size_mb=max_size,
            backup_on_consolidation=bool(data.get("backup_on_consolidation", False)),
        )


@dataclass
class BudgetRetrievalConfig:
    """Token budget configuration for retrieval context allocation.

    Controls how budget-aware retrieval allocates the context window
    across candidate fibers using value-per-token ranking.
    """

    enabled: bool = True
    default_tokens: int = 4000
    system_overhead: int = 50
    per_fiber_overhead: int = 15

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "default_tokens": self.default_tokens,
            "system_overhead": self.system_overhead,
            "per_fiber_overhead": self.per_fiber_overhead,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BudgetRetrievalConfig:
        try:
            default_tokens = max(50, min(int(data.get("default_tokens", 4000)), 100_000))
        except (ValueError, TypeError):
            default_tokens = 4000
        try:
            system_overhead = max(0, min(int(data.get("system_overhead", 50)), 500))
        except (ValueError, TypeError):
            system_overhead = 50
        try:
            per_fiber_overhead = max(0, min(int(data.get("per_fiber_overhead", 15)), 200))
        except (ValueError, TypeError):
            per_fiber_overhead = 15
        return cls(
            enabled=bool(data.get("enabled", True)),
            default_tokens=default_tokens,
            system_overhead=system_overhead,
            per_fiber_overhead=per_fiber_overhead,
        )


@dataclass
class ResponseConfig:
    """MCP response compaction settings.

    Controls how verbose MCP tool responses are. Compact mode strips
    metadata hints, truncates lists, and shortens content previews
    to reduce token waste in agent context windows.
    """

    # Enable compact mode globally (agents can also set per-call via compact=true)
    compact_mode: bool = False

    # Max items in list fields before truncation (compact mode only)
    max_list_items: int = 10

    # Strip DX hint fields (maintenance_hint, update_hint, onboarding, etc.)
    strip_hints: bool = True

    # Max chars for content preview in list responses
    content_preview_length: int = 120

    # Auto-compact threshold: if any list in response has more items than this,
    # compact mode is applied automatically (0 = disabled)
    auto_compact_threshold: int = 20

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResponseConfig:
        """Create from TOML dict."""
        return cls(
            compact_mode=bool(data.get("compact_mode", False)),
            max_list_items=int(data.get("max_list_items", 10)),
            strip_hints=bool(data.get("strip_hints", True)),
            content_preview_length=int(data.get("content_preview_length", 120)),
            auto_compact_threshold=int(data.get("auto_compact_threshold", 20)),
        )


_VALID_TIERS = frozenset({"free", "pro", "team"})


@dataclass(frozen=True)
class LicenseConfig:
    """License tier information — set via nmem_sync_config(action='activate')."""

    tier: str = "free"  # "free" | "pro" | "team"
    activated_at: str = ""
    expires_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "activated_at": self.activated_at,
            "expires_at": self.expires_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LicenseConfig:
        tier = str(data.get("tier", "free")).lower()
        if tier not in _VALID_TIERS:
            tier = "free"
        return cls(
            tier=tier,
            activated_at=_sanitize_iso_datetime(str(data.get("activated_at", ""))),
            expires_at=_sanitize_iso_datetime(str(data.get("expires_at", ""))),
        )


@dataclass(frozen=True)
class RerankerConfig:
    """Settings for optional cross-encoder reranking after spreading activation."""

    enabled: bool = False
    model_name: str = "BAAI/bge-reranker-v2-m3"
    overfetch_multiplier: int = 3
    blend_weight: float = 0.7  # Reranker weight (SA gets 1 - this)
    min_score: float = 0.15
    max_candidates: int = 30  # Safety cap on overfetch

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "model_name": self.model_name,
            "overfetch_multiplier": self.overfetch_multiplier,
            "blend_weight": self.blend_weight,
            "min_score": self.min_score,
            "max_candidates": self.max_candidates,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RerankerConfig:
        return cls(
            enabled=bool(data.get("enabled", False)),
            model_name=str(data.get("model_name", "BAAI/bge-reranker-v2-m3")),
            overfetch_multiplier=int(data.get("overfetch_multiplier", 3)),
            blend_weight=float(data.get("blend_weight", 0.7)),
            min_score=float(data.get("min_score", 0.15)),
            max_candidates=int(data.get("max_candidates", 30)),
        )


@dataclass(frozen=True)
class TierConfig:
    """Auto-tier promotion/demotion configuration (Pro feature).

    Controls automatic movement of memories between HOT/WARM/COLD tiers
    based on access patterns. Free users keep manual tiers only.
    """

    auto_enabled: bool = False  # Pro only — free users keep manual tiers
    promote_threshold: int = 5  # access_frequency >= N → WARM→HOT
    demote_inactive_days: int = 30  # no access in N days → HOT→WARM
    cold_archive_days: int = 90  # no access in N days → WARM→COLD
    max_hot_memories: int = 100  # cap HOT tier size

    def __post_init__(self) -> None:
        if self.promote_threshold < 1:
            object.__setattr__(self, "promote_threshold", 1)
        if self.demote_inactive_days < 1:
            object.__setattr__(self, "demote_inactive_days", 1)
        if self.cold_archive_days < 1:
            object.__setattr__(self, "cold_archive_days", 1)
        if self.max_hot_memories < 1:
            object.__setattr__(self, "max_hot_memories", 1)
        # Invariant: cold_archive_days must be >= demote_inactive_days
        if self.cold_archive_days < self.demote_inactive_days:
            object.__setattr__(self, "cold_archive_days", self.demote_inactive_days)

    def to_dict(self) -> dict[str, Any]:
        return {
            "auto_enabled": self.auto_enabled,
            "promote_threshold": self.promote_threshold,
            "demote_inactive_days": self.demote_inactive_days,
            "cold_archive_days": self.cold_archive_days,
            "max_hot_memories": self.max_hot_memories,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TierConfig:
        return cls(
            auto_enabled=bool(data.get("auto_enabled", False)),
            promote_threshold=int(data.get("promote_threshold", 5)),
            demote_inactive_days=int(data.get("demote_inactive_days", 30)),
            cold_archive_days=int(data.get("cold_archive_days", 90)),
            max_hot_memories=int(data.get("max_hot_memories", 100)),
        )


@dataclass(frozen=True)
class WatcherConfig:
    """Settings for file watcher auto-ingestion."""

    enabled: bool = False
    paths: tuple[str, ...] = ()
    extensions: tuple[str, ...] = (
        ".md",
        ".txt",
        ".pdf",
        ".docx",
        ".pptx",
        ".html",
        ".json",
        ".csv",
        ".xlsx",
        ".py",
        ".ts",
        ".js",
    )
    ignore_patterns: tuple[str, ...] = (
        "__pycache__",
        ".git",
        "node_modules",
        ".venv",
        ".env",
    )
    debounce_seconds: float = 2.0
    max_file_size_mb: int = 10
    max_watched_dirs: int = 10
    memory_type: str = "fact"
    domain_tag: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "paths": list(self.paths),
            "extensions": list(self.extensions),
            "ignore_patterns": list(self.ignore_patterns),
            "debounce_seconds": self.debounce_seconds,
            "max_file_size_mb": self.max_file_size_mb,
            "max_watched_dirs": self.max_watched_dirs,
            "memory_type": self.memory_type,
            "domain_tag": self.domain_tag,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WatcherConfig:
        return cls(
            enabled=bool(data.get("enabled", False)),
            paths=tuple(data.get("paths", ())),
            extensions=tuple(data.get("extensions", cls.extensions)),
            ignore_patterns=tuple(data.get("ignore_patterns", cls.ignore_patterns)),
            debounce_seconds=float(data.get("debounce_seconds", 2.0)),
            max_file_size_mb=int(data.get("max_file_size_mb", 10)),
            max_watched_dirs=int(data.get("max_watched_dirs", 10)),
            memory_type=str(data.get("memory_type", "fact")),
            domain_tag=str(data.get("domain_tag", "")),
        )


@dataclass
class UnifiedConfig:
    """Unified configuration for NeuralMemory.

    This configuration is shared across all tools:
    - CLI: nmem commands
    - MCP: Claude Code, Cursor, AntiGravity
    - API: REST server

    Storage location: ~/.neuralmemory/config.toml
    Brain location: ~/.neuralmemory/brains/<name>.db
    """

    # Base directory for all NeuralMemory data
    data_dir: Path = field(default_factory=get_neuralmemory_dir)

    # Current active brain
    current_brain: str = field(default_factory=get_default_brain)

    # Brain settings
    brain: BrainSettings = field(default_factory=BrainSettings)

    # Embedding settings (cross-language recall)
    embedding: EmbeddingSettings = field(default_factory=EmbeddingSettings)

    # Auto-capture settings for MCP
    auto: AutoConfig = field(default_factory=AutoConfig)

    # Eternal context settings
    eternal: EternalConfig = field(default_factory=EternalConfig)

    # Proactive maintenance settings
    maintenance: MaintenanceConfig = field(default_factory=MaintenanceConfig)

    # Conflict resolution settings
    conflict: ConflictConfig = field(default_factory=ConflictConfig)

    # Safety settings
    safety: SafetyConfig = field(default_factory=SafetyConfig)

    # Encryption settings
    encryption: EncryptionConfig = field(default_factory=EncryptionConfig)

    # Write gate (quality enforcement before storage)
    write_gate: WriteGateConfig = field(default_factory=WriteGateConfig)

    # Dedup settings
    dedup: DedupSettings = field(default_factory=DedupSettings)

    # MCP tool tier settings
    tool_tier: ToolTierConfig = field(default_factory=ToolTierConfig)

    # Mem0 auto-sync settings
    mem0_sync: Mem0SyncConfig = field(default_factory=Mem0SyncConfig)

    # Device identity (stable per-machine ID)
    device_id: str = ""

    # Multi-device sync settings
    sync: SyncConfig = field(default_factory=SyncConfig)

    # Storage backend: "sqlite" (default), "postgres", or "infinitydb"
    storage_backend: str = "sqlite"

    # SQLite implementation: "unified" for new installs; existing configs without
    # the key still resolve to "legacy" in load() for upgrade compatibility.
    storage_adapter: StorageAdapter = "unified"

    # Tool memory auto-capture
    tool_memory: ToolMemoryConfig = field(default_factory=ToolMemoryConfig)

    # Telegram backup integration
    telegram: TelegramConfig = field(default_factory=TelegramConfig)

    # License tier (free/pro/team)
    license: LicenseConfig = field(default_factory=LicenseConfig)

    # Cross-encoder reranking (optional)
    reranker: RerankerConfig = field(default_factory=RerankerConfig)

    # Auto-tier promotion/demotion (Pro feature)
    tiers: TierConfig = field(default_factory=TierConfig)

    # File watcher auto-ingestion
    watcher: WatcherConfig = field(default_factory=WatcherConfig)

    # PostgreSQL config (used when storage_backend == "postgres")
    postgres: PostgresConfig = field(default_factory=PostgresConfig)

    # Proactive memory hints
    proactive: ProactiveConfig = field(default_factory=ProactiveConfig)

    # MCP response compaction
    response: ResponseConfig = field(default_factory=ResponseConfig)

    # Token budget retrieval
    budget: BudgetRetrievalConfig = field(default_factory=BudgetRetrievalConfig)

    # CLI preferences
    json_output: bool = False
    default_depth: int | None = None
    default_max_tokens: int = 500

    # Metadata
    version: str = "1.0"

    def is_pro(self) -> bool:
        """Return True if the current license tier is 'pro' or 'team' and not expired."""
        if self.license.tier not in ("pro", "team"):
            return False
        expires = self.license.expires_at
        if not expires:
            return True  # Perpetual license (no expiry set)
        from datetime import datetime

        try:
            exp_dt = datetime.fromisoformat(expires.replace("Z", "+00:00"))
            if exp_dt.tzinfo is None:
                exp_dt = exp_dt.replace(tzinfo=UTC)
            return datetime.now(UTC) <= exp_dt
        except (ValueError, TypeError):
            return True  # Malformed expiry → treat as perpetual

    @classmethod
    def load(cls, config_path: Path | None = None) -> UnifiedConfig:
        """Load configuration from file, or create default if doesn't exist."""
        if config_path is None:
            data_dir = get_neuralmemory_dir()
            config_path = data_dir / "config.toml"
        else:
            data_dir = config_path.parent

        if not config_path.exists():
            # Migrate current_brain from legacy config.json if available
            legacy_brain = _read_legacy_brain(data_dir)
            from neural_memory.sync.device import get_device_id as _get_device_id

            config = cls(
                data_dir=data_dir,
                current_brain=legacy_brain or get_default_brain(),
                device_id=_get_device_id(data_dir),
                storage_adapter="unified",  # new installs default to unified SQL
            )
            config.save()
            if legacy_brain:
                _logger = logging.getLogger(__name__)
                _logger.info(
                    "Migrated current_brain=%s from legacy config.json to config.toml",
                    legacy_brain,
                )
            return config

        with open(config_path, "rb") as f:
            data = tomllib.load(f)

        from neural_memory.sync.device import get_device_id

        sync_data = data.get("sync", {})
        # device_id: prefer explicit value in [sync] section, else generate/read from file
        raw_device_id = str(data.get("device_id", "") or sync_data.get("device_id", "")).strip()
        if not raw_device_id:
            raw_device_id = get_device_id(data_dir)

        # Compatibility: existing configs without storage_adapter stay on legacy.
        # Fresh keys / explicit values go through normalize_storage_adapter.
        if "storage_adapter" in data:
            resolved_adapter = normalize_storage_adapter(data.get("storage_adapter"))
        else:
            resolved_adapter = "legacy"

        return cls(
            data_dir=data_dir,
            current_brain=(
                os.environ.get("NEURALMEMORY_BRAIN")
                or os.environ.get("NMEM_BRAIN")
                or data.get("current_brain", get_default_brain())
            ),
            brain=BrainSettings.from_dict(data.get("brain", {})),
            embedding=EmbeddingSettings.from_dict(data.get("embedding", {})),
            auto=AutoConfig.from_dict(data.get("auto", {})),
            eternal=EternalConfig.from_dict(data.get("eternal", {})),
            maintenance=MaintenanceConfig.from_dict(data.get("maintenance", {})),
            conflict=ConflictConfig.from_dict(data.get("conflict", {})),
            safety=SafetyConfig.from_dict(data.get("safety", {})),
            encryption=EncryptionConfig.from_dict(data.get("encryption", {})),
            write_gate=WriteGateConfig.from_dict(data.get("write_gate", {})),
            dedup=DedupSettings.from_dict(data.get("dedup", {})),
            tool_memory=ToolMemoryConfig.from_dict(data.get("tool_memory", {})),
            telegram=TelegramConfig.from_dict(data.get("telegram", {})),
            tool_tier=ToolTierConfig.from_dict(data.get("tool_tier", {})),
            mem0_sync=Mem0SyncConfig.from_dict(data.get("mem0_sync", {})),
            license=LicenseConfig.from_dict(data.get("license", {})),
            reranker=RerankerConfig.from_dict(data.get("reranker", {})),
            tiers=TierConfig.from_dict(data.get("tiers", {})),
            watcher=WatcherConfig.from_dict(data.get("watcher", {})),
            device_id=raw_device_id,
            sync=SyncConfig.from_dict(sync_data),
            storage_backend=_validate_storage_backend(
                str(data.get("storage_backend") or sync_data.get("storage_backend") or "sqlite")
            ),
            storage_adapter=resolved_adapter,
            postgres=PostgresConfig.from_dict(data.get("postgres", {})),
            proactive=ProactiveConfig.from_dict(data.get("proactive", {})),
            response=ResponseConfig.from_dict(data.get("response", {})),
            budget=BudgetRetrievalConfig.from_dict(data.get("budget", {})),
            json_output=data.get("cli", {}).get("json_output", False),
            default_depth=data.get("cli", {}).get("default_depth"),
            default_max_tokens=data.get("cli", {}).get("default_max_tokens", 500),
            version=data.get("version", "1.0"),
        )

    def save(self) -> None:
        """Save configuration to TOML file (atomic write via temp+rename)."""
        import tempfile

        self.data_dir.mkdir(parents=True, exist_ok=True)
        config_path = self.data_dir / "config.toml"

        # Validate brain name before writing to prevent TOML injection
        if not _BRAIN_NAME_PATTERN.match(self.current_brain):
            raise ValueError("Invalid brain name for config save")

        # Build TOML content manually (no toml write dependency)
        lines = [
            "# NeuralMemory Configuration",
            "# This config is shared by CLI, MCP server, and all integrations",
            "",
            f'version = "{self.version}"',
            f'current_brain = "{self.current_brain}"',
            f'storage_backend = "{_sanitize_toml_str(self.storage_backend)}"',
            f'storage_adapter = "{normalize_storage_adapter(self.storage_adapter)}"',
            "",
            "# Brain behavior settings",
            "[brain]",
            f"decay_rate = {self.brain.decay_rate}",
            f"reinforcement_delta = {self.brain.reinforcement_delta}",
            f"activation_threshold = {self.brain.activation_threshold}",
            f"max_spread_hops = {self.brain.max_spread_hops}",
            f"max_context_tokens = {self.brain.max_context_tokens}",
            f"freshness_weight = {self.brain.freshness_weight}",
            f"simhash_prefilter_threshold = {self.brain.simhash_prefilter_threshold}  # 0=disabled, 1-64=Hamming distance cutoff",
        ]
        # Persist validated BrainConfig extras (issue #168 / P3-T2)
        for key, value in sorted(self.brain.runtime_overrides().items()):
            lit = _toml_literal(value)
            if lit is not None:
                lines.append(f"{key} = {lit}")
        lines += [
            "",
            "# Embedding settings (cross-language recall via Gemini/OpenAI/OpenRouter)",
            "[embedding]",
            f"enabled = {'true' if self.embedding.enabled else 'false'}",
            f'provider = "{self.embedding.provider}"',
            f'model = "{self.embedding.model}"',
            f"similarity_threshold = {self.embedding.similarity_threshold}",
            *_embedding_base_url_lines(self.embedding.base_url),
            "",
            "# Auto-capture settings for MCP server",
            "[auto]",
            f"enabled = {'true' if self.auto.enabled else 'false'}",
            f"capture_decisions = {'true' if self.auto.capture_decisions else 'false'}",
            f"capture_errors = {'true' if self.auto.capture_errors else 'false'}",
            f"capture_todos = {'true' if self.auto.capture_todos else 'false'}",
            f"capture_facts = {'true' if self.auto.capture_facts else 'false'}",
            f"capture_insights = {'true' if self.auto.capture_insights else 'false'}",
            f"capture_preferences = {'true' if self.auto.capture_preferences else 'false'}",
            f"min_confidence = {self.auto.min_confidence}",
            "",
            "# Eternal context settings",
            "[eternal]",
            f"enabled = {'true' if self.eternal.enabled else 'false'}",
            f"notifications = {'true' if self.eternal.notifications else 'false'}",
            f"snapshot_retention_days = {self.eternal.snapshot_retention_days}",
            f"auto_save_interval = {self.eternal.auto_save_interval}",
            f"context_warning_threshold = {self.eternal.context_warning_threshold}",
            f"max_context_tokens = {self.eternal.max_context_tokens}",
            "",
            "# Proactive maintenance settings",
            "[maintenance]",
            f"enabled = {'true' if self.maintenance.enabled else 'false'}",
            f"check_interval = {self.maintenance.check_interval}",
            f"fiber_warn_threshold = {self.maintenance.fiber_warn_threshold}",
            f"neuron_warn_threshold = {self.maintenance.neuron_warn_threshold}",
            f"synapse_warn_threshold = {self.maintenance.synapse_warn_threshold}",
            f"orphan_ratio_threshold = {self.maintenance.orphan_ratio_threshold}",
            f"expired_memory_warn_threshold = {self.maintenance.expired_memory_warn_threshold}",
            f"stale_fiber_ratio_threshold = {self.maintenance.stale_fiber_ratio_threshold}",
            f"stale_fiber_days = {self.maintenance.stale_fiber_days}",
            f"auto_consolidate = {'true' if self.maintenance.auto_consolidate else 'false'}",
            f"auto_consolidate_strategies = {json.dumps(list(self.maintenance.auto_consolidate_strategies))}",
            f"consolidate_cooldown_minutes = {self.maintenance.consolidate_cooldown_minutes}",
            f"dream_cooldown_hours = {self.maintenance.dream_cooldown_hours}",
            f"expiry_cleanup_enabled = {'true' if self.maintenance.expiry_cleanup_enabled else 'false'}",
            f"expiry_cleanup_interval_hours = {self.maintenance.expiry_cleanup_interval_hours}",
            f"expiry_cleanup_max_per_run = {self.maintenance.expiry_cleanup_max_per_run}",
            f"micro_gc_enabled = {'true' if self.maintenance.micro_gc_enabled else 'false'}",
            f"micro_gc_op_threshold = {self.maintenance.micro_gc_op_threshold}",
            f"micro_gc_apply_cap = {self.maintenance.micro_gc_apply_cap}",
            f"scheduled_consolidation_enabled = {'true' if self.maintenance.scheduled_consolidation_enabled else 'false'}",
            f"scheduled_consolidation_interval_hours = {self.maintenance.scheduled_consolidation_interval_hours}",
            f"scheduled_consolidation_strategies = {json.dumps(list(self.maintenance.scheduled_consolidation_strategies))}",
            "",
            "# Conflict resolution settings",
            "[conflict]",
            f"auto_resolve_trivial = {'true' if self.conflict.auto_resolve_trivial else 'false'}",
            "",
            "# Safety settings",
            "[safety]",
            f"auto_redact_min_severity = {self.safety.auto_redact_min_severity}",
            f"redact_output = {'true' if self.safety.redact_output else 'false'}",
            "",
            "# Encryption settings",
            "[encryption]",
            f"enabled = {'true' if self.encryption.enabled else 'false'}",
            f"auto_encrypt_sensitive = {'true' if self.encryption.auto_encrypt_sensitive else 'false'}",
            f'keys_dir = "{_sanitize_toml_str(self.encryption.keys_dir)}"',
            "",
            "# Write gate (quality enforcement before storage)",
            "[write_gate]",
            f"enabled = {'true' if self.write_gate.enabled else 'false'}",
            f"min_length = {self.write_gate.min_length}",
            f"min_quality_score = {self.write_gate.min_quality_score}",
            f"auto_capture_min_score = {self.write_gate.auto_capture_min_score}",
            f"max_content_length = {self.write_gate.max_content_length}",
            f"reject_generic_filler = {'true' if self.write_gate.reject_generic_filler else 'false'}",
            "",
            "# Dedup settings",
            "[dedup]",
            f"enabled = {'true' if self.dedup.enabled else 'false'}",
            f"simhash_threshold = {self.dedup.simhash_threshold}",
            f"embedding_threshold = {self.dedup.embedding_threshold}",
            f"embedding_ambiguous_low = {self.dedup.embedding_ambiguous_low}",
            f"llm_enabled = {'true' if self.dedup.llm_enabled else 'false'}",
            f'llm_provider = "{_sanitize_toml_str(self.dedup.llm_provider)}"',
            f'llm_model = "{_sanitize_toml_str(self.dedup.llm_model)}"',
            f"llm_max_pairs_per_encode = {self.dedup.llm_max_pairs_per_encode}",
            f'merge_strategy = "{_sanitize_toml_str(self.dedup.merge_strategy)}"',
            f"max_candidates = {self.dedup.max_candidates}",
            "",
            "# Tool memory auto-capture",
            "[tool_memory]",
            f"enabled = {'true' if self.tool_memory.enabled else 'false'}",
            f"min_duration_ms = {self.tool_memory.min_duration_ms}",
            f"blacklist = [{', '.join(repr(b) for b in self.tool_memory.blacklist)}]",
            f"cooccurrence_window_s = {self.tool_memory.cooccurrence_window_s}",
            f"min_frequency = {self.tool_memory.min_frequency}",
            f"max_buffer_lines = {self.tool_memory.max_buffer_lines}",
            f"process_batch_size = {self.tool_memory.process_batch_size}",
            "",
            "# Mem0 auto-sync settings",
            "[mem0_sync]",
            f"enabled = {'true' if self.mem0_sync.enabled else 'false'}",
            f"self_hosted = {'true' if self.mem0_sync.self_hosted else 'false'}",
            f'user_id = "{_sanitize_sync_id(self.mem0_sync.user_id)}"',
            f'agent_id = "{_sanitize_sync_id(self.mem0_sync.agent_id)}"',
            f"cooldown_minutes = {self.mem0_sync.cooldown_minutes}",
            f"sync_on_startup = {'true' if self.mem0_sync.sync_on_startup else 'false'}",
        ]

        if self.mem0_sync.limit is not None:
            lines.append(f"limit = {self.mem0_sync.limit}")

        lines += [
            "",
            "# Multi-device sync settings",
            "[sync]",
            f"enabled = {'true' if self.sync.enabled else 'false'}",
            f'hub_url = "{self.sync.hub_url}"',
            f'api_key = "{_sanitize_toml_str(self.sync.api_key)}"',
            f"auto_sync = {'true' if self.sync.auto_sync else 'false'}",
            f"sync_interval_seconds = {self.sync.sync_interval_seconds}",
            f'conflict_strategy = "{self.sync.conflict_strategy}"',
            "",
            '# PostgreSQL settings (when storage_backend = "postgres")',
            "[postgres]",
            f'host = "{_sanitize_toml_str(self.postgres.host)}"',
            f"port = {self.postgres.port}",
            f'database = "{_sanitize_toml_str(self.postgres.database)}"',
            f'user = "{_sanitize_toml_str(self.postgres.user)}"',
            'password = ""  # Use env NEURAL_MEMORY_POSTGRES_PASSWORD',
            f"embedding_dim = {int(self.postgres.embedding_dim)}",
            "",
            "# Telegram backup integration",
            "# Bot token: set NMEM_TELEGRAM_BOT_TOKEN env var (never stored here)",
            "[telegram]",
            f"enabled = {'true' if self.telegram.enabled else 'false'}",
            f"chat_ids = [{', '.join(repr(cid) for cid in self.telegram.chat_ids)}]",
            f"max_file_size_mb = {self.telegram.max_file_size_mb}",
            f"backup_on_consolidation = {'true' if self.telegram.backup_on_consolidation else 'false'}",
            "",
            "# License tier",
            "[license]",
            f'tier = "{_sanitize_toml_str(self.license.tier)}"',
            f'activated_at = "{_sanitize_iso_datetime(self.license.activated_at)}"',
            f'expires_at = "{_sanitize_iso_datetime(self.license.expires_at)}"',
            "",
            "# Cross-encoder reranking (optional, requires pip install neural-memory[reranker])",
            "[reranker]",
            f"enabled = {'true' if self.reranker.enabled else 'false'}",
            f'model_name = "{_sanitize_toml_str(self.reranker.model_name)}"',
            f"overfetch_multiplier = {self.reranker.overfetch_multiplier}",
            f"blend_weight = {self.reranker.blend_weight}",
            f"min_score = {self.reranker.min_score}",
            f"max_candidates = {self.reranker.max_candidates}",
            "",
            "# Auto-tier promotion/demotion (Pro feature)",
            "[tiers]",
            f"auto_enabled = {'true' if self.tiers.auto_enabled else 'false'}",
            f"promote_threshold = {self.tiers.promote_threshold}",
            f"demote_inactive_days = {self.tiers.demote_inactive_days}",
            f"cold_archive_days = {self.tiers.cold_archive_days}",
            f"max_hot_memories = {self.tiers.max_hot_memories}",
            "",
            "# File watcher auto-ingestion",
            "[watcher]",
            f"enabled = {'true' if self.watcher.enabled else 'false'}",
            f"paths = [{', '.join(repr(p) for p in self.watcher.paths)}]",
            f"extensions = [{', '.join(repr(e) for e in self.watcher.extensions)}]",
            f"ignore_patterns = [{', '.join(repr(p) for p in self.watcher.ignore_patterns)}]",
            f"debounce_seconds = {self.watcher.debounce_seconds}",
            f"max_file_size_mb = {self.watcher.max_file_size_mb}",
            f"max_watched_dirs = {self.watcher.max_watched_dirs}",
            f'memory_type = "{_sanitize_toml_str(self.watcher.memory_type)}"',
            f'domain_tag = "{_sanitize_toml_str(self.watcher.domain_tag)}"',
            "",
            "# Proactive memory hints",
            "[proactive]",
            f"enabled = {'true' if self.proactive.enabled else 'false'}",
            f"max_hints = {self.proactive.max_hints}",
            f"max_hint_chars = {self.proactive.max_hint_chars}",
            f"min_activation = {self.proactive.min_activation}",
            f"skip_high_confidence = {self.proactive.skip_high_confidence}",
            f"significance_enabled = {'true' if self.proactive.significance_enabled else 'false'}",
            f"correction_boost = {self.proactive.correction_boost}",
            f"contradiction_boost = {self.proactive.contradiction_boost}",
            f"novelty_boost = {self.proactive.novelty_boost}",
            "",
            "# MCP tool tier (minimal/standard/full)",
            "[tool_tier]",
            f'tier = "{self.tool_tier.tier}"',
            f'parameters_alias = "{self.tool_tier.parameters_alias}"',
            "",
            "# MCP response compaction",
            "[response]",
            f"compact_mode = {'true' if self.response.compact_mode else 'false'}",
            f"max_list_items = {self.response.max_list_items}",
            f"strip_hints = {'true' if self.response.strip_hints else 'false'}",
            f"content_preview_length = {self.response.content_preview_length}",
            f"auto_compact_threshold = {self.response.auto_compact_threshold}",
            "",
            "# CLI preferences",
            "[cli]",
            f"json_output = {'true' if self.json_output else 'false'}",
            f"default_max_tokens = {self.default_max_tokens}",
        ]

        if self.default_depth is not None:
            lines.append(f"default_depth = {self.default_depth}")

        # Atomic write: write to temp file, then rename
        content = "\n".join(lines) + "\n"
        fd, tmp_path = tempfile.mkstemp(dir=str(self.data_dir), suffix=".toml.tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(content)
            Path(tmp_path).replace(config_path)
        except BaseException:
            Path(tmp_path).unlink(missing_ok=True)
            raise

    @property
    def brains_dir(self) -> Path:
        """Get directory where brain databases are stored."""
        return self.data_dir / "brains"

    @property
    def config_path(self) -> Path:
        """Get path to config file."""
        return self.data_dir / "config.toml"

    def get_brain_db_path(self, brain_name: str | None = None) -> Path:
        """Get path to brain SQLite database.

        Args:
            brain_name: Brain name, or use current_brain if None

        Returns:
            Path to SQLite database file

        Raises:
            ValueError: If brain name contains invalid characters
        """
        name = brain_name or self.current_brain
        if not _BRAIN_NAME_PATTERN.match(name):
            raise ValueError(
                "Invalid brain name: must contain only "
                "alphanumeric characters, hyphens, underscores, or dots"
            )
        db_path = (self.brains_dir / f"{name}.db").resolve()
        if not db_path.is_relative_to(self.brains_dir.resolve()):
            raise ValueError("Invalid brain name: path traversal detected")
        return db_path

    def list_brains(self, include_global: bool = False) -> list[str]:
        """List available brains (SQLite .db files + InfinityDB directories).

        Args:
            include_global: If True, include the hidden _global brain.
                Defaults to False to keep brain list clean.
        """
        if not self.brains_dir.exists():
            return []
        # SQLite: brains/*.db
        db_brains = {p.stem for p in self.brains_dir.glob("*.db")}
        # InfinityDB: brains/<name>/brain.inf
        inf_brains = {p.parent.name for p in self.brains_dir.glob("*/brain.inf")}
        all_brains = db_brains | inf_brains
        if not include_global:
            all_brains.discard(GLOBAL_BRAIN_NAME)
        return sorted(all_brains)

    def has_global_brain(self) -> bool:
        """Check if the global brain exists."""
        return self.get_brain_db_path(GLOBAL_BRAIN_NAME).exists()

    async def ensure_global_brain(self) -> None:
        """Create the global brain if it doesn't exist.

        The global brain stores cross-project knowledge (preferences,
        instructions) that should persist across all projects.
        """
        if self.has_global_brain():
            return

        from neural_memory.storage.factory import open_sqlite_storage

        db_path = self.get_brain_db_path(GLOBAL_BRAIN_NAME)
        storage = await open_sqlite_storage(
            db_path,
            storage_adapter=getattr(self, "storage_adapter", None),
        )
        try:
            from neural_memory.core.brain import Brain, BrainConfig

            brain = Brain.create(name=GLOBAL_BRAIN_NAME, config=BrainConfig())
            await storage.save_brain(brain)
            logger.info("Created global brain at %s", db_path)
        finally:
            await storage.close()

    def switch_brain(self, brain_name: str) -> None:
        """Switch to a different brain and save config."""
        if not _BRAIN_NAME_PATTERN.match(brain_name):
            raise ValueError(
                "Invalid brain name: must contain only "
                "alphanumeric characters, hyphens, underscores, or dots"
            )
        if brain_name == GLOBAL_BRAIN_NAME:
            raise ValueError(
                f"Cannot switch to reserved brain '{GLOBAL_BRAIN_NAME}'. "
                "The global brain is managed automatically for cross-project memories."
            )
        self.current_brain = brain_name
        self.save()


# Singleton instance for easy access
_config: UnifiedConfig | None = None

# Cached storage instances keyed by db_path string
_storage_cache: dict[str, NeuralStorage] = {}
_storage_lock: asyncio.Lock | None = None


def _get_storage_lock() -> asyncio.Lock:
    """Lazy-init asyncio.Lock (must be created inside a running event loop)."""
    global _storage_lock
    if _storage_lock is None:
        _storage_lock = asyncio.Lock()
    return _storage_lock


def get_config(reload: bool = False) -> UnifiedConfig:
    """Get the unified configuration (singleton).

    Args:
        reload: Force reload from disk

    Returns:
        UnifiedConfig instance
    """
    global _config
    if _config is None or reload:
        _config = UnifiedConfig.load()
    return _config


def set_config(config: UnifiedConfig) -> None:
    """Replace the in-memory config singleton.

    Use after mutating config (e.g. license activation) so that
    REST endpoints via get_config() see the updated values.
    """
    global _config
    _config = config


def reload_config_from_disk(config: UnifiedConfig) -> UnifiedConfig:
    """Re-load ``config`` from its on-disk TOML, falling back to ``config``.

    Long-lived processes (MCP server, dashboard) hold a config singleton
    loaded at startup. Saving that stale object wholesale would revert
    changes made meanwhile by other processes (storage backend switch,
    license activation). Write paths must re-load first, apply their
    change on the fresh object, and only then save.
    """
    try:
        return UnifiedConfig.load(config.data_dir / "config.toml")
    except Exception:
        logging.getLogger(__name__).warning(
            "Could not reload config from disk; keeping in-memory config",
            exc_info=True,
        )
        return config


def _read_legacy_brain(data_dir: Path) -> str | None:
    """Read current_brain from legacy config.json during first-time migration.

    Checks both the given data_dir and the legacy ~/.neural-memory/ location
    for an existing config.json with a non-default brain selection.

    Returns:
        The brain name string, or ``None`` if no legacy config found
        or it uses the default brain.
    """
    # Check locations in priority order
    candidates = [data_dir / "config.json"]
    legacy_dir = Path.home() / ".neural-memory"
    if legacy_dir != data_dir:
        candidates.append(legacy_dir / "config.json")

    for config_file in candidates:
        if not config_file.is_file():
            continue
        try:
            with open(config_file, encoding="utf-8") as f:
                data = json.load(f)
            name = data.get("current_brain")
            if isinstance(name, str) and name != "default" and _BRAIN_NAME_PATTERN.match(name):
                return name
        except Exception:
            logger.warning(
                "Found legacy config %s but could not read it", config_file, exc_info=True
            )
            continue
    return None


def _read_current_brain_from_toml() -> str | None:
    """Read just the current_brain value from config.toml on disk.

    This is a lightweight read used by ``get_shared_storage`` to detect
    brain switches made by the CLI (which writes to config.toml via
    ``_sync_brain_to_toml``).  It avoids a full config reload.

    Returns:
        The current_brain string, or ``None`` if the file is missing
        or cannot be parsed.
    """
    toml_path = get_neuralmemory_dir() / "config.toml"
    if not toml_path.exists():
        return None
    try:
        import tomllib

        with open(toml_path, "rb") as f:
            data = tomllib.load(f)
        name = data.get("current_brain")
        if isinstance(name, str) and _BRAIN_NAME_PATTERN.match(name):
            return name
    except Exception:
        logger.debug("Could not read current_brain from config.toml", exc_info=True)
    return None


_MIN_LEGACY_DB_BYTES = 8192  # skip empty-schema-only files


def _migrate_legacy_db(config: UnifiedConfig, brain_name: str | None) -> None:
    """Auto-migrate flat-layout default.db → brains/default.db.

    Before the brains/ directory was introduced, NeuralMemory stored its
    database at ``~/.neuralmemory/default.db``.  The new layout puts each
    brain in ``~/.neuralmemory/brains/<name>.db``.

    This function copies the old file into the new location **once**, so
    users upgrading from older versions keep their data.  The old file is
    preserved as a backup.

    Only the ``"default"`` brain is eligible — it was the only brain that
    existed in the flat layout.
    """
    name = brain_name or config.current_brain
    if name != "default":
        return

    old_path = config.data_dir / "default.db"
    new_path = config.brains_dir / "default.db"

    if new_path.exists():
        return
    if not old_path.is_file():
        return
    if old_path.stat().st_size < _MIN_LEGACY_DB_BYTES:
        return

    logger = logging.getLogger(__name__)
    try:
        new_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(old_path, new_path)

        # Also copy WAL/SHM if present so SQLite sees a consistent state.
        for suffix in ("-wal", "-shm"):
            wal = old_path.with_name(old_path.name + suffix)
            if wal.is_file():
                shutil.copy2(wal, new_path.with_name(new_path.name + suffix))

        logger.info(
            "Migrated legacy database: %s → %s (%d bytes)",
            old_path,
            new_path,
            new_path.stat().st_size,
        )
    except Exception:
        logger.warning(
            "Failed to migrate legacy database %s — data is still safe in the original location",
            old_path,
            exc_info=True,
        )


async def get_shared_storage(brain_name: str | None = None) -> NeuralStorage:
    """Get storage for shared brain access.

    This is the main entry point for getting storage that works
    across CLI, MCP, and other tools. Storage instances are cached
    to avoid connection leaks.

    Respects physical ``storage_backend`` and the separate SQLite ``storage_adapter`` pilot.

    Args:
        brain_name: Brain name, or use config's current_brain if None

    Returns:
        NeuralStorage instance, initialized and ready to use
    """
    config = get_config()

    # When no explicit brain is requested, resolve from env var or disk.
    #
    # Priority: env var > config.toml > in-memory config
    #
    # IMPORTANT: When NMEM_BRAIN / NEURALMEMORY_BRAIN is set, we use it
    # directly WITHOUT mutating config.current_brain. This ensures
    # process-level isolation for multi-agent setups where each Claude
    # Code session spawns its own MCP server process with a different
    # env var. Mutating the shared config object would cause cross-brain
    # contamination if the config singleton is ever shared.
    if brain_name is None:
        env_brain = os.environ.get("NEURALMEMORY_BRAIN") or os.environ.get("NMEM_BRAIN")
        if env_brain:
            name = env_brain
        else:
            disk_brain = _read_current_brain_from_toml()
            if disk_brain is not None and disk_brain != config.current_brain:
                logger = logging.getLogger(__name__)
                logger.info("Brain changed on disk: %s → %s", config.current_brain, disk_brain)
                config.current_brain = disk_brain
            name = config.current_brain
    else:
        name = brain_name

    # InfinityDB backend (Pro plugin)
    if config.storage_backend == "infinitydb":
        return await _get_infinitydb_storage(config, name)

    # PostgreSQL backend
    if config.storage_backend == "postgres":
        return await _get_postgres_storage(config, name)

    # Pro auto-upgrade: only when explicitly configured via config.toml
    # Users set storage_backend = "infinitydb" to opt in (handled above).
    # Auto-detect is NOT done to avoid breaking existing SQLite setups.

    # Default: SQLite backend
    return await _get_sqlite_storage(
        config,
        name,
        brain_name,
        normalize_storage_adapter(getattr(config, "storage_adapter", "legacy")),
    )


async def _migrate_brain_runtime_config(
    storage: NeuralStorage,
    brain: Any,
    config: UnifiedConfig,
) -> None:
    """Layer ``config.toml [brain]`` extras over an already-stored brain.config.

    Brains created on older versions store BrainConfig fields that existed at
    creation time. Newer fields default to ``BrainConfig`` defaults on load, so
    ``[brain] bm25_enabled = true`` in ``config.toml`` is silently ignored
    (issue #168). This helper applies any ``extras`` keys from ``BrainSettings``
    to the stored brain config and persists the patched brain back to storage.

    Only ``extras`` keys are applied. The 7 explicit BrainSettings fields are
    left untouched because legacy brains may carry per-brain customizations
    there and there is no good way to distinguish "never set" from "explicitly
    set to default". This narrow behaviour avoids surprising config rewrites.

    Failures are logged and swallowed — a brain config migration is never
    allowed to break recall.
    """
    overrides = config.brain.runtime_overrides()
    if not overrides:
        return

    try:
        from neural_memory.utils.timeutils import utcnow

        current_kwargs = {
            f.name: getattr(brain.config, f.name) for f in dataclasses.fields(brain.config)
        }
        diff = {k: v for k, v in overrides.items() if current_kwargs.get(k) != v}
        if not diff:
            return

        patched_config = dataclasses.replace(brain.config, **diff)
        patched_brain = dataclasses.replace(brain, config=patched_config, updated_at=utcnow())
        await storage.save_brain(patched_brain)
        logger.info(
            "Brain %r config migrated from config.toml [brain] extras: %s",
            brain.name,
            sorted(diff.keys()),
        )
    except Exception:
        logger.debug(
            "Brain runtime config migration failed for %r (non-fatal)",
            getattr(brain, "name", "?"),
            exc_info=True,
        )


async def _get_sqlite_storage(
    config: UnifiedConfig,
    name: str,
    brain_name: str | None,
    storage_adapter: StorageAdapter | None = None,
) -> NeuralStorage:
    """Create or return a cached adapter-specific SQLite storage."""
    lock = _get_storage_lock()
    from neural_memory.core.brain import Brain
    from neural_memory.storage.sql import SQLStorage
    from neural_memory.storage.sql.sqlite_dialect import SQLiteDialect
    from neural_memory.storage.sqlite_store import SQLiteStorage

    adapter = storage_adapter or normalize_storage_adapter(
        getattr(config, "storage_adapter", "legacy")
    )

    # Auto-migrate flat-layout DB → brains/ layout (one-time, non-blocking)
    _migrate_legacy_db(config, brain_name)

    db_path = config.get_brain_db_path(name)
    cache_key = f"sqlite:{adapter}:{db_path.resolve()}"

    async with lock:
        # Return cached storage if available and still open
        if cache_key in _storage_cache:
            cached = _storage_cache[cache_key]
            legacy_live = adapter == "legacy" and getattr(cached, "_conn", None) is not None
            dialect = getattr(cached, "_dialect", None)
            unified_live = (
                adapter == "unified"
                and isinstance(cached, SQLStorage)
                and isinstance(dialect, SQLiteDialect)
                and getattr(dialect, "_conn", None) is not None
            )
            if legacy_live or unified_live:
                cached.set_brain(name)
                return cached

        # Ensure directory exists
        db_path.parent.mkdir(parents=True, exist_ok=True)

        # Create and initialize storage
        storage: NeuralStorage
        if adapter == "unified":
            storage = SQLStorage(SQLiteDialect(db_path))
        else:
            storage = SQLiteStorage(db_path)
        try:
            await storage.initialize()
        except Exception:
            await storage.close()
            raise

        # Create brain if it doesn't exist
        # Try by id first (normal case: brain_id == name),
        # then fallback to name lookup (handles brains with UUID ids from older versions)
        brain = await storage.get_brain(name)
        if brain is None:
            brain = await storage.find_brain_by_name(name)

        if brain is None:
            from neural_memory.core.brain import BrainConfig

            brain_config = BrainConfig(**config.brain.to_brain_config_kwargs(config.embedding))
            brain = Brain.create(name=name, config=brain_config, brain_id=name)
            await storage.save_brain(brain)
        else:
            await _migrate_brain_runtime_config(storage, brain, config)

        storage.set_brain(brain.id)
        _storage_cache[cache_key] = storage
        return storage


async def _get_infinitydb_storage(config: UnifiedConfig, name: str) -> NeuralStorage:
    """Create or return cached InfinityDB storage (direct import).

    Each brain gets its own InfinityDB instance (separate directory with
    binary files), cached in _storage_cache with an 'inf:' prefix to avoid
    collisions with SQLite cache keys.
    """
    lock = _get_storage_lock()

    storage_cls: type | None = None
    try:
        from neural_memory.pro.storage_adapter import InfinityDBStorage

        storage_cls = InfinityDBStorage
    except ImportError:
        from neural_memory.plugins import get_storage_class

        storage_cls = get_storage_class()
    if storage_cls is None:
        logger.warning(
            "InfinityDB backend requested but Pro deps not available. "
            "Reinstall with: pip install neural-memory  — falling back to SQLite"
        )
        return await _get_sqlite_storage(config, name, None)

    base_dir = config.data_dir / "brains"
    base_dir.mkdir(parents=True, exist_ok=True)
    cache_key = f"inf:{name}"

    async with lock:
        # Return cached storage if available and engine is open
        if cache_key in _storage_cache:
            cached = _storage_cache[cache_key]
            if getattr(cached, "_db", None) is not None:
                return cached

        # Log migration hint if SQLite data exists but InfinityDB dir doesn't
        sqlite_path = base_dir / f"{name}.db"
        infinity_dir = base_dir / name
        if sqlite_path.exists() and not (infinity_dir / "brain.inf").exists():
            logger.info(
                "SQLite data exists for brain '%s' but no InfinityDB data found. "
                "Run 'nmem migrate --backend infinitydb' to migrate, or data "
                "will start empty.",
                name,
            )

        try:
            inf_storage = storage_cls(base_dir=str(base_dir), brain_id=name)
            await inf_storage.open()
        except Exception:
            logger.error(
                "InfinityDB open() failed for brain '%s', falling back to SQLite",
                name,
                exc_info=True,
            )
            return await _get_sqlite_storage(config, name, None)

        result: NeuralStorage = inf_storage
        _storage_cache[cache_key] = result
        logger.info("InfinityDB storage initialized for brain '%s'", name)
        return result


# Cached PostgreSQL storage (single pool, multi-brain)
_postgres_storage: NeuralStorage | None = None


async def _get_postgres_storage(config: UnifiedConfig, name: str) -> NeuralStorage:
    """Create or return cached PostgreSQLStorage."""
    global _postgres_storage

    from neural_memory.core.brain import Brain
    from neural_memory.storage.postgres.postgres_store import PostgreSQLStorage

    if _postgres_storage is not None:
        # Verify the pool is still alive before reusing
        pool = getattr(_postgres_storage, "_pool", None)
        if pool is None or pool.is_closing():
            logger.warning("PostgreSQL connection pool closed, reconnecting")
            _postgres_storage = None
        else:
            try:
                async with pool.acquire() as conn:
                    await conn.execute("SELECT 1")
            except Exception:
                logger.warning("PostgreSQL connection lost, reconnecting")
                _postgres_storage = None

    if _postgres_storage is not None:
        brain = await _postgres_storage.get_brain(name)
        if brain is None:
            brain = await _postgres_storage.find_brain_by_name(name)
        if brain is None:
            from neural_memory.core.brain import BrainConfig

            brain_config = BrainConfig(**config.brain.to_brain_config_kwargs(config.embedding))
            brain = Brain.create(name=name, config=brain_config, brain_id=name)
            await _postgres_storage.save_brain(brain)
        else:
            await _migrate_brain_runtime_config(_postgres_storage, brain, config)
        _postgres_storage.set_brain(brain.id)
        return _postgres_storage

    pg = config.postgres
    storage = PostgreSQLStorage(
        host=pg.host,
        port=pg.port,
        database=pg.database,
        user=pg.user,
        password=pg.password,
        embedding_dim=pg.embedding_dim,
    )
    await storage.initialize()

    storage.set_brain(name)
    brain = await storage.get_brain(name)
    if brain is None:
        brain = await storage.find_brain_by_name(name)

    if brain is None:
        from neural_memory.core.brain import BrainConfig

        brain_config = BrainConfig(**config.brain.to_brain_config_kwargs(config.embedding))
        brain = Brain.create(name=name, config=brain_config, brain_id=name)
        await storage.save_brain(brain)
    else:
        await _migrate_brain_runtime_config(storage, brain, config)

    storage.set_brain(brain.id)
    _postgres_storage = storage
    return storage
