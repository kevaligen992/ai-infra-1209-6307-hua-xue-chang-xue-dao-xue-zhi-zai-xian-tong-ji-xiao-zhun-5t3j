"""Data contracts for versioned ski ranking policies and cache invalidation events."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

DEFAULT_POLICY_PAYLOAD: dict[str, Any] = {
    "policy_name": "weekend_powder_default",
    "feature_weights": {
        "skill_match": 2.1,
        "fresh_powder_z": 1.45,
        "vertical_drop_z": 0.65,
        "pitch_alignment": 0.85,
        "wait_pressure": -1.35,
        "gear_catwalk_penalty": -0.9,
        "night_lit_bonus": 1.25,
        "zone_affinity": 0.75,
    },
    "calibration_temperature": 1.65,
    "powder_freshness_half_life_hours": 6.0,
    "powder_decay_boost": 0.42,
    "closure_penalty_factor": 0.02,
    "hard_drop_closed_slopes": True,
    "zone_quota_shares": {
        "east_bowl": 0.32,
        "north_wall": 0.28,
        "terrain_park": 0.22,
        "glade_trees": 0.18,
    },
    "difficulty_quota_shares": {
        "green": 0.2,
        "blue": 0.35,
        "black": 0.3,
        "double_black": 0.15,
    },
    "sliding_window_zone_size": 2,
    "sliding_window_max_same_zone": 1,
    "sliding_window_difficulty_size": 3,
    "sliding_window_max_same_difficulty": 2,
    "ood_envelope": {
        "min_elevation_m": 600.0,
        "max_elevation_m": 4500.0,
        "min_pitch_deg": 2.0,
        "max_pitch_deg": 60.0,
        "valid_season_months": [11, 12, 1, 2, 3, 4],
    },
    "closure_windows": [],
}


@dataclass(frozen=True)
class RankingPolicySnapshot:
    """Immutable active ranking and closure policy snapshot bound to a canonical config hash."""

    version: int
    config_hash: str
    short_hash: str
    actor: str
    note: str
    created_utc: str
    payload: dict[str, Any]
    restored_from_version: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "config_hash": self.config_hash,
            "short_hash": self.short_hash,
            "actor": self.actor,
            "note": self.note,
            "created_utc": self.created_utc,
            "restored_from_version": self.restored_from_version,
            "payload": self.payload,
        }


@dataclass(frozen=True)
class PolicyDiffSummary:
    """Summary of top-level keys added, removed, or modified between two policy revisions."""

    previous_version: int
    new_version: int
    changed_keys: tuple[str, ...]
    closure_window_delta: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "previous_version": self.previous_version,
            "new_version": self.new_version,
            "changed_keys": list(self.changed_keys),
            "closure_window_delta": self.closure_window_delta,
        }


@dataclass(frozen=True)
class PolicyInvalidationEvent:
    """Broadcast payload emitted when a policy publish or rollback changes active config_hash."""

    event_type: str
    previous_version: int
    new_version: int
    previous_hash: str
    new_hash: str
    notified_modules: tuple[str, ...] = field(default_factory=tuple)
    changed_keys: tuple[str, ...] = field(default_factory=tuple)
    emitted_utc: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_type": self.event_type,
            "previous_version": self.previous_version,
            "new_version": self.new_version,
            "previous_hash": self.previous_hash,
            "new_hash": self.new_hash,
            "notified_modules": list(self.notified_modules),
            "changed_keys": list(self.changed_keys),
            "emitted_utc": self.emitted_utc,
        }
