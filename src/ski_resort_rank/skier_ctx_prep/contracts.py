"""Data contracts for skier profile parsing and request normalization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SKILL_LEVEL_ORDER: tuple[str, ...] = ("green", "blue", "black", "double_black")
GEAR_TYPES: tuple[str, ...] = ("ski", "snowboard")
SESSION_SLOTS: tuple[str, ...] = ("morning", "midday", "night")
SKI_ZONES: tuple[str, ...] = ("east_bowl", "north_wall", "terrain_park", "glade_trees")

SKILL_RANK_MAP: dict[str, int] = {
    "green": 0,
    "blue": 1,
    "black": 2,
    "double_black": 3,
}

SKILL_PITCH_TARGET: dict[str, tuple[float, float]] = {
    "green": (6.0, 12.0),
    "blue": (13.0, 21.0),
    "black": (22.0, 33.0),
    "double_black": (32.0, 45.0),
}


@dataclass(frozen=True)
class ContextDiagnostic:
    """Structured diagnostic emitted during skier context sanitization."""

    field_name: str
    reason_code: str
    detail: str
    severity: str = "warn"

    def to_dict(self) -> dict[str, Any]:
        return {
            "field_name": self.field_name,
            "reason_code": self.reason_code,
            "detail": self.detail,
            "severity": self.severity,
        }


@dataclass(frozen=True)
class SkierContext:
    """Validated and normalized weekend skier request profile."""

    request_id: str
    skier_id: str
    skill_level: str
    skill_rank: int
    gear_type: str
    session_slot: str
    max_wait_min: float
    target_elevation_m: float
    target_pitch_deg: float
    requested_utc: str
    requested_month: int
    preferred_zones: tuple[str, ...]
    requested_slots: int
    night_mode: bool
    context_fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "skier_id": self.skier_id,
            "skill_level": self.skill_level,
            "skill_rank": self.skill_rank,
            "gear_type": self.gear_type,
            "session_slot": self.session_slot,
            "max_wait_min": round(self.max_wait_min, 3),
            "target_elevation_m": round(self.target_elevation_m, 2),
            "target_pitch_deg": round(self.target_pitch_deg, 2),
            "requested_utc": self.requested_utc,
            "requested_month": self.requested_month,
            "preferred_zones": list(self.preferred_zones),
            "requested_slots": self.requested_slots,
            "night_mode": self.night_mode,
            "context_fingerprint": self.context_fingerprint,
        }


@dataclass(frozen=True)
class PreparedSkierContext:
    """Container holding a validated skier context alongside sanitization diagnostics."""

    context: SkierContext
    diagnostics: tuple[ContextDiagnostic, ...] = field(default_factory=tuple)
    degraded: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "context": self.context.to_dict(),
            "diagnostics": [d.to_dict() for d in self.diagnostics],
            "degraded": self.degraded,
        }


@dataclass(frozen=True)
class SkierBatchSummary:
    """Aggregated telemetry over a batch of prepared skier requests."""

    total_requests: int
    degraded_requests: int
    night_requests: int
    skill_distribution: dict[str, int]
    gear_distribution: dict[str, int]
    diagnostic_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_requests": self.total_requests,
            "degraded_requests": self.degraded_requests,
            "night_requests": self.night_requests,
            "skill_distribution": dict(self.skill_distribution),
            "gear_distribution": dict(self.gear_distribution),
            "diagnostic_counts": dict(self.diagnostic_counts),
        }
