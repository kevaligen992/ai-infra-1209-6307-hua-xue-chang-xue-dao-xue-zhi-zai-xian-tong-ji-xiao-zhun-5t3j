"""Data contracts for half-open closure windows, powder freshness decay, and batch reranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from ski_resort_rank.powder_fine_ranker.contracts import FineRankResult


@dataclass(frozen=True)
class ClosureWindow:
    """Validated half-open UTC interval [start_dt, end_dt) representing grooming or wind closure."""

    window_id: str
    slope_id: str
    reason: str
    start_utc: str
    end_utc: str
    start_dt: datetime
    end_dt: datetime
    severity: str = "hard_close"

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "slope_id": self.slope_id,
            "reason": self.reason,
            "start_utc": self.start_utc,
            "end_utc": self.end_utc,
            "severity": self.severity,
        }


@dataclass(frozen=True)
class MalformedClosureNotice:
    """Diagnostic record for an invalid or unparseable closure window entry."""

    window_id: str
    slope_id: str
    reason_code: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "slope_id": self.slope_id,
            "reason_code": self.reason_code,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class RerankedSlopeItem:
    """Trail candidate scored after applying half-open closure controls and powder freshness decay."""

    slope_id: str
    name: str
    zone: str
    difficulty: str
    fine_prob: float
    freshness_factor: float
    freshness_multiplier: float
    closure_multiplier: float
    final_score: float
    fresh_powder_cm: float
    chairlift_wait_min: float
    closure_status: str
    active_window_ids: tuple[str, ...] = field(default_factory=tuple)
    reason_codes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "slope_id": self.slope_id,
            "name": self.name,
            "zone": self.zone,
            "difficulty": self.difficulty,
            "fine_prob": round(self.fine_prob, 6),
            "freshness_factor": round(self.freshness_factor, 6),
            "freshness_multiplier": round(self.freshness_multiplier, 6),
            "closure_multiplier": round(self.closure_multiplier, 6),
            "final_score": round(self.final_score, 6),
            "fresh_powder_cm": round(self.fresh_powder_cm, 2),
            "chairlift_wait_min": round(self.chairlift_wait_min, 2),
            "closure_status": self.closure_status,
            "active_window_ids": list(self.active_window_ids),
            "reason_codes": list(self.reason_codes),
        }


@dataclass(frozen=True)
class BatchRerankRequest:
    """Input envelope pairing a fine-rank result with an evaluation UTC timestamp."""

    fine_result: FineRankResult
    evaluation_utc: str


@dataclass(frozen=True)
class GroomRerankResult:
    """Output of applying half-open grooming/wind closure rules and powder freshness decay."""

    request_id: str
    evaluation_utc: str
    policy_version: int
    config_hash: str
    ood_rejected: bool
    items: tuple[RerankedSlopeItem, ...]
    dropped_closed_ids: tuple[str, ...] = field(default_factory=tuple)
    demoted_slope_ids: tuple[str, ...] = field(default_factory=tuple)
    malformed_windows: tuple[MalformedClosureNotice, ...] = field(default_factory=tuple)
    cache_hit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "evaluation_utc": self.evaluation_utc,
            "policy_version": self.policy_version,
            "config_hash": self.config_hash,
            "ood_rejected": self.ood_rejected,
            "cache_hit": self.cache_hit,
            "dropped_closed_ids": list(self.dropped_closed_ids),
            "demoted_slope_ids": list(self.demoted_slope_ids),
            "malformed_windows": [m.to_dict() for m in self.malformed_windows],
            "items": [item.to_dict() for item in self.items],
        }
