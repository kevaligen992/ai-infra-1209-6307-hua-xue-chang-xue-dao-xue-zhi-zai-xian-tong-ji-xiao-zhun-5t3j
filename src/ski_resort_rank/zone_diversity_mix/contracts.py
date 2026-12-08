"""Data contracts for largest-remainder quota allocation and sliding-window zone scattering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class QuotaAllocationPlan:
    """Exact integer slot allocation computed via Hamilton largest-remainder method."""

    total_slots: int
    quotas: dict[str, int]
    exact_shares: dict[str, float]
    remainders: dict[str, float]
    conserved: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_slots": self.total_slots,
            "quotas": dict(self.quotas),
            "exact_shares": {k: round(v, 6) for k, v in self.exact_shares.items()},
            "remainders": {k: round(v, 6) for k, v in self.remainders.items()},
            "conserved": self.conserved,
        }


@dataclass(frozen=True)
class DiversitySlotItem:
    """Final positioned trail entry in the zone-scattered recommendation slate."""

    rank_position: int
    slope_id: str
    name: str
    zone: str
    difficulty: str
    final_score: float
    fresh_powder_cm: float
    chairlift_wait_min: float
    closure_status: str
    selection_tier: str
    streak_break_applied: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank_position": self.rank_position,
            "slope_id": self.slope_id,
            "name": self.name,
            "zone": self.zone,
            "difficulty": self.difficulty,
            "final_score": round(self.final_score, 6),
            "fresh_powder_cm": round(self.fresh_powder_cm, 2),
            "chairlift_wait_min": round(self.chairlift_wait_min, 2),
            "closure_status": self.closure_status,
            "selection_tier": self.selection_tier,
            "streak_break_applied": self.streak_break_applied,
        }


@dataclass(frozen=True)
class DiversityAuditMetrics:
    """Verification metrics measuring zone scattering and quota adherence."""

    target_slots: int
    filled_slots: int
    distinct_zones: int
    distinct_difficulties: int
    consecutive_same_zone_pairs: int
    zone_window_violations: int
    difficulty_window_violations: int
    streak_breaks_applied: int
    zone_quota_conserved: bool
    difficulty_quota_conserved: bool
    actual_zone_counts: dict[str, int]
    actual_difficulty_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_slots": self.target_slots,
            "filled_slots": self.filled_slots,
            "distinct_zones": self.distinct_zones,
            "distinct_difficulties": self.distinct_difficulties,
            "consecutive_same_zone_pairs": self.consecutive_same_zone_pairs,
            "zone_window_violations": self.zone_window_violations,
            "difficulty_window_violations": self.difficulty_window_violations,
            "streak_breaks_applied": self.streak_breaks_applied,
            "zone_quota_conserved": self.zone_quota_conserved,
            "difficulty_quota_conserved": self.difficulty_quota_conserved,
            "actual_zone_counts": dict(self.actual_zone_counts),
            "actual_difficulty_counts": dict(self.actual_difficulty_counts),
        }


@dataclass(frozen=True)
class DiversityMixResult:
    """Complete output of zone-scattered diversity mixing and quota conservation."""

    request_id: str
    policy_version: int
    config_hash: str
    ood_rejected: bool
    zone_quota_plan: QuotaAllocationPlan
    difficulty_quota_plan: QuotaAllocationPlan
    slate: tuple[DiversitySlotItem, ...]
    audit: DiversityAuditMetrics
    reason_codes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "policy_version": self.policy_version,
            "config_hash": self.config_hash,
            "ood_rejected": self.ood_rejected,
            "zone_quota_plan": self.zone_quota_plan.to_dict(),
            "difficulty_quota_plan": self.difficulty_quota_plan.to_dict(),
            "audit": self.audit.to_dict(),
            "reason_codes": list(self.reason_codes),
            "slate": [item.to_dict() for item in self.slate],
        }
