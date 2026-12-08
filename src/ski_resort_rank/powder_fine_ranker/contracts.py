"""Data contracts for fine-ranking scores, probability calibration, and OOD checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class OodCheckResult:
    """Result of evaluating whether a skier request lies within resort operating envelopes."""

    is_ood: bool
    reason_codes: tuple[str, ...] = field(default_factory=tuple)
    details: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_ood": self.is_ood,
            "reason_codes": list(self.reason_codes),
            "details": list(self.details),
        }


@dataclass(frozen=True)
class FineRankCandidate:
    """Fine-ranked trail candidate with raw logit, calibrated probability, and feature breakdown."""

    slope_id: str
    name: str
    zone: str
    difficulty: str
    raw_logit: float
    calibrated_prob: float
    uncalibrated_prob: float
    fresh_powder_cm: float
    chairlift_wait_min: float
    last_groomed_utc: str
    night_lit: bool
    feature_contributions: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "slope_id": self.slope_id,
            "name": self.name,
            "zone": self.zone,
            "difficulty": self.difficulty,
            "raw_logit": round(self.raw_logit, 6),
            "calibrated_prob": round(self.calibrated_prob, 6),
            "uncalibrated_prob": round(self.uncalibrated_prob, 6),
            "fresh_powder_cm": round(self.fresh_powder_cm, 2),
            "chairlift_wait_min": round(self.chairlift_wait_min, 2),
            "last_groomed_utc": self.last_groomed_utc,
            "night_lit": self.night_lit,
            "feature_contributions": {
                k: round(v, 5) for k, v in self.feature_contributions.items()
            },
        }


@dataclass(frozen=True)
class CalibrationReport:
    """Expected calibration error (ECE) comparison before and after temperature scaling."""

    temperature: float
    ece_before: float
    ece_after: float
    nll_before: float
    nll_after: float
    sample_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": round(self.temperature, 6),
            "ece_before": round(self.ece_before, 6),
            "ece_after": round(self.ece_after, 6),
            "nll_before": round(self.nll_before, 6),
            "nll_after": round(self.nll_after, 6),
            "sample_count": self.sample_count,
        }


@dataclass(frozen=True)
class FineRankResult:
    """Output of fine-ranking a normalized trail set for a single skier context."""

    request_id: str
    policy_version: int
    config_hash: str
    temperature: float
    logsumexp_value: float
    ood_check: OodCheckResult
    candidates: tuple[FineRankCandidate, ...]
    cache_hit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "policy_version": self.policy_version,
            "config_hash": self.config_hash,
            "temperature": round(self.temperature, 4),
            "logsumexp_value": round(self.logsumexp_value, 6),
            "ood_check": self.ood_check.to_dict(),
            "cache_hit": self.cache_hit,
            "candidates": [c.to_dict() for c in self.candidates],
        }
