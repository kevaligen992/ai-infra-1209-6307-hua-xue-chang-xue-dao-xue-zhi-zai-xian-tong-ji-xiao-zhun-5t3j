"""Data contracts for slope telemetry ingestion and Welford standardization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

TELEMETRY_FIELDS: tuple[str, ...] = (
    "vertical_drop_m",
    "pitch_deg",
    "fresh_powder_cm",
    "chairlift_wait_min",
    "base_elevation_m",
)


@dataclass(frozen=True)
class SlopeFeatureRecord:
    """Raw domain telemetry record for a single ski trail."""

    slope_id: str
    name: str
    zone: str
    difficulty: str
    vertical_drop_m: float
    pitch_deg: float
    fresh_powder_cm: float
    chairlift_wait_min: float
    base_elevation_m: float
    catwalk_ratio: float
    night_lit: bool
    last_groomed_utc: str

    def metric_value(self, field_name: str) -> float:
        return float(getattr(self, field_name))

    def to_dict(self) -> dict[str, Any]:
        return {
            "slope_id": self.slope_id,
            "name": self.name,
            "zone": self.zone,
            "difficulty": self.difficulty,
            "vertical_drop_m": self.vertical_drop_m,
            "pitch_deg": self.pitch_deg,
            "fresh_powder_cm": self.fresh_powder_cm,
            "chairlift_wait_min": self.chairlift_wait_min,
            "base_elevation_m": self.base_elevation_m,
            "catwalk_ratio": self.catwalk_ratio,
            "night_lit": self.night_lit,
            "last_groomed_utc": self.last_groomed_utc,
        }


@dataclass(frozen=True)
class FeatureStats:
    """Single-pass Welford online mean, variance, and standard deviation summary."""

    field_name: str
    count: int
    mean: float
    variance: float
    std: float
    min_value: float
    max_value: float
    is_constant: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "field_name": self.field_name,
            "count": self.count,
            "mean": round(self.mean, 6),
            "variance": round(self.variance, 8),
            "std": round(self.std, 8),
            "min_value": round(self.min_value, 6),
            "max_value": round(self.max_value, 6),
            "is_constant": self.is_constant,
        }


@dataclass(frozen=True)
class NormalizedSlopeVector:
    """Standardized numeric vector coupled with its source trail record."""

    slope: SlopeFeatureRecord
    z_scores: dict[str, float]
    constant_fields: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "slope_id": self.slope.slope_id,
            "zone": self.slope.zone,
            "difficulty": self.slope.difficulty,
            "z_scores": {k: round(v, 6) for k, v in self.z_scores.items()},
            "constant_fields": list(self.constant_fields),
        }


@dataclass(frozen=True)
class NormalizationBatchResult:
    """Full output of Welford single-pass standardization over a trail catalog."""

    vectors: tuple[NormalizedSlopeVector, ...]
    feature_stats: dict[str, FeatureStats]
    diagnostics: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "slope_count": len(self.vectors),
            "feature_stats": {k: v.to_dict() for k, v in self.feature_stats.items()},
            "diagnostics": list(self.diagnostics),
            "vectors": [v.to_dict() for v in self.vectors],
        }
