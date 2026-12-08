"""Data contracts for fixed-catalog snow telemetry calibration, observation gaps, and publish receipts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Policy payload key under which the canonical calibration basis is published.
CALIBRATION_POLICY_KEY = "snow_calibration"

# Canonical units every observation is converted to before touching any accumulator.
# Scoring statistics are therefore invariant to the unit the telemetry batch arrived in.
CANONICAL_UNITS: dict[str, str] = {
    "fresh_powder_cm": "cm",
    "base_elevation_m": "m",
    "chairlift_wait_min": "min",
}

# Exact, deterministic unit conversion factors into the canonical unit of each metric.
# Adding a new alias here never changes statistics for already-canonical observations.
UNIT_CONVERSIONS: dict[str, dict[str, float]] = {
    "fresh_powder_cm": {
        "cm": 1.0,
        "mm": 0.1,          # 1 mm = 0.1 cm
        "m": 100.0,         # 1 m = 100 cm
        "in": 2.54,         # 1 inch = 2.54 cm
        "inch": 2.54,
        "inches": 2.54,
    },
    "base_elevation_m": {
        "m": 1.0,
        "meter": 1.0,
        "meters": 1.0,
        "km": 1000.0,
        "ft": 0.3048,       # 1 foot = 0.3048 m
        "feet": 0.3048,
    },
    "chairlift_wait_min": {
        "min": 1.0,
        "minute": 1.0,
        "minutes": 1.0,
        "s": 1.0 / 60.0,    # 1 second = 1/60 min
        "sec": 1.0 / 60.0,
        "second": 1.0 / 60.0,
        "seconds": 1.0 / 60.0,
        "h": 60.0,          # 1 hour = 60 min
        "hr": 60.0,
        "hour": 60.0,
        "hours": 60.0,
    },
}

CALIBRATION_METRICS: tuple[str, ...] = tuple(CANONICAL_UNITS.keys())

# Reason codes reuse the SPEC.md diagnostic naming style.
REASON_UNKNOWN_SLOPE = "CALIB_UNKNOWN_SLOPE_IGNORED"
REASON_DUPLICATE_LAST_WRITE_WINS = "CALIB_DUPLICATE_LAST_WRITE_WINS"
REASON_LATE_GAP = "LATE_OBSERVATION_GAP"
REASON_RETRACTED_GAP = "OBSERVATION_RETRACTED"
REASON_NEVER_REPORTED = "OBSERVATION_NEVER_REPORTED"
REASON_MALFORMED_VALUE = "CALIB_MALFORMED_VALUE_IGNORED"
REASON_UNKNOWN_UNIT = "CALIB_UNKNOWN_UNIT_DEFAULTED"


@dataclass(frozen=True)
class SnowObservation:
    """A single snow telemetry observation bound to one fixed-catalog slope and metric."""

    slope_id: str
    metric: str
    value: float
    unit: str
    observed_utc: str
    batch_id: str = ""
    retracted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "slope_id": self.slope_id,
            "metric": self.metric,
            "value": self.value,
            "unit": self.unit,
            "observed_utc": self.observed_utc,
            "batch_id": self.batch_id,
            "retracted": self.retracted,
        }


@dataclass(frozen=True)
class ObservationGap:
    """Audit record for a slope/metric cell whose value is absent from the current basis."""

    slope_id: str
    zone: str
    metric: str
    reason_code: str
    detail: str
    batch_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "slope_id": self.slope_id,
            "zone": self.zone,
            "metric": self.metric,
            "reason_code": self.reason_code,
            "detail": self.detail,
            "batch_id": self.batch_id,
        }


@dataclass(frozen=True)
class CalibrationBasis:
    """The complete, canonical evidence base behind a published calibration revision."""

    schema_version: str
    catalog_slope_ids: tuple[str, ...]
    catalog_digest: str
    metrics: tuple[str, ...]
    canonical_units: dict[str, str]
    observed_batch_ids: tuple[str, ...]
    # metric -> slope_id -> {count, mean, variance, std, min_value, max_value, last_observed_utc}
    slope_stats: dict[str, dict[str, dict[str, Any]]]
    gaps: tuple[ObservationGap, ...]
    zone_quality: tuple[ZoneSnowQuality, ...]
    basis_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "catalog_slope_ids": list(self.catalog_slope_ids),
            "catalog_digest": self.catalog_digest,
            "metrics": list(self.metrics),
            "canonical_units": dict(self.canonical_units),
            "observed_batch_ids": list(self.observed_batch_ids),
            "slope_stats": {
                metric: {slope_id: dict(stats) for slope_id, stats in by_slope.items()}
                for metric, by_slope in self.slope_stats.items()
            },
            "gaps": [gap.to_dict() for gap in self.gaps],
            "zone_quality": [zone.to_dict() for zone in self.zone_quality],
            "basis_digest": self.basis_digest,
        }


@dataclass(frozen=True)
class ZoneSnowQuality:
    """Per-zone snow-quality aggregate computed only over actually observed slopes.

    Missing/retracted/late cells are excluded instead of being counted as zero, so a
    telemetry gap can never depress a zone's apparent snow quality.
    """

    zone: str
    metric: str
    observed_slope_ids: tuple[str, ...]
    missing_slope_ids: tuple[str, ...]
    slope_coverage: float
    mean_value: float | None
    min_value: float | None
    max_value: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone": self.zone,
            "metric": self.metric,
            "observed_slope_ids": list(self.observed_slope_ids),
            "missing_slope_ids": list(self.missing_slope_ids),
            "slope_coverage": round(self.slope_coverage, 6),
            "mean_value": None if self.mean_value is None else round(self.mean_value, 6),
            "min_value": None if self.min_value is None else round(self.min_value, 6),
            "max_value": None if self.max_value is None else round(self.max_value, 6),
        }


@dataclass(frozen=True)
class CalibrationPublishReceipt:
    """Receipt tying an online calibration revision to the exact evidence base behind its scores."""

    receipt_id: str
    status: str
    policy_version: int
    config_hash: str
    short_hash: str
    basis_digest: str
    catalog_digest: str
    catalog_slope_count: int
    metrics: tuple[str, ...]
    canonical_units: dict[str, str]
    observed_batch_ids: tuple[str, ...]
    accepted_observation_count: int
    retracted_observation_count: int
    gap_count: int
    peak_state_bytes: int
    baseline_state_bytes: int
    memory_growth_ratio: float
    actor: str
    note: str
    event_type: str
    previous_version: int
    previous_hash: str
    changed_keys: tuple[str, ...]
    published_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "status": self.status,
            "policy_version": self.policy_version,
            "config_hash": self.config_hash,
            "short_hash": self.short_hash,
            "basis_digest": self.basis_digest,
            "catalog_digest": self.catalog_digest,
            "catalog_slope_count": self.catalog_slope_count,
            "metrics": list(self.metrics),
            "canonical_units": dict(self.canonical_units),
            "observed_batch_ids": list(self.observed_batch_ids),
            "accepted_observation_count": self.accepted_observation_count,
            "retracted_observation_count": self.retracted_observation_count,
            "gap_count": self.gap_count,
            "peak_state_bytes": self.peak_state_bytes,
            "baseline_state_bytes": self.baseline_state_bytes,
            "memory_growth_ratio": round(self.memory_growth_ratio, 6),
            "actor": self.actor,
            "note": self.note,
            "event_type": self.event_type,
            "previous_version": self.previous_version,
            "previous_hash": self.previous_hash,
            "changed_keys": list(self.changed_keys),
            "published_utc": self.published_utc,
        }
