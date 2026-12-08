"""Streaming, fixed-catalog snow calibration engine with order/unit-invariant Welford statistics.

Memory model
------------
The engine never retains raw observation payloads. Its fold state is one fixed-size
Welford accumulator per (catalog slope x calibration metric): O(|catalog| x |metrics|),
independent of how many observations are streamed through it. A per-batch value map is
kept only for *open* batches so that last-write-wins replacement and explicit retraction
can reverse the exact prior contribution; ``close_batch`` releases those entries while
the accumulated statistics persist. A 10x increase in observation volume over the same
catalog therefore leaves the fold state effectively unchanged (well under a 2x ceiling).
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

from ski_resort_rank.core.resort_wal_store import canonical_payload_hash

from .contracts import (
    CALIBRATION_METRICS,
    CANONICAL_UNITS,
    REASON_DUPLICATE_LAST_WRITE_WINS,
    REASON_LATE_GAP,
    REASON_MALFORMED_VALUE,
    REASON_NEVER_REPORTED,
    REASON_RETRACTED_GAP,
    REASON_UNKNOWN_SLOPE,
    REASON_UNKNOWN_UNIT,
    UNIT_CONVERSIONS,
    CalibrationBasis,
    ObservationGap,
    SnowObservation,
    ZoneSnowQuality,
)

BASIS_SCHEMA_VERSION = "1.0"

# Deterministic structural byte weights used for the receipt's memory accounting.
# They describe state *slots* rather than interpreter allocator noise, so the
# measurement is reproducible across machines and independent of observation count N.
_BYTES_PER_ACCUMULATOR = 128
_BYTES_PER_OPEN_VALUE_ENTRY = 48
_BYTES_PER_GAP_ENTRY = 128
_BYTES_PER_CATALOG_SLOT = 64


class CellAccumulator:
    """Incremental/decremental Welford accumulator for one slope-metric cell."""

    __slots__ = ("count", "mean", "m2", "min_value", "max_value")

    def __init__(self) -> None:
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.min_value = math.inf
        self.max_value = -math.inf

    def update(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2
        if value < self.min_value:
            self.min_value = value
        if value > self.max_value:
            self.max_value = value

    def remove(self, value: float) -> None:
        """Reverse a prior :meth:`update` using the decremental Welford identity."""
        if self.count <= 1:
            self.count = 0
            self.mean = 0.0
            self.m2 = 0.0
            self.min_value = math.inf
            self.max_value = -math.inf
            return
        delta = value - self.mean
        new_mean = self.mean - delta / (self.count - 1)
        self.m2 = max(0.0, self.m2 - delta * (value - new_mean))
        self.mean = new_mean
        self.count -= 1
        # count/mean/m2 are exact-active; the observed envelope is retained when
        # retracted readings happened to be the extremum and cannot be re-derived.

    def snapshot(self) -> dict[str, float | int]:
        if self.count == 0:
            return {
                "count": 0,
                "mean": 0.0,
                "variance": 0.0,
                "std": 0.0,
                "min_value": None,
                "max_value": None,
            }
        variance = max(0.0, self.m2 / self.count)
        return {
            "count": self.count,
            "mean": self.mean,
            "variance": variance,
            "std": math.sqrt(variance),
            "min_value": self.min_value if math.isfinite(self.min_value) else None,
            "max_value": self.max_value if math.isfinite(self.max_value) else None,
        }


def canonicalize_unit(metric: str, unit: str) -> tuple[float, str | None]:
    """Return (conversion factor, fallback reason) for converting a unit into the canonical one."""
    if unit is None or str(unit).strip() == "":
        return 1.0, REASON_UNKNOWN_UNIT
    key = str(unit).strip().lower()
    factor = UNIT_CONVERSIONS.get(metric, {}).get(key)
    if factor is None:
        return 1.0, REASON_UNKNOWN_UNIT
    return factor, None


def parse_observation(raw: dict[str, Any] | SnowObservation) -> SnowObservation:
    """Normalize a raw observation dict into a validated SnowObservation contract."""
    if isinstance(raw, SnowObservation):
        return raw
    metric = str(raw["metric"]).strip()
    return SnowObservation(
        slope_id=str(raw["slope_id"]).strip(),
        metric=metric,
        value=float(raw["value"]),
        unit=str(raw.get("unit") or CANONICAL_UNITS.get(metric, "")).strip(),
        observed_utc=str(raw.get("observed_utc") or "").strip(),
        batch_id=str(raw.get("batch_id") or "default").strip() or "default",
        retracted=bool(raw.get("retracted", False)),
    )


class SnowCalibrationEngine:
    """Folds snow telemetry into order- and unit-invariant calibration statistics."""

    def __init__(
        self,
        catalog_slopes: Sequence[dict[str, Any] | Any],
        metrics: tuple[str, ...] = CALIBRATION_METRICS,
    ) -> None:
        self._slope_zones: dict[str, str] = {}
        for item in catalog_slopes:
            if isinstance(item, dict):
                slope_id = str(item["slope_id"]).strip()
                zone = str(item.get("zone", "unknown")).strip()
            else:
                slope_id = str(getattr(item, "slope_id")).strip()
                zone = str(getattr(item, "zone", "unknown")).strip()
            self._slope_zones[slope_id] = zone
        if not self._slope_zones:
            raise ValueError("Snow calibration requires a non-empty fixed slope catalog.")
        self.catalog_slope_ids: tuple[str, ...] = tuple(sorted(self._slope_zones))
        self.metrics: tuple[str, ...] = tuple(metrics)
        self.catalog_digest = canonical_payload_hash(
            {"slope_ids": list(self.catalog_slope_ids), "zones": dict(sorted(self._slope_zones.items()))}
        )

        # Fixed-size fold state: exactly one accumulator per catalog cell.
        self._accumulators: dict[tuple[str, str], CellAccumulator] = {
            (slope_id, metric): CellAccumulator()
            for slope_id in self.catalog_slope_ids
            for metric in self.metrics
        }
        # Open-batch values, retained only until close_batch/retraction: cell -> batch_id -> value.
        self._open_values: dict[tuple[str, str], dict[str, float]] = {
            key: {} for key in self._accumulators
        }
        self._closed_batches: set[str] = set()
        self._last_observed_utc: dict[tuple[str, str], str] = {}
        self._gap_notices: dict[str, ObservationGap] = {}
        self._observed_batch_ids: set[str] = set()
        self.accepted_observation_count = 0
        self.retracted_observation_count = 0
        self.duplicate_observation_count = 0
        self.rejected_observation_count = 0
        self._baseline_bytes = self.state_byte_estimate()
        self._peak_bytes = self._baseline_bytes

    # ------------------------------------------------------------------ memory
    def state_byte_estimate(self) -> int:
        """Deterministic high-water-mark estimate of fold-state memory in bytes."""
        accumulator_bytes = len(self._accumulators) * _BYTES_PER_ACCUMULATOR
        open_value_bytes = sum(
            len(entries) * _BYTES_PER_OPEN_VALUE_ENTRY for entries in self._open_values.values()
        )
        gap_bytes = len(self._gap_notices) * _BYTES_PER_GAP_ENTRY
        catalog_bytes = len(self.catalog_slope_ids) * _BYTES_PER_CATALOG_SLOT
        return accumulator_bytes + open_value_bytes + gap_bytes + catalog_bytes

    def _touch_peak(self) -> None:
        current = self.state_byte_estimate()
        if current > self._peak_bytes:
            self._peak_bytes = current

    @property
    def baseline_state_bytes(self) -> int:
        return self._baseline_bytes

    @property
    def peak_state_bytes(self) -> int:
        return self._peak_bytes

    @property
    def memory_growth_ratio(self) -> float:
        if self._baseline_bytes <= 0:
            return 1.0
        return self._peak_bytes / self._baseline_bytes

    def _record_gap(self, gap: ObservationGap) -> None:
        # One notice per catalog cell and reason: the gap registry stays bounded by the
        # fixed catalog (|slopes| x |metrics|) regardless of batch/observation volume.
        key = f"{gap.slope_id}:{gap.metric}:{gap.reason_code}"
        self._gap_notices[key] = gap

    # ------------------------------------------------------------------ ingest
    def ingest(
        self,
        observations: Iterable[dict[str, Any] | SnowObservation],
        close_after: bool = False,
    ) -> list[ObservationGap]:
        """Fold one telemetry batch; retractions reverse prior contributions of the same batch."""
        notices: list[ObservationGap] = []
        materialized = list(observations)
        batch_ids = {
            str(raw.get("batch_id") or "default").strip() or "default"
            for raw in materialized
            if isinstance(raw, dict)
        }
        for raw in materialized:
            try:
                obs = parse_observation(raw)
            except (KeyError, TypeError, ValueError) as exc:
                self.rejected_observation_count += 1
                gap = ObservationGap(
                    slope_id="",
                    zone="",
                    metric=str(raw.get("metric", "")) if isinstance(raw, dict) else "",
                    reason_code=REASON_MALFORMED_VALUE,
                    detail=f"Malformed observation ignored: {exc}",
                )
                notices.append(gap)
                self._record_gap(gap)
                continue

            if obs.metric not in self.metrics:
                self.rejected_observation_count += 1
                gap = ObservationGap(
                    slope_id=obs.slope_id,
                    zone=self._slope_zones.get(obs.slope_id, ""),
                    metric=obs.metric,
                    reason_code=REASON_MALFORMED_VALUE,
                    detail=f"Metric '{obs.metric}' is not part of calibration metrics {list(self.metrics)}.",
                    batch_id=obs.batch_id,
                )
                notices.append(gap)
                self._record_gap(gap)
                continue

            zone = self._slope_zones.get(obs.slope_id)
            if zone is None:
                self.rejected_observation_count += 1
                gap = ObservationGap(
                    slope_id=obs.slope_id,
                    zone="",
                    metric=obs.metric,
                    reason_code=REASON_UNKNOWN_SLOPE,
                    detail="slope_id is not present in the fixed catalog; observation ignored.",
                    batch_id=obs.batch_id,
                )
                notices.append(gap)
                self._record_gap(gap)
                continue

            if not math.isfinite(obs.value):
                self.rejected_observation_count += 1
                gap = ObservationGap(
                    slope_id=obs.slope_id,
                    zone=zone,
                    metric=obs.metric,
                    reason_code=REASON_MALFORMED_VALUE,
                    detail=f"Non-finite value {obs.value!r} ignored.",
                    batch_id=obs.batch_id,
                )
                notices.append(gap)
                self._record_gap(gap)
                continue

            factor, unit_notice = canonicalize_unit(obs.metric, obs.unit)
            if unit_notice is not None:
                gap = ObservationGap(
                    slope_id=obs.slope_id,
                    zone=zone,
                    metric=obs.metric,
                    reason_code=unit_notice,
                    detail=f"Unknown unit '{obs.unit}'; treated as canonical '{CANONICAL_UNITS[obs.metric]}'.",
                    batch_id=obs.batch_id,
                )
                notices.append(gap)
                self._record_gap(gap)
            canonical_value = obs.value * factor
            key = (obs.slope_id, obs.metric)

            if obs.retracted:
                gap = self._retract_cell(key, obs, zone)
                if gap is not None:
                    notices.append(gap)
                    self._record_gap(gap)
                continue

            if obs.batch_id in self._closed_batches:
                # A closed batch is immutable; late arrivals cannot silently mutate the basis.
                gap = ObservationGap(
                    slope_id=obs.slope_id,
                    zone=zone,
                    metric=obs.metric,
                    reason_code=REASON_LATE_GAP,
                    detail=(
                        f"Batch '{obs.batch_id}' was already closed; the late reading is excluded "
                        "and the cell remains on its committed statistics."
                    ),
                    batch_id=obs.batch_id,
                )
                notices.append(gap)
                self._record_gap(gap)
                continue

            self._observed_batch_ids.add(obs.batch_id)
            open_values = self._open_values[key]
            accumulator = self._accumulators[key]
            if obs.batch_id in open_values:
                # Last-write-wins within an open batch: undo the previous reading first.
                accumulator.remove(open_values[obs.batch_id])
                self.duplicate_observation_count += 1
                gap = ObservationGap(
                    slope_id=obs.slope_id,
                    zone=zone,
                    metric=obs.metric,
                    reason_code=REASON_DUPLICATE_LAST_WRITE_WINS,
                    detail=f"Duplicate reading in batch '{obs.batch_id}'; previous value replaced.",
                    batch_id=obs.batch_id,
                )
                notices.append(gap)
                self._record_gap(gap)
            else:
                self.accepted_observation_count += 1
            accumulator.update(canonical_value)
            open_values[obs.batch_id] = canonical_value
            if obs.observed_utc:
                self._last_observed_utc[key] = obs.observed_utc
            self._touch_peak()

        if close_after:
            for batch_id in batch_ids:
                self.close_batch(batch_id)
        return notices

    def _retract_cell(
        self,
        key: tuple[str, str],
        obs: SnowObservation,
        zone: str,
    ) -> ObservationGap | None:
        open_values = self._open_values[key]
        prior = open_values.pop(obs.batch_id, None)
        if prior is not None:
            # Open batch: reverse the exact retained reading (authoritative across units).
            self._accumulators[key].remove(prior)
            self.retracted_observation_count += 1
            self._touch_peak()
            return ObservationGap(
                slope_id=obs.slope_id,
                zone=zone,
                metric=obs.metric,
                reason_code=REASON_RETRACTED_GAP,
                detail=(
                    f"Open batch '{obs.batch_id}' retracted; the cell is treated as a missing reading, "
                    "not as a zero/down-grade in cross-zone snow quality."
                ),
                batch_id=obs.batch_id,
            )

        # Closed batch: its retained value was released to bound memory, so the recall
        # event must carry the original reading for an exact decremental Welford reversal.
        factor, unit_notice = canonicalize_unit(obs.metric, obs.unit)
        carried_value = obs.value * factor
        accumulator = self._accumulators[key]
        if accumulator.count == 0 or not math.isfinite(obs.value):
            return ObservationGap(
                slope_id=obs.slope_id,
                zone=zone,
                metric=obs.metric,
                reason_code=REASON_RETRACTED_GAP,
                detail=(
                    f"Retraction of closed batch '{obs.batch_id}' found no active statistics; "
                    "the cell remains a missing reading excluded from zone comparisons."
                ),
                batch_id=obs.batch_id,
            )
        accumulator.remove(carried_value)
        self.retracted_observation_count += 1
        self._touch_peak()
        detail = (
            f"Closed batch '{obs.batch_id}' retracted using the recall-carried reading "
            f"{obs.value} {obs.unit}; the cell is a missing reading, not a zero/down-grade."
        )
        if unit_notice is not None:
            detail += " Retraction unit was unknown and assumed canonical."
        return ObservationGap(
            slope_id=obs.slope_id,
            zone=zone,
            metric=obs.metric,
            reason_code=REASON_RETRACTED_GAP,
            detail=detail,
            batch_id=obs.batch_id,
        )

    def retract_batch(self, batch_id: str) -> list[ObservationGap]:
        """Retract every still-open cell contribution belonging to one batch."""
        target = batch_id.strip()
        gaps: list[ObservationGap] = []
        touched_any = False
        for key, open_values in self._open_values.items():
            if target not in open_values:
                continue
            touched_any = True
            slope_id, metric = key
            obs = SnowObservation(
                slope_id=slope_id,
                metric=metric,
                value=0.0,
                unit=CANONICAL_UNITS[metric],
                observed_utc="",
                batch_id=target,
                retracted=True,
            )
            gap = self._retract_cell(key, obs, self._slope_zones[slope_id])
            if gap is not None:
                gaps.append(gap)
                self._record_gap(gap)
        self._observed_batch_ids.discard(target)
        if touched_any:
            self._closed_batches.add(target)
            self._touch_peak()
        if not touched_any:
            gap = ObservationGap(
                slope_id="",
                zone="",
                metric="",
                reason_code=REASON_RETRACTED_GAP,
                detail=(
                    f"Retraction of batch '{target}' found no open readings anywhere in the catalog; "
                    "no statistics were changed and no new closure marker was registered."
                ),
                batch_id=target,
            )
            gaps.append(gap)
            self._record_gap(gap)
        return gaps

    def close_batch(self, batch_id: str) -> None:
        """Release an open batch's retained values; Welford statistics remain intact."""
        target = batch_id.strip()
        for open_values in self._open_values.values():
            open_values.pop(target, None)
        self._closed_batches.add(target)
        self._touch_peak()

    # ------------------------------------------------------------------ basis
    def _current_gaps(self) -> tuple[ObservationGap, ...]:
        gaps: list[ObservationGap] = list(self._gap_notices.values())
        seen_cells = {(gap.slope_id, gap.metric) for gap in gaps}
        any_observation_seen = bool(self._observed_batch_ids) or self.accepted_observation_count > 0
        for slope_id in self.catalog_slope_ids:
            zone = self._slope_zones[slope_id]
            for metric in self.metrics:
                key = (slope_id, metric)
                if self._accumulators[key].count > 0:
                    continue
                if (slope_id, metric) in seen_cells:
                    continue
                gaps.append(
                    ObservationGap(
                        slope_id=slope_id,
                        zone=zone,
                        metric=metric,
                        reason_code=REASON_LATE_GAP if any_observation_seen else REASON_NEVER_REPORTED,
                        detail=(
                            "No reading has arrived for this catalog cell by basis time; cross-zone "
                            "comparisons exclude it instead of scoring it as a snow-quality decline."
                        ),
                    )
                )
        return tuple(sorted(gaps, key=lambda g: (g.slope_id, g.metric, g.reason_code, g.batch_id)))

    def _zone_quality(self) -> tuple[ZoneSnowQuality, ...]:
        zones = tuple(sorted(set(self._slope_zones.values())))
        reports: list[ZoneSnowQuality] = []
        for zone in zones:
            zone_slopes = tuple(sorted(s for s, z in self._slope_zones.items() if z == zone))
            for metric in self.metrics:
                observed: list[str] = []
                missing: list[str] = []
                values: list[float] = []
                for slope_id in zone_slopes:
                    acc = self._accumulators[(slope_id, metric)]
                    if acc.count > 0:
                        observed.append(slope_id)
                        values.append(acc.mean)
                    else:
                        missing.append(slope_id)
                total = len(zone_slopes)
                coverage = len(observed) / total if total else 0.0
                reports.append(
                    ZoneSnowQuality(
                        zone=zone,
                        metric=metric,
                        observed_slope_ids=tuple(observed),
                        missing_slope_ids=tuple(missing),
                        slope_coverage=coverage,
                        mean_value=(sum(values) / len(values)) if values else None,
                        min_value=min(values) if values else None,
                        max_value=max(values) if values else None,
                    )
                )
        return tuple(reports)

    def build_basis(self) -> CalibrationBasis:
        """Compile the canonical, digest-backed evidence base for publication."""
        slope_stats: dict[str, dict[str, dict[str, Any]]] = {metric: {} for metric in self.metrics}
        for slope_id in self.catalog_slope_ids:
            for metric in self.metrics:
                key = (slope_id, metric)
                snap = self._accumulators[key].snapshot()
                slope_stats[metric][slope_id] = {
                    "count": int(snap["count"]),
                    "mean": round(float(snap["mean"]), 9),
                    "variance": round(float(snap["variance"]), 9),
                    "std": round(float(snap["std"]), 9),
                    "min_value": None if snap["min_value"] is None else round(float(snap["min_value"]), 9),
                    "max_value": None if snap["max_value"] is None else round(float(snap["max_value"]), 9),
                    "last_observed_utc": self._last_observed_utc.get(key, ""),
                    "unit": CANONICAL_UNITS[metric],
                }

        gaps = self._current_gaps()
        zone_quality = self._zone_quality()
        basis_core = {
            "schema_version": BASIS_SCHEMA_VERSION,
            "catalog_slope_ids": list(self.catalog_slope_ids),
            "catalog_digest": self.catalog_digest,
            "metrics": list(self.metrics),
            "canonical_units": dict(CANONICAL_UNITS),
            "observed_batch_ids": sorted(self._observed_batch_ids),
            "slope_stats": slope_stats,
            "gaps": [gap.to_dict() for gap in gaps],
            "zone_quality": [zone.to_dict() for zone in zone_quality],
        }
        digest = canonical_payload_hash(basis_core)
        return CalibrationBasis(
            schema_version=BASIS_SCHEMA_VERSION,
            catalog_slope_ids=self.catalog_slope_ids,
            catalog_digest=self.catalog_digest,
            metrics=self.metrics,
            canonical_units=dict(CANONICAL_UNITS),
            observed_batch_ids=tuple(sorted(self._observed_batch_ids)),
            slope_stats=slope_stats,
            gaps=gaps,
            zone_quality=zone_quality,
            basis_digest=digest,
        )
