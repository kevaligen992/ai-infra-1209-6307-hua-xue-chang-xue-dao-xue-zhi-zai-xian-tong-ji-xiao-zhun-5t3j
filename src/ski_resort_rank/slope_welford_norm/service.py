"""Service layer for parsing trail catalogs and running Welford standardization."""

from __future__ import annotations

import math
from typing import Any, Iterable

from .contracts import (
    TELEMETRY_FIELDS,
    NormalizationBatchResult,
    SlopeFeatureRecord,
)
from .welford_scaler import SlopeWelfordNormalizer, WelfordRunningStat


class SlopeNormalizationService:
    """High-level interface for trail telemetry parsing and online standardization."""

    def parse_slope_catalog(
        self,
        raw_items: Iterable[dict[str, Any] | SlopeFeatureRecord],
    ) -> list[SlopeFeatureRecord]:
        """Parse raw JSON trail dictionaries into validated SlopeFeatureRecord objects."""
        parsed: list[SlopeFeatureRecord] = []
        for idx, item in enumerate(raw_items):
            if isinstance(item, SlopeFeatureRecord):
                parsed.append(item)
                continue
            slope_id = str(item.get("slope_id") or f"SL-AUTO-{idx + 1:02d}").strip()
            name = str(item.get("name") or slope_id).strip()
            zone = str(item.get("zone") or "east_bowl").strip().lower()
            difficulty = str(item.get("difficulty") or "blue").strip().lower()

            def _safe_num(key: str, default: float) -> float:
                raw_v = item.get(key, default)
                try:
                    num = float(raw_v)
                except (TypeError, ValueError):
                    return default
                return num if math.isfinite(num) else default

            catwalk = max(0.0, min(1.0, _safe_num("catwalk_ratio", 0.1)))
            parsed.append(
                SlopeFeatureRecord(
                    slope_id=slope_id,
                    name=name,
                    zone=zone,
                    difficulty=difficulty,
                    vertical_drop_m=_safe_num("vertical_drop_m", 300.0),
                    pitch_deg=_safe_num("pitch_deg", 16.0),
                    fresh_powder_cm=max(0.0, _safe_num("fresh_powder_cm", 15.0)),
                    chairlift_wait_min=max(0.0, _safe_num("chairlift_wait_min", 6.0)),
                    base_elevation_m=_safe_num("base_elevation_m", 1700.0),
                    catwalk_ratio=catwalk,
                    night_lit=bool(item.get("night_lit", False)),
                    last_groomed_utc=str(item.get("last_groomed_utc") or "2026-12-06T00:00:00Z"),
                )
            )
        return parsed

    def normalize_slopes(
        self,
        raw_slopes: Iterable[dict[str, Any] | SlopeFeatureRecord],
        elevation_offset_m: float = 0.0,
        constant_field_overrides: dict[str, float] | None = None,
    ) -> NormalizationBatchResult:
        """Standardize trail telemetry via single-pass Welford statistics."""
        records = self.parse_slope_catalog(raw_slopes)
        overrides = constant_field_overrides or {}
        if elevation_offset_m != 0.0 or overrides:
            adjusted: list[SlopeFeatureRecord] = []
            for rec in records:
                payload = rec.to_dict()
                if elevation_offset_m != 0.0:
                    payload["base_elevation_m"] = float(payload["base_elevation_m"]) + elevation_offset_m
                for field_name, val in overrides.items():
                    if field_name in TELEMETRY_FIELDS:
                        payload[field_name] = float(val)
                adjusted.append(SlopeFeatureRecord(**payload))
            records = adjusted

        normalizer = SlopeWelfordNormalizer(TELEMETRY_FIELDS)
        return normalizer.fit_transform(records)

    def merge_stream_chunks(
        self,
        chunk_a: Iterable[SlopeFeatureRecord],
        chunk_b: Iterable[SlopeFeatureRecord],
    ) -> dict[str, Any]:
        """Compute merged Welford statistics across two independent telemetry chunks."""
        stats_a = {f: WelfordRunningStat(f) for f in TELEMETRY_FIELDS}
        stats_b = {f: WelfordRunningStat(f) for f in TELEMETRY_FIELDS}
        for slope in chunk_a:
            for f in TELEMETRY_FIELDS:
                stats_a[f].update(slope.metric_value(f))
        for slope in chunk_b:
            for f in TELEMETRY_FIELDS:
                stats_b[f].update(slope.metric_value(f))
        merged = {f: stats_a[f].merge(stats_b[f]).snapshot().to_dict() for f in TELEMETRY_FIELDS}
        return merged
