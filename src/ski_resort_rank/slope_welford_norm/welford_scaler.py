"""Numerically stable single-pass Welford mean/variance engine for trail telemetry."""

from __future__ import annotations

import math
from typing import Iterable

from .contracts import (
    TELEMETRY_FIELDS,
    FeatureStats,
    NormalizationBatchResult,
    NormalizedSlopeVector,
    SlopeFeatureRecord,
)

ZERO_STD_EPS = 1e-12


class WelfordRunningStat:
    """Single-pass online mean and M2 accumulator immune to catastrophic cancellation."""

    def __init__(self, field_name: str) -> None:
        self.field_name = field_name
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.min_value = math.inf
        self.max_value = -math.inf

    def update(self, value: float) -> None:
        """Incorporate a single finite numeric observation in O(1) time and memory."""
        if not math.isfinite(value):
            raise ValueError(f"Non-finite observation for '{self.field_name}': {value!r}")
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2
        if value < self.min_value:
            self.min_value = value
        if value > self.max_value:
            self.max_value = value

    def merge(self, other: WelfordRunningStat) -> WelfordRunningStat:
        """Combine two Welford accumulators using Chan's parallel variance update."""
        if self.field_name != other.field_name:
            raise ValueError(
                f"Cannot merge stats for different fields: {self.field_name} vs {other.field_name}"
            )
        merged = WelfordRunningStat(self.field_name)
        if self.count == 0 and other.count == 0:
            return merged
        if self.count == 0:
            merged.count = other.count
            merged.mean = other.mean
            merged.m2 = other.m2
            merged.min_value = other.min_value
            merged.max_value = other.max_value
            return merged
        if other.count == 0:
            merged.count = self.count
            merged.mean = self.mean
            merged.m2 = self.m2
            merged.min_value = self.min_value
            merged.max_value = self.max_value
            return merged

        total = self.count + other.count
        delta = other.mean - self.mean
        merged.count = total
        merged.mean = self.mean + delta * (other.count / total)
        merged.m2 = self.m2 + other.m2 + (delta * delta) * (self.count * other.count / total)
        merged.min_value = min(self.min_value, other.min_value)
        merged.max_value = max(self.max_value, other.max_value)
        return merged

    def snapshot(self) -> FeatureStats:
        """Export finalized statistics with zero-variance guard."""
        if self.count == 0:
            return FeatureStats(
                field_name=self.field_name,
                count=0,
                mean=0.0,
                variance=0.0,
                std=0.0,
                min_value=0.0,
                max_value=0.0,
                is_constant=True,
            )
        variance = max(0.0, self.m2 / self.count)
        std = math.sqrt(variance)
        is_constant = std <= ZERO_STD_EPS
        return FeatureStats(
            field_name=self.field_name,
            count=self.count,
            mean=self.mean,
            variance=0.0 if is_constant else variance,
            std=0.0 if is_constant else std,
            min_value=self.min_value,
            max_value=self.max_value,
            is_constant=is_constant,
        )


class SlopeWelfordNormalizer:
    """Multi-feature single-pass Welford standardizer for ski slope telemetry."""

    def __init__(self, fields: tuple[str, ...] = TELEMETRY_FIELDS) -> None:
        self.fields = fields
        self._accumulators: dict[str, WelfordRunningStat] = {
            name: WelfordRunningStat(name) for name in fields
        }

    def partial_fit(self, slopes: Iterable[SlopeFeatureRecord]) -> dict[str, FeatureStats]:
        """Update running statistics with additional slope records in a single pass."""
        for slope in slopes:
            for field_name in self.fields:
                self._accumulators[field_name].update(slope.metric_value(field_name))
        return self.stats()

    def stats(self) -> dict[str, FeatureStats]:
        return {name: acc.snapshot() for name, acc in self._accumulators.items()}

    def transform(self, slopes: Iterable[SlopeFeatureRecord]) -> NormalizationBatchResult:
        """Standardize slope telemetry using current Welford stats without zero division."""
        slope_list = list(slopes)
        current_stats = self.stats()
        constant_names = tuple(
            name for name in self.fields if current_stats[name].is_constant
        )
        diagnostics: list[str] = [
            f"CONSTANT_FEATURE:{name}" for name in constant_names
        ]

        vectors: list[NormalizedSlopeVector] = []
        for slope in slope_list:
            z_map: dict[str, float] = {}
            for field_name in self.fields:
                st = current_stats[field_name]
                raw_val = slope.metric_value(field_name)
                if st.is_constant or st.std <= ZERO_STD_EPS:
                    z_map[field_name] = 0.0
                else:
                    z_map[field_name] = (raw_val - st.mean) / st.std
            vectors.append(
                NormalizedSlopeVector(
                    slope=slope,
                    z_scores=z_map,
                    constant_fields=constant_names,
                )
            )
        return NormalizationBatchResult(
            vectors=tuple(vectors),
            feature_stats=current_stats,
            diagnostics=tuple(diagnostics),
        )

    def fit_transform(self, slopes: Iterable[SlopeFeatureRecord]) -> NormalizationBatchResult:
        """Fit fresh single-pass Welford stats on slopes and return standardized vectors."""
        slope_list = list(slopes)
        self._accumulators = {name: WelfordRunningStat(name) for name in self.fields}
        self.partial_fit(slope_list)
        return self.transform(slope_list)
