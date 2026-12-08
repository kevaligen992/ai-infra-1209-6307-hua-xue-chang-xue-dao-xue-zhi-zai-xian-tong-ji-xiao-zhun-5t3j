"""Public facade for Welford online slope telemetry standardization."""

from .contracts import (
    TELEMETRY_FIELDS,
    FeatureStats,
    NormalizationBatchResult,
    NormalizedSlopeVector,
    SlopeFeatureRecord,
)
from .service import SlopeNormalizationService

__all__ = [
    "TELEMETRY_FIELDS",
    "FeatureStats",
    "NormalizationBatchResult",
    "NormalizedSlopeVector",
    "SlopeFeatureRecord",
    "SlopeNormalizationService",
]
