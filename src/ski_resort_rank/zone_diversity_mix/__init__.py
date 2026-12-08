"""Public facade for ski zone sliding-window diversity scatter and largest-remainder quotas."""

from .contracts import (
    DiversityAuditMetrics,
    DiversityMixResult,
    DiversitySlotItem,
    QuotaAllocationPlan,
)
from .service import ZoneDiversityMixService

__all__ = [
    "DiversityAuditMetrics",
    "DiversityMixResult",
    "DiversitySlotItem",
    "QuotaAllocationPlan",
    "ZoneDiversityMixService",
]
