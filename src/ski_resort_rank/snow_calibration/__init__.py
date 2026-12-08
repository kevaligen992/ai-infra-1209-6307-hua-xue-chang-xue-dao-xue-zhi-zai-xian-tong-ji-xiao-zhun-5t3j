"""Public facade for fixed-catalog streaming snow calibration and policy-bound publish receipts."""

from .contracts import (
    CALIBRATION_POLICY_KEY,
    CANONICAL_UNITS,
    CalibrationBasis,
    CalibrationPublishReceipt,
    ObservationGap,
    SnowObservation,
    ZoneSnowQuality,
)
from .engine import SnowCalibrationEngine
from .service import (
    SnowCalibrationService,
    cross_check_receipt_against_score,
    extract_calibration_binding,
    verify_calibration_receipt,
)

__all__ = [
    "CALIBRATION_POLICY_KEY",
    "CANONICAL_UNITS",
    "CalibrationBasis",
    "CalibrationPublishReceipt",
    "ObservationGap",
    "SnowObservation",
    "ZoneSnowQuality",
    "SnowCalibrationEngine",
    "SnowCalibrationService",
    "cross_check_receipt_against_score",
    "extract_calibration_binding",
    "verify_calibration_receipt",
]
