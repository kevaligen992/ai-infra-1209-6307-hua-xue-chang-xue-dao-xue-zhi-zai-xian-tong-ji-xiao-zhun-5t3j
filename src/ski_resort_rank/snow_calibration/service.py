"""Service facade: fixed-catalog calibration streaming and policy-vault publication with receipts."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

from ski_resort_rank.core.resort_wal_store import (
    StalePolicyVersionError,
    canonical_payload_hash,
)
from ski_resort_rank.slope_policy_vault.service import SlopePolicyVaultService

from .contracts import (
    CALIBRATION_POLICY_KEY,
    CalibrationBasis,
    CalibrationPublishReceipt,
    ObservationGap,
    SnowObservation,
)
from .engine import SnowCalibrationEngine


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_calibration_policy_patch(basis: CalibrationBasis) -> dict[str, Any]:
    """Embed the canonical basis under the policy's dedicated calibration key."""
    return {CALIBRATION_POLICY_KEY: basis.to_dict()}


def extract_calibration_binding(policy_snapshot: Any) -> dict[str, Any] | None:
    """Return the online score -> calibration evidence binding carried by a policy snapshot.

    Every ranking response is computed under one active policy snapshot. The binding
    exposes the calibration basis digest embedded in that snapshot, so an operator can
    cross-check a publish receipt against the exact evidence behind live scores.
    Returns ``None`` when the active policy predates snow calibration publication.
    """
    payload = getattr(policy_snapshot, "payload", None)
    if not isinstance(payload, dict):
        return None
    basis = payload.get(CALIBRATION_POLICY_KEY)
    if not isinstance(basis, dict) or not basis:
        return None
    return {
        "policy_version": getattr(policy_snapshot, "version"),
        "config_hash": getattr(policy_snapshot, "config_hash"),
        "basis_digest": str(basis.get("basis_digest", "")),
        "catalog_digest": str(basis.get("catalog_digest", "")),
        "observed_batch_ids": tuple(basis.get("observed_batch_ids", ())),
        "gap_count": len(basis.get("gaps", ())),
        "metrics": tuple(basis.get("metrics", ())),
        "canonical_units": dict(basis.get("canonical_units", {})),
    }


def verify_calibration_receipt(
    receipt: CalibrationPublishReceipt | dict[str, Any],
    vault: SlopePolicyVaultService,
    expected_basis_digest: str | None = None,
) -> dict[str, Any]:
    """Independently verify that a receipt matches the online policy and its evidence base.

    This is the operational counterpart of "the receipt must let ops audit what the
    online scores are based on": it recomputes hashes from live data instead of
    trusting receipt fields.
    """
    receipt_dict = receipt.to_dict() if isinstance(receipt, CalibrationPublishReceipt) else dict(receipt)
    active = vault.get_active_policy()
    online_basis = active.payload.get(CALIBRATION_POLICY_KEY) or {}
    online_digest = str(online_basis.get("basis_digest", ""))
    recomputed_policy_hash = canonical_payload_hash(active.payload)
    # The basis digest covers every evidence field except the digest itself.
    evidence_without_digest = {
        key: value for key, value in online_basis.items() if key != "basis_digest"
    }

    checks = {
        "receipt_version_matches_online": receipt_dict["policy_version"] == active.version,
        "receipt_hash_matches_online": receipt_dict["config_hash"] == active.config_hash,
        "online_hash_recomputes": recomputed_policy_hash == active.config_hash,
        "basis_digest_matches_online": receipt_dict["basis_digest"] == online_digest,
        "catalog_digest_matches_online": receipt_dict["catalog_digest"]
        == str(online_basis.get("catalog_digest", "")),
        "basis_evidence_is_canonical": canonical_payload_hash(evidence_without_digest)
        == online_digest,
    }
    if expected_basis_digest is not None:
        checks["expected_basis_digest_matches"] = online_digest == expected_basis_digest
    checks["verified"] = all(checks.values())
    checks["online_policy_version"] = active.version
    checks["online_config_hash"] = active.config_hash
    checks["online_basis_digest"] = online_digest
    return checks


def cross_check_receipt_against_score(
    receipt: CalibrationPublishReceipt | dict[str, Any],
    rank_response: dict[str, Any],
) -> dict[str, Any]:
    """Verify that a publish receipt matches the policy version backing a live ranking response.

    This closes the operational loop "the receipt must let ops audit what online scores
    are based on": a ranking response carries the active policy version/config hash and
    its embedded calibration binding, while the receipt carries the same identifiers plus
    the basis digest. All three must agree.
    """
    receipt_dict = receipt.to_dict() if isinstance(receipt, CalibrationPublishReceipt) else dict(receipt)
    policy_info = rank_response.get("policy", {})
    calibration = rank_response.get("calibration_binding") or {}
    checks = {
        "receipt_version_matches_score_policy": receipt_dict["policy_version"]
        == policy_info.get("version"),
        "receipt_hash_matches_score_policy": receipt_dict["config_hash"]
        == policy_info.get("config_hash"),
        "score_binding_basis_matches_receipt": calibration.get("basis_digest")
        == receipt_dict["basis_digest"],
        "score_binding_hash_matches_receipt": calibration.get("config_hash")
        == receipt_dict["config_hash"],
        "score_catalog_matches_receipt": calibration.get("catalog_digest")
        == receipt_dict["catalog_digest"],
    }
    checks["verified"] = all(checks.values())
    return checks


class SnowCalibrationService:
    """Orchestrates streaming calibration over a fixed catalog and policy-bound publication."""

    def __init__(
        self,
        catalog_slopes: Sequence[dict[str, Any] | Any],
        policy_vault: SlopePolicyVaultService,
    ) -> None:
        if policy_vault is None:
            raise ValueError("SnowCalibrationService requires a SlopePolicyVaultService for publication.")
        self._policy_vault = policy_vault
        self._catalog = list(catalog_slopes)
        self._engine = SnowCalibrationEngine(self._catalog)
        self._ingest_notices: list[ObservationGap] = []

    # ------------------------------------------------------------------ streaming
    def ingest_observations(
        self,
        observations: Iterable[dict[str, Any] | SnowObservation],
        close_after: bool = False,
    ) -> list[ObservationGap]:
        """Stream a telemetry chunk through the fixed-catalog fold without retaining raw rows."""
        notices = self._engine.ingest(observations, close_after=close_after)
        self._ingest_notices.extend(notices)
        return notices

    def close_batch(self, batch_id: str) -> None:
        self._engine.close_batch(batch_id)

    def retract_batch(self, batch_id: str) -> list[ObservationGap]:
        gaps = self._engine.retract_batch(batch_id)
        self._ingest_notices.extend(gaps)
        return gaps

    def current_basis(self) -> CalibrationBasis:
        return self._engine.build_basis()

    def memory_telemetry(self) -> dict[str, Any]:
        return {
            "catalog_slope_count": len(self._engine.catalog_slope_ids),
            "metric_count": len(self._engine.metrics),
            "baseline_state_bytes": self._engine.baseline_state_bytes,
            "peak_state_bytes": self._engine.peak_state_bytes,
            "current_state_bytes": self._engine.state_byte_estimate(),
            "memory_growth_ratio": round(self._engine.memory_growth_ratio, 6),
            "accepted_observation_count": self._engine.accepted_observation_count,
            "retracted_observation_count": self._engine.retracted_observation_count,
            "duplicate_observation_count": self._engine.duplicate_observation_count,
            "rejected_observation_count": self._engine.rejected_observation_count,
        }

    # ------------------------------------------------------------------ publication
    def publish_calibration(
        self,
        expected_version: int | None = None,
        actor: str = "snow_calibration",
        note: str = "snow_calibration_update",
    ) -> tuple[CalibrationPublishReceipt, CalibrationBasis]:
        """Publish the current calibration basis through the existing optimistic-lock policy entry."""
        basis = self._engine.build_basis()
        observed_cells = sum(
            1
            for metric in basis.metrics
            for stats in basis.slope_stats[metric].values()
            if stats["count"] > 0
        )
        if observed_cells == 0:
            raise ValueError(
                "Refusing to publish an empty calibration basis: no accepted observations for the catalog."
            )

        if expected_version is None:
            expected_version = self._policy_vault.get_active_policy().version
        previous = self._policy_vault.get_active_policy()
        patch = build_calibration_policy_patch(basis)
        snapshot, event = self._policy_vault.publish_policy(
            expected_version=expected_version,
            updates=patch,
            actor=actor,
            note=note,
        )

        receipt = CalibrationPublishReceipt(
            receipt_id=f"CAL-{snapshot.version:03d}-{snapshot.short_hash[:8]}-{basis.basis_digest[:8]}",
            status="published",
            policy_version=snapshot.version,
            config_hash=snapshot.config_hash,
            short_hash=snapshot.short_hash,
            basis_digest=basis.basis_digest,
            catalog_digest=basis.catalog_digest,
            catalog_slope_count=len(basis.catalog_slope_ids),
            metrics=basis.metrics,
            canonical_units=dict(basis.canonical_units),
            observed_batch_ids=basis.observed_batch_ids,
            accepted_observation_count=self._engine.accepted_observation_count,
            retracted_observation_count=self._engine.retracted_observation_count,
            gap_count=len(basis.gaps),
            peak_state_bytes=self._engine.peak_state_bytes,
            baseline_state_bytes=self._engine.baseline_state_bytes,
            memory_growth_ratio=self._engine.memory_growth_ratio,
            actor=actor,
            note=note,
            event_type=event.event_type,
            previous_version=previous.version,
            previous_hash=previous.config_hash,
            changed_keys=event.changed_keys,
            published_utc=_utc_now_iso(),
        )
        return receipt, basis

    def verify_receipt(
        self,
        receipt: CalibrationPublishReceipt | dict[str, Any],
        expected_basis_digest: str | None = None,
    ) -> dict[str, Any]:
        return verify_calibration_receipt(
            receipt,
            self._policy_vault,
            expected_basis_digest=expected_basis_digest,
        )

    @staticmethod
    def translate_stale_error(exc: StalePolicyVersionError) -> dict[str, Any]:
        return {
            "error": exc.reason_code,
            "message": str(exc),
            "expected_version": exc.expected_version,
            "actual_version": exc.actual_version,
        }
