"""Policy payload validation, canonical merging, diffing, and WAL ledger binding."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

from ski_resort_rank.core.resort_wal_store import (
    ResortWalLedger,
    StoredPolicyRevision,
    canonical_payload_hash,
)

from .contracts import (
    DEFAULT_POLICY_PAYLOAD,
    PolicyDiffSummary,
    RankingPolicySnapshot,
)


def deep_merge_policy(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge a policy patch onto a deep copy of base, replacing list fields."""
    merged = copy.deepcopy(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge_policy(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def validate_policy_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate ranking policy invariants and return a normalized deep copy."""
    normalized = deep_merge_policy(DEFAULT_POLICY_PAYLOAD, payload)

    temp = float(normalized.get("calibration_temperature", 1.0))
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"calibration_temperature must be > 0, got {temp!r}")
    normalized["calibration_temperature"] = temp

    half_life = float(normalized.get("powder_freshness_half_life_hours", 6.0))
    if not math.isfinite(half_life) or half_life <= 0.0:
        raise ValueError(f"powder_freshness_half_life_hours must be > 0, got {half_life!r}")
    normalized["powder_freshness_half_life_hours"] = half_life

    decay_boost = float(normalized.get("powder_decay_boost", 0.42))
    if not math.isfinite(decay_boost) or decay_boost < 0.0:
        raise ValueError(f"powder_decay_boost must be >= 0, got {decay_boost!r}")
    normalized["powder_decay_boost"] = decay_boost

    penalty = float(normalized.get("closure_penalty_factor", 0.02))
    if not math.isfinite(penalty) or not (0.0 <= penalty <= 1.0):
        raise ValueError(f"closure_penalty_factor must be within [0, 1], got {penalty!r}")
    normalized["closure_penalty_factor"] = penalty

    for quota_key in ("zone_quota_shares", "difficulty_quota_shares"):
        shares = normalized.get(quota_key)
        if not isinstance(shares, dict) or not shares:
            raise ValueError(f"{quota_key} must be a non-empty mapping.")
        cleaned_shares: dict[str, float] = {}
        total_weight = 0.0
        for bucket, weight in shares.items():
            val = float(weight)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{quota_key}[{bucket}] must be finite and >= 0.")
            cleaned_shares[str(bucket)] = val
            total_weight += val
        if total_weight <= 0.0:
            raise ValueError(f"{quota_key} total share weight must be > 0.")
        normalized[quota_key] = cleaned_shares

    ood = normalized.get("ood_envelope", {})
    if float(ood["min_elevation_m"]) >= float(ood["max_elevation_m"]):
        raise ValueError("ood_envelope min_elevation_m must be < max_elevation_m.")
    if float(ood["min_pitch_deg"]) >= float(ood["max_pitch_deg"]):
        raise ValueError("ood_envelope min_pitch_deg must be < max_pitch_deg.")

    windows = normalized.get("closure_windows", [])
    if not isinstance(windows, list):
        raise ValueError("closure_windows must be a list.")
    normalized["closure_windows"] = copy.deepcopy(windows)
    return normalized


def compute_policy_diff(
    previous_version: int,
    previous_payload: dict[str, Any],
    new_version: int,
    new_payload: dict[str, Any],
) -> PolicyDiffSummary:
    """Compute changed top-level keys and closure window delta between revisions."""
    all_keys = sorted(set(previous_payload.keys()) | set(new_payload.keys()))
    changed = tuple(
        key for key in all_keys if previous_payload.get(key) != new_payload.get(key)
    )
    prev_windows = len(previous_payload.get("closure_windows") or [])
    new_windows = len(new_payload.get("closure_windows") or [])
    return PolicyDiffSummary(
        previous_version=previous_version,
        new_version=new_version,
        changed_keys=changed,
        closure_window_delta=new_windows - prev_windows,
    )


def revision_to_snapshot(rev: StoredPolicyRevision) -> RankingPolicySnapshot:
    """Convert a persisted ledger row into an immutable RankingPolicySnapshot."""
    return RankingPolicySnapshot(
        version=rev.version,
        config_hash=rev.config_hash,
        short_hash=rev.config_hash[:16],
        actor=rev.actor,
        note=rev.note,
        created_utc=rev.created_utc,
        payload=copy.deepcopy(rev.payload),
        restored_from_version=rev.restored_from_version,
    )


class PolicyLedgerEngine:
    """Wraps ResortWalLedger with ski ranking policy validation and canonical hashing."""

    def __init__(self, db_path: str | Path) -> None:
        self.ledger = ResortWalLedger(db_path)

    @property
    def storage_info(self):
        return self.ledger.storage_info

    def journal_mode(self) -> str:
        return self.ledger.journal_mode()

    def seed_default(self, payload: dict[str, Any], actor: str = "bootstrap") -> RankingPolicySnapshot:
        validated = validate_policy_payload(payload)
        rev = self.ledger.bootstrap_if_empty(
            initial_payload=validated,
            actor=actor,
            note="initial_resort_policy",
        )
        return revision_to_snapshot(rev)

    def publish(
        self,
        expected_version: int,
        payload: dict[str, Any],
        actor: str,
        note: str,
    ) -> RankingPolicySnapshot:
        validated = validate_policy_payload(payload)
        rev = self.ledger.append_revision_optimistic(
            expected_version=expected_version,
            payload=validated,
            actor=actor,
            note=note,
        )
        return revision_to_snapshot(rev)

    def rollback(
        self,
        expected_version: int,
        target_version: int,
        actor: str,
        note: str,
    ) -> RankingPolicySnapshot:
        rev = self.ledger.rollback_to_version_optimistic(
            expected_version=expected_version,
            target_version=target_version,
            actor=actor,
            note=note,
        )
        return revision_to_snapshot(rev)

    def active(self) -> RankingPolicySnapshot:
        rev = self.ledger.get_active_revision()
        if rev is None:
            raise RuntimeError("Policy ledger has not been seeded yet.")
        return revision_to_snapshot(rev)

    def history(self) -> list[RankingPolicySnapshot]:
        return [revision_to_snapshot(r) for r in self.ledger.list_revisions()]

    @staticmethod
    def compute_hash(payload: dict[str, Any]) -> str:
        return canonical_payload_hash(validate_policy_payload(payload))
