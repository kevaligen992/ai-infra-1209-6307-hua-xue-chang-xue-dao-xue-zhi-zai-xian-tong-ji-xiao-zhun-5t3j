"""Data contracts for final trail slate journal entries, compliance checks, and atomic export."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ClosureComplianceAudit:
    """Verification report checking that no hard-closed trail leaked into the final slate."""

    compliant: bool
    dropped_closed_count: int
    demoted_count: int
    malformed_window_count: int
    leaked_closed_ids: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "compliant": self.compliant,
            "dropped_closed_count": self.dropped_closed_count,
            "demoted_count": self.demoted_count,
            "malformed_window_count": self.malformed_window_count,
            "leaked_closed_ids": list(self.leaked_closed_ids),
        }


@dataclass(frozen=True)
class SkiRankJournalEntry:
    """Full audit record binding a skier's final trail slate to active policy snapshot metadata."""

    entry_id: str
    request_id: str
    skier_id: str
    evaluation_utc: str
    policy_version: int
    config_hash: str
    ood_rejected: bool
    ood_reasons: tuple[str, ...]
    degraded_context: bool
    context_diagnostic_codes: tuple[str, ...]
    slate_count: int
    consecutive_same_zone_pairs: int
    zone_quota_conserved: bool
    closure_audit: ClosureComplianceAudit
    slate: tuple[dict[str, Any], ...]
    zone_quotas: dict[str, int]
    actual_zone_counts: dict[str, int]
    recorded_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "request_id": self.request_id,
            "skier_id": self.skier_id,
            "evaluation_utc": self.evaluation_utc,
            "policy_version": self.policy_version,
            "config_hash": self.config_hash,
            "ood_rejected": self.ood_rejected,
            "ood_reasons": list(self.ood_reasons),
            "degraded_context": self.degraded_context,
            "context_diagnostic_codes": list(self.context_diagnostic_codes),
            "slate_count": self.slate_count,
            "consecutive_same_zone_pairs": self.consecutive_same_zone_pairs,
            "zone_quota_conserved": self.zone_quota_conserved,
            "closure_audit": self.closure_audit.to_dict(),
            "zone_quotas": dict(self.zone_quotas),
            "actual_zone_counts": dict(self.actual_zone_counts),
            "recorded_utc": self.recorded_utc,
            "slate": list(self.slate),
        }


@dataclass(frozen=True)
class SkiRankJournalSummary:
    """Snapshot-bound aggregate summary across all journal entries under the active policy."""

    policy_version: int
    config_hash: str
    total_entries: int
    ood_rejected_entries: int
    degraded_context_entries: int
    compliant_entries: int
    total_consecutive_zone_violations: int
    all_quotas_conserved: bool
    zone_totals: dict[str, int]
    entry_ids: tuple[str, ...]
    cache_hit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_version": self.policy_version,
            "config_hash": self.config_hash,
            "total_entries": self.total_entries,
            "ood_rejected_entries": self.ood_rejected_entries,
            "degraded_context_entries": self.degraded_context_entries,
            "compliant_entries": self.compliant_entries,
            "total_consecutive_zone_violations": self.total_consecutive_zone_violations,
            "all_quotas_conserved": self.all_quotas_conserved,
            "zone_totals": dict(self.zone_totals),
            "entry_ids": list(self.entry_ids),
            "cache_hit": self.cache_hit,
        }


@dataclass(frozen=True)
class JournalExportReceipt:
    """Receipt returned after atomically exporting the audit journal JSON file."""

    requested_path: str
    resolved_path: str
    fallback_used: bool
    reason_code: str | None
    policy_version: int
    config_hash: str
    exported_entries: int
    payload_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_path": self.requested_path,
            "resolved_path": self.resolved_path,
            "fallback_used": self.fallback_used,
            "reason_code": self.reason_code,
            "policy_version": self.policy_version,
            "config_hash": self.config_hash,
            "exported_entries": self.exported_entries,
            "payload_sha256": self.payload_sha256,
        }
