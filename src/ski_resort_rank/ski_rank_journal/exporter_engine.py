"""Journal entry assembly, closure compliance verification, summary aggregation, and atomic export."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from ski_resort_rank.core.resort_wal_store import (
    atomic_write_json,
    canonical_payload_hash,
)
from ski_resort_rank.groom_window_rerank.contracts import GroomRerankResult
from ski_resort_rank.powder_fine_ranker.contracts import FineRankResult
from ski_resort_rank.skier_ctx_prep.contracts import PreparedSkierContext
from ski_resort_rank.slope_policy_vault.contracts import RankingPolicySnapshot
from ski_resort_rank.zone_diversity_mix.contracts import DiversityMixResult

from .contracts import (
    ClosureComplianceAudit,
    JournalExportReceipt,
    SkiRankJournalEntry,
    SkiRankJournalSummary,
)


def verify_closure_compliance(
    rerank_result: GroomRerankResult,
    diversity_result: DiversityMixResult,
) -> ClosureComplianceAudit:
    """Confirm no hard-closed trail leaked into the final zone-scattered slate."""
    dropped_set = set(rerank_result.dropped_closed_ids)
    slate_ids = {item.slope_id for item in diversity_result.slate}
    leaked = tuple(sorted(dropped_set & slate_ids))
    return ClosureComplianceAudit(
        compliant=(len(leaked) == 0),
        dropped_closed_count=len(rerank_result.dropped_closed_ids),
        demoted_count=len(rerank_result.demoted_slope_ids),
        malformed_window_count=len(rerank_result.malformed_windows),
        leaked_closed_ids=leaked,
    )


def build_journal_entry(
    prepared_ctx: PreparedSkierContext,
    fine_result: FineRankResult,
    rerank_result: GroomRerankResult,
    diversity_result: DiversityMixResult,
    policy: RankingPolicySnapshot,
) -> SkiRankJournalEntry:
    """Compile an immutable final-slate journal record with compliance and diversity metrics."""
    closure_audit = verify_closure_compliance(rerank_result, diversity_result)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    entry_id = f"JRN-{policy.version:03d}-{policy.short_hash[:8]}-{prepared_ctx.context.request_id}"

    return SkiRankJournalEntry(
        entry_id=entry_id,
        request_id=prepared_ctx.context.request_id,
        skier_id=prepared_ctx.context.skier_id,
        evaluation_utc=rerank_result.evaluation_utc,
        policy_version=policy.version,
        config_hash=policy.config_hash,
        ood_rejected=fine_result.ood_check.is_ood,
        ood_reasons=fine_result.ood_check.reason_codes,
        degraded_context=prepared_ctx.degraded,
        context_diagnostic_codes=tuple(d.reason_code for d in prepared_ctx.diagnostics),
        slate_count=len(diversity_result.slate),
        consecutive_same_zone_pairs=diversity_result.audit.consecutive_same_zone_pairs,
        zone_quota_conserved=diversity_result.audit.zone_quota_conserved,
        closure_audit=closure_audit,
        slate=tuple(item.to_dict() for item in diversity_result.slate),
        zone_quotas=dict(diversity_result.zone_quota_plan.quotas),
        actual_zone_counts=dict(diversity_result.audit.actual_zone_counts),
        recorded_utc=now_iso,
    )


def aggregate_journal_summary(
    entries: Sequence[SkiRankJournalEntry],
    policy: RankingPolicySnapshot,
    cache_hit: bool = False,
) -> SkiRankJournalSummary:
    """Compute policy-bound aggregate statistics across recorded trail slates."""
    ood_count = 0
    degraded_count = 0
    compliant_count = 0
    consecutive_violations = 0
    all_conserved = True
    zone_counter: Counter[str] = Counter()

    for entry in entries:
        if entry.ood_rejected:
            ood_count += 1
        if entry.degraded_context:
            degraded_count += 1
        if entry.closure_audit.compliant:
            compliant_count += 1
        consecutive_violations += entry.consecutive_same_zone_pairs
        if not entry.zone_quota_conserved:
            all_conserved = False
        for zone_name, count in entry.actual_zone_counts.items():
            zone_counter[zone_name] += count

    return SkiRankJournalSummary(
        policy_version=policy.version,
        config_hash=policy.config_hash,
        total_entries=len(entries),
        ood_rejected_entries=ood_count,
        degraded_context_entries=degraded_count,
        compliant_entries=compliant_count,
        total_consecutive_zone_violations=consecutive_violations,
        all_quotas_conserved=all_conserved,
        zone_totals=dict(sorted(zone_counter.items())),
        entry_ids=tuple(e.entry_id for e in entries),
        cache_hit=cache_hit,
    )


def write_journal_export_atomic(
    output_path: str | Path,
    entries: Sequence[SkiRankJournalEntry],
    summary: SkiRankJournalSummary,
    policy: RankingPolicySnapshot,
    extra_metadata: dict[str, Any] | None = None,
) -> JournalExportReceipt:
    """Atomically write the audit journal JSON report with read-only path fallback."""
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "exported_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "policy": {
            "version": policy.version,
            "config_hash": policy.config_hash,
            "short_hash": policy.short_hash,
            "actor": policy.actor,
            "note": policy.note,
        },
        "summary": summary.to_dict(),
        "entries": [entry.to_dict() for entry in entries],
    }
    if extra_metadata:
        payload["metadata"] = dict(extra_metadata)

    payload_digest = canonical_payload_hash(payload)
    storage_info = atomic_write_json(output_path, payload, indent=2)

    return JournalExportReceipt(
        requested_path=storage_info.requested_path,
        resolved_path=storage_info.resolved_path,
        fallback_used=storage_info.fallback_used,
        reason_code=storage_info.reason_code,
        policy_version=policy.version,
        config_hash=policy.config_hash,
        exported_entries=len(entries),
        payload_sha256=payload_digest,
    )
