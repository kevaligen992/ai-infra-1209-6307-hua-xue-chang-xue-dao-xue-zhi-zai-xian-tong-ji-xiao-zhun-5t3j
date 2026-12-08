"""Service facade for journal auditing, policy-bound summary caching, and atomic JSON export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ski_resort_rank.groom_window_rerank.contracts import GroomRerankResult
from ski_resort_rank.powder_fine_ranker.contracts import FineRankResult
from ski_resort_rank.skier_ctx_prep.contracts import PreparedSkierContext
from ski_resort_rank.slope_policy_vault.contracts import (
    PolicyInvalidationEvent,
    RankingPolicySnapshot,
)
from ski_resort_rank.slope_policy_vault.service import SlopePolicyVaultService
from ski_resort_rank.zone_diversity_mix.contracts import DiversityMixResult

from .contracts import (
    JournalExportReceipt,
    SkiRankJournalEntry,
    SkiRankJournalSummary,
)
from .exporter_engine import (
    aggregate_journal_summary,
    build_journal_entry,
    write_journal_export_atomic,
)


class SkiRankJournalService:
    """Maintains snapshot-bound audit records, invalidates summary cache on policy shifts, and exports JSON."""

    MODULE_NAME = "ski_rank_journal"

    def __init__(self, policy_vault: SlopePolicyVaultService | None = None) -> None:
        self._policy_vault = policy_vault
        self._entries_by_hash: dict[str, list[SkiRankJournalEntry]] = {}
        self._summary_cache: dict[str, SkiRankJournalSummary] = {}
        self._bound_config_hash: str = ""
        self._invalidation_count: int = 0
        self._cache_hits: int = 0
        self._cache_misses: int = 0
        if self._policy_vault is not None:
            self._bound_config_hash = self._policy_vault.get_active_policy().config_hash
            self._policy_vault.register_invalidation_listener(
                self.MODULE_NAME,
                self.on_policy_invalidated,
            )

    def on_policy_invalidated(self, event: PolicyInvalidationEvent) -> None:
        """Clear cached summary snapshots when policy version or hash changes."""
        self._summary_cache.clear()
        self._bound_config_hash = event.new_hash
        self._invalidation_count += 1

    def cache_stats(self) -> dict[str, Any]:
        return {
            "module": self.MODULE_NAME,
            "bound_config_hash": self._bound_config_hash,
            "cached_entries": len(self._summary_cache),
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "invalidation_count": self._invalidation_count,
        }

    def _resolve_policy(self, policy: RankingPolicySnapshot | None) -> RankingPolicySnapshot:
        if policy is not None:
            return policy
        if self._policy_vault is None:
            raise ValueError("Policy snapshot or SlopePolicyVaultService is required.")
        active = self._policy_vault.get_active_policy()
        if active.config_hash != self._bound_config_hash:
            self._summary_cache.clear()
            self._bound_config_hash = active.config_hash
            self._invalidation_count += 1
        return active

    def record_slate(
        self,
        prepared_ctx: PreparedSkierContext,
        fine_result: FineRankResult,
        rerank_result: GroomRerankResult,
        diversity_result: DiversityMixResult,
        policy: RankingPolicySnapshot | None = None,
    ) -> SkiRankJournalEntry:
        """Record an audited final trail slate bound to the active policy config_hash."""
        active_policy = self._resolve_policy(policy)
        entry = build_journal_entry(
            prepared_ctx=prepared_ctx,
            fine_result=fine_result,
            rerank_result=rerank_result,
            diversity_result=diversity_result,
            policy=active_policy,
        )
        bucket = self._entries_by_hash.setdefault(active_policy.config_hash, [])
        existing_idx = next(
            (i for i, item in enumerate(bucket) if item.entry_id == entry.entry_id),
            None,
        )
        if existing_idx is not None:
            bucket[existing_idx] = entry
        else:
            bucket.append(entry)
        self._summary_cache.pop(active_policy.config_hash, None)
        return entry

    def get_entries(self, policy: RankingPolicySnapshot | None = None) -> list[SkiRankJournalEntry]:
        """Return all recorded journal entries for the active policy snapshot."""
        active_policy = self._resolve_policy(policy)
        return list(self._entries_by_hash.get(active_policy.config_hash, ()))

    def get_summary(self, policy: RankingPolicySnapshot | None = None) -> SkiRankJournalSummary:
        """Return cached policy-bound summary or compute and cache it freshly."""
        active_policy = self._resolve_policy(policy)
        key = active_policy.config_hash
        if key in self._summary_cache:
            self._cache_hits += 1
            cached = self._summary_cache[key]
            return SkiRankJournalSummary(
                policy_version=cached.policy_version,
                config_hash=cached.config_hash,
                total_entries=cached.total_entries,
                ood_rejected_entries=cached.ood_rejected_entries,
                degraded_context_entries=cached.degraded_context_entries,
                compliant_entries=cached.compliant_entries,
                total_consecutive_zone_violations=cached.total_consecutive_zone_violations,
                all_quotas_conserved=cached.all_quotas_conserved,
                zone_totals=dict(cached.zone_totals),
                entry_ids=cached.entry_ids,
                cache_hit=True,
            )

        self._cache_misses += 1
        entries = self._entries_by_hash.get(key, [])
        summary = aggregate_journal_summary(entries, active_policy, cache_hit=False)
        self._summary_cache[key] = summary
        return summary

    def export_journal_atomic(
        self,
        output_path: str | Path,
        policy: RankingPolicySnapshot | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> JournalExportReceipt:
        """Atomically export active policy journal entries and summary to JSON."""
        active_policy = self._resolve_policy(policy)
        entries = self.get_entries(active_policy)
        summary = self.get_summary(active_policy)
        return write_journal_export_atomic(
            output_path=output_path,
            entries=entries,
            summary=summary,
            policy=active_policy,
            extra_metadata=extra_metadata,
        )
