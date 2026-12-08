"""Service facade for ski zone diversity scattering and exact quota conservation."""

from __future__ import annotations

from typing import Sequence

from ski_resort_rank.groom_window_rerank.contracts import GroomRerankResult
from ski_resort_rank.slope_policy_vault.contracts import RankingPolicySnapshot
from ski_resort_rank.slope_policy_vault.service import SlopePolicyVaultService

from .contracts import (
    DiversityAuditMetrics,
    DiversityMixResult,
    DiversitySlotItem,
    QuotaAllocationPlan,
)
from .quota_mixer import (
    allocate_largest_remainder_quotas,
    audit_diversity_slate,
    mix_slate_with_quotas,
)


class ZoneDiversityMixService:
    """Applies Hamilton largest-remainder quotas and sliding-window anti-streak scattering."""

    def __init__(self, policy_vault: SlopePolicyVaultService | None = None) -> None:
        self._policy_vault = policy_vault

    def _resolve_policy(self, policy: RankingPolicySnapshot | None) -> RankingPolicySnapshot:
        if policy is not None:
            return policy
        if self._policy_vault is None:
            raise ValueError("Policy snapshot or SlopePolicyVaultService is required.")
        return self._policy_vault.get_active_policy()

    def allocate_quotas(
        self,
        total_slots: int,
        bucket_shares: dict[str, float],
    ) -> QuotaAllocationPlan:
        """Compute exact largest-remainder slot quotas for zones or difficulty buckets."""
        return allocate_largest_remainder_quotas(total_slots, bucket_shares)

    def mix_trails(
        self,
        rerank_result: GroomRerankResult,
        target_slots: int,
        policy: RankingPolicySnapshot | None = None,
    ) -> DiversityMixResult:
        """Scatter reranked trails across ski zones and difficulty tiers under active policy."""
        active_policy = self._resolve_policy(policy)
        payload = active_policy.payload
        zone_shares = dict(payload.get("zone_quota_shares") or {})
        diff_shares = dict(payload.get("difficulty_quota_shares") or {})
        zone_win = int(payload.get("sliding_window_zone_size", 2))
        max_zone = int(payload.get("sliding_window_max_same_zone", 1))
        diff_win = int(payload.get("sliding_window_difficulty_size", 3))
        max_diff = int(payload.get("sliding_window_max_same_difficulty", 2))

        if rerank_result.ood_rejected:
            empty_zone = allocate_largest_remainder_quotas(0, zone_shares)
            empty_diff = allocate_largest_remainder_quotas(0, diff_shares)
            empty_audit = audit_diversity_slate(
                slate=(),
                target_slots=target_slots,
                zone_quota_plan=empty_zone,
                difficulty_quota_plan=empty_diff,
                zone_window_size=zone_win,
                max_same_zone=max_zone,
                difficulty_window_size=diff_win,
                max_same_difficulty=max_diff,
            )
            return DiversityMixResult(
                request_id=rerank_result.request_id,
                policy_version=active_policy.version,
                config_hash=active_policy.config_hash,
                ood_rejected=True,
                zone_quota_plan=empty_zone,
                difficulty_quota_plan=empty_diff,
                slate=(),
                audit=empty_audit,
                reason_codes=("OOD_REJECTED_EMPTY_SLATE",),
            )

        slate, zone_plan, diff_plan, audit, reason_codes = mix_slate_with_quotas(
            candidates=rerank_result.items,
            target_slots=target_slots,
            zone_shares=zone_shares,
            difficulty_shares=diff_shares,
            zone_window_size=zone_win,
            max_same_zone=max_zone,
            difficulty_window_size=diff_win,
            max_same_difficulty=max_diff,
        )
        return DiversityMixResult(
            request_id=rerank_result.request_id,
            policy_version=active_policy.version,
            config_hash=active_policy.config_hash,
            ood_rejected=False,
            zone_quota_plan=zone_plan,
            difficulty_quota_plan=diff_plan,
            slate=slate,
            audit=audit,
            reason_codes=reason_codes,
        )

    def audit_slate(
        self,
        slate: Sequence[DiversitySlotItem],
        target_slots: int,
        zone_shares: dict[str, float],
        difficulty_shares: dict[str, float],
        zone_window_size: int = 2,
        max_same_zone: int = 1,
    ) -> DiversityAuditMetrics:
        """Independently verify diversity and quota conservation over an assembled slate."""
        zone_plan = allocate_largest_remainder_quotas(target_slots, zone_shares)
        diff_plan = allocate_largest_remainder_quotas(target_slots, difficulty_shares)
        return audit_diversity_slate(
            slate=slate,
            target_slots=target_slots,
            zone_quota_plan=zone_plan,
            difficulty_quota_plan=diff_plan,
            zone_window_size=zone_window_size,
            max_same_zone=max_same_zone,
        )
