"""Service facade for grooming/wind window reranking with policy-bound cache invalidation."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

from ski_resort_rank.powder_fine_ranker.contracts import FineRankResult
from ski_resort_rank.slope_policy_vault.contracts import (
    PolicyInvalidationEvent,
    RankingPolicySnapshot,
)
from ski_resort_rank.slope_policy_vault.service import SlopePolicyVaultService

from .contracts import BatchRerankRequest, ClosureWindow, GroomRerankResult
from .window_scheduler import (
    is_in_half_open_window,
    parse_closure_windows,
    parse_utc_timestamp,
    rerank_isolated_request,
    rerank_padded_batch,
)


class GroomWindowRerankService:
    """Applies half-open UTC closure windows, freshness decay, and batch-invariant reranking."""

    MODULE_NAME = "groom_window_rerank"

    def __init__(self, policy_vault: SlopePolicyVaultService | None = None) -> None:
        self._policy_vault = policy_vault
        self._cache: dict[tuple[str, str, str, str], GroomRerankResult] = {}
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
        """Invalidate reranking cache immediately upon policy publish or rollback."""
        self._cache.clear()
        self._bound_config_hash = event.new_hash
        self._invalidation_count += 1

    def cache_stats(self) -> dict[str, Any]:
        return {
            "module": self.MODULE_NAME,
            "bound_config_hash": self._bound_config_hash,
            "cached_entries": len(self._cache),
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
            self._cache.clear()
            self._bound_config_hash = active.config_hash
            self._invalidation_count += 1
        return active

    @staticmethod
    def _input_signature(
        fine_result: FineRankResult,
        extra_windows: Sequence[dict[str, Any] | ClosureWindow] | None,
    ) -> str:
        cands = [
            (c.slope_id, round(c.calibrated_prob, 8), c.last_groomed_utc)
            for c in fine_result.candidates
        ]
        extras = [
            w.to_dict() if isinstance(w, ClosureWindow) else w
            for w in (extra_windows or ())
        ]
        payload = json.dumps(
            {"cands": cands, "ood": fine_result.ood_check.is_ood, "extras": extras},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def _collect_windows(
        self,
        policy: RankingPolicySnapshot,
        extra_closure_windows: Sequence[dict[str, Any] | ClosureWindow] | None,
    ):
        raw_combined: list[dict[str, Any] | ClosureWindow] = list(
            policy.payload.get("closure_windows") or []
        )
        if extra_closure_windows:
            raw_combined.extend(extra_closure_windows)
        return parse_closure_windows(raw_combined)

    def rerank_single(
        self,
        fine_result: FineRankResult,
        evaluation_utc: str,
        extra_closure_windows: Sequence[dict[str, Any] | ClosureWindow] | None = None,
        policy: RankingPolicySnapshot | None = None,
    ) -> GroomRerankResult:
        """Rerank a single request with cache lookup keyed by active config_hash."""
        active_policy = self._resolve_policy(policy)
        sig = self._input_signature(fine_result, extra_closure_windows)
        cache_key = (active_policy.config_hash, fine_result.request_id, evaluation_utc, sig)
        if cache_key in self._cache:
            self._cache_hits += 1
            cached = self._cache[cache_key]
            return GroomRerankResult(
                request_id=cached.request_id,
                evaluation_utc=cached.evaluation_utc,
                policy_version=cached.policy_version,
                config_hash=cached.config_hash,
                ood_rejected=cached.ood_rejected,
                items=cached.items,
                dropped_closed_ids=cached.dropped_closed_ids,
                demoted_slope_ids=cached.demoted_slope_ids,
                malformed_windows=cached.malformed_windows,
                cache_hit=True,
            )

        self._cache_misses += 1
        valid_windows, malformed = self._collect_windows(active_policy, extra_closure_windows)
        result = rerank_isolated_request(
            fine_result=fine_result,
            evaluation_utc=evaluation_utc,
            closure_windows=valid_windows,
            malformed_windows=malformed,
            policy_payload=active_policy.payload,
        )
        self._cache[cache_key] = result
        return result

    def rerank_batch(
        self,
        batch_requests: Sequence[BatchRerankRequest],
        extra_closure_windows: Sequence[dict[str, Any] | ClosureWindow] | None = None,
        policy: RankingPolicySnapshot | None = None,
    ) -> list[GroomRerankResult]:
        """Execute padded multi-request reranking guaranteeing batch=1 vs batch=N score parity."""
        active_policy = self._resolve_policy(policy)
        valid_windows, malformed = self._collect_windows(active_policy, extra_closure_windows)
        return rerank_padded_batch(
            batch_requests=batch_requests,
            closure_windows=valid_windows,
            malformed_windows=malformed,
            policy_payload=active_policy.payload,
        )

    def check_slope_closed_at(
        self,
        slope_id: str,
        evaluation_utc: str,
        raw_windows: Sequence[dict[str, Any] | ClosureWindow],
    ) -> tuple[bool, tuple[str, ...]]:
        """Public helper checking strict half-open [start, end) closure status for a slope."""
        eval_dt = parse_utc_timestamp(evaluation_utc, require_tz=False)
        valid_windows, _ = parse_closure_windows(raw_windows)
        active = tuple(
            w.window_id
            for w in valid_windows
            if w.slope_id == slope_id and is_in_half_open_window(eval_dt, w)
        )
        return len(active) > 0, active
