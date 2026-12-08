"""Service layer for policy-bound fine-ranking, temperature calibration, and OOD refusal."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

from ski_resort_rank.skier_ctx_prep.contracts import SkierContext
from ski_resort_rank.slope_policy_vault.contracts import (
    PolicyInvalidationEvent,
    RankingPolicySnapshot,
)
from ski_resort_rank.slope_policy_vault.service import SlopePolicyVaultService
from ski_resort_rank.slope_welford_norm.contracts import NormalizationBatchResult

from .calibrator_model import (
    compute_cross_feature_logit,
    evaluate_ood_envelope,
    evaluate_temperature_calibration,
    fit_optimal_temperature,
    stable_logsumexp,
    stable_softmax,
)
from .contracts import CalibrationReport, FineRankCandidate, FineRankResult


class PowderFineRankerService:
    """Executes fine-ranking with stable softmax, temperature scaling, OOD guard, and policy cache."""

    MODULE_NAME = "powder_fine_ranker"

    def __init__(self, policy_vault: SlopePolicyVaultService | None = None) -> None:
        self._policy_vault = policy_vault
        self._cache: dict[tuple[str, str, str], FineRankResult] = {}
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
        """Clear cached fine-ranking results whenever active policy config_hash changes."""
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
            raise ValueError("Either an explicit policy snapshot or a SlopePolicyVaultService is required.")
        active = self._policy_vault.get_active_policy()
        if active.config_hash != self._bound_config_hash:
            self._cache.clear()
            self._bound_config_hash = active.config_hash
            self._invalidation_count += 1
        return active

    @staticmethod
    def _catalog_signature(norm_result: NormalizationBatchResult, extra_bias: dict[str, float] | None) -> str:
        sig_items = [
            (
                v.slope.slope_id,
                round(v.slope.fresh_powder_cm, 3),
                round(v.slope.chairlift_wait_min, 3),
                round(v.z_scores.get("fresh_powder_cm", 0.0), 6),
                round(v.z_scores.get("vertical_drop_m", 0.0), 6),
            )
            for v in norm_result.vectors
        ]
        raw = json.dumps(
            {"items": sig_items, "bias": sorted((extra_bias or {}).items())},
            separators=(",", ":"),
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def rank_candidates(
        self,
        skier_ctx: SkierContext,
        norm_result: NormalizationBatchResult,
        policy: RankingPolicySnapshot | None = None,
        extra_logit_bias: dict[str, float] | None = None,
    ) -> FineRankResult:
        """Score normalized trails for a skier with OOD refusal and temperature-calibrated softmax."""
        active_policy = self._resolve_policy(policy)
        cat_sig = self._catalog_signature(norm_result, extra_logit_bias)
        cache_key = (active_policy.config_hash, skier_ctx.context_fingerprint, cat_sig)
        if cache_key in self._cache:
            self._cache_hits += 1
            cached = self._cache[cache_key]
            return FineRankResult(
                request_id=skier_ctx.request_id,
                policy_version=cached.policy_version,
                config_hash=cached.config_hash,
                temperature=cached.temperature,
                logsumexp_value=cached.logsumexp_value,
                ood_check=cached.ood_check,
                candidates=cached.candidates,
                cache_hit=True,
            )

        self._cache_misses += 1
        payload = active_policy.payload
        temperature = float(payload.get("calibration_temperature", 1.65))
        ood_check = evaluate_ood_envelope(skier_ctx, payload.get("ood_envelope", {}))
        if ood_check.is_ood or not norm_result.vectors:
            result = FineRankResult(
                request_id=skier_ctx.request_id,
                policy_version=active_policy.version,
                config_hash=active_policy.config_hash,
                temperature=temperature,
                logsumexp_value=0.0,
                ood_check=ood_check,
                candidates=(),
                cache_hit=False,
            )
            self._cache[cache_key] = result
            return result

        weights = payload.get("feature_weights", {})
        bias_map = extra_logit_bias or {}
        logits: list[float] = []
        contribs_list: list[dict[str, float]] = []
        for vec in norm_result.vectors:
            raw_logit, contribs = compute_cross_feature_logit(skier_ctx, vec, weights)
            bias = float(bias_map.get(vec.slope.slope_id, 0.0))
            if bias != 0.0:
                contribs["external_logit_bias"] = bias
                raw_logit += bias
            logits.append(raw_logit)
            contribs_list.append(contribs)

        lse_val = stable_logsumexp([x / temperature for x in logits])
        calibrated_probs = stable_softmax(logits, temperature=temperature)
        uncalibrated_probs = stable_softmax(logits, temperature=1.0)

        scored: list[FineRankCandidate] = []
        for vec, logit, cal_p, uncal_p, contribs in zip(
            norm_result.vectors, logits, calibrated_probs, uncalibrated_probs, contribs_list
        ):
            slope = vec.slope
            scored.append(
                FineRankCandidate(
                    slope_id=slope.slope_id,
                    name=slope.name,
                    zone=slope.zone,
                    difficulty=slope.difficulty,
                    raw_logit=logit,
                    calibrated_prob=cal_p,
                    uncalibrated_prob=uncal_p,
                    fresh_powder_cm=slope.fresh_powder_cm,
                    chairlift_wait_min=slope.chairlift_wait_min,
                    last_groomed_utc=slope.last_groomed_utc,
                    night_lit=slope.night_lit,
                    feature_contributions=contribs,
                )
            )

        scored.sort(key=lambda c: (-c.calibrated_prob, -c.raw_logit, c.slope_id))
        result = FineRankResult(
            request_id=skier_ctx.request_id,
            policy_version=active_policy.version,
            config_hash=active_policy.config_hash,
            temperature=temperature,
            logsumexp_value=lse_val,
            ood_check=ood_check,
            candidates=tuple(scored),
            cache_hit=False,
        )
        self._cache[cache_key] = result
        return result

    def softmax_stable(self, logits: Sequence[float], temperature: float = 1.0) -> list[float]:
        """Public helper exposing max-shifted temperature-scaled softmax."""
        return stable_softmax(logits, temperature=temperature)

    def logsumexp_stable(self, logits: Sequence[float]) -> float:
        """Public helper exposing max-shifted LogSumExp."""
        return stable_logsumexp(logits)

    def calibrate_temperature(
        self,
        raw_logits: Sequence[float],
        labels: Sequence[int],
    ) -> CalibrationReport:
        """Fit an optimal temperature on validation logits and return ECE/NLL comparison."""
        fitted_temp = fit_optimal_temperature(raw_logits, labels)
        return evaluate_temperature_calibration(raw_logits, labels, temperature=fitted_temp)

    def evaluate_calibration(
        self,
        raw_logits: Sequence[float],
        labels: Sequence[int],
        temperature: float,
    ) -> CalibrationReport:
        """Evaluate ECE and NLL before vs after a specified calibration temperature."""
        return evaluate_temperature_calibration(raw_logits, labels, temperature=temperature)
