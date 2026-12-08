"""Hamilton largest-remainder quota allocator and sliding-window zone/difficulty scatter engine."""

from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

from ski_resort_rank.groom_window_rerank.contracts import RerankedSlopeItem

from .contracts import (
    DiversityAuditMetrics,
    DiversitySlotItem,
    QuotaAllocationPlan,
)


def allocate_largest_remainder_quotas(
    total_slots: int,
    bucket_shares: dict[str, float],
) -> QuotaAllocationPlan:
    """Allocate integer slots via largest-remainder method with exact slot conservation."""
    if total_slots < 0:
        raise ValueError(f"total_slots must be >= 0, got {total_slots}")
    if not bucket_shares:
        raise ValueError("bucket_shares must be non-empty.")

    cleaned: dict[str, float] = {}
    weight_sum = 0.0
    for key, val in bucket_shares.items():
        num = float(val)
        if not math.isfinite(num) or num < 0.0:
            raise ValueError(f"Share weight for '{key}' must be finite and >= 0, got {val!r}")
        cleaned[str(key)] = num
        weight_sum += num

    if weight_sum <= 0.0:
        raise ValueError("Sum of bucket_shares weights must be strictly positive.")

    if total_slots == 0:
        zeros = {k: 0 for k in cleaned}
        return QuotaAllocationPlan(
            total_slots=0,
            quotas=zeros,
            exact_shares={k: 0.0 for k in cleaned},
            remainders={k: 0.0 for k in cleaned},
            conserved=True,
        )

    exact_shares: dict[str, float] = {}
    floors: dict[str, int] = {}
    remainders: dict[str, float] = {}

    for key, weight in cleaned.items():
        exact = total_slots * (weight / weight_sum)
        floor_val = int(math.floor(exact))
        exact_shares[key] = exact
        floors[key] = floor_val
        remainders[key] = exact - floor_val

    remaining = total_slots - sum(floors.values())
    order = sorted(
        cleaned.keys(),
        key=lambda k: (-remainders[k], -cleaned[k], k),
    )
    quotas = dict(floors)
    for idx in range(remaining):
        bucket = order[idx % len(order)]
        quotas[bucket] += 1

    conserved = sum(quotas.values()) == total_slots
    return QuotaAllocationPlan(
        total_slots=total_slots,
        quotas=quotas,
        exact_shares=exact_shares,
        remainders=remainders,
        conserved=conserved,
    )


def _window_allows(
    selected: Sequence[DiversitySlotItem],
    attr_name: str,
    candidate_value: str,
    window_size: int,
    max_in_window: int,
) -> bool:
    if window_size <= 1 or max_in_window >= window_size:
        return True
    lookback = selected[-(window_size - 1) :]
    count = sum(1 for item in lookback if getattr(item, attr_name) == candidate_value)
    return count < max_in_window


def audit_diversity_slate(
    slate: Sequence[DiversitySlotItem],
    target_slots: int,
    zone_quota_plan: QuotaAllocationPlan,
    difficulty_quota_plan: QuotaAllocationPlan,
    zone_window_size: int = 2,
    max_same_zone: int = 1,
    difficulty_window_size: int = 3,
    max_same_difficulty: int = 2,
) -> DiversityAuditMetrics:
    """Measure consecutive zone repeats, sliding-window compliance, and quota conservation."""
    consecutive_same_zone = 0
    for idx in range(1, len(slate)):
        if slate[idx].zone == slate[idx - 1].zone:
            consecutive_same_zone += 1

    zone_violations = 0
    if zone_window_size >= 2 and len(slate) >= zone_window_size:
        for start in range(len(slate) - zone_window_size + 1):
            window = slate[start : start + zone_window_size]
            counts = Counter(item.zone for item in window)
            if any(c > max_same_zone for c in counts.values()):
                zone_violations += 1

    diff_violations = 0
    if difficulty_window_size >= 2 and len(slate) >= difficulty_window_size:
        for start in range(len(slate) - difficulty_window_size + 1):
            window = slate[start : start + difficulty_window_size]
            counts = Counter(item.difficulty for item in window)
            if any(c > max_same_difficulty for c in counts.values()):
                diff_violations += 1

    actual_zones = dict(sorted(Counter(item.zone for item in slate).items()))
    actual_diffs = dict(sorted(Counter(item.difficulty for item in slate).items()))
    streak_breaks = sum(1 for item in slate if item.streak_break_applied)

    return DiversityAuditMetrics(
        target_slots=target_slots,
        filled_slots=len(slate),
        distinct_zones=len(actual_zones),
        distinct_difficulties=len(actual_diffs),
        consecutive_same_zone_pairs=consecutive_same_zone,
        zone_window_violations=zone_violations,
        difficulty_window_violations=diff_violations,
        streak_breaks_applied=streak_breaks,
        zone_quota_conserved=zone_quota_plan.conserved,
        difficulty_quota_conserved=difficulty_quota_plan.conserved,
        actual_zone_counts=actual_zones,
        actual_difficulty_counts=actual_diffs,
    )


def mix_slate_with_quotas(
    candidates: Sequence[RerankedSlopeItem],
    target_slots: int,
    zone_shares: dict[str, float],
    difficulty_shares: dict[str, float],
    zone_window_size: int = 2,
    max_same_zone: int = 1,
    difficulty_window_size: int = 3,
    max_same_difficulty: int = 2,
) -> tuple[
    tuple[DiversitySlotItem, ...],
    QuotaAllocationPlan,
    QuotaAllocationPlan,
    DiversityAuditMetrics,
    tuple[str, ...],
]:
    """Select final trail slate satisfying zone/difficulty quotas and anti-streak sliding windows."""
    zone_plan = allocate_largest_remainder_quotas(target_slots, zone_shares)
    diff_plan = allocate_largest_remainder_quotas(target_slots, difficulty_shares)

    pool = sorted(
        candidates,
        key=lambda item: (-item.final_score, -item.fine_prob, item.slope_id),
    )
    selected: list[DiversitySlotItem] = []
    zone_used: Counter[str] = Counter()
    diff_used: Counter[str] = Counter()
    reason_codes: list[str] = []

    fill_limit = min(target_slots, len(pool))
    for pos in range(1, fill_limit + 1):
        chosen_idx: int | None = None
        chosen_tier = "fallback_best_score"
        slots_left = fill_limit - pos + 1
        zone_remaining = Counter(c.zone for c in pool)
        urgent_zones = {
            z
            for z, cnt in zone_remaining.items()
            if cnt > (slots_left // 2)
            and _window_allows(selected, "zone", z, zone_window_size, max_same_zone)
        }

        tier_predicates = []
        if urgent_zones:
            tier_predicates.append(
                (
                    "urgent_zone_anti_streak",
                    lambda c, uz=urgent_zones: (
                        c.zone in uz
                        and _window_allows(selected, "zone", c.zone, zone_window_size, max_same_zone)
                    ),
                )
            )
        tier_predicates.extend(
            [
                (
                    "strict_quota_and_window",
                    lambda c: (
                        zone_used[c.zone] < zone_plan.quotas.get(c.zone, 0)
                        and diff_used[c.difficulty] < diff_plan.quotas.get(c.difficulty, target_slots)
                        and _window_allows(selected, "zone", c.zone, zone_window_size, max_same_zone)
                        and _window_allows(
                            selected,
                            "difficulty",
                            c.difficulty,
                            difficulty_window_size,
                            max_same_difficulty,
                        )
                    ),
                ),
                (
                    "zone_quota_and_window",
                    lambda c: (
                        zone_used[c.zone] < zone_plan.quotas.get(c.zone, 0)
                        and _window_allows(selected, "zone", c.zone, zone_window_size, max_same_zone)
                        and _window_allows(
                            selected,
                            "difficulty",
                            c.difficulty,
                            difficulty_window_size,
                            max_same_difficulty,
                        )
                    ),
                ),
                (
                    "window_only",
                    lambda c: (
                        _window_allows(selected, "zone", c.zone, zone_window_size, max_same_zone)
                        and _window_allows(
                            selected,
                            "difficulty",
                            c.difficulty,
                            difficulty_window_size,
                            max_same_difficulty,
                        )
                    ),
                ),
                (
                    "zone_anti_streak",
                    lambda c: _window_allows(selected, "zone", c.zone, zone_window_size, max_same_zone),
                ),
            ]
        )

        for tier_name, predicate in tier_predicates:
            for idx, cand in enumerate(pool):
                if predicate(cand):
                    chosen_idx = idx
                    chosen_tier = tier_name
                    break
            if chosen_idx is not None:
                break

        if chosen_idx is None:
            chosen_idx = 0
            chosen_tier = "fallback_best_score"

        streak_break = chosen_idx > 0
        if streak_break and "ZONE_STREAK_BROKEN" not in reason_codes:
            reason_codes.append("ZONE_STREAK_BROKEN")

        picked = pool.pop(chosen_idx)
        zone_used[picked.zone] += 1
        diff_used[picked.difficulty] += 1
        selected.append(
            DiversitySlotItem(
                rank_position=pos,
                slope_id=picked.slope_id,
                name=picked.name,
                zone=picked.zone,
                difficulty=picked.difficulty,
                final_score=picked.final_score,
                fresh_powder_cm=picked.fresh_powder_cm,
                chairlift_wait_min=picked.chairlift_wait_min,
                closure_status=picked.closure_status,
                selection_tier=chosen_tier,
                streak_break_applied=streak_break,
            )
        )

    audit = audit_diversity_slate(
        slate=selected,
        target_slots=target_slots,
        zone_quota_plan=zone_plan,
        difficulty_quota_plan=diff_plan,
        zone_window_size=zone_window_size,
        max_same_zone=max_same_zone,
        difficulty_window_size=difficulty_window_size,
        max_same_difficulty=max_same_difficulty,
    )
    return tuple(selected), zone_plan, diff_plan, audit, tuple(reason_codes)
