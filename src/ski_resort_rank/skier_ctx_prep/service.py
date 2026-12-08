"""Service facade for preparing and summarizing weekend skier contexts."""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable

from .contracts import (
    GEAR_TYPES,
    SKILL_LEVEL_ORDER,
    PreparedSkierContext,
    SkierBatchSummary,
    SkierContext,
)
from .parser_engine import parse_skier_request


class SkierContextService:
    """Stateless service handling single and batch skier context preparation."""

    def prepare_context(self, raw_request: dict[str, Any] | SkierContext) -> PreparedSkierContext:
        """Normalize a raw request mapping or pass through an already validated SkierContext."""
        if isinstance(raw_request, SkierContext):
            return PreparedSkierContext(context=raw_request, diagnostics=(), degraded=False)
        if not isinstance(raw_request, dict):
            raise TypeError(f"Expected dict or SkierContext, got {type(raw_request).__name__}")
        return parse_skier_request(raw_request)

    def prepare_batch(
        self,
        raw_requests: Iterable[dict[str, Any] | SkierContext],
    ) -> list[PreparedSkierContext]:
        """Prepare an ordered sequence of skier requests while preserving request order."""
        return [self.prepare_context(item) for item in raw_requests]

    def summarize_batch(self, prepared: Iterable[PreparedSkierContext]) -> SkierBatchSummary:
        """Compute aggregate statistics over prepared skier contexts for observability."""
        items = list(prepared)
        skill_counts: dict[str, int] = {level: 0 for level in SKILL_LEVEL_ORDER}
        gear_counts: dict[str, int] = {gear: 0 for gear in GEAR_TYPES}
        diag_counter: Counter[str] = Counter()
        degraded_total = 0
        night_total = 0

        for entry in items:
            ctx = entry.context
            skill_counts[ctx.skill_level] = skill_counts.get(ctx.skill_level, 0) + 1
            gear_counts[ctx.gear_type] = gear_counts.get(ctx.gear_type, 0) + 1
            if entry.degraded:
                degraded_total += 1
            if ctx.night_mode:
                night_total += 1
            for diag in entry.diagnostics:
                diag_counter[diag.reason_code] += 1

        return SkierBatchSummary(
            total_requests=len(items),
            degraded_requests=degraded_total,
            night_requests=night_total,
            skill_distribution=skill_counts,
            gear_distribution=gear_counts,
            diagnostic_counts=dict(sorted(diag_counter.items())),
        )
