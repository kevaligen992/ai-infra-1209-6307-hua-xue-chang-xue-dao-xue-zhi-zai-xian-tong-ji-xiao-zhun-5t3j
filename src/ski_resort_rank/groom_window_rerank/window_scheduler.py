"""Half-open UTC closure window evaluator, powder freshness decay, and batch-invariant reranker."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Sequence

from ski_resort_rank.powder_fine_ranker.contracts import FineRankCandidate, FineRankResult

from .contracts import (
    BatchRerankRequest,
    ClosureWindow,
    GroomRerankResult,
    MalformedClosureNotice,
    RerankedSlopeItem,
)


def parse_utc_timestamp(raw_ts: str, require_tz: bool = True) -> datetime:
    """Parse an ISO-8601 UTC timestamp; rejects naive timestamps when require_tz is True."""
    if not isinstance(raw_ts, str) or not raw_ts.strip():
        raise ValueError("Timestamp must be a non-empty ISO-8601 string.")
    cleaned = raw_ts.strip()
    iso_text = cleaned[:-1] + "+00:00" if cleaned.endswith("Z") else cleaned
    dt = datetime.fromisoformat(iso_text)
    if dt.tzinfo is None:
        if require_tz:
            raise ValueError(f"Timezone suffix required for UTC timestamp: '{raw_ts}'")
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_closure_windows(
    raw_windows: Sequence[dict[str, Any] | ClosureWindow],
) -> tuple[tuple[ClosureWindow, ...], tuple[MalformedClosureNotice, ...]]:
    """Validate raw closure entries into strict half-open [start, end) intervals."""
    valid: list[ClosureWindow] = []
    malformed: list[MalformedClosureNotice] = []
    seen_keys: set[tuple[str, str, str, str]] = set()

    for idx, raw in enumerate(raw_windows):
        if isinstance(raw, ClosureWindow):
            if raw.start_dt >= raw.end_dt:
                malformed.append(
                    MalformedClosureNotice(
                        window_id=raw.window_id,
                        slope_id=raw.slope_id,
                        reason_code="MALFORMED_CLOSURE_WINDOW",
                        detail=f"Reversed or empty interval: {raw.start_utc} >= {raw.end_utc}.",
                    )
                )
            else:
                valid.append(raw)
            continue

        window_id = str(raw.get("window_id") or f"CW-RAW-{idx + 1:03d}").strip()
        slope_id = str(raw.get("slope_id") or "").strip()
        reason = str(raw.get("reason") or "snowcat_grooming").strip().lower()
        severity = str(raw.get("severity") or "hard_close").strip().lower()
        if severity not in {"hard_close", "soft_demote"}:
            severity = "hard_close"

        if not slope_id:
            malformed.append(
                MalformedClosureNotice(
                    window_id=window_id,
                    slope_id="",
                    reason_code="MALFORMED_CLOSURE_WINDOW",
                    detail="Closure window missing slope_id.",
                )
            )
            continue

        start_raw = str(raw.get("start_utc") or "")
        end_raw = str(raw.get("end_utc") or "")
        try:
            start_dt = parse_utc_timestamp(start_raw, require_tz=True)
            end_dt = parse_utc_timestamp(end_raw, require_tz=True)
        except ValueError as exc:
            malformed.append(
                MalformedClosureNotice(
                    window_id=window_id,
                    slope_id=slope_id,
                    reason_code="MALFORMED_CLOSURE_WINDOW",
                    detail=str(exc),
                )
            )
            continue

        if start_dt >= end_dt:
            malformed.append(
                MalformedClosureNotice(
                    window_id=window_id,
                    slope_id=slope_id,
                    reason_code="MALFORMED_CLOSURE_WINDOW",
                    detail=f"Window start ({start_raw}) must be strictly earlier than end ({end_raw}).",
                )
            )
            continue

        start_iso = start_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        end_iso = end_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        dedup_key = (slope_id, start_iso, end_iso, severity)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        valid.append(
            ClosureWindow(
                window_id=window_id,
                slope_id=slope_id,
                reason=reason,
                start_utc=start_iso,
                end_utc=end_iso,
                start_dt=start_dt,
                end_dt=end_dt,
                severity=severity,
            )
        )

    valid.sort(key=lambda w: (w.slope_id, w.start_dt, w.end_dt, w.window_id))
    return tuple(valid), tuple(malformed)


def is_in_half_open_window(eval_dt: datetime, window: ClosureWindow) -> bool:
    """Check strict half-open membership: start_dt <= eval_dt < end_dt."""
    return window.start_dt <= eval_dt < window.end_dt


def compute_powder_freshness(
    eval_dt: datetime,
    last_groomed_utc: str,
    fresh_powder_cm: float,
    half_life_hours: float,
    decay_boost: float,
) -> tuple[float, float]:
    """Compute exponential powder freshness factor and final score multiplier."""
    try:
        groom_dt = parse_utc_timestamp(last_groomed_utc, require_tz=False)
    except ValueError:
        groom_dt = eval_dt
    elapsed_hours = max(0.0, (eval_dt - groom_dt).total_seconds() / 3600.0)
    freshness_factor = 2.0 ** (-elapsed_hours / max(1e-6, half_life_hours))
    depth_scale = min(1.0, max(0.0, fresh_powder_cm) / 30.0)
    multiplier = 1.0 + decay_boost * freshness_factor * depth_scale
    return freshness_factor, multiplier


def _score_candidate_isolated(
    candidate: FineRankCandidate,
    eval_dt: datetime,
    slope_windows: Sequence[ClosureWindow],
    half_life_hours: float,
    decay_boost: float,
    closure_penalty_factor: float,
    hard_drop_closed: bool,
) -> tuple[RerankedSlopeItem | None, str | None, str | None]:
    """Score a single trail candidate in complete isolation from any other batch row."""
    active_windows = [w for w in slope_windows if is_in_half_open_window(eval_dt, w)]
    active_ids = tuple(w.window_id for w in active_windows)
    has_hard_close = any(w.severity == "hard_close" for w in active_windows)
    has_soft_demote = any(w.severity == "soft_demote" for w in active_windows)

    freshness_factor, freshness_mult = compute_powder_freshness(
        eval_dt=eval_dt,
        last_groomed_utc=candidate.last_groomed_utc,
        fresh_powder_cm=candidate.fresh_powder_cm,
        half_life_hours=half_life_hours,
        decay_boost=decay_boost,
    )

    if has_hard_close and hard_drop_closed:
        return None, candidate.slope_id, None

    reasons: list[str] = []
    if has_hard_close:
        closure_status = "hard_demoted"
        closure_mult = closure_penalty_factor * 0.25
        reasons.append("CLOSURE_HARD_DEMOTED")
        demoted_id = candidate.slope_id
    elif has_soft_demote:
        closure_status = "soft_demoted"
        closure_mult = closure_penalty_factor
        reasons.append("CLOSURE_SOFT_DEMOTED")
        demoted_id = candidate.slope_id
    else:
        closure_status = "open"
        closure_mult = 1.0
        demoted_id = None

    final_score = candidate.calibrated_prob * freshness_mult * closure_mult
    item = RerankedSlopeItem(
        slope_id=candidate.slope_id,
        name=candidate.name,
        zone=candidate.zone,
        difficulty=candidate.difficulty,
        fine_prob=candidate.calibrated_prob,
        freshness_factor=freshness_factor,
        freshness_multiplier=freshness_mult,
        closure_multiplier=closure_mult,
        final_score=final_score,
        fresh_powder_cm=candidate.fresh_powder_cm,
        chairlift_wait_min=candidate.chairlift_wait_min,
        closure_status=closure_status,
        active_window_ids=active_ids,
        reason_codes=tuple(reasons),
    )
    return item, None, demoted_id


def rerank_isolated_request(
    fine_result: FineRankResult,
    evaluation_utc: str,
    closure_windows: Sequence[ClosureWindow],
    malformed_windows: Sequence[MalformedClosureNotice],
    policy_payload: dict[str, Any],
) -> GroomRerankResult:
    """Rerank a single request under strict half-open closure and powder freshness rules."""
    eval_dt = parse_utc_timestamp(evaluation_utc, require_tz=False)
    eval_iso = eval_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    if fine_result.ood_check.is_ood:
        return GroomRerankResult(
            request_id=fine_result.request_id,
            evaluation_utc=eval_iso,
            policy_version=fine_result.policy_version,
            config_hash=fine_result.config_hash,
            ood_rejected=True,
            items=(),
            dropped_closed_ids=(),
            demoted_slope_ids=(),
            malformed_windows=tuple(malformed_windows),
            cache_hit=False,
        )

    windows_by_slope: dict[str, list[ClosureWindow]] = {}
    for w in closure_windows:
        windows_by_slope.setdefault(w.slope_id, []).append(w)

    half_life = float(policy_payload.get("powder_freshness_half_life_hours", 6.0))
    decay_boost = float(policy_payload.get("powder_decay_boost", 0.42))
    penalty = float(policy_payload.get("closure_penalty_factor", 0.02))
    hard_drop = bool(policy_payload.get("hard_drop_closed_slopes", True))

    reranked_items: list[RerankedSlopeItem] = []
    dropped_ids: list[str] = []
    demoted_ids: list[str] = []

    for cand in fine_result.candidates:
        item, dropped_id, demoted_id = _score_candidate_isolated(
            candidate=cand,
            eval_dt=eval_dt,
            slope_windows=windows_by_slope.get(cand.slope_id, ()),
            half_life_hours=half_life,
            decay_boost=decay_boost,
            closure_penalty_factor=penalty,
            hard_drop_closed=hard_drop,
        )
        if dropped_id is not None:
            dropped_ids.append(dropped_id)
        if demoted_id is not None:
            demoted_ids.append(demoted_id)
        if item is not None:
            reranked_items.append(item)

    reranked_items.sort(key=lambda it: (-it.final_score, -it.fine_prob, it.slope_id))
    return GroomRerankResult(
        request_id=fine_result.request_id,
        evaluation_utc=eval_iso,
        policy_version=fine_result.policy_version,
        config_hash=fine_result.config_hash,
        ood_rejected=False,
        items=tuple(reranked_items),
        dropped_closed_ids=tuple(sorted(dropped_ids)),
        demoted_slope_ids=tuple(sorted(demoted_ids)),
        malformed_windows=tuple(malformed_windows),
        cache_hit=False,
    )


def rerank_padded_batch(
    batch_requests: Sequence[BatchRerankRequest],
    closure_windows: Sequence[ClosureWindow],
    malformed_windows: Sequence[MalformedClosureNotice],
    policy_payload: dict[str, Any],
) -> list[GroomRerankResult]:
    """Process heterogeneous multi-request batch with padding masks and strict per-row isolation."""
    if not batch_requests:
        return []

    max_len = max((len(req.fine_result.candidates) for req in batch_requests), default=0)
    padded_rows: list[list[FineRankCandidate | None]] = []
    valid_masks: list[list[bool]] = []

    for req in batch_requests:
        cands = list(req.fine_result.candidates)
        pad_count = max_len - len(cands)
        padded_rows.append(cands + [None] * pad_count)
        valid_masks.append([True] * len(cands) + [False] * pad_count)

    windows_by_slope: dict[str, list[ClosureWindow]] = {}
    for w in closure_windows:
        windows_by_slope.setdefault(w.slope_id, []).append(w)

    half_life = float(policy_payload.get("powder_freshness_half_life_hours", 6.0))
    decay_boost = float(policy_payload.get("powder_decay_boost", 0.42))
    penalty = float(policy_payload.get("closure_penalty_factor", 0.02))
    hard_drop = bool(policy_payload.get("hard_drop_closed_slopes", True))

    results: list[GroomRerankResult] = []
    for req, padded_row, mask_row in zip(batch_requests, padded_rows, valid_masks):
        eval_dt = parse_utc_timestamp(req.evaluation_utc, require_tz=False)
        eval_iso = eval_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        if req.fine_result.ood_check.is_ood:
            results.append(
                GroomRerankResult(
                    request_id=req.fine_result.request_id,
                    evaluation_utc=eval_iso,
                    policy_version=req.fine_result.policy_version,
                    config_hash=req.fine_result.config_hash,
                    ood_rejected=True,
                    items=(),
                    dropped_closed_ids=(),
                    demoted_slope_ids=(),
                    malformed_windows=tuple(malformed_windows),
                    cache_hit=False,
                )
            )
            continue

        row_items: list[RerankedSlopeItem] = []
        dropped_ids: list[str] = []
        demoted_ids: list[str] = []
        for cand, is_valid in zip(padded_row, mask_row):
            if not is_valid or cand is None:
                continue
            item, dropped_id, demoted_id = _score_candidate_isolated(
                candidate=cand,
                eval_dt=eval_dt,
                slope_windows=windows_by_slope.get(cand.slope_id, ()),
                half_life_hours=half_life,
                decay_boost=decay_boost,
                closure_penalty_factor=penalty,
                hard_drop_closed=hard_drop,
            )
            if dropped_id is not None:
                dropped_ids.append(dropped_id)
            if demoted_id is not None:
                demoted_ids.append(demoted_id)
            if item is not None:
                row_items.append(item)

        row_items.sort(key=lambda it: (-it.final_score, -it.fine_prob, it.slope_id))
        results.append(
            GroomRerankResult(
                request_id=req.fine_result.request_id,
                evaluation_utc=eval_iso,
                policy_version=req.fine_result.policy_version,
                config_hash=req.fine_result.config_hash,
                ood_rejected=False,
                items=tuple(row_items),
                dropped_closed_ids=tuple(sorted(dropped_ids)),
                demoted_slope_ids=tuple(sorted(demoted_ids)),
                malformed_windows=tuple(malformed_windows),
                cache_hit=False,
            )
        )
    return results
