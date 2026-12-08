"""Cross-feature logit scoring, max-shifted LogSumExp/Softmax, temperature calibration, and OOD guard."""

from __future__ import annotations

import math
from typing import Any, Sequence

from ski_resort_rank.skier_ctx_prep.contracts import SkierContext
from ski_resort_rank.slope_welford_norm.contracts import NormalizedSlopeVector

from .contracts import CalibrationReport, OodCheckResult

DIFFICULTY_RANK: dict[str, int] = {
    "green": 0,
    "blue": 1,
    "black": 2,
    "double_black": 3,
}


def stable_logsumexp(logits: Sequence[float]) -> float:
    """Compute log(sum(exp(x_i))) via max-shift to prevent overflow/underflow at +/-500."""
    if not logits:
        raise ValueError("stable_logsumexp requires a non-empty sequence.")
    for val in logits:
        if not math.isfinite(val):
            raise ValueError(f"Non-finite logit encountered: {val!r}")
    max_val = max(logits)
    shifted_sum = sum(math.exp(val - max_val) for val in logits)
    return max_val + math.log(shifted_sum)


def stable_softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Compute numerically stable temperature-scaled softmax probabilities."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")
    if not logits:
        return []
    scaled = [float(val) / temperature for val in logits]
    lse = stable_logsumexp(scaled)
    probs = [math.exp(val - lse) for val in scaled]
    total = sum(probs)
    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / len(probs)
        return [uniform for _ in probs]
    return [p / total for p in probs]


def binary_sigmoid_stable(logit: float, temperature: float = 1.0) -> float:
    """Overflow-safe sigmoid for extreme positive or negative logits."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be > 0, got {temperature!r}")
    z = float(logit) / temperature
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def compute_expected_calibration_error(
    probabilities: Sequence[float],
    labels: Sequence[int],
    num_bins: int = 10,
) -> float:
    """Compute equal-width Expected Calibration Error (ECE) over binary outcomes."""
    if len(probabilities) != len(labels) or not probabilities:
        raise ValueError("probabilities and labels must have identical non-empty lengths.")
    n = len(probabilities)
    bin_totals = [0] * num_bins
    bin_conf_sums = [0.0] * num_bins
    bin_acc_sums = [0.0] * num_bins

    for prob, label in zip(probabilities, labels):
        p = max(0.0, min(1.0, float(prob)))
        y = 1.0 if int(label) > 0 else 0.0
        idx = min(num_bins - 1, int(p * num_bins))
        bin_totals[idx] += 1
        bin_conf_sums[idx] += p
        bin_acc_sums[idx] += y

    ece = 0.0
    for idx in range(num_bins):
        count = bin_totals[idx]
        if count == 0:
            continue
        avg_conf = bin_conf_sums[idx] / count
        avg_acc = bin_acc_sums[idx] / count
        ece += (count / n) * abs(avg_acc - avg_conf)
    return ece


def compute_binary_nll(probabilities: Sequence[float], labels: Sequence[int]) -> float:
    """Compute average binary negative log-likelihood with epsilon probability clamping."""
    eps = 1e-12
    total = 0.0
    for prob, label in zip(probabilities, labels):
        p = max(eps, min(1.0 - eps, float(prob)))
        if int(label) > 0:
            total -= math.log(p)
        else:
            total -= math.log(1.0 - p)
    return total / max(1, len(probabilities))


def evaluate_temperature_calibration(
    raw_logits: Sequence[float],
    labels: Sequence[int],
    temperature: float,
    num_bins: int = 10,
) -> CalibrationReport:
    """Compare binary ECE and NLL before (T=1.0) vs after temperature scaling."""
    probs_before = [binary_sigmoid_stable(x, temperature=1.0) for x in raw_logits]
    probs_after = [binary_sigmoid_stable(x, temperature=temperature) for x in raw_logits]
    return CalibrationReport(
        temperature=temperature,
        ece_before=compute_expected_calibration_error(probs_before, labels, num_bins=num_bins),
        ece_after=compute_expected_calibration_error(probs_after, labels, num_bins=num_bins),
        nll_before=compute_binary_nll(probs_before, labels),
        nll_after=compute_binary_nll(probs_after, labels),
        sample_count=len(raw_logits),
    )


def fit_optimal_temperature(
    raw_logits: Sequence[float],
    labels: Sequence[int],
    min_temp: float = 0.25,
    max_temp: float = 8.0,
    steps: int = 120,
) -> float:
    """Find a scalar temperature T > 0 minimizing binary negative log-likelihood."""
    if not raw_logits or len(raw_logits) != len(labels):
        raise ValueError("Non-empty aligned logits and labels are required.")
    best_temp = 1.0
    best_nll = math.inf
    span = max_temp - min_temp
    for step in range(steps + 1):
        candidate = min_temp + span * (step / steps)
        probs = [binary_sigmoid_stable(x, temperature=candidate) for x in raw_logits]
        nll = compute_binary_nll(probs, labels)
        if nll < best_nll:
            best_nll = nll
            best_temp = candidate
    return best_temp


def evaluate_ood_envelope(
    ctx: SkierContext,
    ood_envelope: dict[str, Any],
) -> OodCheckResult:
    """Reject out-of-season or physically impossible elevation/pitch skier requests."""
    reasons: list[str] = []
    details: list[str] = []

    valid_months = {int(m) for m in ood_envelope.get("valid_season_months", [11, 12, 1, 2, 3, 4])}
    if ctx.requested_month not in valid_months:
        reasons.append("OOD_OFF_SEASON")
        details.append(
            f"Requested month {ctx.requested_month} outside ski season {sorted(valid_months)}."
        )

    min_elev = float(ood_envelope.get("min_elevation_m", 600.0))
    max_elev = float(ood_envelope.get("max_elevation_m", 4500.0))
    if not (min_elev <= ctx.target_elevation_m <= max_elev):
        reasons.append("OOD_ELEVATION_ENVELOPE")
        details.append(
            f"target_elevation_m={ctx.target_elevation_m} outside [{min_elev}, {max_elev}]."
        )

    min_pitch = float(ood_envelope.get("min_pitch_deg", 2.0))
    max_pitch = float(ood_envelope.get("max_pitch_deg", 60.0))
    if not (min_pitch <= ctx.target_pitch_deg <= max_pitch):
        reasons.append("OOD_PITCH_ENVELOPE")
        details.append(
            f"target_pitch_deg={ctx.target_pitch_deg} outside [{min_pitch}, {max_pitch}]."
        )

    return OodCheckResult(
        is_ood=len(reasons) > 0,
        reason_codes=tuple(reasons),
        details=tuple(details),
    )


def compute_cross_feature_logit(
    ctx: SkierContext,
    vec: NormalizedSlopeVector,
    weights: dict[str, float],
) -> tuple[float, dict[str, float]]:
    """Compute fine-ranking cross-feature logit for a (skier, trail) pair."""
    slope = vec.slope
    z = vec.z_scores

    slope_rank = DIFFICULTY_RANK.get(slope.difficulty, 1)
    rank_gap = slope_rank - ctx.skill_rank
    if rank_gap == 0:
        skill_signal = 1.0
    elif rank_gap > 0:
        skill_signal = -1.2 * float(rank_gap)
    else:
        skill_signal = max(-0.5, 0.45 + 0.35 * float(rank_gap))

    pitch_delta = abs(slope.pitch_deg - ctx.target_pitch_deg)
    pitch_signal = max(-1.5, 1.0 - (pitch_delta / 18.0))

    wait_excess = max(0.0, slope.chairlift_wait_min - ctx.max_wait_min)
    wait_ratio = (slope.chairlift_wait_min / max(1.0, ctx.max_wait_min)) + (wait_excess / 6.0)

    gear_catwalk_signal = slope.catwalk_ratio if ctx.gear_type == "snowboard" else slope.catwalk_ratio * 0.25

    if ctx.night_mode:
        night_signal = 1.2 if slope.night_lit else -2.5
    else:
        night_signal = 0.1 if slope.night_lit else 0.0

    zone_signal = 1.0 if slope.zone in ctx.preferred_zones else 0.0

    powder_z = float(z.get("fresh_powder_cm", 0.0))
    vertical_z = float(z.get("vertical_drop_m", 0.0))
    if ctx.skill_rank >= 2:
        powder_interaction = powder_z * 1.2
    else:
        powder_interaction = powder_z * 0.8

    contributions = {
        "skill_match": float(weights.get("skill_match", 2.1)) * skill_signal,
        "fresh_powder_z": float(weights.get("fresh_powder_z", 1.45)) * powder_interaction,
        "vertical_drop_z": float(weights.get("vertical_drop_z", 0.65)) * vertical_z,
        "pitch_alignment": float(weights.get("pitch_alignment", 0.85)) * pitch_signal,
        "wait_pressure": float(weights.get("wait_pressure", -1.35)) * wait_ratio,
        "gear_catwalk_penalty": float(weights.get("gear_catwalk_penalty", -0.9)) * gear_catwalk_signal,
        "night_lit_bonus": float(weights.get("night_lit_bonus", 1.25)) * night_signal,
        "zone_affinity": float(weights.get("zone_affinity", 0.75)) * zone_signal,
    }
    raw_logit = sum(contributions.values())
    return raw_logit, contributions
