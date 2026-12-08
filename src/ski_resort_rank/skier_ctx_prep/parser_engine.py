"""Core parsing, alias resolution, and validation engine for skier request contexts."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from typing import Any

from .contracts import (
    GEAR_TYPES,
    SESSION_SLOTS,
    SKILL_LEVEL_ORDER,
    SKILL_PITCH_TARGET,
    SKILL_RANK_MAP,
    SKI_ZONES,
    ContextDiagnostic,
    PreparedSkierContext,
    SkierContext,
)

SKILL_ALIASES: dict[str, str] = {
    "green": "green",
    "beginner": "green",
    "novice": "green",
    "绿道": "green",
    "初级": "green",
    "初级绿道": "green",
    "blue": "blue",
    "intermediate": "blue",
    "蓝道": "blue",
    "中级": "blue",
    "中级蓝道": "blue",
    "black": "black",
    "advanced": "black",
    "黑道": "black",
    "高级": "black",
    "高级黑道": "black",
    "double_black": "double_black",
    "double-black": "double_black",
    "expert": "double_black",
    "双黑": "double_black",
    "双黑道": "double_black",
    "专家": "double_black",
}

GEAR_ALIASES: dict[str, str] = {
    "ski": "ski",
    "skis": "ski",
    "alpine": "ski",
    "双板": "ski",
    "snowboard": "snowboard",
    "board": "snowboard",
    "sb": "snowboard",
    "单板": "snowboard",
}

SESSION_ALIASES: dict[str, str] = {
    "morning": "morning",
    "am": "morning",
    "早场": "morning",
    "上午": "morning",
    "midday": "midday",
    "afternoon": "midday",
    "pm": "midday",
    "午场": "midday",
    "下午": "midday",
    "night": "night",
    "evening": "night",
    "夜场": "night",
    "晚场": "night",
}

ZONE_ALIASES: dict[str, str] = {
    "east_bowl": "east_bowl",
    "东坡": "east_bowl",
    "north_wall": "north_wall",
    "北壁": "north_wall",
    "terrain_park": "terrain_park",
    "park": "terrain_park",
    "公园": "terrain_park",
    "glade_trees": "glade_trees",
    "glade": "glade_trees",
    "林间": "glade_trees",
}

MIN_WAIT_MIN = 1.0
MAX_WAIT_MIN = 90.0
MIN_SLOTS = 1
MAX_SLOTS = 20
DEFAULT_REQUESTED_UTC = "2026-12-06T01:30:00Z"


def _parse_float(value: Any, default: float) -> tuple[float, bool]:
    if value is None or isinstance(value, bool):
        return default, False
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default, False
    if not math.isfinite(parsed):
        return default, False
    return parsed, True


def _parse_requested_utc(raw_ts: Any) -> tuple[str, int, ContextDiagnostic | None]:
    if not isinstance(raw_ts, str) or not raw_ts.strip():
        diag = ContextDiagnostic(
            field_name="requested_utc",
            reason_code="MISSING_TIMESTAMP_DEFAULTED",
            detail=f"Missing requested_utc; defaulted to {DEFAULT_REQUESTED_UTC}.",
        )
        return DEFAULT_REQUESTED_UTC, 12, diag

    cleaned = raw_ts.strip()
    if cleaned.endswith("Z"):
        iso_str = cleaned[:-1] + "+00:00"
    else:
        iso_str = cleaned
    try:
        dt = datetime.fromisoformat(iso_str)
    except ValueError:
        diag = ContextDiagnostic(
            field_name="requested_utc",
            reason_code="INVALID_TIMESTAMP_DEFAULTED",
            detail=f"Unparseable requested_utc '{raw_ts}'; defaulted to {DEFAULT_REQUESTED_UTC}.",
        )
        return DEFAULT_REQUESTED_UTC, 12, diag

    if dt.tzinfo is None:
        dt_utc = dt.replace(tzinfo=timezone.utc)
        diag = ContextDiagnostic(
            field_name="requested_utc",
            reason_code="NAIVE_TIMESTAMP_ASSUMED_UTC",
            detail=f"Timezone missing on '{raw_ts}'; interpreted as UTC.",
        )
        return dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), dt_utc.month, diag

    dt_utc = dt.astimezone(timezone.utc)
    return dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), dt_utc.month, None


def _compute_fingerprint(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def parse_skier_request(raw: dict[str, Any]) -> PreparedSkierContext:
    """Validate and normalize a raw skier request dictionary into a PreparedSkierContext."""
    diagnostics: list[ContextDiagnostic] = []

    raw_req_id = str(raw.get("request_id") or "").strip()
    if not raw_req_id:
        raw_req_id = "REQ-ANON-001"
        diagnostics.append(
            ContextDiagnostic(
                field_name="request_id",
                reason_code="MISSING_REQUEST_ID",
                detail="Assigned fallback request_id REQ-ANON-001.",
            )
        )

    raw_skier_id = str(raw.get("skier_id") or "").strip()
    if not raw_skier_id:
        raw_skier_id = "SKR-GUEST"
        diagnostics.append(
            ContextDiagnostic(
                field_name="skier_id",
                reason_code="MISSING_SKIER_ID",
                detail="Assigned fallback skier_id SKR-GUEST.",
            )
        )

    skill_raw = str(raw.get("skill_level") or "blue").strip().lower()
    if skill_raw in SKILL_ALIASES:
        skill_level = SKILL_ALIASES[skill_raw]
        if skill_raw not in SKILL_LEVEL_ORDER:
            diagnostics.append(
                ContextDiagnostic(
                    field_name="skill_level",
                    reason_code="SKILL_ALIAS_NORMALIZED",
                    detail=f"Normalized skill alias '{raw.get('skill_level')}' to '{skill_level}'.",
                )
            )
    else:
        skill_level = "blue"
        diagnostics.append(
            ContextDiagnostic(
                field_name="skill_level",
                reason_code="UNKNOWN_SKILL_DEFAULTED",
                detail=f"Unknown skill_level '{raw.get('skill_level')}'; defaulted to 'blue'.",
            )
        )

    gear_raw = str(raw.get("gear_type") or "ski").strip().lower()
    if gear_raw in GEAR_ALIASES:
        gear_type = GEAR_ALIASES[gear_raw]
        if gear_raw not in GEAR_TYPES:
            diagnostics.append(
                ContextDiagnostic(
                    field_name="gear_type",
                    reason_code="GEAR_ALIAS_NORMALIZED",
                    detail=f"Normalized gear alias '{raw.get('gear_type')}' to '{gear_type}'.",
                )
            )
    else:
        gear_type = "ski"
        diagnostics.append(
            ContextDiagnostic(
                field_name="gear_type",
                reason_code="UNKNOWN_GEAR_DEFAULTED",
                detail=f"Unknown gear_type '{raw.get('gear_type')}'; defaulted to 'ski'.",
            )
        )

    session_raw = str(raw.get("session_slot") or "morning").strip().lower()
    if session_raw in SESSION_ALIASES:
        session_slot = SESSION_ALIASES[session_raw]
        if session_raw not in SESSION_SLOTS:
            diagnostics.append(
                ContextDiagnostic(
                    field_name="session_slot",
                    reason_code="SESSION_ALIAS_NORMALIZED",
                    detail=f"Normalized session_slot '{raw.get('session_slot')}' to '{session_slot}'.",
                )
            )
    else:
        session_slot = "morning"
        diagnostics.append(
            ContextDiagnostic(
                field_name="session_slot",
                reason_code="UNKNOWN_SESSION_DEFAULTED",
                detail=f"Unknown session_slot '{raw.get('session_slot')}'; defaulted to 'morning'.",
            )
        )

    wait_val, wait_ok = _parse_float(raw.get("max_wait_min"), 15.0)
    if not wait_ok:
        diagnostics.append(
            ContextDiagnostic(
                field_name="max_wait_min",
                reason_code="WAIT_TOLERANCE_DEFAULTED",
                detail="Non-numeric max_wait_min; defaulted to 15.0 min.",
            )
        )
    elif wait_val < MIN_WAIT_MIN or wait_val > MAX_WAIT_MIN:
        clamped = max(MIN_WAIT_MIN, min(MAX_WAIT_MIN, wait_val))
        diagnostics.append(
            ContextDiagnostic(
                field_name="max_wait_min",
                reason_code="WAIT_TOLERANCE_CLAMPED",
                detail=f"Clamped max_wait_min from {wait_val} to {clamped}.",
            )
        )
        wait_val = clamped

    default_pitch = sum(SKILL_PITCH_TARGET[skill_level]) / 2.0
    elev_val, elev_ok = _parse_float(raw.get("target_elevation_m"), 1750.0)
    if not elev_ok:
        diagnostics.append(
            ContextDiagnostic(
                field_name="target_elevation_m",
                reason_code="ELEVATION_DEFAULTED",
                detail="Missing or invalid target_elevation_m; defaulted to 1750.0m.",
            )
        )

    pitch_val, pitch_ok = _parse_float(raw.get("target_pitch_deg"), default_pitch)
    if not pitch_ok:
        diagnostics.append(
            ContextDiagnostic(
                field_name="target_pitch_deg",
                reason_code="PITCH_DEFAULTED",
                detail=f"Missing or invalid target_pitch_deg; defaulted to {default_pitch} deg.",
            )
        )

    requested_utc, requested_month, ts_diag = _parse_requested_utc(raw.get("requested_utc"))
    if ts_diag is not None:
        diagnostics.append(ts_diag)

    raw_zones = raw.get("preferred_zones") or []
    normalized_zones: list[str] = []
    if isinstance(raw_zones, (list, tuple)):
        for item in raw_zones:
            key = str(item).strip().lower()
            mapped = ZONE_ALIASES.get(key)
            if mapped and mapped not in normalized_zones:
                normalized_zones.append(mapped)
            elif not mapped:
                diagnostics.append(
                    ContextDiagnostic(
                        field_name="preferred_zones",
                        reason_code="UNKNOWN_ZONE_IGNORED",
                        detail=f"Ignored unsupported ski zone '{item}'.",
                    )
                )

    raw_slots = raw.get("requested_slots", 8)
    try:
        slots_int = int(raw_slots)
    except (TypeError, ValueError):
        slots_int = 8
        diagnostics.append(
            ContextDiagnostic(
                field_name="requested_slots",
                reason_code="SLOTS_DEFAULTED",
                detail="Non-integer requested_slots; defaulted to 8.",
            )
        )
    if slots_int < MIN_SLOTS or slots_int > MAX_SLOTS:
        clamped_slots = max(MIN_SLOTS, min(MAX_SLOTS, slots_int))
        diagnostics.append(
            ContextDiagnostic(
                field_name="requested_slots",
                reason_code="SLOTS_CLAMPED",
                detail=f"Clamped requested_slots from {slots_int} to {clamped_slots}.",
            )
        )
        slots_int = clamped_slots

    fp_payload = {
        "skier_id": raw_skier_id,
        "skill_level": skill_level,
        "gear_type": gear_type,
        "session_slot": session_slot,
        "max_wait_min": round(wait_val, 3),
        "target_elevation_m": round(elev_val, 2),
        "target_pitch_deg": round(pitch_val, 2),
        "requested_utc": requested_utc,
        "preferred_zones": normalized_zones,
        "requested_slots": slots_int,
    }
    ctx = SkierContext(
        request_id=raw_req_id,
        skier_id=raw_skier_id,
        skill_level=skill_level,
        skill_rank=SKILL_RANK_MAP[skill_level],
        gear_type=gear_type,
        session_slot=session_slot,
        max_wait_min=wait_val,
        target_elevation_m=elev_val,
        target_pitch_deg=pitch_val,
        requested_utc=requested_utc,
        requested_month=requested_month,
        preferred_zones=tuple(normalized_zones),
        requested_slots=slots_int,
        night_mode=(session_slot == "night"),
        context_fingerprint=_compute_fingerprint(fp_payload),
    )
    return PreparedSkierContext(
        context=ctx,
        diagnostics=tuple(diagnostics),
        degraded=len(diagnostics) > 0,
    )
