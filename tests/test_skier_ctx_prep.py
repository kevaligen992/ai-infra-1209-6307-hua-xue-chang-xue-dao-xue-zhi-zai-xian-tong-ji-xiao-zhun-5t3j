"""Unit tests for skier context parsing, alias normalization, and validation."""

from __future__ import annotations

import unittest

from ski_resort_rank.skier_ctx_prep import SkierContext, SkierContextService


class TestSkierContextPrep(unittest.TestCase):
    def setUp(self) -> None:
        self.service = SkierContextService()

    def test_valid_weekend_request_parses_cleanly(self) -> None:
        raw = {
            "request_id": "REQ-101",
            "skier_id": "SKR-42",
            "skill_level": "black",
            "gear_type": "ski",
            "session_slot": "morning",
            "max_wait_min": 10.0,
            "target_elevation_m": 2050.0,
            "target_pitch_deg": 28.0,
            "requested_utc": "2026-12-06T01:30:00Z",
            "preferred_zones": ["north_wall", "glade_trees"],
            "requested_slots": 8,
        }
        prepared = self.service.prepare_context(raw)
        self.assertFalse(prepared.degraded)
        self.assertEqual(prepared.diagnostics, ())
        self.assertEqual(prepared.context.skill_level, "black")
        self.assertEqual(prepared.context.skill_rank, 2)
        self.assertFalse(prepared.context.night_mode)
        self.assertEqual(prepared.context.preferred_zones, ("north_wall", "glade_trees"))

    def test_chinese_aliases_normalized_with_diagnostics(self) -> None:
        raw = {
            "request_id": "REQ-ALIAS-01",
            "skier_id": "SKR-99",
            "skill_level": "高级黑道",
            "gear_type": "单板",
            "session_slot": "夜场",
            "max_wait_min": 12.0,
            "target_elevation_m": 1800.0,
            "target_pitch_deg": 25.0,
            "requested_utc": "2026-12-06T12:00:00Z",
            "preferred_zones": ["北壁", "公园"],
            "requested_slots": 6,
        }
        prepared = self.service.prepare_context(raw)
        self.assertTrue(prepared.degraded)
        self.assertEqual(prepared.context.skill_level, "black")
        self.assertEqual(prepared.context.gear_type, "snowboard")
        self.assertEqual(prepared.context.session_slot, "night")
        self.assertTrue(prepared.context.night_mode)
        self.assertEqual(prepared.context.preferred_zones, ("north_wall", "terrain_park"))
        codes = {d.reason_code for d in prepared.diagnostics}
        self.assertIn("SKILL_ALIAS_NORMALIZED", codes)
        self.assertIn("GEAR_ALIAS_NORMALIZED", codes)
        self.assertIn("SESSION_ALIAS_NORMALIZED", codes)

    def test_wait_tolerance_and_slots_clamped(self) -> None:
        raw = {
            "request_id": "REQ-CLAMP",
            "skier_id": "SKR-CLAMP",
            "skill_level": "blue",
            "gear_type": "ski",
            "session_slot": "midday",
            "max_wait_min": 240.0,
            "requested_slots": 99,
            "requested_utc": "2026-12-06T04:00:00Z",
        }
        prepared = self.service.prepare_context(raw)
        self.assertEqual(prepared.context.max_wait_min, 90.0)
        self.assertEqual(prepared.context.requested_slots, 20)
        codes = {d.reason_code for d in prepared.diagnostics}
        self.assertIn("WAIT_TOLERANCE_CLAMPED", codes)
        self.assertIn("SLOTS_CLAMPED", codes)

    def test_unknown_zone_and_naive_timestamp_handled(self) -> None:
        raw = {
            "request_id": "REQ-NAIVE",
            "skier_id": "SKR-NAIVE",
            "skill_level": "green",
            "gear_type": "snowboard",
            "session_slot": "morning",
            "requested_utc": "2026-12-06T03:00:00",
            "preferred_zones": ["east_bowl", "moon_crater"],
        }
        prepared = self.service.prepare_context(raw)
        self.assertEqual(prepared.context.preferred_zones, ("east_bowl",))
        self.assertEqual(prepared.context.requested_utc, "2026-12-06T03:00:00Z")
        codes = {d.reason_code for d in prepared.diagnostics}
        self.assertIn("NAIVE_TIMESTAMP_ASSUMED_UTC", codes)
        self.assertIn("UNKNOWN_ZONE_IGNORED", codes)

    def test_missing_identifiers_and_nan_metrics_defaulted(self) -> None:
        raw = {
            "skill_level": "unknown_tier",
            "max_wait_min": float("nan"),
            "target_elevation_m": "not_a_number",
            "requested_utc": "bad-date",
        }
        prepared = self.service.prepare_context(raw)
        self.assertTrue(prepared.degraded)
        self.assertEqual(prepared.context.request_id, "REQ-ANON-001")
        self.assertEqual(prepared.context.skier_id, "SKR-GUEST")
        self.assertEqual(prepared.context.skill_level, "blue")
        self.assertEqual(prepared.context.max_wait_min, 15.0)
        self.assertEqual(prepared.context.target_elevation_m, 1750.0)

    def test_batch_summary_and_fingerprint_determinism(self) -> None:
        req_a = {
            "request_id": "R1",
            "skier_id": "S1",
            "skill_level": "blue",
            "gear_type": "snowboard",
            "session_slot": "night",
            "requested_utc": "2026-12-06T12:00:00Z",
        }
        req_b = dict(req_a)
        req_b["request_id"] = "R2"
        batch = self.service.prepare_batch([req_a, req_b])
        self.assertEqual(batch[0].context.context_fingerprint, batch[1].context.context_fingerprint)
        passthrough = self.service.prepare_context(batch[0].context)
        self.assertIsInstance(passthrough.context, SkierContext)
        summary = self.service.summarize_batch(batch)
        self.assertEqual(summary.total_requests, 2)
        self.assertEqual(summary.night_requests, 2)
        self.assertEqual(summary.gear_distribution["snowboard"], 2)


if __name__ == "__main__":
    unittest.main()
