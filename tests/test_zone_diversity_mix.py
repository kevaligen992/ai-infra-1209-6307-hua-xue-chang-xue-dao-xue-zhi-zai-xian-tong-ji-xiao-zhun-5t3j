"""Unit tests for Hamilton largest-remainder quota conservation and zone diversity scattering."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ski_resort_rank.groom_window_rerank import GroomRerankResult, RerankedSlopeItem
from ski_resort_rank.slope_policy_vault import SlopePolicyVaultService
from ski_resort_rank.zone_diversity_mix import ZoneDiversityMixService


def _make_item(
    slope_id: str,
    zone: str,
    difficulty: str,
    score: float,
) -> RerankedSlopeItem:
    return RerankedSlopeItem(
        slope_id=slope_id,
        name=f"Trail {slope_id}",
        zone=zone,
        difficulty=difficulty,
        fine_prob=score,
        freshness_factor=0.9,
        freshness_multiplier=1.2,
        closure_multiplier=1.0,
        final_score=score,
        fresh_powder_cm=25.0,
        chairlift_wait_min=5.0,
        closure_status="open",
    )


class TestZoneDiversityMix(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.vault = SlopePolicyVaultService(db_path=Path(self.tmpdir.name) / "policy.sqlite")
        self.service = ZoneDiversityMixService(policy_vault=self.vault)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_largest_remainder_exact_conservation_across_slot_counts(self) -> None:
        shares = {
            "east_bowl": 0.33,
            "north_wall": 0.33,
            "terrain_park": 0.17,
            "glade_trees": 0.17,
        }
        for total_slots in (0, 1, 3, 5, 7, 10, 13, 19):
            plan = self.service.allocate_quotas(total_slots, shares)
            self.assertTrue(plan.conserved)
            self.assertEqual(sum(plan.quotas.values()), total_slots)
            self.assertTrue(all(v >= 0 for v in plan.quotas.values()))

    def test_largest_remainder_deterministic_tie_breaking(self) -> None:
        equal_shares = {"east_bowl": 1.0, "north_wall": 1.0, "terrain_park": 1.0}
        plan = self.service.allocate_quotas(5, equal_shares)
        self.assertEqual(sum(plan.quotas.values()), 5)
        # Sorted by (-remainder, -weight, name): east_bowl & north_wall receive extra slot
        self.assertEqual(plan.quotas["east_bowl"], 2)
        self.assertEqual(plan.quotas["north_wall"], 2)
        self.assertEqual(plan.quotas["terrain_park"], 1)

    def test_sliding_window_prevents_consecutive_same_zone_streak(self) -> None:
        candidates = (
            _make_item("E1", "east_bowl", "blue", 0.95),
            _make_item("E2", "east_bowl", "blue", 0.92),
            _make_item("E3", "east_bowl", "black", 0.90),
            _make_item("N1", "north_wall", "black", 0.85),
            _make_item("N2", "north_wall", "blue", 0.82),
            _make_item("P1", "terrain_park", "green", 0.78),
            _make_item("G1", "glade_trees", "black", 0.76),
            _make_item("G2", "glade_trees", "double_black", 0.70),
        )
        policy = self.vault.get_active_policy()
        rerank = GroomRerankResult(
            request_id="REQ-MIX-1",
            evaluation_utc="2026-12-06T01:30:00Z",
            policy_version=policy.version,
            config_hash=policy.config_hash,
            ood_rejected=False,
            items=candidates,
        )
        mixed = self.service.mix_trails(rerank, target_slots=8, policy=policy)
        self.assertEqual(len(mixed.slate), 8)
        self.assertEqual(mixed.audit.consecutive_same_zone_pairs, 0)
        self.assertEqual(mixed.audit.zone_window_violations, 0)
        self.assertGreater(mixed.audit.streak_breaks_applied, 0)
        self.assertIn("ZONE_STREAK_BROKEN", mixed.reason_codes)

    def test_difficulty_sliding_window_prevents_three_identical_in_row(self) -> None:
        candidates = (
            _make_item("E1", "east_bowl", "black", 0.95),
            _make_item("N1", "north_wall", "black", 0.93),
            _make_item("G1", "glade_trees", "black", 0.91),
            _make_item("P1", "terrain_park", "blue", 0.80),
            _make_item("E2", "east_bowl", "green", 0.75),
            _make_item("N2", "north_wall", "double_black", 0.72),
        )
        policy = self.vault.get_active_policy()
        rerank = GroomRerankResult(
            request_id="REQ-MIX-DIFF",
            evaluation_utc="2026-12-06T01:30:00Z",
            policy_version=policy.version,
            config_hash=policy.config_hash,
            ood_rejected=False,
            items=candidates,
        )
        mixed = self.service.mix_trails(rerank, target_slots=6, policy=policy)
        self.assertEqual(mixed.audit.difficulty_window_violations, 0)
        self.assertEqual(mixed.audit.consecutive_same_zone_pairs, 0)

    def test_ood_rejected_rerank_returns_empty_slate(self) -> None:
        policy = self.vault.get_active_policy()
        rerank = GroomRerankResult(
            request_id="REQ-OOD",
            evaluation_utc="2026-07-01T01:30:00Z",
            policy_version=policy.version,
            config_hash=policy.config_hash,
            ood_rejected=True,
            items=(),
        )
        mixed = self.service.mix_trails(rerank, target_slots=6, policy=policy)
        self.assertTrue(mixed.ood_rejected)
        self.assertEqual(mixed.slate, ())
        self.assertIn("OOD_REJECTED_EMPTY_SLATE", mixed.reason_codes)

    def test_single_zone_fallback_still_fills_slots_without_crashing(self) -> None:
        candidates = (
            _make_item("E1", "east_bowl", "blue", 0.9),
            _make_item("E2", "east_bowl", "green", 0.8),
            _make_item("E3", "east_bowl", "black", 0.7),
        )
        policy = self.vault.get_active_policy()
        rerank = GroomRerankResult(
            request_id="REQ-ONE-ZONE",
            evaluation_utc="2026-12-06T01:30:00Z",
            policy_version=policy.version,
            config_hash=policy.config_hash,
            ood_rejected=False,
            items=candidates,
        )
        mixed = self.service.mix_trails(rerank, target_slots=3, policy=policy)
        self.assertEqual(len(mixed.slate), 3)
        self.assertEqual(mixed.audit.distinct_zones, 1)


if __name__ == "__main__":
    unittest.main()
