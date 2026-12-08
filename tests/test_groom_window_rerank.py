"""Unit tests for half-open UTC closure windows, powder freshness decay, and batch invariance."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ski_resort_rank.groom_window_rerank import (
    BatchRerankRequest,
    GroomWindowRerankService,
)
from ski_resort_rank.powder_fine_ranker import (
    FineRankCandidate,
    FineRankResult,
    OodCheckResult,
)
from ski_resort_rank.slope_policy_vault import SlopePolicyVaultService


def _candidate(
    slope_id: str,
    zone: str,
    prob: float,
    powder_cm: float,
    last_groomed_utc: str,
) -> FineRankCandidate:
    return FineRankCandidate(
        slope_id=slope_id,
        name=f"Slope {slope_id}",
        zone=zone,
        difficulty="black",
        raw_logit=1.0,
        calibrated_prob=prob,
        uncalibrated_prob=prob,
        fresh_powder_cm=powder_cm,
        chairlift_wait_min=5.0,
        last_groomed_utc=last_groomed_utc,
        night_lit=False,
    )


class TestGroomWindowRerank(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.vault = SlopePolicyVaultService(db_path=Path(self.tmpdir.name) / "policy.sqlite")
        self.service = GroomWindowRerankService(policy_vault=self.vault)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_half_open_adjacent_windows_never_collide_at_boundary(self) -> None:
        windows = [
            {
                "window_id": "CW-SLOT-1",
                "slope_id": "SL-NORTH-01",
                "reason": "snowcat_grooming",
                "start_utc": "2026-12-06T08:00:00Z",
                "end_utc": "2026-12-06T09:00:00Z",
                "severity": "hard_close",
            },
            {
                "window_id": "CW-SLOT-2",
                "slope_id": "SL-NORTH-01",
                "reason": "snowmaking_lance",
                "start_utc": "2026-12-06T09:00:00Z",
                "end_utc": "2026-12-06T10:00:00Z",
                "severity": "soft_demote",
            },
        ]
        # Exactly at 08:00:00Z -> only CW-SLOT-1 active
        closed_08, ids_08 = self.service.check_slope_closed_at("SL-NORTH-01", "2026-12-06T08:00:00Z", windows)
        self.assertTrue(closed_08)
        self.assertEqual(ids_08, ("CW-SLOT-1",))

        # Exactly at 09:00:00Z -> CW-SLOT-1 ended (open), only CW-SLOT-2 active (no collision)
        closed_09, ids_09 = self.service.check_slope_closed_at("SL-NORTH-01", "2026-12-06T09:00:00Z", windows)
        self.assertTrue(closed_09)
        self.assertEqual(ids_09, ("CW-SLOT-2",))

        # Exactly at 10:00:00Z -> both windows ended, slope is open
        closed_10, ids_10 = self.service.check_slope_closed_at("SL-NORTH-01", "2026-12-06T10:00:00Z", windows)
        self.assertFalse(closed_10)
        self.assertEqual(ids_10, ())

    def test_hard_close_drops_and_soft_demote_penalizes_at_exact_boundary(self) -> None:
        policy = self.vault.get_active_policy()
        fine = FineRankResult(
            request_id="REQ-BND",
            policy_version=policy.version,
            config_hash=policy.config_hash,
            temperature=1.65,
            logsumexp_value=1.0,
            ood_check=OodCheckResult(is_ood=False),
            candidates=(
                _candidate("SL-N1", "north_wall", 0.6, 30.0, "2026-12-06T08:00:00Z"),
                _candidate("SL-E1", "east_bowl", 0.4, 30.0, "2026-12-06T08:00:00Z"),
            ),
        )
        windows = [
            {
                "window_id": "CW-HARD",
                "slope_id": "SL-N1",
                "reason": "snowcat_grooming",
                "start_utc": "2026-12-06T08:00:00Z",
                "end_utc": "2026-12-06T09:00:00Z",
                "severity": "hard_close",
            },
            {
                "window_id": "CW-SOFT",
                "slope_id": "SL-N1",
                "reason": "snowmaking_lance",
                "start_utc": "2026-12-06T09:00:00Z",
                "end_utc": "2026-12-06T10:00:00Z",
                "severity": "soft_demote",
            },
        ]
        during_hard = self.service.rerank_single(fine, "2026-12-06T08:30:00Z", extra_closure_windows=windows)
        self.assertIn("SL-N1", during_hard.dropped_closed_ids)
        self.assertEqual([i.slope_id for i in during_hard.items], ["SL-E1"])

        at_boundary = self.service.rerank_single(fine, "2026-12-06T09:00:00Z", extra_closure_windows=windows)
        self.assertNotIn("SL-N1", at_boundary.dropped_closed_ids)
        self.assertIn("SL-N1", at_boundary.demoted_slope_ids)
        self.assertEqual(at_boundary.items[0].slope_id, "SL-E1")

    def test_powder_freshness_exponential_decay_favors_recent_groom(self) -> None:
        policy = self.vault.get_active_policy()
        fine = FineRankResult(
            request_id="REQ-FRESH",
            policy_version=policy.version,
            config_hash=policy.config_hash,
            temperature=1.65,
            logsumexp_value=1.0,
            ood_check=OodCheckResult(is_ood=False),
            candidates=(
                _candidate("SL-OLD", "east_bowl", 0.5, 30.0, "2026-12-05T14:00:00Z"),
                _candidate("SL-NEW", "north_wall", 0.5, 30.0, "2026-12-06T01:30:00Z"),
            ),
        )
        res = self.service.rerank_single(fine, "2026-12-06T02:00:00Z")
        self.assertEqual(res.items[0].slope_id, "SL-NEW")
        self.assertGreater(res.items[0].freshness_factor, res.items[1].freshness_factor)
        self.assertGreater(res.items[0].final_score, res.items[1].final_score)

    def test_malformed_closure_windows_isolated_without_breaking_pipeline(self) -> None:
        policy = self.vault.get_active_policy()
        fine = FineRankResult(
            request_id="REQ-DIRTY-WIN",
            policy_version=policy.version,
            config_hash=policy.config_hash,
            temperature=1.65,
            logsumexp_value=1.0,
            ood_check=OodCheckResult(is_ood=False),
            candidates=(_candidate("SL-E1", "east_bowl", 0.7, 25.0, "2026-12-06T01:00:00Z"),),
        )
        dirty_windows = [
            {
                "window_id": "BAD-REVERSED",
                "slope_id": "SL-E1",
                "start_utc": "2026-12-06T04:00:00Z",
                "end_utc": "2026-12-06T03:00:00Z",
                "severity": "hard_close",
            },
            {
                "window_id": "BAD-NO-TZ",
                "slope_id": "SL-E1",
                "start_utc": "2026-12-06T01:00:00",
                "end_utc": "2026-12-06T03:00:00",
                "severity": "hard_close",
            },
        ]
        res = self.service.rerank_single(fine, "2026-12-06T02:00:00Z", extra_closure_windows=dirty_windows)
        self.assertEqual(len(res.malformed_windows), 2)
        self.assertEqual(len(res.items), 1)
        self.assertEqual(res.items[0].closure_status, "open")

    def test_batch_invariance_single_vs_padded_multi_request_batch(self) -> None:
        policy = self.vault.get_active_policy()
        target_fine = FineRankResult(
            request_id="REQ-TARGET",
            policy_version=policy.version,
            config_hash=policy.config_hash,
            temperature=1.65,
            logsumexp_value=1.2,
            ood_check=OodCheckResult(is_ood=False),
            candidates=(
                _candidate("SL-1", "east_bowl", 0.45, 32.0, "2026-12-06T00:30:00Z"),
                _candidate("SL-2", "north_wall", 0.35, 18.0, "2026-12-05T20:00:00Z"),
                _candidate("SL-3", "glade_trees", 0.20, 42.0, "2026-12-06T01:15:00Z"),
            ),
        )
        longer_peer = FineRankResult(
            request_id="REQ-LONG-PEER",
            policy_version=policy.version,
            config_hash=policy.config_hash,
            temperature=1.65,
            logsumexp_value=2.0,
            ood_check=OodCheckResult(is_ood=False),
            candidates=tuple(
                _candidate(f"PEER-{i}", "terrain_park", 0.1 * (i + 1), 10.0 + i, "2026-12-06T00:00:00Z")
                for i in range(7)
            ),
        )
        shorter_peer = FineRankResult(
            request_id="REQ-SHORT-PEER",
            policy_version=policy.version,
            config_hash=policy.config_hash,
            temperature=1.65,
            logsumexp_value=0.4,
            ood_check=OodCheckResult(is_ood=False),
            candidates=(_candidate("SHORT-1", "east_bowl", 0.99, 5.0, "2026-12-05T18:00:00Z"),),
        )

        single_out = self.service.rerank_single(target_fine, "2026-12-06T02:00:00Z")
        batch_out = self.service.rerank_batch(
            [
                BatchRerankRequest(fine_result=longer_peer, evaluation_utc="2026-12-06T02:00:00Z"),
                BatchRerankRequest(fine_result=target_fine, evaluation_utc="2026-12-06T02:00:00Z"),
                BatchRerankRequest(fine_result=shorter_peer, evaluation_utc="2026-12-06T02:00:00Z"),
            ]
        )
        matched = batch_out[1]
        self.assertEqual([i.slope_id for i in single_out.items], [i.slope_id for i in matched.items])
        for item_single, item_batch in zip(single_out.items, matched.items):
            self.assertLess(abs(item_single.final_score - item_batch.final_score), 1e-6)
            self.assertAlmostEqual(item_single.final_score, item_batch.final_score, places=12)

    def test_policy_update_invalidates_reranker_cache(self) -> None:
        policy = self.vault.get_active_policy()
        fine = FineRankResult(
            request_id="REQ-RCACHE",
            policy_version=policy.version,
            config_hash=policy.config_hash,
            temperature=1.65,
            logsumexp_value=1.0,
            ood_check=OodCheckResult(is_ood=False),
            candidates=(_candidate("SL-1", "east_bowl", 0.7, 30.0, "2026-12-06T00:30:00Z"),),
        )
        r1 = self.service.rerank_single(fine, "2026-12-06T02:00:00Z")
        r2 = self.service.rerank_single(fine, "2026-12-06T02:00:00Z")
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)

        self.vault.publish_policy(
            expected_version=1,
            updates={"powder_freshness_half_life_hours": 3.0},
            actor="ops_groom",
            note="faster decay on warm weekend",
        )
        r3 = self.service.rerank_single(fine, "2026-12-06T02:00:00Z")
        self.assertFalse(r3.cache_hit)
        self.assertLess(r3.items[0].freshness_factor, r1.items[0].freshness_factor)
        self.assertEqual(self.service.cache_stats()["invalidation_count"], 1)


if __name__ == "__main__":
    unittest.main()
