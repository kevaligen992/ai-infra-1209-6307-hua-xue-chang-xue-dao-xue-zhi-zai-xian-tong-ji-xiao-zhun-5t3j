"""Unit tests for fine-ranking, max-shifted LogSumExp/Softmax, calibration, and OOD refusal."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from ski_resort_rank.powder_fine_ranker import PowderFineRankerService
from ski_resort_rank.skier_ctx_prep import SkierContextService
from ski_resort_rank.slope_policy_vault import SlopePolicyVaultService
from ski_resort_rank.slope_welford_norm import SlopeNormalizationService


def _catalog() -> list[dict[str, object]]:
    return [
        {
            "slope_id": "SL-A",
            "name": "East Blue",
            "zone": "east_bowl",
            "difficulty": "blue",
            "vertical_drop_m": 420.0,
            "pitch_deg": 18.0,
            "fresh_powder_cm": 32.0,
            "chairlift_wait_min": 5.0,
            "base_elevation_m": 1750.0,
            "catwalk_ratio": 0.05,
            "night_lit": True,
            "last_groomed_utc": "2026-12-06T00:30:00Z",
        },
        {
            "slope_id": "SL-B",
            "name": "North Double Black",
            "zone": "north_wall",
            "difficulty": "double_black",
            "vertical_drop_m": 820.0,
            "pitch_deg": 39.0,
            "fresh_powder_cm": 45.0,
            "chairlift_wait_min": 4.0,
            "base_elevation_m": 2200.0,
            "catwalk_ratio": 0.02,
            "night_lit": False,
            "last_groomed_utc": "2026-12-06T00:00:00Z",
        },
        {
            "slope_id": "SL-C",
            "name": "Green Catwalk",
            "zone": "terrain_park",
            "difficulty": "green",
            "vertical_drop_m": 160.0,
            "pitch_deg": 9.0,
            "fresh_powder_cm": 12.0,
            "chairlift_wait_min": 18.0,
            "base_elevation_m": 1520.0,
            "catwalk_ratio": 0.6,
            "night_lit": True,
            "last_groomed_utc": "2026-12-05T23:00:00Z",
        },
    ]


class TestPowderFineRanker(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "policy.sqlite"
        self.vault = SlopePolicyVaultService(db_path=self.db_path)
        self.ranker = PowderFineRankerService(policy_vault=self.vault)
        self.ctx_svc = SkierContextService()
        self.norm_svc = SlopeNormalizationService()

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_extreme_logits_plus_minus_500_softmax_and_lse_stable(self) -> None:
        extreme = [-500.0, -250.0, 0.0, 499.0, 500.0]
        lse = self.ranker.logsumexp_stable(extreme)
        self.assertTrue(math.isfinite(lse))
        self.assertGreater(lse, 500.0)
        self.assertLess(lse, 501.0)

        probs = self.ranker.softmax_stable(extreme, temperature=1.0)
        self.assertTrue(all(math.isfinite(p) and p >= 0.0 for p in probs))
        self.assertAlmostEqual(sum(probs), 1.0, places=12)
        self.assertGreater(probs[-1], probs[-2])

        all_neg = [-500.0, -501.0, -502.0]
        probs_neg = self.ranker.softmax_stable(all_neg, temperature=1.0)
        self.assertTrue(all(math.isfinite(p) and p > 0.0 for p in probs_neg))
        self.assertAlmostEqual(sum(probs_neg), 1.0, places=12)

    def test_extreme_logit_bias_in_rank_candidates_does_not_overflow(self) -> None:
        ctx = self.ctx_svc.prepare_context(
            {
                "request_id": "REQ-EXTREME",
                "skier_id": "SKR-1",
                "skill_level": "blue",
                "gear_type": "ski",
                "session_slot": "morning",
                "requested_utc": "2026-12-06T01:30:00Z",
            }
        ).context
        norm_res = self.norm_svc.normalize_slopes(_catalog())
        ranked = self.ranker.rank_candidates(
            ctx,
            norm_res,
            extra_logit_bias={"SL-A": 500.0, "SL-B": -500.0, "SL-C": 498.5},
        )
        self.assertFalse(ranked.ood_check.is_ood)
        self.assertTrue(math.isfinite(ranked.logsumexp_value))
        total_p = sum(c.calibrated_prob for c in ranked.candidates)
        self.assertAlmostEqual(total_p, 1.0, places=10)
        self.assertEqual(ranked.candidates[0].slope_id, "SL-A")

    def test_temperature_scaling_reduces_ece_on_overconfident_logits(self) -> None:
        # Overconfident logits whose true click rate is ~0.70 at logit=+4.0 and ~0.30 at logit=-4.0
        logits = [4.0] * 10 + [-4.0] * 10 + [2.5] * 10 + [-2.5] * 10
        labels = [1] * 7 + [0] * 3 + [1] * 3 + [0] * 7 + [1] * 6 + [0] * 4 + [1] * 4 + [0] * 6
        report = self.ranker.calibrate_temperature(logits, labels)
        self.assertGreater(report.temperature, 1.5)
        self.assertLess(report.ece_after, report.ece_before)
        self.assertLess(report.nll_after, report.nll_before)

    def test_ood_rejects_off_season_and_out_of_envelope_requests(self) -> None:
        norm_res = self.norm_svc.normalize_slopes(_catalog())
        summer_ctx = self.ctx_svc.prepare_context(
            {
                "request_id": "REQ-SUMMER",
                "skier_id": "SKR-S",
                "skill_level": "blue",
                "target_elevation_m": 1800.0,
                "target_pitch_deg": 18.0,
                "requested_utc": "2026-07-15T02:00:00Z",
            }
        ).context
        res_summer = self.ranker.rank_candidates(summer_ctx, norm_res)
        self.assertTrue(res_summer.ood_check.is_ood)
        self.assertIn("OOD_OFF_SEASON", res_summer.ood_check.reason_codes)
        self.assertEqual(res_summer.candidates, ())

        extreme_elev_ctx = self.ctx_svc.prepare_context(
            {
                "request_id": "REQ-EVEREST",
                "skier_id": "SKR-E",
                "skill_level": "double_black",
                "target_elevation_m": 8848.0,
                "target_pitch_deg": 75.0,
                "requested_utc": "2026-12-06T02:00:00Z",
            }
        ).context
        res_elev = self.ranker.rank_candidates(extreme_elev_ctx, norm_res)
        self.assertTrue(res_elev.ood_check.is_ood)
        self.assertIn("OOD_ELEVATION_ENVELOPE", res_elev.ood_check.reason_codes)
        self.assertIn("OOD_PITCH_ENVELOPE", res_elev.ood_check.reason_codes)

    def test_night_session_prefers_lit_trails(self) -> None:
        norm_res = self.norm_svc.normalize_slopes(_catalog())
        night_ctx = self.ctx_svc.prepare_context(
            {
                "request_id": "REQ-NIGHT",
                "skier_id": "SKR-N",
                "skill_level": "blue",
                "gear_type": "snowboard",
                "session_slot": "night",
                "max_wait_min": 12.0,
                "requested_utc": "2026-12-06T12:00:00Z",
            }
        ).context
        ranked = self.ranker.rank_candidates(night_ctx, norm_res)
        self.assertEqual(ranked.candidates[0].slope_id, "SL-A")
        self.assertTrue(ranked.candidates[0].night_lit)

    def test_policy_publish_invalidates_fine_ranker_cache(self) -> None:
        norm_res = self.norm_svc.normalize_slopes(_catalog())
        ctx = self.ctx_svc.prepare_context(
            {
                "request_id": "REQ-CACHE",
                "skier_id": "SKR-C",
                "skill_level": "blue",
                "requested_utc": "2026-12-06T01:30:00Z",
            }
        ).context
        first = self.ranker.rank_candidates(ctx, norm_res)
        second = self.ranker.rank_candidates(ctx, norm_res)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)

        self.vault.publish_policy(
            expected_version=1,
            updates={"calibration_temperature": 2.4},
            actor="ops_test",
            note="raise temperature",
        )
        third = self.ranker.rank_candidates(ctx, norm_res)
        self.assertFalse(third.cache_hit)
        self.assertEqual(third.policy_version, 2)
        self.assertNotEqual(third.config_hash, first.config_hash)
        self.assertEqual(self.ranker.cache_stats()["invalidation_count"], 1)


if __name__ == "__main__":
    unittest.main()
