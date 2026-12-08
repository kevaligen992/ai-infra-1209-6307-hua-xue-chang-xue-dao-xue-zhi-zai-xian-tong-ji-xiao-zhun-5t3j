"""Unit tests for single-pass Welford slope telemetry standardization."""

from __future__ import annotations

import math
import unittest

from ski_resort_rank.slope_welford_norm import (
    SlopeFeatureRecord,
    SlopeNormalizationService,
)


def _sample_slopes() -> list[dict[str, object]]:
    return [
        {
            "slope_id": "SL-1",
            "name": "East Bowl 1",
            "zone": "east_bowl",
            "difficulty": "blue",
            "vertical_drop_m": 300.0,
            "pitch_deg": 15.0,
            "fresh_powder_cm": 20.0,
            "chairlift_wait_min": 4.0,
            "base_elevation_m": 1600.0,
            "catwalk_ratio": 0.1,
            "night_lit": True,
            "last_groomed_utc": "2026-12-06T00:00:00Z",
        },
        {
            "slope_id": "SL-2",
            "name": "North Wall 2",
            "zone": "north_wall",
            "difficulty": "black",
            "vertical_drop_m": 600.0,
            "pitch_deg": 27.0,
            "fresh_powder_cm": 35.0,
            "chairlift_wait_min": 8.0,
            "base_elevation_m": 1900.0,
            "catwalk_ratio": 0.05,
            "night_lit": False,
            "last_groomed_utc": "2026-12-06T00:30:00Z",
        },
        {
            "slope_id": "SL-3",
            "name": "Glade 3",
            "zone": "glade_trees",
            "difficulty": "double_black",
            "vertical_drop_m": 750.0,
            "pitch_deg": 36.0,
            "fresh_powder_cm": 44.0,
            "chairlift_wait_min": 2.0,
            "base_elevation_m": 2150.0,
            "catwalk_ratio": 0.02,
            "night_lit": False,
            "last_groomed_utc": "2026-12-06T01:00:00Z",
        },
        {
            "slope_id": "SL-4",
            "name": "Park 4",
            "zone": "terrain_park",
            "difficulty": "green",
            "vertical_drop_m": 150.0,
            "pitch_deg": 9.0,
            "fresh_powder_cm": 11.0,
            "chairlift_wait_min": 10.0,
            "base_elevation_m": 1500.0,
            "catwalk_ratio": 0.2,
            "night_lit": True,
            "last_groomed_utc": "2026-12-05T23:00:00Z",
        },
    ]


class TestSlopeWelfordNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.service = SlopeNormalizationService()

    def test_standardization_zero_mean_unit_variance(self) -> None:
        result = self.service.normalize_slopes(_sample_slopes())
        self.assertEqual(len(result.vectors), 4)
        for field in ("vertical_drop_m", "pitch_deg", "fresh_powder_cm", "chairlift_wait_min"):
            z_vals = [v.z_scores[field] for v in result.vectors]
            mean_z = sum(z_vals) / len(z_vals)
            var_z = sum((z - mean_z) ** 2 for z in z_vals) / len(z_vals)
            self.assertAlmostEqual(mean_z, 0.0, places=10)
            self.assertAlmostEqual(var_z, 1.0, places=10)

    def test_large_offset_1e5_preserves_variance_and_zscores(self) -> None:
        base_res = self.service.normalize_slopes(_sample_slopes())
        offset_res = self.service.normalize_slopes(_sample_slopes(), elevation_offset_m=1e5)

        base_var = base_res.feature_stats["base_elevation_m"].variance
        offset_var = offset_res.feature_stats["base_elevation_m"].variance
        rel_err = abs(offset_var - base_var) / base_var
        self.assertLess(rel_err, 1e-9)
        self.assertAlmostEqual(
            offset_res.feature_stats["base_elevation_m"].mean,
            base_res.feature_stats["base_elevation_m"].mean + 1e5,
            places=6,
        )
        for v_base, v_off in zip(base_res.vectors, offset_res.vectors):
            self.assertAlmostEqual(
                v_base.z_scores["base_elevation_m"],
                v_off.z_scores["base_elevation_m"],
                places=9,
            )

    def test_huge_offset_1e9_remains_accurate(self) -> None:
        base_res = self.service.normalize_slopes(_sample_slopes())
        huge_res = self.service.normalize_slopes(_sample_slopes(), elevation_offset_m=1e9)
        base_std = base_res.feature_stats["base_elevation_m"].std
        huge_std = huge_res.feature_stats["base_elevation_m"].std
        self.assertAlmostEqual(base_std, huge_std, places=5)

    def test_constant_feature_prevents_zero_division(self) -> None:
        result = self.service.normalize_slopes(
            _sample_slopes(),
            constant_field_overrides={"chairlift_wait_min": 7.5},
        )
        stats = result.feature_stats["chairlift_wait_min"]
        self.assertTrue(stats.is_constant)
        self.assertEqual(stats.variance, 0.0)
        self.assertEqual(stats.std, 0.0)
        self.assertIn("CONSTANT_FEATURE:chairlift_wait_min", result.diagnostics)
        for vec in result.vectors:
            self.assertEqual(vec.z_scores["chairlift_wait_min"], 0.0)
            self.assertTrue(math.isfinite(vec.z_scores["chairlift_wait_min"]))

    def test_single_slope_catalog_handles_all_constant_columns(self) -> None:
        single = _sample_slopes()[:1]
        result = self.service.normalize_slopes(single)
        self.assertEqual(len(result.vectors), 1)
        for z_val in result.vectors[0].z_scores.values():
            self.assertEqual(z_val, 0.0)

    def test_parallel_chunk_merge_matches_single_pass(self) -> None:
        records = self.service.parse_slope_catalog(_sample_slopes())
        full = self.service.normalize_slopes(records)
        merged = self.service.merge_stream_chunks(records[:2], records[2:])
        for field in ("vertical_drop_m", "fresh_powder_cm", "base_elevation_m"):
            self.assertAlmostEqual(
                merged[field]["mean"],
                full.feature_stats[field].mean,
                places=6,
            )
            self.assertAlmostEqual(
                merged[field]["variance"],
                full.feature_stats[field].variance,
                places=6,
            )

    def test_dirty_non_finite_catalog_values_sanitized(self) -> None:
        dirty = [
            {
                "slope_id": "SL-DIRTY",
                "vertical_drop_m": "NaN",
                "pitch_deg": None,
                "fresh_powder_cm": -12.0,
                "chairlift_wait_min": -3.0,
                "catwalk_ratio": 1.8,
            }
        ]
        parsed = self.service.parse_slope_catalog(dirty)
        self.assertIsInstance(parsed[0], SlopeFeatureRecord)
        self.assertEqual(parsed[0].fresh_powder_cm, 0.0)
        self.assertEqual(parsed[0].chairlift_wait_min, 0.0)
        self.assertEqual(parsed[0].catwalk_ratio, 1.0)


if __name__ == "__main__":
    unittest.main()
