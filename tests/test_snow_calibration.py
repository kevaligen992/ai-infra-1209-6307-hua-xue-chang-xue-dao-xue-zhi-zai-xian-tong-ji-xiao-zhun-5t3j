"""Unit tests for fixed-catalog streaming snow calibration, receipts, gaps, and memory bounds."""

from __future__ import annotations

import math
import tempfile
import tracemalloc
import unittest
from pathlib import Path

from ski_resort_rank.core.resort_wal_store import StalePolicyVersionError, canonical_payload_hash
from ski_resort_rank.slope_policy_vault import SlopePolicyVaultService
from ski_resort_rank.snow_calibration import (
    CALIBRATION_POLICY_KEY,
    CANONICAL_UNITS,
    CalibrationPublishReceipt,
    SnowCalibrationService,
    cross_check_receipt_against_score,
    extract_calibration_binding,
    verify_calibration_receipt,
)
from ski_resort_rank.snow_calibration.contracts import (
    REASON_LATE_GAP,
    REASON_NEVER_REPORTED,
    REASON_RETRACTED_GAP,
    REASON_UNKNOWN_SLOPE,
)
from ski_resort_rank.snow_calibration.engine import SnowCalibrationEngine


def _catalog() -> list[dict[str, str]]:
    return [
        {"slope_id": "SL-A", "zone": "east_bowl"},
        {"slope_id": "SL-B", "zone": "east_bowl"},
        {"slope_id": "SL-C", "zone": "north_wall"},
        {"slope_id": "SL-D", "zone": "north_wall"},
    ]


def _obs(batch_id: str, slope_id: str, metric: str, value: float, unit: str, **kw):
    payload = {
        "batch_id": batch_id,
        "slope_id": slope_id,
        "metric": metric,
        "value": value,
        "unit": unit,
        "observed_utc": "2026-12-06T01:00:00Z",
    }
    payload.update(kw)
    return payload


def _full_observation_set(prefix: str) -> list[dict[str, object]]:
    """Deterministic full-catalog observation set covering all three calibration metrics."""
    rows: list[dict[str, object]] = []
    for idx, slope in enumerate(("SL-A", "SL-B", "SL-C", "SL-D")):
        rows.append(_obs(prefix, slope, "fresh_powder_cm", 10.0 + idx * 5.0, "cm"))
        rows.append(_obs(prefix, slope, "base_elevation_m", 1500.0 + idx * 200.0, "m"))
        rows.append(_obs(prefix, slope, "chairlift_wait_min", 3.0 + idx, "min"))
    return rows


class TestSnowCalibrationEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = SnowCalibrationEngine(_catalog())

    def test_fixed_catalog_rejects_unknown_slopes(self) -> None:
        notices = self.engine.ingest(
            [_obs("b1", "SL-UNKNOWN", "fresh_powder_cm", 12.0, "cm")]
        )
        self.assertEqual(self.engine.rejected_observation_count, 1)
        self.assertEqual(notices[0].reason_code, REASON_UNKNOWN_SLOPE)
        basis = self.engine.build_basis()
        self.assertEqual(tuple(basis.catalog_slope_ids), ("SL-A", "SL-B", "SL-C", "SL-D"))
        # Rejected telemetry never creates a catalog entry.
        self.assertTrue(all(s["count"] == 0 for s in basis.slope_stats["fresh_powder_cm"].values()))

    def test_unit_conversion_is_invariant(self) -> None:
        rows_mm = [
            _obs("b1", "SL-A", "fresh_powder_cm", 300.0, "mm"),
            _obs("b1", "SL-B", "fresh_powder_cm", 200.0, "mm"),
        ]
        rows_cm = [
            _obs("b1", "SL-A", "fresh_powder_cm", 30.0, "cm"),
            _obs("b1", "SL-B", "fresh_powder_cm", 20.0, "cm"),
        ]
        self.engine.ingest(rows_mm, close_after=True)
        other = SnowCalibrationEngine(_catalog())
        other.ingest(rows_cm, close_after=True)
        self.assertEqual(
            self.engine.build_basis().basis_digest,
            other.build_basis().basis_digest,
        )

    def test_shuffled_and_split_batches_produce_identical_basis(self) -> None:
        full = _full_observation_set("storm-batch")
        engine_split = SnowCalibrationEngine(_catalog())
        engine_split.ingest(full[:4])
        engine_split.ingest(full[4:8])
        engine_split.ingest(full[8:], close_after=True)

        engine_single = SnowCalibrationEngine(_catalog())
        shuffled = list(reversed(full))
        engine_single.ingest(shuffled, close_after=True)

        basis_split = engine_split.build_basis()
        basis_single = engine_single.build_basis()
        self.assertEqual(basis_split.basis_digest, basis_single.basis_digest)
        for metric in basis_split.metrics:
            for slope_id, stats in basis_split.slope_stats[metric].items():
                self.assertEqual(
                    stats,
                    basis_single.slope_stats[metric][slope_id],
                )

    def test_repeated_ingest_after_completion_keeps_scores_consistent(self) -> None:
        full = _full_observation_set("storm-batch")
        engine_a = SnowCalibrationEngine(_catalog())
        engine_a.ingest(full, close_after=True)
        engine_b = SnowCalibrationEngine(_catalog())
        # Other unrelated traffic arrives first, then the same full batch is completed
        # in three shuffled chunks; the final cell value multiset must be identical.
        engine_b.ingest([_obs("other", "SL-C", "base_elevation_m", 2100.0, "m")], close_after=True)
        shuffled = list(reversed(full))
        engine_b.ingest(shuffled[:4])
        engine_b.ingest(shuffled[4:8])
        engine_b.ingest(shuffled[8:], close_after=True)
        # The unrelated batch cell differs; every other cell must match exactly.
        basis_a = engine_a.build_basis()
        basis_b = engine_b.build_basis()
        for metric in basis_a.metrics:
            for slope_id in basis_a.catalog_slope_ids:
                if slope_id == "SL-C" and metric == "base_elevation_m":
                    continue
                self.assertEqual(
                    basis_a.slope_stats[metric][slope_id],
                    basis_b.slope_stats[metric][slope_id],
                )
        self.assertNotEqual(
            basis_a.slope_stats["base_elevation_m"]["SL-C"],
            basis_b.slope_stats["base_elevation_m"]["SL-C"],
        )

    def test_duplicate_reading_last_write_wins(self) -> None:
        self.engine.ingest([_obs("b1", "SL-A", "fresh_powder_cm", 30.0, "cm")])
        notices = self.engine.ingest([_obs("b1", "SL-A", "fresh_powder_cm", 18.0, "cm")], close_after=True)
        self.assertEqual(self.engine.duplicate_observation_count, 1)
        self.assertEqual(notices[0].reason_code, "CALIB_DUPLICATE_LAST_WRITE_WINS")
        stats = self.engine.build_basis().slope_stats["fresh_powder_cm"]["SL-A"]
        self.assertEqual(stats["count"], 1)
        self.assertAlmostEqual(stats["mean"], 18.0, places=9)

    def test_retraction_removes_exact_contribution_and_opens_audited_gap(self) -> None:
        self.engine.ingest(
            [
                _obs("b1", "SL-A", "fresh_powder_cm", 30.0, "cm"),
                _obs("b1", "SL-B", "fresh_powder_cm", 20.0, "cm"),
                _obs("b1", "SL-C", "fresh_powder_cm", 10.0, "cm"),
                _obs("b1", "SL-D", "fresh_powder_cm", 40.0, "cm"),
            ]
        )
        self.engine.retract_batch("b1")
        self.engine.ingest(
            [
                _obs("b2", "SL-A", "fresh_powder_cm", 30.0, "cm"),
                _obs("b2", "SL-B", "fresh_powder_cm", 20.0, "cm"),
            ],
            close_after=True,
        )
        basis = self.engine.build_basis()
        north = next(z for z in basis.zone_quality if z.zone == "north_wall" and z.metric == "fresh_powder_cm")
        # The retracted north-zone cells are excluded rather than scored as zero.
        self.assertIsNone(north.mean_value)
        self.assertEqual(north.slope_coverage, 0.0)
        self.assertEqual(north.missing_slope_ids, ("SL-C", "SL-D"))
        self.assertTrue(
            any(g.reason_code == REASON_RETRACTED_GAP and g.slope_id == "SL-C" for g in basis.gaps)
        )

    def test_missing_cells_are_late_gaps_not_zero_quality(self) -> None:
        self.engine.ingest(
            [_obs("b1", "SL-A", "fresh_powder_cm", 30.0, "cm")],
            close_after=True,
        )
        basis = self.engine.build_basis()
        late_gaps = {g.slope_id for g in basis.gaps if g.reason_code == REASON_LATE_GAP}
        self.assertIn("SL-D", late_gaps)
        north = next(z for z in basis.zone_quality if z.zone == "north_wall" and z.metric == "fresh_powder_cm")
        self.assertIsNone(north.mean_value)
        self.assertEqual(north.slope_coverage, 0.0)

    def test_never_reported_gap_before_any_traffic(self) -> None:
        basis = SnowCalibrationEngine(_catalog()).build_basis()
        self.assertTrue(all(g.reason_code == REASON_NEVER_REPORTED for g in basis.gaps))

    def test_late_reading_after_batch_close_is_excluded(self) -> None:
        self.engine.ingest([_obs("b1", "SL-A", "fresh_powder_cm", 30.0, "cm")], close_after=True)
        notices = self.engine.ingest([_obs("b1", "SL-A", "fresh_powder_cm", 88.0, "cm")])
        self.assertEqual(notices[0].reason_code, REASON_LATE_GAP)
        stats = self.engine.build_basis().slope_stats["fresh_powder_cm"]["SL-A"]
        self.assertAlmostEqual(stats["mean"], 30.0, places=9)

    def test_retracting_unknown_batch_does_not_close_or_mutate_statistics(self) -> None:
        self.engine.ingest([_obs("b1", "SL-A", "fresh_powder_cm", 30.0, "cm")], close_after=True)
        gaps = self.engine.retract_batch("batch-that-never-existed")
        self.assertEqual(gaps[0].reason_code, REASON_RETRACTED_GAP)
        # A phantom batch id must not be registered as a closed batch.
        self.assertNotIn("batch-that-never-existed", self.engine._closed_batches)
        # The real cell statistics are untouched.
        stats = self.engine.build_basis().slope_stats["fresh_powder_cm"]["SL-A"]
        self.assertEqual(stats["count"], 1)
        self.assertAlmostEqual(stats["mean"], 30.0, places=9)
        self.assertEqual(self.engine.retracted_observation_count, 0)

    def test_zone_quality_ignores_gaps_in_cross_zone_comparison(self) -> None:
        self.engine.ingest(
            [
                _obs("b1", "SL-A", "fresh_powder_cm", 30.0, "cm"),
                _obs("b1", "SL-B", "fresh_powder_cm", 20.0, "cm"),
                _obs("b1", "SL-C", "fresh_powder_cm", 10.0, "cm"),
                _obs("b1", "SL-D", "fresh_powder_cm", 40.0, "cm"),
            ],
            close_after=True,
        )
        basis_before = self.engine.build_basis()
        before = {z.zone: z for z in basis_before.zone_quality if z.metric == "fresh_powder_cm"}
        self.assertAlmostEqual(before["east_bowl"].mean_value, 25.0, places=9)

        # Only the north-zone batch is retracted; recall events carry the original readings
        # so the closed-batch contributions can be reversed exactly.
        gaps = []
        for slope_id, original in (("SL-C", 10.0), ("SL-D", 40.0)):
            gaps.extend(
                self.engine.ingest(
                    [_obs("b1", slope_id, "fresh_powder_cm", original, "cm", retracted=True)]
                )
            )
        self.assertTrue(all(g.reason_code == REASON_RETRACTED_GAP for g in gaps))
        basis_after = self.engine.build_basis()
        after = {z.zone: z for z in basis_after.zone_quality if z.metric == "fresh_powder_cm"}
        # East zone quality is untouched; the north gap is not counted as a decline to zero.
        self.assertAlmostEqual(after["east_bowl"].mean_value, before["east_bowl"].mean_value, places=9)
        self.assertEqual(after["east_bowl"].slope_coverage, 1.0)
        self.assertIsNone(after["north_wall"].mean_value)
        self.assertEqual(after["north_wall"].slope_coverage, 0.0)
        self.assertEqual(after["north_wall"].missing_slope_ids, ("SL-C", "SL-D"))

    def test_structural_memory_is_bounded_when_observations_grow_tenfold(self) -> None:
        def stream(engine: SnowCalibrationEngine, start: int, end: int) -> None:
            # One batch at a time, closed immediately: open-batch maps never accumulate,
            # so fold-state peak memory is bound to the fixed catalog regardless of N.
            for i in range(start, end):
                rows = []
                for slope in ("SL-A", "SL-B", "SL-C", "SL-D"):
                    for k, metric in enumerate(CANONICAL_UNITS):
                        rows.append(
                            _obs(
                                f"b{i}-{slope}-{metric}",
                                slope,
                                metric,
                                10.0 + (i % 40) + k,
                                CANONICAL_UNITS[metric],
                            )
                        )
                engine.ingest(rows, close_after=True)

        engine = SnowCalibrationEngine(_catalog())
        stream(engine, 0, 10)
        bytes_at_1x = engine.state_byte_estimate()
        peak_at_1x = engine.peak_state_bytes
        stream(engine, 10, 100)
        bytes_at_10x = engine.state_byte_estimate()
        self.assertEqual(engine.accepted_observation_count, 1200)
        # The 2x ceiling from the operational requirement; the fold state is catalog-bound.
        self.assertLessEqual(bytes_at_10x, bytes_at_1x * 2)
        self.assertLessEqual(engine.peak_state_bytes, peak_at_1x * 2)

    def test_tracemalloc_peak_growth_under_two_times_at_tenfold_volume(self) -> None:
        engine_file = SnowCalibrationEngine.__module__

        def stream_one_by_one(engine: SnowCalibrationEngine, count: int) -> None:
            # Emit observations one at a time so the caller never holds an N-row list;
            # the measured allocations are therefore attributable to engine fold state.
            for i in range(count):
                slope = ("SL-A", "SL-B", "SL-C", "SL-D")[i % 4]
                metric = tuple(CANONICAL_UNITS)[i % 3]
                engine.ingest(
                    [
                        _obs(
                            f"m{i}-{slope}-{metric}",
                            slope,
                            metric,
                            7.0 + (i % 35),
                            CANONICAL_UNITS[metric],
                        )
                    ],
                    close_after=True,
                )

        engine_small = SnowCalibrationEngine(_catalog())
        tracemalloc.start()
        stream_one_by_one(engine_small, 120)
        snapshot_small = tracemalloc.take_snapshot()
        tracemalloc.stop()
        peak_small = sum(
            stat.size for stat in snapshot_small.statistics("lineno") if engine_file in stat.traceback[0].filename
        )

        engine_large = SnowCalibrationEngine(_catalog())
        tracemalloc.start()
        stream_one_by_one(engine_large, 1200)
        snapshot_large = tracemalloc.take_snapshot()
        tracemalloc.stop()
        peak_large = sum(
            stat.size for stat in snapshot_large.statistics("lineno") if engine_file in stat.traceback[0].filename
        )

        self.assertEqual(engine_large.accepted_observation_count, 1200)
        self.assertLessEqual(peak_large, peak_small * 2)

    def test_basis_digest_is_canonical_and_stable(self) -> None:
        self.engine.ingest([_obs("b1", "SL-A", "fresh_powder_cm", 30.0, "cm")], close_after=True)
        basis = self.engine.build_basis()
        evidence = {k: v for k, v in basis.to_dict().items() if k != "basis_digest"}
        self.assertEqual(canonical_payload_hash(evidence), basis.basis_digest)


class TestSnowCalibrationService(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.vault = SlopePolicyVaultService(db_path=Path(self.tmpdir.name) / "policy.sqlite")
        self.service = SnowCalibrationService(_catalog(), self.vault)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _feed(self, service: SnowCalibrationService | None = None) -> None:
        target = service or self.service
        target.ingest_observations(
            [
                _obs("b1", "SL-A", "fresh_powder_cm", 300.0, "mm"),
                _obs("b1", "SL-B", "fresh_powder_cm", 20.0, "cm"),
                _obs("b1", "SL-C", "fresh_powder_cm", 10.0, "cm"),
                _obs("b1", "SL-D", "fresh_powder_cm", 40.0, "cm"),
            ],
            close_after=True,
        )

    def test_publish_uses_existing_policy_entry_and_returns_verifiable_receipt(self) -> None:
        self._feed()
        receipt, basis = self.service.publish_calibration(expected_version=1)
        self.assertIsInstance(receipt, CalibrationPublishReceipt)
        self.assertEqual(receipt.policy_version, 2)
        self.assertEqual(receipt.basis_digest, basis.basis_digest)
        self.assertGreater(receipt.peak_state_bytes, 0)
        active = self.vault.get_active_policy()
        self.assertEqual(active.version, 2)
        self.assertEqual(active.payload[CALIBRATION_POLICY_KEY]["basis_digest"], basis.basis_digest)

        checks = self.service.verify_receipt(receipt)
        self.assertTrue(checks["verified"])
        self.assertTrue(checks["basis_evidence_is_canonical"])
        self.assertTrue(checks["online_hash_recomputes"])

    def test_receipt_detects_version_skew_after_concurrent_publish(self) -> None:
        self._feed()
        receipt, _ = self.service.publish_calibration(expected_version=1)
        # Another actor publishes through the same vault (concurrent winner).
        self.vault.publish_policy(expected_version=2, updates={"calibration_temperature": 2.2})
        checks = verify_calibration_receipt(receipt, self.vault)
        self.assertFalse(checks["verified"])
        self.assertFalse(checks["receipt_version_matches_online"])

    def test_stale_expected_version_is_rejected_without_overwriting_active_policy(self) -> None:
        self._feed()
        self.service.publish_calibration(expected_version=1)
        self.service.ingest_observations(
            [_obs("b2", "SL-A", "fresh_powder_cm", 33.0, "cm")],
            close_after=True,
        )
        with self.assertRaises(StalePolicyVersionError) as ctx:
            self.service.publish_calibration(expected_version=1)
        self.assertEqual(ctx.exception.reason_code, "STALE_POLICY_VERSION")
        self.assertEqual(self.vault.get_active_policy().version, 2)

    def test_rollback_brings_back_receipt_corresponding_basis(self) -> None:
        self._feed()
        receipt_v2, basis_v2 = self.service.publish_calibration(expected_version=1)
        self.service.ingest_observations(
            [_obs("b2", "SL-A", "fresh_powder_cm", 33.0, "cm")],
            close_after=True,
        )
        receipt_v3, basis_v3 = self.service.publish_calibration(expected_version=2)
        restored, _ = self.vault.rollback_policy(expected_version=3, target_version=2)
        self.assertEqual(restored.version, 4)
        online_basis = self.vault.get_active_policy().payload[CALIBRATION_POLICY_KEY]
        self.assertEqual(online_basis["basis_digest"], basis_v2.basis_digest)
        self.assertNotEqual(online_basis["basis_digest"], basis_v3.basis_digest)

        # The v2 receipt's evidence matches the online basis again; v3 receipt is now stale.
        checks_v2 = verify_calibration_receipt(receipt_v2, self.vault)
        checks_v3 = verify_calibration_receipt(receipt_v3, self.vault)
        self.assertTrue(checks_v2["basis_digest_matches_online"])
        self.assertFalse(checks_v3["receipt_version_matches_online"])

    def test_empty_basis_publication_refused(self) -> None:
        with self.assertRaises(ValueError):
            self.service.publish_calibration(expected_version=1)

    def test_memory_telemetry_reports_tenfold_ceiling(self) -> None:
        def stream(start: int, end: int) -> None:
            # One batch at a time closed immediately, so open-batch maps never accumulate.
            for i in range(start, end):
                rows = []
                for slope in ("SL-A", "SL-B", "SL-C", "SL-D"):
                    for metric in CANONICAL_UNITS:
                        rows.append(
                            _obs(f"t{i}-{slope}-{metric}", slope, metric, 12.0 + (i % 20), CANONICAL_UNITS[metric])
                        )
                self.service.ingest_observations(rows, close_after=True)

        stream(0, 10)
        one_x = self.service.memory_telemetry()
        stream(10, 100)
        ten_x = self.service.memory_telemetry()
        self.assertEqual(ten_x["accepted_observation_count"], 1200)
        # Fold state is bound to the fixed catalog: current bytes stay flat and the
        # 10x-volume peak stays within twice the baseline catalog state.
        self.assertLessEqual(ten_x["current_state_bytes"], one_x["current_state_bytes"] * 2)
        self.assertLessEqual(ten_x["peak_state_bytes"], one_x["baseline_state_bytes"] * 2)

    def test_receipt_memory_growth_ratio_field_present_and_bounded(self) -> None:
        self._feed()
        receipt, _ = self.service.publish_calibration(expected_version=1)
        self.assertTrue(math.isfinite(receipt.memory_growth_ratio))
        self.assertLessEqual(receipt.memory_growth_ratio, 2.0)

    def test_calibration_binding_absent_before_publish_and_present_after(self) -> None:
        self.assertIsNone(extract_calibration_binding(self.vault.get_active_policy()))
        self._feed()
        receipt, basis = self.service.publish_calibration(expected_version=1)
        binding = extract_calibration_binding(self.vault.get_active_policy())
        self.assertIsNotNone(binding)
        self.assertEqual(binding["policy_version"], receipt.policy_version)
        self.assertEqual(binding["config_hash"], receipt.config_hash)
        self.assertEqual(binding["basis_digest"], basis.basis_digest)
        self.assertEqual(binding["catalog_digest"], basis.catalog_digest)
        self.assertEqual(binding["metrics"], basis.metrics)

    def test_cross_check_receipt_against_live_score_response(self) -> None:
        self._feed()
        receipt, _ = self.service.publish_calibration(expected_version=1)
        active = self.vault.get_active_policy()
        rank_response = {
            "policy": {
                "version": active.version,
                "config_hash": active.config_hash,
            },
            "calibration_binding": extract_calibration_binding(active),
        }
        checks = cross_check_receipt_against_score(receipt, rank_response)
        self.assertTrue(checks["verified"])

        # A score response served from a different revision must not match the receipt.
        drifted = dict(rank_response)
        drifted["policy"] = {"version": 99, "config_hash": "deadbeef"}
        drifted["calibration_binding"] = {
            **rank_response["calibration_binding"],
            "basis_digest": "0" * 64,
            "config_hash": "deadbeef",
        }
        drifted_checks = cross_check_receipt_against_score(receipt, drifted)
        self.assertFalse(drifted_checks["verified"])
        self.assertFalse(drifted_checks["score_binding_basis_matches_receipt"])
        self.assertFalse(drifted_checks["receipt_version_matches_score_policy"])


if __name__ == "__main__":
    unittest.main()
