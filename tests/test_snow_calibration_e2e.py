"""End-to-end tests for snow calibration publication, receipts, scoring bindings, and rollback."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from ski_resort_rank.cli import SkiResortPipelineRuntime
from ski_resort_rank.core.resort_wal_store import StalePolicyVersionError
from ski_resort_rank.server import create_server
from ski_resort_rank.snow_calibration import (
    CALIBRATION_POLICY_KEY,
    cross_check_receipt_against_score,
    extract_calibration_binding,
)


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestSnowCalibrationEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tmpdir.name) / "state"
        self.runtime = SkiResortPipelineRuntime(data_dir=self.data_dir)
        self.catalog = self.runtime.load_default_catalog()
        self.catalog_ids = {slope["slope_id"] for slope in self.catalog}
        self.metrics = ("fresh_powder_cm", "base_elevation_m", "chairlift_wait_min")

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _observations(self, batch_id: str, unit_scheme: str) -> list[dict[str, object]]:
        """Build a full-catalog observation set; unit_scheme flips the units of some metrics."""
        rows: list[dict[str, object]] = []
        for idx, slope in enumerate(self.catalog):
            sid = slope["slope_id"]
            powder = 10.0 + (idx % 5) * 4.0
            elevation = float(slope["base_elevation_m"])
            wait = 3.0 + (idx % 4)
            if unit_scheme == "canonical":
                rows.append({"batch_id": batch_id, "slope_id": sid, "metric": "fresh_powder_cm",
                             "value": powder, "unit": "cm", "observed_utc": "2026-12-06T01:00:00Z"})
                rows.append({"batch_id": batch_id, "slope_id": sid, "metric": "base_elevation_m",
                             "value": elevation, "unit": "m", "observed_utc": "2026-12-06T01:00:00Z"})
                rows.append({"batch_id": batch_id, "slope_id": sid, "metric": "chairlift_wait_min",
                             "value": wait, "unit": "min", "observed_utc": "2026-12-06T01:00:00Z"})
            else:
                # Mixed dimensions: powder in mm, elevation in km, wait in seconds.
                rows.append({"batch_id": batch_id, "slope_id": sid, "metric": "fresh_powder_cm",
                             "value": powder * 10.0, "unit": "mm", "observed_utc": "2026-12-06T01:00:00Z"})
                rows.append({"batch_id": batch_id, "slope_id": sid, "metric": "base_elevation_m",
                             "value": elevation / 1000.0, "unit": "km", "observed_utc": "2026-12-06T01:00:00Z"})
                rows.append({"batch_id": batch_id, "slope_id": sid, "metric": "chairlift_wait_min",
                             "value": wait * 60.0, "unit": "s", "observed_utc": "2026-12-06T01:00:00Z"})
        return rows

    def test_fixed_catalog_unknown_slopes_are_rejected_and_audited(self) -> None:
        notices = self.runtime.snow_calibrator.ingest_observations([
            {"batch_id": "b1", "slope_id": "SL-NOT-IN-CATALOG", "metric": "fresh_powder_cm",
             "value": 20.0, "unit": "cm", "observed_utc": "2026-12-06T01:00:00Z"},
        ])
        self.assertEqual(notices[0].reason_code, "CALIB_UNKNOWN_SLOPE_IGNORED")
        self.assertEqual(self.runtime.snow_calibrator._engine.rejected_observation_count, 1)
        basis = self.runtime.snow_calibrator.current_basis()
        self.assertEqual(set(basis.catalog_slope_ids), self.catalog_ids)
        self.assertTrue(
            all(s["count"] == 0 for s in basis.slope_stats["fresh_powder_cm"].values())
        )

    def test_unit_change_and_shuffled_split_batches_complete_to_identical_basis(self) -> None:
        canonical_rows = self._observations("storm-same", "canonical")
        mixed_rows = self._observations("storm-same", "mixed")

        # Runtime A: canonical units, one batch.
        runtime_a = SkiResortPipelineRuntime(
            data_dir=Path(self.tmpdir.name) / "a",
            db_path=Path(self.tmpdir.name) / "a.sqlite",
        )
        runtime_a.snow_calibrator.ingest_observations(canonical_rows, close_after=True)
        basis_canonical = runtime_a.snow_calibrator.current_basis()

        # Runtime B: mixed units delivered in three shuffled chunks that complete the catalog.
        runtime_b = SkiResortPipelineRuntime(
            data_dir=Path(self.tmpdir.name) / "b",
            db_path=Path(self.tmpdir.name) / "b.sqlite",
        )
        shuffled = list(reversed(mixed_rows))
        third = len(shuffled) // 3
        runtime_b.snow_calibrator.ingest_observations(shuffled[:third])
        runtime_b.snow_calibrator.ingest_observations(shuffled[third:2 * third])
        runtime_b.snow_calibrator.ingest_observations(shuffled[2 * third:], close_after=True)
        basis_mixed_split = runtime_b.snow_calibrator.current_basis()

        # Same fixed catalog and identical value multiset -> identical evidence digest and stats.
        self.assertEqual(basis_canonical.catalog_digest, basis_mixed_split.catalog_digest)
        self.assertEqual(basis_canonical.basis_digest, basis_mixed_split.basis_digest)
        for metric in self.metrics:
            for sid in self.catalog_ids:
                self.assertEqual(
                    basis_canonical.slope_stats[metric][sid],
                    basis_mixed_split.slope_stats[metric][sid],
                )

    def test_tenfold_observation_volume_keeps_peak_memory_within_twice_baseline(self) -> None:
        calibrator = self.runtime.snow_calibrator
        slope_count = len(self.catalog)

        def stream(start: int, end: int) -> None:
            # One batch id per chunk; each chunk covers the whole fixed catalog once.
            for i in range(start, end):
                chunk = [
                    {
                        "batch_id": f"vol-{i}",
                        "slope_id": slope["slope_id"],
                        "metric": "fresh_powder_cm",
                        "value": 8.0 + ((i + j) % 30),
                        "unit": "cm",
                        "observed_utc": "2026-12-06T01:00:00Z",
                    }
                    for j, slope in enumerate(self.catalog)
                ]
                calibrator.ingest_observations(chunk, close_after=True)

        stream(0, 10)
        baseline = calibrator.memory_telemetry()["baseline_state_bytes"]
        peak_1x = calibrator.memory_telemetry()["peak_state_bytes"]
        stream(10, 100)
        telemetry = calibrator.memory_telemetry()
        self.assertEqual(telemetry["accepted_observation_count"], 100 * slope_count)
        self.assertLessEqual(telemetry["peak_state_bytes"], baseline * 2)
        self.assertLessEqual(telemetry["peak_state_bytes"], peak_1x * 2)
        self.assertLessEqual(telemetry["current_state_bytes"], baseline * 2)

    def test_publish_receipt_verifies_against_live_ranking_scores(self) -> None:
        rows = self._observations("storm-pub", "canonical")
        output = self.runtime.run_snow_calibration(
            observation_chunks=[rows],
            expected_version=1,
            actor="ops_e2e",
            note="storm calibration",
        )
        receipt = output["receipt"]
        self.assertTrue(output["verification"]["verified"])

        # A live ranking response is computed under the same active policy revision.
        requests = self.runtime.load_sample_requests()["normal_requests"][:1]
        rank = self.runtime.rank_pipeline(requests)
        self.assertEqual(rank["policy"]["version"], receipt["policy_version"])
        self.assertEqual(rank["policy"]["config_hash"], receipt["config_hash"])
        self.assertIsNotNone(rank["calibration_binding"])
        cross = cross_check_receipt_against_score(receipt, rank)
        self.assertTrue(cross["verified"])

    def test_late_or_retracted_gaps_do_not_count_as_snow_quality_decline(self) -> None:
        rows = self._observations("gap-batch", "canonical")
        self.runtime.snow_calibrator.ingest_observations(rows, close_after=True)
        before = self.runtime.snow_calibrator.current_basis()
        north_ids = [s["slope_id"] for s in self.catalog if s["zone"] == "north_wall"]
        before_north = next(
            z for z in before.zone_quality
            if z.zone == "north_wall" and z.metric == "fresh_powder_cm"
        )
        before_east = next(
            z for z in before.zone_quality
            if z.zone == "east_bowl" and z.metric == "fresh_powder_cm"
        )

        # Retract every north-zone powder reading using recall events carrying original values.
        recall = [
            {
                "batch_id": "gap-batch",
                "slope_id": sid,
                "metric": "fresh_powder_cm",
                "value": next(
                    r["value"] for r in rows
                    if r["slope_id"] == sid and r["metric"] == "fresh_powder_cm"
                ),
                "unit": "cm",
                "observed_utc": "2026-12-06T01:00:00Z",
                "retracted": True,
            }
            for sid in north_ids
        ]
        gaps = self.runtime.snow_calibrator.ingest_observations(recall)
        self.assertTrue(all(g.reason_code == "OBSERVATION_RETRACTED" for g in gaps))

        after = self.runtime.snow_calibrator.current_basis()
        after_north = next(
            z for z in after.zone_quality
            if z.zone == "north_wall" and z.metric == "fresh_powder_cm"
        )
        after_east = next(
            z for z in after.zone_quality
            if z.zone == "east_bowl" and z.metric == "fresh_powder_cm"
        )
        # North zone becomes an excluded gap, never a zero-quality downgrade...
        self.assertIsNone(after_north.mean_value)
        self.assertEqual(after_north.slope_coverage, 0.0)
        self.assertEqual(set(after_north.missing_slope_ids), set(north_ids))
        # ...while the untouched east zone keeps exactly its prior quality.
        self.assertEqual(after_east.mean_value, before_east.mean_value)
        self.assertEqual(after_east.slope_coverage, before_east.slope_coverage)
        self.assertTrue(
            any(g.reason_code == "OBSERVATION_RETRACTED" for g in after.gaps)
        )

    def test_concurrent_publish_conflict_and_rollback_keep_receipts_aligned(self) -> None:
        rows = self._observations("c1", "canonical")
        out_v2 = self.runtime.run_snow_calibration(
            observation_chunks=[rows], expected_version=1, actor="ops", note="v2"
        )
        receipt_v2 = out_v2["receipt"]

        # A second calibration publish carrying a stale expected version is rejected (409 path).
        more = self._observations("c2", "canonical")[:4]
        self.runtime.snow_calibrator.ingest_observations(more, close_after=True)
        with self.assertRaises(StalePolicyVersionError):
            self.runtime.snow_calibrator.publish_calibration(expected_version=1)
        self.assertEqual(self.runtime.policy_vault.get_active_policy().version, 2)

        # Publish v3 successfully, then roll back to v2.
        out_v3 = self.runtime.run_snow_calibration(
            observation_chunks=[], expected_version=2, actor="ops", note="v3"
        )
        receipt_v3 = out_v3["receipt"]
        restored, _ = self.runtime.policy_vault.rollback_policy(
            expected_version=3, target_version=2, actor="ops", note="rollback"
        )
        self.assertEqual(restored.version, 4)
        online = self.runtime.policy_vault.get_active_policy()
        online_digest = online.payload[CALIBRATION_POLICY_KEY]["basis_digest"]
        self.assertEqual(online_digest, receipt_v2["basis_digest"])
        self.assertNotEqual(online_digest, receipt_v3["basis_digest"])

        # v2 receipt matches the rolled-back online policy; v3 receipt is now stale.
        v2_checks = cross_check_receipt_against_score(
            receipt_v2,
            {"policy": {"version": online.version, "config_hash": online.config_hash},
             "calibration_binding": extract_calibration_binding(online)},
        )
        self.assertTrue(v2_checks["score_binding_basis_matches_receipt"])
        v3_checks = cross_check_receipt_against_score(
            receipt_v3,
            {"policy": {"version": online.version, "config_hash": online.config_hash},
             "calibration_binding": extract_calibration_binding(online)},
        )
        self.assertFalse(v3_checks["verified"])
        self.assertFalse(v3_checks["score_binding_basis_matches_receipt"])

    def test_http_calibration_publish_and_healthz_binding(self) -> None:
        server = create_server(host="127.0.0.1", port=0, data_dir=str(self.data_dir))
        port = server.server_address[1]
        base_url = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            rows = self._observations("http-batch", "mixed")
            code, ok = _http_json(
                f"{base_url}/api/calibration/publish",
                method="POST",
                payload={"observations": rows, "expected_version": 1, "actor": "http"},
            )
            self.assertEqual(code, 200)
            self.assertTrue(ok["verification"]["verified"])
            receipt = ok["receipt"]

            code, health = _http_json(f"{base_url}/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["policy_version"], receipt["policy_version"])
            self.assertEqual(health["calibration_binding"]["basis_digest"], receipt["basis_digest"])

            code, conflict = _http_json(
                f"{base_url}/api/calibration/publish",
                method="POST",
                payload={"observations": rows, "expected_version": 1},
            )
            self.assertEqual(code, 409)
            self.assertEqual(conflict["error"], "STALE_POLICY_VERSION")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
