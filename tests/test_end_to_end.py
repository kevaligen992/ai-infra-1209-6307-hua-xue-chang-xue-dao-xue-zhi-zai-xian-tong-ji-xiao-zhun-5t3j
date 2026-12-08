"""End-to-end tests covering full pipeline, CLI, live HTTP server, policy propagation, and fallbacks."""

from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

from ski_resort_rank.cli import SkiResortPipelineRuntime, main as cli_main
from ski_resort_rank.server import create_server


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestEndToEndSkiResortRank(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tmpdir.name) / "state"

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_cli_demo_and_degraded_commands_succeed_with_valid_json(self) -> None:
        demo_out = io.StringIO()
        with redirect_stdout(demo_out):
            rc_demo = cli_main(["--data-dir", str(self.data_dir), "demo"])
        self.assertEqual(rc_demo, 0)
        demo_data = json.loads(demo_out.getvalue())
        self.assertEqual(len(demo_data["results"]), 3)
        for rep in demo_data["results"]:
            self.assertFalse(rep["ood_check"]["is_ood"])
            self.assertTrue(rep["closure_compliance"]["compliant"])
            self.assertTrue(rep["diversity_audit"]["zone_quota_conserved"])
            self.assertEqual(rep["diversity_audit"]["consecutive_same_zone_pairs"], 0)
        self.assertTrue(Path(demo_data["export_receipt"]["resolved_path"]).is_file())

        deg_out = io.StringIO()
        with redirect_stdout(deg_out):
            rc_deg = cli_main(["--data-dir", str(self.data_dir), "degraded"])
        self.assertEqual(rc_deg, 0)
        deg_data = json.loads(deg_out.getvalue())
        self.assertIn("CONSTANT_FEATURE:chairlift_wait_min", deg_data["normalization"]["diagnostics"])
        ood_flags = {r["request_id"]: r["ood_check"]["is_ood"] for r in deg_data["results"]}
        self.assertFalse(ood_flags["REQ-DEG-01"])
        self.assertTrue(ood_flags["REQ-OOD-SUMMER"])
        self.assertTrue(ood_flags["REQ-OOD-ALTITUDE"])

    def test_cross_module_policy_publish_and_rollback_invalidates_three_caches(self) -> None:
        runtime = SkiResortPipelineRuntime(data_dir=self.data_dir)
        sample_reqs = runtime.load_sample_requests()["normal_requests"][:1]

        first = runtime.rank_pipeline(sample_reqs)
        second = runtime.rank_pipeline(sample_reqs)
        self.assertFalse(first["results"][0]["fine_cache_hit"])
        self.assertTrue(second["results"][0]["fine_cache_hit"])
        self.assertTrue(second["results"][0]["rerank_cache_hit"])

        # First pipeline call primed the journal summary cache; direct fetch hits cache
        self.assertFalse(first["journal_summary"]["cache_hit"])
        s_cached = runtime.journal_service.get_summary()
        self.assertTrue(s_cached.cache_hit)

        v1_hash = first["policy"]["config_hash"]
        snap2, pub_event = runtime.policy_vault.publish_policy(
            expected_version=1,
            updates={"calibration_temperature": 2.35, "powder_decay_boost": 0.75},
            actor="ops_e2e",
            note="powder storm boost",
        )
        self.assertEqual(snap2.version, 2)
        self.assertNotEqual(snap2.config_hash, v1_hash)
        self.assertEqual(
            set(pub_event.notified_modules),
            {"powder_fine_ranker", "groom_window_rerank", "ski_rank_journal"},
        )

        telemetry_after_pub = runtime.cache_telemetry()
        for mod in ("powder_fine_ranker", "groom_window_rerank", "ski_rank_journal"):
            self.assertEqual(telemetry_after_pub[mod]["invalidation_count"], 1)
            self.assertEqual(telemetry_after_pub[mod]["cached_entries"], 0)
            self.assertEqual(telemetry_after_pub[mod]["bound_config_hash"], snap2.config_hash)

        after_pub = runtime.rank_pipeline(sample_reqs)
        self.assertFalse(after_pub["results"][0]["fine_cache_hit"])
        self.assertFalse(after_pub["results"][0]["rerank_cache_hit"])

        snap3, rb_event = runtime.policy_vault.rollback_policy(
            expected_version=2,
            target_version=1,
            actor="ops_e2e",
            note="rollback after storm",
        )
        self.assertEqual(snap3.version, 3)
        self.assertEqual(snap3.config_hash, v1_hash)
        self.assertEqual(rb_event.new_hash, v1_hash)
        telemetry_after_rb = runtime.cache_telemetry()
        for mod in ("powder_fine_ranker", "groom_window_rerank", "ski_rank_journal"):
            self.assertEqual(telemetry_after_rb[mod]["invalidation_count"], 2)
            self.assertEqual(telemetry_after_rb[mod]["bound_config_hash"], v1_hash)

    def test_http_server_rank_policy_optimistic_lock_and_audit_endpoints(self) -> None:
        server = create_server(host="127.0.0.1", port=0, data_dir=str(self.data_dir))
        port = server.server_address[1]
        base_url = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            code, health = _http_json(f"{base_url}/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["policy_version"], 1)

            code, routes = _http_json(f"{base_url}/routes")
            self.assertEqual(code, 200)
            route_paths = {r["path"] for r in routes["routes"]}
            self.assertIn("/api/slopes/rank", route_paths)
            self.assertIn("/api/policy/publish", route_paths)

            code, rank_resp = _http_json(
                f"{base_url}/api/slopes/rank",
                method="POST",
                payload={
                    "request": {
                        "request_id": "HTTP-REQ-1",
                        "skier_id": "SKR-HTTP",
                        "skill_level": "black",
                        "gear_type": "ski",
                        "session_slot": "morning",
                        "max_wait_min": 10.0,
                        "target_elevation_m": 2000.0,
                        "target_pitch_deg": 28.0,
                        "requested_utc": "2026-12-06T01:30:00Z",
                        "requested_slots": 6,
                    }
                },
            )
            self.assertEqual(code, 200)
            self.assertEqual(len(rank_resp["results"][0]["final_slate"]), 6)

            code, pub_ok = _http_json(
                f"{base_url}/api/policy/publish",
                method="POST",
                payload={
                    "expected_version": 1,
                    "updates": {"calibration_temperature": 2.1},
                    "actor": "http_test",
                },
            )
            self.assertEqual(code, 200)
            self.assertEqual(pub_ok["policy"]["version"], 2)

            code, pub_conflict = _http_json(
                f"{base_url}/api/policy/publish",
                method="POST",
                payload={
                    "expected_version": 1,
                    "updates": {"calibration_temperature": 3.0},
                    "actor": "http_stale",
                },
            )
            self.assertEqual(code, 409)
            self.assertEqual(pub_conflict["error"], "STALE_POLICY_VERSION")

            code, rb_ok = _http_json(
                f"{base_url}/api/policy/rollback",
                method="POST",
                payload={"expected_version": 2, "target_version": 1, "actor": "http_test"},
            )
            self.assertEqual(code, 200)
            self.assertEqual(rb_ok["policy"]["version"], 3)
            self.assertEqual(rb_ok["policy"]["config_hash"], health["config_hash"])

            code, audit = _http_json(f"{base_url}/api/audit/journal")
            self.assertEqual(code, 200)
            self.assertEqual(audit["policy"]["version"], 3)
            self.assertEqual(len(audit["invalidation_events"]), 2)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)

    def test_readonly_fallback_using_blocker_file_nested_sqlite(self) -> None:
        blocker_file = Path(self.tmpdir.name) / "blocker_file"
        blocker_file.write_text("regular file blocking sqlite dir", encoding="utf-8")
        runtime = SkiResortPipelineRuntime(
            db_path=blocker_file / "nested.sqlite",
            data_dir=self.data_dir,
        )
        self.assertTrue(runtime.policy_vault.storage_fallback_info["fallback_used"])
        self.assertEqual(
            runtime.policy_vault.storage_fallback_info["reason_code"],
            "STORAGE_READONLY_FALLBACK",
        )
        reqs = runtime.load_sample_requests()["normal_requests"][:1]
        out = runtime.rank_pipeline(
            raw_requests=reqs,
            export_path=blocker_file / "nested_journal.json",
        )
        self.assertTrue(out["export_receipt"]["fallback_used"])
        self.assertTrue(Path(out["export_receipt"]["resolved_path"]).is_file())

    def test_idempotent_replay_produces_identical_final_slates(self) -> None:
        runtime = SkiResortPipelineRuntime(data_dir=self.data_dir)
        reqs = runtime.load_sample_requests()["normal_requests"]
        run_one = runtime.rank_pipeline(reqs, use_batch_rerank=True)
        run_two = runtime.rank_pipeline(reqs, use_batch_rerank=True)

        for r1, r2 in zip(run_one["results"], run_two["results"]):
            self.assertEqual(r1["final_slate"], r2["final_slate"])
            self.assertEqual(r1["zone_quota_plan"], r2["zone_quota_plan"])
            self.assertEqual(r1["dropped_closed_ids"], r2["dropped_closed_ids"])

    def test_cli_policy_publish_rollback_and_audit_flow(self) -> None:
        pub_out = io.StringIO()
        with redirect_stdout(pub_out):
            rc1 = cli_main(
                [
                    "--data-dir",
                    str(self.data_dir),
                    "policy-publish",
                    "--expected-version",
                    "1",
                    "--patch-json",
                    '{"calibration_temperature": 2.5}',
                ]
            )
        self.assertEqual(rc1, 0)
        pub_data = json.loads(pub_out.getvalue())
        self.assertEqual(pub_data["policy"]["version"], 2)

        stale_out = io.StringIO()
        with redirect_stdout(stale_out):
            rc_stale = cli_main(
                [
                    "--data-dir",
                    str(self.data_dir),
                    "policy-publish",
                    "--expected-version",
                    "1",
                    "--patch-json",
                    '{"calibration_temperature": 3.0}',
                ]
            )
        self.assertEqual(rc_stale, 2)
        self.assertEqual(json.loads(stale_out.getvalue())["error"], "STALE_POLICY_VERSION")

        rb_out = io.StringIO()
        with redirect_stdout(rb_out):
            rc_rb = cli_main(
                [
                    "--data-dir",
                    str(self.data_dir),
                    "policy-rollback",
                    "--expected-version",
                    "2",
                    "--target-version",
                    "1",
                ]
            )
        self.assertEqual(rc_rb, 0)

        audit_out = io.StringIO()
        with redirect_stdout(audit_out):
            rc_audit = cli_main(["--data-dir", str(self.data_dir), "audit"])
        self.assertEqual(rc_audit, 0)
        audit_data = json.loads(audit_out.getvalue())
        self.assertEqual(audit_data["policy"]["version"], 3)
        self.assertEqual(audit_data["policy"]["restored_from_version"], 1)


if __name__ == "__main__":
    unittest.main()
