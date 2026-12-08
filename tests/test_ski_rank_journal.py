"""Unit tests for final trail slate journal auditing, cache invalidation, and atomic JSON export."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ski_resort_rank.groom_window_rerank import GroomRerankResult, RerankedSlopeItem
from ski_resort_rank.powder_fine_ranker import FineRankResult, OodCheckResult
from ski_resort_rank.ski_rank_journal import SkiRankJournalService
from ski_resort_rank.skier_ctx_prep import SkierContextService
from ski_resort_rank.slope_policy_vault import SlopePolicyVaultService
from ski_resort_rank.zone_diversity_mix import (
    DiversityAuditMetrics,
    DiversityMixResult,
    DiversitySlotItem,
    QuotaAllocationPlan,
    ZoneDiversityMixService,
)


class TestSkiRankJournal(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.vault = SlopePolicyVaultService(db_path=Path(self.tmpdir.name) / "vault.sqlite")
        self.ctx_svc = SkierContextService()
        self.mixer = ZoneDiversityMixService(policy_vault=self.vault)
        self.journal = SkiRankJournalService(policy_vault=self.vault)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _build_artifacts(self, request_id: str = "REQ-J1"):
        policy = self.vault.get_active_policy()
        prep = self.ctx_svc.prepare_context(
            {
                "request_id": request_id,
                "skier_id": "SKR-J1",
                "skill_level": "blue",
                "gear_type": "ski",
                "session_slot": "morning",
                "requested_utc": "2026-12-06T01:30:00Z",
                "requested_slots": 4,
            }
        )
        fine = FineRankResult(
            request_id=request_id,
            policy_version=policy.version,
            config_hash=policy.config_hash,
            temperature=1.65,
            logsumexp_value=1.0,
            ood_check=OodCheckResult(is_ood=False),
            candidates=(),
        )
        rerank = GroomRerankResult(
            request_id=request_id,
            evaluation_utc="2026-12-06T01:30:00Z",
            policy_version=policy.version,
            config_hash=policy.config_hash,
            ood_rejected=False,
            dropped_closed_ids=("SL-CLOSED-99",),
            items=(
                RerankedSlopeItem("SL-E1", "East 1", "east_bowl", "blue", 0.4, 0.9, 1.2, 1.0, 0.48, 25.0, 5.0, "open"),
                RerankedSlopeItem("SL-N1", "North 1", "north_wall", "black", 0.3, 0.9, 1.2, 1.0, 0.36, 30.0, 6.0, "open"),
                RerankedSlopeItem("SL-P1", "Park 1", "terrain_park", "green", 0.2, 0.9, 1.2, 1.0, 0.24, 15.0, 4.0, "open"),
                RerankedSlopeItem("SL-G1", "Glade 1", "glade_trees", "blue", 0.1, 0.9, 1.2, 1.0, 0.12, 35.0, 3.0, "open"),
            ),
        )
        mixed = self.mixer.mix_trails(rerank, target_slots=4, policy=policy)
        return prep, fine, rerank, mixed, policy

    def test_record_slate_passes_closure_compliance_and_quota_audit(self) -> None:
        prep, fine, rerank, mixed, policy = self._build_artifacts("REQ-COMPLIANT")
        entry = self.journal.record_slate(prep, fine, rerank, mixed, policy=policy)
        self.assertTrue(entry.closure_audit.compliant)
        self.assertEqual(entry.closure_audit.dropped_closed_count, 1)
        self.assertEqual(entry.closure_audit.leaked_closed_ids, ())
        self.assertTrue(entry.zone_quota_conserved)
        self.assertEqual(entry.consecutive_same_zone_pairs, 0)

    def test_closure_compliance_flags_leaked_closed_slope(self) -> None:
        prep, fine, rerank, _, policy = self._build_artifacts("REQ-LEAK")
        leaked_slate = (
            DiversitySlotItem(
                rank_position=1,
                slope_id="SL-CLOSED-99",
                name="Leaked Closed Trail",
                zone="north_wall",
                difficulty="black",
                final_score=0.9,
                fresh_powder_cm=30.0,
                chairlift_wait_min=5.0,
                closure_status="open",
                selection_tier="strict_quota_and_window",
            ),
        )
        plan = QuotaAllocationPlan(1, {"north_wall": 1}, {"north_wall": 1.0}, {"north_wall": 0.0}, True)
        bad_mix = DiversityMixResult(
            request_id="REQ-LEAK",
            policy_version=policy.version,
            config_hash=policy.config_hash,
            ood_rejected=False,
            zone_quota_plan=plan,
            difficulty_quota_plan=plan,
            slate=leaked_slate,
            audit=DiversityAuditMetrics(1, 1, 1, 1, 0, 0, 0, 0, True, True, {"north_wall": 1}, {"black": 1}),
        )
        entry = self.journal.record_slate(prep, fine, rerank, bad_mix, policy=policy)
        self.assertFalse(entry.closure_audit.compliant)
        self.assertEqual(entry.closure_audit.leaked_closed_ids, ("SL-CLOSED-99",))

    def test_summary_cache_hits_and_invalidates_on_policy_publish(self) -> None:
        prep, fine, rerank, mixed, policy = self._build_artifacts("REQ-CACHE")
        self.journal.record_slate(prep, fine, rerank, mixed, policy=policy)

        s1 = self.journal.get_summary()
        s2 = self.journal.get_summary()
        self.assertFalse(s1.cache_hit)
        self.assertTrue(s2.cache_hit)
        self.assertEqual(s1.total_entries, 1)

        self.vault.publish_policy(
            expected_version=1,
            updates={"calibration_temperature": 2.2},
            actor="ops_j",
            note="change temp",
        )
        s3 = self.journal.get_summary()
        self.assertFalse(s3.cache_hit)
        self.assertEqual(s3.policy_version, 2)
        self.assertEqual(s3.total_entries, 0)
        self.assertEqual(self.journal.cache_stats()["invalidation_count"], 1)

    def test_atomic_json_export_writes_valid_payload_and_digest(self) -> None:
        prep, fine, rerank, mixed, policy = self._build_artifacts("REQ-EXPORT")
        self.journal.record_slate(prep, fine, rerank, mixed, policy=policy)
        out_path = Path(self.tmpdir.name) / "reports" / "slate_journal.json"
        receipt = self.journal.export_journal_atomic(out_path)
        self.assertFalse(receipt.fallback_used)
        self.assertEqual(receipt.exported_entries, 1)
        self.assertEqual(len(receipt.payload_sha256), 64)
        loaded = json.loads(Path(receipt.resolved_path).read_text(encoding="utf-8"))
        self.assertEqual(loaded["policy"]["config_hash"], policy.config_hash)
        self.assertEqual(len(loaded["entries"]), 1)

    def test_atomic_export_readonly_fallback_via_blocker_file(self) -> None:
        prep, fine, rerank, mixed, policy = self._build_artifacts("REQ-FALLBACK")
        self.journal.record_slate(prep, fine, rerank, mixed, policy=policy)
        blocker = Path(self.tmpdir.name) / "blocker_file"
        blocker.write_text("cannot create subdir under regular file", encoding="utf-8")
        blocked_export = blocker / "nested_journal.json"

        receipt = self.journal.export_journal_atomic(blocked_export)
        self.assertTrue(receipt.fallback_used)
        self.assertEqual(receipt.reason_code, "STORAGE_READONLY_FALLBACK")
        self.assertTrue(Path(receipt.resolved_path).is_file())

    def test_idempotent_record_updates_existing_entry_without_duplication(self) -> None:
        prep, fine, rerank, mixed, policy = self._build_artifacts("REQ-IDEMP")
        e1 = self.journal.record_slate(prep, fine, rerank, mixed, policy=policy)
        e2 = self.journal.record_slate(prep, fine, rerank, mixed, policy=policy)
        self.assertEqual(e1.entry_id, e2.entry_id)
        self.assertEqual(len(self.journal.get_entries()), 1)


if __name__ == "__main__":
    unittest.main()
