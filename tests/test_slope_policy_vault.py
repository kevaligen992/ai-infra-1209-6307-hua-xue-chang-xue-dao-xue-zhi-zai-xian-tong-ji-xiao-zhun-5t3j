"""Unit tests for SQLite WAL optimistic-lock policy ledger, rollback, and hash invalidation."""

from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

from ski_resort_rank.core.resort_wal_store import StalePolicyVersionError
from ski_resort_rank.slope_policy_vault import (
    PolicyInvalidationEvent,
    SlopePolicyVaultService,
)


class TestSlopePolicyVault(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "vault.sqlite"
        self.vault = SlopePolicyVaultService(db_path=self.db_path)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_wal_journal_mode_enabled_and_initial_seed(self) -> None:
        self.assertEqual(self.vault.journal_mode(), "wal")
        active = self.vault.get_active_policy()
        self.assertEqual(active.version, 1)
        self.assertEqual(len(active.config_hash), 64)
        self.assertFalse(self.vault.storage_fallback_info["fallback_used"])

    def test_optimistic_lock_rejects_stale_expected_version(self) -> None:
        v2, _ = self.vault.publish_policy(
            expected_version=1,
            updates={"calibration_temperature": 2.0},
            actor="ops_a",
            note="v2 update",
        )
        self.assertEqual(v2.version, 2)

        with self.assertRaises(StalePolicyVersionError) as ctx:
            self.vault.publish_policy(
                expected_version=1,
                updates={"calibration_temperature": 2.8},
                actor="ops_b",
                note="stale write",
            )
        self.assertEqual(ctx.exception.expected_version, 1)
        self.assertEqual(ctx.exception.actual_version, 2)
        self.assertEqual(self.vault.get_active_policy().version, 2)
        self.assertEqual(self.vault.get_active_policy().payload["calibration_temperature"], 2.0)

    def test_concurrent_writers_only_one_wins_optimistic_lock(self) -> None:
        barrier = threading.Barrier(4)
        successes: list[int] = []
        conflicts: list[int] = []
        lock = threading.Lock()

        def worker(idx: int) -> None:
            barrier.wait()
            try:
                snap, _ = self.vault.publish_policy(
                    expected_version=1,
                    updates={"calibration_temperature": 1.5 + idx * 0.2},
                    actor=f"worker_{idx}",
                    note=f"race_{idx}",
                )
                with lock:
                    successes.append(snap.version)
            except StalePolicyVersionError:
                with lock:
                    conflicts.append(idx)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(len(successes), 1)
        self.assertEqual(len(conflicts), 3)
        self.assertEqual(self.vault.get_active_policy().version, 2)

    def test_rollback_restores_exact_canonical_config_hash(self) -> None:
        v1 = self.vault.get_active_policy()
        v2, _ = self.vault.publish_policy(
            expected_version=1,
            updates={"powder_decay_boost": 0.85},
            actor="ops",
            note="boost powder",
        )
        self.assertNotEqual(v1.config_hash, v2.config_hash)

        v3, event = self.vault.rollback_policy(
            expected_version=2,
            target_version=1,
            actor="ops",
            note="revert to v1",
        )
        self.assertEqual(v3.version, 3)
        self.assertEqual(v3.restored_from_version, 1)
        self.assertEqual(v3.config_hash, v1.config_hash)
        self.assertEqual(event.event_type, "policy_rollback")
        self.assertEqual(event.new_hash, v1.config_hash)

    def test_invalidation_broadcasts_to_multiple_registered_modules(self) -> None:
        received: dict[str, list[PolicyInvalidationEvent]] = {
            "powder_fine_ranker": [],
            "groom_window_rerank": [],
            "ski_rank_journal": [],
        }
        for mod_name in received:
            self.vault.register_invalidation_listener(
                mod_name,
                lambda ev, name=mod_name: received[name].append(ev),
            )

        _, event = self.vault.publish_policy(
            expected_version=1,
            updates={"hard_drop_closed_slopes": False},
            actor="ops",
            note="soft mode",
        )
        self.assertEqual(
            set(event.notified_modules),
            {"powder_fine_ranker", "groom_window_rerank", "ski_rank_journal"},
        )
        for mod_name, events in received.items():
            self.assertEqual(len(events), 1, f"Missing invalidation for {mod_name}")
            self.assertEqual(events[0].new_version, 2)

    def test_readonly_blocked_sqlite_path_falls_back_to_tempdir(self) -> None:
        blocker_file = Path(self.tmpdir.name) / "blocker_file"
        blocker_file.write_text("blocks directory creation", encoding="utf-8")
        blocked_db = blocker_file / "nested.sqlite"

        fallback_vault = SlopePolicyVaultService(db_path=blocked_db)
        info = fallback_vault.storage_fallback_info
        self.assertTrue(info["fallback_used"])
        self.assertEqual(info["reason_code"], "STORAGE_READONLY_FALLBACK")
        self.assertTrue(Path(info["resolved_path"]).is_file())
        self.assertEqual(fallback_vault.get_active_policy().version, 1)

    def test_invalid_policy_parameters_rejected_before_commit(self) -> None:
        with self.assertRaises(ValueError):
            self.vault.publish_policy(
                expected_version=1,
                updates={"calibration_temperature": -0.5},
                actor="ops",
                note="invalid temp",
            )
        self.assertEqual(self.vault.get_active_policy().version, 1)


if __name__ == "__main__":
    unittest.main()
