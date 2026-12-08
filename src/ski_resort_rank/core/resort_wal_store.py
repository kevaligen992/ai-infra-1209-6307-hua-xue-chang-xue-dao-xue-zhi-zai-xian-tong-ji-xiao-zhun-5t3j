"""SQLite WAL optimistic-lock ledger and atomic JSON persistence with read-only fallback."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class StalePolicyVersionError(RuntimeError):
    """Raised when an optimistic-lock policy write observes a version mismatch."""

    def __init__(self, expected_version: int, actual_version: int) -> None:
        self.expected_version = expected_version
        self.actual_version = actual_version
        self.reason_code = "STALE_POLICY_VERSION"
        super().__init__(
            f"Optimistic lock rejected policy write: expected version {expected_version}, "
            f"but active version is {actual_version}."
        )


@dataclass(frozen=True)
class StorageFallbackInfo:
    """Tracks requested vs resolved storage paths when read-only fallback occurs."""

    requested_path: str
    resolved_path: str
    fallback_used: bool
    reason_code: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_path": self.requested_path,
            "resolved_path": self.resolved_path,
            "fallback_used": self.fallback_used,
            "reason_code": self.reason_code,
        }


@dataclass(frozen=True)
class StoredPolicyRevision:
    """Immutable row representation of a persisted ranking policy revision."""

    version: int
    config_hash: str
    actor: str
    note: str
    payload: dict[str, Any]
    created_utc: str
    restored_from_version: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "config_hash": self.config_hash,
            "actor": self.actor,
            "note": self.note,
            "payload": self.payload,
            "created_utc": self.created_utc,
            "restored_from_version": self.restored_from_version,
        }


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp with second precision."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_payload_hash(payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest over canonical sorted JSON."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _probe_parent_writable(target: Path) -> bool:
    """Verify target parent exists (or can be created) and accepts file creation."""
    try:
        if target.exists() and target.is_dir():
            return False
        parent = target.parent
        parent.mkdir(parents=True, exist_ok=True)
        probe_fd, probe_name = tempfile.mkstemp(prefix=".ski_probe_", dir=str(parent))
        os.close(probe_fd)
        os.unlink(probe_name)
        return True
    except OSError:
        return False


def resolve_writable_path(
    target_path: str | Path,
    fallback_subdir: str = "ski_resort_rank_runtime",
) -> StorageFallbackInfo:
    """Return target_path if writable; otherwise fall back safely into tempfile.gettempdir()."""
    requested = Path(target_path)
    if _probe_parent_writable(requested):
        return StorageFallbackInfo(
            requested_path=str(requested),
            resolved_path=str(requested),
            fallback_used=False,
            reason_code=None,
        )

    digest = hashlib.sha256(str(requested).encode("utf-8")).hexdigest()[:12]
    fallback_dir = Path(tempfile.gettempdir()) / fallback_subdir
    fallback_dir.mkdir(parents=True, exist_ok=True)
    safe_name = requested.name or "state.dat"
    resolved = fallback_dir / f"{digest}_{safe_name}"
    return StorageFallbackInfo(
        requested_path=str(requested),
        resolved_path=str(resolved),
        fallback_used=True,
        reason_code="STORAGE_READONLY_FALLBACK",
    )


def atomic_write_json(
    target_path: str | Path,
    payload: dict[str, Any],
    indent: int = 2,
) -> StorageFallbackInfo:
    """Write JSON atomically via temp file + fsync + os.replace with read-only fallback."""
    storage_info = resolve_writable_path(target_path)
    resolved = Path(storage_info.resolved_path)
    serialized = json.dumps(payload, ensure_ascii=False, indent=indent, sort_keys=True) + "\n"

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{resolved.name}.",
            suffix=".tmp",
            dir=str(resolved.parent),
            delete=False,
        ) as handle:
            tmp_path = handle.name
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, resolved)
        tmp_path = None
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    return storage_info


class ResortWalLedger:
    """SQLite WAL ledger enforcing BEGIN IMMEDIATE optimistic locking for ranking policies."""

    def __init__(self, db_path: str | Path) -> None:
        self.storage_info = resolve_writable_path(db_path)
        self.db_path = Path(self.storage_info.resolved_path)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=10.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_revisions (
                    version INTEGER PRIMARY KEY,
                    config_hash TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    note TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_utc TEXT NOT NULL,
                    restored_from_version INTEGER
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_meta (
                    singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
                    active_version INTEGER NOT NULL,
                    active_hash TEXT NOT NULL,
                    updated_utc TEXT NOT NULL
                );
                """
            )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def journal_mode(self) -> str:
        conn = self._connect()
        try:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""
        finally:
            conn.close()

    def bootstrap_if_empty(
        self,
        initial_payload: dict[str, Any],
        actor: str = "system_bootstrap",
        note: str = "initial_policy_seed",
        created_utc: str | None = None,
    ) -> StoredPolicyRevision:
        timestamp = created_utc or utc_now_iso()
        config_hash = canonical_payload_hash(initial_payload)
        payload_json = json.dumps(initial_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            meta = conn.execute(
                "SELECT active_version FROM policy_meta WHERE singleton_id = 1;"
            ).fetchone()
            if meta is None:
                conn.execute(
                    """
                    INSERT INTO policy_revisions
                        (version, config_hash, actor, note, payload_json, created_utc, restored_from_version)
                    VALUES (?, ?, ?, ?, ?, ?, NULL);
                    """,
                    (1, config_hash, actor, note, payload_json, timestamp),
                )
                conn.execute(
                    """
                    INSERT INTO policy_meta (singleton_id, active_version, active_hash, updated_utc)
                    VALUES (1, 1, ?, ?);
                    """,
                    (config_hash, timestamp),
                )
                conn.execute("COMMIT;")
                return StoredPolicyRevision(
                    version=1,
                    config_hash=config_hash,
                    actor=actor,
                    note=note,
                    payload=json.loads(payload_json),
                    created_utc=timestamp,
                    restored_from_version=None,
                )
            active_version = int(meta["active_version"])
            row = conn.execute(
                "SELECT * FROM policy_revisions WHERE version = ?;",
                (active_version,),
            ).fetchone()
            conn.execute("COMMIT;")
            return self._row_to_revision(row)
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def append_revision_optimistic(
        self,
        expected_version: int,
        payload: dict[str, Any],
        actor: str,
        note: str,
        created_utc: str | None = None,
    ) -> StoredPolicyRevision:
        timestamp = created_utc or utc_now_iso()
        config_hash = canonical_payload_hash(payload)
        payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            meta = conn.execute(
                "SELECT active_version FROM policy_meta WHERE singleton_id = 1;"
            ).fetchone()
            actual_version = int(meta["active_version"]) if meta is not None else 0
            if actual_version != expected_version:
                conn.execute("ROLLBACK;")
                raise StalePolicyVersionError(
                    expected_version=expected_version,
                    actual_version=actual_version,
                )

            next_version = actual_version + 1
            conn.execute(
                """
                INSERT INTO policy_revisions
                    (version, config_hash, actor, note, payload_json, created_utc, restored_from_version)
                VALUES (?, ?, ?, ?, ?, ?, NULL);
                """,
                (next_version, config_hash, actor, note, payload_json, timestamp),
            )
            if meta is None:
                conn.execute(
                    """
                    INSERT INTO policy_meta (singleton_id, active_version, active_hash, updated_utc)
                    VALUES (1, ?, ?, ?);
                    """,
                    (next_version, config_hash, timestamp),
                )
            else:
                conn.execute(
                    """
                    UPDATE policy_meta
                    SET active_version = ?, active_hash = ?, updated_utc = ?
                    WHERE singleton_id = 1;
                    """,
                    (next_version, config_hash, timestamp),
                )
            conn.execute("COMMIT;")
            return StoredPolicyRevision(
                version=next_version,
                config_hash=config_hash,
                actor=actor,
                note=note,
                payload=json.loads(payload_json),
                created_utc=timestamp,
                restored_from_version=None,
            )
        except StalePolicyVersionError:
            raise
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def rollback_to_version_optimistic(
        self,
        expected_version: int,
        target_version: int,
        actor: str,
        note: str,
        created_utc: str | None = None,
    ) -> StoredPolicyRevision:
        timestamp = created_utc or utc_now_iso()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            meta = conn.execute(
                "SELECT active_version FROM policy_meta WHERE singleton_id = 1;"
            ).fetchone()
            actual_version = int(meta["active_version"]) if meta is not None else 0
            if actual_version != expected_version:
                conn.execute("ROLLBACK;")
                raise StalePolicyVersionError(
                    expected_version=expected_version,
                    actual_version=actual_version,
                )

            target_row = conn.execute(
                "SELECT * FROM policy_revisions WHERE version = ?;",
                (target_version,),
            ).fetchone()
            if target_row is None:
                conn.execute("ROLLBACK;")
                raise KeyError(f"Target policy version {target_version} does not exist.")

            restored_payload = json.loads(str(target_row["payload_json"]))
            config_hash = canonical_payload_hash(restored_payload)
            payload_json = json.dumps(
                restored_payload,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
            next_version = actual_version + 1
            conn.execute(
                """
                INSERT INTO policy_revisions
                    (version, config_hash, actor, note, payload_json, created_utc, restored_from_version)
                VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (next_version, config_hash, actor, note, payload_json, timestamp, target_version),
            )
            conn.execute(
                """
                UPDATE policy_meta
                SET active_version = ?, active_hash = ?, updated_utc = ?
                WHERE singleton_id = 1;
                """,
                (next_version, config_hash, timestamp),
            )
            conn.execute("COMMIT;")
            return StoredPolicyRevision(
                version=next_version,
                config_hash=config_hash,
                actor=actor,
                note=note,
                payload=restored_payload,
                created_utc=timestamp,
                restored_from_version=target_version,
            )
        except (StalePolicyVersionError, KeyError):
            raise
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def get_active_revision(self) -> StoredPolicyRevision | None:
        conn = self._connect()
        try:
            meta = conn.execute(
                "SELECT active_version FROM policy_meta WHERE singleton_id = 1;"
            ).fetchone()
            if meta is None:
                return None
            row = conn.execute(
                "SELECT * FROM policy_revisions WHERE version = ?;",
                (int(meta["active_version"]),),
            ).fetchone()
            return self._row_to_revision(row) if row is not None else None
        finally:
            conn.close()

    def get_revision(self, version: int) -> StoredPolicyRevision | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM policy_revisions WHERE version = ?;",
                (version,),
            ).fetchone()
            return self._row_to_revision(row) if row is not None else None
        finally:
            conn.close()

    def list_revisions(self) -> list[StoredPolicyRevision]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM policy_revisions ORDER BY version ASC;"
            ).fetchall()
            return [self._row_to_revision(r) for r in rows]
        finally:
            conn.close()

    @staticmethod
    def _row_to_revision(row: sqlite3.Row) -> StoredPolicyRevision:
        restored = row["restored_from_version"]
        return StoredPolicyRevision(
            version=int(row["version"]),
            config_hash=str(row["config_hash"]),
            actor=str(row["actor"]),
            note=str(row["note"]),
            payload=json.loads(str(row["payload_json"])),
            created_utc=str(row["created_utc"]),
            restored_from_version=int(restored) if restored is not None else None,
        )
