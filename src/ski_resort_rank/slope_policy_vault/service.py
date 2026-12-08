"""Service facade for optimistic-lock policy management and cache invalidation fan-out."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .contracts import (
    DEFAULT_POLICY_PAYLOAD,
    PolicyInvalidationEvent,
    RankingPolicySnapshot,
)
from .ledger_engine import (
    PolicyLedgerEngine,
    compute_policy_diff,
    deep_merge_policy,
)

InvalidationCallback = Callable[[PolicyInvalidationEvent], None]


class SlopePolicyVaultService:
    """Manages versioned ranking weights & closure tables with broadcast cache invalidation."""

    def __init__(
        self,
        db_path: str | Path,
        default_config_path: str | Path | None = None,
        closure_config_path: str | Path | None = None,
    ) -> None:
        self._engine = PolicyLedgerEngine(db_path)
        self._listeners: dict[str, InvalidationCallback] = {}
        self._invalidation_log: list[PolicyInvalidationEvent] = []
        seed_payload = self._load_seed_payload(default_config_path, closure_config_path)
        self._engine.seed_default(seed_payload, actor="system_seed")

    @staticmethod
    def _load_seed_payload(
        default_config_path: str | Path | None,
        closure_config_path: str | Path | None,
    ) -> dict[str, Any]:
        payload = deep_merge_policy(DEFAULT_POLICY_PAYLOAD, {})
        if default_config_path is not None:
            path = Path(default_config_path)
            if path.is_file():
                data = json.loads(path.read_text(encoding="utf-8"))
                payload = deep_merge_policy(payload, data)
        if closure_config_path is not None:
            cpath = Path(closure_config_path)
            if cpath.is_file():
                cdata = json.loads(cpath.read_text(encoding="utf-8"))
                if isinstance(cdata.get("closure_windows"), list):
                    payload["closure_windows"] = cdata["closure_windows"]
        return payload

    @property
    def storage_fallback_info(self) -> dict[str, Any]:
        return self._engine.storage_info.to_dict()

    def journal_mode(self) -> str:
        return self._engine.journal_mode()

    def register_invalidation_listener(
        self,
        module_name: str,
        callback: InvalidationCallback,
    ) -> None:
        """Subscribe a downstream module cache to receive policy change notifications."""
        self._listeners[module_name] = callback

    def registered_modules(self) -> tuple[str, ...]:
        return tuple(sorted(self._listeners.keys()))

    def get_active_policy(self) -> RankingPolicySnapshot:
        return self._engine.active()

    def list_policy_history(self) -> list[RankingPolicySnapshot]:
        return self._engine.history()

    def invalidation_history(self) -> list[PolicyInvalidationEvent]:
        return list(self._invalidation_log)

    def publish_policy(
        self,
        expected_version: int,
        updates: dict[str, Any],
        actor: str = "resort_ops",
        note: str = "policy_update",
        full_replace: bool = False,
    ) -> tuple[RankingPolicySnapshot, PolicyInvalidationEvent]:
        """Atomically publish a new policy revision under optimistic locking and fan out invalidation."""
        previous = self.get_active_policy()
        candidate_payload = (
            dict(updates)
            if full_replace
            else deep_merge_policy(previous.payload, updates)
        )
        updated = self._engine.publish(
            expected_version=expected_version,
            payload=candidate_payload,
            actor=actor,
            note=note,
        )
        diff = compute_policy_diff(
            previous_version=previous.version,
            previous_payload=previous.payload,
            new_version=updated.version,
            new_payload=updated.payload,
        )
        event = self._broadcast_invalidation(
            event_type="policy_publish",
            previous=previous,
            updated=updated,
            changed_keys=diff.changed_keys,
        )
        return updated, event

    def rollback_policy(
        self,
        expected_version: int,
        target_version: int,
        actor: str = "resort_ops",
        note: str = "policy_rollback",
    ) -> tuple[RankingPolicySnapshot, PolicyInvalidationEvent]:
        """Roll back to a prior revision under optimistic locking and invalidate downstream caches."""
        previous = self.get_active_policy()
        restored = self._engine.rollback(
            expected_version=expected_version,
            target_version=target_version,
            actor=actor,
            note=note,
        )
        diff = compute_policy_diff(
            previous_version=previous.version,
            previous_payload=previous.payload,
            new_version=restored.version,
            new_payload=restored.payload,
        )
        event = self._broadcast_invalidation(
            event_type="policy_rollback",
            previous=previous,
            updated=restored,
            changed_keys=diff.changed_keys,
        )
        return restored, event

    def _broadcast_invalidation(
        self,
        event_type: str,
        previous: RankingPolicySnapshot,
        updated: RankingPolicySnapshot,
        changed_keys: tuple[str, ...],
    ) -> PolicyInvalidationEvent:
        modules = tuple(sorted(self._listeners.keys()))
        event = PolicyInvalidationEvent(
            event_type=event_type,
            previous_version=previous.version,
            new_version=updated.version,
            previous_hash=previous.config_hash,
            new_hash=updated.config_hash,
            notified_modules=modules,
            changed_keys=changed_keys,
            emitted_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        for module_name in modules:
            self._listeners[module_name](event)
        self._invalidation_log.append(event)
        return event
