"""CLI entry point and pipeline runtime coordinator for ski_resort_rank."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from ski_resort_rank.core.resort_wal_store import StalePolicyVersionError
from ski_resort_rank.groom_window_rerank import BatchRerankRequest, GroomWindowRerankService
from ski_resort_rank.powder_fine_ranker import PowderFineRankerService
from ski_resort_rank.ski_rank_journal import SkiRankJournalService
from ski_resort_rank.skier_ctx_prep import SkierContextService
from ski_resort_rank.slope_policy_vault import SlopePolicyVaultService
from ski_resort_rank.slope_welford_norm import SlopeNormalizationService
from ski_resort_rank.snow_calibration import (
    SnowCalibrationService,
    extract_calibration_binding,
)
from ski_resort_rank.zone_diversity_mix import ZoneDiversityMixService


def detect_project_root() -> Path:
    """Locate project root containing configs/ and sample_data/ directories."""
    here = Path(__file__).resolve()
    for parent in (here.parent.parent.parent, Path.cwd()):
        if (parent / "configs").is_dir() and (parent / "sample_data").is_dir():
            return parent
    return Path.cwd()


class SkiResortPipelineRuntime:
    """Wires all seven domain subpackages via public facades with shared policy invalidation."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        default_config_path: str | Path | None = None,
        closure_config_path: str | Path | None = None,
        db_path: str | Path | None = None,
    ) -> None:
        self.project_root = detect_project_root()
        resolved_data_dir = Path(
            data_dir
            or os.environ.get("SKI_RANK_DATA_DIR")
            or (self.project_root / "runtime_state")
        )
        self.data_dir = resolved_data_dir
        cfg_default = (
            Path(default_config_path)
            if default_config_path is not None
            else Path(
                os.environ.get("SKI_RANK_CONFIG_PATH")
                or (self.project_root / "configs" / "slope_rank_defaults.json")
            )
        )
        cfg_closure = (
            Path(closure_config_path)
            if closure_config_path is not None
            else Path(
                os.environ.get("SKI_RANK_CLOSURE_PATH")
                or (self.project_root / "configs" / "resort_closure_policies.json")
            )
        )
        ledger_path = Path(db_path) if db_path is not None else (resolved_data_dir / "policy_vault.sqlite")

        self.policy_vault = SlopePolicyVaultService(
            db_path=ledger_path,
            default_config_path=cfg_default,
            closure_config_path=cfg_closure,
        )
        self.skier_ctx_service = SkierContextService()
        self.norm_service = SlopeNormalizationService()
        self.fine_ranker = PowderFineRankerService(self.policy_vault)
        self.groom_reranker = GroomWindowRerankService(self.policy_vault)
        self.diversity_mixer = ZoneDiversityMixService(self.policy_vault)
        self.journal_service = SkiRankJournalService(self.policy_vault)
        # Calibration is bound to the fixed on-disk slope catalog and the same policy vault.
        self.snow_calibrator = SnowCalibrationService(
            catalog_slopes=self.load_default_catalog(),
            policy_vault=self.policy_vault,
        )

    def load_default_catalog(self) -> list[dict[str, Any]]:
        catalog_path = self.project_root / "sample_data" / "slope_catalog.json"
        data = json.loads(catalog_path.read_text(encoding="utf-8"))
        return list(data.get("slopes") or [])

    def load_sample_requests(self) -> dict[str, list[dict[str, Any]]]:
        req_path = self.project_root / "sample_data" / "weekend_skier_requests.json"
        return json.loads(req_path.read_text(encoding="utf-8"))

    def load_dirty_scenario(self) -> dict[str, Any]:
        dirty_path = self.project_root / "sample_data" / "dirty_groom_windows.json"
        return json.loads(dirty_path.read_text(encoding="utf-8"))

    def run_snow_calibration(
        self,
        observation_chunks: Sequence[Sequence[dict[str, Any]]],
        retracted_batch_ids: Sequence[str] = (),
        expected_version: int | None = None,
        actor: str = "snow_calibration",
        note: str = "snow_calibration_update",
        close_each_chunk: bool = True,
    ) -> dict[str, Any]:
        """Stream fixed-catalog snow telemetry and publish a receipt-bound calibration revision.

        Chunks may arrive out of order, in mixed units, or split arbitrarily; the fold state
        is order- and unit-invariant and never retains raw observations.
        """
        ingest_notices: list[dict[str, Any]] = []
        for chunk in observation_chunks:
            notices = self.snow_calibrator.ingest_observations(
                chunk,
                close_after=close_each_chunk,
            )
            ingest_notices.extend(n.to_dict() for n in notices)
        for batch_id in retracted_batch_ids:
            ingest_notices.extend(
                n.to_dict() for n in self.snow_calibrator.retract_batch(batch_id)
            )

        receipt, basis = self.snow_calibrator.publish_calibration(
            expected_version=expected_version,
            actor=actor,
            note=note,
        )
        verification = self.snow_calibrator.verify_receipt(receipt)
        return {
            "status": "published",
            "receipt": receipt.to_dict(),
            "verification": verification,
            "memory_telemetry": self.snow_calibrator.memory_telemetry(),
            "calibration_basis": basis.to_dict(),
            "ingest_notices": ingest_notices,
        }

    def rank_pipeline(
        self,
        raw_requests: Sequence[dict[str, Any]],
        raw_slopes: Sequence[dict[str, Any]] | None = None,
        evaluation_utc: str | None = None,
        extra_closure_windows: Sequence[dict[str, Any]] | None = None,
        elevation_offset_m: float = 0.0,
        constant_field_overrides: dict[str, float] | None = None,
        export_path: str | Path | None = None,
        use_batch_rerank: bool = False,
    ) -> dict[str, Any]:
        """Execute end-to-end skier prep -> Welford norm -> fine rank -> groom rerank -> mix -> journal."""
        slopes_input = list(raw_slopes) if raw_slopes is not None else self.load_default_catalog()
        norm_result = self.norm_service.normalize_slopes(
            slopes_input,
            elevation_offset_m=elevation_offset_m,
            constant_field_overrides=constant_field_overrides,
        )
        prepared_list = self.skier_ctx_service.prepare_batch(raw_requests)
        ctx_summary = self.skier_ctx_service.summarize_batch(prepared_list)
        active_policy = self.policy_vault.get_active_policy()

        fine_results = [
            self.fine_ranker.rank_candidates(prep.context, norm_result, policy=active_policy)
            for prep in prepared_list
        ]

        if use_batch_rerank and len(fine_results) > 1:
            batch_reqs = [
                BatchRerankRequest(
                    fine_result=fine_res,
                    evaluation_utc=evaluation_utc or prep.context.requested_utc,
                )
                for prep, fine_res in zip(prepared_list, fine_results)
            ]
            rerank_results = self.groom_reranker.rerank_batch(
                batch_reqs,
                extra_closure_windows=extra_closure_windows,
                policy=active_policy,
            )
        else:
            rerank_results = [
                self.groom_reranker.rerank_single(
                    fine_result=fine_res,
                    evaluation_utc=evaluation_utc or prep.context.requested_utc,
                    extra_closure_windows=extra_closure_windows,
                    policy=active_policy,
                )
                for prep, fine_res in zip(prepared_list, fine_results)
            ]

        request_reports: list[dict[str, Any]] = []
        for prep, fine_res, rerank_res in zip(prepared_list, fine_results, rerank_results):
            mix_res = self.diversity_mixer.mix_trails(
                rerank_result=rerank_res,
                target_slots=prep.context.requested_slots,
                policy=active_policy,
            )
            journal_entry = self.journal_service.record_slate(
                prepared_ctx=prep,
                fine_result=fine_res,
                rerank_result=rerank_res,
                diversity_result=mix_res,
                policy=active_policy,
            )
            request_reports.append(
                {
                    "request_id": prep.context.request_id,
                    "skier_id": prep.context.skier_id,
                    "context_degraded": prep.degraded,
                    "context_diagnostics": [d.to_dict() for d in prep.diagnostics],
                    "ood_check": fine_res.ood_check.to_dict(),
                    "fine_cache_hit": fine_res.cache_hit,
                    "rerank_cache_hit": rerank_res.cache_hit,
                    "dropped_closed_ids": list(rerank_res.dropped_closed_ids),
                    "demoted_slope_ids": list(rerank_res.demoted_slope_ids),
                    "malformed_windows": [m.to_dict() for m in rerank_res.malformed_windows],
                    "zone_quota_plan": mix_res.zone_quota_plan.to_dict(),
                    "difficulty_quota_plan": mix_res.difficulty_quota_plan.to_dict(),
                    "diversity_audit": mix_res.audit.to_dict(),
                    "closure_compliance": journal_entry.closure_audit.to_dict(),
                    "final_slate": [item.to_dict() for item in mix_res.slate],
                }
            )

        journal_summary = self.journal_service.get_summary(active_policy)
        export_receipt = None
        if export_path is not None:
            receipt = self.journal_service.export_journal_atomic(
                output_path=export_path,
                policy=active_policy,
                extra_metadata={"normalization_diagnostics": list(norm_result.diagnostics)},
            )
            export_receipt = receipt.to_dict()

        return {
            "policy": {
                "version": active_policy.version,
                "config_hash": active_policy.config_hash,
                "short_hash": active_policy.short_hash,
                "journal_mode": self.policy_vault.journal_mode(),
                "storage_fallback": self.policy_vault.storage_fallback_info,
            },
            "calibration_binding": extract_calibration_binding(active_policy),
            "context_summary": ctx_summary.to_dict(),
            "normalization": {
                "slope_count": len(norm_result.vectors),
                "diagnostics": list(norm_result.diagnostics),
                "feature_stats": {k: v.to_dict() for k, v in norm_result.feature_stats.items()},
            },
            "results": request_reports,
            "journal_summary": journal_summary.to_dict(),
            "cache_telemetry": self.cache_telemetry(),
            "export_receipt": export_receipt,
        }

    def cache_telemetry(self) -> dict[str, Any]:
        return {
            "powder_fine_ranker": self.fine_ranker.cache_stats(),
            "groom_window_rerank": self.groom_reranker.cache_stats(),
            "ski_rank_journal": self.journal_service.cache_stats(),
        }

    def audit_status(self) -> dict[str, Any]:
        active = self.policy_vault.get_active_policy()
        summary = self.journal_service.get_summary(active)
        return {
            "policy": {
                "version": active.version,
                "config_hash": active.config_hash,
                "short_hash": active.short_hash,
                "actor": active.actor,
                "note": active.note,
                "restored_from_version": active.restored_from_version,
                "journal_mode": self.policy_vault.journal_mode(),
                "storage_fallback": self.policy_vault.storage_fallback_info,
            },
            "calibration_binding": extract_calibration_binding(active),
            "registered_cache_modules": list(self.policy_vault.registered_modules()),
            "cache_telemetry": self.cache_telemetry(),
            "invalidation_events": [e.to_dict() for e in self.policy_vault.invalidation_history()],
            "journal_summary": summary.to_dict(),
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ski-resort-rank",
        description="Ski resort trail fine-ranking, grooming window reranking, and zone diversity CLI.",
    )
    parser.add_argument("--data-dir", default=None, help="Directory for SQLite WAL ledger and JSON exports.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run standard weekend ski trail ranking demo.")
    p_demo.add_argument("--export-path", default=None, help="Optional JSON export path.")

    p_deg = sub.add_parser("degraded", help="Run dirty closure, offset telemetry, and OOD degraded scenario.")
    p_deg.add_argument("--export-path", default=None, help="Optional JSON export path.")

    p_rank = sub.add_parser("rank", help="Rank trail candidates for a custom JSON request file.")
    p_rank.add_argument("--request-file", required=True, help="Path to JSON file containing request dict or list.")
    p_rank.add_argument("--catalog-file", default=None, help="Optional custom slope catalog JSON path.")
    p_rank.add_argument("--eval-utc", default=None, help="Optional UTC evaluation timestamp.")
    p_rank.add_argument("--slots", type=int, default=None, help="Override requested_slots on all requests.")
    p_rank.add_argument("--export-path", default=None, help="Optional atomic JSON export file path.")

    p_pub = sub.add_parser("policy-publish", help="Publish a new policy revision via optimistic lock.")
    p_pub.add_argument("--expected-version", type=int, required=True, help="Current expected policy version.")
    p_pub.add_argument("--patch-json", required=True, help="JSON string patch to merge into active policy.")
    p_pub.add_argument("--actor", default="cli_operator", help="Operator identity.")
    p_pub.add_argument("--note", default="cli_policy_publish", help="Audit note.")

    p_rb = sub.add_parser("policy-rollback", help="Rollback active policy to a prior revision.")
    p_rb.add_argument("--expected-version", type=int, required=True, help="Current expected policy version.")
    p_rb.add_argument("--target-version", type=int, required=True, help="Historical policy version to restore.")
    p_rb.add_argument("--actor", default="cli_operator", help="Operator identity.")
    p_rb.add_argument("--note", default="cli_policy_rollback", help="Audit note.")

    p_cal = sub.add_parser(
        "snow-calibration-publish",
        help="Stream fixed-catalog snow observations and publish a receipt-bound calibration revision.",
    )
    p_cal.add_argument(
        "--observations-file",
        required=True,
        help="JSON file with a list of snow observations (or {'observations': [...]}).",
    )
    p_cal.add_argument(
        "--expected-version",
        type=int,
        default=None,
        help="Current expected policy version; defaults to the active version.",
    )
    p_cal.add_argument(
        "--retract-batch",
        action="append",
        default=[],
        help=(
            "Retract an still-open batch id (repeatable). Closed batches release their retained "
            "values to bound memory; retract those via observation objects with retracted=true "
            "carrying the original reading. Retracted cells become audited gaps, never zeros."
        ),
    )
    p_cal.add_argument(
        "--keep-batches-open",
        action="store_true",
        help="Keep batch value maps open after ingest (default closes each file's chunks to bound memory).",
    )
    p_cal.add_argument("--actor", default="cli_calibration", help="Operator identity.")
    p_cal.add_argument("--note", default="cli_snow_calibration", help="Audit note.")

    sub.add_parser("audit", help="Display active policy hash, cache stats, and journal summary.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    runtime = SkiResortPipelineRuntime(data_dir=args.data_dir)

    if args.command == "demo":
        sample_reqs = runtime.load_sample_requests()
        export_target = args.export_path or (runtime.data_dir / "demo_journal.json")
        output = runtime.rank_pipeline(
            raw_requests=sample_reqs.get("normal_requests") or [],
            export_path=export_target,
            use_batch_rerank=True,
        )
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0

    if args.command == "degraded":
        sample_reqs = runtime.load_sample_requests()
        dirty = runtime.load_dirty_scenario()
        export_target = args.export_path or (runtime.data_dir / "degraded_journal.json")
        output = runtime.rank_pipeline(
            raw_requests=sample_reqs.get("degraded_requests") or [],
            evaluation_utc=dirty.get("evaluation_utc"),
            extra_closure_windows=dirty.get("closure_windows") or [],
            elevation_offset_m=float(dirty.get("sensor_elevation_offset_m", 0.0)),
            constant_field_overrides={
                "chairlift_wait_min": float(dirty.get("constant_chairlift_wait_min", 7.5))
            },
            export_path=export_target,
            use_batch_rerank=False,
        )
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0

    if args.command == "rank":
        raw_loaded = json.loads(Path(args.request_file).read_text(encoding="utf-8"))
        req_list = raw_loaded if isinstance(raw_loaded, list) else [raw_loaded]
        if args.slots is not None:
            for item in req_list:
                item["requested_slots"] = args.slots
        slopes = None
        if args.catalog_file:
            cat_data = json.loads(Path(args.catalog_file).read_text(encoding="utf-8"))
            slopes = cat_data.get("slopes") if isinstance(cat_data, dict) else cat_data
        output = runtime.rank_pipeline(
            raw_requests=req_list,
            raw_slopes=slopes,
            evaluation_utc=args.eval_utc,
            export_path=args.export_path,
        )
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0

    if args.command == "policy-publish":
        try:
            patch = json.loads(args.patch_json)
            snapshot, event = runtime.policy_vault.publish_policy(
                expected_version=args.expected_version,
                updates=patch,
                actor=args.actor,
                note=args.note,
            )
        except StalePolicyVersionError as exc:
            print(
                json.dumps(
                    {
                        "error": exc.reason_code,
                        "message": str(exc),
                        "expected_version": exc.expected_version,
                        "actual_version": exc.actual_version,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 2
        print(
            json.dumps(
                {
                    "status": "published",
                    "policy": snapshot.to_dict(),
                    "invalidation_event": event.to_dict(),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "policy-rollback":
        try:
            snapshot, event = runtime.policy_vault.rollback_policy(
                expected_version=args.expected_version,
                target_version=args.target_version,
                actor=args.actor,
                note=args.note,
            )
        except StalePolicyVersionError as exc:
            print(
                json.dumps(
                    {
                        "error": exc.reason_code,
                        "message": str(exc),
                        "expected_version": exc.expected_version,
                        "actual_version": exc.actual_version,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 2
        except KeyError as exc:
            print(json.dumps({"error": "TARGET_VERSION_NOT_FOUND", "message": str(exc)}, ensure_ascii=False))
            return 3
        print(
            json.dumps(
                {
                    "status": "rolled_back",
                    "policy": snapshot.to_dict(),
                    "invalidation_event": event.to_dict(),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "snow-calibration-publish":
        raw_loaded = json.loads(Path(args.observations_file).read_text(encoding="utf-8"))
        if isinstance(raw_loaded, dict):
            observations = raw_loaded.get("observations")
            chunks = raw_loaded.get("chunks")
            if isinstance(chunks, list) and chunks:
                observation_chunks = [
                    chunk if isinstance(chunk, list) else [chunk] for chunk in chunks
                ]
            else:
                observation_chunks = [observations if isinstance(observations, list) else [raw_loaded]]
        elif isinstance(raw_loaded, list):
            observation_chunks = [raw_loaded]
        else:
            observation_chunks = [[raw_loaded]]
        try:
            output = runtime.run_snow_calibration(
                observation_chunks=observation_chunks,
                retracted_batch_ids=args.retract_batch,
                expected_version=args.expected_version,
                actor=args.actor,
                note=args.note,
                close_each_chunk=not args.keep_batches_open,
            )
        except StalePolicyVersionError as exc:
            print(
                json.dumps(
                    {
                        "error": exc.reason_code,
                        "message": str(exc),
                        "expected_version": exc.expected_version,
                        "actual_version": exc.actual_version,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 2
        except (ValueError, KeyError, TypeError) as exc:
            print(json.dumps({"error": "CALIBRATION_INPUT_ERROR", "message": str(exc)}, ensure_ascii=False))
            return 3
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0

    if args.command == "audit":
        print(json.dumps(runtime.audit_status(), ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
