"""Pure stdlib ThreadingHTTPServer exposing ski trail ranking, policy ledger, and audit APIs."""

from __future__ import annotations

import argparse
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from ski_resort_rank.cli import SkiResortPipelineRuntime
from ski_resort_rank.core.resort_wal_store import StalePolicyVersionError
from ski_resort_rank.snow_calibration import extract_calibration_binding

ROUTES_CATALOG: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "description": "Service liveness and active policy hash"},
    {"method": "GET", "path": "/routes", "description": "Available API endpoint inventory"},
    {"method": "POST", "path": "/api/slopes/rank", "description": "Fine-rank, closure-rerank, and zone-mix ski slopes"},
    {"method": "POST", "path": "/api/policy/publish", "description": "Publish ranking policy revision with optimistic lock"},
    {"method": "POST", "path": "/api/policy/rollback", "description": "Rollback ranking policy to historical revision"},
    {
        "method": "POST",
        "path": "/api/calibration/publish",
        "description": "Stream fixed-catalog snow observations and publish receipt-bound calibration",
    },
    {"method": "GET", "path": "/api/audit/journal", "description": "Inspect policy-bound audit journal summary and caches"},
]


class SkiResortHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer bound to a shared SkiResortPipelineRuntime instance."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        runtime: SkiResortPipelineRuntime,
    ) -> None:
        self.runtime = runtime
        super().__init__(server_address, SkiResortRequestHandler)


class SkiResortRequestHandler(BaseHTTPRequestHandler):
    """JSON HTTP handler for ranking, optimistic-lock policy mutations, and journal audits."""

    server: SkiResortHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Suppress noisy stderr request logs unless SKI_RANK_HTTP_LOG=1."""
        if os.environ.get("SKI_RANK_HTTP_LOG") == "1":
            super().log_message(format, *args)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = int(self.headers.get("Content-Length", "0"))
        if raw_len <= 0:
            return {}
        raw_bytes = self.rfile.read(raw_len)
        parsed = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object.")
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/"
        runtime = self.server.runtime

        if path == "/healthz":
            policy = runtime.policy_vault.get_active_policy()
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "service": "ski_resort_rank",
                    "policy_version": policy.version,
                    "config_hash": policy.config_hash,
                    "short_hash": policy.short_hash,
                    "journal_mode": runtime.policy_vault.journal_mode(),
                    "registered_cache_modules": list(runtime.policy_vault.registered_modules()),
                    "calibration_binding": extract_calibration_binding(policy),
                },
            )
            return

        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": ROUTES_CATALOG})
            return

        if path == "/api/audit/journal":
            self._send_json(HTTPStatus.OK, runtime.audit_status())
            return

        self._send_json(
            HTTPStatus.NOT_FOUND,
            {"error": "NOT_FOUND", "message": f"Unknown GET endpoint: {path}"},
        )

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/"
        runtime = self.server.runtime
        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "INVALID_JSON", "message": str(exc)},
            )
            return

        if path == "/api/slopes/rank":
            self._handle_rank(runtime, body)
            return

        if path == "/api/policy/publish":
            self._handle_policy_publish(runtime, body)
            return

        if path == "/api/policy/rollback":
            self._handle_policy_rollback(runtime, body)
            return

        if path == "/api/calibration/publish":
            self._handle_calibration_publish(runtime, body)
            return

        self._send_json(
            HTTPStatus.NOT_FOUND,
            {"error": "NOT_FOUND", "message": f"Unknown POST endpoint: {path}"},
        )

    def _handle_rank(self, runtime: SkiResortPipelineRuntime, body: dict[str, Any]) -> None:
        raw_reqs = body.get("requests")
        if raw_reqs is None and "request" in body:
            raw_reqs = [body["request"]]
        if not isinstance(raw_reqs, list) or not raw_reqs:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "MISSING_REQUESTS", "message": "Provide non-empty 'requests' list or 'request' object."},
            )
            return
        try:
            result = runtime.rank_pipeline(
                raw_requests=raw_reqs,
                raw_slopes=body.get("slopes"),
                evaluation_utc=body.get("evaluation_utc"),
                extra_closure_windows=body.get("closure_windows"),
                elevation_offset_m=float(body.get("elevation_offset_m", 0.0)),
                constant_field_overrides=body.get("constant_field_overrides"),
                export_path=body.get("export_path"),
                use_batch_rerank=bool(body.get("use_batch_rerank", False)),
            )
        except (ValueError, TypeError) as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "RANK_INPUT_ERROR", "message": str(exc)},
            )
            return
        self._send_json(HTTPStatus.OK, result)

    def _handle_policy_publish(self, runtime: SkiResortPipelineRuntime, body: dict[str, Any]) -> None:
        if "expected_version" not in body or not isinstance(body.get("updates"), dict):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {
                    "error": "INVALID_PUBLISH_BODY",
                    "message": "Require integer 'expected_version' and dict 'updates'.",
                },
            )
            return
        try:
            snapshot, event = runtime.policy_vault.publish_policy(
                expected_version=int(body["expected_version"]),
                updates=body["updates"],
                actor=str(body.get("actor") or "http_ops"),
                note=str(body.get("note") or "http_policy_publish"),
                full_replace=bool(body.get("full_replace", False)),
            )
        except StalePolicyVersionError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {
                    "error": exc.reason_code,
                    "message": str(exc),
                    "expected_version": exc.expected_version,
                    "actual_version": exc.actual_version,
                },
            )
            return
        except (ValueError, TypeError) as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "INVALID_POLICY_PAYLOAD", "message": str(exc)},
            )
            return

        self._send_json(
            HTTPStatus.OK,
            {
                "status": "published",
                "policy": snapshot.to_dict(),
                "invalidation_event": event.to_dict(),
                "cache_telemetry": runtime.cache_telemetry(),
            },
        )

    def _handle_policy_rollback(self, runtime: SkiResortPipelineRuntime, body: dict[str, Any]) -> None:
        if "expected_version" not in body or "target_version" not in body:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {
                    "error": "INVALID_ROLLBACK_BODY",
                    "message": "Require integer 'expected_version' and 'target_version'.",
                },
            )
            return
        try:
            snapshot, event = runtime.policy_vault.rollback_policy(
                expected_version=int(body["expected_version"]),
                target_version=int(body["target_version"]),
                actor=str(body.get("actor") or "http_ops"),
                note=str(body.get("note") or "http_policy_rollback"),
            )
        except StalePolicyVersionError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {
                    "error": exc.reason_code,
                    "message": str(exc),
                    "expected_version": exc.expected_version,
                    "actual_version": exc.actual_version,
                },
            )
            return
        except KeyError as exc:
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error": "TARGET_VERSION_NOT_FOUND", "message": str(exc)},
            )
            return

        self._send_json(
            HTTPStatus.OK,
            {
                "status": "rolled_back",
                "policy": snapshot.to_dict(),
                "invalidation_event": event.to_dict(),
                "cache_telemetry": runtime.cache_telemetry(),
            },
        )

    def _handle_calibration_publish(self, runtime: SkiResortPipelineRuntime, body: dict[str, Any]) -> None:
        chunks = body.get("chunks")
        observations = body.get("observations")
        if isinstance(chunks, list) and chunks:
            observation_chunks = [
                list(chunk) if isinstance(chunk, (list, tuple)) else [chunk] for chunk in chunks
            ]
        elif isinstance(observations, list) and observations:
            observation_chunks = [observations]
        else:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {
                    "error": "MISSING_OBSERVATIONS",
                    "message": "Provide a non-empty 'observations' list or a 'chunks' list of batches.",
                },
            )
            return
        retracted = body.get("retract_batches") or []
        if not isinstance(retracted, list) or not all(isinstance(x, str) for x in retracted):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "INVALID_RETRACT_BATCHES", "message": "'retract_batches' must be a list of batch ids."},
            )
            return
        expected_version = body.get("expected_version")
        try:
            result = runtime.run_snow_calibration(
                observation_chunks=observation_chunks,
                retracted_batch_ids=retracted,
                expected_version=int(expected_version) if expected_version is not None else None,
                actor=str(body.get("actor") or "http_calibration"),
                note=str(body.get("note") or "http_snow_calibration"),
                close_each_chunk=not bool(body.get("keep_batches_open", False)),
            )
        except StalePolicyVersionError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {
                    "error": exc.reason_code,
                    "message": str(exc),
                    "expected_version": exc.expected_version,
                    "actual_version": exc.actual_version,
                },
            )
            return
        except (ValueError, KeyError, TypeError) as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "CALIBRATION_INPUT_ERROR", "message": str(exc)},
            )
            return
        self._send_json(HTTPStatus.OK, result)


def create_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    data_dir: str | None = None,
) -> SkiResortHTTPServer:
    """Create a configured SkiResortHTTPServer instance."""
    runtime = SkiResortPipelineRuntime(data_dir=data_dir)
    return SkiResortHTTPServer((host, port), runtime)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ski_resort_rank HTTP service.")
    parser.add_argument("--host", default=os.environ.get("SKI_RANK_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("SKI_RANK_PORT", "8000")))
    parser.add_argument("--data-dir", default=os.environ.get("SKI_RANK_DATA_DIR"))
    args = parser.parse_args()

    server = create_server(host=args.host, port=args.port, data_dir=args.data_dir)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
