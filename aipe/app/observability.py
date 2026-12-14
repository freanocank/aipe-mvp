from __future__ import annotations

import json
import logging
import re
import sys
import time
import traceback
import uuid
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

_REQUEST_ID_HEADER = b"x-request-id"
_CORRELATION_ID_HEADER = b"x-correlation-id"
_SAFE_ID = re.compile(r"^[A-Za-z0-9._:-]{1,100}$")
_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)
_correlation_id: ContextVar[str | None] = ContextVar("correlation_id", default=None)
_SECRET_PATTERNS = (
    re.compile(r"(?i)\b(bearer)\s+[^\s,;]+"),
    re.compile(
        r"(?i)\b(api[_-]?key|authorization|password|secret|token)"
        r"(\s*[=:]\s*)[^\s,;]+"
    ),
    re.compile(r"(?i)(postgres(?:ql)?(?:\+\w+)?://)[^@\s]+@"),
)
_STRUCTURED_FIELDS = (
    "event",
    "request_id",
    "correlation_id",
    "method",
    "route",
    "status_code",
    "duration_ms",
    "error_code",
    "project_id",
    "document_id",
    "job_id",
    "provider",
    "model",
    "operation",
    "attempt",
    "upstream_status",
    "upstream_duration_ms",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "exception_stack",
)


def get_request_id() -> str | None:
    return _request_id.get()


def get_correlation_id() -> str | None:
    return _correlation_id.get()


def safe_exception_stack(exc: BaseException) -> list[str]:
    return [
        f"{frame.filename}:{frame.lineno} in {frame.name}"
        for frame in traceback.extract_tb(exc.__traceback__)
    ]


def _redact_secrets(value: str) -> str:
    redacted = _SECRET_PATTERNS[0].sub(r"\1 <redacted>", value)
    redacted = _SECRET_PATTERNS[1].sub(r"\1\2<redacted>", redacted)
    return _SECRET_PATTERNS[2].sub(r"\1<redacted>@", redacted)


def _safe_log_arg(value: Any) -> Any:
    if isinstance(value, BaseException):
        return type(value).__name__
    if isinstance(value, str):
        return _redact_secrets(value)
    return value


def _safe_log_message(record: logging.LogRecord) -> str:
    original_args = record.args
    try:
        if isinstance(original_args, tuple):
            record.args = tuple(_safe_log_arg(value) for value in original_args)
        elif isinstance(original_args, dict):
            record.args = {
                key: _safe_log_arg(value) for key, value in original_args.items()
            }
        return _redact_secrets(record.getMessage())
    finally:
        record.args = original_args


def _safe_id(value: str | None) -> str | None:
    normalized = value.strip() if isinstance(value, str) else ""
    return normalized if _SAFE_ID.fullmatch(normalized) else None


class _ContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = getattr(record, "request_id", None) or get_request_id()
        record.correlation_id = (
            getattr(record, "correlation_id", None) or get_correlation_id()
        )
        return True


class JsonFormatter(logging.Formatter):
    def __init__(self, *, service: str, environment: str, version: str):
        super().__init__()
        self.service = service
        self.environment = environment
        self.version = version

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": _safe_log_message(record),
            "service": self.service,
            "environment": self.environment,
            "version": self.version,
        }
        for field in _STRUCTURED_FIELDS:
            value = getattr(record, field, None)
            if value is not None:
                payload[field] = value
        if record.exc_info:
            exception = record.exc_info[1]
            payload["exception_type"] = record.exc_info[0].__name__
            if exception is not None:
                payload["exception_stack"] = safe_exception_stack(exception)
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)


class SafeTextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        original_msg = record.msg
        original_args = record.args
        try:
            record.msg = _safe_log_message(record)
            record.args = ()
            return super().format(record)
        finally:
            record.msg = original_msg
            record.args = original_args

    def formatException(self, exc_info) -> str:
        exception_type, exception, _ = exc_info
        locations = safe_exception_stack(exception) if exception is not None else []
        return f"{exception_type.__name__} at {'; '.join(locations)}"


def configure_logging(
    *,
    service: str,
    environment: str,
    version: str,
    level: str,
    log_format: str,
) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.addFilter(_ContextFilter())
    if log_format == "json":
        handler.setFormatter(
            JsonFormatter(service=service, environment=environment, version=version)
        )
    else:
        handler.setFormatter(
            SafeTextFormatter(
                "%(asctime)s | %(levelname)s | %(name)s | "
                "request_id=%(request_id)s | %(message)s"
            )
        )
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())
    logging.getLogger("uvicorn.access").disabled = True


def _header(scope: Scope, name: bytes) -> str | None:
    for key, value in scope.get("headers", []):
        if key.lower() == name:
            return value.decode("latin-1")
    return None


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp, *, service: str):
        self.app = app
        self.service = service
        self.logger = logging.getLogger(f"{service}.http")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = _safe_id(_header(scope, _REQUEST_ID_HEADER)) or f"req_{uuid.uuid4().hex}"
        correlation_id = _safe_id(_header(scope, _CORRELATION_ID_HEADER)) or request_id
        request_token = _request_id.set(request_id)
        correlation_token = _correlation_id.set(correlation_id)
        started = time.perf_counter()
        status_code = 500
        logged = False

        async def send_with_context(message: Message) -> None:
            nonlocal status_code, logged
            if message["type"] == "http.response.start":
                status_code = message["status"]
                headers = [
                    (key, value)
                    for key, value in message.get("headers", [])
                    if key.lower() != _REQUEST_ID_HEADER
                ]
                headers.append((_REQUEST_ID_HEADER, request_id.encode("ascii")))
                message["headers"] = headers
            if message["type"] == "http.response.body" and not message.get(
                "more_body", False
            ):
                self._log(scope, status_code, started, request_id, correlation_id)
                logged = True
            await send(message)

        try:
            await self.app(scope, receive, send_with_context)
        finally:
            if not logged:
                self._log(scope, status_code, started, request_id, correlation_id)
            _correlation_id.reset(correlation_token)
            _request_id.reset(request_token)

    def _log(
        self,
        scope: Scope,
        status_code: int,
        started: float,
        request_id: str,
        correlation_id: str,
    ) -> None:
        route = scope.get("route")
        self.logger.info(
            "http_request_completed",
            extra={
                "event": "http_request_completed",
                "request_id": request_id,
                "correlation_id": correlation_id,
                "method": scope.get("method"),
                "route": getattr(route, "path", None) or scope.get("path", ""),
                "status_code": status_code,
                "duration_ms": round((time.perf_counter() - started) * 1000, 3),
            },
        )
