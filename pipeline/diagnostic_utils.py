"""Allowlisted diagnostic metadata extraction (never records secrets or raw bodies)."""
from __future__ import annotations

from datetime import datetime, timezone
import re

import config


def identifier(value: object) -> str | None:
    if (
        not isinstance(value, str)
        or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,200}", value)
        or value in {config.ARK_API_KEY, config.ARK_API_KEY_SEEDANCE}
    ):
        return None
    return value


def creation_diagnostic(exc: Exception, *, phase: str) -> dict:
    status = getattr(exc, "status_code", None)
    status = status if type(status) is int and 100 <= status <= 599 else None
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", {})
    sdk_request_id = identifier(getattr(exc, "request_id", None))
    response_request_id = None
    if hasattr(headers, "get"):
        response_request_id = identifier(headers.get("x-request-id")) or identifier(headers.get("x-tt-logid"))
    body = getattr(exc, "body", None)
    body = body if isinstance(body, dict) else {}
    error = body.get("error", body)
    error = error if isinstance(error, dict) else {}
    body_request_id = (
        identifier(body.get("request_id"))
        or identifier(body.get("RequestId"))
        or identifier(error.get("request_id"))
    )
    message = error.get("message")
    if not body_request_id and isinstance(message, str) and len(message) <= 16384:
        match = re.search(r"\bRequest\s+id:\s*(\S+)", message, re.I)
        body_request_id = identifier(match.group(1)) if match else None
    request_id = response_request_id or body_request_id or sdk_request_id
    return {
        "version": "submission-evidence-v1",
        "phase": phase,
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "exception_type": identifier(type(exc).__name__),
        "cause_type": identifier(type(exc.__cause__).__name__) if exc.__cause__ else None,
        "http_status": status,
        "request_id": request_id,
        "sdk_request_id": sdk_request_id,
        "response_request_id": response_request_id,
        "body_request_id": body_request_id,
        "error_code": identifier(error.get("code")),
    }
