from __future__ import annotations

import ipaddress
import json
import logging
import time
import uuid
from urllib.parse import urlsplit

from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger(__name__)
_GENERAL_BODY_LIMIT = 1024 * 1024
_DATASET_BODY_LIMIT = 5 * 1024 * 1024


def _is_loopback_host(host: str) -> bool:
    try:
        parsed = urlsplit(f"//{host}")
        hostname = parsed.hostname
        _ = parsed.port
        if (
            not hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path
            or parsed.query
            or parsed.fragment
            or parsed.netloc != host
        ):
            return False
        return hostname.casefold() == "localhost" or ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def _is_same_loopback_origin(origin: str, host: str, request_scheme: str) -> bool:
    try:
        parsed_origin = urlsplit(origin)
        parsed_host = urlsplit(f"//{host}")
        if parsed_origin.port != parsed_host.port:
            return False
        origin_hostname = parsed_origin.hostname
        if parsed_origin.scheme != request_scheme or origin_hostname is None:
            return False
        if (
            parsed_origin.username is not None
            or parsed_origin.password is not None
            or parsed_host.username is not None
            or parsed_host.password is not None
        ):
            return False
        if parsed_origin.netloc.casefold() != host.casefold():
            return False
        if parsed_origin.path or parsed_origin.query or parsed_origin.fragment:
            return False
        if origin_hostname.casefold() == "localhost":
            return True
        return ipaddress.ip_address(origin_hostname).is_loopback
    except ValueError:
        return False


class RequestProtectionMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {key.lower(): value.decode("latin-1") for key, value in scope["headers"]}
        supplied_id = headers.get(b"x-request-id", "")
        try:
            request_id = str(uuid.UUID(supplied_id))
        except (ValueError, AttributeError):
            request_id = str(uuid.uuid4())
        scope.setdefault("state", {})["request_id"] = request_id

        method = str(scope["method"]).upper()
        origin = headers.get(b"origin")
        host = headers.get(b"host", "").casefold()
        if not _is_loopback_host(host):
            await self._reject(send, 403, "invalid_host", request_id)
            return
        if method not in {"GET", "HEAD", "OPTIONS"} and origin:
            if not _is_same_loopback_origin(origin, host, str(scope["scheme"])):
                await self._reject(send, 403, "cross_origin_request", request_id)
                return

        path = str(scope["path"])
        limit = (
            _DATASET_BODY_LIMIT
            if path in {"/api/v1/datasets/validate", "/api/v1/datasets/import"}
            else _GENERAL_BODY_LIMIT
        )
        content_length = headers.get(b"content-length")
        if content_length is not None:
            try:
                declared_length = int(content_length)
            except ValueError:
                await self._reject(send, 400, "invalid_content_length", request_id)
                return
            if declared_length < 0:
                await self._reject(send, 400, "invalid_content_length", request_id)
                return
            if declared_length > limit:
                await self._reject(send, 413, "request_too_large", request_id)
                return

        messages: list[Message] = []
        size = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            messages.append(message)
            size += len(message.get("body", b""))
            if size > limit:
                await self._reject(send, 413, "request_too_large", request_id)
                return
            if not message.get("more_body", False):
                break

        message_index = 0

        async def replay_receive() -> Message:
            nonlocal message_index
            if message_index < len(messages):
                message = messages[message_index]
                message_index += 1
                return message
            return await receive()

        status_code = 500
        started = time.monotonic()

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                response_headers = list(message.get("headers", []))
                response_headers.append((b"x-request-id", request_id.encode("ascii")))
                message["headers"] = response_headers
            await send(message)

        try:
            await self.app(scope, replay_receive, send_with_request_id)
        finally:
            logger.info(
                "api_request_complete",
                extra={
                    "request_id": request_id,
                    "method": method,
                    "path": path,
                    "status_code": status_code,
                    "duration_ms": round((time.monotonic() - started) * 1000, 2),
                },
            )

    @staticmethod
    async def _reject(send: Send, status_code: int, code: str, request_id: str) -> None:
        body = json.dumps(
            {
                "error": {
                    "code": code,
                    "message": "The request was rejected by the API boundary.",
                    "request_id": request_id,
                    "details": None,
                }
            }
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status_code,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                    (b"x-request-id", request_id.encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
