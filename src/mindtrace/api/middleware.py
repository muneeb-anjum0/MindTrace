from __future__ import annotations

import json
import logging
import time
import uuid
from urllib.parse import urlsplit

from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger(__name__)
_GENERAL_BODY_LIMIT = 1024 * 1024
_DATASET_BODY_LIMIT = 5 * 1024 * 1024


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
        if method not in {"GET", "HEAD", "OPTIONS"} and origin:
            try:
                parsed_origin = urlsplit(origin)
            except ValueError:
                parsed_origin = None
            if (
                parsed_origin is None
                or parsed_origin.scheme not in {"http", "https"}
                or parsed_origin.netloc.casefold() != host
            ):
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
