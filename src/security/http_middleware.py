"""ASGI-level middleware for src/main.py (Part 25): request body-size limiting
and baseline security response headers. No CORS/TrustedHost/exception-handler
middleware existed anywhere in this app before this task (confirmed during
Part 1 inspection) -- this module and its wiring in src/main.py are the
first.
"""

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send


class MaxBodySizeMiddleware:
    """Raw ASGI middleware (not BaseHTTPMiddleware) specifically so it never
    reads the body into memory to check its size -- it only inspects the
    Content-Length header before the app runs (Part 5: "do not read unbounded
    request bodies into memory"). A request with no Content-Length (e.g.
    chunked transfer encoding) cannot be rejected this cheaply and is passed
    through -- an accepted limitation, not a bypass most real clients hit
    (JSON POST bodies from httpx/browsers/curl all set Content-Length)."""

    def __init__(self, app: ASGIApp, *, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        content_length = None
        for name, value in scope.get("headers") or []:
            if name == b"content-length":
                content_length = value
                break

        if content_length is not None:
            try:
                length = int(content_length)
            except ValueError:
                length = None
            if length is not None and length > self.max_bytes:
                response = JSONResponse(
                    status_code=413,
                    content={
                        "error": {
                            "code": "request_too_large",
                            "message": "حجم الطلب أكبر من الحد المسموح به.",
                        }
                    },
                )
                await response(scope, receive, send)
                return

        await self.app(scope, receive, send)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Baseline headers appropriate for a backend JSON API (Part 25) -- not a
    full Content-Security-Policy, which doesn't fit a non-HTML-serving API."""

    async def dispatch(self, request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Cache-Control", "no-store")
        return response
