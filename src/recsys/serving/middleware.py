from __future__ import annotations

import os
import time
from collections import defaultdict

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse


class APIKeyMiddleware(BaseHTTPMiddleware):
    """Optional API key when RECSYS_API_KEY is set."""

    PUBLIC_EXACT = ("/", "/health", "/metrics", "/metrics/eval")
    PUBLIC_PREFIXES = ("/static", "/catalog", "/posters", "/recommend/songs", "/recommend/decode")

    async def dispatch(self, request: Request, call_next):
        api_key = os.environ.get("RECSYS_API_KEY", "").strip()
        if not api_key:
            return await call_next(request)
        path = request.url.path
        if path in self.PUBLIC_EXACT or any(path.startswith(p) for p in self.PUBLIC_PREFIXES):
            return await call_next(request)
        if request.headers.get("X-API-Key") != api_key:
            return JSONResponse(status_code=401, content={"detail": "Invalid or missing X-API-Key"})
        return await call_next(request)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Simple in-memory rate limit per IP for /recommend."""

    def __init__(self, app, max_requests: int = 60, window_seconds: int = 60):
        super().__init__(app)
        self.max_requests = max_requests
        self.window = window_seconds
        self._hits: dict[str, list[float]] = defaultdict(list)

    async def dispatch(self, request: Request, call_next):
        if request.url.path != "/recommend" or request.method != "POST":
            return await call_next(request)
        client = request.client.host if request.client else "unknown"
        now = time.time()
        window_start = now - self.window
        self._hits[client] = [t for t in self._hits[client] if t > window_start]
        if len(self._hits[client]) >= self.max_requests:
            return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded. Try again shortly."})
        self._hits[client].append(now)
        return await call_next(request)
