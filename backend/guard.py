"""What a public server needs around the app: request limits, a size cap, safe headers and caching rules.

Counts are kept in memory, which is right for the single process this app runs as.
"""
import json
import math
import time
from collections import defaultdict, deque

from .config import ON_VERCEL

MAX_BODY = 64_000  # the longest valid request, a question with its conversation, is well under this
# Requests one address may make per minute and per hour. A class behind one school address shares these, so they
# are set to stop scripts draining the day's free API budget, not to slow people down.
LIMITS = {
    "search": (30, 200),
    "ai": (20, 150),
    "other": (240, 4000),
}
AI_PATHS = ("/api/graph/variables", "/api/compare", "/api/assistant", "/api/explain/", "/api/papers/read")
HEADERS = {
    "x-content-type-options": "nosniff",
    "x-frame-options": "DENY",
    "referrer-policy": "strict-origin-when-cross-origin",
    "permissions-policy": "camera=(), microphone=(), geolocation=()",
}
CSP = ("default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; object-src 'none'; "
       "base-uri 'self'; form-action 'self'; frame-ancestors 'none'")


class Limiter:
    def __init__(self, limits=LIMITS):
        self.limits = limits
        self.seen = defaultdict(deque)

    def wait(self, who, kind):
        """Seconds until this request would be allowed; 0 allows and counts it."""
        now = time.monotonic()
        if len(self.seen) > 20_000:  # forget addresses that have gone quiet
            for key in [k for k, times in self.seen.items() if not times or times[-1] < now - 3600]:
                del self.seen[key]
        times = self.seen[who, kind]
        while times and times[0] < now - 3600:
            times.popleft()
        minute, hour = self.limits[kind]
        if len(times) >= hour:
            return math.ceil(times[-hour] + 3600 - now) or 1
        if len(times) >= minute and times[-minute] > now - 60:
            return math.ceil(times[-minute] + 60 - now) or 1
        times.append(now)
        return 0


limiter = Limiter()


def kind_of(path):
    if path == "/api/search":
        return "search"
    return "ai" if path.startswith(AI_PATHS) else "other"


class Guard:
    """Plain ASGI, so the streamed map passes through untouched."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope["path"]

        async def guarded(message):
            if message["type"] == "http.response.start":
                extra = dict(HEADERS)
                if path not in ("/docs", "/redoc"):  # their page loads its scripts from another site
                    extra["content-security-policy"] = CSP
                if path.startswith("/assets/") and message["status"] == 200:
                    extra["cache-control"] = "public, max-age=31536000, immutable"  # names change with content
                elif not path.startswith("/api/graph/stream"):
                    extra["cache-control"] = "no-cache" if not path.startswith("/api/") else "no-store"
                names = {k.encode() for k in extra}
                message = {**message, "headers": [h for h in message.get("headers", []) if h[0].lower() not in names]
                           + [(k.encode(), v.encode()) for k, v in extra.items()]}
            await send(message)

        async def refuse(status, detail, headers=()):
            body = json.dumps({"detail": detail}).encode()
            await guarded({"type": "http.response.start", "status": status, "headers": [
                (b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()), *headers]})
            await guarded({"type": "http.response.body", "body": body})

        if path.startswith("/api/") and path != "/api/health":
            length = dict(scope["headers"]).get(b"content-length", b"0")
            if not length.isdigit() or int(length) > MAX_BODY:
                return await refuse(413, "That request is too large.")
            who = (scope.get("client") or ("unknown",))[0]
            if ON_VERCEL:  # it sets this header itself, so a visitor cannot fake it
                who = dict(scope["headers"]).get(b"x-real-ip", who.encode()).decode("latin-1")
            wait = limiter.wait(who, kind_of(path))
            if wait:
                when = f"{wait} seconds" if wait < 90 else f"{math.ceil(wait / 60)} minutes"
                return await refuse(429, f"Too many requests from your network. Try again in {when}.",
                                    [(b"retry-after", str(wait).encode())])
        await self.app(scope, receive, guarded)
