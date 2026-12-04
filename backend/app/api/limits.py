"""Cost protection for a public deployment: a sliding-window limiter per client IP plus an optional global daily cap.

In-memory and per process: fine for one small instance (the default deployment). With several instances or workers each
keeps its own count, so use a shared store (Redis) or your platform's limiter if you scale out.
"""
import math
import time
from collections import deque

from fastapi import HTTPException, Request

from app.config import settings

MAX_KEYS = 10_000   # bound memory if someone sprays requests from many addresses


class RateLimiter:
    def __init__(self, limit: int, window_s: float, clock=time.monotonic):
        self.limit, self.window, self.clock = limit, window_s, clock
        self.hits: dict[str, deque] = {}

    def _purge(self, key: str, now: float) -> deque:
        q = self.hits.setdefault(key, deque())
        while q and q[0][0] <= now - self.window:
            q.popleft()
        return q

    def peek(self, key: str, cost: int = 1) -> tuple[bool, float]:
        """Would `cost` units fit right now? Returns (allowed, seconds until it would fit)."""
        now = self.clock()
        q = self._purge(key, now)
        used = sum(c for _, c in q)
        if used + cost <= self.limit:
            return True, 0.0
        if cost > self.limit:
            return False, self.window
        for t, c in q:                      # oldest first: when does enough budget expire?
            used -= c
            if used + cost <= self.limit:
                return False, max(0.0, t + self.window - now)
        return False, self.window

    def commit(self, key: str, cost: int = 1) -> None:
        if len(self.hits) > MAX_KEYS:       # drop idle keys before adding more
            now = self.clock()
            for k in [k for k in self.hits if not self._purge(k, now)]:
                del self.hits[k]
        self.hits.setdefault(key, deque()).append((self.clock(), cost))


_limiters: dict[str, RateLimiter | None] = {"ip": None, "global": None}


def reset_limiters() -> None:
    _limiters.update(ip=None, **{"global": None})


def _get() -> tuple[RateLimiter | None, RateLimiter | None]:
    if settings.rate_limit_per_hour > 0 and _limiters["ip"] is None:
        _limiters["ip"] = RateLimiter(settings.rate_limit_per_hour, 3600)
    if settings.daily_request_cap > 0 and _limiters["global"] is None:
        _limiters["global"] = RateLimiter(settings.daily_request_cap, 86400)
    return (_limiters["ip"] if settings.rate_limit_per_hour > 0 else None,
            _limiters["global"] if settings.daily_request_cap > 0 else None)


def check_and_record(ip: str, cost: int) -> tuple[bool, float, str]:
    """Returns (allowed, retry_after_seconds, which_limit). Records the request only if BOTH limits allow it."""
    per_ip, overall = _get()
    checks = [(per_ip, ip, "per-client"), (overall, "all", "daily")]
    for lim, key, name in checks:
        if lim is not None:
            ok, retry = lim.peek(key, cost)
            if not ok:
                return False, retry, name
    for lim, key, _ in checks:
        if lim is not None:
            lim.commit(key, cost)
    return True, 0.0, ""


def enforce_rate_limit(request: Request, cost: int = 1) -> None:
    if settings.rate_limit_per_hour <= 0 and settings.daily_request_cap <= 0:
        return
    ip = request.client.host if request.client else "unknown"
    ok, retry, which = check_and_record(ip, cost)
    if not ok:
        raise HTTPException(status_code=429, headers={"Retry-After": str(max(1, math.ceil(retry)))},
                            detail=f"The {which} request limit for this demo was reached. Try again in about {max(1, math.ceil(retry / 60))} minute(s).")
