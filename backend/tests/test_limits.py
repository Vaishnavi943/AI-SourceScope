from app.api import limits
from app.api.limits import RateLimiter


class Clock:
    def __init__(self): self.t = 1000.0
    def __call__(self): return self.t


def test_sliding_window_and_retry_after():
    clock = Clock()
    rl = RateLimiter(limit=3, window_s=100, clock=clock)
    for _ in range(3):
        ok, _ = rl.peek("ip"); assert ok; rl.commit("ip")
    ok, retry = rl.peek("ip")
    assert not ok and abs(retry - 100) < 1e-9                  # all three hits are brand new: wait for the oldest to expire
    clock.t += 60
    assert rl.peek("ip")[0] is False and abs(rl.peek("ip")[1] - 40) < 1e-9
    clock.t += 41                                               # first hit is now older than the window
    assert rl.peek("ip") == (True, 0.0)


def test_weighted_costs_and_isolated_keys():
    rl = RateLimiter(limit=5, window_s=3600, clock=Clock())
    assert rl.peek("a", 4)[0]; rl.commit("a", 4)
    assert not rl.peek("a", 2)[0] and rl.peek("a", 1)[0]       # 4 used of 5: one more simple question fits, an agentic one (4) does not
    assert rl.peek("b", 4)[0]                                    # another client is unaffected
    assert not rl.peek("a", 6)[0]                                # a request bigger than the whole budget can never fit


def test_retry_after_waits_only_as_long_as_needed():
    clock = Clock()
    rl = RateLimiter(limit=4, window_s=100, clock=clock)
    rl.commit("k", 1); clock.t += 10; rl.commit("k", 3)        # budget full: 1 @ t=0, 3 @ t=10
    ok, retry = rl.peek("k", 1)
    assert not ok and abs(retry - 90) < 1e-9                    # freeing the first unit is enough


def test_idle_keys_are_pruned_when_the_table_is_full(monkeypatch=None):
    clock = Clock()
    rl = RateLimiter(limit=1, window_s=10, clock=clock)
    old = limits.MAX_KEYS
    limits.MAX_KEYS = 5
    try:
        for i in range(6):
            rl.commit(f"ip{i}")
        clock.t += 20                                            # everything expired
        rl.commit("new")
        assert set(rl.hits) == {"new"}
    finally:
        limits.MAX_KEYS = old


def test_check_and_record_enforces_per_ip_and_global_without_charging_on_denial():
    from app.config import settings
    saved = (settings.rate_limit_per_hour, settings.daily_request_cap)
    try:
        settings.rate_limit_per_hour, settings.daily_request_cap = 5, 6
        limits.reset_limiters()
        assert limits.check_and_record("1.1.1.1", 4)[0]
        ok, retry, which = limits.check_and_record("1.1.1.1", 4)
        assert not ok and which == "per-client" and retry > 0
        assert limits.check_and_record("2.2.2.2", 2)[0]          # global now 6 of 6
        ok, _, which = limits.check_and_record("3.3.3.3", 1)
        assert not ok and which == "daily"
        ok, _, which = limits.check_and_record("1.1.1.1", 1)     # the denied 4-unit request above was NOT charged to this client
        assert not ok and which == "daily"                       # (blocked by the global cap, not by its own budget)
        settings.rate_limit_per_hour, settings.daily_request_cap = 0, 0
        limits.reset_limiters()
        assert limits.check_and_record("x", 1000) == (True, 0.0, "")   # both off: everything passes
    finally:
        settings.rate_limit_per_hour, settings.daily_request_cap = saved
        limits.reset_limiters()
