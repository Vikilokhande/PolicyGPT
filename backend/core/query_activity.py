from __future__ import annotations

import os
import threading
import time

_LOCK = threading.RLock()
_QUERY_ACTIVE = 0
_LAST_QUERY_ACTIVITY_AT = 0.0
_QUERY_IDLE_WINDOW_SECONDS = max(float(os.getenv("QUERY_IDLE_WINDOW_SECONDS", "10")), 0.0)
_QUERY_PAUSE_SLEEP_SECONDS = max(float(os.getenv("QUERY_PAUSE_SLEEP_SECONDS", "10")), 1.0)


def _now() -> float:
    return time.monotonic()


class QueryActivityToken:
    def __init__(self) -> None:
        self._released = False
        begin_query_activity()

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        end_query_activity()


def begin_query_activity() -> int:
    global _QUERY_ACTIVE, _LAST_QUERY_ACTIVITY_AT
    with _LOCK:
        _QUERY_ACTIVE += 1
        _LAST_QUERY_ACTIVITY_AT = _now()
        return _QUERY_ACTIVE


def end_query_activity() -> int:
    global _QUERY_ACTIVE, _LAST_QUERY_ACTIVITY_AT
    with _LOCK:
        if _QUERY_ACTIVE > 0:
            _QUERY_ACTIVE -= 1
        _LAST_QUERY_ACTIVITY_AT = _now()
        return _QUERY_ACTIVE


def acquire_query_activity() -> QueryActivityToken:
    return QueryActivityToken()


def query_active_count() -> int:
    with _LOCK:
        return int(_QUERY_ACTIVE)


def query_idle_window_seconds() -> float:
    return float(_QUERY_IDLE_WINDOW_SECONDS)


def query_pause_sleep_seconds() -> float:
    return float(_QUERY_PAUSE_SLEEP_SECONDS)


def query_traffic_active(*, include_idle_window: bool = True) -> bool:
    with _LOCK:
        if _QUERY_ACTIVE > 0:
            return True
        if not include_idle_window:
            return False
        if _LAST_QUERY_ACTIVITY_AT <= 0.0:
            return False
        return (_now() - _LAST_QUERY_ACTIVITY_AT) < _QUERY_IDLE_WINDOW_SECONDS


def query_pause_reason(*, include_idle_window: bool = True) -> str:
    with _LOCK:
        if _QUERY_ACTIVE > 0:
            return "query_active"
        if not include_idle_window or _LAST_QUERY_ACTIVITY_AT <= 0.0:
            return ""
        if (_now() - _LAST_QUERY_ACTIVITY_AT) < _QUERY_IDLE_WINDOW_SECONDS:
            return "idle_window"
        return ""
