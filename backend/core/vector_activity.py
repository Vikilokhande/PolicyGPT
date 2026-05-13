from __future__ import annotations

import os
import threading
import time

_LOCK = threading.RLock()
_VECTOR_WRITES_ACTIVE = 0
_LAST_VECTOR_WRITE_AT = 0.0
_VECTOR_WRITE_IDLE_WINDOW_SECONDS = max(float(os.getenv("VECTOR_WRITE_IDLE_WINDOW_SECONDS", "1.0")), 0.0)
_VECTOR_WRITE_PAUSE_SLEEP_SECONDS = max(float(os.getenv("VECTOR_WRITE_PAUSE_SLEEP_SECONDS", "0.25")), 0.05)


def _now() -> float:
    return time.monotonic()


class VectorWriteToken:
    def __init__(self) -> None:
        self._released = False
        begin_vector_write()

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        end_vector_write()


def begin_vector_write() -> int:
    global _VECTOR_WRITES_ACTIVE, _LAST_VECTOR_WRITE_AT
    with _LOCK:
        _VECTOR_WRITES_ACTIVE += 1
        _LAST_VECTOR_WRITE_AT = _now()
        return _VECTOR_WRITES_ACTIVE


def end_vector_write() -> int:
    global _VECTOR_WRITES_ACTIVE, _LAST_VECTOR_WRITE_AT
    with _LOCK:
        if _VECTOR_WRITES_ACTIVE > 0:
            _VECTOR_WRITES_ACTIVE -= 1
        _LAST_VECTOR_WRITE_AT = _now()
        return _VECTOR_WRITES_ACTIVE


def acquire_vector_write() -> VectorWriteToken:
    return VectorWriteToken()


def vector_write_active(*, include_idle_window: bool = True) -> bool:
    with _LOCK:
        if _VECTOR_WRITES_ACTIVE > 0:
            return True
        if not include_idle_window or _LAST_VECTOR_WRITE_AT <= 0.0:
            return False
        return (_now() - _LAST_VECTOR_WRITE_AT) < _VECTOR_WRITE_IDLE_WINDOW_SECONDS


def vector_write_active_count() -> int:
    with _LOCK:
        return int(_VECTOR_WRITES_ACTIVE)


def vector_write_pause_sleep_seconds() -> float:
    return float(_VECTOR_WRITE_PAUSE_SLEEP_SECONDS)

