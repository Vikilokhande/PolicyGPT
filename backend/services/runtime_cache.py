import hashlib
import json
import time
from collections import OrderedDict
from threading import RLock


class TTLRuntimeCache:
    def __init__(self, *, ttl_seconds: int, max_items: int):
        self._ttl_seconds = max(float(ttl_seconds), 0.0)
        self._max_items = max(int(max_items), 1)
        self._lock = RLock()
        self._entries = OrderedDict()

    def _prune(self, now: float):
        expired_keys = [
            key
            for key, (expires_at, _value) in self._entries.items()
            if expires_at <= now
        ]
        for key in expired_keys:
            self._entries.pop(key, None)

        while len(self._entries) > self._max_items:
            self._entries.popitem(last=False)

    def get(self, key: str):
        now = time.time()
        with self._lock:
            self._prune(now)
            entry = self._entries.get(key)
            if not entry:
                return None

            expires_at, value = entry
            if expires_at <= now:
                self._entries.pop(key, None)
                return None

            self._entries.move_to_end(key)
            return value

    def set(self, key: str, value):
        now = time.time()
        with self._lock:
            self._entries[key] = (now + self._ttl_seconds, value)
            self._entries.move_to_end(key)
            self._prune(now)

    def clear(self):
        with self._lock:
            self._entries.clear()


def build_runtime_cache_key(**payload) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
