"""Process-local cache for recommendation responses."""

import threading
import time
from collections import OrderedDict
from typing import Optional

import config


class RecommendationCache:
    """Cache recent responses with a size limit, expiry and pipeline-version invalidation."""

    def __init__(self, maxsize: int = 3000, ttl_seconds: int = 300):
        self.maxsize = maxsize
        self.ttl = ttl_seconds
        self._data = OrderedDict()
        self._lock = threading.Lock()
        self._pipeline_version = config.get_pipeline_version()

    def ensure_version(self, version):
        """Drop every old response when scoring taxonomy/configuration changes."""
        with self._lock:
            if version != self._pipeline_version:
                self._data.clear()
                self._pipeline_version = version

    def get(self, key: str) -> Optional[dict]:
        with self._lock:
            if key not in self._data:
                return None
            val, expiry = self._data[key]
            if time.time() > expiry:
                del self._data[key]
                return None
            self._data.move_to_end(key)
            return val

    def set(self, key: str, value: dict):
        with self._lock:
            if key in self._data:
                del self._data[key]
            elif len(self._data) >= self.maxsize:
                self._data.popitem(last=False)
            self._data[key] = (value, time.time() + self.ttl)

    def clear(self):
        with self._lock:
            self._data.clear()
