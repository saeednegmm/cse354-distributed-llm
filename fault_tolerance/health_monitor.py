"""Heartbeat-based worker health monitor."""

from __future__ import annotations

import threading
import time
from typing import Callable, Iterable, List, Optional

from common.config import CONFIG
from common.logger import get_logger

log = get_logger("health")


class HealthMonitor:
    """Polls workers periodically and updates their `healthy` flag."""

    def __init__(self,
                 workers,
                 interval: float = None,
                 heartbeat_timeout: float = 3.0,
                 on_state_change: Optional[Callable[[object, bool], None]] = None):
        self.workers = workers
        self.interval = interval or CONFIG.HEALTH_CHECK_INTERVAL_S
        self.heartbeat_timeout = heartbeat_timeout
        self.on_state_change = on_state_change
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="health-monitor", daemon=True
        )
        self._thread.start()
        log.info("Health monitor started (interval=%.1fs, timeout=%.1fs)",
                 self.interval, self.heartbeat_timeout)

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        log.info("Health monitor stopped")

    def check_now(self) -> List[int]:
        """Run a single sweep. Returns ids of workers that changed state."""
        changed = []
        now = time.time()
        for w in list(self.workers):
            prev = getattr(w, "healthy", True)
            # We treat a stale heartbeat as a soft signal AND respect the
            # explicit kill() flag (set by failure simulation).
            stale = (now - getattr(w, "last_heartbeat", now)) > self.heartbeat_timeout
            if stale and prev:
                w.healthy = False
                log.warning("[health] worker %d missed heartbeat -> DOWN", w.id)
                changed.append(w.id)
                if self.on_state_change:
                    self.on_state_change(w, False)
            # If a worker has been revived externally, refresh heartbeat
            if w.healthy and not prev:
                w.last_heartbeat = now
                changed.append(w.id)
                if self.on_state_change:
                    self.on_state_change(w, True)
        return changed

    def _run(self):
        while not self._stop.is_set():
            try:
                self.check_now()
            except Exception as e:
                log.error("[health] error: %s", e)
            self._stop.wait(self.interval)
