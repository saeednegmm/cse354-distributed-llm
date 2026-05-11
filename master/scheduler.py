"""Master scheduler. Picks a worker, retries on failure, tracks stats."""

from __future__ import annotations

import threading
import time
from typing import List, Optional

from common.config import CONFIG
from common.logger import get_logger
from common.models import Request, Response
from lb.load_balancer import LoadBalancer
from workers.gpu_worker import WorkerDown, WorkerOverloaded

log = get_logger("scheduler")


class Scheduler:
    """Master node coordinator with retries and basic stats."""

    def __init__(self, load_balancer: LoadBalancer, max_retries: int = None):
        self.lb = load_balancer
        self.max_retries = max_retries if max_retries is not None else CONFIG.MAX_RETRIES
        self._lock = threading.Lock()
        self._stats = {
            "received": 0,
            "completed": 0,
            "failed": 0,
            "retries": 0,
        }

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------
    def stats(self):
        with self._lock:
            return dict(self._stats)

    def _bump(self, key: str, n: int = 1):
        with self._lock:
            self._stats[key] = self._stats.get(key, 0) + n

    # ------------------------------------------------------------------
    # Request handling
    # ------------------------------------------------------------------
    def handle_request(self, request) -> Response:
        if isinstance(request, dict):
            request = Request.from_dict(request)
        self._bump("received")
        submitted = time.time()
        last_error = ""
        attempted_ids = set()

        for attempt in range(1, self.max_retries + 1):
            worker = self._pick_worker(exclude=attempted_ids)
            if worker is None:
                # No healthy worker is available - back off briefly to give the
                # health monitor a chance to revive someone.
                last_error = "no healthy workers available"
                time.sleep(0.05)
                # Allow re-using previously skipped workers in the next round
                attempted_ids.clear()
                continue

            attempted_ids.add(worker.id)
            try:
                response = worker.process(request)
                # If the worker bubbled up an error in the response, treat it
                # like a transport failure and retry.
                if not response.success and attempt < self.max_retries:
                    last_error = response.error or "worker reported failure"
                    self._bump("retries")
                    continue
                response.queue_wait = max(0.0, submitted - request.submitted_at)
                response.strategy = self.lb.name
                response.attempts = attempt
                self._bump("completed" if response.success else "failed")
                return response
            except (WorkerDown, WorkerOverloaded) as e:
                last_error = str(e)
                self._bump("retries")
                log.debug("retry %d for request %d (%s)", attempt, request.id, e)
                continue
            except Exception as e:
                last_error = f"{type(e).__name__}: {e}"
                self._bump("retries")
                continue

        # All retries exhausted
        self._bump("failed")
        return Response(
            id=request.id,
            result="",
            latency=time.time() - request.submitted_at,
            worker_id=-1,
            success=False,
            error=last_error or "exhausted retries",
            attempts=self.max_retries,
            strategy=self.lb.name,
        )

    # ------------------------------------------------------------------
    # Worker selection (with skip-list for retries)
    # ------------------------------------------------------------------
    def _pick_worker(self, exclude: set):
        # Save original worker list and temporarily filter it on the LB
        # to avoid retrying on the same worker that just failed.
        with self.lb._lock:
            saved = self.lb.workers
            try:
                self.lb.workers = [w for w in saved if w.id not in exclude]
                if not self.lb.workers:
                    return None
            finally:
                workers_for_select = self.lb.workers
        # Release the lock before calling select() because most balancer
        # implementations grab the lock themselves.
        worker = self.lb.select()
        # Restore original worker list
        with self.lb._lock:
            self.lb.workers = saved
        return worker
