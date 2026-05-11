"""Threaded load generator for the in-process simulation mode."""

from __future__ import annotations

import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional

from client.queries import QUERY_POOL
from common.config import CONFIG
from common.logger import get_logger
from common.models import Request, Response
from metrics.collector import MetricsCollector

log = get_logger("client")


def simulate_user(scheduler, user_id: int) -> Response:
    """Simulate a single user submitting one query."""
    query = random.choice(QUERY_POOL)
    request = Request(id=user_id, query=query, user_id=user_id)
    response = scheduler.handle_request(request)
    if isinstance(response, dict):
        response = Response.from_dict(response)
    return response


def run_load_test(scheduler,
                  num_users: int = 1000,
                  ramp_up_s: float = 0.0,
                  max_workers: Optional[int] = None,
                  collector: Optional[MetricsCollector] = None,
                  progress_every: int = 100) -> MetricsCollector:
    """
    Submit `num_users` concurrent requests against the scheduler.

    Returns the metrics collector for further inspection.
    """
    log.info("[Client] Starting load test: %d users, ramp_up=%.2fs, strategy=%s",
             num_users, ramp_up_s, scheduler.lb.name)

    coll = collector or MetricsCollector()
    coll.start()
    pool_size = max_workers or min(num_users, 256)

    completed = {"n": 0}
    progress_lock = threading.Lock()

    def task(uid: int) -> Response:
        if ramp_up_s > 0:
            time.sleep(ramp_up_s * (uid / max(num_users, 1)))
        resp = simulate_user(scheduler, uid)
        coll.record(resp)
        with progress_lock:
            completed["n"] += 1
            if progress_every and completed["n"] % progress_every == 0:
                log.info("[Client]   %d / %d done", completed["n"], num_users)
        return resp

    with ThreadPoolExecutor(max_workers=pool_size, thread_name_prefix="user") as ex:
        futures = [ex.submit(task, i) for i in range(num_users)]
        for _ in as_completed(futures):
            pass

    coll.stop()
    log.info("[Client] Load test finished")
    return coll
