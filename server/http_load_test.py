"""HTTP-based load test driver for the distributed mode."""

from __future__ import annotations

import argparse
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List

from common.config import CONFIG
from common.logger import get_logger
from common.models import Response
from metrics.collector import MetricsCollector
from client.queries import QUERY_POOL

log = get_logger("http_load_test")


def one_request(url: str, uid: int, timeout: float) -> Response:
    import requests
    payload = {"id": uid, "query": random.choice(QUERY_POOL), "user_id": uid}
    t0 = time.time()
    try:
        r = requests.post(url, json=payload, timeout=timeout)
        if r.status_code == 200:
            return Response.from_dict(r.json())
        return Response(
            id=uid, result="", latency=time.time() - t0,
            success=False, error=f"HTTP {r.status_code}: {r.text[:200]}",
        )
    except Exception as e:
        return Response(
            id=uid, result="", latency=time.time() - t0,
            success=False, error=f"{type(e).__name__}: {e}",
        )


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=f"http://{CONFIG.SCHEDULER_HOST}:{CONFIG.SCHEDULER_PORT}/query")
    parser.add_argument("--users", type=int, default=100)
    parser.add_argument("--ramp", type=float, default=0.0)
    parser.add_argument("--pool", type=int, default=0,
                        help="Thread pool size (0 = min(users, 256))")
    parser.add_argument("--out", default="results/http_load.json")
    args = parser.parse_args(argv)

    pool = args.pool or min(args.users, 256)
    coll = MetricsCollector()
    coll.start()

    log.info("HTTP load test: %s users, target=%s, pool=%d",
             args.users, args.url, pool)

    completed = {"n": 0}
    progress_lock = threading.Lock()

    def task(i):
        if args.ramp > 0:
            time.sleep(args.ramp * (i / max(args.users, 1)))
        resp = one_request(args.url, i, CONFIG.REQUEST_TIMEOUT_S)
        coll.record(resp)
        with progress_lock:
            completed["n"] += 1
            if completed["n"] % max(args.users // 10, 1) == 0:
                log.info("  progress: %d / %d", completed["n"], args.users)
        return resp

    with ThreadPoolExecutor(max_workers=pool) as ex:
        futures = [ex.submit(task, i) for i in range(args.users)]
        for _ in as_completed(futures):
            pass

    coll.stop()
    coll.print_summary(title=f"HTTP load test ({args.users} users)")
    coll.save_json(args.out)
    log.info("Saved metrics to %s", args.out)


if __name__ == "__main__":
    main()
