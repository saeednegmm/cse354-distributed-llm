"""FastAPI scheduler server."""

from __future__ import annotations

import argparse
import sys
from typing import List

from common.config import CONFIG
from common.logger import get_logger
from common.models import Request
from fault_tolerance.health_monitor import HealthMonitor
from lb.load_balancer import make_balancer
from master.scheduler import Scheduler
from server.worker_client import WorkerHTTPClient

log = get_logger("scheduler_server")


def build_app(worker_urls: List[str], strategy: str):
    try:
        from fastapi import FastAPI
        from pydantic import BaseModel
    except ImportError as e:
        raise RuntimeError(
            "FastAPI is required: pip install fastapi uvicorn"
        ) from e

    workers = [WorkerHTTPClient(i, url) for i, url in enumerate(worker_urls)]
    for w in workers:
        w.heartbeat()  # eager probe

    balancer = make_balancer(strategy, workers)
    scheduler = Scheduler(balancer)
    health = HealthMonitor(workers, heartbeat_timeout=4.0)

    app = FastAPI(title="LLM Scheduler")

    class QueryIn(BaseModel):
        id: int = 0
        query: str
        user_id: int = 0

    @app.on_event("startup")
    def _on_startup():
        # poll workers every interval - HTTP health check refreshes the flag
        def poll():
            for w in workers:
                w.heartbeat()
            health.check_now()
        # We re-use HealthMonitor but with a custom periodic that also calls
        # heartbeat() on each remote client.
        import threading

        def loop():
            import time
            while True:
                poll()
                time.sleep(CONFIG.HEALTH_CHECK_INTERVAL_S)

        t = threading.Thread(target=loop, name="remote-health", daemon=True)
        t.start()

    @app.get("/health")
    def health_endpoint():
        return {
            "strategy": balancer.name,
            "workers": [w.status().to_dict() for w in workers],
        }

    @app.get("/stats")
    def stats_endpoint():
        return scheduler.stats()

    @app.post("/query")
    def query_endpoint(q: QueryIn):
        req = Request(id=q.id, query=q.query, user_id=q.user_id)
        resp = scheduler.handle_request(req)
        return resp.to_dict()

    return app


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", nargs="+", required=True,
                        help="Worker URLs (e.g. http://127.0.0.1:8100)")
    parser.add_argument("--strategy", default=CONFIG.DEFAULT_STRATEGY,
                        choices=["round_robin", "least_connections", "load_aware"])
    parser.add_argument("--host", default=CONFIG.SCHEDULER_HOST)
    parser.add_argument("--port", type=int, default=CONFIG.SCHEDULER_PORT)
    args = parser.parse_args(argv)

    try:
        import uvicorn
    except ImportError as e:
        print("uvicorn is required: pip install uvicorn", file=sys.stderr)
        raise SystemExit(2) from e

    app = build_app(args.workers, args.strategy)
    log.info("Scheduler on http://%s:%d, strategy=%s, workers=%s",
             args.host, args.port, args.strategy, args.workers)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
