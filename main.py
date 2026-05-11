"""Entry point for the in-process load test."""

from __future__ import annotations

import argparse
import os
import sys

# Make `python main.py` work without setting PYTHONPATH
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from client.load_generator import run_load_test
from common.config import CONFIG
from common.logger import get_logger
from fault_tolerance.health_monitor import HealthMonitor
from lb.load_balancer import make_balancer
from master.scheduler import Scheduler
from metrics.collector import MetricsCollector
from workers.gpu_worker import GPUWorker

log = get_logger("main")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Distributed LLM system - in-process demo")
    p.add_argument("--users", type=int, default=CONFIG.NUM_USERS,
                   help="Number of simulated concurrent users")
    p.add_argument("--workers", type=int, default=CONFIG.NUM_WORKERS,
                   help="Number of GPU workers")
    p.add_argument("--capacity", type=int, default=CONFIG.WORKER_CAPACITY,
                   help="Max in-flight requests per worker")
    p.add_argument("--strategy", default=CONFIG.DEFAULT_STRATEGY,
                   choices=["round_robin", "least_connections", "load_aware"])
    p.add_argument("--ramp", type=float, default=CONFIG.USER_RAMP_UP_S,
                   help="Spread user starts over this many seconds")
    p.add_argument("--pool", type=int, default=0,
                   help="Thread pool size (0 = min(users, 256))")
    p.add_argument("--results", default=os.path.join(CONFIG.RESULTS_DIR, "in_process.json"))
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    # 1. Build GPU workers (the cluster)
    workers = [GPUWorker(i, capacity=args.capacity) for i in range(args.workers)]

    # 2. Pick the load balancer strategy
    lb = make_balancer(args.strategy, workers)

    # 3. Wire up the master scheduler
    scheduler = Scheduler(lb)

    # 4. Start a background health monitor
    monitor = HealthMonitor(workers)
    monitor.start()

    # 5. Run the load test
    log.info("Starting in-process load test "
             "(workers=%d, capacity=%d, users=%d, strategy=%s)",
             args.workers, args.capacity, args.users, args.strategy)
    coll = MetricsCollector()
    pool_size = args.pool or min(args.users, 256)
    coll = run_load_test(
        scheduler,
        num_users=args.users,
        ramp_up_s=args.ramp,
        max_workers=pool_size,
        collector=coll,
    )

    # 6. Tear down + report
    monitor.stop()
    coll.print_summary(workers=workers,
                       title=f"In-process: {args.users} users, "
                             f"{args.workers} workers, strategy={args.strategy}")
    coll.save_json(args.results, workers=workers)
    log.info("Saved metrics to %s", args.results)
    log.info("Scheduler stats: %s", scheduler.stats())


if __name__ == "__main__":
    main()
