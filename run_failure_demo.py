"""Demo: kill workers mid-test and verify lossless reassignment."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from client.load_generator import run_load_test
from common.config import CONFIG
from common.logger import get_logger
from fault_tolerance.health_monitor import HealthMonitor
from lb.load_balancer import make_balancer
from master.scheduler import Scheduler
from metrics.collector import MetricsCollector
from workers.gpu_worker import GPUWorker

log = get_logger("failure_demo")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--strategy", default="load_aware")
    parser.add_argument("--kill-after", type=float, default=0.2,
                        help="Seconds into the test before killing workers")
    parser.add_argument("--kill-count", type=int, default=1,
                        help="Number of workers to kill")
    parser.add_argument("--revive-after", type=float, default=1.0,
                        help="Seconds into the test before reviving workers")
    args = parser.parse_args(argv)

    workers = [GPUWorker(i) for i in range(args.workers)]
    lb = make_balancer(args.strategy, workers)
    sched = Scheduler(lb)

    monitor = HealthMonitor(workers, interval=0.5, heartbeat_timeout=2.0)
    monitor.start()

    coll = MetricsCollector()

    # Schedule the failure & recovery
    def kill_some():
        time.sleep(args.kill_after)
        for w in workers[:args.kill_count]:
            w.kill()
        log.warning("[demo] killed workers %s",
                    [w.id for w in workers[:args.kill_count]])

    def revive_some():
        time.sleep(args.revive_after)
        for w in workers[:args.kill_count]:
            w.revive()
        log.warning("[demo] revived workers %s",
                    [w.id for w in workers[:args.kill_count]])

    threading.Thread(target=kill_some, daemon=True).start()
    threading.Thread(target=revive_some, daemon=True).start()

    coll = run_load_test(sched, num_users=args.users, max_workers=128, collector=coll)
    monitor.stop()
    coll.print_summary(workers=workers,
                       title=f"Failure demo: kill={args.kill_count} of {args.workers}")
    out = os.path.join(CONFIG.RESULTS_DIR, "failure_demo.json")
    coll.save_json(out, workers=workers)
    log.info("Saved metrics to %s", out)
    log.info("Scheduler stats: %s", sched.stats())


if __name__ == "__main__":
    main()
