"""Sweep user count from 100 to 1000 and record throughput / latency."""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from client.load_generator import run_load_test
from common.config import CONFIG
from common.logger import get_logger
from fault_tolerance.health_monitor import HealthMonitor
from lb.load_balancer import make_balancer
from master.scheduler import Scheduler
from workers.gpu_worker import GPUWorker

log = get_logger("scaling")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--strategy", default="load_aware")
    parser.add_argument("--steps", nargs="+", type=int,
                        default=[100, 250, 500, 750, 1000])
    parser.add_argument("--out", default=os.path.join(CONFIG.RESULTS_DIR, "scaling.csv"))
    args = parser.parse_args(argv)

    workers = [GPUWorker(i) for i in range(args.workers)]
    lb = make_balancer(args.strategy, workers)
    sched = Scheduler(lb)
    HealthMonitor(workers).start()

    rows = []
    for n in args.steps:
        log.info("Running step: %d users", n)
        coll = run_load_test(sched, num_users=n, max_workers=min(n, 256))
        s = coll.summary(workers=workers)
        rows.append({
            "users": n,
            "elapsed_s": round(s["elapsed_s"], 3),
            "throughput_rps": round(s["throughput_rps"], 2),
            "success_rate": round(s["success_rate"], 4),
            "avg_ms": s["latency"]["avg_ms"],
            "p95_ms": s["latency"]["p95_ms"],
            "p99_ms": s["latency"]["p99_ms"],
            "max_ms": s["latency"]["max_ms"],
            "max_gpu_util": s.get("max_gpu_utilization", 0.0),
        })

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    log.info("Saved %d rows to %s", len(rows), args.out)

    print()
    print(f"{'users':>6} | {'rps':>8} | {'avg_ms':>8} | {'p95_ms':>8} | {'p99_ms':>8} | {'success':>8}")
    print("-" * 60)
    for r in rows:
        print(f"{r['users']:>6} | {r['throughput_rps']:>8.2f} | {r['avg_ms']:>8.1f} | "
              f"{r['p95_ms']:>8.1f} | {r['p99_ms']:>8.1f} | {r['success_rate']*100:>7.2f}%")


if __name__ == "__main__":
    main()
