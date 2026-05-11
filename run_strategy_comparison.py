"""Run all three load balancing strategies head-to-head."""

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

log = get_logger("compare")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", type=int, default=500)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", default=os.path.join(CONFIG.RESULTS_DIR, "strategy_comparison.csv"))
    args = parser.parse_args(argv)

    rows = []
    for strategy in ("round_robin", "least_connections", "load_aware"):
        log.info("Strategy: %s", strategy)
        workers = [GPUWorker(i) for i in range(args.workers)]
        lb = make_balancer(strategy, workers)
        sched = Scheduler(lb)
        HealthMonitor(workers).start()
        coll = run_load_test(sched, num_users=args.users, max_workers=min(args.users, 256))
        s = coll.summary(workers=workers)
        rows.append({
            "strategy": strategy,
            "users": args.users,
            "throughput_rps": round(s["throughput_rps"], 2),
            "success_rate": round(s["success_rate"], 4),
            "avg_ms": s["latency"]["avg_ms"],
            "p95_ms": s["latency"]["p95_ms"],
            "p99_ms": s["latency"]["p99_ms"],
            "max_gpu_util": s.get("max_gpu_utilization", 0.0),
            "load_distribution": s["load_distribution"],
        })

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    log.info("Saved %s", args.out)

    print()
    print(f"{'strategy':>20} | {'rps':>8} | {'avg_ms':>8} | {'p95_ms':>8} | {'success':>8}")
    print("-" * 70)
    for r in rows:
        print(f"{r['strategy']:>20} | {r['throughput_rps']:>8.2f} | {r['avg_ms']:>8.1f} | "
              f"{r['p95_ms']:>8.1f} | {r['success_rate']*100:>7.2f}%")


if __name__ == "__main__":
    main()
