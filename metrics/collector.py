"""Metrics collector: latency, throughput, GPU utilisation, retries."""

from __future__ import annotations

import json
import os
import statistics
import threading
import time
from typing import Dict, List, Optional

from common.config import CONFIG
from common.models import Response


class MetricsCollector:
    def __init__(self):
        self._lock = threading.Lock()
        self.responses: List[Response] = []
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self):
        with self._lock:
            self.start_time = time.time()
            self.end_time = None
            self.responses.clear()

    def stop(self):
        with self._lock:
            self.end_time = time.time()

    def record(self, response: Response):
        with self._lock:
            self.responses.append(response)

    # ------------------------------------------------------------------
    # Computation
    # ------------------------------------------------------------------
    def summary(self, workers=None) -> Dict:
        with self._lock:
            responses = list(self.responses)
            t0 = self.start_time or (responses[0].latency if responses else time.time())
            t1 = self.end_time or time.time()

        if not responses:
            return {"error": "no responses recorded"}

        durations = [r.latency for r in responses]
        successes = [r for r in responses if r.success]
        failures = [r for r in responses if not r.success]
        attempts = [r.attempts for r in responses]
        elapsed = max(t1 - t0, 1e-9)

        per_worker: Dict[int, int] = {}
        for r in responses:
            per_worker[r.worker_id] = per_worker.get(r.worker_id, 0) + 1

        per_strategy: Dict[str, int] = {}
        for r in responses:
            key = r.strategy or "unknown"
            per_strategy[key] = per_strategy.get(key, 0) + 1

        out = {
            "total_requests": len(responses),
            "successful": len(successes),
            "failed": len(failures),
            "success_rate": len(successes) / len(responses),
            "elapsed_s": elapsed,
            "throughput_rps": len(successes) / elapsed,
            "latency": {
                "avg_ms": _ms(_safe_mean(durations)),
                "p50_ms": _ms(_quantile(durations, 0.50)),
                "p95_ms": _ms(_quantile(durations, 0.95)),
                "p99_ms": _ms(_quantile(durations, 0.99)),
                "max_ms": _ms(max(durations)) if durations else 0.0,
                "min_ms": _ms(min(durations)) if durations else 0.0,
            },
            "retries": {
                "total_extra_attempts": sum(a - 1 for a in attempts),
                "max_attempts": max(attempts) if attempts else 1,
            },
            "load_distribution": per_worker,
            "strategies_seen": per_strategy,
        }

        if workers is not None:
            out["workers"] = []
            for w in workers:
                s = w.status()
                out["workers"].append({
                    "id": s.worker_id,
                    "healthy": s.healthy,
                    "active_requests": s.active_requests,
                    "total_processed": s.total_processed,
                    "avg_latency_ms": round(s.avg_latency_ms, 2),
                    "gpu_utilization": round(s.gpu_utilization, 3),
                })
            out["max_gpu_utilization"] = round(
                max((w["gpu_utilization"] for w in out["workers"]), default=0.0), 3
            )

        return out

    # ------------------------------------------------------------------
    # Pretty-print
    # ------------------------------------------------------------------
    def print_summary(self, workers=None, title: str = "Metrics") -> None:
        s = self.summary(workers=workers)
        print()
        print("=" * 78)
        print(f"  {title}")
        print("=" * 78)
        print(f"  Total requests   : {s['total_requests']}")
        print(f"  Successful       : {s['successful']} "
              f"({s['success_rate'] * 100:.2f}%)")
        print(f"  Failed           : {s['failed']}")
        print(f"  Elapsed          : {s['elapsed_s']:.2f}s")
        print(f"  Throughput       : {s['throughput_rps']:.2f} req/s")
        lat = s["latency"]
        print(f"  Latency (ms)     : avg={lat['avg_ms']:.1f}  "
              f"p50={lat['p50_ms']:.1f}  p95={lat['p95_ms']:.1f}  "
              f"p99={lat['p99_ms']:.1f}  max={lat['max_ms']:.1f}")
        print(f"  Retries          : extra_attempts={s['retries']['total_extra_attempts']}, "
              f"max_attempts={s['retries']['max_attempts']}")
        print(f"  Load distribution: {s['load_distribution']}")
        if "workers" in s:
            print(f"  Max GPU util     : {s['max_gpu_utilization']}")
            for w in s["workers"]:
                flag = "OK" if w["healthy"] else "DOWN"
                print(f"    worker {w['id']:>2}  [{flag}]  processed={w['total_processed']:>4}  "
                      f"avg_latency={w['avg_latency_ms']:>6.1f}ms  "
                      f"gpu_util={w['gpu_utilization']:.2f}")
        print("=" * 78)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save_json(self, path: str, workers=None) -> str:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        s = self.summary(workers=workers)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(s, f, indent=2)
        return path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_mean(xs):
    return statistics.fmean(xs) if xs else 0.0


def _quantile(xs, q):
    if not xs:
        return 0.0
    s = sorted(xs)
    k = (len(s) - 1) * q
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def _ms(seconds: float) -> float:
    return round(float(seconds) * 1000.0, 2)
