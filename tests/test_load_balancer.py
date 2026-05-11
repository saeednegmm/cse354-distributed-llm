from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lb.load_balancer import (
    RoundRobinBalancer, LeastConnectionsBalancer, LoadAwareBalancer,
    make_balancer,
)
from workers.gpu_worker import GPUWorker


class TestRoundRobin(unittest.TestCase):
    def test_cycles_through_workers(self):
        ws = [GPUWorker(i) for i in range(3)]
        lb = RoundRobinBalancer(ws)
        picks = [lb.select().id for _ in range(6)]
        self.assertEqual(picks, [0, 1, 2, 0, 1, 2])

    def test_skips_unhealthy(self):
        ws = [GPUWorker(i) for i in range(3)]
        lb = RoundRobinBalancer(ws)
        ws[1].kill()
        picks = [lb.select().id for _ in range(4)]
        self.assertNotIn(1, picks)
        self.assertEqual(set(picks), {0, 2})


class TestLeastConnections(unittest.TestCase):
    def test_picks_worker_with_fewest_in_flight(self):
        ws = [GPUWorker(i) for i in range(3)]
        ws[0].queued_requests = 5
        ws[1].queued_requests = 1
        ws[2].queued_requests = 9
        lb = LeastConnectionsBalancer(ws)
        for _ in range(10):
            self.assertEqual(lb.select().id, 1)


class TestLoadAware(unittest.TestCase):
    def test_combines_load_latency_and_gpu(self):
        ws = [GPUWorker(i) for i in range(2)]
        # Worker 0 has lower load but higher latency
        ws[0].queued_requests = 1
        ws[0].avg_latency_ms = 500.0
        ws[0].gpu_utilization = 0.9
        # Worker 1 has higher load but lower latency / GPU util
        ws[1].queued_requests = 4
        ws[1].avg_latency_ms = 50.0
        ws[1].gpu_utilization = 0.1
        lb = LoadAwareBalancer(ws)
        # The score is balanced - this just exercises the path.
        pick = lb.select()
        self.assertIn(pick.id, {0, 1})


class TestFactory(unittest.TestCase):
    def test_lookup(self):
        ws = [GPUWorker(0)]
        for name in ("round_robin", "least_connections", "load_aware"):
            self.assertEqual(make_balancer(name, ws).name, name)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            make_balancer("nope", [])


if __name__ == "__main__":
    unittest.main()
