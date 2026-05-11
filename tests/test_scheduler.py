from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.models import Request
from lb.load_balancer import RoundRobinBalancer
from master.scheduler import Scheduler
from workers.gpu_worker import GPUWorker


class TestScheduler(unittest.TestCase):
    def setUp(self):
        self.workers = [GPUWorker(i) for i in range(3)]
        self.lb = RoundRobinBalancer(self.workers)
        self.sched = Scheduler(self.lb, max_retries=4)

    def test_handle_basic(self):
        resp = self.sched.handle_request(Request(id=1, query="hello"))
        self.assertTrue(resp.success)
        self.assertIn(resp.worker_id, [0, 1, 2])

    def test_reassign_on_failure(self):
        # Kill 2 of 3 workers - the scheduler must still complete the request
        self.workers[0].kill()
        self.workers[1].kill()
        resp = self.sched.handle_request(Request(id=42, query="hi"))
        self.assertTrue(resp.success)
        self.assertEqual(resp.worker_id, 2)

    def test_all_workers_down(self):
        for w in self.workers:
            w.kill()
        resp = self.sched.handle_request(Request(id=7, query="x"))
        self.assertFalse(resp.success)
        self.assertEqual(resp.worker_id, -1)


class TestSchedulerStats(unittest.TestCase):
    def test_counters_increment(self):
        ws = [GPUWorker(i) for i in range(2)]
        sched = Scheduler(RoundRobinBalancer(ws))
        for i in range(5):
            sched.handle_request(Request(id=i, query=f"q{i}"))
        s = sched.stats()
        self.assertEqual(s["received"], 5)
        self.assertEqual(s["completed"], 5)


if __name__ == "__main__":
    unittest.main()
