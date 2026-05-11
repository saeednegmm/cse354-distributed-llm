from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.models import Response
from metrics.collector import MetricsCollector


class TestMetricsCollector(unittest.TestCase):
    def test_summary(self):
        c = MetricsCollector()
        c.start()
        for i in range(10):
            c.record(Response(
                id=i, result="ok", latency=0.05 + i * 0.01,
                worker_id=i % 3, success=(i % 7) != 0,
                strategy="round_robin",
            ))
        c.stop()
        s = c.summary()
        self.assertEqual(s["total_requests"], 10)
        self.assertGreater(s["successful"], 0)
        self.assertGreaterEqual(s["latency"]["p95_ms"],
                                s["latency"]["p50_ms"])


if __name__ == "__main__":
    unittest.main()
