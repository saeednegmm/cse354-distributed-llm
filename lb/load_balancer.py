"""Three load balancing strategies: RoundRobin, LeastConnections, LoadAware."""

from __future__ import annotations

import random
import threading
from abc import ABC, abstractmethod
from typing import List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from workers.gpu_worker import GPUWorker


def _load_of(w):
    """`queued_requests` if exposed (real worker) else `active_requests`."""
    return getattr(w, "queued_requests", w.active_requests)


class LoadBalancer(ABC):
    """Abstract base class for load balancing strategies."""

    name = "abstract"

    def __init__(self, workers):
        self.workers = list(workers)
        self._lock = threading.Lock()

    def healthy_workers(self):
        return [w for w in self.workers if getattr(w, "healthy", True)]

    def add_worker(self, worker):
        with self._lock:
            self.workers.append(worker)

    def remove_worker(self, worker_id):
        with self._lock:
            self.workers = [w for w in self.workers if w.id != worker_id]

    @abstractmethod
    def select(self):
        """Return the worker that should serve the next request."""

    def dispatch(self, request):
        return self.select()


class RoundRobinBalancer(LoadBalancer):
    """Cyclic rotation across healthy workers."""

    name = "round_robin"

    def __init__(self, workers):
        super().__init__(workers)
        self._index = 0

    def select(self):
        with self._lock:
            healthy = [w for w in self.workers if getattr(w, "healthy", True)]
            if not healthy:
                return None
            worker = healthy[self._index % len(healthy)]
            self._index = (self._index + 1) % len(healthy)
            return worker


class LeastConnectionsBalancer(LoadBalancer):
    """Pick the worker with the fewest active in-flight requests."""

    name = "least_connections"

    def select(self):
        with self._lock:
            healthy = [w for w in self.workers if getattr(w, "healthy", True)]
            if not healthy:
                return None
            min_load = min(_load_of(w) for w in healthy)
            candidates = [w for w in healthy if _load_of(w) == min_load]
            return random.choice(candidates)


class LoadAwareBalancer(LoadBalancer):
    """Weighted score: active load + recent latency + GPU utilisation.

    Worker with the *lowest* score wins.
    """

    name = "load_aware"

    def __init__(self, workers, w_load=0.5, w_latency=0.3, w_gpu=0.2):
        super().__init__(workers)
        self.w_load = w_load
        self.w_latency = w_latency
        self.w_gpu = w_gpu

    def _score(self, worker, max_load, max_latency):
        load = (_load_of(worker) / max_load) if max_load else 0.0
        latency = (worker.avg_latency_ms / max_latency) if max_latency else 0.0
        gpu = float(getattr(worker, "gpu_utilization", 0.0))
        return self.w_load * load + self.w_latency * latency + self.w_gpu * gpu

    def select(self):
        with self._lock:
            healthy = [w for w in self.workers if getattr(w, "healthy", True)]
            if not healthy:
                return None
            max_load = max((_load_of(w) for w in healthy), default=1) or 1
            max_latency = max((w.avg_latency_ms for w in healthy), default=1.0) or 1.0
            best = min(healthy, key=lambda w: self._score(w, max_load, max_latency))
            return best


_REGISTRY = {
    "round_robin": RoundRobinBalancer,
    "least_connections": LeastConnectionsBalancer,
    "load_aware": LoadAwareBalancer,
}


def make_balancer(strategy, workers):
    """Look up a strategy by short name."""
    key = strategy.lower().strip()
    if key not in _REGISTRY:
        raise ValueError(
            "Unknown load balancing strategy '" + str(strategy) + "'. "
            "Choose one of: " + ", ".join(sorted(_REGISTRY)) + "."
        )
    return _REGISTRY[key](workers)
