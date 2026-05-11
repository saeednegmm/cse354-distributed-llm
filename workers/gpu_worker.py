"""GPU worker node. Runs RAG + LLM inference, tracks load, supports kill/revive."""

from __future__ import annotations

import threading
import time

from common.config import CONFIG
from common.logger import get_logger
from common.models import Request, Response, WorkerStatus
from llm.inference import run_llm
from rag.retriever import retrieve_context

log = get_logger("worker")


class WorkerOverloaded(RuntimeError):
    """Raised when a worker rejects a request because its queue is full."""


class WorkerDown(RuntimeError):
    """Raised when a downed worker is asked to process a request."""


class GPUWorker:
    """Simulated GPU worker that runs RAG + LLM inference."""

    def __init__(self, worker_id, capacity=None, queue_limit=None, engine=None):
        self.id = worker_id
        self.capacity = capacity or CONFIG.WORKER_CAPACITY
        self.queue_limit = queue_limit or self.capacity * 8
        self.engine = engine

        self.healthy = True
        self.active_requests = 0
        self.queued_requests = 0
        self.total_processed = 0
        self.total_failed = 0
        self.avg_latency_ms = 100.0
        self.gpu_utilization = 0.0
        self.last_heartbeat = time.time()

        self._slots = threading.Semaphore(self.capacity)
        self._lock = threading.Lock()

    def status(self):
        with self._lock:
            return WorkerStatus(
                worker_id=self.id,
                healthy=self.healthy,
                active_requests=self.active_requests,
                total_processed=self.total_processed,
                avg_latency_ms=self.avg_latency_ms,
                gpu_utilization=self.gpu_utilization,
            )

    def heartbeat(self):
        with self._lock:
            self.last_heartbeat = time.time()
            return self.last_heartbeat

    def kill(self):
        with self._lock:
            self.healthy = False
        log.warning("[Worker %d] simulated failure", self.id)

    def revive(self):
        with self._lock:
            self.healthy = True
            self.last_heartbeat = time.time()
        log.warning("[Worker %d] revived", self.id)

    def _admit(self):
        with self._lock:
            if not self.healthy:
                raise WorkerDown("Worker " + str(self.id) + " is down")
            if self.queued_requests >= self.queue_limit:
                raise WorkerOverloaded(
                    "Worker " + str(self.id) + " queue full")
            self.queued_requests += 1

    def _begin_execution(self):
        with self._lock:
            self.active_requests += 1
            self.gpu_utilization = min(1.0, self.active_requests / max(self.capacity, 1))

    def _finish(self, latency_s, ok):
        with self._lock:
            self.active_requests = max(0, self.active_requests - 1)
            self.queued_requests = max(0, self.queued_requests - 1)
            self.gpu_utilization = min(1.0, self.active_requests / max(self.capacity, 1))
            if ok:
                self.total_processed += 1
                ms = latency_s * 1000.0
                alpha = 0.2
                self.avg_latency_ms = alpha * ms + (1 - alpha) * self.avg_latency_ms
            else:
                self.total_failed += 1
            self.last_heartbeat = time.time()

    def process(self, request):
        if isinstance(request, dict):
            request = Request.from_dict(request)

        admitted = time.time()
        self._admit()

        try:
            self._slots.acquire()
        except Exception:
            with self._lock:
                self.queued_requests = max(0, self.queued_requests - 1)
            raise

        wait = time.time() - admitted

        if not self.healthy:
            self._slots.release()
            with self._lock:
                self.queued_requests = max(0, self.queued_requests - 1)
            raise WorkerDown("Worker " + str(self.id) + " went down while queued")

        self._begin_execution()
        start_exec = time.time()
        try:
            t_rag_start = time.time()
            context = retrieve_context(request.query)
            t_rag = time.time() - t_rag_start

            t_llm_start = time.time()
            if self.engine is not None:
                result = self.engine.generate(request.query, context)
            else:
                result = run_llm(request.query, context)
            t_llm = time.time() - t_llm_start

            latency = time.time() - start_exec + wait
            self._finish(latency, ok=True)
            return Response(
                id=request.id,
                result=result,
                latency=latency,
                worker_id=self.id,
                queue_wait=wait,
                inference_time=t_llm,
                retrieval_time=t_rag,
                context=context,
                success=True,
            )
        except Exception as e:
            latency = time.time() - start_exec + wait
            self._finish(latency, ok=False)
            return Response(
                id=request.id,
                result="",
                latency=latency,
                worker_id=self.id,
                queue_wait=wait,
                success=False,
                error=type(e).__name__ + ": " + str(e),
            )
        finally:
            self._slots.release()
