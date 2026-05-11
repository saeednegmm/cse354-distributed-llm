"""HTTP client that mimics a local GPUWorker for the scheduler."""

from __future__ import annotations

import threading
import time
from typing import Optional

from common.config import CONFIG
from common.logger import get_logger
from common.models import Request, Response, WorkerStatus
from workers.gpu_worker import WorkerDown, WorkerOverloaded

log = get_logger("worker_client")


class WorkerHTTPClient:
    """Looks like a GPUWorker to the rest of the system."""

    def __init__(self, worker_id: int, base_url: str, timeout: float = None):
        try:
            import requests  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                "requests is required: pip install requests"
            ) from e
        self.id = worker_id
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout or CONFIG.REQUEST_TIMEOUT_S
        self._lock = threading.Lock()
        # Cached stats refreshed on health checks
        self.healthy = True
        self.active_requests = 0
        self.total_processed = 0
        self.avg_latency_ms = 100.0
        self.gpu_utilization = 0.0
        self.last_heartbeat = time.time()

    def _refresh_status(self, payload: dict):
        with self._lock:
            self.healthy = bool(payload.get("healthy", True))
            self.active_requests = int(payload.get("active_requests", 0))
            self.total_processed = int(payload.get("total_processed", 0))
            self.avg_latency_ms = float(payload.get("avg_latency_ms", self.avg_latency_ms))
            self.gpu_utilization = float(payload.get("gpu_utilization", 0.0))
            self.last_heartbeat = time.time()

    def status(self) -> WorkerStatus:
        return WorkerStatus(
            worker_id=self.id,
            healthy=self.healthy,
            active_requests=self.active_requests,
            total_processed=self.total_processed,
            avg_latency_ms=self.avg_latency_ms,
            gpu_utilization=self.gpu_utilization,
        )

    def heartbeat(self) -> bool:
        import requests
        try:
            r = requests.get(f"{self.base_url}/health", timeout=2.0)
            if r.status_code == 200:
                self._refresh_status(r.json())
                return True
        except Exception as e:
            log.debug("heartbeat failed for worker %d: %s", self.id, e)
        with self._lock:
            self.healthy = False
        return False

    def kill(self):
        import requests
        try:
            requests.post(f"{self.base_url}/admin/kill", timeout=2.0)
        finally:
            with self._lock:
                self.healthy = False

    def revive(self):
        import requests
        try:
            requests.post(f"{self.base_url}/admin/revive", timeout=2.0)
        finally:
            with self._lock:
                self.healthy = True

    def process(self, request: Request) -> Response:
        import requests
        if isinstance(request, dict):
            request = Request.from_dict(request)
        try:
            r = requests.post(
                f"{self.base_url}/process",
                json=request.to_dict(),
                timeout=self.timeout,
            )
        except requests.exceptions.RequestException as e:
            with self._lock:
                self.healthy = False
            raise WorkerDown(f"network failure to worker {self.id}: {e}") from e

        if r.status_code == 503:
            # downstream signalled overload / down
            detail = (r.json() or {}).get("detail", "503")
            if "down" in detail:
                raise WorkerDown(f"worker {self.id}: {detail}")
            raise WorkerOverloaded(f"worker {self.id}: {detail}")
        r.raise_for_status()

        data = r.json()
        # Refresh cached load info from the response indirectly: bump the
        # active_requests downward (we just got a result).
        with self._lock:
            self.total_processed = int(data.get("worker_total_processed", self.total_processed + 1))
            self.last_heartbeat = time.time()
        return Response.from_dict(data)
