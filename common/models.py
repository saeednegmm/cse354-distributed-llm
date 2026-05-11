"""Request and Response dataclasses passed between components."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional
import time
import uuid


# ---------------------------------------------------------------------------
# Request / Response
# ---------------------------------------------------------------------------

@dataclass
class Request:
    """A single user request entering the system."""
    id: int
    query: str
    user_id: int = 0
    submitted_at: float = field(default_factory=time.time)
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Request":
        return cls(
            id=int(data["id"]),
            query=str(data["query"]),
            user_id=int(data.get("user_id", 0)),
            submitted_at=float(data.get("submitted_at", time.time())),
            trace_id=str(data.get("trace_id", uuid.uuid4().hex[:8])),
        )


@dataclass
class Response:
    """A response produced by a GPU worker."""
    id: int
    result: str
    latency: float
    worker_id: int = -1
    queue_wait: float = 0.0
    inference_time: float = 0.0
    retrieval_time: float = 0.0
    context: str = ""
    strategy: str = ""
    success: bool = True
    error: str = ""
    attempts: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Response":
        return cls(
            id=int(data["id"]),
            result=str(data.get("result", "")),
            latency=float(data.get("latency", 0.0)),
            worker_id=int(data.get("worker_id", -1)),
            queue_wait=float(data.get("queue_wait", 0.0)),
            inference_time=float(data.get("inference_time", 0.0)),
            retrieval_time=float(data.get("retrieval_time", 0.0)),
            context=str(data.get("context", "")),
            strategy=str(data.get("strategy", "")),
            success=bool(data.get("success", True)),
            error=str(data.get("error", "")),
            attempts=int(data.get("attempts", 1)),
        )


# ---------------------------------------------------------------------------
# Worker status snapshot
# ---------------------------------------------------------------------------

@dataclass
class WorkerStatus:
    """Snapshot of a worker's load used by the load-aware balancer."""
    worker_id: int
    healthy: bool
    active_requests: int
    total_processed: int
    avg_latency_ms: float
    gpu_utilization: float  # 0..1 (simulated when no GPU is present)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
