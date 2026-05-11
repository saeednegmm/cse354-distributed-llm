"""FastAPI worker server. Exposes a single GPUWorker over HTTP."""

from __future__ import annotations

import argparse
import sys

from common.config import CONFIG
from common.logger import get_logger
from common.models import Request
from workers.gpu_worker import GPUWorker, WorkerDown, WorkerOverloaded

log = get_logger("worker_server")


def build_app(worker: GPUWorker):
    try:
        from fastapi import FastAPI, HTTPException
        from pydantic import BaseModel
    except ImportError as e:
        raise RuntimeError(
            "FastAPI is required for the distributed mode. "
            "Install with `pip install fastapi uvicorn`."
        ) from e

    app = FastAPI(title=f"GPUWorker-{worker.id}")

    class RequestIn(BaseModel):
        id: int
        query: str
        user_id: int = 0
        submitted_at: float = 0.0
        trace_id: str = ""

    @app.get("/health")
    def health():
        s = worker.status()
        worker.heartbeat()
        return s.to_dict()

    @app.post("/process")
    def process(req: RequestIn):
        try:
            request = Request(
                id=req.id, query=req.query, user_id=req.user_id,
                submitted_at=req.submitted_at, trace_id=req.trace_id,
            )
            response = worker.process(request)
            return response.to_dict()
        except WorkerDown:
            raise HTTPException(status_code=503, detail="worker is down")
        except WorkerOverloaded:
            raise HTTPException(status_code=503, detail="worker overloaded")

    @app.post("/admin/kill")
    def admin_kill():
        worker.kill()
        return {"ok": True, "healthy": worker.healthy}

    @app.post("/admin/revive")
    def admin_revive():
        worker.revive()
        return {"ok": True, "healthy": worker.healthy}

    return app


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", type=int, default=0, help="logical worker id")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=CONFIG.WORKER_BASE_PORT)
    parser.add_argument("--capacity", type=int, default=CONFIG.WORKER_CAPACITY)
    args = parser.parse_args(argv)

    try:
        import uvicorn
    except ImportError as e:
        print("uvicorn is required: pip install uvicorn", file=sys.stderr)
        raise SystemExit(2) from e

    worker = GPUWorker(args.id, capacity=args.capacity)
    app = build_app(worker)
    log.info("Starting worker %d on http://%s:%d (capacity=%d)",
             args.id, args.host, args.port, args.capacity)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
