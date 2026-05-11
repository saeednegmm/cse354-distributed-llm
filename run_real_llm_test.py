"""Real-LLM load test (no simulation).

Loads a real causal language model via HuggingFace transformers and a real
RAG retriever (sentence-transformers + FAISS), then drives the same
distributed scheduler / load balancer / worker pipeline used by main.py.

Defaults are tuned for a CPU laptop: small model (distilgpt2), 12 users,
2 workers. Total runtime ~25s on a typical laptop CPU (most of it is the
one-time model load; cached after first run).

Usage:
    pip install -r requirements.txt
    python run_real_llm_test.py
    python run_real_llm_test.py --users 24 --workers 4 --max-tokens 64
"""

from __future__ import annotations

import argparse
import os
import sys
import time

# Force the real engines BEFORE importing the project modules so config
# picks them up.
os.environ.setdefault("USE_REAL_LLM", "true")
os.environ.setdefault("USE_REAL_RAG", "true")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from client.load_generator import run_load_test       # noqa: E402
from common.config import CONFIG                       # noqa: E402
from common.logger import get_logger                   # noqa: E402
from fault_tolerance.health_monitor import HealthMonitor  # noqa: E402
from lb.load_balancer import make_balancer             # noqa: E402
from llm.inference import get_engine                   # noqa: E402
from master.scheduler import Scheduler                 # noqa: E402
from metrics.collector import MetricsCollector        # noqa: E402
from rag.retriever import retrieve_context             # noqa: E402
from workers.gpu_worker import GPUWorker              # noqa: E402

log = get_logger("real_llm")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", type=int, default=12)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--strategy", default="least_connections")
    parser.add_argument("--model", default=os.environ.get(
        "LLM_MODEL_NAME", "distilgpt2"))
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--samples", type=int, default=2,
                        help="Number of generated answers to print")
    args = parser.parse_args(argv)

    os.environ["LLM_MODEL_NAME"] = args.model
    os.environ["LLM_MAX_NEW_TOKENS"] = str(args.max_tokens)

    print()
    print("=" * 78)
    print(f"  REAL-LLM LOAD TEST")
    print(f"  model={args.model}  max_new_tokens={args.max_tokens}")
    print(f"  users={args.users}  workers={args.workers}  "
          f"strategy={args.strategy}")
    print("=" * 78)
    print(flush=True)

    # 1. Eager-load the real model so the timing of the load test is
    #    measuring inference, not first-time download / load.
    print("Loading model (one-time; cached after first run)...", flush=True)
    t0 = time.time()
    engine = get_engine()
    print(f"Loaded engine={engine.name!r} in {time.time() - t0:.1f}s",
          flush=True)

    # 2. Print a couple of sample generations so the viewer SEES real
    #    LLM output, not just throughput numbers.
    if args.samples > 0:
        print()
        print("--- Sample real-LLM generations ---")
        sample_prompts = [
            ("What is a load balancer?", ""),
            ("Explain GPU inference.", ""),
            ("What does a scheduler do in a distributed system?", ""),
        ][:args.samples]
        for q, ctx in sample_prompts:
            t = time.time()
            ans = engine.generate(q, ctx)
            print(f"Q: {q}")
            print(f"A: {ans}")
            print(f"   ({time.time() - t:.2f}s)")
            print()
        sys.stdout.flush()

    # 3. Pre-warm the RAG retriever (FAISS index + embedding model) BEFORE
    #    the workers start serving. Otherwise the very first request blocks
    #    the worker for a few seconds while it lazily downloads / loads the
    #    embedding model, the heartbeat goes stale, and the health monitor
    #    flags the worker DOWN. Warming up here means real-LLM mode measures
    #    steady-state latency, not cold-start cost.
    print("Warming up RAG retriever (FAISS + embeddings)...", flush=True)
    t0 = time.time()
    _ = retrieve_context("warmup query for embedding model load")
    print(f"RAG warm in {time.time() - t0:.1f}s", flush=True)

    # 4. Build a normal scheduler/load-balancer/worker stack and run a
    #    small load test on real generations. Use a generous heartbeat
    #    timeout: real CPU inference can legitimately occupy a worker for
    #    ~1-3s per request, so 3s is too tight for real mode.
    workers = [GPUWorker(i) for i in range(args.workers)]
    for w in workers:
        w.heartbeat()
    lb = make_balancer(args.strategy, workers)
    sched = Scheduler(lb)

    monitor = HealthMonitor(workers,
                            interval=CONFIG.HEALTH_CHECK_INTERVAL_S,
                            heartbeat_timeout=30.0)
    monitor.start()
    coll = MetricsCollector()

    t_start = time.time()
    coll = run_load_test(sched,
                         num_users=args.users,
                         max_workers=max(args.workers * 2, 4),
                         collector=coll)
    elapsed = time.time() - t_start

    monitor.stop()
    coll.print_summary(workers=workers,
                       title=(f"Real LLM: {args.users} users / "
                              f"{args.workers} workers / {args.model}"))
    out = os.path.join(CONFIG.RESULTS_DIR, "real_llm.json")
    coll.save_json(out, workers=workers)
    log.info("Saved metrics to %s", out)
    log.info("Wall-clock load test elapsed: %.2fs", elapsed)
    log.info("Scheduler stats: %s", sched.stats())


if __name__ == "__main__":
    main()
