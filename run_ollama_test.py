"""Single-Ollama smoke test: scheduler -> N workers -> one Ollama server.

Usage:
    ollama pull llama3.2:1b
    python run_ollama_test.py
    python run_ollama_test.py --base-url http://VM_IP:11434 --users 24 --workers 4
"""

from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("USE_REAL_RAG", "true")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from client.load_generator import run_load_test           # noqa: E402
from common.config import CONFIG                          # noqa: E402
from common.logger import get_logger                      # noqa: E402
from fault_tolerance.health_monitor import HealthMonitor  # noqa: E402
from lb.load_balancer import make_balancer                # noqa: E402
from llm.ollama_engine import OllamaEngine                # noqa: E402
from master.scheduler import Scheduler                    # noqa: E402
from metrics.collector import MetricsCollector           # noqa: E402
from rag.retriever import retrieve_context                # noqa: E402
from workers.gpu_worker import GPUWorker                  # noqa: E402

log = get_logger("ollama_test")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--strategy", default="least_connections")
    parser.add_argument("--base-url",
                        default=os.environ.get(
                            "OLLAMA_BASE_URL", "http://127.0.0.1:11434"))
    parser.add_argument("--model",
                        default=os.environ.get(
                            "OLLAMA_MODEL", "llama3.2:1b"))
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--samples", type=int, default=2)
    args = parser.parse_args(argv)

    print()
    print("=" * 78)
    print("  Ollama load test")
    print("  base_url=" + args.base_url + "  model=" + args.model)
    print("  users=" + str(args.users) + "  workers=" + str(args.workers)
          + "  strategy=" + args.strategy)
    print("=" * 78)
    sys.stdout.flush()

    probe = OllamaEngine(args.base_url, args.model, args.max_tokens)
    print("Pinging Ollama at " + args.base_url + " ...", flush=True)
    try:
        tags = probe.ping()
    except Exception as e:
        print("ERROR: could not reach Ollama at " + args.base_url + ": "
              + str(e))
        print("Is `ollama serve` running and is OLLAMA_HOST=0.0.0.0 if remote?")
        sys.exit(2)
    names = [m.get("name", "") for m in tags.get("models", [])]
    print("Server OK. Models available: " + (", ".join(names) or "(none)"))
    if not probe.has_model():
        print("WARNING: model " + args.model
              + " is not pulled on the server. Run `ollama pull " + args.model
              + "` on that machine first.")
    sys.stdout.flush()

    print("Warming up the model with a single prompt...", flush=True)
    t0 = time.time()
    try:
        warm = probe.generate("Reply with exactly: ok", "")
        print("Warmup ok in " + ("%.2f" % (time.time() - t0))
              + "s -> " + warm[:60].replace("\n", " "))
    except Exception as e:
        print("WARNING: warmup generation failed: " + str(e))

    if args.samples > 0:
        print()
        print("--- Sample Ollama generations ---")
        sample_prompts = [
            ("What is a load balancer?", ""),
            ("Explain GPU inference in one sentence.", ""),
            ("What does a scheduler do in a distributed system?", ""),
        ][:args.samples]
        for q, ctx in sample_prompts:
            t = time.time()
            try:
                ans = probe.generate(q, ctx)
            except Exception as e:
                ans = "ERROR: " + str(e)
            print("Q: " + q)
            print("A: " + ans)
            print("   (" + ("%.2f" % (time.time() - t)) + "s)")
            print()
        sys.stdout.flush()

    print("Warming up RAG retriever (FAISS + embeddings)...", flush=True)
    t0 = time.time()
    _ = retrieve_context("warmup query")
    print("RAG warm in " + ("%.2f" % (time.time() - t0)) + "s", flush=True)

    workers = []
    for i in range(args.workers):
        engine = OllamaEngine(args.base_url, args.model, args.max_tokens)
        w = GPUWorker(i, engine=engine)
        w.heartbeat()
        workers.append(w)

    lb = make_balancer(args.strategy, workers)
    sched = Scheduler(lb)

    monitor = HealthMonitor(workers,
                            interval=CONFIG.HEALTH_CHECK_INTERVAL_S,
                            heartbeat_timeout=60.0)
    monitor.start()
    coll = MetricsCollector()

    t_start = time.time()
    coll = run_load_test(sched,
                         num_users=args.users,
                         max_workers=max(args.users, args.workers * 2),
                         collector=coll)
    elapsed = time.time() - t_start

    monitor.stop()
    coll.print_summary(workers=workers,
                       title=("Ollama: " + str(args.users) + " users / "
                              + str(args.workers) + " workers / "
                              + args.model))
    out = os.path.join(CONFIG.RESULTS_DIR, "ollama.json")
    coll.save_json(out, workers=workers)
    log.info("Saved metrics to %s", out)
    log.info("Wall-clock load test elapsed: %.2fs", elapsed)
    log.info("Scheduler stats: %s", sched.stats())


if __name__ == "__main__":
    main()
