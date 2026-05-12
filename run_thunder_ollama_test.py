"""Distributed load test against Thunder Compute GPU VMs running Ollama.

Usage:
    python run_thunder_ollama_test.py \
        --vm-urls http://VM1:11434,http://VM2:11434 \
        --model llama3.2:1b --users 1000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# Use Windows' native certificate store so HTTPS to Thunder's gateway
# validates without bundling extra certs. Harmless on Linux/macOS.
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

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

log = get_logger("thunder")


def parse_vm_urls(raw: str):
    parts = [p.strip().rstrip("/") for p in raw.split(",") if p.strip()]
    if not parts:
        raise SystemExit("--vm-urls must contain at least one URL")
    return parts


def verify_vm(engine: OllamaEngine) -> dict:
    info = {"url": engine.base_url, "ok": False, "models": [], "error": ""}
    try:
        tags = engine.ping()
        info["ok"] = True
        info["models"] = [m.get("name", "") for m in tags.get("models", [])]
        info["has_target"] = engine.has_model()
    except Exception as e:
        info["error"] = str(e)
    return info


def warm_engine(engine: OllamaEngine, prompt: str = "Reply with exactly: ok") -> dict:
    info = {"url": engine.base_url, "ok": False, "ms": 0.0, "sample": ""}
    t0 = time.time()
    try:
        out = engine.generate(prompt, "")
        info["ok"] = True
        info["sample"] = out[:80].replace("\n", " ")
    except Exception as e:
        info["error"] = str(e)
    info["ms"] = (time.time() - t0) * 1000.0
    return info


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--vm-urls", required=True,
                        help="Comma-separated Ollama base URLs.")
    parser.add_argument("--model", default="llama3.2:1b")
    parser.add_argument("--users", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=0,
                        help="Defaults to len(vm-urls).")
    parser.add_argument("--strategy", default="least_connections")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--worker-capacity", type=int, default=32)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--results-dir", default=CONFIG.RESULTS_DIR)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    args = parser.parse_args(argv)

    vm_urls = parse_vm_urls(args.vm_urls)
    n_workers = args.workers or len(vm_urls)
    if n_workers < len(vm_urls):
        print("WARNING: --workers (" + str(n_workers) + ") < #VMs ("
              + str(len(vm_urls)) + "); some VMs will be idle.")
    engines = []
    for i in range(n_workers):
        url = vm_urls[i % len(vm_urls)]
        engines.append(OllamaEngine(url, args.model, args.max_tokens,
                                    timeout_s=args.timeout_s))

    print()
    print("=" * 78)
    print("  THUNDER COMPUTE DISTRIBUTED OLLAMA LOAD TEST")
    print("  VMs (" + str(len(vm_urls)) + "):")
    for u in vm_urls:
        print("    - " + u)
    print("  model=" + args.model + "  max_tokens=" + str(args.max_tokens))
    print("  users=" + str(args.users) + "  workers=" + str(n_workers)
          + "  strategy=" + args.strategy
          + "  capacity/worker=" + str(args.worker_capacity))
    print("=" * 78)
    sys.stdout.flush()

    print("Verifying every VM is reachable...", flush=True)
    probes = [OllamaEngine(u, args.model, args.max_tokens) for u in vm_urls]
    probe_results = []
    with ThreadPoolExecutor(max_workers=len(vm_urls)) as ex:
        for info in ex.map(verify_vm, probes):
            probe_results.append(info)
    any_failed = False
    for info in probe_results:
        if info["ok"]:
            has = "YES" if info.get("has_target") else "NO"
            print("  OK   " + info["url"] + "  models=" + str(info["models"])
                  + "  has " + args.model + "? " + has)
            if not info.get("has_target"):
                any_failed = True
                print("       -> SSH into that VM and run: ollama pull "
                      + args.model)
        else:
            any_failed = True
            print("  FAIL " + info["url"] + "  " + info["error"])
    if any_failed:
        print()
        print("Aborting: fix the above before running the load test.")
        sys.exit(2)

    print("Pre-warming each VM with one prompt...", flush=True)
    warm_results = []
    unique_engines = []
    seen = set()
    for e in engines:
        if e.base_url not in seen:
            unique_engines.append(e)
            seen.add(e.base_url)
    with ThreadPoolExecutor(max_workers=len(unique_engines)) as ex:
        for info in ex.map(warm_engine, unique_engines):
            warm_results.append(info)
    for info in warm_results:
        flag = "OK  " if info["ok"] else "FAIL"
        print("  " + flag + " " + info["url"] + "  ("
              + ("%.0f" % info["ms"]) + " ms)  "
              + info.get("sample", info.get("error", "")))
    sys.stdout.flush()

    if args.samples > 0:
        print()
        print("--- Sample real generations from the cluster ---")
        sample_prompts = [
            "What is a load balancer? Answer in one sentence.",
            "What does a scheduler do in a distributed system?",
            "Explain GPU inference in one sentence.",
            "Give one reason RAG helps an LLM.",
        ][:args.samples]
        for i, q in enumerate(sample_prompts):
            engine = unique_engines[i % len(unique_engines)]
            t = time.time()
            try:
                ans = engine.generate(q, "")
            except Exception as e:
                ans = "ERROR: " + str(e)
            print("Q (" + engine.base_url + "): " + q)
            print("A: " + ans)
            print("   (" + ("%.2f" % (time.time() - t)) + "s)")
            print()
        sys.stdout.flush()

    print("Warming up RAG retriever (FAISS + embeddings)...", flush=True)
    t0 = time.time()
    _ = retrieve_context("warmup query")
    print("RAG warm in " + ("%.2f" % (time.time() - t0)) + "s", flush=True)

    workers = []
    for i, engine in enumerate(engines):
        w = GPUWorker(i, capacity=args.worker_capacity, engine=engine)
        w.heartbeat()
        workers.append(w)

    lb = make_balancer(args.strategy, workers)
    sched = Scheduler(lb)

    monitor = HealthMonitor(workers,
                            interval=CONFIG.HEALTH_CHECK_INTERVAL_S,
                            heartbeat_timeout=120.0)
    monitor.start()

    print()
    print("Starting load test: " + str(args.users) + " concurrent users ...",
          flush=True)
    coll = MetricsCollector()
    t_start = time.time()
    coll = run_load_test(sched,
                         num_users=args.users,
                         max_workers=args.users,
                         collector=coll,
                         progress_every=max(1, args.users // 10))
    elapsed = time.time() - t_start
    monitor.stop()

    coll.print_summary(workers=workers,
                       title=("Thunder Ollama: " + str(args.users)
                              + " users / " + str(n_workers) + " workers / "
                              + str(len(vm_urls)) + " VMs / " + args.model))

    os.makedirs(args.results_dir, exist_ok=True)
    metrics_path = os.path.join(args.results_dir, "vllm_distributed.json")
    coll.save_json(metrics_path, workers=workers)

    samples_path = os.path.join(args.results_dir, "vllm_samples.jsonl")
    sample_count = 0
    with open(samples_path, "w", encoding="utf-8") as f:
        for r in coll.responses:
            if not r.success:
                continue
            row = {
                "id": r.id,
                "worker_id": r.worker_id,
                "result": r.result,
                "latency_ms": round(r.latency * 1000.0, 2),
                "context_preview": (r.context or "")[:160],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            sample_count += 1
            if sample_count >= 10:
                break

    s = sched.stats()
    summary = coll.summary(workers=workers)

    print()
    print("=" * 78)
    print("  RESULTS")
    print("=" * 78)
    print("  engine            : OllamaEngine")
    print("  model             : " + args.model)
    print("  vm_urls           : " + ", ".join(vm_urls))
    print("  users             : " + str(args.users))
    print("  workers           : " + str(n_workers))
    print("  strategy          : " + args.strategy)
    print("  wall_clock_s      : " + ("%.2f" % elapsed))
    print("  throughput_rps    : " + ("%.2f" % summary["throughput_rps"]))
    print("  success_rate      : "
          + ("%.2f%%" % (summary["success_rate"] * 100)))
    print("  successful        : " + str(summary["successful"]) + " / "
          + str(summary["total_requests"]))
    print("  retries (extra)   : "
          + str(summary["retries"]["total_extra_attempts"]))
    print("  load_distribution : " + str(summary["load_distribution"]))
    print("  scheduler_stats   : " + str(s))
    print("  metrics_file      : " + metrics_path)
    print("  samples_file      : " + samples_path)
    print("=" * 78)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
