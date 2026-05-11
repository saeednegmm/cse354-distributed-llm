# Efficient Load Balancing and GPU Cluster Task Distribution for Handling 1000+ Concurrent LLM Requests

CSE 354 — Distributed Computing — 2nd Semester 2025/2026
Ain Shams University, Faculty of Engineering

This project is a distributed system that handles **1000+ concurrent LLM
requests** with three load balancing strategies, simulated GPU workers,
RAG-augmented inference, fault tolerance with automatic task
reassignment, and a full performance metrics layer.

## Highlights

- **Three load balancing strategies** in `lb/load_balancer.py`:
  - `round_robin`
  - `least_connections`
  - `load_aware` (weighted active load + latency + GPU utilisation)
- **GPU worker abstraction** (`workers/gpu_worker.py`) with capacity
  limits, RAG + LLM pipeline, simulated GPU utilisation, and
  `kill()`/`revive()` hooks for failure simulation.
- **Master scheduler** (`master/scheduler.py`) that retries on a
  *different* worker on failure (no requests lost).
- **Fault tolerance** (`fault_tolerance/health_monitor.py`): heartbeat
  thread that flips workers down when stale and back up when revived.
- **Real RAG** with `sentence-transformers + FAISS` (with a zero-deps
  keyword fallback so the project runs out of the box).
- **Real LLM** via `transformers` (`distilgpt2` by default — small
  enough to run on CPU; with a stub fallback for high-concurrency
  load tests).
- **Two deployment modes**:
  - **In-process** threaded simulation (`python main.py`) — easiest
    way to run 1000+ concurrent users on a laptop.
  - **Distributed HTTP** (FastAPI workers + scheduler in separate
    processes) — closer to a real distributed system, can be split
    across machines.
- **Performance metrics** including throughput, p50/p95/p99 latency,
  GPU utilisation, retry counts, and per-worker load distribution.

---

## Project layout

```
distributed_llm_system/
├── client/
│   ├── load_generator.py     # threaded load generator (1000+ users)
│   └── queries.py            # natural-language query pool for RAG
├── common/
│   ├── config.py             # central config (env-overridable)
│   ├── logger.py             # quiet logger that doesn't drown demos
│   └── models.py             # Request / Response / WorkerStatus
├── fault_tolerance/
│   └── health_monitor.py     # heartbeat-based failure detection
├── lb/
│   └── load_balancer.py      # 3 strategies + factory
├── llm/
│   └── inference.py          # transformers (real) + stub
├── master/
│   └── scheduler.py          # retries, dispatch, stats
├── metrics/
│   └── collector.py          # throughput / latency / GPU util
├── rag/
│   ├── retriever.py          # FAISS (real) + keyword fallback
│   └── knowledge_base.py     # built-in corpus (no downloads)
├── server/
│   ├── worker_server.py      # FastAPI app for a single worker
│   ├── worker_client.py      # local stub that drives a remote worker
│   ├── scheduler_server.py   # FastAPI scheduler
│   └── http_load_test.py     # HTTP load test client
├── workers/
│   └── gpu_worker.py         # simulated GPU worker
├── tests/
│   ├── test_load_balancer.py
│   ├── test_scheduler.py
│   ├── test_metrics.py
│   └── test_rag.py
├── main.py                   # in-process entry point
├── run_failure_demo.py       # kill workers mid-test, verify recovery
├── run_scaling_test.py       # 100 -> 1000 user scaling sweep
├── run_strategy_comparison.py# RR vs LC vs LA head-to-head
├── run_distributed.sh        # boot 4 worker processes + scheduler
└── requirements.txt
```

---

## Installation

Python 3.9 or newer is required. Verify with `python --version`.

The project runs **out of the box on the standard library only** — the
real LLM and RAG layers are optional. Install the deps that match the
mode you want to demo:

```bash
# Clone / extract the project, then:
cd distributed_llm_system

# Optional: virtual env
python -m venv .venv && source .venv/bin/activate     # Linux / macOS
# .venv\Scripts\activate                              # Windows

# Distributed (HTTP) mode + real LLM + real RAG (full install)
pip install -r requirements.txt
```

If you only want the simulated mode, you can skip the install entirely.

---

## Running the project

### 1. Quickest demo — in-process simulation

```bash
python main.py --users 100 --workers 4 --strategy round_robin
```

You should see a metrics summary like:

```
==============================================================================
  In-process: 100 users, 4 workers, strategy=round_robin
==============================================================================
  Total requests   : 100
  Successful       : 100 (100.00%)
  Failed           : 0
  Elapsed          : 5.42s
  Throughput       : 18.45 req/s
  Latency (ms)     : avg=212.5  p50=210.0  p95=275.0  p99=340.0  max=355.0
  Retries          : extra_attempts=0, max_attempts=1
  Load distribution: {0: 25, 1: 25, 2: 25, 3: 25}
  Max GPU util     : 0.875
==============================================================================
```

Switch strategy or scale up:

```bash
python main.py --users 1000 --workers 8 --strategy load_aware
python main.py --users 1000 --workers 8 --strategy least_connections
```

### 2. Real LLM + real RAG

The convenience runner sets the right env vars and prints a couple of
sample real-model answers before running a small load test:

```bash
pip install -r requirements.txt    # one-time, ~800 MB for torch
python run_real_llm_test.py        # 12 requests, 2 workers, distilgpt2
```

To customise:

```bash
python run_real_llm_test.py --users 24 --workers 4 --max-tokens 64
```

Or call `main.py` directly with the env vars:

```bash
USE_REAL_LLM=1 USE_REAL_RAG=1 python main.py --users 30 --workers 4
```

This loads `distilgpt2` and a `sentence-transformers/all-MiniLM-L6-v2`
embedding model. On the first run, both models are downloaded (about
180 MB total) and cached.

> **Note:** Running a real LLM with 1000+ concurrent requests on a CPU
> takes minutes; that's expected. The simulated mode keeps the same
> system architecture (round trip through scheduler, balancer,
> worker, metrics) but with a configurable inference delay so the
> distributed-systems aspects can be evaluated independently.

### 3. Real LLM on Thunder Compute GPU VMs (1000 concurrent users)

Runs the scheduler, load balancer, and workers against Ollama
servers on Thunder Compute GPU VMs. One VM per worker; each VM runs
`ollama serve` with `OLLAMA_NUM_PARALLEL=8` for server-side batching.

Workflow:

1. Sign up at thundercompute.com and provision 2-3 GPU VMs.
2. On each VM:
   ```
   curl -fsSL https://ollama.com/install.sh | sh
   ollama pull llama3.2:1b
   OLLAMA_HOST=0.0.0.0:11434 OLLAMA_NUM_PARALLEL=8 ollama serve
   ```
3. From the laptop:
   ```
   pip install -r requirements.txt
   python run_thunder_ollama_test.py \
       --vm-urls http://VM1:11434,http://VM2:11434 \
       --model llama3.2:1b --users 1000 --max-tokens 32 --worker-capacity 64
   ```

Outputs:

- `results/vllm_distributed.json` — metrics summary
- `results/vllm_samples.jsonl` — first 10 successful Q/A pairs

See [`OLLAMA_SETUP.md`](OLLAMA_SETUP.md) for the complete recipe
including the Thunder CLI install, port forwarding, and a local
Ollama smoke test.

### 4. Fault tolerance demo

```bash
python run_failure_demo.py --users 400 --workers 4 \
    --kill-after 1.0 --kill-count 1 --revive-after 2.5
```

Kills one worker 1 second into the test and revives it 1.5 s later.
The summary shows non-zero retry attempts but **100 % success rate**
because the scheduler re-routes work to healthy workers.

### 5. Scaling test (project requirement: 100 → 1000)

```bash
python run_scaling_test.py --workers 4 --strategy load_aware
```

Writes `results/scaling.csv` with throughput / latency at each step.

### 6. Strategy comparison

```bash
python run_strategy_comparison.py --users 500 --workers 4
```

Writes `results/strategy_comparison.csv`.

### 7. Distributed mode (multi-process HTTP)

In one terminal:

```bash
bash run_distributed.sh        # boots 4 workers + scheduler
# or, manually:
PYTHONPATH=. python -m server.worker_server --id 0 --port 8100 &
PYTHONPATH=. python -m server.worker_server --id 1 --port 8101 &
PYTHONPATH=. python -m server.worker_server --id 2 --port 8102 &
PYTHONPATH=. python -m server.worker_server --id 3 --port 8103 &
PYTHONPATH=. python -m server.scheduler_server --strategy load_aware \
    --workers http://127.0.0.1:8100 http://127.0.0.1:8101 \
              http://127.0.0.1:8102 http://127.0.0.1:8103
```

In another terminal:

```bash
PYTHONPATH=. python -m server.http_load_test --users 200
# kill a worker mid-test:
curl -X POST http://127.0.0.1:8101/admin/kill
# bring it back:
curl -X POST http://127.0.0.1:8101/admin/revive
```

### 8. Run the unit tests

```bash
PYTHONPATH=. python -m unittest discover -s tests -v
```

---

## Configuration

Every important parameter is overridable via an environment variable:

| Variable                  | Default     | Description                                         |
|---------------------------|-------------|-----------------------------------------------------|
| `NUM_WORKERS`             | 4           | Number of GPU workers                               |
| `WORKER_CAPACITY`         | 8           | Max concurrent in-flight requests per worker        |
| `SIM_INFERENCE_S`         | 0.20        | Simulated GPU inference time (seconds)              |
| `USE_REAL_LLM`            | 0           | Set to 1 to load `transformers`                     |
| `LLM_MODEL_NAME`          | distilgpt2  | HuggingFace model id                                |
| `LLM_MAX_NEW_TOKENS`      | 32          | Max tokens generated per request                    |
| `USE_REAL_RAG`            | 0           | Set to 1 to load FAISS + sentence-transformers      |
| `EMBEDDING_MODEL`         | all-MiniLM-L6-v2 | embedding model id                             |
| `RAG_TOP_K`               | 3           | top-k retrieved documents                           |
| `LB_STRATEGY`             | round_robin | default load-balancing strategy                     |
| `MAX_RETRIES`             | 3           | scheduler retries before failing the request        |
| `HEALTH_INTERVAL_S`       | 1.0         | health-monitor poll interval                        |
| `NUM_USERS`               | 100         | default load-test user count                        |
| `RAMP_UP_S`               | 0           | spread user starts over this many seconds           |
| `LOG_LEVEL`               | INFO        | DEBUG / INFO / WARNING / ERROR                      |
| `QUIET_WORKERS`           | 1           | suppress per-worker info logs                       |
| `RESULTS_DIR`             | results     | where JSON / CSV summaries are written              |

---

## Notes on running on a real GPU cluster

- The same code runs on a real GPU: set `USE_REAL_LLM=1` and the
  `transformers.pipeline` automatically uses CUDA when
  `torch.cuda.is_available()`.
- For a multi-machine deployment, replace `127.0.0.1` with each node's
  IP in the `--workers` list passed to `scheduler_server`.
- For high-throughput production use you would replace the in-process
  scheduler with NGINX or HAProxy in front of the FastAPI workers; the
  `least_connections` and IP-hash modes of NGINX correspond directly
  to the strategies we implemented in `lb/load_balancer.py`.
