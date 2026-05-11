# Submission Checklist — CSE354 Distributed LLM Project

## Team
- Omar Tamer Mohamed — 23P0096
- Saeed Mohamed Negm — 23P0255
- Yehya Mohamed Magdy — 23P0067

## Deliverables to hand in

| Deliverable | File | Status |
|---|---|---|
| Project report (Word) | `CSE354_Project_Report.docx` | Updated through section 5.7 (real GPU 1000-user results) |
| Presentation slides | `CSE354_Presentation.pptx` | Present |
| Source code | entire repo | 14/14 unit tests pass |
| Metrics + sample answers | `results/` | All saved |
| Spec PDF (reference) | `CSE 354 Project S26.pdf` (in Downloads) | Source of truth |
| YouTube demo video | not recorded | To be done by the team |

## Source layout

```
client/          load generator + query pool
common/          config, logger, Request/Response dataclasses
fault_tolerance/ heartbeat-based health monitor
lb/              3 load balancers: round_robin, least_connections, load_aware
llm/             stub + transformers + ollama engines
master/          scheduler with retry-on-failure
metrics/         latency, throughput, GPU utilization collector
rag/             FAISS retriever + 25-doc knowledge base
server/          FastAPI worker + scheduler HTTP mode
workers/         GPUWorker with capacity, queue, kill/revive
tests/           14 unit tests
```

## How to verify (run from PowerShell at the project root)

```powershell
$env:PYTHONPATH = "."

# 1. Unit tests (14/14 must pass)
python -m unittest discover -s tests

# 2. 1000 simulated concurrent users (must be 100% success)
python main.py --users 1000 --workers 8 --strategy load_aware

# 3. Fault tolerance: 2000 reqs with a worker killed mid-test
python run_failure_demo.py

# 4. Side-by-side comparison of the 3 load balancing strategies
python run_strategy_comparison.py --users 500 --workers 4

# 5. Scaling sweep 100 -> 1000
python run_scaling_test.py --workers 8 --strategy least_connections

# 6. Real LLM (CPU, distilgpt2 + FAISS RAG)
python run_real_llm_test.py
```

## Real GPU result (already captured)

Saved in `results/vllm_distributed.json` + `results/vllm_samples.jsonl`:

| Metric | Value |
|---|---|
| Engine | OllamaEngine -> Ollama on Thunder Compute |
| Model | Llama 3.2 1B Instruct (Q8_0) |
| Backend | 2 x NVIDIA RTX A6000, OLLAMA_NUM_PARALLEL=8 each |
| Users | 1000 concurrent |
| Success rate | 1000 / 1000 (100%) |
| Wall clock | 271.88 s |
| Throughput | 3.68 req/s |
| Load distribution | VM_0: 500, VM_1: 500 (perfect split) |
| Retries | 0 |

To reproduce the GPU run, follow `OLLAMA_SETUP.md` section B.

## Specification coverage (per `CSE 354 Project S26.pdf`)

| Requirement | Implementation |
|---|---|
| Load balancing: Round Robin | `lb/load_balancer.py` -> `RoundRobinBalancer` |
| Load balancing: Least Connections | `lb/load_balancer.py` -> `LeastConnectionsBalancer` |
| Load balancing: Load-aware routing | `lb/load_balancer.py` -> `LoadAwareBalancer` |
| GPU cluster task distribution | 2 x Thunder GPU VMs, scheduler dispatches across them |
| Parallel processing | OLLAMA_NUM_PARALLEL=8 per VM = 16 GPU streams |
| LLM inference | Llama 3.2 1B Instruct on RTX A6000 |
| RAG retrieval | `rag/retriever.py` (FAISS + sentence-transformers) |
| Scalability to 1000+ users | 1000/1000 verified on real GPU; scaling sweep 100->1000 |
| Fault tolerance: detect failures | `fault_tolerance/health_monitor.py` |
| Fault tolerance: reassign tasks | `master/scheduler.py` retry-on-different-worker |
| Performance metrics: latency, throughput, GPU util | `metrics/collector.py` |
| Failure simulation: shut down nodes | `run_failure_demo.py`: 2000/2000 success |
| Code skeleton compatibility | All required files present with matching signatures |
