"""Built-in knowledge base used by the RAG retriever."""

from __future__ import annotations

from typing import List

DOCUMENTS: List[str] = [
    # Distributed computing
    "Round Robin load balancing distributes requests cyclically across all healthy workers.",
    "Least Connections routing sends each new request to the worker with the fewest in-flight tasks.",
    "Load-aware routing combines active load, recent latency, and resource utilisation into a single score.",
    "A heartbeat is a periodic message a worker sends to the master to prove it is still alive.",
    "Task reassignment is the process of resubmitting work to a healthy worker after a node failure.",
    "GPU utilisation is the percentage of time a GPU spends executing kernels rather than idling.",
    "Throughput in a request/response system is the number of requests successfully completed per second.",
    "p95 latency is the 95th percentile of request response times and reflects worst-case user experience.",
    "Horizontal scaling adds more compute nodes; vertical scaling makes individual nodes more powerful.",
    "Fault tolerance is a system property that allows correct operation despite the failure of components.",

    # LLM / RAG concepts
    "Retrieval-Augmented Generation (RAG) augments a language model with documents fetched from a knowledge base.",
    "A vector database stores high-dimensional embeddings and supports approximate nearest neighbour search.",
    "Sentence-transformers convert text into fixed-length embeddings suitable for semantic similarity.",
    "FAISS is a library for efficient similarity search and clustering of dense vectors.",
    "Top-k retrieval returns the k most similar documents to a query embedding.",
    "Tokenisation splits text into subword units that a transformer model can process.",
    "Greedy decoding picks the highest-probability token at each step; sampling adds randomness.",
    "Caching the embedding model avoids re-loading weights for every request.",

    # Practical / operational
    "A circuit breaker temporarily stops sending traffic to a failing dependency to let it recover.",
    "Graceful degradation means returning a partial or cached answer when full service is unavailable.",
    "Backpressure forces upstream producers to slow down when downstream consumers cannot keep up.",
    "Sharding partitions data so different nodes own different subsets of the keyspace.",
    "Replication keeps copies of state on multiple nodes for availability and read scaling.",
    "Idempotent requests can be safely retried because applying them twice has the same effect as once.",
    "A health check endpoint reports whether a service is ready to receive traffic.",
]
