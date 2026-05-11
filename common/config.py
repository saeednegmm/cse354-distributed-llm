"""Central configuration. Most fields are overridable via env vars."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass
class Config:
    # Workers / GPU cluster
    NUM_WORKERS: int = _env_int("NUM_WORKERS", 4)
    WORKER_CAPACITY: int = _env_int("WORKER_CAPACITY", 8)         # max concurrent
    SIMULATED_INFERENCE_S: float = _env_float("SIM_INFERENCE_S", 0.20)

    # LLM
    USE_REAL_LLM: bool = _env_bool("USE_REAL_LLM", False)
    LLM_MODEL_NAME: str = os.environ.get("LLM_MODEL_NAME", "distilgpt2")
    LLM_MAX_NEW_TOKENS: int = _env_int("LLM_MAX_NEW_TOKENS", 32)

    # RAG
    USE_REAL_RAG: bool = _env_bool("USE_REAL_RAG", False)
    EMBEDDING_MODEL: str = os.environ.get(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    RAG_TOP_K: int = _env_int("RAG_TOP_K", 3)

    # Load balancing
    DEFAULT_STRATEGY: str = os.environ.get("LB_STRATEGY", "round_robin")

    # Fault tolerance
    HEALTH_CHECK_INTERVAL_S: float = _env_float("HEALTH_INTERVAL_S", 1.0)
    MAX_RETRIES: int = _env_int("MAX_RETRIES", 3)
    REQUEST_TIMEOUT_S: float = _env_float("REQUEST_TIMEOUT_S", 30.0)

    # Load testing
    NUM_USERS: int = _env_int("NUM_USERS", 100)
    USER_RAMP_UP_S: float = _env_float("RAMP_UP_S", 0.0)

    # HTTP / distributed mode
    SCHEDULER_HOST: str = os.environ.get("SCHEDULER_HOST", "127.0.0.1")
    SCHEDULER_PORT: int = _env_int("SCHEDULER_PORT", 8000)
    WORKER_BASE_PORT: int = _env_int("WORKER_BASE_PORT", 8100)

    # Logging
    LOG_LEVEL: str = os.environ.get("LOG_LEVEL", "INFO").upper()
    QUIET_WORKERS: bool = _env_bool("QUIET_WORKERS", True)

    # Output
    RESULTS_DIR: str = os.environ.get("RESULTS_DIR", "results")


CONFIG = Config()
