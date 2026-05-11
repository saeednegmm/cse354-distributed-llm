"""LLM inference engines: a real transformers backend and a stub."""

from __future__ import annotations

import threading
import time
from typing import Optional

from common.config import CONFIG
from common.logger import get_logger

log = get_logger("llm")


# ---------------------------------------------------------------------------
# Stub engine - simulates inference latency.
# ---------------------------------------------------------------------------

class StubLLMEngine:
    """Simulates GPU inference time with a configurable delay."""

    name = "stub"

    def __init__(self, delay: float = None):
        self.delay = CONFIG.SIMULATED_INFERENCE_S if delay is None else delay

    def generate(self, query: str, context: str = "") -> str:
        time.sleep(self.delay)
        ctx = (context or "<no context>").strip().replace("\n", " ")
        ctx_short = (ctx[:80] + "...") if len(ctx) > 80 else ctx
        return f"LLM Answer to '{query}' using [{ctx_short}]"


# ---------------------------------------------------------------------------
# Real engine - HuggingFace transformers
# ---------------------------------------------------------------------------

class RealLLMEngine:
    """
    Wraps a small causal LM via the transformers `pipeline` API.

    The model is loaded lazily on first call so that imports stay cheap
    when the user only wants the simulated mode.
    """

    name = "transformers"

    def __init__(self, model_name: str = None, max_new_tokens: int = None):
        self.model_name = model_name or CONFIG.LLM_MODEL_NAME
        self.max_new_tokens = max_new_tokens or CONFIG.LLM_MAX_NEW_TOKENS
        self._pipe = None
        # transformers' pipeline is not safe across threads when running
        # CPU inference on the same model object; serialise calls.
        self._lock = threading.Lock()

    def _ensure_loaded(self):
        if self._pipe is not None:
            return
        log.info("Loading transformers model %r ...", self.model_name)
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
            import torch
        except ImportError as e:
            raise RuntimeError(
                "transformers + torch are required for the real LLM "
                "engine. Install with `pip install -r requirements.txt`."
            ) from e

        device = 0 if torch.cuda.is_available() else -1
        tok = AutoTokenizer.from_pretrained(self.model_name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        mdl = AutoModelForCausalLM.from_pretrained(self.model_name)
        self._pipe = pipeline(
            "text-generation",
            model=mdl,
            tokenizer=tok,
            device=device,
        )
        log.info("Loaded model %r (device=%s)", self.model_name,
                 "cuda" if device == 0 else "cpu")

    def generate(self, query: str, context: str = "") -> str:
        self._ensure_loaded()
        prompt_parts = []
        if context:
            prompt_parts.append(f"Context: {context.strip()}")
        prompt_parts.append(f"Question: {query.strip()}")
        prompt_parts.append("Answer:")
        prompt = "\n".join(prompt_parts)

        with self._lock:
            out = self._pipe(
                prompt,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                num_return_sequences=1,
                pad_token_id=self._pipe.tokenizer.eos_token_id,
            )
        text = out[0]["generated_text"]
        # Strip the prompt prefix so we return only the answer
        if text.startswith(prompt):
            text = text[len(prompt):]
        return text.strip() or "(empty response)"


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

_ENGINE: Optional[object] = None
_ENGINE_LOCK = threading.Lock()


def get_engine():
    """Return a process-wide LLM engine instance (loaded on first call)."""
    global _ENGINE
    if _ENGINE is not None:
        return _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is not None:
            return _ENGINE
        if CONFIG.USE_REAL_LLM:
            try:
                _ENGINE = RealLLMEngine()
                _ENGINE._ensure_loaded()  # eager load so first request is fast
            except Exception as e:
                log.warning("Falling back to stub LLM engine: %s", e)
                _ENGINE = StubLLMEngine()
        else:
            _ENGINE = StubLLMEngine()
    return _ENGINE


def run_llm(query: str, context: str = "") -> str:
    """
    Functional API matching the skeleton in the project brief.
    Forwards to whichever engine is configured.
    """
    return get_engine().generate(query, context)
