"""Ollama HTTP engine."""

from __future__ import annotations

import requests

from common.logger import get_logger

log = get_logger("ollama")


class OllamaEngine:
    """HTTP client bound to a single Ollama base URL."""

    name = "ollama"

    def __init__(self,
                 base_url: str = "http://127.0.0.1:11434",
                 model: str = "llama3.2:1b",
                 max_tokens: int = 64,
                 timeout_s: float = 120.0,
                 num_ctx: int = 2048):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.num_ctx = num_ctx
        self._session = requests.Session()

    def ping(self) -> dict:
        url = self.base_url + "/api/tags"
        r = self._session.get(url, timeout=10.0)
        r.raise_for_status()
        return r.json()

    def has_model(self) -> bool:
        try:
            tags = self.ping()
        except Exception as e:
            log.warning("Could not list models on %s: %s", self.base_url, e)
            return False
        names = [m.get("name", "") for m in tags.get("models", [])]
        return self.model in names or any(n.startswith(self.model + ":") for n in names)

    def generate(self, query: str, context: str = "") -> str:
        prompt_parts = []
        if context:
            prompt_parts.append("Context: " + context.strip())
        prompt_parts.append("Question: " + query.strip())
        prompt_parts.append("Answer:")
        prompt = "\n".join(prompt_parts)

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": self.max_tokens,
                "temperature": 0,
                "num_ctx": self.num_ctx,
            },
        }

        url = self.base_url + "/api/generate"
        r = self._session.post(url, json=payload, timeout=self.timeout_s)
        r.raise_for_status()
        data = r.json()
        text = (data.get("response") or "").strip()
        return text or "(empty response)"

    def __repr__(self):
        return ("OllamaEngine(base_url=" + repr(self.base_url)
                + ", model=" + repr(self.model) + ")")
