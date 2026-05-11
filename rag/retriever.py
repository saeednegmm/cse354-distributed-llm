"""RAG retriever: FAISS-based semantic search with a keyword fallback."""

from __future__ import annotations

import math
import re
import threading
from typing import List, Optional

from common.config import CONFIG
from common.logger import get_logger
from rag.knowledge_base import DOCUMENTS

log = get_logger("rag")


# ---------------------------------------------------------------------------
# Keyword-based fallback (always available, zero dependencies)
# ---------------------------------------------------------------------------

class KeywordRetriever:
    """Bag-of-words overlap retriever. Cheap fallback for the test bed."""

    name = "keyword"

    def __init__(self, documents: List[str] = None, top_k: int = None):
        self.documents = documents or list(DOCUMENTS)
        self.top_k = top_k or CONFIG.RAG_TOP_K
        self._tokenized = [self._tokens(d) for d in self.documents]

    @staticmethod
    def _tokens(text: str) -> set:
        return set(re.findall(r"[a-zA-Z]{3,}", text.lower()))

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[str]:
        k = top_k or self.top_k
        q = self._tokens(query)
        if not q:
            return self.documents[:k]
        scored = []
        for doc, tokens in zip(self.documents, self._tokenized):
            inter = len(q & tokens)
            if not inter:
                continue
            # cosine-ish: |intersection| / sqrt(|q| * |d|)
            score = inter / math.sqrt(len(q) * max(len(tokens), 1))
            scored.append((score, doc))
        scored.sort(key=lambda x: x[0], reverse=True)
        if not scored:
            return self.documents[:k]
        return [d for _, d in scored[:k]]


# ---------------------------------------------------------------------------
# Real FAISS retriever
# ---------------------------------------------------------------------------

class FAISSRetriever:
    """Sentence-transformer + FAISS retriever."""

    name = "faiss"

    def __init__(self,
                 documents: List[str] = None,
                 model_name: str = None,
                 top_k: int = None):
        self.documents = documents or list(DOCUMENTS)
        self.model_name = model_name or CONFIG.EMBEDDING_MODEL
        self.top_k = top_k or CONFIG.RAG_TOP_K
        self._index = None
        self._embedder = None
        self._lock = threading.Lock()

    def _ensure_loaded(self):
        if self._index is not None:
            return
        with self._lock:
            if self._index is not None:
                return
            try:
                from sentence_transformers import SentenceTransformer
                import numpy as np
                import faiss
            except ImportError as e:
                raise RuntimeError(
                    "sentence-transformers + faiss-cpu are required for "
                    "the real RAG retriever. Install with "
                    "`pip install -r requirements.txt`."
                ) from e

            log.info("Loading embedding model %r ...", self.model_name)
            self._embedder = SentenceTransformer(self.model_name)
            embs = self._embedder.encode(
                self.documents,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).astype("float32")
            dim = embs.shape[1]
            # Inner-product index over normalised vectors == cosine similarity.
            self._index = faiss.IndexFlatIP(dim)
            self._index.add(embs)
            log.info("RAG index ready (%d docs, dim=%d)", len(self.documents), dim)

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[str]:
        self._ensure_loaded()
        import numpy as np
        k = top_k or self.top_k
        q_emb = self._embedder.encode(
            [query], normalize_embeddings=True, show_progress_bar=False,
        ).astype("float32")
        scores, idxs = self._index.search(q_emb, k)
        return [self.documents[i] for i in idxs[0] if 0 <= i < len(self.documents)]


# ---------------------------------------------------------------------------
# Singleton accessor + functional API
# ---------------------------------------------------------------------------

_RETRIEVER = None
_RETRIEVER_LOCK = threading.Lock()


def get_retriever():
    """Process-wide retriever, lazily initialised."""
    global _RETRIEVER
    if _RETRIEVER is not None:
        return _RETRIEVER
    with _RETRIEVER_LOCK:
        if _RETRIEVER is not None:
            return _RETRIEVER
        if CONFIG.USE_REAL_RAG:
            try:
                _RETRIEVER = FAISSRetriever()
                _RETRIEVER._ensure_loaded()
            except Exception as e:
                log.warning("Falling back to keyword retriever: %s", e)
                _RETRIEVER = KeywordRetriever()
        else:
            _RETRIEVER = KeywordRetriever()
    return _RETRIEVER


def retrieve_context(query: str) -> str:
    """Functional API matching the project skeleton."""
    docs = get_retriever().retrieve(query)
    if not docs:
        return f"Relevant context for: {query}"
    return " | ".join(docs)
