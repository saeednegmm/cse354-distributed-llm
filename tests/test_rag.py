from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.retriever import KeywordRetriever, retrieve_context


class TestKeywordRetriever(unittest.TestCase):
    def test_returns_relevant_doc(self):
        r = KeywordRetriever(top_k=2)
        out = r.retrieve("round robin load balancing")
        joined = " ".join(out).lower()
        self.assertIn("round robin", joined)

    def test_empty_query_returns_documents(self):
        r = KeywordRetriever(top_k=3)
        out = r.retrieve("")
        self.assertEqual(len(out), 3)


class TestFunctionalAPI(unittest.TestCase):
    def test_returns_string(self):
        ctx = retrieve_context("what is RAG?")
        self.assertIsInstance(ctx, str)
        self.assertGreater(len(ctx), 0)


if __name__ == "__main__":
    unittest.main()
