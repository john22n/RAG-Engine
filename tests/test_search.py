"""Offline retrieval contracts: real ranking and files, deterministic model output."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from cli.lib import evaluation, hybrid_search, keyword_search, search_utils, semantic_search


MOVIES = [
    {"id": 10, "title": "Space Space Space", "description": "A kitchen story. A chef cooks."},
    {"id": 20, "title": "Star Rescue", "description": "A pilot rescues a crew. They return home."},
    {"id": 30, "title": "Space Garden", "description": "A garden grows in orbit. Its crew tends plants."},
]


class FixedEncoder:
    """Replace only the external embedding model, never retrieval or scoring."""

    def encode(self, texts, **kwargs):
        vectors = {"space": [1.0, 0.0]}
        for movie, vector in zip(MOVIES, ([0.0, 1.0], [1.0, 0.0], [0.8, 0.6])):
            vectors[movie["description"]] = vector
            vectors[f"{movie['title']}: {movie['description']}"] = vector
        return np.array([vectors[text] for text in texts])


class SearchTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.enterContext(patch.object(semantic_search, "SentenceTransformer", return_value=FixedEncoder()))
        self.enterContext(patch.object(semantic_search, "CACHE_EMBEDDINGS_PATH", str(self.root / "embeddings.npy")))
        self.enterContext(patch.object(semantic_search, "CHUNK_EMBEDDINGS_PATH", str(self.root / "chunks.npy")))
        self.enterContext(patch.object(semantic_search, "CHUNK_METADATA_PATH", str(self.root / "chunks.json")))
        (self.root / "movies.json").write_text(json.dumps({"movies": MOVIES}))
        (self.root / "stopwords.txt").write_text("a\nan\nthe\nand\n")
        self.enterContext(patch.object(search_utils, "DATA_PATH", str(self.root / "movies.json")))
        self.enterContext(patch.object(search_utils, "STOPWORDS_PATH", str(self.root / "stopwords.txt")))
        self.enterContext(patch.object(keyword_search, "CACHE_DIR", str(self.root)))
        for name in ("CACHE_INDEX_PATH", "CACHE_DOCMAP_PATH", "CACHE_TERM_FREQ_PATH", "CACHE_DOCS_LENGTH_PATH"):
            self.enterContext(patch.object(keyword_search, name, str(self.root / name)))
        self.enterContext(patch.object(hybrid_search, "CACHE_INDEX_PATH", str(self.root / "CACHE_INDEX_PATH")))

    def test_semantic_search_ranks_before_limiting(self):
        search = semantic_search.SemanticSearch()
        search.build_embeddings(MOVIES)
        results = search.search("space", limit=2)
        self.assertEqual([result["title"] for result in results], ["Star Rescue", "Space Garden"])
        self.assertAlmostEqual(results[0]["score"], 1.0)
        self.assertAlmostEqual(results[1]["score"], 0.8)

    def test_chunk_search_works_on_fresh_and_cached_index(self):
        for state in ("fresh", "cached"):
            with self.subTest(state=state):
                search = semantic_search.ChunkedSemanticSearch()
                search.load_or_create_chunk_embeddings(MOVIES)
                results = search.search_chunks("space", limit=2)
                self.assertEqual([result["id"] for result in results], [20, 30])
                self.assertEqual([result["score"] for result in results], [1.0, 0.8])

    def test_reciprocal_rank_fusion_honors_k_for_both_rankings(self):
        search = hybrid_search.HybridSearch(MOVIES)
        # Keyword order: 10, 30, 20. Semantic order: 20, 30, 10.
        for k, outer_score, middle_score in ((0, 4 / 3, 1.0), (10, 24 / 143, 1 / 6)):
            with self.subTest(k=k):
                results = search.rrf_search("space", k=k, limit=3)
                self.assertEqual([doc_id for doc_id, _ in results], [10, 20, 30])
                self.assertAlmostEqual(results[0][1]["rrf"], outer_score)
                self.assertAlmostEqual(results[1][1]["rrf"], outer_score)
                self.assertAlmostEqual(results[2][1]["rrf"], middle_score)

    def test_weighted_fusion_can_favor_either_retriever(self):
        search = hybrid_search.HybridSearch(MOVIES)
        for alpha, expected in ((1.0, ["Space Space Space", "Space Garden"]),
                                (0.0, ["Star Rescue", "Space Garden"])):
            with self.subTest(alpha=alpha):
                results = search.weighted_search("space", alpha=alpha, limit=2)
                self.assertEqual([result["title"] for result in results], expected)

    def test_evaluation_reports_metrics_from_retrieved_titles(self):
        golden = self.root / "golden.json"
        golden.write_text(json.dumps({"test_cases": [
            {"query": "space", "relevant_docs": ["Star Rescue", "Space Garden"]}
        ]}))
        self.enterContext(patch.object(search_utils, "GOLDEN_DATASET_PATH", str(golden)))
        report = evaluation.evaluate_command(limit=3)
        result = report["results"]["space"]
        self.assertEqual(report["test_cases_count"], 1)
        self.assertEqual(result["retrieved"], ["Space Space Space", "Star Rescue", "Space Garden"])
        self.assertAlmostEqual(result["precision"], 2 / 3)
        self.assertAlmostEqual(result["recall"], 1.0)
        self.assertAlmostEqual(result["f1_score"], 0.8)
        # A relevant item outside the cutoff must not count.
        titles = ["miss", "relevant"]
        self.assertEqual(evaluation.precision_at_k(titles, {"relevant"}, k=1), 0.0)
        self.assertEqual(evaluation.recall_at_k(titles, ["relevant"], k=1), 0.0)
        self.assertEqual(evaluation.f1_score(0.0, 0.0), 0.0)


if __name__ == "__main__":
    unittest.main()
