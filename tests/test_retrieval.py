"""Essential functionality: exercise the retrieval stages on local fixtures.

Optional optimisations: none. A tiny encoder makes dense results verifiable
by direct dot products and keeps these tests independent of model downloads.
"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from retrievers.bm25 import BM25Retriever, build_bm25
from retrievers.corpus import Corpus, build_passages, write_json
from retrievers.dense import DenseRetriever, build_dense
from retrievers.oracle import gold_ids, label_state, question_examples
from retrievers.policy import AdaptiveRetriever, train_policy


class TinyEncoder:
    def get_embedding_dimension(self):
        return 3

    def encode(self, texts, **kwargs):
        return np.array([
            [1, 0, 0] if "eastport" in text.lower() else
            [0, 1, 0] if "norland" in text.lower() else [0, 0, 1]
            for text in texts
        ], dtype=np.float32)


class FixedRetriever:
    def __init__(self, ids, **attributes):
        self.ids = ids
        self.calls = []
        self.__dict__.update(attributes)

    def search(self, question, top_k=10):
        self.calls.append((question, top_k))
        return [{"id": i, "title": f"Passage {i}", "text": "fixture"} for i in self.ids[:top_k]]


FIXTURE = {
    "title": ["Eastport", "Eastport", "Norland"],
    "sentences": [["Harbour"], ["Different paragraph"], ["Capital city"]],
}
SETTINGS = {"rounds": 2, "passages_per_round": 1, "query_strategy": "question"}


def fixture_corpus(directory, contexts):
    directory.mkdir()
    manifest = build_passages(directory / "passages.sqlite", contexts)
    write_json(directory / "manifest.json", manifest)
    return Corpus(directory)


class CorpusTests(unittest.TestCase):
    def test_ids_stable_and_title_variants_kept(self):
        duplicate = {"title": [" Eastport "], "sentences": [[" Harbour "]]}
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            with fixture_corpus(root / "first", [FIXTURE, duplicate]) as first:
                with fixture_corpus(root / "second", [duplicate, FIXTURE]) as second:
                    self.assertEqual(len(first), 3)
                    self.assertEqual(list(first), list(second))
                    self.assertEqual(first.manifest, second.manifest)
                    harbour = first.id_for("Eastport", ["Harbour"])
                    other = first.id_for("Eastport", ["Different paragraph"])
                    self.assertNotEqual(harbour, other)

    def test_gold_maps_to_source_variant(self):
        with tempfile.TemporaryDirectory() as scratch:
            with fixture_corpus(Path(scratch) / "corpus", [FIXTURE]) as corpus:
                row = {
                    "id": "fixture",
                    "context": {"title": ["Eastport"], "sentences": [["Harbour"]]},
                    "supporting_facts": {"title": ["Eastport"], "sent_id": [99]},
                }
                self.assertEqual(gold_ids(corpus, row), {corpus.id_for("Eastport", ["Harbour"])})


class IndexTests(unittest.TestCase):
    def setUp(self):
        self.scratch = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(self.scratch)
        self.corpus = self.enterContext(fixture_corpus(self.root / "corpus", [FIXTURE]))

    def test_bm25_reopens_and_handles_literal_terms(self):
        target = self.root / "bm25"
        manifest = build_bm25(self.corpus, target)
        retriever = BM25Retriever(self.corpus, target)
        self.assertEqual(manifest["passages"], len(self.corpus))
        hits = retriever.search('"Harbour"?')
        self.assertEqual([hit["id"] for hit in hits], [self.corpus.id_for("Eastport", ["Harbour"])])
        self.assertEqual(retriever.search("unmatchabletoken"), [])
        with self.assertRaisesRegex(ValueError, "hashes differ"):
            with fixture_corpus(self.root / "different", [{"title": ["Other"], "sentences": [["text"]]}]) as other:
                BM25Retriever(other, target)

    def test_dense_matches_direct_dot_products(self):
        target = self.root / "dense"
        encoder = TinyEncoder()
        build_dense(self.corpus, target, batch_size=2, encoder=encoder)
        retriever = DenseRetriever(self.corpus, target, encoder=encoder)
        results = retriever.search("Norland")
        self.assertEqual(results[0]["title"], "Norland")
        vectors = encoder.encode([f"{passage['title']} {passage['text']}" for passage in self.corpus])
        expected = vectors @ encoder.encode(["Norland"])[0]
        for passage in results:
            self.assertAlmostEqual(passage["score"], expected[passage["id"]])
        self.assertEqual(retriever.search(" "), [])
        with self.assertRaisesRegex(ValueError, "hashes differ"):
            with fixture_corpus(self.root / "other", [{"title": ["Other"], "sentences": [["text"]]}]) as other:
                DenseRetriever(other, target, encoder=encoder)

    def test_trained_policy_reloads_without_training_examples(self):
        directory = self.root / "dense"
        encoder = TinyEncoder()
        build_dense(self.corpus, directory, encoder=encoder)
        dense = DenseRetriever(self.corpus, directory, encoder=encoder)
        bm25 = FixedRetriever([0, 1, 2], manifest={"backend": "bm25"})
        backends = {"bm25": bm25, "dense": dense}
        example_file = self.root / "examples.jsonl"
        header = {
            "settings": SETTINGS, "corpus_hash": self.corpus.manifest["corpus_hash"],
            "backends": {name: backend.manifest for name, backend in backends.items()},
        }
        examples = [
            {"question": "Eastport", "query": "Eastport", "observed": [], "status": "winner", "label": "bm25"},
            {"question": "Norland", "query": "Norland", "observed": [0], "status": "winner", "label": "dense"},
            {"status": "tie", "label": None},
        ]
        example_file.write_text("\n".join(map(json.dumps, [header, *examples])), encoding="utf-8")
        training = train_policy(self.root, backends)
        self.assertEqual(training["action_counts"], {"bm25": 1, "dense": 1})
        self.assertGreater(training["training_loss"], 0)
        example_file.unlink()
        retriever = AdaptiveRetriever.load(backends, self.root / "policy.joblib")
        self.assertEqual(len(retriever.search("Eastport")), 2)


class OracleTests(unittest.TestCase):
    def test_ranks_new_hits_and_distinguishes_outcomes(self):
        backends = {"bm25": FixedRetriever([1, 3, 4]), "dense": FixedRetriever([1, 2, 5])}
        decision, _ = label_state(backends, "same query", [1], {1, 3, 4}, 2)
        self.assertEqual(decision["rankings"], {"bm25": [3, 4], "dense": [2, 5]})
        self.assertEqual(decision["label"], "bm25")
        self.assertEqual(backends["bm25"].calls, backends["dense"].calls)
        tie, _ = label_state(backends, "question", [1], {2, 3}, 1)
        zero, _ = label_state(backends, "question", [1], {99}, 1)
        done, _ = label_state(backends, "question", [1], {1}, 1)
        self.assertEqual([tie["status"], zero["status"], done["status"]], ["tie", "zero_gain", "complete"])
        self.assertIsNone(tie["label"])

    def test_second_round_states_come_from_actual_retrieval(self):
        backends = {"bm25": FixedRetriever([1, 3]), "dense": FixedRetriever([2, 4])}
        settings = {**SETTINGS, "query_strategy": "title"}
        rows = list(question_examples(backends, {"id": "example", "question": "question"}, {3, 4}, settings))
        self.assertEqual([row["observed"] for row in rows], [[], [1], [2]])
        self.assertEqual([row["query"] for row in rows], ["question", "question Passage 1", "question Passage 2"])

    def test_adaptive_dispatch_and_budget(self):
        class StubPolicy:
            classes_ = ["bm25", "dense"]

            def predict_proba(self, features):
                return [[0.8, 0.2]] if features[0, -1] == 0 else [[0.1, 0.9]]

        bm25 = FixedRetriever([1, 2, 3])
        index = SimpleNamespace(reconstruct_batch=lambda ids: np.zeros((len(ids), 3), dtype=np.float32))
        dense = FixedRetriever([1, 4, 5], encoder=TinyEncoder(), index=index)
        retriever = AdaptiveRetriever({"bm25": bm25, "dense": dense}, StubPolicy(), {**SETTINGS, "passages_per_round": 2})
        trace = []
        hits = retriever.search("question", top_k=3, trace=trace)
        self.assertEqual([hit["id"] for hit in hits], [1, 2, 4])
        self.assertEqual([step["backend"] for step in trace], ["bm25", "dense"])
        self.assertEqual(trace[1]["returned"], [4, 5])
        self.assertEqual(bm25.calls, [("question", 2)])
        self.assertEqual(dense.calls, [("question", 4)])


if __name__ == "__main__":
    unittest.main()
