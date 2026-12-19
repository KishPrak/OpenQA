import unittest
from unittest.mock import patch

from evaluate import coverage_losses, evaluate_handoffs, question_splits, tune_stopping
from retrievers.policy import AdaptiveRetriever

BATHURST = "What is the length of the track where the 2013 Liqui Moly Bathurst 12 Hour was staged?"


class Retriever:
    def __init__(self, ids):
        self.ids = ids

    def search(self, query, top_k):
        return [{"id": id} for id in self.ids[:top_k]]


class RetrievalTests(unittest.TestCase):
    def test_bathurst_handoff(self):
        corpus = {
            id: {"id": id, "title": title, "sentences": []}
            for id, title in [
                (100, "2014 Liqui Moly Bathurst 12 Hour"), (98, "2015 Liqui Moly Bathurst 12 Hour"),
                (95, "2016 Liqui Moly Bathurst 12 Hour"), (97, "2013 Liqui Moly Bathurst 12 Hour"),
                (99, "2017 Liqui Moly Bathurst 12 Hour"), (92, "2016 Intercontinental GT Challenge"),
                (96, "2017 Intercontinental GT Challenge"), (94, "2018 Intercontinental GT Challenge"),
                (93, "Bathurst 12 Hour"), (91, "Mount Panorama Circuit")
            ]
        }
        sparse = Retriever([92, 96, 94, 93, 91])
        dense = Retriever([100, 98, 95, 97, 99])
        adaptive = AdaptiveRetriever(corpus, sparse, dense, None, None)
        with patch("retrievers.policy.state_features"), patch("retrievers.policy.predict_action") as predict:
            predict.side_effect = [("dense", 0.0), ("bm25", 0.052), ("answer", 0.863)]
            result = adaptive.search(BATHURST)

        self.assertEqual(result["stop_reason"], "answer")
        self.assertEqual(result["noHops"], 2)
        self.assertEqual([p["id"] for p in result["passages"]], dense.ids + sparse.ids)
        self.assertEqual([step["searched"] for step in result["trace"]], [True, True, False])

    def test_empty_search_counts_as_one_hop(self):
        adaptive = AdaptiveRetriever({}, Retriever([]), None, None, None)
        result = adaptive.search("question", method="bm25")
        self.assertEqual(result["stop_reason"], "no_new_passages")
        self.assertEqual(result["noHops"], 1)
        self.assertEqual(result["passages"], [])

    def test_hop_limit_does_not_call_retriever_again(self):
        corpus = {1: {"id": 1, "title": "One", "sentences": []}}
        adaptive = AdaptiveRetriever(corpus, Retriever([1]), None, None, None)
        result = adaptive.search("question", method="bm25", max_hops=1)
        self.assertEqual(result["noHops"], 1)
        self.assertEqual(result["stop_reason"], "max_hops")
        self.assertFalse(result["trace"][-1]["searched"])

    def test_question_splits_are_disjoint_and_nested(self):
        rows = [{"id": str(id), "question": f"question {id}"} for id in range(12)]
        rows.append({"id": "duplicate", "question": "question 0"})
        large = question_splits(rows, 8, 2, 2)
        small = question_splits(reversed(rows), 2, 2, 2)
        self.assertEqual(small["report"], large["report"])
        self.assertEqual(small["tuning"], large["tuning"])
        self.assertEqual(small["train"], large["train"][:2])
        self.assertEqual(len({row["question"] for rows in large.values() for row in rows}), 12)

    def test_tuned_stop_preserves_complete_evidence(self):
        row = {"id": "q", "question": "question"}
        passages = [{"id": 1, "title": "One"}, {"id": 2, "title": "Two"}]
        trace = [
            {"answer_prob": 0.88, "returned_ids": [1], "searched": True},
            {"answer_prob": 0.95, "returned_ids": [2], "searched": True},
            {"answer_prob": 0.99, "returned_ids": [], "searched": False}
        ]
        runs = [(row, {"stop_reason": "max_hops", "trace": trace, "passages": passages}, {1})]
        threshold, _ = tune_stopping(runs)
        self.assertEqual(threshold, 0.9)
        fixed = evaluate_handoffs(runs)
        tuned = evaluate_handoffs(runs, threshold)
        self.assertEqual(coverage_losses(fixed, tuned), [])
        self.assertEqual(tuned[0]["noHops"], 1)
        self.assertEqual(tuned[0]["observedPassages"], passages[:1])
        self.assertEqual(coverage_losses(fixed, evaluate_handoffs(runs, 0.85)), ["q"])


if __name__ == "__main__":
    unittest.main()
