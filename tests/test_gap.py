"""Tests for the missing-information query step and the switchable retriever.

Everything runs on stubs (a fake LLM, fixed-ranking retrievers and patched
policy models), so no download, model or API key is needed.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from evaluate import evaluate_handoffs
from gap_experiment import step_statistics, with_llm_stop
from retrievers.gap import (
    BudgetExceeded, CachedLLM, QueryMemory, build_prompt, choose_query, read_plan, ungrounded_terms,
)
from retrievers.gap_search import GapAdaptiveRetriever, check_modes
from retrievers.policy import AdaptiveRetriever

QUESTION = "Were the directors of Jaws and Titanic born in the same country?"

CORPUS = {
    id: {"id": id, "title": title, "sentences": [text]}
    for id, title, text in [
        (1, "Jaws (film)", "Jaws is a 1975 film directed by Steven Spielberg."),
        (2, "Titanic (1997 film)", "Titanic is a 1997 film directed by James Cameron."),
        (3, "Steven Spielberg", "Steven Spielberg was born in Cincinnati, Ohio."),
        (4, "James Cameron", "James Cameron was born in Kapuskasing, Ontario."),
        (5, "Shark", "Sharks are fish."),
        (6, "Ohio", "Ohio is a state."),
    ]
}


class Recorder:
    """Fixed-ranking retriever that records every query it receives."""

    def __init__(self, ids):
        self.ids = ids
        self.queries = []

    def search(self, query, top_k):
        self.queries.append(query)
        return [{"id": id} for id in self.ids[:top_k]]


def fake_policy_features(question, query, observed_ids, dense):
    # The patched policy only needs to know how many passages were seen.
    return np.array([len(observed_ids)], dtype=np.float32)


def fake_policy_action(features, stopping_model, retrieval_model, threshold=0.5, link_available=True):
    # Dense on the first hop, BM25 afterwards; stop probability grows with evidence.
    return ("dense" if features[0] == 0 else "bm25"), 0.1 * features[0]


def policy_patches():
    """Patch the trained models in both retriever modules the same way."""
    return [
        patch("retrievers.policy.state_features", fake_policy_features),
        patch("retrievers.policy.predict_action", fake_policy_action),
        patch("retrievers.gap_search.state_features", fake_policy_features),
        patch("retrievers.gap_search.predict_action", fake_policy_action),
    ]


def run_with_patches(function):
    patches = policy_patches()
    for item in patches:
        item.start()
    try:
        return function()
    finally:
        for item in patches:
            item.stop()


def fake_llm(reply):
    """CachedLLM around a function that always returns the given reply."""
    prompts = []

    def generate(prompt):
        prompts.append(prompt)
        return json.dumps(reply) if isinstance(reply, dict) else reply

    llm = CachedLLM(generate, "fake")
    llm.prompts = prompts
    return llm


GOOD_REPLY = {
    "sufficient": False,
    "missing_information": "birthplace of Steven Spielberg and James Cameron",
    "queries": ["Where was Steven Spielberg born?", "Where was James Cameron born?"],
    "backend": "dense",
}


def make(query_mode="question", select_mode="policy", llm=None, bm25_ids=(3, 4, 5, 6), dense_ids=(1, 2)):
    """A GapAdaptiveRetriever over the tiny corpus with recording retrievers."""
    return GapAdaptiveRetriever(CORPUS, Recorder(list(bm25_ids)), Recorder(list(dense_ids)), None, None,
                                llm=llm, query_mode=query_mode, select_mode=select_mode)


class ParsingTests(unittest.TestCase):
    def test_reads_fenced_json_and_bad_output(self):
        plan = read_plan("```json\n" + json.dumps(GOOD_REPLY) + "\n```")
        self.assertTrue(plan["parsed"])
        self.assertEqual(plan["queries"][0], "Where was Steven Spielberg born?")
        self.assertEqual(plan["backend"], "dense")
        self.assertFalse(read_plan("not json")["parsed"])
        self.assertIsNone(read_plan('{"backend": "google"}')["backend"])

    def test_link_option_only_when_offered(self):
        passages = [CORPUS[1]]
        self.assertIn('"link"', build_prompt("gap", QUESTION, passages, [], offer_link=True))
        self.assertNotIn('"link"', build_prompt("gap", QUESTION, passages, [], offer_link=False))
        self.assertNotIn("missing", build_prompt("rewrite", QUESTION, passages, []))


class GroundingAndMemoryTests(unittest.TestCase):
    def test_flags_invented_names_only(self):
        passages = [CORPUS[1], CORPUS[2]]
        self.assertEqual(ungrounded_terms("Where was Steven Spielberg born?", QUESTION, passages), [])
        self.assertEqual(ungrounded_terms("Where was Ridley Scott born?", QUESTION, passages), ["Ridley", "Scott"])

    def test_memory_and_choice_skip_repeats(self):
        memory = QueryMemory()
        memory.add("Where was Steven Spielberg born?")
        self.assertTrue(memory.seen("where was steven spielberg born"))
        query, status = choose_query(read_plan(json.dumps(GOOD_REPLY)), memory, QUESTION, [CORPUS[1], CORPUS[2]])
        self.assertEqual((query, status), ("Where was James Cameron born?", "ok"))


class CachedLLMTests(unittest.TestCase):
    def test_cache_file_and_budget(self):
        calls = []
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "cache.jsonl"
            llm = CachedLLM(lambda p: calls.append(p) or "{}", "m", cache_path=path, max_calls=1)
            llm("a")
            llm("a")
            self.assertEqual((llm.api_calls, llm.cache_hits), (1, 1))
            with self.assertRaises(BudgetExceeded):
                llm("b")
            reloaded = CachedLLM(lambda p: calls.append(p) or "{}", "m", cache_path=path)
            reloaded("a")
            self.assertEqual((reloaded.api_calls, len(calls)), (0, 1))


class RetrieverTests(unittest.TestCase):
    def test_baseline_setting_matches_original_retriever(self):
        def both():
            original = AdaptiveRetriever(CORPUS, Recorder([3, 4, 5, 6]), Recorder([1, 2]), None, None)
            wrapped = make()
            return (original.search(QUESTION, top_k=2, threshold=None),
                    wrapped.search(QUESTION, top_k=2, threshold=None), original, wrapped)

        expected, actual, original, wrapped = run_with_patches(both)
        self.assertEqual([p["id"] for p in actual["passages"]], [p["id"] for p in expected["passages"]])
        self.assertEqual([s["action"] for s in actual["trace"]], [s["action"] for s in expected["trace"]])
        self.assertEqual((actual["stop_reason"], actual["noHops"]), (expected["stop_reason"], expected["noHops"]))
        self.assertEqual(wrapped.bm25.queries, original.bm25.queries)

    def test_gap_mode_changes_only_the_search_query(self):
        llm = fake_llm(GOOD_REPLY)
        retriever = make("gap", llm=llm)
        result = run_with_patches(lambda: retriever.search(QUESTION, top_k=2, threshold=None))
        trace = result["trace"]
        self.assertEqual(trace[0]["query"].strip(), QUESTION)
        self.assertEqual(trace[1]["query"], "Where was Steven Spielberg born?")
        self.assertIn("Jaws (film)", trace[1]["policy_query"])
        self.assertEqual(trace[1]["action"], "bm25")
        self.assertEqual(retriever.bm25.queries[0], "Where was Steven Spielberg born?")
        # One LLM call per searching hop after hop 0 (hops 1 and 2), none on the final hop.
        self.assertEqual(len(llm.prompts), 2)
        self.assertEqual(trace[2]["query"], "Where was James Cameron born?")

    def test_gap_select_mode_uses_suggestion_and_ignores_impossible_links(self):
        retriever = make("question", "gap", llm=fake_llm(GOOD_REPLY), dense_ids=(1, 2, 3, 4, 5, 6))
        trace = run_with_patches(lambda: retriever.search(QUESTION, top_k=2, threshold=None))["trace"]
        self.assertEqual((trace[1]["policy_action"], trace[1]["action"]), ("bm25", "dense"))
        linker = make("question", "gap", llm=fake_llm({**GOOD_REPLY, "backend": "link"}))
        trace = run_with_patches(lambda: linker.search(QUESTION, top_k=2, threshold=None))["trace"]
        self.assertEqual((trace[1]["action"], trace[1]["action_status"]), ("bm25", "no_link_targets"))

    def test_falls_back_on_hallucination_parse_failure_and_budget(self):
        invented = make("gap", llm=fake_llm({**GOOD_REPLY, "queries": ["Where was Ridley Scott born?"]}))
        trace = run_with_patches(lambda: invented.search(QUESTION, top_k=2, threshold=None))["trace"]
        self.assertEqual(trace[1]["query_status"], "all_ungrounded")
        self.assertEqual(trace[1]["query"], trace[1]["policy_query"])
        broken = make("gap", llm=fake_llm("oops"))
        trace = run_with_patches(lambda: broken.search(QUESTION, top_k=2, threshold=None))["trace"]
        self.assertEqual(trace[1]["query_status"], "parse_failed")
        capped = make("gap", llm=CachedLLM(lambda p: json.dumps(GOOD_REPLY), "fake", max_calls=0))
        trace = run_with_patches(lambda: capped.search(QUESTION, top_k=2, threshold=None))["trace"]
        self.assertEqual(trace[1]["query_status"], "budget")

    def test_oracle_gap_searches_missing_gold_title(self):
        retriever = make("oracle_gap")
        trace = run_with_patches(lambda: retriever.search(QUESTION, top_k=2, threshold=None, gold_ids={1, 3}))["trace"]
        self.assertEqual(trace[1]["query"], "Steven Spielberg")

    def test_invalid_combinations_are_rejected(self):
        with self.assertRaises(ValueError):
            check_modes("rewrite", "gap", llm=object())
        with self.assertRaises(ValueError):
            check_modes("gap", "policy", llm=None)


class ExperimentTests(unittest.TestCase):
    def test_llm_stop_replays_at_first_sufficient_hop(self):
        llm = fake_llm({**GOOD_REPLY, "sufficient": True})
        retriever = make("gap", llm=llm)
        row = {"id": "q", "question": QUESTION}
        result = run_with_patches(lambda: retriever.search(QUESTION, top_k=2, threshold=None))
        runs = [(row, result, {3, 4})]
        fixed = evaluate_handoffs(runs)[0]
        stopped = evaluate_handoffs(with_llm_stop(runs), 0.5)[0]
        self.assertEqual(fixed["noHops"], 3)
        self.assertEqual((stopped["noHops"], stopped["stop_reason"]), (1, "answer"))
        stats = step_statistics(runs)
        self.assertEqual(stats["query_status"], {"llm_says_sufficient": 2})


if __name__ == "__main__":
    unittest.main()
