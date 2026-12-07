"""Essential functionality: label reachable states using missing-evidence recall.

Optional optimisations: reuse the initial rankings as the follow-up states.
For example, the BM25 ranking saved for round one is already the evidence
available after choosing BM25. There is no second execution of that action.
"""

import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from retrievers.base import retrieval_query, search_new
from retrievers.corpus import TRAIN_SHARDS, dataset_rows, normalize, read_json


def gold_ids(corpus, row):
    """Resolve each annotated title to its exact paragraph in this row."""
    titles = {normalize(title) for title in row["supporting_facts"]["title"]}
    matches = {title: set() for title in titles}
    context = row["context"]
    for title, sentences in zip(context["title"], context["sentences"], strict=True):
        title = normalize(title)
        if title in matches:
            matches[title].add(corpus.id_for(title, sentences))
    if not matches or any(len(ids) != 1 for ids in matches.values()):
        raise ValueError(f"Gold paragraph missing or ambiguous for question {row['id']}")
    return {next(iter(ids)) for ids in matches.values()}


def label_state(backends, query, observed, gold, passages_per_round):
    """Return the rankings and recall-based decision for one observed state."""
    missing = gold.difference(observed)
    decision = {"missing": sorted(missing), "rankings": {}, "hits": {}, "label": None, "status": "complete"}
    results = {}
    if not missing:
        return decision, results

    for name, retriever in backends.items():
        results[name] = search_new(retriever, query, passages_per_round, observed)
        ids = [hit["id"] for hit in results[name]]
        decision["rankings"][name] = ids
        decision["hits"][name] = len(missing.intersection(ids))

    best = max(decision["hits"].values())
    winners = [name for name, count in decision["hits"].items() if count == best]
    if best == 0:
        decision["status"] = "zero_gain"
    elif len(winners) > 1:
        decision["status"] = "tie"
    else:
        decision.update(status="winner", label=winners[0])
    return decision, results


def question_examples(backends, row, gold, settings):
    """Yield the empty state and distinct follow-up states after either action."""
    question = row["question"]
    evidence_batches = [[]]
    for round_number in range(1, settings["rounds"] + 1):
        next_batches = {}
        for evidence in evidence_batches:
            observed = [hit["id"] for hit in evidence]
            query = retrieval_query(question, evidence, settings["query_strategy"])
            decision, results = label_state(backends, query, observed, gold, settings["passages_per_round"])
            yield {
                "question_id": row["id"], "question": question, "query": query,
                "round": round_number, "observed": observed, **decision,
            }
            for ranking in results.values():
                accumulated = evidence + ranking
                next_batches[tuple(hit["id"] for hit in accumulated)] = accumulated
        evidence_batches = list(next_batches.values())


def generate_examples(run_dir, corpus, backends, limit, settings, data_dir=None):
    """Write a seeded Train-only pilot as one inspectable, self-contained JSONL file."""
    split = read_json(run_dir / "corpus" / "split.json")
    ids = split["train"]
    chosen = set(random.Random(split["seed"]).sample(ids, min(limit, len(ids))))
    header = {
        "settings": settings, "corpus_hash": corpus.manifest["corpus_hash"],
        "backends": {name: retriever.manifest for name, retriever in backends.items()},
        "questions": len(chosen), "seed": split["seed"],
    }
    columns = ["id", "question", "context", "supporting_facts"]
    found = set()
    examples = 0
    with TemporaryDirectory(dir=run_dir, prefix="examples-") as scratch:
        path = Path(scratch) / "examples.jsonl"
        with path.open("w", encoding="utf-8") as output:
            output.write(json.dumps(header, ensure_ascii=False) + "\n")
            for row in dataset_rows(TRAIN_SHARDS, columns, data_dir):
                if row["id"] not in chosen:
                    continue
                found.add(row["id"])
                for example in question_examples(backends, row, gold_ids(corpus, row), settings):
                    output.write(json.dumps(example, ensure_ascii=False) + "\n")
                    examples += 1
                if len(found) % 100 == 0:
                    print(f"Labeled states for {len(found):,} / {len(chosen):,} Train questions.", flush=True)
                if found == chosen:
                    break
        if found != chosen:
            raise ValueError("Some selected Train IDs are absent from the dataset")
        path.replace(run_dir / "examples.jsonl")
    return {"questions": len(found), "examples": examples}
