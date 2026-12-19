import json
from retrievers.corpus import parquet_to_rows, Corpus
from pathlib import Path
from tqdm import tqdm
from itertools import islice

GOLD_PASSAGES_PATH = Path("data/gold_passages.json")
TRAINING_DATA_PATH = Path("data/training_examples.jsonl")
CORPUS_PATH = "data/passages.sqlite"

#query : passage_ids
def build_gold_ids():
    corpus = Corpus(CORPUS_PATH)
    gold_passages = {}
    for row in parquet_to_rows(columns_wanted=["question", "supporting_facts", "context"]):
        gold_passage_ids = []
        for passage_title in set(row["supporting_facts"]["title"]):
            passage_pos = row["context"]["title"].index(passage_title)
            passage = row["context"]["sentences"][passage_pos]
            passage_id = corpus.id_for(passage_title,passage)
            gold_passage_ids.append(passage_id)

        gold_passages[row["question"]] = gold_passage_ids
    with open(GOLD_PASSAGES_PATH, "w") as f:
        json.dump(gold_passages, f)

#returns a dictionary question:[gold_ids]
def load_gold_passages():
    with open(GOLD_PASSAGES_PATH, "r") as f:
        return json.load(f)

def build_query(question, observed_passages):
    titles = [p["title"] for p in observed_passages]
    return question + " " + " ".join(titles)

def retrieve_new_ids(retriever, query, observed_ids, top_k):
    results = retriever.search(query,top_k=top_k + len(observed_ids))
    new_ids = [p["id"] for p in results if p["id"] not in observed_ids]
    return new_ids[:top_k]

def should_stop(observed_ids, gold_ids, noHops, max_hops=3):
    missing_ids = set(gold_ids) - set(observed_ids)

    return not missing_ids or noHops >= max_hops

#the encoder input space is small so what I'm passing in is question + fetched queries titles
def label_state(question, observed_ids, gold_ids, corpus, bm25, dense, top_k=5, terminal=False):
    observed_passages = [corpus.get(id) for id in sorted(observed_ids)]
    query = build_query(question, observed_passages)
    missing_ids = set(gold_ids) - observed_ids

    state = {
        "question": question,
        "query": query,
        "observed_ids": sorted(observed_ids),
        "gold_ids": sorted(gold_ids),
        "answerable": not missing_ids,
        "label": None
    }

    if terminal:
        return state

    bm25_ids = retrieve_new_ids(bm25, query, observed_ids, top_k)
    dense_ids = retrieve_new_ids(dense, query, observed_ids, top_k)

    missing_ids = set(gold_ids) - observed_ids
    answerable = False
    if not missing_ids:
        answerable = True

    bm25_reward = len(set(bm25_ids) & missing_ids)
    dense_reward = len(set(dense_ids) & missing_ids)

    if bm25_reward > dense_reward:
        label = "bm25"
    elif dense_reward > bm25_reward:
        label = "dense"
    else:
        label = None

    return {
        "question": question,
        "query": query,
        "observed_ids": sorted(observed_ids),
        "gold_ids": sorted(gold_ids),
        "bm25_ids": bm25_ids,
        "dense_ids": dense_ids,
        "bm25_reward": bm25_reward,
        "dense_reward": dense_reward,
        "label": label,
        "answerable":answerable
    }


def gen_training_data(question, observed_ids, gold_ids, corpus, bm25, dense, noHops=0):
    terminal = should_stop(observed_ids, gold_ids, noHops)
    state = label_state(question, observed_ids, gold_ids,corpus, bm25, dense, terminal=terminal)
    state["noHops"] = noHops
    state["terminal"] = terminal
    if terminal:
        return [state]
    examples = [state]
    for method in ["bm25", "dense"]:
        new_ids = set(state[f"{method}_ids"]) - observed_ids
        if not new_ids:
            continue
        next_observed = observed_ids | new_ids
        examples.extend(
            gen_training_data(question, next_observed, gold_ids, corpus, bm25, dense, noHops + 1)
        )
    return examples


def build_training_dataset(corpus, bm25, dense, limit=100, questions=None):
    gold_passages = load_gold_passages()
    if questions is None:
        questions = list(islice(gold_passages, limit))
    with open(TRAINING_DATA_PATH, "w", encoding="utf-8") as f:
        for question in tqdm(questions, desc="Labelling retrieval states"):
            examples = gen_training_data(
                question,
                set(),
                set(gold_passages[question]),
                corpus,
                bm25,
                dense
            )
            for example in examples:
                f.write(json.dumps(example) + "\n")
