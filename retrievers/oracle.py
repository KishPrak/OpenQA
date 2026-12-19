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
def label_state(question, observed_ids, gold_ids, corpus, bm25, dense, top_k=5, terminal=False,
                links=None, previous=None):
    observed = sorted(observed_ids)
    observed_passages = [corpus.get(id) for id in observed]
    query = build_query(question, observed_passages)
    missing_ids = set(gold_ids) - observed_ids

    state = {
        "question": question,
        "query": query,
        "observed_ids": observed,
        "gold_ids": sorted(gold_ids),
        "answerable": not missing_ids,
        "label": None
    }
    if terminal:
        return state

    cached = previous.get(tuple(observed)) if previous else None
    if cached and cached["query"] == query:
        candidates = {method: cached[f"{method}_ids"] for method in ("bm25", "dense")}
    else:
        candidates = {
            "bm25": retrieve_new_ids(bm25, query, observed_ids, top_k),
            "dense": retrieve_new_ids(dense, query, observed_ids, top_k)
        }
    if links is not None:
        candidates["link"] = links.rank_ids(query, links.candidate_ids(observed_ids), top_k)

    rewards = {method: len(set(ids) & missing_ids) for method, ids in candidates.items()}
    best = max(rewards.values())
    winners = [method for method, reward in rewards.items() if reward == best]
    if best and len(winners) == 1:
        state["label"] = winners[0]
    for method, ids in candidates.items():
        state[f"{method}_ids"] = ids
        state[f"{method}_reward"] = rewards[method]
    if previous is not None:
        previous[tuple(observed)] = state
    return state


def gen_training_data(question, observed_ids, gold_ids, corpus, bm25, dense, noHops=0,
                      links=None, previous=None, top_k=5, max_hops=3):
    terminal = should_stop(observed_ids, gold_ids, noHops, max_hops)
    state = label_state(question, observed_ids, gold_ids, corpus, bm25, dense, top_k, terminal, links, previous)
    state["noHops"] = noHops
    state["terminal"] = terminal
    if terminal:
        return [state]

    examples = [state]
    methods = ("bm25", "dense", "link") if links is not None else ("bm25", "dense")
    for method in methods:
        new_ids = set(state[f"{method}_ids"]) - observed_ids
        if not new_ids:
            continue
        examples.extend(gen_training_data(
            question, observed_ids | new_ids, gold_ids, corpus, bm25, dense, noHops + 1,
            links, previous, top_k, max_hops
        ))
    return examples


def build_training_dataset(corpus, bm25, dense, limit=100, questions=None, links=None,
                           path=TRAINING_DATA_PATH, previous_path=None, top_k=5, max_hops=3):
    gold_passages = load_gold_passages()
    if questions is None:
        questions = list(islice(gold_passages, limit))

    #the ablation can reuse search results for states visited by the original oracle
    previous = {}
    if previous_path is not None:
        with open(previous_path, encoding="utf-8") as f:
            for line in f:
                state = json.loads(line)
                if "bm25_ids" in state:
                    previous.setdefault(state["question"], {})[tuple(state["observed_ids"])] = state

    with open(path, "w", encoding="utf-8") as f:
        for question in tqdm(questions, desc="Labelling retrieval states"):
            examples = gen_training_data(
                question, set(), set(gold_passages[question]), corpus, bm25, dense,
                links=links, previous=previous.get(question), top_k=top_k, max_hops=max_hops
            )
            for example in examples:
                f.write(json.dumps(example) + "\n")
