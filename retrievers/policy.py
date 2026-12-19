from pathlib import Path
import json
import numpy as np
from tqdm import tqdm
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from retrievers.oracle import TRAINING_DATA_PATH, build_query, retrieve_new_ids

MODELS_PATH = Path("models")


def load_training_data(path=TRAINING_DATA_PATH):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def state_features(question, query, observed_ids, dense):
    question_vec = dense.query_vector(question)
    query_vec = dense.query_vector(query)
    if observed_ids:
        #reuse the same passage vectors stored in the index
        ids = np.asarray(observed_ids, dtype=np.int64)
        evidence_vec = dense.index.reconstruct_batch(ids).mean(axis=0)
    else:
        evidence_vec = np.zeros_like(question_vec)

    return np.concatenate([question_vec, query_vec, evidence_vec, np.array([len(observed_ids)], dtype=np.float32)])


def train_classifier(X, y):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    )
    model.fit(X, y)
    return model


def train_policies(dense, train_sizes, path=TRAINING_DATA_PATH):
    examples = load_training_data(path)
    X = np.stack([
        state_features(example["question"], example["query"], example["observed_ids"], dense)
        for example in tqdm(examples, desc="Generating features")
    ])
    retrieval_labels = np.array([example["label"] or "" for example in examples])
    stopping_labels = np.array([int(example["answerable"]) for example in examples])

    #smaller runs use the first questions from the same training set
    questions = dict.fromkeys(example["question"] for example in examples)
    positions = {question: i for i, question in enumerate(questions)}
    question_positions = np.array([positions[example["question"]] for example in examples])
    models = {}
    for size in train_sizes:
        print(f"Training policies on {size} questions", flush=True)
        train = question_positions < size
        retrieval_train = train & (retrieval_labels != "")
        stopping_model = train_classifier(X[train], stopping_labels[train])
        retrieval_model = train_classifier(X[retrieval_train], retrieval_labels[retrieval_train])
        models[size] = stopping_model, retrieval_model
    return models


def save_policies(stopping_model, retrieval_model, suffix=""):
    MODELS_PATH.mkdir(exist_ok=True)
    joblib.dump(stopping_model, MODELS_PATH / f"stopping{suffix}.joblib")
    joblib.dump(retrieval_model, MODELS_PATH / f"retrieval{suffix}.joblib")


def load_policies(suffix=""):
    return (
        joblib.load(MODELS_PATH / f"stopping{suffix}.joblib"),
        joblib.load(MODELS_PATH / f"retrieval{suffix}.joblib")
    )


def predict_action(features, stopping_model, retrieval_model, threshold=0.5, link_available=True):
    X = features.reshape(1, -1)
    answer_prob = stopping_model.predict_proba(X)[0, 1]
    if threshold is not None and answer_prob >= threshold:
        return "answer", answer_prob
    action = retrieval_model.predict(X)[0]
    if action == "link" and not link_available:
        scores = zip(retrieval_model.classes_, retrieval_model.predict_proba(X)[0])
        action, _ = max((item for item in scores if item[0] != "link"), key=lambda item: item[1])
    return action, answer_prob


class AdaptiveRetriever:
    def __init__(self, corpus, bm25, dense, stopping_model, retrieval_model, links=None):
        self.corpus = corpus
        self.bm25 = bm25
        self.dense = dense
        self.stopping_model = stopping_model
        self.retrieval_model = retrieval_model
        self.links = links

    def search(self, question, top_k=5, max_hops=3, threshold=0.5, method=None, query_builder=build_query):
        observed_ids = set()
        retrieved_ids = []
        trace = []
        noHops = 0

        for hop in range(max_hops + 1):
            observed_passages = [self.corpus.get(id) for id in sorted(observed_ids)]
            query = query_builder(question, observed_passages)
            link_ids = self.links.candidate_ids(observed_ids) if self.links else set()
            if method is None:
                features = state_features(question, query, sorted(observed_ids), self.dense)
                action, answer_prob = predict_action(
                    features, self.stopping_model, self.retrieval_model, threshold, bool(link_ids)
                )
                answer_prob = float(answer_prob)
            else:
                action, answer_prob = method, None

            step = {
                "hop": hop,
                "query": query,
                "observed_ids": sorted(observed_ids),
                "answer_prob": answer_prob,
                "action": action,
                "returned_ids": [],
                "searched": False
            }
            trace.append(step)

            if action == "answer":
                stop_reason = "answer"
                break
            if hop == max_hops:
                stop_reason = "max_hops"
                break

            if action == "link":
                new_ids = self.links.rank_ids(query, link_ids, top_k)
            else:
                retriever = self.bm25 if action == "bm25" else self.dense
                new_ids = retrieve_new_ids(retriever, query, observed_ids, top_k)
            noHops += 1
            step["searched"] = True
            step["returned_ids"] = new_ids
            if not new_ids:
                stop_reason = "no_new_passages"
                break
            observed_ids.update(new_ids)
            retrieved_ids.extend(new_ids)

        return {
            "passages": [self.corpus.get(id) for id in retrieved_ids],
            "trace": trace,
            "stop_reason": stop_reason,
            "noHops": noHops
        }
