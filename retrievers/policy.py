"""Essential functionality: fit the selector and run adaptive retrieval.

Optional optimisations: reuse vectors already in the dense index. For example,
an observed paragraph with ID 123 already has a MiniLM vector in row 123.
During training, encode each distinct question or query once for the pilot.
"""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from retrievers.base import retrieval_query, search_new
from retrievers.corpus import write_json
from retrievers.dense import encode


def state_features(dense, question_vector, query_vector, observed):
    """Combine question, query, and mean observed-passage vectors with a count."""
    evidence = np.zeros_like(question_vector)
    if observed:
        ids = np.asarray(observed, dtype=np.int64)
        evidence = dense.index.reconstruct_batch(ids).mean(axis=0)
    count = np.array([len(observed)], dtype=np.float32)
    return np.concatenate((question_vector, query_vector, evidence, count))


def train_policy(run_dir, backends):
    """Fit a logistic selector on unique winners and save it with its settings."""
    with (run_dir / "examples.jsonl").open(encoding="utf-8") as source:
        meta = json.loads(next(source))
        examples = [json.loads(line) for line in source if line.strip()]

    dense = backends["dense"]
    manifests = {name: backend.manifest for name, backend in backends.items()}
    dense.corpus.check_manifest(meta)
    if meta["backends"] != manifests:
        raise ValueError("The training examples came from different retrieval indexes")
    winners = [row for row in examples if row["status"] == "winner"]
    labels = [row["label"] for row in winners]
    counts = Counter(labels)
    if set(counts) != {"bm25", "dense"}:
        raise ValueError(f"Both backends need winning examples. Observed {dict(counts)}. Generate a larger pilot.")

    texts = list(dict.fromkeys(row[key] for row in winners for key in ("question", "query")))
    embeddings = dict(zip(texts, encode(dense.encoder, texts), strict=True))
    features = np.stack([
        state_features(dense, embeddings[row["question"]], embeddings[row["query"]], row["observed"])
        for row in winners
    ])
    classifier = LogisticRegression(max_iter=500)
    classifier.fit(features, labels)
    training = {
        **meta,
        "examples": len(examples),
        "states_by_status": dict(Counter(row["status"] for row in examples)),
        "action_counts": dict(counts),
        "training_loss": float(log_loss(labels, classifier.predict_proba(features), labels=classifier.classes_)),
        "classifier": "sklearn.linear_model.LogisticRegression",
        "classifier_settings": classifier.get_params(),
        "sklearn_version": sklearn.__version__,
    }
    with TemporaryDirectory(dir=run_dir, prefix="policy-") as scratch:
        path = Path(scratch) / "policy.joblib"
        joblib.dump({"classifier": classifier, "training": training}, path)
        path.replace(run_dir / "policy.joblib")
    write_json(run_dir / "training.json", training)
    return training


class AdaptiveRetriever:
    """Choose one search backend per round using only retrieved evidence."""

    def __init__(self, backends, classifier, settings):
        self.backends = backends
        self.dense = backends["dense"]
        self.classifier = classifier
        self.settings = settings

    @classmethod
    def load(cls, backends, path):
        """Load a local checkpoint and verify that its indexes are in use."""
        saved = joblib.load(path)
        manifests = {name: backend.manifest for name, backend in backends.items()}
        if saved["training"]["backends"] != manifests:
            raise ValueError("The checkpoint was trained against different retrieval indexes")
        return cls(backends, saved["classifier"], saved["training"]["settings"])

    def search(self, question, top_k=10, *, trace=None):
        """Collect new passages in discovery order and optionally trace each choice."""
        if top_k < 1 or not question.strip():
            return []
        evidence = []
        vectors = {question: encode(self.dense.encoder, [question])[0]}
        for round_number in range(1, self.settings["rounds"] + 1):
            query = retrieval_query(question, evidence, self.settings["query_strategy"])
            if query not in vectors:
                vectors[query] = encode(self.dense.encoder, [query])[0]
            observed = [hit["id"] for hit in evidence]
            features = state_features(self.dense, vectors[question], vectors[query], observed)
            values = self.classifier.predict_proba(features[None, :])[0]
            probabilities = dict(zip(self.classifier.classes_, map(float, values), strict=True))
            backend = max(("bm25", "dense"), key=probabilities.__getitem__)
            hits = search_new(self.backends[backend], query, self.settings["passages_per_round"], observed)
            evidence.extend(hits)
            if trace is not None:
                trace.append({
                    "round": round_number, "query": query, "backend": backend,
                    "probabilities": probabilities, "observed": observed,
                    "returned": [hit["id"] for hit in hits],
                })
        return evidence[:top_k]
