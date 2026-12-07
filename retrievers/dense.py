"""Essential functionality: frozen MiniLM encoding and exact FAISS retrieval.

Optional optimisations: batch corpus encoding and persist the Flat index. A
restart opens the existing vectors instead of re-encoding 509,300 paragraphs.
The policy can also read vector 123 from this index for evidence passage 123.
"""

from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

import faiss
import numpy as np
import torch

from retrievers.corpus import read_json, write_json


MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def load_encoder(device="auto"):
    """Load the same encoder revision for build, training, and inference."""
    from huggingface_hub import try_to_load_from_cache
    from sentence_transformers import SentenceTransformer

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    cached = try_to_load_from_cache(MODEL, "model.safetensors", revision=MODEL_REVISION)
    source = str(Path(cached).parent) if isinstance(cached, str) else MODEL
    return SentenceTransformer(source, revision=MODEL_REVISION, device=device)


def encode(model, texts, batch_size=64):
    """Convert text into normalized, contiguous float32 search vectors."""
    vectors = model.encode(
        texts, batch_size=batch_size, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False,
    )
    return np.ascontiguousarray(vectors, dtype=np.float32)


def build_dense(corpus, directory, device="auto", batch_size=64, encoder=None):
    """Encode all passages in ID order and publish an exact-search index."""
    if directory.exists():
        return DenseRetriever(corpus, directory, encoder=encoder, device=device).manifest
    model = encoder if encoder is not None else load_encoder(device)
    index = faiss.IndexFlatIP(model.get_embedding_dimension())
    for passages in batched(corpus, batch_size):
        texts = [f"{passage['title']} {passage['text']}" for passage in passages]
        index.add(encode(model, texts, batch_size=batch_size))
        if index.ntotal % (batch_size * 100) == 0:
            print(f"Encoded {index.ntotal:,} / {len(corpus):,} passages.", flush=True)
    if index.ntotal != len(corpus):
        raise ValueError("Dense index does not cover the corpus")

    manifest = {
        "backend": "dense", "corpus_hash": corpus.manifest["corpus_hash"],
        "passages": index.ntotal, "encoder": MODEL, "encoder_revision": MODEL_REVISION,
        "dimensions": index.d, "faiss_version": faiss.__version__,
    }
    with TemporaryDirectory(dir=directory.parent, prefix="dense-") as scratch:
        ready = Path(scratch) / "ready"
        ready.mkdir()
        faiss.write_index(index, str(ready / "vectors.faiss"))
        write_json(ready / "manifest.json", manifest)
        ready.rename(directory)
    return manifest


class DenseRetriever:
    """Search a persisted Flat index and map ranked row positions to text."""

    def __init__(self, corpus, directory, device="auto", encoder=None):
        self.corpus = corpus
        self.manifest = read_json(directory / "manifest.json")
        corpus.check_manifest(self.manifest)
        if self.manifest["encoder_revision"] != MODEL_REVISION:
            raise ValueError("The dense index uses a different encoder revision")
        self.index = faiss.read_index(str(directory / "vectors.faiss"))
        if self.index.ntotal != len(corpus) or self.index.d != self.manifest["dimensions"]:
            raise ValueError("Dense index size disagrees with its manifest or corpus")
        self._encoder = encoder
        self.device = device

    @property
    def encoder(self):
        if self._encoder is None:
            self._encoder = load_encoder(self.device)
        return self._encoder

    def search(self, question, top_k=10):
        """Return passages in decreasing inner product with the query."""
        if top_k < 1 or not question.strip():
            return []
        vector = encode(self.encoder, [question])
        scores, ids = self.index.search(vector, min(top_k, len(self.corpus)))
        return [
            {**self.corpus.get(int(passage_id)), "score": float(score)}
            for passage_id, score in zip(ids[0], scores[0], strict=True)
        ]
