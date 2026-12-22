import faiss
from sentence_transformers import SentenceTransformer
import torch
import sys
from itertools import batched
from functools import lru_cache
import numpy as np
from tqdm import tqdm
from math import ceil

ENCODER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

def get_encoder():
    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    model = SentenceTransformer(
	    "sentence-transformers/all-MiniLM-L6-v2", #its fine to keep this at 256 subwords for now
        revision=ENCODER_REVISION,
        device = device
	)
    print(f"Using device: {device}", file=sys.stderr)
    return model

def build_dense_index(corpus, path, batch_size=64):
    encoder =  get_encoder()
    index = faiss.IndexIDMap2(
        faiss.IndexFlatIP(encoder.get_embedding_dimension())
    )
    #needs a progress bar so marker knows its not broken just might take a while
    for passages in tqdm(
        batched(corpus, batch_size),
        total=ceil(len(corpus) / batch_size),
        desc="Building dense index"
    ):
        context = [passage["title"] + " " + " ".join(passage["sentences"]) for passage in passages]
        passage_ids = np.array(
            [passage["id"] for passage in passages],
            dtype=np.int64
        )
        embeddings = encoder.encode(context, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True)
        index.add_with_ids(embeddings, passage_ids)

    faiss.write_index(index, str(path))


class DenseRetriever:
    def __init__(self, corpus, path):
        if not path.exists():
            build_dense_index(corpus, path)
        self.corpus = corpus
        self.index = faiss.read_index(str(path))
        self.encoder = get_encoder()

    @lru_cache(maxsize=8192)
    def query_vector(self, query):
        return self.encoder.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]

    def search(self, question, top_k):
        results = []
        query_vector = self.query_vector(question).reshape(1, -1)
        scores, ids = self.index.search(query_vector, top_k)
        for passage_id, score in zip(ids[0], scores[0]): #faiss allows multiple queries simulateanosuly but we only do 1 so ids[0] and scpres[0]
            if passage_id < 0:
                break
            passage = self.corpus.get(int(passage_id))
            passage["score"] = float(score)
            results.append(passage)

        return results
