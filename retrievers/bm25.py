"""Essential functionality: build and search a persistent Tantivy BM25 index.

Optional optimisations: open the built index once per run. For example, an
oracle run can search the same index for 500 questions without reopening it.
"""

import re
from pathlib import Path
from tempfile import TemporaryDirectory

import tantivy

from retrievers.corpus import read_json, write_json


def build_bm25(corpus, directory):
    """Index title and text while retaining just the passage ID for lookup."""
    if directory.exists():
        return BM25Retriever(corpus, directory).manifest
    schema_builder = tantivy.SchemaBuilder()
    schema_builder.add_integer_field("passage_id", stored=True)
    schema_builder.add_text_field("body", tokenizer_name="default", index_option="freq")
    schema = schema_builder.build()

    manifest = {
        "backend": "bm25", "corpus_hash": corpus.manifest["corpus_hash"],
        "passages": len(corpus), "tokenizer": "default", "tantivy_version": tantivy.__version__,
    }
    with TemporaryDirectory(dir=directory.parent, prefix="bm25-") as scratch:
        ready = Path(scratch) / "ready"
        index_dir = ready / "index"
        index_dir.mkdir(parents=True)
        index = tantivy.Index(schema, path=str(index_dir))
        writer = index.writer(heap_size=128_000_000, num_threads=4)
        for passage in corpus:
            document = tantivy.Document()
            document.add_integer("passage_id", passage["id"])
            document.add_text("body", f"{passage['title']} {passage['text']}")
            writer.add_document(document)
        writer.commit()
        writer.wait_merging_threads()
        index.reload()
        if index.searcher().num_docs != len(corpus):
            raise ValueError("BM25 index does not cover the corpus")
        del writer, index
        write_json(ready / "manifest.json", manifest)
        ready.rename(directory)
    return manifest


def query_terms(question):
    """Turn plain question text into an OR query without parser operators."""
    words = dict.fromkeys(re.findall(r"[^\W_]+", question.lower()))
    return " OR ".join(f'"{word}"' for word in words if len(word.encode("utf-8")) <= 40)


class BM25Retriever:
    """Run BM25 against Tantivy and fetch hit text from the passage store."""

    def __init__(self, corpus, directory):
        self.corpus = corpus
        self.manifest = read_json(directory / "manifest.json")
        corpus.check_manifest(self.manifest)
        self.index = tantivy.Index.open(str(directory / "index"))
        self.searcher = self.index.searcher()
        if self.searcher.num_docs != len(corpus):
            raise ValueError("BM25 index size disagrees with the corpus")

    def search(self, question, top_k=10):
        """Return the first BM25 hits for the literal terms in the question."""
        terms = query_terms(question)
        if not terms or top_k < 1:
            return []
        query = self.index.parse_query(terms, ["body"])
        matches = self.searcher.search(query, limit=min(top_k, len(self.corpus)), count=False)
        hits = []
        for score, address in matches.hits:
            passage_id = self.searcher.doc(address).get_first("passage_id")
            hits.append({**self.corpus.get(passage_id), "score": float(score)})
        return hits
