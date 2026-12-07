"""Essential functionality: build and read the fixed HotpotQA passage store.

Optional optimisations: none. SQLite lets a ranking resolve an ID without
reading every paragraph. Only the passage table is persisted in the database.
"""

import hashlib
import json
import sqlite3
import unicodedata
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory


DATASET = "hotpotqa/hotpot_qa"
REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"
TRAIN_SHARDS = ("train-00000-of-00002.parquet", "train-00001-of-00002.parquet")
DEV_SHARD = "validation-00000-of-00001.parquet"
SHARD_HASHES = dict(zip((*TRAIN_SHARDS, DEV_SHARD), (
    "76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68",
    "713661628434fbb19fff7392e2e321e4ed107e3c7c7784d0690946e5f722763f",
    "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
), strict=True))


def normalize(text):
    return unicodedata.normalize("NFC", text.strip())


def passage_key(title, sentences):
    """Return the same digest for equivalent corpus and annotation paragraphs."""
    paragraph = [normalize(title), [normalize(sentence) for sentence in sentences]]
    encoded = json.dumps(paragraph, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).digest()


def read_json(path):
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def data_shard(name, data_dir=None):
    """Resolve a pinned distractor shard, or verify a supplied local copy."""
    if data_dir is None:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(
            repo_id=DATASET, repo_type="dataset", revision=REVISION,
            filename=f"distractor/{name}",
        ))
    path = data_dir / name
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != SHARD_HASHES[name]:
            raise ValueError(f"Local shard does not match the pinned dataset: {path}")
    return path


def dataset_rows(names, columns, data_dir=None):
    """Stream only the requested Parquet columns, in pinned dataset order."""
    from pyarrow.parquet import ParquetFile

    for name in names:
        shard = ParquetFile(data_shard(name, data_dir))
        for batch in shard.iter_batches(columns=columns, batch_size=512):
            yield from batch.to_pylist()


def make_split(rows, seed=42):
    """Split Train question IDs before reading annotations for supervision."""
    from sklearn.model_selection import StratifiedGroupKFold

    rows = list(rows)
    ids = [row["id"] for row in rows]
    types = [row["type"] for row in rows]
    groups = [" ".join(normalize(row["question"]).casefold().split()) for row in rows]
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    train, holdout = next(splitter.split(ids, types, groups))
    return {"seed": seed, "train": [ids[i] for i in train], "holdout": [ids[i] for i in holdout]}


def build_passages(path, contexts):
    """Write deduplicated passage rows and return their count and content hash.

    IDs are zero-based positions in digest order, independent of input order.
    The temporary SQL table deduplicates without retaining all text in Python.
    """
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TEMP TABLE staged (key BLOB PRIMARY KEY, title TEXT, sentences TEXT) WITHOUT ROWID")
        for context in contexts:
            rows = []
            for title, sentences in zip(context["title"], context["sentences"], strict=True):
                title = normalize(title)
                sentences = [normalize(sentence) for sentence in sentences]
                if title and any(sentences):
                    rows.append((passage_key(title, sentences), title, json.dumps(sentences, ensure_ascii=False)))
            db.executemany("INSERT OR IGNORE INTO staged VALUES (?, ?, ?)", rows)

        db.execute("CREATE TABLE passages (id INTEGER PRIMARY KEY, key BLOB NOT NULL, title TEXT NOT NULL, sentences TEXT NOT NULL)")
        db.execute("INSERT INTO passages SELECT row_number() OVER (ORDER BY key) - 1, key, title, sentences FROM staged")
        db.execute("CREATE UNIQUE INDEX passage_key_index ON passages(key)")
        fingerprint = hashlib.sha256()
        count = 0
        for (key,) in db.execute("SELECT key FROM passages ORDER BY id"):
            fingerprint.update(key)
            count += 1
        if count == 0:
            raise ValueError("No passages found in the corpus")
        return {"passages": count, "corpus_hash": fingerprint.hexdigest()}


def build_corpus(run_dir, data_dir=None):
    """Publish the passage database, manifest, and Train split together."""
    target = run_dir / "corpus"
    if target.exists():
        with Corpus(target) as corpus:
            return corpus.manifest
    run_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=run_dir, prefix="corpus-") as scratch:
        output = Path(scratch) / "ready"
        output.mkdir()
        contexts = dataset_rows((*TRAIN_SHARDS, DEV_SHARD), ["context"], data_dir)
        manifest = build_passages(output / "passages.sqlite", (row["context"] for row in contexts))
        manifest.update(dataset=DATASET, config="distractor", revision=REVISION, id_order="sha256")
        print(f"Stored {manifest['passages']:,} passages. Creating the Train split.", flush=True)
        train_rows = dataset_rows(TRAIN_SHARDS, ["id", "type", "question"], data_dir)
        write_json(output / "split.json", make_split(train_rows))
        write_json(output / "manifest.json", manifest)
        output.rename(target)
    return manifest


class Corpus:
    """Read passage text and resolve gold IDs against the published corpus."""

    def __init__(self, directory):
        self.manifest = read_json(directory / "manifest.json")
        database = (directory / "passages.sqlite").resolve()
        self.db = sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.db.close()

    def __len__(self):
        return self.manifest["passages"]

    @staticmethod
    def _record(row):
        passage_id, title, sentences = row
        return {"id": passage_id, "title": title, "text": " ".join(filter(None, json.loads(sentences)))}

    def __iter__(self):
        rows = self.db.execute("SELECT id, title, sentences FROM passages ORDER BY id")
        return (self._record(row) for row in rows)

    def get(self, passage_id):
        """Return one passage for an index hit or manual inspection."""
        row = self.db.execute("SELECT id, title, sentences FROM passages WHERE id = ?", (passage_id,)).fetchone()
        if row is None:
            raise ValueError(f"Unknown passage ID: {passage_id}")
        return self._record(row)

    def id_for(self, title, sentences):
        """Look up an exact source paragraph, including same-title variants."""
        row = self.db.execute("SELECT id FROM passages WHERE key = ?", (passage_key(title, sentences),)).fetchone()
        if row is None:
            raise ValueError(f"Paragraph is absent from the fixed corpus: {title!r}")
        return row[0]

    def check_manifest(self, manifest):
        """Reject retrieval artifacts built with a different ID mapping."""
        if manifest["corpus_hash"] != self.manifest["corpus_hash"]:
            raise ValueError("Artifact and corpus hashes differ. Use one run directory for a corpus and its artifacts.")
