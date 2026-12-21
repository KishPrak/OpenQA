"""Answer the HotpotQA Dev questions and write official prediction files.

Pipeline for each Dev question and each chosen setting:
  1. retrieve passages with GapAdaptiveRetriever (trained policies loaded unchanged)
  2. ask a reader LLM for a short answer and the supporting sentences
  3. store them in the official HotpotQA prediction format:
       {"answer": {id: answer}, "sp": {id: [[title, sentence_index], ...]}}

The prediction files can be scored with the official hotpot_evaluate_v1.py.

Why a separate Dev passage pool:
  The released corpus holds only the Train paragraphs, so most Dev gold
  paragraphs are missing from it. build_dev_pool() copies the corpus and both
  indexes and appends the Dev paragraphs to the copy. Existing passage IDs do
  not change, so the trained policies work as before, and the Train-holdout
  experiments keep using the untouched originals.

Usage (after downloading the release files and the Dev JSON):
  python dev_predict.py build-pool --dev-file data/hotpot_dev_distractor_v1.json
  python dev_predict.py predict --dev-file data/hotpot_dev_distractor_v1.json \
      --settings question:policy gap:policy --model gemini-3.5-flash-lite \
      --base-url https://generativelanguage.googleapis.com/v1beta/openai/ \
      --api-key-env GEMINI_API_KEY --reasoning-effort minimal
"""

import argparse
import json
import os
import shutil
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from tqdm import tqdm

from retrievers.corpus import Corpus
from retrievers.gap import BudgetExceeded, CachedLLM, openai_generate, parse_json

ORIGINAL_CORPUS = Path("data/passages.sqlite")
ORIGINAL_BM25 = Path("data/bm25")
ORIGINAL_DENSE = Path("data/dense")
POOL_DIR = Path("data/dev_pool")
POOL_CORPUS = POOL_DIR / "passages.sqlite"
POOL_BM25 = POOL_DIR / "bm25"
POOL_DENSE = POOL_DIR / "dense"
POOL_INFO = POOL_DIR / "pool_info.json"
OUTPUT_DIR = Path("data/dev_predictions")
LLM_CACHE_DIR = Path("data/llm_cache")
SETTINGS_PATH = Path("data/retrieval_settings.json")


# ---------------------------------------------------------------------------
# Reading the official Dev file
# ---------------------------------------------------------------------------

def load_dev(dev_file, limit=None):
    """Load the official Dev JSON (a list of examples with _id, question, answer,
    supporting_facts and context). limit keeps only the first N examples."""
    rows = json.loads(Path(dev_file).read_text(encoding="utf-8"))
    return rows[:limit] if limit else rows


def write_gold_subset(rows, path):
    """Gold file for the official script. It divides by the number of gold
    examples, so a partial run needs a gold file with only those examples."""
    Path(path).write_text(json.dumps(rows), encoding="utf-8")


# ---------------------------------------------------------------------------
# Building the Dev passage pool (Train corpus + Dev paragraphs)
# ---------------------------------------------------------------------------

def build_dev_pool(dev_rows, batch_size=128):
    """Copy the corpus and indexes into POOL_DIR and append the Dev paragraphs.

    Safe to run twice: if the pool already exists it is left as it is.
    Returns a small report, including how many Dev gold paragraphs were
    already in the Train corpus before the Dev paragraphs were added.
    """
    if POOL_INFO.exists():
        print("Dev pool already built:", POOL_INFO)
        return json.loads(POOL_INFO.read_text(encoding="utf-8"))

    # 1. Copy the originals so the Train-holdout experiments are not affected.
    POOL_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(ORIGINAL_CORPUS, POOL_CORPUS)
    shutil.copy(ORIGINAL_DENSE, POOL_DENSE)
    if POOL_BM25.exists():
        shutil.rmtree(POOL_BM25)
    shutil.copytree(ORIGINAL_BM25, POOL_BM25)

    # 2. Count Dev gold paragraphs already present (before adding anything).
    db = sqlite3.connect(POOL_CORPUS)
    gold_total = gold_present = 0
    for row in dev_rows:
        for title, sentences in gold_paragraphs(row):
            gold_total += 1
            found = db.execute("SELECT 1 FROM passages WHERE title = ? AND sentences = ?",
                               (title, json.dumps(sentences))).fetchone()
            gold_present += found is not None

    # 3. Append every Dev paragraph; INSERT OR IGNORE skips exact duplicates,
    #    and new rows get new IDs, so existing IDs never change.
    new_passages = []
    for row in dev_rows:
        for title, sentences in row["context"]:
            cursor = db.execute("INSERT OR IGNORE INTO passages (title, sentences) VALUES (?, ?)",
                                (title, json.dumps(sentences)))
            if cursor.rowcount == 1:
                new_passages.append({"id": cursor.lastrowid, "title": title, "sentences": sentences})
    db.commit()
    db.close()

    # 4. Add the new passages to both indexes, in the same text format the
    #    original index builders used (title + sentences).
    add_to_bm25(new_passages)
    add_to_dense(new_passages, batch_size)

    info = {
        "dev_questions": len(dev_rows),
        "new_passages_added": len(new_passages),
        "dev_gold_paragraphs": gold_total,
        "dev_gold_already_in_train_corpus": gold_present,
    }
    POOL_INFO.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
    return info


def gold_paragraphs(row):
    """(title, sentences) of each gold paragraph of an official Dev example."""
    titles = {title for title, _ in row["supporting_facts"]}
    return [(title, sentences) for title, sentences in row["context"] if title in titles]


def passage_context(passage):
    return passage["title"] + " " + " ".join(passage["sentences"])


def add_to_bm25(passages):
    """Append documents to the copied Tantivy index (same fields as bm25.py)."""
    import tantivy

    index = tantivy.Index.open(str(POOL_BM25))
    writer = index.writer()
    for passage in passages:
        document = tantivy.Document()
        document.add_integer("passage_id", passage["id"])
        document.add_text("context", passage_context(passage))
        writer.add_document(document)
    writer.commit()
    writer.wait_merging_threads()


def add_to_dense(passages, batch_size=128):
    """Encode the new passages with the same MiniLM encoder and add them to the
    copied FAISS index under their corpus IDs. A GPU runtime makes this faster."""
    import faiss
    from retrievers.dense import get_encoder

    index = faiss.read_index(str(POOL_DENSE))
    encoder = get_encoder()
    for start in tqdm(range(0, len(passages), batch_size), desc="Encoding Dev passages"):
        batch = passages[start:start + batch_size]
        vectors = encoder.encode([passage_context(p) for p in batch], batch_size=batch_size,
                                 normalize_embeddings=True, convert_to_numpy=True)
        index.add_with_ids(vectors, np.array([p["id"] for p in batch], dtype=np.int64))
    faiss.write_index(index, str(POOL_DENSE))


def dev_gold_ids(corpus, row):
    """Corpus IDs of a Dev example's gold paragraphs (used for retrieval scores
    and for the oracle setting only, never by the gap or reader prompts)."""
    return {corpus.id_for(title, sentences) for title, sentences in gold_paragraphs(row)}


# ---------------------------------------------------------------------------
# Letting several questions run at once
# ---------------------------------------------------------------------------
# LLM calls are slow but wait on the network, so questions run in parallel
# threads. SQLite, the Tantivy searcher and the encoder are shared, so every
# use of them goes through one lock. Only the LLM calls run in parallel.

RESOURCE_LOCK = threading.RLock()


class SharedCorpus(Corpus):
    """Corpus whose SQLite connection may be used from several threads."""

    def __init__(self, path):
        self.db = sqlite3.connect(path, check_same_thread=False)

    def get(self, passage_id):
        with RESOURCE_LOCK:
            return super().get(passage_id)

    def id_for(self, title, sentences):
        with RESOURCE_LOCK:
            return super().id_for(title, sentences)


class Locked:
    """Wrap a retriever so search() and query_vector() run one at a time."""

    def __init__(self, inner):
        self._inner = inner

    def search(self, query, top_k):
        with RESOURCE_LOCK:
            return self._inner.search(query, top_k)

    def query_vector(self, query):
        with RESOURCE_LOCK:
            return self._inner.query_vector(query)

    def __getattr__(self, name):
        return getattr(self._inner, name)


class ThreadSafeLLM(CachedLLM):
    """CachedLLM whose cache and counters are protected by a lock.

    The API call itself runs outside the lock, so calls happen in parallel.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._lock = threading.Lock()

    def __call__(self, prompt):
        key = self._key(prompt)
        with self._lock:
            if key in self.cache:
                self.cache_hits += 1
                return self.cache[key]
            if self.max_calls is not None and self.api_calls >= self.max_calls:
                raise BudgetExceeded(f"LLM call budget of {self.max_calls} used up")
            self.api_calls += 1
        response = self.generate(prompt)
        with self._lock:
            self.cache[key] = response
            if self.cache_path:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                with self.cache_path.open("a", encoding="utf-8") as sink:
                    sink.write(json.dumps({"key": key, "response": response}, ensure_ascii=False) + "\n")
        return response


# ---------------------------------------------------------------------------
# Choosing which retrieved passages the reader sees
# ---------------------------------------------------------------------------

def passages_for_variant(result, variant, threshold=None):
    """Passage IDs retrieved before the chosen stopping rule fires.

    fixed     every hop (the full hop budget)
    stop      stop at the first hop whose trained stop probability >= threshold
    llm_stop  stop at the first hop where the gap LLM said the passages were sufficient
    Mirrors handoff() in evaluate.py, so Dev and Train-holdout use the same rule.
    """
    ids = []
    for step in result["trace"]:
        if variant == "stop" and step["answer_prob"] >= threshold:
            break
        if variant == "llm_stop" and (step.get("plan") or {}).get("sufficient"):
            break
        if step["searched"]:
            ids.extend(step["returned_ids"])
    return ids


# ---------------------------------------------------------------------------
# Reader: short answer + supporting sentences
# ---------------------------------------------------------------------------

READER_PROMPT = """Answer the question using ONLY the numbered passages below.
Each passage lists its sentences with their numbers in parentheses.

Rules:
- "answer": the shortest answer possible (a name, date, number or short phrase), not a sentence.
- For yes/no questions the answer must be exactly "yes" or "no".
- "supporting_facts": every [passage number, sentence number] pair needed to answer.
- If the passages do not contain the answer, give your best short answer anyway.

Question: {question}

Passages:
{passages}

Reply with JSON only, in this format:
{{"answer": "...", "supporting_facts": [[1, 0], [2, 3]]}}"""


def format_reader_passages(passages):
    """Number passages from 1 and sentences from 0, as the sp format needs."""
    blocks = []
    for number, passage in enumerate(passages, start=1):
        lines = [f"[{number}] {passage['title']}"]
        lines += [f"  ({index}) {sentence.strip()}" for index, sentence in enumerate(passage["sentences"])]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) if blocks else "(no passages)"


def read_answer(reader, question, passages):
    """One reader call. Returns (answer, supporting_facts, parsed_ok).

    supporting_facts are converted from [passage number, sentence number] to
    the official [title, sentence index]; out-of-range pairs are dropped.
    """
    raw = reader(READER_PROMPT.format(question=question, passages=format_reader_passages(passages)))
    data = parse_json(raw)
    if data is None:
        return "", [], False
    answer = str(data.get("answer") or "").strip()
    facts = []
    for pair in data.get("supporting_facts") or []:
        try:
            number, sentence = int(pair[0]), int(pair[1])
        except (TypeError, ValueError, IndexError):
            continue
        if 1 <= number <= len(passages) and 0 <= sentence < len(passages[number - 1]["sentences"]):
            fact = [passages[number - 1]["title"], sentence]
            if fact not in facts:
                facts.append(fact)
    return answer, facts, True


# ---------------------------------------------------------------------------
# Running one setting on the Dev questions
# ---------------------------------------------------------------------------

def predict_setting(retriever, reader, corpus, rows, settings, variant, out_path, workers=8):
    """Retrieve, read and save one record per question to out_path (JSON lines).

    Questions already in out_path are skipped, so an interrupted run can be
    resumed. A question that fails (API error, call budget used up) is not
    saved, so running the same command again retries only those questions.
    Returns all saved records (old and new).
    """
    done = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                done[record["id"]] = record
    todo = [row for row in rows if row["_id"] not in done]
    write_lock = threading.Lock()

    def one(row):
        gold = dev_gold_ids(corpus, row)
        result = retriever.search(row["question"], top_k=settings["top_k"], max_hops=settings["max_hops"],
                                  threshold=None, gold_ids=gold)
        ids = passages_for_variant(result, variant, settings.get("threshold"))
        passages = [corpus.get(i) for i in ids]
        answer, facts, parsed = read_answer(reader, row["question"], passages)
        found = gold & set(ids)
        return {
            "id": row["_id"],
            "question": row["question"],
            "answer": answer,
            "sp": facts,
            "reader_parsed": parsed,
            "passage_ids": ids,
            "gold_ids": sorted(gold),
            "gold_found": len(found),
            "all_gold_found": found == gold,
            "hops": sum(step["searched"] for step in result["trace"]),
            "query_status": [step["query_status"] for step in result["trace"] if step["hop"] > 0 and step["searched"]],
        }

    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool, out_path.open("a", encoding="utf-8") as sink:
        futures = {pool.submit(one, row): row["_id"] for row in todo}
        for future in tqdm(as_completed(futures), total=len(futures), desc=f"{retriever.name} ({variant})"):
            try:
                record = future.result()
            except Exception as error:  # keep going; this question is retried next run
                failures.append((futures[future], repr(error)))
                continue
            with write_lock:
                sink.write(json.dumps(record, ensure_ascii=False) + "\n")
                sink.flush()
            done[record["id"]] = record
    if failures:
        print(f"{len(failures)} questions failed and were not saved; run the same command again to retry them.")
        print("First errors:", failures[:3])
    return [done[row["_id"]] for row in rows if row["_id"] in done]


def write_predictions(records, path):
    """Official prediction format: {"answer": {id: answer}, "sp": {id: [[title, idx], ...]}}."""
    predictions = {"answer": {r["id"]: r["answer"] for r in records},
                   "sp": {r["id"]: r["sp"] for r in records}}
    Path(path).write_text(json.dumps(predictions), encoding="utf-8")


def run_predictions(dev_file, settings_to_run, variant, llm_options, limit=None, workers=8, max_calls=None):
    """Build the retrievers on the Dev pool, then predict every requested setting."""
    from retrievers.bm25 import BM25Retriever
    from retrievers.dense import DenseRetriever
    from retrievers.gap_search import GapAdaptiveRetriever, needs_llm
    from retrievers.policy import load_policies

    if not POOL_INFO.exists():
        raise SystemExit("Build the Dev pool first: python dev_predict.py build-pool --dev-file ...")
    rows = load_dev(dev_file, limit)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    gold_path = OUTPUT_DIR / f"gold_dev_{len(rows)}.json"
    write_gold_subset(rows, gold_path)

    settings = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    corpus = SharedCorpus(POOL_CORPUS)
    bm25 = Locked(BM25Retriever(corpus, POOL_BM25))
    dense = Locked(DenseRetriever(corpus, POOL_DENSE))
    models = load_policies("")

    # One gap LLM (shared cache with the Train-holdout experiment) and one reader LLM.
    model_slug = llm_options["model"].replace("/", "_")
    generate = openai_generate(**llm_options)
    gap_llm = ThreadSafeLLM(generate, llm_options["model"], LLM_CACHE_DIR / f"{model_slug}.jsonl", max_calls)
    reader = ThreadSafeLLM(generate, llm_options["model"], LLM_CACHE_DIR / f"reader_{model_slug}.jsonl", max_calls)

    report = {"dev_questions": len(rows), "variant": variant, "gold_file": str(gold_path), "settings": {}}
    try:
        for query_mode, select_mode in settings_to_run:
            retriever = GapAdaptiveRetriever(corpus, bm25, dense, *models, links=None,
                                             llm=gap_llm if needs_llm(query_mode, select_mode) else None,
                                             query_mode=query_mode, select_mode=select_mode)
            stem = f"{query_mode}_{select_mode}_{variant}_{len(rows)}"
            records = predict_setting(retriever, reader, corpus, rows, settings, variant,
                                      OUTPUT_DIR / f"records_{stem}.jsonl", workers)
            pred_path = OUTPUT_DIR / f"pred_{stem}.json"
            write_predictions(records, pred_path)
            report["settings"][f"{query_mode}:{select_mode}"] = {
                "prediction_file": str(pred_path),
                "questions": len(records),
                "all_gold_found": round(float(np.mean([r["all_gold_found"] for r in records])), 4),
                "mean_passages": round(float(np.mean([len(r["passage_ids"]) for r in records])), 2),
                "missing_questions": len(rows) - len(records),
                "reader_parse_failures": sum(not r["reader_parsed"] for r in records),
            }
    finally:
        corpus.close()
    report["api_calls"] = {"gap": gap_llm.api_calls, "reader": reader.api_calls}
    (OUTPUT_DIR / f"report_{variant}_{len(rows)}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    pool = commands.add_parser("build-pool", help="Copy the corpus/indexes and add the Dev paragraphs")
    pool.add_argument("--dev-file", required=True)

    predict = commands.add_parser("predict", help="Write official prediction files for the Dev set")
    predict.add_argument("--dev-file", required=True)
    predict.add_argument("--settings", nargs="+", default=["question:policy", "gap:policy"], metavar="QUERY:SELECT")
    predict.add_argument("--variant", choices=("fixed", "stop", "llm_stop"), default="fixed")
    predict.add_argument("--limit", type=int, help="Only the first N Dev questions")
    predict.add_argument("--workers", type=int, default=8, help="Questions processed in parallel")
    predict.add_argument("--model", default="gemini-3.5-flash-lite")
    predict.add_argument("--base-url")
    predict.add_argument("--api-key-env", default="GEMINI_API_KEY")
    predict.add_argument("--reasoning-effort")
    predict.add_argument("--no-json-mode", action="store_true")
    predict.add_argument("--max-llm-calls", type=int, help="Cap on real API calls for each of the gap and reader LLMs")
    args = parser.parse_args()

    if args.command == "build-pool":
        build_dev_pool(load_dev(args.dev_file))
        return

    from retrievers.gap_search import check_modes
    settings = []
    for item in args.settings:
        query_mode, _, select_mode = item.partition(":")
        select_mode = select_mode or "policy"
        try:
            check_modes(query_mode, select_mode, llm=object())
        except ValueError as error:
            parser.error(str(error))
        settings.append((query_mode, select_mode))
    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        parser.error(f"Set the {args.api_key_env} environment variable to your API key.")
    llm_options = {"model": args.model, "base_url": args.base_url, "api_key": api_key,
                   "json_mode": not args.no_json_mode, "reasoning_effort": args.reasoning_effort}
    run_predictions(args.dev_file, settings, args.variant, llm_options, args.limit, args.workers, args.max_llm_calls)


if __name__ == "__main__":
    main()
