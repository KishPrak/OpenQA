# OpenQA

Three retrieval methods share the same HotpotQA passage store: Tantivy BM25, exact dense search, and a supervised adaptive retriever. The adaptive retriever uses logistic regression to select a backend each round. Its training labels come from missing-evidence recall, following the oracle imitation idea in [Zhu et al., 2021](https://aclanthology.org/2021.emnlp-main.293/).

## Set up and build

Use Python 3.14. On Windows PowerShell, from this checkout:

```powershell
python -m venv .venv
& .venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
python main.py corpus
python main.py index --backend bm25
python main.py index --backend dense
python main.py examples --limit 500
python main.py train
```

The corpus command downloads the pinned Distractor shards. You can use `--data-dir` on `corpus` and `examples` to read local copies with the original filenames. OpenQA verifies their SHA-256 digests.

The dense build encodes the entire corpus once and writes a roughly 782 MB FAISS index. The default `--device auto` uses CUDA when the installed PyTorch build supports it and CPU otherwise. You can also set `--device cpu` explicitly. Both index commands reopen and check an existing matching index. Use `--run-dir` before the subcommand to create a separate run:

```powershell
python main.py --run-dir runs/alternate corpus
python main.py --run-dir runs/alternate index --backend dense --device cpu
```

## Search and inspect

```powershell
python main.py search --backend bm25 --query "Where was Ada Lovelace born?" --top-k 5
python main.py search --backend dense --query "Where was Ada Lovelace born?" --top-k 5
python main.py search --backend adaptive --query "Where was Ada Lovelace born?" --trace
python main.py passage --id 123
python -m unittest discover -s tests -v
```

All retriever classes expose `search(question, top_k=10)` and return records with `id`, `title`, `text`, and the backend score. The adaptive retriever returns results in discovery order. The scores come from each hit's own backend. `--trace` shows the query, choice, probabilities, observed IDs, and new IDs for each round. `--top-k` limits the returned records. The saved classifier settings control the round budget.

The default pilot uses two rounds, up to five new passages per round, and the original question every round. To try the temporary title-appending rule, generate examples with `--query-strategy title`, then train again. Use `--passages-per-round` to change the number of new passages and `--rounds` to change the number of rounds. The classifier saves and uses the example settings.

In the default run directory `runs/retrieval`:

| File or directory | What to inspect |
|---|---|
| `corpus/` | SQLite passages, corpus manifest, and Train/holdout IDs |
| `bm25/`, `dense/` | Persistent indexes and manifest files |
| `examples.jsonl` | Settings on the first line, then one oracle decision per state |
| `training.json` | Training loss, winning-label counts, and classifier settings |
| `policy.joblib` | Trained classifier and the index and query settings it expects |

In PowerShell, use `Get-Content runs/retrieval/examples.jsonl -TotalCount 3` to see the settings and first two oracle decisions.

To replay an oracle row, pass its `query` to each standalone retriever. Request a `top_k` of at least the passage budget plus the number of `observed` IDs. Remove those IDs and take the first passage-budget hits to reproduce each saved ranking.

`main.py` runs the stages. `retrievers/corpus.py`, `bm25.py`, and `dense.py` handle data and search. `oracle.py` creates supervised states, and `policy.py` trains and runs the selector. See [HOTPOTQA.md](HOTPOTQA.md) for the data fields and an example of the records they produce.
