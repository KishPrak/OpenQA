# OpenQA

## Reproducing our results (Google Colab)

Nothing is retrained. Every notebook loads the trained retrieval policies from the pinned Hugging Face release (`KishPrak/openqa-aiso-retrieval`) and only adds LLM calls ([a simplified MIGRES](https://arxiv.org/abs/2404.14043)): from hop 1 onward, the LLM states what information is missing, writes a short query for it, and suggests `bm25` or `dense`.
| Numbers differ slightly from ours | Expected: Gemini replies are not perfectly repeatable. Our submitted prediction files are the reference result |

| Notebook | Reproduces | Questions |
|---|---|---|
| `OpenQA_gap_experiments.ipynb` | Retrieval results for the six settings | 500 held-out Train questions |
| `OpenQA_answer_em_f1.ipynb` | Answer EM / F1 for those runs | Same 500 |
| `OpenQA_dev_predictions.ipynb` | Official-format Dev predictions, scored with the official `hotpot_evaluate_v1.py` | HotpotQA Dev (distractor), 7,405 |

| Setting (`query:select`) | Search query (hop 1+) | Backend chosen by | Role |
|---|---|---|---|
| `question:policy` | Question + titles | Frozen policy | Baseline |
| `gap:policy` | LLM missing-information query | Frozen policy | Query reformulation |
| `question:gap` | Question + titles | LLM suggestion | Retrieval selection |
| `gap:gap` | LLM missing-information query | LLM suggestion | Both |
| `rewrite:policy` | LLM rewrite, *not* told what is missing | Frozen policy | Control |
| `oracle_gap:policy` | Title of a missing gold passage | Frozen policy | Upper bound (uses gold labels) |

### Setup (once)

1. **API key:** [Google AI Studio](https://aistudio.google.com/) → **Get API key → Create API key**. Never paste it into a cell.
2. **Code:** on GitHub, **Code → Download ZIP**, rename it to **`OpenQA_gap.zip`** (do not unzip).
3. **Colab:** upload the notebook, then:
   - **Runtime → Change runtime type → T4 GPU**
   - **Secrets** (key icon): add `GEMINI_API_KEY`, switch **Notebook access** on
   - **Files** (folder icon): upload `OpenQA_gap.zip` to `/content/`

### A. Retrieval experiments (500 held-out questions)

`OpenQA_gap_experiments.ipynb`

1. Section 1: set `LIMIT = 20` for a test run, then `LIMIT = 500`.
2. **Runtime → Run all.**
3. Results appear in section 6. Section 8 downloads `openqa_gap_results.zip` (results + LLM cache); keep it for step B.

### B. Answer EM / F1 (same 500 questions)

`OpenQA_answer_em_f1.ipynb`

1. Upload `openqa_gap_results.zip` from step A to `/content/` (the name must match the `zipfile.ZipFile(...)` line).
2. **Runtime → Run all.** It prints the EM / F1 table and writes `pred_*.json` files.

### C. Dev predictions (submission)

`OpenQA_dev_predictions.ipynb`

1. Section 1: start with `DEV_LIMIT = 100`, then `DEV_LIMIT = None` for all 7,405 questions.
2. Run twice, changing section 1 between runs:

   | Run | `SETTINGS` | `VARIANT` |
   |---|---|---|
   | 1 | `["question:policy", "gap:policy", "rewrite:policy", "oracle_gap:policy"]` | `"fixed"` |
   | 2 | `["gap:policy"]` | `"llm_stop"` |

3. First run: **Runtime → Run all**. Later runs: re-run sections **1, 8, 9, 10** only.
4. Section 9 runs the official script on each `data/dev_predictions/pred_*.json` and shows answer EM / F1. Section 10 saves everything to Google Drive.


## What the Dev notebook saves

All outputs go to `data/` inside the code folder. Section 10 copies the important ones to Google Drive (`MyDrive/openqa_dev_predictions/`). In every file name:
- `<setting>` is the setting, e.g. `gap_policy` for `gap:policy`
- `<variant>` is `fixed` (all 3 hops) or `llm_stop` (stops early when the LLM says the evidence is sufficient)
- `<N>` is the number of Dev questions run, e.g. `1000`

### `data/dev_predictions/`: results

| File | What it is | Who needs it |
|---|---|---|
| `pred_<setting>_<variant>_<N>.json` | **The predictions**, in the official HotpotQA format: `{"answer": {id: answer}, "sp": {id: [[title, sentence_index], ...]}}`. One file per setting | **Submission**; input to the official script |
| `gold_dev_<N>.json` | The same N Dev questions with their gold answers and supporting facts (a slice of the official Dev file) | The official script. It divides by the number of gold questions, so a partial run needs a matching gold file |
| `records_<setting>_<variant>_<N>.jsonl` | One line per question with full detail (see below). Also lets an interrupted run resume: finished questions are skipped | Analysis, resuming |
| `report_<variant>_<N>.json` | Run summary per setting (see below) | Quick checks |

**Fields in each `records_*.jsonl` line**

| Field | Meaning |
|---|---|
| `id`, `question` | Dev question ID and text |
| `answer`, `sp` | Predicted answer and supporting sentences (same as in the `pred_` file) |
| `reader_parsed` | `true` if the reader LLM's reply was valid JSON |
| `passage_ids` | Passages retrieved and shown to the reader |
| `gold_ids`, `gold_found`, `all_gold_found` | Gold passages for the question, how many were retrieved, and whether all of them were |
| `hops` | Number of searches made (at most 3) |
| `query_status` | For each search after the first: `ok` (LLM query used), `original` (setting does not use the LLM), or why the LLM query was rejected and the original query used instead |

**Fields in `report_*.json`**

| Field | Meaning |
|---|---|
| `all_gold_found` | Fraction of questions where every gold passage was retrieved (retrieval recall) |
| `mean_passages` | Average number of passages shown to the reader |
| `missing_questions` | Questions that failed (e.g. API error) and are not in the prediction file. Should be **0**; if not, re-run section 8 |
| `reader_parse_failures` | Reader replies that were not valid JSON (answer left empty) |
| `api_calls` | Real (paid) API calls in this run; cached replies are not counted |

### `data/llm_cache/`: saved LLM replies

| File | What it is |
|---|---|
| `<model>.jsonl` | Replies from the missing-information (gap) and rewrite LLM |
| `reader_<model>.jsonl` | Replies from the reader LLM that writes the final answer |

Each line is `{"key": hash of the prompt, "response": reply}`. If the same prompt comes up again, the saved reply is used at no cost. That's why re-running or resuming is cheap, and why `llm_stop` reuses the `fixed` run's gap replies.

### `data/dev_pool/`: retrieval corpus with the Dev paragraphs added

The released




### Cost and time

| Run | API calls | Notes |
|---|---|---|
| A (500 questions) | ~4,000 | About \$1 on the paid tier with `gemini-3.5-flash-lite`, `REASONING_EFFORT = "minimal"` |
| C (full Dev, both runs) | ~63,000 | Check the cost of the 100-question trial in Google AI Studio and multiply by ~74 |

- LLM replies are cached in `data/llm_cache/`, so repeated prompts cost nothing. An API key is still required.
- The free tier works but hits rate limits (`429`); `retrievers/gap.py` waits and retries automatically.
- On a paid key, setting `WORKERS = 16` in the Dev notebook roughly halves the run time.

### Troubleshooting

| Problem | Fix |
|---|---|
| pip warnings about `numba`, `datasets` or `cudf` | Ignore them; the project does not use those packages |
| Downloads or cache disappeared | You re-ran section 2, which deletes `/content/OpenQA`. Do not re-run it after starting |
| Colab disconnected (step A) | Upload `openqa_gap_results.zip`, extract it into `/content/OpenQA/data`, re-run section 5 |
| Colab disconnected (step C) | Upload the zip again, run sections 1 to 6, then 11 (restore from Drive), then 8. Finished questions are skipped |
| `missing_questions` above 0 (step C) | Re-run section 8; only the missing questions are retried |
| Numbers differ slightly from ours | Gemini models change over time; the cached replies in our results reproduce our run exactly |

### Results: answer EM / F1 (500 held-out questions, `gemini-3.5-flash-lite`, `temperature=0`, `reasoning_effort="minimal"`)

| Experiment | Variant | Answer EM | Answer F1 |
| --- | --- | ---: | ---: |
| 1: `question:policy` (baseline) | `fixed` | 55.60% | 63.13% |
| 1: `question:policy` (baseline) | `stop_0.5` | 52.80% | 60.25% |
| 2: `gap:policy` | `fixed` | 70.60% | 78.97% |
| 2: `gap:policy` | `stop_0.5` | 65.00% | 72.83% |
| 2: `gap:policy` | `llm_stop` | **71.00%** | **79.10%** |
| 3: `question:gap` | `fixed` | 53.40% | 61.74% |
| 3: `question:gap` | `llm_stop` | 52.80% | 61.44% |
| 4: `gap:gap` | `fixed` | 69.60% | 77.93% |
| 4: `gap:gap` | `llm_stop` | 69.20% | 77.57% |
| 5: `rewrite:policy` (control) | `fixed` | **72.20%** | **80.01%** |
| 5: `rewrite:policy` (control) | `stop_0.5` | 65.60% | 73.78% |
| 6: `oracle_gap:policy` (upper bound) | `fixed` | 76.80% | 86.18% |
| 6: `oracle_gap:policy` (upper bound) | `stop_0.5` | 69.20% | 78.19% |
