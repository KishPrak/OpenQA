# OpenQA

## Missing-information query experiments (Google Colab)

`OpenQA_gap_experiments.ipynb` runs `python main.py gap-experiment` on the 500 held-out report questions using the trained policies from the Hugging Face release unchanged (**nothing is retrained**). From hop 1 onward, one LLM call per hop ([a simplified MIGRES](https://arxiv.org/abs/2404.14043)) checks whether the passages found so far are sufficient, states what is missing, writes up to 2 short queries, and suggests `bm25` or `dense` (or `link` with `--links`).

| Setting (`query:select`) | Search query (hop 1+) | Backend picker (hop 1+) | Role |
|---|---|---|---|
| `question:policy` | Question + titles | Frozen policy | Baseline |
| `gap:policy` | LLM missing-info query | Frozen policy | Query reformulation |
| `question:gap` | Question + titles | LLM suggestion | Retrieval selection |
| `gap:gap` | LLM missing-info query | LLM suggestion | Both together |
| `rewrite:policy` | LLM rewrite (*not* told what is missing) | Frozen policy | Causal control |
| `oracle_gap:policy` | Title of a missing gold passage | Frozen policy | Upper bound (evaluation only) |

### 1. Get a Gemini API key
1. Go to [Google AI Studio](https://aistudio.google.com/) and sign in.
2. Click **Get API key → Create API key** (select or create a Google Cloud project if prompted).
3. Copy the key. **Never paste it into a notebook cell.**
   - **Free tier:** \$0.00, but tight requests-per-minute/day caps (triggers `429` waits; `retrievers/gap.py` includes automatic retry + backoff).
   - **Paid tier:** ~\$0.80–\$1.00 total for all 500 questions on `gemini-3.5-flash-lite` with `REASONING_EFFORT = "minimal"` (you can set a spend cap in Google AI Studio / Cloud Billing).

### 2. Prepare the zip
1. Download the entire project folder as a `.zip` and rename it to **`OpenQA_gap.zip`**.
2. Make sure the zip holds **one single top-level folder** (the one containing `main.py`, `requirements.txt`, `retrievers/`, `tests/`), not an extra outer wrapper folder around it.

### 3. Run in Google Colab
1. Open [Google Colab](https://colab.research.google.com/) and upload `OpenQA_gap_experiments.ipynb`.
2. *(Recommended)* Switch to a GPU: **Runtime → Change runtime type → T4 GPU**.
3. Click the **key icon (Secrets)** in the left sidebar:
   - Add a secret named **`GEMINI_API_KEY`** and paste your Google AI Studio key as the value.
   - Toggle **Notebook access** **ON**.
4. Click the **folder icon (Files)** in the left sidebar and upload **`OpenQA_gap.zip`** to `/content/OpenQA_gap.zip`.
5. In **Cell 1 (`## 1. Settings`)**:
   - Keep `CODE_SOURCE = "zip"` and `CODE_ZIP = "/content/OpenQA_gap.zip"`.
   - Start with `LIMIT = 5` or `LIMIT = 20` for a quick test, then set `LIMIT = 500` for the full run.
6. Run the cells in order:
   - **Cell 2** extracts `OpenQA_gap.zip` into `/content/OpenQA`. *(Do **not** re-run Cell 2 after starting experiments—it deletes `/content/OpenQA`, including `data/llm_cache/`.)*
   - **Cell 3** installs packages (skipping `torch` to keep Colab's PyTorch).
   - **Cell 4** loads your API key from Secrets (`GEMINI_API_KEY set: True`) and runs the free unit tests.
   - **Cell 5** downloads the ~1.5 GB prepared data from Hugging Face and runs the experiment. LLM replies are cached in `data/llm_cache/`, so re-running with a larger `LIMIT` skips already-cached prompts.
   - **Cells 6–7** display the results table, switch/grounding diagnostics, and sample gap queries.
   - **Cell 8** downloads a small backup zip (~4 MB) containing only `gap_summary*.json`, `gap_results*.jsonl`, and `data/llm_cache/` so your cache is safe if Colab disconnects.

### 4. Notes
- **Paid tier speedup:** `retrievers/gap.py` includes a 2-second pause after each call (`time.sleep(2)`) to stay within free-tier rate limits. On a paid key, you can change `time.sleep(2)` to `pass` to finish all 500 questions in ~25–45 minutes.
- **Resuming from cache:** If Colab disconnects, upload your `openqa_gap_results.zip` to `/content/` and extract it to `/content/OpenQA/data` before re-running Cell 5.
- **Hallucination safeguards:** Prompts restrict the model to the question and retrieved passages only (`temperature=0`, JSON output). Queries naming entities/numbers absent from the context are rejected (`grounding_rejections`), repeated queries are filtered out, and rejected/failed hops fall back to the original query.

---

### Official HotpotQA Answer EM & F1 (`OpenQA_answer_em_f1.ipynb`)

`OpenQA_answer_em_f1.ipynb` generates short answers from the exact passages saved in `gap_results.jsonl` (`observedPassages`)—without re-running retrieval—and scores them against the official HotpotQA gold answers using the `hotpot_evaluate_v1.py` normalisation, Exact Match (EM), and F1 functions.

#### How to run in Google Colab
1. Open [Google Colab](https://colab.research.google.com/) and upload `OpenQA_answer_em_f1.ipynb`.
2. Click the **key icon (Secrets)** in the left sidebar, add **`GEMINI_API_KEY`**, and toggle **Notebook access ON**.
3. Upload your saved results zip (containing `gap_results.jsonl`, e.g. `openqa_gap_results.zip`) to `/content/` and make sure the filename in the notebook's `zipfile.ZipFile(...)` line matches it. Your saved results must come from this `OpenQA_gap_experiments.ipynb` file, after you run your queries. 
4. Run the setup cell (installs `datasets`, `openai`, and `huggingface_hub`, and downloads `data/passages.sqlite` from Hugging Face).
5. Run the scoring cell. It caches reader replies in `/content/em_eval/answer_cache.jsonl`, prints the Answer EM and F1 table, and exports official prediction files (`pred_*.json` with `{"answer": ..., "sp": ...}`).

#### Official Answer EM & F1 results (`n = 500`, `gemini-3.5-flash-lite`, `temperature=0`, `reasoning_effort="minimal"`)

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
