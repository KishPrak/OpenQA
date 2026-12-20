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
   - Start with `LIMIT = 5` or `LIMIT = 20` for a quick test, then set `LIMIT = None` (or `500`) for the full run.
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

## Results

We set aside 500 HotpotQA questions from training. All methods used the same passage collection. The adaptive models shown here trained on 1,000 questions.

Top-two passage EM and F1 compare the first two passages in retrieval order with the two gold passages. EM requires an exact match. All-passage F1 and all-gold coverage score every passage seen before stopping.

| Method | Top-two passage EM | Top-two passage F1 | All-passage F1 | All gold found | Average hops | Average passages seen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 24.00% | 55.60% | 17.48% | 54.6% | 3.000 | 15.00 |
| Dense | 13.80% | 45.00% | 14.07% | 33.0% | 3.000 | 15.00 |
| Adaptive, fixed hops | 22.60% | 53.50% | 17.13% | 52.0% | 3.000 | 15.00 |
| Adaptive with links, fixed hops | 22.20% | 53.10% | 18.90% | 66.4% | 3.000 | 14.95 |
| Adaptive, early stop at 0.5 | 22.60% | 53.30% | 25.01% | 47.8% | 2.266 | 11.33 |
| Adaptive, tuned early stop at 0.999 | 22.60% | 53.50% | 17.67% | 51.8% | 2.958 | 14.79 |
| Adaptive with links, early stop at 0.5 | 21.80% | 52.60% | 26.30% | 59.0% | 2.268 | 11.31 |
| Adaptive with links, replay at 0.95 | 22.20% | 53.00% | 20.67% | 65.0% | 2.836 | 14.13 |
| Adaptive with links, tuned early stop at 0.999 | 22.20% | 53.10% | 18.98% | 66.4% | 2.994 | 14.92 |

The 0.95 row replays the same hyperlink retrieval traces at a lower stop cutoff. Compared with 0.999, it saves 79 searches across the 500 questions and finds both gold passages for seven fewer questions.

Under the same three-hop budget, the link policy followed at least one link on 309 of the 500 questions. It uses the original outgoing links from the [HotpotQA Wikipedia abstracts](https://hotpotqa.github.io/wiki-readme.html). Both policies retrieve from the same passage collection.

The per-question results include `noHops` and `observedPassages`. [BM25, dense, and adaptive results](https://huggingface.co/datasets/KishPrak/openqa-aiso-retrieval/resolve/0c06593e8bdeaf36109c626831461c12e7ec1f78/data/retrieval_results.jsonl) · [Hyperlink results](https://huggingface.co/datasets/KishPrak/openqa-aiso-retrieval/resolve/0c06593e8bdeaf36109c626831461c12e7ec1f78/data/hyperlink_results.jsonl)

### Missing-information query results (`n = 500`, `gemini-3.5-flash-lite`, no retraining)

Run used 2,197 real API calls and 1,803 cache hits (`top_k=5`, `max_hops=3`, `links=false`).

| Arm (`query:select`) | Variant | Gold recall | All gold found | All-passage F1 | Average hops | Average passages | Premature stops | API calls |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `question:policy` (baseline) | `fixed` | 72.8% | 52.0% | 17.13% | 3.000 | 15.00 | 0 | 0 |
| `question:policy` (baseline) | `stop_0.5` | 70.0% | 47.8% | 25.01% | 2.266 | 11.33 | 102 | 0 |
| `gap:policy` | `fixed` | 86.9% | 77.6% | 20.45% | 3.000 | 15.00 | 0 | 800 |
| `gap:policy` | `stop_0.5` | 80.0% | 65.8% | 27.38% | 2.264 | 11.32 | 96 | 800 |
| `gap:policy` | `llm_stop` | 85.6% | 75.0% | **31.34%** | **2.142** | **10.71** | **43** | 800 |
| `question:gap` | `fixed` | 73.2% | 53.2% | 17.22% | 3.000 | 15.00 | 0 | 297 |
| `question:gap` | `llm_stop` | 72.4% | 51.6% | 26.64% | 2.310 | 11.55 | 38 | 297 |
| `gap:gap` | `fixed` | 86.6% | 77.0% | 20.41% | 3.000 | 14.98 | 0 | 140 |
| `gap:gap` | `llm_stop` | 85.1% | 74.0% | 31.16% | 2.152 | 10.74 | 43 | 140 |
| `rewrite:policy` (control) | `fixed` | **88.3%** | **80.0%** | 20.82% | 3.000 | 14.98 | 0 | 960 |
| `rewrite:policy` (control) | `stop_0.5` | 81.6% | 68.4% | 27.93% | 2.258 | 11.28 | 93 | 960 |
| `oracle_gap:policy` (upper bound) | `fixed` | 97.0% | 95.2% | 22.84% | 3.000 | 14.99 | 0 | 0 |
| `oracle_gap:policy` (upper bound) | `stop_0.5` | 88.8% | 81.2% | 29.63% | 2.262 | 11.31 | 78 | 0 |
