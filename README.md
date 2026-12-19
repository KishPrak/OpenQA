# OpenQA

## Run

1. Open a terminal in this folder and use Python 3.13.
2. Create and activate an environment.

   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

3. Install [PyTorch](https://pytorch.org/get-started/locally/) using the command for your CUDA-capable GPU. If you choose a different PyTorch version, update the `torch` line in `requirements.txt` to match.
4. Install the other packages.

   ```powershell
   python -m pip install -r requirements.txt
   ```

5. Try a question. The first run downloads about 1.5 GB of prepared files.

   ```powershell
   python main.py run "What is the length of the track where the 2013 Liqui Moly Bathurst 12 Hour was staged?"
   ```

6. Run `python main.py run "Your question" --links` to let the policy choose BM25, dense retrieval, or a link in a passage it has found. This downloads the link graph with the models.
7. To repeat the experiments, run `python main.py experiment` or `python main.py ablate-links`.

## Results

We set aside 500 HotpotQA questions from training. All methods used the same passage collection. The adaptive models shown here trained on 1,000 questions.

Passage EM requires the passages seen at stopping to match the gold set exactly. Passage F1 gives partial credit and counts extra passages. The “All gold found” column counts questions where both supporting passages were seen, even with extras.

| Method | Passage EM | Passage F1 | All gold found | Average hops | Average passages seen |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.00% | 17.48% | 54.6% | 3.00 | 15.00 |
| Dense | 0.00% | 14.07% | 33.0% | 3.00 | 15.00 |
| Adaptive, fixed hops | 0.00% | 17.13% | 52.0% | 3.00 | 15.00 |
| Adaptive with links, fixed hops | 0.00% | 18.90% | 66.4% | 3.00 | 14.95 |
| Adaptive, early stop at 0.5 | 0.00% | 25.01% | 47.8% | 2.27 | 11.33 |
| Adaptive, tuned early stop at 0.999 | 0.00% | 17.67% | 51.8% | 2.96 | 14.79 |
| Adaptive with links, early stop at 0.5 | 0.00% | 26.30% | 59.0% | 2.27 | 11.31 |
| Adaptive with links, tuned early stop at 0.999 | 0.00% | 18.98% | 66.4% | 2.99 | 14.92 |

Under the same three-hop budget, the link policy followed at least one link on 309 of the 500 questions. It uses the original outgoing links from the [HotpotQA Wikipedia abstracts](https://hotpotqa.github.io/wiki-readme.html). Both policies retrieve from the same passage collection.

The per-question results include `noHops` and `observedPassages`. [BM25, dense, and adaptive results](https://huggingface.co/datasets/KishPrak/openqa-aiso-retrieval/resolve/0c06593e8bdeaf36109c626831461c12e7ec1f78/data/retrieval_results.jsonl) · [Hyperlink results](https://huggingface.co/datasets/KishPrak/openqa-aiso-retrieval/resolve/0c06593e8bdeaf36109c626831461c12e7ec1f78/data/hyperlink_results.jsonl)
