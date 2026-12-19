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
