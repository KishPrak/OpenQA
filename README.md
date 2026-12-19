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

6. To repeat the experiment, run `python main.py experiment`.

## Results

We set aside 500 HotpotQA questions from training. All methods used the same passage collection. The adaptive models shown here trained on 1,000 questions.

| Method | All supporting passages found | Supporting passages found | Average hops | Average passages seen |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 54.6% | 74.3% | 3.00 | 15.00 |
| Dense | 33.0% | 59.8% | 3.00 | 15.00 |
| Adaptive, fixed hops | 52.0% | 72.8% | 3.00 | 15.00 |
| Adaptive, early stop at 0.5 | 47.8% | 70.0% | 2.27 | 11.33 |
| Adaptive, tuned early stop at 0.999 | 51.8% | 72.7% | 2.96 | 14.79 |

The tuned stop missed complete evidence on one question that the fixed-hop run covered, so the release keeps the fixed hop budget. The [per-question results](https://huggingface.co/datasets/KishPrak/openqa-aiso-retrieval/resolve/e38db4bc6cd5ec967394b5be3655e35ebb650474/data/retrieval_results.jsonl) include `noHops` and `observedPassages`.
