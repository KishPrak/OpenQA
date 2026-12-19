import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download

from evaluate import LINK_SUMMARY_PATH, SETTINGS_PATH, SPLITS_PATH, run_experiment, run_link_ablation
from retrievers.bm25 import BM25Retriever
from retrievers.corpus import Corpus, HOTPOT_DATA_PATH, build_corpus, download_data
from retrievers.dense import DenseRetriever
from retrievers.hyperlinks import LINKS_PATH, HyperlinkRetriever, build_link_graph
from retrievers.oracle import GOLD_PASSAGES_PATH, TRAINING_DATA_PATH, build_gold_ids
from retrievers.policy import AdaptiveRetriever, MODELS_PATH, load_policies

CORPUS_PATH = Path("data/passages.sqlite")
BM25_PATH = Path("data/bm25")
DENSE_PATH = Path("data/dense")
HUB_REPO = "KishPrak/openqa-aiso-retrieval"
HUB_REVISION = "0c06593e8bdeaf36109c626831461c12e7ec1f78"


def load_retrievers():
    corpus = Corpus(CORPUS_PATH)
    return corpus, BM25Retriever(corpus, BM25_PATH), DenseRetriever(corpus, DENSE_PATH)


def prepare_experiment():
    CORPUS_PATH.parent.mkdir(exist_ok=True)
    if len(list(HOTPOT_DATA_PATH.glob("train-*.parquet"))) != 2:
        download_data()
    if not CORPUS_PATH.exists():
        build_corpus(CORPUS_PATH)
    if not GOLD_PASSAGES_PATH.exists():
        build_gold_ids()
    return load_retrievers()


def download_release(links=False, experiment=False):
    files = [
        CORPUS_PATH, DENSE_PATH, BM25_PATH / "meta.json", SETTINGS_PATH,
        MODELS_PATH / "stopping.joblib", MODELS_PATH / "retrieval.joblib"
    ]
    if links:
        files += [
            LINKS_PATH, LINK_SUMMARY_PATH,
            MODELS_PATH / "stopping_links.joblib", MODELS_PATH / "retrieval_links.joblib"
        ]
    if experiment:
        files += [SPLITS_PATH, GOLD_PASSAGES_PATH, TRAINING_DATA_PATH, LINKS_PATH]
    if all(path.is_file() for path in files):
        return

    snapshot_download(
        repo_id=HUB_REPO, repo_type="dataset", revision=HUB_REVISION, local_dir=".", token=False,
        allow_patterns=[path.as_posix() for path in files] + ["data/bm25/*"]
    )


def run_question(question, use_links=False):
    download_release(links=use_links)
    settings = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    corpus, bm25, dense = load_retrievers()
    try:
        links = HyperlinkRetriever(dense) if use_links else None
        if use_links:
            settings = json.loads(LINK_SUMMARY_PATH.read_text(encoding="utf-8"))["settings"]
        adaptive = AdaptiveRetriever(corpus, bm25, dense, *load_policies("_links" if use_links else ""), links=links)
        result = adaptive.search(
            question, top_k=settings["top_k"], max_hops=settings["max_hops"], threshold=settings["threshold"]
        )
        print(json.dumps(result, indent=2))
    finally:
        corpus.close()


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Retrieve passages for a question")
    run.add_argument("question")
    run.add_argument("--links", action="store_true", help="Use the policy with hyperlinks")
    ablation = commands.add_parser("ablate-links", help="Repeat the hyperlink ablation on the saved questions")
    ablation.add_argument("--rebuild-links", action="store_true", help="Build links from the source Wikipedia abstracts")
    experiment = commands.add_parser("experiment", help="Train the policies and compare retrieval and stopping")
    experiment.add_argument("--train-sizes", type=int, nargs="+", default=[100, 1000])
    experiment.add_argument("--tuning-size", type=int, default=200)
    experiment.add_argument("--report-size", type=int, default=500)
    args = parser.parse_args()

    if args.command == "run":
        run_question(args.question, args.links)
        return

    if args.command == "ablate-links":
        download_release(experiment=True)
        corpus, bm25, dense = load_retrievers()
        try:
            if args.rebuild_links or not LINKS_PATH.exists():
                build_link_graph(corpus)
            run_link_ablation(corpus, bm25, dense, HyperlinkRetriever(dense))
        finally:
            corpus.close()
        return

    if min(*args.train_sizes, args.tuning_size, args.report_size) < 1:
        parser.error("Question counts must be positive.")
    corpus, bm25, dense = prepare_experiment()
    try:
        run_experiment(corpus, bm25, dense, sorted(set(args.train_sizes)), args.tuning_size, args.report_size)
    finally:
        corpus.close()


if __name__ == "__main__":
    main()
