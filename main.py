import argparse
import json
import os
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


def run_gap_command(args, parser):
    """Download what the experiment needs, build the LLM client, and run the settings."""
    from gap_experiment import DEFAULT_SETTINGS, LLM_CACHE_DIR, run_gap_experiment
    from retrievers.gap import CachedLLM, openai_generate
    from retrievers.gap_search import check_modes, needs_llm

    # Parse "query:select" pairs and reject impossible ones before any download.
    settings = DEFAULT_SETTINGS
    if args.settings:
        settings = []
        for item in args.settings:
            query_mode, _, select_mode = item.partition(":")
            try:
                check_modes(query_mode, select_mode or "policy", llm=object())
            except ValueError as error:
                parser.error(str(error))
            settings.append((query_mode, select_mode or "policy"))
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")

    # Only build an LLM client if some setting calls one. The cache file is
    # per model and shared by all settings, so repeated prompts are free.
    llm = None
    if any(needs_llm(query_mode, select_mode) for query_mode, select_mode in settings):
        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            parser.error(f"Set the {args.api_key_env} environment variable to your API key.")
        generate = openai_generate(args.model, base_url=args.base_url, api_key=api_key,
                                   json_mode=not args.no_json_mode, reasoning_effort=args.reasoning_effort)
        cache = LLM_CACHE_DIR / f"{args.model.replace('/', '_')}.jsonl"
        llm = CachedLLM(generate, args.model, cache_path=cache, max_calls=args.max_llm_calls)

    download_release(links=args.links, experiment=True)
    corpus, bm25, dense = load_retrievers()
    try:
        links = HyperlinkRetriever(dense) if args.links else None
        suffix = "_links" if args.links else ""
        run_gap_experiment(
            corpus, bm25, dense, links=links, llm=llm, settings_to_run=settings, limit=args.limit,
            results_path=Path(f"data/gap_results{suffix}.jsonl"),
            summary_path=Path(f"data/gap_summary{suffix}.json"),
        )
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
    # gap-experiment: missing-information query experiments with the trained
    # policies loaded unchanged (nothing is retrained).
    gap = commands.add_parser("gap-experiment", help="Compare missing-information query settings on the report questions")
    gap.add_argument("--links", action="store_true", help="Use the policy with hyperlinks")
    gap.add_argument("--settings", nargs="+", metavar="QUERY:SELECT",
                     help="Settings to run, e.g. question:policy gap:policy (default: all six)")
    gap.add_argument("--limit", type=int, help="Only use the first N report questions (to test costs)")
    gap.add_argument("--model", default="gpt-4o-mini", help="Chat model for an OpenAI-compatible API")
    gap.add_argument("--base-url", help="OpenAI-compatible endpoint; omit for OpenAI itself")
    gap.add_argument("--max-llm-calls", type=int, help="Stop calling the API after this many calls")
    gap.add_argument("--no-json-mode", action="store_true", help="For providers without response_format")
    gap.add_argument("--reasoning-effort", help="Limit thinking on reasoning models, e.g. minimal or low")
    gap.add_argument("--api-key-env", default="OPENAI_API_KEY",
                     help="Environment variable that holds the API key, e.g. GEMINI_API_KEY")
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

    if args.command == "gap-experiment":
        run_gap_command(args, parser)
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
