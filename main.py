"""Essential functionality: run each OpenQA retrieval stage from one CLI.

Optional optimisations: none. Each command opens only the components it uses.
"""

import argparse
import json
import sys
from pathlib import Path

from retrievers.corpus import Corpus, build_corpus


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def arguments(argv=None):
    """Parse explicit stage arguments without a separate configuration layer."""
    parser = argparse.ArgumentParser(description="Build and run OpenQA retrievers.")
    parser.add_argument("--run-dir", type=Path, default=Path("runs/retrieval"))
    commands = parser.add_subparsers(dest="command", required=True)

    corpus = commands.add_parser("corpus", help="build the pinned HotpotQA corpus and Train split")
    corpus.add_argument("--data-dir", type=Path, help="read verified local copies of the pinned shards")
    passage = commands.add_parser("passage", help="inspect a passage by ID")
    passage.add_argument("--id", type=int, required=True)
    index = commands.add_parser("index", help="build or verify one standalone index")
    index.add_argument("--backend", choices=("bm25", "dense"), required=True)
    index.add_argument("--batch-size", type=positive_int, default=64)

    examples = commands.add_parser("examples", help="write Train question states and oracle labels")
    examples.add_argument("--limit", type=positive_int, default=500)
    examples.add_argument("--data-dir", type=Path)
    examples.add_argument("--rounds", type=int, choices=(1, 2), default=2)
    examples.add_argument("--passages-per-round", type=positive_int, default=5)
    examples.add_argument("--query-strategy", choices=("question", "title"), default="question")
    train = commands.add_parser("train", help="fit and save a selector using labeled examples")

    search = commands.add_parser("search", help="search one backend and print ranked passages")
    search.add_argument("--backend", choices=("bm25", "dense", "adaptive"), required=True)
    search.add_argument("--query", required=True)
    search.add_argument("--top-k", type=positive_int, default=10)
    search.add_argument("--trace", action="store_true", help="show adaptive backend choices")

    for command in (index, examples, search, train):
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)
    if args.command == "search" and args.trace and args.backend != "adaptive":
        parser.error("--trace is available for the adaptive backend")
    return args


def standalone(name, corpus, run_dir, device):
    """Open one standalone index without loading the other backend."""
    if name == "bm25":
        from retrievers.bm25 import BM25Retriever

        return BM25Retriever(corpus, run_dir / "bm25")
    from retrievers.dense import DenseRetriever

    return DenseRetriever(corpus, run_dir / "dense", device=device)


def run(args):
    """Execute a standalone stage and return its small report or search hits."""
    root = args.run_dir
    if args.command == "corpus":
        return build_corpus(root, args.data_dir)

    with Corpus(root / "corpus") as corpus:
        if args.command == "passage":
            return corpus.get(args.id)
        if args.command == "index":
            if args.backend == "bm25":
                from retrievers.bm25 import build_bm25

                return build_bm25(corpus, root / "bm25")
            from retrievers.dense import build_dense

            return build_dense(corpus, root / "dense", device=args.device, batch_size=args.batch_size)
        if args.command == "search" and args.backend != "adaptive":
            retriever = standalone(args.backend, corpus, root, args.device)
            return retriever.search(args.query, args.top_k)

        backends = {name: standalone(name, corpus, root, args.device) for name in ("bm25", "dense")}
        if args.command == "examples":
            from retrievers.oracle import generate_examples

            settings = {key: getattr(args, key) for key in ("rounds", "passages_per_round", "query_strategy")}
            return generate_examples(root, corpus, backends, args.limit, settings, args.data_dir)
        if args.command == "train":
            from retrievers.policy import train_policy

            return train_policy(root, backends)

        from retrievers.policy import AdaptiveRetriever

        retriever = AdaptiveRetriever.load(backends, root / "policy.joblib")
        trace = [] if args.trace else None
        hits = retriever.search(args.query, args.top_k, trace=trace)
        return {"hits": hits, "trace": trace} if args.trace else hits


def main(argv=None):
    try:
        print(json.dumps(run(arguments(argv)), indent=2, ensure_ascii=False))
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
