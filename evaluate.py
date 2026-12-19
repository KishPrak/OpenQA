from pathlib import Path
from statistics import mean
import json
import random
from tqdm import tqdm

from retrievers.corpus import HOTPOT_REVISION, parquet_to_rows
from retrievers.dense import ENCODER_REVISION
from retrievers.oracle import build_training_dataset, load_gold_passages
from retrievers.policy import AdaptiveRetriever, save_policies, train_policies

SPLITS_PATH = Path("data/question_splits.json")
RESULTS_PATH = Path("data/retrieval_results.jsonl")
SUMMARY_PATH = Path("data/retrieval_summary.json")
SETTINGS_PATH = Path("data/retrieval_settings.json")
THRESHOLDS = (0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99, 0.995, 0.999)


def question_splits(rows, train_size, tuning_size, report_size, seed=42):
    unique = {}
    for row in sorted(rows, key=lambda row: row["id"]):
        unique.setdefault(row["question"], row)
    questions = list(unique.values())
    random.Random(seed).shuffle(questions)
    report_start = tuning_size
    train_start = tuning_size + report_size
    if train_start + train_size > len(questions):
        raise ValueError("Not enough distinct questions for the requested splits")
    return {
        "train": questions[train_start:train_start + train_size],
        "tuning": questions[:report_start],
        "report": questions[report_start:train_start]
    }


def handoff(row, result, gold_ids, threshold=None):
    observed_ids = []
    trace = []
    noHops = 0
    stop_reason = result["stop_reason"]
    for step in result["trace"]:
        if threshold is not None and step["answer_prob"] >= threshold:
            trace.append({**step, "action": "answer", "returned_ids": [], "searched": False})
            stop_reason = "answer"
            break
        trace.append(step)
        if step["searched"]:
            noHops += 1
            observed_ids.extend(step["returned_ids"])

    passages = {p["id"]: p["title"] for p in result["passages"]}
    hits = len(gold_ids.intersection(observed_ids))
    return {
        "id": row["id"],
        "question": row["question"],
        "stop_reason": stop_reason,
        "noHops": noHops,
        "observedPassages": [{"id": id, "title": passages[id]} for id in observed_ids],
        "gold_ids": sorted(gold_ids),
        "gold_recall": hits / len(gold_ids),
        "all_gold_found": hits == len(gold_ids),
        "trace": trace
    }


def summarize(records):
    return {
        "questions": len(records),
        "gold_recall": mean(row["gold_recall"] for row in records),
        "complete_evidence": mean(row["all_gold_found"] for row in records),
        "mean_hops": mean(row["noHops"] for row in records),
        "mean_passages": mean(len(row["observedPassages"]) for row in records),
        "learned_stops": sum(row["stop_reason"] == "answer" for row in records),
        "premature_stops": sum(row["stop_reason"] == "answer" and not row["all_gold_found"] for row in records)
    }


def coverage_losses(fixed, stopped):
    return [
        full["id"] for full, early in zip(fixed, stopped, strict=True)
        if full["all_gold_found"] and not early["all_gold_found"]
    ]


def evaluate_handoffs(runs, threshold=None):
    return [handoff(row, result, gold_ids, threshold) for row, result, gold_ids in runs]


def tune_stopping(runs):
    fixed = evaluate_handoffs(runs)
    metrics = {"fixed": summarize(fixed)}
    best_hops = metrics["fixed"]["mean_hops"]
    selected = None
    #replay each threshold on the same route until it would choose to answer
    for threshold in THRESHOLDS:
        records = evaluate_handoffs(runs, threshold)
        summary = summarize(records)
        losses = coverage_losses(fixed, records)
        metrics[str(threshold)] = {**summary, "coverage_losses": len(losses)}
        if not losses and summary["mean_hops"] < best_hops:
            selected, best_hops = threshold, summary["mean_hops"]
    return selected, metrics


def retrieval_runs(adaptive, rows, gold, top_k, max_hops, desc, method=None):
    return [
        (
            row,
            adaptive.search(row["question"], top_k=top_k, max_hops=max_hops, threshold=None, method=method),
            set(gold[row["question"]])
        )
        for row in tqdm(rows, desc=desc)
    ]


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def run_experiment(corpus, bm25, dense, train_sizes, tuning_size, report_size, top_k=5, max_hops=3):
    splits = question_splits(
        parquet_to_rows(columns_wanted=["id", "question"]),
        max(train_sizes), tuning_size, report_size
    )
    write_json(SPLITS_PATH, splits)
    build_training_dataset(corpus, bm25, dense, questions=[row["question"] for row in splits["train"]])
    models = train_policies(dense, train_sizes)
    gold = load_gold_passages()

    #the two fixed retrievers use the same questions and budget as adaptive retrieval
    adaptive = AdaptiveRetriever(corpus, bm25, dense, None, None)
    baselines = {}
    summaries = {}
    settings = {
        "top_k": top_k,
        "max_hops": max_hops,
        "seed": 42,
        "hotpot_revision": HOTPOT_REVISION,
        "encoder_revision": ENCODER_REVISION,
        "training_questions": max(train_sizes),
        "tuning_questions": tuning_size,
        "report_questions": report_size
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as output:
        for method in ("bm25", "dense"):
            runs = retrieval_runs(adaptive, splits["report"], gold, top_k, max_hops, method, method)
            records = evaluate_handoffs(runs)
            baselines[method] = summarize(records)
            for record in records:
                output.write(json.dumps({"method": method, **record}) + "\n")

        for size, (stopping_model, retrieval_model) in models.items():
            adaptive = AdaptiveRetriever(corpus, bm25, dense, stopping_model, retrieval_model)
            tuning = retrieval_runs(adaptive, splits["tuning"], gold, top_k, max_hops, f"Tuning {size}")
            threshold, tuning_metrics = tune_stopping(tuning)
            reporting = retrieval_runs(adaptive, splits["report"], gold, top_k, max_hops, f"Reporting {size}")
            fixed = evaluate_handoffs(reporting)
            report = {}
            methods = {"adaptive_fixed": None, "adaptive_stop_0.5": 0.5}
            if threshold is not None:
                methods["adaptive_stop_tuned"] = threshold

            for method, candidate in methods.items():
                records = fixed if candidate is None else evaluate_handoffs(reporting, candidate)
                report[method] = {**summarize(records), "coverage_loss_ids": coverage_losses(fixed, records)}
                for record in records:
                    output.write(json.dumps({"method": method, "train_size": size, **record}) + "\n")

            tuned = report.get("adaptive_stop_tuned")
            default = None
            if tuned and not tuned["coverage_loss_ids"] and tuned["mean_hops"] < report["adaptive_fixed"]["mean_hops"]:
                default = threshold
            summaries[size] = {
                "tuned_threshold": threshold,
                "default_threshold": default,
                "tuning": tuning_metrics,
                "report": report
            }
            print(f"{size} questions: tuned threshold={threshold}, default threshold={default}", flush=True)

    settings["threshold"] = summaries[max(train_sizes)]["default_threshold"]
    save_policies(*models[max(train_sizes)])
    write_json(SETTINGS_PATH, settings)
    write_json(SUMMARY_PATH, {"settings": settings, "baselines": baselines, "adaptive": summaries})
    print(f"Results: {SUMMARY_PATH} and {RESULTS_PATH}")
