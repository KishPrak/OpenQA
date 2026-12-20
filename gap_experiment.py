"""Missing-information query experiments on the saved report questions.

Runs GapAdaptiveRetriever in several (query_mode, select_mode) settings on
the same 500 report questions used for the main results table, and scores
them with the same functions (handoff, summarize), so every row is directly
comparable with the existing table. No model is trained or retrained.

For each setting it reports:
  fixed       all hops (the max_hops budget), like "Adaptive, fixed hops"
  stop_<t>    the trained stopping model replayed at cutoff t (0.5 and the saved default)
  llm_stop    stop at the first hop where the LLM said the passages were sufficient
              (only for settings that use the gap prompt)
"""

import json
from collections import Counter
from pathlib import Path
from statistics import mean

from tqdm import tqdm

from evaluate import LINK_SUMMARY_PATH, SETTINGS_PATH, SPLITS_PATH, evaluate_handoffs, summarize, write_json
from retrievers.gap_search import GapAdaptiveRetriever, needs_llm
from retrievers.oracle import load_gold_passages
from retrievers.policy import load_policies

GAP_RESULTS_PATH = Path("data/gap_results.jsonl")
GAP_SUMMARY_PATH = Path("data/gap_summary.json")
LLM_CACHE_DIR = Path("data/llm_cache")

# The four runs of the 2 x 2 design plus the control and the upper bound.
DEFAULT_SETTINGS = [
    ("question", "policy"),    # run 1: baseline, should match "Adaptive, fixed hops"
    ("gap", "policy"),         # run 2: does missing info improve query reformulation?
    ("question", "gap"),       # run 3: does missing info improve retrieval selection?
    ("gap", "gap"),            # run 4: both together
    ("rewrite", "policy"),     # control: LLM rewrite without stating what is missing
    ("oracle_gap", "policy"),  # upper bound: perfect missing-information query
]


def load_run_settings(use_links):
    """Hop budget, top_k and saved stopping cutoff for the chosen policy."""
    if use_links:
        return json.loads(LINK_SUMMARY_PATH.read_text(encoding="utf-8"))["settings"]
    return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))


def report_rows(limit=None):
    """The saved report questions, optionally only the first `limit` of them."""
    rows = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))["report"]
    return rows[:limit] if limit else rows


def run_setting(retriever, rows, gold, top_k, max_hops):
    """Retrieve for every question with all hops (threshold=None)."""
    runs = []
    for row in tqdm(rows, desc=retriever.name):
        gold_ids = set(gold[row["question"]])
        result = retriever.search(row["question"], top_k=top_k, max_hops=max_hops,
                                  threshold=None, gold_ids=gold_ids)
        runs.append((row, result, gold_ids))
    return runs


def with_llm_stop(runs):
    """Copy the runs so that the LLM's "sufficient" flag acts as the stop signal.

    handoff() stops at the first step whose answer_prob reaches the cutoff,
    so the flag is written into answer_prob (1.0 if sufficient, else 0.0)
    and the copy is replayed at cutoff 0.5.
    """
    replayed = []
    for row, result, gold_ids in runs:
        trace = [{**step, "answer_prob": 1.0 if (step.get("plan") or {}).get("sufficient") else 0.0}
                 for step in result["trace"]]
        replayed.append((row, {**result, "trace": trace}, gold_ids))
    return replayed


def step_statistics(runs):
    """How the switches behaved on the hops where they could act (hop > 0, searched)."""
    steps = [step for _, result, _ in runs for step in result["trace"] if step["hop"] > 0 and step["searched"]]
    if not steps:
        return {}
    return {
        "switch_hops": len(steps),
        "query_status": dict(Counter(step["query_status"] for step in steps)),
        "action_status": dict(Counter(step["action_status"] for step in steps)),
        "query_changed": round(mean(step["query"] != step["policy_query"] for step in steps), 4),
        "action_changed": round(mean(step["action"] != step["policy_action"] for step in steps), 4),
        # Hallucination signal: hops where every candidate query named something
        # absent from the question and passages, so it was rejected.
        "grounding_rejections": sum("ungrounded" in step["query_status"] for step in steps),
        "link_hops": sum(step["action"] == "link" for step in steps),
    }


def evaluate_setting(retriever, rows, gold, settings, output):
    """Run one setting, score every variant, and write per-question records."""
    calls_before = retriever.llm.api_calls if retriever.llm else 0
    runs = run_setting(retriever, rows, gold, settings["top_k"], settings["max_hops"])

    variants = {"fixed": evaluate_handoffs(runs), "stop_0.5": evaluate_handoffs(runs, 0.5)}
    if settings.get("threshold") is not None:
        variants[f"stop_{settings['threshold']}"] = evaluate_handoffs(runs, settings["threshold"])
    # Only the gap prompt asks whether the passages are sufficient.
    if "gap" in (retriever.query_mode, retriever.select_mode):
        variants["llm_stop"] = evaluate_handoffs(with_llm_stop(runs), 0.5)

    report = {}
    for variant, records in variants.items():
        report[variant] = summarize(records)
        for record in records:
            output.write(json.dumps({"method": retriever.name, "variant": variant, **record}) + "\n")

    return {
        "query_mode": retriever.query_mode,
        "select_mode": retriever.select_mode,
        "report": report,
        "switches": step_statistics(runs),
        "api_calls": (retriever.llm.api_calls - calls_before) if retriever.llm else 0,
    }


def run_gap_experiment(corpus, bm25, dense, links=None, llm=None, settings_to_run=DEFAULT_SETTINGS,
                       limit=None, results_path=GAP_RESULTS_PATH, summary_path=GAP_SUMMARY_PATH):
    """Run every requested setting on the report questions and save the results."""
    use_links = links is not None
    settings = load_run_settings(use_links)
    models = load_policies("_links" if use_links else "")
    rows = report_rows(limit)
    gold = load_gold_passages()

    summaries = []
    with open(results_path, "w", encoding="utf-8") as output:
        for query_mode, select_mode in settings_to_run:
            retriever = GapAdaptiveRetriever(
                corpus, bm25, dense, *models, links=links,
                llm=llm if needs_llm(query_mode, select_mode) else None,
                query_mode=query_mode, select_mode=select_mode,
            )
            summaries.append(evaluate_setting(retriever, rows, gold, settings, output))

    summary = {
        "settings": settings,
        "links": use_links,
        "questions": len(rows),
        "llm_model": llm.model_name if llm else None,
        "api_calls_total": llm.api_calls if llm else 0,
        "cache_hits_total": llm.cache_hits if llm else 0,
        "results": summaries,
    }
    write_json(summary_path, summary)
    print_table(summary)
    print(f"Results: {summary_path} and {results_path}")
    return summary


def table_rows(summary):
    """Flatten a saved summary into one row per setting and variant."""
    rows = []
    for result in summary["results"]:
        for variant, scores in result["report"].items():
            rows.append({
                "query_mode": result["query_mode"],
                "select_mode": result["select_mode"],
                "variant": variant,
                "top2_em": scores["top2_passage_em"],
                "top2_f1": scores["top2_passage_f1"],
                "all_passage_f1": scores["passage_f1"],
                "all_gold_found": scores["complete_evidence"],
                "mean_hops": scores["mean_hops"],
                "mean_passages": scores["mean_passages"],
                "api_calls": result["api_calls"],
            })
    return rows


def print_table(summary):
    """Print the results in the same columns as the README table."""
    header = f"{'setting':<24}{'variant':<12}{'top2 EM':>9}{'top2 F1':>9}{'all F1':>9}{'all gold':>10}{'hops':>7}{'passages':>10}"
    print(header)
    print("-" * len(header))
    for row in table_rows(summary):
        setting = f"{row['query_mode']}/{row['select_mode']}"
        print(f"{setting:<24}{row['variant']:<12}{row['top2_em']:>9.2%}{row['top2_f1']:>9.2%}"
              f"{row['all_passage_f1']:>9.2%}{row['all_gold_found']:>10.1%}{row['mean_hops']:>7.3f}{row['mean_passages']:>10.2f}")
