"""Evaluate ranking models using real TechSeek searches and user judgments."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .ranker import Ranker

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
INDEX_PATH = DATA_DIR / "inverted_index.json"
SEARCH_LOGS_PATH = DATA_DIR / "search_logs.json"
JUDGMENTS_PATH = DATA_DIR / "relevance_judgments.json"
OUTPUT_DIR = PROJECT_DIR
TOP_K = 5


def read_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def normalize_query(query: str) -> str:
    return " ".join(query.casefold().split())


def load_evaluation_sets(indexed_ids: set[str]) -> tuple[list[dict], dict]:
    """Create complete query judgment sets from saved searches and user ratings."""
    logs = read_json(SEARCH_LOGS_PATH)
    saved = read_json(JUDGMENTS_PATH)
    if not isinstance(logs, list):
        raise ValueError("data/search_logs.json must contain a JSON list.")
    if not isinstance(saved, dict) or not isinstance(saved.get("judgments"), list):
        raise ValueError("data/relevance_judgments.json has an invalid structure.")

    queries: dict[str, dict] = {}
    for log in logs:
        query = str(log.get("query", "")).strip()
        key = log.get("query_key") or normalize_query(query)
        if not query or not key:
            continue

        entry = queries.setdefault(
            key,
            {"query": query, "candidate_ids": set(), "searches": 0},
        )
        entry["query"] = query
        entry["searches"] += 1
        for results in (log.get("results_by_method") or {}).values():
            if isinstance(results, list):
                entry["candidate_ids"].update(
                    str(item["doc_id"])
                    for item in results
                    if isinstance(item, dict) and item.get("doc_id")
                )

    judgments_by_query: dict[str, dict[str, int]] = {}
    for item in saved["judgments"]:
        if not isinstance(item, dict):
            continue
        key = item.get("query_key") or normalize_query(str(item.get("query", "")))
        doc_id = str(item.get("doc_id", ""))
        relevance = item.get("relevance")
        if key and doc_id and relevance in (0, 1, 2):
            judgments_by_query.setdefault(key, {})[doc_id] = int(relevance)

    complete_sets = []
    skipped = {"not_in_search_history": 0, "incomplete": 0, "missing_from_index": 0, "no_relevant_docs": 0}

    for key, judgments in judgments_by_query.items():
        query_info = queries.get(key)
        if not query_info:
            skipped["not_in_search_history"] += 1
            continue

        candidates = query_info["candidate_ids"]
        if not candidates or not candidates.issubset(judgments.keys()):
            skipped["incomplete"] += 1
            continue
        if not candidates.issubset(indexed_ids):
            skipped["missing_from_index"] += 1
            continue
        if not any(judgments[doc_id] > 0 for doc_id in candidates):
            skipped["no_relevant_docs"] += 1
            continue

        complete_sets.append(
            {
                "query": query_info["query"],
                "query_key": key,
                "judgments": {doc_id: judgments[doc_id] for doc_id in candidates},
                "candidate_ids": candidates,
                "searches": query_info["searches"],
            }
        )

    if not complete_sets:
        raise ValueError(
            "There are no fully judged search queries yet. Open TechSeek's Evaluation page, "
            "rate every candidate for at least one query, and save the judgments. "
            f"Skipped: {skipped}"
        )

    return complete_sets, skipped


def baseline_tf_search(ranker: Ranker, query: str, top_k: int) -> list[str]:
    scores: dict[str, float] = {}
    for term, query_tf in Counter(ranker.preprocess_query(query)).items():
        for doc_id, term_tf in ranker.postings.get(term, {}).items():
            scores[doc_id] = scores.get(doc_id, 0.0) + float(term_tf) * query_tf
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))[:top_k]


def rank_query(ranker: Ranker, query: str, method: str, candidate_ids: set[str]) -> list[str]:
    if method == "Baseline TF":
        ranked = baseline_tf_search(ranker, query, ranker.num_docs)
    else:
        ranker_method = "tfidf" if method == "TF-IDF" else "bm25"
        ranked = [
            result.doc_id
            for result in ranker.search(query, top_k=ranker.num_docs, method=ranker_method)
        ]
    # Compare only documents that were actually presented for judgment.
    return [doc_id for doc_id in ranked if doc_id in candidate_ids]


def metrics_at_k(ranked_ids: list[str], judgments: dict[str, int], k: int = TOP_K) -> dict[str, float]:
    relevant = {doc_id for doc_id, grade in judgments.items() if grade > 0}
    top_ids = ranked_ids[:k]
    hits = sum(doc_id in relevant for doc_id in top_ids)
    precision = hits / k
    recall = hits / len(relevant) if relevant else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    seen = 0
    average_precision_sum = 0.0
    for position, doc_id in enumerate(top_ids, start=1):
        if doc_id in relevant:
            seen += 1
            average_precision_sum += seen / position
    average_precision = average_precision_sum / min(len(relevant), k) if relevant else 0.0

    # Graded NDCG: 0 = not relevant, 1 = partially relevant, 2 = highly relevant.
    dcg = sum(
        (2 ** judgments[doc_id] - 1) / math.log2(position + 1)
        for position, doc_id in enumerate(top_ids, start=1)
    )
    ideal_grades = sorted(judgments.values(), reverse=True)[:k]
    idcg = sum(
        (2 ** grade - 1) / math.log2(position + 1)
        for position, grade in enumerate(ideal_grades, start=1)
    )

    return {
        f"Precision@{k}": precision,
        f"Recall@{k}": recall,
        f"F1@{k}": f1,
        f"MAP@{k}": average_precision,
        f"NDCG@{k}": dcg / idcg if idcg else 0.0,
    }


def evaluate(ranker: Ranker, evaluation_sets: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    methods = ("Baseline TF", "TF-IDF", "BM25")
    rows = []

    for item in evaluation_sets:
        for method in methods:
            ranked_ids = rank_query(
                ranker, item["query"], method, item["candidate_ids"]
            )
            rows.append(
                {
                    "Query": item["query"],
                    "Method": method,
                    "Judged documents": len(item["candidate_ids"]),
                    "Searches": item["searches"],
                    **metrics_at_k(ranked_ids, item["judgments"]),
                }
            )

    details = pd.DataFrame(rows)
    metric_columns = [
        f"Precision@{TOP_K}",
        f"Recall@{TOP_K}",
        f"F1@{TOP_K}",
        f"MAP@{TOP_K}",
        f"NDCG@{TOP_K}",
    ]
    summary = details.groupby("Method", as_index=False)[metric_columns].mean()
    return details, summary


def save_chart(summary: pd.DataFrame) -> None:
    metric_columns = [
        f"Precision@{TOP_K}",
        f"Recall@{TOP_K}",
        f"F1@{TOP_K}",
        f"MAP@{TOP_K}",
        f"NDCG@{TOP_K}",
    ]
    methods = ["Baseline TF", "TF-IDF", "BM25"]
    plot_data = summary.set_index("Method").reindex(methods)
    x_positions = list(range(len(metric_columns)))
    width = 0.24

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for position, method in enumerate(methods):
        offsets = [x + (position - 1) * width for x in x_positions]
        ax.bar(offsets, plot_data.loc[method, metric_columns].values, width, label=method)

    ax.set_xticks(x_positions, metric_columns)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("TechSeek Ranking Evaluation")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "IR_Models_Comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    if not INDEX_PATH.is_file():
        raise FileNotFoundError(f"Search index not found: {INDEX_PATH}")

    ranker = Ranker(index_path=INDEX_PATH, method="bm25")
    evaluation_sets, skipped = load_evaluation_sets(set(ranker.doc_metadata))
    details, summary = evaluate(ranker, evaluation_sets)

    details.to_csv(OUTPUT_DIR / "detailed_evaluation.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "final_average_results.csv", index=False)
    save_chart(summary)

    print(f"Indexed documents: {ranker.num_docs}")
    print(f"Fully judged real queries: {len(evaluation_sets)}")
    print(f"Skipped query groups: {skipped}")
    print("\nFINAL AVERAGE RESULTS")
    print(summary.round(4).to_string(index=False))
    print("\nSaved: detailed_evaluation.csv, final_average_results.csv, IR_Models_Comparison.png")
    print("Metrics use a pooled candidate set judged by a human; unjudged queries are excluded.")


if __name__ == "__main__":
    main()
