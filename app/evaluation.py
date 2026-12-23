from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
SEARCH_LOGS_PATH = DATA_DIR / "search_logs.json"
JUDGMENTS_PATH = DATA_DIR / "relevance_judgments.json"
EVALUATION_SCRIPT = PROJECT_DIR / "tech_search_engine" / "evaluate_rankers.py"
SUMMARY_PATH = PROJECT_DIR / "final_average_results.csv"
DETAILS_PATH = PROJECT_DIR / "detailed_evaluation.csv"
CHART_PATH = PROJECT_DIR / "IR_Models_Comparison.png"
TOP_K = 5

RELEVANCE_OPTIONS = (None, 0, 1, 2)
RELEVANCE_LABELS = {
    None: "Not judged",
    0: "Not relevant (0)",
    1: "Partially relevant (1)",
    2: "Highly relevant (2)",
}


def query_key(query: str) -> str:
    return " ".join(query.casefold().split())


def read_json(path: Path, default):
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return default


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
    os.replace(temp_path, path)


def load_search_logs() -> list[dict]:
    data = read_json(SEARCH_LOGS_PATH, [])
    return data if isinstance(data, list) else []


def log_search(
    query: str,
    selected_method: str,
    top_k: int,
    results_by_method: dict[str, list[dict]],
) -> str:
    """Save one real search and the candidate pool returned by each ranker."""
    logs = load_search_logs()
    search_id = uuid.uuid4().hex
    logs.append(
        {
            "search_id": search_id,
            "query": query.strip(),
            "query_key": query_key(query),
            "selected_method": selected_method,
            "top_k": int(top_k),
            "searched_at": datetime.now(timezone.utc).isoformat(),
            "results_by_method": results_by_method,
        }
    )
    write_json(SEARCH_LOGS_PATH, logs[-5000:])
    return search_id


def load_judgments() -> list[dict]:
    data = read_json(JUDGMENTS_PATH, {"version": 1, "judgments": []})
    if isinstance(data, dict) and isinstance(data.get("judgments"), list):
        return data["judgments"]
    return []


def get_judgment_map(key: str) -> dict[str, int]:
    return {
        str(item["doc_id"]): int(item["relevance"])
        for item in load_judgments()
        if item.get("query_key") == key
        and item.get("doc_id") is not None
        and item.get("relevance") in (0, 1, 2)
    }


def save_judgments(
    query: str,
    key: str,
    labels: dict[str, int | None],
) -> int:
    """Insert or update the user's relevance label for each query/document pair."""
    records = load_judgments()
    updated = {
        (item.get("query_key"), str(item.get("doc_id"))): item
        for item in records
        if item.get("query_key") and item.get("doc_id") is not None
    }
    timestamp = datetime.now(timezone.utc).isoformat()

    for doc_id, relevance in labels.items():
        if relevance not in (0, 1, 2):
            continue
        updated[(key, str(doc_id))] = {
            "query_key": key,
            "query": query,
            "doc_id": str(doc_id),
            "relevance": int(relevance),
            "judged_at": timestamp,
        }

    write_json(
        JUDGMENTS_PATH,
        {"version": 1, "judgments": list(updated.values())},
    )
    return len(labels)


def get_query_groups() -> list[dict]:
    """Merge repeated searches into one query and combine all returned candidates."""
    groups: dict[str, dict] = {}
    for log in load_search_logs():
        query = str(log.get("query", "")).strip()
        key = log.get("query_key") or query_key(query)
        if not query or not key:
            continue

        group = groups.setdefault(
            key,
            {
                "query_key": key,
                "query": query,
                "last_searched_at": "",
                "search_count": 0,
                "candidates": OrderedDict(),
            },
        )
        group["search_count"] += 1
        searched_at = str(log.get("searched_at", ""))
        if searched_at >= group["last_searched_at"]:
            group["last_searched_at"] = searched_at
            group["query"] = query

        for method, results in (log.get("results_by_method") or {}).items():
            if not isinstance(results, list):
                continue
            for rank, result in enumerate(results, start=1):
                if not isinstance(result, dict) or not result.get("doc_id"):
                    continue
                doc_id = str(result["doc_id"])
                candidate = group["candidates"].setdefault(
                    doc_id,
                    {
                        "doc_id": doc_id,
                        "title": result.get("title") or "Untitled article",
                        "url": result.get("url", ""),
                        "methods": set(),
                        "best_rank": rank,
                    },
                )
                candidate["methods"].add(method)
                candidate["best_rank"] = min(candidate["best_rank"], rank)
                if result.get("title"):
                    candidate["title"] = result["title"]
                if result.get("url"):
                    candidate["url"] = result["url"]

    result = []
    for group in groups.values():
        candidates = list(group["candidates"].values())
        for candidate in candidates:
            candidate["methods"] = sorted(candidate["methods"])
        candidates.sort(key=lambda item: (item["best_rank"], item["doc_id"]))
        group["candidates"] = candidates
        result.append(group)

    return sorted(result, key=lambda item: item["last_searched_at"], reverse=True)


def get_evaluation_stats() -> dict:
    logs = load_search_logs()
    groups = get_query_groups()
    judgments = load_judgments()
    judged_by_query: dict[str, dict[str, int]] = {}
    for item in judgments:
        if (
            item.get("query_key")
            and item.get("doc_id") is not None
            and item.get("relevance") in (0, 1, 2)
        ):
            judged_by_query.setdefault(item["query_key"], {})[str(item["doc_id"])] = int(
                item["relevance"]
            )

    complete_queries = 0
    for group in groups:
        candidate_ids = {item["doc_id"] for item in group["candidates"]}
        labels = judged_by_query.get(group["query_key"], {})
        fully_judged = bool(candidate_ids) and candidate_ids.issubset(labels)
        has_relevant_result = any(labels.get(doc_id, 0) > 0 for doc_id in candidate_ids)
        if fully_judged and has_relevant_result:
            complete_queries += 1
    return {
        "searches": len(logs),
        "queries": len(groups),
        "judgments": len(judgments),
        "complete_queries": complete_queries,
    }


def run_evaluation_script() -> tuple[bool, str]:
    """Run evaluation against the real search logs and saved user judgments."""
    if not EVALUATION_SCRIPT.is_file():
        return False, f"Evaluation script not found: {EVALUATION_SCRIPT}"

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    started = time.perf_counter()
    process = subprocess.run(
        [sys.executable, "-m", "tech_search_engine.evaluate_rankers"],
        cwd=str(PROJECT_DIR),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    elapsed = round(time.perf_counter() - started, 2)
    report = (
        f"Status: {'SUCCESS' if process.returncode == 0 else 'FAILED'}\n"
        f"Duration: {elapsed}s"
    )
    if process.stdout.strip():
        report += "\n\n" + process.stdout.strip()[-7000:]
    if process.stderr.strip():
        report += "\n\nMessages:\n" + process.stderr.strip()[-3000:]
    return process.returncode == 0, report


def _candidate_widget_key(key: str, doc_id: str) -> str:
    value = hashlib.sha1(f"{key}:{doc_id}".encode("utf-8")).hexdigest()[:16]
    return f"relevance_{value}"


def show_evaluation_page(documents: list[dict]) -> None:
    st.markdown(
        "<div class='page-heading'>Search Evaluation</div>"
        "<p class='page-description'>Judge real results returned by TechSeek. Your ratings are saved locally as JSON and used to compare the ranking models.</p>",
        unsafe_allow_html=True,
    )

    stats = get_evaluation_stats()
    metric_cols = st.columns(3)
    metric_cols[0].metric("Real searches", f"{stats['searches']:,}")
    metric_cols[1].metric("Unique queries", f"{stats['queries']:,}")
    metric_cols[2].metric("Saved judgments", f"{stats['judgments']:,}")

    groups = get_query_groups()
    if not groups:
        st.info("No search history yet. Run a search first; TechSeek will save the result candidates here.")
        return

    labels = {
        group["query_key"]: (
            f"{group['query']}  ·  {len(group['candidates'])} candidates  ·  "
            f"{group['search_count']} searches"
        )
        for group in groups
    }
    keys = [group["query_key"] for group in groups]
    preferred = st.session_state.get("evaluation_query_key")
    default_index = keys.index(preferred) if preferred in keys else 0
    selected_key = st.selectbox(
        "Choose a real search query",
        keys,
        index=default_index,
        format_func=lambda value: labels[value],
    )
    group = next(item for item in groups if item["query_key"] == selected_key)
    candidates = group["candidates"]
    current = get_judgment_map(selected_key)
    docs_by_id = {
        str(doc.get("doc_id")): doc for doc in documents if doc.get("doc_id")
    }

    judged_count = sum(candidate["doc_id"] in current for candidate in candidates)
    progress = judged_count / len(candidates) if candidates else 0.0
    st.progress(progress)
    st.caption(
        f"Judged {judged_count} of {len(candidates)} candidates. "
        "Rate every candidate so all ranking methods are compared on the same judged pool."
    )

    if candidates:
        with st.form(f"judgment_form_{hashlib.sha1(selected_key.encode()).hexdigest()[:10]}"):
            widget_keys = {}
            for position, candidate in enumerate(candidates, start=1):
                doc_id = candidate["doc_id"]
                doc = docs_by_id.get(doc_id, {})
                widget_key = _candidate_widget_key(selected_key, doc_id)
                widget_keys[doc_id] = widget_key
                existing = current.get(doc_id)
                selected_index = RELEVANCE_OPTIONS.index(existing) if existing in RELEVANCE_OPTIONS else 0

                with st.container(border=True):
                    info_col, rate_col = st.columns([4, 1.7], vertical_alignment="center")
                    with info_col:
                        st.markdown(f"**{position}. {candidate['title']}**")
                        st.caption(
                            f"{doc_id}  ·  Found by: {', '.join(candidate['methods']) or 'Search'}"
                        )
                        text = " ".join((doc.get("text") or "").split())
                        if text:
                            st.write(text[:260] + ("…" if len(text) > 260 else ""))
                        if candidate.get("url"):
                            st.markdown(f"[Open article ↗]({candidate['url']})")
                    with rate_col:
                        st.selectbox(
                            "Relevance",
                            RELEVANCE_OPTIONS,
                            index=selected_index,
                            format_func=lambda value: RELEVANCE_LABELS[value],
                            key=widget_key,
                        )

            submitted = st.form_submit_button(
                "Save relevance judgments", type="primary", use_container_width=True
            )

        if submitted:
            labels_to_save = {
                doc_id: st.session_state.get(widget_key)
                for doc_id, widget_key in widget_keys.items()
            }
            save_judgments(group["query"], selected_key, labels_to_save)
            st.success("Your relevance judgments have been saved to data/relevance_judgments.json.")
            st.rerun()

    updated = get_judgment_map(selected_key)
    complete = bool(candidates) and all(item["doc_id"] in updated for item in candidates)
    st.divider()
    if complete:
        st.success("This query is fully judged and ready for evaluation.")
    else:
        st.info("Finish rating the candidate articles before including this query in the evaluation.")

    run_col, note_col = st.columns([1.3, 3], vertical_alignment="center")
    with run_col:
        run_clicked = st.button(
            "Run evaluation",
            type="primary",
            use_container_width=True,
        )
    with note_col:
        st.caption("Compares Baseline TF, TF-IDF, and BM25 using the same human-judged candidate set.")

    if run_clicked:
        if not (stats["complete_queries"] or complete):
            st.warning(
                "Evaluation is not ready yet. Choose a relevance grade for every candidate "
                "(0, 1, or 2), click 'Save relevance judgments', and make sure at least "
                "one candidate is Relevant or Highly Relevant."
            )
        else:
            with st.spinner("Calculating ranking metrics from saved judgments..."):
                ok, report = run_evaluation_script()
            st.session_state.evaluation_report = report
            (st.success if ok else st.error)(
                "Evaluation completed." if ok else "Evaluation could not be completed."
            )

    if SUMMARY_PATH.exists():
        st.markdown("### Model comparison")
        st.dataframe(pd.read_csv(SUMMARY_PATH).round(4), use_container_width=True, hide_index=True)
    if CHART_PATH.exists():
        st.image(str(CHART_PATH), use_container_width=True)
    if DETAILS_PATH.exists():
        with st.expander("Results for every query"):
            st.dataframe(pd.read_csv(DETAILS_PATH).round(4), use_container_width=True, hide_index=True)
    if "evaluation_report" in st.session_state:
        with st.expander("Evaluation log"):
            st.code(st.session_state.evaluation_report, language="text")
