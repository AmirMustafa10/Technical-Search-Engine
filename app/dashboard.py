from __future__ import annotations

import importlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import streamlit as st

from evaluation import (
    CHART_PATH,
    DETAILS_PATH,
    SUMMARY_PATH,
    get_evaluation_stats,
    run_evaluation_script,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
DOCS_PATH = DATA_DIR / "documents.json"
NEW_DOCS_PATH = DATA_DIR / "new_documents.json"
INDEX_PATH = DATA_DIR / "inverted_index.json"
REPORT_PATH = DATA_DIR / "quality_report.json"


def read_json(path: Path, default):
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return default


def get_sources(documents: list[dict]) -> Counter:
    sources = Counter()
    for doc in documents:
        domain = doc.get("domain") or urlparse(doc.get("url", "")).netloc
        if domain:
            sources[domain] += 1
    return sources


def get_index_summary() -> dict:
    data = read_json(INDEX_PATH, {})
    meta = data.get("meta", {}) if isinstance(data, dict) else {}
    lengths = data.get("doc_lengths", {}) if isinstance(data, dict) else {}
    df = data.get("df", {}) if isinstance(data, dict) else {}
    size = INDEX_PATH.stat().st_size / 1024 if INDEX_PATH.exists() else 0
    return {
        "Documents": int(meta.get("total_docs", len(lengths))),
        "Vocabulary": int(meta.get("vocab_size", len(df))),
        "Average document length": float(meta.get("avg_doc_length", 0)),
        "Index size (KB)": round(size, 1),
    }


def _load_preprocessor_indexer():
    for module_name in (
        "tech_search_engine.preprocessor_indexer",
        "preprocessor_indexer",
    ):
        try:
            return importlib.import_module(module_name)
        except ModuleNotFoundError as error:
            if error.name not in {module_name, module_name.split(".")[-1]}:
                raise
    raise ModuleNotFoundError(
        "preprocessor_indexer.py was not found in tech_search_engine/ or the project root."
    )


def _set_config_paths(config) -> None:
    paths = {
        "input_json_path": DOCS_PATH,
        "input_path": DOCS_PATH,
        "new_documents_path": NEW_DOCS_PATH,
        "fallback_jsonl_path": DATA_DIR / "documents.jsonl",
        "fallback_json_path": DOCS_PATH,
        "output_index_path": INDEX_PATH,
        "index_path": INDEX_PATH,
    }
    for name, value in paths.items():
        if hasattr(config, name):
            setattr(config, name, str(value))


def run_preprocessor_indexer(full_rebuild: bool = False) -> dict:
    """Sync or rebuild the index through the project's preprocessor_indexer module."""
    module = _load_preprocessor_indexer()
    config = module.PreprocessorConfig() if hasattr(module, "PreprocessorConfig") else None
    if config is not None:
        _set_config_paths(config)

    builder_class = getattr(module, "InvertedIndexBuilder", None)
    if builder_class:
        builder = builder_class(config) if config is not None else builder_class()
        method_name = "build_from_disk" if full_rebuild else "sync_from_crawler"
        method = getattr(builder, method_name, None)
        if callable(method):
            result = method()
            return result if isinstance(result, dict) else read_json(INDEX_PATH, {})

    if full_rebuild:
        build_function = getattr(module, "build_inverted_index", None)
        if callable(build_function):
            result = build_function(config) if config is not None else build_function()
            if isinstance(result, dict):
                INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
                with INDEX_PATH.open("w", encoding="utf-8") as file:
                    json.dump(result, file, ensure_ascii=False, indent=2)
                return result
            return read_json(INDEX_PATH, {})

    sync_function = getattr(module, "sync_from_crawler", None)
    if callable(sync_function):
        result = sync_function(config) if config is not None else sync_function()
        return result if isinstance(result, dict) else read_json(INDEX_PATH, {})

    raise AttributeError(
        "preprocessor_indexer must provide InvertedIndexBuilder.sync_from_crawler() "
        "or a sync_from_crawler() function."
    )


def run_crawler(limit: int) -> dict:
    if str(PROJECT_DIR) not in sys.path:
        sys.path.insert(0, str(PROJECT_DIR))
    from tech_search_engine.crawler import TechCrawler

    return TechCrawler(data_dir=str(DATA_DIR)).crawl_batch(limit=limit)


def show_evaluation_results() -> None:
    if SUMMARY_PATH.exists():
        st.markdown("### Ranking model comparison")
        st.dataframe(
            pd.read_csv(SUMMARY_PATH).round(4),
            use_container_width=True,
            hide_index=True,
        )
    if CHART_PATH.exists():
        st.image(str(CHART_PATH), use_container_width=True)
    if DETAILS_PATH.exists():
        with st.expander("Detailed results for each query"):
            st.dataframe(
                pd.read_csv(DETAILS_PATH).round(4),
                use_container_width=True,
                hide_index=True,
            )


def show_dashboard(documents: list[dict], project_dir: Path | None = None) -> None:
    st.markdown(
        "<div class='page-heading'>Control Center</div>"
        "<p class='page-description'>Monitor your technical collection, manage crawling, synchronize the search index, and evaluate ranking quality using real user judgments.</p>",
        unsafe_allow_html=True,
    )

    if "dashboard_notice" in st.session_state:
        success, message = st.session_state.pop("dashboard_notice")
        (st.success if success else st.error)(message)

    sources = get_sources(documents)
    total_docs = len(documents)
    total_words = sum(len((doc.get("text") or "").split()) for doc in documents)
    avg_words = round(total_words / total_docs) if total_docs else 0
    evaluation_stats = get_evaluation_stats()

    metric_cols = st.columns(4)
    metric_cols[0].metric("Documents", f"{total_docs:,}")
    metric_cols[1].metric("Technical sources", len(sources))
    metric_cols[2].metric("Average words", f"{avg_words:,}")
    metric_cols[3].metric("Completed evaluation queries", evaluation_stats["complete_queries"])

    st.divider()
    crawl_col, index_col = st.columns(2, gap="large")

    with crawl_col:
        with st.container(border=True):
            st.markdown("#### <span class='section-icon'>⌁</span> Live crawler", unsafe_allow_html=True)
            st.caption("Collect another batch from the configured technical sources.")
            batch_limit = st.number_input(
                "Articles to collect", min_value=1, max_value=200, value=10, step=5
            )
            auto_sync = st.checkbox("Update the index after crawling", value=True)
            if st.button("Start crawling", type="primary", use_container_width=True):
                try:
                    with st.spinner("Collecting technical articles..."):
                        report = run_crawler(int(batch_limit))
                    message = (
                        f"Crawler finished: {report.get('added', 0)} added, "
                        f"{report.get('skipped', 0)} skipped, "
                        f"{report.get('remaining_frontier', 0)} URLs remaining."
                    )
                    if auto_sync and report.get("added", 0) > 0:
                        with st.spinner("Updating the index through preprocessor_indexer..."):
                            result = run_preprocessor_indexer()
                        count = result.get("meta", {}).get("total_docs", 0)
                        message += f" Index synchronized ({count} documents)."
                    st.session_state.dashboard_notice = (True, message)
                    st.cache_resource.clear()
                    st.cache_data.clear()
                    st.rerun()
                except Exception as error:
                    st.error(f"Crawler / index update failed: {error}")

            last_report = read_json(REPORT_PATH, {})
            if last_report:
                with st.expander("Last crawler report"):
                    st.json(last_report)

    with index_col:
        with st.container(border=True):
            st.markdown("#### <span class='section-icon'>▤</span> Search index", unsafe_allow_html=True)
            summary = get_index_summary()
            st.metric("Indexed documents", f"{summary['Documents']:,}")
            st.caption(
                f"{summary['Vocabulary']:,} terms  ·  "
                f"Average length {summary['Average document length']:.1f}  ·  "
                f"{summary['Index size (KB)']:.1f} KB"
            )
            if st.button("Sync new documents", use_container_width=True):
                try:
                    with st.spinner("Synchronizing through preprocessor_indexer..."):
                        result = run_preprocessor_indexer()
                    count = result.get("meta", {}).get("total_docs", get_index_summary()["Documents"])
                    st.session_state.dashboard_notice = (
                        True, f"Index synchronized. Total indexed documents: {count:,}."
                    )
                    st.cache_resource.clear()
                    st.rerun()
                except Exception as error:
                    st.error(f"Index synchronization failed: {error}")

            with st.expander("Advanced: rebuild complete index"):
                st.caption("Reprocesses all documents. Use only when the current index needs rebuilding.")
                confirm = st.checkbox("I understand this rebuilds the full index.", key="confirm_full_rebuild")
                if st.button("Rebuild full index", disabled=not confirm, use_container_width=True):
                    try:
                        with st.spinner("Rebuilding the index through preprocessor_indexer..."):
                            result = run_preprocessor_indexer(full_rebuild=True)
                        count = result.get("meta", {}).get("total_docs", get_index_summary()["Documents"])
                        st.session_state.dashboard_notice = (
                            True, f"Full rebuild completed: {count:,} documents indexed."
                        )
                        st.cache_resource.clear()
                        st.rerun()
                    except Exception as error:
                        st.error(f"Full index rebuild failed: {error}")

    st.divider()
    source_col, overview_col = st.columns(2, gap="large")
    with source_col:
        st.markdown("### Documents by source")
        if sources:
            source_data = pd.DataFrame(
                [{"Source": name, "Documents": count} for name, count in sources.most_common()]
            ).set_index("Source")
            st.bar_chart(source_data)
        else:
            st.info("No crawled documents yet.")

    with overview_col:
        st.markdown("### Index overview")
        if INDEX_PATH.exists():
            st.json(get_index_summary())
        else:
            st.info("The inverted index has not been built yet.")

    st.divider()
    st.markdown("### Real search evaluation")
    st.caption(
        f"{evaluation_stats['searches']} searches logged · "
        f"{evaluation_stats['judgments']} relevance judgments · "
        f"{evaluation_stats['complete_queries']} fully judged queries."
    )
    ready = evaluation_stats["complete_queries"] > 0
    button_label = (
        "▶  Run ranking evaluation"
        if ready
        else "Open evaluation and rate results"
    )
    if st.button(button_label, type="primary", use_container_width=False):
        if ready:
            with st.spinner("Evaluating Baseline TF, TF-IDF, and BM25 from your saved judgments..."):
                ok, report = run_evaluation_script()
            st.session_state.evaluation_report = report
            (st.success if ok else st.error)(
                "Evaluation completed. Results are updated below."
                if ok else "Evaluation failed. Check the run log below."
            )
        else:
            st.session_state.page = "Evaluation"
            st.rerun()

    if not ready:
        st.info(
            "The evaluation button is active. Click it to open Evaluation, choose a real "
            "search, rate every candidate (0, 1, or 2), and save. At least one candidate "
            "must receive a relevance grade of 1 or 2."
        )

    if "evaluation_report" in st.session_state:
        with st.expander("Evaluation run log"):
            st.code(st.session_state.evaluation_report, language="text")
    show_evaluation_results()
