from __future__ import annotations

import html
import json
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import streamlit as st
from streamlit_searchbox import st_searchbox

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from tech_search_engine.ranker import Ranker
from dashboard import show_dashboard
from evaluation import log_search, show_evaluation_page

DATA_DIR = PROJECT_DIR / "data"
DOCS_PATH = DATA_DIR / "documents.json"
INDEX_PATH = DATA_DIR / "inverted_index.json"
STYLE_PATH = Path(__file__).with_name("style.css")
EVALUATION_POOL_SIZE = 10
SEARCH_LOGS_PATH = DATA_DIR / "search_logs.json"

st.set_page_config(
    page_title="TechSeek | Technical Search Engine",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if STYLE_PATH.exists():
    st.markdown(
        f"<style>{STYLE_PATH.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_documents(file_path: str, modified_time: float) -> list[dict]:
    path = Path(file_path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    return data if isinstance(data, list) else []


@st.cache_resource(show_spinner=False)
def load_ranker(index_path: str, modified_time: float) -> Ranker:
    return Ranker(index_path=index_path)


def build_suggestion_pool(documents: list[dict]) -> list[str]:
    """Collect useful autocomplete phrases from recent searches and article titles."""
    suggestions = []
    seen = set()

    if SEARCH_LOGS_PATH.exists():
        try:
            with SEARCH_LOGS_PATH.open("r", encoding="utf-8") as file:
                logs = json.load(file)
            for item in reversed(logs if isinstance(logs, list) else []):
                phrase = (
                    str(item.get("query", "")).strip()
                    if isinstance(item, dict)
                    else ""
                )
                key = " ".join(phrase.casefold().split())
                if phrase and key not in seen:
                    suggestions.append(phrase)
                    seen.add(key)
        except (OSError, json.JSONDecodeError):
            pass

    for document in documents:
        title = (
            str(document.get("title", "")).strip()
            if isinstance(document, dict)
            else ""
        )
        key = " ".join(title.casefold().split())
        if title and key not in seen:
            suggestions.append(title)
            seen.add(key)

    return suggestions


def get_autocomplete_suggestions(
    search_term: str, suggestions: list[str]
) -> list[str]:
    """Return matching recent queries and technical article titles."""
    query = " ".join(search_term.casefold().split())
    if not query:
        return []

    query_words = query.split()
    matches = []

    for suggestion in suggestions:
        candidate = " ".join(suggestion.casefold().split())
        candidate_words = candidate.split()

        if candidate.startswith(query):
            priority = 0
        elif query in candidate:
            priority = 1
        elif all(
            any(word.startswith(part) for word in candidate_words)
            for part in query_words
        ):
            priority = 2
        else:
            continue

        matches.append((priority, len(candidate), suggestion))

    matches.sort(key=lambda item: (item[0], item[1], item[2].casefold()))
    return [item[2] for item in matches[:8]]


def render_header() -> str:
    st.session_state.setdefault("page", "Search")
    brand_col, search_col, dashboard_col, evaluation_col = st.columns(
        [4.9, 1.0, 1.35, 1.25], vertical_alignment="center"
    )

    with brand_col:
        st.markdown(
            """
            <div class="brand-lockup">
                <div class="brand-logo" aria-label="TechSeek logo">
                    <svg viewBox="0 0 64 64" role="img" aria-hidden="true">
                        <defs>
                            <linearGradient id="techseek-gradient" x1="0" y1="0" x2="1" y2="1">
                                <stop offset="0%" stop-color="#38BDF8"/>
                                <stop offset="55%" stop-color="#2563EB"/>
                                <stop offset="100%" stop-color="#1D4ED8"/>
                            </linearGradient>
                        </defs>
                        <rect x="3" y="3" width="58" height="58" rx="18" fill="url(#techseek-gradient)"/>
                        <circle cx="27" cy="27" r="12" fill="none" stroke="white" stroke-width="4"/>
                        <path d="M36 36 L48 48" stroke="white" stroke-width="5" stroke-linecap="round"/>
                        <path d="M17 47 H25 M21 43 V51 M43 16 H49 M46 13 V19" stroke="#DBEAFE" stroke-width="2" stroke-linecap="round"/>
                    </svg>
                </div>
                <div class="brand-copy">
                    <div class="brand-name">Tech<span>Seek</span></div>
                    <div class="brand-tagline">TECHNICAL SEARCH &amp; KNOWLEDGE DISCOVERY</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    pages = [
        (search_col, "Search", "⌕  Search"),
        (dashboard_col, "Dashboard", "▦  Dashboard"),
        (evaluation_col, "Evaluation", "✓  Evaluate"),
    ]
    for column, page_name, label in pages:
        with column:
            if st.button(
                label,
                key=f"nav_{page_name.lower()}",
                type="primary" if st.session_state.page == page_name else "secondary",
                use_container_width=True,
            ):
                st.session_state.page = page_name
                st.rerun()

    st.markdown("<div class='header-divider'></div>", unsafe_allow_html=True)
    return st.session_state.page


def keyword_search(ranker: Ranker, query: str, top_k: int) -> list[dict]:
    """Simple term-frequency baseline retained for internal evaluation only."""
    scores: dict[str, float] = {}
    for term, query_tf in Counter(ranker.preprocess_query(query)).items():
        for doc_id, term_tf in ranker.postings.get(term, {}).items():
            scores[doc_id] = scores.get(doc_id, 0.0) + float(term_tf) * query_tf

    ranked_ids = sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))[:top_k]
    return [
        {
            "doc_id": doc_id,
            "score": round(scores[doc_id], 6),
            "title": ranker.doc_metadata.get(doc_id, {}).get(
                "title", "Untitled article"
            ),
            "url": ranker.doc_metadata.get(doc_id, {}).get("url", ""),
            "metadata": ranker.doc_metadata.get(doc_id, {}),
        }
        for doc_id in ranked_ids
    ]


def ranker_results(
    ranker: Ranker, query: str, method: str, top_k: int
) -> list[dict]:
    return [
        {
            "doc_id": hit.doc_id,
            "score": hit.score,
            "title": hit.title,
            "url": hit.url,
            "metadata": hit.metadata,
        }
        for hit in ranker.search(query, top_k=top_k, method=method)
    ]


def make_snippet(text: str, query: str, length: int = 280) -> str:
    text = " ".join((text or "").split())
    if not text:
        return "No article preview available."
    positions = [text.casefold().find(term.casefold()) for term in query.split()]
    positions = [position for position in positions if position >= 0]
    start = max(0, min(positions) - 90) if positions else 0
    end = min(len(text), start + length)
    return ("…" if start else "") + text[start:end] + (
        "…" if end < len(text) else ""
    )


def render_results(
    results: list[dict], query: str, documents: list[dict], algorithm: str
) -> None:
    docs_by_id = {
        str(doc.get("doc_id")): doc for doc in documents if doc.get("doc_id")
    }
    st.markdown(
        f"### Search results <span class='muted-count'>({len(results)})</span>",
        unsafe_allow_html=True,
    )
    st.caption(f"Query: {query}  ·  Ranking: {algorithm}")

    if not results:
        st.info("No matching technical articles found. Try broader keywords.")
        return

    for position, result in enumerate(results, start=1):
        doc_id = str(result.get("doc_id", ""))
        doc = docs_by_id.get(doc_id, {})
        title = result.get("title") or doc.get("title") or "Untitled article"
        url = result.get("url") or doc.get("url") or ""
        metadata = result.get("metadata") or {}
        domain = metadata.get("domain") or doc.get("domain") or urlparse(url).netloc
        score = float(result.get("score", 0.0))

        with st.container(border=True):
            left, right = st.columns([6, 1])
            with left:
                st.markdown(
                    f"<span class='result-rank'>RESULT {position:02d}</span>",
                    unsafe_allow_html=True,
                )
            with right:
                st.markdown(
                    f"<div class='result-score'>{score:.4f}</div>",
                    unsafe_allow_html=True,
                )
            st.markdown(
                f"<div class='result-title'>{html.escape(str(title))}</div>",
                unsafe_allow_html=True,
            )
            if domain:
                st.caption(domain)
            st.markdown(
                f"<div class='result-url'>{html.escape(str(url))}</div>",
                unsafe_allow_html=True,
            )
            st.write(make_snippet(doc.get("text", ""), query))
            parsed = urlparse(url)
            if parsed.scheme in {"http", "https"} and parsed.netloc:
                st.link_button("Open article ↗", url)


def show_search_page(documents: list[dict]) -> None:
    st.markdown(
        """
        <section class="search-intro">
            <div class="eyebrow">BUILT FOR DEVELOPERS &amp; TECH LEARNERS</div>
            <h1>Find the knowledge.<br><span>Skip the noise.</span></h1>
            <p>Search trusted technical articles with intelligent BM25 and TF-IDF ranking.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    if not INDEX_PATH.exists():
        st.warning(
            "The search index was not found. Open Dashboard and synchronize the index first."
        )
        return

    try:
        ranker = load_ranker(str(INDEX_PATH), INDEX_PATH.stat().st_mtime)
    except Exception as error:
        st.error(f"Could not load the search index: {error}")
        return

    suggestions = build_suggestion_pool(documents)

    def autocomplete(search_term: str) -> list[str]:
        return get_autocomplete_suggestions(search_term, suggestions)

    # Keep autocomplete outside a Streamlit form for live suggestions while typing.
    with st.container(border=True):
        query = st_searchbox(
            autocomplete,
            key="techseek_searchbox",
            placeholder="Try: Python API security, Django REST, machine learning...",
            label="Search technical knowledge",
            default_use_searchterm=True,
            clear_on_submit=False,
            edit_after_submit="option",
            debounce=100,
            rerun_on_update=True,
            style_overrides={"searchbox": {"optionEmpty": "hidden"}},
        )

        method_col, count_col, submit_col = st.columns(
            [2, 1, 1.2], vertical_alignment="bottom"
        )
        with method_col:
            # Only BM25 and TF-IDF are exposed as user-facing search options.
            algorithm = st.selectbox("Ranking algorithm", ["BM25", "TF-IDF"])
        with count_col:
            top_k = st.selectbox("Results", [5, 10, 20, 50])
        with submit_col:
            submitted = st.button(
                "Search articles", type="primary", use_container_width=True
            )

    if submitted:
        query = str(query or "").strip()
        if not query:
            st.warning("Enter a search query first.")
        else:
            try:
                with st.spinner("Searching technical articles..."):
                    pool_size = min(EVALUATION_POOL_SIZE, ranker.num_docs)

                    # Keep Baseline TF in the evaluation candidate pool only.
                    # It is not available as a search option in the interface.
                    results_by_method = {
                        "BM25": ranker_results(ranker, query, "bm25", pool_size),
                        "TF-IDF": ranker_results(ranker, query, "tfidf", pool_size),
                        "Baseline TF": keyword_search(ranker, query, pool_size),
                    }

                    method_key = algorithm
                    method_code = {"BM25": "bm25", "TF-IDF": "tfidf"}[algorithm]
                    displayed = ranker_results(ranker, query, method_code, top_k)
                    search_id = log_search(
                        query=query,
                        selected_method=method_key,
                        top_k=top_k,
                        results_by_method=results_by_method,
                    )

                st.session_state.search_results = displayed
                st.session_state.search_query = query
                st.session_state.search_algorithm = algorithm
                st.session_state.search_id = search_id
                st.session_state.search_query_key = " ".join(query.casefold().split())
            except Exception as error:
                st.error(f"Search failed: {error}")

    if "search_results" in st.session_state:
        st.divider()
        render_results(
            st.session_state.search_results,
            st.session_state.get("search_query", ""),
            documents,
            st.session_state.get("search_algorithm", "BM25"),
        )
        st.caption(
            "This real search and its candidate results have been saved for relevance evaluation."
        )
        if st.button("Evaluate this search", key="evaluate_latest_search"):
            st.session_state.page = "Evaluation"
            st.session_state.evaluation_query_key = st.session_state.get(
                "search_query_key", ""
            )
            st.rerun()


def main() -> None:
    page = render_header()
    documents = load_documents(
        str(DOCS_PATH), DOCS_PATH.stat().st_mtime if DOCS_PATH.exists() else 0
    )

    if page == "Dashboard":
        show_dashboard(documents, PROJECT_DIR)
    elif page == "Evaluation":
        show_evaluation_page(documents)
    else:
        show_search_page(documents)


if __name__ == "__main__":
    main()
