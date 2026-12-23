"""Search and rank documents stored in the project's inverted index."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

if __package__:
    from .preprocessor_indexer import PreprocessorConfig, TextPreprocessor
else:
    from preprocessor_indexer import PreprocessorConfig, TextPreprocessor

RankingMethod = Literal["bm25", "tfidf"]


@dataclass(slots=True)
class SearchResult:
    doc_id: str
    score: float
    title: str
    url: str
    metadata: dict[str, Any]


class Ranker:
    """Rank matching documents with BM25 or TF-IDF."""

    def __init__(
        self,
        index_path: str | Path = "data/inverted_index.json",
        method: RankingMethod = "bm25",
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if method not in ("bm25", "tfidf"):
            raise ValueError(f"Unsupported ranking method: {method}")
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("k1 must be positive and b must be between 0 and 1.")

        self.index_path = Path(index_path)
        self.method = method
        self.k1 = k1
        self.b = b
        self.data = self._load_index()

        self.postings = self.data["index"]
        self.df = self.data.get("df", {})
        self.doc_lengths = {
            doc_id: float(length)
            for doc_id, length in self.data.get("doc_lengths", {}).items()
        }
        self.doc_metadata: dict[str, dict[str, Any]] = self.data.get("doc_metadata", {})
        self.meta: dict[str, Any] = self.data.get("meta", {})

        self.num_docs = int(self.meta.get("total_docs") or len(self.doc_lengths))
        self.avg_doc_len = float(
            self.meta.get("avg_doc_length")
            or (
                sum(self.doc_lengths.values()) / len(self.doc_lengths)
                if self.doc_lengths
                else 1.0
            )
        )
        self.avg_doc_len = max(self.avg_doc_len, 1e-9)

        # Use exactly the same normalization, stop words, and stemming as indexing.
        config = PreprocessorConfig(
            enable_stemming=bool(self.meta.get("stemming_enabled", True))
        )
        self.preprocessor = TextPreprocessor(config)

        self._validate_index()

    def _load_index(self) -> dict[str, Any]:
        if not self.index_path.is_file():
            raise FileNotFoundError(f"Inverted index not found: {self.index_path}")
        with self.index_path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if not isinstance(data, dict):
            raise ValueError("The inverted index must be a JSON object.")
        return data

    def _validate_index(self) -> None:
        if not isinstance(self.postings, dict) or not self.postings:
            raise ValueError("The index file has no searchable 'index' postings.")
        if self.num_docs <= 0:
            raise ValueError("The inverted index contains no documents.")
        if not self.doc_metadata:
            raise ValueError("The inverted index is missing 'doc_metadata'.")

    def preprocess_query(self, query: str) -> list[str]:
        """Apply the same text-processing pipeline used for indexed documents."""
        return self.preprocessor.process(query)

    def _idf_bm25(self, df: int) -> float:
        df = min(max(df, 0), self.num_docs)
        return math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))

    def _idf_tfidf(self, df: int) -> float:
        df = min(max(df, 0), self.num_docs)
        return math.log((self.num_docs + 1.0) / (df + 1.0)) + 1.0

    def _score_bm25(self, terms: list[str]) -> dict[str, float]:
        scores: dict[str, float] = {}

        for term, query_tf in Counter(terms).items():
            term_postings = self.postings.get(term)
            if not term_postings:
                continue

            idf = self._idf_bm25(self.df.get(term, len(term_postings)))
            for doc_id, raw_tf in term_postings.items():
                tf = float(raw_tf)
                if tf <= 0:
                    continue
                doc_len = self.doc_lengths.get(doc_id, self.avg_doc_len)
                length_norm = 1.0 - self.b + self.b * doc_len / self.avg_doc_len
                tf_weight = tf * (self.k1 + 1.0) / (tf + self.k1 * length_norm)
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * tf_weight * query_tf

        return scores

    def _score_tfidf(self, terms: list[str]) -> dict[str, float]:
        scores: dict[str, float] = {}

        for term, query_tf in Counter(terms).items():
            term_postings = self.postings.get(term)
            if not term_postings:
                continue

            idf = self._idf_tfidf(self.df.get(term, len(term_postings)))
            query_weight = (1.0 + math.log(query_tf)) * idf

            for doc_id, raw_tf in term_postings.items():
                tf = float(raw_tf)
                if tf <= 0:
                    continue
                document_weight = (1.0 + math.log(tf)) * idf
                scores[doc_id] = (
                    scores.get(doc_id, 0.0) + document_weight * query_weight
                )

        for doc_id in scores:
            scores[doc_id] /= math.sqrt(max(self.doc_lengths.get(doc_id, 1.0), 1e-9))
        return scores

    def search(
        self,
        query: str,
        top_k: int = 10,
        method: RankingMethod | None = None,
    ) -> list[SearchResult]:
        if not isinstance(query, str) or not query.strip() or top_k <= 0:
            return []

        terms = self.preprocess_query(query)
        if not terms:
            return []

        active_method = method or self.method
        if active_method == "bm25":
            scores = self._score_bm25(terms)
        elif active_method == "tfidf":
            scores = self._score_tfidf(terms)
        else:
            raise ValueError(f"Unsupported ranking method: {active_method}")

        ranked = sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))[:top_k]
        return [
            SearchResult(
                doc_id=doc_id,
                score=round(scores[doc_id], 6),
                title=str(self.doc_metadata.get(doc_id, {}).get("title", "")),
                url=str(self.doc_metadata.get(doc_id, {}).get("url", "")),
                metadata=self.doc_metadata.get(doc_id, {}),
            )
            for doc_id in ranked
        ]


if __name__ == "__main__":
    ranker = Ranker(method="tfidf")
    for position, result in enumerate(ranker.search("data mining olap", top_k=5), 1):
        print(
            f"{position}. [{result.doc_id}] ({result.score}) {result.title or result.url}"
        )
