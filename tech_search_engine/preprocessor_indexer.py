from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
import re
import unicodedata

try:
    from nltk.corpus import stopwords as ENGLISH_STOP_WORDS
    from nltk.stem import PorterStemmer
except ImportError:
    ENGLISH_STOP_WORDS = None
    PorterStemmer = None


ALLOWED_SHORT_TOKENS = frozenset(
    {
        "c",
        "r",
        "go",
        "js",
        "ts",
        "py",
        "ai",
        "ml",
        "dl",
        "db",
        "os",
        "io",
        "ip",
        "ui",
        "ux",
        "qa",
        "vm",
        "vr",
        "ar",
        "3d",
        "2d",
        "v2",
        "v3",
        "s3",
    }
)

PROTECTED_TECH_TERMS = frozenset(
    {
        "cpp",
        "csharp",
        "fsharp",
        "dotnet",
        "aspnet",
        "cicd",
        "tcpip",
        "utf8",
        "x86_64",
        "scikitlearn",
        "kubernetes",
        "postgres",
        "postgresql",
        "redis",
        "pandas",
        "numpy",
        "nginx",
        "linux",
        "macos",
        "ios",
        "devops",
        "mlops",
        "nextjs",
        "nodejs",
        "reactjs",
        "vuejs",
        "expressjs",
        "threejs",
        "typescript",
        "javascript",
        "pytorch",
        "tensorflow",
        "keras",
        "fastapi",
        "graphql",
        "oauth",
        "jwt",
        "dns",
        "https",
        "http",
        "tcp",
        "udp",
        "ssd",
        "cpu",
        "gpu",
        "wasm",
        "rust",
        "json",
        "jsonl",
        "yaml",
        "html",
        "css",
        "sql",
        "nosql",
        "api",
        "rest",
        "grpc",
        "docker",
        "github",
        "gitlab",
        "ubuntu",
        "debian",
        "windows",
        "android",
        "async",
        "await",
        "regex",
        "enum",
        "struct",
        "tuple",
        "lambda",
        "mutex",
        "radius",
    }
)

TECH_NORMALIZATION_RULES = tuple(
    (re.compile(pattern), replacement)
    for pattern, replacement in (
        (r"(?<![a-z0-9])c\+\+(?![a-z0-9])", " cpp "),
        (r"(?<![a-z0-9])c#(?![a-z0-9])", " csharp "),
        (r"(?<![a-z0-9])f#(?![a-z0-9])", " fsharp "),
        (r"(?<![a-z0-9])asp\.net(?![a-z0-9])", " aspnet "),
        (r"(?<![a-z0-9])\.net(?![a-z0-9])", " dotnet "),
        (r"(?<![a-z0-9])node\.js(?![a-z0-9])", " nodejs "),
        (r"(?<![a-z0-9])next\.js(?![a-z0-9])", " nextjs "),
        (r"(?<![a-z0-9])react\.js(?![a-z0-9])", " reactjs "),
        (r"(?<![a-z0-9])vue\.js(?![a-z0-9])", " vuejs "),
        (r"(?<![a-z0-9])express\.js(?![a-z0-9])", " expressjs "),
        (r"(?<![a-z0-9])three\.js(?![a-z0-9])", " threejs "),
        (r"(?<![a-z0-9])scikit-learn(?![a-z0-9])", " scikitlearn "),
        (r"(?<![a-z0-9])ci/cd(?![a-z0-9])", " cicd "),
        (r"(?<![a-z0-9])tcp/ip(?![a-z0-9])", " tcpip "),
        (r"(?<![a-z0-9])utf-?8(?![a-z0-9])", " utf8 "),
        (r"(?<![a-z0-9])x86[-_]?64(?![a-z0-9])", " x86_64 "),
    )
)

URL_AND_NOISE_RE = re.compile(
    r"(?:https?://\S+|www\.\S+|cdn-cgi/\S+|data-cfemail(?:=\S+)?)", re.IGNORECASE
)
CAMEL_SPLIT_1_RE = re.compile(r"([a-z])([A-Z])")
CAMEL_SPLIT_2_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
WORD_TOKEN_RE = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)?")
HEX_ADDRESS_RE = re.compile(r"^0x[0-9a-f]+$")
LONG_ALNUM_ID_RE = re.compile(r"^(?=.*\d)[a-z0-9]{9,}$")
CSS_OR_SCI_UNIT_RE = re.compile(
    r"^\d+(?:px|rem|em|vh|vw|vmin|vmax|deg|rad|ms|s|kb|mb|gb|tb|hz|fps|pt|cm|mm|in|e[+-]?\d+)$"
)
REPEATED_PATTERN_RE = re.compile(r"^(.{2,})\1{2,}$")
NOISE_TOKEN_PATTERNS = (
    HEX_ADDRESS_RE,
    LONG_ALNUM_ID_RE,
    CSS_OR_SCI_UNIT_RE,
    REPEATED_PATTERN_RE,
)

FALLBACK_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "with",
    }
)


def _default_stop_words() -> frozenset[str]:
    try:
        return (
            frozenset(ENGLISH_STOP_WORDS.words("english"))
            if ENGLISH_STOP_WORDS is not None
            else FALLBACK_STOP_WORDS
        )
    except LookupError:
        return FALLBACK_STOP_WORDS


@dataclass
class PreprocessorConfig:
    input_json_path: str = os.path.join("data", "documents.json")
    new_documents_path: str = os.path.join("data", "new_documents.json")
    fallback_jsonl_path: str = os.path.join("data", "documents.jsonl")
    output_index_path: str = os.path.join("data", "inverted_index.json")

    min_token_length: int = 2
    max_token_length: int = 25
    enable_stemming: bool = True
    stop_words: frozenset[str] = field(default_factory=_default_stop_words)


class TextPreprocessor:
    def __init__(self, config: PreprocessorConfig | None = None):
        self.config = config or PreprocessorConfig()
        self.stemmer = None
        if self.config.enable_stemming:
            if PorterStemmer is None:
                raise ImportError("Install nltk to use Porter stemming.")
            self.stemmer = PorterStemmer()

    def normalize_text(self, raw_text: str) -> str:
        if not isinstance(raw_text, str) or not raw_text:
            return ""

        text = unicodedata.normalize("NFKC", raw_text)
        text = URL_AND_NOISE_RE.sub(" ", text)
        text = CAMEL_SPLIT_1_RE.sub(r"\1 \2", text)
        text = CAMEL_SPLIT_2_RE.sub(r"\1 \2", text).casefold()
        for pattern, replacement in TECH_NORMALIZATION_RULES:
            text = pattern.sub(replacement, text)
        # Keep underscores so normalized terms such as x86_64 stay together.
        return re.sub(r"[.\-/]+", " ", text)

    def tokenize(self, text: str) -> list[str]:
        return WORD_TOKEN_RE.findall(text) if text else []

    def _is_noise_token(self, token: str) -> bool:
        return (
            token.isdigit()
            or len(token) > self.config.max_token_length
            or any(pattern.fullmatch(token) for pattern in NOISE_TOKEN_PATTERNS)
        )

    def filter_and_stem(self, tokens: list[str]) -> list[str]:
        terms = []
        for token in tokens:
            if token in self.config.stop_words or self._is_noise_token(token):
                continue
            if (
                len(token) < self.config.min_token_length
                and token not in ALLOWED_SHORT_TOKENS
            ):
                continue
            if (
                self.stemmer
                and token.isalpha()
                and token not in PROTECTED_TECH_TERMS
                and token not in ALLOWED_SHORT_TOKENS
            ):
                token = self.stemmer.stem(token)
            if token and token not in self.config.stop_words:
                terms.append(token)
        return terms

    def process(self, raw_text: str) -> list[str]:
        return self.filter_and_stem(self.tokenize(self.normalize_text(raw_text)))


class InvertedIndexBuilder:
    def __init__(self, config: PreprocessorConfig | None = None):
        self.config = config or PreprocessorConfig()
        self.preprocessor = TextPreprocessor(self.config)

    @staticmethod
    def _read_json(filepath: str):
        with open(filepath, encoding="utf-8") as file:
            return json.load(file)

    @staticmethod
    def _save_json_atomic(filepath: str, payload: dict) -> None:
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        temp_path = f"{filepath}.tmp"
        with open(temp_path, "w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)
        os.replace(temp_path, filepath)

    def load_documents(self) -> list[dict]:
        if os.path.exists(self.config.input_json_path):
            records = self._read_json(self.config.input_json_path)
            if isinstance(records, list):
                return [
                    doc
                    for doc in records
                    if isinstance(doc, dict) and doc.get("doc_id")
                ]

        if os.path.exists(self.config.fallback_jsonl_path):
            docs = []
            with open(self.config.fallback_jsonl_path, encoding="utf-8") as file:
                for line in file:
                    if not line.strip():
                        continue
                    try:
                        doc = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(doc, dict) and doc.get("doc_id"):
                        docs.append(doc)
            return docs

        raise FileNotFoundError(
            f"No document file found: {self.config.input_json_path} or {self.config.fallback_jsonl_path}"
        )

    def load_new_documents(self) -> list[dict]:
        if not os.path.exists(self.config.new_documents_path):
            return []
        records = self._read_json(self.config.new_documents_path)
        if not isinstance(records, list):
            raise ValueError("new_documents.json must contain a JSON list.")
        return [doc for doc in records if isinstance(doc, dict) and doc.get("doc_id")]

    def _add_documents(self, docs, index, metadata, doc_lengths, df) -> int:
        added_terms = 0
        for doc in docs:
            if not isinstance(doc, dict) or not doc.get("doc_id"):
                continue

            doc_id = str(doc["doc_id"])
            if doc_id in metadata:
                continue

            title = doc.get("title") or ""
            body = doc.get("text") or ""
            terms = self.preprocessor.process(f"{title} {body}".strip())
            if not terms:
                continue

            metadata[doc_id] = {
                "title": title,
                "url": doc.get("url", ""),
                "domain": doc.get("domain", ""),
                "crawled_at": doc.get("crawled_at", ""),
            }
            doc_lengths[doc_id] = len(terms)
            added_terms += len(terms)

            for term, tf in Counter(terms).items():
                postings = index.setdefault(term, {})
                if doc_id not in postings:
                    df[term] = df.get(term, 0) + 1
                postings[doc_id] = tf
        return added_terms

    def _make_payload(self, index, metadata, doc_lengths, df, total_terms, save=True):
        total_docs = len(doc_lengths)
        payload = {
            "meta": {
                "built_at_utc": datetime.now(timezone.utc).isoformat(),
                "total_docs": total_docs,
                "total_terms": total_terms,
                "vocab_size": len(index),
                "avg_doc_length": (
                    round(total_terms / total_docs, 2) if total_docs else 0.0
                ),
                "stemming_enabled": self.config.enable_stemming,
            },
            "doc_lengths": doc_lengths,
            "doc_metadata": metadata,
            "df": df,
            "index": index,
        }
        if save:
            self._save_json_atomic(self.config.output_index_path, payload)
        return payload

    def build_from_docs(self, docs: list[dict], save: bool = True) -> dict:
        index, metadata, doc_lengths, df = {}, {}, {}, {}
        total_terms = self._add_documents(docs, index, metadata, doc_lengths, df)
        return self._make_payload(index, metadata, doc_lengths, df, total_terms, save)

    def update_from_docs(self, new_docs: list[dict], save: bool = True) -> dict:
        if not os.path.exists(self.config.output_index_path):
            return self.build_from_docs(self.load_documents(), save)

        old = self._read_json(self.config.output_index_path)
        index = old.get("index", {})
        metadata = old.get("doc_metadata", {})
        doc_lengths = old.get("doc_lengths", {})
        df = old.get("df")
        meta = old.get("meta", {})

        if not all(isinstance(value, dict) for value in (index, metadata, doc_lengths)):
            raise ValueError("The saved inverted index has an invalid structure.")

        # Rebuild missing statistics only for indexes created by older versions.
        if not isinstance(df, dict):
            df = {term: len(postings) for term, postings in index.items()}
        if not doc_lengths:
            doc_lengths = {doc_id: 0 for doc_id in metadata}
            for postings in index.values():
                for doc_id, tf in postings.items():
                    if doc_id in doc_lengths:
                        doc_lengths[doc_id] += tf

        total_terms = meta.get("total_terms")
        if not isinstance(total_terms, int):
            total_terms = sum(doc_lengths.values())

        # One-time migration for indexes made by the earlier hapax-pruning version.
        legacy_pruned = old.get("_pruned_index", {})
        for term, old_postings in legacy_pruned.items():
            postings = index.setdefault(term, {})
            for doc_id, tf in old_postings.items():
                if doc_id not in postings:
                    postings[doc_id] = tf
                    df[term] = df.get(term, 0) + 1
                    if doc_id in doc_lengths:
                        doc_lengths[doc_id] += tf
                        total_terms += tf

        total_terms += self._add_documents(new_docs, index, metadata, doc_lengths, df)
        return self._make_payload(index, metadata, doc_lengths, df, total_terms, save)

    def sync_from_crawler(self) -> dict:
        if not os.path.exists(self.config.output_index_path):
            return self.build_from_docs(self.load_documents())
        new_docs = self.load_new_documents()
        if not new_docs:
            return self._read_json(self.config.output_index_path)
        return self.update_from_docs(new_docs)

    def build_from_disk(self) -> dict:
        return self.build_from_docs(self.load_documents())


if __name__ == "__main__":
    builder = InvertedIndexBuilder()
    result = builder.sync_from_crawler()
    print(json.dumps(result["meta"], indent=2, ensure_ascii=False))
