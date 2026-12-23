# TechSeek

### Technical Search & Knowledge Discovery Engine

TechSeek is an Information Retrieval project designed to help developers and technology learners discover useful technical articles from selected technology-focused websites. It combines a focused web crawler, text preprocessing, an inverted index, BM25 and TF-IDF ranking, autocomplete search, and a human-guided evaluation workflow in one Streamlit application.

> **Project goal:** collect technical knowledge from trusted sources, organize it for efficient retrieval, and rank search results by their relevance to the user's query.

---

## Table of Contents

- [Key Features](#key-features)
- [Supported Sources](#supported-sources)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [Technology Stack](#technology-stack)
- [Installation](#installation)
- [Running the Project](#running-the-project)
- [How Search Works](#how-search-works)
- [Crawler and Data Collection](#crawler-and-data-collection)
- [Indexing and Incremental Updates](#indexing-and-incremental-updates)
- [Search Evaluation](#search-evaluation)
- [Data Files](#data-files)
- [Team](#team)

---

## Key Features

### 1. Focused Technical Web Crawler

- Crawls a predefined allowlist of technical websites rather than following links across the entire web.
- Discovers candidate articles through available APIs, RSS/Atom feeds, XML sitemaps, and configured seed pages.
- Checks `robots.txt`, applies request delays, handles redirects, and records request failures.
- Extracts article titles and content, removes common page noise, and filters short or non-English content.
- Maintains a persistent frontier queue and URL/content fingerprints to avoid repeatedly processing the same material.
- Supports per-site crawl quotas for balanced collection.

### 2. Text Preprocessing

The preprocessing pipeline prepares article text and user queries using the same normalization rules:

- Unicode normalization.
- URL and common crawler-noise removal.
- camelCase and PascalCase splitting.
- Technical-term normalization, including terms such as `C++`, `C#`, `Node.js`, `CI/CD`, and `TCP/IP`.
- Tokenization and English stop-word removal.
- Noise-token filtering while preserving useful short technical terms.
- Optional Porter stemming, with important technical terms protected from stemming.

### 3. Inverted Index

TechSeek builds an inverted index containing:

- Term-to-document postings and term frequency (TF).
- Document frequency (DF) for each term.
- Document lengths and average document length.
- Document metadata such as title, URL, source domain, and crawl timestamp.

The index supports incremental updates: newly crawled documents can be added without preprocessing the entire existing corpus again.

### 4. Search and Ranking

The search interface provides two ranking options:

- **BM25** — considers term frequency, inverse document frequency, and document length normalization.
- **TF-IDF** — ranks documents using term and inverse document frequency weights.

A simple term-frequency baseline is retained for model evaluation, but it is not presented as a user-facing search option.

### 5. Live Autocomplete

- Suggestions update as the user types.
- Suggestions are sourced from article titles and previous search queries.
- Users can select a suggestion or submit their own query.

### 6. Streamlit Dashboard

The dashboard provides an interface for monitoring the corpus and operating the search pipeline, including document/source statistics, crawler controls, index synchronization, and evaluation outputs.

### 7. Human-Guided Search Evaluation

TechSeek can collect real queries made through the application and store relevance judgments in JSON files—without requiring a database.

Each candidate result can be assigned one of three relevance grades:

| Grade | Meaning            |
| ----: | ------------------ |
|   `0` | Not relevant       |
|   `1` | Partially relevant |
|   `2` | Highly relevant    |

The evaluation workflow compares ranking methods against the same relevance judgments and reports standard Information Retrieval metrics.

---

## Supported Sources

The crawler is configured to collect technical articles from these domains:

- [Real Python](https://realpython.com/)
- [DEV Community](https://dev.to/)
- [CSS-Tricks](https://css-tricks.com/)
- [freeCodeCamp News](https://www.freecodecamp.org/news/)
- [HackerNoon](https://hackernoon.com/)

The crawler is restricted to its configured domain allowlist. Article availability and the number of collected documents depend on each source's current content, access rules, and crawl configuration.

---

## System Architecture

```mermaid
flowchart TD
    A[Selected Technical Websites] --> B[TechCrawler]
    B --> C[Article Collection and Crawl State]
    C --> D[Text Preprocessing]
    D --> E[Inverted Index]
    E --> F[BM25 / TF-IDF Ranker]
    F --> G[Streamlit Search Interface]
    G --> H[Search Logs]
    G --> I[Candidate Results]
    I --> J[Human Relevance Judgments]
    H --> K[Evaluation Module]
    J --> K
    K --> L[Metrics and Model Comparison]
```

### Main workflow

1. The crawler discovers and downloads candidate technical articles.
2. The crawler stores the corpus and its persistent crawl state as JSON files.
3. The preprocessing component normalizes article content and builds or updates the inverted index.
4. The ranker preprocesses the user's query using the same pipeline and retrieves ranked documents.
5. The Streamlit application displays results and records search activity.
6. Users judge candidate results, and the evaluation module calculates ranking metrics from the saved judgments.

---

## Project Structure

The main project layout is organized as follows:

```text
Project/
│
├── app/
│   ├── app.py                  # Main Streamlit application and search page
│   ├── dashboard.py            # Crawl, index, and project statistics dashboard
│   ├── evaluation.py           # Search logging and relevance-judgment interface
│   └── style.css               # Application styling (light/dark theme support)
│
├── tech_search_engine/
│   ├── __init__.py
│   ├── crawler.py              # Focused technical web crawler
│   ├── preprocessor_indexer.py        # Text preprocessing and inverted-index builder
│   ├── ranker.py               # BM25 and TF-IDF retrieval
│   └── evaluate_rankers.py     # Offline ranking evaluation and reports
│
├── data/
│   ├── documents.json          # Complete collected document corpus
│   ├── new_documents.json     # Most recent crawler batch
│   ├── frontier_queue.json    # URLs waiting to be crawled
│   ├── seen_urls.json         # Previously processed URLs
│   ├── seen_hashes.json       # Content fingerprints
│   ├── inverted_index.json    # Search index
│   ├── quality_report.json    # Latest crawler report
│   ├── search_logs.json       # Search activity captured by the app
│   └── relevance_judgments.json # Human relevance labels
│
├── requirements.txt
└── README.md
```

> Some optional reports and state files are created automatically when the corresponding workflow runs. Keep the `data/` directory in place because it contains the corpus, index, and persistent crawler/evaluation state.

---

## Technology Stack

| Area                  | Technologies                                                     |
| --------------------- | ---------------------------------------------------------------- |
| Language              | Python                                                           |
| Web crawling          | Requests, urllib, XML parsing, BeautifulSoup                     |
| Text processing       | Unicode normalization, Regular Expressions, NLTK, Porter Stemmer |
| Information retrieval | Inverted Index, TF-IDF, BM25                                     |
| Data and reports      | JSON, Pandas, Matplotlib                                         |
| User interface        | Streamlit, Streamlit Searchbox, CSS                              |
| Persistence           | JSON files                                                       |

---

## Installation

### Requirements

- Python 3.10 or newer.
- `pip`.
- Internet access for crawling configured sources.

### 1. Clone or download the project

Open a terminal in the project root directory.

### 2. Create a virtual environment

**Windows PowerShell:**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows CMD:**

```bat
python -m venv venv
venv\Scripts\activate.bat
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If the project uses NLTK's English stop-word corpus and it is not already available, download it with:

```bash
python -m nltk.downloader stopwords
```

The preprocessing module also provides a small fallback stop-word list if the NLTK corpus is unavailable.

---

## Running the Project

Run commands from the **project root**, not from inside the `app/` or `tech_search_engine/` folders.

### 1. Run the crawler

```bash
python -m tech_search_engine.crawler
```

The crawler saves the collected documents and its state under `data/`. Its batch size and per-domain quotas are controlled by the crawler configuration and `crawl_batch()` arguments.

### 2. Build or synchronize the inverted index

```bash
python -m tech_search_engine.index_builder
```

On the first run, the index builder creates the index from the complete `documents.json` corpus. On later runs, it can process the latest `new_documents.json` batch and add those documents to the saved index.

**Recommended order:** run the index synchronization after each crawl batch so that the latest `new_documents.json` is indexed before the next crawler run replaces it.

### 3. Launch the Streamlit application

```bash
python -m streamlit run app/app.py
```

The application includes Search, Dashboard, and Evaluation sections. The interface follows Streamlit's active light/dark theme settings.

---

## How Search Works

1. Enter a technical query, such as `Python API security` or `Django REST authentication`.
2. Choose **BM25** or **TF-IDF**.
3. Select how many results to display.
4. Review the ranked articles, their source domains, snippets, and ranking scores.
5. Open an article to read it on its original website.

The autocomplete component suggests matching article titles and recent queries while the user types.

### Query consistency

The ranker uses the same `TextPreprocessor` pipeline used to create the index. This is important: if article terms and query terms are normalized differently, relevant documents may not match correctly.

---

## Crawler and Data Collection

The crawler uses several discovery methods where available:

- Source-specific API endpoints.
- RSS and Atom feeds.
- XML sitemaps and sitemap indexes.
- Seed/listing pages and links found in article pages.

Before requesting a page, it checks the configured domain allowlist and the applicable `robots.txt` rules, and applies a delay between requests to avoid overloading a host. Redirects are checked manually so the destination can be validated before it is requested.

Collected articles are checked for a valid article structure, sufficient text, and English language content. The crawler stores URL and content fingerprints to reduce repeated work and duplicate documents.

---

## Indexing and Incremental Updates

The index builder stores an inverted index in `data/inverted_index.json`.

For each term, the index records the documents containing that term and its term frequency within each document. Additional structures store document frequency, document length, and document metadata.

The incremental update workflow is:

```text
First indexing run:
    documents.json  ->  Build complete inverted index

Following crawl runs:
    new_documents.json  ->  Add only new document IDs to existing index
```

The complete corpus remains in `documents.json`; `new_documents.json` represents the latest crawler batch. The index builder skips document IDs already present in the saved index.

If preprocessing rules or stemming settings are changed, rebuild the full index so all documents use the same tokenization and normalization rules.

---

## Search Evaluation

TechSeek's evaluation workflow is based on real queries submitted through the application and human judgments of the returned candidate articles.

### Evaluation steps

1. Submit a search query from the Search page.
2. The application records the query and candidate results in `data/search_logs.json`.
3. Open the Evaluation page and select the search you want to judge.
4. Assign every candidate a relevance grade (`0`, `1`, or `2`).
5. Save the judgments to `data/relevance_judgments.json`.
6. Run the evaluation to compare the ranking methods using the saved judgments.

### Evaluation metrics

| Metric      | What it measures                                                     |
| ----------- | -------------------------------------------------------------------- |
| Precision@K | Proportion of the top-K results judged relevant                      |
| Recall@K    | Proportion of known relevant documents retrieved in the top K        |
| F1@K        | Harmonic mean of Precision@K and Recall@K                            |
| MAP@K       | Mean Average Precision at K across evaluated queries                 |
| NDCG@K      | Ranking quality with relevance grades and position-based discounting |

The evaluation includes a simple term-frequency baseline for comparison, alongside TF-IDF and BM25. The main Search interface exposes BM25 and TF-IDF to users.

**Evaluation quality note:** metrics are only as reliable as the relevance judgments. Judge the same candidate pool for all compared methods, use enough distinct queries, and avoid tuning ranking parameters on the same queries used for the final reported test results.

---

## Data Files

| File                       | Purpose                                                    |
| -------------------------- | ---------------------------------------------------------- |
| `documents.json`           | Complete article corpus collected by the crawler           |
| `new_documents.json`       | Articles added in the latest crawl batch                   |
| `frontier_queue.json`      | Discovered URLs waiting to be processed                    |
| `seen_urls.json`           | URLs already processed by the crawler                      |
| `seen_hashes.json`         | Hashes used to identify duplicate article content          |
| `quality_report.json`      | Counts and errors from a crawler run                       |
| `inverted_index.json`      | Term postings, document frequencies, lengths, and metadata |
| `search_logs.json`         | Real searches and their candidate result lists             |
| `relevance_judgments.json` | Human-assigned relevance grades for candidate documents    |

These files are part of the project's working state. Back them up before deleting or resetting the `data/` directory.

---

## Team

Developed by:

1. **Amir Mostafa** — أمير مصطفى
2. **Abdelwahab Ali** — عبدالوهاب علي
3. **Abdelrahman Ali** — عبدالرحمن علي
4. **Tamer Abdelsalam** — تامر عبد السلام
5. **Thomas Ayad** — توماس عياد

---

## Project Note

TechSeek is an academic Information Retrieval project. It demonstrates a complete search workflow—from focused technical article collection and text preprocessing to ranked retrieval, interactive search, and relevance-based evaluation.
