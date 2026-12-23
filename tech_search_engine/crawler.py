from collections import Counter, deque
from datetime import datetime, timezone
import hashlib
import json
import os
import re
import time
from urllib.parse import urlencode, urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser
import xml.etree.ElementTree as ET

from bs4 import BeautifulSoup
from langdetect import DetectorFactory, LangDetectException, detect
import requests

DetectorFactory.seed = 0

QUOTAS = {
    "realpython.com": 40,
    "dev.to": 50,
    "css-tricks.com": 30,
    "www.freecodecamp.org": 40,
    "hackernoon.com": 40,
}

SEEDS = {
    "realpython.com": [
        "https://realpython.com/",
        "https://realpython.com/tutorials/all/",
    ],
    "dev.to": [
        f"https://dev.to/t/{tag}"
        for tag in ("python", "ai", "machinelearning", "webdev", "programming")
    ],
    "css-tricks.com": ["https://css-tricks.com/archives/"]
    + [f"https://css-tricks.com/archives/page/{page}/" for page in range(2, 6)],
    "www.freecodecamp.org": ["https://www.freecodecamp.org/news/"],
    "hackernoon.com": ["https://hackernoon.com/"],
}

BLOCKED = set("""
    about contact privacy terms login signup tags tag author authors sponsor search
    feed archives tutorials courses account settings code-of-conduct community guides
    videos podcasts newsletter page category series shop membership join advertise
    write jobs help dashboard notifications readinglist enter api static assets
    wp-content wp-admin wp-json
""".split())

FEEDS = {
    "realpython.com": ["/atom.xml"],
    "css-tricks.com": ["/feed/"],
    "www.freecodecamp.org": ["/news/rss/"],
    "hackernoon.com": ["/feed"],
}

# These are the original, site-specific selectors. They are always tried first.
ARTICLE_SELECTORS = {
    "dev.to": "#article-body, .crayons-article__body",
    "realpython.com": "article",
    "css-tricks.com": ".article-content, .entry-content, article",
    "www.freecodecamp.org": ".post-content, article",
    "hackernoon.com": "article, .story-body",
}

# Used only when the site's original selector is missing or has too little article text.
FALLBACK_SELECTORS = (
    '[itemprop="articleBody"]',
    "#article-body, .crayons-article__body, .article-body, .article-content, "
    ".post-content, .entry-content, .story-body",
    "article",
    '[role="main"]',
    "main",
)


class TechCrawler:
    def __init__(self, data_dir="data", agent="IR-Project-Crawler"):
        os.makedirs(data_dir, exist_ok=True)
        self.agent = agent
        self.session = requests.Session()
        self.session.headers["User-Agent"] = f"{agent}/3.0"
        self.robots, self.last_request, self.stats = {}, {}, Counter()

        self.docs_path = os.path.join(data_dir, "documents.json")
        self.new_docs_path = os.path.join(data_dir, "new_documents.json")
        self.frontier_path = os.path.join(data_dir, "frontier_queue.json")
        self.seen_urls_path = os.path.join(data_dir, "seen_urls.json")
        self.seen_hashes_path = os.path.join(data_dir, "seen_hashes.json")
        self.report_path = os.path.join(data_dir, "quality_report.json")

    @staticmethod
    def _load_json(path, default):
        if not os.path.exists(path):
            return default
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    @staticmethod
    def _save_json(path, data):
        temp_path = f"{path}.tmp"
        with open(temp_path, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
        os.replace(temp_path, path)

    def normalize_url(self, url):
        if not isinstance(url, str):
            return None
        try:
            parsed = urlsplit(url.strip())
        except ValueError:
            return None
        if (
            parsed.scheme not in ("http", "https")
            or parsed.hostname not in SEEDS
            or parsed.username
            or parsed.password
        ):
            return None
        return urlunsplit(
            ("https", parsed.hostname, parsed.path.rstrip("/") + "/", "", "")
        )

    def is_article_url(self, url, domain):
        parsed = urlsplit(url)
        parts = [part for part in parsed.path.strip("/").lower().split("/") if part]
        if parsed.hostname != domain or any(part in BLOCKED for part in parts):
            return False
        if domain == "dev.to":
            return len(parts) == 2 and bool(re.search(r"-[a-z0-9]{2,8}$", parts[1]))
        if domain == "www.freecodecamp.org":
            return len(parts) == 2 and parts[0] == "news" and "-" in parts[1]
        excluded = {
            "write-for-us",
            "write-for-css-tricks",
            "advertise-with-us",
            "about-us",
            "contact-us",
            "privacy-policy",
            "terms-of-service",
        }
        return len(parts) == 1 and "-" in parts[0] and parts[0] not in excluded

    def _get_robots(self, domain):
        if domain in self.robots:
            return self.robots[domain]

        parser = RobotFileParser()
        try:
            response = self.session.get(
                f"https://{domain}/robots.txt", timeout=15, allow_redirects=False
            )
            if response.status_code in (404, 410):
                parser.parse(["User-agent: *", "Disallow:"])
            elif response.status_code == 200:
                parser.parse(response.text.splitlines())
            else:
                parser.parse(["User-agent: *", "Disallow: /"])
        except requests.RequestException:
            parser.parse(["User-agent: *", "Disallow: /"])

        self.robots[domain] = parser
        self.last_request[domain] = time.monotonic()
        return parser

    def fetch(self, url):
        # Follow up to five redirects, checking each destination before requesting it.
        for _ in range(6):
            try:
                parsed = urlsplit(url)
                domain = parsed.hostname
            except (TypeError, ValueError):
                return None
            if parsed.scheme not in ("http", "https") or domain not in SEEDS:
                return None

            robots = self._get_robots(domain)
            if not robots.can_fetch(self.agent, url):
                self.stats["robots_blocked"] += 1
                return None

            rate = robots.request_rate(self.agent)
            rate_delay = rate.seconds / rate.requests if rate and rate.requests else 0
            delay = max(1.0, robots.crawl_delay(self.agent) or 0, rate_delay)
            wait = delay - (time.monotonic() - self.last_request.get(domain, 0))
            if wait > 0:
                time.sleep(wait)

            try:
                response = self.session.get(url, timeout=15, allow_redirects=False)
            except requests.RequestException:
                self.stats["request_error"] += 1
                return None
            finally:
                self.last_request[domain] = time.monotonic()

            if response.status_code in (
                301,
                302,
                303,
                307,
                308,
            ) and response.headers.get("Location"):
                url = urljoin(url, response.headers["Location"])
                continue
            if response.status_code == 429:
                robots.parse(["User-agent: *", "Disallow: /"])
            if response.status_code != 200:
                self.stats[f"http_{response.status_code}"] += 1
                return None
            return response
        return None

    def discover_domain_links(self, domain, max_candidates=200):
        links = set()

        def add_link(raw_url, source_url):
            if (
                not isinstance(raw_url, str)
                or not raw_url.strip()
                or len(links) >= max_candidates
            ):
                return
            url = self.normalize_url(urljoin(source_url, raw_url.strip()))
            if url and self.is_article_url(url, domain):
                links.add(url)

        # DEV.to API discovery.
        if domain == "dev.to":
            for tag in ("python", "ai", "machinelearning", "webdev", "programming"):
                for page in (1, 2):
                    api_url = "https://dev.to/api/articles?" + urlencode(
                        {"tag": tag, "page": page, "per_page": 30}
                    )
                    response = self.fetch(api_url)
                    if response is None:
                        break
                    try:
                        articles = response.json()
                    except ValueError:
                        break
                    if not isinstance(articles, list) or not articles:
                        break
                    for article in articles:
                        if isinstance(article, dict):
                            add_link(article.get("url"), api_url)
                        if len(links) >= max_candidates:
                            break
                    if len(links) >= max_candidates:
                        break
                if len(links) >= max_candidates:
                    break

        # RSS and Atom feeds.
        for path in FEEDS.get(domain, []):
            feed_url = f"https://{domain}{path}"
            response = self.fetch(feed_url)
            if response is None:
                continue
            try:
                for node in ET.fromstring(response.content).iter():
                    if node.tag.rsplit("}", 1)[-1] == "link":
                        add_link(node.get("href") or node.text, feed_url)
            except ET.ParseError:
                self.stats["invalid_feed"] += 1

        # Sitemap and child sitemaps.
        pending, visited = deque([f"https://{domain}/sitemap.xml"]), set()
        while pending and len(visited) < 4 and len(links) < max_candidates:
            sitemap_url = pending.popleft()
            try:
                if sitemap_url in visited or urlsplit(sitemap_url).hostname != domain:
                    continue
            except ValueError:
                continue
            visited.add(sitemap_url)
            response = self.fetch(sitemap_url)
            if response is None:
                continue
            try:
                root = ET.fromstring(response.content)
                is_index = root.tag.rsplit("}", 1)[-1] == "sitemapindex"
                for node in root.iter():
                    if node.tag.rsplit("}", 1)[-1] != "loc" or not node.text:
                        continue
                    location = node.text.strip()
                    if is_index:
                        pending.append(location)
                    else:
                        add_link(location, sitemap_url)
            except ET.ParseError:
                self.stats["invalid_sitemap"] += 1

        # Seed pages are the final discovery fallback.
        for seed_url in SEEDS[domain]:
            if len(links) >= max_candidates:
                break
            response = self.fetch(seed_url)
            if response is not None:
                soup = BeautifulSoup(response.text, "html.parser")
                for anchor in soup.find_all("a", href=True):
                    add_link(anchor["href"], response.url)
        return sorted(links)

    def _extract_links(self, soup, base_url, domain):
        found = set()
        for anchor in soup.find_all("a", href=True):
            url = self.normalize_url(urljoin(base_url, anchor["href"]))
            if url and self.is_article_url(url, domain):
                found.add(url)
        return sorted(found)

    @staticmethod
    def _paragraph_text(element):
        return " ".join(p.get_text(" ", strip=True) for p in element.find_all("p"))

    def _find_article_body(self, soup, domain):
        # Keep the original site selector as the primary choice.
        primary = soup.select_one(ARTICLE_SELECTORS[domain])
        if primary and len(self._paragraph_text(primary)) >= 300:
            return primary

        # Only use fallbacks if the original selector is missing or too small.
        for selector in FALLBACK_SELECTORS:
            candidates = [
                element
                for element in soup.select(selector)
                if len(self._paragraph_text(element)) >= 300
            ]
            if candidates:
                return max(
                    candidates, key=lambda element: len(self._paragraph_text(element))
                )
        return primary

    @staticmethod
    def _find_article_title(soup):
        title = soup.select_one("h1")
        if title and title.get_text(" ", strip=True):
            return title.get_text(" ", strip=True)
        for selector in (
            'meta[property="og:title"]',
            'meta[name="twitter:title"]',
            "title",
        ):
            element = soup.select_one(selector)
            value = (
                element.get("content", "")
                if element and element.name == "meta"
                else (element.get_text(" ", strip=True) if element else "")
            )
            if value.strip():
                return value.strip()
        return ""

    def scrape_article(self, url, domain):
        response = self.fetch(url)
        if response is None:
            return None, []

        soup = BeautifulSoup(response.text, "html.parser")
        canonical = soup.select_one('link[rel="canonical"][href]')
        final_url = self.normalize_url(
            urljoin(response.url, canonical["href"]) if canonical else response.url
        )
        if not final_url or not self.is_article_url(final_url, domain):
            self.stats["not_article_url"] += 1
            return None, []

        discovered_links = self._extract_links(soup, response.url, domain)
        main = self._find_article_body(soup, domain)
        title = self._find_article_title(soup)
        if not main or not title:
            self.stats["not_article_dom"] += 1
            self.stats[f"not_article_dom:{domain}"] += 1
            return None, discovered_links

        # Remove menus, scripts, comments, and ads from the article body.
        for element in main.select(
            "script, style, nav, footer, aside, form, button, .comments, #comments, .advertisement"
        ):
            element.decompose()

        prose = self._paragraph_text(main)
        if len(prose) < 300:
            self.stats["too_short"] += 1
            return None, discovered_links
        try:
            if detect(prose[:5000]) != "en":
                self.stats["non_english"] += 1
                return None, discovered_links
        except LangDetectException:
            self.stats["language_unknown"] += 1
            return None, discovered_links

        return {
            "title": title,
            "url": final_url,
            "domain": domain,
            "text": main.get_text(" ", strip=True),
            "crawled_at": datetime.now(timezone.utc).isoformat(),
        }, discovered_links

    def refill_frontier(self, queue, seen_urls):
        queued = {item.get("url") if isinstance(item, dict) else item for item in queue}
        for domain in SEEDS:
            for url in self.discover_domain_links(domain, max_candidates=120):
                if url not in seen_urls and url not in queued:
                    queue.append({"url": url, "domain": domain})
                    queued.add(url)

    def crawl_batch(self, limit=50):
        self.stats.clear()

        docs = self._load_json(self.docs_path, [])
        new_docs = []
        queue = deque(self._load_json(self.frontier_path, []))
        seen_urls = set(self._load_json(self.seen_urls_path, []))
        seen_hashes = set(self._load_json(self.seen_hashes_path, []))

        if not queue:
            self.refill_frontier(queue, seen_urls)

        queued = {
            item.get("url") if isinstance(item, dict) else item
            for item in queue
            if isinstance(item, (dict, str))
        }

        deferred = deque()
        domain_counts = Counter()
        added = skipped = attempts = 0

        while queue and added < limit and attempts < limit * 4:
            item = queue.popleft()
            url = item.get("url") if isinstance(item, dict) else item

            if isinstance(url, str):
                queued.discard(url)

            if not isinstance(url, str) or not url:
                skipped += 1
                continue

            try:
                domain = (
                    item.get("domain") if isinstance(item, dict) else None
                ) or urlsplit(url).hostname
            except ValueError:
                skipped += 1
                continue

            if not isinstance(domain, str) or domain not in SEEDS:
                skipped += 1
                continue

            normalized = self.normalize_url(url)

            if (
                not normalized
                or urlsplit(normalized).hostname != domain
                or normalized in seen_urls
            ):
                skipped += 1
                continue

            # Keep URLs for the next crawl if this domain reached its quota.
            if domain_counts[domain] >= QUOTAS[domain]:
                deferred.append(item)
                queued.add(url)
                continue

            dom_errors = self.stats["not_article_dom"]
            attempts += 1

            article, new_links = self.scrape_article(normalized, domain)

            for link in new_links:
                if link not in seen_urls and link not in queued:
                    queue.append({"url": link, "domain": domain})
                    queued.add(link)

            if not article:
                if self.stats["not_article_dom"] == dom_errors:
                    seen_urls.add(normalized)

                skipped += 1
                continue

            duplicate_url = article["url"] in seen_urls
            fingerprint = hashlib.sha256(
                " ".join(article["text"].casefold().split()).encode("utf-8")
            ).hexdigest()

            seen_urls.update((normalized, article["url"]))

            if duplicate_url or fingerprint in seen_hashes:
                self.stats["duplicate"] += 1
                skipped += 1
                continue

            seen_hashes.add(fingerprint)

            doc = {"doc_id": f"doc_{len(docs) + 1:04d}", **article}
            docs.append(doc)
            new_docs.append(doc)

            domain_counts[domain] += 1
            added += 1

        # Return deferred URLs to the queue for the next run.
        queue.extend(deferred)

        self._save_json(self.docs_path, docs)
        self._save_json(self.new_docs_path, new_docs)
        self._save_json(self.frontier_path, list(queue))
        self._save_json(self.seen_urls_path, sorted(seen_urls))
        self._save_json(self.seen_hashes_path, sorted(seen_hashes))

        report = {
            "added": added,
            "skipped": skipped,
            "attempts": attempts,
            "total_docs": len(docs),
            "remaining_frontier": len(queue),
            "errors": dict(self.stats),
        }

        self._save_json(self.report_path, report)
        return report


if __name__ == "__main__":
    crawler = TechCrawler()
    print(json.dumps(crawler.crawl_batch(limit=30), indent=2, ensure_ascii=False))
