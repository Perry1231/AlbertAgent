from smolagents import tool

import io
import re
import requests
from bs4 import BeautifulSoup


MAX_WEB_TEXT = 8000
MAX_SEARCH_RESULTS = 5


HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 "
        "(KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


def _search_wikipedia(query: str, limit: int = 4) -> list[str]:
    """Пошук через офіційний Wikipedia API (ніколи не блокується на Hugging Face)."""
    results = []
    try:
        resp = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": limit,
                "format": "json",
            },
            headers=HEADERS,
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        for item in data.get("query", {}).get("search", []):
            title = item.get("title", "")
            snippet = re.sub(r"<[^>]+>", "", item.get("snippet", ""))
            url = f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
            results.append(f"[Wikipedia] {title}\nURL: {url}\nSnippet: {snippet}")
    except Exception:
        pass
    return results


def _search_ddg_html(query: str, limit: int = 5) -> list[str]:
    """Резервний веб-пошук через DuckDuckGo HTML endpoint."""
    results = []
    try:
        resp = requests.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
            headers=HEADERS,
            timeout=12,
        )
        if resp.status_code == 200:
            soup = BeautifulSoup(resp.text, "html.parser")
            for res in soup.select(".result")[:limit]:
                a_tag = res.select_one(".result__a")
                snip_tag = res.select_one(".result__snippet")
                if not a_tag:
                    continue
                title = a_tag.get_text(" ", strip=True)
                href = a_tag.get("href", "")
                snippet = snip_tag.get_text(" ", strip=True) if snip_tag else ""
                results.append(f"{title}\nURL: {href}\nSnippet: {snippet}")
    except Exception:
        pass
    return results


# ==========================================
# WEB SEARCH
# ==========================================

@tool
def search(query: str, top_n: int = 5) -> str:
    """
    Searches Wikipedia and the web and returns titles, URLs, and snippets.

    Args:
        query: The search query.
        top_n: Maximum number of search results to return.

    Returns:
        Search results with titles, URLs, and snippets.
    """
    try:
        top_n = max(1, min(top_n, MAX_SEARCH_RESULTS))
        combined: list[str] = []

        # 1. Веб-пошук через HTML DuckDuckGo
        web_hits = _search_ddg_html(query, limit=top_n)
        combined.extend(web_hits)

        # 2. Якщо веб-пошук заблоковано або мало результатів — додаємо Wikipedia API
        if len(combined) < 2:
            wiki_hits = _search_wikipedia(query, limit=top_n)
            combined.extend(wiki_hits)

        if not combined:
            return "No results found."

        formatted = [f"{i}. {item}" for i, item in enumerate(combined[:top_n], 1)]
        return "\n\n".join(formatted)

    except Exception as e:
        return f"Search error: {type(e).__name__}: {e}"


# ==========================================
# PDF EXTRACTION
# ==========================================

def extract_pdf_text(content: bytes) -> str:
    """Extract readable text from a PDF."""
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(content))
        pages = []
        for page in reader.pages[:10]:
            try:
                text = page.extract_text()
                if text:
                    pages.append(text)
            except Exception:
                continue

        if not pages:
            return "PDF was opened, but no readable text could be extracted."

        text = "\n\n".join(pages)
        return text[:MAX_WEB_TEXT]

    except ImportError:
        return "PDF detected, but pypdf is not installed."
    except Exception as e:
        return f"PDF extraction error: {type(e).__name__}: {e}"


# ==========================================
# WEBPAGE
# ==========================================

@tool
def visit_webpage(url: str) -> str:
    """
    Visits a webpage or PDF and returns readable text content.

    Args:
        url: URL to visit.

    Returns:
        Extracted webpage or PDF text.
    """
    try:
        # Прямий чистий парсинг сторінок Wikipedia без меню та сміття
        if "en.wikipedia.org/wiki/" in url:
            page_title = url.split("/wiki/", 1)[1].split("#", 1)[0]
            api_resp = requests.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "parse",
                    "page": requests.utils.unquote(page_title),
                    "prop": "text",
                    "format": "json",
                },
                headers=HEADERS,
                timeout=15,
            )
            if api_resp.status_code == 200:
                html_body = api_resp.json().get("parse", {}).get("text", {}).get("*", "")
                if html_body:
                    soup = BeautifulSoup(html_body, "html.parser")
                    for tag in soup(["script", "style", "sup", "span.mw-editsection"]):
                        tag.decompose()
                    text = soup.get_text(separator="\n", strip=True)
                    return text[:MAX_WEB_TEXT]
                
        response = requests.get(url, headers=HEADERS, timeout=15)
        response.raise_for_status()

        content_type = response.headers.get("Content-Type", "").lower()

        if "application/pdf" in content_type or url.lower().split("?")[0].endswith(".pdf"):
            text = extract_pdf_text(response.content)
            return f"PDF DOCUMENT\nURL: {url}\n\n{text}"

        soup = BeautifulSoup(response.text, "html.parser")
        for element in soup(["script", "style", "noscript"]):
            element.decompose()

        text = soup.get_text(separator="\n", strip=True)
        if not text:
            return "No text content found."

        return text[:MAX_WEB_TEXT]

    except Exception as e:
        return f"Webpage error: {type(e).__name__}: {e}"


# ==========================================
# SMART WEB SCRAPER
# ==========================================

@tool
def smart_web_scraper(url: str, prompt: str) -> str:
    """
    Scrapes a webpage or PDF and returns relevant readable content.

    Args:
        url: URL to scrape.
        prompt: Description of the data to extract.

    Returns:
        Extracted content.
    """
    try:
        response = requests.get(url, headers=HEADERS, timeout=15)
        response.raise_for_status()

        content_type = response.headers.get("Content-Type", "").lower()

        if "application/pdf" in content_type or url.lower().split("?")[0].endswith(".pdf"):
            text = extract_pdf_text(response.content)
            return (
                "SCRAPED PDF:\n\n"
                f"{text[:MAX_WEB_TEXT]}\n\n"
                "EXTRACTION REQUEST:\n"
                f"{prompt}"
            )

        soup = BeautifulSoup(response.text, "html.parser")
        for element in soup(["script", "style", "noscript"]):
            element.decompose()

        text = soup.get_text(separator="\n", strip=True)
        if not text:
            return "No content found."

        return (
            "SCRAPED WEBPAGE:\n\n"
            f"{text[:MAX_WEB_TEXT]}\n\n"
            "EXTRACTION REQUEST:\n"
            f"{prompt}"
        )

    except Exception as e:
        return f"Scraper error: {type(e).__name__}: {e}"


# ==========================================
# FIND IN PAGE
# ==========================================

@tool
def find_in_page(pattern: str, page_content: str) -> str:
    """
    Finds occurrences of a pattern in webpage content.

    Args:
        pattern: Text to search for.
        page_content: Webpage content.

    Returns:
        Relevant lines containing the pattern.
    """
    try:
        if not page_content:
            return "Page content is empty."

        pattern_lower = pattern.lower()
        lines = page_content.splitlines()
        matches = []

        for index, line in enumerate(lines):
            if pattern_lower in line.lower():
                start = max(0, index - 2)
                end = min(len(lines), index + 3)
                matches.append("\n".join(lines[start:end]))

        if not matches:
            return f"No occurrences found for: {pattern}"

        return (
            f"Found {len(matches)} occurrence(s) for '{pattern}':\n\n"
            + "\n\n---\n\n".join(matches[:10])
        )

    except Exception as e:
        return f"Find error: {type(e).__name__}: {e}"


@tool
def clean_url(url: str) -> str:
    """
    Clean URLs accidentally returned as Markdown links.

    Args:
        url: URL that may be wrapped in Markdown link syntax.
    """
    if not url:
        return url

    url = str(url).strip()
    if url.startswith("[") and "](" in url and url.endswith(")"):
        try:
            url = url.split("](", 1)[1][:-1]
        except Exception:
            pass
    if url.startswith("<") and url.endswith(">"):
        url = url[1:-1]

    return url.strip()