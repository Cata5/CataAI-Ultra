"""Lightweight keyless web search for the NeuralFoundry AI Agent."""

from __future__ import annotations

import html
import json
import logging
import re
import urllib.parse
import urllib.request
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_DDG_RESULT_RE = re.compile(
    r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
    re.IGNORECASE | re.DOTALL,
)
_DDG_SNIPPET_RE = re.compile(
    r'class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</(?:a|div|span)>',
    re.IGNORECASE | re.DOTALL,
)


def _clean_html(raw: str) -> str:
    text = _TAG_RE.sub(" ", raw or "")
    text = html.unescape(text)
    return _WS_RE.sub(" ", text).strip()


def _unwrap_ddg_url(href: str) -> str:
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urllib.parse.urlparse(href)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        qs = urllib.parse.parse_qs(parsed.query)
        uddg = qs.get("uddg")
        if uddg and uddg[0]:
            return uddg[0]
    return href


def _search_ddg_html(query: str, limit: int) -> List[Dict[str, str]]:
    url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": query})
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": _USER_AGENT,
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "en-US,en;q=0.9",
        },
    )
    with urllib.request.urlopen(req, timeout=12.0) as resp:
        body = resp.read().decode("utf-8", errors="replace")

    links = _DDG_RESULT_RE.findall(body)
    snippets = _DDG_SNIPPET_RE.findall(body)
    results: List[Dict[str, str]] = []
    for idx, (href, raw_title) in enumerate(links):
        clean_url = _unwrap_ddg_url(html.unescape(href))
        title = _clean_html(raw_title)
        if not title or not clean_url or clean_url.startswith("https://duckduckgo.com/y.js"):
            continue
        snippet = _clean_html(snippets[idx]) if idx < len(snippets) else ""
        results.append(
            {
                "title": title[:180],
                "url": clean_url[:300],
                "snippet": snippet[:320],
            }
        )
        if len(results) >= limit:
            break
    return results


def _search_wikipedia(query: str, limit: int) -> List[Dict[str, str]]:
    qs = urllib.parse.urlencode(
        {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": str(limit),
            "format": "json",
            "utf8": "1",
        }
    )
    url = f"https://en.wikipedia.org/w/api.php?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "NeuralFoundry-Agent/0.2"})
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    hits = (data.get("query") or {}).get("search") or []
    results: List[Dict[str, str]] = []
    for item in hits[:limit]:
        title = str(item.get("title") or "").strip()
        if not title:
            continue
        slug = urllib.parse.quote(title.replace(" ", "_"))
        results.append(
            {
                "title": title,
                "url": f"https://en.wikipedia.org/wiki/{slug}",
                "snippet": _clean_html(str(item.get("snippet") or ""))[:320],
            }
        )
    return results


def search_web(query: str, *, limit: int = 5) -> Dict[str, Any]:
    """Search the public web (DuckDuckGo HTML with Wikipedia fallback) without requiring API keys."""
    q = str(query or "").strip()
    if not q:
        return {"ok": False, "error": "Search query cannot be empty."}
    capped = max(1, min(8, int(limit or 5)))

    results: List[Dict[str, str]] = []
    source = "duckduckgo"
    errors: List[str] = []

    try:
        results = _search_ddg_html(q, capped)
    except Exception as exc:
        logger.debug("DuckDuckGo HTML search failed: %s", exc)
        errors.append(f"duckduckgo: {exc}")

    if not results:
        source = "wikipedia"
        try:
            results = _search_wikipedia(q, capped)
        except Exception as exc:
            logger.debug("Wikipedia search fallback failed: %s", exc)
            errors.append(f"wikipedia: {exc}")

    if not results and errors:
        return {"ok": False, "query": q, "error": f"Web search failed ({'; '.join(errors)})"}

    return {
        "ok": True,
        "query": q,
        "source": source,
        "count": len(results),
        "results": results,
    }
