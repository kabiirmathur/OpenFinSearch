"""Firecrawl search and scrape.

Search setup (agreed with Firecrawl on 11 Dec 2026, the same on historical, multi-hop and live lookup):
`/v2/search` with `query`, `limit` and `enrichment: true`; no `scrapeOptions`; `highlights` left at Firecrawl's
default (on). Enterprise and ZDR keys default enrichment to off, so the adapter sends it explicitly. The extra
results Firecrawl returns in `data.additionalResults` are handed to the agent ahead of the web results, as tako.py
does with its data cards, and are not deduplicated against them (Firecrawl review, 15 Dec 2026: a structured result
that shares a URL with a web hit carries different content).
"""

from __future__ import annotations

import json
from typing import Any

from ..search_api import Adapter, HttpRequest, dedupe, env, hit, json_headers

ADDITIONAL_URL = "firecrawl://additional-result"   # stands in for an additional result that carries no URL


class Firecrawl(Adapter):
    env_keys = ("FIRECRAWL_API_KEY",)
    native_fetch = True

    def __init__(self, enrichment: bool = False):
        self.enrichment = enrichment

    def search_request(self, query, max_results):
        body: dict[str, Any] = {"query": query, "limit": max_results}
        if self.enrichment:
            body["enrichment"] = True
        return HttpRequest("POST", "https://api.firecrawl.dev/v2/search",
                           json_headers(Authorization=f"Bearer {env('FIRECRAWL_API_KEY')}"), body)

    def parse_hits(self, payload, max_results):
        data = payload.get("data") or {}
        rows = (data.get("web") or data.get("results") or []) if isinstance(data, dict) else data
        web = dedupe([hit(i.get("url") or i.get("link"), i.get("title"), i.get("description") or i.get("snippet"))
                      for i in rows or [] if isinstance(i, dict)], max_results)
        if not self.enrichment or not isinstance(data, dict):
            return web
        return additional_hits(data.get("additionalResults")) + web

    def fetch_request(self, url, objective, max_chars):
        return HttpRequest("POST", "https://api.firecrawl.dev/v2/scrape",
                           json_headers(Authorization=f"Bearer {env('FIRECRAWL_API_KEY')}"),
                           {"url": url, "formats": ["markdown"], "onlyMainContent": True})

    def parse_page(self, payload, url):
        item = (payload or {}).get("data") or {}
        meta = item.get("metadata") or {}
        return item.get("markdown") or "", meta.get("sourceURL") or url, meta.get("title") or ""


def additional_hits(items: Any) -> list[dict[str, Any]]:
    """`data.additionalResults` as hits, ahead of the web results and outside the `limit` cap (Firecrawl returns
    them in addition to it). Kept even when a web hit has the same URL (different content); one without a URL keeps
    its text under a placeholder URL, and one without text is passed as its JSON so nothing it returned is lost."""
    hits = []
    for i, item in enumerate(items if isinstance(items, list) else []):
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or item.get("link") or "").strip()
        text = item.get("description") or item.get("snippet") or item.get("content") or item.get("markdown")
        if not text:
            text = json.dumps({k: v for k, v in item.items() if k not in ("url", "link", "title")}, ensure_ascii=False)
        hits.append(hit(url or f"{ADDITIONAL_URL}/{i}", item.get("title"), text, {"source": "additionalResults"}))
    return hits
