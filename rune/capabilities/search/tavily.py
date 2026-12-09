"""Tavily Search API (TAVILY_API_KEY). 1,000 free credits a month without a card.

https://docs.tavily.com/documentation/api-reference/endpoint/search
https://docs.tavily.com/documentation/api-credits
"""

from __future__ import annotations

import httpx

from rune.capabilities.search.provider import (
    SearchOptions,
    SearchProvider,
    SearchRefused,
    SearchResult,
)


class TavilySearchProvider(SearchProvider):
    def __init__(self, api_key: str) -> None:
        self._api_key = api_key

    @property
    def name(self) -> str:  # noqa: D102
        return "tavily"

    async def search(self, options: SearchOptions) -> list[SearchResult]:
        body: dict[str, object] = {"query": options.query, "max_results": min(options.max_results, 20),
                      "search_depth": "basic", "include_published_date": True}
        if options.freshness:
            body["time_range"] = options.freshness
        if options.site:
            body["include_domains"] = [options.site]
        async with httpx.AsyncClient(timeout=20.0) as client:
            response = await client.post("https://api.tavily.com/search", json=body,
                                         headers={"Authorization": f"Bearer {self._api_key}"})
        if response.status_code in (401, 403, 429, 432, 433):
            raise SearchRefused(f"Tavily refused the search (HTTP {response.status_code}): {response.text[:200]}")
        if not response.is_success:
            raise RuntimeError(f"Tavily Search API error ({response.status_code}): {response.text[:200]}")
        return [SearchResult(title=item.get("title") or item.get("url", ""), url=item.get("url", ""),
                             description=item.get("content"), age=item.get("published_date"))
                for item in response.json().get("results", []) if item.get("url")]
