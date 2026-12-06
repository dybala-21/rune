"""Browser-based DuckDuckGo search provider for RUNE.

Ported from src/capabilities/search/browser-search.ts - last-resort
fallback that uses Playwright to render DDG Lite when HTTP requests fail.
"""

from __future__ import annotations

import asyncio
from typing import Any
from urllib.parse import quote as url_quote

from rune.capabilities.search.duckduckgo import _FRESHNESS_MAP, parse_ddg_lite_results
from rune.capabilities.search.provider import (
    SearchOptions,
    SearchProvider,
    SearchRefused,
    SearchResult,
)
from rune.utils.logger import get_logger

log = get_logger(__name__)


# Block detection

def _detect_block(html: str, status: int) -> str:
    """Detect rate-limiting / captcha / blocking.

    Returns one of ``"ok"``, ``"captcha"``, ``"ratelimit"``, ``"blocked"``.
    """
    if status == 429:
        return "ratelimit"
    if status == 403:
        return "blocked"
    if "captcha" in html or "challenge-form" in html:
        return "captcha"
    if "result-link" not in html and len(html) < 5000:
        return "blocked"
    return "ok"


# Provider

class BrowserSearchProvider(SearchProvider):
    """Playwright-backed DuckDuckGo search fallback.

    Requires a ``page_pool`` object with ``acquire()`` and
    ``release(page)`` methods (e.g. ``BrowserPagePool``).
    """

    def __init__(self, page_pool: Any) -> None:
        self._pool = page_pool

    @property
    def name(self) -> str:  # noqa: D102
        return "browser-duckduckgo"

    async def search(self, options: SearchOptions) -> list[SearchResult]:
        """Perform a search via a headless browser."""
        effective_query = (
            f"site:{options.site} {options.query}" if options.site else options.query
        )

        page = None
        try:
            page = await self._pool.acquire()
            url = f"https://lite.duckduckgo.com/lite/?q={url_quote(effective_query)}"
            if options.freshness:
                url += f"&df={_FRESHNESS_MAP[options.freshness]}"

            response = await page.goto(url, wait_until="domcontentloaded", timeout=10_000)
            html: str = await page.content()
            status = response.status if response else 200
            block_status = _detect_block(html, status)

            if block_status == "ok":
                return parse_ddg_lite_results(html, options.max_results)

            if block_status == "ratelimit":
                log.debug("browser_search_rate_limited")
                await asyncio.sleep(5.0)
                response = await page.goto(url, wait_until="domcontentloaded", timeout=10_000)
                html = await page.content()
                block_status = _detect_block(html, response.status if response else 200)
                if block_status == "ok":
                    return parse_ddg_lite_results(html, options.max_results)

            raise SearchRefused(f"DuckDuckGo refused the browser search ({block_status})")

        except Exception as exc:
            log.warning("browser_search_failed", error=str(exc))
            raise
        finally:
            if page is not None:
                self._pool.release(page)
