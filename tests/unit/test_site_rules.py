"""RUNE's own fetch and browser stay off search engines' result pages and terms-denied sites.

Live run 2026-12-09: a company phone number had no search result, so the agent opened
google.com/search (Google's bot check) and search.naver.com, and cited the Naver page.
"""

import httpx
import pytest

from rune.capabilities.browser.core import _validate_browser_url
from rune.capabilities.web import WebFetchParams, web_fetch
from rune.safety.site_rules import closed


@pytest.mark.parametrize("url", [
    "https://www.google.com/search?q=x", "https://www.google.co.kr/search?q=x", "https://google.de/search",
    "https://www.bing.com/search?q=x", "https://search.brave.com/search?q=x", "https://www.mojeek.com/search?q=x",
    "https://www.ecosia.org/search?q=x", "https://search.yahoo.com/search?p=x", "https://duckduckgo.com/html/?q=x",
    "https://search.naver.com/search.naver?query=x", "https://m.blog.naver.com/a/1", "https://www.musinsa.com/",
    "https://SEARCH.NAVER.COM./search.naver",
])
def test_closed_pages(url):
    assert closed(url)


@pytest.mark.parametrize("url", [
    "https://www.google.com/maps/place/x", "https://developers.google.com/search/docs", "https://ko.wikipedia.org/wiki/x",
    "https://www.coex.co.kr/event/full-schedules/", "https://notgoogle.com/search", "https://navercorp.example/",
    "https://www.bing.com/maps", "https://researchgoogle.com/search", "not a url",
])
def test_open_pages(url):
    assert closed(url) is None


def test_the_browser_refuses_before_navigating():
    assert "robots.txt" in _validate_browser_url("https://www.google.com/search?q=rune")
    assert "terms forbid" in _validate_browser_url("https://search.naver.com/search.naver?query=rune")
    assert _validate_browser_url("https://www.coex.co.kr/") is None


async def test_fetch_refuses_the_page_and_a_redirect_into_one(monkeypatch):
    seen = []

    def respond(request):
        seen.append(str(request.url))
        return httpx.Response(302, headers={"location": "https://www.google.com/search?q=x"})

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(respond), **kw))
    direct = await web_fetch(WebFetchParams(url="https://search.naver.com/search.naver?query=x"))
    assert not direct.success and "terms forbid" in direct.error and not seen
    redirected = await web_fetch(WebFetchParams(url="https://short.example/x"))
    assert not redirected.success and "closed page" in redirected.error
    assert seen == ["https://short.example/x"]  # the closed page itself was never requested


def test_the_browser_block_list_covers_the_same_sites():
    from fnmatch import fnmatchcase

    from rune.safety.site_rules import blocked_url_patterns

    patterns = blocked_url_patterns()

    def blocked(url):
        return any(fnmatchcase(url, p) for p in patterns)

    assert blocked("https://search.naver.com/search.naver?query=x") and blocked("https://www.musinsa.com/")
    assert blocked("https://www.google.co.kr/search?q=x") and blocked("https://www.bing.com/search?q=x")
    assert not blocked("https://www.coex.co.kr/") and not blocked("https://ko.wikipedia.org/wiki/x")
