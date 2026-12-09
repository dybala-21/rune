"""Pages RUNE's own fetch and browser do not open, and the rule that closes each.

Two kinds. Sites whose terms forbid automated access, listed with the terms' own words in
rune.watch.denied. And search engines' result pages: their robots.txt disallows them to every
program (read 2026-12-06 for each host below). Web search goes through web_search, a search API
or a model provider's own search tool, never through a search engine's pages. A live run showed
why both are needed: with no search result, the agent opened google.com/search (and met Google's
bot check) and search.naver.com, and cited the Naver page.
"""

from __future__ import annotations

import re
from urllib.parse import urlsplit

# Host (and every host under it) -> path prefixes its robots.txt disallows for all user agents.
_SEARCH_PAGES: dict[str, tuple[str, ...]] = {
    "bing.com": ("/search",),
    "search.brave.com": ("/search",),
    "mojeek.com": ("/search",),
    "ecosia.org": ("/search",),
    "search.yahoo.com": ("/search",),
    "duckduckgo.com": ("/html", "/lite"),
}
# google.com and its country domains (google.co.kr, google.com.au, google.de, ...): hostnames are
# a structured format, so a pattern is the right tool here.
# Only the search host itself: developers.google.com and other subdomains have robots.txt of their own.
_GOOGLE = re.compile(r"^(www\.)?google\.(com|co\.[a-z]{2}|com\.[a-z]{2}|[a-z]{2})$")


def _under(host: str, site: str) -> bool:
    return host == site or host.endswith("." + site)


def closed(url: str) -> str | None:
    """Why RUNE must not open ``url``, or None when no rule here closes it."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    host = (parts.hostname or "").rstrip(".").lower()
    if not host:
        return None
    from rune.watch.denied import DENIED

    for site, rule in DENIED.items():
        if _under(host, site):
            return (f"{site}'s terms forbid automated access ({rule.where}, read {rule.read}). "
                    "RUNE does not open it, by fetch or by browser")
    path = parts.path or "/"
    prefixes = ("/search",) if _GOOGLE.search(host) else next(
        (paths for site, paths in _SEARCH_PAGES.items() if _under(host, site)), ())
    if any(path.startswith(p) for p in prefixes):  # robots.txt Disallow is a path prefix
        return (f"{host}{path} is a search engine's result page, which its robots.txt closes to programs. "
                "Use web_search instead")
    return None


def blocked_url_patterns() -> list[str]:
    """The same pages as Chromium URL patterns (``*`` matches anything), for Network.setBlockedURLs."""
    from rune.watch.denied import DENIED

    patterns = [pattern for site in DENIED for pattern in (f"*://{site}/*", f"*://*.{site}/*")]
    for site, paths in _SEARCH_PAGES.items():
        patterns += [f"*://{host}{path}*" for host in (site, f"*.{site}") for path in paths]
    patterns += ["*://google.*/search*", "*://www.google.*/search*"]
    return patterns
