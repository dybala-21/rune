"""Web search backends: search API keys and model providers' own search tools."""

from rune.capabilities.search.brave import BraveSearchProvider
from rune.capabilities.search.model_search import ModelSearchProvider
from rune.capabilities.search.provider import (
    SearchOptions,
    SearchProvider,
    SearchRefused,
    SearchResult,
)
from rune.capabilities.search.tavily import TavilySearchProvider

__all__ = [
    "BraveSearchProvider",
    "ModelSearchProvider",
    "SearchOptions",
    "SearchProvider",
    "SearchRefused",
    "SearchResult",
    "TavilySearchProvider",
]
