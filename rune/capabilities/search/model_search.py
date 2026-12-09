"""Web search through a model provider's own search tool, with a key the user already has.

The small model of that provider runs the search; only the sources the provider returns
(URL, title, cited text, page date) go back to the agent, never the model's own prose, so a
URL cannot be invented on the way.
"""

from __future__ import annotations

import re
from typing import Any

from rune.capabilities.search.provider import (
    SearchOptions,
    SearchProvider,
    SearchRefused,
    SearchResult,
)
from rune.utils.logger import get_logger

log = get_logger(__name__)

# Fee per search in USD, on top of tokens. None: the provider bills it separately at a rate we
# do not know, so the run's cost is reported as incomplete instead of low.
# https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool ($10 / 1k)
# https://developers.openai.com/api/docs/pricing ($10 / 1k calls)
# https://docs.x.ai/developers/pricing ($5 / 1k calls)
# https://ai.google.dev/gemini-api/docs/pricing ($14 / 1k after the monthly free requests)
# https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/web-search (billed as Bing grounding)
SEARCH_FEE_USD: dict[str, float | None] = {
    "gemini": .014, "xai": .005, "openai": .01, "anthropic": .01, "azure": None,
}
# One search answers most questions; a second covers a refined query. A live run made 9 without a cap.
MAX_SEARCHES = 2
_RESPONSES_API = {"openai", "azure", "xai"}
_INSTRUCTIONS = ("Search the web for the request. Prefer official and primary sources. "
                 "Answer in at most five short sentences, citing the sources you used.")


def _get(value: Any, key: str) -> Any:
    return value.get(key) if isinstance(value, dict) else getattr(value, key, None)


def _request_text(options: SearchOptions) -> str:
    parts = [options.query]
    if options.site:
        parts.append(f"Only use pages from {options.site}.")
    if options.freshness:
        parts.append(f"Only use pages published within the last {options.freshness}.")
    return "\n".join(parts)


# Markdown links and Grok's [[1]](url) citations, a structured format; the URL is kept separately.
_MARKDOWN_LINK = re.compile(r"\(?\[\[?[^\]]*\]?\]\([^)]*\)\)?")


def _sentence_at(text: str, index: int) -> str:
    """The line of the answer a citation points into, without markdown links."""
    start = text.rfind("\n", 0, max(0, index)) + 1
    end = text.find("\n", index)
    line = text[start:end if end >= 0 else len(text)]
    line = _MARKDOWN_LINK.sub("", line)
    return line.strip(" -*#")


class _Collected:
    def __init__(self) -> None:
        self.by_url: dict[str, SearchResult] = {}

    def add(self, url: Any, title: Any = None, text: Any = None, age: Any = None) -> None:
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            return
        url = re.sub(r"[?&]utm_source=openai$", "", url)
        if not isinstance(title, str) or title.strip().isdigit():
            title = None  # Grok numbers its citations; a number is not a page title
        found = self.by_url.get(url)
        if found is None:
            found = self.by_url[url] = SearchResult(title=title or url, url=url)
        if title and found.title == url:
            found.title = title
        if isinstance(text, str) and text.strip():
            text = _MARKDOWN_LINK.sub("", text).strip()[:500]
            if found.description is None:
                found.description = text
            elif text not in found.description and len(found.description) < 600:
                found.description += " … " + text
        if isinstance(age, str) and age and not found.age:
            found.age = age

    def results(self, limit: int) -> list[SearchResult]:
        # Cited sources first: they carry the text that supports the answer.
        ranked = sorted(self.by_url.values(), key=lambda r: r.description is None)
        return ranked[:limit]


def anthropic_results(response: Any) -> tuple[list[SearchResult], int]:
    message = response.choices[0].message
    fields = getattr(message, "provider_specific_fields", None) or {}
    collected = _Collected()
    for group in fields.get("citations") or []:
        for citation in group if isinstance(group, list) else [group]:
            collected.add(_get(citation, "url"), _get(citation, "title"), _get(citation, "cited_text"))
    for block in fields.get("web_search_results") or []:
        content = _get(block, "content")
        if not isinstance(content, list):
            error = _get(content, "error_code")
            if error:
                raise SearchRefused(f"Anthropic web search failed: {error}")
            continue
        for item in content:
            collected.add(_get(item, "url"), _get(item, "title"), None, _get(item, "page_age"))
    server = _get(getattr(response, "usage", None), "server_tool_use")
    return list(collected.by_url.values()), int(_get(server, "web_search_requests") or 0)


def responses_results(response: Any) -> tuple[list[SearchResult], int]:
    collected = _Collected()
    searches = 0
    services: list[str] = []
    for item in _get(response, "output") or []:
        kind = _get(item, "type")
        if kind == "web_search_call":
            searches += 1
            for source in _get(_get(item, "action"), "sources") or []:
                if _get(source, "type") == "api":
                    services.append(str(_get(source, "name") or "a data service"))
                collected.add(_get(source, "url"), _get(source, "title"))
        elif kind == "message":
            for part in _get(item, "content") or []:
                text = _get(part, "text") or ""
                for note in _get(part, "annotations") or []:
                    if _get(note, "type") == "url_citation":
                        at = _get(note, "start_index")
                        collected.add(_get(note, "url"), _get(note, "title"),
                                      _sentence_at(text, at) if isinstance(at, int) else None)
    if not collected.by_url and services:
        # OpenAI answers weather from its own service (oai-weather): there is no page to open or cite.
        raise SearchRefused(f"the search answered from {', '.join(services)} with no page to cite")
    return list(collected.by_url.values()), searches


def gemini_results(response: Any) -> tuple[list[SearchResult], int]:
    groups = getattr(response, "vertex_ai_grounding_metadata", None) or \
        (getattr(response, "_hidden_params", None) or {}).get("vertex_ai_grounding_metadata") or []
    collected = _Collected()
    searches = 0
    for meta in groups:
        searches += len(_get(meta, "webSearchQueries") or [])
        chunks = [_get(chunk, "web") or {} for chunk in _get(meta, "groundingChunks") or []]
        texts: dict[int, list[str]] = {}
        for support in _get(meta, "groundingSupports") or []:
            for index in _get(support, "groundingChunkIndices") or []:
                texts.setdefault(index, []).append(_get(_get(support, "segment"), "text") or "")
        for index, web in enumerate(chunks):
            collected.add(_get(web, "uri"), _get(web, "title"), " ".join(texts.get(index, [])) or None)
    return list(collected.by_url.values()), searches


class ModelSearchProvider(SearchProvider):
    """Runs one provider's server-side web search on that provider's small model."""

    def __init__(self, provider: str) -> None:
        self.provider = provider

    @property
    def name(self) -> str:  # noqa: D102
        return f"{self.provider} web search"

    def model(self) -> str:
        from rune.llm.client import get_llm_client
        from rune.types import ModelTier, Provider

        return get_llm_client().resolve_model(ModelTier.FAST, Provider(self.provider))

    async def search(self, options: SearchOptions) -> list[SearchResult]:
        from rune.agent.litellm_adapter import litellm
        from rune.agent.timing import record_tool_fee, timed_completion
        from rune.llm.target import resolve_target

        target = resolve_target(self.model(), self.provider)
        request = _request_text(options)
        if self.provider in _RESPONSES_API:
            params: dict[str, Any] = {
                **target.kwargs(), "_rune_source_model": target.key, "instructions": _INSTRUCTIONS, "input": request,
                "tools": [{"type": "web_search", "search_context_size": "low"}], "max_tool_calls": MAX_SEARCHES,
                "include": ["web_search_call.action.sources"], "max_output_tokens": 2000, "timeout": 60,
            }
            from rune.llm.reasoning import reasoning_control
            if "low" in reasoning_control(target.wire_model).efforts:
                params["reasoning"] = {"effort": "low"}
            response = await timed_completion(litellm.aresponses, params)
            results, searches = responses_results(response)
        else:
            response = await timed_completion(litellm.acompletion, {
                **target.kwargs(), "_rune_source_model": target.key, "max_tokens": 1200, "timeout": 60,
                "messages": [{"role": "system", "content": _INSTRUCTIONS}, {"role": "user", "content": request}],
                "web_search_options": {"search_context_size": "low"},
            })
            results, searches = (anthropic_results if self.provider == "anthropic" else gemini_results)(response)
        fee = SEARCH_FEE_USD.get(self.provider)
        record_tool_fee(target.wire_model, None if fee is None else fee * searches, calls=searches)
        log.info("model_search", provider=self.provider, model=target.key, searches=searches, sources=len(results))
        if searches == 0 and not results:
            # The model answered from memory; that is not a search result.
            raise SearchRefused(f"{self.name} returned no search (the model answered without searching)")
        collected = _Collected()
        for result in results:
            collected.add(result.url, result.title, result.description, result.age)
        return collected.results(options.max_results)
