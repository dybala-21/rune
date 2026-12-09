"""Web search runs on a key the owner already has, and never on a disguised search page.

DuckDuckGo answered RUNE with a bot check (HTTP 202) even behind a Chrome disguise, so most
owners without a Brave key had no search. A model provider's own search tool, or a search API
key, works within the rules; the agent gets the provider's sources, not the model's prose.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from rune.capabilities.search import model_search, selection
from rune.capabilities.search.model_search import (
    ModelSearchProvider,
    anthropic_results,
    gemini_results,
    responses_results,
)
from rune.capabilities.search.provider import SearchOptions, SearchRefused, SearchResult
from rune.capabilities.search.tavily import TavilySearchProvider
from rune.capabilities.web import WebSearchParams, web_search

# Shapes as LiteLLM returned them on a live Anthropic call (2026-12-09) and as the
# Responses API documents them.
ANTHROPIC = SimpleNamespace(
    choices=[SimpleNamespace(message=SimpleNamespace(provider_specific_fields={
        "citations": [[{"type": "web_search_result_location", "url": "https://www.letskorail.com/fare",
                        "title": "운임 안내", "cited_text": "서울~부산 일반실 59,800원"}]],
        "web_search_results": [{"type": "web_search_tool_result", "content": [
            {"type": "web_search_result", "url": "https://en.wikipedia.org/wiki/KTX", "title": "KTX",
             "page_age": "November 2, 2026"},
            {"type": "web_search_result", "url": "https://www.letskorail.com/fare", "title": "운임 안내"},
        ]}],
    }))],
    usage=SimpleNamespace(server_tool_use=SimpleNamespace(web_search_requests=1)),
)
ANSWER = "서울→부산 일반실은 59,800원입니다. ([letskorail.com](https://www.letskorail.com/fare?utm_source=openai))\n다른 줄"
RESPONSES = SimpleNamespace(output=[
    SimpleNamespace(type="web_search_call", action=SimpleNamespace(sources=[
        SimpleNamespace(type="url", url="https://www.letskorail.com/fare?utm_source=openai"),
        SimpleNamespace(type="url", url="https://news.example.kr/ktx"),
    ])),
    SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text=ANSWER, annotations=[
        SimpleNamespace(type="url_citation", url="https://www.letskorail.com/fare?utm_source=openai",
                        title="운임", start_index=ANSWER.index("(["), end_index=ANSWER.index("\n")),
    ])]),
])


def test_anthropic_sources_come_from_the_search_result_not_the_prose():
    results, searches = anthropic_results(ANTHROPIC)
    by_url = {r.url: r for r in results}
    assert searches == 1 and set(by_url) == {"https://www.letskorail.com/fare", "https://en.wikipedia.org/wiki/KTX"}
    assert by_url["https://www.letskorail.com/fare"].description == "서울~부산 일반실 59,800원"
    assert by_url["https://en.wikipedia.org/wiki/KTX"].age == "November 2, 2026"


def test_responses_sources_keep_the_cited_sentence_and_drop_tracking():
    results, searches = responses_results(RESPONSES)
    by_url = {r.url: r for r in results}
    assert searches == 1 and set(by_url) == {"https://www.letskorail.com/fare", "https://news.example.kr/ktx"}
    assert by_url["https://www.letskorail.com/fare"].description == "서울→부산 일반실은 59,800원입니다."


def test_gemini_grounding_chunks_become_sources():
    response = SimpleNamespace(vertex_ai_grounding_metadata=[{
        "webSearchQueries": ["ktx 요금"],
        "groundingChunks": [{"web": {"uri": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/a",
                                     "title": "letskorail.com"}}],
        "groundingSupports": [{"segment": {"text": "일반실 59,800원"}, "groundingChunkIndices": [0]}],
    }])
    results, searches = gemini_results(response)
    assert searches == 1 and results[0].title == "letskorail.com" and results[0].description == "일반실 59,800원"


async def test_a_model_search_is_capped_billed_and_refuses_an_answer_from_memory(monkeypatch):
    calls, fees = [], []

    async def respond(**params):
        calls.append(params)
        return RESPONSES

    monkeypatch.setattr("rune.agent.litellm_adapter.litellm.aresponses", respond)
    monkeypatch.setattr(ModelSearchProvider, "model", lambda self: "gpt-5.4-mini")
    monkeypatch.setattr("rune.agent.timing.record_tool_fee", lambda model, usd, calls: fees.append((usd, calls)))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    results = await ModelSearchProvider("openai").search(SearchOptions(query="KTX 요금", max_results=5))
    assert results[0].url == "https://www.letskorail.com/fare"  # the cited source first
    assert calls[0]["max_tool_calls"] == model_search.MAX_SEARCHES
    assert calls[0]["tools"][0]["type"] == "web_search" and "_rune_source_model" not in calls[0]
    assert fees == [(0.01, 1)]

    async def from_memory(**params):
        return SimpleNamespace(output=[SimpleNamespace(type="message", content=[
            SimpleNamespace(type="output_text", text="59,800원", annotations=[])])])

    monkeypatch.setattr("rune.agent.litellm_adapter.litellm.aresponses", from_memory)
    with pytest.raises(SearchRefused, match="without searching"):
        await ModelSearchProvider("openai").search(SearchOptions(query="KTX 요금"))


async def test_tavily_sends_the_documented_request(monkeypatch):
    seen = []

    def respond(request):
        seen.append(request)
        return httpx.Response(200, json={"results": [{"title": "운임", "url": "https://www.letskorail.com/fare",
                                                      "content": "59,800원", "published_date": "2026-11-02"}]})

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(respond), **kw))
    results = await TavilySearchProvider("tvly-test").search(
        SearchOptions(query="KTX 요금", max_results=30, freshness="week", site="letskorail.com"))
    body = __import__("json").loads(seen[0].content)
    assert seen[0].headers["Authorization"] == "Bearer tvly-test"
    assert body["max_results"] == 20 and body["time_range"] == "week" and body["include_domains"] == ["letskorail.com"]
    assert results == [SearchResult("운임", "https://www.letskorail.com/fare", "59,800원", "2026-11-02")]


def _setup(monkeypatch, *, keys=(), models=(), active="openai", provider="auto", cloud_for_local="ask"):
    from rune.config import get_config

    for name in ("TAVILY_API_KEY", "BRAVE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    for name in keys:
        monkeypatch.setenv(name, "key")
    monkeypatch.setattr(selection, "_has_model_search", lambda p: p in models)
    monkeypatch.setattr(selection, "active_provider", lambda: active)
    monkeypatch.setattr(get_config().search, "provider", provider)
    monkeypatch.setattr(get_config().search, "cloud_for_local", cloud_for_local)


def _names(plan):
    return [p.name for p in plan.providers]


def test_auto_uses_an_added_search_key_then_the_model_in_use_then_the_cheapest(monkeypatch):
    _setup(monkeypatch, keys=["TAVILY_API_KEY"], models={"anthropic", "openai", "xai"}, active="anthropic")
    assert _names(selection.plan_search()) == ["tavily", "anthropic web search", "xai web search", "openai web search"]
    _setup(monkeypatch, models={"openai"})
    assert _names(selection.plan_search()) == ["openai web search"]


def test_with_nothing_set_up_the_owner_is_told_what_to_add(monkeypatch):
    _setup(monkeypatch)
    plan = selection.plan_search()
    assert not plan.providers and "TAVILY_API_KEY" in plan.unavailable and "no card" in plan.unavailable
    _setup(monkeypatch, models={"openai"}, provider="brave")
    assert "BRAVE_API_KEY is not set" in selection.plan_search().unavailable
    _setup(monkeypatch, models={"openai"}, provider="off")
    assert "turned off" in selection.plan_search().unavailable


def test_a_local_model_asks_before_a_cloud_model_sees_the_query(monkeypatch):
    _setup(monkeypatch, models={"openai"}, active="ollama")
    plan = selection.plan_search()
    assert _names(plan) == ["openai web search"] and "runs locally" in plan.consent
    _setup(monkeypatch, keys=["TAVILY_API_KEY"], models={"openai"}, active="ollama")
    plan = selection.plan_search()
    assert _names(plan) == ["tavily"] and not plan.consent  # the key they added needs no question
    _setup(monkeypatch, models={"openai"}, active="ollama", cloud_for_local="off")
    assert "off for local models" in selection.plan_search().unavailable
    _setup(monkeypatch, models={"openai"}, active="ollama", cloud_for_local="allow")
    assert not selection.plan_search().consent


async def test_web_search_asks_for_approval_then_remembers_it(monkeypatch):
    from rune.safety.approval_context import approval_granted

    _setup(monkeypatch, models={"openai"}, active="ollama")
    found = [SearchResult("운임", "https://www.letskorail.com/fare", "59,800원")]
    monkeypatch.setattr(ModelSearchProvider, "search", AsyncMock(return_value=found))
    asked = await web_search(WebSearchParams(query="KTX 요금"))
    assert not asked.success and asked.metadata["requires_approval"]
    ModelSearchProvider.search.assert_not_called()
    with approval_granted("web_search", {"query": "KTX 요금"}):
        assert (await web_search(WebSearchParams(query="KTX 요금"))).success
    assert (await web_search(WebSearchParams(query="KTX 요금 2026"))).success  # no second question


async def test_searches_stop_at_the_daily_limit_and_repeats_are_free(monkeypatch, tmp_path):
    from rune.config import get_config

    monkeypatch.setenv("RUNE_HOME", str(tmp_path))
    monkeypatch.setattr("rune.utils.paths.rune_home", lambda: tmp_path)
    provider = SimpleNamespace(name="tavily", search=AsyncMock(return_value=[SearchResult("a", "https://a.example")]))
    monkeypatch.setattr("rune.capabilities.web.get_search_provider", lambda: provider)
    monkeypatch.setattr(get_config().search, "daily_limit", 2)
    assert (await web_search(WebSearchParams(query="one"))).success
    assert (await web_search(WebSearchParams(query="one"))).success
    assert provider.search.await_count == 1 and selection.searches_today() == 1
    assert (await web_search(WebSearchParams(query="two"))).success
    stopped = await web_search(WebSearchParams(query="three"))
    assert not stopped.success and "limit of 2 searches" in stopped.error
    assert provider.search.await_count == 2


async def test_a_failing_service_is_named_once_the_next_one_answers(monkeypatch):
    from rune.capabilities.web import _AutoSearchProvider

    broken = SimpleNamespace(name="azure web search", search=AsyncMock(side_effect=RuntimeError("web search not enabled")))
    working = SimpleNamespace(name="openai web search",
                              search=AsyncMock(return_value=[SearchResult("a", "https://a.example")]))
    monkeypatch.setattr("rune.capabilities.web.get_search_provider", lambda: _AutoSearchProvider([broken, working]))
    result = await web_search(WebSearchParams(query="weather"))
    assert result.success and "azure web search: web search not enabled" in result.output


def test_vertex_credentials_count_as_gemini_search(monkeypatch):
    monkeypatch.setattr("rune.llm.models._has_provider_key", lambda provider: False)
    monkeypatch.setattr("rune.llm.target.vertex_active", lambda: True)
    monkeypatch.setattr("rune.llm.gateway.gateway_active", lambda: False)
    assert selection._has_model_search("gemini")
    monkeypatch.setattr("rune.llm.gateway.gateway_active", lambda: True)
    assert not selection._has_model_search("gemini")  # the gateway does not route Vertex


def test_an_answer_from_a_data_service_with_no_page_is_not_a_source():
    # Live 2026-12-09: "광주 날씨" came back from OpenAI's oai-weather with no URL to open or cite.
    response = SimpleNamespace(output=[
        SimpleNamespace(type="web_search_call", action=SimpleNamespace(sources=[SimpleNamespace(type="api", name="oai-weather")])),
        SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text="10°C", annotations=[])]),
    ])
    with pytest.raises(SearchRefused, match="oai-weather"):
        responses_results(response)


async def test_brave_free_plan_gets_one_request_a_second(monkeypatch):
    from rune.capabilities.search.brave import BraveSearchProvider

    sent, statuses = [], [429, 200, 200, 200]
    clock = {"now": 100.0}

    def respond(request):
        sent.append(clock["now"])
        status = statuses.pop(0)
        return httpx.Response(status, json={"web": {"results": [{"title": "a", "url": "https://a.example"}]}}
                              if status == 200 else {"error": {"status": 429}})

    async def sleep(seconds):
        clock["now"] += seconds

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(respond), **kw))
    monkeypatch.setattr("rune.capabilities.search.brave.asyncio.sleep", sleep)
    monkeypatch.setattr("rune.capabilities.search.brave._last_sent", 0.0)
    loop = __import__("asyncio").get_running_loop()
    monkeypatch.setattr(loop, "time", lambda: clock["now"])
    found = await __import__("asyncio").gather(*(BraveSearchProvider("k").search(SearchOptions(query=q)) for q in "ab"))
    assert all(found) and len(sent) == 3  # the 429 was retried, not passed to a paid fallback
    assert all(b - a >= 1.049 for a, b in zip(sent, sent[1:], strict=False))


async def test_a_failing_service_is_retried_after_a_minute(monkeypatch):
    from rune.capabilities import web

    now = {"t": 1000.0}
    monkeypatch.setattr(web.time, "monotonic", lambda: now["t"])
    flaky = SimpleNamespace(name="brave", search=AsyncMock(side_effect=RuntimeError("429")))
    paid = SimpleNamespace(name="openai web search", search=AsyncMock(return_value=[SearchResult("a", "https://a.example")]))
    for _ in range(3):
        await web._AutoSearchProvider([flaky, paid]).search(SearchOptions(query="q"))
    await web._AutoSearchProvider([flaky, paid]).search(SearchOptions(query="q"))
    assert flaky.search.await_count == 3  # skipped while it keeps failing
    now["t"] += 61
    flaky.search = AsyncMock(return_value=[SearchResult("b", "https://b.example")])
    assert (await web._AutoSearchProvider([flaky, paid]).search(SearchOptions(query="q")))[0].url == "https://b.example"


async def test_the_same_search_at_once_is_paid_once(monkeypatch, tmp_path):
    import asyncio

    monkeypatch.setattr("rune.utils.paths.rune_home", lambda: tmp_path)
    gate = asyncio.Event()

    async def slow(options):
        await gate.wait()
        return [SearchResult("a", "https://a.example")]

    provider = SimpleNamespace(name="brave", search=AsyncMock(side_effect=slow))
    monkeypatch.setattr("rune.capabilities.web.get_search_provider", lambda: provider)
    calls = [asyncio.ensure_future(web_search(WebSearchParams(query="코엑스 주차"))) for _ in range(5)]
    await asyncio.sleep(0)
    gate.set()
    assert all(r.success for r in await asyncio.gather(*calls))
    assert provider.search.await_count == 1 and selection.searches_today() == 1


async def test_without_an_approval_channel_the_reason_is_the_search_one(monkeypatch):
    from rune.agent.tool_adapter import ToolAdapterOptions, _build_typed_tool
    from rune.capabilities.registry import CapabilityRegistry
    from rune.capabilities.web import register_web_capabilities

    _setup(monkeypatch, models={"openai"}, active="ollama")
    registry = CapabilityRegistry()
    register_web_capabilities(registry)
    tool = _build_typed_tool(cap_def=registry.get("web_search"), reg=registry, cache=None, stall=None,
                             opts=ToolAdapterOptions(approval_callback=None, on_tool_end=AsyncMock()))
    out = str(await tool.function(query="광주 날씨"))
    assert "runs locally" in out and "no approval channel" in out and "allowedExecutables" not in out
