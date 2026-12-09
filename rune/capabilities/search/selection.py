"""Which search backend a request uses, decided when the search runs.

Keys and the selected model change while the engine runs, so the plan is rebuilt per search.
Order in auto mode: a search API key the user added (they asked for it), the search of the
model provider already in use (no new recipient of the question), then other model keys with
search, cheapest per search first. Nothing here scrapes a search engine's pages.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from rune.capabilities.search.model_search import SEARCH_FEE_USD, ModelSearchProvider
from rune.capabilities.search.provider import SearchProvider
from rune.utils.logger import get_logger

log = get_logger(__name__)

MODEL_SEARCH = tuple(sorted(SEARCH_FEE_USD, key=lambda p: (SEARCH_FEE_USD[p] is None, SEARCH_FEE_USD[p] or 0)))
_LOCAL = {"ollama", "openai_compatible"}
NO_BACKEND = ("No web search is set up. Add a free Tavily key (TAVILY_API_KEY, no card needed: "
              "https://app.tavily.com), a BRAVE_API_KEY, or a model key with web search "
              "(OpenAI, Anthropic, Gemini, Grok or Azure OpenAI).")
_consented = False  # the owner allowed cloud search for a local model, until the engine restarts


@dataclass(slots=True)
class SearchPlan:
    providers: list[SearchProvider] = field(default_factory=list)
    consent: str = ""  # why the owner must approve before the first provider may run
    unavailable: str = ""  # why there is nothing to run


def _env(name: str) -> str:
    from rune.llm.context import model_environment

    return model_environment(name).strip()


def _keyed() -> dict[str, SearchProvider]:
    found: dict[str, SearchProvider] = {}
    if key := _env("TAVILY_API_KEY"):
        from rune.capabilities.search.tavily import TavilySearchProvider
        found["tavily"] = TavilySearchProvider(key)
    if key := _env("BRAVE_API_KEY"):
        from rune.capabilities.search.brave import BraveSearchProvider
        found["brave"] = BraveSearchProvider(key)
    return found


def _has_model_search(provider: str) -> bool:
    from rune.llm.models import _has_provider_key

    if provider == "azure":
        from rune.llm.azure import endpoint
        return _has_provider_key("azure") and bool(endpoint())
    if provider == "gemini":
        from rune.llm.gateway import gateway_active
        from rune.llm.target import vertex_active
        # Vertex service-account credentials serve Gemini without an API key (resolve_target).
        return _has_provider_key("gemini") or (not gateway_active() and vertex_active())
    return _has_provider_key(provider)


def active_provider() -> str:
    from rune.llm.context import llm_settings

    settings = llm_settings()
    return str(settings.active_provider if settings.active_provider and settings.active_model
               else settings.default_provider)


def plan_search() -> SearchPlan:
    from rune.config import get_config

    config = get_config().search
    choice = (config.provider or "auto").strip().lower()
    keyed = _keyed()
    if choice == "off":
        return SearchPlan(unavailable="Web search is turned off in settings (search.provider: off).")
    if choice in keyed:
        return SearchPlan([keyed[choice]])
    if choice in ("tavily", "brave"):
        return SearchPlan(unavailable=f"search.provider is {choice}, but {choice.upper()}_API_KEY is not set.")
    active = active_provider()
    if choice in MODEL_SEARCH:
        models = [choice] if _has_model_search(choice) else []
        if not models:
            return SearchPlan(unavailable=f"search.provider is {choice}, but no {choice} key is set.")
    else:
        if choice != "auto":
            log.warning("search_provider_unknown", provider=choice)
        models = [p for p in ((active,) if active in MODEL_SEARCH else ()) + MODEL_SEARCH
                  if _has_model_search(p)]
        models = list(dict.fromkeys(models))
    providers: list[SearchProvider] = [] if choice in MODEL_SEARCH else list(keyed.values())
    consent = ""
    if models and active in _LOCAL and not _consented and config.cloud_for_local != "allow":
        if config.cloud_for_local == "off" or providers:
            models = []  # keep a local-model user's questions off cloud models when a search key works
        else:
            fee = SEARCH_FEE_USD.get(models[0])
            cost = f" (about ${fee:.3f} per search plus tokens)" if fee else ""
            consent = (f"Your model runs locally. Web search would send this query to {models[0]}{cost}. "
                       "Approve to allow cloud search until the engine restarts; set search.cloudForLocal "
                       "to allow or off to stop asking.")
    providers += [ModelSearchProvider(p) for p in models]
    if not providers:
        return SearchPlan(unavailable=NO_BACKEND if config.cloud_for_local != "off" or active not in _LOCAL
                          else NO_BACKEND + " Cloud search is off for local models (search.cloudForLocal: off).")
    return SearchPlan(providers, consent=consent)


def grant_cloud_consent() -> None:
    global _consented
    _consented = True


# Daily count of searches run, so a loop cannot run up a provider bill.

def _ledger_path() -> Path:
    from rune.utils.paths import rune_home

    return rune_home() / "search_usage.json"


def searches_today() -> int:
    try:
        data = json.loads(_ledger_path().read_text())
    except FileNotFoundError:
        return 0
    except (OSError, ValueError) as exc:
        log.warning("search_ledger_unreadable", error=str(exc))
        return 0
    return int(data.get("count", 0)) if data.get("day") == time.strftime("%Y-%m-%d") else 0


def count_search() -> None:
    path = _ledger_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"day": time.strftime("%Y-%m-%d"), "count": searches_today() + 1}))
    except OSError as exc:
        log.warning("search_ledger_write_failed", error=str(exc))
