"""Shared test fixtures for RUNE."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest


def pytest_addoption(parser):
    group = parser.getgroup("live models")
    group.addoption("--run-live", action="store_true", help="Allow E2E tests to call paid model APIs")
    group.addoption("--live-provider", help="Provider for this E2E run")
    group.addoption("--live-model", help="Model ID for this E2E run")
    group.addoption("--live-report-dir", help="Directory for workflow results")
    group.addoption("--decision-backend", choices=("connected", "jev", "microsoft", "paired"),
                    help="Override task routing; paired compares connected and Jev in alternating order")
    group.addoption("--live-repeat", type=int, default=1, help="Independent trials per live scenario (1-10)")
    group.addoption("--nol-request", choices=("short", "guided"), default="short",
                    help="NOL request wording: a short user request or the original detailed tool/schema instructions")
    group.addoption("--nol-budget", choices=("standard", "extended"), default="standard",
                    help="NOL comparison budget: standard ($5/1.5M tokens) or extended ($8/2.5M); reported separately")
    group.addoption("--nol-browser", choices=("managed", "visible"), default="managed",
                    help="NOL live trial: a managed headless or a new visible browser (no personal profile)")
    group.addoption("--nol-destination", choices=("seoul", "sapporo"), default="seoul",
                    help="Separate domestic Seoul and overseas Sapporo comparison scenarios")


@pytest.fixture
def tmp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


@pytest.fixture
def mock_home(tmp_dir, monkeypatch):
    """Override HOME to a temp directory."""
    monkeypatch.setenv("HOME", str(tmp_dir))
    return tmp_dir


@pytest.fixture(autouse=True)
def no_watch_browser(monkeypatch):
    """The watch starts no browser in a test that did not ask for one."""
    monkeypatch.setenv("RUNE_WATCH_BROWSER", "0")


@pytest.fixture(autouse=True)
def reset_singletons():
    """Reset module-level singletons between tests."""
    yield
    # Reset config
    from rune.config.loader import reset_config
    reset_config()
    # Web search keeps recent results, failure counts and a consent grant per process
    import rune.capabilities.search.selection as search_selection
    import rune.capabilities.web as web_mod
    web_mod._recent_searches.clear()
    web_mod._failure_counts.clear()
    web_mod._failing_since.clear()
    web_mod._searching.clear()
    web_mod._search_provider = None
    search_selection._consented = False
    # Reset prediction engine (prevents real tool_call_log data from leaking into tests)
    import rune.proactive.prediction.engine as pe_mod
    pe_mod._engine = None
    # Reset proactive engine
    import rune.proactive.engine as pro_mod
    pro_mod._engine = None
    # Reset memory store (prevents real DB data from seeding into prediction engine)
    import rune.memory.store as store_mod
    store_mod._store = None
    # Reset skill registry
    import rune.skills.registry as skill_mod
    skill_mod._registry = None
