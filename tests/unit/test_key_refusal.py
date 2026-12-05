"""A refused API key is told to the owner as such, not as a generic error."""

from unittest.mock import AsyncMock

import litellm
import pytest

from rune.agent.loop import NativeAgentLoop
from rune.llm.key_refusal import MESSAGE, KeyRefused, key_refused


def refused() -> litellm.AuthenticationError:
    return litellm.AuthenticationError(
        message="Incorrect API key provided: sk-abc...wxyz", llm_provider="openai", model="gpt-5.4")


def failed() -> litellm.APIError:
    return litellm.APIError(status_code=500, message="server error", llm_provider="openai", model="gpt-5.4")


def test_a_401_anywhere_in_the_chain_is_a_refused_key():
    try:
        raise refused()
    except litellm.AuthenticationError as exc:
        try:
            raise RuntimeError("call failed") from exc
        except RuntimeError as outer:
            assert key_refused(outer)
    assert key_refused(KeyRefused())
    assert not key_refused(failed())


async def test_the_router_s_refused_key_is_raised_and_other_failures_fall_back(monkeypatch):
    from rune.agent import goal_classifier

    monkeypatch.setattr("rune.agent.decision_router.classify_request", AsyncMock(side_effect=refused()))
    with pytest.raises(KeyRefused):
        await goal_classifier.classify_tier2("What's on my calendar?")
    monkeypatch.setattr("rune.agent.decision_router.classify_request", AsyncMock(side_effect=failed()))
    assert not (await goal_classifier.classify_tier2("What's on my calendar?")).available


async def test_a_run_whose_key_is_refused_says_so_and_still_fails(monkeypatch, tmp_path):
    monkeypatch.setattr("rune.agent.decision_router.classify_request", AsyncMock(side_effect=refused()))
    monkeypatch.setenv("RUNE_HOME", str(tmp_path / "home"))
    loop = NativeAgentLoop()
    loop._workspace_root = str(tmp_path)
    said: list[str] = []
    loop.on("text_delta", lambda text: said.append(text))
    trace = await loop.run("What's on my calendar?")
    assert said == [MESSAGE] and loop._last_answer_text == MESSAGE
    assert trace.reason == f"error: {MESSAGE}", "a failed run, without the provider's text (it echoes the key)"
    assert "sk-" not in trace.reason
