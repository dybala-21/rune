"""Follow-up replies are routed with the turns before them."""

from rune.agent.loop import NativeAgentLoop
from rune.daemon.owner_thread import SOURCE


class Stop(Exception):
    pass


async def test_the_router_sees_the_request_before_an_interjection_and_not_rune_s_own_alert(monkeypatch, tmp_path):
    asked: dict = {}

    async def classify(goal, **kwargs):
        asked.update(goal=goal, **kwargs)
        raise Stop

    monkeypatch.setattr("rune.agent.loop.classify_goal", classify)
    monkeypatch.setenv("RUNE_HOME", str(tmp_path / "home"))
    history = [
        {"role": "assistant", "content": "Price watch: a price you asked me to watch went down.", "goal_type": SOURCE},
        {"role": "user", "content": "Find a top hotel in Fukuoka on a booking site"},
        {"role": "assistant", "content": "Which dates, and for how many?", "goal_type": "web"},
        {"role": "user", "content": "ugh"},
        {"role": "assistant", "content": "Sorry. Dates and guests?", "goal_type": "chat"},
    ]
    loop = NativeAgentLoop()
    loop._workspace_root = str(tmp_path)
    await loop.run("Dec 25 to Jan 1, two people", message_history=history)
    assert asked["goal"] == "Dec 25 to Jan 1, two people"
    assert asked["previous_goal"] == "ugh"
    assert [turn["text"] for turn in asked["recent_turns"]] == [message["content"] for message in history]

    # A proactive alert alone does not count as a previous request.
    asked.clear()
    await NativeAgentLoop().run("Thanks", message_history=history[:1])
    assert asked["previous_goal_type"] == ""
