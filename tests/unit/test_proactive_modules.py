"""Tests for proactive modules."""

from __future__ import annotations

from types import SimpleNamespace

from rune.proactive.engine import ProactiveEngine
from rune.proactive.feedback import FeedbackEntry, FeedbackLearner
from rune.proactive.prediction.behavior_predictor import BehaviorPredictor
from rune.proactive.types import Suggestion

# --- Evaluator ---

def test_feedback_learner():
    """Record feedback and check suppression."""
    learner = FeedbackLearner()

    # Record enough rejected entries of one type to trigger suppression
    for i in range(10):
        entry = FeedbackEntry(
            suggestion_id=f"s{i}",
            suggestion_type="nagging",
            response="dismissed",
        )
        learner.record(entry, suggestion_type="nagging")

    assert learner.should_suppress_type("nagging") is True
    assert learner.should_suppress_type("unknown_type") is False


def test_feedback_learner_record_feedback():
    """record_feedback with full Suggestion + multi-state response."""
    learner = FeedbackLearner()

    suggestion = Suggestion(type="reminder", title="Test", confidence=0.7)
    learner.record_feedback(suggestion, "accepted")
    learner.record_feedback(suggestion, "annoyed")

    stats = learner.get_stats()
    assert stats["total_feedback"] == 2


# --- Behavior predictor ---

def test_behavior_predictor():
    """Record calls, predict next."""
    predictor = BehaviorPredictor()
    sequence = ["file.read", "file.edit", "bash.execute"] * 5
    for tool in sequence:
        predictor.record_tool_call(tool)

    predictions = predictor.predict_next(n=3)
    assert isinstance(predictions, list)
    # With enough history there should be predictions
    assert len(predictions) > 0
    # Each prediction is (tool_name, probability)
    for tool_name, prob in predictions:
        assert isinstance(tool_name, str)
        assert 0.0 <= prob <= 1.0


# --- What the engine suggests ---

async def test_suggestions_are_only_what_was_recorded(monkeypatch):
    """Idle time, a finished task and RUNE's own tool calls no longer turn into canned suggestions;
    the owner's open commitment is quoted."""
    store = SimpleNamespace(get_open_commitments=lambda limit: [{"id": 7, "text": "send the report to Mina by Friday"}])
    monkeypatch.setattr("rune.memory.manager.get_memory_manager", lambda: SimpleNamespace(store=store))
    predictor = BehaviorPredictor()
    for _ in range(10):
        predictor.record_tool_call("bash:pytest")
    monkeypatch.setattr("rune.proactive.prediction.engine._engine", SimpleNamespace(behavior_predictor=predictor))

    suggestions = await ProactiveEngine().evaluate({
        "idle_seconds": 3600, "git_status": " M a.py\n M b.py\n M c.py",
        "last_action": {"status": "completed", "goal": "fix the build"},
        "recent_actions": [{"type": "tool", "success": False}] * 8, "error_count": 8, "repeated_commands": 5,
    })

    assert [(s.title, s.description, s.source) for s in suggestions] == [
        ("Open commitment", "Pending: send the report to Mina by Friday", "commitment_tracking"),
    ]


async def test_no_commitment_means_no_suggestion(monkeypatch):
    store = SimpleNamespace(get_open_commitments=lambda limit: [])
    monkeypatch.setattr("rune.memory.manager.get_memory_manager", lambda: SimpleNamespace(store=store))
    assert await ProactiveEngine().evaluate({"idle_seconds": 3600}) == []
