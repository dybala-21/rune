"""Holds the tool sequences RUNE has run (BehaviorPredictor), seeded from tool_call_log."""

from __future__ import annotations

from rune.proactive.prediction.behavior_predictor import BehaviorPredictor
from rune.utils.logger import get_logger

log = get_logger(__name__)

_engine: PredictionEngine | None = None


class PredictionEngine:
    """The process-wide BehaviorPredictor."""

    __slots__ = ("_behavior_predictor",)

    def __init__(self, behavior_predictor: BehaviorPredictor | None = None) -> None:
        self._behavior_predictor = behavior_predictor or BehaviorPredictor()

    @property
    def behavior_predictor(self) -> BehaviorPredictor:
        return self._behavior_predictor


def get_prediction_engine() -> PredictionEngine:
    """Get or create the singleton PredictionEngine.

    On first creation, seeds BehaviorPredictor from tool_call_log
    so that cross-session tool patterns are available immediately.
    """
    global _engine
    if _engine is None:
        _engine = PredictionEngine()
        # Seed behavior predictor from persistent tool_call_log
        try:
            from rune.memory.store import get_memory_store
            store = get_memory_store()
            calls = store.get_recent_tool_calls(limit=200)
            from rune.utils.shell_command import command_name
            for c in reversed(calls):  # oldest first
                if not c.get("result_success", True):
                    continue  # Skip failed calls — don't learn failure patterns
                name = c["tool_name"]
                if name == "bash_execute":
                    command = command_name((c.get("params") or {}).get("command", ""))
                    if command:
                        name = f"bash:{command}"
                _engine.behavior_predictor.record_tool_call(name)
            if calls:
                log.info("behavior_predictor_seeded", history=len(calls))
        except Exception as exc:  # seeding failure must never block the engine
            log.debug("behavior_predictor_seed_failed", error=str(exc)[:200])
    return _engine
