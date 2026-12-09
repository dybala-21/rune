"""Code asked for in the reply is answered in the reply.

A request like "write a binary search in Python and compare it in a table" was routed as
code_modify, which requires a written file and a passing check. With no project to work in, a
live run searched for files, wrote one, ran tests and used up its budget without answering.
"""

from rune.agent.completion_gate import REQUIREMENT_IDS
from rune.agent.goal_classifier import ClassificationResult
from rune.agent.intent_engine import resolve_intent_contract
from rune.agent.loop import _BUDGET_BY_INTENT, _MAX_OUTPUT_TOKENS_BY_INTENT
from rune.agent.tool_catalog import deferred_for_task


def _shown_in_reply() -> ClassificationResult:
    return ClassificationResult(goal_type="chat", confidence=0.95, tier=2, intent_categories=frozenset())


def _project_change() -> ClassificationResult:
    return ClassificationResult(goal_type="code_modify", confidence=0.95, tier=2, requires_code=True,
                                requires_execution=True, output_expectation="file",
                                intent_categories=frozenset({"coding"}))


def test_code_shown_in_the_reply_needs_no_file_or_test_run():
    contract = resolve_intent_contract(_shown_in_reply(), 0.95)
    assert contract.output_expectation == "text"
    assert not contract.requires_code_verification and not contract.requires_code_write_artifact
    assert not contract.coding


def test_a_project_change_still_needs_a_file_and_a_check():
    contract = resolve_intent_contract(_project_change(), 0.95)
    assert contract.output_expectation == "file" and contract.coding
    assert contract.requires_code_verification and contract.requires_code_write_artifact
    assert "FILE_ARTIFACT" in REQUIREMENT_IDS


def test_repository_tools_wait_until_a_reply_needs_them():
    names = ["code_search", "project_map", "file_delete", "file_read", "web_search"]
    deferred = deferred_for_task(names, _shown_in_reply())
    assert {"code_search", "project_map", "file_delete"} <= deferred
    assert "code_search" not in deferred_for_task(names, _project_change())


def test_a_chat_answer_fits_a_fast_attempt_a_full_answer_and_a_continuation():
    # Measured on a live run (2026-12-06): fast-lane attempt 11.6K tokens, primary request 18.9K input.
    fast_attempt, request_input = 11_600, 18_900
    answer = request_input + _MAX_OUTPUT_TOKENS_BY_INTENT["chat"]
    continuation = request_input + _MAX_OUTPUT_TOKENS_BY_INTENT["chat"] + _MAX_OUTPUT_TOKENS_BY_INTENT["chat"]
    assert _MAX_OUTPUT_TOKENS_BY_INTENT["chat"] >= 25_000
    assert fast_attempt + answer + continuation <= _BUDGET_BY_INTENT["chat"]
