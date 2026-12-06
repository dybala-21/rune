"""Stream model responses and tool calls through LiteLLM."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from rune.agent.attachments import content_text

if TYPE_CHECKING:
    from rune.agent.provenance import ArtifactRoleHints
    from rune.agent.role_decisions import RoleDecisions

_litellm_mod: Any = None


def _litellm() -> Any:
    """Import litellm on first use, not on import of this module.

    It costs 1.17s to load — it pulls in its proxy types, every provider
    handler and several cloud integrations — and importing this module is on
    the path of every CLI invocation. Measured on "say ok": 4.54s total, of
    which 0.81s was the actual model call and 1.32s was importing this
    module's dependencies. Nothing here needs litellm until a request is
    about to go out.
    """
    global _litellm_mod
    if _litellm_mod is None:
        import litellm as _ll

        # Suppress cost-calculation warnings for models not in LiteLLM's
        # price DB (e.g., local ollama models routed via openai/ prefix).
        _ll.suppress_debug_info = True
        # Let LiteLLM omit unsupported parameters so parameter errors do not trigger failover.
        _ll.drop_params = True
        from rune.llm.usage import (
            preserve_responses_cache_usage,
            preserve_responses_terminal_events,
        )

        preserve_responses_cache_usage()
        preserve_responses_terminal_events()
        _litellm_mod = _ll
    return _litellm_mod


def __getattr__(name: str) -> Any:
    """Resolve ``litellm_adapter.litellm`` on demand.

    The module attribute is what callers and tests reach for, so keeping the
    name working means the laziness costs nothing at the seam: touching it
    performs the import, and everything that patches it still patches the one
    module object this file goes on to use.
    """
    if name == "litellm":
        return _litellm()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


from rune.agent.message_utils import validate_tool_pairs
from rune.agent.model_traits import (
    traits,
)
from rune.agent.obs_cap import mask_stale_tool_messages
from rune.agent.run_control import controlled_tool, current_control
from rune.agent.tool_output import ReadToolResult, RejectedToolResult, ToolOutput, tool_content
from rune.capabilities.output_prefixes import BLOCKED_PREFIX, looks_like_failure_output
from rune.utils.env import env_flag as _env_flag
from rune.utils.env import env_int as _env_int
from rune.utils.logger import get_logger

log = get_logger(__name__)

_MAX_TOOL_CALLS_PER_RESPONSE = 32

# Positive values cap writes and commands per response.
_BENCH_MAX_WRITE_EXEC_PER_TURN_ENV = "RUNE_BENCH_MAX_WRITE_EXEC_PER_TURN"
_WRITE_EXEC_TOOLS = frozenset({
    "bash_execute",
    "file_delete",
    "file_edit",
    "file_write",
})

# Nudge stalled exploration before forcing an edit near the round limit.
_EDIT_TOOLS: frozenset[str] = frozenset({"file_write", "file_edit", "file_delete"})
# Limit directory names in bulk-change logs.
_REOBS_LOG_DIRS = 4
_EXPLORE_BUDGET_ENV = "RUNE_EXPLORE_BUDGET"  # rounds; 0 disables
_EXPLORE_FORCE_EDIT_ENV = "RUNE_EXPLORE_FORCE_EDIT"  # "0" disables the forced call

# Leave time for diagnosis: nudge by cap-6, force edits only at cap-3.

_EXPLORE_NUDGE = (
    "You have spent several tool rounds exploring without editing any file. "
    "Converge now: finish tracing the ONE code path that produces the "
    "reported behavior, check what the existing tests expect from it, then "
    "implement the complete root-cause fix — cover sibling paths with the "
    "same flaw. Do not open new lines of investigation, and no drive-by "
    "refactors."
)
_EXPLORE_FORCE_MSG = (
    "Only a few tool rounds remain. Apply your best current fix with "
    "file_edit NOW — the complete fix for the root cause as you understand "
    "it. An applied fix beats an unfinished investigation."
)

# Verify-on-stop: finishing after an untested edit gets one reminder to run
# the tests first. RUNE_VERIFY_ON_STOP=0 disables.
_VERIFY_ON_STOP_ENV = "RUNE_VERIFY_ON_STOP"
# Moving cache breakpoint on the last message so the growing transcript is
# read from cache instead of re-prefilled every tool round. =0 disables.
_MSG_CACHE_ENV = "RUNE_MSG_CACHE"
# Anthropic fast mode (research preview, Opus-class models only). Opt-in.
_FAST_MODE_ENV = "RUNE_FAST_MODE"
from rune.agent.bash_parsing import is_test_command as _is_test_command

_VERIFY_ON_STOP_MSG = (
    "You edited code this run but have not run any test since the last edit. "
    "Before finishing: run the relevant existing tests and focused checks "
    "for uncovered requirements within the user's test scope (bash_execute). "
    "Read failures and repair the code if needed. Summarize what was checked "
    "and leave unverified behavior explicit."
)

# Run the check ourselves at the stop instead of asking the model to.
# "=0" falls back to the message-only nudge above.
# The latest MECHANICAL verdict on the work: what the last test execution
# said, whoever ran it — the harness at a stop, or the model through bash.
# The loop reads it once at the end of a run: work whose last known check
# FAILED must not exit as a quiet success. Same channel pattern as
# capabilities.blocked.
from contextvars import ContextVar as _CtxVar

_MECH_CHECK: _CtxVar[str] = _CtxVar("rune_mech_check", default="")


def consume_mech_check() -> str:
    """The last mechanical check verdict ("pass"/"fail"/""), then clear it."""
    v = _MECH_CHECK.get()
    _MECH_CHECK.set("")
    return v


_VOS_EXEC_ENV = "RUNE_VOS_EXEC"

# The reminder is about TESTS, so it arms on files tests cover. An edit to a
# CSV or a markdown file used to arm it too, and the model, told to "run the
# tests" on a spreadsheet task, went hunting for a test suite that does not
# exist — measured at ~3 rounds (~8s) on office cells. Extension check, not
# language inference: structured, deterministic, same everywhere.
_VOS_CODE_SUFFIXES = frozenset({
    ".py", ".js", ".ts", ".jsx", ".tsx", ".mjs", ".cjs", ".go", ".rs",
    ".java", ".kt", ".rb", ".php", ".c", ".cc", ".cpp", ".h", ".hpp",
    ".cs", ".swift", ".scala", ".sh", ".bash",
})


def _vos_arms_for(path: str) -> bool:
    import os as _os
    return _os.path.splitext(str(path))[1].lower() in _VOS_CODE_SUFFIXES
_VOS_EXEC_TIMEOUT_S = 60.0
_VOS_OUTPUT_CAP = 1500


_STOP_CHECK_GENERIC = frozenset({
    "src", "lib", "app", "core", "tests", "test", "__init__", "main", "utils",
})


def _stop_check_targets(
    cwd: str, edited: set[str], allowed: set[str] | None = None
) -> list[str]:
    """Test files that answer for the edited files, by name.

    Tokens come from every component of the edited path, not just the module:
    a test file is as often named after the package as the module (edited
    cache/store.py, tested by tests/test_cache.py — the miss that was
    measured live). Generic components match everything and so mean nothing.
    """
    import os as _os

    from rune.agent.rejection_sampler import _enumerate_test_files
    tokens = set()
    for path in edited:
        parts = _os.path.normpath(str(path)).replace("\\", "/").split("/")
        for part in parts:
            stem = _os.path.splitext(part)[0].lower()
            if stem and stem not in _STOP_CHECK_GENERIC \
                    and not stem.startswith("test"):
                tokens.add(stem)
    if not tokens:
        return []
    hits = []
    for tf in _enumerate_test_files(cwd):
        if allowed is not None and tf not in allowed:
            continue          # a test authored during the run answers for nothing
        name = _os.path.splitext(_os.path.basename(tf))[0].lower()
        if any(tok in name for tok in tokens):
            hits.append(tf)
    return hits[:5]


async def _run_stop_check(
    cwd: str, edited: set[str], allowed: set[str] | None = None
) -> tuple[str, str, int] | None:
    """Execute the tests that cover the edited files, and say what happened.

    The stop-nudge used to be words: "run the tests before finishing". That
    costs two model rounds — one to decide to obey, one to read the result —
    and it is only words, so a model that restates "done" has skipped the
    check entirely; several measured nudges changed nothing. So run the
    check here, mechanically, and hand the model the outcome instead of the
    request. The check itself is unchanged — who runs it is.

    Only the test files that answer by name for the edited files are run,
    never the whole suite: on a large repository the full command is minutes
    long, and burning a timeout on it would cost more than the two rounds
    this saves ever did. No matching test files, or a non-pytest runner —
    fall back to the message-only nudge, never to silence.
    """
    import asyncio as _aio

    from rune.agent.auto_verify import detect_test_command
    cmd = detect_test_command(cwd)
    if not cmd or not any("pytest" in part for part in cmd):
        return None
    targets = _stop_check_targets(cwd, edited, allowed)
    if not targets:
        return None
    cmd = [*cmd, *targets]
    from rune.agent.execution_journal import active_journal, record_check
    if active_journal() is not None:
        return await record_check({"command": cmd, "cwd": cwd}, lambda: _run_stop_check(cwd, edited, allowed))
    # The same recoverability layer a shell command gets: tests can write.
    try:
        from rune.safety.workspace_snapshot import take as _snap
        _snap(cwd)
    except Exception:
        pass
    try:
        proc = await _aio.create_subprocess_exec(
            *cmd, cwd=cwd,
            stdout=_aio.subprocess.PIPE, stderr=_aio.subprocess.STDOUT,
        )
        out_b, _ = await _aio.wait_for(
            proc.communicate(), timeout=_VOS_EXEC_TIMEOUT_S
        )
    except TimeoutError:
        try:
            proc.kill()
            await proc.wait()
        except ProcessLookupError:
            pass
        return None
    except Exception:
        return None
    out = (out_b or b"").decode("utf-8", "replace")
    return " ".join(cmd), out[-_VOS_OUTPUT_CAP:], proc.returncode or 0


def _looks_like_tool_failure(result: str | ToolOutput) -> bool:
    return not isinstance(result, ReadToolResult) and looks_like_failure_output(str(result))


def _redirect_edit_to_write(fn: str, args: dict[str, Any]) -> str:
    """Map a misused file_edit call onto file_write when the model supplied the
    whole new file as `content` instead of a search/replace pair.

    Weak local models conflate the two tools: they pass `content` to file_edit,
    which fails schema validation, and then retry the identical call. When an
    edit carries `content` but no `search`, the intent is a full-file write, so
    rewrite the call. Edit-specific keys are dropped so file_write validates.
    """
    if fn == "file_edit" and args.get("content") and not args.get("search"):
        args.pop("replace", None)
        args.pop("all", None)
        return "file_write"
    return fn


def _skipped_after_batch_failure_message(tool_name: str) -> str:
    return (
        "[BLOCKED] Skipped this tool because an earlier action or observation in the same "
        "assistant turn failed. Read the failed tool result first, then issue a new "
        f"{tool_name} call only after choosing the next fix."
    )


def _skipped_after_write_exec_cap_message(tool_name: str, cap: int) -> str:
    return (
        f"[BLOCKED] Skipped this tool: the per-turn write/execute limit ({cap}) was "
        "reached. Read the results of the writes/commands already issued in this turn, "
        f"then decide the next {tool_name} call in your following response."
    )


# Usage tracking

@dataclass(slots=True)
class StreamUsage:
    """Token usage from a streaming completion."""
    input_tokens: int = 0
    output_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0


@dataclass(slots=True)
class UsageLimits:
    """Drop-in replacement for pydantic_ai.usage.UsageLimits."""
    request_tokens_limit: int = 1_000_000
    response_tokens_limit: int = 16_384


# Tool schema conversion

def tools_to_openai_schema(tools: list[Any]) -> list[dict[str, Any]]:
    """Convert tool schemas, leaving native advisor tools unchanged."""
    from rune.agent.advisor.native_tool import is_native_schema
    from rune.agent.tool_schema import CALL_RATIONALE, compact_parameters

    result: list[dict[str, Any]] = []
    for tool in tools:
        # Native Anthropic tools use their own schema format.
        if hasattr(tool, "json_schema") and is_native_schema(tool.json_schema):
            result.append(dict(tool.json_schema))
            continue

        name = ""
        description = ""
        parameters: dict[str, Any] = {"type": "object", "properties": {}}

        if hasattr(tool, "name"):
            name = tool.name
        elif hasattr(tool, "__name__"):
            name = tool.__name__

        if hasattr(tool, "description"):
            description = tool.description or ""
        elif hasattr(tool, "__doc__"):
            description = (tool.__doc__ or "").strip()

        # Try known PydanticAI Tool schema access patterns
        if hasattr(tool, "_schema"):
            schema = tool._schema
            if hasattr(schema, "parameters_json_schema"):
                parameters = schema.parameters_json_schema
            elif isinstance(schema, dict):
                parameters = schema.get("parameters", parameters)
        elif hasattr(tool, "json_schema"):
            parameters = tool.json_schema
        elif hasattr(tool, "definition"):
            defn = tool.definition
            if hasattr(defn, "parameters_json_schema"):
                parameters = defn.parameters_json_schema

        if not name:
            continue

        parameters = compact_parameters(parameters)
        # Replace MCP dots to satisfy OpenAI's tool-name restrictions.
        api_name = name.replace(".", "__")

        # Keep optional call reasoning for models without native reasoning.
        if "properties" in parameters and "think" not in parameters["properties"]:
            parameters["properties"]["think"] = dict(CALL_RATIONALE)

        result.append({
            "type": "function",
            "function": {
                "name": api_name,
                "description": description,
                "parameters": parameters,
            },
        })

    return result


def _iter_json_objects(text: str) -> list[str]:
    """Yield top-level {...} JSON substrings via a balanced-brace scan.

    Handles prose around the JSON and nested braces (unlike a regex), and skips
    braces inside strings. Used to recover tool calls emitted as text.
    """
    out: list[str] = []
    depth = 0
    start = -1
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    out.append(text[start : i + 1])
                    start = -1
    return out


# Common argument-key aliases weak models emit for RUNE's tools. Every file tool
# uses "path" and bash uses "command", so these renames are unambiguous. Applied
# only to recovered text tool-calls (where args aren't schema-constrained).
_ARG_ALIASES: dict[str, str] = {
    "filename": "path", "file": "path", "filepath": "path", "file_path": "path",
    "cmd": "command", "code": "content",
}


def _normalize_arg_keys(args: dict[str, Any]) -> dict[str, Any]:
    """Rename common alias keys to RUNE's canonical tool params (e.g. filename
    to path), only when the canonical key isn't already present."""
    out = dict(args)
    for alias, canonical in _ARG_ALIASES.items():
        if alias in out and canonical not in out:
            out[canonical] = out.pop(alias)
    return out


def _extract_text_tool_calls(
    text: str, known_names: set[str]
) -> list[dict[str, Any]]:
    """Recover tool calls a model emitted as text JSON instead of native tool_calls.

    Small local models (qwen2.5-coder, gemma) routed through ollama sometimes emit
    ``{"name": "file_write", "arguments": {...}}`` in the message content rather
    than as native ``tool_calls``, so the loop would treat it as a plain text
    answer and run nothing. Parse such JSON, require the name to be in the known
    tool set (so real text answers aren't misread), and synthesize tool_call
    entries for the normal execution path.
    """
    import json as _json

    if not text or "{" not in text or not known_names:
        return []
    calls: list[dict[str, Any]] = []
    for blob in _iter_json_objects(text):
        try:
            obj = _json.loads(blob)
        except (ValueError, TypeError):
            continue
        if not isinstance(obj, dict):
            continue
        # Accept common shapes: {name,arguments} / {tool,args} / {function,parameters}
        name = obj.get("name") or obj.get("tool") or obj.get("function")
        if isinstance(name, dict):  # {"function": {"name": ..., "arguments": ...}}
            inner = name
            name = inner.get("name")
            args = inner.get("arguments", inner.get("parameters", {}))
        else:
            args = obj.get("arguments")
            if args is None:
                args = obj.get("parameters", obj.get("args", obj.get("input", {})))
        if not isinstance(name, str) or name not in known_names:
            continue
        if isinstance(args, dict):
            args = _normalize_arg_keys(args)
        if isinstance(args, str):
            args_str = args  # already a JSON string
        else:
            try:
                args_str = _json.dumps(args if isinstance(args, dict) else {})
            except (ValueError, TypeError):
                args_str = "{}"
        calls.append({
            "id": f"call_text_{len(calls)}",
            "type": "function",
            "function": {"name": name, "arguments": args_str},
        })
    return calls


def _guided_tools_enabled() -> bool:
    """Whether to schema-constrain tool calls for local models (default off).

    Local models (ollama) often fail to emit native tool_calls and instead write
    them as text, so the loop runs nothing. With guided decoding the output is
    grammar-forced to a tool-call schema, so the model produces a valid action.

    Default ON — measured to take qwen2.5-coder:7b from 0%->100% artifact delivery
    on a multi-step coding task (benchmarks/weak_model_deliverability). It only
    applies to local ollama, non-cloud models and guided endpoints (see
    ``_guided_for_model``), so cloud/strong models are unaffected. Opt out with
    RUNE_GUIDED_TOOLS=0.
    """
    import os

    return os.environ.get("RUNE_GUIDED_TOOLS", "").strip().lower() not in (
        "0", "false", "off", "no",
    )


def _guided_for_model(model: str, has_tools: bool, provider_extra: object) -> bool:
    """Whether guided decoding applies: enabled, has tools, and a local ollama
    model (not '-cloud') or an endpoint in guided tool mode."""
    from rune.llm.endpoints import guided, is_ollama_request

    if not (_guided_tools_enabled() and has_tools):
        return False
    if is_ollama_request(model, provider_extra):
        return "-cloud" not in str(model).lower()
    source = provider_extra.get("_rune_source_model", "") if isinstance(provider_extra, dict) else ""
    return guided(str(source))


# Bound forced tool calls so tasks needing no action can still finish.
_GUIDED_FORCE_ACTION_CAP = 5


def _build_action_schema(
    tool_schemas: list[dict[str, Any]], allow_final: bool = True
) -> dict[str, Any]:
    """A JSON schema the model's output must satisfy each turn: a tool call
    (``{tool, arguments}``) or, when ``allow_final``, a final answer (``{final}``).

    The tool name is constrained to the real tool set (an enum), so the model
    can't invent a tool; ``arguments`` is a free object. Per-tool argument
    schemas are intentionally NOT inlined: an anyOf over dozens of rich tool
    param schemas is rejected by ollama's grammar engine as "invalid JSON
    schema", whereas a small enum plus generic args scales to the full tool set
    and is accepted (argument-key correctness is left to the tools' own
    validation). This guarantees a parseable call naming a real tool, which weak
    local models otherwise fail to emit.

    ``allow_final=False`` drops the final branch entirely: the grammar then
    permits ONLY a tool call, so a weak model that has not yet produced a real
    artifact cannot bail out with a prose final answer (the observed wordfreq
    failure: write rejected for a syntax error -> model emits {final} -> 0 files).
    Forcing another tool call makes it retry the write with corrected code.
    """
    names = [
        (s.get("function") or {}).get("name")
        for s in tool_schemas
    ]
    names = [n for n in names if n]
    call_branch = {
        "type": "object",
        "properties": {
            "tool": {"type": "string", "enum": names},
            "arguments": {"type": "object"},
        },
        "required": ["tool", "arguments"],
    }
    if not allow_final:
        # Only a tool call is schema-valid — no escape to a prose final.
        return call_branch
    return {
        "anyOf": [
            call_branch,
            {
                "type": "object",
                "properties": {"final": {"type": "string"}},
                "required": ["final"],
            },
        ],
    }


# Smallest continuation worth another request.
_MIN_CONTINUATION_TOKENS = 1024


def _answer_request(params: dict, tools: list | None, limit: str, *, guided: bool = False, continuation: bool = False, task: bool = False) -> dict:
    """Use the same final request for budget checks and dispatch."""
    from rune.agent.prompts import SOURCE_GAP_GUIDANCE

    result = dict(params)
    if continuation:
        result.pop("tools", None)
        result.pop("tool_choice", None)
        result["messages"] = [*params["messages"], {"role": "user", "content": (
            "Continue the interrupted answer from its last character. Return only the missing suffix, "
            "with no recap, new heading, or repeated opening. Finish using the evidence already available."
        )}]
        return result
    report_tools = [tool for tool in tools or [] if (tool.get("function") or {}).get("name") == "task_blocked"]
    note = (
        f"Rune runtime limit ({limit}): the tool phase has ended. "
        "Rune displays this stop reason separately; describe evidence gaps, not runtime limits. "
        "Finish this reply now using the retrieved evidence. No more tools may retrieve data or perform work. "
        "Give the useful supported findings with source links and state what remains unknown. "
        "Do not invent missing facts or claim full verification. "
    ) + SOURCE_GAP_GUIDANCE
    if report_tools:
        note += (" Use task_blocked only if an unmet prerequisite prevents the requested outcome; "
                 "uncertain research findings alone are not a blocker.")
    if task:
        note = (
            "The remaining budget cannot cover another work round. Answer from the recorded results. "
            "State what changed, which checks ran, and any unfinished requirements. "
            "Passing checks alone do not establish that the whole request is complete. "
            "Do not invent evidence, repeat actions, or promise further work in this run."
        )
        if report_tools:
            note += " If requested work remains, use task_blocked to report it."
    result["messages"] = [*params["messages"], {"role": "user", "content": note}]
    result.pop("tools", None)
    result.pop("tool_choice", None)
    if guided:
        result["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "rune_action", "schema": _build_action_schema(report_tools, allow_final=True),
        }}
    elif report_tools:
        result["tools"] = report_tools
        result["tool_choice"] = "auto"
    return result


def _build_tool_lookup(tools: list[Any]) -> dict[str, Any]:
    """Build name-to-callable lookup from PydanticAI Tool objects or raw functions."""
    lookup: dict[str, Any] = {}
    for tool in tools:
        name = getattr(tool, "name", None) or getattr(tool, "__name__", "")
        if not name:
            continue
        # Store both original and API-safe name for reverse lookup
        api_name = name.replace(".", "__")
        # PydanticAI Tool wraps the function
        fn = tool.function if hasattr(tool, "function") else (tool if callable(tool) else None)
        if fn:
            lookup[name] = fn
            if api_name != name:
                lookup[api_name] = fn
    return lookup



from rune.llm.target import resolve_target

_MODEL_OUTPUT_CAP_CACHE: dict[str, int] = {}


def _model_output_cap(model: str) -> int | None:
    """Return the model's max output-token limit (cached). None if unknown."""
    cached = _MODEL_OUTPUT_CAP_CACHE.get(model)
    if cached is not None:
        return cached if cached > 0 else None
    try:
        import litellm as _litellm
        info = _litellm.get_model_info(model) or {}
        limit = info.get("max_output_tokens") or info.get("max_tokens")
        if isinstance(limit, int) and limit > 0:
            _MODEL_OUTPUT_CAP_CACHE[model] = limit
            return limit
    except Exception:
        pass
    _MODEL_OUTPUT_CAP_CACHE[model] = 0  # sentinel: unknown
    return None


def _clamp_max_tokens(model: str, max_tokens: int) -> int:
    """Clamp a desired max_tokens to the model's hard output cap."""
    cap = _model_output_cap(model)
    if cap is None:
        return max_tokens
    return min(max_tokens, cap)


def _apply_anthropic_cache_control(model: str, messages: list[Any]) -> list[Any]:
    """Cache the stable instructions separately from the task-specific tail.

    Other providers receive the same text without the internal boundary marker.
    Cache reuse still depends on the preceding tools and provider settings.
    """
    from rune.agent.prompts import SYSTEM_CACHE_BOUNDARY

    if not messages:
        return messages

    # Find the system message (should be first)
    first = messages[0]
    if not isinstance(first, dict) or first.get("role") != "system":
        return messages

    content = first.get("content")
    if not content:
        return messages

    is_anthropic = traits(model).anthropic_wire

    if isinstance(content, str):
        has_boundary = SYSTEM_CACHE_BOUNDARY in content

        # Non-Anthropic: never annotate, and strip the marker so it cannot leak
        # into the model input. The reordered prefix still caches automatically.
        if not is_anthropic:
            if not has_boundary:
                return messages
            cleaned = content.replace(SYSTEM_CACHE_BOUNDARY, "").strip()
            return [{"role": "system", "content": cleaned}, *messages[1:]]

        if has_boundary:
            static, _, dynamic = content.partition(SYSTEM_CACHE_BOUNDARY)
            blocks: list[dict[str, Any]] = []
            static_text = static.strip()
            dynamic_text = dynamic.strip()
            if static_text:
                blocks.append({
                    "type": "text",
                    "text": static_text,
                    "cache_control": {"type": "ephemeral"},
                })
            if dynamic_text:
                blocks.append({
                    "type": "text",
                    "text": dynamic_text,
                    "cache_control": {"type": "ephemeral"},
                })
            if not blocks:
                return messages
            return [{"role": "system", "content": blocks}, *messages[1:]]

        # No boundary marker: single end-of-system breakpoint (within-run cache).
        new_system = {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": content,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        }
        return [new_system, *messages[1:]]

    # Already a block list — add cache_control to the last text block.
    if isinstance(content, list) and content:
        if not is_anthropic:
            return messages
        new_content = list(content)
        # Find last text block and add cache_control
        for i in range(len(new_content) - 1, -1, -1):
            block = new_content[i]
            if isinstance(block, dict) and block.get("type") == "text":
                new_content[i] = {**block, "cache_control": {"type": "ephemeral"}}
                break
        new_system = {"role": "system", "content": new_content}
        return [new_system, *messages[1:]]

    return messages


def _apply_anthropic_message_cache(model: str, messages: list[Any]) -> list[Any]:
    """Cache the transcript through its final message without editing history.

    LiteLLM maps tool-message markers onto tool_result blocks. Other messages
    need the marker on their final text block.
    """
    if os.environ.get(_MSG_CACHE_ENV, "1") == "0":
        return messages
    if not traits(model).anthropic_wire or not messages:
        return messages
    last = messages[-1]
    if not isinstance(last, dict):
        return messages
    role = last.get("role")
    content = last.get("content")
    ephemeral = {"type": "ephemeral"}
    if role == "tool":
        marked: dict[str, Any] = {**last, "cache_control": ephemeral}
    elif role in ("user", "assistant") and isinstance(content, str) and content:
        marked = {
            **last,
            "content": [
                {"type": "text", "text": content, "cache_control": ephemeral}
            ],
        }
    elif role in ("user", "assistant") and isinstance(content, list) and content:
        new_content = list(content)
        for i in range(len(new_content) - 1, -1, -1):
            block = new_content[i]
            if isinstance(block, dict) and block.get("type") == "text":
                new_content[i] = {**block, "cache_control": ephemeral}
                break
        else:
            return messages
        marked = {**last, "content": new_content}
    else:
        return messages
    return [*messages[:-1], marked]


def _apply_anthropic_tool_cache(model: str, tools: list[dict] | None) -> list[dict] | None:
    """Keep the tool catalog reusable when the task's system prompt changes."""
    if not tools or not traits(model).anthropic_wire:
        return tools
    return [*tools[:-1], {**tools[-1], "cache_control": {"type": "ephemeral"}}]


def _ensure_anthropic_user_tail(model: str, messages: list[Any]) -> list[Any]:
    """Keep Anthropic requests valid when the wire history ends with an
    assistant turn. Anthropic rejects that ("does not support assistant message
    prefill; the conversation must end with a user message"), which happens when
    guidance was injected as a system message after a text-only assistant reply.
    A minimal user turn restores a valid sequence. Other providers are untouched.
    """
    if not traits(model).anthropic_wire:
        return messages
    if not messages:
        return messages
    last = messages[-1]
    role = last.get("role") if isinstance(last, dict) else getattr(last, "role", None)
    if role == "assistant":
        return [*messages, {"role": "user", "content": "Continue."}]
    return messages


def _resolve_litellm_model(model_str: str) -> tuple[str, dict[str, str]]:
    target = resolve_target(model_str)
    return target.wire_model, {**dict(target.options), "_rune_source_model": target.key}


# StreamResult - mirrors PydanticAI's StreamedRunResult interface

class StreamResult:
    """Drop-in for PydanticAI's ``StreamedRunResult``.

    Provides: stream_text(), usage(), get_output(), all_messages().
    """

    def __init__(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
        tool_lookup: dict[str, Any],
        max_tokens: int,
        temperature: float,
        request_tokens_limit: int,
        response_tokens_limit: int,
        max_tool_rounds: int = 10,
        tool_call_policy: Any = None,
        provider_extra: dict[str, str] | None = None,
        extra_headers: dict[str, str] | None = None,
        explore_budget: int = 0,
        workspace_root: str = "",
        request: str | None = None,
        artifact_roles: ArtifactRoleHints | None = None,
        role_decisions: RoleDecisions | None = None,
        verification_callback: Callable[[str, bool, str], Any] | None = None,
        verification_state: Callable[[], Any] | None = None,
        tool_recovery: Callable[[], set[str] | None] | None = None,
        require_verification: bool = True,
        request_deadline: float | None = None,
        tool_catalog: Any = None,
        reserve_answer: bool = False,
        reserve_answer_at_round_limit: bool = True,
        retrieval_state: Callable[[], Any] | None = None,
        default_reasoning_effort: str | None = None,
    ) -> None:
        self._model = model
        from uuid import uuid4
        self._prompt_cache_key = uuid4().hex
        self._request_deadline = request_deadline
        self._tool_catalog = tool_catalog
        if tool_catalog is not None:
            tool_catalog.reset_recovery()
        self._reserve_answer = reserve_answer
        self._reserve_answer_at_round_limit = reserve_answer_at_round_limit
        self._retrieval_state = retrieval_state
        from rune.llm.reasoning import configured_reasoning_effort, supported_reasoning_default
        self._reasoning_effort = configured_reasoning_effort(model)
        if self._reasoning_effort is None:
            self._reasoning_effort = supported_reasoning_default(model, default_reasoning_effort)
        self._verification_callback = verification_callback
        self._verification_state = verification_state
        self._tool_recovery = tool_recovery
        self._recovery_rejections = 0
        self._require_verification = require_verification
        self._verification_sequence = 0
        self._workspace_root = os.path.abspath(os.path.expanduser(workspace_root or os.getcwd()))
        self._request = request if request is not None else next(
            (content_text(m.get("content", "")) for m in reversed(messages)
             if m.get("role") == "user"), "",
        )
        self._artifact_role_hints = artifact_roles
        from rune.agent.role_decisions import RoleDecisions

        self._role_decisions = (role_decisions if role_decisions is not None
                               and role_decisions.matches(self._request, self._workspace_root)
                               else RoleDecisions(self._request, self._workspace_root))
        self._messages = list(messages)
        self._tool_schemas = tool_schemas
        self._tool_lookup = tool_lookup
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._request_tokens_limit = request_tokens_limit
        self._response_tokens_limit = response_tokens_limit
        self._provider_extra = provider_extra or {}
        self._extra_headers = extra_headers or {}
        self._max_tool_rounds = max_tool_rounds
        # Consecutive no-edit tool rounds allowed before steering intervenes
        # (0 = off). Env override wins — including "0" to disable — so A/B
        # runs can set it per-process (env_int drops 0, so parse raw here).
        # The wired default is clamped to ~1/3 of the round cap so the two
        # escalation stages still leave rounds to edit and verify on short-cap
        # runs; an explicit env value is taken as-is.
        _env_budget_raw = os.environ.get(_EXPLORE_BUDGET_ENV, "").strip()
        try:
            self._explore_budget = int(_env_budget_raw)
        except ValueError:
            self._explore_budget = (
                min(explore_budget, max(3, max_tool_rounds // 3))
                if explore_budget > 0
                else 0
            )
        # Guided decoding: schema-constrain tool calls for local (ollama) models
        # and guided endpoints. When on, the model must emit a tool
        # call or a final answer as schema-valid JSON each turn.
        self._guided = _guided_for_model(
            self._model, bool(tool_schemas), self._provider_extra
        )
        # Require a successful write or command before accepting an action result.
        self._action_ok = False
        self._final_blocks = 0
        # Count forced tool turns against _GUIDED_FORCE_ACTION_CAP.
        self._forced_action_turns = 0
        # Live streaming: emit prose content deltas as they arrive so the answer
        # types out instead of appearing all at once at turn end. Restricted to
        # native-tool-call cloud models — local/ollama models emit tool calls AS
        # content JSON (recovered downstream) and guided mode streams schema
        # JSON, neither of which may be shown raw, so those stay fully buffered.
        from rune.llm.endpoints import is_ollama_request
        self._live_stream = (
            not self._guided
            and not is_ollama_request(self._model, self._provider_extra)
        )
        if self._guided:
            self._messages.append({
                "role": "system",
                "content": (
                    "Respond ONLY as JSON matching the schema. To use a tool, "
                    'emit {"tool": "<tool_name>", "arguments": {...}}. When the '
                    'task is fully done, emit {"final": "<answer>"}. One object '
                    "per turn. To CREATE a new file use file_write with "
                    '{"path", "content"}; file_edit only modifies an existing '
                    "file. Do not emit a final answer until the work is actually "
                    "done (files written, tests run). When the code involves a "
                    "calculation or multi-step rule, first write the computation "
                    "as explicit ordered steps in comments, defining each "
                    "intermediate value (compute the base result, then apply each "
                    "further adjustment to that result in sequence), then "
                    "implement to follow those steps."
                ),
            })
        self._collected_text = ""
        self._usage = StreamUsage()
        self._round_usage = None
        self._stream: Any = None
        self.response_started = False
        self._tool_fail_streak: dict[str, int] = {}
        self._blocked_groups: set[str] = set()
        self._native_advisor_events: list[dict[str, Any]] = []
        if tool_call_policy is None:
            from rune.agent.tool_call_policy import ToolCallPolicy
            tool_call_policy = ToolCallPolicy()
        self._policy = tool_call_policy

    # Cross-step failure state injection/export

    def inject_failure_state(
        self, streak: dict[str, int], blocked: set[str],
    ) -> None:
        """Seed failure counters from a previous step's state."""
        self._tool_fail_streak.update(streak)
        self._blocked_groups.update(blocked)

    def get_failure_state(self) -> tuple[dict[str, int], set[str]]:
        """Export current failure state for cross-step persistence."""
        return dict(self._tool_fail_streak), set(self._blocked_groups)

    def _continuation_fits(self, text: str) -> bool:
        """Whether the budget left can resend this context and still write a useful part of the answer."""
        from rune.agent.request_budget import input_estimate
        from rune.agent.timing import request_fits

        request = {"model": self._model, "max_tokens": _MIN_CONTINUATION_TOKENS,
                   "messages": [*self._messages, {"role": "assistant", "content": text}]}
        left = self._request_tokens_limit - self._usage.input_tokens - self._usage.output_tokens
        # The run's shared limits apply too; a refused continuation would lose the part already written.
        return left >= input_estimate(request) + _MIN_CONTINUATION_TOKENS and request_fits(request)

    async def stream_text(self, *, delta: bool = True) -> AsyncIterator[str]:
        """Yield text deltas, auto-executing tool calls when encountered."""
        _max_tool_rounds = self._max_tool_rounds
        _tool_round = 0
        _oversized_batches = 0
        # The loop reports this limit because no final model response follows.
        self.tool_budget_exhausted = False
        # Stream limits permit continuation; run-level budgets still apply.
        self.tool_round_limit_reached = False
        self.answer_reserve_reason = ""
        # The final answer stopped at the output limit and could not be continued.
        self.answer_cut_off = False
        _force_tool = False
        _output_recovery_count = 0
        _text_continuation = False
        _answer_only = False
        _answer_deadline = None
        if self._reserve_answer and self._request_deadline is not None:
            available = max(0.0, self._request_deadline - time.monotonic())
            _answer_deadline = self._request_deadline - min(30.0, available / 3)
        _MAX_OUTPUT_RECOVERY = 2
        # Exploration stages: 0 = none, 1 = nudged, 2 = forced edit.
        _explore_rounds = 0
        _explore_stage = 0
        _force_edit_tool = False
        # Reset edit tracking per stream; keep the test verdict until the run ends.
        self._vos_edited = False
        self._vos_edited_paths: set[str] = set()
        self._vos_nudges = 0
        self._artifact_ledger = None
        self._artifact_nudges = 0
        self._artifact_roles_tried = False
        await self._close_artifact_roles()
        self._cached_read_counts: dict[str, int] = {}
        self._seen_cached_reads: set[str] = set()
        self._read_notices: list[str] = []
        self._recovery_rejections = 0
        self._artifact_request = ""
        self._task_blocked = ""
        self._tamper_blocks = 0
        self._postconditions = []
        self._postcondition_nudges = 0
        # Track directories that still need inspection after deletions.
        self._reobs_dirs: set[str] = set()
        self._reobs_removed: dict[str, int] = {}
        self._reobs_nudges = 0
        self._policy.reset()
        report_language = "ko" if any("가" <= char <= "힣" for char in self._request) else "en"

        # Start file classification now; writes wait for it before checking inputs.
        self._start_artifact_role_classification()

        while True:
            from rune.agent.request_budget import BudgetExceeded
            remaining_tokens = self._request_tokens_limit - self._usage.input_tokens - self._usage.output_tokens
            if remaining_tokens <= 0 or self._response_tokens_limit <= 0:
                raise BudgetExceeded("The token budget was reached. No further request was sent.")
            control = current_control()
            if control is not None and await control.checkpoint(self._messages):
                self._collected_text = ""
            from rune.computer.session import current_desktop
            desktop = current_desktop()
            if desktop is not None:
                desktop.check()
            plan_revision = control.revision if control is not None else 0
            verification = self._verification_state() if self._verification_state else None
            recovery_tools = self._recovery_tools()
            verification_pending = bool(verification and verification.pending and self._require_verification)
            if verification is not None:
                context = verification.model_context(since_sequence=self._verification_sequence, language=report_language)
                self._verification_sequence = verification.sequence
                if context:
                    # Append evidence without changing the cached system prefix.
                    self._messages.append({"role": "user", "content": context})
            if verification_pending:
                self._collected_text = ""
            # Avoid regenerating a substantial answer once required verification is clear.
            if (_tool_round >= 2 and not verification_pending and not recovery_tools and not _text_continuation
                    and self._collected_text
                    and len(self._collected_text.strip()) > 300):
                log.info(
                    "stream_text_early_stop",
                    tool_rounds=_tool_round,
                    text_len=len(self._collected_text),
                )
                break

            # Suppress text yield for turns after we already have a
            # substantial answer.  This prevents the TUI from showing
            # duplicate response boxes when the LLM rewrites its earlier
            # analysis after additional tool calls.
            _suppress_yield = len(self._collected_text.strip()) > 300 and not _text_continuation
            _continuing_text = _text_continuation
            _text_continuation = False

            # Build extra params from policy
            extra: dict[str, Any] = self._policy.get_extra_params()
            if _force_tool:
                extra["tool_choice"] = "required"
                _force_tool = False  # one-shot
            if _force_edit_tool:
                # Narrow edit path: constrain the next action to file_edit.
                # One-shot; guided mode strips tool_choice below, so this is
                # a no-op there (guided models get the nudge text only).
                extra["tool_choice"] = {
                    "type": "function", "function": {"name": "file_edit"},
                }
                _force_edit_tool = False

            if recovery_tools and self._tool_catalog is not None:
                for name in sorted(recovery_tools - self._tool_catalog.loaded):
                    if name in self._tool_catalog.all:
                        await self._tool_catalog.search(name)
            if self._tool_catalog is not None:
                self._messages = self._tool_catalog.with_guidance(self._messages)
            _tools = self._tool_schemas or None
            if desktop is not None and _tools:
                allowed = desktop.allowed_tools()
                _tools = [tool for tool in _tools if tool["function"]["name"] in allowed]
            narrowed_recovery = False
            if verification_pending and _tools and "bash_execute" in self._tool_lookup:
                extra["tool_choice"] = "required"
                if self._model.startswith(("gemini/", "vertex_ai/gemini-")):
                    checks = {"bash_execute", "file_read", "file_list", "file_edit", "file_write", "ask_user"}
                    _tools = [tool for tool in _tools if tool.get("function", {}).get("name") in checks]
                    narrowed_recovery = True
            if recovery_tools and _tools:
                narrowed = [tool for tool in self._tool_schemas if tool.get("function", {}).get("name") in recovery_tools]
                if narrowed:
                    _tools = narrowed
                    extra["tool_choice"] = "required"
                    narrowed_recovery = True
            if (self._model.startswith(("gemini/", "vertex_ai/gemini-"))
                    and extra.get("tool_choice") == "required" and not narrowed_recovery):
                # Gemini's ANY mode can exceed its schema limit with the full catalog.
                extra["tool_choice"] = "auto"

            _effective_max = _clamp_max_tokens(
                self._model,
                min(self._max_tokens, self._response_tokens_limit, remaining_tokens),
            )
            from rune.llm.stream_state import continuation_messages
            state_model = self._provider_extra.get("_rune_source_model", self._model)
            _acompletion_kwargs: dict[str, Any] = {
                "model": self._model,
                # Compact the outgoing history; retain full messages for rollover.
                "messages": _apply_anthropic_message_cache(
                    self._model,
                    _ensure_anthropic_user_tail(
                        self._model,
                        _apply_anthropic_cache_control(
                            self._model,
                            mask_stale_tool_messages(
                                validate_tool_pairs(continuation_messages(self._messages, state_model))
                            ),
                        ),
                    ),
                ),
                "tools": _apply_anthropic_tool_cache(self._model, _tools),
                "stream": True,
                "max_tokens": _effective_max,
                "stream_options": {"include_usage": True},
                "temperature": self._temperature,
                "num_retries": 0,
                "max_retries": 0,
            }
            _traits = traits(self._model)
            if _traits.responses_api:
                _acompletion_kwargs["prompt_cache_key"] = self._prompt_cache_key
            if not _traits.temperature:
                _acompletion_kwargs.pop("temperature", None)
            _effort = self._reasoning_effort
            if _effort is not None:
                _acompletion_kwargs["reasoning_effort"] = _effort
                if _effort != "none" and not self._provider_extra.get("_rune_source_model", "").startswith(
                        ("ollama/", "openai_compatible/")):
                    from rune.agent.tool_schema import without_call_rationale
                    _acompletion_kwargs["tools"] = without_call_rationale(_acompletion_kwargs["tools"])
            # Preserve an explicit high reasoning setting over fast mode.
            if (_env_flag(_FAST_MODE_ENV) and _traits.speed_param
                    and _effort not in {"high", "xhigh", "max"}):
                _acompletion_kwargs["speed"] = "fast"
            if self._extra_headers:
                _acompletion_kwargs["extra_headers"] = dict(self._extra_headers)
            _acompletion_kwargs.update(self._provider_extra)
            _acompletion_kwargs.update(extra)
            if self._request_deadline is not None:
                remaining = self._request_deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("The execution deadline expired.")
                _acompletion_kwargs["timeout"] = min(600.0, remaining)

            # Ollama's guided mode returns a JSON action instead of native tool calls.
            # The recovery path below parses the response.
            if self._guided:
                _acompletion_kwargs.pop("tools", None)
                _acompletion_kwargs.pop("tool_choice", None)
                # Require a successful action or the retry cap before allowing a final answer.
                # Pending verification still blocks completion after the cap.
                _allow_final = (
                    (self._action_ok or self._forced_action_turns >= _GUIDED_FORCE_ACTION_CAP)
                    and not verification_pending
                )
                if not _allow_final:
                    self._forced_action_turns += 1
                _gschema = _build_action_schema(
                    _tools or [], allow_final=_allow_final
                )
                log.info("guided_decoding_active",
                         tools=len(self._tool_schemas),
                         allow_final=_allow_final,
                         forced_turns=self._forced_action_turns)
                _acompletion_kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "rune_action", "schema": _gschema},
                }

            from rune.agent.retrieval_result import accepted_answer, partial_answer
            saved_retrieval = bool(partial_answer(self._retrieval_state())) if self._retrieval_state else False
            if _continuing_text:
                _answer_only = True
                _acompletion_kwargs = _answer_request(_acompletion_kwargs, _tools, "output", continuation=True)
            elif self._reserve_answer and not saved_retrieval and _tool_round and not verification_pending and not recovery_tools:
                from rune.agent.timing import needs_answer_reserve

                time_to_answer = _answer_deadline is not None and time.monotonic() >= _answer_deadline
                rounds_to_answer = self._reserve_answer_at_round_limit and _tool_round >= _max_tool_rounds
                limit = "time" if time_to_answer else "tool rounds" if rounds_to_answer else "budget"
                answer_request = _answer_request(_acompletion_kwargs, _tools, limit, guided=self._guided)
                if time_to_answer or rounds_to_answer or needs_answer_reserve(
                    _acompletion_kwargs, remaining_tokens, answer_params=answer_request,
                ):
                    _answer_only = True
                    self.answer_reserve_reason = "tool_rounds" if limit == "tool rounds" else limit
                    _acompletion_kwargs = answer_request

            _ll = _litellm()
            from rune.llm.request_params import compatible_completion

            budget_reply = False

            def prepare_request(params, tools=_tools, allow_reply=bool(_tool_round and not verification_pending and not recovery_tools),
                                saved_retrieval=saved_retrieval):
                nonlocal _answer_only, budget_reply
                from rune.agent.reobservation import repeated_mutation_dirs
                from rune.agent.timing import request_fits

                tools = tools if self._guided else params.get("tools")
                if budget_reply:
                    return _answer_request(params, tools, "budget", guided=self._guided, task=True)
                if _answer_only or not allow_reply or saved_retrieval:
                    return params
                if request_fits(params):
                    return params
                unobserved = not self._reobs_nudges and (self._reobs_dirs or repeated_mutation_dirs(self._reobs_removed))
                if (self._vos_edited or unobserved or self._unmet_postconditions()
                        or self._unresolved_artifacts()):
                    return params
                answer = _answer_request(params, tools, "budget", guided=self._guided, task=True)
                if not request_fits(answer):
                    return params
                # Keep cached tool definitions until a work request no longer fits.
                budget_reply = _answer_only = True
                self.answer_reserve_reason = "budget"
                return answer

            self._round_usage = None
            self.response_started = False
            self._stream = await compatible_completion(
                _ll.acompletion, _ll.BadRequestError, _acompletion_kwargs, prepare_request=prepare_request,
            )

            from rune.llm.stream_state import StreamState, provider_fields

            response_state = StreamState(state_model)
            text_this_turn = ""
            tool_calls_by_index: dict[int, dict[str, Any]] = {}
            _batch_overflow = False
            _finish_reason: str | None = None
            # Live-streaming state for this turn.
            _tool_seen = False
            _streamed_live = False
            _collected_len_before = len(self._collected_text)
            _live_ok = self._live_stream and delta and not _suppress_yield
            _repeat_checked = 0

            async for chunk in self._stream:
                self.response_started = True
                if not chunk.choices:
                    # Usage-only chunk (final)
                    if hasattr(chunk, "usage") and chunk.usage:
                        self._update_usage(chunk.usage)
                    continue

                choice = chunk.choices[0]
                response_state.observe(choice.delta)

                # Track finish_reason from final chunk
                if choice.finish_reason:
                    _finish_reason = choice.finish_reason

                # A tool call this turn makes any prose speculative — stop
                # streaming live from the moment one appears (checked before the
                # content block so a same-chunk mix is handled correctly).
                if choice.delta and choice.delta.tool_calls:
                    _tool_seen = True

                # Text delta. Stream prose live until a tool call shows up this
                # turn; if one does, the streamed text is rolled back below and
                # withheld from history exactly as before. When live streaming is
                # off (local/guided) or unsafe, buffer as before and decide at
                # end of stream.
                if choice.delta and choice.delta.content:
                    text_this_turn += choice.delta.content
                    if _live_ok and not _tool_seen:
                        self._collected_text += choice.delta.content
                        _streamed_live = True
                        yield choice.delta.content
                    if not _tool_seen and len(text_this_turn) >= _repeat_checked + 256:
                        _repeat_checked = len(text_this_turn)
                        cut = repeated_tail_start(text_this_turn)
                        note = ""
                        if cut is None and rambling(text_this_turn):
                            # Paraphrased looping has no exact start; keep the opening, which carries the answer.
                            cut, note = _RAMBLE_KEEP, _ramble_note()
                        if cut is not None:
                            # Drop the looping text and end the reply to save the run's budget.
                            log.warning("model_output_repetition_cut", kept=cut, dropped=len(text_this_turn) - cut)
                            dropped = len(text_this_turn) - cut
                            text_this_turn = text_this_turn[:cut] + note
                            if _streamed_live:
                                self._collected_text = self._collected_text[:max(_collected_len_before,
                                                                                 len(self._collected_text) - dropped)] + note
                            _finish_reason = "stop"
                            if close := getattr(self._stream, "aclose", None):
                                await close()
                            break

                # Tool call deltas - accumulate across chunks
                if choice.delta and choice.delta.tool_calls:
                    for tc in choice.delta.tool_calls:
                        idx = tc.index if hasattr(tc, "index") else 0
                        if idx not in tool_calls_by_index:
                            if len(tool_calls_by_index) >= _MAX_TOOL_CALLS_PER_RESPONSE:
                                _batch_overflow = True
                                break
                            tool_calls_by_index[idx] = {
                                "id": getattr(tc, "id", None) or "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            }
                        entry = tool_calls_by_index[idx]
                        provider_fields(tc, entry)
                        if tc.id:
                            entry["id"] = tc.id
                        if hasattr(tc, "function") and tc.function:
                            provider_fields(tc.function, entry["function"])
                            if tc.function.name:
                                entry["function"]["name"] = tc.function.name
                            if tc.function.arguments:
                                entry["function"]["arguments"] += tc.function.arguments

                # Usage from final chunk
                if hasattr(chunk, "usage") and chunk.usage:
                    self._update_usage(chunk.usage)
                if _batch_overflow:
                    if close := getattr(self._stream, "aclose", None):
                        await close()
                    break

            if _finish_reason in {"error", "content_filter"}:
                self._collected_text = self._collected_text[:_collected_len_before]
                raise RuntimeError(f"Model response ended with {_finish_reason}; no tools from this response ran.")

            if control is not None and plan_revision != control.revision:
                # No tool calls from this response have entered the history yet.
                self._collected_text = self._collected_text[:_collected_len_before]
                continue

            log.info(
                "round_usage",
                round=_tool_round,
                input_tokens=self._usage.input_tokens,
                cached_read=self._usage.cached_input_tokens,
                cache_write=self._usage.cache_write_tokens,
            )

            # Some local models emit tool calls as JSON text instead of native calls.
            _recovered = []
            if not tool_calls_by_index and text_this_turn.strip():
                # Unwrap guided answers; tool-call objects fall through to recovery.
                if self._guided:
                    import json as _json
                    try:
                        _obj = _json.loads(text_this_turn.strip())
                    except (ValueError, TypeError):
                        _obj = None
                    if isinstance(_obj, dict) and isinstance(_obj.get("final"), str):
                        if not _answer_only and not self._action_ok and self._final_blocks < 2:
                            # Allow a final answer only after the required action.
                            self._final_blocks += 1
                            log.info("guided_final_blocked", n=self._final_blocks)
                            self._messages.append(
                                {"role": "assistant", "content": text_this_turn})
                            self._messages.append({"role": "user", "content": (
                                "You returned a final answer but have not "
                                "successfully written any file or run any command. "
                                "Do the actual work now: use file_write to create "
                                "files and bash_execute to run the tests, then "
                                "finalize."
                            )})
                            self._collected_text = ""
                            continue  # re-prompt instead of finalizing
                        text_this_turn = _obj["final"]

                _known = {
                    s.get("function", {}).get("name") or s.get("name")
                    for s in (self._tool_schemas or [])
                }
                _known.discard(None)
                _recovered = _extract_text_tool_calls(text_this_turn, _known)
                if _recovered and (not _answer_only or len(_recovered) == 1
                        and _recovered[0]["function"]["name"] == "task_blocked" and "task_blocked" in self._tool_lookup):
                    log.info("text_tool_call_recovered", count=len(_recovered),
                             names=[c["function"]["name"] for c in _recovered])
                    for _i, _c in enumerate(_recovered):
                        tool_calls_by_index[_i] = _c
                    text_this_turn = ""  # Parsed as a tool call, so do not display it.

            reports_blocker = (len(tool_calls_by_index) == 1 and "task_blocked" in self._tool_lookup
                               and next(iter(tool_calls_by_index.values()))["function"]["name"] == "task_blocked")
            if _answer_only and (tool_calls_by_index or _recovered) and not reports_blocker:
                self._collected_text = ""
                self.tool_budget_exhausted = True
                break

            # A cut-off answer is continued below; only an empty one ends here.
            if _answer_only and not reports_blocker and not text_this_turn.strip():
                self.tool_budget_exhausted = True

            if _batch_overflow or len(tool_calls_by_index) > _MAX_TOOL_CALLS_PER_RESPONSE:
                # Reject the whole response before any tool can change state.
                self._collected_text = self._collected_text[:_collected_len_before]
                _oversized_batches += 1
                log.warning("tool_batch_limit_exceeded", attempts=_oversized_batches,
                            limit=_MAX_TOOL_CALLS_PER_RESPONSE)
                if _oversized_batches >= 2:
                    self.tool_budget_exhausted = True
                    break
                self._messages.append({"role": "user", "content": (
                    f"Your response exceeded {_MAX_TOOL_CALLS_PER_RESPONSE} tool calls. "
                    "None of those calls ran. Send a smaller batch of distinct, necessary calls, "
                    "then use their results before requesting more work."
                )})
                continue

            # Text preceding a tool call is not a final answer.
            _has_tools = bool(tool_calls_by_index) or _finish_reason == "tool_calls"
            _discard = _has_tools and bool(text_this_turn)

            if _discard:
                _rolled_back = _streamed_live
                if _streamed_live:
                    # Prose we optimistically streamed turned out to precede a
                    # tool call. Roll back the accounting so collected_text and
                    # get_output stay correct (the terminal cannot un-draw it).
                    self._collected_text = self._collected_text[:_collected_len_before]
                    _streamed_live = False
                log.info(
                    "speculative_text_discarded",
                    text_len=len(text_this_turn),
                    tool_count=len(tool_calls_by_index),
                    rolled_back=_rolled_back,
                )

            # Even valid JSON may be only part of an unfinished tool batch.
            if _finish_reason == "length" and tool_calls_by_index:
                self._collected_text = self._collected_text[:_collected_len_before]
                if _output_recovery_count >= _MAX_OUTPUT_RECOVERY:
                    self.tool_budget_exhausted = True
                    break
                _output_recovery_count += 1
                _bumped = _clamp_max_tokens(
                    self._model, min(max(self._max_tokens, self._response_tokens_limit) * 2, 64_000),
                )
                self._max_tokens = _bumped
                self._response_tokens_limit = max(self._response_tokens_limit, _bumped)
                log.info("tool_call_truncation_escalate", new_max=_bumped, attempt=_output_recovery_count)
                self._messages.append({"role": "user", "content": (
                    "The response was cut off by the output limit. None of its tool calls ran. "
                    "Retry with a smaller, complete call. The remaining request budget still applies."
                )})
                continue

            if not tool_calls_by_index:
                # Retry empty responses, but keep answers that do not need tools.
                if (not text_this_turn.strip()
                        and not _answer_only
                        and self._tool_schemas
                        and self._policy.should_force_tool(
                            has_tool_calls=False, has_text=False)):
                    log.info("policy_force_tool_retry")
                    _force_tool = True
                    _discard = True
                    self._collected_text = ""
                    continue  # retry with tool_choice="required"

                # Output truncation recovery
                if (
                    _finish_reason == "length"
                    and text_this_turn
                    # A reserved answer is the last one the budget allows, so it goes on only if it fits.
                    and (not _answer_only or self._continuation_fits(text_this_turn))
                    and _output_recovery_count < _MAX_OUTPUT_RECOVERY
                ):
                    _output_recovery_count += 1
                    if _output_recovery_count == 1:
                        self._max_tokens = _clamp_max_tokens(
                            self._model, min(self._max_tokens * 2, 64_000),
                        )
                        self._response_tokens_limit = max(self._response_tokens_limit, self._max_tokens)
                        log.info(
                            "output_truncation_escalate",
                            new_max=self._max_tokens,
                            attempt=_output_recovery_count,
                        )
                    self._messages.append(response_state.message(text_this_turn))
                    # The next response resumes this text; retain the prefix in the saved answer.
                    if not _streamed_live and not _suppress_yield:
                        self._collected_text += text_this_turn
                        if delta:
                            yield text_this_turn
                    _text_continuation = True
                    continue  # retry with higher limit

                if _finish_reason == "length":
                    self.tool_budget_exhausted = True
                    self.answer_cut_off = True

            # Emit buffered text once; live text has already been delivered.
            if not _discard and text_this_turn and not _streamed_live:
                if delta and not _suppress_yield:
                    yield text_this_turn
                    self._collected_text += text_this_turn
                elif not _suppress_yield:
                    self._collected_text += text_this_turn

            # Check untested code changes before accepting a final answer.
            if not tool_calls_by_index:
                if (
                    getattr(self, "_vos_edited", False)
                    and getattr(self, "_vos_nudges", 0) == 0
                    and not self._guided
                    and _tool_round < _max_tool_rounds - 1
                    and "bash_execute" in self._tool_lookup
                    and os.environ.get(_VERIFY_ON_STOP_ENV, "1") != "0"
                ):
                    self._vos_nudges = 1
                    if text_this_turn:
                        self._messages.append(response_state.message(text_this_turn))
                    # Run a matching check directly to avoid a separate verification round.
                    _stop_check = None
                    if os.environ.get(_VOS_EXEC_ENV, "1") != "0":
                        _stop_check = await _run_stop_check(
                            self._workspace_root,
                            getattr(self, "_vos_edited_paths", set()),
                        )
                    if _stop_check is not None:
                        _cmd, _out, _rc = _stop_check
                        self._record_mechanical_check(_cmd, _out, _rc)
                        self._messages.append({
                            "role": "user", "content": (
                                "You edited code and stopped without running "
                                "any test since the last edit. Matching "
                                "tests have already been run for you; this "
                                "is their recorded result. Do not run "
                                f"them again: `{_cmd}`\n```\n{_out}\n```\n"
                                "If it failed, fix the code (then you may "
                                "re-test). If it passed, check any requested "
                                "behavior those assertions did not cover before "
                                "finalizing. State exactly what was checked."
                            ),
                        })
                        log.info("verify_on_stop_executed", round=_tool_round,
                                 cmd=_cmd)
                    else:
                        self._messages.append({
                            "role": "user", "content": _VERIFY_ON_STOP_MSG,
                        })
                    # Clear the draft so the next response can use the check result.
                    self._collected_text = ""
                    log.info("verify_on_stop_nudge", round=_tool_round)
                    continue

                # Check the original conditions against the current filesystem.
                _unmet = self._unmet_postconditions()
                if (
                    _unmet
                    and getattr(self, "_postcondition_nudges", 0) == 0
                    and _tool_round < _max_tool_rounds - 1
                ):
                    from rune.agent.postconditions import unmet_note
                    self._postcondition_nudges = 1
                    if text_this_turn:
                        self._messages.append(response_state.message(text_this_turn))
                    self._messages.append({
                        "role": "user", "content": unmet_note(_unmet),
                    })
                    self._collected_text = ""
                    log.info("postcondition_nudge", unmet=_unmet[:5])
                    continue

                # An input the request named was searched for and never
                # found. Finishing here would report on work that had no
                # basis, so say so once before the answer is written.
                _missing = self._unresolved_artifacts()
                if (
                    _missing
                    and getattr(self, "_artifact_nudges", 0) == 0
                    and _tool_round < _max_tool_rounds - 1
                ):
                    from rune.agent.provenance import unresolved_stop_note
                    self._artifact_nudges = 1
                    if text_this_turn:
                        self._messages.append(response_state.message(text_this_turn))
                    self._messages.append({
                        "role": "user", "content": unresolved_stop_note(_missing, self._request),
                    })
                    self._collected_text = ""
                    log.info("unresolved_artifact_nudge", missing=_missing)
                    continue

                # A bulk command changed directories the run never looked at
                # again. Show it what is there — once, and without asking for
                # anything. What that means for the work is its own call.
                # Only runs that stop of their own accord get here: one cut
                # off at the round cap makes no further call, so there would
                # be nobody to read the listing.
                from rune.agent.reobservation import repeated_mutation_dirs

                _reobs = set(getattr(self, "_reobs_dirs", set())) | \
                    repeated_mutation_dirs(getattr(self, "_reobs_removed", {}))
                if (
                    _reobs
                    and getattr(self, "_reobs_nudges", 0) == 0
                    and _tool_round < _max_tool_rounds - 1
                ):
                    from rune.agent.reobservation import observation_note

                    self._reobs_nudges = 1
                    _note = observation_note(_reobs, self._workspace_root)
                    if _note:
                        if text_this_turn:
                            self._messages.append(response_state.message(text_this_turn))
                        self._messages.append({
                            "role": "user", "content": _note,
                        })
                        self._collected_text = ""
                        log.info("reobservation_nudge",
                                 dirs=sorted(_reobs)[:_REOBS_LOG_DIRS])
                        continue
                if text_this_turn:
                    self._messages.append(response_state.message(text_this_turn))
                break

            # Safety: if we already collected a substantial text answer
            # and the LLM is still generating tool calls, execute the
            # pending tool calls (to keep message history valid) but
            # mark this as the last round so no further LLM call is made.
            _force_last_round = False
            if self._collected_text and len(self._collected_text.strip()) > 200 and text_this_turn and len(text_this_turn.strip()) > 100:
                log.info("stream_text_stop_after_answer", text_len=len(self._collected_text))
                _force_last_round = True

            # Max tool rounds guard
            _tool_round += int(not (_answer_only and reports_blocker))
            _is_last_round = (
                _force_last_round
                or _tool_round > _max_tool_rounds
            )
            if _tool_round > _max_tool_rounds:
                self.tool_budget_exhausted = True
                self.tool_round_limit_reached = True
                log.warning("stream_text_max_tool_rounds", rounds=_tool_round)

            # Keep each assistant tool call adjacent to its results.
            assistant_msg = response_state.message(text_this_turn)
            assistant_msg["tool_calls"] = list(tool_calls_by_index.values())
            self._messages.append(assistant_msg)

            # Execute tool calls. Read-only tools run concurrently,
            # write/execute tools run serially.
            tc_list = list(tool_calls_by_index.values())
            await self._execute_tool_batch(tc_list)

            # Abstaining ends the run there and then: the point of the tool
            # is that there is nothing further to attempt.
            if getattr(self, "_task_blocked", ""):
                self._collected_text = self._task_blocked
                log.info("abstain_stop", round=_tool_round)
                break

            if self._retrieval_state and (answer := accepted_answer(self._retrieval_state())):
                # Return the collector's checked result without another model call.
                self._collected_text = answer
                yield answer
                break

            # Exploration-round budget: steer a wandering model toward the
            # edit. Appended AFTER the batch so every tool_call_id already has
            # its tool result (message-history validity, same as the deferred
            # nudges in _execute_tool_batch).
            if self._explore_budget > 0:
                # Cap-relative schedule: nudge early enough to matter but
                # never later than cap-6; force only when the run is about to
                # die anyway (cap-3) — landing SOMETHING beats an empty diff,
                # but forcing mid-diagnosis produces confident wrong patches.
                _nudge_at = min(
                    self._explore_budget, max(2, _max_tool_rounds - 6)
                )
                _force_at = max(_nudge_at + 2, _max_tool_rounds - 3)
                _round_names = {tc["function"]["name"] for tc in tc_list}
                if _round_names & _EDIT_TOOLS:
                    _explore_rounds = 0
                    _explore_stage = 0
                else:
                    _explore_rounds += 1
                    _has_file_edit = any(
                        (s.get("function") or {}).get("name") == "file_edit"
                        for s in (self._tool_schemas or [])
                    )
                    if _explore_stage == 0 and _explore_rounds >= _nudge_at:
                        _explore_stage = 1
                        self._messages.append(
                            {"role": "user", "content": _EXPLORE_NUDGE}
                        )
                        log.info(
                            "explore_budget_nudge",
                            rounds=_explore_rounds,
                            budget=self._explore_budget,
                        )
                    elif (
                        _explore_stage == 1
                        # _tool_round (not the no-edit streak) drives the
                        # force: it must key off remaining cap headroom.
                        and _tool_round >= _force_at
                        and _has_file_edit
                        and os.environ.get(_EXPLORE_FORCE_EDIT_ENV, "1") != "0"
                    ):
                        _explore_stage = 2
                        self._messages.append(
                            {"role": "user", "content": _EXPLORE_FORCE_MSG}
                        )
                        _force_edit_tool = True
                        log.info(
                            "explore_budget_force_edit", rounds=_explore_rounds
                        )

            from rune.agent.browser_context import compact_browser_history

            retrieval = self._retrieval_state() if self._retrieval_state else None
            progress = (getattr(retrieval, "retrieval_acceptance", None) or {}).get("progress")
            self._messages = compact_browser_history(self._messages, retrieval_progress=progress)

            if _is_last_round:
                break

        # Recheck edited files against the original test set before accepting the run.
        if (
            getattr(self, "_vos_edited_paths", None)
            and os.environ.get(_VOS_EXEC_ENV, "1") != "0"
        ):
            _final = await _run_stop_check(
                self._workspace_root, self._vos_edited_paths,
                getattr(self, "_vos_pretest_files", None),
            )
            if _final is not None:
                _fcmd, _fout, _frc = _final
                self._record_mechanical_check(_fcmd, _fout, _frc)
                log.info("final_check_executed", cmd=_fcmd, rc=_frc)

    def _record_mechanical_check(self, command: str, output: str, returncode: int) -> None:
        _MECH_CHECK.set("fail" if returncode else "pass")
        if self._verification_callback is not None:
            self._verification_callback(command, returncode == 0, output)

    _TOOL_GROUPS: dict[str, str] = {
        "browser_act": "browser", "browser_navigate": "browser",
        "browser_observe": "browser", "browser_find": "browser",
        "browser_extract": "browser", "browser_batch": "browser",
        "browser_screenshot": "browser", "browser_open": "browser",
        "browser_discover_apis": "browser",
    }

    _READ_ONLY_TOOLS: frozenset[str] = frozenset({
        "file_read", "file_list", "file_search", "grep", "glob",
        "code_analyze", "code_search", "code_symbols", "project_map",
        "web_search", "web_fetch", "memory_search", "think",
    })
    _MAX_CONCURRENT_TOOLS: int = 5

    async def _execute_tool_batch(
        self, tc_list: list[dict[str, Any]],
    ) -> None:
        """Execute tool calls with read-only batching.

        Consecutive read-only tools run concurrently (up to 5).
        Write/execute tools run one at a time.
        """
        import asyncio as _aio

        # Partition into batches
        batches: list[tuple[bool, list[dict[str, Any]]]] = []
        for tc in tc_list:
            name = tc["function"]["name"]
            is_ro = name in self._READ_ONLY_TOOLS
            if name == "web_fetch":
                try:
                    args = json.loads(tc["function"].get("arguments") or "{}")
                    is_ro = isinstance(args, dict) and str(args.get("method") or "GET").upper() in {"GET", "HEAD"}
                except (ValueError, TypeError):
                    is_ro = False
            if batches and batches[-1][0] == is_ro and is_ro:
                batches[-1][1].append(tc)
            else:
                batches.append((is_ro, [tc]))

        # Answer every tool_call_id before appending nudges, as OpenAI requires.
        deferred_nudges: list[str] = []
        attempted: list[tuple[str, str | ToolOutput]] = []
        batch_failure_seen = False
        write_exec_cap = _env_int(_BENCH_MAX_WRITE_EXEC_PER_TURN_ENV)
        write_exec_count = 0

        for is_concurrent, batch in batches:
            if batch_failure_seen or getattr(self, "_task_blocked", ""):
                for tc_data in batch:
                    fn = tc_data["function"]["name"]
                    tc_id = tc_data["id"]
                    self._messages.append({
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "content": _skipped_after_batch_failure_message(fn),
                    })
                continue

            if is_concurrent and len(batch) > 1:
                async def _run_one(tc_data: dict[str, Any]) -> tuple[str, str, dict[str, Any], str | ToolOutput]:
                    fn = tc_data["function"]["name"]
                    args_str = tc_data["function"]["arguments"]
                    tc_id = tc_data["id"]
                    try:
                        args = json.loads(args_str) if args_str else {}
                    except (json.JSONDecodeError, TypeError):
                        args = None
                    policy_args = deepcopy(args)
                    if self._policy.should_block_tool(fn, policy_args):
                        res = f"{BLOCKED_PREFIX} {fn} repeated the same arguments too many times. Inspect the result before retrying."
                    else:
                        res = await self._execute_tool(fn, args)
                    return tc_id, fn, policy_args, res

                _sem = _aio.Semaphore(self._MAX_CONCURRENT_TOOLS)

                async def _limited(tc_data: dict[str, Any], sem: _aio.Semaphore = _sem) -> tuple[str, str, dict[str, Any], str | ToolOutput]:
                    async with sem:
                        return await _run_one(tc_data)

                results = await _aio.gather(*[_limited(tc) for tc in batch])
                for tc_id, fn, policy_args, res in results:
                    self._messages.append({
                        "role": "tool", "tool_call_id": tc_id, "content": tool_content(res),
                    })
                    batch_failure_seen |= _looks_like_tool_failure(res)
                    attempted.append((fn, res))
                    nudge = self._policy.record_tool_call(fn, policy_args)
                    if nudge:
                        deferred_nudges.append(nudge)
            else:
                # Run serially (write tools or single read)
                for tc_data in batch:
                    fn = tc_data["function"]["name"]
                    args_str = tc_data["function"]["arguments"]
                    tc_id = tc_data["id"]
                    if batch_failure_seen or getattr(self, "_task_blocked", ""):
                        self._messages.append({
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "content": _skipped_after_batch_failure_message(fn),
                        })
                        continue
                    is_write_exec = fn in _WRITE_EXEC_TOOLS
                    if (
                        write_exec_cap is not None
                        and is_write_exec
                        and write_exec_count >= write_exec_cap
                    ):
                        self._messages.append({
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "content": _skipped_after_write_exec_cap_message(fn, write_exec_cap),
                        })
                        log.info("bench_write_exec_cap_skip", tool=fn, cap=write_exec_cap)
                        continue
                    if is_write_exec:
                        write_exec_count += 1
                    try:
                        args = json.loads(args_str) if args_str else {}
                    except (json.JSONDecodeError, TypeError):
                        args = None
                    if self._guided and isinstance(args, dict):
                        _redirected = _redirect_edit_to_write(fn, args)
                        if _redirected != fn:
                            fn = _redirected
                            log.info("guided_edit_to_write_redirect")
                    policy_args = deepcopy(args)
                    if self._policy.should_block_tool(fn, policy_args):
                        res = f"{BLOCKED_PREFIX} {fn} repeated the same arguments too many times. Inspect the result before retrying."
                        log.warning("policy_tool_blocked", tool=fn)
                    else:
                        res = await self._execute_tool(fn, args)
                    self._messages.append({
                        "role": "tool", "tool_call_id": tc_id, "content": tool_content(res),
                    })
                    attempted.append((fn, res))
                    args = args if isinstance(args, dict) else {}
                    # The check verdict is recorded whichever way it went —
                    # the failing case is the one the end-of-run gate exists
                    # for, and the success-only block below never sees it.
                    if fn == "bash_execute" and _is_test_command(
                        str(args.get("command", ""))
                    ):
                        _MECH_CHECK.set(
                            "fail" if _looks_like_tool_failure(res) else "pass"
                        )
                    # Neither a glob delete nor a file removed one at a time
                    # says anything about what is left. Remember where the
                    # run struck, so the end of it can look.
                    if not _looks_like_tool_failure(res):
                        if fn == "bash_execute":
                            from rune.agent.reobservation import bulk_targets

                            _bulk = bulk_targets(
                                str(args.get("command", "")), self._workspace_root
                            )
                            if _bulk:
                                if not hasattr(self, "_reobs_dirs"):
                                    self._reobs_dirs = set()
                                self._reobs_dirs |= _bulk
                        elif fn == "file_delete":
                            from rune.agent.reobservation import mutation_dir

                            _md = mutation_dir(
                                str(args.get("path", "")), self._workspace_root
                            )
                            if _md:
                                if not hasattr(self, "_reobs_removed"):
                                    self._reobs_removed = {}
                                self._reobs_removed[_md] = (
                                    self._reobs_removed.get(_md, 0) + 1
                                )
                    if is_write_exec and not _looks_like_tool_failure(res):
                        self._action_ok = True  # a real action succeeded
                        # Verify-on-stop bookkeeping: edits arm the reminder,
                        # a test-runner bash command satisfies it.
                        if fn in _EDIT_TOOLS:
                            _vp = args.get("path") or args.get("file_path")
                            if _vp and _vos_arms_for(_vp):
                                self._vos_edited = True
                                if not hasattr(self, "_vos_edited_paths"):
                                    self._vos_edited_paths = set()
                                if not self._vos_edited_paths:
                                    # Which test files exist BEFORE the work
                                    # starts editing. Only these can answer
                                    # for it at the end.
                                    from rune.agent.rejection_sampler import (
                                        _enumerate_test_files,
                                    )
                                    self._vos_pretest_files = set(
                                        _enumerate_test_files(self._workspace_root)
                                    )
                                self._vos_edited_paths.add(str(_vp))
                            elif not _vp:
                                self._vos_edited = True
                        elif fn == "bash_execute" and _is_test_command(
                            str(args.get("command", ""))
                        ):
                            self._vos_edited = False
                    nudge = self._policy.record_tool_call(fn, policy_args)
                    if nudge:
                        deferred_nudges.append(nudge)
                    batch_failure_seen |= _looks_like_tool_failure(res)

        if attempted:
            # A round with an executed tool still made progress, even if another call was rejected.
            fn, res = next((item for item in attempted if not isinstance(item[1], RejectedToolResult)), attempted[-1])
            if stopped := self._policy.record_result(fn, res):
                self._task_blocked = stopped
        deferred_nudges.extend(getattr(self, "_read_notices", []))
        self._read_notices = []
        for nudge_text in dict.fromkeys(deferred_nudges):
            self._messages.append({"role": "user", "content": nudge_text})
            log.info("policy_tool_loop_nudge")

    def _ledger(self) -> Any:
        """Artifact ledger for this run, seeded from the user's request."""
        from rune.agent.provenance import ArtifactLedger, provenance_enabled

        if not provenance_enabled():
            return None
        if getattr(self, "_artifact_ledger", None) is None:
            if not self._role_decisions.matches(self._request, self._workspace_root):
                from rune.agent.role_decisions import RoleDecisions

                self._role_decisions = RoleDecisions(self._request, self._workspace_root)
            self._artifact_ledger = ArtifactLedger.for_request(
                self._request, root=self._workspace_root,
            )
            self._artifact_request = self._request
            hints = getattr(self, "_artifact_role_hints", None)
            if hints is not None:
                self._role_decisions.remember(hints.matching_roles(self._request))
            roles = self._role_decisions.roles
            self._apply_artifact_roles(self._artifact_ledger, roles)
            if roles:
                log.info("artifact_roles_reused", count=len(roles))
            log.info("artifact_ledger_init",
                     referenced=sorted(self._artifact_ledger.referenced)[:10])
        return self._artifact_ledger

    def _start_artifact_role_classification(self) -> None:
        """Classify remaining files alongside the first model response."""
        ledger = self._ledger()
        if ledger is None or ledger.referenced <= ledger.roles.keys():
            return
        if getattr(self, "_artifact_roles_tried", False):
            return
        if getattr(self, "_artifact_roles_task", None) is not None:
            return
        import asyncio as _aio
        self._artifact_roles_task = _aio.create_task(self._classify_artifact_roles())

    async def _close_artifact_roles(self) -> None:
        import asyncio as _aio

        pending = getattr(self, "_artifact_roles_task", None)
        if pending is None:
            return
        if not pending.done():
            pending.cancel()
        results = await _aio.gather(pending, return_exceptions=True)
        self._artifact_roles_task = None
        for result in results:
            if isinstance(result, Exception):
                log.debug("artifact_role_task_error", error=type(result).__name__)

    async def _classify_artifact_roles(self) -> None:
        """Wait for file roles before a tool can write a missing input.

        Successful decisions are shared by correction streams in this request.
        A failed lookup can be retried; filesystem evidence is never cached here.
        """
        import asyncio as _aio
        pending = getattr(self, "_artifact_roles_task", None)
        if pending is not None and _aio.current_task() is not pending:
            try:
                await _aio.shield(pending)
            except Exception as exc:
                log.debug("artifact_role_task_error", error=type(exc).__name__)
            return
        ledger = self._ledger()
        if ledger is None or ledger.referenced <= ledger.roles.keys():
            return
        if getattr(self, "_artifact_roles_tried", False):
            return
        self._artifact_roles_tried = True
        from rune.agent.provenance import classify_roles
        roles = await classify_roles(
            getattr(self, "_artifact_request", ""),
            sorted(ledger.referenced - ledger.roles.keys()),
            self._provider_extra.get("_rune_source_model", self._model), None,
        )
        self._role_decisions.remember(roles)
        self._apply_artifact_roles(ledger, roles)

    def _apply_artifact_roles(self, ledger: Any, roles: dict[str, str]) -> None:
        roles = {name: role for name, role in roles.items()
                 if name in ledger.referenced and name not in ledger.roles
                 and role in {"input", "output", "preserve"}}
        if roles:
            ledger.roles.update(roles)
            for name, paths in ledger.requested_paths.items():
                if roles.get(name) != "input":
                    continue
                for path in paths:
                    if "/" in path and not ledger.resolve_path(path).exists():
                        ledger.record_read(path, False)
            log.info("artifact_roles", roles=roles)
            from pathlib import Path as _FsPath

            from rune.agent.postconditions import derive
            self._postconditions = [*getattr(self, "_postconditions", []),
                                    *derive(roles, _FsPath(self._workspace_root))]

    def _revert_circumvented_writes(self) -> str:
        """Undo a refused artifact that appeared anyway.

        Blocking the write tool only closes one door: the same file can be
        produced by a shell redirect. Rather than trying to recognise every
        way a command can write (a losing game — flags, variables and
        redirects defeat any pattern), this checks the one thing that
        matters after the fact: did a path we explicitly refused come into
        existence? If so it was not found, it was authored, so it goes.
        """
        from pathlib import Path as _PathT

        from rune.agent.provenance import circumvented_note

        ledger = self._ledger()
        if ledger is None:
            return ""
        # Only paths this run positively saw to be missing — and of those,
        # only the ones whose creation would be fabrication. Checking whether
        # an OUTPUT already exists is the normal first step of producing it,
        # and its later appearance is the task succeeding, not a guard being
        # circumvented: a signed report was once trashed here moments after
        # the agent generated it correctly, because it had probed for the
        # file first. is_phantom carries the role distinction already.
        candidates = set(ledger.refused) | {
            k for k in ledger.known_absent if ledger.is_phantom(k)
        }
        if not candidates:
            return ""
        notes: list[str] = []
        for name in sorted(candidates):
            p = _PathT(ledger.observed_paths.get(name, self._workspace_root + "/" + name))
            if not p.exists():
                continue
            try:
                from rune.safety.recoverable import move_to_trash
                move_to_trash(p)
            except OSError:
                continue
            # Reading back a file the run just authored would otherwise
            # stand as proof it was there all along, and the next write
            # would sail through. Removing the file removes that proof.
            ledger.read_ok.discard(name)
            ledger.refused.add(name)
            ledger.known_absent.add(name)
            log.info("phantom_write_reverted", path=name)
            notes.append(circumvented_note(name))
        return "\n".join(notes)

    def _unmet_postconditions(self) -> list[str]:
        conds = getattr(self, "_postconditions", None)
        if not conds:
            return []
        from pathlib import Path as _FsPath

        from rune.agent.postconditions import check
        return check(conds, _FsPath(self._workspace_root))

    def _unresolved_artifacts(self) -> list[str]:
        ledger = self._ledger()
        return ledger.unresolved() if ledger is not None else []

    def _phantom_write_check(self, name: str, params: dict[str, Any]) -> str | None:
        """Refuse to author a file the request treated as already existing."""
        from rune.agent.provenance import (
            _WRITE_TOOLS,
            path_exists,
            phantom_write_error,
        )

        if name not in _WRITE_TOOLS:
            return None
        ledger = self._ledger()
        if ledger is None:
            return None
        target = params.get("path") or params.get("file_path") or ""
        if not target or path_exists(str(target), self._workspace_root):
            return None
        if not ledger.is_phantom(str(target)):
            return None
        import os as _os
        _name = _os.path.basename(str(target))
        ledger.refused.add(_name)
        ledger.observed_paths[_name] = str(ledger.resolve_path(str(target)))
        log.info("phantom_write_blocked", path=str(target))
        return phantom_write_error(_name)

    def _record_provenance(
        self, name: str, params: dict[str, Any], result: str
    ) -> None:
        """Record file existence and tool results in the artifact ledger."""
        # App identifiers and UI input are not workspace file lookups.
        if name.startswith("desktop_"):
            return
        from rune.agent.provenance import (
            _READ_TOOLS,
            _WRITE_TOOLS,
            path_exists,
        )

        ledger = self._ledger()
        if ledger is None:
            return
        target = params.get("path") or params.get("file_path") or ""
        if name not in _WRITE_TOOLS:
            try:
                ledger.record_lookup(json.dumps(params, ensure_ascii=False))
            except (TypeError, ValueError):
                ledger.record_lookup(str(params))
        if name in _READ_TOOLS and target:
            # Whether the read found anything is a question about the
            # filesystem, not about how the tool phrased its answer.
            exists = path_exists(str(target), self._workspace_root)
            ledger.record_read(
                str(target), exists and not _looks_like_tool_failure(result), missing=not exists,
            )
        if name in _WRITE_TOOLS and target:
            ledger.record_write(str(target), path_exists(str(target), self._workspace_root))

    def _recovery_tools(self) -> set[str] | None:
        required = self._tool_recovery() if self._tool_recovery else None
        return required or (self._tool_catalog.recovery_tools() if self._tool_catalog else None)

    @controlled_tool
    async def _execute_tool(self, name: str, params: dict[str, Any]) -> str | ToolOutput:
        """Dispatch through the tool's guards and state-aware read cache."""
        if not isinstance(params, dict):
            return RejectedToolResult("[ERROR] Tool arguments must be a JSON object. No action was executed.", "invalid_arguments")
        # The optional reasoning field is not a tool argument.
        params.pop("think", None)
        if self._tool_catalog is not None and name not in self._tool_catalog.loaded:
            if name not in self._tool_catalog.all:
                if not self._tool_catalog.recovery_tools():
                    self._tool_catalog.lookup_required = True
                next_step = ("Use tool_search to select an actual tool before continuing."
                             if self._tool_catalog.lookup_required else
                             "Use only: " + ", ".join(sorted(self._tool_catalog.recovery_tools())) + ".")
                loaded = ", ".join(sorted(self._tool_catalog.loaded)[:32])
                return RejectedToolResult(
                    f"[ERROR] Tool {name} does not exist. Parameter schemas are not callable tools. "
                    f"{next_step} Loaded names: {loaded}. No action was executed.",
                    "unknown_tool",
                )
            error = f"[ERROR] Tool {name} is not loaded. Use tool_search with its exact name first. No action was executed."
            reject = getattr(self._tool_lookup.get(name), "_rune_reject", None)
            if reject is not None:
                await reject(params, error)
            return RejectedToolResult(error, "tool_not_loaded")

        recovery = self._recovery_tools()
        if recovery and name not in recovery:
            self._recovery_rejections += 1
            if self._recovery_rejections >= 3:
                self._task_blocked = "The model repeatedly skipped required recovery. The task remains unfinished."
            return "[BLOCKED] Required recovery is pending. Use only: " + ", ".join(sorted(recovery)) + "."
        self._recovery_rejections = 0

        # A failed browser action must leave observation tools available.
        _group = "" if name.startswith("browser_") else self._TOOL_GROUPS.get(name, "")

        _MAX_FAILS = 3
        failure_key = name
        if name == "web_search" or (name == "web_fetch" and str(params.get("method", "GET")).upper() == "GET"):
            # Count failures per request so other sources and filters remain available.
            encoded = json.dumps(params, sort_keys=True, ensure_ascii=False, default=str).encode()
            failure_key += ":" + hashlib.sha256(encoded).hexdigest()[:24]

        if _group and _group in self._blocked_groups:
            return (
                    f"[BLOCKED] {_group} tools disabled after repeated failures. "
                    f"Use web_search or web_fetch instead."
            )

        if self._tool_fail_streak.get(failure_key, 0) >= _MAX_FAILS:
            recovery = self._recovery_tools()
            if recovery and name in recovery and name == "table_requirements":
                self._task_blocked = f"The required {name} check repeatedly failed. The result could not be verified."
                return self._task_blocked
            if _group:
                self._blocked_groups.add(_group)
                return (
                    f"[BLOCKED] {name} failed {_MAX_FAILS} times. "
                    f"All {_group} tools disabled. Use web_search instead."
                )
            return (
                f"[BLOCKED] This {name} request failed {_MAX_FAILS} times. "
                "Change the source or arguments, or report the unresolved requirement."
            )

        func = self._tool_lookup.get(name)
        if func is None:
            return RejectedToolResult(f"Error: unknown tool '{name}'. No action was executed.", "unknown_tool")

        # Settled before the first tool runs, not just before a write: the
        # file can be authored by a shell command that never touches the
        # write tools, and the revert needs the classification to exist by
        # then. Self-guarded, so this costs one call per run at most.
        await self._classify_artifact_roles()
        ledger = self._ledger()
        if ledger is not None and ledger.known_absent & set(ledger.unresolved()):
            target = params.get("path") or params.get("file_path") or params.get("directory")
            if (target and name in self._READ_ONLY_TOOLS | {"document_read"}
                    and not ledger._within_root(str(target))):
                return (
                    "BLOCKED: a required input is missing in the selected workspace. "
                    "Do not search unrelated directories for a replacement. "
                    "Report the missing input and ask the user for its location."
                )
        _phantom = self._phantom_write_check(name, params)
        if _phantom:
            return _phantom

        try:
            control = current_control()
            if control is not None:
                control.check()
            if self._tool_catalog is not None and name != "tool_search" and name in self._tool_catalog.loaded:
                self._tool_catalog.reset_recovery()
            result = await func(**params)
            if isinstance(result, RejectedToolResult):
                return result

            if isinstance(result, ReadToolResult):
                counts = getattr(self, "_cached_read_counts", {})
                seen = getattr(self, "_seen_cached_reads", set())
                if result.evidence_key not in seen:
                    # New evidence resets the repeat count.
                    counts.clear()
                    seen.add(result.evidence_key)
                self._seen_cached_reads = seen
                count = counts[result.evidence_key] = counts.get(result.evidence_key, 0) + 1
                self._cached_read_counts = counts
                if count == 1 and result.raw:
                    notices = getattr(self, "_read_notices", [])
                    notices.append("file_read succeeded and returned the complete raw file. Path and line markers were intentionally omitted; an annotated reread is not a verification step.")
                    self._read_notices = notices
                if count >= 2:
                    notices = getattr(self, "_read_notices", [])
                    notices.append(
                        "This read returned unchanged evidence again. Reuse that evidence, "
                        "read a different file or range if needed, or perform the next action or verification."
                    )
                    self._read_notices = notices
                if count >= 4:
                    self._task_blocked = "The model kept requesting unchanged cached results instead of progressing."
            elif not _looks_like_tool_failure(str(result)):
                self._cached_read_counts = {}
                self._seen_cached_reads = set()
            result_str = str(result) if result is not None else ""
            if name == "task_blocked":
                from rune.capabilities.blocked import blocked_reason
                _why = blocked_reason()
                if _why:
                    self._task_blocked = result_str or _why
                    log.info("abstain_invoked")
            _reverted = self._revert_circumvented_writes()
            if _reverted:
                result_str += "\n" + _reverted
            self._record_provenance(name, params, "" if isinstance(result, ReadToolResult) else result_str)
            is_failure = not isinstance(result, ReadToolResult) and _looks_like_tool_failure(result_str)
            if is_failure:
                streak = self._tool_fail_streak.get(failure_key, 0) + 1
                self._tool_fail_streak[failure_key] = streak
                if streak == 2 and name == "browser_act":
                    result_str += (
                        "\n\nRead the current page before another action. "
                        "An old reference must not be replaced by a guessed target."
                    )
                # Block entire group immediately when threshold reached
                if streak >= _MAX_FAILS and _group:
                    self._blocked_groups.add(_group)
            else:
                self._tool_fail_streak.pop(failure_key, None)
                if name in {"browser_observe", "browser_navigate", "browser_open"}:
                    self._tool_fail_streak.pop("browser_act", None)
                    self._tool_fail_streak.pop("browser_batch", None)
                if name in {"desktop_observe", "desktop_open"}:
                    self._tool_fail_streak.pop("desktop_act", None)
            if isinstance(result, ReadToolResult) and not _reverted:
                return result
            return result.with_text(result_str) if isinstance(result, ToolOutput) else result_str
        except Exception as exc:
            streak = self._tool_fail_streak.get(failure_key, 0) + 1
            self._tool_fail_streak[failure_key] = streak
            if streak >= _MAX_FAILS and _group:
                self._blocked_groups.add(_group)
            return f"Error executing {name}: {exc}"

    def _update_usage(self, usage: Any) -> None:
        """Extract token counts; parse native advisor events when beta is active."""
        from rune.llm.usage import merge_usage, token_counts

        counts = token_counts(usage)
        if counts is not None:
            previous = self._round_usage
            self._round_usage = merge_usage(previous, counts)
            for key in ("input_tokens", "output_tokens", "cached_input_tokens", "cache_write_tokens", "reasoning_tokens"):
                delta = self._round_usage[key] - (previous[key] if previous else 0)
                setattr(self._usage, key, getattr(self._usage, key) + delta)
        self._usage.prompt_tokens = self._usage.input_tokens
        self._usage.completion_tokens = self._usage.output_tokens
        if self._extra_headers.get("anthropic-beta"):
            from rune.agent.advisor.native_tool import (
                extract_synthetic_events_from_usage,
            )
            synthetic = extract_synthetic_events_from_usage(usage)
            if synthetic:
                self._native_advisor_events.extend(synthetic)

    def native_advisor_events(self) -> list[dict[str, Any]]:
        return list(self._native_advisor_events)

    def usage(self) -> StreamUsage:
        """Return accumulated token usage."""
        return self._usage

    async def get_output(self) -> str:
        """Return the full collected text output."""
        return self._collected_text

    def all_messages(self) -> list[dict[str, Any]]:
        """Return the full message history (system + conversation)."""
        return list(self._messages)


# LiteLLMAgent - mirrors PydanticAI Agent interface

_RAMBLE_MIN_CHARS = 8_000
_RAMBLE_KEEP = 2_000


def rambling(text: str) -> bool:
    """A long reply whose recent text keeps restating itself.

    Measured: looping replies compress to 0.03-0.11 of their size, while tables, CSV and code stay
    at 0.20 or more, so only a reply already past 8,000 characters is judged.
    """
    import zlib

    if len(text) < _RAMBLE_MIN_CHARS:
        return False
    tail = text[-4_000:].encode()
    return len(zlib.compress(tail, 9)) / len(tail) < 0.13


def _ramble_note() -> str:
    try:
        from rune.config import get_config

        korean = get_config().general.locale.split("-", 1)[0] == "ko"
    except Exception:  # The note is a courtesy; never fail the reply over it.
        korean = False
    return ("\n\n[모델이 같은 내용을 반복해서 이후 응답을 잘랐습니다.]" if korean
            else "\n\n[The rest of this reply was cut because the model kept repeating itself.]")


def repeated_tail_start(text: str, *, min_unit: int = 20, max_unit: int = 400, min_repeats: int = 4,
                        min_span: int = 600) -> int | None:
    """Where a reply starts looping on one passage: the end of its first copy, or None.

    Judged on character structure only, so it works for any language; a unit needs at least three
    distinct letters or digits so separator lines and padding never count as a loop.
    """
    for size in range(min_unit, max_unit + 1):
        if size * min_repeats > len(text):
            break
        unit = text[-size:]
        if text[-size * min_repeats:] != unit * min_repeats:
            continue
        if len({char for char in unit if char.isalnum()}) < 3:
            continue
        start = len(text) - size * min_repeats
        while start >= size and text[start - size:start] == unit:
            start -= size
        if len(text) - start >= min_span:
            return start + size
    return None


class LiteLLMAgent:
    """Drop-in replacement for ``pydantic_ai.Agent``.

    Usage identical to PydanticAI::

        agent = LiteLLMAgent(model="openai:gpt-5.2", system_prompt="...", tools=[...])
        async with agent.run_stream(goal, message_history=msgs, usage_limits=limits) as stream:
            async for delta in stream.stream_text(delta=True):
                print(delta)
            messages = stream.all_messages()
    """

    def __init__(
        self,
        model: str,
        *,
        system_prompt: str = "",
        tools: list[Any] | None = None,
        max_tokens: int = 16_384,
        temperature: float = 0.0,
        max_tool_rounds: int = 10,
        tool_call_policy: Any = None,
        extra_headers: dict[str, str] | None = None,
        explore_budget: int = 0,
        deferred_tools: set[str] | None = None,
        compact_tools: bool = False,
        reserve_answer: bool = False,
        reserve_answer_at_round_limit: bool = True,
        retrieval_state: Callable[[], Any] | None = None,
        default_reasoning_effort: str | None = None,
    ) -> None:
        self._model, self._provider_extra = _resolve_litellm_model(model)
        self._base_system_prompt = system_prompt
        self._deferred_tools = frozenset(deferred_tools or ())
        self._compact_tools = compact_tools
        self.update_tools(tools or [])
        self._requested_max_tokens = max_tokens
        self._max_tokens = _clamp_max_tokens(self._model, max_tokens)
        # Best-of runs can raise the temperature to vary later attempts.
        _t_override = os.environ.get("RUNE_TEMPERATURE", "").strip()
        if _t_override:
            try:
                temperature = float(_t_override)
            except ValueError:
                log.debug("temperature_override_invalid", value=_t_override[:16])
        self._temperature = temperature
        self._max_tool_rounds = max_tool_rounds
        self._explore_budget = explore_budget
        self._reserve_answer = reserve_answer
        self._reserve_answer_at_round_limit = reserve_answer_at_round_limit
        self._retrieval_state = retrieval_state
        self._default_reasoning_effort = default_reasoning_effort
        self._extra_headers: dict[str, str] = dict(extra_headers or {})
        self._last_stream_result: StreamResult | None = None
        if tool_call_policy is None:
            from rune.agent.tool_call_policy import ToolCallPolicy
            tool_call_policy = ToolCallPolicy()
        self._policy = tool_call_policy

    @asynccontextmanager
    async def run_stream(
        self,
        goal: str,
        *,
        message_history: list[Any] | None = None,
        usage_limits: Any = None,
        workspace_root: str = "",
        artifact_roles: ArtifactRoleHints | None = None,
        role_decisions: RoleDecisions | None = None,
        verification_callback: Callable[[str, bool, str], Any] | None = None,
        verification_state: Callable[[], Any] | None = None,
        tool_recovery: Callable[[], set[str] | None] | None = None,
        require_verification: bool = True,
        request_deadline: float | None = None,
    ) -> AsyncIterator[StreamResult]:
        """Start a streaming run with the supplied conversation history."""
        messages: list[dict[str, Any]] = []

        if self._system_prompt:
            messages.append({"role": "system", "content": self._system_prompt})

        # Append history (convert PydanticAI messages to dicts if needed)
        # Skip system messages from history; we already prepended our own.
        if message_history:
            for msg in message_history:
                if isinstance(msg, dict):
                    if msg.get("role") == "system":
                        continue  # Avoid duplicating system prompt
                    messages.append(msg)
                else:
                    # PydanticAI message object - extract role + content
                    role = getattr(msg, "role", "user")
                    if role == "system":
                        continue
                    content = getattr(msg, "content", str(msg))
                    messages.append({"role": role, "content": content})

        # Append goal as user message, but only if it's not already
        # the last user message in history (prevents duplication when
        # the outer loop calls run_stream() on every step).
        _dominated_by_history = False
        if message_history:
            # Check if the conversation already contains the goal
            for msg in reversed(messages):
                role = msg.get("role", "") if isinstance(msg, dict) else ""
                if role == "user":
                    content = msg.get("content", "") if isinstance(msg, dict) else ""
                    # content may be a multimodal part list (goal + attachments);
                    # compare its text so the goal isn't appended a second time.
                    if content_text(content) == goal:
                        _dominated_by_history = True
                    break  # Only check the most recent user message

        if not _dominated_by_history:
            messages.append({"role": "user", "content": goal})

        request_limit = 1_000_000
        response_limit = self._max_tokens
        if usage_limits is not None:
            request_limit = getattr(usage_limits, "request_tokens_limit", request_limit)
            response_limit = getattr(usage_limits, "response_tokens_limit", response_limit)

        stream_result = StreamResult(
            model=self._model,
            messages=messages,
            tool_schemas=self._tool_schemas,
            tool_lookup=self._tool_lookup,
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            request_tokens_limit=request_limit,
            response_tokens_limit=response_limit,
            max_tool_rounds=self._max_tool_rounds,
            tool_call_policy=self._policy,
            provider_extra=self._provider_extra,
            extra_headers=self._extra_headers,
            explore_budget=self._explore_budget,
            workspace_root=workspace_root,
            request=goal,
            artifact_roles=artifact_roles,
            role_decisions=role_decisions,
            verification_callback=verification_callback,
            verification_state=verification_state,
            tool_recovery=tool_recovery,
            require_verification=require_verification,
            request_deadline=request_deadline,
            tool_catalog=self._tool_catalog,
            reserve_answer=self._reserve_answer,
            reserve_answer_at_round_limit=self._reserve_answer_at_round_limit,
            retrieval_state=self._retrieval_state,
            default_reasoning_effort=self._default_reasoning_effort,
        )
        self._last_stream_result = stream_result

        try:
            yield stream_result
        finally:
            from rune.agent.timing import close_stream

            try:
                await close_stream(stream_result._stream)
            finally:
                await stream_result._close_artifact_roles()

    def native_advisor_events(self) -> list[dict[str, Any]]:
        if self._last_stream_result is None:
            return []
        return self._last_stream_result.native_advisor_events()

    def update_model(self, model: str) -> None:
        """Switch the underlying model (used by failover)."""
        self._model, self._provider_extra = _resolve_litellm_model(model)
        self._max_tokens = _clamp_max_tokens(
            self._model, self._requested_max_tokens,
        )

    def update_tools(self, tools: list[Any]) -> None:
        """Replace the available tools and rebuild their schemas."""
        from rune.agent.tool_catalog import ToolCatalog

        self._tools = tools
        self._tool_schemas = tools_to_openai_schema(tools)
        self._tool_lookup = _build_tool_lookup(tools)
        self._tool_catalog = None
        self._system_prompt = self._base_system_prompt
        deferred = {name.replace(".", "__") for name in self._deferred_tools}
        has_deferred = any(tool.get("type") == "function" and tool["function"]["name"] in deferred
                           for tool in self._tool_schemas)
        large_catalog = ToolCatalog.needed(self._tool_schemas)
        if os.environ.get("RUNE_TOOL_SEARCH", "1") != "0" and (large_catalog or has_deferred):
            from rune.agent.prompts import PROMPT_BROWSER, PROMPT_TABLE

            initial = None
            if self._compact_tools or not large_catalog:
                initial = {tool["function"]["name"] for tool in self._tool_schemas
                           if tool.get("type") == "function"} - deferred
            catalog = ToolCatalog(self._tool_schemas, deferred_tools=deferred, initial_tools=initial)
            # Small toolsets may cost less without discovery.
            if self._compact_tools or len(json.dumps(catalog.schemas, ensure_ascii=False)) < len(json.dumps(self._tool_schemas, ensure_ascii=False)):
                self._tool_catalog = catalog
                self._tool_schemas = catalog.schemas
                self._tool_lookup["tool_search"] = catalog.search
                self._system_prompt = self._system_prompt.replace(PROMPT_BROWSER, "").replace(PROMPT_TABLE, "")
