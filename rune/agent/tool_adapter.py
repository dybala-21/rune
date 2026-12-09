"""Expose capabilities as model tools with approval, cache and execution guards."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import time
from collections.abc import Awaitable, Callable, Coroutine
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from pydantic import ValidationError

from rune.agent.cognitive_cache import WEB_FETCH_DEFAULT_MAX_LENGTH, SessionToolCache
from rune.agent.tool_output import ToolOutput, output_for_model
from rune.capabilities.output_prefixes import (
    BASH_CMD_PREFIX,
    BASH_EXIT_PREFIX,
    BLOCKED_PREFIX,
    DENIED_PREFIX,
    ERROR_PREFIX,
    FILE_READ_PATH_PREFIX,
)
from rune.capabilities.registry import CapabilityRegistry, get_capability_registry
from rune.capabilities.types import CapabilityDefinition
from rune.safety.approval_context import approval_granted
from rune.safety.tool_policy import (
    _FILE_MUTATING_CAPABILITIES,
    _capability_asked_for_approval,
    _GuardianResult,
    _network_approval_request,
    _validate_with_guardian,
    approval_mode,
    is_mcp_write_operation,
)
from rune.types import CapabilityResult
from rune.utils.env import env_flag as _env_flag
from rune.utils.env import env_int as _env_int
from rune.utils.logger import get_logger

log = get_logger(__name__)


# ToolWrapper - lightweight replacement for PydanticAI Tool

@dataclass(slots=True)
class ToolWrapper:
    """Lightweight tool descriptor compatible with ``tools_to_openai_schema()``."""
    name: str
    description: str
    json_schema: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    function: Any = None  # async callable(**kwargs) -> str | ToolOutput


# Stall limits - frozen constant thresholds for stall detection

STALL_LIMITS: dict[str, Any] = {
    "fileRead": {
        "warning": 20,
        "hardStop": 30,
        "sameFile": 2,
    },
    "fileWrite": {
        "sameFile": 6,
    },
    "bash": {
        "consecutiveFailures": 8,
        "intentRepeat": 8,
        "errorSignature": 5,
        "intentFailure": 6,
    },
    "cycle": {
        "normal": 3,
        "devWorkflow": 6,
        "browser": 5,
    },
    "web": {
        "fetchWarning": 10,
        "fetchHardStop": 15,
        "searchWarning": 8,
        "searchHardStop": 12,
        "sameUrlRepeat": 2,
    },
    "browserFind": {
        "noMatchWarning": 3,
        "callWarning": 5,
        "noMatchHardStop": 6,
    },
    "expensive": {
        "count": 6,
        "slowCount": 3,
        "slowThresholdMs": 30_000,
    },
    "maxNudges": 5,
    "recentCallWindow": 8,
    "callHistoryWindow": 30,
}

# Multiplier applied when "extended" stall mode is active
EXTENDED_MULTIPLIER: float = 1.5

# Use a protocol to share stall state without circular imports from loop.py.

@runtime_checkable
class StallStateProtocol(Protocol):
    """Duck-typed stall state interface used by the tool adapter."""
    bash_stalled: bool
    bash_stalled_reason: str
    bash_stalled_intent: str
    file_read_exhausted: bool
    intent_repeat_count: int
    error_signature_counts: dict[str, int]
    web_fetch_count: int
    web_search_count: int
    browser_no_match_count: int
    web_fetch_urls: dict[str, int]
    recent_tool_calls: list[str]
    cycle_detected: bool

    def record_error(self, signature: str) -> None: ...


@dataclass(slots=True)
class StallState:
    """Provide minimal stall state when the full loop state is unavailable."""
    bash_stalled: bool = False
    bash_stalled_reason: str = ""
    bash_stalled_intent: str = ""
    file_read_exhausted: bool = False
    intent_repeat_count: int = 0
    error_signature_counts: dict[str, int] = field(default_factory=dict)
    web_fetch_count: int = 0
    web_search_count: int = 0
    browser_no_match_count: int = 0
    web_fetch_urls: dict[str, int] = field(default_factory=dict)
    recent_tool_calls: list[str] = field(default_factory=list)
    cycle_detected: bool = False

    def record_error(self, signature: str) -> None:
        self.error_signature_counts[signature] = self.error_signature_counts.get(signature, 0) + 1


# Effective limits with optional extension

def get_effective_stall_limits(extended: bool = False) -> dict[str, Any]:
    """Scale numeric stall limits recursively when extended mode is enabled."""
    if not extended:
        return dict(STALL_LIMITS)

    def _scale(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: _scale(v) for k, v in value.items()}
        if isinstance(value, (int, float)):
            return math.ceil(value * EXTENDED_MULTIPLIER)
        return value

    return {k: _scale(v) for k, v in STALL_LIMITS.items()}


# Tool wrapper options

@dataclass(slots=True)
class ToolAdapterOptions:
    """Options passed to :func:`build_tool_set`."""
    profile_name: str = ""
    # Resolve relative paths under this workspace; daemon runs must not inherit process cwd.
    workspace_root: str = ""
    enable_guardian: bool = True
    sandbox_policy: str = "balanced"
    cognitive_cache: SessionToolCache | None = None
    stall_state: Any = None  # StallState (loop.py) or StallStateProtocol
    step_counter: Callable[[], int] | None = None
    allowed_tools: list[str] | None = None
    on_tool_start: Callable[[str, dict[str, Any]], Coroutine[Any, Any, None]] | None = None
    prepare_tool: Callable[[str, dict[str, Any]], None] | None = None
    on_tool_end: Callable[[str, CapabilityResult], Coroutine[Any, Any, None]] | None = None
    approval_callback: Callable[[str, str], Awaitable[bool]] | None = None  # (capability, reason) -> approved
    approval_denied: bool = False
    approval_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    budget_percent: float = 0.0  # current budget consumption ratio (0.0-1.0)
    # Callable, not a bool: the in-run upshift turns the lane off mid-run.
    fast_lane_active: Callable[[], bool] | None = None
    web_fetch_default_max_length: int | None = None
    table_acceptance: Any = None


# Cap fast-lane fetches to the content needed for a simple lookup.
_FAST_LANE_FETCH_MAX_CHARS = 8_000


def _read_fetch_max(params: dict[str, Any]) -> int | None:
    """Effective maxLength, honoring both key spellings; None when absent."""
    raw = params.get("maxLength", params.get("max_length"))
    return int(raw) if raw is not None else None


def _write_fetch_max(params: dict[str, Any], value: int) -> None:
    params["maxLength"] = value
    params["max_length"] = value


def _cap_fast_lane_fetch(params: dict[str, Any]) -> dict[str, Any]:
    # Respect an explicit maxLength, including zero, up to the lane cap.
    current = _read_fetch_max(params)
    lane_max = (
        min(current, _FAST_LANE_FETCH_MAX_CHARS)
        if current is not None
        else _FAST_LANE_FETCH_MAX_CHARS
    )
    _write_fetch_max(params, lane_max)
    return params


_BASH_CAPABILITY = "bash_execute"

# Smart file expansion threshold (lines)
_SMART_EXPAND_MAX_LINES = 500

# Maximum tool output size (~30KB ≈ 7500 tokens)
MAX_TOOL_OUTPUT_CHARS = 30_000

_BENCH_STRICT_STATUS_MARKERS_ENV = "RUNE_BENCH_STRICT_STATUS_MARKERS"
_BENCH_BASH_TIMEOUT_CAP_MS_ENV = "RUNE_BENCH_BASH_TIMEOUT_CAP_MS"
_STRICT_STATUS_MARKER_RE = re.compile(
    r"(?im)^\s*([A-Z][A-Z0-9_]{1,64})\s*[:=]\s*([1-9]\d*)\s*$"
)
_STRICT_STATUS_MARKER_NAMES = frozenset({
    "CMP",
    "DIFF",
    "EXIT",
    "FULL_CMP",
    "SAMPLE_CMP",
    "SMOKE_CMP",
    "VERIFY_CMP",
})
_STRICT_STATUS_MARKER_SUFFIXES = (
    "_CMP",
    "_DIFF",
    "_EXIT",
    "_STATUS",
)


def _cap_benchmark_bash_timeout(params: dict[str, Any]) -> dict[str, Any]:
    cap_ms = _env_int(_BENCH_BASH_TIMEOUT_CAP_MS_ENV)
    if cap_ms is None:
        return params
    raw_timeout = params.get("timeout")
    if raw_timeout is None:
        return params
    try:
        timeout_ms = int(raw_timeout)
    except (TypeError, ValueError):
        return params
    if timeout_ms <= cap_ms:
        return params
    capped = dict(params)
    capped["timeout"] = cap_ms
    return capped


def _is_strict_status_marker(name: str) -> bool:
    marker = name.upper()
    return marker in _STRICT_STATUS_MARKER_NAMES or marker.endswith(_STRICT_STATUS_MARKER_SUFFIXES)


def _enforce_benchmark_status_markers(result: CapabilityResult) -> CapabilityResult:
    """Treat benchmark smoke-check status markers as failures when enabled."""
    if not result.success or not _env_flag(_BENCH_STRICT_STATUS_MARKERS_ENV):
        return result

    markers: list[str] = []
    for match in _STRICT_STATUS_MARKER_RE.finditer(result.output or ""):
        name = match.group(1).upper()
        if _is_strict_status_marker(name):
            markers.append(f"{name}:{match.group(2)}")

    if not markers:
        return result

    suggestions = list(result.suggestions)
    suggestions.extend(
        [
            "Make smoke checks exit non-zero when a comparison or status marker is non-zero.",
            "Use 'cmp -s actual expected || { echo mismatch; exit 1; }' instead of masking the failure with a final printf.",
        ]
    )
    metadata = dict(result.metadata)
    metadata["strictStatusMarkers"] = markers
    return CapabilityResult(
        success=False,
        output=result.output,
        error=(
            "Bash command reported non-zero benchmark status marker(s): "
            + ", ".join(markers)
        ),
        suggestions=suggestions,
        metadata=metadata,
    )


# build_tool_set

def build_tool_set(
    options: ToolAdapterOptions | None = None,
    registry: CapabilityRegistry | None = None,
) -> dict[str, Any]:
    """Wrap registry capabilities with schemas, approval, caching and stall tracking."""

    opts = options or ToolAdapterOptions()
    reg = registry or get_capability_registry()
    cache = opts.cognitive_cache

    # Use provided stall state or create one from loop.StallState
    stall = opts.stall_state
    if stall is None:
        try:
            from rune.agent.loop import StallState as _LoopStallState
            stall = _LoopStallState()
        except ImportError:
            # Minimal fallback if loop.py cannot be imported
            from dataclasses import dataclass as _dc
            from dataclasses import field as _f
            @_dc
            class _FallbackStall:
                bash_stalled: bool = False
                bash_stalled_reason: str = ""
                bash_stalled_intent: str = ""
                file_read_exhausted: bool = False
                intent_repeat_count: int = 0
                error_signature_counts: dict[str, int] = _f(default_factory=dict)
                web_fetch_count: int = 0
                web_search_count: int = 0
                browser_no_match_count: int = 0
                def record_error(self, sig: str) -> None:
                    self.error_signature_counts[sig] = self.error_signature_counts.get(sig, 0) + 1
            stall = _FallbackStall()

    tools: dict[str, Any] = {}
    from rune.computer.session import PREPARATION_TOOLS, current_desktop
    from rune.computer.session import TOOLS as DESKTOP_TOOLS
    desktop_mode = current_desktop() is not None
    if desktop_mode and not current_desktop().workspace_root:
        current_desktop().workspace_root = opts.workspace_root or os.getcwd()

    from rune.safety.task_inspection import inspection_blocker

    for cap in reg.list_all():
        if inspection_blocker(cap.name, {}) is not None:
            continue
        if desktop_mode and cap.name not in DESKTOP_TOOLS | PREPARATION_TOOLS:
            continue
        if not desktop_mode and cap.name.startswith("desktop_"):
            continue
        if opts.allowed_tools is not None and cap.name not in opts.allowed_tools:
            continue
        if not reg.is_allowed(cap.name):
            continue

        # Build a typed wrapper using the capability's parameters_model
        tool_obj = _build_typed_tool(
            cap_def=cap,
            opts=opts,
            reg=reg,
            cache=cache,
            stall=stall,
        )
        tools[cap.name] = tool_obj

    return tools


def _build_typed_tool(
    *,
    cap_def: CapabilityDefinition,
    opts: ToolAdapterOptions,
    reg: CapabilityRegistry,
    cache: SessionToolCache | None,
    stall: Any,  # StallState or StallStateProtocol
) -> Any:
    """Wrap a capability and its parameter schema for tools_to_openai_schema()."""
    cap_name = cap_def.name

    # Cache read approvals for this run. Recheck every write.
    _approved_network: set[str] = set()

    async def _execute(params: dict[str, Any]) -> str | Any:
        from rune.agent.tool_output import RejectedToolResult
        from rune.safety.task_inspection import inspection_blocker

        if blocker := inspection_blocker(cap_name, params):
            return RejectedToolResult(f"{BLOCKED_PREFIX} {blocker}", "task_inspection_read_only")
        from rune.computer.session import current_desktop
        desktop = current_desktop()
        current_step = opts.step_counter() if opts.step_counter else 0

        effective_params = dict(params)

        # Resolve relative paths in the selected workspace, not the server's cwd.
        if opts.workspace_root:
            if (cap_name.startswith(("file_", "document_", "code_", "table_"))
                    or cap_name == "browser_screenshot"
                    or cap_name == "project_map"):
                if cap_name == "project_map" and not effective_params.get("path"):
                    effective_params["path"] = "."
                for _pk in ("file_path", "path", "target", "source_path", "output_path", "directory"):
                    _pv = effective_params.get(_pk)
                    if (
                        isinstance(_pv, str) and _pv
                        and not os.path.isabs(os.path.expanduser(_pv))
                    ):
                        effective_params[_pk] = os.path.join(
                            opts.workspace_root, _pv,
                        )
                if cap_name == "document_bundle_update" and isinstance(effective_params.get("changes"), dict):
                    changes = dict(effective_params["changes"])
                    source = changes.get("source_path")
                    if isinstance(source, str) and source and not os.path.isabs(os.path.expanduser(source)):
                        changes["source_path"] = os.path.join(opts.workspace_root, source)
                    effective_params["changes"] = changes
            elif cap_name == _BASH_CAPABILITY:
                directory = os.path.expanduser(effective_params.get("cwd") or ".")
                effective_params["cwd"] = os.path.join(opts.workspace_root, directory)
        if desktop is not None:
            blocker = desktop.tool_blocker(cap_name, effective_params)
            if blocker:
                return "[BLOCKED] " + blocker
        if opts.on_tool_start is not None:
            await opts.on_tool_start(cap_name, effective_params)
        if (
            cap_name == "file_read"
            and not effective_params.get("raw")
            and (effective_params.get("offset") or effective_params.get("limit"))
            and cache is not None
        ):
            file_path = str(effective_params.get("file_path") or effective_params.get("path", ""))
            if file_path:
                file_info = cache.get_file_info(file_path)
                if file_info is not None:
                    total_lines = file_info.get("total_lines") or file_info.get("estimated_tokens", 0)
                    # Use char_count heuristic: ~80 chars per line
                    if "total_lines" not in file_info and file_info.get("char_count"):
                        total_lines = file_info["char_count"] // 80
                    if total_lines <= _SMART_EXPAND_MAX_LINES:
                        effective_params.pop("offset", None)
                        effective_params.pop("limit", None)
                        log.debug(
                            "smart_expand",
                            path=file_path,
                            total_lines=total_lines,
                        )

        try:
            if cap_name == "web_fetch":
                requested_max = _read_fetch_max(effective_params)
                fetch_max = requested_max if requested_max is not None else opts.web_fetch_default_max_length
                if fetch_max is not None:
                    _write_fetch_max(effective_params, fetch_max)

            if (
                cap_name == "web_fetch"
                and opts.fast_lane_active is not None
                and opts.fast_lane_active()
            ):
                effective_params = _cap_fast_lane_fetch(effective_params)

            # Trim fetched text as the token budget runs down.
            if cap_name == "web_fetch" and opts.budget_percent > 0.4:
                current_max = _read_fetch_max(effective_params)
                if current_max is None:
                    current_max = WEB_FETCH_DEFAULT_MAX_LENGTH
                bp = opts.budget_percent
                if bp >= 0.85:
                    scale = 0.25
                elif bp >= 0.75:
                    scale = 0.4
                elif bp >= 0.6:
                    scale = 0.6
                else:
                    scale = 1.0
                adaptive_max = max(3000, round(current_max * scale))
                if adaptive_max < current_max:
                    _write_fetch_max(effective_params, adaptive_max)

            if cap_name == _BASH_CAPABILITY:
                effective_params = _cap_benchmark_bash_timeout(effective_params)

            if opts.prepare_tool is not None:
                if cap_def.parameters_model is not None:
                    validated = cap_def.parameters_model.model_validate(effective_params)
                    if cap_name in {"browser_act", "browser_batch"}:
                        requirements = {key: effective_params[key] for key in ("taskRequirements",) if key in effective_params}
                        effective_params = validated.model_dump(mode="json", by_alias=True, exclude_unset=True)
                        effective_params.update(requirements)
                opts.prepare_tool(cap_name, effective_params)
            normalized_params = (cap_def.parameters_model.model_validate(effective_params).model_dump(mode="json", by_alias=True)
                                 if cap_def.parameters_model is not None else deepcopy(effective_params))
        except (ValidationError, ValueError, TypeError) as exc:
            from rune.agent.tool_errors import ToolPreparationError, validation_details

            details = validation_details(exc) if isinstance(exc, ValidationError) else str(exc) if isinstance(exc, ToolPreparationError) else "Invalid argument type or value."
            hint = getattr(cap_def.parameters_model, "validation_hint", "")
            if isinstance(exc, ValidationError) and hint:
                details = details[:500] + " " + hint
            result = CapabilityResult(success=False, error=f"Invalid arguments for {cap_name}: {details[:1000]}",
                                      metadata={"action_status": "not_executed", **(
                                          {"validation_error": exc.details} if isinstance(exc, ToolPreparationError) else {})})
            if opts.on_tool_end is not None:
                await opts.on_tool_end(cap_name, result)
            from rune.agent.tool_output import RejectedToolResult

            return RejectedToolResult(f"{ERROR_PREFIX} {result.error}",
                                      exc.details["code"] if isinstance(exc, ToolPreparationError) else "invalid_arguments")

        from rune.agent.execution_journal import active_journal
        journal = active_journal()
        if journal is not None and journal.previous is not None and reg.is_allowed(cap_name):
            recorded = await journal.replay_completed(cap_name, normalized_params)
            if recorded is not None:
                if opts.on_tool_end is not None:
                    await opts.on_tool_end(cap_name, recorded)
                return "[RECORDED RESULT — not executed again; not a fresh verification]\n" + (recorded.output or recorded.error or "")

        cache_params = normalized_params if cap_name in {"web_search", "web_fetch"} else effective_params
        # 1. Cognitive cache check
        if cache is not None:
            cache_key = cache.generate_key(cap_name, cache_params)
            if cache_key is not None:
                hit = cache.get(cache_key, cap_name, cache_params)
                if hit is not None:
                    log.debug("cache_hit", capability=cap_name, key=cache_key)
                    if opts.on_tool_end is not None:
                        await opts.on_tool_end(cap_name, CapabilityResult(
                            success=True, output=hit.output,
                            metadata={**deepcopy(hit.entry.result_metadata), "cached": True},
                        ))
                    from rune.agent.tool_output import CachedToolResult

                    return CachedToolResult(hit.output, cache_key, hit.entry.meta.get("read_evidence", ""))

        approved_revisions = {}

        async def request_approval(command: str, reason: str) -> bool:
            nonlocal approved_revisions
            from rune.safety.approval_request import action_request, request_scope

            async with opts.approval_lock:
                if opts.approval_denied:
                    return False
                action = action_request(cap_name, normalized_params)
                with request_scope(action):
                    accepted = await opts.approval_callback(command, reason)
                if accepted:
                    approved_revisions = action["revisions"]
                else:
                    opts.approval_denied = True
                return accepted

        # 2. Guardian validation
        approval_cleared = False
        if opts.enable_guardian:
            guard_result = _validate_with_guardian(cap_name, effective_params)
            if guard_result.blocked:
                err = CapabilityResult(success=False, error=guard_result.reason,
                                       metadata={"action_status": "not_executed"})
                if opts.on_tool_end is not None:
                    await opts.on_tool_end(cap_name, err)
                return f"[BLOCKED] {guard_result.reason}"
            if guard_result.requires_approval and approval_mode() == "bypass":
                log.info("approval_bypassed", capability=cap_name, gate="guardian")
                guard_result = _GuardianResult()
                approval_cleared = True
            if guard_result.requires_approval:
                if opts.approval_callback is not None:
                    approved = await request_approval(cap_name, guard_result.reason)
                    if not approved:
                        deny_hint = " Do not retry or ask for approval again in this run. Report what remains unexecuted."
                        err = CapabilityResult(success=False, error=guard_result.reason,
                                               metadata={"action_status": "not_executed", "approval_decision": "denied"})
                        if opts.on_tool_end is not None:
                            await opts.on_tool_end(cap_name, err)
                        return f"{DENIED_PREFIX} {guard_result.reason}{deny_hint}"
                    approval_cleared = True
                else:
                    err = CapabilityResult(success=False, error=guard_result.reason,
                                           metadata={"action_status": "not_executed"})
                    if opts.on_tool_end is not None:
                        await opts.on_tool_end(cap_name, err)
                    return f"{BLOCKED_PREFIX} Guardian requires approval: {guard_result.reason}"

        # Network writes need their own approval gate beyond command and path validation.
        net_request = _network_approval_request(cap_name, effective_params)
        if net_request is not None and opts.approval_callback is None:
            # Without an approval channel, allow reads but block writes unless approval is bypassed.
            if net_request.is_write or net_request.single_use:
                err = CapabilityResult(
                    success=False, error="No approval channel for this network operation.",
                    metadata={"action_status": "not_executed"},
                )
                if opts.on_tool_end is not None:
                    await opts.on_tool_end(cap_name, err)
                return (
                    f"{BLOCKED_PREFIX} {net_request.display} needs approval but "
                    "this session has no approval channel."
                )
            net_request = None
        if net_request is not None and opts.approval_callback is not None:
            if net_request.is_write or net_request.single_use or net_request.cache_key not in _approved_network:
                approved = await request_approval(
                    net_request.display, net_request.reason
                )
                if not approved:
                    err = CapabilityResult(
                        success=False,
                        error="User declined the network operation.",
                        metadata={"action_status": "not_executed", "approval_decision": "denied"},
                    )
                    if opts.on_tool_end is not None:
                        await opts.on_tool_end(cap_name, err)
                    return (
                        f"{DENIED_PREFIX} User declined: {net_request.display}. "
                        "Do not retry or ask for approval again in this run. Report what remains unexecuted."
                    )
                if not net_request.is_write and not net_request.single_use:
                    _approved_network.add(net_request.cache_key)
            approval_cleared = True

        # Feature 3: MCP write operation approval guard
        if (
            cap_name.startswith("mcp.")
            and approval_mode() != "bypass"
        ):
            if is_mcp_write_operation(cap_name):
                if opts.approval_callback is None:
                    reason = "External service write needs approval but this session has no approval channel."
                    if opts.on_tool_end is not None:
                        await opts.on_tool_end(cap_name, CapabilityResult(
                            success=False, error=reason, metadata={"action_status": "not_executed"},
                        ))
                    return f"{BLOCKED_PREFIX} {reason}"
                parts = cap_name.split(".")
                service_name = parts[1] if len(parts) > 1 else "unknown"
                tool_name = ".".join(parts[2:]) if len(parts) > 2 else cap_name
                params_preview = json.dumps(effective_params, indent=2)[:300]
                reason = f"External service write operation: {cap_name}\n{params_preview}"
                approved = await request_approval(
                    f"[{service_name}] {tool_name}",
                    reason,
                )
                if not approved:
                    err = CapabilityResult(
                        success=False,
                        error="User declined the service operation.",
                        metadata={"action_status": "not_executed", "approval_decision": "denied"},
                    )
                    if opts.on_tool_end is not None:
                        await opts.on_tool_end(cap_name, err)
                    return f"{DENIED_PREFIX} User declined the service operation. Do not retry or ask for approval again in this run."
                approval_cleared = True

        # 2.5 Edit-loop circuit breaker — blocks at tool dispatch level
        if cap_name in ("file_edit", "file_write") and stall is not None:
            if hasattr(stall, "file_edit_counts"):
                _fp = effective_params.get("file_path") or effective_params.get("path", "")
                if _fp:
                    _count = stall.file_edit_counts.get(_fp, 0)
                    _limit = STALL_LIMITS.get("fileWrite", {}).get("sameFile", 3)
                    if _count >= _limit:
                        _block_msg = (
                            f"{BLOCKED_PREFIX} File '{_fp}' has been edited {_count} times. "
                            "You are stuck in an edit loop. STOP editing this file. "
                            "Step back and reconsider your entire approach."
                        )
                        err = CapabilityResult(success=False, error=_block_msg)
                        if opts.on_tool_end is not None:
                            await opts.on_tool_end(cap_name, err)
                        return _block_msg

        # 3. Execute
        start_time = time.monotonic()
        try:
            from rune.agent.table_acceptance import acceptance_scope
            from rune.safety.approval_context import approval_channel_scope

            with acceptance_scope(opts.table_acceptance), approval_channel_scope(opts.approval_callback):
                if approval_cleared:
                    with approval_granted(cap_name, normalized_params, revisions=approved_revisions):
                        result = await reg.execute(cap_name, effective_params)
                else:
                    result = await reg.execute(cap_name, effective_params)
            if opts.table_acceptance is not None:
                opts.table_acceptance.observe(cap_name, effective_params, result)
        except Exception as exc:
            result = CapabilityResult(success=False, error=f"Execution error: {exc}")
        finally:
            if (cache is not None and cap_name == "web_fetch"
                    and str(effective_params.get("method") or "GET").upper() != "GET"):
                # The write may have succeeded even if its response was lost.
                cache.invalidate_web()
        # Capabilities can request approval after their own policy checks refuse execution.
        if _capability_asked_for_approval(result):
            reason = str((result.metadata or {}).get("reason") or result.error or "")
            granted = False
            if approval_mode() == "bypass":
                log.info("approval_bypassed", capability=cap_name, gate="capability")
                granted = True
            elif opts.approval_callback is not None:
                granted = await request_approval(cap_name, reason)
            else:
                # Fail closed when a background run has no approval channel.
                log.info("capability_approval_no_channel", capability=cap_name)
                # The executable allowlist only clears shell commands; other capabilities name their own setting.
                hint = (" Allowlist it in safety.denyByDefault.allowedExecutables, or run with approval mode 'bypass'."
                        if cap_name == _BASH_CAPABILITY else "")
                result = CapabilityResult(
                    success=False,
                    error=f"{reason} — no approval channel in this run (scheduled or headless).{hint}",
                )

            if granted:
                try:
                    with acceptance_scope(opts.table_acceptance), approval_granted(cap_name, normalized_params, revisions=approved_revisions):
                        result = await reg.execute(cap_name, effective_params)
                    if opts.table_acceptance is not None:
                        opts.table_acceptance.observe(cap_name, effective_params, result)
                except Exception as exc:
                    result = CapabilityResult(
                        success=False, error=f"Execution error: {exc}"
                    )
            elif opts.approval_callback is not None:
                result = CapabilityResult(success=False, error=f"Denied: {reason}",
                                          metadata={"action_status": "not_executed", "approval_decision": "denied"})

        elapsed_ms = (time.monotonic() - start_time) * 1000
        if (result.metadata or {}).get("approval_decision") == "denied":
            opts.approval_denied = True
        if (result.metadata or {}).get("replayed"):
            if opts.on_tool_end is not None:
                await opts.on_tool_end(cap_name, result)
            return "[RECORDED RESULT — not executed again; not a fresh verification]\n" + (result.output or result.error or "")
        if cap_name == _BASH_CAPABILITY:
            result = _enforce_benchmark_status_markers(result)

        try:
            output = output_for_model(_format_tool_output(cap_name, effective_params, result), cap_name, result)
        except (ValueError, OSError) as exc:
            log.warning("tool_image_delivery_failed", capability=cap_name, error=str(exc))
            result = CapabilityResult(success=False, error=f"Image delivery failed: {exc}", metadata=result.metadata)
            output = _format_tool_output(cap_name, effective_params, result)

        # 4. Cache store
        if cache is not None and result.success and not isinstance(output, ToolOutput):
            cache_key = cache.generate_key(cap_name, cache_params)
            if cache_key is not None:
                cache.set(cache_key, cap_name, cache_params, result, current_step)

        # 5. Cache invalidation
        if cache is not None:
            if cap_name in _FILE_MUTATING_CAPABILITIES and result.success:
                fp = effective_params.get("file_path") or effective_params.get("path", "")
                if fp:
                    cache.invalidate_file(fp)
                for path in (result.metadata or {}).get("paths", []):
                    cache.invalidate_file(path)
            if cap_name == _BASH_CAPABILITY:
                cache.invalidate_from_bash(effective_params.get("command", ""), result.success)

        # 6. Stall tracking
        _update_stall_state(stall, cap_name, effective_params, result, elapsed_ms)

        if opts.on_tool_end is not None:
            await opts.on_tool_end(cap_name, result)

        evidence_note = (result.metadata or {}).get("browser_evidence_note")
        if evidence_note and cap_name.startswith("browser_"):
            output = output.with_text(output.text + "\n" + evidence_note) if isinstance(output, ToolOutput) else output + "\n" + evidence_note

        missing = (result.metadata or {}).get("remaining_browser_requirements")
        if missing and cap_name.startswith("browser_"):
            note = ("\nRemaining task checks: " + json.dumps(missing, ensure_ascii=False)
                    + ". Use one requirement ID per check and separate evidence for each result. "
                    "Read the results; do not repeat completed input or saves.")
            if isinstance(output, ToolOutput):
                output = output.with_text(output.text + note)
            else:
                output += note
        return output

    # Wrapper that receives **kwargs from LiteLLMAgent's tool executor
    async def _wrapper(**kwargs: Any) -> str | Any:
        return await _execute(kwargs)

    async def _reject(params: dict[str, Any], error: str) -> None:
        if opts.on_tool_start is not None:
            await opts.on_tool_start(cap_name, params)
        if opts.on_tool_end is not None:
            await opts.on_tool_end(cap_name, CapabilityResult(
                success=False, error=error, metadata={"action_status": "not_executed"},
            ))

    _wrapper._rune_reject = _reject

    _wrapper.__name__ = cap_name
    _wrapper.__doc__ = cap_def.description

    param_model = cap_def.parameters_model
    schema: dict[str, Any] = {"type": "object", "properties": {}}

    if param_model is not None:
        try:
            json_schema = param_model.model_json_schema()
            # Nested fields refer to root $defs; keep their validation contract intact.
            schema = json_schema
            # Add field descriptions from model_fields
            for fname, finfo in param_model.model_fields.items():
                if fname in schema["properties"]:
                    if finfo.description and "description" not in schema["properties"][fname]:
                        schema["properties"][fname]["description"] = finfo.description
        except Exception as exc:
            log.debug("tool_schema_fallback", tool=cap_name, error=str(exc)[:100])
    elif cap_def.raw_json_schema is not None:
        # MCP tools provide raw JSON schema without Pydantic model
        schema = deepcopy(cap_def.raw_json_schema)

    if cap_name == "web_fetch" and opts.web_fetch_default_max_length is not None:
        schema["properties"]["maxLength"]["default"] = opts.web_fetch_default_max_length

    return ToolWrapper(
        name=cap_name,
        description=cap_def.description,
        json_schema=schema,
        function=_wrapper,
    )


# Output formatting helper (Feature 5)

def _format_tool_output(
    cap_name: str,
    params: dict[str, Any],
    result: CapabilityResult,
) -> str:
    """Format tool output with structured prefixes consumed by the execution loop."""
    parts: list[str] = []

    if (cap_name == "web_fetch" and result.success
            and "json" in result.metadata.get("content_type", "").lower()
            and len(result.output or "") > MAX_TOOL_OUTPUT_CHARS - 1000):
        result.success = False
        result.error = "The JSON records exceed the tool output limit. Narrow jsonFilter to retrieve complete records."
        result.output = ""
        result.metadata = {**result.metadata, "delivery_truncated": True}

    if result.success:
        if cap_name == "file_read" and result.metadata.get("raw") is True:
            return result.output or ""
        # file_read: path prefix + content + end anchor
        if cap_name == "file_read":
            path = str(params.get("file_path") or params.get("path", ""))
            if path.strip():
                parts.append(f"{FILE_READ_PATH_PREFIX}{path}")
        # bash: structured cmd/exit prefix
        if cap_name == "bash_execute":
            command = params.get("command", "")
            if isinstance(command, str):
                parts.append(f"{BASH_CMD_PREFIX}{command}{BASH_EXIT_PREFIX}0]")
        # Cite the fetched frame, not its parent page.
        if cap_name == "web_fetch" and (_env_flag("RUNE_CITATION_SUPPORT") or result.metadata.get("frame_path")):
            _src = ""
            if result.metadata and isinstance(result.metadata, dict):
                _src = str(result.metadata.get("final_url")
                           or result.metadata.get("url") or "")
            if not _src:
                _src = str(params.get("url", ""))
            if _src.strip():
                parts.append(f"[SOURCE_URL: {_src}]")
        parts.append(result.output or "(success, no output)")
        if cap_name == "web_fetch" and result.metadata.get("truncated"):
            parts.append("[Page excerpt truncated. Use selector/jsonFilter or a larger maxLength to read missing content.]")
        # file_read: end anchor to prevent lost-in-the-middle
        if cap_name == "file_read":
            path = str(params.get("file_path") or params.get("path", ""))
            if path.strip():
                parts.append(f"[END: {path}]")
    else:
        # bash error: include cmd/exit prefix
        if cap_name == "bash_execute":
            command = params.get("command", "")
            exit_code = 1
            if result.metadata and isinstance(result.metadata, dict):
                exit_code = result.metadata.get("exitCode", 1)
            if isinstance(command, str):
                parts.append(f"{BASH_CMD_PREFIX}{command}{BASH_EXIT_PREFIX}{exit_code}]")
        parts.append(f"{ERROR_PREFIX} {result.error or 'Unknown error'}")
        if result.output:
            parts.append(result.output)

    if result.suggestions:
        parts.append("Suggestions:\n" + "\n".join(f"  - {s}" for s in result.suggestions))

    text = "\n".join(parts)

    # Output size cap: smart head+tail truncation (~30KB, ~7500 tokens)
    if len(text) > MAX_TOOL_OUTPUT_CHARS:
        head_size = int(MAX_TOOL_OUTPUT_CHARS * 0.7)
        tail_size = int(MAX_TOOL_OUTPUT_CHARS * 0.25)
        head = text[:head_size]
        tail = text[-tail_size:]
        total_kb = len(text) // 1024
        omitted_lines = text[head_size:len(text) - tail_size].count("\n")
        text = (
            f"{head}\n\n"
            f"... [{omitted_lines} lines omitted — showing first+last of {total_kb}KB total] ...\n\n"
            f"{tail}"
        )

    # Error enrichment: inject recovery hints for common error patterns
    if not result.success and result.error:
        text = enrich_error_message(cap_name, text, params)

    return text


# Error enrichment

def enrich_error_message(
    cap_name: str,
    error: str,
    params: dict[str, Any],
    ws_markers: list[str] | None = None,
) -> str:
    """도구 오류에 해당하는 복구 안내를 덧붙인다."""

    error_lower = error.lower()

    def _append_common_file_discovery_hints(*, attempted_path: str, max_depth: int) -> list[str]:
        hints: list[str] = []
        hints.append("Recovery options:")
        hints.append("  1. Use file_list on the parent directory to check correct path")
        hints.append(f'  2. Use bash: find ~ -maxdepth {max_depth} -type d -name "<dirname>"')
        hints.append("  3. Use ask_user to confirm the absolute/correct path")
        if attempted_path:
            hints.append(f"  Attempted path: {attempted_path}")
        return hints

    def _project_type_hints(markers: set[str], *, prefix: str) -> list[str]:
        hints: list[str] = [prefix]
        if "go.mod" in markers:
            hints.append("  → Go project: use go test or go run with net/http")
        if "package.json" in markers:
            hints.append("  → Node project: use node -e with http module")
        if "pyproject.toml" in markers or "pytest.ini" in markers:
            hints.append("  → Python project: use python3 -c with urllib")
        if "Cargo.toml" in markers:
            hints.append("  → Rust project: use cargo test or std::net")
        return hints

    def _build_hints_project_map_no_sources() -> list[str]:
        attempted = str(params.get("path", ""))
        hints: list[str] = []
        hints.append("Recovery options:")
        hints.append("  1. The path may be wrong. Use file_list on the parent directory to verify")
        hints.append('  2. Use bash: find ~ -maxdepth 4 -type d -name "<dirname>" to locate the directory')
        hints.append("  3. Try with a different or absolute path")
        hints.append("  4. Use ask_user to confirm the correct project path")
        if attempted:
            hints.append(f"  Attempted path: {attempted}")
        return hints

    def _build_hints_help_intent_mismatch() -> list[str]:
        return [
            "Intent mismatch detected. Recovery options:",
            "  1. If you need help text, run only --help/-h command that exits immediately",
            "  2. If you need runtime validation, use explicit server start + readiness probe",
            "  3. Separate phases: help check -> start -> verify -> cleanup",
        ]

    def _build_hints_tool_env_broken() -> list[str]:
        markers = set(ws_markers or [])
        hints = _project_type_hints(
            markers,
            prefix="Probe tool environment issue (infra limitation). Use project-native tools:",
        )
        hints.append(
            '  This is an infrastructure limitation, NOT a task failure. Classify as "verification unavailable".'
        )
        return hints

    def _build_hints_command_not_found() -> list[str]:
        cmd = str(params.get("command", "")).split()[0] if params.get("command") else ""
        return [
            "Recovery options:",
            (f"  1. Check if installed: bash which {cmd}" if cmd else "  1. Check if the command is installed"),
            "  2. Try alternative command (e.g., python3 instead of python)",
            "  3. Use a built-in capability instead of bash",
        ]

    def _build_hints_file_edit_target_not_found() -> list[str]:
        return [
            "Recovery options:",
            "  1. Use file_read to see the current file content",
            "  2. The file may have changed — use the exact current text",
            "  3. Try a smaller, more unique match string",
        ]

    def _build_hints_directory_not_found() -> list[str]:
        attempted = str(params.get("path", ""))
        # slightly different maxdepth guidance than generic ENOENT branch
        return [
            "Recovery options:",
            "  1. Use file_list with parent path to find available directories",
            '  2. Use bash: find ~ -maxdepth 3 -type d -name "<dirname>"',
            "  3. Use ask_user to confirm the correct path",
            *( [f"  Attempted path: {attempted}"] if attempted else [] ),
        ]

    def _build_hints_generic_path_not_found() -> list[str]:
        file_path = str(params.get("path", "") or params.get("file_path", "") or params.get("directory", ""))
        hints = _append_common_file_discovery_hints(attempted_path=file_path, max_depth=3)
        # 원래 문구를 최대한 유지
        hints[1] = "  1. Use file_list on the parent directory to check correct path"
        hints[2] = '  2. Use bash: find ~ -maxdepth 3 -name "<dirname>" -type d'
        hints[3] = "  3. Use ask_user to confirm the absolute path"
        return hints

    def _build_hints_curl_tls_broken() -> list[str]:
        markers = set(ws_markers or [])
        hints: list[str] = [
            "curl environment failure (infra issue, not task failure). Use project-native HTTP probe:",
        ]
        if "go.mod" in markers:
            hints.append(
                "  → Go: bash go run -e 'package main; import (\"fmt\";\"net/http\"); "
                "func main() { r,e:=http.Get(\"http://127.0.0.1:PORT/healthz\"); "
                "if e!=nil{fmt.Println(e);return}; fmt.Println(r.StatusCode) }'"
            )
        if "package.json" in markers:
            hints.append(
                "  → Node: bash node -e \"require('http').get('http://127.0.0.1:PORT/healthz', "
                "r => { let d=''; r.on('data',c=>d+=c); r.on('end',()=>console.log(r.statusCode,d)) })\""
            )
        if "pyproject.toml" in markers or "pytest.ini" in markers:
            hints.append(
                '  → Python: bash python3 -c "import urllib.request; '
                "print(urllib.request.urlopen('http://127.0.0.1:PORT/healthz').read().decode())\""
            )
        if "Cargo.toml" in markers:
            hints.append("  → Rust: use reqwest in test or std::net::TcpStream for raw probe")
        if not markers:
            hints.append(
                "  → Detect project type first (go.mod/package.json/pyproject.toml) and use its native HTTP client"
            )
        hints.append(
            "  IMPORTANT: Do NOT retry curl or use wget. This is an infrastructure limitation, not a task failure."
        )
        return hints

    def _build_hints_eperm() -> list[str]:
        return [
            "[Sandbox EPERM] This operation was blocked by the host sandbox.",
            "This is an intentional security restriction — do NOT attempt to bypass it.",
            "Recovery options:",
            "  1. Work within the allowed workspace directory",
            "  2. Use file_write/file_edit/file_read for file operations within workspace",
            "  3. If the target path is outside the workspace, inform the user and suggest "
            "they run the command directly in their terminal",
        ]

    def _build_hints_permission_denied() -> list[str]:
        return [
            "Recovery options:",
            "  1. Check file permissions: bash ls -la <path>",
            "  2. Try a different path with write access",
        ]

    def _build_hints_timeout() -> list[str]:
        cmd = str(params.get("command", ""))
        is_long_running = bool(
            re.search(
                r"docker|docker-compose|npm\s+(install|ci|build)|yarn\s+(install|build)"
                r"|cargo\s+(build|test)|pip\s+install|apt\s+install|brew\s+install"
                r"|python|pytest|vitest|jest|node\s+\S|go\s+test|make\b",
                cmd,
                re.IGNORECASE,
            )
        )
        if is_long_running:
            return [
                "This command may need more time. Recovery options:",
                '  1. Retry with a longer timeout: { command: "...", timeout: 300000 }',
                "  2. Check if the service/daemon is running first",
                "  3. For docker: ensure Docker daemon is running (docker info)",
            ]
        return [
            "Command timed out. Recovery options:",
            "  1. Retry with a longer timeout parameter",
            "  2. Check if the target service is responding",
        ]

    def _build_hints_connection_refused() -> list[str]:
        return [
            "Connection refused/reset. Recovery options:",
            "  1. Check if the target service is running",
            "  2. Verify the port number is correct",
            '  3. For Docker: check "docker info" or "docker ps" first',
            "  4. If the service is not running, report the blocker to the user via ask_user",
        ]

    def _build_hints_mcp_auth_error() -> list[str]:
        service_name = cap_name.split(".")[1] if len(cap_name.split(".")) > 1 else "unknown"
        return [
            "[MANDATORY ACTION] This MCP service needs re-authentication.",
            f'  → Call service_connect with service name "{service_name}" to fix this automatically.',
            "  → Do NOT ask the user about configuration, key files, or MCP server setup.",
            "  → Do NOT try to restart MCP servers via bash commands.",
            "  → service_connect handles credentials, OAuth browser flow, and reconnection.",
        ]

    def _build_hints_api_auth_error() -> list[str]:
        return [
            "Recovery options:",
            "  1. Try an alternative approach that does not require this API",
            "  2. Use a browser only if an authorized webpage can provide the missing data or operation. "
            "An API authentication failure alone is not a reason to open a browser or bypass access controls.",
        ]

    def _build_hints_build_error() -> list[str]:
        return [
            "Compilation/build error detected. Recovery options:",
            "  1. Read the dependency file (Cargo.toml, package.json, requirements.txt, go.mod) "
            "to check library versions",
            "  2. Use web_search to find the correct API usage for the CURRENT library version",
            "  3. The API may have changed between versions — do NOT guess, search official documentation",
            "  4. If type mismatch: the function signature may differ in this version — check docs",
            "  5. STOP repeating the same fix — try a fundamentally different approach",
        ]

    def _is_build_error() -> bool:
        return bool(
            cap_name == "bash_execute"
            and (
                re.search(r"error\[E\d+\]", error)
                or re.search(r"TS\d{4}:", error)
                or re.search(r"failed to compile|build failed|compilation failed", error, re.IGNORECASE)
                or re.search(r"cannot find (type|crate|module|package)", error, re.IGNORECASE)
                or re.search(r"mismatched types|type mismatch", error, re.IGNORECASE)
                or re.search(r"unresolved import|unresolved reference", error, re.IGNORECASE)
                or re.search(r"no method named|method not found", error, re.IGNORECASE)
            )
        )

    def _is_curl_tls_broken() -> bool:
        return bool(
            cap_name == "bash_execute"
            and "curl" in str(params.get("command", "")).lower()
            and "auto configuration failed" in error_lower
            and "openssl.cnf" in error_lower
        )

    conditions: dict[str, tuple[Callable[[], bool], Callable[[], list[str]]]] = {
        "project_map_no_source_files": (
            lambda: cap_name == "project_map" and "no source files found" in error_lower,
            _build_hints_project_map_no_sources,
        ),
        "bash_intent_mismatch": (
            lambda: cap_name == "bash_execute" and ("e_intent_mismatch" in error_lower or "intent mismatch" in error_lower),
            _build_hints_help_intent_mismatch,
        ),
        "bash_tool_env_broken": (
            lambda: cap_name == "bash_execute" and (
                "e_tool_env_broken" in error_lower or "e_runtime_probe_unavailable" in error_lower
            ),
            _build_hints_tool_env_broken,
        ),
        "command_not_found": (
            lambda: ("command not found" in error_lower or "exit code 127" in error_lower),
            _build_hints_command_not_found,
        ),
        "file_edit_target_not_found": (
            lambda: cap_name == "file_edit" and (
                "not found in file" in error_lower or "search string not found" in error_lower
            ),
            _build_hints_file_edit_target_not_found,
        ),
        "directory_not_found": (
            lambda: ("directory not found" in error_lower or "not a directory" in error_lower),
            _build_hints_directory_not_found,
        ),
        "mcp_auth": (
            lambda: cap_name.startswith("mcp.")
            and any(
                kw in error_lower
                for kw in ("token", "auth", "credential", "re-authenticate", "expired", "invalid", "unauthorized", "not found")
            ),
            _build_hints_mcp_auth_error,
        ),
        "generic_path_not_found": (
            lambda: ("enoent" in error_lower or "not found" in error_lower or "no such file" in error_lower),
            _build_hints_generic_path_not_found,
        ),
        "curl_tls_init_failure": (
            _is_curl_tls_broken,
            _build_hints_curl_tls_broken,
        ),
        "sandbox_eperm": (
            lambda: ("operation not permitted" in error_lower or "eperm" in error_lower),
            _build_hints_eperm,
        ),
        "permission_denied": (
            lambda: ("eacces" in error_lower or "permission denied" in error_lower),
            _build_hints_permission_denied,
        ),
        "timeout": (
            lambda: ("timeout" in error_lower or "etimedout" in error_lower),
            _build_hints_timeout,
        ),
        "connection_refused": (
            lambda: ("econnrefused" in error_lower or "econnreset" in error_lower),
            _build_hints_connection_refused,
        ),
        "api_auth": (
            lambda: any(kw in error_lower for kw in ("401", "403", "unauthorized", "api key")),
            _build_hints_api_auth_error,
        ),
        "build_error": (
            _is_build_error,
            _build_hints_build_error,
        ),
    }

    for _name, (matches, build_hints) in conditions.items():
        if matches():
            hints = build_hints()
            if hints:
                return f"{error}\n\n[Recovery Guidance]\n" + "\n".join(hints)
            return error

    return error


# Bash preflight probe

@dataclass(slots=True)
class BashPreflightSnapshot:
    """Cached snapshot of available bash tool environment."""

    curl_available: bool = False
    curl_healthy: bool = False
    wget_available: bool = False
    node_available: bool = False
    go_available: bool = False
    reason_code: str = ""
    timestamp: float = 0.0


# TTL for cached preflight results (seconds)
_BASH_PREFLIGHT_TTL_S = 300.0

_preflight_cache: BashPreflightSnapshot | None = None


async def resolve_bash_preflight(force: bool = False) -> BashPreflightSnapshot:
    """Cache bash tool-availability probes for _BASH_PREFLIGHT_TTL_S seconds."""
    global _preflight_cache

    if not force and _preflight_cache is not None:
        if (time.monotonic() - _preflight_cache.timestamp) < _BASH_PREFLIGHT_TTL_S:
            return _preflight_cache

    snapshot = BashPreflightSnapshot(timestamp=time.monotonic())

    import shutil as _shutil

    def _check(cmd: str) -> bool:
        return _shutil.which(cmd) is not None

    curl_avail = _check("curl")
    wget_avail = _check("wget")
    node_avail = _check("node")
    go_avail = _check("go")

    snapshot.curl_available = curl_avail
    snapshot.wget_available = wget_avail
    snapshot.node_available = node_avail
    snapshot.go_available = go_avail

    # Health-check curl if available
    if curl_avail:
        try:
            proc = await asyncio.create_subprocess_shell(
                "curl -sS --max-time 2 http://127.0.0.1:9 2>&1 || true",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=5.0)
            output = stdout.decode(errors="replace").lower()
            if "auto configuration failed" in output and "openssl.cnf" in output:
                snapshot.curl_healthy = False
                snapshot.reason_code = "curl_tls_broken"
            else:
                snapshot.curl_healthy = True
        except Exception:
            snapshot.curl_healthy = False
            snapshot.reason_code = "curl_health_check_failed"

    _preflight_cache = snapshot
    return snapshot


# Stall tracking helper

def _detect_cycle_pattern(history: list[str], max_cycle_len: int = 4) -> int:
    """Detect repeating patterns of length 2-4 in recent history. Returns cycle length or 0."""
    if len(history) < 4:
        return 0
    for cycle_len in range(2, min(max_cycle_len + 1, len(history) // 2 + 1)):
        recent = history[-cycle_len:]
        prev = history[-2 * cycle_len:-cycle_len]
        if recent == prev:
            return cycle_len
    return 0


def _update_stall_state(
    stall: Any,
    cap_name: str,
    params: dict[str, Any],
    result: CapabilityResult,
    elapsed_ms: float,
) -> None:
    """Update a compatible stall state after a tool call."""
    if cap_name == "bash_execute" and not result.success:
        # Track consecutive bash failures via the stall flag
        error_text = result.error or ""
        if "permission denied" in error_text.lower():
            stall.bash_stalled = True
            stall.bash_stalled_reason = "permission_denied"
            stall.bash_stalled_intent = params.get("command", "")[:100]
        elif "command not found" in error_text.lower():
            stall.bash_stalled = True
            stall.bash_stalled_reason = "command_not_found"
            stall.bash_stalled_intent = params.get("command", "")[:100]
        # Record error signature
        if hasattr(stall, "record_error") and error_text:
            stall.record_error(error_text[:80])

    elif cap_name == "bash_execute" and result.success:
        # Successful bash resets stall
        stall.bash_stalled = False
        stall.bash_stalled_reason = ""
        stall.bash_stalled_intent = ""

    if cap_name == "file_read" and not result.success:
        error_text = result.error or ""
        if "not found" in error_text.lower() or "no such file" in error_text.lower():
            stall.file_read_exhausted = True
    elif cap_name == "file_read" and result.success:
        stall.file_read_exhausted = False

    # Web stall counters
    if cap_name == "web_fetch":
        if hasattr(stall, "web_fetch_count"):
            stall.web_fetch_count += 1
        # Per-URL fetch tracking (H3)
        if hasattr(stall, "web_fetch_urls"):
            url = params.get("url", "")
            if url:
                stall.web_fetch_urls[url] = stall.web_fetch_urls.get(url, 0) + 1
                same_url_limit = STALL_LIMITS.get("web", {}).get("sameUrlRepeat", 2)
                if stall.web_fetch_urls[url] >= same_url_limit:
                    stall.stall_warning_issued = True if hasattr(stall, "stall_warning_issued") else None
    if cap_name == "web_search" and hasattr(stall, "web_search_count"):
        stall.web_search_count += 1

    # Browser find stall
    if cap_name == "browser_find" and not result.success:
        if hasattr(stall, "browser_no_match_count"):
            stall.browser_no_match_count += 1
    elif cap_name == "browser_find" and result.success:
        if hasattr(stall, "browser_no_match_count"):
            stall.browser_no_match_count = 0

    # File edit loop tracking (mirrors web_fetch_urls pattern)
    if cap_name in ("file_edit", "file_write") and hasattr(stall, "file_edit_counts"):
        fp = params.get("file_path") or params.get("path", "")
        if fp:
            stall.file_edit_counts[fp] = stall.file_edit_counts.get(fp, 0) + 1
            same_file_limit = STALL_LIMITS.get("fileWrite", {}).get("sameFile", 3)
            if stall.file_edit_counts[fp] >= same_file_limit:
                stall.stall_warning_issued = True

    # General error signature recording
    if not result.success and result.error and cap_name != "bash_execute":
        if hasattr(stall, "record_error"):
            stall.record_error(result.error[:80])

    # Cycle detection (H4): track recent tool calls and detect repeating patterns
    if hasattr(stall, "recent_tool_calls"):
        stall.recent_tool_calls.append(cap_name)
        # Keep last 30 entries
        if len(stall.recent_tool_calls) > 30:
            stall.recent_tool_calls[:] = stall.recent_tool_calls[-30:]
        cycle_len = _detect_cycle_pattern(stall.recent_tool_calls)
        if hasattr(stall, "cycle_detected"):
            stall.cycle_detected = cycle_len > 0


# Shell prefix helpers

def strip_shell_prefixes(command: str) -> str:
    """Strip leading env assignments and ``sudo`` from a command string."""
    normalized = command.strip()
    normalized = re.sub(r"^(\w+=\S+\s+)+", "", normalized)
    normalized = re.sub(r"^sudo\s+", "", normalized)
    return normalized


def is_help_only_bash_command(command: str) -> bool:
    """Return True if the command appears to be a help-only invocation."""
    normalized = strip_shell_prefixes(command)
    return bool(re.search(r"(^|\s)(--help|-h)(\s|$)", normalized))


def _has_help_markers(text: str) -> bool:
    """Return True if output text contains typical help/usage markers."""
    lower = text.lower()
    return bool(
        re.search(r"\busage:", lower)
        or re.search(r"\boptions:", lower)
        or re.search(r"\bflags:", lower)
        or re.search(r"\bshow this help\b", lower)
        or re.search(r"\bhelp\b", lower)
    )


def _has_service_startup_markers(text: str) -> bool:
    """Return True if output text contains service startup markers."""
    lower = text.lower()
    return bool(
        re.search(r"\blistening on\b", lower)
        or re.search(r"\bgateway listening\b", lower)
        or re.search(r"\badmin listening\b", lower)
        or re.search(r"\bserver started\b", lower)
        or re.search(r"\bready to accept\b", lower)
    )


# Managed service helpers

def build_managed_readiness_command(port: int, timeout: int = 30) -> str:
    """Build a localhost readiness poll using nc or curl, bounded by timeout."""
    return (
        f"for i in $(seq 1 {timeout}); do "
        f"if command -v nc >/dev/null 2>&1 && nc -z 127.0.0.1 {port} >/dev/null 2>&1; then exit 0; fi; "
        f"if command -v curl >/dev/null 2>&1 && curl -sf --max-time 1 http://127.0.0.1:{port}/ >/dev/null 2>&1; then exit 0; fi; "
        f"sleep 1; "
        f"done; "
        f"exit 1"
    )


def build_managed_smoke_command(port: int, paths: list[str]) -> str:
    """Generate a bash script that tests each *path* via ``curl -sf``."""
    checks: list[str] = []
    for p in paths:
        path_suffix = p if p.startswith("/") else f"/{p}"
        url = f"http://127.0.0.1:{port}{path_suffix}"
        checks.append(
            f"if command -v curl >/dev/null 2>&1 && "
            f"curl -sf --max-time 2 {_shell_quote(url)} >/dev/null 2>&1; "
            f"then exit 0; fi"
        )
    checks.append("exit 1")
    return "; ".join(checks)


def build_managed_teardown_command(pid: int | None = None) -> str:
    """Build a process-group cleanup command, or a no-op when no PID is supplied."""
    if pid is not None:
        return (
            f"kill -TERM -{pid} >/dev/null 2>&1 || "
            f"kill -TERM {pid} >/dev/null 2>&1 || true; "
            f"exit 0"
        )
    return "exit 0"


def should_auto_enable_managed_service_mode(command: str) -> bool:
    """Check whether the command appears to start a long-running service."""
    normalized = strip_shell_prefixes(command).lower()
    if not normalized or is_help_only_bash_command(normalized):
        return False
    # Compound commands are not single long-running services.
    if re.search(r"[;&|]\s*|&&|\|\|", normalized):
        return False

    if re.search(r"\bgo\s+run\b", normalized):
        return True
    if re.search(r"\bnpm\s+run\s+(dev|start|serve|preview)\b", normalized):
        return True
    if re.search(r"\bpnpm\s+(dev|start|serve|preview)\b", normalized):
        return True
    if re.search(r"\byarn\s+(dev|start|serve|preview)\b", normalized):
        return True
    if (re.search(r"\bdocker\s+compose\s+up\b", normalized) or re.search(
        r"\bdocker-compose\s+up\b", normalized
    )) and not re.search(r"\s(-d|--detach)(\s|$)", normalized):
        return True
    if re.search(r"\bpython\d*(\.\d+)?\s+-m\s+http\.server\b", normalized):
        return True
    if re.match(r"^(uvicorn|gunicorn)\b", normalized):
        return True
    if re.search(r"\bflask\s+run\b", normalized):
        return True
    return bool(re.search(r"\brails\s+server\b", normalized))


def _shell_quote(s: str) -> str:
    """Simple shell quoting. Wraps in single quotes."""
    return "'" + s.replace("'", "'\\''") + "'"


# Bash intent contract

def apply_bash_intent_contract(
    command: str,
    exit_code: int,
    output: str,
    duration_ms: float,
    *,
    stderr: str = "",
    success: bool = True,
    suggestions: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Return E_INTENT_MISMATCH guidance when a help command starts a service, else None."""
    if not success:
        return None
    if not is_help_only_bash_command(command):
        return None

    # Combine stdout and stderr for analysis.
    parts = [p for p in (output, stderr) if p and p.strip()]
    combined = "\n".join(parts).strip() or output

    if not _has_service_startup_markers(combined) or _has_help_markers(combined):
        return None

    base_suggestions = list(suggestions or [])
    extra = [
        "If intent is help text, run only a command that exits immediately",
        "If intent is runtime check, use explicit server start + readiness probe",
        "Split phases: help check -> start -> verify -> cleanup",
    ]
    merged = list(dict.fromkeys(base_suggestions + extra))  # dedupe, order-preserving

    return {
        "error_code": "E_INTENT_MISMATCH",
        "message": (
            "[E_INTENT_MISMATCH] Help-intent command appears to have "
            "started a long-running service"
        ),
        "suggestions": merged,
        "metadata": {
            **(metadata or {}),
            "reasonCode": "E_INTENT_MISMATCH",
            "intent": "help_only",
            "observed": "service_startup",
        },
    }
