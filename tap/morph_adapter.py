"""Morph adapter: single integration point between tap and the Morph CLI.

This module owns ALL Morph CLI interaction and trace-format understanding.
The rest of tap works exclusively with normalized data structures produced here.

Architecture boundary:
    Morph owns: recording, storage, object retrieval, trace format
    This adapter owns: calling Morph, parsing trace JSON, grouping turns
    tap owns: filtering, dedup, sampling, promptfoo generation

When Morph exposes higher-level APIs (structured turn extraction, replay
export, session summaries), only this module needs to change.  All current
trace parsing is marked as FALLBACK/LEGACY and isolated behind the public
methods of MorphClient.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import click

from tap.utils import run_command, safe_json_loads

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Normalized data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Turn:
    """A single prompt/response turn extracted from a Morph trace."""

    prompt: str
    response: str
    timestamp: str
    trace_hash: str
    file_context: list[dict[str, str]] = field(default_factory=list)
    agentic_context: dict[str, Any] = field(default_factory=dict)

    def to_pair(self) -> dict[str, Any]:
        """Convert to the legacy pair dict used by downstream tap modules."""
        pair: dict[str, Any] = {
            "prompt": self.prompt,
            "response": self.response,
            "timestamp": self.timestamp,
            "trace_hash": self.trace_hash,
        }
        if self.file_context:
            pair["file_context"] = self.file_context
        if self.agentic_context:
            pair["agentic_context"] = self.agentic_context
        return pair


@dataclass(frozen=True)
class CollectResult:
    """Outcome of collecting runs/traces and extracting pairs.

    ``skipped_traces`` is the sum of the more specific counters
    ``skipped_traces_date_filter`` and ``skipped_traces_fetch_parse`` and is
    kept for backward compatibility with existing tests / callers.

    ``traces_without_pairs`` counts traces that were fetched and passed the
    date filter but produced zero pairs (e.g. no user event, no assistant
    response, or only continuation-style prompts).  These are distinct from
    parse failures — the trace was valid, it just had nothing to extract.
    """

    run_hashes: list[str]
    runs_with_trace: int
    traces_loaded: int
    traces_after_date_filter: int
    skipped_runs: int
    skipped_traces: int
    trace_timestamps_utc: list[datetime]
    pairs: list[dict[str, Any]]
    skipped_traces_date_filter: int = 0
    skipped_traces_fetch_parse: int = 0
    traces_without_pairs: int = 0


# ---------------------------------------------------------------------------
# Trace-parsing primitives (LEGACY FALLBACK)
#
# These implement local trace understanding.  When Morph adds a native
# turn-extraction or replay-export API, replace calls to these with the
# Morph-native equivalent.
# ---------------------------------------------------------------------------

_USER_KINDS = frozenset({"prompt", "user"})
_ASSISTANT_KINDS = frozenset({"response", "assistant"})
_FILE_READ_KINDS = frozenset({"file_read"})
_FILE_EDIT_KINDS = frozenset({"file_edit"})
_TOOL_CALL_KINDS = frozenset({"tool_call", "tool_result", "tool_output"})
_ERROR_KINDS = frozenset({"error", "diagnostic"})
_REASONING_KINDS = frozenset({"reasoning", "thought"})


# --- Signal/noise heuristics for agentic replay prompts ---------------------
#
# Real traces include glob results, node_modules dumps, and trivial
# "Wrote file successfully." lines that drown out the actual signal.  These
# heuristics filter the context down to high-signal items before formatting.

_NOISE_PATH_FRAGMENTS: tuple[str, ...] = (
    "/node_modules/",
    "/.opencode/",
    "/.git/",
    "/.venv/",
    "/.ruff_cache/",
    "/.pytest_cache/",
    "/__pycache__/",
    "/dist/",
    "/build/",
    "/.mypy_cache/",
    "/.tox/",
    # Morph's own instrumentation directory — traces, run objects, hook
    # logs, rubric caches, etc.  These are metadata about the session,
    # never the source code the session is ABOUT, so they must never
    # leak into a replay prompt as "starting code".  OpenCode-style
    # plugin loggers in particular appear as ``file_edit`` events
    # against ``.morph/hooks/logs/opencode-plugin.log`` every time the
    # plugin writes a log line, which polluted generated eval YAMLs
    # with log-file paths as their edit target.
    "/.morph/",
)

# Low-signal tool-output texts we always drop.
_NOISE_TOOL_OUTPUTS: tuple[str, ...] = (
    "(no output)",
    "Wrote file successfully.",
    "Edit applied successfully.",
    "File created successfully.",
    "Successfully wrote file.",
)

# Substrings that mark an output as high-signal.  Used both to promote and
# to decide whether a long output is worth keeping.
_ERROR_MARKERS: tuple[str, ...] = (
    "error", "Error", "ERROR",
    "Traceback", "exception", "Exception",
    "failed", "FAILED", "Failed",
    "not found", "No such file",
    "SyntaxError", "AssertionError", "TypeError",
    "stderr",
)

# Substrings that mark test-result output as high-signal.
_TEST_RESULT_MARKERS: tuple[str, ...] = (
    "passed", "PASSED", "failed", "FAILED",
    " test ", "pytest", "unittest",
    "Ran ", "OK",
)

# Phrases that make a reasoning item a summary of completed work rather than
# a live diagnosis.  These consistently appear AFTER the fix in real traces
# and contaminate the replay prompt with post-hoc narration.
_SUMMARY_PHRASES: tuple[str, ...] = (
    "all done",
    "all working",
    "we've completed",
    "we have completed",
    "let me summarize",
    "let me provide a summary",
    "provide a summary",
    "summarize what was done",
    "summary of what we",
    "in this conversation",
    "let me clean up",
    "successfully demonstrated",
    "all cli commands work",
    "everything is working",
    "task is complete",
)

# Phrases that promote reasoning to high-signal diagnosis / debugging context.
_DIAGNOSIS_MARKERS: tuple[str, ...] = (
    "bug", "error", "fix", "issue", "problem", "failing", "failed",
    "root cause", "because", "crashed", "exception", "broken",
    "cause", "investigate", "trace", "debug", "diagnose",
    "missing", "incorrect", "wrong", "unexpected",
)

# Phrases that indicate the agent is iterating on its OWN just-written code
# rather than diagnosing pre-existing behaviour.  These are in-turn rework
# artifacts and muddy the replay context; demote them hard.
_REWORK_PHRASES: tuple[str, ...] = (
    "let me refactor",
    "i need to refactor",
    "let me fix the test",
    "i need to fix the test",
    "fix the test file",
    "fix the tests",
    "doesn't accept",
    "don't accept a",
    "doesn't work because",
    "let me update the test",
    "update the test file",
    "update the tests",
    "import the functions correctly",
    "use the test file path",
)

# Phrases that mark the END of the agent's "core work" phase within a single
# turn — usually the point where the agent transitions to verifying its own
# output (running tests, smoke-testing CLI commands) or cleaning up.  Events
# after this boundary add no signal for replay because the model under test
# is supposed to produce the result itself, not re-observe the agent's
# verification loop.  We truncate the turn span at the first such marker.
_PHASE_BOUNDARY_PHRASES: tuple[str, ...] = (
    "let me run the tests",
    "run the tests to verify",
    "verify everything works",
    "verify the fix",
    "verify the bug",
    "let me verify",
    "let me also test",
    "let me test the",
    "now let me test",
    "let me check that",
    "let me try to",
    "let me run ",
    "let me execute",
    "all tests pass. let me",
    "tests passed. let me",
)

# Tokens from pytest/Python stderr warnings that are almost never useful signal.
_PYTEST_WARNING_MARKERS: tuple[str, ...] = (
    "NotOpenSSLWarning",
    "PytestDeprecationWarning",
    "DeprecationWarning",
    "warnings.warn(",
    "/site-packages/",
    "LibreSSL",
)


# --- Phase-aware filtering ------------------------------------------------
#
# Each extracted turn is classified as "create" / "modify" / "fix" / "other"
# from the user prompt text.  Phase drives which reasoning and tool_outputs
# belong in the replay context so the prompt represents exactly ONE
# coherent step of the workflow:
#
#   create  — build something new; planning/creation reasoning welcome
#   modify  — change existing code (e.g. "introduce a bug"); CLI-demo
#             outputs and verification reasoning are the agent's own
#             after-the-fact demonstration and must not leak into the
#             replay prompt
#   fix     — fix a bug; test-fixture refactoring chatter is unrelated
#             to the fix and must be excluded
#   other   — fall back to previous (phase-agnostic) behaviour

_FIX_KEYWORDS: tuple[str, ...] = (
    "fix the", "fix a ", "fix this", "debug the", "debug a ",
    "resolve the", "repair the", "patch the",
)
_MODIFY_KEYWORDS: tuple[str, ...] = (
    "introduce a bug", "introduce bug", "add a bug", "break the",
    "make it fail", "modify the", "change the ", "update the ",
    "refactor the",
)
_CREATE_KEYWORDS: tuple[str, ...] = (
    "create ", "build ", "scaffold ", "implement ", "make a ",
    "generate ", "write a ", "add a new", "set up ",
)


def _classify_turn_phase(user_text: str) -> str:
    """Return the workflow phase for a user turn: create / modify / fix /
    other.

    Detection is keyword-based on the ORIGINAL user prompt (not the
    agent's reasoning), so a turn where the user says "fix the bug" is
    classified as "fix" regardless of what the agent later does.  Fix
    takes priority over modify (the prompt "fix the bug" would also
    match "the" from modify patterns if fix wasn't checked first).
    """
    if not user_text:
        return "other"
    t = user_text.lower().strip()
    if any(k in t for k in _FIX_KEYWORDS):
        return "fix"
    if any(k in t for k in _MODIFY_KEYWORDS):
        return "modify"
    if any(k in t for k in _CREATE_KEYWORDS):
        return "create"
    return "other"


# Reasoning phrases signalling a CLI demonstration / verification — the
# agent is running the code it just wrote to show it works (or fails).
# These are never the task itself, just the agent's demo.
_DEMO_REASONING_PHRASES: tuple[str, ...] = (
    "demonstrate the failing",
    "demonstrate the bug",
    "demonstrate the fail",
    "show the failing behavior",
    "show the fail",
    "run the list command to demonstrate",
    "run the list command",
    "run the add command",
    "run the done command",
    "run the cli",
    "test the cli",
    "test all cli",
    "now let me run",
    "let me also run",
    "let me run the add",
    "let me run the list",
    "run the list command to verify",
)


# Reasoning phrases about refactoring / reworking the test fixture
# (distinct from ``_REWORK_PHRASES`` which captures generic rework).
# For a "fix the bug" turn this chatter is unrelated to the fix and
# would mislead a replay model.
_TEST_REFACTOR_PHRASES: tuple[str, ...] = (
    "update the test to",
    "update the test file",
    "update the tests to",
    "fix the test file",
    "refactor the test",
    "use the test file path",
    "test_file for both",
    "use a test fixture",
    "tasks_file for both",
    "existing tasks from ~",
    "existing tasks from /",
    "isolated test fixture",
    "add a test for",
    "add an actual test",
    "add a proper test",
    "write a test for",
    "add a unit test",
    "add tests for",
)


# Tool output markers that indicate a CLI demonstration (the agent
# running the user-facing CLI it just wrote / modified).  These are NOT
# failure signals and leak the deliverable into the replay prompt.
_CLI_DEMO_OUTPUT_MARKERS: tuple[str, ...] = (
    "Added task ",
    "Marked task ",
    "Task deleted",
    "No tasks.",
    "Task not found",
)

_LIST_OUTPUT_RE = re.compile(r"\[[X ]\]\s+\d+:")
# A file-path-ending pattern: a line ends with ``.ext`` preceded by a
# path-looking segment.  Matches anywhere in a line so we tolerate
# ``_tool_summary`` prefixes like ``Tool output (bash): /path/x.py``.
_FILE_PATH_ENDING_RE = re.compile(
    r"/[\w./\-]+\.(?:py|ts|tsx|js|jsx|go|rs|md|json|yaml|yml|txt|html|css|rb|java|kt|c|cc|cpp|h|hpp|sh)\s*$"
)


def _is_demo_reasoning(text: str) -> bool:
    """True when reasoning is about CLI demonstration / verification."""
    if not text:
        return False
    low = text.lower()
    return any(p in low for p in _DEMO_REASONING_PHRASES)


def _is_test_refactor_reasoning(text: str) -> bool:
    """True when reasoning is about refactoring / updating the test fixture.

    Distinct from ``_is_rework_reasoning`` which catches generic rework.
    This targets the specific test-fixture chatter that polluted fix-bug
    replay prompts (e.g. "The test failed because the output shows
    existing records from the default store path, so I need to update
    the test to use the test fixture for both saving and loading").
    """
    if not text:
        return False
    low = text.lower()
    return any(p in low for p in _TEST_REFACTOR_PHRASES)


def _is_cli_demo_tool_output(text: str) -> bool:
    """True when a tool_output is a CLI demo rather than a failure signal.

    Keeps genuine error / test-failure output — a tool output that
    contains an ``_ERROR_MARKERS`` / ``_TEST_RESULT_MARKERS`` token is
    never treated as demo even if it also matches a demo marker.
    """
    if not text:
        return False
    if any(m in text for m in _ERROR_MARKERS):
        return False
    if any(m in text for m in _TEST_RESULT_MARKERS):
        return False
    if any(m in text for m in _CLI_DEMO_OUTPUT_MARKERS):
        return True
    if _LIST_OUTPUT_RE.search(text):
        return True
    return False


def _is_file_listing_output(text: str) -> bool:
    """True when a tool_output is a multi-line file-path listing.

    Glob or ``ls``-style output with several source paths — not a
    failure signal, just file discovery noise.  Tolerates ``_tool_summary``
    prefixes like ``Tool output (bash): /path/x.py`` on the first line.
    """
    if not text or "\n" not in text:
        return False
    if any(m in text for m in _ERROR_MARKERS):
        return False
    if any(m in text for m in _TEST_RESULT_MARKERS):
        return False
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return False
    path_like = sum(1 for ln in lines if _FILE_PATH_ENDING_RE.search(ln))
    # Treat as file-listing when every non-empty line ends in a
    # recognisable source-file path (allowing the leading prefix line).
    return path_like >= 2 and path_like == len(lines)


def _is_summary_reasoning(text: str) -> bool:
    """True when a reasoning item is a post-completion summary."""
    if not text:
        return True
    low = text.strip().lower()
    for phrase in _SUMMARY_PHRASES:
        if phrase in low:
            return True
    return False


def _reasoning_signal_score(text: str) -> int:
    """Score a reasoning item: diagnosis > action > plain > summary > rework."""
    if _is_summary_reasoning(text):
        return -10
    low = text.lower()
    score = 1
    if any(m in low for m in _DIAGNOSIS_MARKERS):
        score += 5
    if any(m in low for m in ("need to", "i'll", "now i'll", "let me check", "let me look")):
        score += 1
    # Demote rework reasoning so primary diagnosis / initial plans win the
    # top-N slot.  "Let me refactor the test file" / "I need to fix the test"
    # are iteration artifacts, not context that helps the next run.
    if _is_rework_reasoning(text):
        score -= 8
    return score


def _is_rework_reasoning(text: str) -> bool:
    """True when reasoning is about iterating on the agent's own just-written code."""
    if not text:
        return False
    low = text.lower()
    return any(phrase in low for phrase in _REWORK_PHRASES)


def _is_phase_boundary_reasoning(text: str) -> bool:
    """True when reasoning signals entering a verification/cleanup/summary phase.

    Used to truncate the turn's event span BEFORE the agent's follow-up
    activity (running tests, smoke-testing CLI, cleanup, summary).  These
    events are part of the turn span but carry no useful context for the
    model under replay: they are the agent's own feedback loop on its own
    output, not information the replay model needs to reproduce the result.
    """
    if not text:
        return False
    low = text.strip().lower()
    if _is_summary_reasoning(text):
        return True
    for phrase in _PHASE_BOUNDARY_PHRASES:
        if phrase in low:
            return True
    return False


def _is_pytest_warning_noise(text: str) -> bool:
    """True when a tool output is dominated by pytest / Python warning noise.

    Catches the familiar NotOpenSSLWarning / PytestDeprecationWarning /
    urllib3 preamble that pytest prints before any actual test result.
    """
    if not text:
        return False
    hits = sum(1 for m in _PYTEST_WARNING_MARKERS if m in text)
    if hits >= 2:
        return True
    if "warnings.warn(" in text and "/site-packages/" in text:
        return True
    return False


def _is_noise_path(path: str) -> bool:
    """Heuristic: True for paths that should be excluded from agentic context.

    Catches dependency trees, build caches, VCS internals, and glob patterns
    that happen to be recorded as file paths in traces.
    """
    if not isinstance(path, str) or not path.strip():
        return True
    p = path.strip()
    if "*" in p or "?" in p:
        return True
    low = p.lower()
    for frag in _NOISE_PATH_FRAGMENTS:
        if frag in low:
            return True
    return False


def _is_self_referential_content(path: str, content: str) -> bool:
    """True when a file_read's 'content' is just the path itself.

    Morph sometimes records glob/ls-style results as file_read events where
    the "content" field is a literal copy of the requested path or directory.
    These add zero signal beyond the path list.  Only an exact match is
    treated as self-referential so genuinely small file content is kept.
    """
    if not content:
        return True
    return content.strip() == path.strip()


def _is_low_signal_tool_output(line: str) -> bool:
    """True for tool-summary strings that carry no useful signal."""
    if not line:
        return True
    # Raw tool_call payloads are intent, not output — exclude from replay.
    if line.startswith("Tool call:"):
        return True
    for noise in _NOISE_TOOL_OUTPUTS:
        if noise in line:
            return True
    # A `<path>...<content>...` wrapped file dump duplicates the Files section.
    if "<path>" in line and "<content>" in line:
        return True
    # `ls -la` style directory dumps add noise without actionable info.
    if _is_directory_listing(line):
        return True
    # Outputs with multiple references to noise paths (glob/grep dumps).
    if _has_multiple_noise_paths(line, min_count=2):
        return True
    if _is_dominated_by_noise_paths(line):
        return True
    # Pytest / Python stderr warning preamble is noise, not a test result.
    if _is_pytest_warning_noise(line):
        return True
    return False


def _is_directory_listing(text: str) -> bool:
    """True for `ls -la` style listings: 'total N' header + drwx/rw permission lines."""
    if "drwx" not in text and "-rw-" not in text:
        return False
    lower = text.lower()
    if "total " in lower and ("drwx" in lower or "-rw-" in lower):
        return True
    perm_lines = sum(
        1 for ln in text.splitlines()
        if ln.lstrip().startswith(("drwx", "-rw-", "lrw-"))
    )
    return perm_lines >= 2


def _has_multiple_noise_paths(text: str, *, min_count: int = 2) -> bool:
    """True when the text mentions a noise path fragment at least ``min_count`` times."""
    low = text.lower()
    total = 0
    for frag in _NOISE_PATH_FRAGMENTS:
        total += low.count(frag)
        if total >= min_count:
            return True
    return False


def _is_dominated_by_noise_paths(text: str, *, threshold: float = 0.3) -> bool:
    """True when >= threshold fraction of lines reference a noise path."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 3:
        return False
    noise = sum(1 for ln in lines if any(f in ln.lower() for f in _NOISE_PATH_FRAGMENTS))
    return noise / len(lines) >= threshold


def _tool_output_signal_score(line: str) -> int:
    """Rank a tool-summary line: higher = more worth keeping.

    Priorities (descending): errors/stderr, test results, generic non-empty
    output, "Tool call:" (has params but no result yet).
    """
    if not line:
        return 0
    score = 1
    if any(m in line for m in _ERROR_MARKERS):
        score += 10
    if any(m in line for m in _TEST_RESULT_MARKERS):
        score += 5
    if line.startswith("Tool call:"):
        score -= 1
    if "(truncated)" in line:
        score += 1
    return score


def _dedupe_reasoning(items: list[str]) -> list[str]:
    """Collapse near-duplicate reasoning lines.

    Real traces often contain variants of the same thought (e.g.
    'I need to explore X', 'Need to explore X', 'Let me explore X').
    We keep the latest distinct-enough item.
    """
    def _sig(s: str) -> str:
        low = s.strip().lower()
        for lead in ("i need to ", "need to ", "let me ", "i'll ", "i will ",
                     "first, ", "now, ", "now i'll ", "now i will "):
            if low.startswith(lead):
                low = low[len(lead):]
                break
        return " ".join(low.split())[:80]

    kept: list[str] = []
    seen_sigs: list[str] = []
    for item in items:
        sig = _sig(item)
        if not sig:
            continue
        is_dup = False
        for prev in seen_sigs:
            if sig == prev or sig in prev or prev in sig:
                is_dup = True
                break
        if is_dup:
            continue
        kept.append(item)
        seen_sigs.append(sig)
    return kept

# Matches short bare continuation phrases (exact) and longer agent-control
# workflow prompts that start with a continuation directive followed by an
# "or clarify" fallback.  The DOTALL flag lets .* span newlines so multi-line
# orchestration messages are also caught.
_CONTINUE_RE = re.compile(
    r"^(?:"
    r"(?:continue|go ahead|keep going|proceed)\.?"   # short exact phrases
    r"|continue if you have next steps.*"             # agent-control prefix + any suffix
    r")$",
    re.IGNORECASE | re.DOTALL,
)


def _event_sort_key(index: int, event: Any) -> tuple[float, int]:
    if not isinstance(event, dict):
        return (float("inf"), index)
    seq = event.get("seq")
    if type(seq) is bool:
        return (float(index), index)
    if isinstance(seq, (int, float)):
        return (float(seq), index)
    return (float(index), index)


def _text_from_event(event: dict) -> str:
    """Extract text content from an event's payload (multiple field names).

    Checks ``text`` first (Morph's canonical field) and falls back to
    ``content`` / ``output`` / ``message`` for traces produced by older or
    alternative adapters.  Used for both pair detection and agentic
    context so that turn extraction and context rendering agree on what
    counts as event text.
    """
    payload = event.get("payload")
    if isinstance(payload, dict):
        for key in ("text", "content", "output", "message"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return ""


# Retained as a historical alias — some tests / docs reference
# ``_extract_text`` directly.  The two helpers were split when the adapter
# only understood ``payload.text``; they now share a single implementation.
_extract_text = _text_from_event


def _tool_summary(event: dict, *, max_output_chars: int = 800) -> str | None:
    """Render a tool_call / tool_result / tool_output event as a single line.

    Understands both the legacy ``arguments``/``args`` payload shape and the
    current Morph shape where a tool_call carries ``input`` (a JSON-encoded
    command/args string) and ``title``.  Output payloads use ``text``.
    """
    payload = event.get("payload")
    if not isinstance(payload, dict):
        return None
    kind = event.get("kind", "")
    name = payload.get("name", payload.get("tool", ""))
    if kind == "tool_call":
        title = payload.get("title")
        args: Any = payload.get("arguments", payload.get("args"))
        if args is None:
            args = payload.get("input")
        if isinstance(args, dict):
            args_str = json.dumps(args, ensure_ascii=False)
        elif isinstance(args, str):
            args_str = args
        else:
            args_str = ""
        args_str = args_str.strip()[:max_output_chars]
        label = f"Tool call: {name}" if name else "Tool call"
        if args_str:
            body = f"{label}({args_str})"
        else:
            body = label
        if isinstance(title, str) and title.strip() and title.strip() not in body:
            body = f"{body} — {title.strip()}"
        return body
    text = _text_from_event(event)
    if text:
        truncated = text[:max_output_chars]
        if len(text) > max_output_chars:
            truncated += "... (truncated)"
        label = f"Tool output ({name})" if name else "Tool output"
        return f"{label}: {truncated}"
    return None


def _extract_file_from_event(event: dict) -> tuple[str, str] | None:
    """Return (path, content) from a file_read/file_edit event.

    Understands these content field names, in priority order:
        - ``content``  (historical / test fixtures)
        - ``new_content`` (Morph file_edit payloads)
        - ``text`` (Morph generic)
    """
    payload = event.get("payload")
    if not isinstance(payload, dict):
        return None
    path = payload.get("path")
    if not isinstance(path, str) or not path.strip():
        return None
    for key in ("content", "new_content", "text"):
        val = payload.get(key)
        if isinstance(val, str):
            return path.strip(), val
    return None


def _extract_edit_input_strings(event: dict) -> dict[str, str] | None:
    """Parse ``payload.input`` of a ``file_edit`` event for old/new strings.

    Morph's OpenCode adapter records ``payload.input`` as a JSON-encoded
    dict containing ``filePath``, ``oldString`` and ``newString``.  The
    ``oldString`` is the EXACT code the edit replaced — i.e. the pre-edit
    state — and is invaluable for replay: for a "fix bug" turn this is the
    buggy code the model is supposed to fix; for an "introduce bug" turn
    this is the clean starting state.  ``new_content``/``newString`` alone
    is only the post-edit region and leaks the agent's solution.

    Returns a dict with ``old_string`` and ``new_string`` (may be empty
    strings) when parsing succeeds, or ``None`` when the payload does not
    carry a parseable ``input`` field.
    """
    payload = event.get("payload")
    if not isinstance(payload, dict):
        return None
    raw = payload.get("input")
    if not isinstance(raw, str):
        return None
    raw = raw.strip()
    if not raw.startswith("{"):
        return None
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if not isinstance(parsed, dict):
        return None
    old_str = parsed.get("oldString", parsed.get("old_string", ""))
    new_str = parsed.get("newString", parsed.get("new_string", ""))
    if not isinstance(old_str, str):
        old_str = ""
    if not isinstance(new_str, str):
        new_str = ""
    return {"old_string": old_str, "new_string": new_str}


_FILE_CONTENT_MARKUP_RE = re.compile(
    r"<path>([^<]+)</path>\s*(?:<type>[^<]+</type>\s*)?<content>(.*?)</content>",
    re.DOTALL,
)


_LINE_NUMBER_PREFIX_RE = re.compile(r"^\s*(\d+):\s?")


def _strip_line_number_prefix(text: str) -> str:
    """Remove the leading ``N: `` line-number prefix OpenCode adds to read output.

    OpenCode's read tool returns file content as:
        1: import argparse
        2: import json
        ...
    We strip the ``\\d+:\\s`` prefix so the snippet looks like real source code.
    Lines that don't match the pattern are kept verbatim.
    """
    cleaned: list[str] = []
    for line in text.split("\n"):
        m = _LINE_NUMBER_PREFIX_RE.match(line)
        if m:
            cleaned.append(line[m.end():])
        else:
            cleaned.append(line)
    return "\n".join(cleaned)


def _extract_file_content_from_tool_result(event: dict) -> tuple[str, str] | None:
    """Return (path, content) from a read-style ``tool_result`` event.

    When the agent calls the read tool, Morph records the FULL file content
    in the subsequent ``tool_result`` event's ``payload.text`` as
    ``<path>...</path>\\n<type>file</type>\\n<content>\\n1: line1\\n...</content>``.
    This is the fullest available source of file state — richer than
    ``file_edit.new_content`` which is only the replaced region, and
    richer than ``file_read.text`` which in this Morph version is just the
    path again.

    Returns ``None`` when the event is not a read tool_result.
    """
    if not isinstance(event, dict) or event.get("kind") != "tool_result":
        return None
    payload = event.get("payload")
    if not isinstance(payload, dict):
        return None
    text = payload.get("text")
    if not isinstance(text, str) or "<content>" not in text:
        return None
    m = _FILE_CONTENT_MARKUP_RE.search(text)
    if not m:
        return None
    path = m.group(1).strip()
    body = m.group(2)
    if body.startswith("\n"):
        body = body[1:]
    if body.endswith("\n"):
        body = body[:-1]
    content = _strip_line_number_prefix(body)
    if not path:
        explicit = payload.get("path")
        if isinstance(explicit, str) and explicit.strip():
            path = explicit.strip()
    if not path:
        return None
    return path, content


def _parse_iso_to_utc(s: str) -> datetime | None:
    raw = s.strip()
    if not raw:
        return None
    try:
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _trace_first_event_ts(trace_json: dict) -> datetime | None:
    events = trace_json.get("events")
    if not isinstance(events, list) or not events:
        return None
    first = events[0]
    if not isinstance(first, dict):
        return None
    raw = first.get("ts")
    if not isinstance(raw, str):
        return None
    return _parse_iso_to_utc(raw)


def _sort_events(events: list) -> list[dict]:
    ordered = sorted(enumerate(events), key=lambda ie: _event_sort_key(ie[0], ie[1]))
    return [ev for _, ev in ordered]


def _extract_file_context_from_events(
    sorted_events: list[dict],
    turn_end: int,
    *,
    include_edits: bool = False,
    max_files: int = 5,
) -> list[dict]:
    """LEGACY FALLBACK: scan trace events for file_read/file_edit."""
    allowed = _FILE_READ_KINDS | _FILE_EDIT_KINDS if include_edits else _FILE_READ_KINDS
    by_path: dict[str, tuple[int, str, str]] = {}
    for i in range(min(turn_end, len(sorted_events))):
        ev = sorted_events[i]
        if not isinstance(ev, dict) or ev.get("kind") not in allowed:
            continue
        result = _extract_file_from_event(ev)
        if result is None:
            continue
        path, content = result
        by_path[path] = (i, path, content)
    entries = sorted(by_path.values(), key=lambda t: t[0], reverse=True)
    return [{"path": p, "content": c} for _, p, c in entries[:max_files]]


def _extract_agentic_context_from_events(
    sorted_events: list[dict],
    turn_start: int,
    prev_turn_start: int | None,
    *,
    turn_end: int | None = None,
    max_prior_turns: int = 1,
    max_tool_outputs: int = 4,
    # Keep up to 3 read-only file snapshots per turn so sibling files
    # (e.g. a package's ``__init__.py`` that defines handlers called
    # from a ``__main__.py`` dispatcher) survive into the agentic
    # context.  The target-selection cross-file resolver uses these
    # as "secondary sources" to follow dispatch arrows into the
    # handler that actually implements a named command.  The primary
    # buggy file is still the oldest read (the one the trace touched
    # first), so the default-1 behaviour is preserved for single-
    # file turns.
    max_file_reads: int = 3,
    max_file_edits: int = 2,
    max_errors: int = 2,
    max_reasoning: int = 1,
    max_file_content_chars: int = 16_000,
) -> dict[str, Any]:
    """Extract agentic context from trace events surrounding a user turn.

    Window semantics (all strictly scoped to the current turn so that future
    turns never leak into earlier prompts, and earlier turns' unrelated
    activity is not pulled into the current one):

    * ``file_reads`` / ``file_edits`` — scanned across
      ``[turn_start, effective_end)`` where ``effective_end`` is the index
      just past the final assistant event inside this turn, OR just before
      the first reasoning event that signals entering a verification /
      cleanup / summary phase — whichever comes first.  Only files that the
      agent actually touched as part of its CORE work for THIS user turn
      survive; smoke-tests and cleanup edits are excluded.
    * ``tool_outputs`` — scanned across the same
      ``[turn_start, effective_end)`` window.  Post-phase-boundary CLI
      smoke-tests ("Added task 3", "Marked task 1 as done") are excluded.
    * ``errors`` — same window.
    * ``reasoning`` — scanned across ``[turn_start, reasoning_upper)`` where
      ``reasoning_upper`` is the final assistant index or the phase
      boundary, whichever is earlier.  Post-hoc summaries and verification
      narration are dropped.
    * ``prior_assistant`` — scanned across ``[window_start, turn_start)``
      only.  This is the one place where cross-turn context is allowed: it
      surfaces the previous turn's assistant reply so the model knows what
      was already said.

    All lists are bounded so the formatted prompt stays readable.
    """
    n = len(sorted_events)
    if turn_end is None:
        turn_end = n
    turn_end = min(turn_end, n)
    turn_start = max(0, min(turn_start, n))
    window_start = prev_turn_start if prev_turn_start is not None else 0
    window_start = max(0, min(window_start, n))

    # Classify the phase of this turn from the user prompt text.  The
    # event at turn_start is the user prompt.  Phase drives reasoning /
    # tool_output filtering so each replay prompt represents ONE
    # coherent step (create / modify / fix) instead of a mix.
    phase = "other"
    user_text = ""
    if 0 <= turn_start < n:
        ev0 = sorted_events[turn_start]
        if isinstance(ev0, dict) and ev0.get("kind") in _USER_KINDS:
            user_text = _text_from_event(ev0) or ""
            phase = _classify_turn_phase(user_text)
    logger.info(
        "event=agentic_phase_classified phase=%s prompt_preview=%r",
        phase, user_text[:100].replace("\n", " "),
    )

    tool_candidates: list[str] = []
    prior_assistant: list[str] = []
    errors: list[str] = []
    reasoning_raw: list[str] = []

    # Determine the "effective end" for this turn.  Two upper bounds apply:
    #
    # 1. Just past the final assistant event within [turn_start, turn_end).
    #    Nothing after the final assistant belongs to this turn.
    # 2. A reasoning phase-boundary marker.  Within a single turn, the
    #    agent often transitions from core work to verification / smoke
    #    testing / cleanup.  Those follow-up events add no signal for
    #    replay — the model under test is supposed to produce the result,
    #    not observe the agent validating its own output.
    #
    # Wrinkle: a "verify"-style boundary (e.g. "I need to verify the bug
    # was introduced correctly") can appear in the MIDDLE of the agent's
    # core work when the agent iterates on its own edit to refine it.  If
    # additional ``file_edit`` events follow the boundary, the verify was
    # an intra-step check, not a terminal phase — we skip past it and
    # look for a TERMINAL boundary (strong summary / cleanup marker)
    # after the last file_edit instead.
    last_assistant_idx = -1
    for i in range(turn_end - 1, turn_start - 1, -1):
        ev = sorted_events[i]
        if isinstance(ev, dict) and ev.get("kind") in _ASSISTANT_KINDS:
            last_assistant_idx = i
            break
    if last_assistant_idx >= turn_start:
        effective_end_by_assistant = last_assistant_idx + 1
    else:
        effective_end_by_assistant = turn_end

    def _find_boundary(lo: int, hi: int) -> int:
        for j in range(lo, hi):
            ev = sorted_events[j]
            if not isinstance(ev, dict):
                continue
            if ev.get("kind") not in _REASONING_KINDS:
                continue
            text = _text_from_event(ev)
            if text and _is_phase_boundary_reasoning(text):
                return j
        return hi

    phase_boundary_idx = _find_boundary(turn_start, turn_end)

    def _edit_paths(lo: int, hi: int) -> set[str]:
        paths: set[str] = set()
        for j in range(max(lo, 0), min(hi, n)):
            ev = sorted_events[j]
            if not isinstance(ev, dict):
                continue
            if ev.get("kind") not in _FILE_EDIT_KINDS:
                continue
            payload = ev.get("payload")
            if isinstance(payload, dict):
                p = payload.get("path", "")
                if isinstance(p, str) and p:
                    paths.add(p)
        return paths

    if phase_boundary_idx < turn_end:
        last_edit_after_boundary = -1
        for j in range(turn_end - 1, phase_boundary_idx - 1, -1):
            ev = sorted_events[j]
            if isinstance(ev, dict) and ev.get("kind") in _FILE_EDIT_KINDS:
                last_edit_after_boundary = j
                break
        if last_edit_after_boundary > phase_boundary_idx:
            # Post-boundary edits exist.  Decide whether they are
            # genuine core-work iteration (same path(s) as before the
            # boundary — e.g. the agent re-tries its edit because the
            # first bug attempt didn't actually break anything) OR
            # unrelated rework drift (new paths — e.g. after fixing
            # the bug, the agent veers into test-fixture refactoring).
            #
            # If post-boundary edits target only paths already touched
            # before the boundary, treat this as mid-work verification
            # and skip past to find a TERMINAL marker.  Otherwise keep
            # the boundary — the later edits are drift and must not
            # pollute the replay prompt.
            pre_paths = _edit_paths(turn_start, phase_boundary_idx)
            post_paths = _edit_paths(phase_boundary_idx, turn_end)
            if post_paths and pre_paths and post_paths.issubset(pre_paths):
                phase_boundary_idx = _find_boundary(
                    last_edit_after_boundary + 1, turn_end
                )

    effective_end = min(effective_end_by_assistant, phase_boundary_idx)
    if effective_end <= turn_start:
        effective_end = effective_end_by_assistant

    # --- File state extraction ---------------------------------------------
    #
    # Priority order for the snippet shown per path (lowest number wins):
    #
    # 0. Read state: the full file content captured by an OpenCode read
    #    tool_result (or a legacy ``file_read`` payload with content).
    #    This is the PRE-modification state the agent saw when reading
    #    the file — exactly the starting point a replay model should
    #    reason from.
    # 1. First creation edit's new_content (edit with empty oldString):
    #    captures "the full file the agent just created" before any
    #    subsequent refactors.  Most useful for "create X" turns where
    #    no prior read exists.
    # 2. First edit's ``oldString`` (from the edit's ``input`` JSON):
    #    the exact code the first modifying edit replaced.  Partial
    #    snippet but represents the starting state of the replaced
    #    region.
    # 3. Last edit's new_content: last-resort fallback (leaks the
    #    agent's solution, but better than nothing for turns with no
    #    prior reads and no clear creation point).
    #
    # Within a single priority tier, earliest event wins for sources 0-2
    # (they represent "the starting state") and latest wins for source 3
    # (which represents "the current post-edit state").
    per_path: dict[str, dict[str, Any]] = {}
    _PRIO = {
        "read": 0,
        "new_content_creation": 1,
        "oldString": 2,
        "new_content_fallback": 3,
    }

    def _register(path: str, *, idx: int, content: str, source: str) -> None:
        if not path or _is_noise_path(path):
            return
        entry = per_path.setdefault(path, {})
        prio = _PRIO[source]
        existing_prio = entry.get("prio")
        existing_idx = entry.get("source_idx", -1)
        take = False
        if existing_prio is None or prio < existing_prio:
            take = True
        elif prio == existing_prio:
            if source == "new_content_fallback":
                take = idx > existing_idx
            else:
                take = idx < existing_idx
        if take:
            entry.update({
                "path": path,
                "content": content,
                "source": source,
                "source_idx": idx,
                "prio": prio,
            })
        entry["last_idx"] = max(entry.get("last_idx", idx), idx)

    # Track an "anchor" for each path: a short snippet (typically the
    # ``oldString`` from a file_edit) that identifies the relevant
    # region of the file.  Used only when the chosen content exceeds
    # the small-file threshold — we then extract a window around the
    # anchor instead of truncating from char 0.
    anchors: dict[str, str] = {}

    def _set_anchor(path: str, anchor: str) -> None:
        if not path or not anchor:
            return
        # Prefer the earliest / most focused anchor; keep shortest
        # non-empty anchor so the window is most targeted.
        existing = anchors.get(path)
        if existing is None or (0 < len(anchor) < len(existing)):
            anchors[path] = anchor

    for i in range(turn_start, effective_end):
        ev = sorted_events[i]
        if not isinstance(ev, dict):
            continue
        kind = ev.get("kind", "")
        if kind == "tool_result":
            result = _extract_file_content_from_tool_result(ev)
            if result is not None:
                path, content = result
                if content and not _is_self_referential_content(path, content):
                    _register(path, idx=i, content=content, source="read")
            continue
        if kind in _FILE_READ_KINDS:
            # Legacy / test-fixture shape: file_read carries the content
            # directly in ``content`` / ``new_content`` / ``text``.
            result = _extract_file_from_event(ev)
            if result is not None:
                path, content = result
                if content and not _is_self_referential_content(path, content):
                    _register(path, idx=i, content=content, source="read")
            continue
        if kind in _FILE_EDIT_KINDS:
            payload = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
            path = payload.get("path") if isinstance(payload, dict) else None
            if not isinstance(path, str) or not path.strip():
                continue
            path = path.strip()
            if _is_noise_path(path):
                continue
            strings = _extract_edit_input_strings(ev)
            old_s = (strings or {}).get("old_string", "")
            new_s = (strings or {}).get("new_string", "")
            if not new_s:
                fallback = _extract_file_from_event(ev)
                if fallback is not None:
                    _, new_s = fallback
            # Some OpenCode-style loggers record ``file_edit`` events
            # whose only content field is the path itself (e.g. hook
            # plugins that tail their own log file).  The fallback above
            # would otherwise register the path string as "file content"
            # and emit it verbatim as "Starting code" in replay prompts.
            if _is_self_referential_content(path, old_s):
                old_s = ""
            if _is_self_referential_content(path, new_s):
                new_s = ""
            if not old_s and not new_s:
                continue
            # The oldString identifies the edit's anchor region inside
            # the full file (from a prior read).  Save it for use if
            # we need to window a large file's snippet.
            if old_s:
                _set_anchor(path, old_s)
            if old_s:
                _register(path, idx=i, content=old_s, source="oldString")
            elif new_s:
                # Pure creation (no oldString) — this edit's new_content
                # is the file the agent just wrote.
                _register(path, idx=i, content=new_s, source="new_content_creation")
            if new_s:
                # Last-resort fallback candidate; only wins if no higher
                # priority source for this path is ever found.
                _register(path, idx=i, content=new_s, source="new_content_fallback")

    def _windowed_snippet(
        content: str,
        anchor: str,
        *,
        max_chars: int,
        lines_before: int = 40,
        lines_after: int = 40,
    ) -> str:
        """Return a window around the first ``anchor`` occurrence.

        If the anchor isn't found, falls back to a head truncation so
        we never return empty content.  The window is line-aligned and
        respects ``max_chars`` as a hard upper bound.
        """
        if not content:
            return content
        if not anchor:
            return content[:max_chars] + "\n... (truncated)"
        # Use the first line of the anchor as a locator — multi-line
        # anchors are brittle to match verbatim against whole files.
        first_anchor_line = anchor.splitlines()[0].strip()
        if not first_anchor_line:
            return content[:max_chars] + "\n... (truncated)"
        lines = content.splitlines()
        anchor_line = -1
        for idx, ln in enumerate(lines):
            if first_anchor_line in ln:
                anchor_line = idx
                break
        if anchor_line < 0:
            return content[:max_chars] + "\n... (truncated)"
        lo = max(0, anchor_line - lines_before)
        hi = min(len(lines), anchor_line + lines_after + 1)
        window = "\n".join(lines[lo:hi])
        prefix = "" if lo == 0 else f"# ... (lines 1..{lo} elided)\n"
        suffix = "" if hi == len(lines) else f"\n# ... (lines {hi + 1}..{len(lines)} elided)"
        snippet = prefix + window + suffix
        if len(snippet) > max_chars:
            snippet = snippet[:max_chars] + "\n... (truncated)"
        return snippet

    def _cap_content(c: str, *, anchor: str = "") -> str:
        """Cap a file's content for inclusion in the replay prompt.

        Policy:

        * Small files (<= ``max_file_content_chars``) are returned
          verbatim so the replay model sees the complete context.  A
          typical CLI entry-point module (~2 KB / 70 lines) sits well
          within this budget — so the full buggy/clean state reaches
          the prompt and decisive lines are never hidden.
        * Larger files fall back to a targeted window around the edit
          anchor (``oldString`` when available).  This preserves the
          relevant region instead of head-truncating and losing the
          bug line.
        """
        if not c:
            return c
        if len(c) <= max_file_content_chars:
            return c
        return _windowed_snippet(c, anchor, max_chars=max_file_content_chars)

    # Split into edits-vs-reads for the rendered context.  Entries whose
    # winning source is ``read`` are rendered under "Files read during
    # session"; everything else under "Files modified during session".
    # This keeps the distinction visible in the prompt but the CONTENT
    # always reflects the best source we have.
    read_entries = [
        e for e in per_path.values()
        if e.get("source") == "read"
    ]
    edit_entries = [
        e for e in per_path.values()
        if e.get("source") != "read"
    ]

    def _pick_top_n(entries: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
        by_recency = sorted(entries, key=lambda e: e.get("last_idx", 0), reverse=True)
        top = by_recency[:n]
        top.sort(key=lambda e: e.get("last_idx", 0))
        return [
            {
                "path": e["path"],
                "content": _cap_content(
                    e.get("content", ""),
                    anchor=anchors.get(e["path"], ""),
                ),
                "source": e.get("source", ""),
                "source_idx": e.get("source_idx", 0),
            }
            for e in top
        ]

    if edit_entries:
        file_reads_sel: list[dict[str, Any]] = []
    else:
        file_reads_sel = _pick_top_n(read_entries, max_file_reads)
    file_edits_sel = _pick_top_n(edit_entries, max_file_edits)

    # Strip metadata from final presentation payload (keep the essentials).
    file_reads = [{"path": e["path"], "content": e["content"]} for e in file_reads_sel]
    file_edits = [{"path": e["path"], "content": e["content"]} for e in file_edits_sel]

    # Emit observability logs for each chosen snippet.
    for e in file_reads_sel + file_edits_sel:
        logger.info(
            "event=agentic_file_snippet path=%s source=%s "
            "source_idx=%d chars=%d lines=%d",
            e["path"], e["source"], e["source_idx"],
            len(e["content"]), e["content"].count("\n") + 1 if e["content"] else 0,
        )

    for i in range(turn_start, effective_end):
        ev = sorted_events[i]
        if not isinstance(ev, dict):
            continue
        kind = ev.get("kind", "")
        if kind in _TOOL_CALL_KINDS:
            # For "modify" (introduce-a-bug style) turns, the agent's
            # tool calls AFTER the edit are all demonstration of the
            # just-introduced behaviour — exactly the deliverable the
            # replay model is meant to produce.  The user's spec is
            # explicit: modify-phase prompts should include ONLY clean
            # code + instruction, no tool output.
            if phase == "modify":
                continue
            summary = _tool_summary(ev, max_output_chars=400)
            if not summary:
                continue
            if _is_low_signal_tool_output(summary):
                continue
            # Phase-aware exclusions for "fix" turns.  The agent's
            # after-the-fact CLI demonstration outputs and file
            # discovery listings are part of its own verification
            # loop, not signal the replay model needs.  Keep genuine
            # error / test-failure output (the minimal failure signal
            # the user wants preserved).
            if phase == "fix":
                if _is_cli_demo_tool_output(summary):
                    logger.debug(
                        "event=agentic_tool_output_dropped reason=cli_demo "
                        "phase=%s preview=%r",
                        phase, summary[:80],
                    )
                    continue
                if _is_file_listing_output(summary):
                    logger.debug(
                        "event=agentic_tool_output_dropped reason=file_listing "
                        "phase=%s preview=%r",
                        phase, summary[:80],
                    )
                    continue
            tool_candidates.append(summary)
        elif kind in _ERROR_KINDS:
            text = _text_from_event(ev)
            if text and len(errors) < max_errors:
                errors.append(text)

    if tool_candidates:
        scored = [
            (idx, _tool_output_signal_score(t), t)
            for idx, t in enumerate(tool_candidates)
        ]
        scored.sort(key=lambda s: (-s[1], -s[0]))
        picked = scored[:max_tool_outputs]
        picked.sort(key=lambda s: s[0])
        tool_outputs = [t for _, _, t in picked]
    else:
        tool_outputs = []

    # Reasoning window: strictly BEFORE the final assistant event within
    # this turn AND before the phase boundary.  Post-final / post-boundary
    # reasoning is almost always a summary ("let me summarize what we did")
    # or verification narration ("let me test the list command") — not
    # useful replay signal.
    if last_assistant_idx > turn_start:
        reasoning_upper = min(last_assistant_idx, effective_end)
    else:
        reasoning_upper = effective_end
    if reasoning_upper <= turn_start:
        reasoning_upper = effective_end
    # For "modify" (introduce-a-bug style) turns, any reasoning
    # describes where / how the agent introduced the bug — which IS
    # the deliverable.  Per the user's spec, modify-phase prompts
    # include ONLY clean code + instruction, so we skip reasoning
    # entirely.
    collect_reasoning = phase != "modify"
    if collect_reasoning:
        for i in range(turn_start, reasoning_upper):
            ev = sorted_events[i]
            if not isinstance(ev, dict):
                continue
            kind = ev.get("kind", "")
            if kind in _REASONING_KINDS:
                text = _text_from_event(ev)
                if not text or _is_summary_reasoning(text):
                    continue
                # Phase-aware reasoning exclusion.  Demo /
                # verification narration ("let me run the list command
                # to demonstrate the failing behavior") is never the
                # task itself.  For "fix" turns we additionally drop
                # test-fixture refactoring chatter since that's
                # unrelated to the bug fix.
                if phase == "fix":
                    if _is_demo_reasoning(text):
                        logger.debug(
                            "event=agentic_reasoning_dropped reason=demo "
                            "phase=%s preview=%r",
                            phase, text[:80],
                        )
                        continue
                    if _is_test_refactor_reasoning(text):
                        logger.debug(
                            "event=agentic_reasoning_dropped "
                            "reason=test_refactor phase=%s preview=%r",
                            phase, text[:80],
                        )
                        continue
                reasoning_raw.append(text)

    reasoning_deduped = _dedupe_reasoning(reasoning_raw)
    if reasoning_deduped and max_reasoning is not None and max_reasoning > 0:
        scored = [
            (idx, _reasoning_signal_score(t), t)
            for idx, t in enumerate(reasoning_deduped)
        ]
        # Sort by score desc; on tie, prefer EARLIER reasoning.  Within
        # a turn, early reasoning is typically diagnosis / planning
        # ("Found the bug — the return statement exits early"); later
        # reasoning is solution description or verification ("Now I'll
        # fix it by removing the return").  Earlier is less leaky for
        # replay while still giving the model task-coherent context.
        scored.sort(key=lambda s: (-s[1], s[0]))
        picked = scored[:max_reasoning]
        picked.sort(key=lambda s: s[0])
        reasoning = [t for _, _, t in picked]
    else:
        reasoning = reasoning_deduped

    for i in range(window_start, turn_start):
        ev = sorted_events[i]
        if not isinstance(ev, dict):
            continue
        if ev.get("kind", "") in _ASSISTANT_KINDS:
            text = _text_from_event(ev)
            if text:
                prior_assistant.append(text)

    if max_prior_turns and len(prior_assistant) > max_prior_turns:
        prior_assistant = prior_assistant[-max_prior_turns:]

    ctx: dict[str, Any] = {}
    if phase != "other":
        ctx["phase"] = phase
    if file_reads:
        ctx["file_reads"] = file_reads
    if file_edits:
        ctx["file_edits"] = file_edits
    if tool_outputs:
        ctx["tool_outputs"] = tool_outputs
    if reasoning:
        ctx["reasoning"] = reasoning
    if prior_assistant:
        ctx["prior_assistant"] = prior_assistant
    if errors:
        ctx["errors"] = errors

    # Validation log: chosen snippet source(s) for each file + phase.
    chosen_file_sources = [
        {"path": e["path"], "source": e["source"], "source_idx": e["source_idx"]}
        for e in (file_reads_sel + file_edits_sel)
    ]
    logger.info(
        "event=agentic_context_validation phase=%s chosen_files=%s "
        "tool_outputs=%d reasoning=%d errors=%d",
        phase, chosen_file_sources,
        len(tool_outputs), len(reasoning), len(errors),
    )

    return ctx


def _extract_turns_from_trace(
    trace_json: dict,
    trace_hash: str,
    *,
    include_file_context: bool = False,
    include_edits: bool = False,
    max_context_files: int = 5,
    replay_mode: str = "oneshot",
) -> list[Turn]:
    """Extract prompt/response turns from a Morph trace.

    The extraction rule is intentionally simple and independent of any
    agentic enrichment:

    1. Find every ``user``/``prompt`` event — each marks the start of a turn.
    2. The turn spans from that user event up to (but not including) the
       next user event, or end-of-trace.
    3. Within that span, any ``assistant``/``response`` event with non-empty
       text is collected as a response candidate.  All other event kinds
       (``reasoning``, ``tool_call``, ``tool_result``, ``file_read``,
       ``file_edit``, ``error``, etc.) are ignored for pair detection but
       preserved for agentic enrichment in a second pass.
    4. A pair is emitted when both a non-empty user prompt AND at least one
       non-empty assistant response exist in the span.  Continuation
       prompts (``continue``, ``keep going``, ...) are filtered out.

    Agentic context is assembled only AFTER a pair is successfully built, so
    enriching with agentic data cannot cause pair extraction to fail.
    """
    short = trace_hash[:8] if trace_hash else "?"
    events = trace_json.get("events")
    if not isinstance(events, list):
        logger.warning(
            "event=trace_extract_skip trace=%s reason=events_not_list type=%s",
            short, type(events).__name__,
        )
        return []
    if not events:
        logger.warning("event=trace_extract_skip trace=%s reason=empty_events", short)
        return []

    sorted_events = _sort_events(events)

    kind_counts: dict[str, int] = {}
    for ev in sorted_events:
        if isinstance(ev, dict):
            k = ev.get("kind")
            if isinstance(k, str):
                kind_counts[k] = kind_counts.get(k, 0) + 1

    user_indices: list[int] = []
    for i, ev in enumerate(sorted_events):
        if isinstance(ev, dict) and ev.get("kind") in _USER_KINDS:
            user_indices.append(i)

    logger.info(
        "event=trace_scan trace=%s events=%d user_events=%d kinds=%s",
        short, len(sorted_events), len(user_indices), sorted(kind_counts.keys()),
    )

    if not user_indices:
        logger.warning(
            "event=trace_extract_empty trace=%s reason=no_user_events kinds=%s",
            short, sorted(kind_counts.keys()),
        )
        return []

    turns: list[Turn] = []
    skipped_empty_prompt = 0
    skipped_continue = 0
    skipped_no_response = 0

    for pos, ui in enumerate(user_indices):
        ev = sorted_events[ui]
        prompt_text = _extract_text(ev)
        if not prompt_text:
            skipped_empty_prompt += 1
            continue
        if _CONTINUE_RE.match(prompt_text.strip()):
            skipped_continue += 1
            continue

        ts = ev.get("ts")
        ts_str = ts if isinstance(ts, str) else ""
        end = user_indices[pos + 1] if pos + 1 < len(user_indices) else len(sorted_events)

        response_parts: list[str] = []
        assistant_candidates = 0
        for j in range(ui + 1, end):
            nxt = sorted_events[j]
            if not isinstance(nxt, dict) or nxt.get("kind") not in _ASSISTANT_KINDS:
                continue
            assistant_candidates += 1
            part = _extract_text(nxt)
            if part:
                response_parts.append(part)

        if not response_parts:
            skipped_no_response += 1
            logger.info(
                "event=turn_skipped trace=%s turn=%d reason=no_assistant_response "
                "assistant_candidates=%d span=%d-%d",
                short, pos, assistant_candidates, ui, end,
            )
            continue

        file_ctx: list[dict] = []
        if include_file_context:
            file_ctx = _extract_file_context_from_events(
                sorted_events, end,
                include_edits=include_edits, max_files=max_context_files,
            )

        agentic_ctx: dict = {}
        if replay_mode == "agentic":
            prev_ui = user_indices[pos - 1] if pos > 0 else None
            try:
                agentic_ctx = _extract_agentic_context_from_events(
                    sorted_events, ui, prev_ui, turn_end=end,
                )
            except Exception as e:
                logger.warning(
                    "event=agentic_context_failed trace=%s turn=%d error=%s",
                    short, pos, e,
                )
                agentic_ctx = {}
            logger.info(
                "event=agentic_context_built trace=%s turn=%d "
                "file_reads=%d file_edits=%d tool_outputs=%d "
                "errors=%d reasoning=%d prior_assistant=%d empty=%s",
                short,
                pos,
                len(agentic_ctx.get("file_reads", [])),
                len(agentic_ctx.get("file_edits", [])),
                len(agentic_ctx.get("tool_outputs", [])),
                len(agentic_ctx.get("errors", [])),
                len(agentic_ctx.get("reasoning", [])),
                len(agentic_ctx.get("prior_assistant", [])),
                not bool(agentic_ctx),
            )

        turns.append(Turn(
            prompt=prompt_text,
            response="\n\n".join(response_parts),
            timestamp=ts_str,
            trace_hash=trace_hash,
            file_context=file_ctx,
            agentic_context=agentic_ctx,
        ))

    if not turns:
        logger.warning(
            "event=trace_extract_empty trace=%s reason=no_viable_turns "
            "user_events=%d empty_prompt=%d continue_only=%d no_response=%d",
            short, len(user_indices),
            skipped_empty_prompt, skipped_continue, skipped_no_response,
        )
    else:
        logger.info(
            "event=trace_extract_done trace=%s turns=%d "
            "empty_prompt=%d continue_only=%d no_response=%d",
            short, len(turns),
            skipped_empty_prompt, skipped_continue, skipped_no_response,
        )

    return turns


# ---------------------------------------------------------------------------
# MorphClient
# ---------------------------------------------------------------------------


class MorphClient:
    """Adapter for all Morph CLI interaction.

    This is the single integration point between tap and Morph.
    All Morph-format-specific logic lives here or in the private
    fallback helpers above.

    Usage::

        client = MorphClient(workspace="/path/to/repo")
        result = client.collect_pairs(since_dt, until_dt, replay_mode="agentic")
        pairs = result.pairs  # ready for filter → dedupe → sample → promptfoo
    """

    def __init__(self, workspace: str | None = None):
        if workspace is not None:
            self._workspace: str | None = str(Path(workspace).expanduser().resolve())
        else:
            self._workspace = None
        logger.debug(
            "event=morph_client_init workspace=%s", self._workspace,
        )

    @property
    def workspace(self) -> str | None:
        return self._workspace

    # -- CLI helpers ----------------------------------------------------------

    @staticmethod
    def ensure_available() -> bool:
        """Check that the morph binary is on PATH."""
        if shutil.which("morph"):
            return True
        logger.warning("event=morph_unavailable reason=not_on_path")
        click.echo(
            "Error: `morph` is not installed or not on your PATH. "
            "Install the Morph CLI and ensure it is available in your shell.",
            err=True,
        )
        return False

    def _run(self, args: list[str]) -> str | None:
        cmd = ["morph", *args]
        env = None
        cwd = None
        if self._workspace:
            env = {"MORPH_WORKSPACE": self._workspace}
            cwd = self._workspace
        logger.debug(
            "event=morph_command cmd='%s' workspace=%s",
            " ".join(cmd), self._workspace,
        )
        result = run_command(cmd, env=env, cwd=cwd)
        if result is not None:
            logger.debug(
                "event=morph_command_ok cmd='%s' output_bytes=%d",
                " ".join(cmd), len(result),
            )
        return result

    # -- Run / trace access ---------------------------------------------------

    def list_runs(self) -> list[str] | None:
        """Return run hashes, or None on failure."""
        out = self._run(["run", "list"])
        if out is None:
            return None
        hashes = [line.strip() for line in out.splitlines() if line.strip()]
        logger.info("event=runs_listed count=%d source=morph_cli", len(hashes))
        return hashes

    def get_run_json(self, run_hash: str) -> dict | None:
        """Fetch run metadata as a dict."""
        out = self._run(["run", "show", run_hash, "--json"])
        if out is None:
            return None
        return safe_json_loads(out)

    def get_trace_json(self, trace_hash: str) -> dict | None:
        """Fetch raw trace JSON from Morph object store.

        Currently uses ``morph show <hash>`` which returns the full trace
        object.  This is LEGACY FALLBACK — when Morph provides a structured
        trace API, this method should prefer it.
        """
        out = self._run(["show", trace_hash])
        if out is None:
            return None
        return safe_json_loads(out)

    # -- Turn extraction (delegates to fallback) ------------------------------

    def extract_turns(
        self,
        trace_json: dict,
        trace_hash: str,
        **kwargs: Any,
    ) -> list[Turn]:
        """Extract turns from a trace.

        Currently uses local trace parsing (LEGACY FALLBACK).
        When Morph exposes a native turn-extraction or replay-export API,
        this method will delegate to it instead, and the fallback logic
        above can be removed.
        """
        logger.debug(
            "event=extract_turns trace=%s method=legacy_fallback",
            trace_hash[:8],
        )
        return _extract_turns_from_trace(trace_json, trace_hash, **kwargs)

    # -- High-level pipeline --------------------------------------------------

    def collect_pairs(
        self,
        since_dt: datetime | None = None,
        until_dt: datetime | None = None,
        *,
        include_file_context: bool = False,
        include_edits: bool = False,
        max_context_files: int = 5,
        replay_mode: str = "oneshot",
    ) -> CollectResult | None:
        """Full pipeline: list runs → fetch traces → date filter → extract pairs.

        This is the primary entry point for tap's eval generation pipeline.
        Returns None only if ``morph run list`` fails entirely.
        """
        from tap.time_window import is_within_range

        date_filter_active = since_dt is not None or until_dt is not None

        run_hashes = self.list_runs()
        if run_hashes is None:
            return None

        runs_with_trace = 0
        traces_loaded = 0
        traces_after_date_filter = 0
        skipped_runs = 0
        skipped_traces_date_filter = 0
        skipped_traces_fetch_parse = 0
        traces_without_pairs = 0
        trace_timestamps_utc: list[datetime] = []
        all_pairs: list[dict] = []

        for run_hash in run_hashes:
            short = run_hash[:8]
            logger.info("event=run_processing run=%s...", short)

            run_obj = self.get_run_json(run_hash)
            if run_obj is None:
                logger.warning("event=run_skipped run=%s... reason=fetch_failed", short)
                skipped_runs += 1
                continue

            trace_hash = run_obj.get("trace")
            if not trace_hash or not isinstance(trace_hash, str):
                click.echo(
                    f"Warning: run {short}... has no string `trace` field; skipping.",
                    err=True,
                )
                logger.warning("event=run_skipped run=%s... reason=no_trace_field", short)
                skipped_runs += 1
                continue

            runs_with_trace += 1

            trace_obj = self.get_trace_json(trace_hash)
            if trace_obj is None:
                logger.warning(
                    "event=trace_skipped trace=%s... reason=fetch_failed",
                    trace_hash[:8],
                )
                skipped_traces_fetch_parse += 1
                continue

            traces_loaded += 1
            logger.info("event=trace_fetched trace=%s...", trace_hash[:8])

            first_ts = _trace_first_event_ts(trace_obj)
            if date_filter_active:
                if first_ts is None:
                    click.echo(
                        f"Warning: trace {trace_hash[:8]}... has no valid "
                        "first-event timestamp; skipping (date filter).",
                        err=True,
                    )
                    logger.warning(
                        "event=trace_skipped trace=%s... reason=no_timestamp_with_date_filter",
                        trace_hash[:8],
                    )
                    skipped_traces_date_filter += 1
                    continue
                if not is_within_range(first_ts, since_dt, until_dt):
                    logger.info(
                        "event=trace_skipped trace=%s... reason=outside_date_window ts=%s",
                        trace_hash[:8], first_ts.isoformat(),
                    )
                    skipped_traces_date_filter += 1
                    continue
                trace_timestamps_utc.append(first_ts)
            else:
                if first_ts is not None:
                    trace_timestamps_utc.append(first_ts)

            traces_after_date_filter += 1
            turns = self.extract_turns(
                trace_obj,
                trace_hash,
                include_file_context=include_file_context,
                include_edits=include_edits,
                max_context_files=max_context_files,
                replay_mode=replay_mode,
            )
            pairs = [t.to_pair() for t in turns]
            if not pairs:
                traces_without_pairs += 1
            all_pairs.extend(pairs)
            logger.info(
                "event=pairs_extracted trace=%s... count=%d",
                trace_hash[:8], len(pairs),
            )

        skipped_traces = skipped_traces_date_filter + skipped_traces_fetch_parse
        logger.info(
            "event=collection_complete traces=%d pairs=%d "
            "skipped_runs=%d skipped_date=%d skipped_fetch_parse=%d "
            "traces_without_pairs=%d",
            traces_loaded, len(all_pairs),
            skipped_runs, skipped_traces_date_filter,
            skipped_traces_fetch_parse, traces_without_pairs,
        )

        return CollectResult(
            run_hashes=run_hashes,
            runs_with_trace=runs_with_trace,
            traces_loaded=traces_loaded,
            traces_after_date_filter=traces_after_date_filter,
            skipped_runs=skipped_runs,
            skipped_traces=skipped_traces,
            trace_timestamps_utc=trace_timestamps_utc,
            pairs=all_pairs,
            skipped_traces_date_filter=skipped_traces_date_filter,
            skipped_traces_fetch_parse=skipped_traces_fetch_parse,
            traces_without_pairs=traces_without_pairs,
        )
