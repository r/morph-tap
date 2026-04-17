"""Agentic replay context extraction and formatting.

Reconstructs richer evaluation inputs from Morph traces by collecting
the surrounding session context (file reads, tool calls, assistant
reasoning, errors) that was available during the original coding session.
"""

from __future__ import annotations

from typing import Any

_TOOL_CALL_KINDS = frozenset({"tool_call", "tool_result", "tool_output"})
_ERROR_KINDS = frozenset({"error", "diagnostic"})
_ASSISTANT_KINDS = frozenset({"response", "assistant"})
_USER_KINDS = frozenset({"prompt", "user"})
_FILE_READ_KINDS = frozenset({"file_read"})

DEFAULT_MAX_PRIOR_ASSISTANT_TURNS = 3
DEFAULT_MAX_TOOL_OUTPUTS = 10
DEFAULT_MAX_CONTEXT_CHARS = 48_000


def _text_from_event(event: dict) -> str:
    """Extract text content from an event's payload."""
    payload = event.get("payload")
    if isinstance(payload, dict):
        for key in ("text", "content", "output", "message"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return ""


def _tool_summary(event: dict) -> str | None:
    """Build a one-line summary for a tool_call / tool_result event."""
    payload = event.get("payload")
    if not isinstance(payload, dict):
        return None
    kind = event.get("kind", "")
    name = payload.get("name", payload.get("tool", ""))
    text = _text_from_event(event)

    if kind == "tool_call":
        args = payload.get("arguments", payload.get("args", ""))
        if isinstance(args, dict):
            import json
            args = json.dumps(args, ensure_ascii=False)[:200]
        elif isinstance(args, str):
            args = args[:200]
        else:
            args = ""
        label = f"Tool call: {name}" if name else "Tool call"
        if args:
            return f"{label}({args})"
        return label

    if text:
        label = f"Tool output ({name})" if name else "Tool output"
        return f"{label}: {text}"

    return None


def extract_agentic_context(
    sorted_events: list[dict],
    turn_start: int,
    prev_turn_start: int | None,
    *,
    max_prior_turns: int = DEFAULT_MAX_PRIOR_ASSISTANT_TURNS,
    max_tool_outputs: int = DEFAULT_MAX_TOOL_OUTPUTS,
) -> dict[str, Any]:
    """Collect session context surrounding a user turn.

    Scans events in ``[0, turn_start)`` to gather:

    - **file_reads**: ``file_read`` events with path and content
    - **tool_outputs**: tool_call / tool_result summaries from the
      window between the previous user turn and this one
    - **prior_assistant**: recent assistant messages before this turn
    - **errors**: error / diagnostic events in the inter-turn window

    Returns a dict with keys present only when non-empty.
    """
    window_start = prev_turn_start if prev_turn_start is not None else 0

    file_reads: list[dict[str, str]] = []
    tool_outputs: list[str] = []
    prior_assistant: list[str] = []
    errors: list[str] = []

    seen_paths: set[str] = set()
    for i in range(min(turn_start, len(sorted_events))):
        ev = sorted_events[i]
        if not isinstance(ev, dict):
            continue
        if ev.get("kind") not in _FILE_READ_KINDS:
            continue
        payload = ev.get("payload")
        if not isinstance(payload, dict):
            continue
        path = payload.get("path")
        content = payload.get("content", payload.get("text", ""))
        if not isinstance(path, str) or not path.strip():
            continue
        if not isinstance(content, str):
            continue
        path = path.strip()
        if path in seen_paths:
            continue
        seen_paths.add(path)
        file_reads.append({"path": path, "content": content})

    for i in range(max(window_start, 0), min(turn_start, len(sorted_events))):
        ev = sorted_events[i]
        if not isinstance(ev, dict):
            continue
        kind = ev.get("kind", "")

        if kind in _TOOL_CALL_KINDS:
            summary = _tool_summary(ev)
            if summary and len(tool_outputs) < max_tool_outputs:
                tool_outputs.append(summary)

        elif kind in _ASSISTANT_KINDS:
            text = _text_from_event(ev)
            if text:
                prior_assistant.append(text)

        elif kind in _ERROR_KINDS:
            text = _text_from_event(ev)
            if text:
                errors.append(text)

    if max_prior_turns and len(prior_assistant) > max_prior_turns:
        prior_assistant = prior_assistant[-max_prior_turns:]

    ctx: dict[str, Any] = {}
    if file_reads:
        ctx["file_reads"] = file_reads
    if tool_outputs:
        ctx["tool_outputs"] = tool_outputs
    if prior_assistant:
        ctx["prior_assistant"] = prior_assistant
    if errors:
        ctx["errors"] = errors
    return ctx


def format_agentic_prompt(
    prompt_text: str,
    agentic_context: dict[str, Any],
    *,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> str:
    """Format a prompt with agentic session context prepended.

    Sections are labelled and ordered:

    1. Original user request
    2. Files read during session
    3. Tool output from session
    4. Recent assistant context
    5. Errors encountered

    Returns the original prompt unchanged when context is empty.
    """
    if not agentic_context:
        return prompt_text

    sections: list[str] = []
    budget = max_context_chars

    file_reads = agentic_context.get("file_reads", [])
    if file_reads:
        parts = ["## Files read during session\n"]
        for fr in file_reads:
            path = fr.get("path", "unknown")
            content = fr.get("content", "")
            if len(content) > 8000:
                content = content[:8000] + "\n... (truncated)"
            block = f"--- {path} ---\n{content}"
            parts.append(block)
        section = "\n\n".join(parts)
        if len(section) <= budget:
            sections.append(section)
            budget -= len(section)
        elif budget > 200:
            sections.append(section[:budget] + "\n... (context budget exceeded)")
            budget = 0

    tool_outputs = agentic_context.get("tool_outputs", [])
    if tool_outputs and budget > 0:
        parts = ["## Tool output from session\n"]
        for to in tool_outputs:
            parts.append(f"- {to}")
        section = "\n".join(parts)
        if len(section) <= budget:
            sections.append(section)
            budget -= len(section)
        elif budget > 200:
            sections.append(section[:budget] + "\n... (context budget exceeded)")
            budget = 0

    prior_assistant = agentic_context.get("prior_assistant", [])
    if prior_assistant and budget > 0:
        parts = ["## Recent assistant context\n"]
        for pa in prior_assistant:
            parts.append(pa)
        section = "\n\n".join(parts)
        if len(section) <= budget:
            sections.append(section)
            budget -= len(section)
        elif budget > 200:
            sections.append(section[:budget] + "\n... (context budget exceeded)")
            budget = 0

    errors = agentic_context.get("errors", [])
    if errors and budget > 0:
        parts = ["## Errors encountered\n"]
        for err in errors:
            parts.append(f"- {err}")
        section = "\n".join(parts)
        if len(section) <= budget:
            sections.append(section)
            budget -= len(section)

    if not sections:
        return prompt_text

    context_block = "\n\n".join(sections)
    return (
        f"## Original user request\n\n{prompt_text}"
        f"\n\n{context_block}"
    )


AGENTIC_PREFIX = (
    "You are replaying an agentic coding session. The prompt below contains "
    "the original user request along with context from the session: files that "
    "were read, tool outputs, prior assistant reasoning, and any errors. "
    "Use all provided context to produce a complete, high-quality answer.\n\n"
)
