"""Agentic replay context formatting and backward-compat extraction shim.

Context extraction from raw trace events now lives in
:mod:`tap.morph_adapter`.  This module keeps:

- ``format_agentic_prompt`` — prompt construction with session context
- ``AGENTIC_PREFIX`` — system prefix for agentic replay prompts
- ``extract_agentic_context`` — backward-compat shim
"""

from __future__ import annotations

from typing import Any

from tap.morph_adapter import _extract_agentic_context_from_events

DEFAULT_MAX_PRIOR_ASSISTANT_TURNS = 3
DEFAULT_MAX_TOOL_OUTPUTS = 10
DEFAULT_MAX_CONTEXT_CHARS = 48_000


def extract_agentic_context(
    sorted_events: list[dict],
    turn_start: int,
    prev_turn_start: int | None,
    *,
    max_prior_turns: int = DEFAULT_MAX_PRIOR_ASSISTANT_TURNS,
    max_tool_outputs: int = DEFAULT_MAX_TOOL_OUTPUTS,
) -> dict[str, Any]:
    """Backward-compat shim — delegates to adapter."""
    return _extract_agentic_context_from_events(
        sorted_events, turn_start, prev_turn_start,
        max_prior_turns=max_prior_turns, max_tool_outputs=max_tool_outputs,
    )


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
