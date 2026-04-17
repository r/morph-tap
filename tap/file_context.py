"""Extract and format file context from Morph trace events."""

from __future__ import annotations

_FILE_READ_KINDS = frozenset({"file_read"})
_FILE_EDIT_KINDS = frozenset({"file_edit"})

DEFAULT_MAX_FILES = 5
DEFAULT_MAX_FILE_CHARS = 8_000
DEFAULT_MAX_CONTEXT_CHARS = 32_000


def _extract_file_from_event(event: dict) -> tuple[str, str] | None:
    """Return (path, content) from a file_read or file_edit event, or None."""
    payload = event.get("payload")
    if not isinstance(payload, dict):
        return None
    path = payload.get("path")
    if not isinstance(path, str) or not path.strip():
        return None
    content = payload.get("content")
    if content is None:
        content = payload.get("text")
    if not isinstance(content, str):
        return None
    return path.strip(), content


def extract_file_context(
    sorted_events: list[dict],
    turn_end: int,
    *,
    include_edits: bool = False,
    max_files: int = DEFAULT_MAX_FILES,
) -> list[dict]:
    """Collect file context events from the trace up to *turn_end*.

    Scans events ``[0, turn_end)`` for ``file_read`` (and optionally
    ``file_edit``) events.  Deduplicates by path (last occurrence wins) and
    returns at most *max_files* entries in reverse-chronological order (most
    recent first).
    """
    allowed_kinds = _FILE_READ_KINDS | _FILE_EDIT_KINDS if include_edits else _FILE_READ_KINDS

    by_path: dict[str, tuple[int, str, str]] = {}
    for i in range(min(turn_end, len(sorted_events))):
        ev = sorted_events[i]
        if not isinstance(ev, dict):
            continue
        if ev.get("kind") not in allowed_kinds:
            continue
        result = _extract_file_from_event(ev)
        if result is None:
            continue
        path, content = result
        by_path[path] = (i, path, content)

    entries = sorted(by_path.values(), key=lambda t: t[0], reverse=True)
    return [{"path": path, "content": content} for _, path, content in entries[:max_files]]


def truncate_content(content: str, max_chars: int = DEFAULT_MAX_FILE_CHARS) -> str:
    """Truncate file content to *max_chars*, appending a marker if truncated."""
    if len(content) <= max_chars:
        return content
    return content[:max_chars] + "\n... (truncated)"


def format_prompt_with_context(
    prompt_text: str,
    file_contexts: list[dict],
    *,
    max_file_chars: int = DEFAULT_MAX_FILE_CHARS,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> str:
    """Build a prompt string with file context prepended.

    Returns the original *prompt_text* unchanged when *file_contexts* is empty.
    """
    if not file_contexts:
        return prompt_text

    sections: list[str] = []
    total = 0
    for fc in file_contexts:
        body = truncate_content(fc["content"], max_file_chars)
        section = f"--- {fc['path']} ---\n{body}"
        if total + len(section) > max_context_chars:
            remaining = max_context_chars - total
            if remaining > 100:
                sections.append(section[:remaining] + "\n... (context budget exceeded)")
            break
        sections.append(section)
        total += len(section)

    context_block = "\n\n".join(sections)
    return f"{prompt_text}\n\nHere is the relevant code context:\n\n{context_block}"
