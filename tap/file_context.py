"""Extract and format file context from Morph trace events and workspace files."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

logger = logging.getLogger(__name__)

_FILE_READ_KINDS = frozenset({"file_read"})
_FILE_EDIT_KINDS = frozenset({"file_edit"})

DEFAULT_MAX_FILES = 5
DEFAULT_MAX_FILE_CHARS = 8_000
DEFAULT_MAX_CONTEXT_CHARS = 32_000

_CODE_EXTENSIONS = frozenset({
    ".py", ".js", ".ts", ".jsx", ".tsx", ".go", ".rs", ".rb", ".java",
    ".c", ".cpp", ".h", ".hpp", ".cs", ".swift", ".kt", ".scala",
    ".sh", ".bash", ".zsh", ".yaml", ".yml", ".toml", ".json", ".cfg",
    ".ini", ".md", ".txt", ".html", ".css", ".sql", ".xml", ".r",
})

_BACKTICK_PATH_RE = re.compile(r"`([^`\s]{2,})`")

_BARE_PATH_RE = re.compile(
    r"(?<![a-zA-Z0-9_/\-.])([a-zA-Z0-9_][a-zA-Z0-9_/\-.]*\.[a-zA-Z]{1,5})(?![a-zA-Z0-9_/\-.])"
)

_GLOB_CHARS = frozenset({"*", "?", "["})


# ---------------------------------------------------------------------------
# Trace-event based extraction (for traces that have file_read/file_edit)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Text-based file path extraction (fallback for traces without file events)
# ---------------------------------------------------------------------------


def _is_code_path(path: str) -> bool:
    """Return True if *path* looks like a source code file path."""
    _, ext = os.path.splitext(path)
    return ext.lower() in _CODE_EXTENSIONS


def _has_glob(path: str) -> bool:
    return bool(_GLOB_CHARS & set(path))


def extract_file_paths_from_text(text: str) -> list[str]:
    """Extract likely file paths from free-form text (prompt or response).

    Finds backtick-quoted paths and bare path-like tokens with code
    extensions.  Returns deduplicated paths in first-occurrence order.
    """
    if not isinstance(text, str) or not text:
        return []

    seen: set[str] = set()
    paths: list[str] = []

    for m in _BACKTICK_PATH_RE.finditer(text):
        candidate = m.group(1).strip()
        if not _is_code_path(candidate):
            continue
        if _has_glob(candidate):
            continue
        if candidate.startswith(("http://", "https://")):
            continue
        if ":" in candidate and not candidate.startswith("/"):
            continue
        if candidate not in seen:
            seen.add(candidate)
            paths.append(candidate)

    for m in _BARE_PATH_RE.finditer(text):
        candidate = m.group(1).strip()
        if not _is_code_path(candidate):
            continue
        if _has_glob(candidate):
            continue
        if candidate.startswith(("http://", "https://")):
            continue
        if "/" not in candidate:
            continue
        if candidate not in seen:
            seen.add(candidate)
            paths.append(candidate)

    return paths


# ---------------------------------------------------------------------------
# Disk-based file reading
# ---------------------------------------------------------------------------


def read_files_from_workspace(
    paths: list[str],
    workspace: str,
    *,
    max_files: int = DEFAULT_MAX_FILES,
    max_file_chars: int = DEFAULT_MAX_FILE_CHARS,
) -> list[dict]:
    """Read files from *workspace* for the given *paths*.

    Resolves each path relative to *workspace*.  Skips paths that don't exist,
    are directories, or are too large to read.  Returns at most *max_files*
    entries with ``path`` (relative) and ``content`` keys.
    """
    ws = Path(workspace).resolve()
    results: list[dict] = []

    for rel_path in paths:
        if len(results) >= max_files:
            break

        clean = rel_path.lstrip("/")
        full = ws / clean
        try:
            resolved = full.resolve()
        except (OSError, ValueError):
            continue

        if not str(resolved).startswith(str(ws)):
            logger.debug("event=file_context_skip path=%s reason=outside_workspace", rel_path)
            continue

        if not resolved.is_file():
            logger.debug("event=file_context_skip path=%s reason=not_found", rel_path)
            continue

        try:
            stat = resolved.stat()
            if stat.st_size > max_file_chars * 4:
                logger.debug(
                    "event=file_context_skip path=%s reason=too_large size=%d",
                    rel_path, stat.st_size,
                )
                continue
            content = resolved.read_text(encoding="utf-8", errors="replace")
        except OSError:
            logger.debug("event=file_context_skip path=%s reason=read_error", rel_path)
            continue

        results.append({"path": rel_path, "content": content})
        logger.debug("event=file_context_read path=%s chars=%d", rel_path, len(content))

    return results


# ---------------------------------------------------------------------------
# Enrichment (combines extraction + disk read)
# ---------------------------------------------------------------------------


def enrich_pairs_with_file_context(
    pairs: list[dict],
    workspace: str | None,
    *,
    max_files: int = DEFAULT_MAX_FILES,
    max_file_chars: int = DEFAULT_MAX_FILE_CHARS,
) -> int:
    """Enrich pairs in-place by reading referenced files from the workspace.

    For each pair that has no ``file_context`` yet, extracts file paths from
    the response text and reads those files from *workspace*.

    Returns the number of pairs that received file context.
    """
    if not workspace:
        logger.info("event=file_context_skip reason=no_workspace")
        return 0

    enriched = 0
    for pair in pairs:
        if pair.get("file_context"):
            enriched += 1
            continue

        response = pair.get("response", "")
        prompt = pair.get("prompt", "")
        all_paths = extract_file_paths_from_text(response)
        prompt_paths = extract_file_paths_from_text(prompt)
        for p in prompt_paths:
            if p not in all_paths:
                all_paths.append(p)

        logger.debug(
            "event=file_context_paths_extracted trace=%s count=%d paths=%s",
            pair.get("trace_hash", "?")[:8],
            len(all_paths),
            all_paths[:5],
        )

        if not all_paths:
            continue

        file_ctx = read_files_from_workspace(
            all_paths,
            workspace,
            max_files=max_files,
            max_file_chars=max_file_chars,
        )
        if file_ctx:
            pair["file_context"] = file_ctx
            enriched += 1
            logger.info(
                "event=file_context_attached trace=%s files=%d",
                pair.get("trace_hash", "?")[:8],
                len(file_ctx),
            )

    return enriched


# ---------------------------------------------------------------------------
# Truncation and formatting
# ---------------------------------------------------------------------------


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
